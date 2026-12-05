//! Checked native draw interface for eleven-user-word depth atlas geometry.

use crate::guest_alpha8_abi::host_overlap;
use crate::guest_cull_abi::NeoGuestCullRead;
use crate::guest_depth_atlas_abi::check_depth_result;
use crate::{Failure, GPU_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::depth_atlas_mesh;
use neo_amd::hw::{gfx, guest_depth_atlas as atlas};
use neo_amd::kernel::Gpu;
use std::{
    ffi::{c_char, c_void},
    ptr, slice,
};

const DEPTH_BYTES: usize = 32 * 8 * size_of::<u16>();

#[repr(C)]
pub struct NeoGuestDepthAtlasTableRequest {
    struct_size: u32,
    vertex_count: u32,
    gs_user_data: [u32; 11],
}

enum AtlasPlan {
    Extended(atlas::Plan),
    Table(atlas::TablePlan),
}

fn invalid(message: impl Into<String>) -> Failure {
    (INVALID_ARGUMENT, message.into())
}

fn supported_geometry_size(dwords: usize) -> bool {
    matches!(
        dwords,
        atlas::EXTENDED_GS_DWORDS | atlas::TABLE_GS_DWORDS | atlas::WEIGHTED_TABLE_GS_DWORDS
    )
}

unsafe fn plan(
    request: *const NeoGuestDepthAtlasTableRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    read: Option<NeoGuestCullRead>,
    user: *mut c_void,
    gpu: &Gpu,
) -> Result<AtlasPlan, Failure> {
    if request.is_null()
        || !request.is_aligned()
        || gs.is_null()
        || !gs.is_aligned()
        || !supported_geometry_size(gs_dwords)
        || ps.is_null()
        || !ps.is_aligned()
        || ps_dwords != atlas::PS_DWORDS
    {
        return Err(invalid(
            "invalid table depth atlas draw pointers or program lengths",
        ));
    }
    if unsafe { (*request).struct_size } as usize != size_of::<NeoGuestDepthAtlasTableRequest>() {
        return Err(invalid("invalid table depth atlas request size"));
    }
    let read = read.ok_or_else(|| invalid("table depth atlas draw needs a checked reader"))?;
    let request = unsafe { &*request };
    let request = atlas::TableRequest {
        vertex_count: request.vertex_count,
        gs_user_data: request.gs_user_data,
    };
    let gs = unsafe { slice::from_raw_parts(gs, gs_dwords) };
    let ps = unsafe { slice::from_raw_parts(ps, ps_dwords) };
    let snapshot = |address, bytes: &mut [u8]| {
        if unsafe { read(user, address, bytes.as_mut_ptr(), bytes.len()) } == 1 {
            Ok(())
        } else {
            Err(format!(
                "depth atlas lost checked guest range {address:#x}+{}",
                bytes.len()
            ))
        }
    };
    // The GPU checks the same immutable geometry retained by the draw plan.
    if gs_dwords == atlas::EXTENDED_GS_DWORDS {
        return unsafe {
            atlas::plan_extended_with_gpu_mesh_check(
                &request,
                gs,
                ps,
                snapshot,
                |mesh, points, packed_bytes, start, stride| {
                    depth_atlas_mesh::check(gpu, mesh, points, packed_bytes, start, stride)
                },
            )
        }
        .map(AtlasPlan::Extended)
        .map_err(invalid);
    }
    let check_mesh = if gs_dwords == atlas::WEIGHTED_TABLE_GS_DWORDS {
        depth_atlas_mesh::check_table_weighted
    } else {
        depth_atlas_mesh::check_table
    };
    unsafe { atlas::prepare_table(&request, gs, ps, snapshot, |input| check_mesh(gpu, input)) }
        .map(AtlasPlan::Table)
        .map_err(invalid)
}

/// # Safety
/// The renderer must be live and serialized. The request and shader pointers
/// cover their declared readable ranges. The reader copies immutable input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_depth_atlas_table(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestDepthAtlasTableRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    read: Option<NeoGuestCullRead>,
    user: *mut c_void,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() {
            return Err(invalid("invalid native table depth atlas renderer"));
        }
        let gpu = unsafe { &*renderer }.platform.gpu();
        unsafe { plan(request, gs, gs_dwords, ps, ps_dwords, read, user, gpu) }?;
        Ok(())
    })
}

/// # Safety
/// The renderer is serialized and all inputs stay valid throughout the call.
/// `depth` must point to complete initialized writable Z16 storage, disjoint
/// from every other argument and the callback's immutable snapshots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_depth_atlas_table(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestDepthAtlasTableRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    read: Option<NeoGuestCullRead>,
    user: *mut c_void,
    depth: *mut u8,
    depth_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if host_overlap(depth, depth_bytes, error.cast(), error_cap) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || depth.is_null()
            || depth_bytes != DEPTH_BYTES
            || !supported_geometry_size(gs_dwords)
            || [
                (renderer.cast_const().cast(), size_of::<NeoRenderer>()),
                (request.cast(), size_of::<NeoGuestDepthAtlasTableRequest>()),
                (gs.cast(), gs_dwords * size_of::<u32>()),
                (ps.cast(), atlas::PS_DWORDS * size_of::<u32>()),
            ]
            .into_iter()
            .any(|(input, len)| host_overlap(depth, depth_bytes, input, len))
        {
            return Err(invalid(
                "guest depth atlas needs a complete disjoint Z16 output",
            ));
        }
        let renderer = unsafe { &*renderer };
        let plan = unsafe {
            plan(
                request,
                gs,
                gs_dwords,
                ps,
                ps_dwords,
                read,
                user,
                renderer.platform.gpu(),
            )
        }?;
        let gpu_error = |message: String| (GPU_ERROR, message);
        let before = unsafe { slice::from_raw_parts(depth, depth_bytes) };
        let device = renderer.platform.device();
        let context = device.context().map_err(gpu_error)?;
        let mut attachment = gfx::NativeDepthAtlas::upload(device, before).map_err(gpu_error)?;
        // All program and resource addresses come from the authenticated plan.
        match plan {
            AtlasPlan::Extended(plan) => {
                let bindings = plan.bind(device).map_err(gpu_error)?;
                let inputs = bindings.inputs();
                let mut gs_user_data = [0; 11];
                gs_user_data[4..6].copy_from_slice(&bindings.gs_user_data[4..6]);
                gs_user_data[8..10].copy_from_slice(&bindings.gs_user_data[6..8]);
                let draw = gfx::NggDepthAtlas10d4Draw {
                    geometry: &bindings.geometry,
                    pixel: &bindings.pixel,
                    gs_user_data,
                    point_count: plan.vertex_count(),
                    inputs: &inputs,
                    depth: &attachment,
                };
                unsafe { gfx::draw_ngg_depth_atlas_703e(device, &context, &draw) }
            }
            AtlasPlan::Table(plan) => {
                let bindings = plan.bind(device).map_err(gpu_error)?;
                let inputs = bindings.inputs();
                let draw = gfx::NggDepthAtlas10d4Draw {
                    geometry: &bindings.geometry,
                    pixel: &bindings.pixel,
                    gs_user_data: bindings.gs_user_data,
                    point_count: plan.vertex_count(),
                    inputs: &inputs,
                    depth: &attachment,
                };
                let execute = if gs_dwords == atlas::WEIGHTED_TABLE_GS_DWORDS {
                    gfx::draw_ngg_depth_atlas_8d0f
                } else {
                    gfx::draw_ngg_depth_atlas_10d4
                };
                unsafe { execute(device, &context, &draw) }
            }
        }
        .map_err(gpu_error)?;
        let output = attachment.readback().map_err(gpu_error)?;
        check_depth_result(before, &output)?;
        unsafe { ptr::copy_nonoverlapping(output.as_ptr(), depth, DEPTH_BYTES) };
        Ok(())
    })
}
