//! Checked native draw interface for the scene's Z16 depth atlas.

use crate::guest_alpha8_abi::host_overlap;
use crate::guest_cull_abi::NeoGuestCullRead;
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
pub struct NeoGuestDepthAtlasRequest {
    struct_size: u32,
    vertex_count: u32,
    gs_user_data: [u32; 9],
}

fn invalid(message: impl Into<String>) -> Failure {
    (INVALID_ARGUMENT, message.into())
}

unsafe fn plan(
    request: *const NeoGuestDepthAtlasRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    read: Option<NeoGuestCullRead>,
    user: *mut c_void,
    gpu: Option<&Gpu>,
) -> Result<atlas::Plan, Failure> {
    if request.is_null()
        || !request.is_aligned()
        || gs.is_null()
        || !gs.is_aligned()
        || gs_dwords != atlas::GS_DWORDS
        || ps.is_null()
        || !ps.is_aligned()
        || ps_dwords != atlas::PS_DWORDS
    {
        return Err(invalid(
            "invalid guest depth atlas draw pointers or program lengths",
        ));
    }
    if unsafe { (*request).struct_size } as usize != size_of::<NeoGuestDepthAtlasRequest>() {
        return Err(invalid("invalid guest depth atlas request size"));
    }
    let read = read.ok_or_else(|| invalid("guest depth atlas draw needs a checked reader"))?;
    let request = unsafe { &*request };
    let request = atlas::Request {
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
    if let Some(gpu) = gpu {
        // The GPU checks the same immutable mesh bytes retained by the draw plan.
        unsafe {
            atlas::plan_with_gpu_mesh_check(
                &request,
                gs,
                ps,
                snapshot,
                |mesh, points, packed_bytes, start, stride| {
                    depth_atlas_mesh::check(gpu, mesh, points, packed_bytes, start, stride)
                },
            )
        }
    } else {
        atlas::plan(&request, gs, ps, snapshot)
    }
    .map_err(invalid)
}

/// # Safety
/// Request and code pointers must cover the declared readable ranges. The reader
/// synchronously copies each exact ordered range and cannot unwind through FFI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_depth_atlas(
    request: *const NeoGuestDepthAtlasRequest,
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
        unsafe { plan(request, gs, gs_dwords, ps, ps_dwords, read, user, None) }?;
        Ok(())
    })
}

/// # Safety
/// The renderer must be live and serialized. Other pointer requirements match
/// the offline depth atlas validation function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_depth_atlas_native(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestDepthAtlasRequest,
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
            return Err(invalid("invalid native guest depth atlas renderer"));
        }
        let gpu = unsafe { &*renderer }.platform.gpu();
        unsafe { plan(request, gs, gs_dwords, ps, ps_dwords, read, user, Some(gpu)) }?;
        Ok(())
    })
}

/// # Safety
/// The renderer is serialized and all inputs stay valid throughout the call.
/// `depth` must point to complete initialized writable Z16 storage, disjoint
/// from every other argument and the callback's immutable snapshots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_depth_atlas(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestDepthAtlasRequest,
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
            || [
                (renderer.cast_const().cast(), size_of::<NeoRenderer>()),
                (request.cast(), size_of::<NeoGuestDepthAtlasRequest>()),
                (gs.cast(), atlas::GS_DWORDS * size_of::<u32>()),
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
                Some(renderer.platform.gpu()),
            )
        }?;
        let gpu_error = |message: String| (GPU_ERROR, message);
        let before = unsafe { slice::from_raw_parts(depth, depth_bytes) };
        let device = renderer.platform.device();
        let context = device.context().map_err(gpu_error)?;
        let bindings = plan.bind(device).map_err(gpu_error)?;
        let mut attachment = gfx::NativeDepthAtlas::upload(device, before).map_err(gpu_error)?;
        let inputs = bindings.inputs();
        let draw = gfx::NggDepthAtlasDraw {
            geometry: &bindings.geometry,
            pixel: &bindings.pixel,
            gs_user: bindings.gs_user_data,
            point_count: plan.vertex_count(),
            inputs: &inputs,
            depth: &attachment,
        };
        // All program and resource addresses come from the authenticated plan.
        unsafe { gfx::draw_ngg_depth_atlas(device, &context, &draw) }.map_err(gpu_error)?;
        let output = attachment.readback().map_err(gpu_error)?;
        check_depth_result(before, &output)?;
        unsafe { ptr::copy_nonoverlapping(output.as_ptr(), depth, DEPTH_BYTES) };
        Ok(())
    })
}

pub(super) fn check_depth_result(before: &[u8], output: &[u8]) -> Result<(), Failure> {
    let z = |bytes: &[u8]| u16::from_le_bytes(bytes.try_into().unwrap());
    if before.len() != DEPTH_BYTES
        || output.len() != DEPTH_BYTES
        || output
            .chunks_exact(2)
            .zip(before.chunks_exact(2))
            .any(|(after, before)| z(after) > z(before))
    {
        return Err((
            GPU_ERROR,
            "native depth atlas returned a value inconsistent with LEQUAL".into(),
        ));
    }
    Ok(())
}
