use crate::guest_alpha8_abi::host_overlap;
use crate::guest_cull_abi::NeoGuestCullRead;
use crate::{Failure, GPU_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::{gfx, guest_direct_skin_point, guest_stencil::StencilLayout};
use std::{
    ffi::{c_char, c_void},
    mem::size_of,
    ptr, slice,
};

const GS_DWORDS: usize = 436;
const CONSTANT_COLOR_PS_DWORDS: usize = 28;
const PROCEDURAL_PS_DWORDS: usize = 112;

#[repr(C)]
pub struct NeoGuestDirectSkinPointRequest {
    struct_size: u32,
    vertex_count: u32,
    gs_user_data: [u32; 10],
    ps_user_data: [u32; 2],
}

#[repr(C)]
pub struct NeoGuestDirectSkinPointDraw {
    request: *const NeoGuestDirectSkinPointRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
}

fn invalid(message: impl Into<String>) -> Failure {
    (INVALID_ARGUMENT, message.into())
}

fn gpu(message: String) -> Failure {
    (GPU_ERROR, message)
}

/// # Safety
/// All pointers and ranges must be valid and stable. The renderer is serialized.
/// The callback synchronously copies an exact ordered byte range and never unwinds.
/// Both initialized output planes are writable and disjoint from other live buffers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_direct_skin_point(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestDirectSkinPointRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
    linear_z: *mut u8,
    linear_z_bytes: usize,
    tiled_stencil: *mut u8,
    tiled_stencil_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if host_overlap(linear_z, linear_z_bytes, error.cast(), error_cap)
        || host_overlap(tiled_stencil, tiled_stencil_bytes, error.cast(), error_cap)
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let draw = NeoGuestDirectSkinPointDraw {
            request,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            read,
            userdata,
        };
        unsafe {
            execute_draws(
                renderer,
                slice::from_ref(&draw),
                [
                    (linear_z, linear_z_bytes),
                    (tiled_stencil, tiled_stencil_bytes),
                ],
                &mut 0,
            )
        }
    })
}

/// # Safety
/// All pointers and ranges must be valid and stable. The renderer is serialized.
/// The draws are consecutive, their callbacks read immutable ordered memory, and
/// the initialized planes and failure index are writable and disjoint from other inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_direct_skin_point_batch(
    renderer: *mut NeoRenderer,
    draws: *const NeoGuestDirectSkinPointDraw,
    draw_count: usize,
    linear_z: *mut u8,
    linear_z_bytes: usize,
    tiled_stencil: *mut u8,
    tiled_stencil_bytes: usize,
    failed_draw: *mut usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let planes = [
        (linear_z, linear_z_bytes),
        (tiled_stencil, tiled_stencil_bytes),
    ];
    let failure_bytes = size_of::<usize>();
    if planes.iter().any(|&(p, bytes)| {
        host_overlap(p, bytes, error.cast(), error_cap)
            || host_overlap(p, bytes, failed_draw.cast(), failure_bytes)
    }) || host_overlap(failed_draw.cast(), failure_bytes, error.cast(), error_cap)
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if draws.is_null()
            || !draws.is_aligned()
            || !(1..=64).contains(&draw_count)
            || failed_draw.is_null()
            || !failed_draw.is_aligned()
            || host_overlap(
                failed_draw.cast(),
                failure_bytes,
                draws.cast(),
                draw_count * size_of::<NeoGuestDirectSkinPointDraw>(),
            )
        {
            return Err(invalid("invalid batch of direct skinned point draws"));
        }
        let draws = unsafe { slice::from_raw_parts(draws, draw_count) };
        let mut failed = 0;
        let result = unsafe { execute_draws(renderer, draws, planes, &mut failed) };
        unsafe { failed_draw.write(failed) };
        result
    })
}

impl NeoGuestDirectSkinPointDraw {
    unsafe fn plan(
        &self,
        planes: [(*mut u8, usize); 2],
    ) -> Result<guest_direct_skin_point::Plan, Failure> {
        let Self {
            request,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            read,
            userdata,
        } = *self;
        if request.is_null()
            || !request.is_aligned()
            || gs.is_null()
            || !gs.is_aligned()
            || gs_dwords != GS_DWORDS
            || ps.is_null()
            || !ps.is_aligned()
            || !matches!(ps_dwords, CONSTANT_COLOR_PS_DWORDS | PROCEDURAL_PS_DWORDS)
        {
            return Err(invalid("invalid direct skinned point request or shaders"));
        }
        if unsafe { request.cast::<u32>().read() } as usize
            != size_of::<NeoGuestDirectSkinPointRequest>()
        {
            return Err(invalid("unrecognized direct skinned point request layout"));
        }
        for (input, size) in [
            (request.cast(), size_of::<NeoGuestDirectSkinPointRequest>()),
            (gs.cast(), GS_DWORDS * size_of::<u32>()),
            (ps.cast(), ps_dwords * size_of::<u32>()),
        ] {
            if planes
                .iter()
                .any(|&(p, bytes)| host_overlap(p, bytes, input, size))
            {
                return Err(invalid(
                    "direct skinned depth or stencil output aliases a draw input",
                ));
            }
        }
        let read =
            read.ok_or_else(|| invalid("direct skinned point draw needs an ordered reader"))?;
        let request = unsafe { &*request };
        let request = guest_direct_skin_point::Request {
            vertex_count: request.vertex_count,
            gs_user_data: request.gs_user_data,
            ps_user_data: request.ps_user_data,
        };
        let gs = unsafe { slice::from_raw_parts(gs, gs_dwords) };
        let ps = unsafe { slice::from_raw_parts(ps, ps_dwords) };
        guest_direct_skin_point::plan(&request, gs, ps, |address, output| {
            if unsafe { read(userdata, address, output.as_mut_ptr(), output.len()) } != 1 {
                return Err("ordered guest read was rejected".into());
            }
            Ok(())
        })
        .map_err(invalid)
    }
}

unsafe fn execute_draws(
    renderer: *mut NeoRenderer,
    draws: &[NeoGuestDirectSkinPointDraw],
    planes: [(*mut u8, usize); 2],
    failed_draw: &mut usize,
) -> Result<(), Failure> {
    let [
        (linear_z, linear_z_bytes),
        (tiled_stencil, tiled_stencil_bytes),
    ] = planes;
    let [width, height] = gfx::DEPTH_STENCIL_EXTENT;
    let stencil_layout = StencilLayout::new(width, height).map_err(invalid)?;
    if renderer.is_null()
        || !renderer.is_aligned()
        || linear_z.is_null()
        || tiled_stencil.is_null()
        || linear_z_bytes != gfx::DEPTH_STENCIL_PIXELS * size_of::<u32>()
        || tiled_stencil_bytes != stencil_layout.storage_bytes()
        || host_overlap(linear_z, linear_z_bytes, tiled_stencil, tiled_stencil_bytes)
    {
        return Err(invalid(
            "direct skinned points require a renderer and complete disjoint D32/S8 planes",
        ));
    }
    for (input, size) in [
        (renderer.cast_const().cast(), size_of::<NeoRenderer>()),
        (draws.as_ptr().cast(), std::mem::size_of_val(draws)),
    ] {
        if planes
            .iter()
            .any(|&(p, bytes)| host_overlap(p, bytes, input, size))
        {
            return Err(invalid(
                "direct skinned depth or stencil output aliases a draw input",
            ));
        }
    }

    let first = unsafe { draws[0].plan(planes) }?;
    let depth = unsafe { slice::from_raw_parts(linear_z, linear_z_bytes) };
    let mut stencil = unsafe { slice::from_raw_parts(tiled_stencil, tiled_stencil_bytes) }.to_vec();
    let logical_stencil = stencil_layout.read_guest(&stencil).map_err(invalid)?;
    let device = unsafe { &*renderer }.platform.device();
    let context = device.context().map_err(gpu)?;
    let mut attachments =
        gfx::NativeDepthStencil::upload(device, depth, &logical_stencil).map_err(gpu)?;
    guest_direct_skin_point::execute(device, &context, &first, &attachments).map_err(gpu)?;
    drop(first);
    for (index, draw) in draws.iter().enumerate().skip(1) {
        *failed_draw = index;
        let plan = unsafe { draw.plan(planes) }?;
        guest_direct_skin_point::execute(device, &context, &plan, &attachments).map_err(gpu)?;
    }

    let output = attachments.readback().map_err(gpu)?;
    if output
        .s8
        .iter()
        .zip(logical_stencil)
        .any(|(&value, previous)| value != 64 && value != previous)
    {
        return Err(gpu(
            "direct skinned draw returned an unexpected stencil value".into(),
        ));
    }
    stencil_layout
        .write_guest(&output.s8, &mut stencil)
        .map_err(gpu)?;
    unsafe {
        ptr::copy_nonoverlapping(output.z32.as_ptr(), linear_z, linear_z_bytes);
        ptr::copy_nonoverlapping(stencil.as_ptr(), tiled_stencil, tiled_stencil_bytes);
    }
    Ok(())
}
