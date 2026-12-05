use crate::guest_alpha8_abi::host_overlap;
use crate::guest_cull_abi::NeoGuestCullRead;
use crate::{Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::{
    gfx,
    guest_stencil::StencilLayout,
    guest_tile_list_color::{
        GEOMETRY_DWORDS, PIXEL_DWORDS, PLANE_BYTES, Plan, STENCIL_GEOMETRY_DWORDS, StencilPlan,
        StencilRoots,
    },
};
use std::{
    ffi::{c_char, c_void},
    ptr, slice,
};

pub struct NeoGuestTileListColorPlan(Plan);
pub struct NeoGuestTileListStencilPlan(StencilPlan);

fn invalid(message: impl Into<String>) -> Failure {
    (INVALID_ARGUMENT, message.into())
}

/// # Safety
/// The shader spans and checked reader must remain valid. The caller must
/// disallow guest reads that alias the attachments or an active writer. The
/// output slot and error storage must be writable and separate from inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_tile_list_color(
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    local: u64,
    scissor_band: u32,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
    output: *mut *mut NeoGuestTileListColorPlan,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let output_bytes = size_of::<*mut NeoGuestTileListColorPlan>();
    let gs_bytes = GEOMETRY_DWORDS * size_of::<u32>();
    let ps_bytes = PIXEL_DWORDS * size_of::<u32>();
    if [
        (output.cast::<u8>(), output_bytes),
        (gs.cast_mut().cast(), gs_bytes),
        (ps.cast_mut().cast(), ps_bytes),
    ]
    .into_iter()
    .any(|(data, bytes)| host_overlap(data, bytes, error.cast(), error_cap))
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if gs.is_null()
            || !gs.is_aligned()
            || gs_dwords != GEOMETRY_DWORDS
            || ps.is_null()
            || !ps.is_aligned()
            || ps_dwords != PIXEL_DWORDS
            || output.is_null()
            || !output.is_aligned()
            || host_overlap(output.cast(), output_bytes, gs.cast(), gs_bytes)
            || host_overlap(output.cast(), output_bytes, ps.cast(), ps_bytes)
        {
            return Err(invalid("invalid tile-list color inputs or output plan"));
        }
        unsafe { output.write(ptr::null_mut()) };
        let read =
            read.ok_or_else(|| invalid("tile-list color requires a checked guest reader"))?;
        let gs = unsafe { slice::from_raw_parts(gs, GEOMETRY_DWORDS) };
        let ps = unsafe { slice::from_raw_parts(ps, PIXEL_DWORDS) };
        let plan = Plan::prepare(gs, ps, local, scissor_band, |address, bytes| {
            if unsafe { read(userdata, address, bytes.as_mut_ptr(), bytes.len()) } == 1 {
                Ok(())
            } else {
                Err(format!(
                    "tile-list color lost checked guest range {address:#x}+{:#x}",
                    bytes.len()
                ))
            }
        })
        .map_err(invalid)?;
        unsafe { output.write(Box::into_raw(Box::new(NeoGuestTileListColorPlan(plan)))) };
        Ok(())
    })
}

/// # Safety
/// The renderer must be serialized. The sealed plan and buffers must remain
/// valid for the duration of the call. The color plane must be initialized
/// and writable. Depth, stencil and error storage must be separate from color.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_tile_list_color(
    renderer: *mut NeoRenderer,
    plan: *const NeoGuestTileListColorPlan,
    color: *mut u8,
    color_bytes: usize,
    linear_z: *const u8,
    linear_z_bytes: usize,
    tiled_stencil: *const u8,
    tiled_stencil_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let reads = [
        (renderer.cast_const().cast(), size_of::<NeoRenderer>()),
        (plan.cast(), size_of::<NeoGuestTileListColorPlan>()),
        (linear_z, linear_z_bytes),
        (tiled_stencil, tiled_stencil_bytes),
    ];
    if host_overlap(color, color_bytes, error.cast(), error_cap)
        || reads
            .into_iter()
            .any(|(data, bytes)| host_overlap(data, bytes, error.cast(), error_cap))
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let [width, height] = gfx::DEPTH_STENCIL_EXTENT;
        let layout = StencilLayout::new(width, height).map_err(invalid)?;
        if renderer.is_null()
            || !renderer.is_aligned()
            || plan.is_null()
            || !plan.is_aligned()
            || color.is_null()
            || color_bytes != PLANE_BYTES
            || linear_z.is_null()
            || linear_z_bytes != PLANE_BYTES
            || tiled_stencil.is_null()
            || tiled_stencil_bytes != layout.storage_bytes()
            || reads
                .into_iter()
                .any(|(data, bytes)| host_overlap(data, bytes, color, color_bytes))
            || host_overlap(linear_z, linear_z_bytes, tiled_stencil, tiled_stencil_bytes)
        {
            return Err(invalid(
                "tile-list color requires complete disjoint attachments",
            ));
        }
        let color_before = unsafe { slice::from_raw_parts(color, color_bytes) };
        let z32 = unsafe { slice::from_raw_parts(linear_z, linear_z_bytes) };
        let tiled = unsafe { slice::from_raw_parts(tiled_stencil, tiled_stencil_bytes) };
        let s8 = layout.read_guest(tiled).map_err(invalid)?;
        let device = unsafe { &*renderer }.platform.device();
        let gpu = |message| (GPU_ERROR, message);
        let context = device.context().map_err(gpu)?;
        let pixels = gfx::draw_ngg_tile_list_color(
            device,
            &context,
            &unsafe { &*plan }.0,
            color_before,
            z32,
            &s8,
        )
        .map_err(gpu)?;
        if pixels.len() != color_bytes {
            return Err((
                INTERNAL_ERROR,
                "tile-list color returned a partial plane".into(),
            ));
        }
        unsafe { ptr::copy_nonoverlapping(pixels.as_ptr(), color, color_bytes) };
        Ok(())
    })
}

/// # Safety
/// A non-null plan must be live and exclusively owned by this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_destroy_guest_tile_list_color(
    plan: *mut NeoGuestTileListColorPlan,
) {
    if !plan.is_null() {
        drop(unsafe { Box::from_raw(plan) });
    }
}

/// # Safety
/// Shader spans and the checked reader must remain valid. The reader must
/// disallow reads that alias attachments or active writers. The plan slot
/// and error storage must be writable and separate from inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_tile_list_stencil(
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    descriptors: u64,
    attributes: u64,
    pixel: u64,
    scissor_band: u32,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
    output: *mut *mut NeoGuestTileListStencilPlan,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let output_bytes = size_of::<*mut NeoGuestTileListStencilPlan>();
    let gs_bytes = STENCIL_GEOMETRY_DWORDS * size_of::<u32>();
    let ps_bytes = PIXEL_DWORDS * size_of::<u32>();
    let output_storage = output.cast::<u8>();
    let reads = [(gs.cast::<u8>(), gs_bytes), (ps.cast::<u8>(), ps_bytes)];
    if host_overlap(output_storage, output_bytes, error.cast(), error_cap)
        || reads
            .into_iter()
            .any(|(data, bytes)| host_overlap(data, bytes, error.cast(), error_cap))
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if gs.is_null()
            || !gs.is_aligned()
            || gs_dwords != STENCIL_GEOMETRY_DWORDS
            || ps.is_null()
            || !ps.is_aligned()
            || ps_dwords != PIXEL_DWORDS
            || output.is_null()
            || !output.is_aligned()
            || reads
                .into_iter()
                .any(|(data, bytes)| host_overlap(data, bytes, output_storage, output_bytes))
        {
            return Err(invalid("invalid tile-list stencil inputs or plan slot"));
        }
        unsafe { output.write(ptr::null_mut()) };
        let read =
            read.ok_or_else(|| invalid("tile-list stencil requires a checked guest reader"))?;
        let gs = unsafe { slice::from_raw_parts(gs, STENCIL_GEOMETRY_DWORDS) };
        let ps = unsafe { slice::from_raw_parts(ps, PIXEL_DWORDS) };
        let roots = StencilRoots {
            descriptors,
            attributes,
            pixel,
        };
        let plan = StencilPlan::prepare(gs, ps, roots, scissor_band, |address, bytes| {
            if unsafe { read(userdata, address, bytes.as_mut_ptr(), bytes.len()) } == 1 {
                Ok(())
            } else {
                Err(format!(
                    "tile-list stencil lost checked guest range {address:#x}+{:#x}",
                    bytes.len()
                ))
            }
        })
        .map_err(invalid)?;
        unsafe { output.write(Box::into_raw(Box::new(NeoGuestTileListStencilPlan(plan)))) };
        Ok(())
    })
}

/// # Safety
/// The renderer must be serialized. The sealed plan and advertised spans
/// must be valid for this call. Stencil is initialized and writable. Each
/// mutable span is separate from every other argument span.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_tile_list_stencil(
    renderer: *mut NeoRenderer,
    plan: *const NeoGuestTileListStencilPlan,
    linear_z: *const u8,
    linear_z_bytes: usize,
    tiled_stencil: *mut u8,
    tiled_stencil_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let reads = [
        (renderer.cast_const().cast(), size_of::<NeoRenderer>()),
        (plan.cast(), size_of::<NeoGuestTileListStencilPlan>()),
        (linear_z, linear_z_bytes),
    ];
    if host_overlap(tiled_stencil, tiled_stencil_bytes, error.cast(), error_cap)
        || reads
            .into_iter()
            .any(|(data, bytes)| host_overlap(data, bytes, error.cast(), error_cap))
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let [width, height] = gfx::DEPTH_STENCIL_EXTENT;
        let layout = StencilLayout::new(width, height).map_err(invalid)?;
        if renderer.is_null()
            || !renderer.is_aligned()
            || plan.is_null()
            || !plan.is_aligned()
            || linear_z.is_null()
            || linear_z_bytes != PLANE_BYTES
            || tiled_stencil.is_null()
            || tiled_stencil_bytes != layout.storage_bytes()
            || reads
                .into_iter()
                .any(|(data, bytes)| host_overlap(data, bytes, tiled_stencil, tiled_stencil_bytes))
        {
            return Err(invalid(
                "tile-list stencil requires complete disjoint attachments",
            ));
        }
        let z32 = unsafe { slice::from_raw_parts(linear_z, linear_z_bytes) };
        let tiled = unsafe { slice::from_raw_parts_mut(tiled_stencil, tiled_stencil_bytes) };
        let s8 = layout.read_guest(tiled).map_err(invalid)?;
        let device = unsafe { &*renderer }.platform.device();
        let gpu = |message| (GPU_ERROR, message);
        let context = device.context().map_err(gpu)?;
        let stencil =
            gfx::draw_ngg_tile_list_stencil(device, &context, &unsafe { &*plan }.0, z32, &s8)
                .map_err(gpu)?;
        layout
            .write_guest(&stencil, tiled)
            .map_err(|message| (INTERNAL_ERROR, message))
    })
}

/// # Safety
/// A non-null plan must be live and exclusively owned by this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_destroy_guest_tile_list_stencil(
    plan: *mut NeoGuestTileListStencilPlan,
) {
    if !plan.is_null() {
        drop(unsafe { Box::from_raw(plan) });
    }
}
