#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
use crate::UNAVAILABLE;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::{
    Failure, INTERNAL_ERROR, INVALID_ARGUMENT, borrow_guest_ranges,
    guest_mesh_color::{self, ImageSource, ImageSourceKind},
};
use crate::{
    NeoGuestMeshColorRequest, NeoGuestMeshColorTexture, NeoGuestReadRange, NeoRenderer, call,
};
use std::ffi::c_char;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use std::ptr;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
struct Inputs<'a> {
    draw: guest_mesh_color::Draw<'a>,
    textures: Vec<ImageSource<'a>>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
unsafe fn input<'a>(
    request: *const NeoGuestMeshColorRequest,
    side: Option<u32>,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestMeshColorTexture,
    texture_count: usize,
) -> Result<Inputs<'a>, Failure> {
    let invalid = |message: &str| (INVALID_ARGUMENT, message.into());
    if request.is_null() || !request.is_aligned() {
        return Err(invalid("invalid mesh color request"));
    }
    let size = unsafe { ptr::addr_of!((*request).mesh.struct_size).read() };
    if (size as usize) < size_of::<NeoGuestMeshColorRequest>() {
        return Err(invalid("mesh color request is too small"));
    }
    if gs.is_null()
        || !gs.is_aligned()
        || gs_dwords != 536
        || ps.is_null()
        || !ps.is_aligned()
        || ps_dwords != 772
        || ranges.is_null()
        || !ranges.is_aligned()
        || !(1..=64).contains(&range_count)
        || textures.is_null()
        || !textures.is_aligned()
        || !(1..=guest_mesh_color::MAX_VIEWS).contains(&texture_count)
    {
        return Err(invalid("invalid mesh color shader or resource inputs"));
    }
    let request = unsafe { request.read() };
    let gs = unsafe { std::slice::from_raw_parts(gs, gs_dwords) };
    let ps = unsafe { std::slice::from_raw_parts(ps, ps_dwords) };
    let ranges = unsafe { borrow_guest_ranges(std::slice::from_raw_parts(ranges, range_count))? };
    let draw = match side {
        Some(side) => guest_mesh_color::validate_for_side(&request, side, gs, ps, &ranges)?,
        None => guest_mesh_color::validate(&request, gs, ps, &ranges)?,
    };
    let mut image_sources = Vec::with_capacity(texture_count);
    for input in unsafe { std::slice::from_raw_parts(textures, texture_count) } {
        let kind = match input.kind {
            1 => ImageSourceKind::GuestTiled,
            2 => ImageSourceKind::ResolvedRgba8,
            _ => return Err(invalid("unsupported mesh color texture source")),
        };
        if !(1..=64 * 1024 * 1024).contains(&input.source.size) {
            return Err(invalid("invalid mesh color texture length"));
        }
        image_sources.push(ImageSource {
            slot: input.slot,
            kind,
            guest_va: input.source.address,
            byte_count: input.source.size,
            bytes: (!input.source.bytes.is_null()).then(|| unsafe {
                std::slice::from_raw_parts(input.source.bytes, input.source.size)
            }),
        });
    }
    Ok(Inputs {
        draw,
        textures: image_sources,
    })
}

/// # Safety
/// All captured ranges and nonnull image data must be continuously readable.
/// The error buffer must be writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_mesh_color(
    request: *const NeoGuestMeshColorRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestMeshColorTexture,
    texture_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        validate(
            request,
            None,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            textures,
            texture_count,
            error,
            error_cap,
        )
    }
}

/// # Safety
/// The same requirements as `neo_renderer_validate_guest_mesh_color` apply.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_mesh_color_for_side(
    request: *const NeoGuestMeshColorRequest,
    side: u32,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestMeshColorTexture,
    texture_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        validate(
            request,
            Some(side),
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            textures,
            texture_count,
            error,
            error_cap,
        )
    }
}

unsafe fn validate(
    request: *const NeoGuestMeshColorRequest,
    side: Option<u32>,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestMeshColorTexture,
    texture_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let inputs = unsafe {
                input(
                    request,
                    side,
                    gs,
                    gs_dwords,
                    ps,
                    ps_dwords,
                    ranges,
                    range_count,
                    textures,
                    texture_count,
                )?
            };
            inputs.draw.validate_sources(&inputs.textures)
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        Err((UNAVAILABLE, "Neo requires Linux on x86-64".into()))
    })
}

/// # Safety
/// The renderer must be live and serialized. All inputs and error buffers must
/// follow the same rules as validation, and RGBA must be writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_mesh_color(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestMeshColorRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestMeshColorTexture,
    texture_count: usize,
    rgba: *mut u8,
    rgba_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        execute(
            renderer,
            request,
            None,
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            textures,
            texture_count,
            rgba,
            rgba_size,
            error,
            error_cap,
        )
    }
}

/// # Safety
/// The same requirements as `neo_renderer_execute_guest_mesh_color` apply.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_mesh_color_for_side(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestMeshColorRequest,
    side: u32,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestMeshColorTexture,
    texture_count: usize,
    rgba: *mut u8,
    rgba_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        execute(
            renderer,
            request,
            Some(side),
            gs,
            gs_dwords,
            ps,
            ps_dwords,
            ranges,
            range_count,
            textures,
            texture_count,
            rgba,
            rgba_size,
            error,
            error_cap,
        )
    }
}

unsafe fn execute(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestMeshColorRequest,
    side: Option<u32>,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestMeshColorTexture,
    texture_count: usize,
    rgba: *mut u8,
    rgba_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            if renderer.is_null() || !renderer.is_aligned() || rgba.is_null() {
                return Err((
                    INVALID_ARGUMENT,
                    "invalid mesh color renderer or RGBA8 attachment".into(),
                ));
            }
            let inputs = unsafe {
                input(
                    request,
                    side,
                    gs,
                    gs_dwords,
                    ps,
                    ps_dwords,
                    ranges,
                    range_count,
                    textures,
                    texture_count,
                )?
            };
            if rgba_size != inputs.draw.color_bytes() {
                return Err((
                    INVALID_ARGUMENT,
                    "invalid mesh color RGBA8 attachment size".into(),
                ));
            }
            let device = unsafe { &*renderer }.platform.device();
            let previous = unsafe { std::slice::from_raw_parts(rgba, rgba_size) };
            let image = inputs
                .draw
                .execute_sources(device, &inputs.textures, previous)?;
            if image.len() != rgba_size {
                return Err((INTERNAL_ERROR, "incomplete mesh color readback".into()));
            }
            unsafe { ptr::copy_nonoverlapping(image.as_ptr(), rgba, rgba_size) };
            Ok(())
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        Err((UNAVAILABLE, "Neo requires Linux on x86-64".into()))
    })
}
