#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
use crate::UNAVAILABLE;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::{
    Failure, GUEST_DRAW_MAX_DIMENSION, INTERNAL_ERROR, INVALID_ARGUMENT, borrow_guest_ranges,
    guest_strip::{self, StripTexture},
};
use crate::{NeoGuestReadRange, NeoGuestStripRequest, NeoGuestStripTexture, NeoRenderer, call};
use std::ffi::c_char;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use std::ptr;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
struct Input<'a> {
    request: NeoGuestStripRequest,
    gs: &'a [u32],
    ps: &'a [u32],
    snapshots: Vec<(u64, &'a [u8])>,
    textures: Vec<StripTexture<'a>>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
unsafe fn input<'a>(
    request: *const NeoGuestStripRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestStripTexture,
    texture_count: usize,
) -> Result<Input<'a>, Failure> {
    if request.is_null() || !request.is_aligned() {
        return Err((INVALID_ARGUMENT, "invalid strip request".into()));
    }
    let size = unsafe { ptr::addr_of!((*request).struct_size).read() };
    if (size as usize) < size_of::<NeoGuestStripRequest>() {
        return Err((INVALID_ARGUMENT, "strip request is too small".into()));
    }
    let request = unsafe { request.read() };
    if !(1..=GUEST_DRAW_MAX_DIMENSION).contains(&request.width)
        || !(1..=GUEST_DRAW_MAX_DIMENSION).contains(&request.height)
        || request.reserved != 0
        || gs.is_null()
        || !gs.is_aligned()
        || !matches!(gs_dwords, 168 | 176)
        || ps.is_null()
        || !ps.is_aligned()
        || !matches!(ps_dwords, 96 | 112)
        || ranges.is_null()
        || !ranges.is_aligned()
        || !(1..=64).contains(&range_count)
        || textures.is_null()
        || !textures.is_aligned()
        || !matches!(texture_count, 1 | 3)
    {
        return Err((
            INVALID_ARGUMENT,
            "invalid strip shader or resource inputs".into(),
        ));
    }
    let ranges = unsafe { std::slice::from_raw_parts(ranges, range_count) };
    let sources = unsafe { std::slice::from_raw_parts(textures, texture_count) };
    let mut textures = Vec::with_capacity(texture_count);
    for source in sources {
        if source.reserved != 0 || !(1..=64 * 1024 * 1024).contains(&source.size) {
            return Err((
                INVALID_ARGUMENT,
                "invalid strip texture byte count or flags".into(),
            ));
        }
        textures.push(StripTexture {
            kind: source.kind,
            width: source.width,
            height: source.height,
            address: source.address,
            size: source.size,
            bytes: (!source.bytes.is_null())
                .then(|| unsafe { std::slice::from_raw_parts(source.bytes, source.size) }),
        });
    }
    Ok(Input {
        request,
        gs: unsafe { std::slice::from_raw_parts(gs, gs_dwords) },
        ps: unsafe { std::slice::from_raw_parts(ps, ps_dwords) },
        snapshots: unsafe { borrow_guest_ranges(ranges)? },
        textures,
    })
}

/// # Safety
/// All input tables and ranges must be initialized and continuously readable.
/// The optional error buffer must be writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_strip(
    request: *const NeoGuestStripRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestStripTexture,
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
            guest_strip::validate(
                &inputs.request,
                inputs.gs,
                inputs.ps,
                &inputs.snapshots,
                &inputs.textures,
            )
            .map(|_| ())
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        Err((UNAVAILABLE, "Neo requires Linux on x86-64".into()))
    })
}

/// # Safety
/// The handle must be live and serialized. All shader, input, and image
/// buffers must be valid, initialized, and disjoint from writable outputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_strip(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestStripRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    textures: *const NeoGuestStripTexture,
    texture_count: usize,
    rgba: *mut u8,
    rgba_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let inputs = unsafe {
                input(
                    request,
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
            let pixels = inputs.request.width as usize * inputs.request.height as usize * 4;
            if renderer.is_null() || !renderer.is_aligned() || rgba.is_null() || rgba_size < pixels
            {
                return Err((
                    INVALID_ARGUMENT,
                    "invalid strip renderer or color image".into(),
                ));
            }
            let previous = unsafe { std::slice::from_raw_parts(rgba, pixels) };
            let platform = &unsafe { &*renderer }.platform;
            let sampled: Vec<&[u8]> = inputs
                .textures
                .iter()
                .filter_map(|texture| texture.bytes)
                .collect();
            platform.settle_before_reading(&sampled);
            let image = platform.deferring_draw(false, |device| {
                guest_strip::execute(
                    device,
                    &inputs.request,
                    inputs.gs,
                    inputs.ps,
                    &inputs.snapshots,
                    &inputs.textures,
                    previous,
                )
            })?;
            // `None`: the draw rendered into the caller's pixels directly.
            if let Some(image) = image {
                if image.len() != pixels {
                    return Err((INTERNAL_ERROR, "incomplete strip readback".into()));
                }
                unsafe { ptr::copy_nonoverlapping(image.as_ptr(), rgba, pixels) };
            }
            Ok(())
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        Err((UNAVAILABLE, "Neo requires Linux on x86-64".into()))
    })
}
