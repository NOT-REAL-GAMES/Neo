#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
use crate::UNAVAILABLE;
use crate::{
    Failure, GUEST_DRAW_MAX_DIMENSION, INVALID_ARGUMENT, NeoGuestIndexedRequest, NeoGuestReadRange,
    NeoRenderer, borrow_guest_ranges, call,
};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::guest_indexed;
use std::ffi::c_char;
use std::ptr;

struct Input<'a> {
    request: NeoGuestIndexedRequest,
    gs: &'a [u32],
    ps: &'a [u32],
    snapshots: Vec<(u64, &'a [u8])>,
}

pub(super) unsafe fn read_request(
    request: *const NeoGuestIndexedRequest,
) -> Result<NeoGuestIndexedRequest, Failure> {
    if request.is_null() || !request.is_aligned() {
        return Err((INVALID_ARGUMENT, "invalid indexed draw request".into()));
    }
    let struct_size = unsafe { ptr::addr_of!((*request).struct_size).read() };
    if (struct_size as usize) < size_of::<NeoGuestIndexedRequest>() {
        return Err((INVALID_ARGUMENT, "indexed draw request is too small".into()));
    }
    let request = unsafe { request.read() };
    if !(1..=GUEST_DRAW_MAX_DIMENSION).contains(&request.width)
        || !(1..=GUEST_DRAW_MAX_DIMENSION).contains(&request.height)
        || request.reserved != 0
    {
        return Err((
            INVALID_ARGUMENT,
            "invalid indexed draw target or flags".into(),
        ));
    }
    Ok(request)
}

unsafe fn input<'a>(
    request: *const NeoGuestIndexedRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
) -> Result<Input<'a>, Failure> {
    let request = unsafe { read_request(request)? };
    if gs.is_null()
        || !gs.is_aligned()
        || !matches!(gs_dwords, 140 | 148 | 156 | 172)
        || ps.is_null()
        || !ps.is_aligned()
        || !matches!(ps_dwords, 32 | 64)
        || ranges.is_null()
        || !ranges.is_aligned()
        || !(1..=64).contains(&range_count)
    {
        return Err((
            INVALID_ARGUMENT,
            "invalid indexed draw shader or resources".into(),
        ));
    }
    let ranges = unsafe { std::slice::from_raw_parts(ranges, range_count) };
    Ok(Input {
        request,
        gs: unsafe { std::slice::from_raw_parts(gs, gs_dwords) },
        ps: unsafe { std::slice::from_raw_parts(ps, ps_dwords) },
        snapshots: unsafe { borrow_guest_ranges(ranges)? },
    })
}

/// # Safety
/// All input pointers and captured ranges must be initialized and readable.
/// If supplied, the error buffer must be disjoint and writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_indexed(
    request: *const NeoGuestIndexedRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        let inputs = unsafe { input(request, gs, gs_dwords, ps, ps_dwords, ranges, range_count)? };
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            guest_indexed::validate(&inputs.request, inputs.gs, inputs.ps, &inputs.snapshots)
                .map(|_| ())
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            let _ = inputs;
            Err((UNAVAILABLE, "Neo requires Linux on x86-64".into()))
        }
    })
}

/// # Safety
/// The handle must be valid and serialized. Shader, resource and image buffers
/// must remain valid, initialized and disjoint throughout the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_indexed(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestIndexedRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    rgba: *mut u8,
    rgba_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        let inputs = unsafe { input(request, gs, gs_dwords, ps, ps_dwords, ranges, range_count)? };
        let pixels = inputs.request.width as usize * inputs.request.height as usize * 4;
        if renderer.is_null() || !renderer.is_aligned() || rgba.is_null() || rgba_size < pixels {
            return Err((
                INVALID_ARGUMENT,
                "invalid indexed draw renderer or image".into(),
            ));
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            // Reads guest snapshots only, so it may follow unfinished draws.
            unsafe { &*renderer }.platform.deferring_draw(false, |device| {
                let image = unsafe { std::slice::from_raw_parts_mut(rgba, pixels) };
                guest_indexed::execute(
                    device,
                    &inputs.request,
                    inputs.gs,
                    inputs.ps,
                    &inputs.snapshots,
                    image,
                )
            })
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        Err((UNAVAILABLE, "Neo requires Linux on x86-64".into()))
    })
}
