use crate::guest_blur::{self, Draw, GS_DWORDS, PS_DWORDS};
use crate::guest_downsample_abi::NeoGuestMipView;
use crate::{
    Failure, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestReadRange, NeoRenderer, borrow_guest_ranges,
    call,
};
use std::{ffi::c_char, ptr};

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestBlurRequest {
    pub struct_size: u32,
    pub reserved: u32,
    pub ps_srt: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct NeoGuestBlurInput {
    pub color_allocation: u64,
    pub metadata_allocation: u64,
    pub mip: NeoGuestMipView,
}

unsafe fn prepare<'a>(
    request: *const NeoGuestBlurRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
) -> Result<Draw<'a>, Failure> {
    if request.is_null() || !request.is_aligned() {
        return Err((INVALID_ARGUMENT, "invalid guest blur request".into()));
    }
    let size = unsafe { ptr::addr_of!((*request).struct_size).read() };
    if (size as usize) < size_of::<NeoGuestBlurRequest>() {
        return Err((INVALID_ARGUMENT, "guest blur request is too small".into()));
    }
    let request = unsafe { request.read() };
    if request.reserved != 0
        || gs.is_null()
        || !gs.is_aligned()
        || gs_dwords != GS_DWORDS
        || ps.is_null()
        || !ps.is_aligned()
        || ps_dwords != PS_DWORDS
        || ranges.is_null()
        || !ranges.is_aligned()
        || !(1..=64).contains(&range_count)
    {
        return Err((
            INVALID_ARGUMENT,
            "invalid guest blur shader or resource arguments".into(),
        ));
    }
    let gs = unsafe { std::slice::from_raw_parts(gs, gs_dwords) };
    let ps = unsafe { std::slice::from_raw_parts(ps, ps_dwords) };
    let snapshots =
        unsafe { borrow_guest_ranges(std::slice::from_raw_parts(ranges, range_count))? };
    guest_blur::validate(&request, gs, ps, &snapshots)
}

/// # Safety
/// The request, shader, range and texture inputs must be fully readable.
/// Output and error pointers must be writable and disjoint from all inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_blur(
    request: *const NeoGuestBlurRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    input: *mut NeoGuestBlurInput,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if input.is_null() || !input.is_aligned() {
            return Err((INVALID_ARGUMENT, "invalid guest blur input output".into()));
        }
        let draw = unsafe { prepare(request, gs, gs_dwords, ps, ps_dwords, ranges, range_count)? };
        unsafe { input.write(draw.input) };
        Ok(())
    })
}

/// # Safety
/// Renderer calls must be serialized. Inputs must follow the validation
/// contract. Output RGBA8 must be initialized, writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_blur(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestBlurRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    source_rgba8: *const NeoGuestReadRange,
    rgba8: *mut u8,
    rgba8_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || source_rgba8.is_null()
            || !source_rgba8.is_aligned()
            || rgba8.is_null()
        {
            return Err((
                INVALID_ARGUMENT,
                "invalid guest blur renderer or RGBA8 planes".into(),
            ));
        }
        let draw = unsafe { prepare(request, gs, gs_dwords, ps, ps_dwords, ranges, range_count)? };
        let rgba_bytes = draw.rgba_bytes();
        let source = unsafe { &*source_rgba8 };
        if source.address != draw.input.mip.data.address
            || source.size != rgba_bytes
            || rgba8_size != rgba_bytes
            || source.bytes.is_null()
        {
            return Err((
                INVALID_ARGUMENT,
                "guest blur RGBA8 planes do not match the checked mip".into(),
            ));
        }
        let device = unsafe { &*renderer }.platform.device();
        let previous = unsafe { std::slice::from_raw_parts(rgba8, rgba8_size) };
        let source = unsafe { std::slice::from_raw_parts(source.bytes, source.size) };
        let output = draw.execute(device, source, previous)?;
        if output.len() != rgba8_size {
            return Err((INTERNAL_ERROR, "incomplete guest blur readback".into()));
        }
        unsafe { ptr::copy_nonoverlapping(output.as_ptr(), rgba8, rgba8_size) };
        Ok(())
    })
}
