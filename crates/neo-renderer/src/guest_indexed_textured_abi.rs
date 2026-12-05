use crate::guest_indexed_abi::read_request;
use crate::guest_indexed_textured::{self, Inputs};
use crate::guest_lut_abi::read_range;
use crate::{
    Failure, INVALID_ARGUMENT, NeoGuestIndexedRequest,
    NeoGuestIndexedTextureInputs, NeoGuestReadRange, NeoRenderer, borrow_guest_ranges, call,
};
use std::ffi::c_char;
use std::ptr;

struct Arguments<'a> {
    request: NeoGuestIndexedRequest,
    gs: &'a [u32],
    ps: &'a [u32],
    inputs: Inputs<'a>,
}

unsafe fn arguments<'a>(
    request: *const NeoGuestIndexedRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    texture: *const NeoGuestIndexedTextureInputs,
) -> Result<Arguments<'a>, Failure> {
    let request = unsafe { read_request(request)? };
    let invalid = |message: &str| (INVALID_ARGUMENT, message.into());
    if gs.is_null()
        || !gs.is_aligned()
        || gs_dwords != 112
        || ps.is_null()
        || !ps.is_aligned()
        || ps_dwords != 32
        || ranges.is_null()
        || !ranges.is_aligned()
        || !(1..=64).contains(&range_count)
        || texture.is_null()
        || !texture.is_aligned()
    {
        return Err(invalid(
            "invalid textured indexed shader or resource inputs",
        ));
    }
    let size = unsafe { ptr::addr_of!((*texture).struct_size).read() };
    if (size as usize) < size_of::<NeoGuestIndexedTextureInputs>() {
        return Err(invalid("textured indexed input table is too small"));
    }
    let texture = unsafe { &*texture };
    let ranges = unsafe { std::slice::from_raw_parts(ranges, range_count) };
    Ok(Arguments {
        request,
        gs: unsafe { std::slice::from_raw_parts(gs, gs_dwords) },
        ps: unsafe { std::slice::from_raw_parts(ps, ps_dwords) },
        inputs: Inputs {
            snapshots: unsafe { borrow_guest_ranges(ranges)? },
            ps_global: texture.ps_global,
            sampler_index: texture.sampler_index,
            texture: unsafe { read_range(&texture.texture, 64 * 1024 * 1024)? },
        },
    })
}

/// # Safety
/// Input tables, code and memory ranges must be initialized, valid and readable.
/// The optional error buffer must be writable and disjoint from all inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_indexed_textured(
    request: *const NeoGuestIndexedRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    texture: *const NeoGuestIndexedTextureInputs,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        let args = unsafe {
            arguments(
                request,
                gs,
                gs_dwords,
                ps,
                ps_dwords,
                ranges,
                range_count,
                texture,
            )?
        };
        guest_indexed_textured::validate(&args.request, args.gs, args.ps, &args.inputs).map(|_| ())
    })
}

/// # Safety
/// The renderer must be live and serialized. Shader, resource and image buffers
/// must remain valid, initialized and disjoint throughout the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_indexed_textured(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestIndexedRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    texture: *const NeoGuestIndexedTextureInputs,
    rgba: *mut u8,
    rgba_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        let args = unsafe {
            arguments(
                request,
                gs,
                gs_dwords,
                ps,
                ps_dwords,
                ranges,
                range_count,
                texture,
            )?
        };
        let pixels = args.request.width as usize * args.request.height as usize * 4;
        if renderer.is_null() || !renderer.is_aligned() || rgba.is_null() || rgba_size < pixels {
            return Err((
                INVALID_ARGUMENT,
                "invalid textured indexed renderer or image".into(),
            ));
        }
        // Reads guest snapshots only, so it may follow unfinished draws.
        unsafe { &*renderer }.platform.deferring_draw(false, |device| {
            let image = unsafe { std::slice::from_raw_parts_mut(rgba, pixels) };
            guest_indexed_textured::execute(
                device,
                &args.request,
                args.gs,
                args.ps,
                &args.inputs,
                image,
            )
        })
    })
}
