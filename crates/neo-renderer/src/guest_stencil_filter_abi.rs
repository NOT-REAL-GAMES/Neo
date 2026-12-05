use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_image_ops_abi::{
    NeoGuestImageCopyView, NeoGuestImageOpRequest, overlaps_output, read_arguments, read_span,
};
use crate::{
    Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestReadRange, NeoRenderer, call,
};
use neo_amd::hw::{
    guest_resources::{Access, GuestSpan},
    guest_stencil_filter::{self, Inputs, Request, SHADER_BYTES, SRT_BYTES, Views},
};
use std::{ffi::c_char, ptr};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct NeoGuestStencilFilterRanges {
    pub stencil: NeoGuestBufferRange,
    pub color: NeoGuestImageCopyView,
}

impl From<Views> for NeoGuestStencilFilterRanges {
    fn from(views: Views) -> Self {
        Self {
            stencil: views.stencil.into(),
            color: NeoGuestImageCopyView {
                allocation: views.color.allocation.into(),
                mip: views.color.mip.into(),
                metadata: views.color.metadata.into(),
                mip_metadata: views.color.mip_metadata.into(),
            },
        }
    }
}

struct FilterArguments<'a> {
    request: Request,
    code: [u8; SHADER_BYTES],
    srt: GuestSpan<'a>,
    width: GuestSpan<'a>,
    bit: GuestSpan<'a>,
    views: Views,
}

unsafe fn read_filter_arguments<'a>(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    width: *const NeoGuestReadRange,
    bit: *const NeoGuestReadRange,
) -> Result<FilterArguments<'a>, Failure> {
    let (request, code) = unsafe { read_arguments::<SHADER_BYTES>(request, code, code_dwords)? };
    let request = Request {
        groups: request.groups,
        threads: request.threads,
        initiator: request.initiator,
        rsrc1: request.rsrc1,
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        user_data: std::array::from_fn(|i| request.user_data[i]),
    };
    let srt = unsafe { read_span(srt, SRT_BYTES)? };
    let width = unsafe { read_span(width, size_of::<u32>())? };
    let bit = unsafe { read_span(bit, size_of::<u32>())? };
    let views = guest_stencil_filter::validate(&request, &code, srt, width, bit)
        .map_err(|message| (INVALID_ARGUMENT, message))?;
    Ok(FilterArguments {
        request,
        code,
        srt,
        width,
        bit,
        views,
    })
}

/// # Safety
/// The request, shader and spans must stay readable. The output and error
/// buffers must be writable and disjoint from each other and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_stencil_filter(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    width: *const NeoGuestReadRange,
    bit: *const NeoGuestReadRange,
    output: *mut NeoGuestStencilFilterRanges,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err((
                INVALID_ARGUMENT,
                "invalid guest stencil filter ranges output".into(),
            ));
        }
        let args = unsafe { read_filter_arguments(request, code, code_dwords, srt, width, bit)? };
        unsafe { output.write(args.views.into()) };
        Ok(())
    })
}

/// # Safety
/// The renderer must be valid and calls serialized. All inputs must be readable
/// and stable. RGBA8 must be initialized, writable, and disjoint from the error
/// buffer and input spans. The error buffer must be writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_stencil_filter(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    width: *const NeoGuestReadRange,
    bit: *const NeoGuestReadRange,
    stencil_tiled: *const NeoGuestReadRange,
    rgba8: *mut u8,
    rgba8_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || rgba8.is_null() {
            return Err((
                INVALID_ARGUMENT,
                "invalid renderer or guest stencil filter color buffer".into(),
            ));
        }
        let args = unsafe { read_filter_arguments(request, code, code_dwords, srt, width, bit)? };
        let color_bytes = args.views.color.mip.end - args.views.color.mip.start;
        if rgba8_size as u64 != color_bytes {
            return Err((
                INVALID_ARGUMENT,
                "invalid guest stencil filter color length".into(),
            ));
        }
        let stencil_bytes = (args.views.stencil.end - args.views.stencil.start) as usize;
        let stencil = unsafe { read_span(stencil_tiled, stencil_bytes)? };
        if stencil.guest_va != args.views.stencil.start
            || [stencil, args.srt, args.width, args.bit]
                .iter()
                .any(|span| overlaps_output(span.bytes, rgba8, rgba8_size))
        {
            return Err((
                INVALID_ARGUMENT,
                "invalid stencil address or overlapping stencil filter buffers".into(),
            ));
        }
        let device = unsafe { &*renderer }.platform.device();
        let inputs = Inputs {
            srt: args.srt,
            width: args.width,
            bit: args.bit,
            stencil_tiled: stencil,
            rgba8_before: GuestSpan {
                guest_va: args.views.color.mip.start,
                bytes: unsafe { std::slice::from_raw_parts(rgba8, rgba8_size) },
                access: Access::ReadOnly,
            },
        };
        let result = guest_stencil_filter::execute(device, &args.request, &args.code, &inputs)
            .map_err(|message| (GPU_ERROR, message))?;
        if result.color != args.views.color || result.rgba8.len() != rgba8_size {
            return Err((
                INTERNAL_ERROR,
                "guest stencil filter color output layout mismatch".into(),
            ));
        }
        unsafe { ptr::copy_nonoverlapping(result.rgba8.as_ptr(), rgba8, rgba8_size) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the existing private 518ff28dca96ef44 capture"]
    fn captured_ranges_survive_the_c_boundary_and_wrong_scalar_address_is_rejected() {
        let root = std::path::PathBuf::from(
            std::env::var_os("AMD_DIRECT_STENCIL_FILTER_CAPTURE").unwrap(),
        );
        let read = |file| std::fs::read(root.join(file)).unwrap();
        let code: Vec<_> = read("CS_518ff28dca96ef44.bin")
            .chunks_exact(4)
            .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        let srt = read("cs-srt.bin");
        let width = read("cs-constant-0010-0014.bin");
        let bit = read("cs-constant-0074-0078.bin");
        let range = |address, bytes: &[u8]| NeoGuestReadRange {
            address,
            bytes: bytes.as_ptr(),
            size: bytes.len(),
        };
        let srt = range(0x10_4bf3_f518, &srt);
        let width = range(0x10_4bf3_f5f0, &width);
        let mut bit = range(0x10_4bf3_f654, &bit);
        let mut user_data = [0; 12];
        user_data[2] = srt.address as u32;
        user_data[3] = (srt.address >> 32) as u32;
        let request = NeoGuestImageOpRequest {
            struct_size: size_of::<NeoGuestImageOpRequest>() as u32,
            groups: guest_stencil_filter::GROUPS,
            threads: guest_stencil_filter::THREADS,
            initiator: guest_stencil_filter::INITIATOR,
            rsrc1: guest_stencil_filter::RSRC1,
            rsrc2: guest_stencil_filter::RSRC2,
            rsrc3: guest_stencil_filter::RSRC3,
            user_data,
        };
        let validate = |bit, result| unsafe {
            neo_renderer_validate_guest_stencil_filter(
                &request,
                code.as_ptr(),
                code.len(),
                &srt,
                &width,
                bit,
                result,
                ptr::null_mut(),
                0,
            )
        };
        let mut output = NeoGuestStencilFilterRanges::default();
        assert_eq!(validate(&bit, &mut output), crate::OK);
        assert_eq!(output.stencil, (0xfb_ca5b_0000..0xfb_ca9b_0000).into());
        assert_eq!(output.color.mip, (0xfb_d70d_0000..0xfb_d80d_0000).into());
        assert_eq!(
            output.color.mip_metadata,
            (0xfb_d80d_8000..0xfb_d80e_8000).into()
        );
        let valid_output = output;
        bit.address += 4;
        assert_eq!(validate(&bit, &mut output), INVALID_ARGUMENT);
        assert_eq!(output, valid_output);
    }
}
