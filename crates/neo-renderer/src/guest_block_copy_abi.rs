use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_image_ops_abi::{
    NeoGuestImageOpRequest, overlaps_output, read_arguments, read_span,
};
use crate::{
    Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestReadRange, NeoRenderer, call,
};
use neo_amd::hw::{
    guest_block_copy::{self, Request, View, Views},
    guest_image_copy::{SHADER_BYTES, SRT_BYTES},
    guest_resources::{Access, GuestSpan},
};
use std::{ffi::c_char, ptr};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct NeoGuestBlockMipView {
    pub allocation: NeoGuestBufferRange,
    pub mip: NeoGuestBufferRange,
    pub level: u32,
    pub side: u32,
    pub shared_tail: u32,
    pub reserved: u32,
}

impl From<View> for NeoGuestBlockMipView {
    fn from(view: View) -> Self {
        Self {
            allocation: view.allocation.into(),
            mip: view.mip.into(),
            level: view.level,
            side: view.side,
            shared_tail: u32::from(view.shared_tail),
            reserved: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct NeoGuestBlockCopyViews {
    pub source: NeoGuestBlockMipView,
    pub destination: NeoGuestBlockMipView,
}

struct CopyArguments<'a> {
    request: Request,
    code: [u8; SHADER_BYTES],
    srt: GuestSpan<'a>,
    views: Views,
}

unsafe fn read_copy_arguments<'a>(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
) -> Result<CopyArguments<'a>, Failure> {
    let (request, code) = unsafe { read_arguments::<SHADER_BYTES>(request, code, code_dwords)? };
    let request = request.into();
    let srt = unsafe { read_span(srt, SRT_BYTES)? };
    let views = guest_block_copy::validate(&request, &code, srt)
        .map_err(|message| (INVALID_ARGUMENT, message))?;
    Ok(CopyArguments {
        request,
        code,
        srt,
        views,
    })
}

/// # Safety
/// The request, shader and SRT must remain readable. The output and error
/// buffers must be writable and disjoint from each other and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_block_copy(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    output: *mut NeoGuestBlockCopyViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err((
                INVALID_ARGUMENT,
                "invalid guest block copy views output".into(),
            ));
        }
        let args = unsafe { read_copy_arguments(request, code, code_dwords, srt)? };
        unsafe {
            output.write(NeoGuestBlockCopyViews {
                source: args.views.source.into(),
                destination: args.views.destination.into(),
            })
        };
        Ok(())
    })
}

/// # Safety
/// The renderer must be valid and calls serialized. The inputs must remain
/// readable. The destination must be initialized and writable, and disjoint
/// from the error buffer and inputs. The error buffer must be writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_block_copy(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    source_tiled: *const NeoGuestReadRange,
    destination_tiled: *mut u8,
    destination_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || destination_tiled.is_null() {
            return Err((
                INVALID_ARGUMENT,
                "invalid renderer or guest block copy destination".into(),
            ));
        }
        let args = unsafe { read_copy_arguments(request, code, code_dwords, srt)? };
        let destination = &args.views.destination.mip;
        if destination_bytes as u64 != destination.end - destination.start {
            return Err((
                INVALID_ARGUMENT,
                "invalid guest block copy destination length".into(),
            ));
        }
        let source = &args.views.source.mip;
        let source_tiled =
            unsafe { read_span(source_tiled, (source.end - source.start) as usize)? };
        if source_tiled.guest_va != source.start
            || [source_tiled, args.srt]
                .iter()
                .any(|span| overlaps_output(span.bytes, destination_tiled, destination_bytes))
        {
            return Err((
                INVALID_ARGUMENT,
                "invalid source address or overlapping block copy buffers".into(),
            ));
        }
        let previous = GuestSpan {
            guest_va: destination.start,
            bytes: unsafe { std::slice::from_raw_parts(destination_tiled, destination_bytes) },
            access: Access::ReadOnly,
        };
        let device = unsafe { &*renderer }.platform.device();
        let result = guest_block_copy::execute(
            device,
            &args.request,
            &args.code,
            args.srt,
            source_tiled,
            previous,
        )
        .map_err(|message| (GPU_ERROR, message))?;
        if result.destination != args.views.destination
            || result.guest_bytes.len() != destination_bytes
        {
            return Err((
                INTERNAL_ERROR,
                "guest block copy destination layout mismatch".into(),
            ));
        }
        unsafe {
            ptr::copy_nonoverlapping(
                result.guest_bytes.as_ptr(),
                destination_tiled,
                destination_bytes,
            )
        };
        Ok(())
    })
}
