use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_image_ops_abi::{
    NeoGuestImageOpRequest, overlaps_output, read_arguments, read_span,
};
use crate::{
    Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestReadRange, NeoRenderer, call,
};
use neo_amd::hw::{
    guest_atlas_bc1 as atlas,
    guest_block_encode::{
        self, BC1_SHADER_BYTES, BC1_SRT_BYTES, BC7_SHADER_BYTES, Inputs, Request, SHADER_BYTES,
        SRT_BYTES, Views,
    },
    guest_resources::{Access, GuestSpan},
};
use std::{ffi::c_char, ptr};

#[derive(Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct NeoGuestBlockEncodeViews {
    pub source: NeoGuestBufferRange,
    pub source_mip: NeoGuestBufferRange,
    pub source_metadata: NeoGuestBufferRange,
    pub output: NeoGuestBufferRange,
    pub output_mip: NeoGuestBufferRange,
    pub source_level: u32,
    pub source_side: u32,
    pub output_level: u32,
    pub output_side: u32,
}

impl From<Views> for NeoGuestBlockEncodeViews {
    fn from(views: Views) -> Self {
        Self {
            source: views.source.into(),
            source_mip: views.source_mip.into(),
            source_metadata: views.source_metadata.into(),
            output: views.output.into(),
            output_mip: views.output_mip.into(),
            source_level: views.source_level,
            source_side: views.source_side,
            output_level: views.output_level,
            output_side: views.output_side,
        }
    }
}

struct Arguments<'a> {
    request: Request,
    code: Vec<u8>,
    atlas: bool,
    srt: GuestSpan<'a>,
    constants: [GuestSpan<'a>; 2],
    views: Views,
}

unsafe fn read_encode_arguments<'a>(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    constants: *const NeoGuestReadRange,
) -> Result<Arguments<'a>, Failure> {
    if constants.is_null() || !constants.is_aligned() {
        return Err((
            INVALID_ARGUMENT,
            "invalid block-encoder scalar table".into(),
        ));
    }
    let atlas = code_dwords == atlas::SHADER_BYTES / size_of::<u32>();
    let (request, code, srt_bytes) = if atlas {
        let (request, words) =
            unsafe { read_arguments::<{ atlas::SHADER_BYTES }>(request, code, code_dwords)? };
        (request, words.to_vec(), atlas::SRT_BYTES)
    } else if code_dwords == SHADER_BYTES / size_of::<u32>() {
        let (request, words) =
            unsafe { read_arguments::<SHADER_BYTES>(request, code, code_dwords)? };
        (request, words.to_vec(), SRT_BYTES)
    } else if code_dwords == BC7_SHADER_BYTES / size_of::<u32>() {
        let (request, words) =
            unsafe { read_arguments::<BC7_SHADER_BYTES>(request, code, code_dwords)? };
        (request, words.to_vec(), SRT_BYTES)
    } else if code_dwords == BC1_SHADER_BYTES / size_of::<u32>() {
        let (request, words) =
            unsafe { read_arguments::<BC1_SHADER_BYTES>(request, code, code_dwords)? };
        (request, words.to_vec(), BC1_SRT_BYTES)
    } else {
        return Err((
            INVALID_ARGUMENT,
            "unsupported block-encoder program size".into(),
        ));
    };
    let request = Request {
        groups: request.groups,
        threads: request.threads,
        initiator: request.initiator,
        rsrc: [request.rsrc1, request.rsrc2, request.rsrc3],
        user_data: [request.user_data[0], request.user_data[1]],
    };
    let srt = unsafe { read_span(srt, srt_bytes)? };
    let constants = unsafe { [read_span(constants, 4)?, read_span(constants.add(1), 4)?] };
    let validate_layout = if atlas {
        atlas::validate_layout
    } else {
        guest_block_encode::validate_layout
    };
    let views = validate_layout(&request, &code, srt, constants)
        .map_err(|message| (INVALID_ARGUMENT, message))?;
    Ok(Arguments {
        request,
        code,
        atlas,
        srt,
        constants,
        views,
    })
}

/// # Safety
/// The request, code, SRT and two scalar ranges must stay readable. The output
/// and error buffers must be valid, writable, and disjoint from the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_block_encode(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    constants: *const NeoGuestReadRange,
    output: *mut NeoGuestBlockEncodeViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err((
                INVALID_ARGUMENT,
                "invalid block-encoder views output".into(),
            ));
        }
        let args = unsafe { read_encode_arguments(request, code, code_dwords, srt, constants)? };
        unsafe { output.write(args.views.into()) };
        Ok(())
    })
}

/// # Safety
/// The renderer must be valid and calls must be serialized. The request, code,
/// SRT, two scalar ranges and resolved image must be readable. The initialized
/// in/out allocation and error buffer must be writable and disjoint from all
/// other arguments, including the renderer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_block_encode(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    constants: *const NeoGuestReadRange,
    source_rgba8: *const NeoGuestReadRange,
    guest_storage: *mut u8,
    guest_storage_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || guest_storage.is_null() {
            return Err((
                INVALID_ARGUMENT,
                "invalid block-encoder renderer or allocation".into(),
            ));
        }
        let args = unsafe { read_encode_arguments(request, code, code_dwords, srt, constants)? };
        let side = args.views.source_side as usize;
        let source = unsafe { read_span(source_rgba8, side * side * 4)? };
        if source.guest_va != args.views.source_mip.start
            || guest_storage_size as u64 != args.views.output.end - args.views.output.start
        {
            return Err((
                INVALID_ARGUMENT,
                "block-encoder source or allocation does not match the validated range".into(),
            ));
        }
        for input in [args.srt, args.constants[0], args.constants[1], source] {
            if overlaps_output(input.bytes, guest_storage, guest_storage_size) {
                return Err((
                    INVALID_ARGUMENT,
                    "block-encoder host inputs overlap the output".into(),
                ));
            }
        }
        let device = unsafe { &*renderer }.platform.device();
        let context = device.context().map_err(|message| (GPU_ERROR, message))?;
        let inputs = Inputs {
            srt: args.srt,
            constants: args.constants,
            resolved_source_mip: source,
            output_before: GuestSpan {
                guest_va: args.views.output.start,
                bytes: unsafe { std::slice::from_raw_parts(guest_storage, guest_storage_size) },
                access: Access::ReadOnly,
            },
        };
        let execute = if args.atlas {
            atlas::execute
        } else {
            guest_block_encode::execute
        };
        let result = execute(device, &context, &args.request, &args.code, &inputs)
            .map_err(|message| (GPU_ERROR, message))?;
        if result.views != args.views || result.guest_bytes.len() != guest_storage_size {
            return Err((
                INTERNAL_ERROR,
                "block encoder returned a different layout".into(),
            ));
        }
        unsafe {
            ptr::copy_nonoverlapping(
                result.guest_bytes.as_ptr(),
                guest_storage,
                guest_storage_size,
            )
        };
        Ok(())
    })
}
