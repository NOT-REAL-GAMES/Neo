use crate::guest_image_ops_abi::{
    NeoGuestImageOpRequest, read_arguments as read_image_arguments, read_span,
};
use crate::guest_rectangle::invalid;
use crate::{
    Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestDccInitRequest,
    NeoGuestReadRange, NeoRenderer, call,
};
use neo_amd::hw::{
    guest_buffer_fill, guest_dcc::Request, guest_depth_prefix_init, guest_hdr_rect_args,
    guest_htile, guest_sparse_clear,
};
use std::ffi::c_char;
use std::ops::Range;
use std::ptr;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct NeoGuestBufferRange {
    pub address: u64,
    pub bytes: u64,
}

impl From<Range<u64>> for NeoGuestBufferRange {
    fn from(range: Range<u64>) -> Self {
        Self {
            address: range.start,
            bytes: range.end - range.start,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct NeoGuestSparseClearOutput {
    pub guest_va: u64,
    pub stride_bytes: u32,
    pub count: u32,
    pub value: u32,
}

unsafe fn read_arguments<const SHADER_BYTES: usize>(
    request: *const NeoGuestDccInitRequest,
    code: *const u32,
    code_dwords: usize,
) -> Result<(Request, [u8; SHADER_BYTES]), Failure> {
    if request.is_null() || !request.is_aligned() || code.is_null() || !code.is_aligned() {
        return Err((
            INVALID_ARGUMENT,
            "invalid guest buffer request or code pointer".into(),
        ));
    }
    let struct_size = unsafe { ptr::addr_of!((*request).struct_size).read() } as usize;
    if struct_size < size_of::<NeoGuestDccInitRequest>() || code_dwords != SHADER_BYTES / 4 {
        return Err((
            INVALID_ARGUMENT,
            "invalid guest buffer request or code size".into(),
        ));
    }
    let request = unsafe { request.read() };
    let bytes = unsafe { code.cast::<[u8; SHADER_BYTES]>().read() };
    Ok((
        Request {
            dimensions: request.groups,
            threads: request.threads,
            initiator: request.initiator,
            rsrc1: request.rsrc1,
            rsrc2: request.rsrc2,
            rsrc3: request.rsrc3,
            user_data: request.user_data,
        },
        bytes,
    ))
}

unsafe fn validate_range<const SHADER_BYTES: usize>(
    request: *const NeoGuestDccInitRequest,
    code: *const u32,
    code_dwords: usize,
    output: *mut NeoGuestBufferRange,
    validate: impl FnOnce(&Request, &[u8]) -> Result<Range<u64>, String>,
) -> Result<(), Failure> {
    if output.is_null() || !output.is_aligned() {
        return Err((INVALID_ARGUMENT, "invalid guest buffer range output".into()));
    }
    let (request, code) = unsafe { read_arguments::<SHADER_BYTES>(request, code, code_dwords)? };
    let range = validate(&request, &code).map_err(|message| (INVALID_ARGUMENT, message))?;
    unsafe { output.write(range.into()) };
    Ok(())
}

/// # Safety
/// The request and code must be readable and stable. Output and error must be
/// writable and disjoint from each other and from the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_htile_update(
    request: *const NeoGuestDccInitRequest,
    code: *const u32,
    code_dwords: usize,
    output: *mut NeoGuestBufferRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || unsafe {
        validate_range::<{ guest_htile::SHADER_BYTES }>(
            request,
            code,
            code_dwords,
            output,
            guest_htile::validate,
        )
    })
}

/// # Safety
/// The handle must be valid and calls serialized. The request and code must be
/// readable and stable. Storage must be initialized, writable, and disjoint
/// from all other arguments, including the handle and error buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_htile_update(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestDccInitRequest,
    code: *const u32,
    code_dwords: usize,
    storage: *mut u8,
    storage_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || storage.is_null() {
            return Err((
                INVALID_ARGUMENT,
                "invalid renderer or HTILE snapshot".into(),
            ));
        }
        let (request, code) =
            unsafe { read_arguments::<{ guest_htile::SHADER_BYTES }>(request, code, code_dwords)? };
        let range = guest_htile::validate(&request, &code)
            .map_err(|message| (INVALID_ARGUMENT, message))?;
        if storage_bytes as u64 != range.end - range.start {
            return Err((INVALID_ARGUMENT, "incorrect HTILE snapshot size".into()));
        }
        let device = unsafe { &*renderer }.platform.device();
        let initial = unsafe { std::slice::from_raw_parts(storage, storage_bytes) };
        let result = guest_htile::execute(device, &request, &code, initial)
            .map_err(|message| (GPU_ERROR, message))?;
        if result.guest_va != range.start || result.guest_bytes.len() != storage_bytes {
            return Err((INTERNAL_ERROR, "guest HTILE output layout mismatch".into()));
        }
        unsafe { ptr::copy_nonoverlapping(result.guest_bytes.as_ptr(), storage, storage_bytes) };
        Ok(())
    })
}

/// # Safety
/// The request and code must be readable and stable. Output and error must be
/// writable and disjoint from each other and from the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_sparse_clear(
    request: *const NeoGuestDccInitRequest,
    code: *const u32,
    code_dwords: usize,
    output: *mut NeoGuestBufferRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || unsafe {
        validate_range::<{ guest_sparse_clear::SHADER_BYTES }>(
            request,
            code,
            code_dwords,
            output,
            guest_sparse_clear::validate,
        )
    })
}

/// # Safety
/// The handle must be valid and calls serialized. The request and code must be
/// readable and stable. Output and error must be writable and disjoint from
/// each other and from the inputs and the handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_sparse_clear(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestDccInitRequest,
    code: *const u32,
    code_dwords: usize,
    output: *mut NeoGuestSparseClearOutput,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || output.is_null() || !output.is_aligned()
        {
            return Err((
                INVALID_ARGUMENT,
                "invalid renderer or sparse buffer clear output".into(),
            ));
        }
        let (request, code) = unsafe {
            read_arguments::<{ guest_sparse_clear::SHADER_BYTES }>(request, code, code_dwords)?
        };
        let range = guest_sparse_clear::validate(&request, &code)
            .map_err(|message| (INVALID_ARGUMENT, message))?;
        let device = unsafe { &*renderer }.platform.device();
        let result = guest_sparse_clear::execute(device, &request, &code)
            .map_err(|message| (GPU_ERROR, message))?;
        if result.guest_va != range.start
            || result.stride_bytes != guest_sparse_clear::STRIDE_BYTES
            || result.count != request.user_data[2]
            || result.value != request.user_data[4]
        {
            return Err((
                INTERNAL_ERROR,
                "guest sparse buffer clear output layout mismatch".into(),
            ));
        }
        unsafe {
            output.write(NeoGuestSparseClearOutput {
                guest_va: result.guest_va,
                stride_bytes: result.stride_bytes,
                count: result.count,
                value: result.value,
            })
        };
        Ok(())
    })
}

/// # Safety
/// The request and code must be readable and stable. Both outputs and error must
/// be writable and disjoint from each other and all input arguments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_buffer_fill(
    request: *const NeoGuestDccInitRequest,
    code: *const u32,
    code_dwords: usize,
    source: *mut NeoGuestBufferRange,
    destination: *mut NeoGuestBufferRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if source.is_null()
            || !source.is_aligned()
            || destination.is_null()
            || !destination.is_aligned()
            || source.addr().abs_diff(destination.addr()) < size_of::<NeoGuestBufferRange>()
        {
            return Err(invalid("invalid buffer fill range outputs"));
        }
        let (request, code) = unsafe {
            read_arguments::<{ guest_buffer_fill::SHADER_BYTES }>(request, code, code_dwords)?
        };
        let views = guest_buffer_fill::validate(&request, &code).map_err(|err| invalid(&err))?;
        unsafe {
            source.write(views.source.into());
            destination.write(views.destination.into());
        }
        Ok(())
    })
}

/// # Safety
/// The handle must be valid and calls serialized. The request, code, and source
/// snapshot must be readable and stable. Output and error must be writable and
/// disjoint from each other, the handle, and all input arguments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_buffer_fill(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestDccInitRequest,
    code: *const u32,
    code_dwords: usize,
    source: *const NeoGuestReadRange,
    output: *mut u8,
    output_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || output.is_null() {
            return Err(invalid("invalid renderer or buffer fill destination"));
        }
        let (request, code) = unsafe {
            read_arguments::<{ guest_buffer_fill::SHADER_BYTES }>(request, code, code_dwords)?
        };
        let views = guest_buffer_fill::validate(&request, &code).map_err(|err| invalid(&err))?;
        let source = unsafe { read_span(source, guest_buffer_fill::SOURCE_BYTES)? };
        if source.guest_va != views.source.start
            || output_bytes as u64 != views.destination.end - views.destination.start
        {
            return Err(invalid(
                "buffer fill source or destination differs from the validated range",
            ));
        }
        let device = unsafe { &*renderer }.platform.device();
        let result = guest_buffer_fill::execute(device, &request, &code, source)
            .map_err(|message| (GPU_ERROR, message))?;
        if result.guest_va != views.destination.start || result.guest_bytes.len() != output_bytes {
            return Err((INTERNAL_ERROR, "buffer fill output layout mismatch".into()));
        }
        unsafe { ptr::copy_nonoverlapping(result.guest_bytes.as_ptr(), output, output_bytes) };
        Ok(())
    })
}

unsafe fn read_hdr_rect_bindings<'a>(
    child_pointer: *const NeoGuestReadRange,
    child_scalars: *const NeoGuestReadRange,
    destination_view: *const NeoGuestReadRange,
) -> Result<guest_hdr_rect_args::Bindings<'a>, Failure> {
    Ok(guest_hdr_rect_args::Bindings {
        child_pointer: unsafe { read_span(child_pointer, 8)? },
        child_scalars: unsafe { read_span(child_scalars, 16)? },
        destination_view: unsafe { read_span(destination_view, 16)? },
    })
}

/// # Safety
/// The request, shader and input bindings must be readable and stable.
/// The destination range and error buffer must be writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_hdr_rect_args(
    request: *const NeoGuestDccInitRequest,
    code: *const u32,
    code_dwords: usize,
    child_pointer: *const NeoGuestReadRange,
    child_scalars: *const NeoGuestReadRange,
    destination_view: *const NeoGuestReadRange,
    output: *mut NeoGuestBufferRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err(invalid("invalid HDR rectangle argument destination range"));
        }
        let (request, code) = unsafe {
            read_arguments::<{ guest_hdr_rect_args::SHADER_BYTES }>(request, code, code_dwords)?
        };
        let bindings =
            unsafe { read_hdr_rect_bindings(child_pointer, child_scalars, destination_view)? };
        let range = guest_hdr_rect_args::validate(&request, &code, bindings)
            .map_err(|message| invalid(&message))?;
        unsafe { output.write(range.into()) };
        Ok(())
    })
}

/// # Safety
/// The handle must be valid and calls serialized. The request, shader and
/// input bindings must be readable and stable. Output and error must be
/// writable and disjoint from each other, the handle, and all input arguments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_hdr_rect_args(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestDccInitRequest,
    code: *const u32,
    code_dwords: usize,
    child_pointer: *const NeoGuestReadRange,
    child_scalars: *const NeoGuestReadRange,
    destination_view: *const NeoGuestReadRange,
    output: *mut u8,
    output_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || output.is_null() {
            return Err(invalid("invalid renderer or HDR rectangle argument output"));
        }
        let (request, code) = unsafe {
            read_arguments::<{ guest_hdr_rect_args::SHADER_BYTES }>(request, code, code_dwords)?
        };
        let bindings =
            unsafe { read_hdr_rect_bindings(child_pointer, child_scalars, destination_view)? };
        let range = guest_hdr_rect_args::validate(&request, &code, bindings)
            .map_err(|message| invalid(&message))?;
        if output_bytes as u64 != range.end - range.start {
            return Err(invalid("incorrect HDR rectangle argument output size"));
        }
        let device = unsafe { &*renderer }.platform.device();
        let result = guest_hdr_rect_args::execute(device, &request, &code, bindings)
            .map_err(|message| (GPU_ERROR, message))?;
        if result.guest_va != range.start || result.guest_bytes.len() != output_bytes {
            return Err((
                INTERNAL_ERROR,
                "HDR rectangle argument output layout mismatch".into(),
            ));
        }
        unsafe { ptr::copy_nonoverlapping(result.guest_bytes.as_ptr(), output, output_bytes) };
        Ok(())
    })
}

const DEPTH_PREFIX_CODE_BYTES: usize = guest_depth_prefix_init::SHADER_DWORDS * size_of::<u32>();

fn depth_prefix_launch(request: NeoGuestImageOpRequest) -> guest_depth_prefix_init::Request {
    guest_depth_prefix_init::Request {
        groups: request.groups,
        threads: request.threads,
        initiator: request.initiator,
        rsrc1: request.rsrc1,
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        user_data: request.user_data[..4].try_into().unwrap(),
    }
}

/// # Safety
/// The request, shader, and both snapshots must remain valid and unchanged.
/// Output and error must be writable and disjoint from all other arguments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_depth_prefix_init(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    scalar: *const NeoGuestReadRange,
    output: *mut NeoGuestBufferRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err(invalid("invalid depth prefix range output"));
        }
        let (request, code) =
            unsafe { read_image_arguments::<DEPTH_PREFIX_CODE_BYTES>(request, code, code_dwords)? };
        let srt = unsafe { read_span(srt, guest_depth_prefix_init::SRT_BYTES)? };
        let scalar = unsafe { read_span(scalar, guest_depth_prefix_init::SCALAR_BYTES)? };
        let range =
            guest_depth_prefix_init::validate(&depth_prefix_launch(request), &code, srt, scalar)
                .map_err(invalid)?;
        unsafe { output.write(range.into()) };
        Ok(())
    })
}

/// # Safety
/// The renderer handle must be live and calls serialized. All inputs must
/// remain readable and unchanged. Output and error must each be disjoint from
/// every other argument, including the renderer and input snapshots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_depth_prefix_init(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    scalar: *const NeoGuestReadRange,
    output: *mut u8,
    output_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || output.is_null() {
            return Err(invalid("invalid renderer or depth prefix output"));
        }
        let (request, code) =
            unsafe { read_image_arguments::<DEPTH_PREFIX_CODE_BYTES>(request, code, code_dwords)? };
        let launch = depth_prefix_launch(request);
        let srt = unsafe { read_span(srt, guest_depth_prefix_init::SRT_BYTES)? };
        let scalar = unsafe { read_span(scalar, guest_depth_prefix_init::SCALAR_BYTES)? };
        let range =
            guest_depth_prefix_init::validate(&launch, &code, srt, scalar).map_err(invalid)?;
        if output_bytes as u64 != range.end - range.start {
            return Err(invalid("invalid depth prefix output size"));
        }
        let device = unsafe { &*renderer }.platform.device();
        let result = guest_depth_prefix_init::execute(device, &launch, &code, srt, scalar)
            .map_err(|message| (GPU_ERROR, message))?;
        if result.guest_va != range.start || result.guest_bytes.len() != output_bytes {
            return Err((INTERNAL_ERROR, "depth prefix output layout mismatch".into()));
        }
        unsafe { ptr::copy_nonoverlapping(result.guest_bytes.as_ptr(), output, output_bytes) };
        Ok(())
    })
}
