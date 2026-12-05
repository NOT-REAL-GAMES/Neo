use crate::{
    Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestDccInitRequest, NeoRenderer, call,
};
use neo_amd::hw::guest_dcc::{Request, execute, validate};
use std::ffi::c_char;
use std::ptr;

const SHADER_WORDS: usize = 12;
const SHADER_BYTES: usize = SHADER_WORDS * size_of::<u32>();

unsafe fn read_arguments(
    request: *const NeoGuestDccInitRequest,
    code: *const u32,
    code_dwords: usize,
) -> Result<(Request, [u8; SHADER_BYTES]), Failure> {
    if request.is_null() || !request.is_aligned() {
        return Err((INVALID_ARGUMENT, "invalid guest DCC request pointer".into()));
    }
    let request_size = unsafe { ptr::addr_of!((*request).struct_size).read() };
    if (request_size as usize) < size_of::<NeoGuestDccInitRequest>()
        || code.is_null()
        || !code.is_aligned()
        || code_dwords != SHADER_WORDS
    {
        return Err((
            INVALID_ARGUMENT,
            "invalid guest DCC request or shader size".into(),
        ));
    }
    let request = unsafe { request.read() };
    let code = unsafe { code.cast::<[u8; SHADER_BYTES]>().read() };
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
        code,
    ))
}

/// # Safety
///
/// The request and shader must be readable and stable. The error buffer must be
/// writable and disjoint from the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_dcc_init(
    request: *const NeoGuestDccInitRequest,
    code: *const u32,
    code_dwords: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        let (request, code) = unsafe { read_arguments(request, code, code_dwords)? };
        validate(&request, &code)
            .map(|_| ())
            .map_err(|message| (INVALID_ARGUMENT, message))
    })
}

/// # Safety
///
/// The handle must be valid and calls serialized. The request and shader must stay
/// readable. Output and error must be writable and disjoint from the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_dcc_init(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestDccInitRequest,
    code: *const u32,
    code_dwords: usize,
    output: *mut u8,
    output_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || output.is_null() {
            return Err((
                INVALID_ARGUMENT,
                "invalid renderer or DCC output range".into(),
            ));
        }
        let (request, code) = unsafe { read_arguments(request, code, code_dwords)? };
        let range = validate(&request, &code).map_err(|message| (INVALID_ARGUMENT, message))?;
        let bytes = (range.end - range.start) as usize;
        if output_size < bytes {
            return Err((INVALID_ARGUMENT, "invalid DCC output range".into()));
        }
        let device = unsafe { &*renderer }.platform.device();
        let result = execute(device, &request, &code).map_err(|message| (GPU_ERROR, message))?;
        if result.guest_va != range.start || result.guest_bytes.len() != bytes {
            return Err((INTERNAL_ERROR, "guest DCC output layout mismatch".into()));
        }
        unsafe { ptr::copy_nonoverlapping(result.guest_bytes.as_ptr(), output, bytes) };
        Ok(())
    })
}
