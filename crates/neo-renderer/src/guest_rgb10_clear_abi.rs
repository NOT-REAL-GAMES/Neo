use crate::guest_alpha8_abi::host_overlap;
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_cull_abi::NeoGuestCullRead;
use crate::guest_image_ops_abi::{NeoGuestImageOpRequest, read_arguments};
use crate::{Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::{
    guest_rgb10_clear::{self, Plan, SHADER_DWORDS, STORAGE_BYTES},
    guest_volume::Request,
};
use std::{
    ffi::{c_char, c_void},
    ptr, slice,
};

const SHADER_BYTES: usize = SHADER_DWORDS * size_of::<u32>();

unsafe fn prepare(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    read: Option<NeoGuestCullRead>,
    user: *mut c_void,
) -> Result<Plan, Failure> {
    let read = read.ok_or_else(|| (INVALID_ARGUMENT, "missing RGB10 clear guest reader".into()))?;
    let (request, code) = unsafe { read_arguments::<SHADER_BYTES>(request, code, code_dwords)? };
    let request = Request {
        groups: request.groups,
        threads: request.threads,
        initiator: request.initiator,
        rsrc1: request.rsrc1,
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        user_data: std::array::from_fn(|index| request.user_data[index]),
    };
    guest_rgb10_clear::prepare(&request, &code, |address, bytes| {
        if unsafe { read(user, address, bytes.as_mut_ptr(), bytes.len()) } == 1 {
            Ok(())
        } else {
            Err(format!(
                "cannot read RGB10 clear input {address:#x}+{:#x}",
                bytes.len()
            ))
        }
    })
    .map_err(|message| (INVALID_ARGUMENT, message))
}

/// # Safety
/// Inputs must remain readable. The output and error buffers must be writable
/// and disjoint from each other and every input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_rgb10_clear(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    read: Option<NeoGuestCullRead>,
    user: *mut c_void,
    output: *mut NeoGuestBufferRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if output.is_null()
        || !output.is_aligned()
        || overlaps_inputs(request, code, error.cast(), error_cap)
        || overlaps_inputs(
            request,
            code,
            output.cast(),
            size_of::<NeoGuestBufferRange>(),
        )
        || host_overlap(
            output.cast(),
            size_of::<NeoGuestBufferRange>(),
            error.cast(),
            error_cap,
        )
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let plan = unsafe { prepare(request, code, code_dwords, read, user)? };
        unsafe { output.write(plan.destination().into()) };
        Ok(())
    })
}

fn overlaps_inputs(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    pointer: *const u8,
    bytes: usize,
) -> bool {
    host_overlap(
        request.cast(),
        size_of::<NeoGuestImageOpRequest>(),
        pointer,
        bytes,
    ) || host_overlap(code.cast(), SHADER_BYTES, pointer, bytes)
}

/// # Safety
/// The renderer must be valid and calls serialized. The request, shader and
/// callback inputs stay readable. Storage must contain the complete initialized
/// allocation and be writable and disjoint from the error buffer and inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_rgb10_clear(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    read: Option<NeoGuestCullRead>,
    user: *mut c_void,
    storage: *mut u8,
    storage_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if renderer.is_null()
        || !renderer.is_aligned()
        || storage.is_null()
        || storage_bytes != STORAGE_BYTES
        || overlaps_inputs(request, code, storage, storage_bytes)
        || overlaps_inputs(request, code, error.cast(), error_cap)
        || host_overlap(storage, storage_bytes, error.cast(), error_cap)
        || host_overlap(
            renderer.cast(),
            size_of::<NeoRenderer>(),
            storage,
            storage_bytes,
        )
        || host_overlap(
            renderer.cast(),
            size_of::<NeoRenderer>(),
            error.cast(),
            error_cap,
        )
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let plan = unsafe { prepare(request, code, code_dwords, read, user)? };
        let before = unsafe { slice::from_raw_parts(storage, storage_bytes) };
        let device = unsafe { &*renderer }.platform.device();
        let result = guest_rgb10_clear::execute(device, &plan, before)
            .map_err(|message| (GPU_ERROR, message))?;
        if result.len() != storage_bytes {
            return Err((
                INTERNAL_ERROR,
                "unexpected RGB10 clear output extent".into(),
            ));
        }
        unsafe { ptr::copy_nonoverlapping(result.as_ptr(), storage, storage_bytes) };
        Ok(())
    })
}
