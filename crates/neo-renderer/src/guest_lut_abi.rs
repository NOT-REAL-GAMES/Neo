use crate::{
    Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestLutInputs, NeoGuestLutRequest,
    NeoGuestReadRange, NeoRenderer, call,
};
use neo_amd::hw::guest_lut::{
    ImageBytes, Inputs, Request, execute, validate_inputs, validate_shader,
};
use neo_amd::hw::guest_resources::{Access, GuestSpan};
use std::ffi::c_char;
use std::ptr;

const SHADER_DWORDS: usize = 12_784 / 4;
const MAX_TEXTURE_BYTES: usize = 64 * 1024 * 1024;

pub(super) unsafe fn read_range(
    range: &NeoGuestReadRange,
    limit: usize,
) -> Result<GuestSpan<'_>, Failure> {
    if range.bytes.is_null() || range.size == 0 || range.size > limit {
        return Err((
            INVALID_ARGUMENT,
            "invalid guest compute resource span".into(),
        ));
    }
    let bytes = unsafe { std::slice::from_raw_parts(range.bytes, range.size) };
    Ok(GuestSpan {
        guest_va: range.address,
        bytes,
        access: Access::ReadOnly,
    })
}

pub(super) fn native_request(request: NeoGuestLutRequest) -> Request {
    Request {
        groups: request.groups,
        threads: request.threads,
        initiator: request.initiator,
        rsrc1: request.rsrc1,
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        user_data: request.user_data,
    }
}

struct LutArguments<'a> {
    request: Request,
    code: [u32; SHADER_DWORDS],
    inputs: Inputs<'a>,
}

unsafe fn read_arguments<'a>(
    request: *const NeoGuestLutRequest,
    code: *const u32,
    code_dwords: usize,
    inputs: *const NeoGuestLutInputs,
) -> Result<LutArguments<'a>, Failure> {
    if request.is_null() || !request.is_aligned() || inputs.is_null() || !inputs.is_aligned() {
        return Err((INVALID_ARGUMENT, "invalid guest LUT request pointer".into()));
    }
    let request_size = unsafe { ptr::addr_of!((*request).struct_size).read() };
    let inputs_size = unsafe { ptr::addr_of!((*inputs).struct_size).read() };
    if (request_size as usize) < size_of::<NeoGuestLutRequest>()
        || (inputs_size as usize) < size_of::<NeoGuestLutInputs>()
        || code.is_null()
        || !code.is_aligned()
        || code_dwords != SHADER_DWORDS
    {
        return Err((
            INVALID_ARGUMENT,
            "invalid guest LUT request or shader size".into(),
        ));
    }
    let request = unsafe { request.read() };
    let inputs = unsafe { &*inputs };
    if inputs.input_packed > 1
        || inputs.srt.size != 0x50
        || inputs.constants[0].size != 0x7c
        || inputs.constants[1].size != 0x26c
    {
        return Err((
            INVALID_ARGUMENT,
            "invalid guest LUT resource lengths".into(),
        ));
    }
    let input = unsafe { read_range(&inputs.input_image, MAX_TEXTURE_BYTES)? };
    let inputs = Inputs {
        srt: unsafe { read_range(&inputs.srt, 0x50)? },
        constants: unsafe {
            [
                read_range(&inputs.constants[0], 0x7c)?,
                read_range(&inputs.constants[1], 0x26c)?,
            ]
        },
        input_image: if inputs.input_packed != 0 {
            ImageBytes::Packed(input)
        } else {
            ImageBytes::GuestTiled(input)
        },
        output_before: unsafe { read_range(&inputs.output_before, MAX_TEXTURE_BYTES)? },
    };
    let request = native_request(request);
    let code = unsafe { code.cast::<[u32; SHADER_DWORDS]>().read() };
    Ok(LutArguments {
        request,
        code,
        inputs,
    })
}

/// # Safety
///
/// Inputs must be stable and readable for their declared sizes. The error buffer must
/// be disjoint from the inputs and writable for its capacity.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_lut(
    request: *const NeoGuestLutRequest,
    code: *const u32,
    code_dwords: usize,
    inputs: *const NeoGuestLutInputs,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        let work = unsafe { read_arguments(request, code, code_dwords, inputs)? };
        let invalid = |message| (INVALID_ARGUMENT, message);
        validate_shader(&work.request, &work.code).map_err(invalid)?;
        validate_inputs(&work.request, &work.inputs).map_err(invalid)
    })
}

/// # Safety
///
/// Renderer calls must be serialized. The request, code, inputs and each input range
/// must be stable and readable for their declared sizes. The output and error buffers
/// must be disjoint from the inputs and writable for their capacities.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_lut(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestLutRequest,
    code: *const u32,
    code_dwords: usize,
    inputs: *const NeoGuestLutInputs,
    output: *mut u8,
    output_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || output.is_null() {
            return Err((
                INVALID_ARGUMENT,
                "invalid renderer or LUT output pointer".into(),
            ));
        }
        let work = unsafe { read_arguments(request, code, code_dwords, inputs)? };
        let expected_bytes = work.inputs.output_before.bytes.len();
        if output_size < expected_bytes {
            return Err((
                INVALID_ARGUMENT,
                "guest LUT output buffer is too small".into(),
            ));
        }
        let device = unsafe { &*renderer }.platform.device();
        let gpu = |message| (GPU_ERROR, message);
        let context = device.context().map_err(gpu)?;
        let result =
            execute(device, &context, &work.request, &work.code, &work.inputs).map_err(gpu)?;
        if result.guest_va != work.inputs.output_before.guest_va
            || result.guest_bytes.len() != expected_bytes
        {
            return Err((INTERNAL_ERROR, "guest LUT output layout mismatch".into()));
        }
        unsafe { ptr::copy_nonoverlapping(result.guest_bytes.as_ptr(), output, expected_bytes) };
        Ok(())
    })
}
