use crate::guest_lut_abi::{native_request, read_range};
use crate::{
    Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestCurveInputs, NeoGuestLutRequest,
    NeoRenderer, call,
};
use neo_amd::hw::guest_curve::{self, Inputs};
use neo_amd::hw::guest_lut::Request;
use std::ffi::c_char;
use std::ptr;

struct Arguments<'a> {
    request: Request,
    code: &'a [u32],
    inputs: Inputs<'a>,
}

unsafe fn read_arguments<'a>(
    request: *const NeoGuestLutRequest,
    code: *const u32,
    code_dwords: usize,
    inputs: *const NeoGuestCurveInputs,
) -> Result<Arguments<'a>, Failure> {
    let invalid = |message: &str| (INVALID_ARGUMENT, message.into());
    if request.is_null() || !request.is_aligned() || inputs.is_null() || !inputs.is_aligned() {
        return Err(invalid("invalid guest curve request pointer"));
    }
    let request_size = unsafe { ptr::addr_of!((*request).struct_size).read() };
    let inputs_size = unsafe { ptr::addr_of!((*inputs).struct_size).read() };
    if (request_size as usize) < size_of::<NeoGuestLutRequest>()
        || (inputs_size as usize) < size_of::<NeoGuestCurveInputs>()
        || code.is_null()
        || !code.is_aligned()
        || !matches!(code_dwords, 560 | 832)
    {
        return Err(invalid("invalid guest curve request or shader size"));
    }
    let inputs_ref = unsafe { &*inputs };
    if inputs_ref.reserved != 0
        || inputs_ref.srt.size != 0x38
        || !matches!(inputs_ref.coefficients.size, 64 | 96)
        || inputs_ref.constants.size != 16
    {
        return Err(invalid("invalid guest curve resource lengths"));
    }
    let inputs = unsafe {
        Inputs {
            srt: read_range(&inputs_ref.srt, 0x38)?,
            coefficients: read_range(&inputs_ref.coefficients, 96)?,
            constants: read_range(&inputs_ref.constants, 16)?,
            output_before: read_range(&inputs_ref.output_before, 64 * 1024 * 1024)?,
        }
    };
    Ok(Arguments {
        request: native_request(unsafe { request.read() }),
        code: unsafe { std::slice::from_raw_parts(code, code_dwords) },
        inputs,
    })
}

/// # Safety
/// The request, input data and code must remain readable for the declared lengths.
/// The optional error buffer must be writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_curve(
    request: *const NeoGuestLutRequest,
    code: *const u32,
    code_dwords: usize,
    inputs: *const NeoGuestCurveInputs,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        let args = unsafe { read_arguments(request, code, code_dwords, inputs)? };
        let invalid = |message| (INVALID_ARGUMENT, message);
        guest_curve::validate_shader(&args.request, args.code).map_err(invalid)?;
        guest_curve::validate_inputs(&args.request, args.code, &args.inputs).map_err(invalid)
    })
}

/// # Safety
/// The handle must be live and serialized. Shader and input buffers must remain
/// readable. Output and error buffers must be writable and disjoint from inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_curve(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestLutRequest,
    code: *const u32,
    code_dwords: usize,
    inputs: *const NeoGuestCurveInputs,
    output: *mut u8,
    output_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || output.is_null() {
            return Err((
                INVALID_ARGUMENT,
                "invalid renderer or curve output pointer".into(),
            ));
        }
        let args = unsafe { read_arguments(request, code, code_dwords, inputs)? };
        let expected = args.inputs.output_before.bytes.len();
        if output_size < expected {
            return Err((
                INVALID_ARGUMENT,
                "guest curve output buffer is too small".into(),
            ));
        }
        let device = unsafe { &*renderer }.platform.device();
        let gpu = |message| (GPU_ERROR, message);
        let context = device.context().map_err(gpu)?;
        let image = guest_curve::execute(device, &context, &args.request, args.code, &args.inputs)
            .map_err(gpu)?;
        if image.len() != expected {
            return Err((INTERNAL_ERROR, "guest curve output layout mismatch".into()));
        }
        unsafe { ptr::copy_nonoverlapping(image.as_ptr(), output, expected) };
        Ok(())
    })
}
