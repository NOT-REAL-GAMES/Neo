//! C ABI for the measured four-DWORD reciprocal record dispatch.

use crate::guest_alpha8_abi::host_overlap;
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_image_ops_abi::{NeoGuestImageOpRequest, read_arguments, read_span};
use crate::{Failure, GPU_ERROR, INVALID_ARGUMENT, NeoGuestReadRange, NeoRenderer, call};
use neo_amd::hw::{
    guest_reciprocal::{self, OUTPUT_BYTES, Request, SCALAR_BYTES, SHADER_DWORDS, SRT_BYTES},
    guest_resources::GuestSpan,
};
use std::{ffi::c_char, ptr};

const SHADER_BYTES: usize = SHADER_DWORDS * size_of::<u32>();
type SpanPointers = [*const NeoGuestReadRange; 3];

struct Arguments<'a> {
    request: Request,
    code: [u8; SHADER_BYTES],
    inputs: [GuestSpan<'a>; 3],
    output: NeoGuestBufferRange,
}

fn invalid(message: impl Into<String>) -> Failure {
    (INVALID_ARGUMENT, message.into())
}

unsafe fn arguments<'a>(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    [srt, scalar_0, scalar_1]: SpanPointers,
) -> Result<Arguments<'a>, Failure> {
    let (request, code) = unsafe { read_arguments::<SHADER_BYTES>(request, code, code_dwords)? };
    let request = Request {
        groups: request.groups,
        threads: request.threads,
        initiator: request.initiator,
        rsrc1: request.rsrc1,
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        user_data: request.user_data[..4].try_into().unwrap(),
    };
    let srt = unsafe { read_span(srt, SRT_BYTES)? };
    let scalar_0 = unsafe { read_span(scalar_0, SCALAR_BYTES)? };
    let scalar_1 = unsafe { read_span(scalar_1, SCALAR_BYTES)? };
    let output = guest_reciprocal::validate(&request, &code, srt, scalar_0, scalar_1)
        .map_err(invalid)?
        .into();
    Ok(Arguments {
        request,
        code,
        inputs: [srt, scalar_0, scalar_1],
        output,
    })
}

fn overlaps_inputs(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    spans: SpanPointers,
    snapshots: &[GuestSpan<'_>; 3],
    output: *const u8,
    output_bytes: usize,
) -> bool {
    host_overlap(
        request.cast(),
        size_of::<NeoGuestImageOpRequest>(),
        output,
        output_bytes,
    ) || host_overlap(code.cast(), SHADER_BYTES, output, output_bytes)
        || spans.into_iter().any(|span| {
            host_overlap(
                span.cast(),
                size_of::<NeoGuestReadRange>(),
                output,
                output_bytes,
            )
        })
        || snapshots
            .iter()
            .any(|span| host_overlap(span.bytes.as_ptr(), span.bytes.len(), output, output_bytes))
}

/// # Safety
/// Request, code and all three input snapshots must be valid and stable.
/// The range output and error storage must be writable and disjoint from inputs and each other.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_reciprocal(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    scalar_0: *const NeoGuestReadRange,
    scalar_1: *const NeoGuestReadRange,
    output: *mut NeoGuestBufferRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let output_bytes = size_of::<NeoGuestBufferRange>();
    if host_overlap(output.cast(), output_bytes, error.cast(), error_cap) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err(invalid("invalid reciprocal record range output"));
        }
        let spans = [srt, scalar_0, scalar_1];
        let args = unsafe { arguments(request, code, code_dwords, spans)? };
        if overlaps_inputs(
            request,
            code,
            spans,
            &args.inputs,
            output.cast(),
            output_bytes,
        ) {
            return Err(invalid("reciprocal record range output overlaps an input"));
        }
        unsafe { output.write(args.output) };
        Ok(())
    })
}

/// # Safety
/// The renderer is valid and serialized. Inputs must stay valid and readable.
/// The output and error spans must be writable and disjoint from all inputs and each other.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_reciprocal(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    scalar_0: *const NeoGuestReadRange,
    scalar_1: *const NeoGuestReadRange,
    output: *mut u8,
    output_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if host_overlap(output, output_bytes, error.cast(), error_cap) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || output.is_null()
            || output_bytes != OUTPUT_BYTES
            || output.addr().checked_add(output_bytes).is_none()
        {
            return Err(invalid("invalid renderer or reciprocal record output"));
        }
        let spans = [srt, scalar_0, scalar_1];
        let args = unsafe { arguments(request, code, code_dwords, spans)? };
        if host_overlap(
            renderer.cast(),
            size_of::<NeoRenderer>(),
            output,
            output_bytes,
        ) || overlaps_inputs(request, code, spans, &args.inputs, output, output_bytes)
        {
            return Err(invalid("reciprocal record output overlaps an input"));
        }
        let [srt, scalar_0, scalar_1] = args.inputs;
        let device = unsafe { &*renderer }.platform.device();
        let result =
            guest_reciprocal::execute(device, &args.request, &args.code, srt, scalar_0, scalar_1)
                .map_err(|message| (GPU_ERROR, message))?;
        unsafe { ptr::copy_nonoverlapping(result.as_ptr(), output, OUTPUT_BYTES) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the private reciprocal dispatch capture"]
    fn exact_capture_returns_only_the_measured_record() {
        use std::{fs, path::PathBuf};
        let root = PathBuf::from(std::env::var_os("NEO_RECIPROCAL_CAPTURE").unwrap());
        let manifest = fs::read_to_string(root.join("manifest.txt")).unwrap();
        let snapshot = |file: &str| {
            let data = fs::read(root.join(file)).unwrap();
            let prefix = format!("{file} VA 0x");
            let address = manifest
                .lines()
                .find_map(|line| line.strip_prefix(&prefix))
                .and_then(|line| line.split_ascii_whitespace().next())
                .map(|word| u64::from_str_radix(word, 16).unwrap())
                .unwrap();
            (address, data)
        };
        let (srt_address, srt_contents) = snapshot("scalar-reciprocals-srt.bin");
        let (a_address, a_contents) = snapshot("scalar-reciprocals-frame-0048.bin");
        let (b_address, b_contents) = snapshot("scalar-reciprocals-frame-0050.bin");
        let (output_address, output_contents) =
            snapshot("scalar-reciprocals-output-before.storage.bin");
        assert_eq!(output_contents.len(), OUTPUT_BYTES);
        let (_, shader) = snapshot("CS_46c32078de7135fe.bin");
        let mut shader: Vec<_> = shader
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        let request = NeoGuestImageOpRequest {
            struct_size: size_of::<NeoGuestImageOpRequest>() as u32,
            groups: [1; 3],
            threads: [1; 3],
            initiator: 0x41,
            rsrc1: 0x402c0040,
            rsrc2: 8,
            rsrc3: 0,
            user_data: std::array::from_fn(|index| {
                let prefix = format!("COMPUTE_USER_DATA_{index} 0x");
                manifest
                    .lines()
                    .find_map(|line| line.strip_prefix(&prefix))
                    .map(|word| u32::from_str_radix(word, 16).unwrap())
                    .unwrap_or_default()
            }),
        };
        let srt = NeoGuestReadRange {
            address: srt_address,
            bytes: srt_contents.as_ptr(),
            size: srt_contents.len(),
        };
        let a = NeoGuestReadRange {
            address: a_address,
            bytes: a_contents.as_ptr(),
            size: a_contents.len(),
        };
        let mut b = NeoGuestReadRange {
            address: b_address,
            bytes: b_contents.as_ptr(),
            size: b_contents.len(),
        };
        let sentinel = NeoGuestBufferRange {
            address: u64::MAX,
            bytes: u64::MAX,
        };
        let mut output = sentinel;
        let invoke = |shader: &[u32], b: &NeoGuestReadRange, output: &mut NeoGuestBufferRange| {
            let mut error = [0i8; 384];
            let status = unsafe {
                neo_renderer_validate_guest_reciprocal(
                    &request,
                    shader.as_ptr(),
                    shader.len(),
                    &srt,
                    &a,
                    b,
                    output,
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            (status, error.map(|c| c as u8))
        };
        let (status, error) = invoke(&shader, &b, &mut output);
        assert_eq!(status, crate::OK, "{}", String::from_utf8_lossy(&error));
        assert_eq!(
            output,
            NeoGuestBufferRange {
                address: output_address,
                bytes: 16
            }
        );
        output = sentinel;
        b.address += 4;
        assert_eq!(invoke(&shader, &b, &mut output).0, INVALID_ARGUMENT);
        assert_eq!(output, sentinel);
        b.address = b_address;
        shader[0] ^= 1;
        assert_eq!(invoke(&shader, &b, &mut output).0, INVALID_ARGUMENT);
        assert_eq!(output, sentinel);
    }
}
