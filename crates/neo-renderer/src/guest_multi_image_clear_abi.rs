use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_image_ops_abi::{
    NeoGuestImageOpRequest, overlaps_output, read_arguments, read_span,
};
use crate::{
    Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestReadRange, NeoRenderer, call,
};
use neo_amd::hw::{
    guest_atlas_tail_clear as atlas,
    guest_multi_image_clear::{self, Request},
    guest_resources::{Access, GuestSpan},
};
use std::{ffi::c_char, ptr, slice};

const SHADER_BYTES: usize = 256;
const MAX_OUTPUTS: usize = 4;

#[repr(C)]
pub struct NeoGuestMultiImageClearViews {
    output_count: u32,
    requires_before: u32,
    outputs: [NeoGuestBufferRange; MAX_OUTPUTS],
}

#[repr(C)]
pub struct NeoGuestMultiImageClearOutput {
    address: u64,
    bytes: *mut u8,
    size: usize,
}

struct ClearInputs<'a> {
    request: Request,
    code: Vec<u8>,
    srt: GuestSpan<'a>,
    constants: Option<GuestSpan<'a>>,
}

unsafe fn read_inputs<'a>(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    constants: *const NeoGuestReadRange,
) -> Result<ClearInputs<'a>, Failure> {
    let (request, code, srt_bytes, constants) =
        if code_dwords == atlas::SHADER_BYTES / size_of::<u32>() {
            if !constants.is_null() {
                return Err(invalid("BC1 atlas tail clear has no scalar inputs"));
            }
            let (request, code) =
                unsafe { read_arguments::<{ atlas::SHADER_BYTES }>(request, code, code_dwords) }?;
            (request, code.to_vec(), atlas::SRT_BYTES, None)
        } else {
            let (request, code) =
                unsafe { read_arguments::<SHADER_BYTES>(request, code, code_dwords) }?;
            (
                request,
                code.to_vec(),
                0x88,
                Some(unsafe { read_span(constants, 8) }?),
            )
        };
    let request = Request {
        groups: request.groups,
        threads: request.threads,
        initiator: request.initiator,
        rsrc1: request.rsrc1,
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        user_data: request.user_data[..2].try_into().unwrap(),
    };
    let srt = unsafe { read_span(srt, srt_bytes) }?;
    Ok(ClearInputs {
        request,
        code,
        srt,
        constants,
    })
}

fn invalid(message: impl Into<String>) -> Failure {
    (INVALID_ARGUMENT, message.into())
}

impl ClearInputs<'_> {
    fn views(&self) -> Result<NeoGuestMultiImageClearViews, Failure> {
        let (ranges, requires_before) = if let Some(constants) = self.constants {
            let views =
                guest_multi_image_clear::validate(&self.request, &self.code, self.srt, constants)
                    .map_err(invalid)?;
            (views.outputs, views.requires_before)
        } else {
            (
                vec![atlas::validate(&self.request, &self.code, self.srt).map_err(invalid)?],
                true,
            )
        };
        let count = ranges.len();
        if count == 0 || count > MAX_OUTPUTS {
            return Err((
                INTERNAL_ERROR,
                "unexpected multi-image clear output count".into(),
            ));
        }
        let mut outputs = [NeoGuestBufferRange::default(); MAX_OUTPUTS];
        for (output, range) in outputs.iter_mut().zip(ranges) {
            *output = range.into();
        }
        Ok(NeoGuestMultiImageClearViews {
            output_count: count as u32,
            requires_before: u32::from(requires_before),
            outputs,
        })
    }
}

/// # Safety
/// Inputs must be readable and output and error buffers writable and mutually disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_multi_image_clear(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    constants: *const NeoGuestReadRange,
    output: *mut NeoGuestMultiImageClearViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if output.is_null() || !output.is_aligned() {
            return Err(invalid("invalid multi-image clear views pointer"));
        }
        let input = unsafe { read_inputs(request, code, code_dwords, srt, constants) }?;
        let views = input.views()?;
        unsafe { output.write(views) };
        Ok(())
    })
}

fn check_outputs(
    input: &ClearInputs<'_>,
    outputs: &[NeoGuestMultiImageClearOutput],
) -> Result<NeoGuestMultiImageClearViews, Failure> {
    let views = input.views()?;
    if outputs.len() != views.output_count as usize {
        return Err(invalid(
            "multi-image clear output count differs from its verified views",
        ));
    }
    let mut ranges = Vec::with_capacity(outputs.len());
    for (output, verified) in outputs.iter().zip(views.outputs) {
        let start = output.bytes.addr();
        let end = start
            .checked_add(output.size)
            .ok_or_else(|| invalid("multi-image clear output overflows"))?;
        if output.address != verified.address
            || output.size as u64 != verified.bytes
            || output.bytes.is_null()
            || overlaps_output(input.srt.bytes, output.bytes, output.size)
            || input
                .constants
                .is_some_and(|span| overlaps_output(span.bytes, output.bytes, output.size))
            || ranges
                .iter()
                .any(|&(begin, finish)| start < finish && begin < end)
        {
            return Err(invalid(
                "multi-image clear output does not match a disjoint physical span",
            ));
        }
        ranges.push((start, end));
    }
    Ok(views)
}

/// # Safety
/// Inputs remain readable throughout the serialized call. Writable output spans must
/// be disjoint from each other, inputs and error storage. If preflight requires it,
/// they must contain the current ordered guest bytes on entry.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_multi_image_clear(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    srt: *const NeoGuestReadRange,
    constants: *const NeoGuestReadRange,
    outputs: *const NeoGuestMultiImageClearOutput,
    output_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || outputs.is_null()
            || !outputs.is_aligned()
            || !(1..=MAX_OUTPUTS).contains(&output_count)
        {
            return Err(invalid("invalid multi-image clear renderer or outputs"));
        }
        let input = unsafe { read_inputs(request, code, code_dwords, srt, constants) }?;
        let outputs = unsafe { slice::from_raw_parts(outputs, output_count) };
        let views = check_outputs(&input, outputs)?;
        let before = if views.requires_before != 0 {
            outputs
                .iter()
                .map(|output| GuestSpan {
                    guest_va: output.address,
                    bytes: unsafe { slice::from_raw_parts(output.bytes.cast_const(), output.size) },
                    access: Access::ReadOnly,
                })
                .collect()
        } else {
            Vec::new()
        };
        let device = unsafe { &*renderer }.platform.device();
        let gpu = |message| (GPU_ERROR, message);
        let cleared = if let Some(constants) = input.constants {
            guest_multi_image_clear::execute(
                device,
                &input.request,
                &input.code,
                input.srt,
                constants,
                &before,
            )
            .map_err(gpu)?
        } else {
            let context = device.context().map_err(gpu)?;
            let prior = *before
                .first()
                .ok_or_else(|| invalid("missing BC1 atlas tail preimage"))?;
            let output = atlas::execute(
                device,
                &context,
                &input.request,
                &input.code,
                input.srt,
                prior,
            )
            .map_err(gpu)?;
            vec![guest_multi_image_clear::Output {
                guest_va: output.guest_va,
                guest_bytes: output.guest_bytes,
            }]
        };
        drop(before);
        if cleared.len() != output_count
            || cleared.iter().zip(outputs).any(|(clear, output)| {
                clear.guest_va != output.address || clear.guest_bytes.len() != output.size
            })
        {
            return Err((
                INTERNAL_ERROR,
                "multi-image clear returned different spans".into(),
            ));
        }
        for (clear, output) in cleared.iter().zip(outputs) {
            unsafe {
                ptr::copy_nonoverlapping(clear.guest_bytes.as_ptr(), output.bytes, output.size)
            };
        }
        Ok(())
    })
}
