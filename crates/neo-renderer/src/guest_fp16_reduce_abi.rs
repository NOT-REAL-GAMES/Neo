//! Checked native replay of the FP16 environment reduction.

use crate::guest_alpha8_abi::host_overlap;
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_cull_abi::NeoGuestCullRead;
use crate::guest_image_ops_abi::{NeoGuestImageOpRequest, read_arguments};
use crate::guest_rectangle::invalid;
use crate::{GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::guest_fp16_reduce::{self as reduce, Plan, Request, SHADER_BYTES};
use std::{
    ffi::{c_char, c_void},
    ptr, slice,
};

pub struct NeoGuestFp16ReducePlan(Plan);

/// # Safety
/// The request, shader, and checked callback must remain valid. The callback
/// is synchronous and may not unwind. The output slots and error buffer must
/// be independently writable and disjoint from all inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_fp16_reduce(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestFp16ReducePlan,
    source_range: *mut NeoGuestBufferRange,
    output_range: *mut NeoGuestBufferRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let outputs = [
        (
            output_plan.cast::<u8>(),
            size_of::<*mut NeoGuestFp16ReducePlan>(),
        ),
        (source_range.cast(), size_of::<NeoGuestBufferRange>()),
        (output_range.cast(), size_of::<NeoGuestBufferRange>()),
    ];
    if outputs.iter().enumerate().any(|(index, &(base, bytes))| {
        host_overlap(base, bytes, error.cast(), error_cap)
            || outputs[..index]
                .iter()
                .any(|&(other, size)| host_overlap(base, bytes, other, size))
    }) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if output_plan.is_null()
            || !output_plan.is_aligned()
            || source_range.is_null()
            || !source_range.is_aligned()
            || output_range.is_null()
            || !output_range.is_aligned()
            || outputs.into_iter().any(|(base, bytes)| {
                host_overlap(
                    base,
                    bytes,
                    request.cast(),
                    size_of::<NeoGuestImageOpRequest>(),
                ) || host_overlap(base, bytes, shader.cast(), SHADER_BYTES)
            })
        {
            return Err(invalid("invalid FP16 reduction plan or range outputs"));
        }
        unsafe { output_plan.write(ptr::null_mut()) };
        let (request, shader) =
            unsafe { read_arguments::<SHADER_BYTES>(request, shader, shader_dwords) }?;
        let read = read.ok_or_else(|| invalid("FP16 reduction requires a checked guest reader"))?;
        let launch = Request {
            groups: request.groups,
            threads: request.threads,
            initiator: request.initiator,
            rsrc1: request.rsrc1,
            rsrc2: request.rsrc2,
            rsrc3: request.rsrc3,
            user_data: request.user_data[..6].try_into().unwrap(),
        };
        let plan = reduce::prepare(&launch, &shader, |address, target| {
            let bytes = target.len();
            if unsafe { read(userdata, address, target.as_mut_ptr(), bytes) } == 1 {
                Ok(())
            } else {
                Err(format!(
                    "FP16 reduction lost checked guest range {address:#x}+{bytes:#x}"
                ))
            }
        })
        .map_err(invalid)?;
        let source = plan.source().into();
        let output = plan.output().into();
        let plan = Box::into_raw(Box::new(NeoGuestFp16ReducePlan(plan)));
        unsafe {
            source_range.write(source);
            output_range.write(output);
            output_plan.write(plan);
        }
        Ok(())
    })
}

/// # Safety
/// A non-null plan must be live and exclusively owned by this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_destroy_guest_fp16_reduce(plan: *mut NeoGuestFp16ReducePlan) {
    if !plan.is_null() {
        drop(unsafe { Box::from_raw(plan) });
    }
}

/// # Safety
/// The renderer is serialized and the plan is live. The initialized output
/// span and error storage must be independently writable and disjoint from
/// all other arguments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_fp16_reduce(
    renderer: *mut NeoRenderer,
    plan: *const NeoGuestFp16ReducePlan,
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
            || plan.is_null()
            || !plan.is_aligned()
            || output.is_null()
            || host_overlap(
                output,
                output_bytes,
                plan.cast(),
                size_of::<NeoGuestFp16ReducePlan>(),
            )
            || host_overlap(
                output,
                output_bytes,
                renderer.cast(),
                size_of::<NeoRenderer>(),
            )
        {
            return Err(invalid("invalid FP16 reduction renderer, plan or output"));
        }
        let plan = &unsafe { &*plan }.0;
        let expected = plan.output();
        if output_bytes as u64 != expected.end - expected.start {
            return Err(invalid(
                "FP16 reduction needs its exact initialized output span",
            ));
        }
        let preimage = unsafe { slice::from_raw_parts(output, output_bytes) };
        let device = unsafe { &*renderer }.platform.device();
        let result =
            reduce::execute(device, plan, preimage).map_err(|message| (GPU_ERROR, message))?;
        if result.len() != output_bytes {
            return Err((
                INTERNAL_ERROR,
                "FP16 reduction returned an incomplete output span".into(),
            ));
        }
        unsafe { ptr::copy_nonoverlapping(result.as_ptr(), output, output_bytes) };
        Ok(())
    })
}
