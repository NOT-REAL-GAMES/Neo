//! Checked native replay of the projected visibility compute pass.

use crate::guest_alpha8_abi::host_overlap;
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_cull_abi::NeoGuestCullRead;
use crate::guest_image_ops_abi::{NeoGuestImageOpRequest, read_arguments};
use crate::guest_rectangle::invalid;
use crate::{GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::guest_projected_visibility::{self as visibility, Plan, Request, SHADER_BYTES};
use std::ffi::{c_char, c_void};
use std::ptr;

pub struct NeoGuestProjectedVisibilityPlan(Plan);

/// # Safety
/// The request and shader must stay readable. The checked reader must
/// synchronously copy the requested ordered guest ranges and cannot unwind.
/// Both output slots and error storage must be writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_projected_visibility(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestProjectedVisibilityPlan,
    output: *mut NeoGuestBufferRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let plan_slot = (
        output_plan.cast_const().cast::<u8>(),
        size_of::<*mut NeoGuestProjectedVisibilityPlan>(),
    );
    let range_slot = (
        output.cast_const().cast::<u8>(),
        size_of::<NeoGuestBufferRange>(),
    );
    let request_span = (request.cast::<u8>(), size_of::<NeoGuestImageOpRequest>());
    let shader_span = (shader.cast::<u8>(), SHADER_BYTES);
    let error_span = (error.cast_const().cast::<u8>(), error_cap);
    let overlaps = |(a, size_a), (b, size_b)| host_overlap(a, size_a, b, size_b);
    if overlaps(plan_slot, range_slot)
        || [plan_slot, range_slot, error_span]
            .into_iter()
            .any(|span| overlaps(span, request_span) || overlaps(span, shader_span))
        || overlaps(plan_slot, error_span)
        || overlaps(range_slot, error_span)
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if output_plan.is_null()
            || !output_plan.is_aligned()
            || output.is_null()
            || !output.is_aligned()
        {
            return Err(invalid(
                "invalid projected visibility plan or output range slot",
            ));
        }
        unsafe { output_plan.write(ptr::null_mut()) };
        let (request, shader) =
            unsafe { read_arguments::<SHADER_BYTES>(request, shader, shader_dwords) }?;
        let launch: Request = request.into();
        let read =
            read.ok_or_else(|| invalid("projected visibility requires an ordered reader"))?;
        let plan = visibility::prepare(&launch, &shader, |address, target| {
            let bytes = target.len();
            if unsafe { read(userdata, address, target.as_mut_ptr(), bytes) } == 1 {
                Ok(())
            } else {
                Err(format!(
                    "projected visibility lost checked guest range {address:#x}+{bytes:#x}"
                ))
            }
        })
        .map_err(invalid)?;
        let range = plan.output().into();
        let plan = Box::into_raw(Box::new(NeoGuestProjectedVisibilityPlan(plan)));
        unsafe {
            output.write(range);
            output_plan.write(plan);
        }
        Ok(())
    })
}

/// # Safety
/// A non-null plan must be live and exclusively owned by this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_destroy_guest_projected_visibility(
    plan: *mut NeoGuestProjectedVisibilityPlan,
) {
    if !plan.is_null() {
        drop(unsafe { Box::from_raw(plan) });
    }
}

/// # Safety
/// The renderer must remain valid and its use serialized. The plan must
/// remain live. The writable output and error spans must be disjoint from
/// each other and all other arguments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_projected_visibility(
    renderer: *mut NeoRenderer,
    plan: *const NeoGuestProjectedVisibilityPlan,
    output: *mut u8,
    output_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if host_overlap(output, output_bytes, error.cast(), error_cap)
        || host_overlap(
            error.cast(),
            error_cap,
            plan.cast(),
            size_of::<NeoGuestProjectedVisibilityPlan>(),
        )
        || host_overlap(
            error.cast(),
            error_cap,
            renderer.cast(),
            size_of::<NeoRenderer>(),
        )
    {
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
                size_of::<NeoGuestProjectedVisibilityPlan>(),
            )
            || host_overlap(
                output,
                output_bytes,
                renderer.cast(),
                size_of::<NeoRenderer>(),
            )
        {
            return Err(invalid(
                "invalid projected visibility renderer, plan or output",
            ));
        }
        let plan = &unsafe { &*plan }.0;
        let expected = plan.output();
        if output_bytes as u64 != expected.end - expected.start {
            return Err(invalid(
                "projected visibility requires the complete output span",
            ));
        }
        let device = unsafe { &*renderer }.platform.device();
        let result = visibility::execute(device, plan).map_err(|message| (GPU_ERROR, message))?;
        if result.len() != output_bytes {
            return Err((
                INTERNAL_ERROR,
                "projected visibility readback returned a different output size".into(),
            ));
        }
        unsafe { ptr::copy_nonoverlapping(result.as_ptr(), output, output_bytes) };
        Ok(())
    })
}
