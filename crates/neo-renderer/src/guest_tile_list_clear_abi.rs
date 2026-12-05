use crate::guest_alpha8_abi::host_overlap;
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_cull_abi::NeoGuestCullRead;
use crate::guest_image_ops_abi::{NeoGuestImageOpRequest, read_arguments};
use crate::{Failure, GPU_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::guest_tile_list_clear::{self as clear, Request, SHADER_DWORDS};
use std::{
    ffi::{c_char, c_void},
    ptr,
};

pub struct NeoGuestTileListClearPlan(clear::Plan);

fn invalid(message: impl Into<String>) -> Failure {
    (INVALID_ARGUMENT, message.into())
}

/// # Safety
/// Requests, code and callback must remain live throughout the call. The caller
/// must prove the row-pitch snapshot is from the ordered DMA. `output_ranges`
/// must hold two writable entries, and output and error storage must be disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_tile_list_clear(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestTileListClearPlan,
    output_ranges: *mut NeoGuestBufferRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let plan_bytes = (
        output_plan.cast::<u8>(),
        size_of::<*mut NeoGuestTileListClearPlan>(),
    );
    let ranges_bytes = (
        output_ranges.cast::<u8>(),
        size_of::<[NeoGuestBufferRange; 2]>(),
    );
    let outputs = [plan_bytes, ranges_bytes];
    if host_overlap(plan_bytes.0, plan_bytes.1, ranges_bytes.0, ranges_bytes.1)
        || outputs
            .iter()
            .any(|&(base, len)| host_overlap(base, len, error.cast(), error_cap))
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if output_plan.is_null()
            || !output_plan.is_aligned()
            || output_ranges.is_null()
            || !output_ranges.is_aligned()
            || outputs.iter().any(|&(base, len)| {
                host_overlap(
                    base,
                    len,
                    request.cast(),
                    size_of::<NeoGuestImageOpRequest>(),
                ) || host_overlap(base, len, code.cast(), SHADER_DWORDS * 4)
            })
        {
            return Err(invalid("invalid tile-list clear output slots"));
        }
        unsafe { output_plan.write(ptr::null_mut()) };
        let read =
            read.ok_or_else(|| invalid("tile-list clear requires an ordered snapshot reader"))?;
        let (request, code) =
            unsafe { read_arguments::<{ SHADER_DWORDS * 4 }>(request, code, code_dwords)? };
        let request = Request {
            groups: request.groups,
            threads: request.threads,
            initiator: request.initiator,
            rsrc1: request.rsrc1,
            rsrc2: request.rsrc2,
            rsrc3: request.rsrc3,
            user_data: request.user_data[..6].try_into().unwrap(),
        };
        let plan = clear::prepare(&request, &code, |address, bytes| {
            if unsafe { read(userdata, address, bytes.as_mut_ptr(), bytes.len()) } == 1 {
                Ok(())
            } else {
                Err(format!(
                    "tile-list clear lost checked guest range {address:#x}+{:#x}",
                    bytes.len()
                ))
            }
        })
        .map_err(invalid)?;
        let ranges = plan.outputs().clone().map(NeoGuestBufferRange::from);
        let plan = Box::into_raw(Box::new(NeoGuestTileListClearPlan(plan)));
        unsafe {
            output_ranges
                .cast::<[NeoGuestBufferRange; 2]>()
                .write(ranges);
            output_plan.write(plan);
        }
        Ok(())
    })
}

/// # Safety
/// The renderer must be serialized and the sealed plan must remain live. Both
/// host buffers must be writable and disjoint from each other and other inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_tile_list_clear(
    renderer: *mut NeoRenderer,
    plan: *const NeoGuestTileListClearPlan,
    counts: *mut u8,
    counts_bytes: usize,
    indices: *mut u8,
    indices_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let outputs = [(counts, counts_bytes), (indices, indices_bytes)];
    let plan_len = size_of::<NeoGuestTileListClearPlan>();
    let renderer_len = size_of::<NeoRenderer>();
    if host_overlap(counts, counts_bytes, indices, indices_bytes)
        || host_overlap(renderer.cast(), renderer_len, error.cast(), error_cap)
        || host_overlap(plan.cast(), plan_len, error.cast(), error_cap)
        || outputs.iter().any(|&(base, len)| {
            host_overlap(base, len, error.cast(), error_cap)
                || host_overlap(base, len, renderer.cast(), renderer_len)
                || host_overlap(base, len, plan.cast(), plan_len)
        })
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || plan.is_null()
            || !plan.is_aligned()
            || outputs.iter().any(|&(base, _)| base.is_null())
        {
            return Err(invalid("invalid tile-list clear renderer, plan or storage"));
        }
        let plan = &unsafe { &*plan }.0;
        if !outputs
            .iter()
            .zip(plan.outputs())
            .all(|(&(_, len), range)| len as u64 == range.end - range.start)
        {
            return Err(invalid(
                "tile-list clear output storage differs from the sealed plan",
            ));
        }
        let device = unsafe { &*renderer }.platform.device();
        let result = clear::execute(device, plan).map_err(|message| (GPU_ERROR, message))?;
        for ((dst, len), bytes) in outputs.into_iter().zip(&result) {
            debug_assert_eq!(len, bytes.len());
            unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), dst, len) };
        }
        Ok(())
    })
}

/// # Safety
/// A non-null plan must still be live and exclusively owned by this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_destroy_guest_tile_list_clear(
    plan: *mut NeoGuestTileListClearPlan,
) {
    if !plan.is_null() {
        drop(unsafe { Box::from_raw(plan) });
    }
}
