use crate::guest_alpha8_abi::host_overlap;
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_cull_abi::NeoGuestCullRead;
use crate::guest_image_ops_abi::{NeoGuestImageOpRequest, read_arguments};
use crate::{Failure, GPU_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::guest_tile_list::{self, OrderedInputs, Request, SHADER_DWORDS};
use std::{
    ffi::{c_char, c_void},
    ops::Range,
    ptr,
};

#[derive(Clone, Copy)]
#[repr(C)]
pub struct NeoGuestTileListProof {
    pub metadata: NeoGuestBufferRange,
    pub arguments: [NeoGuestBufferRange; 2],
}

pub struct NeoGuestTileListPlan(guest_tile_list::Plan);

fn invalid(message: impl Into<String>) -> Failure {
    (INVALID_ARGUMENT, message.into())
}

fn checked_range(range: NeoGuestBufferRange) -> Result<Range<u64>, Failure> {
    let end = range
        .address
        .checked_add(range.bytes)
        .filter(|&end| range.address < end && end <= 1 << 48)
        .ok_or_else(|| invalid("invalid ordered tile-list backing range"))?;
    Ok(range.address..end)
}

/// # Safety
/// Inputs and the verified reader must remain live throughout the call. The
/// caller supplies metadata and arguments from completed ordered producers.
/// The output slots and error storage must be writable and disjoint from all inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_tile_list(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    proof: *const NeoGuestTileListProof,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestTileListPlan,
    output_color: *mut NeoGuestBufferRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let outputs = [
        (
            output_plan.cast::<u8>(),
            size_of::<*mut NeoGuestTileListPlan>(),
        ),
        (output_color.cast::<u8>(), size_of::<NeoGuestBufferRange>()),
    ];
    if host_overlap(outputs[0].0, outputs[0].1, outputs[1].0, outputs[1].1)
        || outputs
            .iter()
            .any(|&(ptr, size)| host_overlap(ptr, size, error.cast(), error_cap))
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if proof.is_null()
            || !proof.is_aligned()
            || output_plan.is_null()
            || !output_plan.is_aligned()
            || output_color.is_null()
            || !output_color.is_aligned()
            || outputs.iter().any(|&(ptr, size)| {
                host_overlap(
                    ptr,
                    size,
                    request.cast(),
                    size_of::<NeoGuestImageOpRequest>(),
                ) || host_overlap(ptr, size, code.cast(), SHADER_DWORDS * 4)
                    || host_overlap(ptr, size, proof.cast(), size_of::<NeoGuestTileListProof>())
            })
        {
            return Err(invalid("invalid guest tile-list proof or output slots"));
        }
        unsafe { output_plan.write(ptr::null_mut()) };
        let read = read.ok_or_else(|| invalid("guest tile-list requires a checked reader"))?;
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
        let proof = unsafe { *proof };
        let ordered = OrderedInputs {
            metadata: checked_range(proof.metadata)?,
            arguments: [
                checked_range(proof.arguments[0])?,
                checked_range(proof.arguments[1])?,
            ],
        };
        let plan = guest_tile_list::prepare(&request, &code, &ordered, |address, bytes| {
            if unsafe { read(userdata, address, bytes.as_mut_ptr(), bytes.len()) } == 1 {
                Ok(())
            } else {
                Err(format!(
                    "tile-list lost checked guest range {address:#x}+{:#x}",
                    bytes.len()
                ))
            }
        })
        .map_err(invalid)?;
        unsafe {
            output_color.write(plan.views().color.clone().into());
            output_plan.write(Box::into_raw(Box::new(NeoGuestTileListPlan(plan))));
        }
        Ok(())
    })
}

/// # Safety
/// The renderer must be serialized, and the sealed plan and renderer must
/// remain live and disjoint from the writable error storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_tile_list(
    renderer: *mut NeoRenderer,
    plan: *const NeoGuestTileListPlan,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if host_overlap(
        renderer.cast(),
        size_of::<NeoRenderer>(),
        error.cast(),
        error_cap,
    ) || host_overlap(
        plan.cast(),
        size_of::<NeoGuestTileListPlan>(),
        error.cast(),
        error_cap,
    ) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || plan.is_null() || !plan.is_aligned() {
            return Err(invalid("invalid guest tile-list renderer or plan"));
        }
        let device = unsafe { &*renderer }.platform.device();
        guest_tile_list::execute(device, &unsafe { &*plan }.0)
            .map_err(|message| (GPU_ERROR, message))?;
        Ok(())
    })
}

/// # Safety
/// A non-null plan must be live and exclusively owned by this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_destroy_guest_tile_list(plan: *mut NeoGuestTileListPlan) {
    if !plan.is_null() {
        drop(unsafe { Box::from_raw(plan) });
    }
}
