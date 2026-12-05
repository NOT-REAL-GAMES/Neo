//! Checked native replay of the paired indirect scene lighting dispatches.

use crate::guest_alpha8_abi::host_overlap;
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_image_ops_abi::{NeoGuestImageOpRequest, read_arguments};
use crate::guest_rectangle::invalid;
use crate::guest_scene_light_abi::NeoGuestSceneRead;
use crate::guest_worklist_abi::NeoGuestWorklistBuffer;
use crate::{GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::guest_scene_indirect_light as lighting;
use std::{
    ffi::{c_char, c_void},
    ptr, slice,
};

const FIRST_DWORDS: usize = 1800;
const SECOND_DWORDS: usize = 1548;

pub struct NeoGuestSceneIndirectPlan(lighting::Plan);

fn launch(request: NeoGuestImageOpRequest) -> lighting::Request {
    lighting::Request {
        groups: request.groups,
        threads: request.threads,
        initiator: request.initiator,
        rsrc1: request.rsrc1,
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        user_data: request.user_data[..8].try_into().unwrap(),
    }
}

/// # Safety
/// The two requests, both shaders and the callback must stay valid.
/// The output slots and error storage must be writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_scene_indirect(
    requests: *const NeoGuestImageOpRequest,
    first_shader: *const u32,
    first_dwords: usize,
    second_shader: *const u32,
    second_dwords: usize,
    read: Option<NeoGuestSceneRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestSceneIndirectPlan,
    output_range: *mut NeoGuestBufferRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let outputs = [
        (
            output_plan.cast(),
            size_of::<*mut NeoGuestSceneIndirectPlan>(),
        ),
        (output_range.cast(), size_of::<NeoGuestBufferRange>()),
    ];
    if host_overlap(outputs[0].0, outputs[0].1, outputs[1].0, outputs[1].1)
        || outputs
            .iter()
            .any(|&(p, n)| host_overlap(p, n, error.cast(), error_cap))
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if requests.is_null()
            || !requests.is_aligned()
            || output_plan.is_null()
            || !output_plan.is_aligned()
            || output_range.is_null()
            || !output_range.is_aligned()
            || first_dwords != FIRST_DWORDS
            || second_dwords != SECOND_DWORDS
            || outputs.into_iter().any(|(p, n)| {
                host_overlap(
                    p,
                    n,
                    requests.cast(),
                    2 * size_of::<NeoGuestImageOpRequest>(),
                ) || host_overlap(p, n, first_shader.cast(), FIRST_DWORDS * 4)
                    || host_overlap(p, n, second_shader.cast(), SECOND_DWORDS * 4)
            })
        {
            return Err(invalid(
                "invalid scene indirect requests or checked outputs",
            ));
        }
        unsafe { output_plan.write(ptr::null_mut()) };
        let read = read.ok_or_else(|| invalid("scene indirect requires a checked guest reader"))?;
        let (first, first_code) = unsafe {
            read_arguments::<{ FIRST_DWORDS * 4 }>(requests, first_shader, first_dwords)
        }?;
        let (second, second_code) = unsafe {
            read_arguments::<{ SECOND_DWORDS * 4 }>(requests.add(1), second_shader, second_dwords)
        }?;
        let plan = lighting::prepare(
            &[launch(first), launch(second)],
            [&first_code, &second_code],
            |kind, address, target| {
                let bytes = target.len();
                if unsafe { read(userdata, kind as u32, address, target.as_mut_ptr(), bytes) } == 1
                {
                    Ok(())
                } else {
                    Err(format!(
                        "scene indirect lost checked guest range {address:#x}+{bytes:#x} ({kind:?})"
                    ))
                }
            },
        )
        .map_err(invalid)?;
        let range = plan.output().into();
        unsafe {
            output_range.write(range);
            output_plan.write(Box::into_raw(Box::new(NeoGuestSceneIndirectPlan(plan))));
        }
        Ok(())
    })
}

/// # Safety
/// A non-null plan must be live and exclusively owned by this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_destroy_guest_scene_indirect(
    plan: *mut NeoGuestSceneIndirectPlan,
) {
    if !plan.is_null() {
        drop(unsafe { Box::from_raw(plan) });
    }
}

/// # Safety
/// The renderer is serialized. The plan and descriptor must stay valid. The
/// initialized output and error storage must be separately writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_scene_indirect(
    renderer: *mut NeoRenderer,
    plan: *const NeoGuestSceneIndirectPlan,
    output: *const NeoGuestWorklistBuffer,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if output.is_null() || !output.is_aligned() {
        return call(error, error_cap, || {
            Err(invalid("invalid scene indirect output"))
        });
    }
    let slot = unsafe { &*output };
    if host_overlap(
        output.cast(),
        size_of::<NeoGuestWorklistBuffer>(),
        error.cast(),
        error_cap,
    ) || host_overlap(slot.bytes, slot.size, error.cast(), error_cap)
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || plan.is_null() || !plan.is_aligned() {
            return Err(invalid("invalid scene indirect renderer or plan"));
        }
        let settings = &unsafe { &*plan }.0;
        let expected: NeoGuestBufferRange = settings.output().into();
        if slot.bytes.is_null()
            || slot.size == 0
            || slot.address != expected.address
            || slot.size as u64 != expected.bytes
            || host_overlap(
                slot.bytes,
                slot.size,
                output.cast(),
                size_of::<NeoGuestWorklistBuffer>(),
            )
            || host_overlap(
                slot.bytes,
                slot.size,
                plan.cast(),
                size_of::<NeoGuestSceneIndirectPlan>(),
            )
            || host_overlap(
                slot.bytes,
                slot.size,
                renderer.cast(),
                size_of::<NeoRenderer>(),
            )
        {
            return Err(invalid(
                "scene indirect requires its exact initialized output span",
            ));
        }
        let before = unsafe { slice::from_raw_parts(slot.bytes, slot.size) };
        let device = unsafe { &*renderer }.platform.device();
        let result =
            lighting::execute(device, settings, before).map_err(|message| (GPU_ERROR, message))?;
        if result.len() != slot.size {
            return Err((
                INTERNAL_ERROR,
                "scene indirect returned an incomplete image".into(),
            ));
        }
        unsafe { ptr::copy_nonoverlapping(result.as_ptr(), slot.bytes, slot.size) };
        Ok(())
    })
}
