//! Checked replay of the two scene lighting dispatches sharing a guest fence.

use crate::guest_alpha8_abi::host_overlap;
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_image_ops_abi::{NeoGuestImageOpRequest, read_arguments};
use crate::guest_rectangle::invalid;
use crate::{GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::{guest_scene_light as light, guest_scene_lut as lut};
use std::{
    ffi::{c_char, c_void},
    ops::Range,
    ptr, slice,
};

pub(super) type NeoGuestSceneRead =
    unsafe extern "C" fn(*mut c_void, u32, u64, *mut u8, usize) -> i32;

const LUT_DWORDS: usize = lut::SHADER_BYTES / size_of::<u32>();
const LIGHT_DWORDS: usize = light::SHADER_DWORDS;

pub enum NeoGuestSceneLightPlan {
    Lut(lut::Plan),
    Light(light::Plan),
}

impl NeoGuestSceneLightPlan {
    fn output(&self) -> Range<u64> {
        match self {
            Self::Lut(plan) => plan.output(),
            Self::Light(plan) => plan.output(),
        }
    }
}

/// # Safety
/// The request, shader and checked callback must remain valid throughout this
/// call. The callback is synchronous and may not unwind. The output slots
/// and error buffer must be independently writable and disjoint from inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_scene_light(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    read: Option<NeoGuestSceneRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestSceneLightPlan,
    output_range: *mut NeoGuestBufferRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let plan_bytes = size_of::<*mut NeoGuestSceneLightPlan>();
    let range_bytes = size_of::<NeoGuestBufferRange>();
    let outputs = [
        (output_plan.cast(), plan_bytes),
        (output_range.cast(), range_bytes),
    ];
    if host_overlap(
        output_plan.cast(),
        plan_bytes,
        output_range.cast(),
        range_bytes,
    ) || outputs
        .iter()
        .any(|&(base, bytes)| host_overlap(base, bytes, error.cast(), error_cap))
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if output_plan.is_null()
            || !output_plan.is_aligned()
            || output_range.is_null()
            || !output_range.is_aligned()
            || !matches!(shader_dwords, LUT_DWORDS | LIGHT_DWORDS)
            || outputs.into_iter().any(|(base, bytes)| {
                host_overlap(
                    base,
                    bytes,
                    request.cast(),
                    size_of::<NeoGuestImageOpRequest>(),
                ) || host_overlap(base, bytes, shader.cast(), shader_dwords * size_of::<u32>())
            })
        {
            return Err(invalid(
                "invalid scene lighting plan outputs or shader size",
            ));
        }
        unsafe { output_plan.write(ptr::null_mut()) };
        let read = read.ok_or_else(|| invalid("scene lighting requires a checked guest reader"))?;
        let checked_read = |kind: light::ReadKind, address, target: &mut [u8]| {
            let bytes = target.len();
            if unsafe { read(userdata, kind as u32, address, target.as_mut_ptr(), bytes) } == 1 {
                Ok(())
            } else {
                Err(format!(
                    "scene lighting lost checked guest range {address:#x}+{bytes:#x}"
                ))
            }
        };
        let plan = match shader_dwords {
            LUT_DWORDS => {
                let (request, code) = unsafe {
                    read_arguments::<{ lut::SHADER_BYTES }>(request, shader, shader_dwords)
                }?;
                let launch = lut::Request {
                    groups: request.groups,
                    threads: request.threads,
                    initiator: request.initiator,
                    rsrc1: request.rsrc1,
                    rsrc2: request.rsrc2,
                    rsrc3: request.rsrc3,
                    user_data: request.user_data[..6].try_into().unwrap(),
                };
                let plan = lut::prepare(&launch, &code, |address, target| {
                    checked_read(light::ReadKind::Ordinary, address, target)
                })
                .map_err(invalid)?;
                NeoGuestSceneLightPlan::Lut(plan)
            }
            LIGHT_DWORDS => {
                let (request, code) = unsafe {
                    read_arguments::<{ LIGHT_DWORDS * size_of::<u32>() }>(
                        request,
                        shader,
                        shader_dwords,
                    )
                }?;
                let launch = light::Request {
                    groups: request.groups,
                    threads: request.threads,
                    initiator: request.initiator,
                    rsrc1: request.rsrc1,
                    rsrc2: request.rsrc2,
                    rsrc3: request.rsrc3,
                    user_data: request.user_data[..8].try_into().unwrap(),
                };
                let plan = light::prepare(&launch, &code, checked_read).map_err(invalid)?;
                NeoGuestSceneLightPlan::Light(plan)
            }
            _ => unreachable!(),
        };
        let range = plan.output().into();
        let plan = Box::into_raw(Box::new(plan));
        unsafe {
            output_range.write(range);
            output_plan.write(plan);
        }
        Ok(())
    })
}

/// # Safety
/// A non-null plan must be live and exclusively owned by this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_destroy_guest_scene_light(plan: *mut NeoGuestSceneLightPlan) {
    if !plan.is_null() {
        drop(unsafe { Box::from_raw(plan) });
    }
}

/// # Safety
/// The renderer is serialized and the plan is live. The initialized output
/// span and error storage are independently writable and disjoint from all
/// other arguments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_scene_light(
    renderer: *mut NeoRenderer,
    plan: *const NeoGuestSceneLightPlan,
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
                size_of::<NeoGuestSceneLightPlan>(),
            )
            || host_overlap(
                output,
                output_bytes,
                renderer.cast(),
                size_of::<NeoRenderer>(),
            )
        {
            return Err(invalid("invalid scene lighting renderer, plan or output"));
        }
        let plan = unsafe { &*plan };
        let expected = plan.output();
        if output_bytes as u64 != expected.end - expected.start {
            return Err(invalid(
                "scene lighting needs its exact initialized output span",
            ));
        }
        let preimage = unsafe { slice::from_raw_parts(output, output_bytes) };
        let device = unsafe { &*renderer }.platform.device();
        let result = match plan {
            NeoGuestSceneLightPlan::Lut(plan) => lut::execute(device, plan, preimage),
            NeoGuestSceneLightPlan::Light(plan) => light::execute(device, plan, preimage),
        }
        .map_err(|message| (GPU_ERROR, message))?;
        if result.len() != output_bytes {
            return Err((
                INTERNAL_ERROR,
                "scene lighting returned an incomplete output span".into(),
            ));
        }
        unsafe { ptr::copy_nonoverlapping(result.as_ptr(), output, output_bytes) };
        Ok(())
    })
}
