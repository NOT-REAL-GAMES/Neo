//! Checked ordered replay of the scene volume and resolve dispatches.

use crate::guest_alpha8_abi::host_overlap;
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_image_ops_abi::{NeoGuestImageOpRequest, read_arguments};
use crate::guest_rectangle::invalid;
use crate::guest_scene_light_abi::NeoGuestSceneRead;
use crate::guest_worklist_abi::NeoGuestWorklistBuffer;
use crate::{GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::{
    guest_scene_composite as composite, guest_scene_lighting_expand as expand,
    guest_scene_material_tail as material_tail, guest_scene_mips as mips,
    guest_scene_resolve as resolve, guest_scene_volume as volume, guest_scene_worklist as worklist,
};
use std::{
    ffi::{c_char, c_void},
    ptr, slice,
};

const VOLUME_DWORDS: usize = volume::SHADER_BYTES / size_of::<u32>();
const RESOLVE_DWORDS: usize = resolve::SHADER_DWORDS;
const COUNTER_DWORDS: usize = worklist::COUNTER_DWORDS;
const WORKLIST_DWORDS: usize = worklist::WORKLIST_DWORDS;
const COMPOSITE_MIP_DWORDS: usize = mips::SHADER_DWORDS;
const COMPOSITE_DWORDS: usize = composite::SHADER_BYTES / size_of::<u32>();
const EXPAND_DWORDS: usize = expand::SHADER_DWORDS;
const MATERIAL_TAIL_DWORDS: usize = material_tail::SHADER_DWORDS;

#[derive(Default)]
#[repr(C)]
pub struct NeoGuestSceneVolumeViews {
    count: u32,
    reserved: u32,
    outputs: [NeoGuestBufferRange; 2],
}

pub enum NeoGuestSceneVolumePlan {
    Volume(volume::Plan),
    Resolve(resolve::Plan),
    Worklist(worklist::Plan),
    Mips(mips::Plan),
    Composite(composite::Plan),
    Expand(expand::Plan),
    MaterialTail(material_tail::Plan),
}

impl NeoGuestSceneVolumePlan {
    fn views(&self) -> NeoGuestSceneVolumeViews {
        let mut views = NeoGuestSceneVolumeViews::default();
        match self {
            Self::Volume(plan) => {
                views.count = 2;
                views.outputs = plan.outputs().map(Into::into);
            }
            Self::Resolve(plan) => {
                views.count = 1;
                views.outputs[0] = plan.output().into();
            }
            Self::Worklist(plan) => {
                views.count = 1;
                views.outputs[0] = plan.counters().into();
                if let Some(list) = plan.list() {
                    views.count = 2;
                    views.outputs[1] = list.into();
                }
            }
            Self::Mips(plan) => {
                views.count = 1;
                views.outputs[0] = plan.output().into();
            }
            Self::Composite(plan) => {
                views.count = 1;
                views.outputs[0] = plan.output().into();
            }
            Self::Expand(plan) => {
                views.count = 1;
                views.outputs[0] = plan.output().into();
            }
            Self::MaterialTail(plan) => {
                views.count = 2;
                views.outputs = plan.outputs().map(Into::into);
            }
        }
        views
    }
}

/// # Safety
/// The request, shader, and callback stay valid through synchronous preparation.
/// The callback cannot unwind. Output slots and error storage must be writable
/// and disjoint from each other and all inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_scene_volume(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    read: Option<NeoGuestSceneRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestSceneVolumePlan,
    output_views: *mut NeoGuestSceneVolumeViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let outputs = [
        (
            output_plan.cast(),
            size_of::<*mut NeoGuestSceneVolumePlan>(),
        ),
        (output_views.cast(), size_of::<NeoGuestSceneVolumeViews>()),
    ];
    let [(plan_ptr, plan_bytes), (views_ptr, views_bytes)] = outputs;
    if host_overlap(plan_ptr, plan_bytes, views_ptr, views_bytes)
        || outputs
            .iter()
            .any(|&(base, bytes)| host_overlap(base, bytes, error.cast(), error_cap))
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if output_plan.is_null()
            || !output_plan.is_aligned()
            || output_views.is_null()
            || !output_views.is_aligned()
            || !matches!(
                shader_dwords,
                VOLUME_DWORDS
                    | RESOLVE_DWORDS
                    | COUNTER_DWORDS
                    | WORKLIST_DWORDS
                    | COMPOSITE_DWORDS
                    | COMPOSITE_MIP_DWORDS
                    | EXPAND_DWORDS
                    | MATERIAL_TAIL_DWORDS
            )
            || outputs.into_iter().any(|(base, bytes)| {
                host_overlap(
                    base,
                    bytes,
                    request.cast(),
                    size_of::<NeoGuestImageOpRequest>(),
                ) || host_overlap(base, bytes, shader.cast(), shader_dwords * size_of::<u32>())
            })
        {
            return Err(invalid("invalid scene volume output slots or shader size"));
        }
        unsafe { output_plan.write(ptr::null_mut()) };
        let read = read.ok_or_else(|| invalid("scene volume requires a checked guest reader"))?;
        let checked_read = |kind, address, target: &mut [u8]| {
            let size = target.len();
            if unsafe { read(userdata, kind, address, target.as_mut_ptr(), size) } == 1 {
                Ok(())
            } else {
                Err(format!(
                    "scene volume lost checked guest range {address:#x}+{size:#x} (kind {kind})"
                ))
            }
        };
        let plan = if shader_dwords == VOLUME_DWORDS {
            let (request, code) = unsafe {
                read_arguments::<{ volume::SHADER_BYTES }>(request, shader, shader_dwords)
            }?;
            let launch = launch(request);
            let plan = volume::prepare(&launch, &code, |kind, address, target| {
                checked_read(kind as u32, address, target)
            })
            .map_err(invalid)?;
            NeoGuestSceneVolumePlan::Volume(plan)
        } else if shader_dwords == RESOLVE_DWORDS {
            let (request, code) = unsafe {
                read_arguments::<{ RESOLVE_DWORDS * size_of::<u32>() }>(
                    request,
                    shader,
                    shader_dwords,
                )
            }?;
            let launch = launch(request);
            let plan = resolve::prepare(&launch, &code, |kind, address, target| {
                checked_read(kind as u32, address, target)
            })
            .map_err(invalid)?;
            NeoGuestSceneVolumePlan::Resolve(plan)
        } else if shader_dwords == COMPOSITE_DWORDS {
            let (request, code) = unsafe {
                read_arguments::<{ composite::SHADER_BYTES }>(request, shader, shader_dwords)
            }?;
            let plan = composite::prepare(&launch(request), &code, |kind, address, target| {
                checked_read(kind as u32, address, target)
            })
            .map_err(invalid)?;
            NeoGuestSceneVolumePlan::Composite(plan)
        } else if shader_dwords == COMPOSITE_MIP_DWORDS {
            let (request, code) = unsafe {
                read_arguments::<{ mips::SHADER_BYTES }>(request, shader, shader_dwords)
            }?;
            let plan = mips::prepare(&launch(request), &code, |kind, address, target| {
                checked_read(kind as u32, address, target)
            })
            .map_err(invalid)?;
            NeoGuestSceneVolumePlan::Mips(plan)
        } else if shader_dwords == EXPAND_DWORDS {
            let (request, code) = unsafe {
                read_arguments::<{ expand::SHADER_BYTES }>(request, shader, shader_dwords)
            }?;
            let plan = expand::prepare(&launch(request), &code, |kind, address, target| {
                checked_read(kind as u32, address, target)
            })
            .map_err(invalid)?;
            NeoGuestSceneVolumePlan::Expand(plan)
        } else if shader_dwords == MATERIAL_TAIL_DWORDS {
            let (request, code) = unsafe {
                read_arguments::<{ material_tail::SHADER_BYTES }>(request, shader, shader_dwords)
            }?;
            let plan = material_tail::prepare(&launch(request), &code, |kind, address, target| {
                checked_read(kind as u32, address, target)
            })
            .map_err(invalid)?;
            NeoGuestSceneVolumePlan::MaterialTail(plan)
        } else {
            let (request, code) = if shader_dwords == COUNTER_DWORDS {
                let (request, code) = unsafe {
                    read_arguments::<{ COUNTER_DWORDS * size_of::<u32>() }>(
                        request,
                        shader,
                        shader_dwords,
                    )
                }?;
                (request, code.to_vec())
            } else {
                let (request, code) = unsafe {
                    read_arguments::<{ WORKLIST_DWORDS * size_of::<u32>() }>(
                        request,
                        shader,
                        shader_dwords,
                    )
                }?;
                (request, code.to_vec())
            };
            let launch = worklist::Request {
                groups: request.groups,
                threads: request.threads,
                initiator: request.initiator,
                rsrc1: request.rsrc1,
                rsrc2: request.rsrc2,
                rsrc3: request.rsrc3,
                user_data: request.user_data[..6].try_into().unwrap(),
            };
            let plan = worklist::prepare(&launch, &code, |address, target| {
                checked_read(volume::ReadKind::Ordinary as u32, address, target)
            })
            .map_err(invalid)?;
            NeoGuestSceneVolumePlan::Worklist(plan)
        };
        let views = plan.views();
        let plan = Box::into_raw(Box::new(plan));
        unsafe {
            output_views.write(views);
            output_plan.write(plan);
        }
        Ok(())
    })
}

fn launch(request: NeoGuestImageOpRequest) -> volume::Request {
    volume::Request {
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
/// A non-null plan must be live and exclusively owned by this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_destroy_guest_scene_volume(
    plan: *mut NeoGuestSceneVolumePlan,
) {
    if !plan.is_null() {
        drop(unsafe { Box::from_raw(plan) });
    }
}

/// # Safety
/// The renderer is serialized and the plan and descriptors must stay valid.
/// The initialized output buffers and error storage must be independently
/// writable and disjoint from all inputs and each other.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_scene_volume(
    renderer: *mut NeoRenderer,
    plan: *const NeoGuestSceneVolumePlan,
    outputs: *const NeoGuestWorklistBuffer,
    count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if outputs.is_null() || !outputs.is_aligned() || !(1..=2).contains(&count) {
        return call(error, error_cap, || {
            Err(invalid("invalid scene volume output descriptors"))
        });
    }
    let buffers = unsafe { slice::from_raw_parts(outputs, count) };
    if host_overlap(
        outputs.cast(),
        size_of_val(buffers),
        error.cast(),
        error_cap,
    ) || buffers
        .iter()
        .any(|slot| host_overlap(slot.bytes, slot.size, error.cast(), error_cap))
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || plan.is_null() || !plan.is_aligned() {
            return Err(invalid("invalid scene volume renderer or plan"));
        }
        let settings = unsafe { &*plan };
        let views = settings.views();
        if count != views.count as usize {
            return Err(invalid(
                "scene volume output count differs from the prepared plan",
            ));
        }
        for (i, (buffer, expected)) in buffers.iter().zip(&views.outputs).enumerate() {
            if buffer.bytes.is_null()
                || buffer.address != expected.address
                || buffer.size as u64 != expected.bytes
                || host_overlap(
                    buffer.bytes,
                    buffer.size,
                    outputs.cast(),
                    size_of_val(buffers),
                )
                || host_overlap(
                    buffer.bytes,
                    buffer.size,
                    plan.cast(),
                    size_of::<NeoGuestSceneVolumePlan>(),
                )
                || host_overlap(
                    buffer.bytes,
                    buffer.size,
                    renderer.cast(),
                    size_of::<NeoRenderer>(),
                )
                || buffers[..i]
                    .iter()
                    .any(|other| host_overlap(buffer.bytes, buffer.size, other.bytes, other.size))
            {
                return Err(invalid(
                    "scene volume needs the exact disjoint initialized outputs",
                ));
            }
        }
        let preimage =
            |i: usize| unsafe { slice::from_raw_parts(buffers[i].bytes, buffers[i].size) };
        let device = unsafe { &*renderer }.platform.device();
        let mut results = [Vec::new(), Vec::new()];
        let gpu = |message| (GPU_ERROR, message);
        match settings {
            NeoGuestSceneVolumePlan::Volume(plan) => {
                results = volume::execute(device, plan, [preimage(0), preimage(1)]).map_err(gpu)?;
            }
            NeoGuestSceneVolumePlan::Resolve(plan) => {
                results[0] = resolve::execute(device, plan, preimage(0)).map_err(gpu)?;
            }
            NeoGuestSceneVolumePlan::Worklist(plan) => {
                let list = (count == 2).then(|| preimage(1));
                let result = worklist::execute(device, plan, preimage(0), list).map_err(gpu)?;
                results = [result.counters.to_vec(), result.list.unwrap_or_default()];
            }
            NeoGuestSceneVolumePlan::Mips(plan) => {
                results[0] = mips::execute(device, plan, preimage(0)).map_err(gpu)?;
            }
            NeoGuestSceneVolumePlan::Composite(plan) => {
                results[0] = composite::execute(device, plan).map_err(gpu)?;
            }
            NeoGuestSceneVolumePlan::Expand(plan) => {
                results[0] = expand::execute(device, plan, preimage(0)).map_err(gpu)?;
            }
            NeoGuestSceneVolumePlan::MaterialTail(plan) => {
                results = material_tail::execute(device, plan, [preimage(0), preimage(1)])
                    .map_err(gpu)?;
            }
        }
        if results
            .iter()
            .zip(buffers)
            .any(|(data, slot)| data.len() != slot.size)
        {
            return Err((
                INTERNAL_ERROR,
                "scene volume returned an incomplete output span".into(),
            ));
        }
        for (data, slot) in results.iter().zip(buffers) {
            unsafe { ptr::copy_nonoverlapping(data.as_ptr(), slot.bytes, slot.size) };
        }
        Ok(())
    })
}
