//! Checked C entry points for ordered native mesh preparation.

use crate::guest_alpha8_abi::host_overlap;
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_image_ops_abi::{NeoGuestImageOpRequest, read_arguments};
use crate::guest_rectangle::invalid;
use crate::guest_scene_light_abi::NeoGuestSceneRead;
use crate::guest_worklist_abi::NeoGuestWorklistBuffer;
use crate::{GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::{guest_mesh_prepare as mesh, guest_worklist::Request};
use neo_amd::mesh_prepare_proof;
use std::{
    ffi::{c_char, c_void},
    ptr, slice,
};

const REMAP_DWORDS: usize = mesh::REMAP_SHADER_BYTES / 4;
const QUANTIZATION_DWORDS: usize = mesh::QUANTIZATION_SHADER_BYTES / 4;
const NORMALS_DWORDS: usize = mesh::NORMALS_SHADER_BYTES / 4;

#[derive(Default)]
#[repr(C)]
struct NeoGuestMeshPrepareInput {
    range: NeoGuestBufferRange,
    kind: u32,
    reserved: u32,
}

#[derive(Default)]
#[repr(C)]
pub struct NeoGuestMeshPrepareViews {
    output: NeoGuestBufferRange,
    stage: u32,
    input_count: u32,
    inputs: [NeoGuestMeshPrepareInput; mesh::MAX_INPUTS],
}

pub struct NeoGuestMeshPreparePlan(mesh::Plan);

fn checked_read(
    read: NeoGuestSceneRead,
    userdata: *mut c_void,
    kind: u32,
    address: u64,
    target: &mut [u8],
) -> Result<(), String> {
    if unsafe { read(userdata, kind, address, target.as_mut_ptr(), target.len()) } == 1 {
        Ok(())
    } else {
        Err(format!(
            "mesh preparation lost checked guest range {address:#x}+{:#x} (kind {kind})",
            target.len()
        ))
    }
}

unsafe fn prepare<const BYTES: usize>(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<mesh::Plan, (i32, String)> {
    let (request, code) = unsafe { read_arguments::<BYTES>(request, shader, shader_dwords) }?;
    let launch = Request {
        groups: request.groups,
        threads: request.threads,
        initiator: request.initiator,
        rsrc1: request.rsrc1,
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        user_data: request.user_data[..6].try_into().unwrap(),
    };
    mesh::prepare(&launch, &code, read).map_err(invalid)
}

/// # Safety
/// The request, code and callback must be valid for this call. Output slots
/// and error storage must be writable and disjoint from each other and inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_mesh(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    read: Option<NeoGuestSceneRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestMeshPreparePlan,
    output_views: *mut NeoGuestMeshPrepareViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let outputs = [
        (
            output_plan.cast(),
            size_of::<*mut NeoGuestMeshPreparePlan>(),
        ),
        (output_views.cast(), size_of::<NeoGuestMeshPrepareViews>()),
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
                REMAP_DWORDS | QUANTIZATION_DWORDS | NORMALS_DWORDS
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
            return Err(invalid(
                "invalid mesh preparation output slots or shader size",
            ));
        }
        unsafe { output_plan.write(ptr::null_mut()) };
        let read =
            read.ok_or_else(|| invalid("mesh preparation requires a checked guest reader"))?;
        let read_root =
            |address, target: &mut [u8]| checked_read(read, userdata, 0, address, target);
        let plan = unsafe {
            match shader_dwords {
                REMAP_DWORDS => {
                    prepare::<{ REMAP_DWORDS * 4 }>(request, shader, shader_dwords, read_root)
                }
                QUANTIZATION_DWORDS => prepare::<{ QUANTIZATION_DWORDS * 4 }>(
                    request,
                    shader,
                    shader_dwords,
                    read_root,
                ),
                NORMALS_DWORDS => {
                    prepare::<{ NORMALS_DWORDS * 4 }>(request, shader, shader_dwords, read_root)
                }
                _ => unreachable!(),
            }
        }?;
        let inputs = plan.inputs();
        if inputs.len() > mesh::MAX_INPUTS {
            return Err((
                INTERNAL_ERROR,
                "mesh preparation declared too many input ranges".into(),
            ));
        }
        let mut views = NeoGuestMeshPrepareViews {
            output: plan.output().into(),
            stage: plan.stage() as u32,
            input_count: inputs.len() as u32,
            ..Default::default()
        };
        for (slot, input) in views.inputs.iter_mut().zip(inputs) {
            slot.range = input.range.clone().into();
            slot.kind = input.kind as u32;
        }
        unsafe {
            output_views.write(views);
            output_plan.write(Box::into_raw(Box::new(NeoGuestMeshPreparePlan(plan))));
        }
        Ok(())
    })
}

/// # Safety
/// A non-null plan must be live and exclusively owned by this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_destroy_guest_mesh(plan: *mut NeoGuestMeshPreparePlan) {
    if !plan.is_null() {
        drop(unsafe { Box::from_raw(plan) });
    }
}

/// # Safety
/// The renderer, plan, callback and output descriptor must stay valid through
/// execution. Output bytes and error storage must be independently writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_mesh(
    renderer: *mut NeoRenderer,
    plan: *const NeoGuestMeshPreparePlan,
    read: Option<NeoGuestSceneRead>,
    userdata: *mut c_void,
    output: *const NeoGuestWorklistBuffer,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if output.is_null() || !output.is_aligned() {
        return call(error, error_cap, || {
            Err(invalid("invalid mesh output descriptor"))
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
            return Err(invalid("invalid mesh preparation renderer or plan"));
        }
        let read =
            read.ok_or_else(|| invalid("mesh preparation requires an ordered guest reader"))?;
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
                size_of::<NeoGuestMeshPreparePlan>(),
            )
            || host_overlap(
                slot.bytes,
                slot.size,
                renderer.cast(),
                size_of::<NeoRenderer>(),
            )
        {
            return Err(invalid(
                "mesh preparation needs the exact initialized output span",
            ));
        }
        let preimage = unsafe { slice::from_raw_parts(slot.bytes, slot.size) };
        let gpu = unsafe { &*renderer }.platform.gpu();
        // The native checks fence before execution and authorize only these captured inputs.
        let bytes = unsafe {
            mesh::execute_with_native_checks(
                &gpu.dev,
                settings,
                |kind, address, target| checked_read(read, userdata, kind as u32, address, target),
                preimage,
                |stage, scalars, inputs, output_bytes| match stage {
                    mesh::Stage::Remap => {
                        mesh_prepare_proof::prove_remap(gpu, &inputs[0], output_bytes / 4).map(Some)
                    }
                    mesh::Stage::Quantization => {
                        mesh_prepare_proof::check_quantization(gpu, scalars, inputs).map(|_| None)
                    }
                    mesh::Stage::Normals => {
                        mesh_prepare_proof::check_normals(gpu, scalars, inputs).map(|_| None)
                    }
                },
                |proof, before, after| {
                    proof
                        .ok_or("missing native remap input proof")?
                        .check_result(gpu, before, after)
                },
            )
        }
        .map_err(|message| (GPU_ERROR, message))?;
        if bytes.len() != slot.size {
            return Err((
                INTERNAL_ERROR,
                "mesh preparation returned an incomplete output span".into(),
            ));
        }
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), slot.bytes, slot.size) };
        Ok(())
    })
}
