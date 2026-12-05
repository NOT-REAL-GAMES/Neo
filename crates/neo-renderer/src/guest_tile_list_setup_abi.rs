use crate::guest_alpha8_abi::host_overlap;
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_cull_abi::NeoGuestCullRead;
use crate::guest_image_ops_abi::{NeoGuestImageOpRequest, read_arguments};
use crate::guest_worklist_abi::NeoGuestWorklistBuffer;
use crate::{Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::{
    amdgpu::Device, guest_tile_list_raster_setup as raster, guest_tile_list_setup as setup,
    guest_worklist::Request,
};
use std::{
    ffi::{c_char, c_void},
    ops::Range,
    ptr,
};

type OrderedRead<'a> = dyn FnMut(u64, &mut [u8]) -> Result<(), String> + 'a;

pub struct NeoGuestTileListSetupPlan(setup::Plan);
pub struct NeoGuestTileListRasterSetupPlan(raster::Plan);

fn invalid(message: impl Into<String>) -> Failure {
    (INVALID_ARGUMENT, message.into())
}

unsafe fn prepare_plan<const SHADER_BYTES: usize, const PLANES: usize, Plan>(
    profile: &str,
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut Plan,
    output_ranges: *mut NeoGuestBufferRange,
    error: *mut c_char,
    error_cap: usize,
    prepare: impl FnOnce(&Request, &[u8], &mut OrderedRead<'_>) -> Result<Plan, String>,
    ranges: fn(&Plan) -> &[Range<u64>; PLANES],
) -> i32 {
    let plan_slot = (output_plan.cast::<u8>(), size_of::<*mut Plan>());
    let range_slots = (
        output_ranges.cast::<u8>(),
        size_of::<[NeoGuestBufferRange; PLANES]>(),
    );
    let outputs = [plan_slot, range_slots];
    if host_overlap(plan_slot.0, plan_slot.1, range_slots.0, range_slots.1)
        || outputs
            .iter()
            .any(|&(base, len)| host_overlap(base, len, error.cast(), error_cap))
        || host_overlap(
            request.cast(),
            size_of::<NeoGuestImageOpRequest>(),
            error.cast(),
            error_cap,
        )
        || host_overlap(code.cast(), SHADER_BYTES, error.cast(), error_cap)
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
                ) || host_overlap(base, len, code.cast(), SHADER_BYTES)
            })
        {
            return Err(invalid(format!("invalid {profile} output slots")));
        }
        unsafe { output_plan.write(ptr::null_mut()) };
        let read =
            read.ok_or_else(|| invalid(format!("{profile} requires an ordered snapshot reader")))?;
        let (request, code) =
            unsafe { read_arguments::<SHADER_BYTES>(request, code, code_dwords)? };
        let plan = prepare(&request.into(), &code, &mut |address, bytes: &mut [u8]| {
            if unsafe { read(userdata, address, bytes.as_mut_ptr(), bytes.len()) } == 1 {
                Ok(())
            } else {
                Err(format!(
                    "{profile} lost checked guest range {address:#x}+{:#x}",
                    bytes.len()
                ))
            }
        })
        .map_err(invalid)?;
        let ranges = ranges(&plan).clone().map(NeoGuestBufferRange::from);
        let plan = Box::into_raw(Box::new(plan));
        unsafe {
            output_ranges
                .cast::<[NeoGuestBufferRange; PLANES]>()
                .write(ranges);
            output_plan.write(plan);
        }
        Ok(())
    })
}

unsafe fn execute_plan<const PLANES: usize, const PREIMAGES: usize, Plan>(
    profile: &str,
    renderer: *mut NeoRenderer,
    plan: *const Plan,
    storage: *const NeoGuestWorklistBuffer,
    storage_count: usize,
    error: *mut c_char,
    error_cap: usize,
    ranges: fn(&Plan) -> &[Range<u64>; PLANES],
    execute: fn(&Device, &Plan, [&[u8]; PREIMAGES]) -> Result<[Vec<u8>; PLANES], String>,
) -> i32 {
    let protected = [
        (renderer.cast::<u8>().cast_const(), size_of::<NeoRenderer>()),
        (plan.cast::<u8>(), size_of::<Plan>()),
        (
            storage.cast::<u8>(),
            size_of::<[NeoGuestWorklistBuffer; PLANES]>(),
        ),
    ];
    if protected
        .iter()
        .any(|&(base, size)| host_overlap(base, size, error.cast(), error_cap))
    {
        return INVALID_ARGUMENT;
    }
    if renderer.is_null()
        || !renderer.is_aligned()
        || plan.is_null()
        || !plan.is_aligned()
        || storage.is_null()
        || !storage.is_aligned()
        || storage_count != PLANES
    {
        return call(error, error_cap, || {
            Err(invalid(format!(
                "invalid {profile} renderer, plan or storage"
            )))
        });
    }
    let storage = unsafe { storage.cast::<[NeoGuestWorklistBuffer; PLANES]>().read() };
    for (i, slot) in storage.iter().enumerate() {
        if host_overlap(slot.bytes, slot.size, error.cast(), error_cap)
            || protected
                .iter()
                .any(|&(base, size)| host_overlap(slot.bytes, slot.size, base, size))
            || storage[..i]
                .iter()
                .any(|other| host_overlap(slot.bytes, slot.size, other.bytes, other.size))
        {
            return INVALID_ARGUMENT;
        }
    }
    call(error, error_cap, || {
        let plan = unsafe { &*plan };
        if !storage.iter().zip(ranges(plan)).all(|(slot, range)| {
            !slot.bytes.is_null()
                && slot.address == range.start
                && slot.size as u64 == range.end - range.start
        }) {
            return Err(invalid(format!(
                "{profile} storage differs from the sealed plan"
            )));
        }
        let previous = std::array::from_fn(|index| {
            let slot = storage[index];
            unsafe { std::slice::from_raw_parts(slot.bytes, slot.size) }
        });
        let device = unsafe { &*renderer }.platform.device();
        let result = execute(device, plan, previous).map_err(|message| (GPU_ERROR, message))?;
        if storage
            .iter()
            .zip(&result)
            .any(|(slot, bytes)| slot.size != bytes.len())
        {
            return Err((
                INTERNAL_ERROR,
                format!("{profile} returned a different writeback extent"),
            ));
        }
        for (slot, bytes) in storage.into_iter().zip(&result) {
            unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), slot.bytes, slot.size) };
        }
        Ok(())
    })
}

/// # Safety
/// Requests, code and callback must remain live throughout this call. The
/// callback reads ordered guest memory. The plan pointer, five writable
/// range slots and error storage must be disjoint from one another and inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_tile_list_setup(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestTileListSetupPlan,
    output_ranges: *mut NeoGuestBufferRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        prepare_plan::<{ setup::SHADER_DWORDS * 4 }, 5, _>(
            "tile-list setup",
            request,
            code,
            code_dwords,
            read,
            userdata,
            output_plan,
            output_ranges,
            error,
            error_cap,
            |request, code, read| {
                setup::prepare(request, code, read).map(NeoGuestTileListSetupPlan)
            },
            |plan| plan.0.outputs(),
        )
    }
}

/// # Safety
/// The renderer must be serialized and the sealed plan must remain live.
/// Five writable, mutually disjoint slots must match the prepared ranges.
/// The first two slots contain readable, ordered argument-record preimages.
/// All slots must be disjoint from metadata, plan, renderer and error storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_tile_list_setup(
    renderer: *mut NeoRenderer,
    plan: *const NeoGuestTileListSetupPlan,
    storage: *const NeoGuestWorklistBuffer,
    storage_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        execute_plan(
            "tile-list setup",
            renderer,
            plan,
            storage,
            storage_count,
            error,
            error_cap,
            |plan| plan.0.outputs(),
            |device, plan, previous| setup::execute(device, &plan.0, previous),
        )
    }
}

/// # Safety
/// A non-null plan must still be live and exclusively owned by this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_destroy_guest_tile_list_setup(
    plan: *mut NeoGuestTileListSetupPlan,
) {
    if !plan.is_null() {
        drop(unsafe { Box::from_raw(plan) });
    }
}

/// # Safety
/// Requests, code and callback must remain live throughout this call. The
/// callback reads ordered guest memory. The plan pointer, three writable
/// range slots and error storage must be disjoint from one another and inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_tile_list_raster_setup(
    request: *const NeoGuestImageOpRequest,
    code: *const u32,
    code_dwords: usize,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestTileListRasterSetupPlan,
    output_ranges: *mut NeoGuestBufferRange,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        prepare_plan::<{ raster::SHADER_DWORDS * 4 }, 3, _>(
            "tile-list raster setup",
            request,
            code,
            code_dwords,
            read,
            userdata,
            output_plan,
            output_ranges,
            error,
            error_cap,
            |request, code, read| {
                raster::prepare(request, code, read).map(NeoGuestTileListRasterSetupPlan)
            },
            |plan| plan.0.outputs(),
        )
    }
}

/// # Safety
/// The renderer must be serialized and the sealed plan must remain live.
/// Three writable and mutually disjoint slots must match the prepared ranges
/// and contain their readable, ordered preimages. All slots must be disjoint
/// from metadata, plan, renderer and error storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_tile_list_raster_setup(
    renderer: *mut NeoRenderer,
    plan: *const NeoGuestTileListRasterSetupPlan,
    storage: *const NeoGuestWorklistBuffer,
    storage_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        execute_plan(
            "tile-list raster setup",
            renderer,
            plan,
            storage,
            storage_count,
            error,
            error_cap,
            |plan| plan.0.outputs(),
            |device, plan, previous| raster::execute(device, &plan.0, previous),
        )
    }
}

/// # Safety
/// A non-null plan must still be live and exclusively owned by this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_destroy_guest_tile_list_raster_setup(
    plan: *mut NeoGuestTileListRasterSetupPlan,
) {
    if !plan.is_null() {
        drop(unsafe { Box::from_raw(plan) });
    }
}
