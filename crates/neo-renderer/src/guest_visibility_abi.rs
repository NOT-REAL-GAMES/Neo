//! Checked snapshots and retired writes for native visibility dispatches.

use crate::guest_alpha8_abi::host_overlap;
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_image_ops_abi::{NeoGuestImageOpRequest, read_arguments};
use crate::guest_rectangle::invalid;
use crate::guest_scene_light_abi::NeoGuestSceneRead;
use crate::{GPU_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::{
    guest_bb3b, guest_hdr_dispatch_args as hdr_args, guest_hdr_pack as hdr_pack,
    guest_visibility as visibility,
};
use std::{
    ffi::{c_char, c_void},
    ops::Range,
    ptr,
};

pub enum NeoGuestVisibilityPlan {
    Append(visibility::Plan),
    Append2a1b(visibility::Append2a1bPlan),
    Feedback(visibility::Feedback292fPlan),
    Bb3b(guest_bb3b::Plan, [Range<u64>; 4]),
    HdrArguments(hdr_args::Plan),
    HdrPack(hdr_pack::Plan, [Range<u64>; 1]),
    Weighted(visibility::Weighted691bPlan),
    WeightedD772(visibility::WeightedD772Plan),
    Completion70f0(visibility::Completion70f0Plan),
    Final9647(visibility::Final9647Plan),
    Indirect(visibility::Indirect6d9fPlan, Vec<Range<u64>>),
}

impl NeoGuestVisibilityPlan {
    fn writable_ranges(&self) -> &[Range<u64>] {
        match self {
            Self::Append(plan) => plan.writable_ranges(),
            Self::Append2a1b(plan) => plan.writable_ranges(),
            Self::Feedback(plan) => plan.writable_ranges(),
            Self::Bb3b(_, ranges) => ranges,
            Self::HdrArguments(plan) => plan.output_ranges(),
            Self::HdrPack(_, ranges) => ranges,
            Self::Weighted(plan) => plan.writable_ranges(),
            Self::WeightedD772(plan) => plan.writable_ranges(),
            Self::Completion70f0(plan) => plan.writable_ranges(),
            Self::Final9647(plan) => plan.writable_ranges(),
            Self::Indirect(_, ranges) => ranges,
        }
    }
}

pub struct NeoGuestVisibilityOutput {
    raw: visibility::Output,
    indexed_receipts: Vec<visibility::IndexedInstanceReceipt>,
}

#[repr(C)]
#[derive(Default)]
pub struct NeoGuestVisibilityViews {
    arguments: NeoGuestBufferRange,
    count_plane: NeoGuestBufferRange,
    append_list: NeoGuestBufferRange,
    writable_count: usize,
}

#[repr(C)]
pub struct NeoGuestVisibilityResult {
    indirect_groups: [u32; 3],
    reserved: u32,
    write_count: usize,
}

#[repr(C)]
pub struct NeoGuestVisibilityWrite {
    range: NeoGuestBufferRange,
    data: *const u8,
}

#[repr(C)]
pub struct NeoGuestVisibilityIndexedReceipt {
    instance_word_va: u64,
    remap: NeoGuestBufferRange,
    instances: u32,
    reserved: u32,
}

fn valid_pointer<T>(out: *const T) -> bool {
    !out.is_null() && out.is_aligned()
}

unsafe fn prepare<const SHADER_BYTES: usize>(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    read: Option<NeoGuestSceneRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestVisibilityPlan,
    output_views: *mut NeoGuestVisibilityViews,
    error: *mut c_char,
    error_cap: usize,
    make_plan: impl FnOnce(
        &visibility::Request,
        &[u8],
        &mut dyn FnMut(visibility::ReadKind, u64, &mut [u8]) -> Result<(), String>,
    ) -> Result<NeoGuestVisibilityPlan, String>,
) -> i32 {
    let outputs = [
        (
            output_plan.cast::<u8>(),
            size_of::<*mut NeoGuestVisibilityPlan>(),
        ),
        (
            output_views.cast::<u8>(),
            size_of::<NeoGuestVisibilityViews>(),
        ),
    ];
    if host_overlap(outputs[0].0, outputs[0].1, outputs[1].0, outputs[1].1)
        || outputs
            .iter()
            .any(|&(out, size)| host_overlap(out, size, error.cast(), error_cap))
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if !valid_pointer(output_plan)
            || !valid_pointer(output_views)
            || outputs.iter().any(|&(out, size)| {
                host_overlap(
                    out,
                    size,
                    request.cast(),
                    size_of::<NeoGuestImageOpRequest>(),
                ) || host_overlap(out, size, shader.cast(), SHADER_BYTES)
            })
        {
            return Err(invalid("invalid visibility plan output slots"));
        }
        unsafe { output_plan.write(ptr::null_mut()) };
        let read = read.ok_or_else(|| invalid("visibility requires a checked guest reader"))?;
        let (request, code) =
            unsafe { read_arguments::<SHADER_BYTES>(request, shader, shader_dwords) }?;
        let launch = visibility::Request {
            groups: request.groups,
            threads: request.threads,
            initiator: request.initiator,
            rsrc: [request.rsrc1, request.rsrc2, request.rsrc3],
            user: request.user_data[..7].try_into().unwrap(),
        };
        let plan = make_plan(&launch, &code, &mut |kind, address, bytes| {
            if unsafe {
                read(
                    userdata,
                    kind as u32,
                    address,
                    bytes.as_mut_ptr(),
                    bytes.len(),
                )
            } == 1
            {
                Ok(())
            } else {
                Err(format!(
                    "missing ordered visibility range {address:#x}+{:#x} (kind {})",
                    bytes.len(),
                    kind as u32
                ))
            }
        })
        .map_err(invalid)?;
        let mut views = NeoGuestVisibilityViews {
            writable_count: plan.writable_ranges().len(),
            ..NeoGuestVisibilityViews::default()
        };
        match &plan {
            NeoGuestVisibilityPlan::Append(plan) => {
                views.arguments = plan.arguments().into();
                views.count_plane = plan.count_plane().into();
                views.append_list = plan.append_list().into();
            }
            NeoGuestVisibilityPlan::Append2a1b(plan) => {
                views.arguments = plan.arguments().into();
                views.count_plane = plan.count_plane().into();
                views.append_list = plan.append_list().into();
            }
            NeoGuestVisibilityPlan::Final9647(plan) => {
                views.arguments = plan.arguments().into();
                views.count_plane = plan.count_plane().into();
                views.append_list = plan.append_list().into();
            }
            NeoGuestVisibilityPlan::Bb3b(plan, _) => {
                views.count_plane = plan.output_ranges()[1].clone().into();
                views.append_list = plan.output_ranges()[2].clone().into();
            }
            NeoGuestVisibilityPlan::HdrPack(plan, _) => {
                views.count_plane = plan.counts_range().clone().into();
                views.append_list = plan.input_range().clone().into();
            }
            NeoGuestVisibilityPlan::HdrArguments(plan) => {
                views.arguments = plan.arguments_range().clone().into();
                views.count_plane = plan.counts_range().clone().into();
            }
            NeoGuestVisibilityPlan::Feedback(_)
            | NeoGuestVisibilityPlan::Weighted(_)
            | NeoGuestVisibilityPlan::WeightedD772(_)
            | NeoGuestVisibilityPlan::Completion70f0(_)
            | NeoGuestVisibilityPlan::Indirect(_, _) => {}
        }
        unsafe {
            output_views.write(views);
            output_plan.write(Box::into_raw(Box::new(plan)));
        }
        Ok(())
    })
}

/// # Safety
/// The request and shader must remain readable during preparation. The callback
/// must supply ordered snapshots of the original inputs and output preimages.
/// The output slots must be writable and disjoint from all other arguments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_bb3b(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    read: Option<NeoGuestSceneRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestVisibilityPlan,
    output_views: *mut NeoGuestVisibilityViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        prepare::<{ guest_bb3b::SHADER_BYTES }>(
            request,
            shader,
            shader_dwords,
            read,
            userdata,
            output_plan,
            output_views,
            error,
            error_cap,
            |launch, code, reader| {
                let [rsrc1, rsrc2, rsrc3] = launch.rsrc;
                let request = guest_bb3b::Request {
                    groups: launch.groups,
                    threads: launch.threads,
                    start: [0; 3],
                    registers: [launch.initiator, rsrc1, rsrc2, rsrc3],
                    user: launch.user[..4].try_into().unwrap(),
                };
                guest_bb3b::prepare(&request, code, |kind, address, bytes| {
                    let role = match kind {
                        guest_bb3b::ReadKind::Immutable => visibility::ReadKind::Ordinary,
                        guest_bb3b::ReadKind::OutputPreimage => visibility::ReadKind::ArenaState,
                    };
                    reader(role, address, bytes)
                })
                .map(|plan| {
                    let mut ranges = plan.output_ranges().clone();
                    ranges.sort_unstable_by_key(|range| range.start);
                    NeoGuestVisibilityPlan::Bb3b(plan, ranges)
                })
            },
        )
    }
}

/// # Safety
/// The request and shader must remain readable during preparation. The reader
/// supplies ordered current counts and the argument preimage. Output storage
/// must be writable and disjoint from all inputs and other outputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_hdr_dispatch_args(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    stage: u32,
    read: Option<NeoGuestSceneRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestVisibilityPlan,
    output_views: *mut NeoGuestVisibilityViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        prepare::<{ hdr_args::SHADER_BYTES }>(
            request,
            shader,
            shader_dwords,
            read,
            userdata,
            output_plan,
            output_views,
            error,
            error_cap,
            |launch, code, reader| {
                let stage = match stage {
                    0 => hdr_args::Stage::Initial,
                    1 => hdr_args::Stage::Followup,
                    _ => return Err("unknown HDR dispatch arguments stage".into()),
                };
                let [rsrc1, rsrc2, rsrc3] = launch.rsrc;
                let request = hdr_args::Request {
                    groups: launch.groups,
                    threads: launch.threads,
                    start: [0; 3],
                    registers: [launch.initiator, rsrc1, rsrc2, rsrc3],
                    user: launch.user[..4].try_into().unwrap(),
                };
                hdr_args::prepare(stage, &request, code, |kind, address, bytes| {
                    let role = match kind {
                        hdr_args::ReadKind::Immutable => visibility::ReadKind::Ordinary,
                        hdr_args::ReadKind::RetiredCounts => {
                            visibility::ReadKind::InitializedCounts
                        }
                        hdr_args::ReadKind::ArgumentsPreimage => {
                            visibility::ReadKind::InitializedArguments
                        }
                    };
                    reader(role, address, bytes)
                })
                .map(NeoGuestVisibilityPlan::HdrArguments)
            },
        )
    }
}

/// # Safety
/// The original request and shader must remain readable during preparation. The reader
/// supplies current retired input and count views, and a complete writable destination preimage.
/// Output storage must be writable and disjoint from all input and output arguments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_hdr_pack(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    read: Option<NeoGuestSceneRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestVisibilityPlan,
    output_views: *mut NeoGuestVisibilityViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        prepare::<{ hdr_pack::SHADER_BYTES }>(
            request,
            shader,
            shader_dwords,
            read,
            userdata,
            output_plan,
            output_views,
            error,
            error_cap,
            |launch, code, reader| {
                let [rsrc1, rsrc2, rsrc3] = launch.rsrc;
                let request = hdr_pack::Request {
                    groups: launch.groups,
                    threads: launch.threads,
                    start: [0; 3],
                    registers: [launch.initiator, rsrc1, rsrc2, rsrc3],
                    user: launch.user[..5].try_into().unwrap(),
                };
                hdr_pack::prepare(&request, code, |kind, address, bytes| {
                    let role = match kind {
                        hdr_pack::ReadKind::Immutable => visibility::ReadKind::Ordinary,
                        hdr_pack::ReadKind::RetiredInput => visibility::ReadKind::AppendList,
                        hdr_pack::ReadKind::RetiredCounts => {
                            visibility::ReadKind::InitializedCounts
                        }
                        hdr_pack::ReadKind::OutputPreimage => visibility::ReadKind::ArenaState,
                    };
                    reader(role, address, bytes)
                })
                .map(|plan| {
                    let range = plan.output_range().clone();
                    NeoGuestVisibilityPlan::HdrPack(plan, [range])
                })
            },
        )
    }
}

/// # Safety
/// The request and shader must remain readable during preparation. The callback
/// must supply ordered immutable snapshots and cannot unwind. Output storage is
/// writable and disjoint from the callback state, inputs and other outputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_visibility_bfe7(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    read: Option<NeoGuestSceneRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestVisibilityPlan,
    output_views: *mut NeoGuestVisibilityViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        prepare::<{ visibility::BFE7_SHADER_BYTES }>(
            request,
            shader,
            shader_dwords,
            read,
            userdata,
            output_plan,
            output_views,
            error,
            error_cap,
            |launch, code, reader| {
                visibility::prepare_bfe7(launch, code, reader).map(NeoGuestVisibilityPlan::Append)
            },
        )
    }
}

/// # Safety
/// Same requirements as `neo_renderer_prepare_guest_visibility_bfe7`. The caller
/// supplies the append count and current bytes from retired queue operations.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_visibility_bfe7_after_append(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    first_record: u32,
    read: Option<NeoGuestSceneRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestVisibilityPlan,
    output_views: *mut NeoGuestVisibilityViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        prepare::<{ visibility::BFE7_SHADER_BYTES }>(
            request,
            shader,
            shader_dwords,
            read,
            userdata,
            output_plan,
            output_views,
            error,
            error_cap,
            |launch, code, reader| {
                visibility::prepare_bfe7_after_append(launch, code, first_record, reader)
                    .map(NeoGuestVisibilityPlan::Append)
            },
        )
    }
}

/// # Safety
/// Same requirements as `neo_renderer_prepare_guest_visibility_bfe7`. The caller
/// supplies the append count and current bytes from retired queue operations.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_visibility_9647_after_append(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    first_record: u32,
    read: Option<NeoGuestSceneRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestVisibilityPlan,
    output_views: *mut NeoGuestVisibilityViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        prepare::<{ visibility::FINAL_9647_SHADER_BYTES }>(
            request,
            shader,
            shader_dwords,
            read,
            userdata,
            output_plan,
            output_views,
            error,
            error_cap,
            |launch, code, reader| {
                visibility::prepare_9647_after_append(launch, code, first_record, reader)
                    .map(NeoGuestVisibilityPlan::Final9647)
            },
        )
    }
}

/// # Safety
/// Same requirements as `neo_renderer_prepare_guest_visibility_bfe7`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_visibility_2a1b(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    read: Option<NeoGuestSceneRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestVisibilityPlan,
    output_views: *mut NeoGuestVisibilityViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        prepare::<{ visibility::APPEND_2A1B_SHADER_BYTES }>(
            request,
            shader,
            shader_dwords,
            read,
            userdata,
            output_plan,
            output_views,
            error,
            error_cap,
            |launch, code, reader| {
                visibility::prepare_2a1b(launch, code, reader)
                    .map(NeoGuestVisibilityPlan::Append2a1b)
            },
        )
    }
}

/// # Safety
/// Same requirements as `neo_renderer_prepare_guest_visibility_bfe7`. The caller
/// supplies the append count and current bytes from retired queue operations.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_visibility_2a1b_after_append(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    first_record: u32,
    read: Option<NeoGuestSceneRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestVisibilityPlan,
    output_views: *mut NeoGuestVisibilityViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        prepare::<{ visibility::APPEND_2A1B_SHADER_BYTES }>(
            request,
            shader,
            shader_dwords,
            read,
            userdata,
            output_plan,
            output_views,
            error,
            error_cap,
            |launch, code, reader| {
                visibility::prepare_2a1b_after_append(launch, code, first_record, reader)
                    .map(NeoGuestVisibilityPlan::Append2a1b)
            },
        )
    }
}

/// # Safety
/// Same requirements as `neo_renderer_prepare_guest_visibility_bfe7`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_visibility_292f(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    read: Option<NeoGuestSceneRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestVisibilityPlan,
    output_views: *mut NeoGuestVisibilityViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        prepare::<{ visibility::FEEDBACK_292F_SHADER_BYTES }>(
            request,
            shader,
            shader_dwords,
            read,
            userdata,
            output_plan,
            output_views,
            error,
            error_cap,
            |launch, code, reader| {
                visibility::prepare_292f(launch, code, reader).map(NeoGuestVisibilityPlan::Feedback)
            },
        )
    }
}

/// # Safety
/// Same requirements as `neo_renderer_prepare_guest_visibility_bfe7`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_visibility_691b(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    read: Option<NeoGuestSceneRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestVisibilityPlan,
    output_views: *mut NeoGuestVisibilityViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        prepare::<{ visibility::WEIGHTED_691B_SHADER_BYTES }>(
            request,
            shader,
            shader_dwords,
            read,
            userdata,
            output_plan,
            output_views,
            error,
            error_cap,
            |launch, code, reader| {
                visibility::prepare_691b(launch, code, reader).map(NeoGuestVisibilityPlan::Weighted)
            },
        )
    }
}

/// # Safety
/// Same requirements as `neo_renderer_prepare_guest_visibility_bfe7`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_visibility_d772(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    read: Option<NeoGuestSceneRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestVisibilityPlan,
    output_views: *mut NeoGuestVisibilityViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        prepare::<{ visibility::WEIGHTED_D772_SHADER_BYTES }>(
            request,
            shader,
            shader_dwords,
            read,
            userdata,
            output_plan,
            output_views,
            error,
            error_cap,
            |launch, code, reader| {
                visibility::prepare_d772(launch, code, reader)
                    .map(NeoGuestVisibilityPlan::WeightedD772)
            },
        )
    }
}

/// # Safety
/// Same requirements as `neo_renderer_prepare_guest_visibility_bfe7`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_visibility_70f0(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    read: Option<NeoGuestSceneRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestVisibilityPlan,
    output_views: *mut NeoGuestVisibilityViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        prepare::<{ visibility::COMPLETION_70F0_SHADER_BYTES }>(
            request,
            shader,
            shader_dwords,
            read,
            userdata,
            output_plan,
            output_views,
            error,
            error_cap,
            |launch, code, reader| {
                visibility::prepare_70f0(launch, code, reader)
                    .map(NeoGuestVisibilityPlan::Completion70f0)
            },
        )
    }
}

#[repr(C)]
pub struct NeoGuestVisibilityAllocator {
    counts_guest_va: u64,
    counts_before: *const u8,
    counts_bytes: usize,
    cursor_before: u32,
    cursor_after: u32,
}

/// # Safety
/// The request, shader and allocator snapshots remain readable throughout the
/// call. Output slots are writable and disjoint from inputs and callback state.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_prepare_guest_visibility_6d9f(
    request: *const NeoGuestImageOpRequest,
    shader: *const u32,
    shader_dwords: usize,
    arguments_guest_va: u64,
    allocator: *const NeoGuestVisibilityAllocator,
    read: Option<NeoGuestSceneRead>,
    userdata: *mut c_void,
    output_plan: *mut *mut NeoGuestVisibilityPlan,
    output_views: *mut NeoGuestVisibilityViews,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if !valid_pointer(allocator)
        || host_overlap(
            allocator.cast(),
            size_of::<NeoGuestVisibilityAllocator>(),
            error.cast(),
            error_cap,
        )
    {
        return INVALID_ARGUMENT;
    }
    let allocator = unsafe { &*allocator };
    let counts_pointer = allocator.counts_before;
    let counts_bytes = allocator.counts_bytes;
    if counts_pointer.is_null()
        || counts_bytes == 0
        || !counts_bytes.is_multiple_of(size_of::<u32>())
        || counts_bytes > (1 << 18) * size_of::<u32>()
        || counts_pointer.addr().checked_add(counts_bytes).is_none()
        || host_overlap(counts_pointer, counts_bytes, error.cast(), error_cap)
    {
        return INVALID_ARGUMENT;
    }
    let outputs = [
        (
            output_plan.cast::<u8>(),
            size_of::<*mut NeoGuestVisibilityPlan>(),
        ),
        (
            output_views.cast::<u8>(),
            size_of::<NeoGuestVisibilityViews>(),
        ),
    ];
    if outputs.iter().any(|&(out, bytes)| {
        host_overlap(out, bytes, counts_pointer, counts_bytes)
            || host_overlap(
                out,
                bytes,
                ptr::from_ref(allocator).cast(),
                size_of::<NeoGuestVisibilityAllocator>(),
            )
    }) {
        return INVALID_ARGUMENT;
    }
    let allocation = visibility::Allocator6d9f {
        counts_guest_va: allocator.counts_guest_va,
        counts_before: unsafe { std::slice::from_raw_parts(counts_pointer, counts_bytes) },
        cursor_before: allocator.cursor_before,
        cursor_after: allocator.cursor_after,
    };
    unsafe {
        prepare::<{ visibility::INDIRECT_6D9F_SHADER_BYTES }>(
            request,
            shader,
            shader_dwords,
            read,
            userdata,
            output_plan,
            output_views,
            error,
            error_cap,
            |launch, code, reader| {
                let plan =
                    visibility::prepare_6d9f(launch, arguments_guest_va, allocation, code, reader)?;
                let ranges = plan
                    .writable_regions()
                    .iter()
                    .map(|region| region.range.clone())
                    .collect();
                Ok(NeoGuestVisibilityPlan::Indirect(plan, ranges))
            },
        )
    }
}

/// # Safety
/// The plan is live. Both result slots are writable, aligned and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_guest_visibility_6d9f_region(
    plan: *const NeoGuestVisibilityPlan,
    index: usize,
    range: *mut NeoGuestBufferRange,
    kind: *mut u32,
) -> i32 {
    if !valid_pointer(plan)
        || !valid_pointer(range)
        || !valid_pointer(kind)
        || host_overlap(
            range.cast(),
            size_of::<NeoGuestBufferRange>(),
            kind.cast(),
            size_of::<u32>(),
        )
    {
        return INVALID_ARGUMENT;
    }
    let NeoGuestVisibilityPlan::Indirect(plan, _) = (unsafe { &*plan }) else {
        return INVALID_ARGUMENT;
    };
    let Some(region) = plan.writable_regions().get(index) else {
        return INVALID_ARGUMENT;
    };
    unsafe {
        range.write(region.range.clone().into());
        kind.write(region.kind as u32);
    }
    crate::OK
}

/// # Safety
/// A non-null plan must be live and exclusively owned by this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_destroy_guest_visibility_plan(
    plan: *mut NeoGuestVisibilityPlan,
) {
    if !plan.is_null() {
        unsafe { drop(Box::from_raw(plan)) };
    }
}

/// # Safety
/// The plan must remain readable. The range slot is writable and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_guest_visibility_range(
    plan: *const NeoGuestVisibilityPlan,
    index: usize,
    range: *mut NeoGuestBufferRange,
) -> i32 {
    if !valid_pointer(plan) || !valid_pointer(range) {
        return INVALID_ARGUMENT;
    }
    let Some(expected) = (unsafe { &*plan }).writable_ranges().get(index) else {
        return INVALID_ARGUMENT;
    };
    unsafe { range.write(expected.clone().into()) };
    crate::OK
}

/// # Safety
/// The handle and plan must remain live and renderer calls must be serialized.
/// Output storage is writable and disjoint from all other arguments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_visibility(
    renderer: *mut NeoRenderer,
    plan: *const NeoGuestVisibilityPlan,
    output: *mut *mut NeoGuestVisibilityOutput,
    result: *mut NeoGuestVisibilityResult,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let outputs = [
        (
            output.cast::<u8>(),
            size_of::<*mut NeoGuestVisibilityOutput>(),
        ),
        (result.cast::<u8>(), size_of::<NeoGuestVisibilityResult>()),
    ];
    if host_overlap(outputs[0].0, outputs[0].1, outputs[1].0, outputs[1].1)
        || outputs
            .iter()
            .any(|&(out, size)| host_overlap(out, size, error.cast(), error_cap))
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if !valid_pointer(renderer)
            || !valid_pointer(plan)
            || !valid_pointer(output)
            || !valid_pointer(result)
            || outputs.iter().any(|&(out, size)| {
                host_overlap(out, size, renderer.cast(), size_of::<NeoRenderer>())
                    || host_overlap(out, size, plan.cast(), size_of::<NeoGuestVisibilityPlan>())
            })
        {
            return Err(invalid("invalid visibility execution arguments"));
        }
        unsafe { output.write(ptr::null_mut()) };
        let device = unsafe { &*renderer }.platform.device();
        let mut indexed_receipts = Vec::new();
        let retired = match unsafe { &*plan } {
            NeoGuestVisibilityPlan::Append(plan) => visibility::execute(device, plan),
            NeoGuestVisibilityPlan::Append2a1b(plan) => {
                visibility::execute_2a1b_with_receipts(device, plan).map(|out| {
                    indexed_receipts = out.indexed_receipts;
                    out.raw
                })
            }
            NeoGuestVisibilityPlan::Feedback(plan) => {
                visibility::execute_292f_with_receipts(device, plan).map(|out| {
                    indexed_receipts = out.indexed_receipts;
                    out.raw
                })
            }
            NeoGuestVisibilityPlan::Bb3b(plan, _) => {
                guest_bb3b::execute(device, plan).map(|mut writes| {
                    writes.sort_unstable_by_key(|write| write.guest_va);
                    visibility::Output {
                        indirect_groups: [0; 3],
                        writes: writes
                            .into_iter()
                            .map(|write| visibility::Writeback {
                                guest_va: write.guest_va,
                                bytes: write.guest_bytes,
                            })
                            .collect(),
                    }
                })
            }
            NeoGuestVisibilityPlan::HdrArguments(plan) => {
                hdr_args::execute(device, plan).map(|writes| visibility::Output {
                    indirect_groups: [0; 3],
                    writes: writes
                        .into_iter()
                        .map(|write| visibility::Writeback {
                            guest_va: write.guest_va,
                            bytes: write.guest_bytes,
                        })
                        .collect(),
                })
            }
            NeoGuestVisibilityPlan::HdrPack(plan, _) => {
                hdr_pack::execute(device, plan).map(|write| visibility::Output {
                    indirect_groups: [0; 3],
                    writes: vec![visibility::Writeback {
                        guest_va: write.guest_va,
                        bytes: write.guest_bytes,
                    }],
                })
            }
            NeoGuestVisibilityPlan::Weighted(plan) => {
                visibility::execute_691b(device, plan).map(|writes| visibility::Output {
                    indirect_groups: [0; 3],
                    writes,
                })
            }
            NeoGuestVisibilityPlan::WeightedD772(plan) => visibility::execute_d772(device, plan)
                .map(|writes| visibility::Output {
                    indirect_groups: [0; 3],
                    writes,
                }),
            NeoGuestVisibilityPlan::Completion70f0(plan) => visibility::execute_70f0(device, plan)
                .map(|writes| visibility::Output {
                    indirect_groups: [0; 3],
                    writes,
                }),
            NeoGuestVisibilityPlan::Final9647(plan) => visibility::execute_9647(device, plan),
            NeoGuestVisibilityPlan::Indirect(plan, _) => visibility::execute_6d9f(device, plan)
                .map(|writes| visibility::Output {
                    indirect_groups: [0; 3],
                    writes,
                }),
        }
        .map_err(|error| (GPU_ERROR, error))?;
        let views = NeoGuestVisibilityResult {
            indirect_groups: retired.indirect_groups,
            reserved: 0,
            write_count: retired.writes.len(),
        };
        unsafe {
            result.write(views);
            output.write(Box::into_raw(Box::new(NeoGuestVisibilityOutput {
                raw: retired,
                indexed_receipts,
            })));
        }
        Ok(())
    })
}

/// # Safety
/// The output must remain readable. The write slot is writable and disjoint.
/// The returned bytes are immutable and borrowed until the output is destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_guest_visibility_write(
    output: *const NeoGuestVisibilityOutput,
    index: usize,
    write: *mut NeoGuestVisibilityWrite,
) -> i32 {
    if !valid_pointer(output) || !valid_pointer(write) {
        return INVALID_ARGUMENT;
    }
    let Some(native) = (unsafe { &*output }).raw.writes.get(index) else {
        return INVALID_ARGUMENT;
    };
    unsafe {
        write.write(NeoGuestVisibilityWrite {
            range: NeoGuestBufferRange {
                address: native.guest_va,
                bytes: native.bytes.len() as u64,
            },
            data: native.bytes.as_ptr(),
        });
    }
    crate::OK
}

/// # Safety
/// A non-null output must be live and readable for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_guest_visibility_indexed_receipt_count(
    output: *const NeoGuestVisibilityOutput,
) -> usize {
    if !valid_pointer(output) {
        return 0;
    }
    (unsafe { &*output }).indexed_receipts.len()
}

/// # Safety
/// The output must remain readable. The receipt is writable and disjoint from
/// the output and all its borrowed write bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_guest_visibility_indexed_receipt(
    output: *const NeoGuestVisibilityOutput,
    index: usize,
    receipt: *mut NeoGuestVisibilityIndexedReceipt,
) -> i32 {
    if !valid_pointer(output)
        || !valid_pointer(receipt)
        || host_overlap(
            output.cast(),
            size_of::<NeoGuestVisibilityOutput>(),
            receipt.cast(),
            size_of::<NeoGuestVisibilityIndexedReceipt>(),
        )
    {
        return INVALID_ARGUMENT;
    }
    let Some(native) = (unsafe { &*output }).indexed_receipts.get(index) else {
        return INVALID_ARGUMENT;
    };
    unsafe {
        receipt.write(NeoGuestVisibilityIndexedReceipt {
            instance_word_va: native.instance_word_va,
            remap: NeoGuestBufferRange {
                address: native.remap.start,
                bytes: native.remap.end - native.remap.start,
            },
            instances: native.instances,
            reserved: 0,
        });
    }
    crate::OK
}

/// # Safety
/// A non-null output must be live and exclusively owned by this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_destroy_guest_visibility_output(
    output: *mut NeoGuestVisibilityOutput,
) {
    if !output.is_null() {
        unsafe { drop(Box::from_raw(output)) };
    }
}

#[cfg(test)]
mod indexed_receipt_tests {
    use super::*;

    #[test]
    fn indexed_receipt_getter_preserves_raw_writeback() {
        let counter = 0x0010_509a_8bb4;
        let remap = 0x0010_4d8f_1600;
        let instances = 3u32;
        let output = NeoGuestVisibilityOutput {
            raw: visibility::Output {
                indirect_groups: [0, 1, 1],
                writes: vec![visibility::Writeback {
                    guest_va: counter,
                    bytes: instances.to_le_bytes().to_vec(),
                }],
            },
            indexed_receipts: vec![visibility::IndexedInstanceReceipt {
                instance_word_va: counter,
                remap: remap..remap + u64::from(instances) * 4,
                instances,
            }],
        };
        let mut receipt = NeoGuestVisibilityIndexedReceipt {
            instance_word_va: 0,
            remap: NeoGuestBufferRange {
                address: 0,
                bytes: 0,
            },
            instances: 0,
            reserved: u32::MAX,
        };
        assert_eq!(size_of::<NeoGuestVisibilityIndexedReceipt>(), 32);
        unsafe {
            assert_eq!(
                neo_renderer_guest_visibility_indexed_receipt_count(std::ptr::null()),
                0
            );
            assert_eq!(
                neo_renderer_guest_visibility_indexed_receipt_count(&output),
                1
            );
            assert_eq!(
                neo_renderer_guest_visibility_indexed_receipt(&output, 1, &mut receipt),
                INVALID_ARGUMENT
            );
            assert_eq!(receipt.reserved, u32::MAX);
            assert_eq!(
                neo_renderer_guest_visibility_indexed_receipt(&output, 0, &mut receipt),
                crate::OK
            );
            assert_eq!(receipt.instance_word_va, counter);
            assert_eq!(receipt.remap.address, remap);
            assert_eq!(receipt.remap.bytes, 12);
            assert_eq!(receipt.instances, instances);
            assert_eq!(receipt.reserved, 0);

            let mut raw = std::mem::MaybeUninit::uninit();
            assert_eq!(
                neo_renderer_guest_visibility_write(&output, 0, raw.as_mut_ptr()),
                crate::OK
            );
            let raw = raw.assume_init();
            assert_eq!(raw.range.address, counter);
            assert_eq!(raw.range.bytes, 4);
            assert_eq!(
                std::slice::from_raw_parts(raw.data, 4),
                instances.to_le_bytes()
            );
        }
    }
}
