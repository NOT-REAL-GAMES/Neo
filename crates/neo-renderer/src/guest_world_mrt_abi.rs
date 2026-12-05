#[path = "guest_world_mrt_indexed_abi.rs"]
mod indexed;

use crate::guest_alpha8_abi::host_overlap;
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_cull_abi::NeoGuestCullRead;
use crate::{Failure, GPU_ERROR, INVALID_ARGUMENT, NeoRenderer, call};
use neo_amd::hw::{gfx, guest_stencil::StencilLayout, guest_world_mrt};
use neo_amd::kernel::Gpu;
use neo_amd::{
    c94d_grouped, world_342b_mesh, world_3716, world_5a3d, world_a57e_mesh, world_c939, world_dither_mesh,
    world_gs6dce_mesh, world_gs7f03_mesh, world_gs9302_mesh, world_gs8661_mesh, world_material_slots,
    world_ordered_mesh, world_palette,
};
use std::{
    ffi::{c_char, c_void},
    mem::size_of,
    ops::Range,
    ptr, slice,
};

#[repr(C)]
pub struct NeoGuestWorldMrtRequest {
    struct_size: u32,
    reserved: u32,
    arguments: [u32; 4],
    list: NeoGuestBufferRange,
    gs_user_data: [u32; 32],
    ps_user_data: [u32; 32],
    stencil_reference: u32,
    sample_masks: [u32; 2],
}

#[repr(C)]
pub struct NeoGuestWorldMrtDraw {
    request: *const NeoGuestWorldMrtRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    read: Option<NeoGuestCullRead>,
    userdata: *mut c_void,
}

#[repr(C)]
pub struct NeoGuestWorldMrtPlanes<const N: usize = 5> {
    colors: [*mut u8; N],
    color_bytes: usize,
    linear_z: *mut u8,
    linear_z_bytes: usize,
    tiled_stencil: *mut u8,
    tiled_stencil_bytes: usize,
}

struct AceGroupedSource {
    arena: NeoGuestBufferRange,
    remaps: *const NeoGuestBufferRange,
    remap_count: usize,
}

fn invalid(message: impl Into<String>) -> Failure {
    (INVALID_ARGUMENT, message.into())
}

type ExternalMeshCheck = fn(
    &Gpu,
    world_342b_mesh::Snapshot<'_>,
    world_342b_mesh::Snapshot<'_>,
    world_342b_mesh::Snapshot<'_>,
    [u8; 4],
    u32,
    [u32; 4],
    world_342b_mesh::Snapshot<'_>,
) -> Result<Vec<world_342b_mesh::ExternalWindows>, String>;

fn check_external_mesh(
    gpu: &Gpu,
    check: ExternalMeshCheck,
    ordered_mesh_packed: [(u64, &[u8]); 3],
    control: [u8; 4],
    slot: u32,
    descriptor: [u32; 4],
    header: (u64, &[u8]),
) -> Result<Vec<[Range<u32>; 2]>, String> {
    let [ordered, mesh, packed] =
        ordered_mesh_packed.map(|(guest_va, bytes)| world_342b_mesh::Snapshot { guest_va, bytes });
    let header = world_342b_mesh::Snapshot {
        guest_va: header.0,
        bytes: header.1,
    };
    Ok(check(
        gpu, ordered, mesh, packed, control, slot, descriptor, header,
    )?
    .into_iter()
    .map(|span| [span.primary, span.secondary])
    .collect())
}

/// # Safety
/// The renderer, draw, shaders, request, and plane descriptions must be valid.
/// The callback must supply immutable ordered ranges synchronously and must not unwind.
/// All attachment buffers and error storage are valid, writable, and disjoint from the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_world_mrt(
    renderer: *mut NeoRenderer,
    draw: *const NeoGuestWorldMrtDraw,
    planes: *const NeoGuestWorldMrtPlanes,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe { execute_world(renderer, draw, planes, error, error_cap) }
}

/// # Safety
/// The same requirements as the original world draw entry point apply.
/// All six color planes must be initialized and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_world_mrt_extended(
    renderer: *mut NeoRenderer,
    draw: *const NeoGuestWorldMrtDraw,
    planes: *const NeoGuestWorldMrtPlanes<6>,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe { execute_world(renderer, draw, planes, error, error_cap) }
}

/// # Safety
/// The same storage requirements as the original world draw entry point apply.
/// Supply the released ACE arena and a readable array of its retired remap ranges.
/// Scope the ordered reader to the draw's authorized inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_world_mrt_ace_grouped(
    renderer: *mut NeoRenderer,
    draw: *const NeoGuestWorldMrtDraw,
    arena: NeoGuestBufferRange,
    remaps: *const NeoGuestBufferRange,
    remap_count: usize,
    planes: *const NeoGuestWorldMrtPlanes<3>,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    let source = AceGroupedSource {
        arena,
        remaps,
        remap_count,
    };
    unsafe {
        execute_batch(
            renderer,
            [draw],
            planes,
            Some(source),
            None,
            error,
            error_cap,
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_world_mrt_pair(
    renderer: *mut NeoRenderer,
    first: *const NeoGuestWorldMrtDraw,
    second: *const NeoGuestWorldMrtDraw,
    planes: *const NeoGuestWorldMrtPlanes,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        execute_batch(
            renderer,
            [first, second],
            planes,
            None,
            None,
            error,
            error_cap,
        )
    }
}

/// # Safety
/// The same storage and immutable input requirements as the pair entry point apply.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_world_mrt_quad(
    renderer: *mut NeoRenderer,
    first: *const NeoGuestWorldMrtDraw,
    second: *const NeoGuestWorldMrtDraw,
    third: *const NeoGuestWorldMrtDraw,
    fourth: *const NeoGuestWorldMrtDraw,
    planes: *const NeoGuestWorldMrtPlanes,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe {
        execute_batch(
            renderer,
            [first, second, third, fourth],
            planes,
            None,
            None,
            error,
            error_cap,
        )
    }
}

const WORLD_DEPTH_HISTORY_BYTES: usize = guest_world_mrt::WORLD_DEPTH_HISTORY_BYTES;
type DepthHistory = [u8; WORLD_DEPTH_HISTORY_BYTES];

/// # Safety
/// Supply a readable array of two or four valid draw pointers, immutable draw
/// inputs, and disjoint writable attachment planes, history, and error buffers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_world_mrt_with_depth_history(
    renderer: *mut NeoRenderer,
    draws: *const *const NeoGuestWorldMrtDraw,
    draw_count: usize,
    planes: *const NeoGuestWorldMrtPlanes,
    depth_history: *mut u8,
    depth_history_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if host_overlap(depth_history, depth_history_bytes, error.cast(), error_cap) {
        return INVALID_ARGUMENT;
    }
    if draws.is_null()
        || !draws.is_aligned()
        || depth_history.is_null()
        || depth_history_bytes != WORLD_DEPTH_HISTORY_BYTES
        || depth_history.addr().checked_add(depth_history_bytes).is_none()
        || !matches!(draw_count, 2 | 4)
        || host_overlap(
            depth_history,
            depth_history_bytes,
            draws.cast(),
            draw_count * size_of::<*const NeoGuestWorldMrtDraw>(),
        )
        || host_overlap(
            depth_history,
            depth_history_bytes,
            planes.cast(),
            size_of::<NeoGuestWorldMrtPlanes>(),
        )
        || host_overlap(
            depth_history,
            depth_history_bytes,
            renderer.cast(),
            size_of::<NeoRenderer>(),
        )
    {
        return call(error, error_cap, || {
            Err(invalid("invalid world MRT depth history or draw array"))
        });
    }
    let history = Some(depth_history.cast::<DepthHistory>());
    if draw_count == 2 {
        let draws = unsafe { draws.cast::<[_; 2]>().read() };
        unsafe { execute_batch(renderer, draws, planes, None, history, error, error_cap) }
    } else {
        let draws = unsafe { draws.cast::<[_; 4]>().read() };
        unsafe { execute_batch(renderer, draws, planes, None, history, error, error_cap) }
    }
}

unsafe fn execute_world<const N: usize>(
    renderer: *mut NeoRenderer,
    draw: *const NeoGuestWorldMrtDraw,
    planes: *const NeoGuestWorldMrtPlanes<N>,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    unsafe { execute_batch(renderer, [draw], planes, None, None, error, error_cap) }
}

unsafe fn execute_batch<const N: usize, const D: usize>(
    renderer: *mut NeoRenderer,
    draws: [*const NeoGuestWorldMrtDraw; D],
    planes: *const NeoGuestWorldMrtPlanes<N>,
    ace_source: Option<AceGroupedSource>,
    depth_history: Option<*mut DepthHistory>,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if planes.is_aligned()
        && let Some(planes) = unsafe { planes.as_ref() }
        && (planes
            .colors
            .iter()
            .any(|&plane| host_overlap(plane, planes.color_bytes, error.cast(), error_cap))
            || host_overlap(
                planes.linear_z,
                planes.linear_z_bytes,
                error.cast(),
                error_cap,
            )
            || host_overlap(
                planes.tiled_stencil,
                planes.tiled_stencil_bytes,
                error.cast(),
                error_cap,
            ))
    {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if renderer.is_null() || !renderer.is_aligned() || !planes.is_aligned() {
            return Err(invalid("misaligned world draw request or renderer"));
        }
        let planes =
            unsafe { planes.as_ref() }.ok_or_else(|| invalid("missing world draw attachments"))?;
        if let Some(history) = depth_history {
            let overlaps =
                |plane, size| host_overlap(history.cast(), WORLD_DEPTH_HISTORY_BYTES, plane, size);
            if planes
                .colors
                .iter()
                .any(|&plane| overlaps(plane, planes.color_bytes))
                || overlaps(planes.linear_z, planes.linear_z_bytes)
                || overlaps(planes.tiled_stencil, planes.tiled_stencil_bytes)
            {
                return Err(invalid("world MRT depth history overlaps an attachment"));
            }
        }
        let renderer = unsafe { &*renderer };
        let gpu = renderer.platform.gpu();
        let ace_source = if let Some(AceGroupedSource { arena, remaps, remap_count }) = ace_source {
            if (N, D) != (3, 1) || arena.address == 0 || arena.bytes == 0 {
                return Err(invalid(
                    "ACE world draw requires three targets and its released arena",
                ));
            }
            let end = arena
                .address
                .checked_add(arena.bytes)
                .filter(|&end| end <= 1 << 48)
                .ok_or_else(|| {
                    invalid("ACE world draw arena is outside the guest address space")
                })?;
            if !(1..=guest_world_mrt::MAX_ACE_REMAP_RANGES).contains(&remap_count)
                || remaps.is_null()
                || !remaps.is_aligned()
                || remaps.addr().checked_add(remap_count * size_of::<NeoGuestBufferRange>()).is_none()
            {
                return Err(invalid("invalid ACE world draw remap array"));
            }
            let retired_remaps = unsafe { slice::from_raw_parts(remaps, remap_count) }
                .iter()
                .map(|range| {
                    let remap_end = range
                        .address
                        .checked_add(range.bytes)
                        .filter(|&remap_end| remap_end <= end && range.bytes != 0)
                        .ok_or_else(|| invalid("invalid ACE world draw remap extent"))?;
                    if range.address < arena.address {
                        return Err(invalid("ACE world draw remap starts before its released arena"));
                    }
                    Ok(range.address..remap_end)
                })
                .collect::<Result<Vec<_>, Failure>>()?;
            Some((arena.address..end, retired_remaps))
        } else {
            None
        };
        let [width, height] = gfx::DEPTH_STENCIL_EXTENT;
        let stencil_layout = StencilLayout::new(width, height).map_err(invalid)?;
        let mut plans = Vec::with_capacity(D);
        for draw in draws {
            if !draw.is_aligned() {
                return Err(invalid("misaligned world draw"));
            }
            let draw = unsafe { draw.as_ref() }.ok_or_else(|| invalid("missing world draw"))?;
            let gs53ef = guest_world_mrt::is_gs53ef_shader_pair_size(draw.gs_dwords, draw.ps_dwords);
            if gs53ef && (N != 5 || D != 1 || ace_source.is_some()) {
                return Err(invalid("GS53EF requires a single five-target graphics cull draw"));
            }
            let gs907e = guest_world_mrt::is_gs907e_shader_pair_size(draw.gs_dwords, draw.ps_dwords);
            if gs907e && (N != 3 || D != 1 || ace_source.is_none()) {
                return Err(invalid("GS907E requires a single three-target ACE draw"));
            }
            let valid_shader_sizes = ((1..=4096).contains(&draw.gs_dwords)
                && (1..=4096).contains(&draw.ps_dwords))
                || (N == 5 && D == 1
                    && (guest_world_mrt::is_gs175d_shader_pair_size(draw.gs_dwords, draw.ps_dwords)
                        || guest_world_mrt::is_gsa209_shader_pair_size(draw.gs_dwords, draw.ps_dwords)))
                || (N == 6
                    && (guest_world_mrt::is_layered_5a3d_shader_pair_size(draw.gs_dwords, draw.ps_dwords)
                        || guest_world_mrt::is_a93a_shader_pair_size(draw.gs_dwords, draw.ps_dwords)));
            if !draw.request.is_aligned()
                || !draw.gs.is_aligned()
                || !draw.ps.is_aligned()
                || draw.gs.is_null()
                || draw.ps.is_null()
                || !valid_shader_sizes
            {
                return Err(invalid("invalid world draw shader or request storage"));
            }
            let request = unsafe { draw.request.as_ref() }
                .ok_or_else(|| invalid("missing world draw state"))?;
            if request.struct_size as usize != size_of::<NeoGuestWorldMrtRequest>()
                || request.reserved != 0
            {
                return Err(invalid("unsupported world draw request size or flags"));
            }
            let published_list = if request.list.address == 0 && request.list.bytes == 0 {
                None
            } else {
                let end = request
                    .list
                    .address
                    .checked_add(request.list.bytes)
                    .filter(|&end| request.list.address != 0 && end > request.list.address)
                    .ok_or_else(|| invalid("invalid retired world draw list range"))?;
                Some(request.list.address..end)
            };
            let read = draw
                .read
                .ok_or_else(|| invalid("world draw requires an ordered guest reader"))?;
            let inputs = [
                (draw.gs.cast::<u8>(), draw.gs_dwords * size_of::<u32>()),
                (draw.ps.cast::<u8>(), draw.ps_dwords * size_of::<u32>()),
                (
                    ptr::from_ref(draw).cast::<u8>(),
                    size_of::<NeoGuestWorldMrtDraw>(),
                ),
                (
                    ptr::from_ref(planes).cast::<u8>(),
                    size_of::<NeoGuestWorldMrtPlanes<N>>(),
                ),
                (
                    draw.request.cast::<u8>(),
                    size_of::<NeoGuestWorldMrtRequest>(),
                ),
            ];
            let attachments: Vec<_> = planes
                .colors
                .into_iter()
                .map(|plane| (plane, planes.color_bytes))
                .chain([
                    (planes.linear_z, planes.linear_z_bytes),
                    (planes.tiled_stencil, planes.tiled_stencil_bytes),
                ])
                .collect();
            if planes.color_bytes != gfx::WORLD_MRT_COLOR_BYTES
                || planes.linear_z_bytes != gfx::DEPTH_STENCIL_PIXELS * size_of::<u32>()
                || planes.tiled_stencil_bytes != stencil_layout.storage_bytes()
                || attachments
                    .iter()
                    .enumerate()
                    .any(|(index, &(base, bytes))| {
                        base.is_null()
                            || base.addr().checked_add(bytes).is_none()
                            || attachments[..index]
                                .iter()
                                .any(|&(other, length)| host_overlap(base, bytes, other, length))
                            || inputs
                                .iter()
                                .any(|&(other, length)| host_overlap(base, bytes, other, length))
                    })
            {
                return Err(invalid(
                    "world draw requires complete disjoint color, depth and stencil planes",
                ));
            }
            if let Some(history) = depth_history
                && inputs.iter().any(|&(base, bytes)| {
                    host_overlap(history.cast(), WORLD_DEPTH_HISTORY_BYTES, base, bytes)
                })
            {
                return Err(invalid("world MRT depth history overlaps a draw input"));
            }
            let gs = unsafe { slice::from_raw_parts(draw.gs, draw.gs_dwords) };
            let ps = unsafe { slice::from_raw_parts(draw.ps, draw.ps_dwords) };
            let gs74df = gs.len() == 956 && ps.len() == 852;
            if gs74df && (N != 5 || D != 1 || ace_source.is_some()) {
                return Err(invalid("GS74DF requires a single five-target folded ACE draw"));
            }
            let folded_74df = gs74df && request.gs_user_data[10] & 0xf800_0000 == 0x5800_0000;
            let fold3_74df = folded_74df && request.list.bytes == 12;
            let gs93f3 = gs.len() == 964 && ps.len() == 1096;
            let gs_selector_mode = request.gs_user_data[10] & 0xf800_0000;
            let folded_93f3 = gs93f3 && gs_selector_mode == 0x3800_0000;
            let fold8_93f3 = gs93f3 && gs_selector_mode == 0x5800_0000;
            if fold8_93f3
                && (N != 5 || D != 1 || ace_source.is_some()
                    || request.arguments != [2, 1, 0, 0] || request.list.bytes != 32)
            {
                return Err(invalid("GS93F3 needs two points and eight released folded entries"));
            }
            let request = guest_world_mrt::Request {
                arguments: request.arguments,
                published_list,
                gs_user_data: request.gs_user_data,
                ps_user_data: request.ps_user_data,
                raster: gfx::WorldMrtRaster {
                    stencil_reference: u8::try_from(request.stencil_reference)
                        .map_err(|_| invalid("invalid world draw stencil reference"))?,
                    sample_masks: request.sample_masks,
                },
            };
            let capture = |address, output: &mut [u8]| {
                if unsafe { read(draw.userdata, address, output.as_mut_ptr(), output.len()) } == 1 {
                    Ok(())
                } else {
                    Err(format!(
                        "ordered guest read rejected {address:#x}+{:#x}",
                        output.len()
                    ))
                }
            };
            // The GPU checks the same immutable resources retained by the draw plan.
            let mut gs53ef_selection = neo_amd::world_gs53ef_mesh::Selection::new(gpu);
            let plan =
                if let Some((arena, retired_remaps)) = &ace_source {
                    let mut check_gs907e = |input: guest_world_mrt::AceGroupedMeshInput<'_>| {
                        c94d_grouped::check_mesh_907e(gpu, input)
                    };
                    unsafe {
                        guest_world_mrt::prepare_ace_grouped(
                            request,
                            gs,
                            ps,
                            arena.clone(),
                            retired_remaps,
                            capture,
                            guest_world_mrt::AceGroupedChecks {
                                check_mesh: &mut |input| c94d_grouped::check_mesh(gpu, input),
                                check_mesh_907e: if gs907e { Some(&mut check_gs907e) } else { None },
                                select_row: &mut |role, word, count| {
                                    c94d_grouped::select_row(gpu, role, word, count)
                                },
                                select_materials: &mut |ids, words, records| {
                                    c94d_grouped::select_materials(gpu, ids, words, records)
                                },
                            },
                        )
                    }
                } else {
                    unsafe {
                        guest_world_mrt::prepare_with_native_resource_checks(
                    request,
                    gs,
                    ps,
                    capture,
                    guest_world_mrt::NativeResourceChecks {
                        check_gs5aaf: &mut neo_amd::world_gs_5aaf_mesh::Selection::new(gpu),
                        check_5dee_mesh: &mut |list, mesh, packed| {
                            world_ordered_mesh::check_5dee(gpu, list, mesh, packed)
                        },
                        select_e959_textures: &mut |material, layers, count| {
                            world_material_slots::select_e959_textures(gpu, material, layers, count)
                        },
                        check_eaf9_mesh: &mut |list, mesh, packed, width, atlas| {
                            world_ordered_mesh::check_eaf9(gpu, list, mesh, packed, width, atlas)
                        },
                        check_e075_mesh: &mut |list, mesh, packed, width, atlas, _secondary| {
                            world_ordered_mesh::check_e075(gpu, list, mesh, packed, width, atlas)
                        },
                        select_1e5e: &mut neo_amd::world_1e5e::Selection::new(gpu),
                        check_gsa209: &mut neo_amd::world_gs_a209_mesh::Selection::new(gpu),
                        check_gs53ef: if gs53ef {
                            Some(&mut gs53ef_selection)
                        } else {
                            None
                        },
                        check_gs175d: &mut neo_amd::world_gs175d_mesh::Selection::new(gpu),
                        select_ps3da5: &mut neo_amd::world_3da5::Selection::new(gpu),
                        check_f7ca_mesh: &mut |mesh, packed, points, width, attributes, grouped| {
                            let check = if grouped {
                                neo_amd::world_f7ca_mesh::check_grouped
                            } else {
                                neo_amd::world_f7ca_mesh::check
                            };
                            check(gpu, mesh, packed, points, width, attributes)
                        },
                        select_f7ca_group: &mut |selector, control| {
                            neo_amd::world_f7ca_mesh::select_group(gpu, selector, control)
                        },
                        select_f7ca_indexed_group: &mut |selector, control| {
                            let select = if folded_74df {
                                neo_amd::world_f7ca_mesh::select_74df_folded_group
                            } else if fold8_93f3 {
                                neo_amd::world_f7ca_mesh::select_93f3_folded8_group
                            } else if folded_93f3 {
                                neo_amd::world_f7ca_mesh::select_folded_group
                            } else {
                                neo_amd::world_f7ca_mesh::select_indexed_group
                            };
                            select(gpu, selector, control)
                        },
                        select_f7ca_indexed_token: &mut |token, header, remap_count| {
                            neo_amd::world_f7ca_mesh::select_indexed_token(
                                gpu, token, header, remap_count,
                            )
                        },
                        check_f7ca_indexed_mesh: &mut |mesh, packed, width, attribute, token| {
                            let check = if fold3_74df {
                                neo_amd::world_f7ca_mesh::check_74df_fold3_indexed
                            } else if folded_74df {
                                neo_amd::world_f7ca_mesh::check_74df_folded_indexed
                            } else if fold8_93f3 {
                                neo_amd::world_f7ca_mesh::check_93f3_fold8_indexed
                            } else if folded_93f3 {
                                neo_amd::world_f7ca_mesh::check_folded_indexed
                            } else {
                                neo_amd::world_f7ca_mesh::check_indexed
                            };
                            check(gpu, mesh, packed, width, attribute, token)
                        },
                        select_9302_group: &mut |selector, control| {
                            world_gs9302_mesh::select_group(gpu, selector, control)
                        },
                        check_9302_mesh:
                            &mut |mesh, packed, points, width, objects, defaults, count, grouped| {
                                world_gs9302_mesh::check(
                                    gpu, mesh, packed, points, width, objects, defaults, count, grouped,
                                )
                            },
                        select_7f03_group: &mut |selector, control| {
                            world_gs7f03_mesh::select_group(gpu, selector, control)
                        },
                        check_7f03_mesh: &mut |mesh, packed, width, objects, defaults, count| {
                            world_gs7f03_mesh::check(gpu, mesh, packed, width, objects, defaults, count)
                        },
                        select_6dce_remap_count: &mut |mesh, points, capacity| {
                            world_gs6dce_mesh::remap_count(gpu, mesh, points, capacity)
                        },
                        check_6dce_mesh: &mut |mesh, packed, points, width, objects, defaults, count, previous| {
                            world_gs6dce_mesh::check(
                                gpu, mesh, packed, points, width, objects, defaults, count, previous,
                            )
                        },
                        select_a57e_remap_count: &mut |header, points, capacity| {
                            world_a57e_mesh::remap_count(gpu, header, points, capacity)
                        },
                        check_a57e_mesh: &mut |mesh, packed, points, width, attributes| {
                            world_a57e_mesh::check(gpu, mesh, packed, points, width, attributes)
                        },
                        select_8661_group: &mut |selector, control| {
                            world_gs8661_mesh::select_group(gpu, selector, control)
                        },
                        check_8661_mesh: &mut |mesh, packed, width, attributes| {
                            world_gs8661_mesh::check(gpu, mesh, packed, width, attributes)
                        },
                        select_world_materials: &mut |materials, samplers, count| {
                            world_material_slots::select_world_materials(
                                gpu, materials, samplers, count,
                            )
                        },
                        select_terrain_materials: &mut |materials, samplers| {
                            world_material_slots::select_terrain_materials(gpu, materials, samplers)
                        },
                        select_342b_external: &mut |control| {
                            let selected = world_342b_mesh::select_external(gpu, control)?;
                            Ok((selected.scene_offset, selected.header_offset))
                        },
                        check_342b_mesh:
                            &mut |ordered_mesh_packed, control, slot, descriptor, header| {
                                check_external_mesh(
                                    gpu,
                                    world_342b_mesh::check,
                                    ordered_mesh_packed,
                                    control,
                                    slot,
                                    descriptor,
                                    header,
                                )
                            },
                        check_7aae_mesh:
                            &mut |ordered_mesh_packed, control, slot, descriptor, header| {
                                check_external_mesh(
                                    gpu,
                                    world_342b_mesh::check_7aae,
                                    ordered_mesh_packed,
                                    control,
                                    slot,
                                    descriptor,
                                    header,
                                )
                            },
                        select_a93a_dynamic: &mut |layers, c8, d8| match layers.len() {
                            0x28 => world_material_slots::select_a93a_short_dynamic(
                                gpu, layers.try_into().unwrap(), c8, d8,
                            ),
                            0xe0 => world_material_slots::select_a93a_two_layer_dynamic(
                                gpu, layers.try_into().unwrap(), c8, d8,
                            ),
                            0x344 => world_material_slots::select_a93a_active_dynamic(
                                gpu, layers.try_into().unwrap(), c8, d8,
                            ),
                            _ => Err("PSA93A dynamic snapshot length is unsupported".into()),
                        },
                        select_a93a_frame_record: &mut |record| {
                            world_material_slots::select_a93a_frame_record(gpu, record)
                        },
                        check_3ff2_mesh:
                            &mut |ordered_mesh_packed, control, slot, descriptor, header| {
                                check_external_mesh(
                                    gpu,
                                    world_342b_mesh::check_3ff2,
                                    ordered_mesh_packed,
                                    control,
                                    slot,
                                    descriptor,
                                    header,
                                )
                            },
                        select_c939: &mut world_c939::Selection::new(gpu),
                        check_bb19_mesh:
                            &mut |ordered_mesh_packed, control, slot, descriptor, header| {
                                check_external_mesh(
                                    gpu,
                                    world_342b_mesh::check_bb19,
                                    ordered_mesh_packed,
                                    control,
                                    slot,
                                    descriptor,
                                    header,
                                )
                            },
                        select_fe36: &mut world_3716::Selection::new(gpu),
                        check_5a3d_mesh: &mut |input| world_5a3d::check_mesh(gpu, input),
                        select_5a3d_row: &mut |operation, word, count| {
                            world_5a3d::select_row(gpu, operation, word, count)
                        },
                        select_3716: &mut world_3716::Selection::new(gpu),
                        select_dither_materials: &mut |materials| {
                            world_material_slots::select_86bc(gpu, materials)
                        },
                        check_dither_mesh: &mut |mesh, points, bytes, streams| {
                            world_dither_mesh::check(gpu, mesh, points, bytes, streams)
                        },
                        select_dither_row: &mut |record, step| {
                            world_dither_mesh::select_row(gpu, record, step)
                        },
                        check_ordered_mesh:
                            &mut |list, mesh, packed, width, selector, secondary| {
                                let check = if secondary {
                                    world_ordered_mesh::check_secondary
                                } else {
                                    world_ordered_mesh::check
                                };
                                check(gpu, list, mesh, packed, width, selector)
                            },
                        check_indexed_ordered_mesh:
                            &mut |list,
                                  mesh,
                                  packed,
                                  width,
                                  selector,
                                  transform_count,
                                  decal_uv_streams| {
                                let check = match decal_uv_streams {
                                    0 => world_ordered_mesh::check_indexed,
                                    1 => world_ordered_mesh::check_indexed_decal,
                                    2 => world_ordered_mesh::check_indexed_extended_decal,
                                    _ => return Err("unknown ordered mesh UV profile".into()),
                                };
                                check(gpu, list, mesh, packed, width, selector, transform_count)
                            },
                        check_dual_atlas_mesh: &mut |list, mesh, packed, width, selector| {
                            world_ordered_mesh::check_dual_atlas(
                                gpu, list, mesh, packed, width, selector,
                            )
                        },
                        check_palette_mesh:
                            &mut |profile,
                                  mesh,
                                  packed,
                                  points,
                                  bias,
                                  previous,
                                  count,
                                  width,
                                  selector| {
                                world_palette::check(
                                    gpu, profile, mesh, packed, points, bias, previous, count,
                                    width, selector,
                                )
                            },
                        select_palette_row: &mut |record, stage, count| {
                            world_palette::select_row(gpu, record, stage, count)
                        },
                    },
                )
                    }
                }
                .map_err(invalid)?;
            if plan.color_targets() != N {
                return Err(invalid(
                    "world draw color attachments do not match its shader exports",
                ));
            }
            plans.push(plan);
        }
        let plans: [guest_world_mrt::Plan; D] = plans
            .try_into()
            .map_err(|_| invalid("world batch draw count changed"))?;
        let device = renderer.platform.device();
        let gpu_error = |message| (GPU_ERROR, message);
        let context = device.context().map_err(gpu_error)?;
        let colors = planes
            .colors
            .map(|base| unsafe { slice::from_raw_parts(base, planes.color_bytes) });
        let depth = unsafe { slice::from_raw_parts(planes.linear_z, planes.linear_z_bytes) };
        let mut stencil =
            unsafe { slice::from_raw_parts(planes.tiled_stencil, planes.tiled_stencil_bytes) }
                .to_vec();
        let s8 = stencil_layout.read_guest(&stencil).map_err(invalid)?;
        let mut history = depth_history.map(|_| [0; WORLD_DEPTH_HISTORY_BYTES]);
        let mut completed = guest_world_mrt::execute_batch_for_readback(
            device, &context, plans, colors, depth, &s8, history.as_mut(),
        )
        .map_err(gpu_error)?;
        let output = completed.planes().map_err(gpu_error)?;
        stencil_layout
            .write_guest(output.s8, &mut stencil)
            .map_err(gpu_error)?;
        unsafe {
            for (plane, pixels) in planes.colors.into_iter().zip(output.colors) {
                ptr::copy_nonoverlapping(pixels.as_ptr(), plane, planes.color_bytes);
            }
            ptr::copy_nonoverlapping(output.z32.as_ptr(), planes.linear_z, planes.linear_z_bytes);
            ptr::copy_nonoverlapping(
                stencil.as_ptr(),
                planes.tiled_stencil,
                planes.tiled_stencil_bytes,
            );
            if let (Some(destination), Some(history)) = (depth_history, history) {
                destination.write(history);
            }
        }
        Ok(())
    })
}
