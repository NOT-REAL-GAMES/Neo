use crate::guest_alpha8_abi::{check_snapshots, host_overlap};
use crate::guest_composite::patch_resource;
use crate::guest_indexed::checked_indices;
use crate::guest_indexed_abi::read_request;
use crate::guest_rectangle::{
    DESCRIPTOR_TABLE_BYTES, METADATA_BYTES, Snapshot, data_range, invalid, read_target,
    snapshot_at, target_with_image, validate_vertex_fetch, word,
};
use crate::{
    Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestIndexedRequest,
    NeoGuestReadRange, NeoRenderer, borrow_guest_ranges, call,
};
use neo_amd::hw::{
    amdgpu::{DOMAIN_GTT, Device},
    gfx::{self, LinearRgba8Target, NggDataRange, NggIndexedDraw, NggIndexedNavigationDraw},
    guest_navigation_shader::{self as navigation, LoweredNavigation, Profile, Roots},
    guest_resources::{Access, GuestResources, GuestSpan},
};
use std::{ffi::c_char, ops::Range, ptr, slice};

const RGBA_BYTES: usize = navigation::ORDERED_ALPHA_BYTES * 4;

#[repr(C)]
pub struct NeoGuestNavigationInputs {
    pub struct_size: u32,
    pub sampler_index: u32,
    pub ps_global: u64,
    pub static_alpha: NeoGuestReadRange,
    pub ordered_alpha: NeoGuestReadRange,
}

struct Checked<'a> {
    programs: LoweredNavigation,
    roots: Roots,
    root_bytes: &'a [u8],
    index_bytes: u64,
}

fn ranges_overlap(first: &Range<u64>, second: &Range<u64>) -> bool {
    first.start < second.end && second.start < first.end
}

fn validate<'a>(
    request: &NeoGuestIndexedRequest,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'a>],
    inputs: &NeoGuestNavigationInputs,
    execute: bool,
) -> Result<Checked<'a>, Failure> {
    let profile = navigation::identify(gs, ps).map_err(invalid)?;
    if [request.width, request.height] != navigation::EXTENT
        || request.index_count > navigation::MAX_INDICES
        || request.index_count != request.max_index_count
        || [
            request.gs_rsrc1,
            request.gs_rsrc2,
            request.ps_rsrc1,
            request.ps_rsrc2,
        ] != profile.guest_resources()
        || !request.gs_constants_root.is_multiple_of(8)
        || !request.gs_descriptors.is_multiple_of(16)
        || !request.gs_metadata.is_multiple_of(8)
        || !inputs.ps_global.is_multiple_of(16)
    {
        return Err(invalid(
            "unsupported navigation indexed target, registers or roots",
        ));
    }
    check_snapshots(snapshots)?;
    let root = snapshot_at(snapshots, request.gs_constants_root, profile.srt_bytes())?;
    let global = snapshot_at(snapshots, inputs.ps_global, 16)?;
    let roots =
        navigation::describe_roots(profile, root, global, inputs.sampler_index).map_err(invalid)?;
    let sampler = snapshot_at(snapshots, roots.sampler.start, 16)?;
    let constants = roots.constants.start;
    snapshot_at(snapshots, constants, profile.constant_bytes())?;

    let metadata = snapshot_at(snapshots, request.gs_metadata, METADATA_BYTES)?;
    if std::array::from_fn(|i| word(metadata, i * 4)) != profile.vertex_metadata() {
        return Err(invalid("unsupported navigation vertex fetch metadata"));
    }
    let table = snapshot_at(snapshots, request.gs_descriptors, DESCRIPTOR_TABLE_BYTES)?;
    let expected_stride = match profile {
        Profile::DualAlpha => 20,
        Profile::TableAlpha => 16,
    };
    let [base_lo, base_hi, count, flags]: [u32; 4] = std::array::from_fn(|i| word(table, i * 4));
    let (index_bytes, max_vertex) = checked_indices(request, snapshots)?;
    if base_hi >> 16 != expected_stride || flags != 0x5204 || u32::from(max_vertex) >= count {
        return Err(invalid("unsupported navigation vertex descriptor"));
    }
    validate_vertex_fetch(
        request.gs_descriptors,
        request.gs_metadata,
        max_vertex,
        3,
        snapshots,
    )?;

    // Both PS descriptors will be rebound to private BOs. Their bytes must not
    // overlap any other live read, even if all original snapshots agree.
    let textures =
        request.gs_constants_root + 8..request.gs_constants_root + profile.srt_bytes() as u64;
    let vertex = u64::from(base_lo) | (u64::from(base_hi & 0xffff) << 32);
    let vertex_end = vertex + u64::from(u32::from(max_vertex) + 1) * u64::from(expected_stride);
    if [
        inputs.ps_global..inputs.ps_global + 16,
        roots.sampler.clone(),
        roots.constants.clone(),
        request.gs_descriptors..request.gs_descriptors + DESCRIPTOR_TABLE_BYTES as u64,
        request.gs_metadata..request.gs_metadata + METADATA_BYTES as u64,
        request.indices..request.indices + index_bytes as u64,
        vertex..vertex_end,
    ]
    .into_iter()
    .any(|read| ranges_overlap(&textures, &read))
    {
        return Err(invalid(
            "navigation image descriptor aliases a different shader input",
        ));
    }

    let raw = &inputs.static_alpha;
    match &roots.static_alpha {
        Some(view)
            if raw.address == view.base_field()
                && raw.size == navigation::STATIC_ALPHA_BYTES
                && !raw.bytes.is_null() => {}
        None if raw.address == 0 && raw.size == 0 && raw.bytes.is_null() => {}
        _ => {
            return Err(invalid(
                "navigation requires the exact static alpha plane for this pair",
            ));
        }
    }
    let ordered = &inputs.ordered_alpha;
    if ordered.address != roots.ordered_alpha.base_field()
        || ordered.size != navigation::ORDERED_ALPHA_BYTES
        || (execute && ordered.bytes.is_null())
    {
        return Err(invalid(
            "navigation requires the complete tightly packed ordered alpha plane",
        ));
    }
    let sampler = std::array::from_fn(|i| word(sampler, i * 4));
    let programs = navigation::lower(gs, ps, sampler).map_err(invalid)?;
    Ok(Checked {
        programs,
        roots,
        root_bytes: root,
        index_bytes: index_bytes as u64,
    })
}

fn gpu(error: String) -> Failure {
    (GPU_ERROR, error)
}

fn execute(
    device: &Device,
    request: &NeoGuestIndexedRequest,
    snapshots: &[Snapshot<'_>],
    inputs: &NeoGuestNavigationInputs,
    raw: Option<&[u8]>,
    ordered: &[u8],
    previous: &[u8],
    checked: Checked<'_>,
) -> Result<Vec<u8>, Failure> {
    let static_alpha = checked
        .roots
        .static_alpha
        .as_ref()
        .zip(raw)
        .map(|(view, data)| {
            navigation::bind_alpha(device, view, false, inputs.static_alpha.address, data)
        })
        .transpose()
        .map_err(gpu)?;
    let ordered_alpha = navigation::bind_alpha(
        device,
        &checked.roots.ordered_alpha,
        true,
        inputs.ordered_alpha.address,
        ordered,
    )
    .map_err(gpu)?;
    let replacement = static_alpha
        .iter()
        .chain([&ordered_alpha])
        .flat_map(|texture| texture.descriptor.into_iter().flat_map(u32::to_le_bytes))
        .collect::<Vec<_>>();
    let patched = patch_resource(
        snapshots,
        request.gs_constants_root + 8,
        &checked.root_bytes[8..],
        &replacement,
    )?;
    let spans = patched
        .iter()
        .map(|(guest_va, bytes)| GuestSpan {
            guest_va: *guest_va,
            bytes,
            access: Access::ReadOnly,
        })
        .collect::<Vec<_>>();
    let resources = GuestResources::bind(device, &spans).map_err(gpu)?;
    let lookup = |base, size, alignment| {
        resources
            .lookup(base, size, alignment)
            .map(data_range)
            .map_err(invalid)
    };
    let indices = lookup(request.indices, checked.index_bytes, 2)?;
    let profile = checked.programs.profile;
    let gs_constants_root = lookup(request.gs_constants_root, profile.srt_bytes() as u64, 8)?;
    let gs_constants = lookup(
        checked.roots.constants.start,
        profile.constant_bytes() as u64,
        16,
    )?;
    let gs_descriptors = lookup(request.gs_descriptors, DESCRIPTOR_TABLE_BYTES as u64, 16)?;
    let gs_metadata = lookup(request.gs_metadata, METADATA_BYTES as u64, 8)?;
    let ps_global = lookup(inputs.ps_global, 16, 16)?;
    let sampler = lookup(checked.roots.sampler.start, 16, 16)?;
    let roots = [
        indices,
        gs_constants_root,
        gs_constants,
        gs_descriptors,
        gs_metadata,
        ps_global,
        sampler,
    ]
    .map(|range| range.buffer.va);
    let vertex_buffers = resources
        .buffers()
        .filter(|buffer| !roots.contains(&buffer.va))
        .collect::<Vec<_>>();
    let texture_range = |buffer| NggDataRange {
        buffer,
        offset: 0,
        bytes: buffer.size,
    };
    let [width, height] = navigation::EXTENT;
    let layout = LinearRgba8Target::new(width, height).map_err(gpu)?;
    let mut target = target_with_image(device, &layout, previous).map_err(gpu)?;
    let mut geometry = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    let mut pixel = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    let gs = checked.programs.geometry.code;
    let ps = checked.programs.pixel.code;
    geometry.try_dwords().map_err(gpu)?[..gs.len()].copy_from_slice(&gs);
    pixel.try_dwords().map_err(gpu)?[..ps.len()].copy_from_slice(&ps);
    let context = device.context().map_err(gpu)?;
    // All reachable original shader ranges are checked. The only rebased reads are
    // the exact sampled planes, both retained with their descriptor BO through the fence.
    unsafe {
        gfx::draw_ngg_indexed_navigation(
            device,
            &context,
            &NggIndexedNavigationDraw {
                draw: NggIndexedDraw {
                    geometry: &geometry,
                    pixel: &pixel,
                    target: &target,
                    layout: &layout,
                    indices,
                    index_count: request.index_count,
                    gs_global: None,
                    gs_constants_root,
                    gs_descriptors,
                    gs_metadata,
                    gs_constants,
                    vertex_buffers: &vertex_buffers,
                },
                ps_global,
                sampler,
                static_alpha: static_alpha
                    .as_ref()
                    .map(|texture| texture_range(&texture.buffer)),
                ordered_alpha: texture_range(&ordered_alpha.buffer),
            },
            profile,
        )
    }
    .map_err(gpu)?;
    read_target(&mut target, &layout).map_err(gpu)
}

struct Args<'a> {
    request: NeoGuestIndexedRequest,
    gs: &'a [u32],
    ps: &'a [u32],
    snapshots: Vec<Snapshot<'a>>,
    inputs: &'a NeoGuestNavigationInputs,
}

unsafe fn arguments<'a>(
    request: *const NeoGuestIndexedRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    inputs: *const NeoGuestNavigationInputs,
) -> Result<Args<'a>, Failure> {
    if gs.is_null()
        || !gs.is_aligned()
        || ps.is_null()
        || !ps.is_aligned()
        || !matches!((gs_dwords, ps_dwords), (152, 44) | (192, 68))
        || ranges.is_null()
        || !ranges.is_aligned()
        || !(1..=64).contains(&range_count)
        || inputs.is_null()
        || !inputs.is_aligned()
    {
        return Err(invalid("invalid navigation shader or resource arguments"));
    }
    let struct_size = unsafe { ptr::addr_of!((*inputs).struct_size).read() } as usize;
    if struct_size < size_of::<NeoGuestNavigationInputs>() {
        return Err(invalid("navigation inputs are too small"));
    }
    Ok(Args {
        request: unsafe { read_request(request)? },
        gs: unsafe { slice::from_raw_parts(gs, gs_dwords) },
        ps: unsafe { slice::from_raw_parts(ps, ps_dwords) },
        snapshots: unsafe { borrow_guest_ranges(slice::from_raw_parts(ranges, range_count))? },
        inputs: unsafe { &*inputs },
    })
}

/// # Safety
/// Input pointers and all captured ranges must be valid and stable throughout the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_navigation(
    request: *const NeoGuestIndexedRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    inputs: *const NeoGuestNavigationInputs,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        let args = unsafe {
            arguments(
                request,
                gs,
                gs_dwords,
                ps,
                ps_dwords,
                ranges,
                range_count,
                inputs,
            )?
        };
        validate(
            &args.request,
            args.gs,
            args.ps,
            &args.snapshots,
            args.inputs,
            false,
        )
        .map(|_| ())
    })
}

/// # Safety
/// The renderer is valid and serialized. Input and output ranges and error storage are disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_navigation(
    renderer: *mut NeoRenderer,
    request: *const NeoGuestIndexedRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    inputs: *const NeoGuestNavigationInputs,
    rgba: *mut u8,
    rgba_bytes: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if host_overlap(rgba, rgba_bytes, error.cast(), error_cap) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if renderer.is_null()
            || !renderer.is_aligned()
            || rgba.is_null()
            || rgba_bytes != RGBA_BYTES
            || rgba.addr().checked_add(rgba_bytes).is_none()
        {
            return Err(invalid("invalid navigation renderer or RGBA output"));
        }
        let args = unsafe {
            arguments(
                request,
                gs,
                gs_dwords,
                ps,
                ps_dwords,
                ranges,
                range_count,
                inputs,
            )?
        };
        let checked = validate(
            &args.request,
            args.gs,
            args.ps,
            &args.snapshots,
            args.inputs,
            true,
        )?;
        let raw = &args.inputs.static_alpha;
        let ordered = &args.inputs.ordered_alpha;
        let protected: [(*const u8, usize); 8] = [
            (renderer.cast(), size_of::<NeoRenderer>()),
            (request.cast(), size_of::<NeoGuestIndexedRequest>()),
            (inputs.cast(), size_of::<NeoGuestNavigationInputs>()),
            (ranges.cast(), range_count * size_of::<NeoGuestReadRange>()),
            (gs.cast(), gs_dwords * 4),
            (ps.cast(), ps_dwords * 4),
            (raw.bytes, raw.size),
            (ordered.bytes, ordered.size),
        ];
        if protected
            .into_iter()
            .chain(
                args.snapshots
                    .iter()
                    .map(|&(_, bytes)| (bytes.as_ptr(), bytes.len())),
            )
            .any(|(input, len)| host_overlap(input, len, rgba, rgba_bytes))
        {
            return Err(invalid("navigation RGBA output overlaps input"));
        }
        let raw =
            (!raw.bytes.is_null()).then(|| unsafe { slice::from_raw_parts(raw.bytes, raw.size) });
        let ordered = unsafe { slice::from_raw_parts(ordered.bytes, ordered.size) };
        let previous = unsafe { slice::from_raw_parts(rgba, RGBA_BYTES) };
        let device = unsafe { &*renderer }.platform.device();
        let image = execute(
            device,
            &args.request,
            &args.snapshots,
            args.inputs,
            raw,
            ordered,
            previous,
            checked,
        )?;
        if image.len() != RGBA_BYTES {
            return Err((INTERNAL_ERROR, "incomplete navigation RGBA readback".into()));
        }
        unsafe { ptr::copy_nonoverlapping(image.as_ptr(), rgba, RGBA_BYTES) };
        Ok(())
    })
}
