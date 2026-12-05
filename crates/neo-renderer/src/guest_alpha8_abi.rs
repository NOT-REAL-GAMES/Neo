use crate::guest_indexed::ValidatedDraw;
use crate::guest_rectangle::{
    DESCRIPTOR_TABLE_BYTES, METADATA_BYTES, Snapshot, data_range, invalid,
};
use crate::{
    Failure, GPU_ERROR, INTERNAL_ERROR, INVALID_ARGUMENT, NeoGuestDrawRequest,
    NeoGuestIndexedRequest, NeoGuestReadRange, NeoRenderer, borrow_guest_ranges, call, guest_draw,
    guest_indexed,
};
use neo_amd::hw::amdgpu::{Buffer, Context, DOMAIN_GTT, Device};
use neo_amd::hw::gfx::{self, Alpha8Blend, LinearAlpha8Target, NggIndexedProfile};
use neo_amd::hw::guest_resources::{Access, GuestResources, GuestSpan};
use std::{ffi::c_char, ptr, slice};

const EXTENT: [u32; 2] = [3840, 2160];
const ALPHA_BYTES: usize = EXTENT[0] as usize * EXTENT[1] as usize;
const PACKED_BYTES: usize = 112;

fn gpu(error: String) -> Failure {
    (GPU_ERROR, error)
}

pub(super) struct Programs {
    pub gs: Vec<u32>,
    pub ps: Vec<u32>,
}

impl Programs {
    fn lower(gs: &[u32], ps: &[u32], gs_rsrc1: u32, ps_rsrc1: u32) -> Result<Self, Failure> {
        Ok(Self {
            gs: guest_draw::lower_shader(gs, gs_rsrc1)?,
            ps: guest_draw::lower_shader(ps, ps_rsrc1)?,
        })
    }
}

// Both callers use repr(C) requests beginning with their advertised uint32_t struct size.
unsafe fn request<T: Copy>(request: *const T) -> Result<T, Failure> {
    if request.is_null() || !request.is_aligned() {
        return Err(invalid("invalid Alpha8 draw request"));
    }
    if (unsafe { request.cast::<u32>().read() } as usize) < size_of::<T>() {
        return Err(invalid("Alpha8 draw request is too small"));
    }
    Ok(unsafe { request.read() })
}

unsafe fn shader<'a>(
    code: *const u32,
    count: usize,
    expected: usize,
) -> Result<&'a [u32], Failure> {
    if code.is_null() || !code.is_aligned() || count != expected {
        return Err(invalid("invalid Alpha8 shader storage"));
    }
    Ok(unsafe { slice::from_raw_parts(code, count) })
}

fn validate_triangle(
    request: NeoGuestDrawRequest,
    gs: &[u32],
    ps: &[u32],
    vertex: &[u8],
) -> Result<Programs, Failure> {
    if [request.width, request.height] != EXTENT
        || [
            request.gs_rsrc1,
            request.gs_rsrc2,
            request.ps_rsrc1,
            request.ps_rsrc2,
        ] != [0x622c_0042, 0x0003_0004, 0x022c_0000, 4]
        || guest_draw::shader_digest(gs) != guest_draw::STARTUP_GS_DIGEST
        || guest_draw::shader_digest(ps) != guest_draw::STARTUP_PS_DIGEST
    {
        return Err(invalid(
            "unsupported Alpha8 triangle pair, target or registers",
        ));
    }
    if vertex.len() != PACKED_BYTES
        || !guest_draw::valid_attribute(vertex, 0, 3)
        || !guest_draw::valid_attribute(vertex, 12, 4)
    {
        return Err(invalid("invalid Alpha8 packed triangle vertex attributes"));
    }
    Programs::lower(gs, ps, request.gs_rsrc1, request.ps_rsrc1)
}

pub(super) fn check_snapshots(snapshots: &[Snapshot<'_>]) -> Result<(), Failure> {
    const VA_LIMIT: u64 = 1 << 48;
    if snapshots
        .iter()
        .any(|&(base, bytes)| base < 4096 || base > VA_LIMIT - bytes.len() as u64)
    {
        return Err(invalid(
            "Alpha8 guest snapshot is outside the 48-bit address range",
        ));
    }
    for (index, &(a, bytes_a)) in snapshots.iter().enumerate() {
        for &(b, bytes_b) in &snapshots[index + 1..] {
            let start = a.max(b);
            let end = (a + bytes_a.len() as u64).min(b + bytes_b.len() as u64);
            if start < end
                && bytes_a[(start - a) as usize..(end - a) as usize]
                    != bytes_b[(start - b) as usize..(end - b) as usize]
            {
                return Err(invalid("conflicting Alpha8 guest resource snapshots"));
            }
        }
    }
    Ok(())
}

fn validate_indexed(
    request: NeoGuestIndexedRequest,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'_>],
) -> Result<(ValidatedDraw, Programs, Alpha8Blend), Failure> {
    let blend = match request.reserved {
        0 => Alpha8Blend::Replace,
        1 => Alpha8Blend::SourceOver,
        _ => return Err(invalid("unsupported Alpha8 blend state")),
    };
    if [request.width, request.height] != EXTENT
        || request.index_count != 6
        || request.max_index_count != 6
        || [request.gs_rsrc1, request.ps_rsrc1] != [0x622c_0185, 0x022c_0003]
    {
        return Err(invalid("unsupported Alpha8 indexed target or draw"));
    }
    check_snapshots(snapshots)?;
    let checked = guest_indexed::validate(&request, gs, ps, snapshots)?;
    if !matches!(checked.profile, NggIndexedProfile::FixedFourParams) {
        return Err(invalid("unsupported Alpha8 indexed shader pair"));
    }
    let gs_rsrc1 = (request.gs_rsrc1 & !0x3f) | (checked.profile.gs_vgprs() / 4 - 1);
    let programs = Programs::lower(gs, ps, gs_rsrc1, request.ps_rsrc1)?;
    Ok((checked, programs, blend))
}

pub(super) fn render<F>(
    device: &Device,
    previous: &[u8],
    programs: Programs,
    draw: F,
) -> Result<Vec<u8>, Failure>
where
    F: FnOnce(
        &Context<'_>,
        &LinearAlpha8Target,
        &Buffer<'_>,
        &Buffer<'_>,
        &Buffer<'_>,
    ) -> Result<(), Failure>,
{
    if previous.len() != ALPHA_BYTES {
        return Err(invalid("invalid initialized Alpha8 image length"));
    }
    let layout = LinearAlpha8Target::new(EXTENT[0], EXTENT[1]).map_err(gpu)?;
    let pitch = layout.row_pitch() as usize;
    let width = EXTENT[0] as usize;
    let height = EXTENT[1] as usize;
    let target_bytes = pitch * height;
    let bad_layout = || (INTERNAL_ERROR, "invalid native Alpha8 target layout".into());
    if pitch < width || (layout.byte_size() as usize) < target_bytes {
        return Err(bad_layout());
    }
    let mut target = device.alloc(layout.byte_size(), DOMAIN_GTT).map_err(gpu)?;
    let mut geometry = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    let mut pixel = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    let storage = target.try_bytes().map_err(gpu)?;
    storage.fill(0);
    let rows = storage.get_mut(..target_bytes).ok_or_else(bad_layout)?;
    for (dst, src) in rows
        .chunks_exact_mut(pitch)
        .zip(previous.chunks_exact(width))
    {
        dst[..width].copy_from_slice(src);
    }
    for (buffer, code) in [(&mut geometry, &programs.gs), (&mut pixel, &programs.ps)] {
        buffer
            .try_dwords()
            .map_err(gpu)?
            .get_mut(..code.len())
            .ok_or_else(|| invalid("lowered Alpha8 shader exceeds its code BO"))?
            .copy_from_slice(code);
    }
    let context = device.context().map_err(gpu)?;
    draw(&context, &layout, &target, &geometry, &pixel)?;
    let mut alpha = Vec::with_capacity(ALPHA_BYTES);
    let rows = target
        .try_bytes()
        .map_err(gpu)?
        .get(..target_bytes)
        .ok_or_else(bad_layout)?;
    for row in rows.chunks_exact(pitch) {
        alpha.extend_from_slice(&row[..width]);
    }
    if alpha.len() != ALPHA_BYTES {
        return Err((INTERNAL_ERROR, "incomplete native Alpha8 readback".into()));
    }
    Ok(alpha)
}

fn draw_triangle(
    device: &Device,
    vertex: &[u8],
    previous: &[u8],
    programs: Programs,
) -> Result<Vec<u8>, Failure> {
    let mut data = device.alloc(PACKED_BYTES as u64, DOMAIN_GTT).map_err(gpu)?;
    data.try_bytes().map_err(gpu)?[..PACKED_BYTES].copy_from_slice(vertex);
    render(
        device,
        previous,
        programs,
        |context, layout, target, geometry, pixel| {
            // The exact pair reads the two validated packed attributes and no other guest data.
            unsafe {
                gfx::draw_ngg_alpha8_triangle(
                    device,
                    context,
                    &gfx::NggDraw {
                        geometry,
                        pixel,
                        target,
                        layout,
                        vertex_data: &data,
                        vertex_data_offset: 0,
                        vertex_data_bytes: PACKED_BYTES as u64,
                    },
                )
            }
            .map(|_| ())
            .map_err(gpu)
        },
    )
}

fn draw_indexed(
    device: &Device,
    request: NeoGuestIndexedRequest,
    snapshots: &[Snapshot<'_>],
    previous: &[u8],
    checked: ValidatedDraw,
    programs: Programs,
    blend: Alpha8Blend,
) -> Result<Vec<u8>, Failure> {
    let spans = snapshots
        .iter()
        .map(|&(guest_va, bytes)| GuestSpan {
            guest_va,
            bytes,
            access: Access::ReadOnly,
        })
        .collect::<Vec<_>>();
    let resources = GuestResources::bind(device, &spans).map_err(gpu)?;
    let indices = resources
        .lookup(request.indices, checked.index_bytes, 2)
        .map_err(invalid)?;
    let constants_root = resources
        .lookup(request.gs_constants_root, 8, 8)
        .map_err(invalid)?;
    let constants = resources
        .lookup(checked.constants_va, checked.profile.constants_bytes(), 8)
        .map_err(invalid)?;
    let descriptors = resources
        .lookup(request.gs_descriptors, DESCRIPTOR_TABLE_BYTES as u64, 16)
        .map_err(invalid)?;
    let metadata = resources
        .lookup(request.gs_metadata, METADATA_BYTES as u64, 8)
        .map_err(invalid)?;
    let roots = [
        indices.buffer.va,
        constants_root.buffer.va,
        constants.buffer.va,
        descriptors.buffer.va,
        metadata.buffer.va,
    ];
    let vertex_buffers = resources
        .buffers()
        .filter(|buffer| !roots.contains(&buffer.va))
        .collect::<Vec<_>>();
    render(
        device,
        previous,
        programs,
        |context, layout, target, geometry, pixel| {
            // The fixed-four pair overwrites the first GS SGPR pair and only reads the checked spans.
            unsafe {
                gfx::draw_ngg_alpha8_indexed(
                    device,
                    context,
                    &gfx::NggIndexedDraw {
                        geometry,
                        pixel,
                        target,
                        layout,
                        indices: data_range(indices),
                        index_count: request.index_count,
                        gs_global: None,
                        gs_constants_root: data_range(constants_root),
                        gs_descriptors: data_range(descriptors),
                        gs_metadata: data_range(metadata),
                        gs_constants: data_range(constants),
                        vertex_buffers: &vertex_buffers,
                    },
                    blend,
                )
            }
            .map(|_| ())
            .map_err(gpu)
        },
    )
}

pub(super) fn host_overlap(first: *const u8, size: usize, second: *const u8, second_size: usize) -> bool {
    if size == 0 || second_size == 0 || first.is_null() || second.is_null() {
        return false;
    }
    match (
        first.addr().checked_add(size),
        second.addr().checked_add(second_size),
    ) {
        (Some(first_end), Some(second_end)) => {
            first.addr() < second_end && second.addr() < first_end
        }
        _ => true,
    }
}

fn check_output(
    renderer: *mut NeoRenderer,
    alpha: *mut u8,
    alpha_size: usize,
    inputs: impl IntoIterator<Item = (*const u8, usize)>,
) -> Result<(), Failure> {
    if renderer.is_null()
        || !renderer.is_aligned()
        || alpha.is_null()
        || alpha_size != ALPHA_BYTES
        || alpha.addr().checked_add(alpha_size).is_none()
        || host_overlap(renderer.cast(), size_of::<NeoRenderer>(), alpha, alpha_size)
        || inputs
            .into_iter()
            .any(|(input, size)| host_overlap(input, size, alpha, alpha_size))
    {
        return Err(invalid("invalid or overlapping Alpha8 renderer or image"));
    }
    Ok(())
}

/// # Safety
/// All advertised input and error storage must be valid for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_alpha8_triangle(
    raw_request: *const NeoGuestDrawRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    vertex: *const u8,
    vertex_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        if vertex.is_null() || vertex_size != PACKED_BYTES {
            return Err(invalid("invalid Alpha8 packed vertex storage"));
        }
        validate_triangle(
            unsafe { request(raw_request)? },
            unsafe { shader(gs, gs_dwords, 100)? },
            unsafe { shader(ps, ps_dwords, 12)? },
            unsafe { slice::from_raw_parts(vertex, vertex_size) },
        )
        .map(|_| ())
    })
}

/// # Safety
/// The renderer must be valid and serialized. Input, writable image, and error backing must
/// be initialized as required and disjoint throughout the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_alpha8_triangle(
    renderer: *mut NeoRenderer,
    raw_request: *const NeoGuestDrawRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    vertex: *const u8,
    vertex_size: usize,
    alpha: *mut u8,
    alpha_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if host_overlap(alpha, alpha_size, error.cast(), error_cap) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        if vertex.is_null() || vertex_size != PACKED_BYTES {
            return Err(invalid("invalid Alpha8 packed vertex storage"));
        }
        let state = unsafe { request(raw_request)? };
        let gs = unsafe { shader(gs, gs_dwords, 100)? };
        let ps = unsafe { shader(ps, ps_dwords, 12)? };
        check_output(
            renderer,
            alpha,
            alpha_size,
            [
                (raw_request.cast(), size_of::<NeoGuestDrawRequest>()),
                (gs.as_ptr().cast(), size_of_val(gs)),
                (ps.as_ptr().cast(), size_of_val(ps)),
                (vertex, vertex_size),
            ],
        )?;
        let vertex = unsafe { slice::from_raw_parts(vertex, vertex_size) };
        let checked = validate_triangle(state, gs, ps, vertex)?;
        let device = unsafe { &*renderer }.platform.device();
        let previous = unsafe { slice::from_raw_parts(alpha, ALPHA_BYTES) };
        let image = draw_triangle(device, vertex, previous, checked)?;
        unsafe { ptr::copy_nonoverlapping(image.as_ptr(), alpha, ALPHA_BYTES) };
        Ok(())
    })
}

unsafe fn indexed_snapshots<'a>(
    ranges: *const NeoGuestReadRange,
    count: usize,
) -> Result<Vec<Snapshot<'a>>, Failure> {
    if ranges.is_null() || !ranges.is_aligned() || !(1..=64).contains(&count) {
        return Err(invalid("invalid Alpha8 indexed snapshots"));
    }
    unsafe { borrow_guest_ranges(slice::from_raw_parts(ranges, count)) }
}

/// # Safety
/// All advertised input and error storage must be valid for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_validate_guest_alpha8_indexed(
    raw_request: *const NeoGuestIndexedRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    call(error, error_cap, || {
        validate_indexed(
            unsafe { request(raw_request)? },
            unsafe { shader(gs, gs_dwords, 148)? },
            unsafe { shader(ps, ps_dwords, 64)? },
            &unsafe { indexed_snapshots(ranges, range_count)? },
        )
        .map(|_| ())
    })
}

/// # Safety
/// The renderer must be valid and serialized. Input, writable image, and error backing must
/// be initialized as required and disjoint throughout the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn neo_renderer_execute_guest_alpha8_indexed(
    renderer: *mut NeoRenderer,
    raw_request: *const NeoGuestIndexedRequest,
    gs: *const u32,
    gs_dwords: usize,
    ps: *const u32,
    ps_dwords: usize,
    ranges: *const NeoGuestReadRange,
    range_count: usize,
    alpha: *mut u8,
    alpha_size: usize,
    error: *mut c_char,
    error_cap: usize,
) -> i32 {
    if host_overlap(alpha, alpha_size, error.cast(), error_cap) {
        return INVALID_ARGUMENT;
    }
    call(error, error_cap, || {
        let state = unsafe { request(raw_request)? };
        let gs = unsafe { shader(gs, gs_dwords, 148)? };
        let ps = unsafe { shader(ps, ps_dwords, 64)? };
        let snapshots = unsafe { indexed_snapshots(ranges, range_count)? };
        check_output(
            renderer,
            alpha,
            alpha_size,
            [
                (raw_request.cast(), size_of::<NeoGuestIndexedRequest>()),
                (gs.as_ptr().cast(), size_of_val(gs)),
                (ps.as_ptr().cast(), size_of_val(ps)),
                (ranges.cast(), range_count * size_of::<NeoGuestReadRange>()),
            ]
            .into_iter()
            .chain(
                snapshots
                    .iter()
                    .map(|&(_, bytes)| (bytes.as_ptr(), bytes.len())),
            ),
        )?;
        let (checked, programs, blend) = validate_indexed(state, gs, ps, &snapshots)?;
        let device = unsafe { &*renderer }.platform.device();
        let previous = unsafe { slice::from_raw_parts(alpha, ALPHA_BYTES) };
        let image = draw_indexed(
            device, state, &snapshots, previous, checked, programs, blend,
        )?;
        unsafe { ptr::copy_nonoverlapping(image.as_ptr(), alpha, ALPHA_BYTES) };
        Ok(())
    })
}
