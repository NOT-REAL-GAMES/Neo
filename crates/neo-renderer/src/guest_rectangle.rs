use crate::{
    Failure, GPU_ERROR, GUEST_RECTANGLE_DISABLE_BACKFACE_CULL, INVALID_ARGUMENT,
    NeoGuestRectangleRequest, guest_draw,
};
use neo_amd::hw::amdgpu::{Buffer, Context, DOMAIN_GTT, Device};
use neo_amd::hw::guest_resources::{Access, BoundRange, GuestResources, GuestSpan};
use neo_amd::hw::{gfx, tile};

const GEOMETRY_HASH: u64 = 0x5295_df3f_f560_5952;
const PIXEL_HASH: u64 = 0x1a89_aaa3_2a58_a1f0;
pub(super) const DESCRIPTOR_TABLE_BYTES: usize = 512;
pub(super) const METADATA_BYTES: usize = 12;

pub type Snapshot<'a> = (u64, &'a [u8]);

pub(super) fn invalid(message: impl Into<String>) -> Failure {
    (INVALID_ARGUMENT, message.into())
}

pub(super) fn snapshot_at<'a>(
    snapshots: &[Snapshot<'a>],
    address: u64,
    length: usize,
) -> Result<&'a [u8], Failure> {
    snapshots
        .iter()
        .find_map(|&(start, bytes)| {
            let offset = usize::try_from(address.checked_sub(start)?).ok()?;
            bytes.get(offset..offset.checked_add(length)?)
        })
        .ok_or_else(|| invalid(format!("guest draw is missing {address:#x}+{length:#x}")))
}

pub(super) fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn validate_resources(
    request: &NeoGuestRectangleRequest,
    snapshots: &[Snapshot<'_>],
) -> Result<(), Failure> {
    let root = snapshot_at(snapshots, request.ps_root, 8)?;
    let constants = u64::from_le_bytes(root.try_into().unwrap())
        .checked_add(0x20)
        .ok_or_else(|| invalid("guest pixel uniform address overflow"))?;
    if constants & 3 != 0 {
        return Err(invalid("unaligned guest pixel uniform address"));
    }
    snapshot_at(snapshots, constants, 16)?;
    validate_vertex_fetch(request.gs_descriptors, request.gs_metadata, 2, 3, snapshots)
}

pub(super) fn validate_vertex_fetch(
    descriptors: u64,
    attributes: u64,
    max_vertex_index: u16,
    attribute_count: usize,
    snapshots: &[Snapshot<'_>],
) -> Result<(), Failure> {
    let table = snapshot_at(snapshots, descriptors, DESCRIPTOR_TABLE_BYTES)?;
    let metadata = snapshot_at(snapshots, attributes, attribute_count * size_of::<u32>())?;
    for offset in (0..metadata.len()).step_by(size_of::<u32>()) {
        let attr = word(metadata, offset);
        let slot = (attr & 31) as usize * 16;
        let low = word(table, slot);
        let high = word(table, slot + 4);
        let count = word(table, slot + 8);
        let flags = word(table, slot + 12);
        let base = u64::from(low) | (u64::from(high & 0xffff) << 32);
        let stride = (high >> 16) & 0x3fff;
        let format_override = (attr >> 7) & 0x7f;
        let format = if format_override == 0 {
            (flags >> 12) & 0x7f
        } else {
            format_override
        };
        let element = tile::format(format)
            .filter(|format| format.texels == 1)
            .ok_or_else(|| invalid(format!("unsupported guest vertex format {format}")))?;
        let fetch_offset = (attr >> 14) & 0xfff;
        let last_index = if attr & (1 << 26) == 0 {
            u32::from(max_vertex_index)
        } else {
            0
        };
        let extent = last_index * stride + element.bytes;
        let descriptor_bytes = if stride == 0 {
            u64::from(count)
        } else {
            u64::from(stride) * u64::from(count)
        };
        if high & (1 << 31) != 0
            || flags & (1 << 23) != 0
            || flags >> 30 != 0
            || u64::from(fetch_offset + extent) > descriptor_bytes
        {
            return Err(invalid(
                "unsupported or out-of-range guest vertex descriptor",
            ));
        }
        snapshot_at(snapshots, base + u64::from(fetch_offset), extent as usize)?;
    }
    Ok(())
}

pub fn execute(
    device: &Device,
    request: &NeoGuestRectangleRequest,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'_>],
    rgba: &mut [u8],
) -> Result<(), Failure> {
    if [
        request.gs_rsrc1,
        request.gs_rsrc2,
        request.ps_rsrc1,
        request.ps_rsrc2,
    ] != [0x622c_00c2, 0x0003_0008, 0x022c_0001, 0x4]
        || guest_draw::hash(gs) != GEOMETRY_HASH
        || guest_draw::hash(ps) != PIXEL_HASH
    {
        return Err(invalid(
            "unsupported guest rectangle shader or register allocation",
        ));
    }
    let gs = guest_draw::lower_shader(gs, request.gs_rsrc1)?;
    let ps = guest_draw::lower_shader(ps, request.ps_rsrc1)?;
    validate_resources(request, snapshots)?;
    let spans: Vec<_> = snapshots
        .iter()
        .map(|&(guest_va, bytes)| GuestSpan {
            guest_va,
            bytes,
            access: Access::ReadOnly,
        })
        .collect();
    let gpu = |message| (GPU_ERROR, message);
    let resources = GuestResources::bind(device, &spans).map_err(gpu)?;
    let descriptors = resources
        .lookup(request.gs_descriptors, DESCRIPTOR_TABLE_BYTES as u64, 16)
        .map_err(invalid)?;
    let metadata = resources
        .lookup(request.gs_metadata, METADATA_BYTES as u64, 8)
        .map_err(invalid)?;
    let ps_root = resources.lookup(request.ps_root, 8, 8).map_err(invalid)?;
    let roots = [descriptors.buffer.va, metadata.buffer.va, ps_root.buffer.va];
    let extra: Vec<_> = resources
        .buffers()
        .filter(|buffer| !roots.contains(&buffer.va))
        .collect();

    let layout = gfx::LinearRgba8Target::new(request.width, request.height).map_err(gpu)?;
    let mut target = target_with_image(device, &layout, rgba).map_err(gpu)?;

    let mut geometry = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    let mut pixel = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    geometry.dwords()[..gs.len()].copy_from_slice(&gs);
    pixel.dwords()[..ps.len()].copy_from_slice(&ps);
    let context = draw_context(device).map_err(gpu)?;
    let cull = if request.reserved & GUEST_RECTANGLE_DISABLE_BACKFACE_CULL == 0 {
        gfx::RectangleCull::Back
    } else {
        gfx::RectangleCull::None
    };
    // These two stages were validated for the exact pointer and vertex-fetch ABI above.
    unsafe {
        gfx::draw_ngg_rectangle_with_cull(
            device,
            &context,
            &gfx::NggRectangleDraw {
                geometry: &geometry,
                pixel: &pixel,
                target: &target,
                layout: &layout,
                gs_descriptors: data_range(descriptors),
                gs_metadata: data_range(metadata),
                ps_root: data_range(ps_root),
                extra_buffers: &extra,
            },
            cull,
        )
    }
    .map_err(gpu)?;

    read_target_into(&mut target, &layout, rgba).map_err(gpu)
}

pub(super) fn data_range<'a, 'd>(range: BoundRange<'a, 'd>) -> gfx::NggDataRange<'a, 'd> {
    let BoundRange {
        buffer,
        offset,
        bytes,
    } = range;
    gfx::NggDataRange {
        buffer,
        offset,
        bytes,
    }
}

/// The context for one draw. Draws that leave their completion to a later settle share one
/// context, so the GPU runs them in the order they were submitted.
pub(super) fn draw_context(device: &Device) -> Result<Context<'_>, String> {
    if device.defers() {
        device.ordered_context()
    } else {
        device.context()
    }
}

/// The target for a draw over `rgba`: the caller's image itself when it can be wrapped, and
/// otherwise a copy, which the draw has to wait for and read back before it returns.
pub(super) fn target_with_image<'d>(
    device: &'d Device,
    layout: &gfx::LinearRgba8Target,
    rgba: &[u8],
) -> Result<Buffer<'d>, String> {
    let target = copy_or_wrap_image(device, layout, rgba)?;
    if !target_is_image(&target, rgba) {
        device.set_defer(false);
    }
    Ok(target)
}

fn copy_or_wrap_image<'d>(
    device: &'d Device,
    layout: &gfx::LinearRgba8Target,
    rgba: &[u8],
) -> Result<Buffer<'d>, String> {
    let [width, height] = layout.extent();
    let logical_pitch = width as usize * 4;
    if rgba.len() != logical_pitch * height as usize {
        return Err("native target initialization must cover the full image".into());
    }
    if layout.row_pitch() as usize == logical_pitch {
        if let Some(target) = wrap_image(device, layout, rgba) {
            return Ok(target);
        }
        return device.alloc_initialized(rgba, DOMAIN_GTT);
    }
    let mut target = device.alloc(layout.byte_size(), DOMAIN_GTT)?;
    for (dst, src) in target
        .try_bytes()?
        .chunks_exact_mut(layout.row_pitch() as usize)
        .zip(rgba.chunks_exact(logical_pitch))
    {
        dst[..logical_pitch].copy_from_slice(src);
    }
    Ok(target)
}

/// Renders straight into the caller's pixels when they are whole pages of anonymous memory.
/// A full 3840 x 2160 target is 33 MiB: allocating, uploading and reading back a copy of it for
/// every draw costs far more than the draw itself. Callers own the image for the whole call and
/// every draw waits for its fence before returning, so the GPU is the only writer meanwhile.
pub(super) fn wrap_image<'d>(
    device: &'d Device,
    layout: &gfx::LinearRgba8Target,
    rgba: &[u8],
) -> Option<Buffer<'d>> {
    const PAGE: usize = 4096;
    // NEO_RENDERER_COPY_TARGETS=1 restores the copying path, for comparisons.
    static COPY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *COPY.get_or_init(|| std::env::var_os("NEO_RENDERER_COPY_TARGETS").is_some()) {
        return None;
    }
    let [width, _] = layout.extent();
    if layout.row_pitch() as usize != width as usize * 4
        || rgba.len() as u64 != layout.byte_size()
        || rgba.is_empty()
        || !rgba.len().is_multiple_of(PAGE)
        || !rgba.as_ptr().addr().is_multiple_of(PAGE)
    {
        return None;
    }
    // The driver refuses memory it cannot pin (file-backed or shared mappings); those and any
    // other failure fall back to the copying path.
    unsafe { device.wrap_user_anywhere(rgba.as_ptr().cast_mut(), rgba.len() as u64) }.ok()
}

/// True when `target` is `image` itself, wrapped by `wrap_image`.
pub(super) fn target_is_image(target: &Buffer<'_>, image: &[u8]) -> bool {
    target.cpu_address() == image.as_ptr().addr()
}

/// Reads the target back unless it already is the caller's image.
pub(super) fn read_target_unless_wrapped(
    target: &mut Buffer<'_>,
    layout: &gfx::LinearRgba8Target,
    image: &[u8],
) -> Result<Option<Vec<u8>>, String> {
    if target_is_image(target, image) {
        if !target.deferred() {
            // Establishes that no submission owns the pages.
            target.try_bytes()?;
        }
        return Ok(None);
    }
    read_target(target, layout).map(Some)
}

pub(super) fn read_target(
    target: &mut Buffer<'_>,
    layout: &gfx::LinearRgba8Target,
) -> Result<Vec<u8>, String> {
    let [width, height] = layout.extent();
    let logical_pitch = width as usize * 4;
    if layout.row_pitch() as usize == logical_pitch {
        return Ok(target.try_bytes()?[..logical_pitch * height as usize].to_vec());
    }
    let mut frame = Vec::with_capacity(logical_pitch * height as usize);
    for row in target
        .try_bytes()?
        .chunks_exact(layout.row_pitch() as usize)
        .take(height as usize)
    {
        frame.extend_from_slice(&row[..logical_pitch]);
    }
    Ok(frame)
}

pub(super) fn read_target_into(
    target: &mut Buffer<'_>,
    layout: &gfx::LinearRgba8Target,
    image: &mut [u8],
) -> Result<(), String> {
    let [width, height] = layout.extent();
    let logical_pitch = width as usize * 4;
    if image.len() != logical_pitch * height as usize {
        return Err("native target readback must cover the full image".into());
    }
    let wrapped = target_is_image(target, image);
    if wrapped && target.deferred() {
        // The caller settles the renderer before its CPU reads the image.
        return Ok(());
    }
    let source = target
        .try_bytes()?
        .get(..layout.byte_size() as usize)
        .ok_or("native target mapping is smaller than its layout")?;
    if wrapped {
        return Ok(());
    }
    let pitch = layout.row_pitch() as usize;
    if pitch == logical_pitch {
        image.copy_from_slice(source);
    } else {
        for (row, output) in source.chunks_exact(pitch).zip(image.chunks_exact_mut(logical_pitch)) {
            output.copy_from_slice(&row[..logical_pitch]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set_word(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    #[test]
    fn requires_the_indexed_vertex_spans_and_pixel_uniform() {
        let request = NeoGuestRectangleRequest {
            struct_size: size_of::<NeoGuestRectangleRequest>() as u32,
            width: 64,
            height: 32,
            gs_rsrc1: 0,
            gs_rsrc2: 0,
            ps_rsrc1: 0,
            ps_rsrc2: 0,
            reserved: 0,
            gs_descriptors: 0x1000,
            gs_metadata: 0x2000,
            ps_root: 0x3000,
        };
        let mut table = [0; DESCRIPTOR_TABLE_BYTES];
        let mut metadata = [0; METADATA_BYTES];
        let mut vertex = [0; 84];
        for index in 0..3 {
            set_word(&mut table, index * 16, 0x5000);
            set_word(&mut table, index * 16 + 4, 28 << 16);
            set_word(&mut table, index * 16 + 8, 3);
            set_word(&mut table, index * 16 + 12, 74 << 12);
            set_word(&mut metadata, index * 4, (index as u32) | (8 << 14));
        }
        let root = 0x4000u64.to_le_bytes();
        let constants = [0; 16];
        vertex[8] = 42;
        let inputs = [
            (0x1000, table.as_slice()),
            (0x2000, metadata.as_slice()),
            (0x3000, root.as_slice()),
            (0x4020, constants.as_slice()),
            (0x5000, vertex.as_slice()),
        ];
        assert!(validate_resources(&request, &inputs).is_ok());
        assert!(validate_resources(&request, &inputs[..4]).is_err());
        let mut short = inputs;
        short[4].1 = &vertex[..75];
        assert!(validate_resources(&request, &short).is_err());
    }
}
