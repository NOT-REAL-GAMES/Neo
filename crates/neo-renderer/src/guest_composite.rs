use crate::guest_rectangle::{
    DESCRIPTOR_TABLE_BYTES, METADATA_BYTES, Snapshot, data_range, invalid, read_target_unless_wrapped,
    snapshot_at, target_with_image, validate_vertex_fetch, word,
};
use crate::{Failure, GPU_ERROR, NeoGuestCompositeRequest, guest_draw};
use neo_amd::hw::amdgpu::{DOMAIN_GTT, Device};
use neo_amd::hw::gfx;
use neo_amd::hw::guest_resources::{Access, GuestResources, GuestSpan};
use neo_amd::hw::guest_texture::{PixelSource, TargetSource, TextureUpload};

const GEOMETRY_HASH: u64 = 0x1a10_d643_3146_efba;
const PIXEL_HASH: u64 = 0x9610_3224_4173_5e79;
const GS_ROOT_BYTES: usize = 0x38;
const PS_ROOT_BYTES: usize = 0x30;
const TSHARP_OFFSET: usize = 0x10;
const TSHARP_BYTES: usize = 32;

pub(super) fn qword(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

fn check_resources<'a>(
    request: &NeoGuestCompositeRequest,
    snapshots: &[Snapshot<'a>],
) -> Result<&'a [u8], Failure> {
    validate_vertex_fetch(request.gs_descriptors, request.gs_metadata, 2, 3, snapshots)?;
    let gs = snapshot_at(snapshots, request.gs_root, GS_ROOT_BYTES)?;
    let ps = snapshot_at(snapshots, request.ps_root, PS_ROOT_BYTES)?;
    let descriptor = &ps[TSHARP_OFFSET..TSHARP_OFFSET + TSHARP_BYTES];

    check_object_constants(gs, snapshots)?;

    let frame = qword(gs, 0x30)
        .checked_add(0x160)
        .ok_or_else(|| invalid("guest frame constant address overflow"))?;
    if frame & 3 != 0 {
        return Err(invalid("unaligned guest frame constant address"));
    }
    snapshot_at(snapshots, frame, 64)?;
    Ok(descriptor)
}

pub(super) fn check_object_constants(gs: &[u8], snapshots: &[Snapshot<'_>]) -> Result<(), Failure> {
    let object = qword(gs, 0) & 0x0000_ffff_ffff_ffff;
    let stride = (word(gs, 4) >> 16) & 0x3fff;
    let count = u64::from(word(gs, 8));
    let coverage = count * u64::from(stride.max(1));
    if object & 3 != 0
        || coverage < 64
        || word(gs, 4) & (1 << 31) != 0
        || word(gs, 12) & ((1 << 23) | (3 << 30)) != 0
    {
        return Err(invalid("unsupported guest object constant buffer"));
    }
    snapshot_at(snapshots, object, 64)?;
    Ok(())
}

pub(super) fn patch_resource(
    snapshots: &[Snapshot<'_>],
    address: u64,
    original: &[u8],
    replacement: &[u8],
) -> Result<Vec<(u64, Vec<u8>)>, Failure> {
    if original.is_empty() || original.len() != replacement.len() {
        return Err(invalid("resource descriptor replacement size differs"));
    }
    let limit = address
        .checked_add(original.len() as u64)
        .ok_or_else(|| invalid("guest resource descriptor address overflow"))?;
    let mut inputs = Vec::with_capacity(snapshots.len());
    for &(first, source) in snapshots {
        let last = first
            .checked_add(source.len() as u64)
            .ok_or_else(|| invalid("guest resource capture address overflow"))?;
        let start = first.max(address);
        let end = last.min(limit);
        let mut patched = source.to_vec();
        if start < end {
            let descriptor_begin = (start - address) as usize;
            let descriptor_end = (end - address) as usize;
            let capture_begin = (start - first) as usize;
            let capture_end = (end - first) as usize;
            if source[capture_begin..capture_end] != original[descriptor_begin..descriptor_end] {
                return Err(invalid(
                    "guest snapshots disagree on resource descriptor bytes",
                ));
            }
            patched[capture_begin..capture_end]
                .copy_from_slice(&replacement[descriptor_begin..descriptor_end]);
        }
        inputs.push((first, patched));
    }
    Ok(inputs)
}

pub fn execute(
    device: &Device,
    request: &NeoGuestCompositeRequest,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'_>],
    sampled: &[u8],
    previous: &[u8],
) -> Result<Option<Vec<u8>>, Failure> {
    if [
        request.gs_rsrc1,
        request.gs_rsrc2,
        request.ps_rsrc1,
        request.ps_rsrc2,
    ] != [0x622c_0202, 0x0003_000c, 0x022c_0042, 4]
        || guest_draw::hash(gs) != GEOMETRY_HASH
        || guest_draw::hash(ps) != PIXEL_HASH
    {
        return Err(invalid(
            "unsupported guest composite shader or register allocation",
        ));
    }
    // The split multiply-adds need one additional VGPR on GFX1036.
    let gs = guest_draw::lower_shader(gs, request.gs_rsrc1 | 1)?;
    let ps = guest_draw::lower_shader(ps, request.ps_rsrc1)?;
    let raw = check_resources(request, snapshots)?;
    let raw_words = std::array::from_fn(|index| word(raw, index * 4));
    let upload = TextureUpload::new(
        raw_words,
        TargetSource {
            guest_base: request.texture_guest_va,
            width: request.texture_width,
            height: request.texture_height,
            pixels: PixelSource::ResolvedRgba8(sampled),
        },
    )
    .map_err(invalid)?;
    let gpu = |message| (GPU_ERROR, message);
    let texture = upload.bind_in_place(device).map_err(gpu)?;
    let replacement: [u8; TSHARP_BYTES] =
        std::array::from_fn(|index| texture.descriptor[index / 4].to_le_bytes()[index % 4]);
    let address = request
        .ps_root
        .checked_add(TSHARP_OFFSET as u64)
        .ok_or_else(|| invalid("guest texture descriptor address overflow"))?;
    let patched = patch_resource(snapshots, address, raw, &replacement)?;
    let spans: Vec<_> = patched
        .iter()
        .map(|(guest_va, bytes)| GuestSpan {
            guest_va: *guest_va,
            bytes,
            access: Access::ReadOnly,
        })
        .collect();
    let resources = GuestResources::bind(device, &spans).map_err(gpu)?;
    let gs_root = resources
        .lookup(request.gs_root, GS_ROOT_BYTES as u64, 8)
        .map_err(invalid)?;
    let descriptors = resources
        .lookup(request.gs_descriptors, DESCRIPTOR_TABLE_BYTES as u64, 16)
        .map_err(invalid)?;
    let metadata = resources
        .lookup(request.gs_metadata, METADATA_BYTES as u64, 8)
        .map_err(invalid)?;
    let ps_root = resources
        .lookup(request.ps_root, PS_ROOT_BYTES as u64, 8)
        .map_err(invalid)?;
    let roots = [
        gs_root.buffer.va,
        descriptors.buffer.va,
        metadata.buffer.va,
        ps_root.buffer.va,
    ];
    let extra: Vec<_> = resources
        .buffers()
        .filter(|buffer| !roots.contains(&buffer.va))
        .collect();

    let layout = gfx::LinearRgba8Target::new(request.width, request.height).map_err(gpu)?;
    let mut target = target_with_image(device, &layout, previous).map_err(gpu)?;
    let mut geometry = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    let mut pixel = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    geometry.dwords()[..gs.len()].copy_from_slice(&gs);
    pixel.dwords()[..ps.len()].copy_from_slice(&ps);
    let context = crate::guest_rectangle::draw_context(device).map_err(gpu)?;
    // The guest roots, descriptor accesses, outputs and shader code were verified above.
    unsafe {
        gfx::draw_ngg_composite(
            device,
            &context,
            &gfx::NggCompositeDraw {
                geometry: &geometry,
                pixel: &pixel,
                target: &target,
                layout: &layout,
                gs_root: data_range(gs_root),
                gs_descriptors: data_range(descriptors),
                gs_metadata: data_range(metadata),
                ps_root: data_range(ps_root),
                texture: gfx::NggDataRange {
                    buffer: &texture.buffer,
                    offset: 0,
                    bytes: texture.buffer.size,
                },
                extra_buffers: &extra,
            },
        )
    }
    .map_err(gpu)?;
    read_target_unless_wrapped(&mut target, &layout, previous).map_err(gpu)
}
