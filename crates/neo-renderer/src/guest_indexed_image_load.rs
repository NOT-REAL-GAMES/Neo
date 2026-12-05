use crate::guest_composite::qword;
use crate::guest_draw::{lower_shader, shader_digest};
use crate::guest_indexed::checked_indices;
use crate::guest_rectangle::{
    DESCRIPTOR_TABLE_BYTES, METADATA_BYTES, Snapshot, data_range, invalid, read_target,
    snapshot_at, target_with_image, validate_vertex_fetch, word,
};
use crate::{Failure, GPU_ERROR, NeoGuestIndexedRequest};
use neo_amd::hw::amdgpu::{DOMAIN_GTT, Device};
use neo_amd::hw::gfx::{self, INDEXED_IMAGE_LOAD_GS_VGPRS, INDEXED_IMAGE_LOAD_PS_VGPRS};
use neo_amd::hw::guest_resources::{Access, GuestResources, GuestSpan};
use neo_amd::hw::guest_texture::{NativeTexture, TSharp};
use neo_amd::hw::tile;

// The audited 89c153e2bfdc76e7 and b755c1e33779d46e programs.
const GEOMETRY: [u8; 32] = [
    0x41, 0x5c, 0x68, 0x54, 0xf3, 0x87, 0xd0, 0xda, 0x81, 0x4b, 0xf3, 0x41, 0xf8, 0x31, 0xff, 0x0c,
    0x39, 0x40, 0xe7, 0x91, 0xf3, 0xd3, 0xda, 0x9c, 0xd3, 0xf7, 0xc9, 0xd1, 0x98, 0xb4, 0x24, 0x74,
];
const PIXEL: [u8; 32] = [
    0xe7, 0x3c, 0x52, 0x79, 0x34, 0x76, 0xa1, 0xf9, 0xdb, 0xad, 0x98, 0x94, 0x8a, 0xaf, 0x56, 0xae,
    0x20, 0xa3, 0x34, 0x8c, 0x8a, 0x0b, 0x34, 0xbe, 0x39, 0xa1, 0x7d, 0x74, 0x96, 0x46, 0x22, 0xea,
];
const SRT_BYTES: usize = 0x50;
const GS_TABLE_BYTES: usize = 16 * 1024;
const PS_CONSTANT_BYTES: usize = 32;
// The pixel shader always reads +0x30 and conditionally reads +0x10.
const IMAGE_OFFSETS: [usize; 2] = [0x30, 0x10];

pub(super) struct ValidatedDraw<'a> {
    pub images: [TSharp; 2],
    srt: &'a [u8],
    index_bytes: u64,
    gs_table: u64,
    ps_constants: u64,
}

pub(super) struct ImageBinding<'a, 'd> {
    /// Exact descriptor from the captured SRT. The caller supplies its verified contents.
    pub guest: TSharp,
    pub native: &'a NativeTexture<'d>,
}

fn validate_resources<'a>(
    request: &NeoGuestIndexedRequest,
    snapshots: &[Snapshot<'a>],
) -> Result<ValidatedDraw<'a>, Failure> {
    let (index_bytes, max_index) = checked_indices(request, snapshots)?;
    if request.gs_constants_root & 7 != 0
        || request.gs_descriptors & 15 != 0
        || request.gs_metadata & 7 != 0
    {
        return Err(invalid("unaligned indexed image-load GS resources"));
    }
    let srt = snapshot_at(snapshots, request.gs_constants_root, SRT_BYTES)?;
    let ps_constants = qword(srt, 0);
    let gs_table = qword(srt, 8);
    if ps_constants == 0 || gs_table == 0 || ps_constants & 7 != 0 || gs_table & 7 != 0 {
        return Err(invalid("invalid indexed image-load scalar table pointers"));
    }
    snapshot_at(snapshots, ps_constants, PS_CONSTANT_BYTES)?;
    snapshot_at(snapshots, gs_table, GS_TABLE_BYTES)?;
    validate_vertex_fetch(
        request.gs_descriptors,
        request.gs_metadata,
        max_index,
        3,
        snapshots,
    )?;
    let metadata = snapshot_at(snapshots, request.gs_metadata, METADATA_BYTES)?;
    // The shader indexes 16-byte transform records using trunc(1020.04 * Z + 0.1..3.1).
    // A four-channel RGBA8_UNORM override bounds Z to [0,1] and the record index to 0..1023.
    if (word(metadata, 4) >> 5) & 0x1ff != ((56 << 2) | 3) {
        return Err(invalid(
            "indexed image-load transform lookup requires RGBA8 UNORM Z",
        ));
    }

    let images =
        IMAGE_OFFSETS.map(|offset| TSharp(std::array::from_fn(|i| word(srt, offset + i * 4))));
    Ok(ValidatedDraw {
        images,
        srt,
        index_bytes: index_bytes as u64,
        gs_table,
        ps_constants,
    })
}

pub(super) fn validate<'a>(
    request: &NeoGuestIndexedRequest,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'a>],
) -> Result<ValidatedDraw<'a>, Failure> {
    if [
        request.gs_rsrc1,
        request.gs_rsrc2,
        request.ps_rsrc1,
        request.ps_rsrc2,
    ] != [0x622c_0086, 0x0003_0010, 0x022c_00c2, 8]
        || gs.len() != 172
        || ps.len() != 100
        || shader_digest(gs) != GEOMETRY
        || shader_digest(ps) != PIXEL
    {
        return Err(invalid(
            "unsupported indexed image-load shader pair or allocation",
        ));
    }
    validate_resources(request, snapshots)
}

fn single_2d_mip(view: TSharp) -> bool {
    view.ty() == 9 && view.base_level() == 0 && view.last_level() == 0 && view.base_array() == 0
}

fn checked_image<'a, 'd>(
    guest: TSharp,
    binding: &ImageBinding<'a, 'd>,
) -> Result<gfx::NggDataRange<'a, 'd>, Failure> {
    let native = TSharp(binding.native.descriptor);
    let buffer = &binding.native.buffer;
    if guest != binding.guest
        || guest.is_null()
        || !single_2d_mip(guest)
        || !single_2d_mip(native)
        || native.format() != guest.format()
        || native.width() != guest.width()
        || native.height() != guest.height()
        || native.dst_sel() != guest.dst_sel()
        || native.0[3] & (7 << 25) != guest.0[3] & (7 << 25)
        || native.tile_mode() != tile::LINEAR
        || native.0[4] != 0
        || native.max_mip() != 0
        || native.0[5] & 0xf != 0
        || native.0[6] != 0
        || native.0[7] != 0
        || native.base_field() != buffer.va
    {
        return Err(invalid(
            "native image-load view differs from its captured T#",
        ));
    }
    let format =
        tile::format(native.format()).ok_or_else(|| invalid("unknown image-load format"))?;
    let surface = native.surface(format, 1, 1).map_err(invalid)?;
    let layout = tile::Layout::new(&surface).map_err(invalid)?;
    if buffer.va == 0
        || !buffer.va.is_multiple_of(u64::from(layout.base_align))
        || buffer.size < layout.total_size
    {
        return Err(invalid(
            "native image-load BO does not cover the complete view",
        ));
    }
    Ok(gfx::NggDataRange {
        buffer,
        offset: 0,
        bytes: layout.total_size,
    })
}

/// # Safety
/// Both native images must reproduce their captured guest views and remain immutable during
/// the operation. Their allocation and provenance must come from a checked uploader or producer.
pub(super) unsafe fn execute<'d>(
    device: &'d Device,
    request: &NeoGuestIndexedRequest,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'_>],
    images: &[ImageBinding<'_, 'd>; 2],
    previous: &[u8],
) -> Result<Vec<u8>, Failure> {
    let draw = validate(request, gs, ps, snapshots)?;
    let image_ranges = [
        checked_image(draw.images[0], &images[0])?,
        checked_image(draw.images[1], &images[1])?,
    ];
    let gs = lower_shader(
        gs,
        (request.gs_rsrc1 & !0x3f) | (INDEXED_IMAGE_LOAD_GS_VGPRS / 4 - 1),
    )?;
    let ps = lower_shader(
        ps,
        (request.ps_rsrc1 & !0x3f) | (INDEXED_IMAGE_LOAD_PS_VGPRS / 4 - 1),
    )?;
    let gpu = |message| (GPU_ERROR, message);
    let spans: Vec<_> = snapshots
        .iter()
        .map(|&(guest_va, bytes)| GuestSpan {
            guest_va,
            bytes,
            access: Access::ReadOnly,
        })
        .collect();
    let resources = GuestResources::bind(device, &spans).map_err(gpu)?;
    let indices = resources
        .lookup(request.indices, draw.index_bytes, 2)
        .map_err(invalid)?;
    let gs_table = resources
        .lookup(draw.gs_table, GS_TABLE_BYTES as u64, 8)
        .map_err(invalid)?;
    let ps_constants = resources
        .lookup(draw.ps_constants, PS_CONSTANT_BYTES as u64, 8)
        .map_err(invalid)?;
    let descriptors = resources
        .lookup(request.gs_descriptors, DESCRIPTOR_TABLE_BYTES as u64, 16)
        .map_err(invalid)?;
    let metadata = resources
        .lookup(request.gs_metadata, METADATA_BYTES as u64, 8)
        .map_err(invalid)?;
    let roots = [
        indices.buffer.va,
        gs_table.buffer.va,
        ps_constants.buffer.va,
        descriptors.buffer.va,
        metadata.buffer.va,
    ];
    let vertex_buffers: Vec<_> = resources
        .buffers()
        .filter(|buffer| !roots.contains(&buffer.va))
        .collect();

    // Relocate the root as a unit so patching T#s cannot change any captured GS or PS data
    // that might alias the old guest address. Its internal scalar pointers remain guest VAs.
    let mut root = device.alloc(SRT_BYTES as u64, DOMAIN_GTT).map_err(gpu)?;
    let root_bytes = root.try_bytes().map_err(gpu)?;
    root_bytes[..SRT_BYTES].copy_from_slice(draw.srt);
    for (offset, image) in IMAGE_OFFSETS.into_iter().zip(images) {
        for (dst, value) in root_bytes[offset..offset + 32]
            .chunks_exact_mut(4)
            .zip(image.native.descriptor)
        {
            dst.copy_from_slice(&value.to_le_bytes());
        }
    }

    let layout = gfx::LinearRgba8Target::new(request.width, request.height).map_err(gpu)?;
    let mut target = target_with_image(device, &layout, previous).map_err(gpu)?;
    let mut geometry = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    let mut pixel = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    geometry.try_dwords().map_err(gpu)?[..gs.len()].copy_from_slice(&gs);
    pixel.try_dwords().map_err(gpu)?[..ps.len()].copy_from_slice(&ps);
    let context = device.context().map_err(gpu)?;
    // Exact native shader layouts, all scalar/vertex reads, and both image ranges are checked.
    unsafe {
        gfx::draw_ngg_indexed_image_load(
            device,
            &context,
            &gfx::NggIndexedImageLoadDraw {
                draw: gfx::NggIndexedDraw {
                    geometry: &geometry,
                    pixel: &pixel,
                    target: &target,
                    layout: &layout,
                    indices: data_range(indices),
                    index_count: request.index_count,
                    gs_global: None,
                    gs_constants_root: gfx::NggDataRange {
                        buffer: &root,
                        offset: 0,
                        bytes: SRT_BYTES as u64,
                    },
                    gs_descriptors: data_range(descriptors),
                    gs_metadata: data_range(metadata),
                    gs_constants: data_range(gs_table),
                    vertex_buffers: &vertex_buffers,
                },
                ps_constants: data_range(ps_constants),
                images: &image_ranges,
            },
        )
    }
    .map_err(gpu)?;
    read_target(&mut target, &layout).map_err(gpu)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_distinct_root_dependencies_and_bounds_the_transform_table() {
        let request = NeoGuestIndexedRequest {
            struct_size: size_of::<NeoGuestIndexedRequest>() as u32,
            width: 64,
            height: 32,
            index_count: 3,
            max_index_count: 3,
            gs_rsrc1: 0,
            gs_rsrc2: 0,
            ps_rsrc1: 0,
            ps_rsrc2: 0,
            reserved: 0,
            indices: 0x1000,
            gs_constants_root: 0x2000,
            gs_descriptors: 0x3000,
            gs_metadata: 0x4000,
        };
        let indices = [0, 0, 1, 0, 2, 0];
        let mut srt = [0; SRT_BYTES];
        srt[..8].copy_from_slice(&0x5000u64.to_le_bytes());
        srt[8..16].copy_from_slice(&0x6000u64.to_le_bytes());
        srt[0x10] = 17;
        srt[0x30] = 31;
        let mut descriptors = [0; DESCRIPTOR_TABLE_BYTES];
        for (dst, value) in
            descriptors[..16]
                .chunks_exact_mut(4)
                .zip([0xa000u32, 16 << 16, 3, 56 << 12])
        {
            dst.copy_from_slice(&value.to_le_bytes());
        }
        let metadata = [0x1c60u32, 0x11c60, 0x22020]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        let ps_constants = [0; PS_CONSTANT_BYTES];
        let gs_table = [0; GS_TABLE_BYTES];
        let vertices = [0; 48];
        let mut snapshots = [
            (0x1000, indices.as_slice()),
            (0x2000, srt.as_slice()),
            (0x3000, descriptors.as_slice()),
            (0x4000, metadata.as_slice()),
            (0x5000, ps_constants.as_slice()),
            (0x6000, gs_table.as_slice()),
            (0xa000, vertices.as_slice()),
        ];
        let validated = validate_resources(&request, &snapshots).unwrap();
        assert_eq!(validated.images.map(|image| image.0[0]), [31, 17]);
        assert_eq!(validated.ps_constants, 0x5000);
        assert_eq!(validated.gs_table, 0x6000);

        let mut invalid_metadata = metadata.clone();
        invalid_metadata[4] ^= 0x20; // Remove the fourth channel from the dynamic table input.
        snapshots[3].1 = &invalid_metadata;
        assert!(validate_resources(&request, &snapshots).is_err());
        snapshots[3].1 = &metadata;
        snapshots[5].1 = &gs_table[..GS_TABLE_BYTES - 1];
        assert!(validate_resources(&request, &snapshots).is_err());
    }
}
