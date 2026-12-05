use crate::guest_draw::shader_digest;
use crate::guest_rectangle::{
    DESCRIPTOR_TABLE_BYTES, METADATA_BYTES, Snapshot, data_range, invalid, read_target_into,
    snapshot_at, target_with_image, validate_vertex_fetch, word,
};
use crate::{Failure, GPU_ERROR, NeoGuestIndexedRequest, guest_draw};
use neo_amd::hw::amdgpu::{DOMAIN_GTT, Device};
use neo_amd::hw::gfx::{self, NggIndexedProfile};
use neo_amd::hw::guest_resources::{Access, GuestResources, GuestSpan};

const GEOMETRY_HASH: [u8; 32] = [
    0xd5, 0x2e, 0xc5, 0x61, 0x53, 0x7a, 0x0f, 0x6c, 0xec, 0x31, 0xb1, 0x41, 0x6a, 0x20, 0xfa, 0x37,
    0xbd, 0xd3, 0x7a, 0x6b, 0x1d, 0xe0, 0xb9, 0x35, 0x36, 0x10, 0x9c, 0x06, 0xe6, 0x08, 0xdd, 0x17,
];
const PIXEL_HASH: [u8; 32] = [
    0xd0, 0xd1, 0x78, 0xb3, 0x48, 0x95, 0xba, 0x4c, 0xee, 0x04, 0x93, 0x2b, 0x7f, 0x72, 0x1e, 0x62,
    0xb3, 0xf6, 0x28, 0x14, 0x98, 0x5e, 0xe0, 0x5f, 0x2e, 0xed, 0x60, 0x42, 0xf1, 0x90, 0xb6, 0x23,
];
const TABLE_GEOMETRY_HASH: [u8; 32] = [
    0x90, 0x5b, 0x9a, 0x25, 0x8f, 0x55, 0x35, 0x69, 0xb1, 0xff, 0xa1, 0x60, 0xd7, 0x47, 0x00, 0xb6,
    0x5e, 0xaf, 0xdf, 0x5c, 0xd3, 0xb8, 0x32, 0xbe, 0x63, 0xb3, 0x60, 0x03, 0x6a, 0x36, 0x40, 0x77,
];

const TABLE_FOUR_GEOMETRY_HASH: [u8; 32] = [
    0x36, 0xc2, 0xcc, 0x6d, 0xcc, 0xe4, 0xc0, 0xef, 0x3a, 0xa6, 0x79, 0x72, 0xf3, 0x60, 0x7f, 0xd9,
    0x35, 0xd1, 0xc8, 0x83, 0x77, 0xa7, 0x59, 0xb6, 0x21, 0xaf, 0xa5, 0x30, 0xb2, 0x39, 0xc2, 0xa6,
];
const FIXED_FOUR_GEOMETRY_HASH: [u8; 32] = [
    0x19, 0x0e, 0x68, 0xcb, 0xf6, 0x87, 0x64, 0xaa, 0x9d, 0x8f, 0x1d, 0xf5, 0xb4, 0x0d, 0x76, 0x25,
    0x91, 0xa5, 0xfd, 0x1e, 0x7f, 0xfa, 0x2e, 0xf5, 0xca, 0xa8, 0x6e, 0xd1, 0x3b, 0xc6, 0x4f, 0xfe,
];
const FOUR_PIXEL_HASH: [u8; 32] = [
    0xb5, 0x36, 0x88, 0x1c, 0x7c, 0xa7, 0x5a, 0x57, 0x01, 0x87, 0xb4, 0xbe, 0xaf, 0xaa, 0x99, 0xf8,
    0xb9, 0x47, 0x5e, 0xe9, 0xb8, 0x13, 0x91, 0xf3, 0xd1, 0xb1, 0x33, 0xeb, 0x5f, 0xa4, 0x92, 0xee,
];

pub(super) struct ValidatedDraw {
    pub(super) profile: NggIndexedProfile,
    pub(super) index_bytes: u64,
    pub(super) constants_va: u64,
}

pub(super) fn checked_indices(
    request: &NeoGuestIndexedRequest,
    snapshots: &[Snapshot<'_>],
) -> Result<(usize, u16), Failure> {
    if request.index_count == 0
        || !request.index_count.is_multiple_of(3)
        || request.max_index_count < request.index_count
        || request.indices & 1 != 0
    {
        return Err(invalid("invalid guest U16 triangle list"));
    }
    let available = request.max_index_count as usize * 2;
    let indices = snapshot_at(snapshots, request.indices, available)?;
    let max_vertex_index = indices[..request.index_count as usize * 2]
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .max()
        .unwrap_or_default();
    Ok((available, max_vertex_index))
}

fn check_resources(
    request: &NeoGuestIndexedRequest,
    profile: NggIndexedProfile,
    snapshots: &[Snapshot<'_>],
) -> Result<(usize, u64), Failure> {
    let (available, max_vertex_index) = checked_indices(request, snapshots)?;
    if request.gs_constants_root & 7 != 0
        || request.gs_descriptors & 15 != 0
        || request.gs_metadata & 7 != 0
    {
        return Err(invalid("unaligned guest indexed GS resources"));
    }
    let root = snapshot_at(snapshots, request.gs_constants_root, 8)?;
    let constants = u64::from_le_bytes(root.try_into().unwrap());
    if constants & 7 != 0 {
        return Err(invalid("unaligned guest indexed GS constants"));
    }
    snapshot_at(snapshots, constants, profile.constants_bytes() as usize)?;
    validate_vertex_fetch(
        request.gs_descriptors,
        request.gs_metadata,
        max_vertex_index,
        3,
        snapshots,
    )?;
    if matches!(
        profile,
        NggIndexedProfile::TableTwoParams | NggIndexedProfile::TableFourParams
    ) {
        // RGBA8 UNORM limits Z to [0,1]. The two-table shader computes
        // trunc(510.02 * Z + {0.1,1.1}), and the four-table shader
        // computes trunc(1020.04 * Z + {0.1,1.1,2.1,3.1}). Their
        // highest 16-byte record indices are 511 and 1023 respectively.
        let metadata = snapshot_at(snapshots, request.gs_metadata, METADATA_BYTES)?;
        if (word(metadata, 4) >> 5) & 0x1ff != ((56 << 2) | 3) {
            return Err(invalid("guest indexed table lookup requires RGBA8 UNORM Z"));
        }
    }
    Ok((available, constants))
}

pub(super) fn validate(
    request: &NeoGuestIndexedRequest,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'_>],
) -> Result<ValidatedDraw, Failure> {
    if request.gs_rsrc2 != 0x0003_0010 || request.ps_rsrc2 != 0 {
        return Err(invalid(
            "unsupported guest indexed shader pair or register allocation",
        ));
    }
    let profile = match (
        request.gs_rsrc1,
        shader_digest(gs),
        request.ps_rsrc1,
        shader_digest(ps),
    ) {
        (0x622c_0103, GEOMETRY_HASH, 0x022c_0001, PIXEL_HASH) => NggIndexedProfile::FixedTwoParams,
        (0x622c_0084, TABLE_GEOMETRY_HASH, 0x022c_0001, PIXEL_HASH) => {
            NggIndexedProfile::TableTwoParams
        }
        (0x622c_0086, TABLE_FOUR_GEOMETRY_HASH, 0x022c_0003, FOUR_PIXEL_HASH) => {
            NggIndexedProfile::TableFourParams
        }
        (0x622c_0185, FIXED_FOUR_GEOMETRY_HASH, 0x022c_0003, FOUR_PIXEL_HASH) => {
            NggIndexedProfile::FixedFourParams
        }
        _ => return Err(invalid("unsupported guest indexed shader pair")),
    };
    let (index_bytes, constants_va) = check_resources(request, profile, snapshots)?;
    Ok(ValidatedDraw {
        profile,
        index_bytes: index_bytes as u64,
        constants_va,
    })
}

pub fn execute(
    device: &Device,
    request: &NeoGuestIndexedRequest,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'_>],
    rgba: &mut [u8],
) -> Result<(), Failure> {
    let ValidatedDraw {
        profile,
        index_bytes,
        constants_va,
    } = validate(request, gs, ps, snapshots)?;
    // Lowered MAD sequences can need more VGPRs than the original guest shader.
    let gs_rsrc1 = (request.gs_rsrc1 & !0x3f) | (profile.gs_vgprs() / 4 - 1);
    let gs = guest_draw::lower_shader(gs, gs_rsrc1)?;
    let ps = guest_draw::lower_shader(ps, request.ps_rsrc1)?;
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
    let indices = resources
        .lookup(request.indices, index_bytes, 2)
        .map_err(invalid)?;
    let gs_constants_root = resources
        .lookup(request.gs_constants_root, 8, 8)
        .map_err(invalid)?;
    let gs_constants = resources
        .lookup(constants_va, profile.constants_bytes(), 8)
        .map_err(invalid)?;
    let gs_descriptors = resources
        .lookup(request.gs_descriptors, DESCRIPTOR_TABLE_BYTES as u64, 16)
        .map_err(invalid)?;
    let gs_metadata = resources
        .lookup(request.gs_metadata, METADATA_BYTES as u64, 8)
        .map_err(invalid)?;
    let roots = [
        indices.buffer.va,
        gs_constants_root.buffer.va,
        gs_constants.buffer.va,
        gs_descriptors.buffer.va,
        gs_metadata.buffer.va,
    ];
    let vertex_buffers: Vec<_> = resources
        .buffers()
        .filter(|buffer| !roots.contains(&buffer.va))
        .collect();

    let layout = gfx::LinearRgba8Target::new(request.width, request.height).map_err(gpu)?;
    let mut target = target_with_image(device, &layout, rgba).map_err(gpu)?;
    let mut geometry = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    let mut pixel = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    geometry.dwords()[..gs.len()].copy_from_slice(&gs);
    pixel.dwords()[..ps.len()].copy_from_slice(&ps);
    let context = crate::guest_rectangle::draw_context(device).map_err(gpu)?;
    // This exact shader pair replaces the first user SGPR pair before reading it.
    unsafe {
        gfx::draw_ngg_indexed_profile(
            device,
            &context,
            &gfx::NggIndexedDraw {
                geometry: &geometry,
                pixel: &pixel,
                target: &target,
                layout: &layout,
                indices: data_range(indices),
                index_count: request.index_count,
                gs_global: None,
                gs_constants_root: data_range(gs_constants_root),
                gs_descriptors: data_range(gs_descriptors),
                gs_metadata: data_range(gs_metadata),
                gs_constants: data_range(gs_constants),
                vertex_buffers: &vertex_buffers,
            },
            profile,
        )
    }
    .map_err(gpu)?;
    read_target_into(&mut target, &layout, rgba).map_err(gpu)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_sparse_u16_indices_against_the_captured_vertices() {
        let request = NeoGuestIndexedRequest {
            struct_size: size_of::<NeoGuestIndexedRequest>() as u32,
            width: 64,
            height: 32,
            index_count: 3,
            max_index_count: 4,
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
        // The draw consumes the first three indices, including vertex 4. The
        // fourth word belongs to the available DMA range but is not drawn.
        let indices = [0, 0, 4, 0, 1, 0, 255, 255];
        let root = 0x5000u64.to_le_bytes();
        let profile = NggIndexedProfile::FixedTwoParams;
        let constants = [0; 32];
        let mut descriptors = [0; DESCRIPTOR_TABLE_BYTES];
        for (word, value) in [0x9000u32, 16 << 16, 5, 74 << 12].into_iter().enumerate() {
            descriptors[word * 4..word * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        let metadata = [0; METADATA_BYTES];
        let vertices = [0; 80];
        let mut snapshots = [
            (0x1000, indices.as_slice()),
            (0x2000, root.as_slice()),
            (0x3000, descriptors.as_slice()),
            (0x4000, metadata.as_slice()),
            (0x5000, constants.as_slice()),
            (0x9000, vertices.as_slice()),
        ];
        assert_eq!(
            check_resources(&request, profile, &snapshots),
            Ok((8, 0x5000))
        );
        snapshots[5].1 = &vertices[..48];
        assert!(check_resources(&request, profile, &snapshots).is_err());

        let profile = NggIndexedProfile::TableTwoParams;
        let table = [0; 8192];
        snapshots[4].1 = &table;
        snapshots[5].1 = &vertices;
        assert!(check_resources(&request, profile, &snapshots).is_err());
        let mut unorm_metadata = metadata;
        unorm_metadata[4..8].copy_from_slice(&0x1c60u32.to_le_bytes());
        snapshots[3].1 = &unorm_metadata;
        assert_eq!(
            check_resources(&request, profile, &snapshots),
            Ok((8, 0x5000))
        );
        snapshots[4].1 = &table[..8191];
        assert!(check_resources(&request, profile, &snapshots).is_err());
    }
}
