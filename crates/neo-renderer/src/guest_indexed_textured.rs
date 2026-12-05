use crate::guest_composite::{patch_resource, qword};
use crate::guest_draw::shader_digest;
use crate::guest_indexed::checked_indices;
use crate::guest_indexed_vanity_abi::{BC1_UNORM, BC3_UNORM, ImageUpload};
use crate::guest_rectangle::{
    DESCRIPTOR_TABLE_BYTES, Snapshot, data_range, invalid, read_target_into, snapshot_at,
    target_with_image, validate_vertex_fetch, word,
};
use crate::{Failure, GPU_ERROR, NeoGuestIndexedRequest, guest_draw};
use neo_amd::hw::amdgpu::{DOMAIN_GTT, Device};
use neo_amd::hw::gfx::{self, INDEXED_TEXTURED_GS_VGPRS, INDEXED_TEXTURED_PS_VGPRS};
use neo_amd::hw::guest_resources::{Access, GuestResources, GuestSpan};
use neo_amd::hw::guest_texture::{NativeTexture, PixelSource, TSharp, TargetSource, TextureUpload};

const GEOMETRY: [u8; 32] = [
    0xc4, 0xa2, 0xf9, 0x57, 0xd6, 0x2d, 0x0a, 0xa2, 0x93, 0xaf, 0xf9, 0xd3, 0xf3, 0xe2, 0x84, 0x67,
    0x1d, 0x31, 0xed, 0xcc, 0xe7, 0x89, 0xcc, 0xee, 0x7c, 0xd4, 0x57, 0x47, 0xf6, 0x67, 0xde, 0x7f,
];
const PIXEL: [u8; 32] = [
    0x2e, 0x60, 0x2c, 0x7a, 0xbc, 0x2c, 0xdc, 0xed, 0x3f, 0xf3, 0x6e, 0x00, 0x9b, 0x64, 0xce, 0x90,
    0x18, 0x71, 0x0b, 0xd7, 0x8b, 0x5e, 0x1a, 0xea, 0x19, 0x98, 0xf7, 0x35, 0xdc, 0x38, 0x00, 0x94,
];
const SRT_BYTES: usize = 40;
const MATRIX_BYTES: usize = 64;
const ATTRIBUTE_BYTES: usize = 8;
const SAMPLER_INDEX: u32 = 5;

pub(super) struct Inputs<'a> {
    pub snapshots: Vec<Snapshot<'a>>,
    pub ps_global: u64,
    pub sampler_index: u32,
    pub texture: GuestSpan<'a>,
}

pub(super) struct ValidatedDraw<'a> {
    index_bytes: u64,
    matrix: u64,
    sampler_address: u64,
    descriptor: &'a [u8],
    upload: IndexedUpload<'a>,
}

enum IndexedUpload<'a> {
    Bc1OrBc3(ImageUpload<'a>),
    Packed(TextureUpload<'a>),
}

impl<'a> IndexedUpload<'a> {
    fn checked(view: TSharp, source: GuestSpan<'a>) -> Result<Self, Failure> {
        if view.format() == BC1_UNORM || (view.format() == BC3_UNORM && view.max_mip() == 0) {
            return ImageUpload::checked_color_block(view, source).map(Self::Bc1OrBc3);
        }
        let target = TargetSource {
            guest_base: source.guest_va,
            width: view.width(),
            height: view.height(),
            pixels: PixelSource::GuestTiled(source.bytes),
        };
        let upload = if view.format() == BC3_UNORM {
            TextureUpload::new_block_compressed(view.0, target)
        } else {
            TextureUpload::new_bc7_packed(view.0, target)
        };
        upload.map(Self::Packed).map_err(invalid)
    }

    fn bind<'d>(&self, device: &'d Device) -> Result<NativeTexture<'d>, Failure> {
        match self {
            Self::Bc1OrBc3(upload) => upload.bind(device),
            Self::Packed(upload) => upload.bind(device).map_err(|message| (GPU_ERROR, message)),
        }
    }
}

pub(super) fn validate<'a>(
    request: &NeoGuestIndexedRequest,
    gs: &[u32],
    ps: &[u32],
    inputs: &Inputs<'a>,
) -> Result<ValidatedDraw<'a>, Failure> {
    if [
        request.gs_rsrc1,
        request.gs_rsrc2,
        request.ps_rsrc1,
        request.ps_rsrc2,
    ] != [0x622c_0182, 0x0003_0010, 0x022c_0081, 0x0000_000a]
        || shader_digest(gs) != GEOMETRY
        || shader_digest(ps) != PIXEL
        || inputs.sampler_index != SAMPLER_INDEX
    {
        return Err(invalid(
            "unsupported textured indexed shader, state or sampler slot",
        ));
    }
    let snapshots = &inputs.snapshots;
    let (index_bytes, max_index) = checked_indices(request, snapshots)?;
    let srt = snapshot_at(snapshots, request.gs_constants_root, SRT_BYTES)?;
    let matrix = qword(srt, 0);
    if inputs.ps_global & 0xf != 0
        || request.gs_constants_root & 7 != 0
        || request.gs_descriptors & 0xf != 0
        || request.gs_metadata & 7 != 0
        || matrix & 0xf != 0
    {
        return Err(invalid("unaligned textured indexed shader data"));
    }
    snapshot_at(snapshots, matrix, MATRIX_BYTES)?;
    validate_vertex_fetch(
        request.gs_descriptors,
        request.gs_metadata,
        max_index,
        2,
        snapshots,
    )?;
    let vsharp = snapshot_at(snapshots, inputs.ps_global, 16)?;
    let base = qword(vsharp, 0) & 0x0000_ffff_ffff_ffff;
    let sampler_offset = u64::from(SAMPLER_INDEX) * 16;
    if base == 0
        || base & 0xf != 0
        || word(vsharp, 4) >> 16 != 16
        || word(vsharp, 8) != 0x80
        || word(vsharp, 12) != 0x5204
    {
        return Err(invalid("invalid textured indexed sampler table"));
    }
    let sampler_address = base
        .checked_add(sampler_offset)
        .ok_or_else(|| invalid("sampler address overflow"))?;
    let sampler = snapshot_at(snapshots, sampler_address, 16)?;
    // This sampler already has canonical adjustment and border controls.
    if [
        word(sampler, 0),
        word(sampler, 4),
        word(sampler, 8),
        word(sampler, 12),
    ] != [0x92, 0x00ff_f000, 0x0a50_0000, 0]
    {
        return Err(invalid("unsupported textured indexed sampler controls"));
    }
    let descriptor = &srt[8..40];
    let tsharp = TSharp(std::array::from_fn(|i| word(descriptor, i * 4)));
    let upload = IndexedUpload::checked(tsharp, inputs.texture)?;
    Ok(ValidatedDraw {
        index_bytes: index_bytes as u64,
        matrix,
        sampler_address,
        descriptor,
        upload,
    })
}

pub(super) fn execute(
    device: &Device,
    request: &NeoGuestIndexedRequest,
    gs: &[u32],
    ps: &[u32],
    inputs: &Inputs<'_>,
    rgba: &mut [u8],
) -> Result<(), Failure> {
    let draw = validate(request, gs, ps, inputs)?;
    let gs_rsrc1 = (request.gs_rsrc1 & !0x3f) | (INDEXED_TEXTURED_GS_VGPRS / 4 - 1);
    let ps_rsrc1 = (request.ps_rsrc1 & !0x3f) | (INDEXED_TEXTURED_PS_VGPRS / 4 - 1);
    let gs = guest_draw::lower_shader(gs, gs_rsrc1)?;
    let mut canonical_ps = ps.to_vec();
    // The exact shader loads the checked S# through s4*16. Its canonical
    // sampler makes the one adjusted sample equivalent to an ordinary sample.
    canonical_ps[0x4c / 4] = 0xf080_0f08;
    let ps = guest_draw::lower_shader(&canonical_ps, ps_rsrc1)?;
    let gpu = |message| (GPU_ERROR, message);
    let texture = draw.upload.bind(device)?;
    let replacement: [u8; 32] =
        std::array::from_fn(|i| texture.descriptor[i / 4].to_le_bytes()[i % 4]);
    let tsharp_va = request
        .gs_constants_root
        .checked_add(8)
        .ok_or_else(|| invalid("texture descriptor address overflow"))?;
    let patched = patch_resource(&inputs.snapshots, tsharp_va, draw.descriptor, &replacement)?;
    let spans: Vec<_> = patched
        .iter()
        .map(|(va, bytes)| GuestSpan {
            guest_va: *va,
            bytes,
            access: Access::ReadOnly,
        })
        .collect();
    let resources = GuestResources::bind(device, &spans).map_err(gpu)?;
    let indices = resources
        .lookup(request.indices, draw.index_bytes, 2)
        .map_err(invalid)?;
    let root = resources
        .lookup(request.gs_constants_root, SRT_BYTES as u64, 8)
        .map_err(invalid)?;
    let matrix = resources
        .lookup(draw.matrix, MATRIX_BYTES as u64, 16)
        .map_err(invalid)?;
    let descriptors = resources
        .lookup(request.gs_descriptors, DESCRIPTOR_TABLE_BYTES as u64, 16)
        .map_err(invalid)?;
    let metadata = resources
        .lookup(request.gs_metadata, ATTRIBUTE_BYTES as u64, 8)
        .map_err(invalid)?;
    let global = resources
        .lookup(inputs.ps_global, 16, 16)
        .map_err(invalid)?;
    let sampler = resources
        .lookup(draw.sampler_address, 16, 16)
        .map_err(invalid)?;
    let roots = [
        indices.buffer.va,
        root.buffer.va,
        matrix.buffer.va,
        descriptors.buffer.va,
        metadata.buffer.va,
        global.buffer.va,
        sampler.buffer.va,
    ];
    let vertex_buffers: Vec<_> = resources
        .buffers()
        .filter(|buffer| !roots.contains(&buffer.va))
        .collect();
    let global = data_range(global);

    let layout = gfx::LinearRgba8Target::new(request.width, request.height).map_err(gpu)?;
    let mut target = target_with_image(device, &layout, rgba).map_err(gpu)?;
    let mut geometry = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    let mut pixel = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
    geometry.dwords()[..gs.len()].copy_from_slice(&gs);
    pixel.dwords()[..ps.len()].copy_from_slice(&ps);
    let context = crate::guest_rectangle::draw_context(device).map_err(gpu)?;
    // Shader identities, all indirect reads, the selected sampler and texture
    // layout were verified. The original shared GS and PS roots are retained.
    unsafe {
        gfx::draw_ngg_indexed_textured(
            device,
            &context,
            &gfx::NggIndexedTexturedDraw {
                draw: gfx::NggIndexedDraw {
                    geometry: &geometry,
                    pixel: &pixel,
                    target: &target,
                    layout: &layout,
                    indices: data_range(indices),
                    index_count: request.index_count,
                    gs_global: Some(global),
                    gs_constants_root: data_range(root),
                    gs_descriptors: data_range(descriptors),
                    gs_metadata: data_range(metadata),
                    gs_constants: data_range(matrix),
                    vertex_buffers: &vertex_buffers,
                },
                ps_global: global,
                sampler: data_range(sampler),
                texture: gfx::NggDataRange {
                    buffer: &texture.buffer,
                    offset: 0,
                    bytes: texture.buffer.size,
                },
            },
        )
    }
    .map_err(gpu)?;
    read_target_into(&mut target, &layout, rgba).map_err(gpu)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_upload_preserves_bc7_and_requires_complete_bc1_and_bc3_images() {
        for (view, bytes) in [
            (
                TSharp([
                    0x0602_f800,
                    0xcad0_0008,
                    0x007f_c07f,
                    0x9050_0fac,
                    0,
                    0x0070_0000,
                    0,
                    0,
                ]),
                262_144,
            ),
            (
                TSharp([
                    0x0603_3590,
                    0xcad0_0008,
                    0x000f_c00f,
                    0x9050_0fac,
                    0,
                    0x0070_0000,
                    0,
                    0,
                ]),
                4096,
            ),
            (
                TSharp([
                    0x0600_13a0,
                    0xca90_0008,
                    0x000a_c002,
                    0x9050_0fac,
                    0,
                    0x0070_0000,
                    0,
                    0,
                ]),
                4096,
            ),
        ] {
            let storage = vec![0; bytes];
            let source = GuestSpan {
                guest_va: view.base_field(),
                bytes: &storage,
                access: Access::ReadOnly,
            };
            assert!(matches!(
                IndexedUpload::checked(view, source),
                Ok(IndexedUpload::Bc1OrBc3(_))
            ));
            assert!(
                IndexedUpload::checked(
                    view,
                    GuestSpan {
                        bytes: &storage[..bytes - 1],
                        ..source
                    }
                )
                .is_err()
            );
            let mut compressed = view;
            compressed.0[6] |= 1 << 21;
            assert!(IndexedUpload::checked(compressed, source).is_err());
        }

        let view = TSharp([
            0x0602_0000,
            0xcb50_0008,
            0x00ff_c1ff,
            0x9058_0fac,
            0,
            0x0070_0080,
            0,
            0,
        ]);
        let storage = vec![0; 2_801_664];
        let source = GuestSpan {
            guest_va: view.base_field(),
            bytes: &storage,
            access: Access::ReadOnly,
        };
        assert!(matches!(
            IndexedUpload::checked(view, source),
            Ok(IndexedUpload::Packed(_))
        ));
    }

    #[test]
    fn indexed_bc3_view_rebinds_the_complete_four_mip_tail() {
        let view = TSharp([
            0x0402_d630,
            0xcad0_0008,
            0x0007_c007,
            0x9053_0fac,
            0,
            0x0070_0030,
            0,
            0,
        ]);
        let tile = [0x5a; 4096];
        let source = GuestSpan {
            guest_va: view.base_field(),
            bytes: &tile,
            access: Access::ReadOnly,
        };
        let Ok(IndexedUpload::Packed(upload)) = IndexedUpload::checked(view, source) else {
            panic!("the captured BC3 mip chain should bind");
        };
        assert_eq!(upload.bytes(), &tile);
        let rebound = TSharp(upload.descriptor_at(0x2000_0000, 4096).unwrap());
        assert_eq!(
            [
                rebound.base_level(),
                rebound.last_level(),
                rebound.max_mip()
            ],
            [0, 3, 3]
        );
        assert_eq!(rebound.format(), BC3_UNORM);
        assert_eq!(rebound.tile_mode(), view.tile_mode());
        assert!(
            IndexedUpload::checked(
                view,
                GuestSpan {
                    bytes: &tile[..4095],
                    ..source
                }
            )
            .is_err()
        );
        let mut wrong_view = view;
        wrong_view.0[3] ^= 1 << 16;
        assert!(IndexedUpload::checked(wrong_view, source).is_err());
    }

    #[test]
    #[ignore = "requires the private indexed draw and texture snapshots"]
    fn authentic_indexed_bc3_draw_validates_through_abi() {
        use crate::guest_indexed_textured_abi::neo_renderer_validate_guest_indexed_textured;
        use crate::{NeoGuestIndexedTextureInputs, NeoGuestReadRange};
        use std::{env, fs, path::PathBuf};

        let directory =
            PathBuf::from(env::var_os("NEO_INDEXED_BC3_DRAW").expect("NEO_INDEXED_BC3_DRAW"));
        let manifest = fs::read_to_string(directory.join("manifest.txt")).unwrap();
        let capture = |name: &str| {
            let prefix = format!("{name} VA ");
            let line = manifest
                .lines()
                .find_map(|line| line.strip_prefix(&prefix))
                .unwrap();
            let address = line
                .split_whitespace()
                .next()
                .unwrap()
                .trim_start_matches("0x");
            (
                u64::from_str_radix(address, 16).unwrap(),
                fs::read(directory.join(name)).unwrap(),
            )
        };
        let shader = |name: &str| {
            fs::read(directory.join(name))
                .unwrap()
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };

        let gs = shader("GS_fba11d057157d7af.bin");
        let ps = shader("PS_1aae1e1b31660ca6.bin");
        let snapshots = [
            "u16-indices.bin",
            "indexed-shared-srt.bin",
            "gs-indexed-constants.bin",
            "gs-vsharp-table.bin",
            "gs-attribute-table.bin",
            "gs-vertex-attribute-0.bin",
            "gs-vertex-attribute-1.bin",
            "ps-sampler-table-vsharp.bin",
            "ps-sampler-ssharp.bin",
        ]
        .map(capture);
        let as_range = |(va, bytes): &(u64, Vec<u8>)| NeoGuestReadRange {
            address: *va,
            bytes: bytes.as_ptr(),
            size: bytes.len(),
        };
        let ranges = snapshots.each_ref().map(as_range);

        let (_, descriptor) = capture("ps-tsharp-plus-0008.bin");
        let view = TSharp(std::array::from_fn(|i| word(&descriptor, i * 4)));
        let image = if directory.join("ps-texture-before.storage.bin").is_file() {
            capture("ps-texture-before.storage.bin")
        } else {
            let earlier = PathBuf::from(
                env::var_os("NEO_INDEXED_BC3_BACKING").expect("NEO_INDEXED_BC3_BACKING"),
            );
            assert_eq!(
                fs::read(earlier.join("vanity-ps-sampled-tsharp.bin")).unwrap(),
                descriptor
            );
            let image = fs::read(earlier.join("vanity-ps-sampled-before.storage.bin")).unwrap();
            let (prefix_va, prefix) = capture("ps-texture-before.prefix.bin");
            assert_eq!(prefix_va, view.base_field());
            assert_eq!(image.get(..prefix.len()), Some(prefix.as_slice()));
            (prefix_va, image)
        };
        let count = (snapshots[0].1.len() / 2) as u32;
        let request = NeoGuestIndexedRequest {
            struct_size: size_of::<NeoGuestIndexedRequest>() as u32,
            width: 3840,
            height: 2160,
            index_count: count,
            max_index_count: count,
            gs_rsrc1: 0x622c0182,
            gs_rsrc2: 0x30010,
            ps_rsrc1: 0x022c0081,
            ps_rsrc2: 0xa,
            reserved: 0,
            indices: snapshots[0].0,
            gs_constants_root: snapshots[1].0,
            gs_descriptors: snapshots[3].0,
            gs_metadata: snapshots[4].0,
        };
        let inputs = NeoGuestIndexedTextureInputs {
            struct_size: size_of::<NeoGuestIndexedTextureInputs>() as u32,
            sampler_index: 5,
            ps_global: snapshots[7].0,
            texture: as_range(&image),
        };
        let mut error = [0; 1024];
        let code = unsafe {
            neo_renderer_validate_guest_indexed_textured(
                &request,
                gs.as_ptr(),
                gs.len(),
                ps.as_ptr(),
                ps.len(),
                ranges.as_ptr(),
                ranges.len(),
                &inputs,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        assert_eq!(
            code,
            crate::OK,
            "{}",
            unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) }.to_string_lossy()
        );
    }
}
