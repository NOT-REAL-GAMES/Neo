use crate::guest_blur::{resolve_input_for_level, resolved_srgb_mip_for_side};
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_downsample_abi::NeoGuestMipView;
use crate::guest_material_abi::{NeoGuestMaterialView, NeoGuestMaterialViews, ORDERED_RGBA8, RAW};
use crate::guest_mrt::{
    CODE_BYTES, Draw, GLOBAL_BYTES, Image, MATERIAL_STRIDE, MAX_TEXTURE_BYTES, SAMPLER_COUNT,
    SRT_BYTES, Shader, Source, TEXTURE_COUNT, TSHARP_BYTES, buffer_table, captured, image_upload,
    original_descriptor, texture_backing, validate_nonoverlapping_roots,
};
use crate::guest_rectangle::{Snapshot, invalid, snapshot_at, word};
use crate::platform::Renderer;
use crate::{Failure, NeoGuestMrtRequest};
use neo_amd::hw::gfx::{MATERIAL_PS_VGPRS, MRT_GS_VGPRS};
use neo_amd::hw::guest_material_shader::{
    self, ActiveInputs, FRAME_BYTES, MIP_ZERO_TARGET_SIDE, PS_80CF_DWORDS, PS_E9EC_DWORDS,
};
use neo_amd::hw::guest_resources::GuestSpan;
use neo_amd::hw::guest_texture::{PixelSource, TSharp, TargetSource, TextureUpload};
use neo_amd::hw::tile;
use neo_amd::material_slots::MaterialSlotProfile;

const MAX_MATERIALS: u32 = 19;
pub(super) const MAX_TEXTURES: usize = MAX_MATERIALS as usize + 1;
pub(super) const MIP_ZERO_PLANE_BYTES: usize =
    (MIP_ZERO_TARGET_SIDE * MIP_ZERO_TARGET_SIDE * 4) as usize;

pub(super) struct MaterialSource<'a> {
    pub slot: u32,
    pub kind: u32,
    pub address: u64,
    pub size: usize,
    pub bytes: Option<&'a [u8]>,
}

struct Selection<'a> {
    roots: Vec<GuestSpan<'a>>,
    shader: Shader,
    table: u64,
    side: u32,
}

impl Selection<'_> {
    fn descriptor_address(&self, slot: u32) -> u64 {
        self.table + u64::from(slot) * TSHARP_BYTES as u64
    }
}

fn select<'a>(
    request: &NeoGuestMrtRequest,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'a>],
    renderer: Option<&Renderer>,
) -> Result<Selection<'a>, Failure> {
    let global = captured(snapshots, request.ps_global, GLOBAL_BYTES, 16)?;
    let table = buffer_table(&global.bytes[16..], TSHARP_BYTES as u32, TEXTURE_COUNT)?;
    let srt = captured(snapshots, request.ps_srt, SRT_BYTES, 8)?;
    let frame_va = u64::from_le_bytes(srt.bytes[16..24].try_into().unwrap());
    let frame = captured(snapshots, frame_va, FRAME_BYTES, 4)?;
    let side = word(frame.bytes, 0x10);
    let mut roots = vec![global, srt, frame];

    let active = word(frame.bytes, 0x78) != word(frame.bytes, 0x7c);
    let (materials, samplers): (&[u8], &[u8]) = if active {
        let count = word(frame.bytes, 0);
        if !(1..=MAX_MATERIALS).contains(&count) {
            return Err(invalid("guest material table exceeds 19 captured rows"));
        }
        let sampler_va = buffer_table(global.bytes, 16, SAMPLER_COUNT)?;
        let material_va = buffer_table(srt.bytes, MATERIAL_STRIDE, count)?;
        let sampler = captured(snapshots, sampler_va, (16 * SAMPLER_COUNT) as usize, 16)?;
        let material = captured(
            snapshots,
            material_va,
            (MATERIAL_STRIDE * count) as usize,
            16,
        )?;
        roots.extend([sampler, material]);
        (material.bytes, sampler.bytes)
    } else {
        (&[], &[])
    };
    validate_nonoverlapping_roots(&roots)?;
    let inputs = ActiveInputs {
        side,
        frame: frame.bytes,
        global: global.bytes,
        srt: srt.bytes,
        materials,
        samplers,
    };
    let profile = match ps.len() {
        PS_E9EC_DWORDS => MaterialSlotProfile::Rgba,
        PS_80CF_DWORDS => MaterialSlotProfile::Normal,
        _ => MaterialSlotProfile::Single,
    };
    let (geometry, pixel, slots) = if profile == MaterialSlotProfile::Single && !active {
        let shader = guest_material_shader::lower(gs, ps, frame.bytes, side).map_err(invalid)?;
        (shader.geometry, shader.pixel, vec![shader.texture_slot])
    } else {
        let shader = match (profile, renderer.filter(|_| active)) {
            (profile, Some(renderer)) => {
                let slots =
                    renderer.active_material_slots(profile, frame.bytes, materials, samplers)?;
                // The native walker checked the same immutable snapshots passed to the
                // draw. The shader identity is authenticated before any draw can execute.
                unsafe {
                    match profile {
                        MaterialSlotProfile::Single => {
                            guest_material_shader::lower_active_with_gpu_slots(gs, ps, slots)
                        }
                        _ => {
                            guest_material_shader::lower_mrt2_with_gpu_slots(gs, ps, inputs, slots)
                        }
                    }
                }
            }
            (MaterialSlotProfile::Single, None) => {
                guest_material_shader::lower_active(gs, ps, inputs)
            }
            (_, None) => guest_material_shader::lower_mrt2(gs, ps, inputs),
        }
        .map_err(invalid)?;
        (shader.geometry, shader.pixel, shader.texture_slots)
    };
    if geometry.vgprs > MRT_GS_VGPRS
        || pixel.vgprs > MATERIAL_PS_VGPRS
        || [geometry.code.len(), pixel.code.len()]
            .into_iter()
            .any(|size| size > CODE_BYTES / size_of::<u32>())
    {
        return Err(invalid(
            "guest material shaders exceed the native program limits",
        ));
    }
    if !(1..=MAX_TEXTURES).contains(&slots.len()) || slots.iter().any(|&slot| slot >= TEXTURE_COUNT)
    {
        return Err(invalid(
            "guest material textures exceed the verified slot budget",
        ));
    }
    Ok(Selection {
        roots,
        table,
        side,
        shader: Shader {
            geometry: geometry.code,
            pixel: pixel.code,
            texture_slots: slots,
        },
    })
}

fn planned_view(
    slot: u32,
    descriptor_address: u64,
    descriptor: TSharp,
    side: u32,
) -> Result<NeoGuestMaterialView, Failure> {
    if descriptor.compression_en() {
        let level = if side == MIP_ZERO_TARGET_SIDE { 0 } else { 3 };
        if [descriptor.base_level(), descriptor.last_level()] != [level; 2] {
            return Err(invalid(
                "ordered guest material input must select the single mip matching the output extent",
            ));
        }
        let input = resolve_input_for_level(descriptor, 0.0, level)?;
        return Ok(NeoGuestMaterialView {
            slot,
            kind: ORDERED_RGBA8,
            descriptor_address,
            color_allocation: input.color_allocation,
            metadata_allocation: input.metadata_allocation,
            mip: input.mip,
        });
    }
    let extent = [descriptor.width(), descriptor.height()];
    let level = descriptor.base_level();
    let block_compressed_backing = || -> Result<NeoGuestBufferRange, Failure> {
        let address = descriptor.base_field();
        let bytes = TextureUpload::block_compressed_capture_bytes(descriptor.0, address, extent)
            .map_err(invalid)?;
        Ok(NeoGuestBufferRange { address, bytes })
    };
    let data = match (descriptor.format(), descriptor.tile_mode(), extent) {
        (56, tile::S_4KB, [1, 1]) if descriptor.dst_sel() == 0xfac => texture_backing(descriptor)?,
        (169, tile::S_4KB, [1024, 1024])
            if [level, descriptor.last_level(), descriptor.max_mip()] == [2, 8, 8] =>
        {
            block_compressed_backing()?
        }
        (format @ (174 | 181 | 182), tile::S_4KB, [512, 512])
            if matches!((format, level), (174, 1 | 2) | (181 | 182, 1..=3))
                && [descriptor.last_level(), descriptor.max_mip()] == [7, 7] =>
        {
            block_compressed_backing()?
        }
        (174 | 181 | 182, tile::S_64KB, [1024, 1024])
            if (matches!(level, 2 | 3) || (side == MIP_ZERO_TARGET_SIDE && level <= 1))
                && [descriptor.last_level(), descriptor.max_mip()] == [8, 8] =>
        {
            block_compressed_backing()?
        }
        _ => {
            return Err(invalid(
                "unsupported singleton guest material texture layout",
            ));
        }
    };
    Ok(NeoGuestMaterialView {
        slot,
        kind: RAW,
        descriptor_address,
        color_allocation: data.address,
        metadata_allocation: 0,
        mip: NeoGuestMipView {
            level,
            side: extent[0] >> level,
            data,
            ..NeoGuestMipView::default()
        },
    })
}

pub(super) fn describe(
    request: &NeoGuestMrtRequest,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'_>],
    renderer: Option<&Renderer>,
) -> Result<NeoGuestMaterialViews, Failure> {
    let selected = select(request, gs, ps, snapshots, renderer)?;
    let mut spans = selected.roots.clone();
    let mut output = NeoGuestMaterialViews::default();
    for (view, &slot) in output.views.iter_mut().zip(&selected.shader.texture_slots) {
        let address = selected.descriptor_address(slot);
        *view = if snapshot_at(snapshots, address, TSHARP_BYTES).is_ok() {
            let descriptor = captured(snapshots, address, TSHARP_BYTES, 16)?;
            spans.push(descriptor);
            planned_view(
                slot,
                address,
                original_descriptor(descriptor.bytes),
                selected.side,
            )?
        } else {
            NeoGuestMaterialView {
                slot,
                descriptor_address: address,
                ..NeoGuestMaterialView::default()
            }
        };
        output.count += 1;
    }
    validate_nonoverlapping_roots(&spans)?;
    Ok(output)
}

fn texture_upload<'a>(
    view: NeoGuestMaterialView,
    descriptor: TSharp,
    source: &MaterialSource<'a>,
) -> Result<Option<TextureUpload<'a>>, Failure> {
    if source.kind != view.kind
        || source.address != view.mip.data.address
        || source.size as u64 != view.mip.data.bytes
    {
        return Err(invalid(
            "guest material source differs from its checked view",
        ));
    }
    match (view.kind, source.bytes) {
        (ORDERED_RGBA8, None) => Ok(None),
        (ORDERED_RGBA8, Some(bytes)) if bytes.len() == source.size => {
            resolved_srgb_mip_for_side(source.address, view.mip.side, bytes).map(Some)
        }
        (RAW, Some(bytes)) if descriptor.format() == 56 => image_upload(
            descriptor,
            &Source {
                slot: source.slot,
                guest_base: source.address,
                bytes,
            },
        )
        .map(Some),
        (RAW, Some(bytes)) => TextureUpload::new_block_compressed(
            descriptor.0,
            TargetSource {
                guest_base: source.address,
                width: descriptor.width(),
                height: descriptor.height(),
                pixels: PixelSource::GuestTiled(bytes),
            },
        )
        .map(Some)
        .map_err(invalid),
        _ => Err(invalid("guest material texture bytes are incomplete")),
    }
}

pub(super) fn validate<'a>(
    request: &NeoGuestMrtRequest,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'a>],
    sources: &[MaterialSource<'a>],
    renderer: Option<&Renderer>,
) -> Result<Option<Draw<'a>>, Failure> {
    let selected = select(request, gs, ps, snapshots, renderer)?;
    let slots = &selected.shader.texture_slots;
    if slots.len() != sources.len() {
        return Err(invalid(
            "guest material textures must cover the exact reachable slots",
        ));
    }
    let mut spans = selected.roots.clone();
    let mut images = Vec::with_capacity(slots.len());
    let mut upload_bytes = 0;
    for &slot in slots {
        let source = sources
            .iter()
            .find(|source| source.slot == slot)
            .ok_or_else(|| invalid(format!("missing guest material texture slot {slot}")))?;
        let address = selected.descriptor_address(slot);
        let descriptor = captured(snapshots, address, TSHARP_BYTES, 16)?;
        let original = original_descriptor(descriptor.bytes);
        let view = planned_view(slot, address, original, selected.side)?;
        if let Some(upload) = texture_upload(view, original, source)? {
            if upload.bytes().len() > MAX_TEXTURE_BYTES - upload_bytes {
                return Err(invalid(
                    "guest material native textures exceed the upload budget",
                ));
            }
            upload_bytes += upload.bytes().len();
            images.push(Image { descriptor, upload });
        }
        spans.push(descriptor);
    }
    validate_nonoverlapping_roots(&spans)?;
    if images.len() != slots.len() {
        return Ok(None);
    }
    Ok(Some(Draw {
        side: selected.side,
        roots: selected.roots,
        shader: selected.shader,
        images,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest_mrt::{PLANE_BYTES, SIDE};

    const ORDERED_DESCRIPTOR: TSharp = TSharp([
        0xfbc9_7e00,
        0xc820_0000,
        0x01ff_c1ff,
        0x91b3_3fac,
        0,
        0x0070_00b0,
        0x006b_0000,
        0x00fb_cad4,
    ]);

    #[test]
    fn streamed_bc1_only_requires_the_visible_mip_prefix() {
        let mut descriptor = TSharp([
            0x0400_0000,
            0xca90_0008,
            0x00ff_c0ff,
            0x9058_2fac,
            0,
            0x0070_0080,
            0,
            0,
        ]);
        let view = planned_view(12, 0x2000, descriptor, 256).unwrap();
        assert_eq!(view.mip.data.address, descriptor.base_field());
        assert_eq!(view.mip.data.bytes, 0xb000);
        assert_eq!(view.mip.level, 2);
        assert_eq!(view.mip.side, 256);
        descriptor.0[3] ^= 1 << 12;
        assert!(planned_view(12, 0x2000, descriptor, 256).is_err());
    }

    #[test]
    fn exact_ordered_mip_three_preserves_srgb_and_texel_bytes() {
        let view = planned_view(4881, 0x1004_2a01c0, ORDERED_DESCRIPTOR, SIDE).unwrap();
        assert_eq!(view.kind, ORDERED_RGBA8);
        assert_eq!(view.color_allocation, 0xfbc9_7e00_00);
        assert_eq!(view.metadata_allocation, 0xfbca_d400_00);
        assert_eq!(view.mip.level, 3);
        assert_eq!(view.mip.side, 256);
        assert_eq!(
            view.mip.data,
            NeoGuestBufferRange {
                address: 0xfbc9_8000_00,
                bytes: 0x40000
            }
        );
        assert_eq!(
            view.mip.metadata,
            NeoGuestBufferRange {
                address: 0xfbca_d420_00,
                bytes: 0x1000
            }
        );

        let mut source = MaterialSource {
            slot: 4881,
            kind: ORDERED_RGBA8,
            address: view.mip.data.address,
            size: PLANE_BYTES,
            bytes: None,
        };
        assert!(
            texture_upload(view, ORDERED_DESCRIPTOR, &source)
                .unwrap()
                .is_none()
        );
        let mut rgba = vec![0; PLANE_BYTES];
        let texels = [23, 89, 44, 64, 149, 40, 208, 192];
        rgba[..8].copy_from_slice(&texels);
        source.bytes = Some(&rgba);
        let upload = texture_upload(view, ORDERED_DESCRIPTOR, &source)
            .unwrap()
            .unwrap();
        assert_eq!(&upload.bytes()[..8], &texels);
        let native = TSharp(
            upload
                .descriptor_at(0x1234_0100_0000, upload.bytes().len() as u64)
                .unwrap(),
        );
        assert_eq!(native.format(), 130);
        assert_eq!([native.width(), native.height()], [256; 2]);
        assert_eq!([native.base_level(), native.last_level()], [0; 2]);
        assert!(!native.compression_en());

        source.address = view.color_allocation;
        assert!(texture_upload(view, ORDERED_DESCRIPTOR, &source).is_err());
        let mut bad = ORDERED_DESCRIPTOR;
        bad.0[3] ^= 1 << 16;
        assert!(planned_view(4881, 0x1004_2a01c0, bad, SIDE).is_err());
    }

    #[test]
    fn exact_ordered_mip_zero_keeps_its_color_and_metadata_boundaries() {
        let descriptor = TSharp([
            0xfbcf_ff00,
            0xc820_0000,
            0x01ff_c1ff,
            0x91b0_0fac,
            0,
            0x0070_00b0,
            0x006b_0000,
            0x00fb_d155,
        ]);
        let address = 0x1004_2a04a0;
        let side = MIP_ZERO_TARGET_SIDE;
        let view = planned_view(4904, address, descriptor, side).unwrap();
        assert_eq!(view.kind, ORDERED_RGBA8);
        assert_eq!([view.mip.level, view.mip.side], [0, side]);
        assert_eq!(
            view.mip.data,
            NeoGuestBufferRange {
                address: 0xfbd0_5500_00,
                bytes: MIP_ZERO_PLANE_BYTES as u64,
            }
        );
        assert_eq!(
            view.mip.metadata,
            NeoGuestBufferRange {
                address: 0xfbd1_5580_00,
                bytes: 0x10000,
            }
        );
        assert!(planned_view(4904, address, descriptor, SIDE).is_err());
        assert!(planned_view(4881, address, ORDERED_DESCRIPTOR, side).is_err());

        let mut rgba = vec![0; MIP_ZERO_PLANE_BYTES];
        let last = rgba.len() - 4;
        rgba[last..].copy_from_slice(&[28, 79, 164, 255]);
        let source = MaterialSource {
            slot: 4904,
            kind: ORDERED_RGBA8,
            address: view.mip.data.address,
            size: rgba.len(),
            bytes: Some(&rgba),
        };
        let upload = texture_upload(view, descriptor, &source).unwrap().unwrap();
        assert_eq!(&upload.bytes()[last..], &rgba[last..]);
        let native = TSharp(
            upload
                .descriptor_at(0x1234_0100_0000, upload.bytes().len() as u64)
                .unwrap(),
        );
        assert_eq!([native.width(), native.height()], [side; 2]);
        assert_eq!(native.format(), 130);
        assert_eq!([native.base_level(), native.last_level()], [0; 2]);
        assert!(!native.compression_en());
    }

    #[test]
    #[ignore = "requires the captured two-target material shader pair"]
    fn captured_mrt2_describes_two_authored_fallback_textures() {
        let path = std::path::PathBuf::from(std::env::var_os("NEO_MATERIAL_MRT2_CAPTURE").unwrap());
        let shader = |file| {
            std::fs::read(path.join(file))
                .unwrap()
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let gs = shader("GS_12a47bd513e9932f.bin");
        let ps = shader("PS_e9eca31c7d4b0b86.bin");
        let request = NeoGuestMrtRequest {
            struct_size: size_of::<NeoGuestMrtRequest>() as u32,
            reserved: 0,
            ps_global: 0x1000,
            ps_srt: 0x2000,
        };
        let bytes = |words: &[u32]| {
            words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let global = bytes(&[
            0x3000,
            16 << 16,
            128,
            0x5204,
            0x10000,
            32 << 16,
            0x20000,
            0x5204,
        ]);
        let srt = bytes(&[0x4000, 0x130 << 16, 1, 0x5204, 0x5000, 0]);
        let mut frame = [0; FRAME_BYTES];
        for (offset, word) in [(0, 1u32), (0x10, SIDE), (0x20, 11), (0x40, 9)] {
            frame[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
        }
        let tsharp =
            |base: u32| bytes(&[base >> 8, 0x0380_0000, 0, 0x9050_0fac, 0, 0x0070_0000, 0, 0]);
        let first = tsharp(0x40_00000);
        let second = tsharp(0x41_00000);
        let snapshots: [Snapshot<'_>; 5] = [
            (request.ps_global, &global),
            (request.ps_srt, &srt),
            (0x5000, &frame),
            (0x10000 + 9 * 32, &first),
            (0x10000 + 11 * 32, &second),
        ];
        let missing_views = describe(&request, &gs, &ps, &snapshots[..3], None).unwrap();
        assert_eq!(missing_views.count, 2);
        assert_eq!(
            [missing_views.views[0].slot, missing_views.views[1].slot],
            [9, 11]
        );
        let views = describe(&request, &gs, &ps, &snapshots, None).unwrap();
        let backing = [0x3c; 4096];
        let sources = std::array::from_fn::<_, 2, _>(|index| {
            let view = views.views[index];
            assert_eq!(view.kind, RAW);
            MaterialSource {
                slot: view.slot,
                kind: RAW,
                address: view.mip.data.address,
                size: backing.len(),
                bytes: Some(&backing),
            }
        });
        let draw = validate(&request, &gs, &ps, &snapshots, &sources, None)
            .unwrap()
            .unwrap();
        assert_eq!(draw.shader.texture_slots, [9, 11]);
        assert_eq!(draw.plane_bytes(), PLANE_BYTES);
        assert!(validate(&request, &gs, &ps, &snapshots, &sources[..1], None).is_err());

        let ranges = snapshots.map(|(address, bytes)| crate::NeoGuestReadRange {
            address,
            bytes: bytes.as_ptr(),
            size: bytes.len(),
        });
        let mut exported = NeoGuestMaterialViews::default();
        let status = unsafe {
            crate::guest_material_abi::neo_renderer_describe_guest_material_mrt2(
                &request,
                gs.as_ptr(),
                gs.len(),
                ps.as_ptr(),
                ps.len(),
                ranges.as_ptr(),
                ranges.len(),
                &mut exported,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(status, crate::OK);
        assert_eq!(exported.views[..2], views.views[..2]);
        let status = unsafe {
            crate::guest_material_abi::neo_renderer_describe_guest_material(
                &request,
                gs.as_ptr(),
                gs.len(),
                ps.as_ptr(),
                ps.len(),
                ranges.as_ptr(),
                ranges.len(),
                &mut exported,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(status, crate::INVALID_ARGUMENT);
    }

    #[test]
    #[ignore = "requires the active two-target material capture"]
    fn captured_active_mrt2_describes_both_bc3_lookahead_views() {
        let dir =
            std::path::PathBuf::from(std::env::var_os("NEO_MATERIAL_MRT2_ACTIVE_CAPTURE").unwrap());
        let manifest = std::fs::read_to_string(dir.join("manifest.txt")).unwrap();
        let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
        let address = |name: &str| {
            let prefix = format!("{name} VA 0x");
            let line = manifest
                .lines()
                .find_map(|line| line.strip_prefix(&prefix))
                .unwrap();
            u64::from_str_radix(line.split_whitespace().next().unwrap(), 16).unwrap()
        };
        let code = |name| {
            read(name)
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let gs = code("GS_12a47bd513e9932f.bin");
        let ps = code("PS_e9eca31c7d4b0b86.bin");
        let request = NeoGuestMrtRequest {
            struct_size: size_of::<NeoGuestMrtRequest>() as u32,
            reserved: 0,
            ps_global: address("mrt-global-vsharp.bin"),
            ps_srt: address("mrt-ps-srt.bin"),
        };
        let textures = [
            (9, 0x0010_59cf_c000, 0x1000, 0, 1),
            (11, 0x0010_59d0_0000, 0x1000, 0, 1),
            (19702, 0x0804_38e0_8000, 0x6000, 2, 128),
            (19703, 0x0804_4fc0_0000, 0x20000, 2, 256),
        ];
        let names = [
            "mrt-global-vsharp.bin",
            "mrt-ps-srt.bin",
            "mrt-frame.bin",
            "mrt-material-before.storage.bin",
            "mrt-global-samplers-before.storage.bin",
        ];
        let mut captures: Vec<_> = names
            .into_iter()
            .map(|name| (address(name), read(name)))
            .collect();
        let descriptor_addresses = textures.map(|(slot, _, _, _, _)| {
            let name = format!("point-ps-texture-slot-{slot:05}-tsharp.bin");
            let descriptor = address(&name);
            captures.push((descriptor, read(&name)));
            descriptor
        });
        let ranges: Vec<_> = captures
            .iter()
            .map(|(address, bytes)| crate::NeoGuestReadRange {
                address: *address,
                bytes: bytes.as_ptr(),
                size: bytes.len(),
            })
            .collect();
        let mut views = NeoGuestMaterialViews::default();
        let mut error = [0; 256];
        let status = unsafe {
            crate::guest_material_abi::neo_renderer_describe_guest_material_mrt2(
                &request,
                gs.as_ptr(),
                gs.len(),
                ps.as_ptr(),
                ps.len(),
                ranges.as_ptr(),
                ranges.len(),
                &mut views,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        assert_eq!(status, crate::OK, "{:?}", unsafe {
            std::ffi::CStr::from_ptr(error.as_ptr())
        });
        assert_eq!(views.count as usize, textures.len());
        for ((view, descriptor_address), (slot, address, bytes, level, side)) in
            views.views.iter().zip(descriptor_addresses).zip(textures)
        {
            assert_eq!(view.slot, slot);
            assert_eq!(view.kind, RAW);
            assert_eq!(view.descriptor_address, descriptor_address);
            assert_eq!(view.mip.level, level);
            assert_eq!(view.mip.side, side);
            assert_eq!(view.mip.data, NeoGuestBufferRange { address, bytes });
            assert_eq!(view.mip.metadata, NeoGuestBufferRange::default());
        }
    }

    #[test]
    #[ignore = "requires the two-row PS986a draw capture"]
    fn captured_active_draw_selects_exact_ordered_and_bc7_sources() {
        let root = std::path::PathBuf::from(std::env::var_os("NEO_MATERIAL_CAPTURE").unwrap());
        let manifest = std::fs::read_to_string(root.join("manifest.txt")).unwrap();
        let read = |name: &str| std::fs::read(root.join(name)).unwrap();
        let address = |name: &str| {
            let prefix = format!("{name} VA 0x");
            let text = manifest
                .lines()
                .find_map(|line| line.strip_prefix(&prefix))
                .unwrap();
            u64::from_str_radix(text.split_ascii_whitespace().next().unwrap(), 16).unwrap()
        };
        let shader = |name: &str| {
            read(name)
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let gs = shader("GS_12a47bd513e9932f.bin");
        let ps = shader("PS_986a47322255ea14.bin");
        let names = [
            "mrt-global-vsharp.bin",
            "mrt-ps-srt.bin",
            "mrt-frame.bin",
            "mrt-material-before.storage.bin",
            "mrt-global-samplers-before.storage.bin",
            "point-ps-texture-slot-04881-tsharp.bin",
            "point-ps-texture-slot-28071-tsharp.bin",
        ];
        let storage = names.map(read);
        let slots = names.map(address);
        let snapshots: Vec<_> = storage
            .iter()
            .zip(slots)
            .map(|(data, addr)| (addr, data.as_slice()))
            .collect();
        let request = NeoGuestMrtRequest {
            struct_size: size_of::<NeoGuestMrtRequest>() as u32,
            reserved: 0,
            ps_global: slots[0],
            ps_srt: slots[1],
        };
        let discovery = describe(&request, &gs, &ps, &snapshots[..5], None).unwrap();
        assert_eq!(discovery.count, 2);
        assert_eq!(discovery.views[0].slot, 4881);
        assert_eq!(discovery.views[1].slot, 28071);
        assert_eq!(discovery.views[0].descriptor_address, slots[5]);
        assert_eq!(discovery.views[1].descriptor_address, slots[6]);
        assert_eq!(discovery.views[0].kind, 0);

        let described = describe(&request, &gs, &ps, &snapshots, None).unwrap();
        assert_eq!(described.views[0].kind, ORDERED_RGBA8);
        assert_eq!(described.views[1].kind, RAW);
        assert_eq!(described.views[1].mip.data.bytes, 0x20000);
        let raw = read("point-ps-texture-slot-28071-sampled.storage.bin");
        let ordered = vec![0; PLANE_BYTES];
        let mut sources = [
            MaterialSource {
                slot: 4881,
                kind: ORDERED_RGBA8,
                address: described.views[0].mip.data.address,
                size: PLANE_BYTES,
                bytes: None,
            },
            MaterialSource {
                slot: 28071,
                kind: RAW,
                address: described.views[1].mip.data.address,
                size: raw.len(),
                bytes: Some(&raw),
            },
        ];
        assert!(
            validate(&request, &gs, &ps, &snapshots, &sources, None)
                .unwrap()
                .is_none()
        );
        sources[0].bytes = Some(&ordered);
        let draw = validate(&request, &gs, &ps, &snapshots, &sources, None)
            .unwrap()
            .unwrap();
        assert_eq!(draw.images.len(), 2);
        sources[1].bytes = None;
        assert!(validate(&request, &gs, &ps, &snapshots, &sources, None).is_err());
    }
}
