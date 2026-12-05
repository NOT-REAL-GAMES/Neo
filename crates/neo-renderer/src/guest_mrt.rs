use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_mrt_abi::{NeoGuestMrtView, NeoGuestMrtViewsExtended};
use crate::guest_rectangle::{
    Snapshot, data_range, invalid, read_target, snapshot_at, target_with_image, word,
};
use crate::platform::Renderer;
use crate::{Failure, GPU_ERROR, NeoGuestMrtRequest};
use neo_amd::hw::amdgpu::{DOMAIN_GTT, Device};
use neo_amd::hw::gfx::{self, LinearRgba8Target, NggMaterialDraw, NggMaterialMrt2Draw, NggMrtDraw};
use neo_amd::hw::guest_mrt_shader::{self, ActiveInputs, FRAME_BYTES, PS_AD33_DWORDS};
use neo_amd::hw::guest_resources::{Access, GuestResources, GuestSpan};
use neo_amd::hw::guest_texture::{PixelSource, TSharp, TargetSource, TextureUpload};
use neo_amd::hw::tile;
use neo_amd::material_slots::MaterialSlotProfile;

pub(super) const SIDE: u32 = 256;
pub(super) const PLANE_BYTES: usize = (SIDE * SIDE * 4) as usize;
pub(super) const MATERIAL_MRT2_BYTES: usize = PLANE_BYTES * 2;
pub(super) const OUTPUT_BYTES: usize = PLANE_BYTES * 3;
pub(super) const MAX_TEXTURE_BYTES: usize = 64 * 1024 * 1024;
pub(super) const GLOBAL_BYTES: usize = 32;
pub(super) const SRT_BYTES: usize = 24;
pub(super) const TSHARP_BYTES: usize = 32;
pub(super) const TEXTURE_COUNT: u32 = 0x20000;
pub(super) const CODE_BYTES: usize = 8192;
pub(super) const SAMPLER_COUNT: u32 = 128;
pub(super) const MATERIAL_STRIDE: u32 = 0x130;
pub(super) const MAX_TEXTURES: usize = guest_mrt_shader::MAX_MRT_TEXTURE_SLOTS;

pub(super) struct Source<'a> {
    pub slot: u32,
    pub guest_base: u64,
    pub bytes: &'a [u8],
}

pub(super) struct Image<'a> {
    pub descriptor: GuestSpan<'a>,
    pub upload: TextureUpload<'a>,
}

pub(super) struct Shader {
    pub geometry: Vec<u32>,
    pub pixel: Vec<u32>,
    pub texture_slots: Vec<u32>,
}

struct Selection<'a> {
    roots: Vec<GuestSpan<'a>>,
    shader: Shader,
    table: u64,
}

pub(super) struct Draw<'a> {
    pub side: u32,
    pub roots: Vec<GuestSpan<'a>>,
    pub shader: Shader,
    pub images: Vec<Image<'a>>,
}

pub(super) fn captured<'a>(
    snapshots: &[Snapshot<'a>],
    address: u64,
    bytes: usize,
    alignment: u64,
) -> Result<GuestSpan<'a>, Failure> {
    if address < 4096
        || !address.is_multiple_of(alignment)
        || address
            .checked_add(bytes as u64)
            .is_none_or(|end| end > 1 << 48 || (address < 1 << 32 && end > 1 << 32))
    {
        return Err(invalid("invalid guest MRT resource range"));
    }
    Ok(GuestSpan {
        guest_va: address,
        bytes: snapshot_at(snapshots, address, bytes)?,
        access: Access::ReadOnly,
    })
}

pub(super) fn buffer_table(words: &[u8], stride: u32, records: u32) -> Result<u64, Failure> {
    let high = word(words, 4);
    let address = u64::from(word(words, 0)) | u64::from(high & 0xffff) << 32;
    if high >> 16 != stride
        || word(words, 8) != records
        || word(words, 12) != 0x5204
        || address < 4096
        || !address.is_multiple_of(16)
        || address + u64::from(records) * u64::from(stride) > 1 << 48
    {
        return Err(invalid("guest MRT V# does not match the verified table"));
    }
    Ok(address)
}

pub(super) fn original_descriptor(bytes: &[u8]) -> TSharp {
    TSharp(std::array::from_fn(|i| word(bytes, i * 4)))
}

pub(super) fn texture_backing(descriptor: TSharp) -> Result<NeoGuestBufferRange, Failure> {
    let extent = [descriptor.width(), descriptor.height()];
    let address = if descriptor.tile_mode() == tile::R_X_64KB {
        descriptor.base_field() & !0xffff
    } else {
        descriptor.base_field()
    };
    let bytes = match descriptor.format() {
        169 | 174 | 177 | 181 | 182 => {
            TextureUpload::block_compressed_capture_bytes(descriptor.0, address, extent)
                .map_err(invalid)?
        }
        56 | 130 => {
            TextureUpload::validate_rgba8_layout(descriptor.0, address, extent).map_err(invalid)?;
            if descriptor.0[4] & 0x3fff != 0
                || descriptor.0[6] & (0xff << 24 | 3 << 20) != 0
                || descriptor.0[7] != 0
            {
                return Err(invalid(
                    "guest MRT texture requires uncompressed color storage",
                ));
            }
            let format = tile::format(descriptor.format())
                .ok_or_else(|| invalid("missing guest MRT image format"))?;
            let surface = descriptor.surface(format, 1, 1).map_err(invalid)?;
            tile::Layout::new(&surface).map_err(invalid)?.total_size
        }
        _ => return Err(invalid("unsupported guest MRT texture format")),
    };
    Ok(NeoGuestBufferRange { address, bytes })
}

pub(super) fn image_upload<'a>(
    descriptor: TSharp,
    source: &Source<'a>,
) -> Result<TextureUpload<'a>, Failure> {
    let backing = texture_backing(descriptor)?;
    if source.guest_base != backing.address {
        return Err(invalid(
            "guest MRT texture source has the wrong allocation base",
        ));
    }
    let pixels = TargetSource {
        guest_base: source.guest_base,
        width: descriptor.width(),
        height: descriptor.height(),
        pixels: PixelSource::GuestTiled(source.bytes),
    };
    match descriptor.format() {
        169 | 174 | 177 | 181 | 182 => {
            TextureUpload::new_block_compressed(descriptor.0, pixels).map_err(invalid)
        }
        _ => {
            if source.bytes.len() as u64 != backing.bytes {
                return Err(invalid(
                    "guest MRT RGBA8 texture requires its entire mip-zero backing",
                ));
            }
            TextureUpload::new(descriptor.0, pixels).map_err(invalid)
        }
    }
}

pub(super) fn validate_nonoverlapping_roots(spans: &[GuestSpan<'_>]) -> Result<(), Failure> {
    for (index, span) in spans.iter().enumerate() {
        let end = span.guest_va + span.bytes.len() as u64;
        if spans[index + 1..].iter().any(|other| {
            let other_end = other.guest_va + other.bytes.len() as u64;
            other.guest_va < end && span.guest_va < other_end
        }) {
            return Err(invalid("guest MRT root or descriptor ranges overlap"));
        }
    }
    Ok(())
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
    let mut roots = vec![global, srt, frame];
    let (geometry, pixel, mut slots) = if word(frame.bytes, 0x78) == word(frame.bytes, 0x7c) {
        let shader = guest_mrt_shader::lower(gs, ps, frame.bytes, SIDE).map_err(invalid)?;
        (shader.geometry, shader.pixel, shader.texture_slots.to_vec())
    } else {
        let count = word(frame.bytes, 0);
        if !guest_mrt_shader::supports_active_material_count(ps.len(), count) {
            return Err(invalid(
                "guest MRT material count is outside the verified profiles",
            ));
        }
        let sampler_va = buffer_table(global.bytes, 16, SAMPLER_COUNT)?;
        let material_va = buffer_table(srt.bytes, MATERIAL_STRIDE, count)?;
        let sampler = captured(snapshots, sampler_va, (16 * SAMPLER_COUNT) as usize, 16)?;
        let material = captured(
            snapshots,
            material_va,
            (count * MATERIAL_STRIDE) as usize,
            16,
        )?;
        let inputs = ActiveInputs {
            side: SIDE,
            frame: frame.bytes,
            global: global.bytes,
            srt: srt.bytes,
            materials: material.bytes,
            samplers: sampler.bytes,
        };
        let shader = if let Some(renderer) = renderer {
            let profile = if ps.len() == PS_AD33_DWORDS {
                MaterialSlotProfile::Ad33
            } else {
                MaterialSlotProfile::F2f1
            };
            // The GPU selector proves the same immutable tables retained by the draw.
            unsafe {
                guest_mrt_shader::lower_active_with_gpu_slots(gs, ps, inputs, || {
                    renderer
                        .active_material_slots(profile, frame.bytes, material.bytes, sampler.bytes)
                        .map_err(|(_, error)| error)
                })
            }
        } else {
            guest_mrt_shader::lower_active(gs, ps, inputs)
        }
        .map_err(invalid)?;
        roots.extend([sampler, material]);
        (shader.geometry, shader.pixel, shader.texture_slots)
    };
    if [geometry.code.len(), pixel.code.len()]
        .into_iter()
        .any(|size| size > CODE_BYTES / size_of::<u32>())
    {
        return Err(invalid("guest MRT shader exceeds the verified code BO"));
    }

    slots.sort_unstable();
    slots.dedup();
    if !(1..=MAX_TEXTURES).contains(&slots.len()) || slots.iter().any(|&slot| slot >= TEXTURE_COUNT)
    {
        return Err(invalid(
            "guest MRT textures exceed the verified slot budget",
        ));
    }
    validate_nonoverlapping_roots(&roots)?;
    Ok(Selection {
        roots,
        table,
        shader: Shader {
            geometry: geometry.code,
            pixel: pixel.code,
            texture_slots: slots,
        },
    })
}

pub(super) fn describe(
    request: &NeoGuestMrtRequest,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'_>],
    renderer: Option<&Renderer>,
) -> Result<NeoGuestMrtViewsExtended, Failure> {
    let selection = select(request, gs, ps, snapshots, renderer)?;
    let mut spans = selection.roots;
    let mut output = NeoGuestMrtViewsExtended::default();
    for (view, slot) in output.views.iter_mut().zip(selection.shader.texture_slots) {
        let address = selection.table + u64::from(slot) * TSHARP_BYTES as u64;
        let source = if snapshot_at(snapshots, address, TSHARP_BYTES).is_ok() {
            let descriptor = captured(snapshots, address, TSHARP_BYTES, 16)?;
            spans.push(descriptor);
            texture_backing(original_descriptor(descriptor.bytes))?
        } else {
            NeoGuestBufferRange::default()
        };
        *view = NeoGuestMrtView {
            slot,
            reserved: 0,
            descriptor_address: address,
            source,
        };
        output.count += 1;
    }
    validate_nonoverlapping_roots(&spans)?;
    Ok(output)
}

pub(super) fn validate<'a>(
    request: &NeoGuestMrtRequest,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'a>],
    sources: &[Source<'a>],
    renderer: Option<&Renderer>,
) -> Result<Draw<'a>, Failure> {
    let selection = select(request, gs, ps, snapshots, renderer)?;
    let slots = &selection.shader.texture_slots;
    if slots.len() != sources.len() {
        return Err(invalid(
            "guest MRT textures must cover the exact reachable slots",
        ));
    }
    let mut spans = selection.roots.clone();
    let mut images = Vec::with_capacity(slots.len());
    let mut upload_bytes = 0;
    for &slot in slots {
        let source = sources
            .iter()
            .find(|source| source.slot == slot)
            .ok_or_else(|| invalid(format!("missing guest MRT texture slot {slot}")))?;
        let address = selection.table + u64::from(slot) * TSHARP_BYTES as u64;
        let descriptor = captured(snapshots, address, TSHARP_BYTES, 16)?;
        let upload = image_upload(original_descriptor(descriptor.bytes), source)?;
        if upload.bytes().len() > MAX_TEXTURE_BYTES - upload_bytes {
            return Err(invalid(
                "guest MRT native textures exceed the shared upload budget",
            ));
        }
        upload_bytes += upload.bytes().len();
        spans.push(descriptor);
        images.push(Image { descriptor, upload });
    }
    validate_nonoverlapping_roots(&spans)?;
    Ok(Draw {
        side: SIDE,
        roots: selection.roots,
        shader: selection.shader,
        images,
    })
}

impl Draw<'_> {
    pub(super) fn plane_bytes(&self) -> usize {
        self.side as usize * self.side as usize * 4
    }

    pub(super) fn execute(&self, device: &Device, previous: &[u8]) -> Result<Vec<u8>, Failure> {
        if self.side != SIDE || previous.len() != OUTPUT_BYTES {
            return Err(invalid(
                "guest MRT requires three complete initial RGBA8 planes",
            ));
        }
        self.execute_fullscreen(device, previous)
    }

    pub(super) fn execute_material(
        &self,
        device: &Device,
        previous: &[u8],
    ) -> Result<Vec<u8>, Failure> {
        if previous.len() != self.plane_bytes() {
            return Err(invalid(
                "guest material draw requires one complete initial RGBA8 plane",
            ));
        }
        self.execute_fullscreen(device, previous)
    }

    pub(super) fn execute_material_mrt2(
        &self,
        device: &Device,
        previous: &[u8],
    ) -> Result<Vec<u8>, Failure> {
        if self.side != SIDE || previous.len() != MATERIAL_MRT2_BYTES {
            return Err(invalid(
                "guest two-target material draw requires two complete 256-square RGBA8 planes",
            ));
        }
        self.execute_fullscreen(device, previous)
    }

    fn execute_fullscreen(&self, device: &Device, previous: &[u8]) -> Result<Vec<u8>, Failure> {
        let gpu = |error| (GPU_ERROR, error);
        let textures = self
            .images
            .iter()
            .map(|image| image.upload.bind(device).map_err(gpu))
            .collect::<Result<Vec<_>, _>>()?;
        let descriptors: Vec<[u8; TSHARP_BYTES]> = textures
            .iter()
            .map(|texture| {
                let mut bytes = [0; TSHARP_BYTES];
                for (dst, value) in bytes.chunks_exact_mut(4).zip(texture.descriptor) {
                    dst.copy_from_slice(&value.to_le_bytes());
                }
                bytes
            })
            .collect();

        // Keep the verified guest frame, SRT and V# pointers. Replace only the selected
        // texture table records with views into private native texture allocations.
        let mut spans = self.roots.clone();
        spans.extend(
            self.images
                .iter()
                .zip(&descriptors)
                .map(|(image, bytes)| GuestSpan {
                    bytes,
                    ..image.descriptor
                }),
        );
        let resources = GuestResources::bind(device, &spans).map_err(gpu)?;
        let [global, srt] = [self.roots[0], self.roots[1]];
        let ps_global = resources
            .lookup(global.guest_va, GLOBAL_BYTES as u64, 16)
            .map_err(invalid)?;
        let ps_srt = resources
            .lookup(srt.guest_va, SRT_BYTES as u64, 8)
            .map_err(invalid)?;
        let roots = [ps_global.buffer.va, ps_srt.buffer.va];
        let mut inputs: Vec<_> = resources
            .buffers()
            .filter(|bo| !roots.contains(&bo.va))
            .collect();
        inputs.extend(textures.iter().map(|texture| &texture.buffer));

        let mut geometry = device.alloc(CODE_BYTES as u64, DOMAIN_GTT).map_err(gpu)?;
        let mut pixel = device.alloc(CODE_BYTES as u64, DOMAIN_GTT).map_err(gpu)?;
        for (buffer, stage) in [
            (&mut geometry, &self.shader.geometry),
            (&mut pixel, &self.shader.pixel),
        ] {
            buffer.try_dwords().map_err(gpu)?[..stage.len()].copy_from_slice(stage);
        }
        let plane_bytes = self.plane_bytes();
        let srgb = LinearRgba8Target::new_srgb(self.side, self.side).map_err(gpu)?;
        let unorm = LinearRgba8Target::new(self.side, self.side).map_err(gpu)?;
        let layouts = [&srgb, &unorm, &unorm];
        let layouts = &layouts[..previous.len() / plane_bytes];
        let mut targets = layouts
            .iter()
            .zip(previous.chunks_exact(plane_bytes))
            .map(|(layout, rgba)| target_with_image(device, layout, rgba).map_err(gpu))
            .collect::<Result<Vec<_>, _>>()?;
        let context = device.context().map_err(gpu)?;
        // Exact shader code and checked frame/material data establish each read.
        // The selected T# descriptors refer to the private textures retained in inputs.
        unsafe {
            match targets.as_slice() {
                [color] => gfx::draw_ngg_material_for_side(
                    device,
                    &context,
                    &NggMaterialDraw {
                        geometry: &geometry,
                        pixel: &pixel,
                        targets: [color],
                        ps_global: data_range(ps_global),
                        ps_srt: data_range(ps_srt),
                        inputs: &inputs,
                    },
                    self.side,
                ),
                [color, secondary] => gfx::draw_ngg_material_mrt2(
                    device,
                    &context,
                    &NggMaterialMrt2Draw {
                        geometry: &geometry,
                        pixel: &pixel,
                        targets: [color, secondary],
                        ps_global: data_range(ps_global),
                        ps_srt: data_range(ps_srt),
                        inputs: &inputs,
                    },
                ),
                [color, secondary, third] => gfx::draw_ngg_mrt(
                    device,
                    &context,
                    &NggMrtDraw {
                        geometry: &geometry,
                        pixel: &pixel,
                        targets: [color, secondary, third],
                        ps_global: data_range(ps_global),
                        ps_srt: data_range(ps_srt),
                        inputs: &inputs,
                    },
                ),
                _ => unreachable!("verified fullscreen output count"),
            }
        }
        .map_err(gpu)?;
        let mut output = Vec::with_capacity(previous.len());
        for (target, layout) in targets.iter_mut().zip(layouts) {
            output.extend(read_target(target, layout).map_err(gpu)?);
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rgba8_descriptor(address: u64) -> TSharp {
        TSharp([(address >> 8) as u32, 56 << 20, 0, 0x9050_0fac, 0, 0, 0, 0])
    }

    #[test]
    fn mrt_image_sources_require_complete_backing_and_checked_original_address() {
        let address = 0x1059_d000;
        let descriptor = rgba8_descriptor(address);
        let bytes = [0x24; 4096];
        let source = Source {
            slot: 1,
            guest_base: address,
            bytes: &bytes,
        };
        let upload = image_upload(descriptor, &source).unwrap();
        assert_eq!(&upload.bytes()[..4], &[0x24; 4]);
        let short = Source {
            bytes: &bytes[..128],
            ..source
        };
        assert!(image_upload(descriptor, &short).is_err());
        let wrong = Source {
            guest_base: address + 4096,
            ..source
        };
        assert!(image_upload(descriptor, &wrong).is_err());
        let mut bad = descriptor;
        bad.0[7] = 1;
        assert!(image_upload(bad, &source).is_err());
    }

    #[test]
    fn mrt_bc1_sources_keep_the_measured_visible_prefix() {
        let descriptor = TSharp([
            0x0054_8e40,
            0xca90_0008,
            0x00ff_c0ff,
            0x9058_2fac,
            0,
            0x0070_0080,
            0,
            0,
        ]);
        let bytes = vec![0x24; 0xb000];
        let source = Source {
            slot: 36287,
            guest_base: descriptor.base_field(),
            bytes: &bytes,
        };
        let backing = texture_backing(descriptor).unwrap();
        assert_eq!(
            (backing.address, backing.bytes),
            (source.guest_base, 0xb000)
        );
        let upload = image_upload(descriptor, &source).unwrap();
        assert_eq!(&upload.bytes()[..bytes.len()], &bytes);
        let native = TSharp(
            upload
                .descriptor_at(0x2000_0000, upload.bytes().len() as u64)
                .unwrap(),
        );
        assert_eq!((native.format(), native.tile_mode()), (169, tile::S_4KB));
        assert_eq!(
            (native.base_level(), native.last_level(), native.max_mip()),
            (2, 8, 8)
        );

        let truncated = Source {
            bytes: &bytes[..bytes.len() - 1],
            ..source
        };
        assert!(image_upload(descriptor, &truncated).is_err());
        let mut unsupported = descriptor;
        unsupported.0[3] &= !(0xf << 12);
        assert!(texture_backing(unsupported).is_err());
    }

    #[test]
    #[ignore = "requires the captured live three-material MRT draw"]
    fn active_mrt_describes_the_exact_material_and_texture_capture() {
        check_active_capture(
            "NEO_MRT_ACTIVE_CAPTURE",
            "PS_f2f1007c76e2654f.bin",
            &[9, 11, 18, 27424, 27425, 27426, 27427],
            &[4096, 4096, 4096, 8192, 8192, 131072, 131072],
        );
    }

    #[test]
    #[ignore = "requires the live two-material MRT draw and all captured texels"]
    fn active_two_material_mrt_binds_the_exact_lookahead_texture() {
        check_active_capture(
            "NEO_MRT_TWO_MATERIAL_CAPTURE",
            "PS_f2f1007c76e2654f.bin",
            &[9, 11, 18, 18856, 18857],
            &[4096, 4096, 4096, 131072, 131072],
        );
    }

    #[test]
    #[ignore = "requires the captured active ad33 MRT draw and texture payloads"]
    fn active_ad33_mrt_uses_the_one_captured_material_row() {
        check_active_capture(
            "NEO_MRT_AD33_CAPTURE",
            "PS_ad33a0d94e8c3611.bin",
            &[9, 11, 18221],
            &[4096, 4096, 8192],
        );
    }

    #[test]
    #[ignore = "requires the captured two-material AD33 MRT draw and texture payloads"]
    fn active_ad33_mrt_uses_the_captured_baked_second_row() {
        check_active_capture(
            "NEO_MRT_AD33_TWO_MATERIAL_CAPTURE",
            "PS_ad33a0d94e8c3611.bin",
            &[9, 11, 27315, 27316],
            &[4096, 4096, 8192, 8192],
        );
    }

    #[test]
    #[ignore = "requires the captured AD33 MRT horizontal coordinate flag and texture payloads"]
    fn active_ad33_mrt_accepts_the_captured_horizontal_coordinate_flag() {
        check_active_capture(
            "NEO_MRT_AD33_BIT10_CAPTURE",
            "PS_ad33a0d94e8c3611.bin",
            &[9, 11, 17791],
            &[4096, 4096, 8192],
        );
    }

    #[test]
    #[ignore = "requires the captured nine-row AD33 MRT and all eleven texture payloads"]
    fn active_ad33_mrt_accepts_the_captured_eleven_texture_set() {
        check_active_capture(
            "NEO_MRT_AD33_EXTENDED_CAPTURE",
            "PS_ad33a0d94e8c3611.bin",
            &[
                9, 11, 15306, 15307, 15308, 15309, 15310, 15311, 15312, 15440, 15441,
            ],
            &[
                4096, 4096, 8192, 8192, 65536, 8192, 131072, 131072, 131072, 131072, 131072,
            ],
        );
    }

    #[test]
    #[ignore = "requires the captured active AD33 draw with two BC1 textures"]
    fn active_ad33_mrt_accepts_both_captured_bc1_textures() {
        check_active_capture(
            "NEO_MRT_AD33_BC1_CAPTURE",
            "PS_ad33a0d94e8c3611.bin",
            &[9, 11, 33438, 36264, 36281, 36286, 36287, 36288, 36289],
            &[
                4096, 4096, 24576, 131072, 131072, 131072, 45056, 45056, 131072,
            ],
        );
    }

    fn check_active_capture(env: &str, ps_file: &str, slots: &[u32], measured: &[u64]) {
        let root = std::path::PathBuf::from(std::env::var_os(env).unwrap());
        let manifest = std::fs::read_to_string(root.join("manifest.txt")).unwrap();
        let read = |name: &str| std::fs::read(root.join(name)).unwrap();
        let address = |name: &str| {
            let prefix = format!("{name} VA 0x");
            let field = manifest
                .lines()
                .find_map(|line| line.strip_prefix(&prefix))
                .unwrap();
            u64::from_str_radix(field.split_whitespace().next().unwrap(), 16).unwrap()
        };
        let read_code = |name| {
            read(name)
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let gs = read_code("GS_12a47bd513e9932f.bin");
        let ps = read_code(ps_file);
        let request = NeoGuestMrtRequest {
            struct_size: size_of::<NeoGuestMrtRequest>() as u32,
            reserved: 0,
            ps_global: address("mrt-global-vsharp.bin"),
            ps_srt: address("mrt-ps-srt.bin"),
        };
        let root_files = [
            "mrt-global-vsharp.bin",
            "mrt-ps-srt.bin",
            "mrt-frame.bin",
            "mrt-material-before.storage.bin",
            "mrt-global-samplers-before.storage.bin",
        ];
        let mut captures: Vec<_> = root_files
            .iter()
            .map(|name| (address(name), read(name)))
            .collect();
        let snapshots: Vec<_> = captures
            .iter()
            .map(|(va, bytes)| (*va, bytes.as_slice()))
            .collect();
        let first = describe(&request, &gs, &ps, &snapshots, None).unwrap();
        assert_eq!(first.count, slots.len() as u32);
        for (view, &slot) in first.views.iter().zip(slots) {
            assert_eq!(view.slot, slot);
            assert_eq!(view.source, NeoGuestBufferRange::default());
            let name = format!("point-ps-texture-slot-{slot:05}-tsharp.bin");
            assert_eq!(view.descriptor_address, address(&name));
            captures.push((view.descriptor_address, read(&name)));
        }
        let snapshots: Vec<_> = captures
            .iter()
            .map(|(va, bytes)| (*va, bytes.as_slice()))
            .collect();
        let properties = describe(&request, &gs, &ps, &snapshots, None).unwrap();
        let mut backing = Vec::new();
        for (view, &size) in properties.views.iter().zip(measured) {
            assert_eq!(view.source.bytes, size);
            let name = format!("point-ps-texture-slot-{:05}-sampled.storage.bin", view.slot);
            // Only the two tile-5 prefixes were missing from this diagnostic capture.
            // Authored bytes here exercise the uploader's footprint check without a GPU.
            backing.push(if matches!(view.slot, 27424 | 27425) {
                vec![0; size as usize]
            } else {
                read(&name)
            });
        }
        let supplied: Vec<_> = properties
            .views
            .iter()
            .zip(&backing)
            .map(|(view, bytes)| Source {
                slot: view.slot,
                guest_base: view.source.address,
                bytes,
            })
            .collect();
        let draw = validate(&request, &gs, &ps, &snapshots, &supplied, None).unwrap();
        assert_eq!(draw.shader.texture_slots, slots);
        assert_eq!(draw.roots.len(), 5);
        assert_eq!(draw.images.len(), slots.len());
        let truncated = &supplied[..supplied.len() - 1];
        assert!(validate(&request, &gs, &ps, &snapshots, truncated, None).is_err());

        if slots.len() > 8 {
            check_extended_abi(&request, &gs, &ps, &snapshots, &supplied);
        }
    }

    fn check_extended_abi(
        request: &NeoGuestMrtRequest,
        gs: &[u32],
        ps: &[u32],
        snapshots: &[Snapshot<'_>],
        sources: &[Source<'_>],
    ) {
        use crate::guest_mrt_abi::{
            NeoGuestMrtViews, neo_renderer_describe_guest_mrt,
            neo_renderer_describe_guest_mrt_extended, neo_renderer_validate_guest_mrt,
        };
        use crate::{INVALID_ARGUMENT, NeoGuestMrtTexture, NeoGuestReadRange, OK};
        use std::ptr::null_mut;

        let ranges: Vec<_> = snapshots
            .iter()
            .map(|&(address, bytes)| NeoGuestReadRange {
                address,
                bytes: bytes.as_ptr(),
                size: bytes.len(),
            })
            .collect();
        let textures: Vec<_> = sources
            .iter()
            .map(|source| NeoGuestMrtTexture {
                slot: source.slot,
                reserved: 0,
                source: NeoGuestReadRange {
                    address: source.guest_base,
                    bytes: source.bytes.as_ptr(),
                    size: source.bytes.len(),
                },
            })
            .collect();
        let mut legacy = NeoGuestMrtViews {
            count: u32::MAX,
            reserved: u32::MAX,
            ..Default::default()
        };
        let mut extended = NeoGuestMrtViewsExtended::default();
        unsafe {
            assert_eq!(
                neo_renderer_describe_guest_mrt(
                    request,
                    gs.as_ptr(),
                    gs.len(),
                    ps.as_ptr(),
                    ps.len(),
                    ranges.as_ptr(),
                    ranges.len(),
                    &mut legacy,
                    null_mut(),
                    0,
                ),
                INVALID_ARGUMENT,
            );
            assert_eq!(
                neo_renderer_describe_guest_mrt_extended(
                    request,
                    gs.as_ptr(),
                    gs.len(),
                    ps.as_ptr(),
                    ps.len(),
                    ranges.as_ptr(),
                    ranges.len(),
                    &mut extended,
                    null_mut(),
                    0,
                ),
                OK,
            );
            assert_eq!(
                neo_renderer_validate_guest_mrt(
                    request,
                    gs.as_ptr(),
                    gs.len(),
                    ps.as_ptr(),
                    ps.len(),
                    ranges.as_ptr(),
                    ranges.len(),
                    textures.as_ptr(),
                    textures.len(),
                    null_mut(),
                    0,
                ),
                OK,
            );
        }
        assert_eq!((legacy.count, legacy.reserved), (u32::MAX, u32::MAX));
        assert_eq!(extended.count as usize, sources.len());
        for (view, source) in extended.views.iter().zip(sources) {
            assert_eq!(view.slot, source.slot);
            assert_eq!(view.source.address, source.guest_base);
            assert_eq!(view.source.bytes, source.bytes.len() as u64);
        }
    }

    #[test]
    #[ignore = "requires the exact archived MRT GS and PS"]
    fn archived_mrt_draw_validates_selected_slots_and_immutable_inputs() {
        let root = std::path::PathBuf::from(std::env::var_os("NEO_MRT_CAPTURE").unwrap());
        let read_code = |name| {
            std::fs::read(root.join(name))
                .unwrap()
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let gs = read_code("GS_12a47bd513e9932f.bin");
        let ps = read_code("PS_f2f1007c76e2654f.bin");

        const GLOBAL: u64 = 0x10_0141_6cd0;
        const SRT: u64 = 0x10_4b5f_6ae0;
        const FRAME: u64 = 0x10_4b5f_6b80;
        const TABLE: u64 = 0x10_0427_9fa0;
        const A: u64 = 0x1059_d000;
        const B: u64 = 0x1059_e000;
        let request = NeoGuestMrtRequest {
            struct_size: size_of::<NeoGuestMrtRequest>() as u32,
            reserved: 0,
            ps_global: GLOBAL,
            ps_srt: SRT,
        };
        let mut global = [0; GLOBAL_BYTES];
        for (dst, value) in global[16..].chunks_exact_mut(4).zip([
            TABLE as u32,
            ((TABLE >> 32) as u32) | (32 << 16),
            TEXTURE_COUNT,
            0x5204,
        ]) {
            dst.copy_from_slice(&value.to_le_bytes());
        }
        let mut srt = [0; SRT_BYTES];
        srt[16..24].copy_from_slice(&FRAME.to_le_bytes());
        let mut frame = [0; FRAME_BYTES];
        frame[0x10..0x14].copy_from_slice(&SIDE.to_le_bytes());
        frame[0x20..0x24].copy_from_slice(&1u32.to_le_bytes());
        frame[0x30..0x34].copy_from_slice(&2u32.to_le_bytes());
        frame[0x40..0x44].copy_from_slice(&1u32.to_le_bytes());
        let descriptors = [A, B].map(|base| {
            let mut bytes = [0; TSHARP_BYTES];
            for (dst, value) in bytes.chunks_exact_mut(4).zip(rgba8_descriptor(base).0) {
                dst.copy_from_slice(&value.to_le_bytes());
            }
            bytes
        });
        let pixels = [[0x12; 4096], [0x24; 4096]];
        let sources = [
            Source {
                slot: 2,
                guest_base: B,
                bytes: &pixels[1],
            },
            Source {
                slot: 1,
                guest_base: A,
                bytes: &pixels[0],
            },
        ];
        let snapshots = [
            (GLOBAL, global.as_slice()),
            (SRT, srt.as_slice()),
            (FRAME, frame.as_slice()),
            (TABLE + 32, descriptors[0].as_slice()),
            (TABLE + 64, descriptors[1].as_slice()),
        ];
        let draw = validate(&request, &gs, &ps, &snapshots, &sources, None).unwrap();
        assert_eq!(draw.shader.texture_slots, [1, 2]);
        assert_eq!(draw.images.len(), 2);
        assert_eq!(draw.images[0].descriptor.guest_va, TABLE + 32);
        assert_eq!(draw.images[1].descriptor.guest_va, TABLE + 64);
        assert!(validate(&request, &gs, &ps, &snapshots, &sources[..1], None).is_err());
        assert!(validate(&request, &gs, &ps, &snapshots[..4], &sources, None).is_err());
        let mut unsafe_frame = frame;
        unsafe_frame[..4].copy_from_slice(&1u32.to_le_bytes());
        unsafe_frame[0x7c..0x80].copy_from_slice(&1u32.to_le_bytes());
        let mut active = snapshots;
        active[2].1 = &unsafe_frame;
        assert!(validate(&request, &gs, &ps, &active, &sources, None).is_err());
    }
}
