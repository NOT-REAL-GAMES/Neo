use crate::guest_blur_abi::{NeoGuestBlurInput, NeoGuestBlurRequest};
use crate::guest_buffer_ops_abi::NeoGuestBufferRange;
use crate::guest_downsample_abi::NeoGuestMipView;
use crate::guest_draw::{lower_shader, shader_digest};
use crate::guest_rectangle::{
    Snapshot, invalid, read_target, snapshot_at, target_with_image, word,
};
use crate::{Failure, GPU_ERROR};
use neo_amd::hw::amdgpu::{DOMAIN_GTT, Device};
use neo_amd::hw::gfx::{self, BLUR_SRT_BYTES, LinearRgba8Target, NggBlurDraw, NggDataRange};
use neo_amd::hw::guest_texture::{PixelSource, TSharp, TargetSource, TextureUpload};
use neo_amd::hw::tile;

pub(super) const GS_DWORDS: usize = 44;
pub(super) const PS_DWORDS: usize = 84;
const MIP_THREE_SIDE: u32 = 256;
const MIP_ONE_SIDE: u32 = 1024;
const MIP_ZERO_SIDE: u32 = 2048;
const FRAME_BYTES: usize = 0x7c;
const MAX_TAPS: usize = 97;
const VA_LIMIT: u64 = 1 << 48;
const COLOR_BYTES: u64 = 0x156_0000;
const DCC_BYTES: u64 = 0x1_8000;

const GS_SHA: [u8; 32] = [
    0xfb, 0x45, 0xf0, 0xa9, 0x42, 0xd7, 0x48, 0xb4, 0x88, 0x93, 0xf2, 0x2b, 0x43, 0x03, 0x89, 0x04,
    0x85, 0xe9, 0x1d, 0x41, 0xf5, 0xf5, 0x37, 0x37, 0x16, 0x12, 0x67, 0xb8, 0xc3, 0x09, 0xdb, 0x3d,
];
const HORIZONTAL_SHA: [u8; 32] = [
    0x09, 0xb5, 0xfd, 0x4a, 0xcb, 0xfa, 0xa3, 0x24, 0x5c, 0xe1, 0xd8, 0x40, 0x6e, 0xe1, 0x36, 0xa1,
    0x5e, 0x91, 0x9e, 0xb5, 0xe0, 0x9a, 0xde, 0x4e, 0x04, 0x49, 0xd2, 0x3f, 0x7b, 0x77, 0x44, 0xa8,
];
const VERTICAL_SHA: [u8; 32] = [
    0x53, 0x9d, 0x9c, 0xe5, 0x3c, 0x31, 0x78, 0x7f, 0xf3, 0x33, 0x55, 0x12, 0x77, 0xb2, 0x0b, 0x3a,
    0x0e, 0x04, 0x25, 0xcd, 0xe5, 0xfb, 0x02, 0xa5, 0x95, 0x41, 0x72, 0x00, 0xcf, 0x86, 0x19, 0x05,
];

pub(super) struct Draw<'a> {
    pub input: NeoGuestBlurInput,
    geometry: Vec<u32>,
    pixel: Vec<u32>,
    weights: &'a [u8],
    frame: &'a [u8],
    vsharp: [u32; 4],
}

fn capture<'a>(
    snapshots: &[Snapshot<'a>],
    address: u64,
    bytes: usize,
    alignment: u64,
) -> Result<&'a [u8], Failure> {
    if address < 4096
        || !address.is_multiple_of(alignment)
        || address
            .checked_add(bytes as u64)
            .is_none_or(|end| end > VA_LIMIT)
    {
        return Err(invalid("invalid guest blur resource range"));
    }
    snapshot_at(snapshots, address, bytes)
}

pub(super) fn resolve_input(view: TSharp, lod: f32) -> Result<NeoGuestBlurInput, Failure> {
    let level = match (view.base_level(), view.last_level()) {
        (0, 0) => 0,
        (1, 1) => 1,
        _ => 3,
    };
    resolve_input_for_level(view, lod, level)
}

pub(super) fn resolve_input_for_level(
    view: TSharp,
    lod: f32,
    level: u32,
) -> Result<NeoGuestBlurInput, Failure> {
    let raw = view.0;
    let color = view.base_field();
    let metadata = u64::from(raw[7]) << 16 | u64::from(raw[6] >> 24) << 8;
    let [base, last] = [view.base_level(), view.last_level()];
    // Measured physical ranges in the 2048² R_X chain. An explicit base
    // level makes guest LOD 0 select the first mip available in the view.
    let (side, data_offset, dcc_offset, dcc_bytes) = match (level, base, last) {
        (0, 0, 0) if lod == 0.0 => (MIP_ZERO_SIDE, 0x56_0000, 0x8000, 0x1_0000),
        (1, 1, 1) if lod == 0.0 => (MIP_ONE_SIDE, 0x16_0000, 0x4000, 0x4000),
        (3, 3, 3) if lod.is_finite() => (MIP_THREE_SIDE, 0x2_0000, 0x2000, 0x1000),
        (3, 3, 4..=11) if lod == 0.0 => (MIP_THREE_SIDE, 0x2_0000, 0x2000, 0x1000),
        (3, 0, 3..=11) if lod == 3.0 => (MIP_THREE_SIDE, 0x2_0000, 0x2000, 0x1000),
        _ => {
            return Err(invalid(
                "guest blur source must select a verified mip view (0, 1 or 3)",
            ));
        }
    };
    if raw[1] & !0xff != 0xc820_0000
        || raw[2] != 0x01ff_c1ff
        || raw[3] & !(0xff << 12) != 0x91b0_0fac
        || raw[4..6] != [0, 0x0070_00b0]
        || raw[6] & 0xff_ffff != 0x006b_0000
        || color < 4096
        || !color.is_multiple_of(65536)
        || color + COLOR_BYTES > VA_LIMIT
        || metadata < 4096
        || !metadata.is_multiple_of(4096)
        || metadata + DCC_BYTES > VA_LIMIT
        || (color < metadata + DCC_BYTES && metadata < color + COLOR_BYTES)
    {
        return Err(invalid(
            "guest blur source is outside the verified sRGB/DCC allocation layout",
        ));
    }
    Ok(NeoGuestBlurInput {
        color_allocation: color,
        metadata_allocation: metadata,
        mip: NeoGuestMipView {
            level,
            side,
            data: NeoGuestBufferRange {
                address: color + data_offset,
                bytes: u64::from(side) * u64::from(side) * 4,
            },
            metadata: NeoGuestBufferRange {
                address: metadata + dcc_offset,
                bytes: dcc_bytes,
            },
        },
    })
}

pub(super) fn resolved_srgb_mip_for_side(
    base: u64,
    side: u32,
    source: &[u8],
) -> Result<TextureUpload<'_>, Failure> {
    if !matches!(side, MIP_THREE_SIDE | MIP_ONE_SIDE | MIP_ZERO_SIDE) {
        return Err(invalid("unsupported resolved sRGB mip extent"));
    }
    // Copy the resolved logical mip into its own native texture. It retains
    // sRGB sampler conversion, with no desktop dependency on guest tiling.
    let last = side - 1;
    let descriptor = [
        (base >> 8) as u32,
        (base >> 40) as u32 | 130 << 20 | (last & 3) << 30,
        1 << 31 | last << 14 | last >> 2,
        9 << 28 | tile::R_X_64KB << 20 | 0xfac,
        0,
        4 << 20,
        0,
        0,
    ];
    TextureUpload::new(
        descriptor,
        TargetSource {
            guest_base: base,
            width: side,
            height: side,
            pixels: PixelSource::ResolvedRgba8(source),
        },
    )
    .map_err(invalid)
}

fn short_weight_records(level: u32, taps: usize) -> Option<u32> {
    match (level, taps) {
        (3, 17) => Some(5),
        (3, 23) => Some(6),
        (0 | 1, 5) => Some(2),
        (0, 3) => Some(1),
        _ => None,
    }
}

fn capture_weights<'a>(
    capture_bytes: &[Snapshot<'a>],
    vsharp: [u32; 4],
    taps: usize,
    level: u32,
) -> Result<&'a [u8], Failure> {
    let [low, high, records, flags] = vsharp;
    let stride = high >> 16;
    let address = u64::from(low) | (u64::from(high & 0xffff) << 32);
    // On Raphael the retained V# makes the scalar dwordx2 reads return zero
    // past its extent. The captured short profiles use the same load and V# flags.
    let backed_bytes = if stride == 8
        && flags == 0x0000_5204
        && short_weight_records(level, taps) == Some(records)
    {
        records as usize * 8
    } else {
        taps * 8
    };
    if !matches!(stride, 0 | 4 | 8 | 16)
        || !matches!(flags, 0x0000_5204 | 0x3000_5004)
        || u64::from(records) * u64::from(stride.max(1)) < backed_bytes as u64
    {
        return Err(invalid(
            "guest blur weight V# does not cover the verified scalar reads",
        ));
    }
    let bytes = capture(capture_bytes, address, backed_bytes, 4)?;
    if bytes
        .chunks_exact(4)
        .any(|word| !f32::from_le_bytes(word.try_into().unwrap()).is_finite())
    {
        return Err(invalid(
            "guest blur taps must contain finite offsets and weights",
        ));
    }
    Ok(bytes)
}

pub(super) fn validate<'a>(
    request: &NeoGuestBlurRequest,
    gs: &[u32],
    ps: &[u32],
    snapshots: &[Snapshot<'a>],
) -> Result<Draw<'a>, Failure> {
    if gs.len() != GS_DWORDS || ps.len() != PS_DWORDS || shader_digest(gs) != GS_SHA {
        return Err(invalid("unsupported guest blur geometry shader"));
    }
    let axis = match shader_digest(ps) {
        HORIZONTAL_SHA => 0,
        VERTICAL_SHA => 4,
        _ => return Err(invalid("unsupported guest blur pixel shader")),
    };
    let root = capture(snapshots, request.ps_srt, BLUR_SRT_BYTES, 8)?;
    let frame_address = u64::from_le_bytes(root[0x30..0x38].try_into().unwrap());
    let frame = capture(snapshots, frame_address, FRAME_BYTES, 4)?;
    let taps = word(frame, 8) as i32;
    let pitch = f32::from_bits(word(frame, axis));
    if !(1..=MAX_TAPS as i32).contains(&taps) || !pitch.is_finite() {
        return Err(invalid(
            "guest blur scalar block has unsupported tap count or pitch",
        ));
    }
    let vsharp = std::array::from_fn(|i| word(root, i * 4));
    let tsharp = TSharp(std::array::from_fn(|i| word(root, 0x10 + i * 4)));
    let input = resolve_input(tsharp, f32::from_bits(word(frame, 0x78)))?;
    if matches!(input.mip.level, 0 | 1)
        && (vsharp[1] >> 16 != 8
            || short_weight_records(input.mip.level, taps as usize) != Some(vsharp[2])
            || vsharp[3] != 0x0000_5204
            || pitch != 1.0 / input.mip.side as f32)
    {
        return Err(invalid(
            "guest blur differs from the measured pitch or weight profile",
        ));
    }
    let weights = capture_weights(snapshots, vsharp, taps as usize, input.mip.level)?;
    let geometry = lower_shader(gs, gfx::BLUR_GS_VGPRS / 4 - 1)?;
    let pixel = lower_shader(ps, gfx::BLUR_PS_VGPRS / 4 - 1)?;
    Ok(Draw {
        input,
        geometry,
        pixel,
        weights,
        frame,
        vsharp,
    })
}

impl Draw<'_> {
    pub(super) fn rgba_bytes(&self) -> usize {
        self.input.mip.data.bytes as usize
    }

    pub(super) fn execute(
        &self,
        device: &Device,
        source: &[u8],
        previous: &[u8],
    ) -> Result<Vec<u8>, Failure> {
        let side = self.input.mip.side;
        if source.len() != self.rgba_bytes() || previous.len() != self.rgba_bytes() {
            return Err(invalid(
                "guest blur requires tight, complete RGBA8 planes for the checked mip",
            ));
        }
        let gpu = |error| (GPU_ERROR, error);
        let texture = resolved_srgb_mip_for_side(self.input.mip.data.address, side, source)?
            .bind(device)
            .map_err(gpu)?;

        let mut weights = device
            .alloc(self.weights.len() as u64, DOMAIN_GTT)
            .map_err(gpu)?;
        weights.try_bytes().map_err(gpu)?[..self.weights.len()].copy_from_slice(self.weights);
        let mut frame = device.alloc(FRAME_BYTES as u64, DOMAIN_GTT).map_err(gpu)?;
        let native_frame = frame.try_bytes().map_err(gpu)?;
        native_frame[..FRAME_BYTES].copy_from_slice(self.frame);
        // The selected guest mip is the only mip in the native texture.
        native_frame[0x78..0x7c].fill(0);

        let mut srt = device
            .alloc(BLUR_SRT_BYTES as u64, DOMAIN_GTT)
            .map_err(gpu)?;
        // Relocate only the address. The allocation size may be page-rounded,
        // but the scalar load still observes the original descriptor bound.
        let [_, high, records, flags] = self.vsharp;
        let srt_words = srt.try_dwords().map_err(gpu)?;
        srt_words[..4].copy_from_slice(&[
            weights.va as u32,
            (high & !0xffff) | (weights.va >> 32) as u32,
            records,
            flags,
        ]);
        srt_words[4..12].copy_from_slice(&texture.descriptor);
        srt_words[12..14].copy_from_slice(&[frame.va as u32, (frame.va >> 32) as u32]);

        let mut geometry = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
        let mut pixel = device.alloc(4096, DOMAIN_GTT).map_err(gpu)?;
        for (bo, code) in [(&mut geometry, &self.geometry), (&mut pixel, &self.pixel)] {
            let words = bo.try_dwords().map_err(gpu)?;
            words.fill(0xbf9f_0000);
            words[..code.len()].copy_from_slice(code);
        }
        let layout = LinearRgba8Target::new_srgb(side, side).map_err(gpu)?;
        let mut target = target_with_image(device, &layout, previous).map_err(gpu)?;
        let context = device.context().map_err(gpu)?;
        // Digest-checked shaders read only the private SRT, finite coefficient
        // span, verified scalar block and one texture prepared above.
        unsafe {
            gfx::draw_ngg_blur_for_side(
                device,
                &context,
                &NggBlurDraw {
                    geometry: &geometry,
                    pixel: &pixel,
                    target: &target,
                    ps_srt: NggDataRange {
                        buffer: &srt,
                        offset: 0,
                        bytes: BLUR_SRT_BYTES as u64,
                    },
                    inputs: &[&weights, &frame, &texture.buffer],
                },
                side,
            )
        }
        .map_err(gpu)?;
        read_target(&mut target, &layout).map_err(gpu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COLOR: u64 = 0xfb_d036_0000;
    const METADATA: u64 = COLOR + COLOR_BYTES;

    fn tsharp(base_level: u32, last_level: u32) -> TSharp {
        TSharp([
            (COLOR >> 8) as u32,
            (COLOR >> 40) as u32 | 0xc820_0000,
            0x01ff_c1ff,
            0x91b0_0fac | last_level << 16 | base_level << 12,
            0,
            0x0070_00b0,
            0x006b_0000,
            (METADATA >> 16) as u32,
        ])
    }

    #[test]
    fn blur_selects_the_exact_color_and_dcc_mip_three_ranges() {
        let input = resolve_input(tsharp(0, 11), 3.0).unwrap();
        assert_eq!(input.color_allocation, COLOR);
        assert_eq!(input.metadata_allocation, METADATA);
        assert_eq!(input.mip.side, 256);
        assert_eq!(input.mip.data.address, COLOR + 0x20000);
        assert_eq!(input.mip.data.bytes, 0x40000);
        assert_eq!(input.mip.metadata.address, METADATA + 0x2000);
        assert_eq!(input.mip.metadata.bytes, 0x1000);
        assert_eq!(resolve_input(tsharp(3, 3), 0.0).unwrap(), input);
        assert_eq!(resolve_input(tsharp(3, 11), 0.0).unwrap(), input);
        assert!(resolve_input(tsharp(0, 11), 2.5).is_err());
        assert!(resolve_input(tsharp(3, 11), 1.0).is_err());
        assert!(resolve_input(tsharp(2, 2), 3.0).is_err());
        assert!(resolve_input(tsharp(3, 3), f32::NAN).is_err());
    }

    #[test]
    fn blur_resolves_only_the_measured_full_resolution_view() {
        let input = resolve_input(tsharp(0, 0), 0.0).unwrap();
        assert_eq!(input.mip.level, 0);
        assert_eq!(input.mip.side, 2048);
        assert_eq!(input.mip.data.address, COLOR + 0x56_0000);
        assert_eq!(input.mip.data.bytes, 0x100_0000);
        assert_eq!(input.mip.metadata.address, METADATA + 0x8000);
        assert_eq!(input.mip.metadata.bytes, 0x1_0000);
        assert!(resolve_input(tsharp(0, 0), 1.0).is_err());
        assert!(resolve_input(tsharp(0, 0), f32::NAN).is_err());
        assert!(resolve_input(tsharp(0, 11), 0.0).is_err());
        assert!(resolve_input_for_level(tsharp(0, 0), 0.0, 3).is_err());

        let rgba = vec![0; input.mip.data.bytes as usize];
        let upload = resolved_srgb_mip_for_side(input.mip.data.address, 2048, &rgba).unwrap();
        let desc = TSharp(upload.descriptor_at(COLOR, rgba.len() as u64).unwrap());
        assert_eq!([desc.width(), desc.height()], [2048, 2048]);
        assert_eq!(
            [desc.base_level(), desc.last_level(), desc.max_mip()],
            [0; 3]
        );
        assert_eq!(
            [desc.format(), desc.tile_mode(), desc.dst_sel()],
            [130, tile::LINEAR, 0xfac]
        );
        assert_eq!(upload.row_pitch(), 8192);
        assert_eq!(upload.bytes(), &rgba);
        assert!(
            resolved_srgb_mip_for_side(input.mip.data.address, 2048, &rgba[..rgba.len() - 4])
                .is_err()
        );
    }

    #[test]
    fn blur_resolves_the_mip_one_view_as_one_native_srgb_level() {
        let input = resolve_input(tsharp(1, 1), 0.0).unwrap();
        assert_eq!(input.mip.level, 1);
        assert_eq!(input.mip.side, 1024);
        assert_eq!(input.mip.data.address, COLOR + 0x16_0000);
        assert_eq!(input.mip.data.bytes, 0x40_0000);
        assert_eq!(input.mip.metadata.address, METADATA + 0x4000);
        assert_eq!(input.mip.metadata.bytes, 0x4000);
        assert!(resolve_input(tsharp(1, 2), 0.0).is_err());
        assert!(resolve_input(tsharp(1, 1), 1.0).is_err());

        let rgba = vec![0xa5; input.mip.data.bytes as usize];
        let upload = resolved_srgb_mip_for_side(input.mip.data.address, 1024, &rgba).unwrap();
        let desc = TSharp(upload.descriptor_at(COLOR, rgba.len() as u64).unwrap());
        assert_eq!([desc.width(), desc.height()], [1024, 1024]);
        assert_eq!(
            [desc.base_level(), desc.last_level(), desc.max_mip()],
            [0; 3]
        );
        assert_eq!(
            [desc.format(), desc.tile_mode(), desc.dst_sel()],
            [130, tile::LINEAR, 0xfac]
        );
        assert_eq!(upload.row_pitch(), 4096);
        assert_eq!(upload.bytes(), &rgba);
    }

    #[test]
    fn blur_validates_each_scalar_weight_pair() {
        let va = 0x1000;
        let vsharp = [va as u32, 8 << 16, 2, 0x5204];
        let mut data = [0; 16];
        data[..4].copy_from_slice(&1.5f32.to_le_bytes());
        assert_eq!(
            capture_weights(&[(va, &data)], vsharp, 2, 3).unwrap(),
            &data
        );
        assert!(capture_weights(&[(va, &data)], vsharp, 3, 3).is_err());
        assert!(capture_weights(&[(va, &data[..8])], vsharp, 2, 3).is_err());
        data[12..16].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(capture_weights(&[(va, &data)], vsharp, 2, 3).is_err());
    }

    #[test]
    fn blur_accepts_only_the_measured_short_weight_buffer_profiles() {
        let va = 0x10_0000_1000;
        for (taps, records) in [(17, 5), (23, 6)] {
            let descriptor = [va as u32, 8 << 16 | (va >> 32) as u32, records, 0x5204];
            let len = records as usize * 8;
            let mut bytes = [0; 56];
            // The additional captured bytes lie outside the descriptor's extent.
            bytes[len..len + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
            assert_eq!(
                capture_weights(&[(va, &bytes)], descriptor, taps, 3).unwrap(),
                &bytes[..len]
            );
            assert!(capture_weights(&[(va, &bytes[..len - 1])], descriptor, taps, 3).is_err());
            assert!(capture_weights(&[(va, &bytes)], descriptor, taps - 1, 3).is_err());
            let mut other = descriptor;
            other[3] = 0x3000_5004;
            assert!(capture_weights(&[(va, &bytes)], other, taps, 3).is_err());
            bytes[len - 4..len].copy_from_slice(&f32::NAN.to_le_bytes());
            assert!(capture_weights(&[(va, &bytes)], descriptor, taps, 3).is_err());
        }
    }

    #[test]
    fn blur_mip_zero_keeps_the_one_record_extent_for_three_taps() {
        let va = 0x10_0000_1000;
        let descriptor = [va as u32, 8 << 16 | (va >> 32) as u32, 1, 0x5204];
        let mut bytes = [0; 16];
        bytes[4..8].copy_from_slice(&0.5f32.to_le_bytes());
        bytes[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(
            capture_weights(&[(va, &bytes)], descriptor, 3, 0).unwrap(),
            &bytes[..8],
        );
        assert!(capture_weights(&[(va, &bytes)], descriptor, 3, 3).is_err());
        assert!(capture_weights(&[(va, &bytes)], descriptor, 4, 0).is_err());
        assert!(capture_weights(&[(va, &bytes[..7])], descriptor, 3, 0).is_err());
    }

    #[test]
    fn blur_mips_zero_and_one_keep_the_two_record_extent_for_five_taps() {
        let va = 0x10_0000_1000;
        let descriptor = [va as u32, 8 << 16 | (va >> 32) as u32, 2, 0x5204];
        let mut bytes = [0; 24];
        bytes[16..20].copy_from_slice(&f32::NAN.to_le_bytes());
        for level in [0, 1] {
            assert_eq!(
                capture_weights(&[(va, &bytes)], descriptor, 5, level).unwrap(),
                &bytes[..16],
            );
            assert!(capture_weights(&[(va, &bytes)], descriptor, 6, level).is_err());
            assert!(capture_weights(&[(va, &bytes[..15])], descriptor, 5, level).is_err());
        }
        assert!(capture_weights(&[(va, &bytes)], descriptor, 5, 3).is_err());
    }

    fn with_captured_blur(dir: &std::path::Path, pixel: &str, check: impl FnOnce(Draw<'_>, &[u8])) {
        let manifest = std::fs::read_to_string(dir.join("manifest.txt")).unwrap();
        let read = |name| std::fs::read(dir.join(name)).unwrap();
        let read_words = |name| {
            read(name)
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let names = [
            "blur-ps-root.bin",
            "blur-frame-before.prefix.bin",
            "blur-weights-before.storage.bin",
        ];
        let addresses = names.map(|name| {
            let prefix = format!("{name} VA 0x");
            let line = manifest
                .lines()
                .find_map(|line| line.strip_prefix(&prefix))
                .unwrap();
            u64::from_str_radix(line.split_ascii_whitespace().next().unwrap(), 16).unwrap()
        });
        let captures = names.map(read);
        let snapshots = std::array::from_fn::<_, 3, _>(|i| (addresses[i], captures[i].as_slice()));
        let request = NeoGuestBlurRequest {
            struct_size: size_of::<NeoGuestBlurRequest>() as u32,
            reserved: 0,
            ps_srt: addresses[0],
        };
        let gs = read_words("GS_7a7b928520de2dc0.bin");
        let ps = read_words(pixel);
        let draw = validate(&request, &gs, &ps, &snapshots).unwrap();
        let ranges = snapshots.map(|(address, bytes)| crate::NeoGuestReadRange {
            address,
            bytes: bytes.as_ptr(),
            size: bytes.len(),
        });
        let mut input = std::mem::MaybeUninit::uninit();
        let status = unsafe {
            crate::guest_blur_abi::neo_renderer_validate_guest_blur(
                &request,
                gs.as_ptr(),
                gs.len(),
                ps.as_ptr(),
                ps.len(),
                ranges.as_ptr(),
                ranges.len(),
                input.as_mut_ptr(),
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(status, crate::OK);
        assert_eq!(unsafe { input.assume_init() }, draw.input);
        check(draw, &captures[2]);
    }

    #[test]
    #[ignore = "requires the captured live 17-tap blur pair and weight spans"]
    fn captured_blur_roots_preserve_the_five_record_descriptor() {
        let root = std::path::PathBuf::from(std::env::var_os("NEO_BLUR_WEIGHT_CAPTURE").unwrap());
        for (draw, pixel, color, metadata) in [
            (
                "draw-10-00104c240080-10b7",
                "PS_cb4a3c58961dc865.bin",
                0xfbd0360000,
                0xfbd18c0000,
            ),
            (
                "draw-11-00104c240080-10ed",
                "PS_a026d077a0bd29ab.bin",
                0xfbc97e0000,
                0xfbcad40000,
            ),
        ] {
            with_captured_blur(&root.join(draw), pixel, |validated, weights| {
                assert_eq!(validated.weights, weights);
                assert_eq!(validated.weights.len(), 40);
                assert_eq!(word(validated.frame, 8), 17);
                assert_eq!(validated.vsharp[1] >> 16, 8);
                assert_eq!(&validated.vsharp[2..4], &[5, 0x5204]);
                assert_eq!(validated.input.color_allocation, color);
                assert_eq!(validated.input.metadata_allocation, metadata);
            });
        }
    }

    #[test]
    #[ignore = "requires the captured live full-resolution horizontal and vertical blur pair"]
    fn captured_full_resolution_blurs_resolve_the_two_ping_pong_inputs() {
        let root = std::path::PathBuf::from(std::env::var_os("NEO_BLUR_MIP_ZERO_CAPTURE").unwrap());
        for (draw, pixel, color, metadata) in [
            (
                "draw-11-00104b1800d0-0dce",
                "PS_cb4a3c58961dc865.bin",
                0xfbd6b70000,
                0xfbd80d0000,
            ),
            (
                "draw-12-00104b1800d0-0e04",
                "PS_a026d077a0bd29ab.bin",
                0xfbcfff0000,
                0xfbd1550000,
            ),
        ] {
            with_captured_blur(&root.join(draw), pixel, |validated, weights| {
                assert_eq!(validated.weights, weights);
                assert_eq!(validated.weights.len(), 8);
                assert_eq!(
                    [word(weights, 0), word(weights, 4)],
                    [0x3ea1_8448, 0x3f00_0000]
                );
                assert_eq!(word(validated.frame, 8), 3);
                assert_eq!(validated.vsharp[1] >> 16, 8);
                assert_eq!(&validated.vsharp[2..4], &[1, 0x5204]);
                assert_eq!(validated.input.color_allocation, color);
                assert_eq!(validated.input.metadata_allocation, metadata);
                assert_eq!(validated.input.mip.level, 0);
                assert_eq!(validated.input.mip.side, 2048);
                assert_eq!(validated.input.mip.data.address, color + 0x56_0000);
                assert_eq!(validated.input.mip.metadata.address, metadata + 0x8000);
                assert_eq!(validated.rgba_bytes(), 0x100_0000);
                assert!(validated.pixel.len() > PS_DWORDS);
            });
        }
    }

    #[test]
    #[ignore = "requires the captured five-tap mip-zero blur pair"]
    fn captured_five_tap_mip_zero_blurs_keep_two_weight_records() {
        let root =
            std::path::PathBuf::from(std::env::var_os("NEO_BLUR_MIP_ZERO_FIVE_CAPTURE").unwrap());
        for (draw, pixel, color, metadata) in [
            (
                "draw-02-00104b5e0080-0267",
                "PS_cb4a3c58961dc865.bin",
                0xfbd0360000,
                0xfbd18c0000,
            ),
            (
                "draw-03-00104b5e0080-029d",
                "PS_a026d077a0bd29ab.bin",
                0xfbc97e0000,
                0xfbcad40000,
            ),
        ] {
            with_captured_blur(&root.join(draw), pixel, |validated, weights| {
                assert_eq!(validated.weights, weights);
                assert_eq!(validated.weights.len(), 16);
                assert_eq!(word(validated.frame, 8), 5);
                assert_eq!(validated.vsharp[1] >> 16, 8);
                assert_eq!(&validated.vsharp[2..4], &[2, 0x5204]);
                assert_eq!(validated.input.mip.level, 0);
                assert_eq!(validated.input.mip.side, 2048);
                assert_eq!(validated.input.mip.data.address, color + 0x56_0000);
                assert_eq!(validated.input.mip.metadata.address, metadata + 0x8000);
                assert_eq!(validated.input.mip.metadata.bytes, 0x1_0000);
                assert_eq!(validated.rgba_bytes(), 0x100_0000);
            });
        }
    }

    #[test]
    #[ignore = "requires the captured live mip-one blur pair and weight spans"]
    fn captured_mip_one_blurs_preserve_the_two_record_descriptor() {
        let root = std::path::PathBuf::from(std::env::var_os("NEO_BLUR_MIP_ONE_CAPTURE").unwrap());
        for (draw, pixel, color, metadata) in [
            (
                "draw-23-00104b260080-29d1",
                "PS_cb4a3c58961dc865.bin",
                0xfbd0360000,
                0xfbd18c0000,
            ),
            (
                "draw-24-00104b260080-2a07",
                "PS_a026d077a0bd29ab.bin",
                0xfbc97e0000,
                0xfbcad40000,
            ),
        ] {
            with_captured_blur(&root.join(draw), pixel, |validated, weights| {
                assert_eq!(validated.weights, weights);
                assert_eq!(validated.weights.len(), 16);
                assert_eq!(
                    [
                        word(weights, 0),
                        word(weights, 4),
                        word(weights, 8),
                        word(weights, 12)
                    ],
                    [0x3f03_77fc, 0x3eee_3f34, 0x4000_0000, 0x3d0e_0658]
                );
                assert_eq!(word(validated.frame, 8), 5);
                assert_eq!(validated.vsharp[1] >> 16, 8);
                assert_eq!(&validated.vsharp[2..4], &[2, 0x5204]);
                assert_eq!(validated.input.color_allocation, color);
                assert_eq!(validated.input.metadata_allocation, metadata);
                assert_eq!(validated.input.mip.level, 1);
                assert_eq!(validated.input.mip.side, 1024);
                assert_eq!(validated.input.mip.data.address, color + 0x16_0000);
                assert_eq!(validated.input.mip.metadata.address, metadata + 0x4000);
                assert_eq!(validated.input.mip.metadata.bytes, 0x4000);
                assert_eq!(validated.rgba_bytes(), 0x40_0000);
                assert!(validated.pixel.len() > PS_DWORDS);
            });
        }
    }

    #[test]
    #[ignore = "requires the captured live horizontal and vertical blur shader pair"]
    fn captured_blur_shaders_validate_with_checked_srt_geometry() {
        let root = std::path::PathBuf::from(std::env::var_os("NEO_BLUR_CAPTURE").unwrap());
        let read_words = |path| {
            std::fs::read(path)
                .unwrap()
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let h = root.join("draw-03-00104c2600d0-07e6");
        let v = root.join("draw-04-00104c2600d0-081c");
        let gs = read_words(h.join("GS_7a7b928520de2dc0.bin"));
        let pixels = [
            read_words(h.join("PS_cb4a3c58961dc865.bin")),
            read_words(v.join("PS_a026d077a0bd29ab.bin")),
        ];
        let request = NeoGuestBlurRequest {
            struct_size: size_of::<NeoGuestBlurRequest>() as u32,
            reserved: 0,
            ps_srt: 0x1000,
        };
        let mut srt = [0; BLUR_SRT_BYTES];
        let mut frame = [0; FRAME_BYTES];
        let mut weights = [0; 16];
        weights[4..8].copy_from_slice(&0.25f32.to_le_bytes());
        weights[12..16].copy_from_slice(&0.25f32.to_le_bytes());
        for (out, value) in srt.chunks_exact_mut(4).zip(
            [0x3000, 8 << 16, 2, 0x5204]
                .into_iter()
                .chain(tsharp(3, 3).0)
                .chain([0x2000, 0]),
        ) {
            out.copy_from_slice(&value.to_le_bytes());
        }
        frame[..4].copy_from_slice(&(1.0f32 / 256.0).to_le_bytes());
        frame[4..8].copy_from_slice(&(1.0f32 / 256.0).to_le_bytes());
        frame[8..12].copy_from_slice(&2u32.to_le_bytes());
        let snapshots = [
            (0x1000, srt.as_slice()),
            (0x2000, frame.as_slice()),
            (0x3000, weights.as_slice()),
        ];
        for ps in &pixels {
            let draw = validate(&request, &gs, ps, &snapshots).unwrap();
            assert_eq!(draw.input.color_allocation, COLOR);
            assert_eq!(draw.weights, weights);
            assert!(draw.pixel.len() > PS_DWORDS);
            assert!(validate(&request, &gs, ps, &snapshots[..2]).is_err());
        }
    }
}
