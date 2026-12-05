//! Native selection of the texture slots sampled by the fullscreen material shaders.

use crate::hw::guest_material_shader::FRAME_BYTES;
use crate::image_run::pack_named;
use crate::kernel::{Gpu, Kernel};
use std::sync::OnceLock;

const SOURCE: &str = include_str!("material_slots.neo");
const MRT_SOURCE: &str = include_str!("mrt_material_slots.neo");
const ROW_BYTES: usize = 0x130;
const MAX_ROWS: usize = 19;
const SAMPLER_BYTES: usize = 128 * 16;
const MAX_SLOTS: usize = 2 * (MAX_ROWS + 1);
const AD33_RAW_SLOTS: usize = 3 + 3 * MAX_ROWS;
const F2F1_MAX_ROWS: usize = 3;
const F2F1_RAW_SLOTS: usize = 3 + 3 * F2F1_MAX_ROWS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum MaterialSlotProfile {
    Single = 0,
    Rgba = 1,
    Normal = 2,
    Ad33 = 3,
    F2f1 = 4,
}

fn compile(source: &str) -> Result<Kernel, String> {
    let program = neo_lang::parse(source).map_err(|error| error.to_string())?;
    let entry = program
        .kernels
        .first()
        .ok_or("missing material slot kernel")?;
    let ir = neo_lang::ir::lower_kernel(source, entry).map_err(|error| error.to_string())?;
    crate::isel::compile(&ir)
}

/// Validates the PS986a active material interval and returns its sorted texture slots.
pub fn active_material_slots(
    gpu: &Gpu,
    frame: &[u8],
    materials: &[u8],
    samplers: &[u8],
) -> Result<Vec<u32>, String> {
    material_slots(gpu, MaterialSlotProfile::Single, frame, materials, samplers)
}

/// Validates an active material interval and returns sorted, deduplicated texture slots.
/// The caller validates the shader identity, root descriptors and exact target extent.
/// The draw must consume the same frame, material and sampler snapshots.
pub fn material_slots(
    gpu: &Gpu,
    profile: MaterialSlotProfile,
    frame: &[u8],
    materials: &[u8],
    samplers: &[u8],
) -> Result<Vec<u32>, String> {
    let max_rows = if profile == MaterialSlotProfile::F2f1 {
        F2F1_MAX_ROWS
    } else {
        MAX_ROWS
    };
    if frame.len() != FRAME_BYTES
        || materials.is_empty()
        || !materials.len().is_multiple_of(ROW_BYTES)
        || materials.len() > max_rows * ROW_BYTES
        || samplers.len() != SAMPLER_BYTES
    {
        return Err("fullscreen material interval or table extent was not captured".into());
    }
    let material_count = (materials.len() / ROW_BYTES) as u32;
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    static MRT_KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let (kernel, raw_slots, inline_slots) = match profile {
        MaterialSlotProfile::Single => (KERNEL.get_or_init(|| compile(SOURCE)), MAX_SLOTS, 1),
        MaterialSlotProfile::Rgba | MaterialSlotProfile::Normal => {
            (KERNEL.get_or_init(|| compile(SOURCE)), MAX_SLOTS, 2)
        }
        MaterialSlotProfile::Ad33 => (
            MRT_KERNEL.get_or_init(|| compile(MRT_SOURCE)),
            AD33_RAW_SLOTS,
            3,
        ),
        MaterialSlotProfile::F2f1 => (
            MRT_KERNEL.get_or_init(|| compile(MRT_SOURCE)),
            F2F1_RAW_SLOTS,
            3,
        ),
    };
    let kernel = kernel.as_ref().map_err(Clone::clone)?;
    let mut frame_buffer = gpu.alloc(frame.len() as u64)?;
    let mut material_buffer = gpu.alloc(materials.len() as u64)?;
    let mut sampler_buffer = gpu.alloc(samplers.len() as u64)?;
    let mut results = gpu.alloc(((raw_slots + 2) * 4) as u64)?;
    frame_buffer.write(0, frame);
    material_buffer.write(0, materials);
    sampler_buffer.write(0, samplers);
    results.dwords()[..raw_slots + 2].fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[
            ("frame", frame_buffer.va),
            ("materials", material_buffer.va),
            ("samplers", sampler_buffer.va),
            ("results", results.va),
        ],
        &[
            ("material_count", material_count),
            ("profile", profile as u32),
        ],
    )?;
    gpu.launch(
        kernel,
        &args,
        [1, 1, 1],
        [1, 1, 1],
        &[&frame_buffer, &material_buffer, &sampler_buffer, &results],
    )?;
    let output = results.dwords();
    let status = match output[0] {
        0 => None,
        1 => Some("fullscreen material interval or table extent was not captured"),
        2 => Some("fullscreen material frame extent differs from the supported sizes"),
        3 => Some("fullscreen material texture index is outside the verified table"),
        4 => Some("fullscreen material sampler index is outside the verified table"),
        5 => Some("fullscreen material selected sampler differs from the captured control"),
        7 => Some("fullscreen MRT material flags differ from the verified profile"),
        8 => Some("AD33 alpha-only material must follow a color row"),
        9 => Some("fullscreen MRT material lookahead weight must be finite"),
        _ => Some("native material slot kernel did not produce a valid result"),
    };
    if let Some(message) = status {
        return Err(message.into());
    }
    let count = output[1] as usize;
    if !(inline_slots..=inline_slots * (material_count as usize + 1)).contains(&count)
        || count > raw_slots
    {
        return Err("native material slot count exceeds the captured table".into());
    }
    let mut slots = output[2..2 + count].to_vec();
    slots.sort_unstable();
    slots.dedup();
    if inline_slots == 3 && slots.len() > crate::hw::guest_mrt_shader::MAX_MRT_TEXTURE_SLOTS {
        return Err(
            "fullscreen MRT native material slot count exceeds the verified draw budget".into(),
        );
    }
    Ok(slots)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_the_material_slot_kernel() {
        assert!(!compile(SOURCE).unwrap().code.is_empty());
        assert!(!compile(MRT_SOURCE).unwrap().code.is_empty());
    }

    fn put_word(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    #[test]
    #[ignore = "requires the gfx1036 render node"]
    fn selects_and_checks_material_slots_on_radeon() {
        let gpu = Gpu::open_igpu().unwrap();
        let mut frame = [0; FRAME_BYTES];
        for (offset, value) in [(0, 6), (0x10, 256), (0x20, 11), (0x7c, 5)] {
            put_word(&mut frame, offset, value);
        }
        let mut materials = [0; 6 * ROW_BYTES];
        // A wrapped sample, a consumed zero-alpha lookahead, a baked row, an
        // alpha-only row without a texture, a duplicate, and a live lookahead past end.
        for (row, (texture, flags, sampler, alpha)) in [
            (7, 0, 0, 0),
            (u32::MAX, 4, 128, 0x8000_0000),
            (u32::MAX, 1 << 20, 128, 0),
            (0, 1 << 25, 128, 0),
            (7, 0, 127, 0),
            (3, 4, 127, 0x3f80_0000),
        ]
        .into_iter()
        .enumerate()
        {
            for (offset, value) in [(0, texture), (0x50, flags), (0x58, sampler), (0xac, alpha)] {
                put_word(&mut materials, row * ROW_BYTES + offset, value);
            }
        }
        let mut samplers = [0; SAMPLER_BYTES];
        for (slot, mode) in [(0, 0), (127, 0x36)] {
            for (offset, value) in [(0, mode), (4, 0x00ff_f000), (8, 0x0a50_0000)] {
                put_word(&mut samplers, slot * 16 + offset, value);
            }
        }
        assert_eq!(
            active_material_slots(&gpu, &frame, &materials, &samplers).unwrap(),
            [3, 7, 11],
        );
        for (offset, value, expected) in
            [(0, 131072, "texture index"), (0x58, 128, "sampler index")]
        {
            let mut invalid = materials;
            put_word(&mut invalid, 5 * ROW_BYTES + offset, value);
            assert!(
                active_material_slots(&gpu, &frame, &invalid, &samplers)
                    .unwrap_err()
                    .contains(expected)
            );
        }
        put_word(&mut samplers, 127 * 16, 0);
        assert!(
            active_material_slots(&gpu, &frame, &materials, &samplers)
                .unwrap_err()
                .contains("sampler differs")
        );
        put_word(&mut frame, 0, 7);
        assert!(
            active_material_slots(&gpu, &frame, &materials, &samplers)
                .unwrap_err()
                .contains("interval or table extent")
        );
    }

    #[test]
    #[ignore = "requires the PS986a material capture and the gfx1036 render node"]
    fn selects_captured_material_slots_on_radeon() {
        let gpu = Gpu::open_igpu().unwrap();
        let path = std::path::PathBuf::from(std::env::var_os("NEO_MATERIAL_SLOT_CAPTURE").unwrap());
        let read = |name| std::fs::read(path.join(name)).unwrap();
        let frame = read("mrt-frame.bin");
        let materials = read("mrt-material-before.storage.bin");
        let samplers = read("mrt-global-samplers-before.storage.bin");
        assert_eq!(
            active_material_slots(&gpu, &frame[..FRAME_BYTES], &materials, &samplers).unwrap(),
            [11, 24163],
        );
    }

    #[test]
    #[ignore = "requires the gfx1036 render node"]
    fn selects_both_mrt2_profiles_on_radeon() {
        let gpu = Gpu::open_igpu().unwrap();
        let mut frame = [0; FRAME_BYTES];
        for (offset, value) in [
            (0, 3),
            (0x10, 256),
            (0x20, 11),
            (0x30, 18),
            (0x40, 9),
            (0x7c, 2),
        ] {
            put_word(&mut frame, offset, value);
        }
        let mut rows = [0; ROW_BYTES * 3];
        for (index, row) in rows.chunks_exact_mut(ROW_BYTES).enumerate() {
            for (offset, value) in [
                (0, 20 + index as u32),
                (0x10, 40 + index as u32),
                (0x20, 30 + index as u32),
                (0x5c, 14),
            ] {
                put_word(row, offset, value);
            }
        }
        put_word(&mut rows, ROW_BYTES + 0x50, (1 << 20) | (1 << 21));
        put_word(&mut rows, 2 * ROW_BYTES + 0x50, 4);
        put_word(&mut rows, 2 * ROW_BYTES + 0xac, 0.25f32.to_bits());
        let mut samplers = [0; SAMPLER_BYTES];
        for (slot, mode) in [(0, 0), (14, 0x12)] {
            for (offset, value) in [(0, mode), (4, 0x00ff_f000), (8, 0x0a50_0000)] {
                put_word(&mut samplers, slot * 16 + offset, value);
            }
        }
        let slots = |profile, rows: &[u8]| material_slots(&gpu, profile, &frame, rows, &samplers);
        assert_eq!(
            slots(MaterialSlotProfile::Rgba, &rows).unwrap(),
            [9, 11, 20, 22, 30, 31]
        );
        assert_eq!(
            slots(MaterialSlotProfile::Normal, &rows).unwrap(),
            [11, 18, 20, 22, 40]
        );
        put_word(
            &mut rows,
            ROW_BYTES + 0x50,
            (1 << 20) | (1 << 21) | (1 << 22),
        );
        assert_eq!(
            slots(MaterialSlotProfile::Rgba, &rows).unwrap(),
            [9, 11, 20, 22, 30]
        );
        put_word(&mut rows, 0x5c, 0);
        assert!(
            slots(MaterialSlotProfile::Normal, &rows)
                .unwrap_err()
                .contains("sampler differs")
        );

        put_word(&mut frame, 0, MAX_ROWS as u32);
        put_word(&mut frame, 0x7c, MAX_ROWS as u32);
        put_word(&mut frame, 0x20, 1);
        put_word(&mut frame, 0x40, 2);
        let mut full_rows = [0; ROW_BYTES * MAX_ROWS];
        for (index, row) in full_rows.chunks_exact_mut(ROW_BYTES).enumerate() {
            put_word(row, 0, 3 + index as u32 * 2);
            put_word(row, 0x20, 4 + index as u32 * 2);
        }
        assert_eq!(
            material_slots(
                &gpu,
                MaterialSlotProfile::Rgba,
                &frame,
                &full_rows,
                &samplers
            )
            .unwrap(),
            (1..=MAX_SLOTS as u32).collect::<Vec<_>>(),
        );
    }

    #[test]
    #[ignore = "requires an active RGBA MRT2 capture and the gfx1036 render node"]
    fn selects_captured_mrt2_slots_on_radeon() {
        use crate::hw::guest_material_shader::{ActiveInputs, lower_mrt2};
        let gpu = Gpu::open_igpu().unwrap();
        let path = std::path::PathBuf::from(std::env::var_os("NEO_MRT2_SLOT_CAPTURE").unwrap());
        let read = |name| std::fs::read(path.join(name)).unwrap();
        let code = |name| {
            read(name)
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect::<Vec<_>>()
        };
        let gs = code("GS_12a47bd513e9932f.bin");
        let ps = code("PS_e9eca31c7d4b0b86.bin");
        let frame = read("mrt-frame.bin");
        let frame = &frame[..FRAME_BYTES];
        let materials = read("mrt-material-before.storage.bin");
        let samplers = read("mrt-global-samplers-before.storage.bin");
        let reference = lower_mrt2(
            &gs,
            &ps,
            ActiveInputs {
                side: 256,
                frame,
                global: &read("mrt-global-vsharp.bin"),
                srt: &read("mrt-ps-srt.bin"),
                materials: &materials,
                samplers: &samplers,
            },
        )
        .unwrap();
        assert_eq!(
            material_slots(
                &gpu,
                MaterialSlotProfile::Rgba,
                frame,
                &materials,
                &samplers
            )
            .unwrap(),
            reference.texture_slots,
        );
    }
}
