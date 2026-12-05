//! Radeon proof of the packed positions, instance remap and sampled table keys.

use crate::hw::gfx::IndexedWorldProfile;
use crate::image_run::pack_named;
use crate::kernel::{Gpu, Kernel};
use std::sync::OnceLock;

const SOURCE: &str = include_str!("world_indexed.neo");
const WIND_BYTES: usize = 0x550;
const LAYER_BYTES: usize = 0x90;
const DRAW_CONSTANT_BYTES: usize = 0x44;
const MAX_MODELS: u32 = 7;
const MAX_LAYER_ROWS: usize = 4;
const RESULT_DWORDS: usize = 7 + MAX_LAYER_ROWS;
const TEXTURE_RECORDS: u32 = 0x20000;

pub struct Inputs<'a> {
    pub indices: &'a [u8],
    pub packed: &'a [u8],
    pub remap: &'a [u8],
    pub instances: u32,
    pub model_records: u32,
    pub wind: &'a [u8],
    pub particle_records: u32,
    pub layer_prefix: &'a [u8],
    pub layer_records: u32,
    pub draw_constants: &'a [u8],
    pub texture_records: u32,
}

#[derive(Debug, Eq, PartialEq)]
pub struct Selection {
    pub model_mask: u32,
    pub particle_count: u32,
    pub pixel_slots: [u32; 3],
    pub layer_slots: Vec<u32>,
}

#[derive(Debug)]
struct Layout {
    index_count: u32,
    vertex_limit: u32,
    byte_offsets: [usize; 6],
    bytes: usize,
    staged_layers: u32,
}

impl Layout {
    fn new(profile: IndexedWorldProfile, input: &Inputs<'_>) -> Result<Self, String> {
        let (index_count, vertex_limit, packed_bytes, max_instances) = match profile {
            IndexedWorldProfile::Gs2897PsB591 => (48u32, 32, 0x1e0, 3),
            IndexedWorldProfile::Gs7756Ps390e => (6u32, 4, 0x90, 7),
        };
        if input.indices.len() != index_count as usize * 2
            || input.packed.len() != packed_bytes
            || !(1..=max_instances).contains(&input.instances)
            || input.remap.len() != input.instances as usize * 4
            || !(1..=MAX_MODELS).contains(&input.model_records)
        {
            return Err(
                "indexed world proof needs its original index, packed and instance windows".into(),
            );
        }
        if input.wind.len() != WIND_BYTES
            || input.particle_records > 2
            || input.layer_records > MAX_LAYER_ROWS as u32
            || !input.layer_prefix.len().is_multiple_of(LAYER_BYTES)
            || input.layer_prefix.len() / LAYER_BYTES > input.layer_records as usize
            || input.draw_constants.len() != DRAW_CONSTANT_BYTES
            || input.texture_records != TEXTURE_RECORDS
        {
            return Err(
                "indexed world proof needs its bounded original scene and texture views".into(),
            );
        }
        let mut bytes = 0;
        let mut byte_offsets = [0; 6];
        for (offset, source) in byte_offsets.iter_mut().zip(windows(input)) {
            *offset = bytes;
            bytes += source.len();
        }
        Ok(Self {
            index_count,
            vertex_limit,
            byte_offsets,
            bytes,
            staged_layers: (input.layer_prefix.len() / LAYER_BYTES) as u32,
        })
    }
}

fn windows<'a>(input: &Inputs<'a>) -> [&'a [u8]; 6] {
    [
        input.indices,
        input.packed,
        input.remap,
        input.wind,
        input.layer_prefix,
        input.draw_constants,
    ]
}

fn compile() -> Result<Kernel, String> {
    let program = neo_lang::parse(SOURCE).map_err(|error| error.to_string())?;
    let ir = neo_lang::ir::lower_kernel(SOURCE, &program.kernels[0])
        .map_err(|error| error.to_string())?;
    crate::isel::compile(&ir)
}

/// Selects actual used row/texture IDs from immutable original snapshots.
/// The graphics caller must still authenticate the programs, validate the
/// original V# structures, and bind complete sampled images and planes.
pub fn check(
    gpu: &Gpu,
    profile: IndexedWorldProfile,
    input: Inputs<'_>,
) -> Result<Selection, String> {
    let layout = Layout::new(profile, &input)?;
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL.get_or_init(compile).as_ref().map_err(Clone::clone)?;
    let mut raw = gpu.alloc(layout.bytes as u64)?;
    for (offset, source) in layout.byte_offsets.into_iter().zip(windows(&input)) {
        if !source.is_empty() {
            raw.write(offset, source);
        }
    }
    let [index, packed, remap, wind, layers, constants] =
        layout.byte_offsets.map(|offset| raw.va + offset as u64);
    let mut state = gpu.alloc((RESULT_DWORDS * 4) as u64)?;
    state.dwords()[..RESULT_DWORDS].fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[
            ("indices", index),
            ("packed", packed),
            ("remap", remap),
            ("wind", wind),
            ("layers", layers),
            ("draw_constants", constants),
            ("result", state.va),
        ],
        &[
            ("index_count", layout.index_count),
            ("vertex_limit", layout.vertex_limit),
            ("packed_bytes", input.packed.len() as u32),
            ("instance_count", input.instances),
            ("model_count", input.model_records),
            ("particle_rows", input.particle_records),
            ("layer_rows", input.layer_records),
            ("staged_layer_rows", layout.staged_layers),
            ("texture_records", input.texture_records),
        ],
    )?;
    gpu.launch(kernel, &args, [1, 1, 1], [1, 1, 1], &[&raw, &state])?;
    let state = state.dwords();
    match state[0] {
        0 => {}
        2 => {
            return Err(format!(
                "indexed world packed position {} exceeds its checked view",
                state[1]
            ));
        }
        3 => {
            return Err(format!(
                "indexed world instance {} selects an unchecked model",
                state[1]
            ));
        }
        4 => return Err("indexed world wind traverses an unchecked scene row".into()),
        5 => {
            return Err(format!(
                "indexed world pixel texture field {} is outside the table",
                state[1]
            ));
        }
        6 => {
            return Err(format!(
                "indexed world layer texture row {} is outside the table",
                state[1]
            ));
        }
        _ => return Err("indexed world proof did not produce a native result".into()),
    }
    let model_mask = state[1];
    let particle_count = state[2];
    let layer_count = state[3] as usize;
    if model_mask == 0
        || model_mask >= 1 << input.model_records
        || particle_count > input.particle_records
        || layer_count > layout.staged_layers as usize
        || state[4..7 + layer_count]
            .iter()
            .any(|&slot| slot >= input.texture_records)
    {
        return Err("indexed world proof returned inconsistent checked rows".into());
    }
    Ok(Selection {
        model_mask,
        particle_count,
        pixel_slots: state[4..7].try_into().unwrap(),
        layer_slots: state[7..7 + layer_count].to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture {
        indices: Vec<u8>,
        packed: Vec<u8>,
        remap: Vec<u8>,
        wind: Vec<u8>,
        layers: Vec<u8>,
        constants: Vec<u8>,
        profile: IndexedWorldProfile,
    }

    fn set(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    impl Fixture {
        fn new() -> Self {
            // Controlled positions and scene choices. The three instance remap
            // words are the observed 2ELvNR published low16 model IDs.
            let mut packed = vec![0; 0x1e0];
            set(&mut packed, 0, (16 << 7) | (12 << 3));
            let mut wind = vec![0; WIND_BYTES];
            set(&mut wind, 0, 1);
            set(&mut wind, 0x11c, 2);
            let mut layers = vec![0; LAYER_BYTES];
            set(&mut layers, 0x8c, 23);
            let mut constants = vec![0; DRAW_CONSTANT_BYTES];
            for (i, id) in [46, 9, 7].into_iter().enumerate() {
                set(&mut constants, 0x38 + i * 4, id);
            }
            Self {
                indices: (0..32u16)
                    .cycle()
                    .take(48)
                    .flat_map(u16::to_le_bytes)
                    .collect(),
                packed,
                remap: [0xffff_0000u32, 0xffff_0004, 0xffff_0006]
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect(),
                wind,
                layers,
                constants,
                profile: IndexedWorldProfile::Gs2897PsB591,
            }
        }

        fn short() -> Self {
            let mut fixture = Self::new();
            fixture.indices = [0u16, 1, 2, 2, 1, 3]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect();
            fixture.packed.truncate(0x90);
            fixture.remap = (0..7u32)
                .map(|i| 0xffff_0000 | i)
                .flat_map(u32::to_le_bytes)
                .collect();
            fixture.profile = IndexedWorldProfile::Gs7756Ps390e;
            fixture
        }

        fn input(&self) -> Inputs<'_> {
            Inputs {
                indices: &self.indices,
                packed: &self.packed,
                remap: &self.remap,
                instances: (self.remap.len() / 4) as u32,
                model_records: 7,
                wind: &self.wind,
                particle_records: 2,
                layer_prefix: &self.layers,
                layer_records: 4,
                draw_constants: &self.constants,
                texture_records: TEXTURE_RECORDS,
            }
        }
    }

    #[test]
    fn indexed_world_compiles_and_bounds_all_raw_inputs() {
        assert!(!compile().unwrap().code.is_empty());
        let fixture = Fixture::new();
        let valid = Layout::new(fixture.profile, &fixture.input()).unwrap();
        assert_eq!(
            (valid.index_count, valid.vertex_limit, valid.staged_layers),
            (48, 32, 1)
        );
        let short = Fixture::short();
        let valid = Layout::new(short.profile, &short.input()).unwrap();
        assert_eq!((valid.index_count, valid.vertex_limit), (6, 4));
        let mut input = fixture.input();
        input.remap = &input.remap[..8];
        assert!(Layout::new(fixture.profile, &input).is_err());
        let mut input = fixture.input();
        input.layer_prefix = &input.layer_prefix[..LAYER_BYTES - 4];
        assert!(Layout::new(fixture.profile, &input).is_err());
        let mut input = fixture.input();
        input.packed = &input.packed[..0x1d0];
        assert!(Layout::new(fixture.profile, &input).is_err());
    }

    #[test]
    #[ignore = "controlled fixture needs exclusive Raphael device access"]
    fn indexed_world_controlled_radeon_checks_reached_data() -> Result<(), String> {
        let path = std::env::var("NEO_INDEXED_PROBE_RENDER_NODE")
            .map_err(|_| "set NEO_INDEXED_PROBE_RENDER_NODE after confirming exclusivity")?;
        let gpu = Gpu {
            dev: crate::hw::amdgpu::Device::open(&path)?,
        };
        assert_eq!(gpu.dev.info()?.device_id, 0x164e);
        let short = Fixture::short();
        assert_eq!(check(&gpu, short.profile, short.input())?.model_mask, 0x7f);
        let mut fixture = Fixture::new();
        assert_eq!(
            check(&gpu, fixture.profile, fixture.input())?,
            Selection {
                model_mask: 0x51,
                particle_count: 2,
                pixel_slots: [46, 9, 7],
                layer_slots: vec![23]
            }
        );
        set(&mut fixture.remap, 8, 0xffff_0007);
        assert!(
            check(&gpu, fixture.profile, fixture.input())
                .unwrap_err()
                .contains("unchecked model")
        );
        set(&mut fixture.remap, 8, 0xffff_0006);
        set(&mut fixture.packed, 0, (512 << 7) | (12 << 3));
        assert!(
            check(&gpu, fixture.profile, fixture.input())
                .unwrap_err()
                .contains("packed position")
        );
        set(&mut fixture.packed, 0, (16 << 7) | (12 << 3));
        set(&mut fixture.wind, 0x11c, 3);
        assert!(
            check(&gpu, fixture.profile, fixture.input())
                .unwrap_err()
                .contains("unchecked scene row")
        );
        set(&mut fixture.wind, 0x11c, 2);
        set(&mut fixture.layers, 0x8c, TEXTURE_RECORDS);
        assert!(
            check(&gpu, fixture.profile, fixture.input())
                .unwrap_err()
                .contains("layer texture row")
        );
        Ok(())
    }
}
