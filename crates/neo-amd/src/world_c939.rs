//! Radeon selection of C939's original remap, entity, light, and image table rows.

use crate::{
    image_run::pack_named,
    isel,
    kernel::{Gpu, Kernel},
};
use amd_direct::{
    amdgpu::Buffer,
    guest_world_mrt::{C939Controls, C939GpuSelection},
};
use std::sync::OnceLock;

const SOURCE: &str = include_str!("world_c939.neo");
const DISABLED: u32 = u32::MAX;
const INPUT_WORDS: usize = 18;
const OUTPUT_WORDS: usize = 8;

static CONTROLS: OnceLock<Result<Kernel, String>> = OnceLock::new();
static ROW: OnceLock<Result<Kernel, String>> = OnceLock::new();
static MATERIALS: OnceLock<Result<Kernel, String>> = OnceLock::new();
static LAYER_IMAGES: OnceLock<Result<Kernel, String>> = OnceLock::new();

fn compile(name: &str) -> Result<Kernel, String> {
    let program = neo_lang::parse(SOURCE).map_err(|error| error.to_string())?;
    let entry = program
        .kernels
        .iter()
        .find(|kernel| kernel.name == name)
        .ok_or_else(|| format!("missing C939 Radeon proof {name}"))?;
    let ir = neo_lang::ir::lower_kernel(SOURCE, entry).map_err(|error| error.to_string())?;
    isel::compile(&ir)
}

/// Sealed, synchronous table proof for one C939 draw. Scratch BOs are reused between
/// stages. Inputs are copied from the planner's original bounded guest snapshots.
pub struct Selection<'a> {
    gpu: &'a Gpu,
    buffers: Option<(Buffer<'a>, Buffer<'a>)>,
}

impl<'a> Selection<'a> {
    pub fn new(gpu: &'a Gpu) -> Self {
        Self { gpu, buffers: None }
    }

    fn dispatch<const N: usize>(
        &mut self,
        cache: &OnceLock<Result<Kernel, String>>,
        name: &str,
        snapshot: &[u32],
        errors: &[&str],
    ) -> Result<[u32; N], String> {
        let kernel = cache
            .get_or_init(|| compile(name))
            .as_ref()
            .map_err(Clone::clone)?;
        if self.buffers.is_none() {
            self.buffers = Some((
                self.gpu.alloc((INPUT_WORDS * 4) as u64)?,
                self.gpu.alloc((OUTPUT_WORDS * 4) as u64)?,
            ));
        }
        let (input_buffer, output_buffer) = self.buffers.as_mut().unwrap();
        let input = input_buffer.dwords();
        input[..INPUT_WORDS].fill(0);
        input[..snapshot.len()].copy_from_slice(snapshot);
        output_buffer.dwords()[..OUTPUT_WORDS].fill(DISABLED);
        let params = pack_named(
            kernel,
            &[("input", input_buffer.va), ("output", output_buffer.va)],
            &[],
        )?;
        self.gpu.launch(
            kernel,
            &params,
            [1, 1, 1],
            [1, 1, 1],
            &[input_buffer, output_buffer],
        )?;
        let output = output_buffer.dwords();
        if output[0] != 0 {
            let reason = errors
                .get(output[0].saturating_sub(1) as usize)
                .copied()
                .unwrap_or("proof result was not written");
            return Err(format!("C939 Radeon proof {name} rejected {reason}"));
        }
        Ok(output[1..1 + N].try_into().unwrap())
    }

    fn row(&mut self, word: u32, count: u32, mode: u32) -> Result<u32, String> {
        let [row] = self.dispatch(&ROW, "world_c939_row", &[word, count, mode], &["table row"])?;
        if row < count || (mode == 1 && row == DISABLED) {
            Ok(row)
        } else {
            Err("C939 Radeon proof returned an invalid table row".into())
        }
    }
}

fn checked_optional<const N: usize>(
    words: [u32; N],
    count: u32,
) -> Result<[Option<u32>; N], String> {
    if words.iter().any(|&word| word != DISABLED && word >= count) {
        return Err("C939 Radeon proof returned an invalid optional table row".into());
    }
    Ok(words.map(|word| (word != DISABLED).then_some(word)))
}

impl C939GpuSelection for Selection<'_> {
    fn controls(
        &mut self,
        selectors: [u32; 2],
        atlas: [u32; 2],
        entity: u32,
        lighting_index_bits: u32,
        remap_count: u32,
        entity_count: u32,
        lighting_count: u32,
    ) -> Result<C939Controls, String> {
        let [row0, row1, entity, atlas, first, end] = self.dispatch(
            &CONTROLS,
            "world_c939_controls",
            &[
                selectors[0],
                selectors[1],
                atlas[0],
                atlas[1],
                entity,
                lighting_index_bits,
                remap_count,
                entity_count,
                lighting_count,
            ],
            &[
                "remap index",
                "entity index",
                "atlas scale",
                "lighting index or range",
            ],
        )?;
        if entity >= entity_count
            || atlas > 1
            || first >= end
            || end > lighting_count
            || end - first > 64
        {
            return Err("C939 Radeon proof returned invalid control bounds".into());
        }
        Ok(C939Controls {
            remap_rows: checked_optional([row0, row1], remap_count)?,
            atlas_enabled: atlas == 1,
            entity,
            lighting: first..end,
        })
    }

    fn material_row(&mut self, entity_word: u32, count: u32) -> Result<u32, String> {
        self.row(entity_word, count, 0)
    }

    fn layer_row(&mut self, remap_word: u32, count: u32) -> Result<Option<u32>, String> {
        let row = self.row(remap_word, count, 1)?;
        Ok((row != DISABLED).then_some(row))
    }

    fn textures(
        &mut self,
        material: [u32; 7],
        samplers: [[u8; 16]; 2],
        albedo_enable_bits: u32,
        alternate_enable_bits: u32,
        image_count: u32,
    ) -> Result<[Option<u32>; 7], String> {
        let mut snapshot = [0; INPUT_WORDS];
        snapshot[..7].copy_from_slice(&material);
        for (input, original) in snapshot[7..15]
            .iter_mut()
            .zip(samplers.as_flattened().chunks_exact(4))
        {
            *input = u32::from_le_bytes(original.try_into().unwrap());
        }
        snapshot[15..].copy_from_slice(&[albedo_enable_bits, alternate_enable_bits, image_count]);
        let slots = self.dispatch(
            &MATERIALS,
            "world_c939_materials",
            &snapshot,
            &[
                "captured S# row",
                "T# slot or count",
                "material branch coefficient",
            ],
        )?;
        let slots = checked_optional(slots, image_count)?;
        if [1, 2, 4, 5, 6]
            .into_iter()
            .any(|field| slots[field].is_none())
        {
            return Err("C939 Radeon proof did not return a required T# slot".into());
        }
        Ok(slots)
    }

    fn layer_textures(
        &mut self,
        color_and_normal: [u32; 2],
        image_count: u32,
    ) -> Result<[Option<u32>; 2], String> {
        let slots = self.dispatch(
            &LAYER_IMAGES,
            "world_c939_layer_images",
            &[color_and_normal[0], color_and_normal[1], image_count],
            &["layer T# slot or count"],
        )?;
        checked_optional(slots, image_count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c939_selection_compiles_all_four_radeon_kernels() {
        for name in [
            "world_c939_controls",
            "world_c939_row",
            "world_c939_materials",
            "world_c939_layer_images",
        ] {
            compile(name).unwrap_or_else(|error| panic!("{name}: {error}"));
        }
    }
}
