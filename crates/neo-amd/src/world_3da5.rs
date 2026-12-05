//! Native AMD checks for the sampled table selections of PS3DA5.

use crate::{
    image_run::pack_named,
    kernel::{Gpu, Kernel},
};
use amd_direct::guest_world_mrt::{Ps3da5GpuSelection, Ps3da5Lookup, Ps3da5TextureSelection};
use std::sync::OnceLock;

const SOURCE: &str = include_str!("world_3da5.neo");

fn compile(name: &str) -> Result<Kernel, String> {
    let program = neo_lang::parse(SOURCE).map_err(|error| error.to_string())?;
    let entry = program
        .kernels
        .iter()
        .find(|kernel| kernel.name == name)
        .ok_or_else(|| format!("missing PS3DA5 selector kernel {name}"))?;
    let ir = neo_lang::ir::lower_kernel(SOURCE, entry).map_err(|error| error.to_string())?;
    crate::isel::compile(&ir)
}

pub struct Selection<'a> {
    gpu: &'a Gpu,
}

impl<'a> Selection<'a> {
    pub fn new(gpu: &'a Gpu) -> Self {
        Self { gpu }
    }
}

impl Ps3da5GpuSelection for Selection<'_> {
    fn lookup(
        &mut self,
        role: Ps3da5Lookup,
        [a, b, c]: [u32; 3],
        bound: u32,
    ) -> Result<u32, String> {
        static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
        let kernel = KERNEL
            .get_or_init(|| compile("world_3da5_lookup"))
            .as_ref()
            .map_err(Clone::clone)?;
        let mut result = self.gpu.alloc(8)?;
        result.dwords()[..2].fill(u32::MAX);
        let args = pack_named(
            kernel,
            &[("result", result.va)],
            &[
                ("role", role as u32),
                ("a", a),
                ("b", b),
                ("c", c),
                ("bound", bound),
            ],
        )?;
        self.gpu
            .launch(kernel, &args, [1, 1, 1], [1, 1, 1], &[&result])?;
        match result.dwords()[..2] {
            [0, offset] if offset < bound => Ok(offset),
            _ => Err("PS3DA5 GPU did not prove a bounded row or an empty volume branch".into()),
        }
    }

    fn textures(
        &mut self,
        material: &[u8; 24],
        controls: [u32; 4],
        texture_count: u32,
    ) -> Result<Ps3da5TextureSelection, String> {
        self.select_textures(material, controls, None, texture_count)
    }

    fn textures_b402(
        &mut self,
        material: &[u8; 24],
        controls: [u32; 4],
        layer: [u32; 2],
        texture_count: u32,
    ) -> Result<Ps3da5TextureSelection, String> {
        self.select_textures(material, controls, Some(layer), texture_count)
    }
}

impl Selection<'_> {
    fn select_textures(
        &self,
        material: &[u8; 24],
        [scale_x, scale_y, gradient, shadow]: [u32; 4],
        layer: Option<[u32; 2]>,
        texture_count: u32,
    ) -> Result<Ps3da5TextureSelection, String> {
        static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
        let kernel = KERNEL
            .get_or_init(|| compile("world_3da5_textures"))
            .as_ref()
            .map_err(Clone::clone)?;
        let mut material_bo = self.gpu.alloc(material.len() as u64)?;
        material_bo.write(0, material);
        let mut result = self.gpu.alloc(32)?;
        result.dwords()[..8].fill(u32::MAX);
        let [direct_layer, high_remap] = layer.unwrap_or_default();
        let args = pack_named(
            kernel,
            &[("material", material_bo.va), ("result", result.va)],
            &[
                ("scale_x", scale_x),
                ("scale_y", scale_y),
                ("gradient", gradient),
                ("shadow", shadow),
                ("texture_count", texture_count),
                ("check_layer", u32::from(layer.is_some())),
                ("direct_layer", direct_layer),
                ("high_remap", high_remap),
            ],
        )?;
        self.gpu.launch(
            kernel,
            &args,
            [1, 1, 1],
            [1, 1, 1],
            &[&material_bo, &result],
        )?;
        let output = result.dwords();
        let material: [u32; 5] = output[1..6].try_into().unwrap();
        match (output[0], output[6], output[7]) {
            (0, shadow_e70 @ 0..=1, array @ 0..=1)
                if material.iter().enumerate().all(|(index, &slot)| {
                    if index == 2 && array == 0 {
                        slot == 0
                    } else {
                        slot != 0 && slot < texture_count
                    }
                }) =>
            {
                Ok(Ps3da5TextureSelection {
                    material,
                    shadow_e70: shadow_e70 == 1,
                    array: array == 1,
                })
            }
            (1, _, _) => Err("PS3DA5 GPU image controls enable an unverified branch".into()),
            (2, _, _) => Err("PS3DA5 GPU image slot exceeds its checked T# table".into()),
            (3, _, _) => {
                Err("GPU texture-array layer exceeds the checked 32-layer view".into())
            }
            _ => Err("native AMD did not prove PS3DA5 image slots".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_3da5_selector_kernels() {
        for name in ["world_3da5_lookup", "world_3da5_textures"] {
            compile(name).expect(name);
        }
    }
}
