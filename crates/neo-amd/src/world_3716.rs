//! GPU validation of PS3716/PS112B and PSFE36 row and image selectors.

use crate::{
    image_run::pack_named,
    kernel::{Gpu, Kernel},
};
use amd_direct::guest_world_mrt::{Fe36GpuSelection, Ps3716GpuSelection, Ps3716Lookup};
use std::sync::OnceLock;

const SOURCE: &str = include_str!("world_3716.neo");
const SLOTS: usize = 61;
const OUTPUT_WORDS: usize = SLOTS + 5;

fn compile(name: &str) -> Result<Kernel, String> {
    let program = neo_lang::parse(SOURCE).map_err(|error| error.to_string())?;
    let entry = program
        .kernels
        .iter()
        .find(|kernel| kernel.name == name)
        .ok_or_else(|| format!("missing world material kernel {name}"))?;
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

impl Ps3716GpuSelection for Selection<'_> {
    fn lookup(&mut self, role: Ps3716Lookup, fields: [u32; 2], bound: u32) -> Result<u32, String> {
        lookup(self.gpu, role as u32, fields, bound)
    }

    fn textures(
        &mut self,
        row: &[u8; 0xf00],
        child: &[u8; 0x30],
        control: u32,
        material: [u8; 4],
        texture_count: u32,
    ) -> Result<[u32; SLOTS], String> {
        textures(self.gpu, row, child, control, material, texture_count)
    }

    fn textures_112b(
        &mut self,
        row: &[u8; 0xf00],
        child: &[u8; 0x30],
        control: u32,
        material: [u8; 4],
        texture_count: u32,
    ) -> Result<([u32; SLOTS], Option<[u32; 3]>), String> {
        select_textures(self.gpu, row, child, control, material, texture_count, true)
    }
}

impl Fe36GpuSelection for Selection<'_> {
    fn lookup(&mut self, role: Ps3716Lookup, fields: [u32; 2], bound: u32) -> Result<u32, String> {
        lookup(self.gpu, role as u32, fields, bound)
    }

    fn textures(
        &mut self,
        material: &[u8; 36],
        child: &[u8; 48],
        layer: &[u8; 128],
        texture_count: u32,
    ) -> Result<[u32; 13], String> {
        textures_fe36(self.gpu, material, child, layer, texture_count)
    }
}

pub fn lookup(gpu: &Gpu, role: u32, fields: [u32; 2], bound: u32) -> Result<u32, String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_3716_lookup"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut result = gpu.alloc(8)?;
    result.dwords()[..2].fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[("result", result.va)],
        &[
            ("role", role),
            ("a", fields[0]),
            ("b", fields[1]),
            ("bound", bound),
        ],
    )?;
    gpu.launch(kernel, &args, [1, 1, 1], [1, 1, 1], &[&result])?;
    match result.dwords()[..2] {
        [0, offset] if offset < bound => Ok(offset),
        _ => Err("PS3716 GPU row selection exceeds its checked V#".into()),
    }
}

pub fn textures(
    gpu: &Gpu,
    row: &[u8; 0xf00],
    child: &[u8; 0x30],
    control: u32,
    material: [u8; 4],
    texture_count: u32,
) -> Result<[u32; SLOTS], String> {
    select_textures(gpu, row, child, control, material, texture_count, false)
        .map(|(slots, _)| slots)
}

fn select_textures(
    gpu: &Gpu,
    row: &[u8; 0xf00],
    child: &[u8; 0x30],
    control: u32,
    material: [u8; 4],
    texture_count: u32,
    allow_112b_array: bool,
) -> Result<([u32; SLOTS], Option<[u32; 3]>), String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_3716_textures"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut snapshot = gpu.alloc((row.len() + child.len()) as u64)?;
    snapshot.write(0, row);
    snapshot.write(row.len(), child);
    let mut result = gpu.alloc((OUTPUT_WORDS * 4) as u64)?;
    result.dwords()[..OUTPUT_WORDS].fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[("snapshot", snapshot.va), ("result", result.va)],
        &[
            ("control", control),
            ("material", u32::from_le_bytes(material)),
            ("texture_count", texture_count),
            ("allow_112b_array", u32::from(allow_112b_array)),
        ],
    )?;
    gpu.launch(kernel, &args, [1, 1, 1], [1, 1, 1], &[&snapshot, &result])?;
    let output = result.dwords();
    let slots: [u32; SLOTS] = output[1..=SLOTS].try_into().unwrap();
    let arrays: [u32; 3] = output[SLOTS + 2..OUTPUT_WORDS].try_into().unwrap();
    match output[0] {
        0 if slots.iter().all(|&slot| slot < texture_count) => match output[SLOTS + 1] {
            0 => Ok((slots, None)),
            1 if allow_112b_array && arrays.iter().all(|&slot| slot < texture_count) => {
                Ok((slots, Some(arrays)))
            }
            _ => Err("native AMD kernel did not prove the material array slots".into()),
        },
        1 => Err("PS3716/PS112B GPU material controls enable an unverified branch".into()),
        2 => Err("PS3716/PS112B GPU material sampler differs from the checked slot".into()),
        3 => Err("PS3716/PS112B GPU material image slot exceeds its checked T# table".into()),
        _ => Err("native AMD kernel did not prove the PS3716/PS112B material slots".into()),
    }
}

fn textures_fe36(
    gpu: &Gpu,
    material: &[u8; 36],
    child: &[u8; 48],
    layer: &[u8; 128],
    texture_count: u32,
) -> Result<[u32; 13], String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_fe36_textures"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut snapshot = gpu.alloc((material.len() + child.len() + layer.len()) as u64)?;
    snapshot.write(0, material);
    snapshot.write(material.len(), child);
    snapshot.write(material.len() + child.len(), layer);
    let mut result = gpu.alloc(14 * 4)?;
    result.dwords()[..14].fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[("snapshot", snapshot.va), ("result", result.va)],
        &[("texture_count", texture_count)],
    )?;
    gpu.launch(kernel, &args, [1, 1, 1], [1, 1, 1], &[&snapshot, &result])?;
    let output = result.dwords();
    let slots: [u32; 13] = output[1..14].try_into().unwrap();
    match output[0] {
        0 if slots.iter().all(|&slot| slot != 0 && slot < texture_count) => Ok(slots),
        1 => Err("PSFE36 GPU material controls select an unchecked branch".into()),
        2 => Err("PSFE36 GPU material image slot exceeds its checked T# table".into()),
        _ => Err("native AMD kernel did not prove the PSFE36 material slots".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_the_world_material_selection_kernels() {
        for name in ["world_3716_lookup", "world_3716_textures", "world_fe36_textures"] {
            assert!(!compile(name).unwrap().code.is_empty());
        }
    }
}
