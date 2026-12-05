//! Native immutable geometry and decal bounds checks for GS53EF.

use crate::{
    image_run::pack_named,
    isel,
    kernel::{Gpu, Kernel},
};
use amd_direct::guest_world_mrt::{Gs53efChecks, Gs53efDecalInput, Gs53efMeshInput};
use std::sync::OnceLock;

const SOURCE: &str = include_str!("world_gs53ef_mesh.neo");

fn compile(name: &str) -> Result<Kernel, String> {
    let program = neo_lang::parse(SOURCE).map_err(|error| error.to_string())?;
    let entry = program
        .kernels
        .iter()
        .find(|entry| entry.name == name)
        .ok_or("missing GS53EF resource check")?;
    let ir = neo_lang::ir::lower_kernel(SOURCE, entry).map_err(|error| error.to_string())?;
    isel::compile(&ir)
}

pub struct Selection<'a> {
    gpu: &'a Gpu,
}

impl<'a> Selection<'a> {
    pub fn new(gpu: &'a Gpu) -> Self {
        Self { gpu }
    }
}

impl Gs53efChecks for Selection<'_> {
    fn check_mesh(&mut self, input: Gs53efMeshInput<'_>) -> Result<(), String> {
        check_mesh(self.gpu, input)
    }

    fn select_decals(&mut self, input: Gs53efDecalInput<'_>) -> Result<Vec<u32>, String> {
        select_decals(self.gpu, input)
    }
}

fn check_mesh(gpu: &Gpu, input: Gs53efMeshInput<'_>) -> Result<(), String> {
    let Gs53efMeshInput {
        list,
        mesh,
        packed,
        remap,
        current,
        previous,
        mask_rows,
        atlas_width,
    } = input;
    if list.len() != 4
        || !matches!(
            (mesh.len(), packed.len()),
            (0x70, 0x210) | (0x120, 0x530) | (0x150, 0x580)
        )
        || remap.len() != 8192 * 4
        || current.len() != 64
        || previous.len() != 64
        || mask_rows != 256
        || atlas_width != 256
    {
        return Err("GS53EF mesh/input extents differ from the captured profile".into());
    }
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_gs53ef_mesh"))
        .as_ref()
        .map_err(Clone::clone)?;
    let sources = [
        ("list", list),
        ("mesh", mesh),
        ("packed", packed),
        ("remap", remap),
        ("current", current),
        ("previous", previous),
    ];
    let mut allocation = Vec::with_capacity(sources.len());
    for (name, bytes) in sources {
        let mut buffer = gpu.alloc(bytes.len() as u64)?;
        buffer.write(0, bytes);
        allocation.push((name, buffer));
    }
    let mut result = gpu.alloc(4)?;
    result.dwords()[0] = u32::MAX;
    let mut pointers: Vec<_> = allocation
        .iter()
        .map(|(name, buffer)| (*name, buffer.va))
        .collect();
    pointers.push(("result", result.va));
    let params = pack_named(
        kernel,
        &pointers,
        &[
            ("mesh_bytes", mesh.len() as u32),
            ("packed_bytes", packed.len() as u32),
        ],
    )?;
    let mut used: Vec<_> = allocation.iter().map(|(_, buffer)| buffer).collect();
    used.push(&result);
    gpu.launch(kernel, &params, [1, 1, 1], [1, 1, 1], &used)?;
    match result.dwords()[0] {
        0 => Ok(()),
        status => Err(format!(
            "GS53EF native mesh proof rejected backing (status {status})"
        )),
    }
}

fn select_decals(gpu: &Gpu, input: Gs53efDecalInput<'_>) -> Result<Vec<u32>, String> {
    let Gs53efDecalInput {
        wind,
        decals,
        texture_slots,
    } = input;
    if wind.len() != 0x550 || decals.len() != 0x240 || texture_slots != 0x20000 {
        return Err("GS53EF decal tables differ from the verified extents".into());
    }
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_gs53ef_decal_slots"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut wind_buffer = gpu.alloc(wind.len() as u64)?;
    let mut decal_buffer = gpu.alloc(decals.len() as u64)?;
    let mut result = gpu.alloc(20)?;
    wind_buffer.write(0, wind);
    decal_buffer.write(0, decals);
    result.dwords().fill(u32::MAX);
    let params = pack_named(
        kernel,
        &[
            ("wind", wind_buffer.va),
            ("decals", decal_buffer.va),
            ("result", result.va),
        ],
        &[("texture_slots", texture_slots)],
    )?;
    gpu.launch(
        kernel,
        &params,
        [1, 1, 1],
        [1, 1, 1],
        &[&wind_buffer, &decal_buffer, &result],
    )?;
    if result.dwords()[0] != 0 {
        return Err("GS53EF native selector rejected a decal loop or texture slot".into());
    }
    let mut slots: Vec<_> = result.dwords()[1..5]
        .iter()
        .copied()
        .filter(|&slot| slot != u32::MAX)
        .collect();
    if slots.iter().any(|&slot| slot >= texture_slots) {
        return Err("GS53EF native decal selection returned an invalid texture slot".into());
    }
    slots.sort_unstable();
    slots.dedup();
    Ok(slots)
}

#[cfg(test)]
mod tests {
    #[test]
    fn compiles_gs53ef_proofs() {
        for name in ["world_gs53ef_mesh", "world_gs53ef_decal_slots"] {
            super::compile(name).unwrap();
        }
    }
}
