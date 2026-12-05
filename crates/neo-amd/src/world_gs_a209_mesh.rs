//! Native checks for released compact GS A209 geometry.

use crate::{image_run::pack_named, isel, kernel::{Gpu, Kernel}};
use amd_direct::guest_world_mrt::{Gs175dImageTables, GsA209Checks, GsA209MeshInput};
use std::sync::OnceLock;

const SOURCE: &str = include_str!("world_gs_a209_mesh.neo");

fn compile(name: &str) -> Result<Kernel, String> {
    let program = neo_lang::parse(SOURCE).map_err(|error| error.to_string())?;
    let entry = program.kernels.iter().find(|kernel| kernel.name == name)
        .ok_or("missing A209 proof kernel")?;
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

impl GsA209Checks for Selection<'_> {
    fn select_group(&mut self, selector: u32, tag: Option<u32>) -> Result<u32, String> {
        match selector & 0xf800_0000 {
            0x3800_0000 => crate::world_f7ca_mesh::select_folded_group(self.gpu, selector, tag),
            0x7800_0000 => select_three(self.gpu, selector, tag),
            _ => crate::world_f7ca_mesh::select_indexed_group(self.gpu, selector, tag),
        }
    }

    fn check_mesh(&mut self, input: GsA209MeshInput<'_>) -> Result<(), String> {
        check_mesh(self.gpu, input)
    }

    fn select_images(&mut self, input: Gs175dImageTables<'_>) -> Result<[u32; 8], String> {
        crate::world_gs175d_mesh::select_images(
            self.gpu, input.wind, input.quadrants, input.decals,
            input.wind_rows, input.texture_slots,
        )
    }
}

fn select_three(gpu: &Gpu, selector: u32, control: Option<u32>) -> Result<u32, String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL.get_or_init(|| compile("world_gs_a209_select_three")).as_ref().map_err(Clone::clone)?;
    let value = crate::world_f7ca_mesh::select_group_value(gpu, kernel, selector, control)?;
    if value == u32::MAX {
        return Err("A209 requires three released folded compact members".into());
    }
    Ok(value)
}

pub fn check_mesh(gpu: &Gpu, input: GsA209MeshInput<'_>) -> Result<(), String> {
    let points = input.entries.len() / 4;
    let shape = match (input.folded_three, points) {
        (false, 1) => (0xf0, 0x490, 256, 13),
        (false, 3) => (0x170, 0x600, 11, 3),
        (false, 14) => (0x2530, 0x5240, 50, 7),
        (false, 23) => (0x4210, 0x8690, 27, 5),
        (true, 3) => (0x70, 0x190, 11, 3),
        _ => return Err("A209 requires its checked compact draw extent".into()),
    };
    let (mesh_bytes, packed_bytes, foliage_rows, object_rows) = shape;
    if input.entries.len() != points * 4 || input.mesh.len() != mesh_bytes ||
        input.packed.len() != packed_bytes || input.foliage.len() != 80 * foliage_rows ||
        input.remaps.len() != 4 * object_rows || input.current.len() != 64 * object_rows ||
        input.previous.len() != 64 * object_rows || !(1..=256).contains(&input.mask_rows) || input.atlas_width != 256 {
        return Err("A209 GPU mesh proof needs its measured buffer extents".into());
    }
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL.get_or_init(|| compile("world_gs_a209_mesh")).as_ref().map_err(Clone::clone)?;
    let data = [
        ("entries", input.entries), ("mesh", input.mesh), ("packed", input.packed),
        ("foliage", input.foliage), ("remaps", input.remaps), ("current", input.current),
        ("previous", input.previous),
    ];
    let buffers = data.iter().map(|(name, bytes)| {
        let mut buffer = gpu.alloc(bytes.len() as u64)?;
        buffer.write(0, bytes);
        Ok((*name, buffer))
    }).collect::<Result<Vec<_>, String>>()?;
    let mut result = gpu.alloc((points * 4) as u64)?;
    result.dwords()[..points].fill(u32::MAX);
    let mut pointers = buffers.iter().map(|(name, buffer)| (*name, buffer.va)).collect::<Vec<_>>();
    pointers.push(("result", result.va));
    let params = pack_named(kernel, &pointers, &[
        ("points", points as u32), ("mesh_bytes", mesh_bytes as u32),
        ("packed_bytes", packed_bytes as u32), ("foliage_rows", foliage_rows as u32),
        ("object_rows", object_rows as u32), ("mask_rows", input.mask_rows),
        ("atlas_width", input.atlas_width),
        ("folded_three", u32::from(input.folded_three)),
    ])?;
    let mut used = buffers.iter().map(|(_, buffer)| buffer).collect::<Vec<_>>();
    used.push(&result);
    gpu.launch(kernel, &params, [1, 1, 1], [points as u32, 1, 1], &used)?;
    if let Some((point, status)) = result.dwords()[..points].iter().enumerate().find(|(_, status)| **status != 0) {
        return Err(format!("A209 native mesh proof rejected point {point} (status {status:#x})"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn compiles_a209_mesh_proof() {
        super::compile("world_gs_a209_mesh").unwrap();
        super::compile("world_gs_a209_select_three").unwrap();
    }
}
