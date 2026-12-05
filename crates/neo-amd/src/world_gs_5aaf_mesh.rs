//! GPU input proof for the raw compact GS5AAF geometry path.

use crate::{
    image_run::pack_named,
    isel,
    kernel::{Gpu, Kernel},
    world_f7ca_mesh, world_palette,
};
use amd_direct::guest_world_mrt::{Gs5aafChecks, Gs5aafMeshInput, WorldPaletteRow};
use std::sync::OnceLock;

const SOURCE: &str = include_str!("world_gs_5aaf_mesh.neo");

fn compile() -> Result<Kernel, String> {
    let program = neo_lang::parse(SOURCE).map_err(|error| error.to_string())?;
    let entry = program
        .kernels
        .first()
        .ok_or("missing 5AAF mesh proof kernel")?;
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

impl Gs5aafChecks for Selection<'_> {
    fn select_group(&mut self, selector: u32, tag: Option<u32>) -> Result<u32, String> {
        world_f7ca_mesh::select_indexed_group(self.gpu, selector, tag)
    }

    fn select_table_slot(&mut self, slot: u32, count: u32) -> Result<u32, String> {
        world_palette::select_row(self.gpu, slot, WorldPaletteRow::Entity, count)
    }

    fn check_mesh(&mut self, input: Gs5aafMeshInput<'_>) -> Result<(), String> {
        check_mesh(self.gpu, input)
    }
    fn check_atlas_mesh(
        &mut self,
        input: Gs5aafMeshInput<'_>,
        atlas_width: u32,
    ) -> Result<(), String> {
        if atlas_width != 37 {
            return Err("9546 native proof requires the checked atlas width".into());
        }
        check_mesh_with_atlas(self.gpu, input, atlas_width)
    }
}

pub fn check_mesh(gpu: &Gpu, input: Gs5aafMeshInput<'_>) -> Result<(), String> {
    check_mesh_with_atlas(gpu, input, 0)
}

fn check_mesh_with_atlas(
    gpu: &Gpu,
    input: Gs5aafMeshInput<'_>,
    atlas_width: u32,
) -> Result<(), String> {
    let [points, mesh_bytes, packed_bytes, object_rows] = input.checked_sizes()?;
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL.get_or_init(compile).as_ref().map_err(Clone::clone)?;
    let data = [
        ("entries", input.entries),
        ("mesh", input.mesh),
        ("packed", input.packed),
        ("remaps", input.remaps),
        ("current", input.current),
        ("previous", input.previous),
    ];
    let buffers = data
        .iter()
        .map(|(name, bytes)| {
            let mut buffer = gpu.alloc(bytes.len() as u64)?;
            buffer.write(0, bytes);
            Ok((*name, buffer))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut result = gpu.alloc((points * 4) as u64)?;
    result.dwords()[..points].fill(u32::MAX);
    let mut pointers = buffers
        .iter()
        .map(|(name, buffer)| (*name, buffer.va))
        .collect::<Vec<_>>();
    pointers.push(("result", result.va));
    let params = pack_named(
        kernel,
        &pointers,
        &[
            ("points", points as u32),
            ("mesh_bytes", mesh_bytes as u32),
            ("packed_bytes", packed_bytes as u32),
            ("object_rows", object_rows as u32),
            ("mask_rows", input.mask_rows),
            ("atlas_width", atlas_width),
        ],
    )?;
    let mut used = buffers.iter().map(|(_, buffer)| buffer).collect::<Vec<_>>();
    used.push(&result);
    gpu.launch(kernel, &params, [1, 1, 1], [points as u32, 1, 1], &used)?;
    if let Some((point, status)) = result.dwords()[..points]
        .iter()
        .enumerate()
        .find(|(_, status)| **status != 0)
    {
        return Err(format!(
            "5AAF native mesh proof rejected point {point} (status {status:#x})"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn compiles_5aaf_mesh_proof() {
        super::compile().unwrap();
    }
}
