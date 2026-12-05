//! Radeon bounds proof for the captured selector-zero GS175D resource profile.

use crate::{
    image_run::pack_named,
    isel,
    kernel::{Gpu, Kernel},
};
use amd_direct::guest_world_mrt::{GS175D_MAX_POINTS, Gs175dMeshInput};
use std::sync::OnceLock;

const SOURCE: &str = include_str!("world_gs175d_mesh.neo");

fn compile(name: &str) -> Result<Kernel, String> {
    let program = neo_lang::parse(SOURCE).map_err(|error| error.to_string())?;
    let entry = program
        .kernels
        .iter()
        .find(|entry| entry.name == name)
        .ok_or("missing GS175D resource check")?;
    let ir = neo_lang::ir::lower_kernel(SOURCE, entry).map_err(|error| error.to_string())?;
    isel::compile(&ir)
}

/// Checks one cluster per original point, returning only after all active lanes write success.
pub fn check_mesh(
    gpu: &Gpu,
    input: Gs175dMeshInput<'_>,
) -> Result<[u32; 2], String> {
    let Gs175dMeshInput {mesh, packed, foliage, points, clusters, atlas_width, atlas_attributes} = input;
    if !(1..=GS175D_MAX_POINTS).contains(&points) || !(1..=0x1ffff).contains(&clusters)
        || points > clusters * 2 || (12 + clusters * 16) as usize > mesh.len()
        || mesh.len() > 0x10000 || !mesh.len().is_multiple_of(4)
        || !(0x80..=0x20000).contains(&packed.len()) || !packed.len().is_multiple_of(16)
        || !(80..=256 * 80).contains(&foliage.len()) || !foliage.len().is_multiple_of(80)
    {
        return Err("GS175D mesh inputs exceed the checked shader ranges".into());
    }
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_gs175d_mesh"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut mesh_buffer = gpu.alloc(mesh.len() as u64)?;
    let mut packed_buffer = gpu.alloc(packed.len() as u64)?;
    let mut foliage_buffer = gpu.alloc(foliage.len() as u64)?;
    let mut result = gpu.alloc(u64::from(points) * 8)?;
    mesh_buffer.write(0, mesh);
    packed_buffer.write(0, packed);
    foliage_buffer.write(0, foliage);
    result.dwords().fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[
            ("mesh", mesh_buffer.va),
            ("packed", packed_buffer.va),
            ("foliage", foliage_buffer.va),
            ("result", result.va),
        ],
        &[
            ("mesh_bytes", mesh.len() as u32),
            ("packed_bytes", packed.len() as u32),
            ("points", points),
            ("atlas_width", atlas_width),
            ("clusters", clusters),
            ("foliage_rows", (foliage.len() / 80) as u32),
            ("atlas_attributes0", atlas_attributes[0]),
            ("atlas_attributes1", atlas_attributes[1]),
        ],
    )?;
    gpu.launch(
        kernel,
        &args,
        [1, 1, 1],
        [points, 1, 1],
        &[&mesh_buffer, &packed_buffer, &foliage_buffer, &result],
    )?;
    let mut masks = [0, 0];
    for (point, words) in result.dwords()[..points as usize * 2]
        .chunks_exact(2)
        .enumerate()
    {
        if words[0] != 0 || words[1] == 0 || words[1] & 1 != 0 {
            return Err(format!(
                "GS175D mesh proof rejected point {point}, status {}",
                words[0]
            ));
        }
        masks[usize::from(point >= clusters as usize)] |= words[1];
    }
    Ok(masks)
}

/// Checks the selected object and both selected joint palette record indices.
pub fn select_poses(
    gpu: &Gpu,
    remap: u32,
    object_rows: u32,
    bases: [u32; 2],
    fallbacks: [u32; 2],
    pose_rows: u32,
    joint: u32,
) -> Result<[u32; 3], String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_gs175d_select_poses"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut result = gpu.alloc(12)?;
    result.dwords().fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[("result", result.va)],
        &[
            ("remap", remap),
            ("object_rows", object_rows),
            ("current", bases[0]),
            ("previous", bases[1]),
            ("fallback_current", fallbacks[0]),
            ("fallback_previous", fallbacks[1]),
            ("pose_rows", pose_rows),
            ("joint", joint),
        ],
    )?;
    gpu.launch(kernel, &args, [1, 1, 1], [1, 1, 1], &[&result])?;
    let output: [u32; 3] = result.dwords()[..3].try_into().unwrap();
    if output[0] >= object_rows || output[1..].iter().any(|row| *row >= pose_rows) {
        return Err("GS175D object or pose selectors exceed their captured ranges".into());
    }
    Ok(output)
}

/// Checks the original wind loop bounds and all potentially active 2D slots.
pub fn select_images(
    gpu: &Gpu,
    wind: &[u8],
    quadrants: &[u8],
    decals: &[u8],
    wind_rows: u32,
    texture_slots: u32,
) -> Result<[u32; 8], String> {
    if wind.len() != 0x550
        || quadrants.len() != 24
        || decals.len() != 0x240
        || wind_rows != 2
        || texture_slots != 131072
    {
        return Err("GS175D wind or image tables differ from the captured profile".into());
    }
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_gs175d_select_images"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut wind_buffer = gpu.alloc(wind.len() as u64)?;
    let mut quadrant_buffer = gpu.alloc(quadrants.len() as u64)?;
    let mut decal_buffer = gpu.alloc(decals.len() as u64)?;
    let mut result = gpu.alloc(36)?;
    wind_buffer.write(0, wind);
    quadrant_buffer.write(0, quadrants);
    decal_buffer.write(0, decals);
    result.dwords().fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[
            ("wind", wind_buffer.va),
            ("quadrants", quadrant_buffer.va),
            ("decals", decal_buffer.va),
            ("result", result.va),
        ],
        &[("wind_rows", wind_rows), ("texture_slots", texture_slots)],
    )?;
    gpu.launch(
        kernel,
        &args,
        [1, 1, 1],
        [1, 1, 1],
        &[&wind_buffer, &quadrant_buffer, &decal_buffer, &result],
    )?;
    if result.dwords()[0] != 0
        || result.dwords()[1..9]
            .iter()
            .any(|slot| *slot >= texture_slots)
    {
        return Err("GS175D wind count or reached texture slot exceeds its captured table".into());
    }
    Ok(result.dwords()[1..9].try_into().unwrap())
}

/// Bridges the exact immutable GS175D resource plan to Radeon kernels.
pub struct Selection<'d> {
    gpu: &'d Gpu,
}

impl<'d> Selection<'d> {
    pub fn new(gpu: &'d Gpu) -> Self {
        Self { gpu }
    }
}

impl amd_direct::guest_world_mrt::Gs175dChecks for Selection<'_> {
    fn check_mesh(
        &mut self,
        input: amd_direct::guest_world_mrt::Gs175dMeshInput<'_>,
    ) -> Result<[u32; 2], String> {
        check_mesh(self.gpu, input)
    }

    fn select_poses(
        &mut self,
        remap: u32,
        object_rows: u32,
        bases: [u32; 2],
        fallbacks: [u32; 2],
        palette_rows: u32,
        joint: u32,
    ) -> Result<[u32; 3], String> {
        select_poses(
            self.gpu,
            remap,
            object_rows,
            bases,
            fallbacks,
            palette_rows,
            joint,
        )
    }

    fn select_images(
        &mut self,
        input: amd_direct::guest_world_mrt::Gs175dImageTables<'_>,
    ) -> Result<[u32; 8], String> {
        select_images(
            self.gpu,
            input.wind,
            input.quadrants,
            input.decals,
            input.wind_rows,
            input.texture_slots,
        )
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn compiles_gs175d_resource_checks() {
        for name in [
            "world_gs175d_mesh",
            "world_gs175d_select_poses",
            "world_gs175d_select_images",
        ] {
            assert!(!super::compile(name).unwrap().code.is_empty());
        }
    }
}
