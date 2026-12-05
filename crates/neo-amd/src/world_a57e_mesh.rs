//! Radeon bounds validation for A57E selector-zero geometry.

use crate::{
    hw::guest_world_mrt::A57E_MAX_POINTS,
    image_run::pack_named,
    kernel::{Gpu, Kernel},
};
use std::sync::OnceLock;

const SOURCE: &str = include_str!("world_a57e_mesh.neo");

fn compile(name: &str) -> Result<Kernel, String> {
    let program = neo_lang::parse(SOURCE).map_err(|error| error.to_string())?;
    let entry = program
        .kernels
        .iter()
        .find(|kernel| kernel.name == name)
        .ok_or("missing GSA57E proof kernel")?;
    let ir = neo_lang::ir::lower_kernel(SOURCE, entry).map_err(|error| error.to_string())?;
    crate::isel::compile(&ir)
}

/// Selects the complete remap prefix from the immutable mesh header.
pub fn remap_count(gpu: &Gpu, mesh_header: u32, points: u32, capacity: u32) -> Result<u32, String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("a57e_remap_count"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut result = gpu.alloc(4)?;
    result.dwords()[0] = u32::MAX;
    let args = pack_named(
        kernel,
        &[("result", result.va)],
        &[
            ("mesh_header", mesh_header),
            ("points", points),
            ("capacity", capacity),
        ],
    )?;
    gpu.launch(kernel, &args, [1, 1, 1], [1, 1, 1], &[&result])?;
    let rows = result.dwords()[0];
    if !(1..=points.min(capacity)).contains(&rows) {
        return Err("GSA57E shader points exceed the checked mesh remaps".into());
    }
    Ok(rows)
}

/// Verifies original cluster data, aligned vertex reads, packed streams and
/// the atlas coordinate for each reached point and its checked remap row.
pub fn check(
    gpu: &Gpu,
    mesh: &[u8],
    packed: &[u8],
    points: u32,
    atlas_width: u32,
    atlas_attributes: &[u32],
) -> Result<(), String> {
    if !(1..=A57E_MAX_POINTS).contains(&points)
        || !(1..=points as usize).contains(&atlas_attributes.len())
        || !matches!(atlas_width, 13 | 68 | 69 | 133)
        || !(28..=0x20000).contains(&mesh.len())
        || !mesh.len().is_multiple_of(4)
        || !(128..=0x90000).contains(&packed.len())
        || !packed.len().is_multiple_of(16)
    {
        return Err("GSA57E resources exceed the mesh proof bounds".into());
    }
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("a57e_mesh"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut mesh_buffer = gpu.alloc(mesh.len() as u64)?;
    let mut packed_buffer = gpu.alloc(packed.len() as u64)?;
    let mut attributes = gpu.alloc((atlas_attributes.len() * 4) as u64)?;
    let mut result = gpu.alloc(u64::from(points) * 4)?;
    mesh_buffer.write(0, mesh);
    packed_buffer.write(0, packed);
    attributes.dwords()[..atlas_attributes.len()].copy_from_slice(atlas_attributes);
    result.dwords()[..points as usize].fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[
            ("mesh", mesh_buffer.va),
            ("packed", packed_buffer.va),
            ("atlas_attributes", attributes.va),
            ("result", result.va),
        ],
        &[
            ("mesh_bytes", mesh.len() as u32),
            ("packed_bytes", packed.len() as u32),
            ("points", points),
            ("attribute_count", atlas_attributes.len() as u32),
            ("atlas_width", atlas_width),
        ],
    )?;
    gpu.launch(
        kernel,
        &args,
        [1, 1, 1],
        [points, 1, 1],
        &[&mesh_buffer, &packed_buffer, &attributes, &result],
    )?;
    for (point, &status) in result.dwords()[..points as usize].iter().enumerate() {
        let field = match status {
            0 => continue,
            1 => "mesh cluster count or primitive table",
            2 => "object remap",
            3 => "triangle extent or local vertex index",
            4 => "aligned U16 vertex index",
            5 => "packed attribute mode or quantization",
            6 => "material atlas row or texel coordinate",
            7 => "packed stream extent or coordinate value",
            _ => "missing or unrecognized proof status",
        };
        return Err(format!(
            "GSA57E native mesh proof rejected {field} (point {point})"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn compiles_both_a57e_geometry_proofs() {
        for name in ["a57e_remap_count", "a57e_mesh"] {
            assert!(!super::compile(name).unwrap().code.is_empty());
        }
    }
}
