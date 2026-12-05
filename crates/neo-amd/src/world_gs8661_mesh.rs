//! Radeon proof for the captured rigid GS8661 inline draws.

use crate::{
    image_run::pack_named,
    isel,
    kernel::{Gpu, Kernel},
};
use std::sync::OnceLock;

const SOURCE: &str = include_str!("world_gs8661_mesh.neo");

fn compile(name: &str) -> Result<Kernel, String> {
    let program = neo_lang::parse(SOURCE).map_err(|err| err.to_string())?;
    let entry = program
        .kernels
        .iter()
        .find(|kernel| kernel.name == name)
        .ok_or("missing GS8661 geometry proof")?;
    let ir = neo_lang::ir::lower_kernel(SOURCE, entry).map_err(|err| err.to_string())?;
    isel::compile(&ir)
}

/// Returns the original scene tag byte offset or the checked inline object count.
pub fn select_group(gpu: &Gpu, selector: u32, tag: Option<u32>) -> Result<u32, String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_gs8661_group_selector"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut result = gpu.alloc(4)?;
    result.dwords()[0] = u32::MAX;
    let params = pack_named(
        kernel,
        &[("result", result.va)],
        &[
            ("selector", selector),
            ("tag", tag.unwrap_or_default()),
            ("check_tag", u32::from(tag.is_some())),
        ],
    )?;
    gpu.launch(kernel, &params, [1, 1, 1], [1, 1, 1], &[&result])?;
    let value = result.dwords()[0];
    let valid = if tag.is_some() {
        matches!(value, 1..=4)
    } else {
        value <= 0x1fff_fffc && value.is_multiple_of(4)
    };
    if !valid {
        return Err("GS8661 requires a checked shift-two inline group".into());
    }
    Ok(value)
}

/// Verifies the captured inline mesh, packed attributes, and both original atlas fetches.
pub fn check(
    gpu: &Gpu,
    mesh: &[u8],
    packed: &[u8],
    atlas_width: u32,
    atlas_attributes: u32,
) -> Result<(), String> {
    if mesh.len() != 0xd0 || packed.len() != 0x470 || atlas_width != 13 {
        return Err("GS8661 mesh, packed stream or atlas differs from its checked extent".into());
    }
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_gs8661_mesh"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut mesh_buffer = gpu.alloc(mesh.len() as u64)?;
    mesh_buffer.write(0, mesh);
    let mut packed_buffer = gpu.alloc(packed.len() as u64)?;
    packed_buffer.write(0, packed);
    let mut result = gpu.alloc(4)?;
    result.dwords()[0] = u32::MAX;
    let params = pack_named(
        kernel,
        &[
            ("mesh", mesh_buffer.va),
            ("packed", packed_buffer.va),
            ("result", result.va),
        ],
        &[
            ("mesh_bytes", mesh.len() as u32),
            ("packed_bytes", packed.len() as u32),
            ("atlas_width", atlas_width),
            ("atlas_attributes", atlas_attributes),
        ],
    )?;
    gpu.launch(
        kernel,
        &params,
        [1, 1, 1],
        [1, 1, 1],
        &[&mesh_buffer, &packed_buffer, &result],
    )?;
    let reason = match result.dwords()[0] {
        0 => return Ok(()),
        1 => "mesh cluster count or primitive table extent",
        2 => "triangle range or local vertex index",
        3 => "mesh vertex index table extent",
        4 => "packed stream formats or constants",
        5 => "packed vertex stream stride or extent",
        6 => "atlas row or texel coordinate",
        u32::MAX => "proof result was not written",
        _ => "unrecognized proof status",
    };
    Err(format!("GS8661 reached a rejected resource ({reason})"))
}

#[cfg(test)]
mod tests {
    #[test]
    fn compiles_the_gs8661_proofs() {
        super::compile("world_gs8661_group_selector").unwrap();
        super::compile("world_gs8661_mesh").unwrap();
    }
}
