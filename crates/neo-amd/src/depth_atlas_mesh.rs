//! Native proofs of mesh-table accesses in the direct depth atlas shaders.

use crate::hw::guest_depth_atlas::MAX_POINTS;
use crate::image_run::pack_named;
use crate::kernel::{Gpu, Kernel};
use std::sync::OnceLock;

const SOURCE: &str = include_str!("depth_atlas_mesh.neo");
const TABLE_SOURCE: &str = include_str!("depth_atlas_table_mesh.neo");
// The 244-point D1FD atlas draw describes a 0x28d40-byte mesh.
const MAX_MESH_BYTES: usize = 0x29000;

fn compile(source: &str) -> Result<Kernel, String> {
    let program = neo_lang::parse(source).map_err(|error| error.to_string())?;
    let entry = program
        .kernels
        .first()
        .ok_or("missing depth atlas kernel")?;
    let ir = neo_lang::ir::lower_kernel(source, entry).map_err(|error| error.to_string())?;
    crate::isel::compile(&ir)
}

/// Checks the immutable mesh snapshot for a direct point launch. `start` and
/// `stride` come from the separately verified packed vertex header.
pub fn check(
    gpu: &Gpu,
    mesh: &[u8],
    points: u32,
    packed_bytes: u64,
    start: u64,
    stride: u64,
) -> Result<(), String> {
    if !(1..=MAX_POINTS).contains(&points)
        || mesh.is_empty()
        || mesh.len() > MAX_MESH_BYTES
        || packed_bytes >= (1 << 24)
        || start >= (1 << 25)
        || !(8..=60).contains(&stride)
    {
        return Err("depth atlas inputs exceed the native mesh proof bounds".into());
    }
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile(SOURCE))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut mesh_buffer = gpu.alloc(mesh.len() as u64)?;
    let mut results = gpu.alloc(u64::from(points) * 4)?;
    mesh_buffer.write(0, mesh);
    results.dwords()[..points as usize].fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[("mesh", mesh_buffer.va), ("results", results.va)],
        &[
            ("mesh_bytes", mesh.len() as u32),
            ("points", points),
            ("packed_bytes", packed_bytes as u32),
            ("start", start as u32),
            ("stride", stride as u32),
        ],
    )?;
    gpu.launch(
        kernel,
        &args,
        [1, 1, 1],
        [points, 1, 1],
        &[&mesh_buffer, &results],
    )?;
    for (point, &status) in results.dwords()[..points as usize].iter().enumerate() {
        let error = match status {
            0 => continue,
            1 => "depth atlas mesh header is incomplete",
            2 => "depth atlas mesh section table exceeds the backing",
            3 => "depth atlas mesh cluster exceeds its primitive table",
            4 => "depth atlas triangle addresses a vertex outside its cluster",
            5 => "depth atlas aligned U16 vertex index load exceeds the mesh",
            6 => "depth atlas XYZ fetch exceeds its packed stream",
            _ => "native depth atlas kernel did not prove the mesh cluster",
        };
        return Err(format!("{error} (point {point})"));
    }
    Ok(())
}

pub fn check_table(
    gpu: &Gpu,
    input: crate::hw::guest_depth_atlas::TableMeshInput<'_>,
) -> Result<(), String> {
    check_table_mesh(gpu, input, false)
}

/// Checks the authenticated weighted GS8D0F geometry profile.
pub fn check_table_weighted(
    gpu: &Gpu,
    input: crate::hw::guest_depth_atlas::TableMeshInput<'_>,
) -> Result<(), String> {
    check_table_mesh(gpu, input, true)
}

fn check_table_mesh(
    gpu: &Gpu,
    input: crate::hw::guest_depth_atlas::TableMeshInput<'_>,
    weighted: bool,
) -> Result<(), String> {
    const REMAP_BYTES: usize = 256 * size_of::<u32>();
    const MAX_STORAGE_BYTES: usize = 0x100000;
    let max_packed = if weighted {
        0x1049d0
    } else {
        MAX_STORAGE_BYTES
    };
    let valid_points = if weighted {
        (1..=crate::hw::guest_depth_atlas::MAX_WEIGHTED_TABLE_POINTS).contains(&input.points)
            && input.remap.is_some()
    } else {
        (1..=crate::hw::guest_depth_atlas::MAX_TABLE_POINTS).contains(&input.points)
    };
    if !valid_points
        || !(12..=MAX_STORAGE_BYTES).contains(&input.mesh.len())
        || !(0x7c..=max_packed).contains(&input.packed.len())
        || !input.mesh.len().is_multiple_of(4)
        || !input.packed.len().is_multiple_of(4)
        || !(1..=4096).contains(&input.transform_rows)
        || input.remap.is_some_and(|remap| remap.len() != REMAP_BYTES)
    {
        return Err("table depth atlas inputs exceed the native mesh proof bounds".into());
    }
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile(TABLE_SOURCE))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut mesh = gpu.alloc(input.mesh.len() as u64)?;
    let mut packed = gpu.alloc(input.packed.len() as u64)?;
    let mut remap = gpu.alloc(REMAP_BYTES as u64)?;
    let mut result = gpu.alloc(u64::from(input.points) * 4)?;
    mesh.write(0, input.mesh);
    packed.write(0, input.packed);
    remap.write(0, input.remap.unwrap_or(&[0; REMAP_BYTES]));
    result.dwords()[..input.points as usize].fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[
            ("mesh", mesh.va),
            ("packed", packed.va),
            ("remap", remap.va),
            ("result", result.va),
        ],
        &[
            ("points", input.points),
            ("mesh_bytes", input.mesh.len() as u32),
            ("packed_bytes", input.packed.len() as u32),
            ("remap_enabled", u32::from(input.remap.is_some())),
            ("remap_bias", input.remap_bias),
            ("transform_rows", input.transform_rows),
            ("weighted", u32::from(weighted)),
        ],
    )?;
    gpu.launch(
        kernel,
        &args,
        [1, 1, 1],
        [input.points, 1, 1],
        &[&mesh, &packed, &remap, &result],
    )?;
    for (point, &status) in result.dwords()[..input.points as usize].iter().enumerate() {
        let reason = match status {
            0 => continue,
            1 => "invalid storage extent",
            2 => "mesh sections exceed their backing",
            3 => "cluster exceeds the primitive table",
            4 => "triangle addresses another cluster's vertex",
            5 => "vertex index exceeds the mesh backing",
            6 => "unverified packed selector encoding",
            7 => "position or pose fetch exceeds the packed backing",
            8 => "transform selector fetch exceeds the packed backing",
            9 => "selected transform is outside the bound rows",
            10 => "unverified weighted packed stream layout",
            11 => "weights or joint fetch exceeds the packed backing",
            _ => "native kernel did not verify the cluster",
        };
        return Err(format!("table depth atlas point {point}: {reason}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_the_depth_atlas_kernel() {
        assert!(!compile(SOURCE).unwrap().code.is_empty());
        let table = compile(TABLE_SOURCE).unwrap();
        let lowered = crate::hw::isa::rdna2::lower(&table.code).unwrap();
        crate::hw::isa::rdna2::verify(&table.code, &lowered).unwrap();
        println!(
            "table proof: {} generated DWORDs, {} VGPRs, {} verified native DWORDs",
            table.code.len(),
            table.vgprs,
            lowered.code.len()
        );
    }
}
