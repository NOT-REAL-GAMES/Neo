//! Native mesh-table and packed-stream proof for direct world GS49E1 draws.

use crate::hw::guest_resources::MAX_CAPTURE_BYTES;
use crate::image_run::pack_named;
use crate::kernel::{Gpu, Kernel};
use std::sync::OnceLock;

const MESH_SOURCE: &str = include_str!("world_dither_mesh.neo");
const SELECT_SOURCE: &str = include_str!("world_dither_select_row.neo");
const MAX_POINTS: u32 = 128;
const FETCH_BYTES: [u64; 5] = [12, 4, 12, 8, 8];

fn compile(source: &str) -> Result<Kernel, String> {
    let program = neo_lang::parse(source).map_err(|error| error.to_string())?;
    let entry = program
        .kernels
        .first()
        .ok_or("missing direct world dither kernel")?;
    let ir = neo_lang::ir::lower_kernel(source, entry).map_err(|error| error.to_string())?;
    crate::isel::compile(&ir)
}

/// Checks every mesh access of the direct point launch against an immutable snapshot.
/// Each packed stream description uses a byte start, stride, and fetch width.
pub fn check(
    gpu: &Gpu,
    mesh: &[u8],
    points: u32,
    packed_bytes: u64,
    streams: &[(u64, u64, u64); 5],
) -> Result<(), String> {
    if !(1..=MAX_POINTS).contains(&points)
        || !(12..=MAX_CAPTURE_BYTES).contains(&mesh.len())
        || !(1..1 << 24).contains(&packed_bytes)
        || streams
            .iter()
            .zip(FETCH_BYTES)
            .any(|(&(start, stride, bytes), width)| {
                start >= 1 << 25
                    || !start.is_multiple_of(4)
                    || !(4..=60).contains(&stride)
                    || !stride.is_multiple_of(4)
                    || bytes != width
            })
    {
        return Err("direct world dither inputs exceed the native mesh proof bounds".into());
    }

    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile(MESH_SOURCE))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut mesh_buffer = gpu.alloc(mesh.len() as u64)?;
    let mut stream_buffer = gpu.alloc((streams.len() * 12) as u64)?;
    let mut results = gpu.alloc(u64::from(points) * 4)?;
    mesh_buffer.write(0, mesh);
    for (words, &(start, stride, bytes)) in stream_buffer.dwords().chunks_exact_mut(3).zip(streams)
    {
        words.copy_from_slice(&[start as u32, stride as u32, bytes as u32]);
    }
    results.dwords()[..points as usize].fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[
            ("mesh", mesh_buffer.va),
            ("streams", stream_buffer.va),
            ("results", results.va),
        ],
        &[
            ("mesh_bytes", mesh.len() as u32),
            ("points", points),
            ("packed_bytes", packed_bytes as u32),
        ],
    )?;
    gpu.launch(
        kernel,
        &args,
        [1, 1, 1],
        [points, 1, 1],
        &[&mesh_buffer, &stream_buffer, &results],
    )?;
    for (point, &status) in results.dwords()[..points as usize].iter().enumerate() {
        let error = match status {
            0 => continue,
            1 => "mesh cluster count differs from the direct point count",
            2 => "mesh section table exceeds its backing",
            3 => "mesh cluster exceeds its primitive table",
            4 => "triangle addresses a vertex outside its cluster",
            5 => "aligned U16 vertex index read exceeds the mesh",
            6..=10 => {
                return Err(format!(
                    "direct world dither packed stream {} exceeds its backing (point {point})",
                    status - 6,
                ));
            }
            _ => "native kernel did not prove the mesh cluster",
        };
        return Err(format!("direct world dither {error} (point {point})"));
    }
    Ok(())
}

/// Resolves one four-byte snapshot in the GS49E1 entity and material chain.
/// Steps 0 and 1 return the checked entity and material rows. Step 2 checks
/// the material scalar and returns one for finite nonzero and zero for signed zero.
pub fn select_row(gpu: &Gpu, record: [u8; 4], step: u32) -> Result<u32, String> {
    let (limit, error) = match step {
        0 => (
            20_000,
            "direct world dither entity row is outside its table",
        ),
        1 => (
            10_000,
            "direct world dither material row is outside its table",
        ),
        2 => (2, "direct world dither material scalar is nonfinite"),
        _ => return Err("invalid direct world dither row selection step".into()),
    };

    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile(SELECT_SOURCE))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut result = gpu.alloc(4)?;
    result.dwords()[0] = u32::MAX;
    let args = pack_named(
        kernel,
        &[("result", result.va)],
        &[("record", u32::from_le_bytes(record)), ("step", step)],
    )?;
    gpu.launch(kernel, &args, [1, 1, 1], [1, 1, 1], &[&result])?;
    let value = result.dwords()[0];
    if value >= limit {
        return Err(error.into());
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_the_world_dither_mesh_kernel() {
        assert!(!compile(MESH_SOURCE).unwrap().code.is_empty());
    }

    #[test]
    fn compiles_the_world_dither_row_selector() {
        assert!(!compile(SELECT_SOURCE).unwrap().code.is_empty());
    }
}
