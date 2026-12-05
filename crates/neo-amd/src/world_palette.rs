//! Radeon resource validation for the authenticated direct world palette draws.

use crate::hw::guest_resources::MAX_CAPTURE_BYTES;
use crate::hw::guest_world_mrt::{WorldPaletteProfile, WorldPaletteRow};
use crate::image_run::pack_named;
use crate::kernel::{Gpu, Kernel};
use std::sync::OnceLock;

const MESH_SOURCE: &str = include_str!("world_palette.neo");
const SELECT_SOURCE: &str = include_str!("world_palette_select.neo");
const MAX_POINTS: u32 = 128;
const MAX_PACKED_BYTES: usize = 256 * 1024;
const RESULT_WORDS: usize = MAX_POINTS as usize + 2 * 256;

fn compile(source: &str) -> Result<Kernel, String> {
    let program = neo_lang::parse(source).map_err(|error| error.to_string())?;
    let entry = program
        .kernels
        .first()
        .ok_or("missing world palette kernel")?;
    let ir = neo_lang::ir::lower_kernel(source, entry).map_err(|error| error.to_string())?;
    crate::isel::compile(&ir)
}

/// Proves all cluster, primitive, vertex and atlas reads over the supplied immutable
/// snapshots. Returns only the absolute current and prior palette rows read by the GS.
#[allow(clippy::too_many_arguments)]
pub fn check(
    gpu: &Gpu,
    profile: WorldPaletteProfile,
    mesh: &[u8],
    packed: &[u8],
    points: u32,
    palette_bias: [u8; 8],
    previous: [u8; 4],
    palette_count: u32,
    texture_width: u32,
    atlas_selector: f32,
) -> Result<Vec<u32>, String> {
    if !(1..=MAX_POINTS).contains(&points)
        || !(12..=MAX_CAPTURE_BYTES).contains(&mesh.len())
        || !mesh.len().is_multiple_of(4)
        || !(128..=MAX_PACKED_BYTES).contains(&packed.len())
        || !packed.len().is_multiple_of(16)
        || !(1..=4096).contains(&texture_width)
        || palette_count == 0
    {
        return Err("direct world inputs exceed the native palette proof bounds".into());
    }
    let profile = match profile {
        WorldPaletteProfile::Af1a => 0,
        WorldPaletteProfile::D65a | WorldPaletteProfile::Gs16d7 => 1,
    };
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile(MESH_SOURCE))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut mesh_buffer = gpu.alloc(mesh.len() as u64)?;
    let mut packed_buffer = gpu.alloc(packed.len() as u64)?;
    let mut controls = gpu.alloc(12)?;
    let mut result = gpu.alloc((RESULT_WORDS * 4) as u64)?;
    mesh_buffer.write(0, mesh);
    packed_buffer.write(0, packed);
    controls.write(0, &palette_bias);
    controls.write(8, &previous);
    result.dwords()[..RESULT_WORDS].fill(0);
    result.dwords()[..points as usize].fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[
            ("mesh", mesh_buffer.va),
            ("packed", packed_buffer.va),
            ("controls", controls.va),
            ("result", result.va),
        ],
        &[
            ("mesh_bytes", mesh.len() as u32),
            ("packed_bytes", packed.len() as u32),
            ("points", points),
            ("profile", profile),
            ("palette_count", palette_count),
            ("texture_width", texture_width),
            ("atlas_selector", atlas_selector.to_bits()),
        ],
    )?;
    gpu.launch(
        kernel,
        &args,
        [1, 1, 1],
        [points, 1, 1],
        &[&mesh_buffer, &packed_buffer, &controls, &result],
    )?;
    let words = &result.dwords()[..RESULT_WORDS];
    for (point, &status) in words[..points as usize].iter().enumerate() {
        let error = match status {
            0 => continue,
            1 => "mesh cluster count or section table exceeds its backing",
            2 => "mesh cluster exceeds its primitive table",
            3 => "triangle addresses an unallocated cluster vertex",
            4 => "aligned U16 vertex index read exceeds the mesh",
            5 => "packed stream or position quantization differs from the verified format",
            6 => "packed material sample exceeds the verified 1D atlas",
            7 => "previous-frame palette mode differs from the verified flags",
            8 => "packed mesh stream exceeds its backing",
            9 => "joint index exceeds the verified palette",
            _ => "native kernel did not prove the mesh cluster",
        };
        return Err(format!("direct world palette {error} (point {point})"));
    }
    let mut rows = Vec::new();
    for &value in &words[MAX_POINTS as usize..] {
        if let Some(row) = value.checked_sub(1) {
            if row >= palette_count {
                return Err("native world palette returned an out-of-range row".into());
            }
            rows.push(row);
        }
    }
    if rows.is_empty() {
        return Err("native world palette produced no proven joint rows".into());
    }
    rows.sort_unstable();
    rows.dedup();
    Ok(rows)
}

/// Selects a checked record from a raw geometry table word. UV results are byte
/// offsets from the start of the V# (or `u32::MAX` when disabled). Atlas results
/// are the selected binary32 bits, choosing the table record when nonnegative
/// and the supplied draw fallback otherwise. Color coefficient results are a
/// zero-based V# record or `u32::MAX` if the raw signed selector is negative.
/// Decal fallback returns `u32::MAX` when neither decal branch reads a row.
/// A disabled overlay must carry the exact `u32::MAX` sentinel.
/// The F7CA mesh result is its reached object remap count.
/// Other results are zero-based V# records.
pub fn select_row(
    gpu: &Gpu,
    record: u32,
    stage: WorldPaletteRow,
    records: u32,
) -> Result<u32, String> {
    let (stage, control, error) = match stage {
        WorldPaletteRow::Entity => (0, 0, "entity index exceeds the V#"),
        WorldPaletteRow::Fallback => (1, 0, "fallback index exceeds the V#"),
        WorldPaletteRow::Uv { mode_bits } => (2, mode_bits, "UV row or component exceeds the V#"),
        WorldPaletteRow::Material => (3, 0, "material image index exceeds the V#"),
        WorldPaletteRow::Atlas { fallback_bits } => (
            4,
            fallback_bits,
            "atlas selector differs from the verified shape",
        ),
        WorldPaletteRow::List => (5, 0, "ordered list selector exceeds the V#"),
        WorldPaletteRow::DecalFallback => {
            (6, 0, "decal is active or its fallback row exceeds the V#")
        }
        WorldPaletteRow::SecondaryTextureRow => {
            (7, 0, "secondary texture selector row exceeds the V#")
        }
        WorldPaletteRow::SecondaryTextureEnabled => (8, 0, "secondary texture selector is invalid"),
        WorldPaletteRow::ColorCoefficientRow => (9, 0, "color coefficient index exceeds the V#"),
        WorldPaletteRow::DisabledOverlay => (10, 0, "terrain overlay requires a disabled entry"),
        WorldPaletteRow::F7caMesh { points } => (
            11,
            points,
            "F7CA mesh requires one or two complete object traversals",
        ),
        WorldPaletteRow::Gs9302Mesh => (12, 0, "GS9302 two-point mesh has no clusters"),
    };
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile(SELECT_SOURCE))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut result = gpu.alloc(8)?;
    result.dwords()[..2].fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[("result", result.va)],
        &[
            ("record", record),
            ("stage", stage),
            ("records", records),
            ("control", control),
        ],
    )?;
    gpu.launch(kernel, &args, [1, 1, 1], [1, 1, 1], &[&result])?;
    let result = &result.dwords()[..2];
    if result[0] != 0 {
        return Err(format!("direct world palette {error}"));
    }
    Ok(result[1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_the_world_palette_mesh_proof() {
        assert!(!compile(MESH_SOURCE).unwrap().code.is_empty());
    }

    #[test]
    fn compiles_the_world_palette_row_selector() {
        assert!(!compile(SELECT_SOURCE).unwrap().code.is_empty());
    }
}
