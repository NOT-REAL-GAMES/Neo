//! Radeon validation for the ordered GS5A3D geometry resources.

use crate::hw::guest_world_mrt::{Gs5a3dMeshInput, Gs5a3dMeshProof, Gs5a3dRow};
use crate::image_run::pack_named;
use crate::kernel::{Gpu, Kernel};
use std::sync::OnceLock;

const SOURCE: &str = include_str!("world_5a3d.neo");
const MAX_POINTS: usize = 128;
const RESULT_WORDS: usize = 6;

fn compile(name: &str) -> Result<Kernel, String> {
    let program = neo_lang::parse(SOURCE).map_err(|error| error.to_string())?;
    let entry = program
        .kernels
        .iter()
        .find(|kernel| kernel.name == name)
        .ok_or("missing GS5A3D proof kernel")?;
    let ir = neo_lang::ir::lower_kernel(SOURCE, entry).map_err(|error| error.to_string())?;
    crate::isel::compile(&ir)
}

/// Interprets the original selector DWORD and bounds the selected window.
pub fn select_row(gpu: &Gpu, operation: Gs5a3dRow, word: u32, count: u32) -> Result<u32, String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("select_row"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut result = gpu.alloc(4)?;
    result.dwords()[0] = u32::MAX;
    let args = pack_named(
        kernel,
        &[("result", result.va)],
        &[
            ("operation", operation as u32),
            ("word", word),
            ("capacity", count),
        ],
    )?;
    gpu.launch(kernel, &args, [1, 1, 1], [1, 1, 1], &[&result])?;
    let offset = result.dwords()[0];
    if offset >= count || !offset.is_multiple_of(4) {
        return Err("GS5A3D native selector rejected the measured shader branch or bounds".into());
    }
    Ok(offset)
}

/// Proves triangle/vertex references from the retired list, packed reads,
/// selected external stream windows and morph columns for those vertices.
pub fn check_mesh(gpu: &Gpu, input: Gs5a3dMeshInput<'_>) -> Result<Gs5a3dMeshProof, String> {
    let points = input.list.len() / 4;
    if !(1..=MAX_POINTS).contains(&points)
        || !input.list.len().is_multiple_of(4)
        || !(12..=0x20000).contains(&input.mesh.len())
        || !input.mesh.len().is_multiple_of(4)
        || !(128..=0x90000).contains(&input.packed.len())
        || !input.packed.len().is_multiple_of(16)
        || input.morph.len() != 0xf00
        || !input.external_offset.is_multiple_of(16)
    {
        return Err("GS5A3D inputs exceed native mesh proof bounds".into());
    }
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("check_mesh"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut list = gpu.alloc(input.list.len() as u64)?;
    let mut mesh = gpu.alloc(input.mesh.len() as u64)?;
    let mut packed = gpu.alloc(input.packed.len() as u64)?;
    let mut morph = gpu.alloc(input.morph.len() as u64)?;
    let mut result = gpu.alloc((points * RESULT_WORDS * 4) as u64)?;
    list.write(0, input.list);
    mesh.write(0, input.mesh);
    packed.write(0, input.packed);
    morph.write(0, input.morph);
    result.dwords()[..points * RESULT_WORDS].fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[
            ("list", list.va),
            ("mesh", mesh.va),
            ("packed", packed.va),
            ("morph", morph.va),
            ("result", result.va),
        ],
        &[
            ("mesh_bytes", input.mesh.len() as u32),
            ("packed_bytes", input.packed.len() as u32),
            ("morph_selector", input.morph_selector),
            ("external_offset", input.external_offset),
            ("external_header", input.external_header),
            ("external_bytes", input.external_bytes),
            ("points", points as u32),
        ],
    )?;
    gpu.launch(
        kernel,
        &args,
        [1, 1, 1],
        [points as u32, 1, 1],
        &[&list, &mesh, &packed, &morph, &result],
    )?;

    let mut columns = 0;
    let mut external = [u32::MAX..0, u32::MAX..0];
    for (point, result) in result.dwords()[..points * RESULT_WORDS]
        .chunks_exact(RESULT_WORDS)
        .enumerate()
    {
        let [status, point_columns, first, first_end, second, second_end] = *result else {
            unreachable!();
        };
        let error = match status {
            0 => None,
            1 => Some("ordered mesh cluster"),
            2 => Some("mesh section table"),
            3 => Some("cluster primitive extent"),
            4 => Some("triangle vertex reference"),
            5 => Some("aligned U16 mesh vertex read"),
            6 => Some("morph activation branch"),
            7 => Some("packed quantization"),
            8 => Some("external stream extent"),
            9 => Some("morph coefficient value"),
            16..=31 => {
                return Err(format!(
                    "GS5A3D native proof rejected packed slot {} (point {point})",
                    status - 16
                ));
            }
            _ => Some("missing native output"),
        };
        if let Some(field) = error {
            return Err(format!(
                "GS5A3D native proof rejected {field} (point {point})"
            ));
        }
        if !(1..=0xff).contains(&point_columns) {
            return Err("GS5A3D native proof returned invalid morph columns".into());
        }
        columns |= point_columns;
        for (bound, span) in external
            .iter_mut()
            .zip([first..first_end, second..second_end])
        {
            if span.is_empty() || span.end > input.external_bytes {
                return Err("GS5A3D native proof returned an invalid external window".into());
            }
            bound.start = bound.start.min(span.start);
            bound.end = bound.end.max(span.end);
        }
    }
    Ok(Gs5a3dMeshProof { columns, external })
}

#[cfg(test)]
mod tests {
    #[test]
    fn compiles_both_gs5a3d_proofs() {
        for name in ["select_row", "check_mesh"] {
            assert!(!super::compile(name).unwrap().code.is_empty());
        }
    }
}
