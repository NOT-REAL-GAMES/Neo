//! Radeon resource validation for ordered world geometry.

use crate::hw::guest_resources::MAX_CAPTURE_BYTES;
use crate::hw::guest_world_mrt::{GS8541_MAX_ORDERED_POINTS, GS8541_MAX_PACKED_BYTES};
use crate::image_run::pack_named;
use crate::kernel::{Gpu, Kernel};
use std::num::NonZeroU32;
use std::sync::OnceLock;

const SOURCE: &str = include_str!("world_ordered_mesh.neo");
const MAX_POINTS: usize = 128;
const MAX_PACKED_BYTES: usize = 256 * 1024;
const MAX_DUAL_ATLAS_PACKED_BYTES: usize = 0x90000;

#[derive(Clone, Copy, Default)]
struct MeshProfile {
    transform_count: Option<NonZeroU32>,
    decal_uv_streams: u32,
    secondary_image: bool,
    dual_atlas: bool,
    gs8541: bool,
    eaf9: bool,
    gs5dee: bool,
    gse075: bool,
}

fn compile() -> Result<Kernel, String> {
    let program = neo_lang::parse(SOURCE).map_err(|error| error.to_string())?;
    let entry = program
        .kernels
        .first()
        .ok_or("missing ordered world mesh kernel")?;
    let ir = neo_lang::ir::lower_kernel(SOURCE, entry).map_err(|error| error.to_string())?;
    crate::isel::compile(&ir)
}

/// Proves the mesh, packed vertex and 1D atlas reads reached by a GS8541 draw.
/// The caller supplies the immutable selected list bytes from the retired
/// producer, the complete declared mesh V# and the original packed stream.
pub fn check(
    gpu: &Gpu,
    list: &[u8],
    mesh: &[u8],
    packed: &[u8],
    texture_width: u32,
    atlas_selector: f32,
) -> Result<(), String> {
    check_mesh(
        gpu,
        list,
        mesh,
        packed,
        texture_width,
        atlas_selector,
        MeshProfile {
            gs8541: true,
            ..MeshProfile::default()
        },
    )
    .map(|_| ())
}

/// Checks the EAF9 ordered mesh and its extra packed normal or tangent stream.
pub fn check_eaf9(
    gpu: &Gpu,
    list: &[u8],
    mesh: &[u8],
    packed: &[u8],
    texture_width: u32,
    atlas_selector: f32,
) -> Result<(), String> {
    check_mesh(
        gpu,
        list,
        mesh,
        packed,
        texture_width,
        atlas_selector,
        MeshProfile {
            eaf9: true,
            ..MeshProfile::default()
        },
    )
    .map(|_| ())
}

/// Also verifies the constant packed RG8 lookup for GS6BF1's active secondary image.
pub fn check_secondary(
    gpu: &Gpu,
    list: &[u8],
    mesh: &[u8],
    packed: &[u8],
    texture_width: u32,
    atlas_selector: f32,
) -> Result<(), String> {
    check_mesh(
        gpu,
        list,
        mesh,
        packed,
        texture_width,
        atlas_selector,
        MeshProfile {
            secondary_image: true,
            ..MeshProfile::default()
        },
    )
    .map(|_| ())
}

/// Checks the same geometry fetches and returns the in-range GS8166 transform
/// rows from the high half of each retired list entry.
pub fn check_indexed(
    gpu: &Gpu,
    list: &[u8],
    mesh: &[u8],
    packed: &[u8],
    texture_width: u32,
    atlas_selector: f32,
    transform_count: u32,
) -> Result<Vec<u32>, String> {
    let records =
        NonZeroU32::new(transform_count).ok_or("ordered world transform table is empty")?;
    check_mesh(
        gpu,
        list,
        mesh,
        packed,
        texture_width,
        atlas_selector,
        MeshProfile {
            transform_count: Some(records),
            ..MeshProfile::default()
        },
    )
}

/// Checks the additional BCF9 secondary UV and RGBA8 streams as well as the
/// indexed cluster and transform selection.
pub fn check_indexed_decal(
    gpu: &Gpu,
    list: &[u8],
    mesh: &[u8],
    packed: &[u8],
    texture_width: u32,
    atlas_selector: f32,
    transform_count: u32,
) -> Result<Vec<u32>, String> {
    let records =
        NonZeroU32::new(transform_count).ok_or("ordered world transform table is empty")?;
    check_mesh(
        gpu,
        list,
        mesh,
        packed,
        texture_width,
        atlas_selector,
        MeshProfile {
            transform_count: Some(records),
            decal_uv_streams: 1,
            ..MeshProfile::default()
        },
    )
}

/// Checks E27D's additional packed UV stream and returns each reached transform row.
pub fn check_indexed_extended_decal(
    gpu: &Gpu,
    list: &[u8],
    mesh: &[u8],
    packed: &[u8],
    texture_width: u32,
    atlas_selector: f32,
    transform_count: u32,
) -> Result<Vec<u32>, String> {
    let records = NonZeroU32::new(transform_count).ok_or("ordered world transform table is empty")?;
    check_mesh(
        gpu,
        list,
        mesh,
        packed,
        texture_width,
        atlas_selector,
        MeshProfile {
            transform_count: Some(records),
            decal_uv_streams: 2,
            ..MeshProfile::default()
        },
    )
}

/// Verifies GS5789's three UVs, auxiliary color and packed R10G10B10A2
/// reads, and bounds both indices into its single material atlas.
pub fn check_dual_atlas(
    gpu: &Gpu,
    list: &[u8],
    mesh: &[u8],
    packed: &[u8],
    texture_width: u32,
    atlas_selector: f32,
) -> Result<(), String> {
    check_mesh(
        gpu,
        list,
        mesh,
        packed,
        texture_width,
        atlas_selector,
        MeshProfile {
            dual_atlas: true,
            ..MeshProfile::default()
        },
    )
    .map(|_| ())
}

/// Verifies GS5DEE's retired list, cluster tables and three packed streams.
pub fn check_5dee(gpu: &Gpu, list: &[u8], mesh: &[u8], packed: &[u8]) -> Result<(), String> {
    check_mesh(
        gpu,
        list,
        mesh,
        packed,
        0,
        0.0,
        MeshProfile {
            gs5dee: true,
            ..MeshProfile::default()
        },
    )
    .map(|_| ())
}

/// Checks the original E075 fixed-model mesh, including both 8-byte UV reads
/// from the measured 4-byte-stride packed streams.
pub fn check_e075(
    gpu: &Gpu,
    list: &[u8],
    mesh: &[u8],
    packed: &[u8],
    texture_width: u32,
    atlas_selector: f32,
) -> Result<(), String> {
    if list.len() != size_of::<u32>() || mesh.len() != 0xa0 || packed.len() != 0x460 {
        return Err("GS E075 needs its captured one-point mesh and packed extents".into());
    }
    check_mesh(
        gpu,
        list,
        mesh,
        packed,
        texture_width,
        atlas_selector,
        MeshProfile {
            gse075: true,
            ..MeshProfile::default()
        },
    )
    .map(|_| ())
}

fn check_mesh(
    gpu: &Gpu,
    list: &[u8],
    mesh: &[u8],
    packed: &[u8],
    texture_width: u32,
    atlas_selector: f32,
    profile: MeshProfile,
) -> Result<Vec<u32>, String> {
    let points = list.len() / size_of::<u32>();
    let point_limit = if profile.gs8541 {
        GS8541_MAX_ORDERED_POINTS as usize
    } else {
        MAX_POINTS
    };
    let packed_limit = if profile.dual_atlas {
        MAX_DUAL_ATLAS_PACKED_BYTES
    } else if profile.gs8541 {
        GS8541_MAX_PACKED_BYTES as usize
    } else {
        MAX_PACKED_BYTES
    };
    if !(1..=point_limit).contains(&points)
        || !list.len().is_multiple_of(size_of::<u32>())
        || !(12..=MAX_CAPTURE_BYTES).contains(&mesh.len())
        || !(128..=packed_limit).contains(&packed.len())
        || !packed.len().is_multiple_of(16)
        || (!profile.gs5dee && !(1..=4096).contains(&texture_width))
    {
        return Err("ordered world inputs exceed the native mesh proof bounds".into());
    }

    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL.get_or_init(compile).as_ref().map_err(Clone::clone)?;
    let mut ordered = gpu.alloc(list.len() as u64)?;
    let mut mesh_buffer = gpu.alloc(mesh.len() as u64)?;
    let mut packed_buffer = gpu.alloc(packed.len() as u64)?;
    let result_words = points
        * if profile.transform_count.is_some() {
            2
        } else {
            1
        };
    let mut result = gpu.alloc((result_words * size_of::<u32>()) as u64)?;
    ordered.write(0, list);
    mesh_buffer.write(0, mesh);
    packed_buffer.write(0, packed);
    result.dwords()[..result_words].fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[
            ("mesh", mesh_buffer.va),
            ("packed", packed_buffer.va),
            ("ordered", ordered.va),
            ("result", result.va),
        ],
        &[
            ("mesh_bytes", mesh.len() as u32),
            ("packed_bytes", packed.len() as u32),
            ("points", points as u32),
            ("texture_width", texture_width),
            ("atlas_selector", atlas_selector.to_bits()),
            (
                "transform_count",
                profile.transform_count.map_or(0, NonZeroU32::get),
            ),
            ("decal_uv_streams", profile.decal_uv_streams),
            ("secondary_image", u32::from(profile.secondary_image)),
            ("dual_atlas", u32::from(profile.dual_atlas)),
            ("eaf9", u32::from(profile.eaf9)),
            ("gs5dee", u32::from(profile.gs5dee)),
            ("gse075", u32::from(profile.gse075)),
        ],
    )?;
    gpu.launch(
        kernel,
        &args,
        [1, 1, 1],
        [points as u32, 1, 1],
        &[&mesh_buffer, &packed_buffer, &ordered, &result],
    )?;
    for (point, &status) in result.dwords()[..points].iter().enumerate() {
        let error = match status {
            20 => "packed stream 5 exceeds its backing",
            0 => continue,
            1 => "retired list refers to an unallocated mesh cluster",
            2 => "mesh section table exceeds its backing",
            3 => "mesh cluster exceeds its primitive table",
            4 => "triangle addresses an unallocated cluster vertex",
            5 => "aligned U16 vertex index read exceeds the mesh",
            6 => "packed attribute or quantization differs from the verified shape",
            7 => "packed material sample exceeds the verified 1D atlas",
            8..=13 => {
                let slot = if status == 13 { 12 } else { status - 8 };
                return Err(format!(
                    "ordered world mesh packed stream {slot} exceeds its backing (point {point})",
                ));
            }
            14 => "retired list transform row exceeds its V#",
            15 => "packed additional UV contains a nonfinite coordinate",
            16 => "secondary image requires the verified constant RG8 stream",
            17 => "packed third UV stream exceeds its backing",
            18 => "packed R10G10B10A2 stream exceeds its backing",
            19 => "packed material sample exceeds the verified 1D atlas next row",
            _ => "native kernel did not prove the mesh cluster",
        };
        return Err(format!("ordered world mesh {error} (point {point})"));
    }
    let mut rows = result.dwords()[points..result_words].to_vec();
    if let Some(count) = profile.transform_count {
        if rows.iter().any(|&row| row >= count.get()) {
            return Err("native ordered world proof returned an invalid transform row".into());
        }
        rows.sort_unstable();
        rows.dedup();
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    #[test]
    fn compiles_the_world_ordered_mesh_proof() {
        assert!(!super::compile().unwrap().code.is_empty());
    }
}
