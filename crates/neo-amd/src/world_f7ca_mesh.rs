//! Radeon proofs for F7CA direct, inline, and indexed point launches.

use crate::{
    image_run::pack_named,
    isel,
    kernel::{Gpu, Kernel},
};
use std::sync::OnceLock;

const SOURCE: &str = include_str!("world_f7ca_mesh.neo");
const MAX_TAG_OFFSET: u32 = 0x1fff_fffc;
const COMPACT_RECORDS: u32 = 1 << 18;

fn compile(name: &str) -> Result<Kernel, String> {
    let program = neo_lang::parse(SOURCE).map_err(|err| err.to_string())?;
    let entry = program
        .kernels
        .iter()
        .find(|kernel| kernel.name == name)
        .ok_or("missing F7CA geometry proof")?;
    let ir = neo_lang::ir::lower_kernel(SOURCE, entry).map_err(|err| err.to_string())?;
    isel::compile(&ir)
}

/// Returns the original tag offset, or the verified inline object count with the tag present.
pub fn select_group(gpu: &Gpu, selector: u32, control: Option<u32>) -> Result<u32, String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_f7ca_group_selector"))
        .as_ref()
        .map_err(Clone::clone)?;
    let value = select_group_value(gpu, kernel, selector, control)?;
    let valid = if control.is_some() {
        (1..=2).contains(&value)
    } else {
        value <= MAX_TAG_OFFSET && value.is_multiple_of(4)
    };
    if !valid {
        return Err("F7CA requires the checked grouped selector and inline mesh tag".into());
    }
    Ok(value)
}

/// Returns the tag byte offset, or the compact-list DWORD index with its tag present.
pub fn select_indexed_group(gpu: &Gpu, selector: u32, control: Option<u32>) -> Result<u32, String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_f7ca_indexed_selector"))
        .as_ref()
        .map_err(Clone::clone)?;
    let value = select_group_value(gpu, kernel, selector, control)?;
    let valid = if control.is_some() {
        value < COMPACT_RECORDS && value.is_multiple_of(16)
    } else {
        value <= MAX_TAG_OFFSET && value.is_multiple_of(4)
    };
    if !valid {
        return Err(
            "F7CA requires the checked shift-zero selector and compact allocation tag".into(),
        );
    }
    Ok(value)
}

/// Returns the tag byte offset or the first compact DWORD of a single folded GS93F3 item.
pub fn select_folded_group(gpu: &Gpu, selector: u32, control: Option<u32>) -> Result<u32, String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_93f3_folded_selector"))
        .as_ref()
        .map_err(Clone::clone)?;
    let value = select_group_value(gpu, kernel, selector, control)?;
    let valid = if control.is_some() {
        value < COMPACT_RECORDS && value.is_multiple_of(16)
    } else {
        value <= MAX_TAG_OFFSET && value.is_multiple_of(4)
    };
    if !valid {
        return Err("GS93F3 requires one folded compact allocation".into());
    }
    Ok(value)
}

/// Checks the folded list of eight GS93F3 members visited by two NGG points.
pub fn select_93f3_folded8_group(
    gpu: &Gpu,
    selector: u32,
    control: Option<u32>,
) -> Result<u32, String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_93f3_folded8_selector"))
        .as_ref()
        .map_err(Clone::clone)?;
    let value = select_group_value(gpu, kernel, selector, control)?;
    let valid = if control.is_some() {
        value <= COMPACT_RECORDS - 8 && value.is_multiple_of(16)
    } else {
        value <= MAX_TAG_OFFSET && value.is_multiple_of(4)
    };
    if !valid {
        return Err("GS93F3 requires its checked eight-member folded allocation".into());
    }
    Ok(value)
}

/// Checks the shift-two compact selector and allocation used by GS74DF.
pub fn select_74df_folded_group(
    gpu: &Gpu,
    selector: u32,
    control: Option<u32>,
) -> Result<u32, String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_74df_folded_selector"))
        .as_ref()
        .map_err(Clone::clone)?;
    let value = select_group_value(gpu, kernel, selector, control)?;
    let valid = if control.is_some() {
        value < COMPACT_RECORDS && value.is_multiple_of(16)
    } else {
        value <= MAX_TAG_OFFSET && value.is_multiple_of(4)
    };
    if !valid {
        return Err("GS74DF requires its checked shift-two folded members".into());
    }
    Ok(value)
}

pub(crate) fn select_group_value(
    gpu: &Gpu,
    kernel: &Kernel,
    selector: u32,
    control: Option<u32>,
) -> Result<u32, String> {
    let mut result = gpu.alloc(4)?;
    result.dwords()[0] = u32::MAX;
    let params = pack_named(
        kernel,
        &[("result", result.va)],
        &[
            ("selector", selector),
            ("control", control.unwrap_or_default()),
            ("check_control", u32::from(control.is_some())),
        ],
    )?;
    gpu.launch(kernel, &params, [1, 1, 1], [1, 1, 1], &[&result])?;
    Ok(result.dwords()[0])
}

/// Selects the original cluster index and object remap record from a retired compact DWORD.
pub fn select_indexed_token(
    gpu: &Gpu,
    token: u32,
    mesh_header: u32,
    remap_count: u32,
) -> Result<[u32; 2], String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_f7ca_indexed_token"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut result = gpu.alloc(8)?;
    result.dwords()[..2].fill(u32::MAX);
    let params = pack_named(
        kernel,
        &[("result", result.va)],
        &[
            ("token", token),
            ("mesh_header", mesh_header),
            ("remap_count", remap_count),
        ],
    )?;
    gpu.launch(kernel, &params, [1, 1, 1], [1, 1, 1], &[&result])?;
    let [cluster, remap] = result.dwords()[..2].try_into().unwrap();
    if cluster > u32::from(u16::MAX) || remap >= remap_count || remap >= 0x8000 {
        return Err("F7CA compact entry rejected its cluster or object remap index".into());
    }
    Ok([cluster, remap])
}

pub fn check(
    gpu: &Gpu,
    mesh: &[u8],
    packed: &[u8],
    points: u32,
    atlas_width: u32,
    attributes: &[u32],
) -> Result<(), String> {
    check_profile(
        gpu,
        mesh,
        packed,
        atlas_width,
        attributes,
        MeshMode::Direct(points),
    )
}

pub fn check_grouped(
    gpu: &Gpu,
    mesh: &[u8],
    packed: &[u8],
    points: u32,
    atlas_width: u32,
    attributes: &[u32],
) -> Result<(), String> {
    check_profile(
        gpu,
        mesh,
        packed,
        atlas_width,
        attributes,
        MeshMode::Inline(points),
    )
}

/// Checks the reached cluster and the atlas coordinates for one indexed point.
pub fn check_indexed(
    gpu: &Gpu,
    mesh: &[u8],
    packed: &[u8],
    atlas_width: u32,
    atlas_attribute: u32,
    token: u32,
) -> Result<(), String> {
    check_profile(
        gpu,
        mesh,
        packed,
        atlas_width,
        &[atlas_attribute],
        MeshMode::Indexed(token),
    )
}

/// Checks the one cluster used by the shift-one shader before and after compaction.
pub fn check_folded_indexed(
    gpu: &Gpu,
    mesh: &[u8],
    packed: &[u8],
    atlas_width: u32,
    atlas_attribute: u32,
    token: u32,
) -> Result<(), String> {
    check_profile(
        gpu,
        mesh,
        packed,
        atlas_width,
        &[atlas_attribute],
        MeshMode::FoldedIndexed(token),
    )
}

/// Proves one member of the GS93F3 list and bounds four members in one NGG point.
pub fn check_93f3_fold8_indexed(
    gpu: &Gpu,
    mesh: &[u8],
    packed: &[u8],
    atlas_width: u32,
    atlas_attribute: u32,
    token: u32,
) -> Result<(), String> {
    check_profile(
        gpu,
        mesh,
        packed,
        atlas_width,
        &[atlas_attribute],
        MeshMode::Fold8Indexed93f3(token),
    )
}

/// Proves the original GS74DF one-cluster packed streams and atlas coordinates.
pub fn check_74df_folded_indexed(
    gpu: &Gpu,
    mesh: &[u8],
    packed: &[u8],
    atlas_width: u32,
    atlas_attribute: u32,
    token: u32,
) -> Result<(), String> {
    if mesh.len() != 0x80 || packed.len() != 0x2c0 {
        return Err("GS74DF mesh proof requires the captured 0x80 and 0x2c0 extents".into());
    }
    check_profile(
        gpu,
        mesh,
        packed,
        atlas_width,
        &[atlas_attribute],
        MeshMode::Folded74df(token),
    )
}

/// Proves the mesh and atlas fetches of one member of a three-item Fold block.
pub fn check_74df_fold3_indexed(
    gpu: &Gpu,
    mesh: &[u8],
    packed: &[u8],
    atlas_width: u32,
    atlas_attribute: u32,
    token: u32,
) -> Result<(), String> {
    check_profile(
        gpu,
        mesh,
        packed,
        atlas_width,
        &[atlas_attribute],
        MeshMode::Fold3Indexed74df(token),
    )
}

enum MeshMode {
    Direct(u32),
    Inline(u32),
    Indexed(u32),
    FoldedIndexed(u32),
    Fold8Indexed93f3(u32),
    Folded74df(u32),
    Fold3Indexed74df(u32),
}

fn check_profile(
    gpu: &Gpu,
    mesh: &[u8],
    packed: &[u8],
    atlas_width: u32,
    attributes: &[u32],
    mode: MeshMode,
) -> Result<(), String> {
    let (points, grouped, indexed, token) = match mode {
        MeshMode::Direct(points) => (points, 0, false, 0),
        MeshMode::Inline(points) => (points, 1, false, 0),
        MeshMode::Indexed(token) => (1, 0, true, token),
        MeshMode::FoldedIndexed(token) => (1, 1, true, token),
        MeshMode::Fold8Indexed93f3(token) => (1, 4, true, token),
        MeshMode::Folded74df(token) => (1, 2, true, token),
        MeshMode::Fold3Indexed74df(token) => (1, 3, true, token),
    };
    if !(1..=128).contains(&points)
        || (grouped != 0 && (points > 2 || attributes.len() != points as usize))
        || !(attributes.len() == 1
            || (attributes.len() == 2 && points.is_multiple_of(2)))
        || !(12..=0x20000).contains(&mesh.len())
        || !mesh.len().is_multiple_of(4)
        || !(128..=0x90000).contains(&packed.len())
        || !packed.len().is_multiple_of(16)
        || !(1..=4096).contains(&atlas_width)
    {
        return Err("F7CA mesh, packed stream or atlas exceeds the Radeon proof bounds".into());
    }
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_f7ca_mesh"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut mesh_buffer = gpu.alloc(mesh.len() as u64)?;
    mesh_buffer.write(0, &mesh);
    let mut packed_buffer = gpu.alloc(packed.len() as u64)?;
    packed_buffer.write(0, &packed);
    let mut result = gpu.alloc(u64::from(points) * 4)?;
    result.dwords()[..points as usize].fill(u32::MAX);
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
            ("points", points),
            ("atlas_width", atlas_width),
            ("object_count", attributes.len() as u32),
            ("object_attributes_0", attributes[0]),
            (
                "object_attributes_1",
                attributes.get(1).copied().unwrap_or_default(),
            ),
            ("grouped", grouped),
            ("indexed", u32::from(indexed)),
            ("token", token),
        ],
    )?;
    gpu.launch(
        kernel,
        &params,
        [1, 1, 1],
        [points, 1, 1],
        &[&mesh_buffer, &packed_buffer, &result],
    )?;
    let statuses = &result.dwords()[..points as usize];
    if let Some((lane, &status)) = statuses
        .iter()
        .enumerate()
        .find(|(_, status)| **status != 0)
    {
        let reason = match status {
            1 => "mesh cluster count or primitive table extent",
            2 => "triangle range or local vertex index",
            3 => "mesh vertex index table extent",
            4 => "packed stream formats or constants",
            5 => "packed vertex stream stride or extent",
            6 => "atlas row or texel coordinate",
            u32::MAX => "proof result was not written",
            _ => "unrecognized proof status",
        };
        return Err(format!(
            "F7CA reached a rejected resource at lane {lane}, status {status:#x} ({reason})"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn compiles_the_f7ca_proofs() {
        super::compile("world_f7ca_group_selector").unwrap();
        super::compile("world_f7ca_indexed_selector").unwrap();
        super::compile("world_93f3_folded_selector").unwrap();
        super::compile("world_93f3_folded8_selector").unwrap();
        super::compile("world_74df_folded_selector").unwrap();
        super::compile("world_f7ca_indexed_token").unwrap();
        super::compile("world_f7ca_mesh").unwrap();
    }
}
