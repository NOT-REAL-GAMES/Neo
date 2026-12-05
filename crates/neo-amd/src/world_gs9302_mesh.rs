//! Radeon validation for GS9302 standalone inline draws.

use crate::{
    image_run::pack_named,
    isel,
    kernel::{Gpu, Kernel},
};
use amd_direct::guest_world_mrt::{
    GS9302_MAX_INLINE_OBJECTS, GS9302_MAX_POSE_ROWS_PER_POINT, Gs9302Object,
};
use std::sync::OnceLock;

const SOURCE: &str = include_str!("world_gs9302_mesh.neo");

fn compile(name: &str) -> Result<Kernel, String> {
    let program = neo_lang::parse(SOURCE).map_err(|err| err.to_string())?;
    let entry = program
        .kernels
        .iter()
        .find(|kernel| kernel.name == name)
        .ok_or("missing GS9302 geometry proof")?;
    let ir = neo_lang::ir::lower_kernel(SOURCE, entry).map_err(|err| err.to_string())?;
    isel::compile(&ir)
}

/// Returns the scene tag offset, or the verified active object count when given its tag.
pub fn select_group(gpu: &Gpu, selector: u32, tag: Option<u32>) -> Result<u32, String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_gs9302_group_selector"))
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
        (1..=GS9302_MAX_INLINE_OBJECTS).contains(&value)
    } else {
        value <= 0x1fff_fffc && value.is_multiple_of(4)
    };
    if !valid {
        return Err("GS9302 requires a checked inline group of one to three objects".into());
    }
    Ok(value)
}

/// Proves the reached mesh clusters and atlas coordinates and returns the reached pose rows.
pub fn check(
    gpu: &Gpu,
    mesh: &[u8],
    packed: &[u8],
    points: u32,
    atlas_width: u32,
    objects: &[Gs9302Object],
    defaults: [u32; 2],
    palette_count: u32,
    grouped: bool,
) -> Result<Vec<u32>, String> {
    let max_items = if grouped { GS9302_MAX_INLINE_OBJECTS } else { 2 };
    if !(1..=max_items).contains(&points)
        || (points == 3 && (mesh.len(), packed.len()) != (0x90, 0x3c0))
        || objects.is_empty()
        || objects.len() > points as usize
        || (grouped && objects.len() != points as usize)
        || !(28..=0x20000).contains(&mesh.len())
        || !mesh.len().is_multiple_of(4)
        || !(128..=0x20000).contains(&packed.len())
        || !packed.len().is_multiple_of(16)
        || !(1..=4096).contains(&atlas_width)
        || palette_count == 0
    {
        return Err("GS9302 mesh, packed stream or atlas exceeds the Radeon proof bounds".into());
    }
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_gs9302_mesh"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut mesh_buffer = gpu.alloc(mesh.len() as u64)?;
    mesh_buffer.write(0, mesh);
    let mut packed_buffer = gpu.alloc(packed.len() as u64)?;
    packed_buffer.write(0, packed);
    let object_words: Vec<_> = objects
        .iter()
        .flat_map(|object| {
            [
                object.atlas_attributes,
                object.pose_bases[0],
                object.pose_bases[1],
            ]
        })
        .collect();
    let mut object_buffer = gpu.alloc(std::mem::size_of_val(object_words.as_slice()) as u64)?;
    object_buffer.dwords()[..object_words.len()].copy_from_slice(&object_words);
    const RESULT_STRIDE: usize = 2 + GS9302_MAX_POSE_ROWS_PER_POINT;
    const JOINT_MASK_WORDS: usize = 256 / u32::BITS as usize;
    let result_words = points as usize * RESULT_STRIDE;
    let seen_joints_start = result_words + 1;
    let seen_joints_end = seen_joints_start + points as usize * JOINT_MASK_WORDS;
    let mut result = gpu.alloc(((seen_joints_end + 1) * 4) as u64)?;
    result.dwords()[..=result_words].fill(u32::MAX);
    result.dwords()[seen_joints_start..seen_joints_end].fill(0);
    result.dwords()[seen_joints_end] = u32::MAX;
    let params = pack_named(
        kernel,
        &[
            ("mesh", mesh_buffer.va),
            ("packed", packed_buffer.va),
            ("objects", object_buffer.va),
            ("result", result.va),
            ("seen_joints", result.va + (seen_joints_start * 4) as u64),
        ],
        &[
            ("points", points),
            ("object_count", objects.len() as u32),
            ("mesh_bytes", mesh.len() as u32),
            ("packed_bytes", packed.len() as u32),
            ("atlas_width", atlas_width),
            ("current_default", defaults[0]),
            ("previous_default", defaults[1]),
            ("palette_count", palette_count),
            ("grouped", u32::from(grouped)),
        ],
    )?;
    gpu.launch(
        kernel,
        &params,
        [1, 1, 1],
        [points, 1, 1],
        &[&mesh_buffer, &packed_buffer, &object_buffer, &result],
    )?;
    let result = result.dwords();
    if result[result_words] != u32::MAX || result[seen_joints_end] != u32::MAX {
        return Err("GS9302 mesh proof modified its result guard".into());
    }
    let mut rows = Vec::new();
    for (point, result) in result[..result_words]
        .chunks_exact(RESULT_STRIDE)
        .enumerate()
    {
        if result[0] != 0 {
            let reason = match result[0] {
                1 => "mesh cluster count or primitive table extent",
                2 => "triangle range or local vertex index",
                3 => "mesh vertex index table extent",
                4 => "packed stream formats or constants",
                5 => "packed vertex stream stride or extent",
                6 => "atlas row or texel coordinate",
                8 => "current or previous pose row",
                u32::MAX => "proof result was not written",
                _ => "unrecognized proof status",
            };
            return Err(format!(
                "GS9302 reached a rejected resource ({reason}) at point {point}"
            ));
        }
        let row_count = result[1] as usize;
        if !(2..=GS9302_MAX_POSE_ROWS_PER_POINT).contains(&row_count)
            || !row_count.is_multiple_of(2)
        {
            return Err("GS9302 returned an invalid pose row count".into());
        }
        let (pose_rows, guard) = result[2..].split_at(row_count);
        if pose_rows.iter().any(|&row| row >= palette_count) {
            return Err("GS9302 returned a pose row outside the V#".into());
        }
        if guard.iter().any(|&word| word != u32::MAX) {
            return Err("GS9302 mesh proof wrote past its returned pose rows".into());
        }
        rows.extend_from_slice(pose_rows);
    }
    rows.sort_unstable();
    rows.dedup();
    Ok(rows)
}

#[cfg(test)]
mod tests {
    #[test]
    fn compiles_the_gs9302_proofs() {
        super::compile("world_gs9302_group_selector").unwrap();
        super::compile("world_gs9302_mesh").unwrap();
    }
}
