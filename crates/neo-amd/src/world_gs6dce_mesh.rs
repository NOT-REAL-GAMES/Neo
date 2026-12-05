//! Radeon input closure for original GS6DCE selector-zero draws.

use crate::{
    image_run::pack_named,
    isel,
    kernel::{Gpu, Kernel},
};
use amd_direct::guest_world_mrt::Gs9302Object;
use std::sync::OnceLock;

const SOURCE: &str = include_str!("world_gs6dce_mesh.neo");
const JOINT_WORDS: usize = 4096 / u32::BITS as usize;
const GUARD: u32 = 0xdead_beef;

fn compile(name: &str) -> Result<Kernel, String> {
    let p = neo_lang::parse(SOURCE).map_err(|err| err.to_string())?;
    let k = p
        .kernels
        .iter()
        .find(|entry| entry.name == name)
        .ok_or("missing GS6DCE proof")?;
    let ir = neo_lang::ir::lower_kernel(SOURCE, k).map_err(|err| err.to_string())?;
    isel::compile(&ir)
}

fn remap_kernel() -> Result<&'static Kernel, String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    KERNEL
        .get_or_init(|| compile("gs6dce_remap_count"))
        .as_ref()
        .map_err(Clone::clone)
}

fn mesh_kernel() -> Result<&'static Kernel, String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    KERNEL
        .get_or_init(|| compile("gs6dce_mesh"))
        .as_ref()
        .map_err(Clone::clone)
}

fn check_shapes(mesh: &[u8], points: u32) -> Result<(), String> {
    if !(1..=128).contains(&points)
        || !(28..=0x20_000).contains(&mesh.len())
        || !mesh.len().is_multiple_of(4)
    {
        return Err("GS6DCE mesh or point count exceeds proof bounds".into());
    }
    Ok(())
}

pub fn remap_count(gpu: &Gpu, mesh: &[u8], points: u32, records: u32) -> Result<u32, String> {
    check_shapes(mesh, points)?;
    let kernel = remap_kernel()?;
    let mut input = gpu.alloc(mesh.len() as u64)?;
    let mut result = gpu.alloc(8)?;
    input.write(0, mesh);
    result.dwords()[..2].copy_from_slice(&[0, GUARD]);
    let args = pack_named(
        kernel,
        &[("mesh", input.va), ("result", result.va)],
        &[
            ("mesh_bytes", mesh.len() as u32),
            ("points", points),
            ("remap_records", records),
        ],
    )?;
    gpu.launch(kernel, &args, [1, 1, 1], [1, 1, 1], &[&input, &result])?;
    let output = result.dwords();
    if output[1] != GUARD || !(1..=records.min(points)).contains(&output[0]) {
        return Err("GS6DCE remap prefix exceeds its original table".into());
    }
    Ok(output[0])
}

/// Returns only sparse pose rows proven from the original packed and mesh snapshots.
#[allow(clippy::too_many_arguments)]
pub fn check(
    gpu: &Gpu,
    mesh: &[u8],
    packed: &[u8],
    points: u32,
    atlas_width: u32,
    objects: &[Gs9302Object],
    defaults: [u32; 2],
    palette_count: u32,
    previous: bool,
) -> Result<Vec<u32>, String> {
    check_shapes(mesh, points)?;
    if !(128..=0x20_000).contains(&packed.len())
        || !packed.len().is_multiple_of(16)
        || !(1..=points as usize).contains(&objects.len())
        || !(1..=4096).contains(&atlas_width)
        || palette_count == 0
    {
        return Err("GS6DCE packed, object or texture span exceeds proof bounds".into());
    }
    let kernel = mesh_kernel()?;
    let mut raw_mesh = gpu.alloc(mesh.len() as u64)?;
    let mut raw_packed = gpu.alloc(packed.len() as u64)?;
    let mut raw_objects = gpu.alloc((objects.len() * 12) as u64)?;
    raw_mesh.write(0, mesh);
    raw_packed.write(0, packed);
    for (source, row) in objects.iter().zip(raw_objects.dwords().chunks_exact_mut(3)) {
        row.copy_from_slice(&[
            source.atlas_attributes,
            source.pose_bases[0],
            source.pose_bases[1],
        ]);
    }
    let status_count = points as usize;
    let joint_count = objects.len() * JOINT_WORDS;
    let bases_end = joint_count + objects.len() * 2;
    let mut status = gpu.alloc(((status_count + 1) * 4) as u64)?;
    let mut joints = gpu.alloc(((bases_end + 1) * 4) as u64)?;
    status.dwords()[..status_count].fill(u32::MAX);
    status.dwords()[status_count] = GUARD;
    joints.dwords()[..joint_count].fill(0);
    joints.dwords()[joint_count..bases_end].fill(u32::MAX);
    joints.dwords()[bases_end] = GUARD;
    let args = pack_named(
        kernel,
        &[
            ("mesh", raw_mesh.va),
            ("packed", raw_packed.va),
            ("objects", raw_objects.va),
            ("status", status.va),
            ("seen_joints", joints.va),
        ],
        &[
            ("mesh_bytes", mesh.len() as u32),
            ("packed_bytes", packed.len() as u32),
            ("points", points),
            ("object_count", objects.len() as u32),
            ("atlas_width", atlas_width),
            ("palette_count", palette_count),
            ("current_default", defaults[0]),
            ("previous_default", defaults[1]),
            ("previous", u32::from(previous)),
        ],
    )?;
    gpu.launch(
        kernel,
        &args,
        [1, 1, 1],
        [points, 1, 1],
        &[&raw_mesh, &raw_packed, &raw_objects, &status, &joints],
    )?;
    let status = status.dwords();
    let joints = joints.dwords();
    if status[status_count] != GUARD || joints[bases_end] != GUARD {
        return Err("GS6DCE proof modified its output guard".into());
    }
    for (point, &code) in status[..status_count].iter().enumerate() {
        if code != 0 {
            return Err(format!(
                "GS6DCE mesh proof failed with status {code} at point {point}"
            ));
        }
    }
    let mut rows = Vec::new();

    let masks = joints[..joint_count].chunks_exact(JOINT_WORDS);
    let selected_bases = joints[joint_count..bases_end].chunks_exact(2);
    for (mask, bases) in masks.zip(selected_bases) {
        if bases[0] >= palette_count
            || (previous && bases[1] >= palette_count)
            || (!previous && bases[1] != u32::MAX)
        {
            return Err("GS6DCE GPU reported an invalid pose base".into());
        }
        for (part, &word) in mask.iter().enumerate() {
            let mut remaining = word;
            while remaining != 0 {
                let joint = part as u32 * u32::BITS + remaining.trailing_zeros();
                remaining &= remaining - 1;
                for &base in &bases[..if previous { 2 } else { 1 }] {
                    rows.push(
                        base.checked_add(joint)
                            .filter(|&row| row < palette_count)
                            .ok_or("GS6DCE GPU reported an invalid pose row")?,
                    );
                }
            }
        }
    }
    rows.sort_unstable();
    rows.dedup();
    if rows.is_empty() {
        return Err("GS6DCE GPU reported no reached pose rows".into());
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    #[test]
    fn selector_and_mesh_kernels_compile() {
        super::remap_kernel().unwrap();
        super::mesh_kernel().unwrap();
    }
}
