//! Radeon table selection for the authenticated DD03 and GS907E draws with PSC94D.

use crate::{
    image_run::pack_named,
    isel,
    kernel::{Gpu, Kernel},
};
use amd_direct::guest_world_mrt::{
    AceGroupedMeshInput, AceGroupedProfile, AceGroupedRow, AceGroupedSelection,
    Gs907eMeshSelection, ace_grouped_profile, gs907e_mesh_window,
};
use std::sync::OnceLock;

const SOURCE: &str = include_str!("c94d_grouped.neo");
const UNWRITTEN: u32 = u32::MAX;
const MESH_VERTICES: usize = 64;
const MESH_BYTES: usize = 288;
const PACKED_BYTES: usize = 0x360;
const MAX_OBJECT_IDS: usize = 129;
const MAX_MATERIAL_WORDS: usize = 327680;
const MAX_TEXTURE_RECORDS: u32 = 131072;

fn compile(name: &str) -> Result<Kernel, String> {
    let program = neo_lang::parse(SOURCE).map_err(|error| error.to_string())?;
    let entry = program
        .kernels
        .iter()
        .find(|kernel| kernel.name == name)
        .ok_or_else(|| format!("missing C94D Radeon proof {name}"))?;
    let ir = neo_lang::ir::lower_kernel(SOURCE, entry).map_err(|error| error.to_string())?;
    isel::compile(&ir)
}

fn checked_mesh_windows(input: &AceGroupedMeshInput<'_>) -> Result<u32, String> {
    if input.mesh.len() != MESH_BYTES
        || input.packed.len() != PACKED_BYTES
        || !input.remap.len().is_multiple_of(4)
        || !input.instances.len().is_multiple_of(16)
    {
        return Err("C94D Radeon mesh proof received unsupported backing windows".into());
    }
    u32::try_from(input.instances.len() / 16)
        .map_err(|_| "C94D Radeon mesh proof received unsupported instance extent".into())
}

fn checked_mesh_profile(input: &AceGroupedMeshInput<'_>) -> Result<AceGroupedProfile, String> {
    let instance_records = checked_mesh_windows(input)?;
    let profile = ace_grouped_profile(input.points, input.tag)
        .ok_or("C94D Radeon mesh proof received unsupported point count or group tag")?;
    let min_prefix = profile.remap_prefix_records(input.remap_records, instance_records)? as usize;
    if !(min_prefix..=input.remap_records as usize).contains(&(input.remap.len() / 4)) {
        return Err("C94D Radeon mesh proof needs the complete reached remap prefix".into());
    }
    Ok(profile)
}

fn check_907e_windows(input: &AceGroupedMeshInput<'_>) -> Result<u32, String> {
    let instances = checked_mesh_windows(input)?;
    let (items, records) = gs907e_mesh_window(input.points, input.tag, input.remap_records, instances)
        .ok_or("GS907E tag and V# counts differ from the measured remap windows")?;
    if input.remap.len() != records as usize * 4 {
        return Err("GS907E needs its complete ordered remap prefix".into());
    }
    Ok(items)
}

/// Checks the reachable grouped primitive, packed vertex, remap and instance
/// data. Only the completed immutable snapshots for the same draw may be used.
/// Returns the unique candidate PARAM8 object IDs and normal rows.
pub fn check_mesh(
    gpu: &Gpu,
    input: AceGroupedMeshInput<'_>,
) -> Result<AceGroupedSelection, String> {
    let profile = checked_mesh_profile(&input)?;
    let items = profile.active_items();
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("c94d_grouped_mesh"))
        .as_ref()
        .map_err(Clone::clone)?;
    let lanes = items as usize * MESH_VERTICES;
    let output = run_mesh(gpu, &input, kernel, items, 3)?;
    let mut object_ids = Vec::with_capacity(lanes);
    let mut normal_rows = Vec::with_capacity(lanes);
    for (lane, row) in output.chunks_exact(3).enumerate() {
        if row[0] != 0 || row[1] > u32::from(u16::MAX) || row[2] >= 72 {
            return Err(mesh_error(lane, row[0]));
        }
        object_ids.push(row[1]);
        normal_rows.push(row[2]);
    }
    sort_unique(&mut object_ids);
    sort_unique(&mut normal_rows);
    Ok(AceGroupedSelection {
        object_ids,
        normal_rows,
    })
}

/// Proves the ordered GS907E remap and publishes the reached rows.
/// Inactive lanes read the fallback geometry and export the default PS ID.
pub fn check_mesh_907e(
    gpu: &Gpu,
    input: AceGroupedMeshInput<'_>,
) -> Result<Gs907eMeshSelection, String> {
    let items = check_907e_windows(&input)?;
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("c94d_907e_mesh"))
        .as_ref()
        .map_err(Clone::clone)?;
    let lanes = items as usize * MESH_VERTICES;
    let output = run_mesh(gpu, &input, kernel, items, 4)?;
    let mut selection = Gs907eMeshSelection {
        object_ids: Vec::with_capacity(lanes),
        active_object_ids: Vec::with_capacity(lanes),
        normal_rows: Vec::with_capacity(lanes),
        pixel_object_ids: Vec::with_capacity(lanes),
    };
    for (lane, row) in output.chunks_exact(4).enumerate() {
        if row[0] != 0 || row[1] > u32::from(u16::MAX) || row[2] >= 72 || row[3] > 1 {
            return Err(mesh_error(lane, row[0]));
        }
        selection.object_ids.push(row[1]);
        selection.normal_rows.push(row[2]);
        if row[3] == 1 {
            selection.active_object_ids.push(row[1]);
            selection.pixel_object_ids.push(row[1]);
        } else {
            selection.pixel_object_ids.push(0);
        }
    }
    sort_unique(&mut selection.object_ids);
    sort_unique(&mut selection.active_object_ids);
    sort_unique(&mut selection.normal_rows);
    sort_unique(&mut selection.pixel_object_ids);
    Ok(selection)
}

fn sort_unique(rows: &mut Vec<u32>) {
    rows.sort_unstable();
    rows.dedup();
}

fn mesh_error(lane: usize, status: u32) -> String {
    let reason = match status {
        1 => "tag, mesh controls or packed stream profile",
        2 => "primitive index exceeds vertex count",
        3 => "packed vertex fetch exceeds the view",
        4 => "remap or selected instance exceeds its table",
        _ => "proof result missing or invalid",
    };
    format!("C94D Radeon mesh proof rejected lane {lane}: {reason}")
}

fn run_mesh(
    gpu: &Gpu,
    input: &AceGroupedMeshInput<'_>,
    kernel: &Kernel,
    items: u32,
    row_words: usize,
) -> Result<Vec<u32>, String> {
    let mut mesh = gpu.alloc(input.mesh.len() as u64)?;
    let mut packed = gpu.alloc(input.packed.len() as u64)?;
    let mut remap = gpu.alloc(input.remap.len() as u64)?;
    let mut instances = gpu.alloc(input.instances.len() as u64)?;
    mesh.write(0, input.mesh);
    packed.write(0, input.packed);
    remap.write(0, input.remap);
    instances.write(0, input.instances);

    let result_words = row_words * items as usize * MESH_VERTICES;
    let guard_end = result_words + row_words;
    let mut result = gpu.alloc((guard_end * 4) as u64)?;
    result.dwords()[..guard_end].fill(UNWRITTEN);
    let args = pack_named(
        kernel,
        &[
            ("mesh", mesh.va),
            ("packed", packed.va),
            ("remap", remap.va),
            ("instances", instances.va),
            ("result", result.va),
        ],
        &[
            ("tag", input.tag),
            ("points", input.points),
            ("packed_bytes", input.packed.len() as u32),
            ("remap_records", input.remap_records),
            ("remap_snapshot_records", (input.remap.len() / 4) as u32),
            ("instance_records", (input.instances.len() / 16) as u32),
        ],
    )?;
    gpu.launch(
        kernel,
        &args,
        [items, 1, 1],
        [MESH_VERTICES as u32, 1, 1],
        &[&mesh, &packed, &remap, &instances, &result],
    )?;
    let output = result.dwords();
    if output[result_words..guard_end]
        .iter()
        .any(|&word| word != UNWRITTEN)
    {
        return Err("C94D Radeon mesh proof modified its result guard".into());
    }
    Ok(output[..result_words].to_vec())
}

/// Returns the checked byte offset for an ordered tag or the index of a reached
/// V# record. Supply the original unmodified selector word and typed extent.
pub fn select_row(gpu: &Gpu, role: AceGroupedRow, word: u32, count: u32) -> Result<u32, String> {
    let (mode, name) = match role {
        AceGroupedRow::TagByteOffset => (0, "arena tag"),
        AceGroupedRow::MaterialParameter => (1, "material parameter"),
        AceGroupedRow::Entity => (2, "entity"),
        AceGroupedRow::Configuration => (3, "configuration"),
    };
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("c94d_grouped_row"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut result = gpu.alloc(3 * 4)?;
    result.dwords()[..3].fill(UNWRITTEN);
    let args = pack_named(
        kernel,
        &[("result", result.va)],
        &[("role", mode), ("word", word), ("count", count)],
    )?;
    gpu.launch(kernel, &args, [1, 1, 1], [1, 1, 1], &[&result])?;
    let output = result.dwords();
    let row = output[1];
    let valid = if mode == 0 {
        row.is_multiple_of(4) && row.checked_add(4).is_some_and(|end| end <= count)
    } else {
        row < count
    };
    if output[0] != 0 || output[2] != UNWRITTEN || !valid {
        return Err(format!(
            "C94D Radeon row proof rejected {name} within extent {count}"
        ));
    }
    Ok(row)
}

/// Resolves the three original texture slots for each supplied PARAM8 ID, in
/// matching order. The material bytes are the same immutable typed view that
/// will be bound for the retail PS.
pub fn select_materials(
    gpu: &Gpu,
    object_ids: &[u32],
    material_words: &[u8],
    texture_records: u32,
) -> Result<Vec<[u32; 3]>, String> {
    let material_records = material_words.len() / 4;
    if !(1..=MAX_OBJECT_IDS).contains(&object_ids.len())
        || !material_words.len().is_multiple_of(4)
        || !(3..=MAX_MATERIAL_WORDS).contains(&material_records)
        || !(1..=MAX_TEXTURE_RECORDS).contains(&texture_records)
    {
        return Err("C94D Radeon material proof received unsupported table extents".into());
    }
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("c94d_texture_slots"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut ids = gpu.alloc(std::mem::size_of_val(object_ids) as u64)?;
    ids.dwords()[..object_ids.len()].copy_from_slice(object_ids);
    let mut materials = gpu.alloc(material_words.len() as u64)?;
    materials.write(0, material_words);
    let result_words = object_ids.len() * 4;
    let mut result = gpu.alloc(((result_words + 4) * 4) as u64)?;
    result.dwords()[..result_words + 4].fill(UNWRITTEN);
    let args = pack_named(
        kernel,
        &[
            ("object_ids", ids.va),
            ("material", materials.va),
            ("result", result.va),
        ],
        &[
            ("object_count", object_ids.len() as u32),
            ("material_records", material_records as u32),
            ("texture_records", texture_records),
        ],
    )?;
    let object_count = object_ids.len() as u32;
    let block = object_count.min(64).next_multiple_of(32);
    gpu.launch(
        kernel,
        &args,
        [object_count.div_ceil(block), 1, 1],
        [block, 1, 1],
        &[&ids, &materials, &result],
    )?;
    let output = result.dwords();
    if output[result_words..result_words + 4] != [UNWRITTEN; 4] {
        return Err("C94D Radeon material proof modified its result guard".into());
    }
    output[..result_words]
        .chunks_exact(4)
        .zip(object_ids)
        .map(|(words, object)| {
            if words[0] == 0 && words[1..].iter().all(|&slot| slot < texture_records) {
                Ok([words[1], words[2], words[3]])
            } else {
                Err(format!(
                    "C94D Radeon material proof rejected object {object}"
                ))
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use amd_direct::isa::rdna2;

    #[test]
    fn partial_final_group_needs_only_the_active_items() {
        let remap = vec![0; 0x5f4c];
        let instances = vec![0; 0x1ff0 * 16];
        let mut input = AceGroupedMeshInput {
            points: 191,
            tag: 0x00be_ffff,
            mesh: &[0; MESH_BYTES],
            packed: &[0; PACKED_BYTES],
            remap: &remap[..0x5f40],
            remap_records: 0x1ff0,
            instances: &instances,
        };
        assert_eq!(checked_mesh_profile(&input).unwrap().active_items(), 381);
        input.remap = &remap;
        assert_eq!(checked_mesh_profile(&input).unwrap().active_items(), 381);
        input.tag = 0x00bf_ffff;
        assert!(checked_mesh_profile(&input).is_err());
        input.tag = 0x00be_ffff;
        input.remap = &remap[..0x5f3c];
        assert!(checked_mesh_profile(&input).is_err());
    }

    #[test]
    fn accepts_declared_partial_last_item_and_rejects_short_snapshot() {
        let profile = ace_grouped_profile(256, 0x00ff_ffff).unwrap();
        let instances = vec![0; 8169 * 16];
        let remap = vec![0; 8169 * 4];
        let mut input = AceGroupedMeshInput {
            points: 256,
            tag: 0x00ff_ffff,
            mesh: &[0; MESH_BYTES],
            packed: &[0; PACKED_BYTES],
            remap: &remap,
            remap_records: 8169,
            instances: &instances,
        };
        assert_eq!(checked_mesh_profile(&input).unwrap(), profile);
        input.remap = &remap[..remap.len() - 4];
        assert!(
            checked_mesh_profile(&input)
                .err()
                .unwrap()
                .contains("complete reached remap prefix")
        );
        input.remap_records = 8160;
        input.remap = &remap[..8160 * 4];
        assert!(
            checked_mesh_profile(&input)
                .err()
                .unwrap()
                .contains("fallback row")
        );
    }

    #[test]
    fn gs907e_requires_the_last_items_base_in_the_ordered_snapshot() {
        let mut input = AceGroupedMeshInput {
            points: 1,
            tag: 0x0001_7fff,
            mesh: &[0; MESH_BYTES],
            packed: &[0; PACKED_BYTES],
            remap: &[0; 17 * 4],
            remap_records: 17,
            instances: &[0; 17 * 16],
        };
        assert_eq!(check_907e_windows(&input), Ok(2));
        input.remap = &input.remap[..16 * 4];
        assert!(check_907e_windows(&input).is_err());
        input.tag = 0xffff;
        assert_eq!(check_907e_windows(&input), Ok(1));
        input.tag = 0x0001_7fff;
        input.remap_records = 16;
        input.instances = &input.instances[..16 * 16];
        assert!(check_907e_windows(&input).is_err());

        input.remap = &[0; 31 * 4];
        input.remap_records = 31;
        input.instances = &[0; 31 * 16];
        assert_eq!(check_907e_windows(&input), Ok(2));
        input.remap = &input.remap[..30 * 4];
        assert!(check_907e_windows(&input).is_err());

        input.remap = &[0; 32 * 4];
        input.remap_records = 64;
        input.instances = &[0; 64 * 16];
        assert_eq!(check_907e_windows(&input), Ok(2));

        input.tag = 0xffff;
        input.remap = &[0; 4];
        input.remap_records = 1;
        input.instances = &[0; 16];
        assert_eq!(check_907e_windows(&input), Ok(1));
        input.remap = &[];
        assert!(check_907e_windows(&input).is_err());
    }

    #[test]
    fn gs907e_checks_released_groups_and_large_remap_boundary() {
        let instances = vec![0; 8143 * 16];
        let remap = vec![0; 7760 * 4];
        let mut input = AceGroupedMeshInput {
            points: 243,
            tag: 0x00f2_ffff,
            mesh: &[0; MESH_BYTES],
            packed: &[0; PACKED_BYTES],
            remap: &remap,
            remap_records: 8143,
            instances: &instances,
        };
        assert_eq!(check_907e_windows(&input), Ok(485));
        input.remap = &remap[..4096];
        assert!(check_907e_windows(&input).is_err());
        input.remap = &remap[..7745 * 4];
        input.remap_records = 7745;
        input.instances = &instances[..7745 * 16];
        assert_eq!(check_907e_windows(&input), Ok(485));
        input.remap = &remap[..7744 * 4];
        input.remap_records = 7744;
        input.instances = &instances[..7744 * 16];
        assert!(check_907e_windows(&input).is_err());
        assert_eq!(gs907e_mesh_window(256, 0x00ff_ffff, 8182, 8182), Some((511, 8176)));
        assert_eq!(gs907e_mesh_window(200, 0x00c8_7fff, 8192, 8192), Some((400, 6400)));
        assert_eq!(gs907e_mesh_window(200, 0x00c8_7fff, 8193, 8193), None);
        assert_eq!(gs907e_mesh_window(242, input.tag, 8143, 8143), None);
        assert_eq!(gs907e_mesh_window(243, input.tag ^ 1, 8143, 8143), None);
        assert_eq!(gs907e_mesh_window(257, 0x0100_ffff, 8182, 8182), None);
        assert_eq!(gs907e_mesh_window(243, input.tag, 8143, 8142), None);
    }

    #[test]
    fn compiles_grouped_mesh_and_material_proofs() {
        for name in [
            "c94d_grouped_mesh",
            "c94d_907e_mesh",
            "c94d_grouped_row",
            "c94d_texture_slots",
        ] {
            let kernel = compile(name).unwrap();
            let native = rdna2::lower(&kernel.code).unwrap();
            rdna2::verify(&kernel.code, &native).unwrap();
            assert!(!native.code.is_empty());
            assert_eq!(native.pc_relocs, 0);
        }
    }
}
