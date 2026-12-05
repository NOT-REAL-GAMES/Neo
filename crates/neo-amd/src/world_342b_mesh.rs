//! Ordered mesh and external stream proofs for the authenticated external-stream geometry shaders.

use crate::image_run::pack_named;
use crate::kernel::{Gpu, Kernel};
use std::{ops::Range, sync::OnceLock};

const SOURCE: &str = include_str!("world_342b_mesh.neo");
const MAX_POINTS: usize = 128;
const MAX_MESH_BYTES: usize = 0x20000;
const MAX_PACKED_BYTES: usize = 0x90000;
const RESULT_WORDS: usize = 5;

#[derive(Clone, Copy)]
pub struct Snapshot<'a> {
    pub guest_va: u64,
    pub bytes: &'a [u8],
}

pub struct ExternalSelection {
    pub scene_offset: u32,
    pub header_offset: u32,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ExternalWindows {
    pub primary: Range<u32>,
    pub secondary: Range<u32>,
}

#[derive(Clone, Copy)]
#[repr(u32)]
enum Profile {
    Gs342b = 0,
    Gs7Aae = 1,
    Gs3Ff2 = 2,
    GsBb19 = 3,
}

impl Profile {
    fn name(self) -> &'static str {
        match self {
            Self::Gs342b => "GS342B",
            Self::Gs7Aae => "GS7AAE",
            Self::Gs3Ff2 => "GS3FF2",
            Self::GsBb19 => "GSBB19",
        }
    }

    fn packed_slots(self) -> &'static [u32] {
        match self {
            Self::Gs342b => &[0, 1, 3, 12],
            Self::Gs7Aae => &[0, 1, 2, 3, 4, 12, 13, 14, 15, 18],
            Self::Gs3Ff2 => &[0, 1, 3, 13],
            Self::GsBb19 => &[0, 1, 3, 4, 12, 14, 15],
        }
    }
}

fn compile(name: &str) -> Result<Kernel, String> {
    let program = neo_lang::parse(SOURCE).map_err(|error| error.to_string())?;
    let entry = program
        .kernels
        .iter()
        .find(|kernel| kernel.name == name)
        .ok_or("missing GS342B proof kernel")?;
    let ir = neo_lang::ir::lower_kernel(SOURCE, entry).map_err(|error| error.to_string())?;
    crate::isel::compile(&ir)
}

/// Selects the scene V# and header DWORD from the original local control.
pub fn select_external(gpu: &Gpu, control: [u8; 4]) -> Result<ExternalSelection, String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_342b_select_external"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut result = gpu.alloc(8)?;
    result.dwords()[..2].fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[("result", result.va)],
        &[("control", u32::from_le_bytes(control))],
    )?;
    gpu.launch(kernel, &args, [1, 1, 1], [1, 1, 1], &[&result])?;
    let [scene_offset, header_offset] = result.dwords()[..2] else {
        unreachable!()
    };
    if !matches!(scene_offset, 0x210 | 0x540)
        || header_offset > 0x0fff_fff0
        || !header_offset.is_multiple_of(16)
    {
        return Err("GS342B native external selector returned invalid output".into());
    }
    Ok(ExternalSelection {
        scene_offset,
        header_offset,
    })
}

/// Proves the exact retired list, mesh and packed snapshots and derives the
/// two external byte windows reached by each point. The caller retains these
/// snapshots and supplies the V# and header selected by `select_external`.
/// This proves a superset of secondary accesses when a primary record is all ones.
#[allow(clippy::too_many_arguments)]
pub fn check(
    gpu: &Gpu,
    ordered: Snapshot<'_>,
    mesh: Snapshot<'_>,
    packed: Snapshot<'_>,
    control: [u8; 4],
    external_slot: u32,
    external_descriptor: [u32; 4],
    external_header: Snapshot<'_>,
) -> Result<Vec<ExternalWindows>, String> {
    check_profile(
        gpu,
        ordered,
        mesh,
        packed,
        control,
        external_slot,
        external_descriptor,
        external_header,
        Profile::Gs342b,
    )
}

/// Proves the same external vertex addressing and the additional streams used by GS7AAE.
#[allow(clippy::too_many_arguments)]
pub fn check_7aae(
    gpu: &Gpu,
    ordered: Snapshot<'_>,
    mesh: Snapshot<'_>,
    packed: Snapshot<'_>,
    control: [u8; 4],
    external_slot: u32,
    external_descriptor: [u32; 4],
    external_header: Snapshot<'_>,
) -> Result<Vec<ExternalWindows>, String> {
    check_profile(
        gpu,
        ordered,
        mesh,
        packed,
        control,
        external_slot,
        external_descriptor,
        external_header,
        Profile::Gs7Aae,
    )
}

/// Proves GS3FF2 external vertex addressing and its four packed streams.
#[allow(clippy::too_many_arguments)]
pub fn check_3ff2(
    gpu: &Gpu,
    ordered: Snapshot<'_>,
    mesh: Snapshot<'_>,
    packed: Snapshot<'_>,
    control: [u8; 4],
    external_slot: u32,
    external_descriptor: [u32; 4],
    external_header: Snapshot<'_>,
) -> Result<Vec<ExternalWindows>, String> {
    check_profile(
        gpu,
        ordered,
        mesh,
        packed,
        control,
        external_slot,
        external_descriptor,
        external_header,
        Profile::Gs3Ff2,
    )
}

/// Proves BB19 external vertex addressing and its seven packed streams.
#[allow(clippy::too_many_arguments)]
pub fn check_bb19(
    gpu: &Gpu,
    ordered: Snapshot<'_>,
    mesh: Snapshot<'_>,
    packed: Snapshot<'_>,
    control: [u8; 4],
    external_slot: u32,
    external_descriptor: [u32; 4],
    external_header: Snapshot<'_>,
) -> Result<Vec<ExternalWindows>, String> {
    check_profile(
        gpu,
        ordered,
        mesh,
        packed,
        control,
        external_slot,
        external_descriptor,
        external_header,
        Profile::GsBb19,
    )
}

#[allow(clippy::too_many_arguments)]
fn check_profile(
    gpu: &Gpu,
    ordered: Snapshot<'_>,
    mesh: Snapshot<'_>,
    packed: Snapshot<'_>,
    control: [u8; 4],
    external_slot: u32,
    external_descriptor: [u32; 4],
    external_header: Snapshot<'_>,
    profile: Profile,
) -> Result<Vec<ExternalWindows>, String> {
    let shader = profile.name();
    let points = ordered.bytes.len() / size_of::<u32>();
    if !(1..=MAX_POINTS).contains(&points)
        || !ordered.bytes.len().is_multiple_of(4)
        || !(12..=MAX_MESH_BYTES).contains(&mesh.bytes.len())
        || !mesh.bytes.len().is_multiple_of(4)
        || !(128..=MAX_PACKED_BYTES).contains(&packed.bytes.len())
        || !packed.bytes.len().is_multiple_of(16)
    {
        return Err(format!(
            "{shader} mesh proof snapshots exceed their checked extents"
        ));
    }
    let header = u32::from_le_bytes(
        external_header
            .bytes
            .try_into()
            .map_err(|_| format!("{shader} external header must be one DWORD"))?,
    );

    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_342b_mesh"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut ordered_buffer = gpu.alloc(ordered.bytes.len() as u64)?;
    let mut mesh_buffer = gpu.alloc(mesh.bytes.len() as u64)?;
    let mut packed_buffer = gpu.alloc(packed.bytes.len() as u64)?;
    let mut metadata = gpu.alloc(15 * 4)?;
    let mut result = gpu.alloc((points * RESULT_WORDS * 4) as u64)?;
    ordered_buffer.write(0, ordered.bytes);
    mesh_buffer.write(0, mesh.bytes);
    packed_buffer.write(0, packed.bytes);
    let metadata_words = metadata.dwords();
    for (record, snapshot) in metadata_words[..9]
        .chunks_exact_mut(3)
        .zip([ordered, mesh, packed])
    {
        record.copy_from_slice(&[
            snapshot.guest_va as u32,
            (snapshot.guest_va >> 32) as u32,
            snapshot.bytes.len() as u32,
        ]);
    }
    metadata_words[9..13].copy_from_slice(&external_descriptor);
    metadata_words[13..15].copy_from_slice(&[
        external_header.guest_va as u32,
        (external_header.guest_va >> 32) as u32,
    ]);
    result.dwords()[..points * RESULT_WORDS].fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[
            ("mesh", mesh_buffer.va),
            ("packed", packed_buffer.va),
            ("ordered", ordered_buffer.va),
            ("metadata", metadata.va),
            ("result", result.va),
        ],
        &[
            ("points", points as u32),
            ("control", u32::from_le_bytes(control)),
            ("external_slot", external_slot),
            ("header", header),
            ("profile", profile as u32),
        ],
    )?;
    gpu.launch(
        kernel,
        &args,
        [1, 1, 1],
        [points as u32, 1, 1],
        &[
            &ordered_buffer,
            &mesh_buffer,
            &packed_buffer,
            &metadata,
            &result,
        ],
    )?;

    result.dwords()[..points * RESULT_WORDS]
        .chunks_exact(RESULT_WORDS)
        .enumerate()
        .map(|(point, row)| {
            let [
                status,
                primary_begin,
                primary_end,
                secondary_begin,
                secondary_end,
            ] = row
            else {
                unreachable!()
            };
            let detail = match status {
                0 if primary_begin < primary_end
                    && secondary_begin < secondary_end
                    && *primary_end <= external_descriptor[2]
                    && *secondary_end <= external_descriptor[2] =>
                {
                    return Ok(ExternalWindows {
                        primary: *primary_begin..*primary_end,
                        secondary: *secondary_begin..*secondary_end,
                    });
                }
                1 => "list cluster exceeds mesh",
                2 => "mesh primitive table exceeds its backing",
                3 => "cluster triangle range exceeds its primitive table",
                4 => "triangle contains an unallocated cluster vertex",
                5 => "aligned U16 index read exceeds the mesh",
                6 => "external V# or selected header differs from the checked view",
                7 => "external stream exceeds the selected V#",
                8..=17 => {
                    if let Some(slot) = profile.packed_slots().get((*status - 8) as usize) {
                        return Err(format!(
                            "{shader} point {point}: invalid packed stream {:#04x}",
                            slot * 4
                        ));
                    }
                    "kernel returned an invalid packed stream index"
                }
                18 => "staged geometry ranges overlap or leave the 48-bit guest space",
                19 => "packed position quantization differs from the checked profile",
                _ => "kernel returned an invalid proof",
            };
            Err(format!("{shader} point {point}: {detail}"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_the_external_geometry_proofs() {
        for entry in ["world_342b_select_external", "world_342b_mesh"] {
            assert!(!compile(entry).unwrap().code.is_empty());
        }
    }
}
