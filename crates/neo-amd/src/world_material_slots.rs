//! Native lookup of world material textures and sampler controls.

use crate::image_run::pack_named;
use crate::kernel::{Gpu, Kernel};
use std::sync::OnceLock;

const SOURCE: &str = include_str!("world_material_slots.neo");

fn compile(name: &str) -> Result<Kernel, String> {
    let program = neo_lang::parse(SOURCE).map_err(|error| error.to_string())?;
    let entry = program
        .kernels
        .iter()
        .find(|kernel| kernel.name == name)
        .ok_or_else(|| format!("missing world material slot kernel {name}"))?;
    let ir = neo_lang::ir::lower_kernel(SOURCE, entry).map_err(|error| error.to_string())?;
    crate::isel::compile(&ir)
}

/// Validates the four immutable sampler records and reads the active texture
/// slots in the supplied field order, including an array slot when active.
pub fn select_world_materials(
    gpu: &Gpu,
    materials: &[u8; 24],
    samplers: &[u8; 64],
    count: usize,
) -> Result<[u32; 6], String> {
    if !(4..=6).contains(&count) {
        return Err("world PS material slot count differs from an authenticated profile".into());
    }
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_material_slots"))
        .as_ref()
        .map_err(Clone::clone)?;
    select_slots(gpu, kernel, materials, samplers, count)
}

/// Reads the terrain pixel shader's active material fields and verifies its sampler records.
pub fn select_terrain_materials(
    gpu: &Gpu,
    materials: &[u8; 24],
    samplers: &[u8; 48],
) -> Result<[u32; 6], String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_terrain_material_slots"))
        .as_ref()
        .map_err(Clone::clone)?;
    select_slots(gpu, kernel, materials, samplers, 6)
}

fn select_slots(
    gpu: &Gpu,
    kernel: &Kernel,
    materials: &[u8; 24],
    samplers: &[u8],
    count: usize,
) -> Result<[u32; 6], String> {
    let mut snapshot = gpu.alloc((materials.len() + samplers.len()) as u64)?;
    snapshot.write(0, materials);
    snapshot.write(materials.len(), samplers);
    let mut results = gpu.alloc(7 * 4)?;
    results.dwords()[..7].fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[("snapshot", snapshot.va), ("results", results.va)],
        &[("slot_count", count as u32)],
    )?;
    gpu.launch(kernel, &args, [1, 1, 1], [1, 1, 1], &[&snapshot, &results])?;
    let output = results.dwords();
    match output[0] {
        0 => {}
        1 => return Err("world PS sampler differs from the checked native controls".into()),
        2 => return Err("world PS scalar or table index exceeds its V#".into()),
        _ => return Err("native AMD kernel did not prove the world material slots".into()),
    }
    let mut slots = [0; 6];
    slots[..count].copy_from_slice(&output[1..=count]);
    if slots[..count].iter().any(|&slot| slot >= 131072) {
        return Err("native AMD kernel returned an invalid world material slot".into());
    }
    Ok(slots)
}

/// Resolves PSA93A's dynamic texture slots from the original immutable frame records.
pub fn select_a93a_dynamic(
    gpu: &Gpu,
    layers: &[u8; 0x374],
    child_c8: &[u8; 0x30],
    child_d8: &[u8; 0x30],
) -> Result<[u32; 25], String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_a93a_dynamic_slots"))
        .as_ref()
        .map_err(Clone::clone)?;
    launch_a93a_selector(
        gpu,
        kernel,
        layers,
        child_c8,
        child_d8,
        &[("layer_words", 0x374 / 4)],
    )
}

/// Resolves the three active PSA93A lists and their child texture slots.
pub fn select_a93a_active_dynamic(
    gpu: &Gpu,
    layers: &[u8; 0x344],
    child_c8: &[u8; 0x30],
    child_d8: &[u8; 0x30],
) -> Result<[u32; 25], String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_a93a_dynamic_slots"))
        .as_ref()
        .map_err(Clone::clone)?;
    launch_a93a_selector(
        gpu,
        kernel,
        layers,
        child_c8,
        child_d8,
        &[("layer_words", 0x344 / 4)],
    )
}

/// Resolves the two checked PSA93A layer records and their child texture slots.
pub fn select_a93a_two_layer_dynamic(
    gpu: &Gpu,
    layers: &[u8; 0xe0],
    child_c8: &[u8; 0x30],
    child_d8: &[u8; 0x30],
) -> Result<[u32; 25], String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_a93a_two_layer_slots"))
        .as_ref()
        .map_err(Clone::clone)?;
    launch_a93a_selector(gpu, kernel, layers, child_c8, child_d8, &[])
}

/// Resolves PSA93A's short-layer dynamic texture slots from the original immutable frame records.
pub fn select_a93a_short_dynamic(
    gpu: &Gpu,
    layers: &[u8; 0x28],
    child_c8: &[u8; 0x30],
    child_d8: &[u8; 0x30],
) -> Result<[u32; 25], String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_a93a_short_dynamic_slots"))
        .as_ref()
        .map_err(Clone::clone)?;
    launch_a93a_selector(gpu, kernel, layers, child_c8, child_d8, &[])
}

/// Resolves the five sampled texture slots from the checked PSA93A frame record.
pub fn select_a93a_frame_record(gpu: &Gpu, record: &[u8; 128]) -> Result<[u32; 5], String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_a93a_frame_record_slots"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut snapshot = gpu.alloc(record.len() as u64)?;
    snapshot.write(0, record);
    let mut results = gpu.alloc(6 * 4)?;
    results.dwords()[..6].fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[("record", snapshot.va), ("results", results.va)],
        &[],
    )?;
    gpu.launch(kernel, &args, [1, 1, 1], [1, 1, 1], &[&snapshot, &results])?;
    let output = results.dwords();
    let slots: [u32; 5] = output[1..6].try_into().unwrap();
    match output[0] {
        0 if slots.iter().all(|&slot| slot != 0 && slot < 131072) => Ok(slots),
        2 => Err("PSA93A frame record index exceeds its checked table".into()),
        3 => Err("PSA93A frame record sampling controls differ from its checked profile".into()),
        _ => Err("native AMD kernel did not prove the PSA93A frame record texture slots".into()),
    }
}

fn launch_a93a_selector(
    gpu: &Gpu,
    kernel: &Kernel,
    layers: &[u8],
    child_c8: &[u8; 0x30],
    child_d8: &[u8; 0x30],
    scalars: &[(&str, u32)],
) -> Result<[u32; 25], String> {
    let mut snapshot = gpu.alloc((layers.len() + child_c8.len() + child_d8.len()) as u64)?;
    snapshot.write(0, layers);
    snapshot.write(layers.len(), child_c8);
    snapshot.write(layers.len() + child_c8.len(), child_d8);
    let mut results = gpu.alloc(26 * 4)?;
    results.dwords()[..26].fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[("snapshot", snapshot.va), ("results", results.va)],
        scalars,
    )?;
    gpu.launch(kernel, &args, [1, 1, 1], [1, 1, 1], &[&snapshot, &results])?;
    let output = results.dwords();
    let slots: [u32; 25] = output[1..26].try_into().unwrap();
    match output[0] {
        0 if slots[..3].iter().all(|&slot| slot != 0)
            && slots.iter().all(|&slot| slot < 131072) =>
        {
            Ok(slots)
        }
        2 => Err("PSA93A dynamic texture index exceeds its checked table".into()),
        3 => Err("PSA93A dynamic layer or child structure differs from its checked profile".into()),
        _ => Err("native AMD kernel did not prove the PSA93A dynamic texture slots".into()),
    }
}

/// Validates and returns the two texture slots used by the world dither draw.
pub fn select_86bc(gpu: &Gpu, materials: &[u8; 8]) -> Result<[u32; 2], String> {
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_dither_material_slots"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut snapshot = gpu.alloc(materials.len() as u64)?;
    snapshot.write(0, materials);
    let mut results = gpu.alloc(3 * 4)?;
    results.dwords()[..3].fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[("snapshot", snapshot.va), ("results", results.va)],
        &[],
    )?;
    gpu.launch(kernel, &args, [1, 1, 1], [1, 1, 1], &[&snapshot, &results])?;
    match results.dwords()[..3] {
        [0, unorm, srgb] if unorm < 131072 && srgb < 131072 => Ok([unorm, srgb]),
        [1, ..] => Err("PS86BC material texture index exceeds its V#".into()),
        _ => Err("native PS86BC kernel did not prove the material slots".into()),
    }
}

/// Uses Radeon to resolve all required PSE959 material and layer image slots.
/// Pass the original four-DWORD material row and exactly the active 0x90-byte
/// layer records from one ordered guest snapshot.
pub fn select_e959_textures(
    gpu: &Gpu,
    material: &[u8; 16],
    layers: &[u8],
    texture_count: u32,
) -> Result<Vec<u32>, String> {
    const LAYER_BYTES: usize = 0x90;
    if layers.len() > 128 * LAYER_BYTES
        || !layers.len().is_multiple_of(LAYER_BYTES)
        || !(1..=1 << 27).contains(&texture_count)
    {
        return Err("PSE959 layer or texture table exceeds its bounded offset".into());
    }
    let layer_count = layers.len() / LAYER_BYTES;
    let snapshot_bytes = material.len() + layers.len();
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("world_e959_texture_slots"))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut snapshot = gpu.alloc(snapshot_bytes as u64)?;
    snapshot.write(0, material);
    snapshot.write(material.len(), layers);
    let result_count = 1 + 4 + layer_count;
    let mut results = gpu.alloc((result_count * size_of::<u32>()) as u64)?;
    results.dwords()[..result_count].fill(u32::MAX);
    let args = pack_named(
        kernel,
        &[("snapshot", snapshot.va), ("results", results.va)],
        &[
            ("layer_count", layer_count as u32),
            ("texture_count", texture_count),
        ],
    )?;
    gpu.launch(kernel, &args, [1, 1, 1], [1, 1, 1], &[&snapshot, &results])?;
    let output = &results.dwords()[..result_count];
    match output {
        [0, slots @ ..] if slots.iter().all(|&slot| slot < texture_count) => Ok(slots.to_vec()),
        [1, ..] => Err("PSE959 material or layer image index exceeds its T# table".into()),
        _ => Err("native PSE959 kernel did not prove the texture slots".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_the_world_material_slot_kernels() {
        for name in [
            "world_material_slots",
            "world_terrain_material_slots",
            "world_a93a_dynamic_slots",
            "world_a93a_short_dynamic_slots",
            "world_a93a_two_layer_slots",
            "world_a93a_frame_record_slots",
            "world_dither_material_slots",
            "world_e959_texture_slots",
        ] {
            assert!(!compile(name).unwrap().code.is_empty());
        }
    }
}
