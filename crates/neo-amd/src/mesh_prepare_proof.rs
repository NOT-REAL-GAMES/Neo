//! Radeon bounds and publication checks for the ordered mesh preparation passes.

use crate::hw::amdgpu::Buffer;
use crate::image_run::pack_named;
use crate::kernel::{Gpu, Kernel};
use std::sync::OnceLock;

const SOURCE: &str = include_str!("mesh_prepare_proof.neo");
const THREADS: u32 = 64;
const MAX_BUFFER_BYTES: usize = 8 * 1024 * 1024;
const MAX_REMAP_RECORDS: usize = 36 * 256;

fn compile(name: &str) -> Result<Kernel, String> {
    let program = neo_lang::parse(SOURCE).map_err(|error| error.to_string())?;
    let entry = program
        .kernels
        .iter()
        .find(|entry| entry.name == name)
        .ok_or_else(|| format!("missing mesh preparation proof kernel `{name}`"))?;
    let ir = neo_lang::ir::lower_kernel(SOURCE, entry).map_err(|error| error.to_string())?;
    crate::isel::compile(&ir)
}

fn run(
    gpu: &Gpu,
    kernel: &Kernel,
    work_items: u32,
    buffers: &[(&str, &Buffer<'_>)],
    scalars: &[(&str, u32)],
    diagnostics: &[&str],
) -> Result<(), String> {
    let mut errors = gpu.alloc(4)?;
    errors.dwords()[0] = 0;
    let mut pointers: Vec<_> = buffers.iter().map(|&(name, bo)| (name, bo.va)).collect();
    pointers.push(("errors", errors.va));
    let args = pack_named(kernel, &pointers, scalars)?;
    let mut resources: Vec<_> = buffers.iter().map(|&(_, bo)| bo).collect();
    resources.push(&errors);
    gpu.launch(
        kernel,
        &args,
        [work_items.div_ceil(THREADS), 1, 1],
        [THREADS, 1, 1],
        &resources,
    )?;
    let status = errors.dwords()[0];
    if status == 0 {
        return Ok(());
    }
    Err(diagnostics
        .get(status.trailing_zeros() as usize)
        .copied()
        .unwrap_or("native mesh preparation proof returned an unknown status")
        .into())
}

fn upload<'g>(gpu: &'g Gpu, bytes: &[u8]) -> Result<Buffer<'g>, String> {
    let mut buffer = gpu.alloc(bytes.len() as u64)?;
    buffer.write(0, bytes);
    Ok(buffer)
}

fn bounded_len(bytes: &[u8], minimum: usize) -> Result<u32, String> {
    if !(minimum..=MAX_BUFFER_BYTES).contains(&bytes.len()) {
        return Err("mesh preparation proof input length is outside its bound".into());
    }
    Ok(bytes.len() as u32)
}

fn map_count(map: &[u8]) -> Result<u32, String> {
    if !map.len().is_multiple_of(4) || !(4..=4 * usize::from(u16::MAX)).contains(&map.len()) {
        return Err("mesh preparation proof needs a bounded whole-DWORD remap".into());
    }
    Ok((map.len() / 4) as u32)
}

/// Verifies the dynamic position, record, and delta loads in the quantization pass.
pub fn check_quantization(gpu: &Gpu, scalars: &[u8], inputs: &[Vec<u8>]) -> Result<(), String> {
    let [previous, map, deltas, source] = inputs else {
        return Err("wrong mesh quantization proof binding count".into());
    };
    if scalars.len() != 0x40 {
        return Err("wrong mesh quantization proof scalar extent".into());
    }
    let vertices = map_count(map)?;
    let previous_bytes = bounded_len(previous, 0x20)?;
    let delta_bytes = bounded_len(deltas, 1)?;
    let source_bytes = bounded_len(source, 0x70)?;
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("mesh_quantization"))
        .as_ref()
        .map_err(Clone::clone)?;
    let scalar_buffer = upload(gpu, scalars)?;
    let previous_buffer = upload(gpu, previous)?;
    let map_buffer = upload(gpu, map)?;
    let source_buffer = upload(gpu, source)?;
    run(
        gpu,
        kernel,
        vertices,
        &[
            ("scalars", &scalar_buffer),
            ("previous", &previous_buffer),
            ("map", &map_buffer),
            ("source", &source_buffer),
        ],
        &[
            ("vertices", vertices),
            ("previous_bytes", previous_bytes),
            ("delta_bytes", delta_bytes),
            ("source_bytes", source_bytes),
        ],
        &[
            "mesh quantization header has an invalid coordinate mode",
            "mesh quantization remap references a missing source record",
            "mesh quantization delta load exceeds its captured range",
            "mesh quantization source record load exceeds its captured range",
            "mesh quantization previous-position load exceeds its captured range",
        ],
    )
}

/// Verifies the normal rebuild's remap and both packed edge pairs per vertex.
pub fn check_normals(gpu: &Gpu, scalars: &[u8], inputs: &[Vec<u8>]) -> Result<(), String> {
    let [positions, edges, map, _source] = inputs else {
        return Err("wrong mesh normals proof binding count".into());
    };
    let vertices = map_count(map)?;
    let edge_bytes = vertices as usize * 8;
    if scalars.len() != 0x38 || positions.len() != 28 + edge_bytes || edges.len() != edge_bytes {
        return Err("wrong mesh normals proof scalar, position or edge extent".into());
    }
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("mesh_normals"))
        .as_ref()
        .map_err(Clone::clone)?;
    let scalar_buffer = upload(gpu, scalars)?;
    let position_buffer = upload(gpu, &positions[..16])?;
    let edge_buffer = upload(gpu, edges)?;
    let map_buffer = upload(gpu, map)?;
    run(
        gpu,
        kernel,
        vertices,
        &[
            ("scalars", &scalar_buffer),
            ("positions", &position_buffer),
            ("edges", &edge_buffer),
            ("map", &map_buffer),
        ],
        &[("vertices", vertices)],
        &[
            "mesh normal source has an invalid coordinate mode",
            "mesh normal edge references a missing quantized position",
            "mesh normal remap references a missing source record",
        ],
    )
}

/// Keeps the remap records and the reached destination slots resident through guest execution.
pub struct RemapProof<'g> {
    gpu: &'g Gpu,
    records: Buffer<'g>,
    written: Buffer<'g>,
    count: u32,
    slots: u32,
}

/// Proves the write footprint of the authenticated remap shader before it can execute.
pub fn prove_remap<'g>(
    gpu: &'g Gpu,
    records: &[u8],
    slots: usize,
) -> Result<RemapProof<'g>, String> {
    let count = records.len() / 16;
    if !records.len().is_multiple_of(16)
        || !(1..=MAX_REMAP_RECORDS).contains(&count)
        || !(1..=usize::from(u16::MAX)).contains(&slots)
    {
        return Err("mesh remap proof exceeds its source or destination bounds".into());
    }
    static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
    let kernel = KERNEL
        .get_or_init(|| compile("mesh_remap_destinations"))
        .as_ref()
        .map_err(Clone::clone)?;
    let records = upload(gpu, records)?;
    let bitmap_words = slots.div_ceil(32);
    let mut written = gpu.alloc((bitmap_words * 4) as u64)?;
    written.dwords()[..bitmap_words].fill(0);
    let (count, slots) = (count as u32, slots as u32);
    run(
        gpu,
        kernel,
        count,
        &[("records", &records), ("written", &written)],
        &[("count", count), ("slots", slots)],
        &["mesh remap index crosses its destination"],
    )?;
    Ok(RemapProof {
        gpu,
        records,
        written,
        count,
        slots,
    })
}

impl RemapProof<'_> {
    /// Matches the completed value to any candidate for each written slot.
    pub fn check_result(&self, gpu: &Gpu, before: &[u8], after: &[u8]) -> Result<(), String> {
        let bytes = self.slots as usize * 4;
        if !std::ptr::eq(self.gpu, gpu) || before.len() != bytes || after.len() != bytes {
            return Err(
                "mesh remap result differs from the checked device or destination extent".into(),
            );
        }
        static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
        let kernel = KERNEL
            .get_or_init(|| compile("mesh_remap_results"))
            .as_ref()
            .map_err(Clone::clone)?;
        let before = upload(gpu, before)?;
        let after = upload(gpu, after)?;
        run(
            gpu,
            kernel,
            self.slots,
            &[
                ("records", &self.records),
                ("written", &self.written),
                ("before", &before),
                ("after", &after),
            ],
            &[("count", self.count), ("slots", self.slots)],
            &[
                "native mesh remap modified a slot without a writer",
                "native mesh remap selected a result outside the slot's collision candidates",
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::compile;

    #[test]
    fn compiles_the_mesh_preparation_proofs() {
        for entry in [
            "mesh_quantization",
            "mesh_normals",
            "mesh_remap_destinations",
            "mesh_remap_results",
        ] {
            compile(entry).unwrap_or_else(|error| panic!("{entry}: {error}"));
        }
    }
}
