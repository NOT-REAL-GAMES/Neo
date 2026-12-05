//! Bounds-checked GPU pointer traversal in a private copy of a guest address range.

use crate::hw::guest_resources::{Access, GuestResources, GuestSpan, MAX_CAPTURE_BYTES};
use crate::image_run::pack_named;
use crate::kernel::{Gpu, Kernel};

const SOURCE: &str = include_str!("table_walk.neo");
const WORKGROUP: u32 = 32;

pub struct TableWalk(Kernel);

impl TableWalk {
    pub fn compile() -> Result<Self, String> {
        let program = neo_lang::parse(SOURCE).map_err(|e| e.to_string())?;
        let entry = program.kernels.first().ok_or("missing table walk kernel")?;
        let ir = neo_lang::ir::lower_kernel(SOURCE, entry).map_err(|e| e.to_string())?;
        crate::isel::compile(&ir).map(Self)
    }

    /// Start at each root address, follow two 8-byte aligned address pairs, and
    /// return the 4-byte aligned word at the leaf. An invalid row returns `None`.
    /// The slab is mapped read-only at its declared base. GPU loads use checked
    /// offsets into that mapping. The addresses stored in the tables are data.
    pub fn read_words(
        &self,
        gpu: &Gpu,
        slab_base: u64,
        words: &[u32],
        roots: &[u64],
    ) -> Result<Vec<Option<u32>>, String> {
        if words.is_empty() || words.len() > MAX_CAPTURE_BYTES / 4 || !slab_base.is_multiple_of(4) {
            return Err("invalid table walk slab extent".into());
        }
        let slab_bytes = (words.len() * 4) as u32;
        if roots.len() > MAX_CAPTURE_BYTES / 8 {
            return Err("table walk query buffer is too large".into());
        }
        if roots.is_empty() {
            return Ok(Vec::new());
        }
        let query_bytes = (roots.len() * 8) as u32;
        let count = query_bytes / 8;
        let captured: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let resources = GuestResources::bind(
            &gpu.dev,
            &[GuestSpan {
                guest_va: slab_base,
                bytes: &captured,
                access: Access::ReadOnly,
            }],
        )?;
        let mut queries = gpu.alloc(query_bytes.into())?;
        let mut results = gpu.alloc(query_bytes.into())?;
        for (pair, &address) in queries.dwords().chunks_exact_mut(2).zip(roots) {
            pair.copy_from_slice(&[address as u32, (address >> 32) as u32]);
        }
        results.dwords()[..roots.len() * 2].fill(u32::MAX);
        let params = pack_named(
            &self.0,
            &[
                ("slab", slab_base),
                ("roots", queries.va),
                ("results", results.va),
            ],
            &[
                ("base_low", slab_base as u32),
                ("base_high", (slab_base >> 32) as u32),
                ("slab_bytes", slab_bytes),
                ("count", count),
            ],
        )?;
        let buffers: Vec<_> = resources.buffers().chain([&queries, &results]).collect();
        gpu.launch(
            &self.0,
            &params,
            [count.div_ceil(WORKGROUP), 1, 1],
            [WORKGROUP, 1, 1],
            &buffers,
        )?;
        results.dwords()[..roots.len() * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[status, value]| match status {
                0 => Ok(None),
                1 => Ok(Some(value)),
                _ => Err(format!("invalid table walk GPU status {status:#x}")),
            })
            .collect()
    }
}
