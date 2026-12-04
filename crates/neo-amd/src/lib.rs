//! Neo's native AMD backend (Linux, amdgpu).
//!
//! Pipeline: neo-lang IR -> instruction selection -> GFX10-form code ([`asm`]) -> amd-direct's
//! RDNA 2 / RDNA 4 lowering -> raw PM4 dispatch on the device ([`hw`]).

pub mod asm;
pub mod image_run;
pub mod isel;
pub mod kernel;
pub mod llvm;
pub mod opt;
pub mod oracle;
pub mod stress;
pub mod uniform;

/// GFX10 opcode numbers, generated from LLVM 21 by tools/gen_ops.py.
pub(crate) mod ops;

/// amd-direct's libdrm_amdgpu wrapper and PM4 compute packets.
pub use amd_direct as hw;

/// The AMD render node to open: `AMD_DIRECT_RENDER_NODE` when set, otherwise the only AMD DRM
/// render node. Neo's AMD path never opens the NVIDIA card.
pub fn render_node() -> Result<String, String> {
    amd_direct::amdgpu::default_render_node()
}
