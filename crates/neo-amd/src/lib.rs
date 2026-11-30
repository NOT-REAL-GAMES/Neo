//! Neo's native AMD backend (Linux, amdgpu).
//!
//! Pipeline: neo-lang IR -> instruction selection -> GFX10-form code ([`asm`]) -> amd-direct's
//! RDNA 2 / RDNA 4 lowering -> raw PM4 dispatch on the device ([`hw`]).

pub mod asm;
pub mod image_run;
pub mod isel;
pub mod kernel;
pub mod llvm;
pub mod oracle;

/// GFX10 opcode numbers, generated from LLVM 21 by tools/gen_ops.py.
pub(crate) mod ops;

/// amd-direct's libdrm_amdgpu wrapper and PM4 compute packets (read-only include until amd-direct is a library crate).
pub mod hw {
    #[allow(dead_code)]
    #[path = "/home/tremor/amd-direct/src/amdgpu.rs"]
    pub mod amdgpu;
    #[allow(dead_code)]
    #[path = "/home/tremor/amd-direct/src/pm4.rs"]
    pub mod pm4;
}

/// The Ryzen 7900X iGPU (gfx1036). Neo's AMD path never opens the NVIDIA card.
pub const IGPU_RENDER_NODE: &str = "/dev/dri/by-path/pci-0000:6b:00.0-render";
