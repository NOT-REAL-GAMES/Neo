//! Neo's native AMD backend (Linux, amdgpu).
//!
//! Pipeline: neo-lang IR -> instruction selection -> GFX10-form code ([`asm`]) -> amd-direct's
//! RDNA 2 / RDNA 4 lowering -> raw PM4 dispatch on the device ([`hw`]).

pub mod asm;
pub mod c94d_grouped;
pub mod depth_atlas_mesh;
pub mod image_run;
pub mod isel;
pub mod kernel;
pub mod llvm;
pub mod material_slots;
pub mod mesh_prepare_proof;
pub mod opt;
pub mod oracle;
pub mod stress;
pub mod table_walk;
pub mod uniform;
pub mod world_342b_mesh;
pub mod world_5a3d;
pub mod world_a57e_mesh;
pub mod world_3716;
pub mod world_1e5e;
pub mod world_3da5;
pub mod world_c939;
pub mod world_dither_mesh;
pub mod world_f7ca_mesh;
pub mod world_gs53ef_mesh;
pub mod world_gs6dce_mesh;
pub mod world_gs175d_mesh;
pub mod world_gs_a209_mesh;
pub mod world_gs_5aaf_mesh;
pub mod world_gs7f03_mesh;
pub mod world_gs8661_mesh;
pub mod world_gs9302_mesh;
pub mod world_indexed;
pub mod world_material_slots;
pub mod world_ordered_mesh;
pub mod world_palette;

/// GFX10 opcode numbers, generated from LLVM 21 by tools/gen_ops.py.
pub(crate) mod ops;

/// amd-direct's libdrm_amdgpu wrapper and PM4 compute packets.
pub use amd_direct as hw;

/// The AMD render node to open: `AMD_DIRECT_RENDER_NODE` when set, otherwise the only AMD DRM
/// render node. Neo's AMD path never opens the NVIDIA card.
pub fn render_node() -> Result<String, String> {
    amd_direct::amdgpu::default_render_node()
}
