//! A compiled kernel and its dispatch on the iGPU through amd-direct's raw amdgpu path.
//!
//! Calling convention (wave32, GFX10.3 compute):
//! - `s[0:1]`: pointer to the kernel-argument buffer. Parameters are packed like CUDA's (natural
//!   alignment); after them, aligned to 4: block_dim.xyz then grid_dim.xyz as u32.
//! - `s2`, `s3`, `s4`: workgroup id x, y, z.
//! - `v0`, `v1`, `v2`: thread id x, y, z within the workgroup.

use crate::hw::amdgpu::{self, Buffer, DOMAIN_GTT, Device, Wait};
use crate::hw::pm4;
use std::time::Duration;

pub const USER_SGPRS: u32 = 2;
pub const SGPR_KERNARG: u32 = 0;
pub const SGPR_TGID: [u32; 3] = [2, 3, 4];
pub const VGPR_TID: [u32; 3] = [0, 1, 2];
/// First SGPR free for the program.
pub const FIRST_FREE_SGPR: u32 = 5;
pub const FIRST_FREE_VGPR: u32 = 3;

#[derive(Clone, Debug)]
pub struct Kernel {
    pub name: String,
    /// GFX10-form code (what amd-direct's lowerers take).
    pub code: Vec<u32>,
    pub vgprs: u32,
    pub sgprs: u32,
    pub lds_bytes: u32,
    /// Byte size of the declared parameters (hidden launch fields follow, aligned to 4).
    pub params_bytes: u32,
    pub params: Vec<neo_lang::ir::Param>,
}

impl Kernel {
    pub fn hidden_offset(&self) -> u32 {
        self.params_bytes.next_multiple_of(4)
    }
}

/// COMPUTE_PGM_RSRC1 (wave32): VGPR blocks of 8, FLOAT_MODE 0xF0 (round to nearest, f32 and
/// f16/f64 denormals kept, as CUDA without fast-math and LLVM's default), DX10_CLAMP, IEEE_MODE,
/// MEM_ORDERED.
pub fn rsrc1(vgprs: u32) -> u32 {
    let blocks = vgprs.max(1).div_ceil(8) - 1;
    blocks | (0xF0 << 12) | (1 << 21) | (1 << 23) | (1 << 30)
}

pub struct Gpu {
    pub dev: Device,
}

const TIMEOUT: Duration = Duration::from_secs(5);

impl Gpu {
    pub fn open_igpu() -> Result<Gpu, String> {
        let dev = Device::open(crate::IGPU_RENDER_NODE)?;
        Ok(Gpu { dev })
    }

    pub fn alloc(&self, bytes: u64) -> Result<Buffer<'_>, String> {
        self.dev.alloc(bytes.max(4096), DOMAIN_GTT)
    }

    /// Runs `k` over `groups` workgroups of `block` threads. `params` are the packed parameter
    /// bytes (pointers as u64 GPU addresses); `bos` every buffer the kernel touches.
    pub fn launch(
        &self,
        k: &Kernel,
        params: &[u8],
        groups: [u32; 3],
        block: [u32; 3],
        bos: &[&Buffer],
    ) -> Result<Duration, String> {
        let rsrc2 = pm4::rsrc2(USER_SGPRS, [true, true, true], 2);
        self.launch_raw(k, params, groups, block, rsrc1(k.vgprs), rsrc2, 0, bos)
    }

    /// `launch` with explicit RSRC1/RSRC2 and `user_prefix` zero user-SGPR dwords before the
    /// kernarg pointer (for code from other compilers, e.g. the LLVM oracle).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_raw(
        &self,
        k: &Kernel,
        params: &[u8],
        groups: [u32; 3],
        block: [u32; 3],
        rsrc1: u32,
        rsrc2: u32,
        user_prefix: u32,
        bos: &[&Buffer],
    ) -> Result<Duration, String> {
        assert_eq!(
            params.len() as u32,
            k.params_bytes,
            "parameter bytes do not match the kernel signature"
        );
        // The CP prefetches past s_endpgm; leave zeroed room after the code.
        let mut code = self.alloc((k.code.len() * 4 + 256) as u64)?;
        code.dwords()[..k.code.len()].copy_from_slice(&k.code);
        let mut args = params.to_vec();
        args.resize(k.hidden_offset() as usize, 0);
        for v in block.iter().chain(groups.iter()) {
            args.extend_from_slice(&v.to_le_bytes());
        }
        let mut kernarg = self.alloc(args.len() as u64)?;
        kernarg.write(0, &args);
        let mut user_data = vec![0u32; user_prefix as usize];
        user_data.extend([kernarg.va as u32, (kernarg.va >> 32) as u32]);
        // LDS_SIZE in 512-byte blocks (an HSA descriptor leaves it to the dispatch packet).
        let rsrc2 = rsrc2 | (k.lds_bytes.div_ceil(512) << 15);
        let d = pm4::Dispatch {
            code_va: code.va,
            rsrc1,
            rsrc2,
            rsrc3: 0,
            threads: block,
            groups,
            user_data,
            wave32: true,
        };
        let ctx = self.dev.context()?;
        let mut s = pm4::Stream::default();
        d.emit(&mut s);
        s.pad();
        let mut ib = self.alloc((s.dw.len() * 4) as u64)?;
        ib.dwords()[..s.dw.len()].copy_from_slice(&s.dw);
        let mut all: Vec<&Buffer> = bos.to_vec();
        all.push(&code);
        all.push(&kernarg);
        all.push(&ib);
        match ctx.submit_and_wait(&ib, s.dw.len(), &all, TIMEOUT)? {
            Wait::Done(t) => Ok(t),
            Wait::TimedOut => Err(format!(
                "timed out after {TIMEOUT:?}, reset flags {:#x}",
                ctx.reset_flags()
            )),
        }
    }
}

#[allow(unused_imports)]
use amdgpu as _;
