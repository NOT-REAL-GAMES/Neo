//! Running neo's image-kernel ABI on the iGPU: `image(pixels, width, height[, time, frame])`.

use crate::kernel::{Gpu, Kernel};
use neo_lang::ir::{Func, Ty};
use std::time::Duration;

pub fn lower_file(path: &str, kernel: &str) -> Result<Func, String> {
    let src = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let prog = neo_lang::parse(&src).map_err(|e| format!("{path}: {e}"))?;
    let k = prog
        .kernels
        .iter()
        .find(|k| k.name == kernel)
        .ok_or_else(|| format!("{path}: no kernel `{kernel}`"))?;
    neo_lang::ir::lower_kernel(&src, k).map_err(|e| format!("{path}: {e}"))
}

pub fn compile_file(path: &str, kernel: &str) -> Result<Kernel, String> {
    let f = lower_file(path, kernel)?;
    crate::isel::compile(&f).map_err(|e| format!("{path}: {kernel}: {e}"))
}

/// Packs (pixels, width, height, time, frame) by parameter name and type.
pub fn image_params(
    params: &[neo_lang::ir::Param],
    pixels: u64,
    w: u32,
    h: u32,
    time: f32,
    frame: u32,
    total: u32,
) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; total as usize];
    for p in params {
        let bytes: Vec<u8> = match (p.name.as_str(), &p.ty) {
            (_, Ty::Ptr(..)) => pixels.to_le_bytes().to_vec(),
            ("width", _) => w.to_le_bytes().to_vec(),
            ("height", _) => h.to_le_bytes().to_vec(),
            ("time", Ty::F32) => time.to_le_bytes().to_vec(),
            ("frame", _) => frame.to_le_bytes().to_vec(),
            (n, t) => return Err(format!("image ABI has no parameter `{n}: {t}`")),
        };
        out[p.offset as usize..p.offset as usize + bytes.len()].copy_from_slice(&bytes);
    }
    Ok(out)
}

/// Runs an image kernel over a `w` x `h` RGBA8 buffer with 16x16 workgroups (as neo-runtime).
pub fn run_image(
    k: &Kernel,
    w: u32,
    h: u32,
    time: f32,
    frame: u32,
) -> Result<(Vec<u8>, Duration), String> {
    run_image_with(k, None, w, h, time, frame)
}

/// `run_image` for LLVM-compiled code: its own RSRC words and user-SGPR prefix.
pub fn run_image_llvm(
    k: &crate::oracle::LlvmKernel,
    w: u32,
    h: u32,
    time: f32,
    frame: u32,
) -> Result<(Vec<u8>, Duration), String> {
    run_image_with(
        &k.kernel,
        Some((k.rsrc1, k.rsrc2, k.user_prefix)),
        w,
        h,
        time,
        frame,
    )
}

fn run_image_with(
    k: &Kernel,
    raw: Option<(u32, u32, u32)>,
    w: u32,
    h: u32,
    time: f32,
    frame: u32,
) -> Result<(Vec<u8>, Duration), String> {
    let gpu = Gpu::open_igpu()?;
    let n = (w * h * 4) as usize;
    let mut buf = gpu.alloc(n as u64)?;
    buf.bytes()[..n].fill(0xCD);
    let params = image_params(&k.params, buf.va, w, h, time, frame, k.params_bytes)?;
    let (groups, block) = ([w.div_ceil(16), h.div_ceil(16), 1], [16, 16, 1]);
    let t = match raw {
        None => gpu.launch(k, &params, groups, block, &[&buf])?,
        Some((r1, r2, pre)) => gpu.launch_raw(k, &params, groups, block, r1, r2, pre, &[&buf])?,
    };
    Ok((buf.bytes()[..n].to_vec(), t))
}

/// Runs a kernel whose pointer parameters get `bufs` (in order, each a u32 array) and whose
/// scalar parameters get `scalars` (32-bit patterns, in order), over `groups` x `block`.
/// Returns the buffers afterwards.
pub fn run_buffers(
    k: &Kernel,
    raw: Option<(u32, u32, u32)>,
    bufs: &[Vec<u32>],
    scalars: &[u32],
    groups: [u32; 3],
    block: [u32; 3],
) -> Result<Vec<Vec<u32>>, String> {
    run_buffers_timed(k, raw, bufs, scalars, groups, block, 1).map(|r| r.0)
}

/// `run_buffers` launching `reps` times (the buffers are not reset in between, so the kernel
/// must not read what it writes); also returns the fastest launch (submit to fence).
#[allow(clippy::too_many_arguments)]
pub fn run_buffers_timed(
    k: &Kernel,
    raw: Option<(u32, u32, u32)>,
    bufs: &[Vec<u32>],
    scalars: &[u32],
    groups: [u32; 3],
    block: [u32; 3],
    reps: u32,
) -> Result<(Vec<Vec<u32>>, Duration), String> {
    let map: Vec<usize> = (0..bufs.len()).collect();
    run_buffers_mapped(k, raw, bufs, &map, scalars, groups, block, reps)
}

/// `run_buffers_timed` where pointer parameter `i` gets buffer `map[i]`, so two parameters
/// can point at the same memory.
#[allow(clippy::too_many_arguments)]
pub fn run_buffers_mapped(
    k: &Kernel,
    raw: Option<(u32, u32, u32)>,
    bufs: &[Vec<u32>],
    map: &[usize],
    scalars: &[u32],
    groups: [u32; 3],
    block: [u32; 3],
    reps: u32,
) -> Result<(Vec<Vec<u32>>, Duration), String> {
    let gpu = Gpu::open_igpu()?;
    let mut gbufs = Vec::new();
    for b in bufs {
        let mut g = gpu.alloc((b.len() * 4) as u64)?;
        g.dwords()[..b.len()].copy_from_slice(b);
        gbufs.push(g);
    }
    let mut params = vec![0u8; k.params_bytes as usize];
    let (mut bi, mut si) = (0, 0);
    for p in &k.params {
        let bytes: Vec<u8> = if matches!(p.ty, Ty::Ptr(..)) {
            bi += 1;
            gbufs
                .get(*map.get(bi - 1).ok_or("not enough buffers")?)
                .ok_or("not enough buffers")?
                .va
                .to_le_bytes()
                .to_vec()
        } else {
            si += 1;
            let v = *scalars.get(si - 1).ok_or("not enough scalar arguments")?;
            v.to_le_bytes()[..p.ty.size() as usize].to_vec()
        };
        params[p.offset as usize..p.offset as usize + bytes.len()].copy_from_slice(&bytes);
    }
    let refs: Vec<&crate::hw::amdgpu::Buffer> = gbufs.iter().collect();
    let mut best = Duration::MAX;
    for _ in 0..reps.max(1) {
        let t = match raw {
            None => gpu.launch(k, &params, groups, block, &refs)?,
            Some((r1, r2, pre)) => gpu.launch_raw(k, &params, groups, block, r1, r2, pre, &refs)?,
        };
        best = best.min(t);
    }
    let out = gbufs
        .iter_mut()
        .zip(bufs)
        .map(|(g, b)| g.dwords()[..b.len()].to_vec())
        .collect();
    Ok((out, best))
}

/// Packs a kernel's parameters by name: pointer parameters from `ptrs` (name, GPU address),
/// scalars `width`, `height`, `time`, `frame` and `instance_count`.
pub fn pack_named(
    k: &Kernel,
    ptrs: &[(&str, u64)],
    scalars: &[(&str, u32)],
) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; k.params_bytes as usize];
    for p in &k.params {
        let bytes: Vec<u8> = if matches!(p.ty, Ty::Ptr(..)) {
            let (_, va) = ptrs
                .iter()
                .find(|(n, _)| *n == p.name)
                .ok_or_else(|| format!("no buffer for pointer parameter `{}`", p.name))?;
            va.to_le_bytes().to_vec()
        } else {
            let (_, v) = scalars
                .iter()
                .find(|(n, _)| *n == p.name)
                .ok_or_else(|| format!("no value for parameter `{}: {}`", p.name, p.ty))?;
            v.to_le_bytes()[..p.ty.size() as usize].to_vec()
        };
        out[p.offset as usize..p.offset as usize + bytes.len()].copy_from_slice(&bytes);
    }
    Ok(out)
}
