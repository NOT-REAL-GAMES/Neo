//! Regression tests for four miscompiles an outside review reproduced on gfx1036. Each checks
//! the iGPU result against values worked out on the CPU (not only against the LLVM build of
//! the same IR, which shares the IR's mistakes), and against LLVM where that is meaningful.
use neo_amd::image_run::{run_buffers, run_buffers_mapped};

fn lower(src: &str) -> neo_lang::ir::Func {
    let prog = neo_lang::parse(src).unwrap();
    neo_lang::ir::lower_kernel(src, &prog.kernels[0]).unwrap_or_else(|e| panic!("{e}"))
}

fn llvm(name: &str, f: &neo_lang::ir::Func) -> neo_amd::oracle::LlvmKernel {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("review").join(name);
    neo_amd::oracle::compile(f, "gfx1036", &dir).unwrap()
}

/// Runs neo-amd's and LLVM's builds; returns both outputs (buffer 0).
fn both(name: &str, src: &str, bufs: &[Vec<u32>], map: &[usize], sc: &[u32], groups: [u32; 3], block: [u32; 3]) -> (Vec<u32>, Vec<u32>) {
    let f = lower(src);
    let k = neo_amd::isel::compile(&f).unwrap();
    let lk = llvm(name, &f);
    let a = run_buffers_mapped(&k, None, bufs, map, sc, groups, block, 1).unwrap().0;
    let b = run_buffers_mapped(&lk.kernel, Some((lk.rsrc1, lk.rsrc2, lk.user_prefix)), bufs, map, sc, groups, block, 1)
        .unwrap()
        .0;
    (a[0].clone(), b[0].clone())
}

#[test]
fn block_dim_first_read_in_untaken_branch() {
    let src = "kernel fn k(global u32* out, u32 flag) {
        let i: u32 = thread_id().x;
        if (flag == 7u) { out[i] = block_dim().x + 1000u; return; }
        out[i] = block_dim().x;
    }";
    let (a, b) = both("block_dim", src, &[vec![0; 64]], &[0], &[0], [1, 1, 1], [64, 1, 1]);
    assert_eq!(b, vec![64; 64], "LLVM");
    assert_eq!(a, vec![64; 64], "neo-amd");
}

#[test]
fn aliased_pointer_parameters() {
    // `a` and `b` are the same buffer: the load through `b` must see the store through `a`.
    let src = "kernel fn k(global u32* a, global u32* b, global u32* out) {
        let i: u32 = thread_id().x;
        let before: u32 = b[i];
        a[i] = before + 100u;
        out[i] = b[i] * 2u + before;
    }";
    let n = 64usize;
    let init: Vec<u32> = (0..n as u32).collect();
    let expect: Vec<u32> = init.iter().map(|x| (x + 100) * 2 + x).collect();
    let f = lower(src);
    let k = neo_amd::isel::compile(&f).unwrap();
    let lk = llvm("aliased", &f);
    let bufs = vec![init.clone(), vec![0; n]];
    let a = run_buffers_mapped(&k, None, &bufs, &[0, 0, 1], &[], [1, 1, 1], [64, 1, 1], 1).unwrap().0;
    let b = run_buffers_mapped(&lk.kernel, Some((lk.rsrc1, lk.rsrc2, lk.user_prefix)), &bufs, &[0, 0, 1], &[], [1, 1, 1], [64, 1, 1], 1)
        .unwrap()
        .0;
    assert_eq!(b[1], expect, "LLVM");
    assert_eq!(a[1], expect, "neo-amd");
}

#[test]
fn packed_bool_and_u8_parameters() {
    let src = "kernel fn k(global u32* out, bool f, u8 c, u32 w) {
        let i: u32 = thread_id().x;
        if (i == 0u) {
            out[0] = f ? 1u : 0u;
            out[1] = as_u32(c);
            out[2] = w;
        }
    }";
    let f = lower(src);
    // Packed: f at byte 8, c at byte 9, w at byte 12.
    let offs: Vec<u32> = f.params.iter().map(|p| p.offset).collect();
    assert_eq!(offs, vec![0, 8, 9, 12]);
    let (a, b) = both("packed", src, &[vec![0xDEAD; 4]], &[0], &[0, 0x81, 0x1234_5678], [1, 1, 1], [32, 1, 1]);
    let expect = vec![0, 0x81, 0x1234_5678, 0xDEAD];
    assert_eq!(b, expect, "LLVM");
    assert_eq!(a, expect, "neo-amd");
}

#[test]
fn short_circuit_and_ternary_side_effects() {
    // Each atomic sits behind a condition that is false for every lane; none may run.
    let src = "kernel fn k(global u32* out, global u32* cnt, u32 zero) {
        let i: u32 = thread_id().x;
        let p: bool = zero == 1u && atomicAdd(&cnt[0], 1u) == 0u;
        let q: bool = zero == 0u || atomicAdd(&cnt[0], 2u) == 0u;
        let r: u32 = zero == 1u ? atomicAdd(&cnt[0], 4u) : 5u;
        out[i] = (p ? 1u : 0u) + (q ? 2u : 0u) + r;
    }";
    let f = lower(src);
    let k = neo_amd::isel::compile(&f).unwrap();
    let lk = llvm("short_circuit", &f);
    let bufs = vec![vec![0; 64], vec![0; 1]];
    let a = run_buffers(&k, None, &bufs, &[0], [1, 1, 1], [64, 1, 1]).unwrap();
    let b = run_buffers(&lk.kernel, Some((lk.rsrc1, lk.rsrc2, lk.user_prefix)), &bufs, &[0], [1, 1, 1], [64, 1, 1]).unwrap();
    assert_eq!((b[0].clone(), b[1][0]), (vec![7; 64], 0), "LLVM");
    assert_eq!((a[0].clone(), a[1][0]), (vec![7; 64], 0), "neo-amd");
}

#[test]
fn short_circuit_guards_a_load() {
    // The load must only run for in-range lanes; out-of-range lanes would read past the end.
    let src = "kernel fn k(global u32* out, global u32* inp, u32 n) {
        let i: u32 = thread_id().x;
        let ok: bool = i < n && inp[i] > 10u;
        out[i] = ok ? inp[i] : 0u;
    }";
    let n = 40u32;
    let inp: Vec<u32> = (0..n).map(|x| x * 3).collect();
    let expect: Vec<u32> = (0..64u32).map(|i| if i < n && inp[i as usize] > 10 { inp[i as usize] } else { 0 }).collect();
    let (a, b) = both("guard_load", src, &[vec![0; 64], inp], &[0, 1], &[n], [1, 1, 1], [64, 1, 1]);
    assert_eq!(b, expect, "LLVM");
    assert_eq!(a, expect, "neo-amd");
}

#[test]
fn u64_pack_shift_and_atomic_min() {
    // The compute rasterizer's depth test: a 64-bit key built from shifts and ors, reduced with
    // a 64-bit atomicMin, then taken apart again with a 64-bit shift and mask.
    let src = "kernel fn k(global u8* slots, global u8* out) {
        let i: u32 = thread_id().x;
        let depth: u32 = (i * 37u) % 61u + 1u;
        let key: unsigned long long = (((unsigned long long)depth) << 40) | (((unsigned long long)(i & 255u)) << 32) | ((unsigned long long)(0xff000000u | i));
        atomicMin(&((unsigned long long*)slots)[i % 4u], key);
        ((unsigned int*)out)[i * 2u] = (unsigned int)(key >> 40);
        ((unsigned int*)out)[i * 2u + 1u] = (unsigned int)(key & 0xffffffffull);
    }";
    let n = 64u32;
    let key = |i: u32| -> u64 { (((i * 37) % 61 + 1) as u64) << 40 | ((i & 255) as u64) << 32 | (0xff00_0000 | i) as u64 };
    let mut slots = vec![u64::MAX; 4];
    for i in 0..n {
        slots[(i % 4) as usize] = slots[(i % 4) as usize].min(key(i));
    }
    let expect_slots: Vec<u32> = slots.iter().flat_map(|s| [*s as u32, (*s >> 32) as u32]).collect();
    let expect_out: Vec<u32> = (0..n).flat_map(|i| [(key(i) >> 40) as u32, key(i) as u32]).collect();
    let f = lower(src);
    let k = neo_amd::isel::compile(&f).unwrap();
    let lk = llvm("u64", &f);
    let bufs = vec![vec![u32::MAX; 8], vec![0; 2 * n as usize]];
    for (name, r) in [
        ("neo-amd", run_buffers_mapped(&k, None, &bufs, &[0, 1], &[], [1, 1, 1], [64, 1, 1], 1)),
        ("LLVM", run_buffers_mapped(&lk.kernel, Some((lk.rsrc1, lk.rsrc2, lk.user_prefix)), &bufs, &[0, 1], &[], [1, 1, 1], [64, 1, 1], 1)),
    ] {
        let r = r.unwrap().0;
        assert_eq!(r[0], expect_slots, "{name} slots");
        assert_eq!(r[1], expect_out, "{name} out");
    }
}

#[test]
fn sqrt_is_correctly_rounded() {
    // sqrtf must match the CPU's correctly rounded result bit for bit, tiny inputs, zeros and
    // infinity included.
    let src = "kernel fn k(global u8* v) {
        let i: u32 = block_id().x * 32u + thread_id().x;
        ((float*)v)[i] = sqrtf(((float*)v)[i]);
    }";
    let mut xs: Vec<f32> = vec![0.0, -0.0, f32::INFINITY, 1e-45, 1e-38, 2.5e-30, 1.0, 2.0, 3.0, 0.1, 1e30, f32::MAX, f32::MIN_POSITIVE];
    let mut seed = 12345u32;
    while xs.len() < 256 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        xs.push(f32::from_bits(seed & 0x7FFF_FFFF).min(f32::MAX));
    }
    let expect: Vec<u32> = xs.iter().map(|x| x.sqrt().to_bits()).collect();
    let bufs = vec![xs.iter().map(|x| x.to_bits()).collect::<Vec<u32>>()];
    let (a, b) = both("sqrt", src, &bufs, &[0], &[], [8, 1, 1], [32, 1, 1]);
    let nan = |v: &Vec<u32>| v.iter().map(|b| if f32::from_bits(*b).is_nan() { 0x7FC0_0000 } else { *b }).collect::<Vec<u32>>();
    assert_eq!(nan(&b), nan(&expect), "LLVM");
    assert_eq!(nan(&a), nan(&expect), "neo-amd");
}
