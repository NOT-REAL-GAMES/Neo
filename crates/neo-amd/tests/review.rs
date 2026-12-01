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
