//! Every encoder form checked against LLVM 21's gfx1030 disassembler.
use neo_amd::asm::*;
use neo_amd::llvm::disassemble;

fn check(build: impl FnOnce(&mut Asm), want: &[&str]) {
    let mut a = Asm::new();
    build(&mut a);
    let words = a.finish();
    let got = disassemble(&words, "gfx1030").unwrap();
    assert_eq!(got, want, "words {words:08x?}");
}

#[test]
fn scalar() {
    check(
        |a| a.sop2("s_lshl_b32", S(7), S(2), I(6)),
        &["s_lshl_b32 s7, s2, 6"],
    );
    check(
        |a| a.sop2("s_mul_i32", S(7), S(2), I(1000)),
        &["s_mul_i32 s7, s2, 0x3e8"],
    );
    check(|a| a.sop1("s_mov_b32", S(9), I(-3)), &["s_mov_b32 s9, -3"]);
    check(
        |a| a.sop1("s_and_saveexec_b32", S(10), VccLo),
        &["s_and_saveexec_b32 s10, vcc_lo"],
    );
    check(
        |a| a.sopc("s_cmp_lt_u32", S(3), S(4)),
        &["s_cmp_lt_u32 s3, s4"],
    );
    check(
        |a| a.smem("s_load_dwordx2", 6, 0, 8),
        &["s_load_dwordx2 s[6:7], s[0:1], 0x8"],
    );
    check(|a| a.waitcnt(None, Some(0)), &["s_waitcnt lgkmcnt(0)"]);
    check(|a| a.waitcnt(Some(0), None), &["s_waitcnt vmcnt(0)"]);
    check(|a| a.endpgm(), &["s_endpgm"]);
}

#[test]
fn branches() {
    check(
        |a| {
            let l = a.new_label();
            a.branch("s_cbranch_execz", l);
            a.sop1("s_mov_b32", S(5), I(1));
            a.bind(l);
            a.endpgm();
        },
        &["s_cbranch_execz 1", "s_mov_b32 s5, 1", "s_endpgm"],
    );
}

#[test]
fn vector() {
    check(
        |a| a.vop2("v_add_nc_u32", V(3), S(7), V(0)),
        &["v_add_nc_u32_e32 v3, s7, v0"],
    );
    check(
        |a| a.vop2("v_mul_f32", V(4), F(255.0), V(3)),
        &["v_mul_f32_e32 v4, 0x437f0000, v3"],
    );
    check(
        |a| a.vop1("v_cvt_f32_u32", V(4), V(3)),
        &["v_cvt_f32_u32_e32 v4, v3"],
    );
    check(
        |a| a.vopc("v_cmp_gt_u32", S(8), V(3)),
        &["v_cmp_gt_u32_e32 vcc_lo, s8, v3"],
    );
    check(
        |a| a.vop3("v_cmp_ge_u32", S(10), &[V(3), S(8)], 0),
        &["v_cmp_ge_u32_e64 s10, v3, s8"],
    );
    check(
        |a| a.vop3("v_mul_lo_u32", V(5), &[V(3), S(8)], 0),
        &["v_mul_lo_u32 v5, v3, s8"],
    );
    check(
        |a| a.vop3("v_fma_f32", V(5), &[V(3), F(0.5), V(4)], 0b100),
        &["v_fma_f32 v5, v3, 0.5, -v4"],
    );
    check(
        |a| a.vop3("v_add_f32", V(5), &[S(3), S(4)], 0),
        &["v_add_f32_e64 v5, s3, s4"],
    );
    check(
        |a| a.vop3("v_cndmask_b32", V(5), &[V(1), V(2), S(10)], 0),
        &["v_cndmask_b32_e64 v5, v1, v2, s10"],
    );
    check(
        |a| a.vop3b("v_add_co_u32", V(6), VccLo, &[S(4), V(5)]),
        &["v_add_co_u32 v6, vcc_lo, s4, v5"],
    );
}

#[test]
fn memory() {
    check(
        |a| a.global("global_store_dword", 0, 3, 4, Some(6), 0),
        &["global_store_dword v3, v4, s[6:7]"],
    );
    check(
        |a| a.global("global_store_byte", 0, 3, 4, Some(6), 2),
        &["global_store_byte v3, v4, s[6:7] offset:2"],
    );
    check(
        |a| a.global("global_load_dword", 7, 2, 0, None, -4),
        &["global_load_dword v7, v[2:3], off offset:-4"],
    );
    check(
        |a| a.global("global_atomic_add", 7, 3, 4, Some(6), 0),
        &["global_atomic_add v7, v3, v4, s[6:7] glc"],
    );
    check(
        |a| a.ds("ds_write_b32", 0, 3, 4, 16),
        &["ds_write_b32 v3, v4 offset:16"],
    );
    check(|a| a.ds("ds_read_b32", 5, 3, 0, 0), &["ds_read_b32 v5, v3"]);
    check(
        |a| a.smem_soff("s_load_dword", 5, 2, 7, 0),
        &["s_load_dword s5, s[2:3], s7"],
    );
    check(
        |a| a.vop1("v_readfirstlane_b32", S(9), V(4)),
        &["v_readfirstlane_b32 s9, v4"],
    );
    check(
        |a| a.ds("ds_min_rtn_i32", 5, 3, 4, 8),
        &["ds_min_rtn_i32 v5, v3, v4 offset:8"],
    );
    check(
        |a| a.ds("ds_wrxchg_rtn_b32", 5, 3, 4, 0),
        &["ds_wrxchg_rtn_b32 v5, v3, v4"],
    );
    check(
        |a| a.global("global_atomic_swap", 7, 3, 4, Some(6), 0),
        &["global_atomic_swap v7, v3, v4, s[6:7] glc"],
    );
    check(
        |a| {
            a.sopk("s_waitcnt_vscnt", Opnd::Null, 0);
            a.sopp("s_barrier", 0);
        },
        &["s_waitcnt_vscnt null, 0x0", "s_barrier"],
    );
}

#[test]
#[should_panic(expected = "does not exist on RDNA 2")]
fn mad_refused() {
    Asm::new().vop3("v_mad_f32", V(1), &[V(1), V(2), V(3)], 0);
}
