#!/usr/bin/env python3
"""Generates crates/neo-amd/src/ops.rs: GFX10 opcode numbers for the instructions neo emits,
taken from LLVM 21 by assembling one example of each (gfx1030, wave32).
Usage: python3 tools/gen_ops.py > src/ops.rs"""
import subprocess, re

MC = "/usr/bin/llvm-mc-21"
# (table, opcode bit position in dword 0, width, example)
POS = {"SOP2": (23, 7), "SOPK": (23, 5), "SOP1": (8, 8), "SOPC": (16, 7), "SOPP": (16, 7),
       "SMEM": (18, 8), "VOP2": (25, 6), "VOP1": (9, 8), "VOPC": (17, 8), "VOP3": (16, 10),
       "DS": (18, 8), "FLAT": (18, 7)}
EX = {
 "SOP2": ["s_add_u32 s1, s2, s3", "s_sub_u32 s1, s2, s3", "s_add_i32 s1, s2, s3", "s_sub_i32 s1, s2, s3",
          "s_addc_u32 s1, s2, s3", "s_min_i32 s1, s2, s3", "s_min_u32 s1, s2, s3", "s_max_i32 s1, s2, s3",
          "s_max_u32 s1, s2, s3", "s_cselect_b32 s1, s2, s3", "s_and_b32 s1, s2, s3", "s_or_b32 s1, s2, s3",
          "s_xor_b32 s1, s2, s3", "s_andn2_b32 s1, s2, s3", "s_orn2_b32 s1, s2, s3", "s_lshl_b32 s1, s2, s3",
          "s_lshr_b32 s1, s2, s3", "s_ashr_i32 s1, s2, s3", "s_mul_i32 s1, s2, s3", "s_mul_hi_u32 s1, s2, s3",
          "s_bfe_u32 s1, s2, s3", "s_xnor_b32 s1, s2, s3", "s_nand_b32 s1, s2, s3"],
 "SOPK": ["s_movk_i32 s1, 0x10", "s_addk_i32 s1, 0x10", "s_mulk_i32 s1, 0x10", "s_waitcnt_vscnt null, 0x0"],
 "SOP1": ["s_mov_b32 s1, s2", "s_mov_b64 s[2:3], s[4:5]", "s_not_b32 s1, s2", "s_and_saveexec_b32 s1, s2",
          "s_or_saveexec_b32 s1, s2", "s_andn2_saveexec_b32 s1, s2", "s_brev_b32 s1, s2", "s_ff1_i32_b32 s1, s2",
          "s_bcnt1_i32_b32 s1, s2"],
 "SOPC": ["s_cmp_eq_u32 s1, s2", "s_cmp_lg_u32 s1, s2", "s_cmp_gt_u32 s1, s2", "s_cmp_ge_u32 s1, s2",
          "s_cmp_lt_u32 s1, s2", "s_cmp_le_u32 s1, s2", "s_cmp_eq_i32 s1, s2", "s_cmp_lg_i32 s1, s2",
          "s_cmp_gt_i32 s1, s2", "s_cmp_ge_i32 s1, s2", "s_cmp_lt_i32 s1, s2", "s_cmp_le_i32 s1, s2"],
 "SOPP": ["s_nop 0", "s_endpgm", "s_branch 0", "s_cbranch_scc0 0", "s_cbranch_scc1 0", "s_cbranch_vccz 0",
          "s_cbranch_vccnz 0", "s_cbranch_execz 0", "s_cbranch_execnz 0", "s_barrier", "s_waitcnt 0",
          "s_code_end"],
 "SMEM": ["s_load_dword s1, s[2:3], 0x0", "s_load_dwordx2 s[2:3], s[2:3], 0x0", "s_load_dwordx4 s[4:7], s[2:3], 0x0",
          "s_load_dwordx8 s[4:11], s[2:3], 0x0"],
 "VOP2": [f"{n}_e32 v1, v2, v3" for n in [
          "v_cndmask_b32", "v_add_f32", "v_sub_f32", "v_subrev_f32", "v_mul_f32", "v_mul_u32_u24", "v_min_f32",
          "v_max_f32", "v_min_i32", "v_max_i32", "v_min_u32", "v_max_u32", "v_lshrrev_b32", "v_ashrrev_i32",
          "v_lshlrev_b32", "v_and_b32", "v_or_b32", "v_xor_b32", "v_add_nc_u32", "v_sub_nc_u32",
          "v_subrev_nc_u32", "v_fmac_f32"]],
 "VOP1": [f"{n}_e32 v1, v2" for n in [
          "v_mov_b32", "v_cvt_f32_i32", "v_cvt_f32_u32", "v_cvt_u32_f32", "v_cvt_i32_f32", "v_fract_f32",
          "v_trunc_f32", "v_ceil_f32", "v_rndne_f32", "v_floor_f32", "v_exp_f32", "v_log_f32", "v_rcp_f32",
          "v_rcp_iflag_f32", "v_rsq_f32", "v_sqrt_f32", "v_sin_f32", "v_cos_f32", "v_not_b32", "v_bfrev_b32",
          "v_cvt_f32_ubyte0"]] + ["v_readfirstlane_b32 s1, v2", "v_nop"],
 "VOPC": [f"{n}_e32 vcc_lo, v1, v2" for n in [
          f"v_cmp_{c}_{t}" for t in ["f32", "i32", "u32"] for c in ["lt", "eq", "le", "gt", "lg" if t == "f32" else "ne", "ge"]]
          + ["v_cmp_neq_f32", "v_cmp_nlt_f32", "v_cmp_u_f32", "v_cmp_o_f32"]],
 "VOP3": ["v_fma_f32 v1, v2, v3, v4", "v_mul_lo_u32 v1, v2, v3", "v_mul_hi_u32 v1, v2, v3", "v_mul_hi_i32 v1, v2, v3",
          "v_bfe_u32 v1, v2, v3, v4", "v_bfe_i32 v1, v2, v3, v4", "v_lshl_add_u32 v1, v2, v3, v4",
          "v_add3_u32 v1, v2, v3, v4", "v_lshl_or_b32 v1, v2, v3, v4", "v_and_or_b32 v1, v2, v3, v4",
          "v_min3_f32 v1, v2, v3, v4", "v_max3_f32 v1, v2, v3, v4", "v_med3_f32 v1, v2, v3, v4",
          "v_cvt_pkrtz_f16_f32 v1, v2, v3", "v_readlane_b32 s1, v2, s3", "v_writelane_b32 v1, s2, s3",
          "v_add_co_u32 v1, vcc_lo, v2, v3", "v_sub_co_u32 v1, vcc_lo, v2, v3",
          "v_add_co_ci_u32_e64 v1, vcc_lo, v2, v3, vcc_lo", "v_div_scale_f32 v1, vcc_lo, v2, v3, v4",
          "v_div_fmas_f32 v1, v2, v3, v4", "v_div_fixup_f32 v1, v2, v3, v4", "v_ldexp_f32 v1, v2, v3",
          "v_mad_u64_u32 v[1:2], s3, v3, v4, v[5:6]", "v_lshlrev_b64 v[1:2], v3, v[4:5]"],
 "DS": ["ds_write_b32 v1, v2", "ds_read_b32 v1, v2", "ds_add_u32 v1, v2", "ds_min_u32 v1, v2", "ds_max_u32 v1, v2",
        "ds_min_i32 v1, v2", "ds_max_i32 v1, v2", "ds_add_rtn_u32 v1, v2, v3", "ds_write_b8 v1, v2",
        "ds_read_u8 v1, v2", "ds_write_b64 v1, v[2:3]", "ds_read_b64 v[1:2], v3", "ds_write_b128 v1, v[2:5]",
        "ds_read_b128 v[1:4], v5", "ds_min_rtn_u32 v1, v2, v3", "ds_max_rtn_u32 v1, v2, v3",
        "ds_min_rtn_i32 v1, v2, v3", "ds_max_rtn_i32 v1, v2, v3", "ds_and_rtn_b32 v1, v2, v3",
        "ds_or_rtn_b32 v1, v2, v3", "ds_xor_rtn_b32 v1, v2, v3", "ds_wrxchg_rtn_b32 v1, v2, v3",
        "ds_sub_rtn_u32 v1, v2, v3"],
 "FLAT": ["global_load_ubyte v1, v2, s[2:3]", "global_load_sbyte v1, v2, s[2:3]", "global_load_dword v1, v2, s[2:3]",
          "global_load_dwordx2 v[1:2], v2, s[2:3]", "global_load_dwordx4 v[1:4], v2, s[2:3]",
          "global_store_byte v1, v2, s[2:3]", "global_store_dword v1, v2, s[2:3]",
          "global_store_dwordx2 v1, v[2:3], s[2:3]", "global_store_dwordx4 v1, v[2:5], s[2:3]",
          "global_atomic_add v1, v2, v3, s[2:3] glc", "global_atomic_umin v1, v2, v3, s[2:3] glc",
          "global_atomic_smin v1, v2, v3, s[2:3] glc", "global_atomic_umax v1, v2, v3, s[2:3] glc",
          "global_atomic_smax v1, v2, v3, s[2:3] glc", "global_atomic_and v1, v2, v3, s[2:3] glc",
          "global_atomic_or v1, v2, v3, s[2:3] glc", "global_atomic_xor v1, v2, v3, s[2:3] glc",
          "global_atomic_swap v1, v2, v3, s[2:3] glc", "global_atomic_sub v1, v2, v3, s[2:3] glc"],
}

def encode(line):
    r = subprocess.run([MC, "-arch=amdgcn", "-mcpu=gfx1030", "-mattr=+wavefrontsize32", "-show-encoding"],
                       input=line + "\n", capture_output=True, text=True)
    m = re.search(r"encoding: \[([^\]]*)\]", r.stdout)
    if not m:
        raise SystemExit(f"llvm-mc refused `{line}`:\n{r.stderr}")
    b = [int(x, 16) for x in m.group(1).split(",")]
    return int.from_bytes(bytes(b[:4]), "little")

out = ["// Generated by tools/gen_ops.py from LLVM 21 (gfx1030, wave32); do not edit.",
       "// GFX10 opcode numbers for the instructions neo emits, by LLVM name (without _e32/_e64).", ""]
for table, lines in EX.items():
    pos, width = POS[table]
    out.append(f"pub static {table}: &[(&str, u32)] = &[")
    for line in lines:
        name = line.split()[0]
        name = re.sub(r"_e(32|64)$", "", name)
        w0 = encode(line)
        op = (w0 >> pos) & ((1 << width) - 1)
        out.append(f'    ("{name}", {op:#x}),')
    out.append("];")
    out.append("")
print("\n".join(out))
