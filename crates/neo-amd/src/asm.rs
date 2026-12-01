//! GFX10-form (RDNA 1/2) instruction encoder.
//!
//! Neo emits one instruction form, the GFX10 encoding that amd-direct's lowerers take as input:
//! `rdna2::lower` re-targets it to the Ryzen iGPU (gfx1036), `rdna4::lower` to the RX 9070 /
//! 9060 XT (gfx1200/gfx1201). Opcodes are looked up by their LLVM names in amd-direct's
//! generated gfx1013 tables, so a typo is an error, not a wrong instruction. Instructions that
//! RDNA 2 removed (`v_mad_f32`, `v_mac_f32`, `v_madmk_f32`, `v_madak_f32`) are refused.

use crate::ops;
use std::collections::HashMap;

/// An instruction operand in GFX10 source-operand terms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Opnd {
    S(u32),
    V(u32),
    VccLo,
    ExecLo,
    M0,
    Null,
    /// A 32-bit integer: inline constant when it fits (-16..=64), otherwise a literal dword.
    I(i32),
    /// A 32-bit float: inline constant for 0, ±0.5, ±1, ±2, ±4, otherwise a literal dword.
    F(f32),
    /// SCC as a source (VOP3 cndmask etc. take a lane mask instead; this is for s_cselect).
    Scc,
}

pub use Opnd::*;

impl Opnd {
    /// The 9-bit source field value and the literal dword it needs, if any.
    pub fn src(self) -> (u32, Option<u32>) {
        match self {
            S(n) => {
                assert!(n <= 105, "SGPR s{n} out of range");
                (n, None)
            }
            V(n) => {
                assert!(n <= 255, "VGPR v{n} out of range");
                (256 + n, None)
            }
            VccLo => (106, None),
            M0 => (124, None),
            Null => (125, None),
            ExecLo => (126, None),
            Scc => (253, None),
            I(v) if (0..=64).contains(&v) => (128 + v as u32, None),
            I(v) if (-16..=-1).contains(&v) => (192 + (-v) as u32, None),
            I(v) => (255, Some(v as u32)),
            F(f) => {
                let inline = [
                    (0.5f32, 240u32),
                    (-0.5, 241),
                    (1.0, 242),
                    (-1.0, 243),
                    (2.0, 244),
                    (-2.0, 245),
                    (4.0, 246),
                    (-4.0, 247),
                    (f32::from_bits(0x3E22_F983), 248),
                ];
                if f.to_bits() == 0 {
                    return (128, None);
                }
                for (v, code) in inline {
                    if f.to_bits() == v.to_bits() {
                        return (code, None);
                    }
                }
                (255, Some(f.to_bits()))
            }
        }
    }

    fn sdst(self) -> u32 {
        match self {
            S(n) => n,
            VccLo => 106,
            M0 => 124,
            Null => 125,
            ExecLo => 126,
            other => panic!("{other:?} is not a scalar destination"),
        }
    }

    fn vgpr(self) -> u32 {
        match self {
            V(n) => n,
            other => panic!("{other:?} is not a VGPR"),
        }
    }

    pub fn is_vgpr(self) -> bool {
        matches!(self, V(_))
    }
}

fn find(table: &[(&str, u32)], name: &str) -> Option<u32> {
    table.iter().find(|(n, _)| *n == name).map(|(_, op)| *op)
}

fn op_in(table: &[(&str, u32)], name: &str, what: &str) -> u32 {
    find(table, name).unwrap_or_else(|| panic!("`{name}` is not a GFX10 {what} instruction"))
}

const REMOVED_ON_RDNA2: [&str; 4] = ["v_mad_f32", "v_mac_f32", "v_madmk_f32", "v_madak_f32"];

fn check_name(name: &str) {
    for r in REMOVED_ON_RDNA2 {
        if name == r || name.starts_with(&format!("{r}_")) {
            panic!(
                "`{name}` does not exist on RDNA 2 and later; use v_fma_f32 or v_mul_f32 + v_add_f32"
            );
        }
    }
}

/// VOP3 opcode for a VOP3-only name, or the VOP3 (e64) form of a VOP1/VOP2/VOPC name.
fn vop3_op(name: &str) -> u32 {
    check_name(name);
    let base = name.strip_suffix("_e64").unwrap_or(name);
    if let Some(op) = find(ops::VOP3, base) {
        return op;
    }
    if let Some(op) = find(ops::VOPC, base) {
        return op;
    }
    if let Some(op) = find(ops::VOP2, base) {
        return 0x100 + op;
    }
    if let Some(op) = find(ops::VOP1, base) {
        return 0x180 + op;
    }
    panic!("`{name}` has no GFX10 VOP3 encoding")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Label(pub u32);

/// Assembles a program: instructions, labels, and SOPP branch fix-ups.
#[derive(Default)]
pub struct Asm {
    pub words: Vec<u32>,
    labels: HashMap<Label, usize>,
    fixups: Vec<(usize, Label)>,
    next_label: u32,
}

impl Asm {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn new_label(&mut self) -> Label {
        self.next_label += 1;
        Label(self.next_label)
    }

    pub fn bind(&mut self, l: Label) {
        let prev = self.labels.insert(l, self.words.len());
        assert!(prev.is_none(), "label {l:?} bound twice");
    }

    fn push_lit(&mut self, lits: &[Option<u32>]) {
        let mut seen: Option<u32> = None;
        for l in lits.iter().flatten() {
            match seen {
                None => seen = Some(*l),
                Some(s) => assert_eq!(
                    s, *l,
                    "GFX10 allows only one distinct literal per instruction"
                ),
            }
        }
        if let Some(l) = seen {
            self.words.push(l);
        }
    }

    // ---- scalar ALU ----

    pub fn sop2(&mut self, name: &str, dst: Opnd, a: Opnd, b: Opnd) {
        let op = op_in(ops::SOP2, name, "SOP2");
        let ((s0, l0), (s1, l1)) = (a.src(), b.src());
        assert!(s0 < 256 && s1 < 256, "SOP2 sources must be scalar");
        self.words
            .push((0b10 << 30) | (op << 23) | (dst.sdst() << 16) | (s1 << 8) | s0);
        self.push_lit(&[l0, l1]);
    }

    pub fn sop1(&mut self, name: &str, dst: Opnd, a: Opnd) {
        let op = op_in(ops::SOP1, name, "SOP1");
        let (s0, l0) = a.src();
        assert!(s0 < 256, "SOP1 source must be scalar");
        self.words
            .push((0b1_0111_1101 << 23) | (dst.sdst() << 16) | (op << 8) | s0);
        self.push_lit(&[l0]);
    }

    pub fn sopk(&mut self, name: &str, dst: Opnd, simm16: u16) {
        let op = op_in(ops::SOPK, name, "SOPK");
        self.words
            .push((0b1011 << 28) | (op << 23) | (dst.sdst() << 16) | simm16 as u32);
    }

    pub fn sopc(&mut self, name: &str, a: Opnd, b: Opnd) {
        let op = op_in(ops::SOPC, name, "SOPC");
        let ((s0, l0), (s1, l1)) = (a.src(), b.src());
        assert!(s0 < 256 && s1 < 256, "SOPC sources must be scalar");
        self.words
            .push((0b1_0111_1110 << 23) | (op << 16) | (s1 << 8) | s0);
        self.push_lit(&[l0, l1]);
    }

    pub fn sopp(&mut self, name: &str, simm16: u16) {
        let op = op_in(ops::SOPP, name, "SOPP");
        self.words
            .push((0b1_0111_1111 << 23) | (op << 16) | simm16 as u32);
    }

    /// A SOPP branch (`s_branch`, `s_cbranch_execz`, `s_cbranch_scc0`, ...) to `target`.
    pub fn branch(&mut self, name: &str, target: Label) {
        self.fixups.push((self.words.len(), target));
        self.sopp(name, 0);
    }

    /// `s_waitcnt` with GFX10 counters; `None` leaves a counter unchecked.
    pub fn waitcnt(&mut self, vm: Option<u32>, lgkm: Option<u32>) {
        let vm = vm.unwrap_or(63).min(63);
        let lgkm = lgkm.unwrap_or(63).min(63);
        let exp = 7;
        let simm = (vm & 0xF) | ((vm >> 4) << 14) | (exp << 4) | (lgkm << 8);
        self.sopp("s_waitcnt", simm as u16);
    }

    pub fn endpgm(&mut self) {
        self.sopp("s_endpgm", 0);
    }

    // ---- scalar memory ----

    /// `s_load_dword*` / `s_buffer_load_dword*`: `sdata` first SGPR, `sbase` even SGPR pair base.
    pub fn smem(&mut self, name: &str, sdata: u32, sbase: u32, offset: u32) {
        let op = op_in(ops::SMEM, name, "SMEM");
        assert!(sbase % 2 == 0, "SMEM base must be an even SGPR");
        assert!(offset < (1 << 20), "SMEM offset too large");
        self.words
            .push((0b111101 << 26) | (op << 18) | (sdata << 6) | (sbase >> 1));
        self.words.push((125 << 25) | offset);
    }

    /// `s_load_dword*` at `sbase` + `soffset` (an SGPR) + `offset`.
    pub fn smem_soff(&mut self, name: &str, sdata: u32, sbase: u32, soffset: u32, offset: u32) {
        let op = op_in(ops::SMEM, name, "SMEM");
        assert!(sbase % 2 == 0, "SMEM base must be an even SGPR");
        assert!(offset < (1 << 20), "SMEM offset too large");
        self.words
            .push((0b111101 << 26) | (op << 18) | (sdata << 6) | (sbase >> 1));
        self.words.push((soffset << 25) | offset);
    }

    // ---- vector ALU ----

    pub fn vop1(&mut self, name: &str, dst: Opnd, a: Opnd) {
        check_name(name);
        let op = op_in(ops::VOP1, name, "VOP1");
        let (s0, l0) = a.src();
        // v_readfirstlane_b32 writes an SGPR through the vdst field.
        let d = if name.starts_with("v_readfirstlane") { dst.sdst() } else { dst.vgpr() };
        self.words.push((0b0111111 << 25) | (d << 17) | (op << 9) | s0);
        self.push_lit(&[l0]);
    }

    /// VOP2 needs `b` in a VGPR; use [`Asm::vop3`] otherwise.
    pub fn vop2(&mut self, name: &str, dst: Opnd, a: Opnd, b: Opnd) {
        check_name(name);
        let op = op_in(ops::VOP2, name, "VOP2");
        let (s0, l0) = a.src();
        self.words
            .push((op << 25) | (dst.vgpr() << 17) | (b.vgpr() << 9) | s0);
        self.push_lit(&[l0]);
    }

    /// VOPC (e32): the result goes to VCC_LO (wave32).
    pub fn vopc(&mut self, name: &str, a: Opnd, b: Opnd) {
        let op = op_in(ops::VOPC, name, "VOPC");
        let (s0, l0) = a.src();
        self.words
            .push((0b0111110 << 25) | (op << 17) | (b.vgpr() << 9) | s0);
        self.push_lit(&[l0]);
    }

    /// VOP3 (e64) with up to three sources. `dst` is a VGPR, or an SGPR for compares and
    /// `v_readlane`-style results. `neg` is a per-source sign flip bit mask.
    pub fn vop3(&mut self, name: &str, dst: Opnd, srcs: &[Opnd], neg: u32) {
        let op = vop3_op(name);
        let d = match dst {
            V(n) => n,
            other => other.sdst(),
        };
        let mut f = [0u32; 3];
        let mut lits = [None; 3];
        for (i, s) in srcs.iter().enumerate() {
            let (code, lit) = s.src();
            f[i] = code;
            lits[i] = lit;
        }
        self.words.push((0b110101 << 26) | (op << 16) | d);
        self.words
            .push(((neg & 7) << 29) | (f[2] << 18) | (f[1] << 9) | f[0]);
        self.push_lit(&lits);
    }

    /// VOP3b (carry-out forms such as `v_add_co_u32`, `v_div_scale_f32`): `sdst` receives the
    /// carry / flag lane mask.
    pub fn vop3b(&mut self, name: &str, dst: Opnd, sdst: Opnd, srcs: &[Opnd]) {
        let op = vop3_op(name);
        let mut f = [0u32; 3];
        let mut lits = [None; 3];
        for (i, s) in srcs.iter().enumerate() {
            let (code, lit) = s.src();
            f[i] = code;
            lits[i] = lit;
        }
        self.words
            .push((0b110101 << 26) | (op << 16) | (sdst.sdst() << 8) | dst.vgpr());
        self.words.push((f[2] << 18) | (f[1] << 9) | f[0]);
        self.push_lit(&lits);
    }

    // ---- vector memory ----

    /// `global_*`: with `saddr` = Some(even SGPR) the address is saddr + 32-bit `vaddr` offset;
    /// with None, `vaddr` is a 64-bit VGPR pair. `vdst` for loads, `data` for stores/atomics.
    pub fn global(
        &mut self,
        name: &str,
        vdst: u32,
        vaddr: u32,
        data: u32,
        saddr: Option<u32>,
        offset: i32,
    ) {
        let op = op_in(ops::FLAT, name, "FLAT/GLOBAL");
        assert!(
            (-2048..2048).contains(&offset),
            "global offset out of range"
        );
        let glc = name.contains("atomic") as u32; // return the pre-op value for atomics
        let sa = saddr.unwrap_or(125);
        self.words.push(
            (0b110111 << 26) | (op << 18) | (glc << 16) | (2 << 14) | (offset as u32 & 0xFFF),
        );
        self.words
            .push((vdst << 24) | (sa << 16) | (data << 8) | vaddr);
    }

    /// LDS: `ds_read_b32` (vdst, addr), `ds_write_b32` (addr, data0), `ds_add_u32`, ...
    pub fn ds(&mut self, name: &str, vdst: u32, addr: u32, data0: u32, offset: u16) {
        let op = op_in(ops::DS, name, "DS");
        self.words
            .push((0b110110 << 26) | (op << 18) | offset as u32);
        self.words.push((vdst << 24) | (data0 << 8) | addr);
    }

    /// Resolves branch targets. Returns the code dwords.
    pub fn finish(mut self) -> Vec<u32> {
        for (at, l) in std::mem::take(&mut self.fixups) {
            let target = *self
                .labels
                .get(&l)
                .unwrap_or_else(|| panic!("label {l:?} never bound"));
            let delta = target as i64 - (at as i64 + 1);
            assert!(
                (-32768..32768).contains(&delta),
                "branch out of simm16 range"
            );
            self.words[at] = (self.words[at] & 0xFFFF_0000) | (delta as i16 as u16 as u32);
        }
        self.words
    }
}
