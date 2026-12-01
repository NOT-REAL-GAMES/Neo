//! neo IR -> GFX10-form machine code: instruction selection, EXEC-mask control flow, wait
//! counts, linear-scan register allocation, hazard fix-ups.
//!
//! Values that are the same in every lane (parameters, block ids, block sizes, constants and
//! arithmetic on them) live in SGPRs and use the scalar ALU; per-lane values live in VGPRs.
//! Booleans are wave32 lane masks in SGPRs. Mutable variables are VGPRs (lane masks for bool),
//! written under the current EXEC mask, so divergent assignments merge without phi nodes.
//!
//! Divergent control flow: `if` saves EXEC and ANDs in the condition; lanes that `return`,
//! `break` or `continue` are collected in masks and kept off when EXEC is restored at the end of
//! each region; a region whose EXEC becomes empty is skipped with `s_cbranch_execz`.

use crate::asm::{Asm, Label, Opnd, Opnd::*};
use crate::kernel::{FIRST_FREE_SGPR, FIRST_FREE_VGPR, Kernel, SGPR_TGID, VGPR_TID};
use neo_lang::ir::{Atomic, Bin, Builtin, Cmp, Func, Math, Node, Op, Ty, Un, Val, Var};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VR(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cls {
    S,
    V,
}

/// A machine operand: a virtual register (32-bit, or the first of an SGPR pair) or a fixed one.
#[derive(Clone, Copy, Debug, PartialEq)]
enum MO {
    R(VR),
    P(Opnd),
    /// Dword `.1` of a multi-dword virtual register (a merged load's result).
    Sub(VR, u8),
}

#[derive(Clone, Debug)]
enum MI {
    Sop2(&'static str, MO, MO, MO),
    Sop1(&'static str, MO, MO),
    /// s_cmp_*: sets SCC only; must sit right before the branch that reads it.
    Scmp(&'static str, MO, MO),
    Smem(&'static str, VR, u32),
    /// Scalar load from a buffer: name, sdst, base pair, SGPR offset (or none), imm offset
    Sload(&'static str, VR, VR, Option<VR>, u32),
    Vop1(&'static str, MO, MO),
    Vop2(&'static str, MO, MO, MO),
    Vop3(&'static str, MO, Vec<MO>, u32),
    Vop3b(&'static str, MO, MO, Vec<MO>),
    /// name, vdst, vaddr (32-bit offset), saddr pair, imm offset
    Gload(&'static str, MO, MO, VR, i32),
    /// name, vaddr, data, saddr pair, imm offset
    Gstore(&'static str, MO, MO, VR, i32),
    /// Returning global atomic: name, vdst, vaddr, data, saddr pair, imm offset
    Gatomic(&'static str, MO, MO, MO, VR, i32),
    /// LDS: name, vdst (loads and returning atomics), address, data, imm offset
    Ds(&'static str, Option<MO>, MO, Option<MO>, u16),
    /// Workgroup barrier (waits for this wave's memory operations first).
    Barrier,
    Branch(&'static str, Label),
    Bind(Label),
    LoopBegin,
    LoopEnd,
    Wait {
        vm: bool,
        lgkm: bool,
    },
    End,
}

impl MI {
    /// (defs, uses) virtual registers.
    fn regs(&self) -> (Vec<VR>, Vec<VR>) {
        let r = |m: &MO| match m {
            MO::R(v) | MO::Sub(v, _) => Some(*v),
            MO::P(_) => None,
        };
        let rs = |ms: &[MO]| ms.iter().filter_map(r).collect::<Vec<_>>();
        match self {
            MI::Sop2(_, d, a, b) | MI::Vop2(_, d, a, b) => (rs(&[*d]), rs(&[*a, *b])),
            MI::Sop1(_, d, a) | MI::Vop1(_, d, a) => (rs(&[*d]), rs(&[*a])),
            MI::Scmp(_, a, b) => (vec![], rs(&[*a, *b])),
            MI::Smem(_, d, _) => (vec![*d], vec![]),
            MI::Sload(_, d, b, o, _) => (vec![*d], [Some(*b), *o].into_iter().flatten().collect()),
            MI::Vop3(_, d, s, _) => (rs(&[*d]), rs(s)),
            MI::Vop3b(_, d, sd, s) => (rs(&[*d, *sd]), rs(s)),
            MI::Gload(_, d, a, s, _) => (rs(&[*d]), [rs(&[*a]), vec![*s]].concat()),
            MI::Gstore(_, a, dat, s, _) => (vec![], [rs(&[*a, *dat]), vec![*s]].concat()),
            MI::Gatomic(_, d, a, dat, s, _) => (rs(&[*d]), [rs(&[*a, *dat]), vec![*s]].concat()),
            MI::Ds(_, d, a, dat, _) => (
                d.iter().filter_map(r).collect(),
                [Some(*a), *dat].iter().flatten().filter_map(r).collect(),
            ),
            _ => (vec![], vec![]),
        }
    }
}

/// Where an IR value lives.
#[derive(Clone, Debug)]
enum Loc {
    /// A constant; `bool` = interpret as f32 when it becomes an operand.
    Imm(u32, bool),
    S(VR),
    V(VR),
    /// A fixed register (thread ids, workgroup ids).
    Fixed(Opnd),
    /// A wave32 lane mask in an SGPR.
    Mask(VR),
    /// A global pointer: SGPR pair base + 32-bit byte offset.
    /// (the offset is a value plus a constant, kept apart so it can go in the instruction)
    Ptr(VR, Box<Loc>, u32),
    /// A workgroup-shared (LDS) pointer: 32-bit byte address.
    Lds(Box<Loc>),
}

impl Loc {
    fn uniform(&self) -> bool {
        matches!(self, Loc::Imm(..) | Loc::S(_)) || matches!(self, Loc::Fixed(S(_)))
    }
    fn is_vgpr(&self) -> bool {
        matches!(self, Loc::V(_)) || matches!(self, Loc::Fixed(V(_)))
    }
}

struct Region {
    exit: Label,
}

/// A loop being emitted. Lanes leave a divergent loop through the `brk`/`cont` masks; a uniform
/// loop (every lane runs the same iterations, no `return` inside) jumps instead.
enum LoopCx {
    Masks { brk: VR, cont: VR },
    Jumps { latch: Label, exit: Label },
}

struct Sel<'f> {
    f: &'f Func,
    mi: Vec<MI>,
    vrs: Vec<(Cls, u8)>,
    loc: HashMap<Val, Loc>,
    vars: HashMap<Var, VR>,
    uses: HashMap<Val, u32>,
    builtins: HashMap<(Builtin, u8), VR>,
    ret: Option<VR>,
    regions: Vec<Region>,
    loops: Vec<LoopCx>,
    next_label: u32,
    uni: crate::uniform::Uniformity,
    /// ReadVars whose uses all come before the next write of the variable: they use the
    /// variable's register directly instead of a copy.
    direct: HashSet<Val>,
    var_regs: HashSet<VR>,
    /// Keep every variable in VGPRs (the fallback when SGPRs run out).
    no_svars: bool,
    /// A uniform integer compare whose only use is the `if` right after it: emitted there as
    /// s_cmp + s_cbranch_scc instead of a lane mask.
    fused: Option<(Val, &'static str, Cmp, Val, Val)>,
}

type R<T> = Result<T, String>;

/// The GPU generation code is built for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// RDNA 2 (the Ryzen iGPU, gfx1036): the code generator's native GFX10 form.
    Rdna2,
    /// RDNA 4 (RX 9070 = gfx1201, RX 9060 XT = gfx1200): GFX10 form re-encoded by amd-direct's
    /// `rdna4::lower`, with the thread ids unpacked from v0 first.
    Rdna4,
}

pub fn compile(f: &Func) -> R<Kernel> {
    compile_for(f, Target::Rdna2)
}

pub fn compile_for(f: &Func, target: Target) -> R<Kernel> {
    let f = &crate::opt::licm(&crate::opt::cse(f));
    if std::env::var_os("NEO_DUMP_IR").is_some() {
        eprintln!("{f}");
    }
    match compile_with(f, target, false) {
        Err(e) if e.contains("out of scalar registers") => compile_with(f, target, true),
        r => r,
    }
}

fn compile_with(f: &Func, target: Target, no_svars: bool) -> R<Kernel> {
    let mut s = Sel {
        uni: crate::uniform::Uniformity::analyze(f),
        direct: HashSet::new(),
        var_regs: HashSet::new(),
        no_svars,
        fused: None,
        f,
        mi: vec![],
        vrs: vec![],
        loc: HashMap::new(),
        vars: HashMap::new(),
        uses: HashMap::new(),
        builtins: HashMap::new(),
        ret: None,
        regions: vec![],
        loops: vec![],
        next_label: 0,
    };
    count_uses(&f.body, &mut s.uses);
    if std::env::var_os("NEO_NO_DIRECT").is_none() {
        direct_reads(&f.body, &s.uses, &mut s.direct);
    }
    if target == Target::Rdna4 {
        // GFX11+ pass the thread ids packed in v0 (10 bits each); GFX10 passes v0, v1, v2.
        let v = |n| MO::P(V(n));
        s.mi.push(MI::Vop3("v_bfe_u32", v(2), vec![v(0), MO::P(I(20)), MO::P(I(10))], 0));
        s.mi.push(MI::Vop3("v_bfe_u32", v(1), vec![v(0), MO::P(I(10)), MO::P(I(10))], 0));
        s.mi.push(MI::Vop2("v_and_b32", v(0), MO::P(I(0x3FF)), v(0)));
    }
    if has_return(&f.body) {
        let r = s.sreg();
        s.mi.push(MI::Sop1("s_mov_b32", MO::R(r), MO::P(I(0))));
        s.ret = Some(r);
    }
    s.preload_builtins(&f.body);
    let end = s.label();
    s.regions.push(Region { exit: end });
    s.nodes(&f.body)?;
    s.mi.push(MI::Bind(end));
    s.mi.push(MI::End);
    let mi = merge_loads(s.mi, &mut s.vrs);
    let mi = insert_waits(hoist_scalar_loads(mi));
    let (assign, vgprs, sgprs) = allocate(&mi, &s.vrs)?;
    let mut code = emit(&mi, &assign, &s.vrs, s.next_label)?;
    let mut vgprs = vgprs;
    if target == Target::Rdna4 {
        let l = crate::hw::isa::rdna4::lower(&code).map_err(|e| format!("RDNA 4 lowering: {e}"))?;
        code = l.code[..l.code_dwords].to_vec();
        vgprs = vgprs.max(l.vgprs);
    }
    Ok(Kernel {
        name: f.name.clone(),
        code,
        vgprs,
        sgprs,
        lds_bytes: f.shared_bytes,
        params_bytes: f.params_bytes,
        params: f.params.clone(),
    })
}

/// Uses of `v` in `n` (operands, recursively), and whether `n` writes `var`.
fn uses_writes(n: &Node, v: Val, var: Var) -> (u32, bool) {
    let mut m = HashMap::new();
    count_uses(std::slice::from_ref(n), &mut m);
    (m.get(&v).copied().unwrap_or(0), writes(n, var))
}

fn writes(n: &Node, var: Var) -> bool {
    match n {
        Node::WriteVar(w, _) => *w == var,
        Node::If { then, els, .. } => then.iter().chain(els).any(|n| writes(n, var)),
        Node::Loop { body, latch } => body.iter().chain(latch).any(|n| writes(n, var)),
        _ => false,
    }
}

fn direct_reads(nodes: &[Node], uses: &HashMap<Val, u32>, out: &mut HashSet<Val>) {
    for (i, n) in nodes.iter().enumerate() {
        match n {
            Node::Def(v, Op::ReadVar(var)) => {
                let total = uses.get(v).copied().unwrap_or(0);
                let mut found = 0;
                for m in &nodes[i + 1..] {
                    if found == total {
                        break;
                    }
                    let (u, w) = uses_writes(m, *v, *var);
                    if w {
                        // `var = f(v)` reads v before writing; anything else that writes var
                        // must come after the last use.
                        if matches!(m, Node::WriteVar(..)) {
                            found += u;
                        }
                        break;
                    }
                    found += u;
                }
                if found == total {
                    out.insert(*v);
                }
            }
            Node::If { then, els, .. } => {
                direct_reads(then, uses, out);
                direct_reads(els, uses, out);
            }
            Node::Loop { body, latch } => {
                direct_reads(body, uses, out);
                direct_reads(latch, uses, out);
            }
            _ => {}
        }
    }
}

fn count_uses(nodes: &[Node], u: &mut HashMap<Val, u32>) {
    fn add(u: &mut HashMap<Val, u32>, v: &Val) {
        *u.entry(*v).or_insert(0) += 1;
    }
    for n in nodes {
        match n {
            Node::Def(_, op) => match op {
                Op::Un(_, a) | Op::Conv(a) | Op::Load(a) | Op::Math(_, a) => add(u, a),
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::PtrAdd(a, b) | Op::Atomic(_, a, b) => {
                    add(u, a);
                    add(u, b);
                }
                Op::Select(c, a, b) => {
                    add(u, c);
                    add(u, a);
                    add(u, b);
                }
                _ => {}
            },
            Node::Store { ptr, val } => {
                add(u, ptr);
                add(u, val);
            }
            Node::WriteVar(_, v) => add(u, v),
            Node::If { cond, then, els } => {
                add(u, cond);
                count_uses(then, u);
                count_uses(els, u);
            }
            Node::Loop { body, latch } => {
                count_uses(body, u);
                count_uses(latch, u);
            }
            _ => {}
        }
    }
}

fn has_return(nodes: &[Node]) -> bool {
    nodes.iter().any(|n| match n {
        Node::Return => true,
        Node::If { then, els, .. } => has_return(then) || has_return(els),
        Node::Loop { body, latch } => has_return(body) || has_return(latch),
        _ => false,
    })
}

const EXEC: MO = MO::P(ExecLo);

impl Sel<'_> {
    fn vr(&mut self, c: Cls, size: u8) -> VR {
        self.vrs.push((c, size));
        VR(self.vrs.len() as u32 - 1)
    }
    fn sreg(&mut self) -> VR {
        self.vr(Cls::S, 1)
    }
    fn vreg(&mut self) -> VR {
        self.vr(Cls::V, 1)
    }
    fn label(&mut self) -> Label {
        self.next_label += 1;
        Label(self.next_label)
    }
    fn get(&self, v: Val) -> Loc {
        self.loc
            .get(&v)
            .cloned()
            .unwrap_or_else(|| panic!("value %{} used before definition", v.0))
    }

    /// A 32-bit source operand for `loc` (constants inline or literal).
    fn mo(&mut self, l: &Loc) -> R<MO> {
        Ok(match l {
            Loc::Imm(b, true) => MO::P(F(f32::from_bits(*b))),
            Loc::Imm(b, false) => MO::P(I(*b as i32)),
            Loc::S(r) | Loc::V(r) | Loc::Mask(r) => MO::R(*r),
            Loc::Fixed(o) => MO::P(*o),
            Loc::Ptr(..) | Loc::Lds(_) => return Err("a pointer used as a number".into()),
        })
    }
    /// The operand in a VGPR, copying if needed.
    fn in_vgpr(&mut self, l: &Loc) -> R<MO> {
        if l.is_vgpr() {
            return self.mo(l);
        }
        let src = self.mo(l)?;
        let d = self.vreg();
        self.mi.push(MI::Vop1("v_mov_b32", MO::R(d), src));
        Ok(MO::R(d))
    }
    /// A lane-mask operand (bool constants become 0 / all lanes).
    fn mask(&mut self, l: &Loc) -> R<MO> {
        match l {
            Loc::Mask(r) => Ok(MO::R(*r)),
            Loc::Imm(b, _) => Ok(MO::P(I(if *b != 0 { -1 } else { 0 }))),
            _ => Err("expected a bool".into()),
        }
    }

    /// Makes VOP3 sources legal on GFX10: at most two constant-bus reads (distinct SGPRs plus
    /// one literal). Extra ones are copied to VGPRs, never the lane mask in `keep`.
    fn legal3(&mut self, srcs: Vec<MO>, keep: Option<usize>) -> Vec<MO> {
        let mut out = srcs.clone();
        let mut bus: Vec<MO> = vec![];
        let order: Vec<usize> = match keep {
            Some(k) => std::iter::once(k)
                .chain((0..srcs.len()).filter(|i| *i != k))
                .collect(),
            None => (0..srcs.len()).collect(),
        };
        for i in order {
            let m = srcs[i];
            let on_bus = match m {
                MO::R(r) | MO::Sub(r, _) => self.vrs[r.0 as usize].0 == Cls::S,
                MO::P(V(_)) => false,
                MO::P(p) => {
                    p.src().0 > 255
                        || p.src().1.is_some()
                        || matches!(p, S(_) | VccLo | ExecLo | M0)
                }
            };
            if !on_bus || bus.contains(&m) {
                continue;
            }
            let is_lit = matches!(m, MO::P(p) if p.src().1.is_some());
            let lit_used = bus
                .iter()
                .any(|b| matches!(b, MO::P(p) if p.src().1.is_some()));
            if bus.len() < 2 && !(is_lit && lit_used) {
                bus.push(m);
            } else {
                let d = self.vreg();
                self.mi.push(MI::Vop1("v_mov_b32", MO::R(d), m));
                out[i] = MO::R(d);
            }
        }
        out
    }

    /// Two-source VALU op: VOP2 when the second source is a VGPR, VOP3 otherwise.
    /// `commutes` lets it swap sources to reach the VOP2 form.
    fn valu2(&mut self, name: &'static str, a: &Loc, b: &Loc, commutes: bool) -> R<Loc> {
        let (a, b) = if commutes && !b.is_vgpr() && a.is_vgpr() {
            (b, a)
        } else {
            (a, b)
        };
        let (ma, mb) = (self.mo(a)?, self.mo(b)?);
        let d = self.vreg();
        if b.is_vgpr() {
            self.mi.push(MI::Vop2(name, MO::R(d), ma, mb));
        } else {
            let s = self.legal3(vec![ma, mb], None);
            self.mi.push(MI::Vop3(name, MO::R(d), s, 0));
        }
        Ok(Loc::V(d))
    }

    fn vop3(&mut self, name: &'static str, srcs: Vec<MO>, neg: u32) -> VR {
        let s = self.legal3(srcs, None);
        let d = self.vreg();
        self.mi.push(MI::Vop3(name, MO::R(d), s, neg));
        d
    }

    fn salu2(&mut self, name: &'static str, a: &Loc, b: &Loc) -> R<Loc> {
        let (ma, mb) = (self.mo(a)?, self.mo(b)?);
        let d = self.sreg();
        self.mi.push(MI::Sop2(name, MO::R(d), ma, mb));
        Ok(Loc::S(d))
    }

    /// Loads every block_dim / grid_dim component the kernel reads, at entry.
    fn preload_builtins(&mut self, nodes: &[Node]) {
        for n in nodes {
            match n {
                Node::Def(_, Op::Builtin(b @ (Builtin::BlockDim | Builtin::GridDim), axis)) => {
                    let key = (*b, *axis);
                    if !self.builtins.contains_key(&key) {
                        let base = self.f.params_bytes.next_multiple_of(4)
                            + if *b == Builtin::GridDim { 12 } else { 0 };
                        let r = self.kernarg("s_load_dword", 1, base + 4 * *axis as u32);
                        self.builtins.insert(key, r);
                    }
                }
                Node::If { then, els, .. } => {
                    self.preload_builtins(then);
                    self.preload_builtins(els);
                }
                Node::Loop { body, latch } => {
                    self.preload_builtins(body);
                    self.preload_builtins(latch);
                }
                _ => {}
            }
        }
    }

    fn kernarg(&mut self, name: &'static str, size: u8, offset: u32) -> VR {
        let d = self.vr(Cls::S, size);
        self.mi.push(MI::Smem(name, d, offset));
        d
    }

    // ---------------------------------------------------------------- values

    fn def(&mut self, v: Val, op: &Op) -> R<()> {
        let pure = !matches!(op, Op::Load(_) | Op::Atomic(..));
        if self.uses.get(&v).copied().unwrap_or(0) == 0 && pure {
            return Ok(());
        }
        let ty = self.f.ty(v).clone();
        let l = match op {
            Op::Const(bits) => Loc::Imm(*bits, ty == Ty::F32),
            Op::Param(i) => {
                let p = &self.f.params[*i as usize];
                match &p.ty {
                    Ty::Ptr(..) => Loc::Ptr(
                        self.kernarg("s_load_dwordx2", 2, p.offset),
                        Box::new(Loc::Imm(0, false)),
                        0,
                    ),
                    // One-byte parameters are packed: load their dword and take the byte.
                    Ty::Bool | Ty::U8 => {
                        let w = self.kernarg("s_load_dword", 1, p.offset & !3);
                        let d = self.sreg();
                        let field = (8 * (p.offset & 3)) | (8 << 16);
                        self.mi.push(MI::Sop2("s_bfe_u32", MO::R(d), MO::R(w), MO::P(I(field as i32))));
                        if p.ty == Ty::Bool {
                            self.cmp(Cmp::Ne, &Ty::U32, &Loc::S(d), &Loc::Imm(0, false))?
                        } else {
                            Loc::S(d)
                        }
                    }
                    _ => Loc::S(self.kernarg("s_load_dword", 1, p.offset)),
                }
            }
            Op::Builtin(b, axis) => match b {
                Builtin::ThreadId => Loc::Fixed(V(VGPR_TID[*axis as usize])),
                Builtin::BlockId => Loc::Fixed(S(SGPR_TGID[*axis as usize])),
                // Loaded once in the prologue (see `preload_builtins`), so the register holds the
                // value on every path, not only on the path that first read it.
                Builtin::BlockDim | Builtin::GridDim => Loc::S(self.builtins[&(*b, *axis)]),
            },
            Op::Un(k, a) => self.un(*k, &ty, &self.get(*a))?,
            Op::Bin(k, a, b) if ty == Ty::U64 => {
                let (la, lb) = (self.get(*a), self.get(*b));
                self.bin64(*k, &la, &lb)?
            }
            Op::Bin(k, a, b) => {
                let (la, lb) = (self.get(*a), self.get(*b));
                self.bin(*k, &ty, &la, &lb)?
            }
            Op::Cmp(k, a, b) => {
                let t = self.f.ty(*a).clone();
                let (la, lb) = (self.get(*a), self.get(*b));
                self.cmp(*k, &t, &la, &lb)?
            }
            Op::Select(c, a, b) => {
                let (lc, la, lb) = (self.get(*c), self.get(*a), self.get(*b));
                if ty != Ty::Bool && self.uni.val(v) && !la.is_vgpr() && !lb.is_vgpr()
                    && matches!(lc, Loc::Mask(_)) && !matches!(la, Loc::Ptr(..) | Loc::Lds(_))
                {
                    self.sselect(&lc, &la, &lb)?
                } else {
                    self.select(&ty, &lc, &la, &lb)?
                }
            }
            Op::Conv(a) if ty == Ty::U64 || *self.f.ty(*a) == Ty::U64 => {
                let from = self.f.ty(*a).clone();
                self.conv64(&from, &ty, &self.get(*a))?
            }
            Op::Conv(a) => {
                let from = self.f.ty(*a).clone();
                self.conv(&from, &ty, &self.get(*a))?
            }
            Op::Shared(off) => Loc::Lds(Box::new(Loc::Imm(*off, false))),
            Op::Atomic(k, p, x) => {
                let signed = ty == Ty::I32;
                let lx = self.get(*x);
                let data = self.in_vgpr(&lx)?;
                let d = self.vreg();
                if let Loc::Lds(_) = self.get(*p) {
                    let name = match k {
                        Atomic::Add => "ds_add_rtn_u32",
                        Atomic::Sub => "ds_sub_rtn_u32",
                        Atomic::Min if signed => "ds_min_rtn_i32",
                        Atomic::Min => "ds_min_rtn_u32",
                        Atomic::Max if signed => "ds_max_rtn_i32",
                        Atomic::Max => "ds_max_rtn_u32",
                        Atomic::And => "ds_and_rtn_b32",
                        Atomic::Or => "ds_or_rtn_b32",
                        Atomic::Xor => "ds_xor_rtn_b32",
                        Atomic::Exch => "ds_wrxchg_rtn_b32",
                    };
                    let (addr, imm) = self.lds_address(*p)?;
                    self.mi.push(MI::Ds(name, Some(MO::R(d)), addr, Some(data), imm));
                } else {
                    let name = match k {
                        Atomic::Add => "global_atomic_add",
                        Atomic::Sub => "global_atomic_sub",
                        Atomic::Min if signed => "global_atomic_smin",
                        Atomic::Min => "global_atomic_umin",
                        Atomic::Max if signed => "global_atomic_smax",
                        Atomic::Max => "global_atomic_umax",
                        Atomic::And => "global_atomic_and",
                        Atomic::Or => "global_atomic_or",
                        Atomic::Xor => "global_atomic_xor",
                        Atomic::Exch => "global_atomic_swap",
                    };
                    let (base, vaddr, imm) = self.address(*p)?;
                    if ty == Ty::U64 {
                        let name = leak(format!("{name}_x2"));
                        let d = self.vr(Cls::V, 2);
                        self.mi.push(MI::Gatomic(name, MO::R(d), vaddr, data, base, imm));
                        self.loc.insert(v, Loc::V(d));
                        return Ok(());
                    }
                    self.mi.push(MI::Gatomic(name, MO::R(d), vaddr, data, base, imm));
                }
                Loc::V(d)
            }
            Op::PtrAdd(p, off) => match self.get(*p) {
                Loc::Ptr(base, o, k) => match self.get(*off) {
                    Loc::Imm(c, _) => Loc::Ptr(base, o, k.wrapping_add(c)),
                    off => {
                        let sum = self.bin(Bin::Add, &Ty::U32, &o, &off)?;
                        Loc::Ptr(base, Box::new(sum), k)
                    }
                },
                Loc::Lds(o) => {
                    let off = self.get(*off);
                    Loc::Lds(Box::new(self.bin(Bin::Add, &Ty::U32, &o, &off)?))
                }
                _ => {
                    return Err(
                        "pointer arithmetic on a pointer that is not a kernel parameter".into(),
                    );
                }
            },
            Op::Load(p) if matches!(self.get(*p), Loc::Lds(_)) => {
                let elem = self.f.ty(*p).pointee().cloned().unwrap();
                let name = match elem {
                    Ty::U8 => "ds_read_u8",
                    Ty::I32 | Ty::U32 | Ty::F32 => "ds_read_b32",
                    t => return Err(format!("shared loads of {t} are not supported yet")),
                };
                let (addr, imm) = self.lds_address(*p)?;
                let d = self.vreg();
                self.mi.push(MI::Ds(name, Some(MO::R(d)), addr, None, imm));
                Loc::V(d)
            }
            Op::Load(p)
                if self.uni.val(*p)
                    && self.uni.clean_load(v)
                    && matches!(self.f.ty(*p).pointee(), Some(Ty::I32 | Ty::U32 | Ty::F32))
                    && matches!(self.get(*p), Loc::Ptr(_, ref o, _) if o.uniform()) =>
            {
                // Same address in every lane, from a buffer this kernel never writes.
                let Loc::Ptr(base, off, k) = self.get(*p) else { unreachable!() };
                let d = self.sreg();
                let (soff, imm) = match *off {
                    Loc::Imm(c, _) if c.wrapping_add(k) < (1 << 20) => (None, c.wrapping_add(k)),
                    o if k < (1 << 20) && matches!(o, Loc::S(_)) => {
                        let MO::R(r) = self.mo(&o)? else { unreachable!() };
                        (Some(r), k)
                    }
                    o => {
                        let o = self.bin(Bin::Add, &Ty::U32, &o, &Loc::Imm(k, false))?;
                        let m = self.mo(&o)?;
                        let r = match m {
                            MO::R(r) => r,
                            _ => {
                                let r = self.sreg();
                                self.mi.push(MI::Sop1("s_mov_b32", MO::R(r), m));
                                r
                            }
                        };
                        (Some(r), 0)
                    }
                };
                self.mi.push(MI::Sload("s_load_dword", d, base, soff, imm));
                Loc::S(d)
            }
            Op::Load(p) => {
                let elem = self.f.ty(*p).pointee().cloned().unwrap();
                let name = match elem {
                    Ty::U8 => "global_load_ubyte",
                    Ty::I32 | Ty::U32 | Ty::F32 => "global_load_dword",
                    Ty::U64 => "global_load_dwordx2",
                    t => return Err(format!("loads of {t} are not supported yet")),
                };
                let (base, vaddr, imm) = self.address(*p)?;
                let d = if elem == Ty::U64 { self.vr(Cls::V, 2) } else { self.vreg() };
                self.mi.push(MI::Gload(name, MO::R(d), vaddr, base, imm));
                Loc::V(d)
            }
            Op::ReadVar(var) if self.direct.contains(&v) => {
                let r = self.var_reg(*var);
                match self.vrs[r.0 as usize].0 {
                    Cls::V => Loc::V(r),
                    Cls::S if self.f.vars[var.0 as usize].1 == Ty::Bool => Loc::Mask(r),
                    Cls::S => Loc::S(r),
                }
            }
            Op::ReadVar(var) if self.svar(*var) => {
                let r = self.var_reg(*var);
                let d = self.sreg();
                self.mi.push(MI::Sop1("s_mov_b32", MO::R(d), MO::R(r)));
                Loc::S(d)
            }
            Op::ReadVar(var) if ty == Ty::U64 => {
                let r = self.var_reg(*var);
                let d = self.vr(Cls::V, 2);
                self.copy64(d, r);
                Loc::V(d)
            }
            Op::ReadVar(var) => {
                let r = self.var_reg(*var);
                if self.vrs[r.0 as usize].0 == Cls::S {
                    let d = self.sreg();
                    self.mi.push(MI::Sop1("s_mov_b32", MO::R(d), MO::R(r)));
                    Loc::Mask(d)
                } else {
                    let d = self.vreg();
                    self.mi.push(MI::Vop1("v_mov_b32", MO::R(d), MO::R(r)));
                    Loc::V(d)
                }
            }
            Op::Math(m, a) => {
                let la = self.get(*a);
                match m {
                    Math::Abs => {
                        self.valu2("v_and_b32", &Loc::Imm(0x7FFF_FFFF, false), &la, true)?
                    }
                    Math::Floor | Math::Ceil | Math::Trunc | Math::Rsqrt => {
                        let name = match m {
                            Math::Floor => "v_floor_f32",
                            Math::Ceil => "v_ceil_f32",
                            Math::Rsqrt => "v_rsq_f32",
                            _ => "v_trunc_f32",
                        };
                        let s = self.mo(&la)?;
                        let d = self.vreg();
                        self.mi.push(MI::Vop1(name, MO::R(d), s));
                        Loc::V(d)
                    }
                    Math::Sqrt => self.fsqrt(&la)?,
                    // Hardware sine/cosine take turns, not radians (what LLVM emits for llvm.sin).
                    Math::Sin | Math::Cos => {
                        let t = self.valu2("v_mul_f32", &Loc::Imm(0x3E22_F983, true), &la, true)?;
                        let s = self.mo(&t)?;
                        let d = self.vreg();
                        self.mi.push(MI::Vop1(
                            if *m == Math::Sin {
                                "v_sin_f32"
                            } else {
                                "v_cos_f32"
                            },
                            MO::R(d),
                            s,
                        ));
                        Loc::V(d)
                    }
                    other => {
                        return Err(format!("{other:?} is not supported by the AMD backend yet"));
                    }
                }
            }
        };
        // A value that merely forwards a variable's register (x + 0, a same-size cast, a pointer
        // offset) must not see the variable's later writes: copy it, unless it is a direct read.
        let l = if matches!(op, Op::ReadVar(_)) { l } else { self.unalias(l)? };
        self.loc.insert(v, l);
        Ok(())
    }

    /// For `var = v` where `v` is used only here and was just computed by a single-result ALU
    /// instruction into a temporary of the variable's class: make that instruction write the
    /// variable instead of copying.
    fn retarget(&mut self, v: Val, l: &Loc, r: VR) -> bool {
        let t = match l {
            Loc::V(t) | Loc::S(t) => *t,
            _ => return false,
        };
        if self.var_regs.contains(&t)
            || self.vrs[t.0 as usize] != self.vrs[r.0 as usize]
            || self.uses.get(&v).copied().unwrap_or(0) != 1
        {
            return false;
        }
        let shared = self.loc.iter().any(|(k, x)| *k != v && loc_regs(x).contains(&t));
        if shared {
            return false;
        }
        let rr = MO::R(r);
        match self.mi.last_mut() {
            Some(
                MI::Vop1(_, d, _)
                | MI::Vop2(_, d, _, _)
                | MI::Vop3(_, d, _, _)
                | MI::Sop1(_, d, _)
                | MI::Sop2(_, d, _, _)
                | MI::Gload(_, d, ..),
            ) if *d == MO::R(t) => {
                *d = rr;
                true
            }
            Some(MI::Sload(_, d, ..)) if *d == t => {
                *d = r;
                true
            }
            _ => false,
        }
    }

    fn unalias(&mut self, l: Loc) -> R<Loc> {
        Ok(match l {
            Loc::V(r) if self.var_regs.contains(&r) && self.vrs[r.0 as usize].1 == 2 => {
                let d = self.vr(Cls::V, 2);
                self.copy64(d, r);
                Loc::V(d)
            }
            Loc::V(r) if self.var_regs.contains(&r) => {
                let d = self.vreg();
                self.mi.push(MI::Vop1("v_mov_b32", MO::R(d), MO::R(r)));
                Loc::V(d)
            }
            Loc::S(r) | Loc::Mask(r) if self.var_regs.contains(&r) => {
                let d = self.sreg();
                self.mi.push(MI::Sop1("s_mov_b32", MO::R(d), MO::R(r)));
                if matches!(l, Loc::S(_)) { Loc::S(d) } else { Loc::Mask(d) }
            }
            Loc::Ptr(b, o, k) => Loc::Ptr(b, Box::new(self.unalias(*o)?), k),
            Loc::Lds(o) => Loc::Lds(Box::new(self.unalias(*o)?)),
            l => l,
        })
    }

    /// Copies a 64-bit VGPR pair.
    fn copy64(&mut self, d: VR, s: VR) {
        for i in 0..2 {
            self.mi.push(MI::Vop1("v_mov_b32", MO::Sub(d, i), MO::Sub(s, i)));
        }
    }

    /// A u64 value's VGPR pair.
    fn pair(&self, l: &Loc) -> R<VR> {
        match l {
            Loc::V(r) if self.vrs[r.0 as usize] == (Cls::V, 2) => Ok(*r),
            l => Err(format!("expected a 64-bit value, got {l:?}")),
        }
    }

    /// Conversions to and from u64 (zero- or sign-extend, truncate).
    fn conv64(&mut self, from: &Ty, to: &Ty, a: &Loc) -> R<Loc> {
        match (from, to) {
            (Ty::U64, Ty::U64) => Ok(a.clone()),
            (Ty::U32 | Ty::U8 | Ty::I32 | Ty::Bool, Ty::U64) => {
                let lo = if *from == Ty::Bool {
                    self.select(&Ty::U32, a, &Loc::Imm(1, false), &Loc::Imm(0, false))?
                } else {
                    a.clone()
                };
                let m = self.mo(&lo)?;
                let d = self.vr(Cls::V, 2);
                self.mi.push(MI::Vop1("v_mov_b32", MO::Sub(d, 0), m));
                if *from == Ty::I32 {
                    self.mi.push(MI::Vop2("v_ashrrev_i32", MO::Sub(d, 1), MO::P(I(31)), MO::Sub(d, 0)));
                } else {
                    self.mi.push(MI::Vop1("v_mov_b32", MO::Sub(d, 1), MO::P(I(0))));
                }
                Ok(Loc::V(d))
            }
            (Ty::U64, Ty::U32 | Ty::I32) => {
                let p = self.pair(a)?;
                let d = self.vreg();
                self.mi.push(MI::Vop1("v_mov_b32", MO::R(d), MO::Sub(p, 0)));
                Ok(Loc::V(d))
            }
            _ => Err(format!("conversion {from} -> {to} is not supported")),
        }
    }

    /// Bitwise operations and shifts on u64 pairs.
    fn bin64(&mut self, k: Bin, a: &Loc, b: &Loc) -> R<Loc> {
        let pa = self.pair(a)?;
        let d = self.vr(Cls::V, 2);
        match k {
            Bin::Shl | Bin::Shr => {
                let name = if k == Bin::Shl { "v_lshlrev_b64" } else { "v_lshrrev_b64" };
                let amt = self.mo(b)?;
                self.mi.push(MI::Vop3(name, MO::R(d), vec![amt, MO::R(pa)], 0));
            }
            Bin::And | Bin::Or | Bin::Xor => {
                let pb = self.pair(b)?;
                let name = match k {
                    Bin::And => "v_and_b32",
                    Bin::Or => "v_or_b32",
                    _ => "v_xor_b32",
                };
                for i in 0..2 {
                    self.mi.push(MI::Vop2(name, MO::Sub(d, i), MO::Sub(pa, i), MO::Sub(pb, i)));
                }
            }
            k => return Err(format!("u64 {k:?} is not supported yet")),
        }
        Ok(Loc::V(d))
    }

    /// A non-bool variable kept in an SGPR (uniform).
    fn svar(&self, var: Var) -> bool {
        !matches!(self.f.vars[var.0 as usize].1, Ty::Bool | Ty::U64) && !self.no_svars && self.uni.vars.contains(&var)
    }

    fn var_reg(&mut self, var: Var) -> VR {
        if let Some(r) = self.vars.get(&var) {
            return *r;
        }
        let r = if self.f.vars[var.0 as usize].1 == Ty::U64 {
            self.vr(Cls::V, 2)
        } else if self.f.vars[var.0 as usize].1 == Ty::Bool
            || (!self.no_svars && self.uni.vars.contains(&var))
        {
            self.sreg()
        } else {
            self.vreg()
        };
        self.vars.insert(var, r);
        self.var_regs.insert(r);
        r
    }

    /// VGPR address operand and immediate offset for an LDS pointer value.
    fn lds_address(&mut self, p: Val) -> R<(MO, u16)> {
        match self.get(p) {
            Loc::Lds(off) => {
                if let Loc::Imm(k, _) = *off
                    && k < 65536
                {
                    let z = self.in_vgpr(&Loc::Imm(0, false))?;
                    return Ok((z, k as u16));
                }
                Ok((self.in_vgpr(&off)?, 0))
            }
            _ => Err("not a shared-memory pointer".into()),
        }
    }

    /// Base SGPR pair, 32-bit VGPR offset operand and immediate offset for a pointer value.
    fn address(&mut self, p: Val) -> R<(VR, MO, i32)> {
        match self.get(p) {
            Loc::Ptr(base, off, k) => {
                if let Loc::Imm(c, _) = *off
                    && c.wrapping_add(k) < 2048
                {
                    let z = self.in_vgpr(&Loc::Imm(0, false))?;
                    return Ok((base, z, c.wrapping_add(k) as i32));
                }
                if k < 2048 {
                    let v = self.in_vgpr(&off)?;
                    return Ok((base, v, k as i32));
                }
                let sum = self.bin(Bin::Add, &Ty::U32, &off, &Loc::Imm(k, false))?;
                let v = self.in_vgpr(&sum)?;
                Ok((base, v, 0))
            }
            _ => Err("memory access through a pointer that is not a kernel parameter".into()),
        }
    }

    fn un(&mut self, k: Un, ty: &Ty, a: &Loc) -> R<Loc> {
        if let Loc::Imm(b, f) = a {
            return Ok(match (k, ty) {
                (Un::Neg, Ty::F32) => Loc::Imm(b ^ 0x8000_0000, true),
                (Un::Neg, _) => Loc::Imm(b.wrapping_neg(), *f),
                (Un::Not, Ty::Bool) => Loc::Imm((*b == 0) as u32, false),
                (Un::Not, _) => Loc::Imm(!b, false),
            });
        }
        Ok(match (k, ty) {
            (Un::Not, Ty::Bool) => {
                let m = self.mask(a)?;
                let d = self.sreg();
                self.mi.push(MI::Sop1("s_not_b32", MO::R(d), m));
                Loc::Mask(d)
            }
            (Un::Neg, Ty::F32) => {
                if a.uniform() {
                    self.salu2("s_xor_b32", a, &Loc::Imm(0x8000_0000, false))?
                } else {
                    self.valu2("v_xor_b32", &Loc::Imm(0x8000_0000, false), a, true)?
                }
            }
            (Un::Neg, _) => {
                if a.uniform() {
                    self.salu2("s_sub_u32", &Loc::Imm(0, false), a)?
                } else {
                    self.valu2("v_sub_nc_u32", &Loc::Imm(0, false), a, false)?
                }
            }
            (Un::Not, _) => {
                if a.uniform() {
                    let s = self.mo(a)?;
                    let d = self.sreg();
                    self.mi.push(MI::Sop1("s_not_b32", MO::R(d), s));
                    Loc::S(d)
                } else {
                    let s = self.mo(a)?;
                    let d = self.vreg();
                    self.mi.push(MI::Vop1("v_not_b32", MO::R(d), s));
                    Loc::V(d)
                }
            }
        })
    }

    fn bin(&mut self, k: Bin, ty: &Ty, a: &Loc, b: &Loc) -> R<Loc> {
        if *ty == Ty::Bool {
            let (ma, mb) = (self.mask(a)?, self.mask(b)?);
            let name = match k {
                Bin::And => "s_and_b32",
                Bin::Or => "s_or_b32",
                Bin::Xor => "s_xor_b32",
                _ => return Err(format!("{k:?} on bool")),
            };
            let d = self.sreg();
            self.mi.push(MI::Sop2(name, MO::R(d), ma, mb));
            return Ok(Loc::Mask(d));
        }
        if *ty == Ty::F32 {
            return self.fbin(k, a, b);
        }
        let signed = *ty == Ty::I32;
        if let (Loc::Imm(x, _), Loc::Imm(y, _)) = (a, b) {
            if let Some(v) = fold_int(k, *x, *y, signed) {
                return Ok(Loc::Imm(v, false));
            }
        }
        // Identities that keep pointer offsets clean.
        match (k, a, b) {
            (Bin::Add, Loc::Imm(0, _), x)
            | (Bin::Add | Bin::Sub, x, Loc::Imm(0, _))
            | (Bin::Mul, x, Loc::Imm(1, _))
            | (Bin::Mul, Loc::Imm(1, _), x) => {
                return Ok(x.clone());
            }
            _ => {}
        }
        if a.uniform() && b.uniform() {
            let name = match k {
                Bin::Add => "s_add_u32",
                Bin::Sub => "s_sub_u32",
                Bin::Mul => "s_mul_i32",
                Bin::Shl => "s_lshl_b32",
                Bin::Shr if signed => "s_ashr_i32",
                Bin::Shr => "s_lshr_b32",
                Bin::And => "s_and_b32",
                Bin::Or => "s_or_b32",
                Bin::Xor => "s_xor_b32",
                Bin::Min if signed => "s_min_i32",
                Bin::Min => "s_min_u32",
                Bin::Max if signed => "s_max_i32",
                Bin::Max => "s_max_u32",
                Bin::Div | Bin::Rem => return self.divrem(k == Bin::Div, signed, a, b),
            };
            return self.salu2(name, a, b);
        }
        Ok(match k {
            Bin::Add => self.valu2("v_add_nc_u32", a, b, true)?,
            Bin::Sub => {
                if b.is_vgpr() || !a.is_vgpr() {
                    self.valu2("v_sub_nc_u32", a, b, false)?
                } else {
                    self.valu2("v_subrev_nc_u32", b, a, false)?
                }
            }
            Bin::Mul => {
                if let Loc::Imm(c, _) = b
                    && c.is_power_of_two()
                {
                    return self.valu2(
                        "v_lshlrev_b32",
                        &Loc::Imm(c.trailing_zeros(), false),
                        a,
                        false,
                    );
                }
                if let Loc::Imm(c, _) = a
                    && c.is_power_of_two()
                {
                    return self.valu2(
                        "v_lshlrev_b32",
                        &Loc::Imm(c.trailing_zeros(), false),
                        b,
                        false,
                    );
                }
                let (ma, mb) = (self.mo(a)?, self.mo(b)?);
                Loc::V(self.vop3("v_mul_lo_u32", vec![ma, mb], 0))
            }
            // Shifts take the shift amount first ("rev" forms).
            Bin::Shl => self.valu2("v_lshlrev_b32", b, a, false)?,
            Bin::Shr if signed => self.valu2("v_ashrrev_i32", b, a, false)?,
            Bin::Shr => self.valu2("v_lshrrev_b32", b, a, false)?,
            Bin::And => self.valu2("v_and_b32", a, b, true)?,
            Bin::Or => self.valu2("v_or_b32", a, b, true)?,
            Bin::Xor => self.valu2("v_xor_b32", a, b, true)?,
            Bin::Min if signed => self.valu2("v_min_i32", a, b, true)?,
            Bin::Min => self.valu2("v_min_u32", a, b, true)?,
            Bin::Max if signed => self.valu2("v_max_i32", a, b, true)?,
            Bin::Max => self.valu2("v_max_u32", a, b, true)?,
            Bin::Div | Bin::Rem => self.divrem(k == Bin::Div, signed, a, b)?,
        })
    }

    /// 32-bit integer division / remainder: a float reciprocal estimate refined to the exact
    /// quotient (the expansion LLVM uses), shifts and masks for unsigned powers of two.
    fn divrem(&mut self, div: bool, signed: bool, a: &Loc, b: &Loc) -> R<Loc> {
        if !signed
            && let Loc::Imm(c, _) = b
            && c.is_power_of_two()
        {
            return if div {
                self.bin(Bin::Shr, &Ty::U32, a, &Loc::Imm(c.trailing_zeros(), false))
            } else {
                self.bin(Bin::And, &Ty::U32, a, &Loc::Imm(c - 1, false))
            };
        }
        if !signed {
            let (q, r) = self.udivrem(a, b)?;
            return Ok(if div { q } else { r });
        }
        // |a|, |b| via (x ^ s) - s with s = x >> 31; the quotient's sign is sa ^ sb, the
        // remainder's that of a.
        let sa = self.bin(Bin::Shr, &Ty::I32, a, &Loc::Imm(31, false))?;
        let sb = self.bin(Bin::Shr, &Ty::I32, b, &Loc::Imm(31, false))?;
        let xa = self.bin(Bin::Xor, &Ty::U32, a, &sa)?;
        let ua = self.bin(Bin::Sub, &Ty::U32, &xa, &sa)?;
        let xb = self.bin(Bin::Xor, &Ty::U32, b, &sb)?;
        let ub = self.bin(Bin::Sub, &Ty::U32, &xb, &sb)?;
        let (q, r) = self.udivrem(&ua, &ub)?;
        let (v, sign) = if div {
            (q, self.bin(Bin::Xor, &Ty::U32, &sa, &sb)?)
        } else {
            (r, sa)
        };
        let x = self.bin(Bin::Xor, &Ty::U32, &v, &sign)?;
        self.bin(Bin::Sub, &Ty::U32, &x, &sign)
    }

    fn udivrem(&mut self, a: &Loc, b: &Loc) -> R<(Loc, Loc)> {
        let bv = self.in_vgpr(b)?;
        let fy = self.vreg();
        self.mi.push(MI::Vop1("v_cvt_f32_u32", MO::R(fy), bv));
        let rcp = self.vreg();
        self.mi
            .push(MI::Vop1("v_rcp_iflag_f32", MO::R(rcp), MO::R(fy)));
        let sc = self.valu2(
            "v_mul_f32",
            &Loc::Imm(0x4F7F_FFFE, true),
            &Loc::V(rcp),
            true,
        )?;
        let scm = self.mo(&sc)?;
        let z0 = self.vreg();
        self.mi.push(MI::Vop1("v_cvt_u32_f32", MO::R(z0), scm));
        let ny = self.valu2("v_sub_nc_u32", &Loc::Imm(0, false), &mo_loc(bv), false)?;
        let nym = self.mo(&ny)?;
        let nyz = self.vop3("v_mul_lo_u32", vec![nym, MO::R(z0)], 0);
        let zh = self.vop3("v_mul_hi_u32", vec![MO::R(z0), MO::R(nyz)], 0);
        let z = self.valu2("v_add_nc_u32", &Loc::V(z0), &Loc::V(zh), true)?;
        let am = self.mo(a)?;
        let zm = self.mo(&z)?;
        let mut q = Loc::V(self.vop3("v_mul_hi_u32", vec![am, zm], 0));
        let qm = self.mo(&q)?;
        let qy = self.vop3("v_mul_lo_u32", vec![qm, bv], 0);
        let mut r = self.bin(Bin::Sub, &Ty::U32, a, &Loc::V(qy))?;
        for _ in 0..2 {
            let ge = self.cmp(Cmp::Ge, &Ty::U32, &r, &mo_loc(bv))?;
            let q1 = self.bin(Bin::Add, &Ty::U32, &q, &Loc::Imm(1, false))?;
            let r1 = self.bin(Bin::Sub, &Ty::U32, &r, &mo_loc(bv))?;
            q = self.select(&Ty::U32, &ge, &q1, &q)?;
            r = self.select(&Ty::U32, &ge, &r1, &r)?;
        }
        Ok((q, r))
    }

    fn fbin(&mut self, k: Bin, a: &Loc, b: &Loc) -> R<Loc> {
        Ok(match k {
            Bin::Add => self.valu2("v_add_f32", a, b, true)?,
            Bin::Mul => self.valu2("v_mul_f32", a, b, true)?,
            Bin::Min => self.valu2("v_min_f32", a, b, true)?,
            Bin::Max => self.valu2("v_max_f32", a, b, true)?,
            Bin::Sub => {
                if b.is_vgpr() || !a.is_vgpr() {
                    self.valu2("v_sub_f32", a, b, false)?
                } else {
                    self.valu2("v_subrev_f32", b, a, false)?
                }
            }
            Bin::Div => self.fdiv(a, b)?,
            other => return Err(format!("{other:?} on f32")),
        })
    }

    /// Correctly rounded f32 division (IEEE, denormals on), the same sequence LLVM emits.
    fn fdiv(&mut self, a: &Loc, b: &Loc) -> R<Loc> {
        let a = self.in_vgpr(a)?;
        let bo = self.mo(b)?;
        let den = self.vreg();
        let s = self.legal3(vec![bo, bo, a], None);
        self.mi
            .push(MI::Vop3b("v_div_scale_f32", MO::R(den), MO::P(Null), s));
        let num = self.vreg();
        let s = self.legal3(vec![a, bo, a], None);
        self.mi
            .push(MI::Vop3b("v_div_scale_f32", MO::R(num), MO::P(VccLo), s));
        let r0 = self.vreg();
        self.mi.push(MI::Vop1("v_rcp_f32", MO::R(r0), MO::R(den)));
        let e0 = self.vop3(
            "v_fma_f32",
            vec![MO::R(den), MO::R(r0), MO::P(F(1.0))],
            0b001,
        );
        let r1 = self.vop3("v_fma_f32", vec![MO::R(e0), MO::R(r0), MO::R(r0)], 0);
        let q0 = self.vop3("v_mul_f32", vec![MO::R(num), MO::R(r1)], 0);
        let e1 = self.vop3("v_fma_f32", vec![MO::R(den), MO::R(q0), MO::R(num)], 0b001);
        let q1 = self.vop3("v_fma_f32", vec![MO::R(e1), MO::R(r1), MO::R(q0)], 0);
        let e2 = self.vop3("v_fma_f32", vec![MO::R(den), MO::R(q1), MO::R(num)], 0b001);
        let fm = self.vop3("v_div_fmas_f32", vec![MO::R(e2), MO::R(r1), MO::R(q1)], 0);
        let s = self.legal3(vec![MO::R(fm), bo, a], None);
        let d = self.vreg();
        self.mi.push(MI::Vop3("v_div_fixup_f32", MO::R(d), s, 0));
        Ok(Loc::V(d))
    }

    /// Correctly rounded f32 square root, the sequence LLVM emits: scale tiny inputs up by
    /// 2^32, take v_sqrt_f32, nudge the result one ulp down or up by the sign of the
    /// residual, scale back by 2^-16, and pass +-0 and +inf through.
    fn fsqrt(&mut self, x: &Loc) -> R<Loc> {
        let f = |bits: u32| Loc::Imm(bits, true);
        let scaled = self.valu2("v_mul_f32", &f(0x4F80_0000), x, true)?;
        let need = self.cmp(Cmp::Gt, &Ty::F32, &f(0x0F80_0000), x)?;
        let sx = self.select(&Ty::F32, &need, &scaled, x)?;
        let sxo = self.in_vgpr(&sx)?;
        let s = self.vreg();
        self.mi.push(MI::Vop1("v_sqrt_f32", MO::R(s), sxo));
        let down = self.valu2("v_add_nc_u32", &Loc::Imm(u32::MAX, false), &Loc::V(s), true)?;
        let up = self.valu2("v_add_nc_u32", &Loc::Imm(1, false), &Loc::V(s), true)?;
        let (dm, um) = (self.mo(&down)?, self.mo(&up)?);
        let nd = self.vop3("v_fma_f32", vec![dm, MO::R(s), sxo], 0b001);
        let nu = self.vop3("v_fma_f32", vec![um, MO::R(s), sxo], 0b001);
        let c1 = self.cmp(Cmp::Ge, &Ty::F32, &f(0), &Loc::V(nd))?;
        let s1 = self.select(&Ty::F32, &c1, &down, &Loc::V(s))?;
        let c2 = self.cmp(Cmp::Lt, &Ty::F32, &f(0), &Loc::V(nu))?;
        let s2 = self.select(&Ty::F32, &c2, &up, &s1)?;
        let back = self.valu2("v_mul_f32", &f(0x3780_0000), &s2, true)?;
        let s3 = self.select(&Ty::F32, &need, &back, &s2)?;
        let src = self.legal3(vec![sxo, MO::P(I(0x260))], None);
        let cls = self.sreg();
        self.mi.push(MI::Vop3("v_cmp_class_f32", MO::R(cls), src, 0));
        self.select(&Ty::F32, &Loc::Mask(cls), &sx, &s3)
    }

    fn cmp(&mut self, k: Cmp, t: &Ty, a: &Loc, b: &Loc) -> R<Loc> {
        if *t == Ty::Bool {
            let (ma, mb) = (self.mask(a)?, self.mask(b)?);
            let d = self.sreg();
            let name = if k == Cmp::Eq {
                "s_xnor_b32"
            } else {
                "s_xor_b32"
            };
            self.mi.push(MI::Sop2(name, MO::R(d), ma, mb));
            return Ok(Loc::Mask(d));
        }
        let sfx = match t {
            Ty::F32 => "f32",
            // Equality is sign-blind; the u32 forms are the ones every target encodes.
            Ty::I32 if !matches!(k, Cmp::Eq | Cmp::Ne) => "i32",
            _ => "u32",
        };
        let name: &'static str = match (k, sfx) {
            (Cmp::Ne, "f32") => "v_cmp_neq_f32",
            (k, s) => leak(format!(
                "v_cmp_{}_{s}",
                match k {
                    Cmp::Eq => "eq",
                    Cmp::Ne => "ne",
                    Cmp::Lt => "lt",
                    Cmp::Le => "le",
                    Cmp::Gt => "gt",
                    Cmp::Ge => "ge",
                }
            )),
        };
        let (ma, mb) = (self.mo(a)?, self.mo(b)?);
        let s = self.legal3(vec![ma, mb], None);
        let d = self.sreg();
        self.mi.push(MI::Vop3(name, MO::R(d), s, 0));
        Ok(Loc::Mask(d))
    }

    /// A select whose condition is the same in every active lane and whose operands are
    /// scalar: SCC = (cond & exec) != 0, then s_cselect. The two must stay adjacent.
    fn sselect(&mut self, c: &Loc, a: &Loc, b: &Loc) -> R<Loc> {
        let mc = self.mask(c)?;
        let ma = self.mo(a)?;
        let mut mb = self.mo(b)?;
        let lit = |m: &MO| matches!(m, MO::P(o) if o.src().1.is_some());
        if lit(&ma) && lit(&mb) {
            let r = self.sreg();
            self.mi.push(MI::Sop1("s_mov_b32", MO::R(r), mb));
            mb = MO::R(r);
        }
        let (t, d) = (self.sreg(), self.sreg());
        self.mi.push(MI::Sop2("s_and_b32", MO::R(t), mc, EXEC));
        self.mi.push(MI::Sop2("s_cselect_b32", MO::R(d), ma, mb));
        Ok(Loc::S(d))
    }

    fn select(&mut self, ty: &Ty, c: &Loc, a: &Loc, b: &Loc) -> R<Loc> {
        if let Loc::Imm(v, _) = c {
            return Ok(if *v != 0 { a.clone() } else { b.clone() });
        }
        let mc = self.mask(c)?;
        if *ty == Ty::Bool {
            let (ma, mb) = (self.mask(a)?, self.mask(b)?);
            let (t1, t2, d) = (self.sreg(), self.sreg(), self.sreg());
            self.mi.push(MI::Sop2("s_and_b32", MO::R(t1), mc, ma));
            self.mi.push(MI::Sop2("s_andn2_b32", MO::R(t2), mb, mc));
            self.mi
                .push(MI::Sop2("s_or_b32", MO::R(d), MO::R(t1), MO::R(t2)));
            return Ok(Loc::Mask(d));
        }
        let (ma, mb) = (self.mo(a)?, self.mo(b)?);
        let s = self.legal3(vec![mb, ma, mc], Some(2));
        let d = self.vreg();
        self.mi.push(MI::Vop3("v_cndmask_b32", MO::R(d), s, 0));
        Ok(Loc::V(d))
    }

    fn conv(&mut self, from: &Ty, to: &Ty, a: &Loc) -> R<Loc> {
        let int = |t: &Ty| matches!(t, Ty::I32 | Ty::U32 | Ty::U8);
        if int(from) && int(to) || matches!((from, to), (Ty::Ptr(..), Ty::Ptr(..))) {
            return Ok(a.clone());
        }
        if let Loc::Imm(b, _) = a {
            let v = match (from, to) {
                (Ty::I32, Ty::F32) => Some((*b as i32 as f32).to_bits()),
                (Ty::U32 | Ty::U8, Ty::F32) => Some((*b as f32).to_bits()),
                (Ty::F32, Ty::U32) => Some(f32::from_bits(*b) as u32),
                (Ty::F32, Ty::I32) => Some(f32::from_bits(*b) as i32 as u32),
                _ => None,
            };
            if let Some(v) = v {
                return Ok(Loc::Imm(v, *to == Ty::F32));
            }
        }
        let name = match (from, to) {
            (Ty::I32, Ty::F32) => "v_cvt_f32_i32",
            (Ty::U32 | Ty::U8, Ty::F32) => "v_cvt_f32_u32",
            (Ty::F32, Ty::U32) => "v_cvt_u32_f32",
            (Ty::F32, Ty::I32) => "v_cvt_i32_f32",
            _ => return Err(format!("conversion {from} -> {to} is not supported")),
        };
        let s = self.mo(a)?;
        let d = self.vreg();
        self.mi.push(MI::Vop1(name, MO::R(d), s));
        Ok(Loc::V(d))
    }

    // ---------------------------------------------------------------- control flow

    fn nodes(&mut self, nodes: &[Node]) -> R<()> {
        for (i, n) in nodes.iter().enumerate() {
            if let (Node::Def(v, Op::Cmp(k, a, b)), Some(Node::If { cond, .. })) = (n, nodes.get(i + 1))
                && cond == v
                && self.uses.get(v).copied() == Some(1)
                && self.uni.val(*v)
                && matches!(self.f.ty(*a), Ty::I32 | Ty::U32)
                && std::env::var_os("NEO_NO_FUSE").is_none()
            {
                let (la, lb) = (self.get(*a), self.get(*b));
                if !la.is_vgpr() && !lb.is_vgpr() && !matches!(la, Loc::Imm(..)) {
                    let signed = *self.f.ty(*a) == Ty::I32 && !matches!(k, Cmp::Eq | Cmp::Ne);
                    let name = leak(format!(
                        "s_cmp_{}_{}",
                        match k {
                            Cmp::Eq => "eq",
                            Cmp::Ne => "lg",
                            Cmp::Lt => "lt",
                            Cmp::Le => "le",
                            Cmp::Gt => "gt",
                            Cmp::Ge => "ge",
                        },
                        if signed { "i32" } else { "u32" }
                    ));
                    self.fused = Some((*v, name, *k, *a, *b));
                    self.loc.insert(*v, Loc::Imm(0, false)); // placeholder, read only by the `if`
                    continue;
                }
            }
            self.node(n)?;
        }
        Ok(())
    }

    /// EXEC = saved minus every lane that has left the current region (returned, broke or
    /// continued); skips to the enclosing region's exit when no lane is left.
    fn restore_exec(&mut self, saved: MO) {
        match self.ret {
            Some(r) => self.mi.push(MI::Sop2("s_andn2_b32", EXEC, saved, MO::R(r))),
            None => self.mi.push(MI::Sop1("s_mov_b32", EXEC, saved)),
        }
        if let Some(LoopCx::Masks { brk: b, cont: c }) = self.loops.last() {
            let (b, c) = (*b, *c);
            self.mi.push(MI::Sop2("s_andn2_b32", EXEC, EXEC, MO::R(b)));
            self.mi.push(MI::Sop2("s_andn2_b32", EXEC, EXEC, MO::R(c)));
        }
        let exit = self.regions.last().unwrap().exit;
        self.mi.push(MI::Branch("s_cbranch_execz", exit));
    }

    /// Whether `nodes` take lanes out of EXEC (a `return`, or a `break`/`continue` of a loop
    /// that uses masks); such code needs a region whose exit restores EXEC.
    fn masks_leave(&self, nodes: &[Node]) -> bool {
        fn walk(ns: &[Node], inner_loop: bool, outer_masks: bool) -> bool {
            ns.iter().any(|n| match n {
                Node::Return => true,
                Node::Break | Node::Continue => !inner_loop && outer_masks,
                Node::If { then, els, .. } => {
                    walk(then, inner_loop, outer_masks) || walk(els, inner_loop, outer_masks)
                }
                Node::Loop { body, latch } => walk(body, true, outer_masks) || walk(latch, true, outer_masks),
                _ => false,
            })
        }
        let masks = matches!(self.loops.last(), Some(LoopCx::Masks { .. }));
        walk(nodes, false, masks)
    }

    /// Takes the active lanes out of EXEC into `mask` and jumps to the region's exit.
    fn leave(&mut self, mask: VR) {
        self.mi
            .push(MI::Sop2("s_or_b32", MO::R(mask), MO::R(mask), EXEC));
        self.mi.push(MI::Sop1("s_mov_b32", EXEC, MO::P(I(0))));
        let exit = self.regions.last().unwrap().exit;
        self.mi.push(MI::Branch("s_branch", exit));
    }

    fn node(&mut self, n: &Node) -> R<()> {
        match n {
            Node::Def(v, op) => self.def(*v, op)?,
            Node::Store { ptr, val } if matches!(self.get(*ptr), Loc::Lds(_)) => {
                let elem = self.f.ty(*ptr).pointee().cloned().unwrap();
                let name = match elem {
                    Ty::U8 => "ds_write_b8",
                    Ty::I32 | Ty::U32 | Ty::F32 => "ds_write_b32",
                    t => return Err(format!("shared stores of {t} are not supported yet")),
                };
                let lv = self.get(*val);
                let data = self.in_vgpr(&lv)?;
                let (addr, imm) = self.lds_address(*ptr)?;
                self.mi.push(MI::Ds(name, None, addr, Some(data), imm));
            }
            Node::Store { ptr, val } => {
                let elem = self.f.ty(*ptr).pointee().cloned().unwrap();
                let name = match elem {
                    Ty::U8 => "global_store_byte",
                    Ty::I32 | Ty::U32 | Ty::F32 => "global_store_dword",
                    Ty::U64 => "global_store_dwordx2",
                    t => return Err(format!("stores of {t} are not supported yet")),
                };
                let lv = self.get(*val);
                let data = self.in_vgpr(&lv)?;
                let (base, vaddr, imm) = self.address(*ptr)?;
                self.mi.push(MI::Gstore(name, vaddr, data, base, imm));
            }
            Node::WriteVar(var, v) => {
                let r = self.var_reg(*var);
                let l = self.get(*v);
                if self.retarget(*v, &l, r) {
                    // The value's instruction now writes the variable directly.
                } else if self.f.vars[var.0 as usize].1 == Ty::U64 {
                    let s = self.pair(&l)?;
                    self.copy64(r, s);
                } else if self.svar(*var) {
                    // Uniform variable: every active lane writes the same value.
                    if l.uniform() {
                        let s = self.mo(&l)?;
                        self.mi.push(MI::Sop1("s_mov_b32", MO::R(r), s));
                    } else {
                        let s = self.mo(&l)?;
                        self.mi.push(MI::Vop1("v_readfirstlane_b32", MO::R(r), s));
                    }
                } else if self.vrs[r.0 as usize].0 == Cls::S {
                    // Lane-mask variable: replace only the active lanes' bits.
                    let m = self.mask(&l)?;
                    let (t1, t2) = (self.sreg(), self.sreg());
                    self.mi
                        .push(MI::Sop2("s_andn2_b32", MO::R(t1), MO::R(r), EXEC));
                    self.mi.push(MI::Sop2("s_and_b32", MO::R(t2), m, EXEC));
                    self.mi
                        .push(MI::Sop2("s_or_b32", MO::R(r), MO::R(t1), MO::R(t2)));
                } else {
                    let s = self.mo(&l)?;
                    self.mi.push(MI::Vop1("v_mov_b32", MO::R(r), s));
                }
            }
            Node::If { cond, then, els } if self.fused.is_some_and(|f| f.0 == *cond) => {
                let (_, name, k, a, b) = self.fused.take().unwrap();
                let (la, lb) = (self.get(a), self.get(b));
                if !self.masks_leave(then) && !self.masks_leave(els) {
                    let (ma, mb) = (self.mo(&la)?, self.mo(&lb)?);
                    let (l_else, l_end) = (self.label(), self.label());
                    self.mi.push(MI::Scmp(name, ma, mb));
                    self.mi.push(MI::Branch("s_cbranch_scc0", l_else));
                    self.nodes(then)?;
                    if !els.is_empty() {
                        self.mi.push(MI::Branch("s_branch", l_end));
                    }
                    self.mi.push(MI::Bind(l_else));
                    self.nodes(els)?;
                    self.mi.push(MI::Bind(l_end));
                    return Ok(());
                }
                let t = self.f.ty(a).clone();
                let m = self.cmp(k, &t, &la, &lb)?;
                self.loc.insert(*cond, m);
                return self.node(n);
            }
            Node::If { cond, then, els } => {
                let c = self.get(*cond);
                if let Loc::Imm(b, _) = c {
                    return self.nodes(if b != 0 { then } else { els });
                }
                let m = self.mask(&c)?;
                if self.uni.val(*cond) && !self.masks_leave(then) && !self.masks_leave(els) {
                    // Every active lane agrees: branch on SCC and leave EXEC alone.
                    let (l_else, l_end) = (self.label(), self.label());
                    let t = self.sreg();
                    self.mi.push(MI::Sop2("s_and_b32", MO::R(t), m, EXEC));
                    self.mi.push(MI::Branch("s_cbranch_scc0", l_else));
                    self.nodes(then)?;
                    if !els.is_empty() {
                        self.mi.push(MI::Branch("s_branch", l_end));
                    }
                    self.mi.push(MI::Bind(l_else));
                    self.nodes(els)?;
                    self.mi.push(MI::Bind(l_end));
                    return Ok(());
                }
                let saved = self.sreg();
                let (l_else, l_end) = (self.label(), self.label());
                self.mi
                    .push(MI::Sop1("s_and_saveexec_b32", MO::R(saved), m));
                self.mi.push(MI::Branch("s_cbranch_execz", l_else));
                self.regions.push(Region { exit: l_else });
                self.nodes(then)?;
                self.regions.pop();
                self.mi.push(MI::Bind(l_else));
                if !els.is_empty() {
                    self.mi.push(MI::Sop2("s_andn2_b32", EXEC, MO::R(saved), m));
                    self.mi.push(MI::Branch("s_cbranch_execz", l_end));
                    self.regions.push(Region { exit: l_end });
                    self.nodes(els)?;
                    self.regions.pop();
                }
                self.mi.push(MI::Bind(l_end));
                self.restore_exec(MO::R(saved));
            }
            Node::Loop { body, latch }
                if self.uni.loop_uniform(body) && !has_return(body) && !has_return(latch) =>
            {
                let (head, l_latch, exit) = (self.label(), self.label(), self.label());
                self.mi.push(MI::LoopBegin);
                self.mi.push(MI::Bind(head));
                self.loops.push(LoopCx::Jumps { latch: l_latch, exit });
                // No lane leaves on its own, so EXEC is the same on every path through here.
                self.regions.push(Region { exit: l_latch });
                self.nodes(body)?;
                self.regions.pop();
                self.mi.push(MI::Bind(l_latch));
                self.loops.pop();
                self.regions.push(Region { exit });
                self.nodes(latch)?;
                self.regions.pop();
                self.mi.push(MI::Branch("s_branch", head));
                self.mi.push(MI::Bind(exit));
                self.mi.push(MI::LoopEnd);
            }
            Node::Loop { body, latch } => {
                let saved = self.sreg();
                let brk = self.sreg();
                let cont = self.sreg();
                let (head, l_latch, exit) = (self.label(), self.label(), self.label());
                self.mi.push(MI::Sop1("s_mov_b32", MO::R(saved), EXEC));
                self.mi.push(MI::Sop1("s_mov_b32", MO::R(brk), MO::P(I(0))));
                self.mi.push(MI::LoopBegin);
                self.mi.push(MI::Bind(head));
                self.mi
                    .push(MI::Sop1("s_mov_b32", MO::R(cont), MO::P(I(0))));
                self.loops.push(LoopCx::Masks { brk, cont });
                self.regions.push(Region { exit: l_latch });
                self.nodes(body)?;
                self.regions.pop();
                self.mi.push(MI::Bind(l_latch));
                self.loops.pop();
                // Lanes that continued come back; lanes that broke or returned stay off.
                self.mi
                    .push(MI::Sop2("s_andn2_b32", EXEC, MO::R(saved), MO::R(brk)));
                if let Some(r) = self.ret {
                    self.mi.push(MI::Sop2("s_andn2_b32", EXEC, EXEC, MO::R(r)));
                }
                self.mi.push(MI::Branch("s_cbranch_execz", exit));
                self.regions.push(Region { exit });
                self.nodes(latch)?;
                self.regions.pop();
                self.mi.push(MI::Branch("s_branch", head));
                self.mi.push(MI::Bind(exit));
                self.mi.push(MI::LoopEnd);
                self.restore_exec(MO::R(saved));
            }
            Node::Break => match self.loops.last().ok_or("`break` outside a loop")? {
                LoopCx::Masks { brk, .. } => {
                    let b = *brk;
                    self.leave(b)
                }
                LoopCx::Jumps { exit, .. } => {
                    let e = *exit;
                    self.mi.push(MI::Branch("s_branch", e))
                }
            },
            Node::Continue => match self.loops.last().ok_or("`continue` outside a loop")? {
                LoopCx::Masks { cont, .. } => {
                    let c = *cont;
                    self.leave(c)
                }
                LoopCx::Jumps { latch, .. } => {
                    let l = *latch;
                    self.mi.push(MI::Branch("s_branch", l))
                }
            },
            Node::Return => {
                let r = self.ret.unwrap();
                self.leave(r);
            }
            Node::Barrier => self.mi.push(MI::Barrier),
        }
        Ok(())
    }
}

fn loc_regs(l: &Loc) -> Vec<VR> {
    match l {
        Loc::S(r) | Loc::V(r) | Loc::Mask(r) => vec![*r],
        Loc::Ptr(b, o, _) => [vec![*b], loc_regs(o)].concat(),
        Loc::Lds(o) => loc_regs(o),
        _ => vec![],
    }
}

/// The location of a VGPR operand (`in_vgpr` may return a fixed register such as a thread id).
fn mo_loc(m: MO) -> Loc {
    match m {
        MO::R(r) => Loc::V(r),
        MO::P(o) => Loc::Fixed(o),
        MO::Sub(..) => unreachable!("sub-registers appear only after selection"),
    }
}

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

fn fold_int(k: Bin, x: u32, y: u32, signed: bool) -> Option<u32> {
    Some(match k {
        Bin::Add => x.wrapping_add(y),
        Bin::Sub => x.wrapping_sub(y),
        Bin::Mul => x.wrapping_mul(y),
        Bin::Shl => x.wrapping_shl(y),
        Bin::Shr if signed => ((x as i32).wrapping_shr(y)) as u32,
        Bin::Shr => x.wrapping_shr(y),
        Bin::And => x & y,
        Bin::Or => x | y,
        Bin::Xor => x ^ y,
        Bin::Min if signed => (x as i32).min(y as i32) as u32,
        Bin::Min => x.min(y),
        Bin::Max if signed => (x as i32).max(y as i32) as u32,
        Bin::Max => x.max(y),
        Bin::Div | Bin::Rem => return None,
    })
}

// ---------------------------------------------------------------- scheduling

/// Moves each scalar buffer load up its straight-line block, past instructions that neither
/// produce its address nor touch its result, so several loads are in flight before the first
/// wait. (They read buffers the kernel never writes, so no store can be in the way.)
/// Every operand slot of an instruction, for renaming.
fn operands_mut(m: &mut MI) -> Vec<&mut MO> {
    match m {
        MI::Sop2(_, d, a, b) | MI::Vop2(_, d, a, b) => vec![d, a, b],
        MI::Sop1(_, d, a) | MI::Vop1(_, d, a) => vec![d, a],
        MI::Scmp(_, a, b) => vec![a, b],
        MI::Vop3(_, d, s, _) => std::iter::once(d).chain(s.iter_mut()).collect(),
        MI::Vop3b(_, d, sd, s) => [d, sd].into_iter().chain(s.iter_mut()).collect(),
        MI::Gload(_, d, a, ..) => vec![d, a],
        MI::Gstore(_, a, dat, ..) => vec![a, dat],
        MI::Gatomic(_, d, a, dat, ..) => vec![d, a, dat],
        MI::Ds(_, d, a, dat, _) => d.iter_mut().chain(std::iter::once(a)).chain(dat.iter_mut()).collect(),
        _ => vec![],
    }
}

/// Merges runs of `global_load_dword` from the same base and address register at consecutive
/// offsets into one `global_load_dwordx2/x3/x4` (fewer memory requests). The dwords' uses are
/// renamed to the parts of the wide result. Only loads whose result register has no other
/// definition are merged, and nothing between the loads may write the address, read or write
/// the results, touch memory or branch.
fn merge_loads(mut mi: Vec<MI>, vrs: &mut Vec<(Cls, u8)>) -> Vec<MI> {
    if std::env::var_os("NEO_NO_MERGE").is_some() {
        return mi;
    }
    let mut defs = vec![0u32; vrs.len()];
    for m in &mi {
        for d in m.regs().0 {
            defs[d.0 as usize] += 1;
        }
    }
    let single = |d: &MO, defs: &[u32], vrs: &[(Cls, u8)]| match d {
        MO::R(r) => defs[r.0 as usize] == 1 && vrs[r.0 as usize] == (Cls::V, 1),
        _ => false,
    };
    let mut rename: HashMap<VR, (VR, u8)> = HashMap::new();
    let mut remove = vec![false; mi.len()];
    let mut i = 0;
    while i < mi.len() {
        if remove[i] {
            i += 1;
            continue;
        }
        let MI::Gload("global_load_dword", d0, va, base, imm) = mi[i].clone() else {
            i += 1;
            continue;
        };
        if !single(&d0, &defs, vrs) {
            i += 1;
            continue;
        }
        let mut run = vec![(i, d0)];
        let mut touched: HashSet<VR> = [d0].iter().filter_map(|m| if let MO::R(r) = m { Some(*r) } else { None }).collect();
        let addr: Vec<VR> = [va].iter().filter_map(|m| if let MO::R(r) = m { Some(*r) } else { None }).chain([base]).collect();
        let mut j = i + 1;
        while j < mi.len() && run.len() < 4 {
            match &mi[j] {
                MI::Gload("global_load_dword", d, a, b, o)
                    if *a == va && *b == base && *o == imm + 4 * run.len() as i32 && single(d, &defs, vrs) =>
                {
                    run.push((j, *d));
                    if let MO::R(r) = d {
                        touched.insert(*r);
                    }
                }
                MI::Gload(..) | MI::Gstore(..) | MI::Gatomic(..) | MI::Ds(..) | MI::Barrier
                | MI::Branch(..) | MI::Bind(_) | MI::LoopBegin | MI::LoopEnd | MI::Wait { .. } | MI::End => break,
                m => {
                    let (d, u) = m.regs();
                    if d.iter().chain(&u).any(|r| touched.contains(r)) || d.iter().any(|r| addr.contains(r)) {
                        break;
                    }
                }
            }
            j += 1;
        }
        if run.len() >= 2 {
            let n = run.len() as u8;
            let t = VR(vrs.len() as u32);
            vrs.push((Cls::V, n));
            let name = ["", "", "global_load_dwordx2", "global_load_dwordx3", "global_load_dwordx4"][n as usize];
            mi[i] = MI::Gload(name, MO::R(t), va, base, imm);
            for (k, (idx, d)) in run.iter().enumerate() {
                if k > 0 {
                    remove[*idx] = true;
                }
                if let MO::R(r) = d {
                    rename.insert(*r, (t, k as u8));
                }
            }
        }
        i += 1;
    }
    if rename.is_empty() {
        return mi;
    }
    let mut out = Vec::with_capacity(mi.len());
    for (k, mut m) in mi.into_iter().enumerate() {
        if remove[k] {
            continue;
        }
        for o in operands_mut(&mut m) {
            if let MO::R(r) = o
                && let Some((t, i)) = rename.get(r)
            {
                *o = MO::Sub(*t, *i);
            }
        }
        out.push(m);
    }
    out
}

fn hoist_scalar_loads(mut mi: Vec<MI>) -> Vec<MI> {
    const REACH: usize = 24;
    for i in 0..mi.len() {
        if !matches!(mi[i], MI::Sload(..)) {
            continue;
        }
        let (defs, uses) = mi[i].regs();
        let mut j = i;
        while j > 0 && i - j < REACH {
            let prev = &mi[j - 1];
            if matches!(
                prev,
                MI::Branch(..) | MI::Bind(_) | MI::LoopBegin | MI::LoopEnd | MI::Wait { .. } | MI::Barrier | MI::End
            ) {
                break;
            }
            // EXEC writes do not matter to a scalar load; register dependences do.
            let (pd, pu) = prev.regs();
            if pd.iter().any(|r| uses.contains(r) || defs.contains(r)) || pu.iter().any(|r| defs.contains(r)) {
                break;
            }
            j -= 1;
        }
        if j < i {
            let m = mi.remove(i);
            mi.insert(j, m);
        }
    }
    mi
}

// ---------------------------------------------------------------- wait counts

/// Inserts `s_waitcnt` before the first instruction that reads or overwrites the result of an
/// outstanding scalar (lgkm) or vector (vm) memory load, and before every branch and label.
fn insert_waits(mi: Vec<MI>) -> Vec<MI> {
    let mut out = Vec::with_capacity(mi.len() + 16);
    let (mut lgkm, mut vm): (HashSet<VR>, HashSet<VR>) = (HashSet::new(), HashSet::new());
    for m in mi {
        let flush_all = matches!(
            m,
            MI::Branch(..) | MI::Bind(_) | MI::LoopBegin | MI::LoopEnd | MI::Barrier
        );
        let (defs, uses) = m.regs();
        let touches = |set: &HashSet<VR>| defs.iter().chain(uses.iter()).any(|r| set.contains(r));
        let (w_vm, w_lgkm) = if flush_all {
            (!vm.is_empty(), !lgkm.is_empty())
        } else {
            (touches(&vm), touches(&lgkm))
        };
        if w_vm || w_lgkm {
            out.push(MI::Wait {
                vm: w_vm,
                lgkm: w_lgkm,
            });
            if w_vm {
                vm.clear();
            }
            if w_lgkm {
                lgkm.clear();
            }
        }
        match &m {
            MI::Smem(_, d, _) | MI::Sload(_, d, ..) => {
                lgkm.insert(*d);
            }
            MI::Gload(_, MO::R(d), ..) | MI::Gatomic(_, MO::R(d), ..) => {
                vm.insert(*d);
            }
            MI::Ds(_, Some(MO::R(d)), ..) => {
                lgkm.insert(*d);
            }
            _ => {}
        }
        out.push(m);
    }
    out
}

// ---------------------------------------------------------------- register allocation

const VGPR_LIMIT: u32 = 256;
const SGPR_LIMIT: u32 = 104;

/// Linear scan over live intervals in program order; intervals that reach into a loop from
/// before it are kept alive to the loop's end (they are read again on the next iteration).
fn allocate(mi: &[MI], vrs: &[(Cls, u8)]) -> R<(Vec<u32>, u32, u32)> {
    let n = vrs.len();
    let (mut start, mut end) = (vec![usize::MAX; n], vec![0usize; n]);
    let mut loops = vec![];
    let mut open = vec![];
    for (i, m) in mi.iter().enumerate() {
        match m {
            MI::LoopBegin => open.push(i),
            MI::LoopEnd => loops.push((open.pop().unwrap(), i)),
            _ => {}
        }
        let (d, u) = m.regs();
        for r in d.into_iter().chain(u) {
            let k = r.0 as usize;
            start[k] = start[k].min(i);
            end[k] = end[k].max(i);
        }
    }
    // A memory result lands whenever the memory system returns it, so its register stays
    // reserved until the wait that covers it, even if the value is never read.
    let (mut next_vm, mut next_lgkm) = (mi.len(), mi.len());
    for i in (0..mi.len()).rev() {
        let d = match &mi[i] {
            MI::Wait { vm, lgkm } => {
                if *vm {
                    next_vm = i;
                }
                if *lgkm {
                    next_lgkm = i;
                }
                continue;
            }
            MI::Gload(_, MO::R(d), ..) | MI::Gatomic(_, MO::R(d), ..) => Some((*d, next_vm)),
            MI::Ds(_, Some(MO::R(d)), ..) => Some((*d, next_lgkm)),
            MI::Smem(_, d, _) | MI::Sload(_, d, ..) => Some((*d, next_lgkm)),
            _ => None,
        };
        if let Some((d, w)) = d {
            let k = d.0 as usize;
            end[k] = end[k].max(w);
        }
    }
    loop {
        let mut changed = false;
        for &(b, e) in &loops {
            for k in 0..n {
                if start[k] < b && end[k] > b && end[k] < e {
                    end[k] = e;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut order: Vec<usize> = (0..n).filter(|k| start[*k] != usize::MAX).collect();
    order.sort_by_key(|k| start[*k]);
    let mut busy_v = vec![None::<usize>; VGPR_LIMIT as usize];
    let mut busy_s = vec![None::<usize>; SGPR_LIMIT as usize];
    let mut assign = vec![u32::MAX; n];
    let (mut max_v, mut max_s) = (FIRST_FREE_VGPR, FIRST_FREE_SGPR);
    for k in order {
        let (cls, size) = vrs[k];
        let (busy, first, align) = match cls {
            Cls::V => (&mut busy_v, FIRST_FREE_VGPR, 1),
            Cls::S => (&mut busy_s, FIRST_FREE_SGPR, if size == 2 { 2 } else { 1 }),
        };
        let mut r = first.next_multiple_of(align);
        let found = loop {
            if r + size as u32 > busy.len() as u32 {
                break None;
            }
            let free = (r..r + size as u32).all(|x| busy[x as usize].is_none_or(|e| e < start[k]));
            if free {
                break Some(r);
            }
            r += align;
        };
        let r = found.ok_or_else(|| {
            format!(
                "out of {} registers (no spilling yet)",
                if cls == Cls::V { "vector" } else { "scalar" }
            )
        })?;
        for x in r..r + size as u32 {
            busy[x as usize] = Some(end[k]);
        }
        assign[k] = r;
        match cls {
            Cls::V => max_v = max_v.max(r + size as u32),
            Cls::S => max_s = max_s.max(r + size as u32),
        }
    }
    Ok((assign, max_v, max_s))
}

// ---------------------------------------------------------------- emission

/// Physical registers for virtual ones; each instruction slot's class follows the register's.
struct Phys<'a> {
    assign: &'a [u32],
    vrs: &'a [(Cls, u8)],
}

impl Phys<'_> {
    fn op(&self, m: &MO) -> Opnd {
        match m {
            MO::P(o) => *o,
            MO::Sub(r, i) => {
                let n = self.assign[r.0 as usize] + *i as u32;
                if self.vrs[r.0 as usize].0 == Cls::V { V(n) } else { S(n) }
            }
            MO::R(r) => {
                let n = self.assign[r.0 as usize];
                if self.vrs[r.0 as usize].0 == Cls::V {
                    V(n)
                } else {
                    S(n)
                }
            }
        }
    }
    fn vnum(&self, m: &MO) -> u32 {
        match self.op(m) {
            V(n) => n,
            o => panic!("expected a VGPR, got {o:?}"),
        }
    }
    fn sdefs(&self, m: &MI) -> Vec<u32> {
        let reg = |d: &MO| match self.op(d) {
            S(n) => vec![n],
            _ => vec![],
        };
        match m {
            MI::Sop2(_, d, ..) | MI::Sop1(_, d, _) => reg(d),
            MI::Smem(n, d, _) | MI::Sload(n, d, ..) => {
                let w = if n.ends_with("x2") { 2 } else { 1 };
                (0..w).map(|i| self.assign[d.0 as usize] + i).collect()
            }
            _ => vec![],
        }
    }
}

fn emit(mi: &[MI], assign: &[u32], vrs: &[(Cls, u8)], labels: u32) -> R<Vec<u32>> {
    let p = Phys { assign, vrs };
    let mut a = Asm::new();
    let ls: Vec<Label> = (0..=labels).map(|_| a.new_label()).collect();
    let lab = |l: &Label| ls[l.0 as usize];
    // VMEM instructions read SGPR address bases; a later SALU/SMEM write to one of them needs
    // a VALU in between on GFX10 (LLVM's VMEMtoScalarWriteHazard).
    let mut vmem_sgprs: HashSet<u32> = HashSet::new();
    for m in mi {
        if p.sdefs(m).iter().any(|r| vmem_sgprs.contains(r)) {
            a.vop1("v_nop", V(0), I(0));
            *a.words.last_mut().unwrap() = 0x7E00_0000; // v_nop has no operands
            vmem_sgprs.clear();
        }
        match m {
            MI::Sop2(n, d, x, y) => a.sop2(n, p.op(d), p.op(x), p.op(y)),
            MI::Sop1(n, d, x) => a.sop1(n, p.op(d), p.op(x)),
            MI::Scmp(n, x, y) => a.sopc(n, p.op(x), p.op(y)),
            MI::Smem(n, d, off) => a.smem(n, assign[d.0 as usize], 0, *off),
            MI::Sload(n, d, b, o, off) => a.smem_soff(
                n,
                assign[d.0 as usize],
                assign[b.0 as usize],
                o.map(|r| assign[r.0 as usize]).unwrap_or(125),
                *off,
            ),
            MI::Vop1(n, d, x) => a.vop1(n, p.op(d), p.op(x)),
            MI::Vop2(n, d, x, y) => a.vop2(n, p.op(d), p.op(x), p.op(y)),
            MI::Vop3(n, d, s, neg) => {
                let srcs: Vec<Opnd> = s.iter().map(|x| p.op(x)).collect();
                a.vop3(n, p.op(d), &srcs, *neg)
            }
            MI::Vop3b(n, d, sd, s) => {
                let srcs: Vec<Opnd> = s.iter().map(|x| p.op(x)).collect();
                a.vop3b(n, p.op(d), p.op(sd), &srcs)
            }
            MI::Gload(n, d, va, base, off) => {
                let b = assign[base.0 as usize];
                vmem_sgprs.extend([b, b + 1]);
                a.global(n, p.vnum(d), p.vnum(va), 0, Some(b), *off)
            }
            MI::Gstore(n, va, dat, base, off) => {
                let b = assign[base.0 as usize];
                vmem_sgprs.extend([b, b + 1]);
                a.global(n, 0, p.vnum(va), p.vnum(dat), Some(b), *off)
            }
            MI::Gatomic(n, d, va, dat, base, off) => {
                let b = assign[base.0 as usize];
                vmem_sgprs.extend([b, b + 1]);
                a.global(n, p.vnum(d), p.vnum(va), p.vnum(dat), Some(b), *off)
            }
            MI::Ds(n, d, addr, dat, off) => a.ds(
                n,
                d.as_ref().map(|d| p.vnum(d)).unwrap_or(0),
                p.vnum(addr),
                dat.as_ref().map(|d| p.vnum(d)).unwrap_or(0),
                *off,
            ),
            MI::Barrier => {
                // LDS writes (lgkm) and global stores (vscnt) must land before other waves read.
                a.waitcnt(None, Some(0));
                a.sopk("s_waitcnt_vscnt", Opnd::Null, 0);
                a.sopp("s_barrier", 0);
            }
            MI::Branch(n, l) => a.branch(n, lab(l)),
            MI::Bind(l) => a.bind(lab(l)),
            MI::LoopBegin | MI::LoopEnd => {}
            MI::Wait { vm, lgkm } => a.waitcnt(
                if *vm { Some(0) } else { None },
                if *lgkm { Some(0) } else { None },
            ),
            MI::End => a.endpgm(),
        }
        if matches!(
            m,
            MI::Vop1(..) | MI::Vop2(..) | MI::Vop3(..) | MI::Vop3b(..)
        ) {
            vmem_sgprs.clear();
        }
    }
    Ok(a.finish())
}
