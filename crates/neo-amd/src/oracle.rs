//! The LLVM oracle: the same neo IR through LLVM 21's AMDGPU backend, run on the same iGPU
//! through the same dispatch path. Used only to check neo-amd's own code generator.
//!
//! IR -> LLVM IR text (variables as allocas, structured control flow as basic blocks) ->
//! `opt-21 -O3` -> `llc-21 -mcpu=gfx1036` -> ELF; the kernel's .text and its kernel descriptor
//! (RSRC1/RSRC2 and user-SGPR layout) are taken from the object.

use crate::kernel::Kernel;
use neo_lang::ir::{Atomic, Bin, Builtin, Cmp, Func, Math, Node, Op, Space, Ty, Un, Val};
use std::collections::HashMap;
use std::fmt::Write;
use std::process::Command;

fn lty(t: &Ty) -> &'static str {
    match t {
        Ty::Bool => "i1",
        Ty::I32 | Ty::U32 => "i32",
        Ty::U8 => "i8",
        Ty::U64 => "i64",
        Ty::F32 => "float",
        Ty::Ptr(Space::Global, _) => "ptr addrspace(1)",
        Ty::Ptr(Space::Shared, _) => "ptr addrspace(3)",
        Ty::Struct(_) => unreachable!("structs are only pointees"),
    }
}

struct Gen<'f> {
    f: &'f Func,
    out: String,
    names: HashMap<Val, String>,
    tmp: u32,
    block: u32,
    loops: Vec<(String, String)>, // (latch, exit)
    decls: std::collections::BTreeSet<String>,
}

impl Gen<'_> {
    fn t(&mut self) -> String {
        self.tmp += 1;
        format!("%t{}", self.tmp)
    }
    fn bb(&mut self, hint: &str) -> String {
        self.block += 1;
        format!("{hint}{}", self.block)
    }
    fn label(&mut self, l: &str) {
        let _ = writeln!(self.out, "{l}:");
    }
    fn n(&self, v: Val) -> String {
        self.names.get(&v).cloned().unwrap_or_else(|| panic!("oracle: no name for {v:?}"))
    }
    fn line(&mut self, s: String) {
        self.out.push_str("  ");
        self.out.push_str(&s);
        self.out.push('\n');
    }
    fn intrinsic(&mut self, decl: &str) {
        self.decls.insert(decl.to_string());
    }

    fn nodes(&mut self, ns: &[Node]) {
        for n in ns {
            self.node(n);
        }
    }

    /// A terminator ends the block; following (dead) code goes into a fresh one.
    fn terminate(&mut self, s: String) {
        self.line(s);
        let dead = self.bb("dead");
        self.label(&dead);
    }

    fn node(&mut self, n: &Node) {
        match n {
            Node::Def(v, op) => self.def(*v, op),
            Node::Store { ptr, val } => {
                let elem = self.f.ty(*ptr).pointee().unwrap().clone();
                let pt = lty(self.f.ty(*ptr));
                let (p, x) = (self.n(*ptr), self.n(*val));
                if elem == Ty::U8 {
                    let t = self.t();
                    self.line(format!("{t} = trunc i32 {x} to i8"));
                    self.line(format!("store i8 {t}, {pt} {p}, align 1"));
                } else {
                    self.line(format!("store {} {x}, {pt} {p}, align 4", lty(&elem)));
                }
            }
            Node::WriteVar(var, v) => {
                let t = lty(&self.f.vars[var.0 as usize].1);
                let x = self.n(*v);
                self.line(format!("store {t} {x}, ptr addrspace(5) %var{}", var.0));
            }
            Node::If { cond, then, els } => {
                let (bt, be, bj) = (self.bb("then"), self.bb("else"), self.bb("join"));
                let c = self.n(*cond);
                self.line(format!("br i1 {c}, label %{bt}, label %{be}"));
                self.label(&bt);
                self.nodes(then);
                self.line(format!("br label %{bj}"));
                self.label(&be);
                self.nodes(els);
                self.line(format!("br label %{bj}"));
                self.label(&bj);
            }
            Node::Loop { body, latch } => {
                let (head, bl, exit) = (self.bb("head"), self.bb("latch"), self.bb("exit"));
                self.line(format!("br label %{head}"));
                self.label(&head);
                self.loops.push((bl.clone(), exit.clone()));
                self.nodes(body);
                self.line(format!("br label %{bl}"));
                self.label(&bl);
                self.loops.pop();
                self.nodes(latch);
                self.line(format!("br label %{head}"));
                self.label(&exit);
            }
            Node::Break => {
                let e = self.loops.last().unwrap().1.clone();
                self.terminate(format!("br label %{e}"));
            }
            Node::Continue => {
                let l = self.loops.last().unwrap().0.clone();
                self.terminate(format!("br label %{l}"));
            }
            Node::Return => self.terminate("ret void".into()),
            Node::Barrier => {
                // __syncthreads: workgroup release, barrier, workgroup acquire.
                self.intrinsic("declare void @llvm.amdgcn.s.barrier()");
                self.line("fence syncscope(\"workgroup\") release".into());
                self.line("call void @llvm.amdgcn.s.barrier()".into());
                self.line("fence syncscope(\"workgroup\") acquire".into());
            }
        }
    }

    fn def(&mut self, v: Val, op: &Op) {
        let ty = self.f.ty(v).clone();
        let lt = lty(&ty);
        let name = format!("%v{}", v.0);
        let alias = |g: &mut Self, s: String| {
            g.names.insert(v, s);
        };
        match op {
            Op::Const(bits) => {
                let s = match ty {
                    Ty::F32 => format!("0x{:016X}", (f32::from_bits(*bits) as f64).to_bits()),
                    Ty::Bool => (if *bits != 0 { "true" } else { "false" }).into(),
                    _ => (*bits as i32).to_string(),
                };
                return alias(self, s);
            }
            Op::Param(i) => {
                let p = &self.f.params[*i as usize];
                if p.ty == Ty::Bool {
                    self.line(format!("{name} = trunc i8 %p{i} to i1"));
                } else if p.ty == Ty::U8 {
                    // u8 values are i32 inside the generated IR, as after a u8 load.
                    self.line(format!("{name} = zext i8 %p{i} to i32"));
                } else {
                    return alias(self, format!("%p{i}"));
                }
            }
            Op::Builtin(b, axis) => {
                let ax = ["x", "y", "z"][*axis as usize];
                match b {
                    Builtin::ThreadId | Builtin::BlockId => {
                        let f = if *b == Builtin::ThreadId {
                            "workitem"
                        } else {
                            "workgroup"
                        };
                        self.intrinsic(&format!("declare i32 @llvm.amdgcn.{f}.id.{ax}()"));
                        self.line(format!("{name} = call i32 @llvm.amdgcn.{f}.id.{ax}()"));
                    }
                    Builtin::BlockDim => return alias(self, format!("%block_dim_{ax}")),
                    Builtin::GridDim => return alias(self, format!("%grid_dim_{ax}")),
                }
            }
            Op::Un(k, a) => {
                let x = self.n(*a);
                let s = match (k, &ty) {
                    (Un::Neg, Ty::F32) => format!("fneg float {x}"),
                    (Un::Neg, _) => format!("sub i32 0, {x}"),
                    (Un::Not, Ty::Bool) => format!("xor i1 {x}, true"),
                    (Un::Not, _) => format!("xor i32 {x}, -1"),
                };
                self.line(format!("{name} = {s}"));
            }
            Op::Bin(k, a, b) => {
                let (x, mut y) = (self.n(*a), self.n(*b));
                if ty == Ty::U64 && *self.f.ty(*b) != Ty::U64 {
                    // A 64-bit shift's amount is a u32 in the IR.
                    let z = self.t();
                    self.line(format!("{z} = zext i32 {y} to i64"));
                    y = z;
                }
                let signed = ty == Ty::I32;
                let s = match (k, &ty) {
                    (Bin::Add, Ty::F32) => format!("fadd float {x}, {y}"),
                    (Bin::Sub, Ty::F32) => format!("fsub float {x}, {y}"),
                    (Bin::Mul, Ty::F32) => format!("fmul float {x}, {y}"),
                    (Bin::Div, Ty::F32) => format!("fdiv float {x}, {y}"),
                    (Bin::Min | Bin::Max, Ty::F32) => {
                        let f = if *k == Bin::Min { "minnum" } else { "maxnum" };
                        self.intrinsic(&format!("declare float @llvm.{f}.f32(float, float)"));
                        format!("call float @llvm.{f}.f32(float {x}, float {y})")
                    }
                    (Bin::Min | Bin::Max, _) => {
                        let f = match (k, signed) {
                            (Bin::Min, true) => "smin",
                            (Bin::Min, false) => "umin",
                            (_, true) => "smax",
                            _ => "umax",
                        };
                        self.intrinsic(&format!("declare i32 @llvm.{f}.i32(i32, i32)"));
                        format!("call i32 @llvm.{f}.i32(i32 {x}, i32 {y})")
                    }
                    (k, _) => {
                        let o = match k {
                            Bin::Add => "add",
                            Bin::Sub => "sub",
                            Bin::Mul => "mul",
                            Bin::Div if signed => "sdiv",
                            Bin::Div => "udiv",
                            Bin::Rem if signed => "srem",
                            Bin::Rem => "urem",
                            Bin::Shl => "shl",
                            Bin::Shr if signed => "ashr",
                            Bin::Shr => "lshr",
                            Bin::And => "and",
                            Bin::Or => "or",
                            _ => "xor",
                        };
                        format!("{o} {lt} {x}, {y}")
                    }
                };
                self.line(format!("{name} = {s}"));
            }
            Op::Cmp(k, a, b) => {
                let t = self.f.ty(*a).clone();
                let (x, y) = (self.n(*a), self.n(*b));
                let pred = match (&t, k) {
                    (Ty::F32, Cmp::Eq) => "fcmp oeq",
                    (Ty::F32, Cmp::Ne) => "fcmp une",
                    (Ty::F32, Cmp::Lt) => "fcmp olt",
                    (Ty::F32, Cmp::Le) => "fcmp ole",
                    (Ty::F32, Cmp::Gt) => "fcmp ogt",
                    (Ty::F32, Cmp::Ge) => "fcmp oge",
                    (_, Cmp::Eq) => "icmp eq",
                    (_, Cmp::Ne) => "icmp ne",
                    (Ty::I32, Cmp::Lt) => "icmp slt",
                    (Ty::I32, Cmp::Le) => "icmp sle",
                    (Ty::I32, Cmp::Gt) => "icmp sgt",
                    (Ty::I32, Cmp::Ge) => "icmp sge",
                    (_, Cmp::Lt) => "icmp ult",
                    (_, Cmp::Le) => "icmp ule",
                    (_, Cmp::Gt) => "icmp ugt",
                    (_, Cmp::Ge) => "icmp uge",
                };
                self.line(format!("{name} = {pred} {} {x}, {y}", lty(&t)));
            }
            Op::Select(c, a, b) => {
                let (c, x, y) = (self.n(*c), self.n(*a), self.n(*b));
                self.line(format!("{name} = select i1 {c}, {lt} {x}, {lt} {y}"));
            }
            Op::Conv(a) => {
                let from = self.f.ty(*a).clone();
                let x = self.n(*a);
                let int = |t: &Ty| matches!(t, Ty::I32 | Ty::U32 | Ty::U8);
                if int(&from) && int(&ty) || matches!((&from, &ty), (Ty::Ptr(..), Ty::Ptr(..))) {
                    return alias(self, x);
                }
                let wide = match (&from, &ty) {
                    (Ty::U32 | Ty::U8, Ty::U64) => Some("zext i32"),
                    (Ty::I32, Ty::U64) => Some("sext i32"),
                    (Ty::U64, Ty::U32 | Ty::I32) => Some("trunc i64"),
                    _ => None,
                };
                if let Some(o) = wide {
                    let to = if ty == Ty::U64 { "i64" } else { "i32" };
                    self.line(format!("{name} = {o} {x} to {to}"));
                    return alias(self, name);
                }
                let o = match (&from, &ty) {
                    (Ty::I32, Ty::F32) => "sitofp",
                    (Ty::U32 | Ty::U8, Ty::F32) => "uitofp",
                    (Ty::F32, Ty::U32) => "fptoui",
                    (Ty::F32, Ty::I32) => "fptosi",
                    _ => panic!("conversion {from} -> {ty}"),
                };
                self.line(format!("{name} = {o} {} {x} to {lt}", lty(&from)));
            }
            Op::PtrAdd(p, off) => {
                let pt = lty(self.f.ty(*p));
                let (p, o) = (self.n(*p), self.n(*off));
                if pt.ends_with("(3)") {
                    self.line(format!("{name} = getelementptr i8, {pt} {p}, i32 {o}"));
                } else {
                    let z = self.t();
                    self.line(format!("{z} = zext i32 {o} to i64"));
                    self.line(format!("{name} = getelementptr i8, {pt} {p}, i64 {z}"));
                }
            }
            Op::Load(p) => {
                let elem = self.f.ty(*p).pointee().unwrap().clone();
                let pt = lty(self.f.ty(*p));
                let p = self.n(*p);
                if elem == Ty::U8 {
                    let t = self.t();
                    self.line(format!("{t} = load i8, {pt} {p}, align 1"));
                    self.line(format!("{name} = zext i8 {t} to i32"));
                } else {
                    self.line(format!("{name} = load {lt}, {pt} {p}, align 4"));
                }
            }
            Op::Shared(off) => {
                self.line(format!(
                    "{name} = getelementptr i8, ptr addrspace(3) @neo.lds, i32 {off}"
                ));
            }
            Op::Atomic(k, p, x) => {
                let pt = lty(self.f.ty(*p));
                let signed = ty == Ty::I32;
                let op = match k {
                    Atomic::Add => "add",
                    Atomic::Sub => "sub",
                    Atomic::Min if signed => "min",
                    Atomic::Min => "umin",
                    Atomic::Max if signed => "max",
                    Atomic::Max => "umax",
                    Atomic::And => "and",
                    Atomic::Or => "or",
                    Atomic::Xor => "xor",
                    Atomic::Exch => "xchg",
                };
                let scope = if pt.ends_with("(3)") { "workgroup" } else { "agent" };
                let (p, x) = (self.n(*p), self.n(*x));
                self.line(format!(
                    "{name} = atomicrmw {op} {pt} {p}, {lt} {x} syncscope(\"{scope}\") monotonic, align {}",
                    if ty == Ty::U64 { 8 } else { 4 }
                ));
            }
            Op::ReadVar(var) => {
                self.line(format!(
                    "{name} = load {lt}, ptr addrspace(5) %var{}",
                    var.0
                ));
            }
            Op::Math(m, a) => {
                let x = self.n(*a);
                let f = match m {
                    Math::Abs => "fabs",
                    Math::Floor => "floor",
                    Math::Ceil => "ceil",
                    Math::Trunc => "trunc",
                    Math::Sqrt => "sqrt",
                    Math::Sin => "sin",
                    Math::Cos => "cos",
                    // CUDA's rsqrtf is the hardware approximation; so is v_rsq_f32.
                    Math::Rsqrt => "amdgcn.rsq",
                };
                self.intrinsic(&format!("declare float @llvm.{f}.f32(float)"));
                self.line(format!("{name} = call float @llvm.{f}.f32(float {x})"));
            }
        }
        self.names.insert(v, name);
    }
}

/// LLVM IR for `f`. Parameters come first (CUDA packing), then block_dim.xyz and grid_dim.xyz
/// as i32, which LLVM places at the same 4-aligned offset neo-amd uses.
pub fn llvm_ir(f: &Func) -> String {
    let mut g = Gen {
        f,
        out: String::new(),
        names: HashMap::new(),
        tmp: 0,
        block: 0,
        loops: vec![],
        decls: Default::default(),
    };
    let mut sig: Vec<String> = f
        .params
        .iter()
        .enumerate()
        .map(|(i, p)| {
            // No `noalias`: neo kernels follow CUDA without `__restrict__`, so two pointer
            // parameters may point at the same memory.
            format!("{} %p{i}", if matches!(p.ty, Ty::Bool | Ty::U8) { "i8" } else { lty(&p.ty) })
        })
        .collect();
    for n in [
        "block_dim_x",
        "block_dim_y",
        "block_dim_z",
        "grid_dim_x",
        "grid_dim_y",
        "grid_dim_z",
    ] {
        sig.push(format!("i32 %{n}"));
    }
    let _ = writeln!(
        g.out,
        "define amdgpu_kernel void @{}({}) #0 {{",
        f.name,
        sig.join(", ")
    );
    g.label("entry");
    for (i, (_, t)) in f.vars.iter().enumerate() {
        g.line(format!("%var{i} = alloca {}, addrspace(5)", lty(t)));
    }
    g.nodes(&f.body);
    g.line("ret void".into());
    g.out.push_str("}\n\n");
    for d in &g.decls {
        g.out.push_str(d);
        g.out.push('\n');
    }
    if f.shared_bytes > 0 {
        let _ = writeln!(
            g.out,
            "@neo.lds = internal addrspace(3) global [{} x i8] poison, align 16",
            f.shared_bytes
        );
    }
    g.out.push_str(
        "\nattributes #0 = { \"amdgpu-no-dispatch-ptr\" \"amdgpu-no-queue-ptr\" \"amdgpu-no-implicitarg-ptr\" \
         \"amdgpu-no-dispatch-id\" \"amdgpu-no-hostcall-ptr\" \"amdgpu-no-heap-ptr\" \"amdgpu-no-multigrid-sync-arg\" \
         \"amdgpu-no-default-queue\" \"amdgpu-no-completion-action\" \"amdgpu-no-lds-kernel-id\" \"amdgpu-flat-work-group-size\"=\"1,1024\" }\n",
    );
    g.out
}

/// A kernel compiled by LLVM, with the RSRC words and user-SGPR prefix its descriptor asks for.
pub struct LlvmKernel {
    pub kernel: Kernel,
    pub rsrc1: u32,
    pub rsrc2: u32,
    /// Zero dwords to pass before the kernarg pointer in the user SGPRs.
    pub user_prefix: u32,
    pub asm: String,
}

pub fn compile(f: &Func, mcpu: &str, dir: &std::path::Path) -> Result<LlvmKernel, String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let ll = dir.join(format!("{}.ll", f.name));
    let opt = dir.join(format!("{}.opt.ll", f.name));
    let obj = dir.join(format!("{}.o", f.name));
    std::fs::write(&ll, llvm_ir(f)).map_err(|e| e.to_string())?;
    let run = |cmd: &mut Command| -> Result<(), String> {
        let o = cmd.output().map_err(|e| e.to_string())?;
        if o.status.success() {
            Ok(())
        } else {
            Err(String::from_utf8_lossy(&o.stderr).into_owned())
        }
    };
    let triple = "-mtriple=amdgcn-amd-amdhsa";
    let cpu = format!("-mcpu={mcpu}");
    run(Command::new("/usr/bin/opt-21")
        .args(["-O3", "-S", triple, &cpu, "-mattr=+wavefrontsize32"])
        .arg(&ll)
        .arg("-o")
        .arg(&opt))?;
    run(Command::new("/usr/bin/llc-21")
        .args([
            "-O3",
            triple,
            &cpu,
            "-mattr=+wavefrontsize32",
            "-filetype=obj",
        ])
        .arg(&opt)
        .arg("-o")
        .arg(&obj))?;
    let asm_out = Command::new("/usr/bin/llc-21")
        .args(["-O3", triple, &cpu, "-mattr=+wavefrontsize32"])
        .arg(&opt)
        .arg("-o")
        .arg("-")
        .output()
        .map_err(|e| e.to_string())?;
    let asm = String::from_utf8_lossy(&asm_out.stdout).into_owned();
    let section = |name: &str| -> Result<Vec<u8>, String> {
        let out = dir.join(format!("{}{}.bin", f.name, name));
        run(Command::new("/usr/bin/llvm-objcopy-21")
            .args(["-O", "binary", &format!("--only-section={name}")])
            .arg(&obj)
            .arg(&out))?;
        std::fs::read(&out).map_err(|e| e.to_string())
    };
    let text = section(".text")?;
    let kd = section(".rodata")?;
    if kd.len() < 64 {
        return Err("no kernel descriptor in the LLVM object".into());
    }
    let u32_at = |o: usize| u32::from_le_bytes(kd[o..o + 4].try_into().unwrap());
    let (rsrc1, rsrc2) = (u32_at(48), u32_at(52));
    let props = u16::from_le_bytes(kd[56..58].try_into().unwrap());
    // Bits: 0 private segment buffer (4), 1 dispatch ptr, 2 queue ptr, 3 kernarg ptr, 4 dispatch
    // id, 5 flat scratch init.
    if props & 0b110110 != 0 {
        return Err(format!(
            "LLVM kernel wants user SGPRs this runner does not provide (properties {props:#x})"
        ));
    }
    if props & 0b1000 == 0 {
        return Err("LLVM kernel does not take a kernarg pointer".into());
    }
    if u32_at(4) != 0 {
        return Err("LLVM kernel needs scratch memory".into());
    }
    let user_prefix = if props & 1 != 0 { 4 } else { 0 };
    let code: Vec<u32> = text
        .chunks(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], *c.get(2).unwrap_or(&0), *c.get(3).unwrap_or(&0)]))
        .collect();
    let kernel = Kernel {
        name: f.name.clone(),
        code,
        vgprs: 0,
        sgprs: 0,
        lds_bytes: u32_at(0),
        params_bytes: f.params_bytes,
        params: f.params.clone(),
    };
    Ok(LlvmKernel {
        kernel,
        rsrc1,
        rsrc2,
        user_prefix,
        asm,
    })
}
