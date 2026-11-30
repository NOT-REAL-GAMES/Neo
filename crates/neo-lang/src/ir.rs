//! Typed, structured IR for compute kernels.
//!
//! Values are numbered and typed; per-thread mutable variables (`let`, C declarations) are
//! explicit `Var`s read and written by nodes, so no phi nodes are needed. Control flow stays
//! structured (if / loop / break / continue / return), which maps directly onto AMD's EXEC-mask
//! divergence and onto CUDA, HLSL and LLVM.
//!
//! Lowering follows C's rules: integer literals are `i32` unless suffixed `u`, float literals are
//! `f32`, arithmetic applies the usual conversions (f32 > u32 > i32, bool and u8 promote to i32),
//! and comparisons yield `bool`. `&&`, `||` and `?:` currently evaluate both sides (a
//! GPU-style select), so a side that reads memory is read even when C would skip it.

use crate::body::{BinOp, Expr, ExprKind, Stmt, StmtKind, TypeExpr, UnOp, parse_body};
use crate::{AddressSpace, Diagnostic, Kernel, ParseError, Span, TypeName};
use std::collections::HashMap;
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Ty {
    Bool,
    I32,
    U32,
    F32,
    /// Only as a memory element type: loads zero-extend to u32, stores truncate.
    U8,
    Ptr(Space, Box<Ty>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Space {
    Global,
    Shared,
}

impl Ty {
    pub fn size(&self) -> u32 {
        match self {
            Ty::U8 | Ty::Bool => 1,
            Ty::I32 | Ty::U32 | Ty::F32 => 4,
            Ty::Ptr(..) => 8,
        }
    }
    pub fn is_int(&self) -> bool {
        matches!(self, Ty::I32 | Ty::U32 | Ty::U8)
    }
    pub fn pointee(&self) -> Option<&Ty> {
        match self {
            Ty::Ptr(_, t) => Some(t),
            _ => None,
        }
    }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Ty::Bool => write!(f, "bool"),
            Ty::I32 => write!(f, "i32"),
            Ty::U32 => write!(f, "u32"),
            Ty::F32 => write!(f, "f32"),
            Ty::U8 => write!(f, "u8"),
            Ty::Ptr(Space::Global, t) => write!(f, "global {t}*"),
            Ty::Ptr(Space::Shared, t) => write!(f, "shared {t}*"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Val(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Var(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Builtin {
    ThreadId,
    BlockId,
    BlockDim,
    GridDim,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Un {
    Neg,
    /// Bitwise not on integers, logical not on bool.
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Bin {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Shl,
    Shr,
    And,
    Or,
    Xor,
    Min,
    Max,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Cmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Math {
    Abs,
    Floor,
    Ceil,
    Trunc,
    Sqrt,
    Rsqrt,
    Sin,
    Cos,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    /// A constant of the value's type, as its 32-bit pattern.
    Const(u32),
    Param(u32),
    Builtin(Builtin, u8),
    Un(Un, Val),
    /// Operands have the result's type (comparison operands share a type).
    Bin(Bin, Val, Val),
    Cmp(Cmp, Val, Val),
    Select(Val, Val, Val),
    /// Numeric conversion to the value's type (C cast semantics).
    Conv(Val),
    /// `ptr + byte offset` (u32 offset, 64-bit pointer).
    PtrAdd(Val, Val),
    Load(Val),
    ReadVar(Var),
    Math(Math, Val),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Node {
    Def(Val, Op),
    Store {
        ptr: Val,
        val: Val,
    },
    WriteVar(Var, Val),
    If {
        cond: Val,
        then: Vec<Node>,
        els: Vec<Node>,
    },
    /// Runs `body`, then `latch`, forever; `Break` leaves, `Continue` goes to `latch`.
    Loop {
        body: Vec<Node>,
        latch: Vec<Node>,
    },
    Break,
    Continue,
    Return,
    Barrier,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    pub name: String,
    pub ty: Ty,
    /// Byte offset in the packed (CUDA-style) argument buffer.
    pub offset: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Func {
    pub name: String,
    pub params: Vec<Param>,
    pub params_bytes: u32,
    pub vals: Vec<Ty>,
    pub vars: Vec<(String, Ty)>,
    pub body: Vec<Node>,
}

impl Func {
    pub fn ty(&self, v: Val) -> &Ty {
        &self.vals[v.0 as usize]
    }
}

// ---------------------------------------------------------------- lowering

pub fn lower_kernel(source: &str, kernel: &Kernel) -> Result<Func, ParseError> {
    let base = kernel.span.start
        + source[kernel.span.start..]
            .find('{')
            .map(|i| i + 1)
            .unwrap_or(0);
    let stmts = parse_body(&kernel.body, base)?;
    let mut params = Vec::new();
    let mut off = 0u32;
    for p in &kernel.params {
        let ty = param_ty(&p.ty.base, p.ty.pointer_depth, p.address_space).ok_or_else(|| {
            err(
                format!("parameter `{}`: type not supported yet", p.name),
                kernel.span,
            )
        })?;
        let size = ty.size();
        off = off.next_multiple_of(size);
        params.push(Param {
            name: p.name.clone(),
            ty,
            offset: off,
        });
        off += size;
    }
    let mut cx = Cx {
        f: Func {
            name: kernel.name.clone(),
            params,
            params_bytes: off,
            vals: vec![],
            vars: vec![],
            body: vec![],
        },
        scopes: vec![HashMap::new()],
        out: vec![vec![]],
    };
    for (i, p) in cx.f.params.clone().iter().enumerate() {
        let v = cx.def(p.ty.clone(), Op::Param(i as u32));
        cx.scopes[0].insert(p.name.clone(), Binding::Value(v));
    }
    cx.stmts(&stmts)?;
    cx.f.body = cx.out.pop().unwrap();
    Ok(cx.f)
}

fn err(msg: impl Into<String>, span: Span) -> ParseError {
    ParseError {
        diagnostic: Diagnostic::new(msg, span),
    }
}

fn param_ty(base: &TypeName, depth: usize, space: Option<AddressSpace>) -> Option<Ty> {
    let scalar = match base {
        TypeName::Bool => Ty::Bool,
        TypeName::I32 => Ty::I32,
        TypeName::U32 | TypeName::U8x4Unorm => Ty::U32,
        TypeName::U8 => Ty::U8,
        TypeName::F32 => Ty::F32,
        _ => return None,
    };
    match depth {
        0 => Some(scalar),
        1 => Some(Ty::Ptr(
            if space == Some(AddressSpace::Shared) {
                Space::Shared
            } else {
                Space::Global
            },
            Box::new(scalar),
        )),
        _ => None,
    }
}

fn type_of(t: &TypeExpr) -> Option<Ty> {
    let scalar = match t.base.as_str() {
        "bool" => Ty::Bool,
        "i32" | "int" | "signed int" => Ty::I32,
        "u32" | "uint" | "unsigned int" | "u8x4_unorm" => Ty::U32,
        "u8" | "unsigned char" => Ty::U8,
        "f32" | "float" => Ty::F32,
        _ => return None,
    };
    let mut ty = scalar;
    for _ in 0..t.pointer_depth {
        ty = Ty::Ptr(Space::Global, Box::new(ty));
    }
    Some(ty)
}

#[derive(Clone, Copy)]
enum Binding {
    Value(Val),
    Var(Var),
}

struct Cx {
    f: Func,
    scopes: Vec<HashMap<String, Binding>>,
    out: Vec<Vec<Node>>,
}

type R<T> = Result<T, ParseError>;

impl Cx {
    fn def(&mut self, ty: Ty, op: Op) -> Val {
        let v = Val(self.f.vals.len() as u32);
        self.f.vals.push(ty);
        self.out.last_mut().unwrap().push(Node::Def(v, op));
        v
    }
    fn emit(&mut self, n: Node) {
        self.out.last_mut().unwrap().push(n);
    }
    fn ty(&self, v: Val) -> Ty {
        self.f.vals[v.0 as usize].clone()
    }
    fn lookup(&self, name: &str) -> Option<Binding> {
        self.scopes.iter().rev().find_map(|s| s.get(name).copied())
    }
    fn region(&mut self, f: impl FnOnce(&mut Self) -> R<()>) -> R<Vec<Node>> {
        self.out.push(vec![]);
        self.scopes.push(HashMap::new());
        let r = f(self);
        self.scopes.pop();
        let nodes = self.out.pop().unwrap();
        r.map(|_| nodes)
    }

    fn konst(&mut self, ty: Ty, bits: u32) -> Val {
        self.def(ty, Op::Const(bits))
    }

    /// Converts `v` to `to` (no-op when equal).
    fn conv(&mut self, v: Val, to: &Ty) -> Val {
        let from = self.ty(v);
        if &from == to {
            return v;
        }
        if *to == Ty::Bool {
            let z = self.zero(&from);
            return self.def(Ty::Bool, Op::Cmp(Cmp::Ne, v, z));
        }
        if from == Ty::Bool {
            let (one, zero) = (self.one(to), self.zero(to));
            return self.def(to.clone(), Op::Select(v, one, zero));
        }
        self.def(to.clone(), Op::Conv(v))
    }
    fn zero(&mut self, t: &Ty) -> Val {
        self.konst(t.clone(), 0)
    }
    fn one(&mut self, t: &Ty) -> Val {
        let bits = if *t == Ty::F32 { 1.0f32.to_bits() } else { 1 };
        self.konst(t.clone(), bits)
    }

    /// C usual arithmetic conversions for two operands.
    fn common(&self, a: &Ty, b: &Ty) -> Ty {
        if *a == Ty::F32 || *b == Ty::F32 {
            Ty::F32
        } else if *a == Ty::U32 || *b == Ty::U32 {
            Ty::U32
        } else {
            Ty::I32
        }
    }

    fn stmts(&mut self, ss: &[Stmt]) -> R<()> {
        for s in ss {
            self.stmt(s)?;
        }
        Ok(())
    }

    fn stmt(&mut self, s: &Stmt) -> R<()> {
        match &s.kind {
            StmtKind::Let { name, ty, init } => {
                let t = type_of(ty)
                    .ok_or_else(|| err(format!("type `{}` not supported yet", ty.base), s.span))?;
                let var = Var(self.f.vars.len() as u32);
                self.f.vars.push((name.clone(), t.clone()));
                let init = match init {
                    Some(e) => {
                        let v = self.rvalue(e)?;
                        self.assign_conv(v, &t, e.span)?
                    }
                    None => self.zero(&t),
                };
                self.emit(Node::WriteVar(var, init));
                self.scopes
                    .last_mut()
                    .unwrap()
                    .insert(name.clone(), Binding::Var(var));
            }
            StmtKind::Assign { lhs, op, rhs } => {
                let r = self.rvalue(rhs)?;
                let value = match op {
                    None => r,
                    Some(op) => {
                        let cur = self.rvalue(lhs)?;
                        self.binary(*op, cur, r, s.span)?
                    }
                };
                self.store_to(lhs, value)?;
            }
            StmtKind::Expr(e) => match &e.kind {
                ExprKind::PreIncDec(..) | ExprKind::PostIncDec(..) => {
                    self.rvalue(e)?;
                }
                ExprKind::Call(name, args) if name == "block_barrier" && args.is_empty() => {
                    self.emit(Node::Barrier)
                }
                _ => {
                    self.rvalue(e)?;
                }
            },
            StmtKind::If { cond, then, els } => {
                let c = self.rvalue(cond)?;
                let c = self.conv(c, &Ty::Bool);
                let then = self.region(|cx| cx.stmts(then))?;
                let els = self.region(|cx| cx.stmts(els))?;
                self.emit(Node::If { cond: c, then, els });
            }
            StmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                self.scopes.push(HashMap::new());
                if let Some(i) = init {
                    self.stmt(i)?;
                }
                let lp = self.loop_node(cond.as_ref(), body, step.as_deref())?;
                self.emit(lp);
                self.scopes.pop();
            }
            StmtKind::While { cond, body } => {
                let lp = self.loop_node(Some(cond), body, None)?;
                self.emit(lp);
            }
            StmtKind::Break => self.emit(Node::Break),
            StmtKind::Continue => self.emit(Node::Continue),
            StmtKind::Return(None) => self.emit(Node::Return),
            StmtKind::Return(Some(e)) => return Err(err("kernels cannot return a value", e.span)),
            StmtKind::Block(b) => {
                let nodes = self.region(|cx| cx.stmts(b))?;
                self.out.last_mut().unwrap().extend(nodes);
            }
            StmtKind::Shared { .. } => {
                return Err(err("shared arrays are not supported by the IR yet", s.span));
            }
            StmtKind::LocalArray { .. } => {
                return Err(err("local arrays are not supported by the IR yet", s.span));
            }
            StmtKind::Struct { .. } => {
                return Err(err("structs are not supported by the IR yet", s.span));
            }
        }
        Ok(())
    }

    fn loop_node(&mut self, cond: Option<&Expr>, body: &[Stmt], step: Option<&Stmt>) -> R<Node> {
        let body = self.region(|cx| {
            if let Some(c) = cond {
                let v = cx.rvalue(c)?;
                let v = cx.conv(v, &Ty::Bool);
                let nv = cx.def(Ty::Bool, Op::Un(Un::Not, v));
                cx.emit(Node::If {
                    cond: nv,
                    then: vec![Node::Break],
                    els: vec![],
                });
            }
            cx.stmts(body)
        })?;
        let latch = self.region(|cx| match step {
            Some(s) => cx.stmt(s),
            None => Ok(()),
        })?;
        Ok(Node::Loop { body, latch })
    }

    /// Implicit conversion on assignment / initialisation.
    fn assign_conv(&mut self, v: Val, to: &Ty, span: Span) -> R<Val> {
        let from = self.ty(v);
        match (&from, to) {
            (Ty::Ptr(..), Ty::Ptr(..)) => Ok(v),
            (Ty::Ptr(..), _) | (_, Ty::Ptr(..)) => {
                Err(err(format!("cannot assign {from} to {to}"), span))
            }
            _ => Ok(self.conv(v, to)),
        }
    }

    fn store_to(&mut self, lhs: &Expr, value: Val) -> R<()> {
        match &lhs.kind {
            ExprKind::Ident(n) => match self.lookup(n) {
                Some(Binding::Var(var)) => {
                    let t = self.f.vars[var.0 as usize].1.clone();
                    let v = self.assign_conv(value, &t, lhs.span)?;
                    self.emit(Node::WriteVar(var, v));
                    Ok(())
                }
                Some(Binding::Value(_)) => Err(err(
                    format!("`{n}` is a parameter and cannot be assigned"),
                    lhs.span,
                )),
                None => Err(err(format!("unknown name `{n}`"), lhs.span)),
            },
            ExprKind::Index(..) | ExprKind::Unary(UnOp::Deref, _) => {
                let ptr = self.address(lhs)?;
                let elem = self.ty(ptr).pointee().unwrap().clone();
                let v = self.assign_conv(
                    value,
                    if elem == Ty::U8 { &Ty::U32 } else { &elem },
                    lhs.span,
                )?;
                self.emit(Node::Store { ptr, val: v });
                Ok(())
            }
            _ => Err(err(
                "this kind of assignment target is not supported yet",
                lhs.span,
            )),
        }
    }

    /// The pointer an lvalue denotes (`p[i]`, `*p`).
    fn address(&mut self, e: &Expr) -> R<Val> {
        match &e.kind {
            ExprKind::Index(p, i) => {
                let p = self.rvalue(p)?;
                let elem = self
                    .ty(p)
                    .pointee()
                    .cloned()
                    .ok_or_else(|| err("indexing a non-pointer", e.span))?;
                let i = self.rvalue(i)?;
                if !self.ty(i).is_int() {
                    return Err(err("index must be an integer", e.span));
                }
                let i = self.conv(i, &Ty::U32);
                let off = if elem.size() == 1 {
                    i
                } else {
                    let sz = self.konst(Ty::U32, elem.size());
                    self.def(Ty::U32, Op::Bin(Bin::Mul, i, sz))
                };
                let t = self.ty(p);
                Ok(self.def(t, Op::PtrAdd(p, off)))
            }
            ExprKind::Unary(UnOp::Deref, p) => {
                let p = self.rvalue(p)?;
                if self.ty(p).pointee().is_none() {
                    return Err(err("dereferencing a non-pointer", e.span));
                }
                Ok(p)
            }
            _ => Err(err("not an addressable expression", e.span)),
        }
    }

    fn binary(&mut self, op: BinOp, a: Val, b: Val, span: Span) -> R<Val> {
        let (ta, tb) = (self.ty(a), self.ty(b));
        if let (Ty::Ptr(..), BinOp::Add | BinOp::Sub) = (&ta, op) {
            let elem = ta.pointee().unwrap().clone();
            let mut i = self.conv(b, &Ty::U32);
            if op == BinOp::Sub {
                i = self.def(Ty::U32, Op::Un(Un::Neg, i));
            }
            let sz = self.konst(Ty::U32, elem.size());
            let off = self.def(Ty::U32, Op::Bin(Bin::Mul, i, sz));
            return Ok(self.def(ta, Op::PtrAdd(a, off)));
        }
        if matches!(ta, Ty::Ptr(..)) || matches!(tb, Ty::Ptr(..)) {
            return Err(err(
                "pointer arithmetic other than ptr + int is not supported",
                span,
            ));
        }
        match op {
            BinOp::And | BinOp::Or => {
                let (a, b) = (self.conv(a, &Ty::Bool), self.conv(b, &Ty::Bool));
                let k = if op == BinOp::And { Bin::And } else { Bin::Or };
                Ok(self.def(Ty::Bool, Op::Bin(k, a, b)))
            }
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                let t = if ta == Ty::Bool && tb == Ty::Bool && matches!(op, BinOp::Eq | BinOp::Ne) {
                    Ty::Bool
                } else {
                    self.common(&ta, &tb)
                };
                let (a, b) = (self.conv(a, &t), self.conv(b, &t));
                let c = match op {
                    BinOp::Eq => Cmp::Eq,
                    BinOp::Ne => Cmp::Ne,
                    BinOp::Lt => Cmp::Lt,
                    BinOp::Le => Cmp::Le,
                    BinOp::Gt => Cmp::Gt,
                    _ => Cmp::Ge,
                };
                Ok(self.def(Ty::Bool, Op::Cmp(c, a, b)))
            }
            BinOp::Shl | BinOp::Shr => {
                // C: the result has the (promoted) left operand's type.
                let t = if ta == Ty::U32 { Ty::U32 } else { Ty::I32 };
                if !ta.is_int() && ta != Ty::Bool || !tb.is_int() && tb != Ty::Bool {
                    return Err(err("shift of a non-integer", span));
                }
                let (a, b) = (self.conv(a, &t), self.conv(b, &Ty::U32));
                let k = if op == BinOp::Shl { Bin::Shl } else { Bin::Shr };
                Ok(self.def(t, Op::Bin(k, a, b)))
            }
            _ => {
                let t = self.common(&ta, &tb);
                let k = match op {
                    BinOp::Add => Bin::Add,
                    BinOp::Sub => Bin::Sub,
                    BinOp::Mul => Bin::Mul,
                    BinOp::Div => Bin::Div,
                    BinOp::Rem => Bin::Rem,
                    BinOp::BitAnd => Bin::And,
                    BinOp::BitOr => Bin::Or,
                    _ => Bin::Xor,
                };
                if t == Ty::F32 && matches!(k, Bin::Rem | Bin::And | Bin::Or | Bin::Xor) {
                    return Err(err("bitwise or `%` operator on a float", span));
                }
                let (a, b) = (self.conv(a, &t), self.conv(b, &t));
                Ok(self.def(t, Op::Bin(k, a, b)))
            }
        }
    }

    fn rvalue(&mut self, e: &Expr) -> R<Val> {
        match &e.kind {
            ExprKind::Int(v, suffix) => {
                let unsigned = suffix.contains('u') || *v > i32::MAX as u64;
                if *v > u32::MAX as u64 {
                    return Err(err("64-bit integers are not supported yet", e.span));
                }
                Ok(self.konst(if unsigned { Ty::U32 } else { Ty::I32 }, *v as u32))
            }
            ExprKind::Float(f) => Ok(self.konst(Ty::F32, (*f as f32).to_bits())),
            ExprKind::Bool(b) => Ok(self.konst(Ty::Bool, *b as u32)),
            ExprKind::Ident(n) => match self.lookup(n) {
                Some(Binding::Value(v)) => Ok(v),
                Some(Binding::Var(var)) => {
                    let t = self.f.vars[var.0 as usize].1.clone();
                    Ok(self.def(t, Op::ReadVar(var)))
                }
                None => Err(err(format!("unknown name `{n}`"), e.span)),
            },
            ExprKind::Unary(op, a) => match op {
                UnOp::Plus => self.rvalue(a),
                UnOp::Neg => {
                    let v = self.rvalue(a)?;
                    let t = match self.ty(v) {
                        Ty::F32 => Ty::F32,
                        Ty::U32 => Ty::U32,
                        _ => Ty::I32,
                    };
                    let v = self.conv(v, &t);
                    Ok(self.def(t, Op::Un(Un::Neg, v)))
                }
                UnOp::Not => {
                    let v = self.rvalue(a)?;
                    let v = self.conv(v, &Ty::Bool);
                    Ok(self.def(Ty::Bool, Op::Un(Un::Not, v)))
                }
                UnOp::BitNot => {
                    let v = self.rvalue(a)?;
                    let t = if self.ty(v) == Ty::U32 {
                        Ty::U32
                    } else {
                        Ty::I32
                    };
                    if !self.ty(v).is_int() {
                        return Err(err("`~` on a non-integer", e.span));
                    }
                    let v = self.conv(v, &t);
                    Ok(self.def(t, Op::Un(Un::Not, v)))
                }
                UnOp::Deref => {
                    let p = self.address(e)?;
                    self.load(p)
                }
                UnOp::AddrOf => Err(err("`&` is only supported as an atomic's argument", e.span)),
            },
            ExprKind::Binary(op, a, b) => {
                let (a, b) = (self.rvalue(a)?, self.rvalue(b)?);
                self.binary(*op, a, b, e.span)
            }
            ExprKind::Ternary(c, a, b) => {
                let c = self.rvalue(c)?;
                let c = self.conv(c, &Ty::Bool);
                let (a, b) = (self.rvalue(a)?, self.rvalue(b)?);
                let t = self.common(&self.ty(a), &self.ty(b));
                let (a, b) = (self.conv(a, &t), self.conv(b, &t));
                Ok(self.def(t, Op::Select(c, a, b)))
            }
            ExprKind::Index(..) => {
                let p = self.address(e)?;
                self.load(p)
            }
            ExprKind::Cast(t, a) => {
                let to = type_of(t).ok_or_else(|| {
                    err(format!("cast to `{}` not supported yet", t.base), e.span)
                })?;
                let v = self.rvalue(a)?;
                match (self.ty(v), &to) {
                    (Ty::Ptr(s, _), Ty::Ptr(_, elem)) => {
                        Ok(self.def(Ty::Ptr(s, elem.clone()), Op::Conv(v)))
                    }
                    (Ty::Ptr(..), _) | (_, Ty::Ptr(..)) => Err(err(
                        "casts between pointers and integers are not supported",
                        e.span,
                    )),
                    _ if to == Ty::U8 => {
                        let u = self.conv(v, &Ty::U32);
                        let m = self.konst(Ty::U32, 0xFF);
                        Ok(self.def(Ty::U32, Op::Bin(Bin::And, u, m)))
                    }
                    _ => Ok(self.conv(v, &to)),
                }
            }
            ExprKind::Call(name, args) => self.call(name, args, e.span),
            ExprKind::Field(base, f) => {
                if let ExprKind::Call(name, args) = &base.kind {
                    let b = match name.as_str() {
                        "thread_id" => Some(Builtin::ThreadId),
                        "block_id" => Some(Builtin::BlockId),
                        "block_dim" => Some(Builtin::BlockDim),
                        "grid_dim" => Some(Builtin::GridDim),
                        _ => None,
                    };
                    if let (Some(b), true) = (b, args.is_empty()) {
                        let axis = match f.as_str() {
                            "x" => 0,
                            "y" => 1,
                            "z" => 2,
                            _ => return Err(err(format!("`{name}()` has no field `{f}`"), e.span)),
                        };
                        return Ok(self.def(Ty::U32, Op::Builtin(b, axis)));
                    }
                }
                Err(err("field access is not supported by the IR yet", e.span))
            }
            ExprKind::Arrow(..) => Err(err("`->` is not supported by the IR yet", e.span)),
            ExprKind::PreIncDec(inc, a) | ExprKind::PostIncDec(inc, a) => {
                let old = self.rvalue(a)?;
                let t = self.ty(old);
                let one = self.one(&t);
                let new = self.def(t, Op::Bin(if *inc { Bin::Add } else { Bin::Sub }, old, one));
                self.store_to(a, new)?;
                Ok(if matches!(e.kind, ExprKind::PreIncDec(..)) {
                    new
                } else {
                    old
                })
            }
        }
    }

    fn load(&mut self, p: Val) -> R<Val> {
        let elem = self.ty(p).pointee().unwrap().clone();
        let t = if elem == Ty::U8 { Ty::U32 } else { elem };
        Ok(self.def(t, Op::Load(p)))
    }

    fn call(&mut self, name: &str, args: &[Expr], span: Span) -> R<Val> {
        let mut vals = Vec::new();
        for a in args {
            vals.push(self.rvalue(a)?);
        }
        let arity = |n: usize| {
            if vals.len() == n {
                Ok(())
            } else {
                Err(err(format!("`{name}` takes {n} argument(s)"), span))
            }
        };
        let conv_to = |cx: &mut Self, t: Ty| -> R<Val> {
            arity(1)?;
            Ok(cx.conv(vals[0], &t))
        };
        match name {
            "as_f32" => conv_to(self, Ty::F32),
            "as_i32" => conv_to(self, Ty::I32),
            "as_u32" => conv_to(self, Ty::U32),
            "as_u8" => {
                arity(1)?;
                let u = self.conv(vals[0], &Ty::U32);
                let m = self.konst(Ty::U32, 0xFF);
                Ok(self.def(Ty::U32, Op::Bin(Bin::And, u, m)))
            }
            "fminf" | "fmaxf" | "min" | "max" => {
                arity(2)?;
                let t = if name.starts_with('f') {
                    Ty::F32
                } else {
                    self.common(&self.ty(vals[0]), &self.ty(vals[1]))
                };
                let (a, b) = (self.conv(vals[0], &t), self.conv(vals[1], &t));
                let k = if name.ends_with("minf") || name == "min" {
                    Bin::Min
                } else {
                    Bin::Max
                };
                Ok(self.def(t, Op::Bin(k, a, b)))
            }
            "fabsf" | "floorf" | "ceilf" | "truncf" | "sqrtf" | "rsqrtf" | "sinf" | "cosf" => {
                arity(1)?;
                let a = self.conv(vals[0], &Ty::F32);
                let m = match name {
                    "fabsf" => Math::Abs,
                    "floorf" => Math::Floor,
                    "ceilf" => Math::Ceil,
                    "truncf" => Math::Trunc,
                    "sqrtf" => Math::Sqrt,
                    "rsqrtf" => Math::Rsqrt,
                    "sinf" => Math::Sin,
                    _ => Math::Cos,
                };
                Ok(self.def(Ty::F32, Op::Math(m, a)))
            }
            _ => Err(err(
                format!("call to `{name}` is not supported by the IR yet"),
                span,
            )),
        }
    }
}

// ---------------------------------------------------------------- printing

impl fmt::Display for Func {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "kernel {}(", self.name)?;
        for (i, p) in self.params.iter().enumerate() {
            write!(
                f,
                "{}{}: {} @{}",
                if i > 0 { ", " } else { "" },
                p.name,
                p.ty,
                p.offset
            )?;
        }
        writeln!(f, ") {{")?;
        self.print(f, &self.body, 1)?;
        writeln!(f, "}}")
    }
}

impl Func {
    fn print(&self, f: &mut fmt::Formatter<'_>, nodes: &[Node], depth: usize) -> fmt::Result {
        let ind = "  ".repeat(depth);
        for n in nodes {
            match n {
                Node::Def(v, op) => writeln!(f, "{ind}%{}: {} = {op:?}", v.0, self.ty(*v))?,
                Node::Store { ptr, val } => writeln!(f, "{ind}store %{} <- %{}", ptr.0, val.0)?,
                Node::WriteVar(var, v) => {
                    writeln!(f, "{ind}{} = %{}", self.vars[var.0 as usize].0, v.0)?
                }
                Node::If { cond, then, els } => {
                    writeln!(f, "{ind}if %{} {{", cond.0)?;
                    self.print(f, then, depth + 1)?;
                    if !els.is_empty() {
                        writeln!(f, "{ind}}} else {{")?;
                        self.print(f, els, depth + 1)?;
                    }
                    writeln!(f, "{ind}}}")?;
                }
                Node::Loop { body, latch } => {
                    writeln!(f, "{ind}loop {{")?;
                    self.print(f, body, depth + 1)?;
                    writeln!(f, "{ind}}} latch {{")?;
                    self.print(f, latch, depth + 1)?;
                    writeln!(f, "{ind}}}")?;
                }
                other => writeln!(f, "{ind}{other:?}")?,
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient_lowers() {
        let src = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/gradient.neo"
        ))
        .unwrap();
        let prog = crate::parse(&src).unwrap();
        let f = lower_kernel(&src, &prog.kernels[0]).unwrap();
        let text = f.to_string();
        assert!(
            text.contains("pixels: global u8* @0, width: u32 @8, height: u32 @12"),
            "{text}"
        );
        assert!(text.contains("Return"));
        assert_eq!(f.params_bytes, 16);
    }

    #[test]
    fn c_conversions() {
        let src = "kernel fn k(global f32* o, u32 n) { let a: f32 = as_f32(n) / 2; let b: i32 = -3; o[0u] = a + b; }";
        let prog = crate::parse(src).unwrap();
        let f = lower_kernel(src, &prog.kernels[0]).unwrap();
        let text = f.to_string();
        // `/ 2` converts the i32 literal to f32; `a + b` converts b.
        assert!(text.matches("Conv").count() >= 3, "{text}");
    }
}
