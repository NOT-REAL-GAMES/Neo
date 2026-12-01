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

use crate::body::{
    BinOp, Expr, ExprKind, Stmt, StmtKind, StructField, TypeExpr, UnOp, parse_body_with_structs,
};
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
    /// `unsigned long long`: conversions, bitwise ops, shifts, loads, stores and atomics.
    U64,
    Ptr(Space, Box<Ty>),
    /// Only as a pointee: a struct from the kernel or the prelude, by index in `Func::structs`.
    Struct(u32),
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
            Ty::Ptr(..) | Ty::U64 => 8,
            Ty::Struct(_) => 0,
        }
    }
    pub fn is_int(&self) -> bool {
        matches!(self, Ty::I32 | Ty::U32 | Ty::U8 | Ty::U64)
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
            Ty::U64 => write!(f, "u64"),
            Ty::Ptr(Space::Global, t) => write!(f, "global {t}*"),
            Ty::Ptr(Space::Shared, t) => write!(f, "shared {t}*"),
            Ty::Struct(i) => write!(f, "struct#{i}"),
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

/// Read-modify-write on memory; the result is the old value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Atomic {
    Add,
    Sub,
    /// Signed or unsigned by the element type.
    Min,
    Max,
    And,
    Or,
    Xor,
    Exch,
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
    /// The address of a `shared` array: byte offset in the workgroup's LDS.
    Shared(u32),
    Atomic(Atomic, Val, Val),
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
    /// Bytes of workgroup-shared memory the `shared` arrays use.
    pub shared_bytes: u32,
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
    let prelude = Prelude::load()?;
    let stmts = parse_body_with_structs(&kernel.body, base, &prelude.struct_names())?;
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
            shared_bytes: 0,
            vals: vec![],
            vars: vec![],
            body: vec![],
        },
        scopes: vec![HashMap::new()],
        out: vec![vec![]],
        structs: vec![],
        struct_ids: HashMap::new(),
        helpers: HashMap::new(),
        inline_depth: 0,
        consts: HashMap::new(),
    };
    for (name, fields) in &prelude.structs {
        cx.register_struct(name, fields, kernel.span)?;
    }
    cx.helpers = prelude.helpers;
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

fn scalar_named(base: &str) -> Option<Ty> {
    Some(match base {
        "bool" => Ty::Bool,
        "i32" | "int" | "signed int" => Ty::I32,
        "u32" | "uint" | "unsigned int" | "u8x4_unorm" => Ty::U32,
        "u8" | "unsigned char" => Ty::U8,
        "u64" | "unsigned long long" | "unsigned long long int" => Ty::U64,
        "f32" | "float" => Ty::F32,
        _ => return None,
    })
}

/// `float3`, `vec3f`, `uint4`, ... as (component type, length).
fn vector_named(base: &str) -> Option<(Ty, u8)> {
    let (elem, n) = match base {
        "vec2f" | "float2" => (Ty::F32, 2),
        "vec3f" | "float3" => (Ty::F32, 3),
        "vec4f" | "float4" => (Ty::F32, 4),
        "uint2" => (Ty::U32, 2),
        "uint3" => (Ty::U32, 3),
        "uint4" => (Ty::U32, 4),
        "int2" => (Ty::I32, 2),
        "int3" => (Ty::I32, 3),
        "int4" => (Ty::I32, 4),
        _ => return None,
    };
    Some((elem, n))
}

fn component(name: &str) -> Option<usize> {
    match name {
        "x" | "r" => Some(0),
        "y" | "g" => Some(1),
        "z" | "b" => Some(2),
        "w" | "a" => Some(3),
        _ => None,
    }
}

/// A front-end value type: the IR's scalars, plus vectors and structs, which lowering splits
/// into scalars (vectors) or only reaches through pointers (structs).
#[derive(Debug, Clone, PartialEq)]
enum CTy {
    S(Ty),
    V(Ty, u8),
    St(u32),
}

#[derive(Debug, Clone)]
struct StructDef {
    name: String,
    fields: Vec<(String, CTy, u32)>,
    size: u32,
    align: u32,
}

/// An lowered expression: one scalar, or a vector's components.
enum RV {
    S(Val),
    V(Vec<Val>),
}

#[derive(Clone)]
enum Binding {
    Value(Val),
    Var(Var),
    /// A vector variable, one IR variable per component.
    Vector(Vec<Var>),
    /// A per-thread array, one IR variable per element; a non-constant index reads through a
    /// chain of selects and writes every element conditionally (so no scratch memory).
    Array(Vec<Var>),
}

/// A prelude helper, inlined at each call.
#[derive(Clone)]
struct Helper {
    params: Vec<(String, TypeExpr)>,
    ret: Option<TypeExpr>,
    body: Vec<Stmt>,
}

/// The helpers in prelude.neo: struct declarations and `fn` items.
struct Prelude {
    structs: Vec<(String, Vec<StructField>)>,
    helpers: HashMap<String, Helper>,
}

const PRELUDE: &str = include_str!("prelude.neo");

impl Prelude {
    fn struct_names(&self) -> Vec<String> {
        self.structs.iter().map(|(n, _)| n.clone()).collect()
    }

    fn load() -> Result<Prelude, ParseError> {
        let src = PRELUDE;
        let bad = |what: &str, at: usize| err(format!("prelude: {what}"), Span { start: at, end: at });
        let mut p = Prelude {
            structs: vec![],
            helpers: HashMap::new(),
        };
        let mut i = 0;
        loop {
            // Skip blanks and line comments.
            loop {
                let rest = &src[i..];
                let t = rest.trim_start();
                i += rest.len() - t.len();
                if t.starts_with("//") {
                    i += t.find('\n').unwrap_or(t.len());
                } else {
                    break;
                }
            }
            if i >= src.len() {
                break;
            }
            let rest = &src[i..];
            if rest.starts_with("struct") {
                let end = rest.find("};").ok_or_else(|| bad("unclosed struct", i))? + 2;
                for st in parse_body_with_structs(&rest[..end], 0, &[])? {
                    if let StmtKind::Struct { name, fields } = st.kind {
                        p.structs.push((name, fields));
                    }
                }
                i += end;
            } else if let Some(h) = rest.strip_prefix("fn ") {
                let open = h.find('{').ok_or_else(|| bad("fn without a body", i))?;
                let mut depth = 0;
                let mut close = None;
                for (k, c) in h[open..].char_indices() {
                    match c {
                        '{' => depth += 1,
                        '}' => {
                            depth -= 1;
                            if depth == 0 {
                                close = Some(open + k);
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                let close = close.ok_or_else(|| bad("unclosed fn body", i))?;
                let head = &h[..open];
                let lp = head.find('(').ok_or_else(|| bad("fn without parameters", i))?;
                let rp = head.rfind(')').ok_or_else(|| bad("fn without `)`", i))?;
                let name = head[..lp].trim().to_string();
                let mut params = Vec::new();
                for part in head[lp + 1..rp].split(',').filter(|s| !s.trim().is_empty()) {
                    let (n, t) = part.split_once(':').ok_or_else(|| bad("parameter without a type", i))?;
                    params.push((n.trim().to_string(), helper_type(t)));
                }
                let ret = match head[rp + 1..].trim().strip_prefix("->") {
                    Some(t) if t.trim() != "void" => Some(helper_type(t)),
                    _ => None,
                };
                let body = parse_body_with_structs(&h[open + 1..close], 0, &p.struct_names())?;
                p.helpers.insert(name, Helper { params, ret, body });
                i += 3 + close + 1;
            } else {
                return Err(bad("expected `struct` or `fn`", i));
            }
        }
        Ok(p)
    }
}

/// `global u8*`, `vec3f`, `u32` in a helper signature.
fn helper_type(t: &str) -> TypeExpr {
    let mut t = t.trim();
    for q in ["global ", "shared ", "const "] {
        t = t.strip_prefix(q).unwrap_or(t).trim();
    }
    let depth = t.chars().rev().take_while(|c| *c == '*' || c.is_whitespace()).filter(|c| *c == '*').count();
    TypeExpr {
        base: t.trim_end_matches(['*', ' ']).to_string(),
        pointer_depth: depth,
    }
}

struct Cx {
    f: Func,
    scopes: Vec<HashMap<String, Binding>>,
    out: Vec<Vec<Node>>,
    structs: Vec<StructDef>,
    struct_ids: HashMap<String, u32>,
    helpers: HashMap<String, Helper>,
    inline_depth: u32,
    consts: HashMap<Val, u32>,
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
        self.scopes.iter().rev().find_map(|s| s.get(name).cloned())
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
        let v = self.def(ty, Op::Const(bits));
        self.consts.insert(v, bits);
        v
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
        } else if *a == Ty::U64 || *b == Ty::U64 {
            Ty::U64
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

    // ------------------------------------------------------------ types

    fn ctype(&self, t: &TypeExpr) -> Option<CTy> {
        if t.pointer_depth > 0 {
            return self.ptr_type(t).map(CTy::S);
        }
        if let Some(s) = scalar_named(&t.base) {
            return Some(CTy::S(s));
        }
        if let Some((e, n)) = vector_named(&t.base) {
            return Some(CTy::V(e, n));
        }
        self.struct_ids.get(&t.base).map(|id| CTy::St(*id))
    }

    /// A scalar or pointer type (what casts and pointer `let`s name).
    fn ptr_type(&self, t: &TypeExpr) -> Option<Ty> {
        let mut ty = if let Some(s) = scalar_named(&t.base) {
            s
        } else if t.pointer_depth > 0 {
            Ty::Struct(*self.struct_ids.get(&t.base)?)
        } else {
            return None;
        };
        for _ in 0..t.pointer_depth {
            ty = Ty::Ptr(Space::Global, Box::new(ty));
        }
        Some(ty)
    }

    fn layout(&self, t: &CTy) -> (u32, u32) {
        match t {
            CTy::S(s) => (s.size(), s.size()),
            CTy::V(_, 2) => (8, 8),
            CTy::V(_, 3) => (12, 4),
            CTy::V(..) => (16, 16),
            CTy::St(id) => {
                let s = &self.structs[*id as usize];
                (s.size, s.align)
            }
        }
    }

    fn size_of(&self, t: &Ty) -> u32 {
        match t {
            Ty::Struct(id) => self.structs[*id as usize].size,
            t => t.size(),
        }
    }

    fn register_struct(&mut self, name: &str, fields: &[StructField], span: Span) -> R<()> {
        let mut out = Vec::new();
        let (mut off, mut align) = (0u32, 1u32);
        for fd in fields {
            let t = self.ctype(&fd.ty).ok_or_else(|| {
                err(format!("struct `{name}`: field type `{}` not supported", fd.ty.base), span)
            })?;
            let (sz, al) = self.layout(&t);
            off = off.next_multiple_of(al);
            out.push((fd.name.clone(), t, off));
            off += sz;
            align = align.max(al);
        }
        let id = self.structs.len() as u32;
        self.structs.push(StructDef {
            name: name.to_string(),
            fields: out,
            size: off.next_multiple_of(align),
            align,
        });
        self.struct_ids.insert(name.to_string(), id);
        Ok(())
    }

    fn field(&self, id: u32, f: &str, span: Span) -> R<(CTy, u32)> {
        let s = &self.structs[id as usize];
        s.fields
            .iter()
            .find(|(n, ..)| n == f)
            .map(|(_, t, o)| (t.clone(), *o))
            .ok_or_else(|| err(format!("struct `{}` has no field `{f}`", s.name), span))
    }

    // ------------------------------------------------------------ statements

    fn new_var(&mut self, name: String, t: Ty) -> Var {
        let var = Var(self.f.vars.len() as u32);
        self.f.vars.push((name, t));
        var
    }

    fn bind(&mut self, name: &str, b: Binding) {
        self.scopes.last_mut().unwrap().insert(name.to_string(), b);
    }

    /// Declares `name: t`, initialised from `init` (zero when None).
    fn declare(&mut self, name: &str, t: &CTy, init: Option<RV>, span: Span) -> R<()> {
        match t {
            CTy::S(pt @ Ty::Ptr(..)) => {
                let Some(RV::S(v)) = init else {
                    return Err(err(format!("pointer `{name}` needs a pointer initial value"), span));
                };
                let v = self.assign_conv(v, pt, span)?;
                let v = if self.ty(v) != *pt {
                    self.def(pt.clone(), Op::Conv(v))
                } else {
                    v
                };
                self.bind(name, Binding::Value(v));
            }
            CTy::S(t) => {
                let var = self.new_var(name.to_string(), t.clone());
                let v = match init {
                    Some(RV::S(v)) => self.assign_conv(v, t, span)?,
                    Some(RV::V(_)) => return Err(err(format!("`{name}`: vector assigned to a scalar"), span)),
                    None => self.zero(t),
                };
                self.emit(Node::WriteVar(var, v));
                self.bind(name, Binding::Var(var));
            }
            CTy::V(e, n) => {
                let comps = match init {
                    Some(RV::V(c)) if c.len() == *n as usize => Some(c),
                    Some(_) => {
                        return Err(err(format!("`{name}` needs a {n}-component vector"), span));
                    }
                    None => None,
                };
                let mut vars = Vec::new();
                for i in 0..*n as usize {
                    let var = self.new_var(format!("{name}.{}", ["x", "y", "z", "w"][i]), e.clone());
                    let v = match &comps {
                        Some(c) => self.conv(c[i], e),
                        None => self.zero(e),
                    };
                    self.emit(Node::WriteVar(var, v));
                    vars.push(var);
                }
                self.bind(name, Binding::Vector(vars));
            }
            CTy::St(_) => {
                return Err(err("struct variables are not supported yet; use a struct pointer", span));
            }
        }
        Ok(())
    }

    fn stmt(&mut self, s: &Stmt) -> R<()> {
        match &s.kind {
            StmtKind::Let { name, ty, init } => {
                let t = self
                    .ctype(ty)
                    .ok_or_else(|| err(format!("type `{}` not supported yet", ty.base), s.span))?;
                let init = match init {
                    Some(e) => Some(self.rv(e)?),
                    None => None,
                };
                self.declare(name, &t, init, s.span)?;
            }
            StmtKind::Assign { lhs, op, rhs } => {
                let r = self.rv(rhs)?;
                let value = match op {
                    None => r,
                    Some(op) => {
                        let cur = self.rv(lhs)?;
                        self.binary_rv(*op, cur, r, s.span)?
                    }
                };
                self.assign(lhs, value)?;
            }
            StmtKind::Expr(e) => match &e.kind {
                ExprKind::Call(name, args) if name == "block_barrier" && args.is_empty() => {
                    self.emit(Node::Barrier)
                }
                _ => {
                    self.rv(e)?;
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
            StmtKind::Return(None) if self.inline_depth == 0 => self.emit(Node::Return),
            StmtKind::Return(_) if self.inline_depth > 0 => {
                return Err(err("a helper's only `return` must be its last statement", s.span));
            }
            StmtKind::Return(_) => return Err(err("kernels cannot return a value", s.span)),
            StmtKind::Block(b) => {
                let nodes = self.region(|cx| cx.stmts(b))?;
                self.out.last_mut().unwrap().extend(nodes);
            }
            StmtKind::Shared { name, ty, len } => {
                let elem = match self.ctype(ty) {
                    Some(CTy::S(t)) if !matches!(t, Ty::Ptr(..) | Ty::Bool) => t,
                    _ => return Err(err(format!("shared arrays of `{}` are not supported yet", ty.base), s.span)),
                };
                let off = self.f.shared_bytes.next_multiple_of(elem.size().max(4));
                self.f.shared_bytes = off + elem.size() * len;
                let p = self.def(Ty::Ptr(Space::Shared, Box::new(elem)), Op::Shared(off));
                self.bind(name, Binding::Value(p));
            }
            StmtKind::LocalArray { name, ty, len } => {
                let elem = match self.ctype(ty) {
                    Some(CTy::S(t)) if !matches!(t, Ty::Ptr(..)) => t,
                    _ => return Err(err(format!("local arrays of `{}` are not supported yet", ty.base), s.span)),
                };
                let elem = if elem == Ty::U8 { Ty::U32 } else { elem };
                if *len > 64 {
                    return Err(err("local arrays longer than 64 are not supported yet", s.span));
                }
                let mut vars = Vec::new();
                for i in 0..*len {
                    let var = self.new_var(format!("{name}[{i}]"), elem.clone());
                    let z = self.zero(&elem);
                    self.emit(Node::WriteVar(var, z));
                    vars.push(var);
                }
                self.bind(name, Binding::Array(vars));
            }
            StmtKind::Struct { name, fields } => self.register_struct(name, fields, s.span)?,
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

    fn assign(&mut self, lhs: &Expr, value: RV) -> R<()> {
        let comps = match value {
            RV::S(v) => return self.store_to(lhs, v),
            RV::V(c) => c,
        };
        if let ExprKind::Ident(n) = &lhs.kind {
            if let Some(Binding::Vector(vars)) = self.lookup(n) {
                if vars.len() != comps.len() {
                    return Err(err("vector length mismatch", lhs.span));
                }
                for (var, c) in vars.iter().zip(comps) {
                    let t = self.f.vars[var.0 as usize].1.clone();
                    let c = self.conv(c, &t);
                    self.emit(Node::WriteVar(*var, c));
                }
                return Ok(());
            }
        }
        match self.place(lhs)? {
            Some((p, CTy::V(e, n))) if n as usize == comps.len() => {
                for (i, c) in comps.into_iter().enumerate() {
                    let q = self.ptr_at(p, 4 * i as u32, &CTy::S(e.clone()));
                    let c = self.conv(c, &e);
                    self.emit(Node::Store { ptr: q, val: c });
                }
                Ok(())
            }
            _ => Err(err("a vector is assigned to something that is not a vector", lhs.span)),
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
                    format!("`{n}` is a parameter or pointer and cannot be assigned"),
                    lhs.span,
                )),
                Some(Binding::Vector(_)) => {
                    Err(err(format!("`{n}` is a vector; assign a vector"), lhs.span))
                }
                Some(Binding::Array(_)) => Err(err(format!("`{n}` is an array"), lhs.span)),
                None => Err(err(format!("unknown name `{n}`"), lhs.span)),
            },
            ExprKind::Index(a, i) if self.array(a).is_some() => {
                let vars = self.array(a).unwrap();
                let i = self.rvalue(i)?;
                let i = self.conv(i, &Ty::U32);
                let t = self.f.vars[vars[0].0 as usize].1.clone();
                let v = self.assign_conv(value, &t, lhs.span)?;
                if let Some(k) = self.consts.get(&i).copied() {
                    let var = *vars.get(k as usize).ok_or_else(|| err("array index out of range", lhs.span))?;
                    self.emit(Node::WriteVar(var, v));
                } else {
                    for (k, var) in vars.iter().enumerate() {
                        let kk = self.konst(Ty::U32, k as u32);
                        let hit = self.def(Ty::Bool, Op::Cmp(Cmp::Eq, i, kk));
                        let cur = self.def(t.clone(), Op::ReadVar(*var));
                        let nv = self.def(t.clone(), Op::Select(hit, v, cur));
                        self.emit(Node::WriteVar(*var, nv));
                    }
                }
                Ok(())
            }
            ExprKind::Field(b, f) if matches!(&b.kind, ExprKind::Ident(n) if matches!(self.lookup(n), Some(Binding::Vector(_)))) =>
            {
                let ExprKind::Ident(n) = &b.kind else { unreachable!() };
                let Some(Binding::Vector(vars)) = self.lookup(n) else { unreachable!() };
                let i = component(f)
                    .filter(|i| *i < vars.len())
                    .ok_or_else(|| err(format!("`{n}` has no component `{f}`"), lhs.span))?;
                let t = self.f.vars[vars[i].0 as usize].1.clone();
                let v = self.assign_conv(value, &t, lhs.span)?;
                self.emit(Node::WriteVar(vars[i], v));
                Ok(())
            }
            ExprKind::Index(..) | ExprKind::Unary(UnOp::Deref, _) | ExprKind::Field(..) | ExprKind::Arrow(..) => {
                let (ptr, t) = self
                    .place(lhs)?
                    .ok_or_else(|| err("not an assignable expression", lhs.span))?;
                let CTy::S(elem) = t else {
                    return Err(err("a scalar is assigned to a vector or struct", lhs.span));
                };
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
                let size = self.size_of(&elem);
                let off = if size == 1 {
                    i
                } else {
                    let sz = self.konst(Ty::U32, size);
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

    /// `p + off` bytes, typed as a pointer to `t`'s scalar (or struct).
    fn ptr_at(&mut self, p: Val, off: u32, t: &CTy) -> Val {
        let Ty::Ptr(space, _) = self.ty(p) else { unreachable!() };
        let elem = match t {
            CTy::S(s) | CTy::V(s, _) => s.clone(),
            CTy::St(id) => Ty::Struct(*id),
        };
        let o = self.konst(Ty::U32, off);
        self.def(Ty::Ptr(space, Box::new(elem)), Op::PtrAdd(p, o))
    }

    /// The memory an lvalue names, for `p[i]`, `*p`, `p->f` and `.f` on those. None when `e`
    /// is not in memory (a variable or a temporary); `e` is then not evaluated.
    fn place(&mut self, e: &Expr) -> R<Option<(Val, CTy)>> {
        match &e.kind {
            ExprKind::Arrow(p, f) => {
                let pv = self.rvalue(p)?;
                let id = match self.ty(pv) {
                    Ty::Ptr(_, inner) => match *inner {
                        Ty::Struct(id) => id,
                        _ => return Err(err("`->` on a pointer to a non-struct", e.span)),
                    },
                    _ => return Err(err("`->` on a non-pointer", e.span)),
                };
                let (t, off) = self.field(id, f, e.span)?;
                let q = self.ptr_at(pv, off, &t);
                Ok(Some((q, t)))
            }
            ExprKind::Field(b, f) => {
                let Some((bp, bt)) = self.place(b)? else {
                    return Ok(None);
                };
                match bt {
                    CTy::St(id) => {
                        let (t, off) = self.field(id, f, e.span)?;
                        let q = self.ptr_at(bp, off, &t);
                        Ok(Some((q, t)))
                    }
                    CTy::V(el, n) => {
                        let i = component(f)
                            .filter(|i| *i < n as usize)
                            .ok_or_else(|| err(format!("no component `{f}`"), e.span))?;
                        let t = CTy::S(el);
                        let q = self.ptr_at(bp, 4 * i as u32, &t);
                        Ok(Some((q, t)))
                    }
                    CTy::S(_) => Err(err(format!("no field `{f}` on a scalar"), e.span)),
                }
            }
            ExprKind::Index(a, _) if self.array(a).is_some() => Ok(None),
            ExprKind::Index(..) | ExprKind::Unary(UnOp::Deref, _) => {
                let p = self.address(e)?;
                let t = match self.ty(p).pointee().unwrap() {
                    Ty::Struct(id) => CTy::St(*id),
                    t => CTy::S(t.clone()),
                };
                Ok(Some((p, t)))
            }
            _ => Ok(None),
        }
    }

    fn read_place(&mut self, p: Val, t: &CTy, span: Span) -> R<RV> {
        match t {
            CTy::S(_) => Ok(RV::S(self.load(p)?)),
            CTy::V(e, n) => {
                let mut c = Vec::new();
                for i in 0..*n as u32 {
                    let q = self.ptr_at(p, 4 * i, &CTy::S(e.clone()));
                    c.push(self.load(q)?);
                }
                Ok(RV::V(c))
            }
            CTy::St(_) => Err(err("struct values are not supported yet; read a field", span)),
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
            let size = self.size_of(&elem);
            let off = if size == 1 {
                i
            } else {
                let sz = self.konst(Ty::U32, size);
                self.def(Ty::U32, Op::Bin(Bin::Mul, i, sz))
            };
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
                let t = match ta {
                    Ty::U32 | Ty::U64 => ta.clone(),
                    _ => Ty::I32,
                };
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

    /// Binary operator on scalars, or component-wise on vectors (a scalar side is broadcast).
    fn binary_rv(&mut self, op: BinOp, a: RV, b: RV, span: Span) -> R<RV> {
        let (a, b) = match (a, b) {
            (RV::S(a), RV::S(b)) => return Ok(RV::S(self.binary(op, a, b, span)?)),
            (RV::V(a), RV::V(b)) if a.len() == b.len() => (a, b),
            (RV::V(a), RV::S(b)) => {
                let n = a.len();
                (a, vec![b; n])
            }
            (RV::S(a), RV::V(b)) => (vec![a; b.len()], b),
            _ => return Err(err("vector length mismatch", span)),
        };
        if !matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div) {
            return Err(err("only + - * / work on vectors", span));
        }
        let mut c = Vec::new();
        for (x, y) in a.into_iter().zip(b) {
            c.push(self.binary(op, x, y, span)?);
        }
        Ok(RV::V(c))
    }

    fn neg(&mut self, v: Val) -> Val {
        let t = match self.ty(v) {
            Ty::F32 => Ty::F32,
            Ty::U32 => Ty::U32,
            _ => Ty::I32,
        };
        let v = self.conv(v, &t);
        self.def(t, Op::Un(Un::Neg, v))
    }

    fn rvalue(&mut self, e: &Expr) -> R<Val> {
        match self.rv(e)? {
            RV::S(v) => Ok(v),
            RV::V(_) => Err(err("a vector is used where a scalar is expected", e.span)),
        }
    }

    /// Whether evaluating `e` when its value is not needed is harmless: no memory access,
    /// atomic, helper call or increment. `&&`, `||` and `?:` evaluate such operands eagerly
    /// (as selects); anything else runs only when C semantics say it does.
    fn eager_ok(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Int(..) | ExprKind::Float(_) | ExprKind::Bool(_) | ExprKind::Ident(_) => true,
            ExprKind::Unary(UnOp::Deref | UnOp::AddrOf, _) => false,
            ExprKind::Unary(_, a) | ExprKind::Cast(_, a) | ExprKind::Field(a, _) => self.eager_ok(a),
            ExprKind::Binary(_, a, b) => self.eager_ok(a) && self.eager_ok(b),
            ExprKind::Ternary(c, a, b) => self.eager_ok(c) && self.eager_ok(a) && self.eager_ok(b),
            ExprKind::Call(n, args) => {
                !n.starts_with("atomic")
                    && !self.helpers.contains_key(n.as_str())
                    && args.iter().all(|a| self.eager_ok(a))
            }
            ExprKind::Index(..)
            | ExprKind::Arrow(..)
            | ExprKind::PreIncDec(..)
            | ExprKind::PostIncDec(..) => false,
        }
    }

    /// Runs `f` with `nodes` as the current node list (to append to a finished region).
    fn append(&mut self, nodes: &mut Vec<Node>, f: impl FnOnce(&mut Self) -> R<()>) -> R<()> {
        self.out.push(std::mem::take(nodes));
        let r = f(self);
        *nodes = self.out.pop().unwrap();
        r
    }

    /// `a && b` / `a || b` whose right side must not run unless needed.
    fn short_circuit(&mut self, and: bool, a: &Expr, b: &Expr) -> R<RV> {
        let av = self.rvalue(a)?;
        let av = self.conv(av, &Ty::Bool);
        let t = self.new_var(if and { "&&" } else { "||" }.into(), Ty::Bool);
        self.emit(Node::WriteVar(t, av));
        let cond = if and { av } else { self.def(Ty::Bool, Op::Un(Un::Not, av)) };
        let then = self.region(|cx| {
            let bv = cx.rvalue(b)?;
            let bv = cx.conv(bv, &Ty::Bool);
            cx.emit(Node::WriteVar(t, bv));
            Ok(())
        })?;
        self.emit(Node::If { cond, then, els: vec![] });
        Ok(RV::S(self.def(Ty::Bool, Op::ReadVar(t))))
    }

    /// `c ? a : b` that evaluates only the chosen side.
    fn lazy_ternary(&mut self, c: Val, a: &Expr, b: &Expr, span: Span) -> R<RV> {
        let (mut ra, mut rb) = (None, None);
        let mut then = self.region(|cx| {
            ra = Some(cx.rv(a)?);
            Ok(())
        })?;
        let mut els = self.region(|cx| {
            rb = Some(cx.rv(b)?);
            Ok(())
        })?;
        let scalar = matches!(ra, Some(RV::S(_)));
        let (xa, xb) = match (ra.unwrap(), rb.unwrap()) {
            (RV::S(x), RV::S(y)) => (vec![x], vec![y]),
            (RV::V(x), RV::V(y)) if x.len() == y.len() => (x, y),
            _ => return Err(err("`?:` sides must both be scalars or same-length vectors", span)),
        };
        let vars: Vec<Var> = xa
            .iter()
            .zip(&xb)
            .map(|(x, y)| {
                let t = self.common(&self.ty(*x), &self.ty(*y));
                self.new_var("?:".into(), t)
            })
            .collect();
        for (side, vals) in [(&mut then, &xa), (&mut els, &xb)] {
            self.append(side, |cx| {
                for (var, v) in vars.iter().zip(vals) {
                    let t = cx.f.vars[var.0 as usize].1.clone();
                    let v = cx.conv(*v, &t);
                    cx.emit(Node::WriteVar(*var, v));
                }
                Ok(())
            })?;
        }
        self.emit(Node::If { cond: c, then, els });
        let out: Vec<Val> = vars
            .iter()
            .map(|var| {
                let t = self.f.vars[var.0 as usize].1.clone();
                self.def(t, Op::ReadVar(*var))
            })
            .collect();
        Ok(if scalar { RV::S(out[0]) } else { RV::V(out) })
    }

    fn rv(&mut self, e: &Expr) -> R<RV> {
        match &e.kind {
            ExprKind::Binary(op @ (BinOp::And | BinOp::Or), a, b) if !self.eager_ok(b) => {
                self.short_circuit(*op == BinOp::And, a, b)
            }
            ExprKind::Ternary(c, a, b) if !(self.eager_ok(a) && self.eager_ok(b)) => {
                let c = self.rvalue(c)?;
                let c = self.conv(c, &Ty::Bool);
                self.lazy_ternary(c, a, b, e.span)
            }
            ExprKind::Ident(n) => match self.lookup(n) {
                Some(Binding::Value(v)) => Ok(RV::S(v)),
                Some(Binding::Var(var)) => {
                    let t = self.f.vars[var.0 as usize].1.clone();
                    Ok(RV::S(self.def(t, Op::ReadVar(var))))
                }
                Some(Binding::Array(_)) => {
                    Err(err(format!("array `{n}` used as a value; index it"), e.span))
                }
                Some(Binding::Vector(vars)) => {
                    let mut c = Vec::new();
                    for var in vars {
                        let t = self.f.vars[var.0 as usize].1.clone();
                        c.push(self.def(t, Op::ReadVar(var)));
                    }
                    Ok(RV::V(c))
                }
                None => Err(err(format!("unknown name `{n}`"), e.span)),
            },
            ExprKind::Binary(op, a, b) => {
                let (a, b) = (self.rv(a)?, self.rv(b)?);
                self.binary_rv(*op, a, b, e.span)
            }
            ExprKind::Unary(UnOp::Plus, a) => self.rv(a),
            ExprKind::Unary(UnOp::Neg, a) => match self.rv(a)? {
                RV::S(v) => Ok(RV::S(self.neg(v))),
                RV::V(c) => Ok(RV::V(c.into_iter().map(|v| self.neg(v)).collect())),
            },
            ExprKind::Ternary(c, a, b) => {
                let c = self.rvalue(c)?;
                let c = self.conv(c, &Ty::Bool);
                match (self.rv(a)?, self.rv(b)?) {
                    (RV::S(a), RV::S(b)) => {
                        let t = self.common(&self.ty(a), &self.ty(b));
                        let (a, b) = (self.conv(a, &t), self.conv(b, &t));
                        Ok(RV::S(self.def(t, Op::Select(c, a, b))))
                    }
                    (RV::V(a), RV::V(b)) if a.len() == b.len() => {
                        let mut out = Vec::new();
                        for (x, y) in a.into_iter().zip(b) {
                            let t = self.common(&self.ty(x), &self.ty(y));
                            let (x, y) = (self.conv(x, &t), self.conv(y, &t));
                            out.push(self.def(t, Op::Select(c, x, y)));
                        }
                        Ok(RV::V(out))
                    }
                    _ => Err(err("`?:` sides must both be scalars or same-length vectors", e.span)),
                }
            }
            ExprKind::Field(..) | ExprKind::Arrow(..) => self.member(e),
            ExprKind::Call(name, args) => self.call(name, args, e.span),
            _ => Ok(RV::S(self.scalar(e)?)),
        }
    }

    fn member(&mut self, e: &Expr) -> R<RV> {
        if let ExprKind::Field(base, f) = &e.kind {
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
                    return Ok(RV::S(self.def(Ty::U32, Op::Builtin(b, axis))));
                }
            }
        }
        if let Some((p, t)) = self.place(e)? {
            return self.read_place(p, &t, e.span);
        }
        let ExprKind::Field(base, f) = &e.kind else {
            unreachable!("`->` always names memory")
        };
        match self.rv(base)? {
            RV::V(c) => {
                let i = component(f)
                    .filter(|i| *i < c.len())
                    .ok_or_else(|| err(format!("no component `{f}`"), e.span))?;
                Ok(RV::S(c[i]))
            }
            RV::S(_) => Err(err(format!("no field `{f}` on a scalar"), e.span)),
        }
    }

    /// Scalar-only expression kinds.
    fn scalar(&mut self, e: &Expr) -> R<Val> {
        match &e.kind {
            ExprKind::Int(v, suffix) => {
                let unsigned = suffix.contains('u') || *v > i32::MAX as u64;
                if *v > u32::MAX as u64 || suffix.to_ascii_lowercase().contains("ll") {
                    // (u64)hi << 32 | (u64)lo: constants stay 32-bit in the IR.
                    let lo = self.konst(Ty::U32, *v as u32);
                    let lo = self.def(Ty::U64, Op::Conv(lo));
                    if *v >> 32 == 0 {
                        return Ok(lo);
                    }
                    let hi = self.konst(Ty::U32, (*v >> 32) as u32);
                    let hi = self.def(Ty::U64, Op::Conv(hi));
                    let k = self.konst(Ty::U32, 32);
                    let hi = self.def(Ty::U64, Op::Bin(Bin::Shl, hi, k));
                    return Ok(self.def(Ty::U64, Op::Bin(Bin::Or, hi, lo)));
                }
                Ok(self.konst(if unsigned { Ty::U32 } else { Ty::I32 }, *v as u32))
            }
            ExprKind::Float(f) => Ok(self.konst(Ty::F32, (*f as f32).to_bits())),
            ExprKind::Bool(b) => Ok(self.konst(Ty::Bool, *b as u32)),
            ExprKind::Unary(op, a) => match op {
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
                UnOp::Plus | UnOp::Neg => unreachable!(),
            },
            ExprKind::Index(a, i) if self.array(a).is_some() => {
                let vars = self.array(a).unwrap();
                let i = self.rvalue(i)?;
                let i = self.conv(i, &Ty::U32);
                let t = self.f.vars[vars[0].0 as usize].1.clone();
                if let Some(k) = self.consts.get(&i).copied() {
                    let var = *vars.get(k as usize).ok_or_else(|| err("array index out of range", e.span))?;
                    return Ok(self.def(t, Op::ReadVar(var)));
                }
                // Out-of-range indices read the last element.
                let mut r = self.def(t.clone(), Op::ReadVar(*vars.last().unwrap()));
                for (k, var) in vars.iter().enumerate().rev().skip(1) {
                    let kk = self.konst(Ty::U32, k as u32);
                    let hit = self.def(Ty::Bool, Op::Cmp(Cmp::Eq, i, kk));
                    let cur = self.def(t.clone(), Op::ReadVar(*var));
                    r = self.def(t.clone(), Op::Select(hit, cur, r));
                }
                Ok(r)
            }
            ExprKind::Index(..) => {
                let p = self.address(e)?;
                if let Some(Ty::Struct(_)) = self.ty(p).pointee() {
                    return Err(err("struct values are not supported yet; read a field", e.span));
                }
                self.load(p)
            }
            ExprKind::Cast(t, a) => {
                let to = self.ptr_type(t).ok_or_else(|| {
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
            _ => unreachable!("handled by rv"),
        }
    }

    /// The element variables when `e` names a local array.
    fn array(&self, e: &Expr) -> Option<Vec<Var>> {
        match &e.kind {
            ExprKind::Ident(n) => match self.lookup(n) {
                Some(Binding::Array(v)) => Some(v),
                _ => None,
            },
            _ => None,
        }
    }

    fn load(&mut self, p: Val) -> R<Val> {
        let elem = self.ty(p).pointee().unwrap().clone();
        let t = if elem == Ty::U8 { Ty::U32 } else { elem };
        Ok(self.def(t, Op::Load(p)))
    }

    /// Inlines prelude helper `h` with argument values `args`.
    fn inline(&mut self, name: &str, args: &[Expr], span: Span) -> R<RV> {
        let h = self.helpers[name].clone();
        if args.len() != h.params.len() {
            return Err(err(format!("`{name}` takes {} argument(s)", h.params.len()), span));
        }
        let mut vals = Vec::new();
        for a in args {
            vals.push(self.rv(a)?);
        }
        if self.inline_depth > 16 {
            return Err(err(format!("`{name}`: helpers nest too deeply"), span));
        }
        // A helper sees only its own parameters, not the caller's names.
        let saved = std::mem::replace(&mut self.scopes, vec![HashMap::new()]);
        self.inline_depth += 1;
        let r = self.inline_body(name, &h, vals, span);
        self.inline_depth -= 1;
        self.scopes = saved;
        r
    }

    fn inline_body(&mut self, name: &str, h: &Helper, vals: Vec<RV>, span: Span) -> R<RV> {
        for ((pname, pty), v) in h.params.iter().zip(vals) {
            let t = self
                .ctype(pty)
                .ok_or_else(|| err(format!("`{name}`: parameter type `{}`", pty.base), span))?;
            self.declare(pname, &t, Some(v), span)?;
        }
        let (last, rest) = match h.body.split_last() {
            Some((l, r)) if matches!(l.kind, StmtKind::Return(_)) => (Some(l), r),
            _ => (None, &h.body[..]),
        };
        self.stmts(rest)?;
        let ret = match (last.map(|l| &l.kind), &h.ret) {
            (Some(StmtKind::Return(Some(e))), Some(rt)) => {
                let v = self.rv(e)?;
                let t = self
                    .ctype(rt)
                    .ok_or_else(|| err(format!("`{name}`: return type `{}`", rt.base), span))?;
                match (v, &t) {
                    (RV::S(v), CTy::S(t)) => RV::S(self.assign_conv(v, t, span)?),
                    (RV::V(c), CTy::V(el, n)) if c.len() == *n as usize => {
                        RV::V(c.into_iter().map(|x| self.conv(x, el)).collect())
                    }
                    _ => return Err(err(format!("`{name}` returns the wrong kind of value"), span)),
                }
            }
            (None | Some(StmtKind::Return(None)), None) => RV::S(self.konst(Ty::U32, 0)),
            _ => return Err(err(format!("`{name}`: return value does not match its signature"), span)),
        };
        Ok(ret)
    }

    fn call(&mut self, name: &str, args: &[Expr], span: Span) -> R<RV> {
        if self.helpers.contains_key(name) {
            return self.inline(name, args, span);
        }
        let atomic = match name {
            "atomicAdd" => Some(Atomic::Add),
            "atomicSub" => Some(Atomic::Sub),
            "atomicMin" => Some(Atomic::Min),
            "atomicMax" => Some(Atomic::Max),
            "atomicAnd" => Some(Atomic::And),
            "atomicOr" => Some(Atomic::Or),
            "atomicXor" => Some(Atomic::Xor),
            "atomicExch" => Some(Atomic::Exch),
            _ => None,
        };
        if let Some(k) = atomic {
            let [target, value] = args else {
                return Err(err(format!("`{name}` takes 2 arguments"), span));
            };
            let ExprKind::Unary(UnOp::AddrOf, lv) = &target.kind else {
                return Err(err(format!("`{name}`'s first argument must be `&lvalue`"), span));
            };
            let (p, t) = self
                .place(lv)?
                .ok_or_else(|| err(format!("`{name}` needs memory, not a variable"), span))?;
            let t = match t {
                CTy::S(t @ (Ty::I32 | Ty::U32)) => t,
                CTy::S(Ty::U64) if !matches!(k, Atomic::Sub) => Ty::U64,
                _ => return Err(err(format!("`{name}` on this type is not supported yet"), span)),
            };
            let v = self.rvalue(value)?;
            let v = self.conv(v, &t);
            return Ok(RV::S(self.def(t, Op::Atomic(k, p, v))));
        }
        let ctor = name.strip_prefix("make_").unwrap_or(name);
        if let Some((el, n)) = vector_named(ctor) {
            let mut comps = Vec::new();
            for a in args {
                match self.rv(a)? {
                    RV::S(v) => comps.push(v),
                    RV::V(c) => comps.extend(c),
                }
            }
            if comps.len() == 1 {
                comps = vec![comps[0]; n as usize];
            }
            if comps.len() != n as usize {
                return Err(err(format!("`{name}` needs {n} components"), span));
            }
            return Ok(RV::V(comps.into_iter().map(|v| self.conv(v, &el)).collect()));
        }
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
        let v = match name {
            "as_f32" => conv_to(self, Ty::F32)?,
            "as_i32" => conv_to(self, Ty::I32)?,
            "as_u32" => conv_to(self, Ty::U32)?,
            "as_u8" => {
                arity(1)?;
                let u = self.conv(vals[0], &Ty::U32);
                let m = self.konst(Ty::U32, 0xFF);
                self.def(Ty::U32, Op::Bin(Bin::And, u, m))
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
                self.def(t, Op::Bin(k, a, b))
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
                self.def(Ty::F32, Op::Math(m, a))
            }
            _ => {
                return Err(err(
                    format!("call to `{name}` is not supported by the IR yet"),
                    span,
                ));
            }
        };
        Ok(RV::S(v))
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
