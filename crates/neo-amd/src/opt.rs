//! IR clean-up before instruction selection.
//!
//! `cse`: common-subexpression elimination over the structured IR. A definition is visible to
//! the rest of its node list and everything nested in it (that is dominance here), so a scoped
//! table finds an earlier identical computation. Pure operations qualify, and so do loads from
//! global buffers the kernel never writes (the same address reads the same value for the whole
//! dispatch). The prelude helpers re-read the same header fields at every call, which this
//! folds away.

use neo_lang::ir::{Func, Node, Op, Space, Ty, Val};
use std::collections::{HashMap, HashSet};

pub fn cse(f: &Func) -> Func {
    let clean = clean_loads(f);
    let mut cx = Cse {
        f,
        rename: HashMap::new(),
        scopes: vec![HashMap::new()],
        root: HashMap::new(),
        clean,
        epoch: HashMap::new(),
        next: 0,
        writes: count_writes(&f.body),
    };
    let body = cx.nodes(&f.body);
    Func {
        body,
        ..f.clone()
    }
}

/// Variables written anywhere in `ns`.
fn written_vars(ns: &[Node], out: &mut HashSet<neo_lang::ir::Var>) {
    for n in ns {
        match n {
            Node::WriteVar(v, _) => {
                out.insert(*v);
            }
            Node::If { then, els, .. } => {
                written_vars(then, out);
                written_vars(els, out);
            }
            Node::Loop { body, latch } => {
                written_vars(body, out);
                written_vars(latch, out);
            }
            _ => {}
        }
    }
}

struct Cse<'f> {
    f: &'f Func,
    rename: HashMap<Val, Val>,
    scopes: Vec<HashMap<String, Val>>,
    root: HashMap<Val, u32>,
    /// Global loads no store, atomic or synchronised write can precede (see `clean_loads`).
    clean: HashSet<Val>,
    /// A variable's current version: reads of the same version see the same value. Bumped at
    /// every write (and at a loop entry for everything the loop writes), never reset, so a
    /// read after an `if` that wrote the variable on either side gets a new version.
    epoch: HashMap<neo_lang::ir::Var, u32>,
    next: u32,
    writes: HashMap<neo_lang::ir::Var, u32>,
}

impl Cse<'_> {
    fn bump(&mut self, v: neo_lang::ir::Var) {
        self.next += 1;
        self.epoch.insert(v, self.next);
    }

    fn r(&self, v: Val) -> Val {
        self.rename.get(&v).copied().unwrap_or(v)
    }

    fn op(&self, op: &Op) -> Op {
        let r = |v: &Val| self.r(*v);
        match op {
            Op::Un(k, a) => Op::Un(*k, r(a)),
            Op::Bin(k, a, b) => Op::Bin(*k, r(a), r(b)),
            Op::Cmp(k, a, b) => Op::Cmp(*k, r(a), r(b)),
            Op::Select(c, a, b) => Op::Select(r(c), r(a), r(b)),
            Op::Conv(a) => Op::Conv(r(a)),
            Op::PtrAdd(a, b) => Op::PtrAdd(r(a), r(b)),
            Op::Load(a) => Op::Load(r(a)),
            Op::Math(k, a) => Op::Math(*k, r(a)),
            Op::Atomic(k, a, b) => Op::Atomic(*k, r(a), r(b)),
            o => o.clone(),
        }
    }

    fn key(&self, v: Val, op: &Op) -> Option<String> {
        // Reads of variables written once (inlined helper arguments, `let`s the frontend keeps
        // as variables). Folding reads of variables that change keeps old values alive across
        // the writes, which costs copies, and measured slower.
        if let Op::ReadVar(var) = op {
            if self.writes.get(var).copied().unwrap_or(0) > 1 {
                return None;
            }
            let e = self.epoch.get(var).copied().unwrap_or(0);
            return Some(format!("{}|{op:?}@{e}", self.f.ty(v)));
        }
        let pure = match op {
            Op::Atomic(..) | Op::ReadVar(_) => false,
            Op::Load(p) => {
                matches!(self.f.ty(*p), Ty::Ptr(Space::Global, _)) && self.clean.contains(&v)
            }
            _ => true,
        };
        pure.then(|| format!("{}|{op:?}", self.f.ty(v)))
    }

    fn lookup(&self, k: &str) -> Option<Val> {
        self.scopes.iter().rev().find_map(|s| s.get(k).copied())
    }

    fn scoped(&mut self, nodes: &[Node]) -> Vec<Node> {
        self.scopes.push(HashMap::new());
        let out = self.nodes(nodes);
        self.scopes.pop();
        out
    }

    fn nodes(&mut self, nodes: &[Node]) -> Vec<Node> {
        let mut out = Vec::with_capacity(nodes.len());
        for n in nodes {
            match n {
                Node::Def(v, op) => {
                    let op = self.op(op);
                    match &op {
                        Op::Param(i) => {
                            self.root.insert(*v, *i);
                        }
                        Op::PtrAdd(p, _) | Op::Conv(p) => {
                            if let Some(r) = self.root.get(p).copied() {
                                self.root.insert(*v, r);
                            }
                        }
                        _ => {}
                    }
                    if let Some(k) = self.key(*v, &op) {
                        if let Some(e) = self.lookup(&k) {
                            self.rename.insert(*v, e);
                            continue;
                        }
                        self.scopes.last_mut().unwrap().insert(k, *v);
                    }
                    out.push(Node::Def(*v, op));
                }
                Node::Store { ptr, val } => out.push(Node::Store {
                    ptr: self.r(*ptr),
                    val: self.r(*val),
                }),
                Node::WriteVar(var, v) => {
                    self.bump(*var);
                    out.push(Node::WriteVar(*var, self.r(*v)))
                }
                Node::If { cond, then, els } => {
                    let cond = self.r(*cond);
                    let then = self.scoped(then);
                    let els = self.scoped(els);
                    out.push(Node::If { cond, then, els });
                }
                Node::Loop { body, latch } => {
                    let mut w = HashSet::new();
                    written_vars(body, &mut w);
                    written_vars(latch, &mut w);
                    for v in w {
                        self.bump(v);
                    }
                    let body = self.scoped(body);
                    let latch = self.scoped(latch);
                    out.push(Node::Loop { body, latch });
                }
                other => out.push(other.clone()),
            }
        }
        out
    }
}

/// Global loads that no write to global memory can precede in their thread: no store or
/// atomic earlier on any path to them (or anywhere in an enclosing loop, which repeats), and
/// no barrier after which another thread's earlier store may be visible. Such a load reads
/// memory as it was when the kernel started, whatever its pointer aliases, so it can be
/// deduplicated, hoisted, and read through the scalar cache. Pointer parameters may alias
/// (neo kernels follow CUDA, without `__restrict__`), so "this parameter is never written"
/// is not enough.
pub fn clean_loads(f: &Func) -> HashSet<Val> {
    fn global(f: &Func, p: Val) -> bool {
        matches!(f.ty(p), Ty::Ptr(Space::Global, _))
    }
    fn writes(f: &Func, ns: &[Node]) -> bool {
        ns.iter().any(|n| match n {
            Node::Store { ptr, .. } => global(f, *ptr),
            Node::Def(_, Op::Atomic(_, p, _)) => global(f, *p),
            Node::If { then, els, .. } => writes(f, then) || writes(f, els),
            Node::Loop { body, latch } => writes(f, body) || writes(f, latch),
            _ => false,
        })
    }
    fn barriers(ns: &[Node]) -> bool {
        ns.iter().any(|n| match n {
            Node::Barrier => true,
            Node::If { then, els, .. } => barriers(then) || barriers(els),
            Node::Loop { body, latch } => barriers(body) || barriers(latch),
            _ => false,
        })
    }
    struct W<'a> {
        f: &'a Func,
        /// Some global write appears earlier in the program text (any thread may have made
        /// it, then reached a barrier, or exited).
        wrote: bool,
        out: HashSet<Val>,
    }
    impl W<'_> {
        /// Returns whether this thread may have written by the end of `ns` (false when `ns`
        /// always returns, since nothing follows it).
        fn walk(&mut self, ns: &[Node], mut dirty: bool) -> bool {
            for n in ns {
                match n {
                    Node::Def(v, Op::Load(p)) if global(self.f, *p) && !dirty => {
                        self.out.insert(*v);
                    }
                    Node::Def(_, Op::Atomic(_, p, _)) if global(self.f, *p) => {
                        dirty = true;
                        self.wrote = true;
                    }
                    Node::Store { ptr, .. } if global(self.f, *ptr) => {
                        dirty = true;
                        self.wrote = true;
                    }
                    Node::Barrier => dirty |= self.wrote,
                    Node::Return => return false,
                    Node::If { then, els, .. } => {
                        let a = self.walk(then, dirty);
                        let b = self.walk(els, dirty);
                        dirty = a || b;
                    }
                    Node::Loop { body, latch } => {
                        let w = writes(self.f, body) || writes(self.f, latch);
                        self.wrote |= w;
                        let b = barriers(body) || barriers(latch);
                        let d = dirty || w || (b && self.wrote);
                        self.walk(body, d);
                        self.walk(latch, d);
                        dirty = d;
                    }
                    _ => {}
                }
            }
            dirty
        }
    }
    let mut w = W { f, wrote: false, out: HashSet::new() };
    w.walk(&f.body, false);
    w.out
}

/// Loop-invariant code motion. A pure operation (or a load from a read-only global buffer)
/// whose operands are all defined outside a loop, and which runs on every iteration that gets
/// that far (top level of the body, before anything that can leave the loop), moves in front of
/// the loop. A `for`/`while` body starts with its exit test, so a loop can run zero times; the
/// moved work then sits behind a copy of that test (`if (cond) { hoisted; loop }`), which keeps
/// loads from being speculated. Loops are handled innermost first.
pub fn licm(f: &Func) -> Func {
    let clean = clean_loads(f);
    let mut cx = Licm {
        vals: f.vals.clone(),
        root: HashMap::new(),
        clean,
    };
    let body = cx.nodes(f.body.clone());
    Func {
        body,
        vals: cx.vals,
        ..f.clone()
    }
}

struct Licm {
    vals: Vec<Ty>,
    root: HashMap<Val, u32>,
    /// Global loads no store, atomic or synchronised write can precede (see `clean_loads`).
    clean: HashSet<Val>,
}

fn exits(ns: &[Node]) -> bool {
    ns.iter().any(|n| match n {
        Node::Break | Node::Continue | Node::Return => true,
        Node::If { then, els, .. } => exits(then) || exits(els),
        Node::Loop { body, latch } => exits(body) || exits(latch),
        _ => false,
    })
}

fn defined(ns: &[Node], out: &mut HashSet<Val>) {
    for n in ns {
        match n {
            Node::Def(v, _) => {
                out.insert(*v);
            }
            Node::If { then, els, .. } => {
                defined(then, out);
                defined(els, out);
            }
            Node::Loop { body, latch } => {
                defined(body, out);
                defined(latch, out);
            }
            _ => {}
        }
    }
}

fn operands(op: &Op) -> Vec<Val> {
    match op {
        Op::Un(_, a) | Op::Conv(a) | Op::Load(a) | Op::Math(_, a) => vec![*a],
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::PtrAdd(a, b) | Op::Atomic(_, a, b) => vec![*a, *b],
        Op::Select(c, a, b) => vec![*c, *a, *b],
        _ => vec![],
    }
}

fn rename_op(op: &Op, m: &HashMap<Val, Val>) -> Op {
    let r = |v: &Val| m.get(v).copied().unwrap_or(*v);
    match op {
        Op::Un(k, a) => Op::Un(*k, r(a)),
        Op::Bin(k, a, b) => Op::Bin(*k, r(a), r(b)),
        Op::Cmp(k, a, b) => Op::Cmp(*k, r(a), r(b)),
        Op::Select(c, a, b) => Op::Select(r(c), r(a), r(b)),
        Op::Conv(a) => Op::Conv(r(a)),
        Op::PtrAdd(a, b) => Op::PtrAdd(r(a), r(b)),
        Op::Load(a) => Op::Load(r(a)),
        Op::Math(k, a) => Op::Math(*k, r(a)),
        Op::Atomic(k, a, b) => Op::Atomic(*k, r(a), r(b)),
        o => o.clone(),
    }
}

impl Licm {
    fn movable(&self, v: Val, op: &Op) -> bool {
        match op {
            Op::ReadVar(_) | Op::Atomic(..) | Op::Param(_) | Op::Builtin(..) | Op::Shared(_) => false,
            Op::Load(p) => {
                matches!(self.vals[p.0 as usize], Ty::Ptr(Space::Global, _)) && self.clean.contains(&v)
            }
            _ => !matches!(self.vals[v.0 as usize], Ty::Bool),
        }
    }

    fn track(&mut self, v: Val, op: &Op) {
        let r = match op {
            Op::Param(i) => Some(*i),
            Op::PtrAdd(p, _) | Op::Conv(p) => self.root.get(p).copied(),
            _ => None,
        };
        if let Some(r) = r {
            self.root.insert(v, r);
        }
    }

    fn nodes(&mut self, ns: Vec<Node>) -> Vec<Node> {
        let mut out = Vec::with_capacity(ns.len());
        for n in ns {
            match n {
                Node::Def(v, op) => {
                    self.track(v, &op);
                    out.push(Node::Def(v, op));
                }
                Node::If { cond, then, els } => {
                    let then = self.nodes(then);
                    let els = self.nodes(els);
                    out.push(Node::If { cond, then, els });
                }
                Node::Loop { body, latch } => {
                    let body = self.nodes(body);
                    let latch = self.nodes(latch);
                    out.extend(self.hoist(body, latch));
                }
                other => out.push(other),
            }
        }
        out
    }

    fn hoist(&mut self, mut body: Vec<Node>, latch: Vec<Node>) -> Vec<Node> {
        // The leading exit test: defs, then `if (c) break;`.
        let guard = body.iter().position(|n| !matches!(n, Node::Def(..)));
        let guard = guard.filter(|&i| {
            matches!(&body[i], Node::If { then, els, .. }
                if matches!(then.as_slice(), [Node::Break]) && els.is_empty())
                && body[..i].iter().all(|n| !matches!(n, Node::Def(_, Op::Atomic(..))))
        });
        let start = guard.map_or(0, |i| i + 1);
        let mut inside = HashSet::new();
        defined(&body, &mut inside);
        defined(&latch, &mut inside);
        let mut moved = Vec::new();
        let mut i = start;
        while i < body.len() {
            match &body[i] {
                Node::Def(v, op) => {
                    let (v, op) = (*v, op.clone());
                    if self.movable(v, &op) && operands(&op).iter().all(|o| !inside.contains(o)) {
                        inside.remove(&v);
                        moved.push(body.remove(i));
                        continue;
                    }
                }
                n if exits(std::slice::from_ref(n)) => break,
                _ => {}
            }
            i += 1;
        }
        let lp = Node::Loop { body, latch };
        if moved.is_empty() {
            return vec![lp];
        }
        let Some(g) = guard else {
            moved.push(lp);
            return moved;
        };
        // Copy the exit test in front of the loop with fresh values.
        let Node::Loop { body, .. } = &lp else { unreachable!() };
        let mut m = HashMap::new();
        let mut pre = Vec::new();
        for n in &body[..g] {
            let Node::Def(v, op) = n else { unreachable!() };
            let nv = Val(self.vals.len() as u32);
            self.vals.push(self.vals[v.0 as usize].clone());
            let op = rename_op(op, &m);
            self.track(nv, &op);
            m.insert(*v, nv);
            pre.push(Node::Def(nv, op));
        }
        let Node::If { cond, .. } = &body[g] else { unreachable!() };
        let c = m.get(cond).copied().unwrap_or(*cond);
        let go = Val(self.vals.len() as u32);
        self.vals.push(Ty::Bool);
        pre.push(Node::Def(go, Op::Un(neo_lang::ir::Un::Not, c)));
        moved.push(lp);
        pre.push(Node::If {
            cond: go,
            then: moved,
            els: vec![],
        });
        pre
    }
}

fn count_writes(ns: &[Node]) -> HashMap<neo_lang::ir::Var, u32> {
    fn walk(ns: &[Node], m: &mut HashMap<neo_lang::ir::Var, u32>) {
        for n in ns {
            match n {
                Node::WriteVar(v, _) => *m.entry(*v).or_default() += 1,
                Node::If { then, els, .. } => {
                    walk(then, m);
                    walk(els, m);
                }
                Node::Loop { body, latch } => {
                    walk(body, m);
                    walk(latch, m);
                }
                _ => {}
            }
        }
    }
    let mut m = HashMap::new();
    walk(ns, &mut m);
    m
}
