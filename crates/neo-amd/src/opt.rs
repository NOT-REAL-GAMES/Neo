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
    let read_only = read_only_roots(f);
    let mut cx = Cse {
        f,
        rename: HashMap::new(),
        scopes: vec![HashMap::new()],
        root: HashMap::new(),
        read_only,
    };
    let body = cx.nodes(&f.body);
    Func {
        body,
        ..f.clone()
    }
}

struct Cse<'f> {
    f: &'f Func,
    rename: HashMap<Val, Val>,
    scopes: Vec<HashMap<String, Val>>,
    root: HashMap<Val, u32>,
    read_only: HashSet<u32>,
}

impl Cse<'_> {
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
        let pure = match op {
            Op::ReadVar(_) | Op::Atomic(..) => false,
            Op::Load(p) => {
                matches!(self.f.ty(*p), Ty::Ptr(Space::Global, _))
                    && self.root.get(p).is_some_and(|r| self.read_only.contains(r))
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
                Node::WriteVar(var, v) => out.push(Node::WriteVar(*var, self.r(*v))),
                Node::If { cond, then, els } => {
                    let cond = self.r(*cond);
                    let then = self.scoped(then);
                    let els = self.scoped(els);
                    out.push(Node::If { cond, then, els });
                }
                Node::Loop { body, latch } => {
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

/// Pointer parameters never stored to or updated atomically.
fn read_only_roots(f: &Func) -> HashSet<u32> {
    let mut root: HashMap<Val, u32> = HashMap::new();
    let mut written = HashSet::new();
    fn walk(ns: &[Node], root: &mut HashMap<Val, u32>, written: &mut HashSet<u32>) {
        for n in ns {
            match n {
                Node::Def(v, op) => {
                    let r = match op {
                        Op::Param(i) => Some(*i),
                        Op::PtrAdd(p, _) | Op::Conv(p) => root.get(p).copied(),
                        _ => None,
                    };
                    if let Some(r) = r {
                        root.insert(*v, r);
                    }
                    if let Op::Atomic(_, p, _) = op {
                        written.extend(root.get(p).copied());
                    }
                }
                Node::Store { ptr, .. } => written.extend(root.get(ptr).copied()),
                Node::If { then, els, .. } => {
                    walk(then, root, written);
                    walk(els, root, written);
                }
                Node::Loop { body, latch } => {
                    walk(body, root, written);
                    walk(latch, root, written);
                }
                _ => {}
            }
        }
    }
    walk(&f.body, &mut root, &mut written);
    (0..f.params.len() as u32).filter(|p| !written.contains(p)).collect()
}
