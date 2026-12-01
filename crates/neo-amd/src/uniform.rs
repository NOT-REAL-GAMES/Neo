//! Uniformity (divergence) analysis on the structured IR: which values and variables hold the
//! same value in every active lane of a wave. Uniform integers live in SGPRs and use the
//! scalar ALU; uniform loads from read-only kernel buffers use scalar memory.
//!
//! A value is uniform when its operation is (constants, parameters, workgroup ids and sizes)
//! and all its operands are; thread ids and atomics are not. A variable is uniform when every
//! write stores a uniform value under uniform control. Control is divergent inside an `if` with
//! a divergent condition, and in the whole of a loop that some lanes can leave or skip ahead in
//! before others (a `break`, `continue` or `return` under divergent control), since lanes then
//! see different iteration counts. Iterated to a fixed point from "all variables uniform".

use neo_lang::ir::{Builtin, Func, Node, Op, Val, Var};
use std::collections::HashSet;

pub struct Uniformity {
    vals: Vec<bool>,
    pub vars: HashSet<Var>,
    /// Pointer parameters the kernel never stores to or updates atomically.
    pub read_only: HashSet<u32>,
    /// The parameter each pointer value derives from (by `PtrAdd` / casts).
    root: Vec<Option<u32>>,
    clean: HashSet<Val>,
}

impl Uniformity {
    pub fn val(&self, v: Val) -> bool {
        self.vals[v.0 as usize]
    }

    /// Whether load `v` may use the scalar cache: no global write can precede it (see
    /// `opt::clean_loads`; pointer parameters may alias, so per-parameter read-only is not
    /// enough).
    pub fn clean_load(&self, v: Val) -> bool {
        self.clean.contains(&v)
    }

    pub fn analyze(f: &Func) -> Uniformity {
        let n = f.vals.len();
        let mut u = Uniformity {
            vals: vec![false; n],
            vars: (0..f.vars.len() as u32).map(Var).collect(),
            read_only: (0..f.params.len() as u32).collect(),
            root: vec![None; n],
            clean: crate::opt::clean_loads(f),
        };
        roots(&f.body, &mut u.root);
        let mut written = HashSet::new();
        stores(&f.body, &u.root, &mut written);
        u.read_only.retain(|p| !written.contains(p));
        loop {
            let before = u.vars.len();
            let mut acc = Accesses::default();
            u.walk(&f.body, &mut vec![], &mut 0, &mut acc);
            for v in acc.divergent_writes() {
                u.vars.remove(&v);
            }
            if u.vars.len() == before {
                break;
            }
        }
        // One last pass so value flags match the final variable set.
        u.walk(&f.body, &mut vec![], &mut 0, &mut Accesses::default());
        u
    }

    /// Recomputes value flags in `nodes` and records every variable access with its path of
    /// enclosing control constructs (id, divergent).
    fn walk(&mut self, nodes: &[Node], path: &mut Vec<(u32, bool)>, next: &mut u32, acc: &mut Accesses) {
        for n in nodes {
            match n {
                Node::Def(v, op) => {
                    let all = |vs: &[Val], s: &Self| vs.iter().all(|x| s.vals[x.0 as usize]);
                    let uni = match op {
                        Op::Const(_) | Op::Param(_) | Op::Shared(_) => true,
                        Op::Builtin(b, _) => *b != Builtin::ThreadId,
                        Op::Un(_, a) | Op::Conv(a) | Op::Load(a) | Op::Math(_, a) => all(&[*a], self),
                        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::PtrAdd(a, b) => all(&[*a, *b], self),
                        Op::Select(c, a, b) => all(&[*c, *a, *b], self),
                        Op::ReadVar(var) => {
                            acc.add(*var, path, None);
                            self.vars.contains(var)
                        }
                        Op::Atomic(..) => false,
                    };
                    self.vals[v.0 as usize] = uni;
                }
                Node::WriteVar(var, v) => acc.add(*var, path, Some(self.vals[v.0 as usize])),
                Node::If { cond, then, els } => {
                    let d = !self.vals[cond.0 as usize];
                    for branch in [then, els] {
                        *next += 1;
                        path.push((*next, d));
                        self.walk(branch, path, next, acc);
                        path.pop();
                    }
                }
                Node::Loop { body, latch } => {
                    *next += 1;
                    let id = *next;
                    // The exit conditions are known only after the body's values are.
                    let mark = acc.len();
                    path.push((id, false));
                    self.walk(body, path, next, acc);
                    self.walk(latch, path, next, acc);
                    path.pop();
                    if self.divergent_exit(body, false, true) {
                        acc.mark_divergent(mark, path.len());
                    }
                }
                Node::Store { .. } | Node::Break | Node::Continue | Node::Return | Node::Barrier => {}
            }
        }
    }

    /// Whether every lane that enters a loop with this body runs the same iterations.
    pub fn loop_uniform(&self, body: &[Node]) -> bool {
        !self.divergent_exit(body, false, true)
    }

    /// Whether `nodes` (a loop body at `top`) hold an exit of that loop, or a `return`, under
    /// divergent control.
    fn divergent_exit(&self, nodes: &[Node], div: bool, top: bool) -> bool {
        nodes.iter().any(|n| match n {
            Node::Break | Node::Continue => div && top,
            Node::Return => div,
            Node::If { cond, then, els } => {
                let d = div || !self.vals[cond.0 as usize];
                self.divergent_exit(then, d, top) || self.divergent_exit(els, d, top)
            }
            // An inner loop's break/continue are its own; its returns still leave ours.
            Node::Loop { body, latch } => {
                self.divergent_exit(body, div, false) || self.divergent_exit(latch, div, false)
            }
            _ => false,
        })
    }
}

/// Variable accesses: (var, path of enclosing constructs, for a write whether its value is uniform).
#[derive(Default)]
struct Accesses(Vec<(Var, Vec<(u32, bool)>, Option<bool>)>);

impl Accesses {
    fn add(&mut self, var: Var, path: &[(u32, bool)], write: Option<bool>) {
        self.0.push((var, path.to_vec(), write));
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    /// Marks the construct at `depth` divergent in the accesses recorded since `mark`.
    fn mark_divergent(&mut self, mark: usize, depth: usize) {
        for a in &mut self.0[mark..] {
            a.1[depth].1 = true;
        }
    }
    /// Variables some lane may read after other lanes skipped a write: a write of a divergent
    /// value, or a write under a divergent construct that does not enclose all of the
    /// variable's accesses (a variable declared and used inside a divergent `if` stays uniform).
    fn divergent_writes(&self) -> HashSet<Var> {
        let mut home: std::collections::HashMap<Var, usize> = Default::default();
        let mut first: std::collections::HashMap<Var, &Vec<(u32, bool)>> = Default::default();
        for (v, p, _) in &self.0 {
            let f = *first.entry(*v).or_insert(p);
            let common = f.iter().zip(p).take_while(|(a, b)| a.0 == b.0).count();
            let h = home.entry(*v).or_insert(usize::MAX);
            *h = (*h).min(common);
        }
        self.0
            .iter()
            .filter(|(v, p, w)| match w {
                None => false,
                Some(uni) => !*uni || p[home[v]..].iter().any(|(_, d)| *d),
            })
            .map(|(v, ..)| *v)
            .collect()
    }
}

fn roots(nodes: &[Node], root: &mut [Option<u32>]) {
    for n in nodes {
        match n {
            Node::Def(v, op) => {
                root[v.0 as usize] = match op {
                    Op::Param(i) => Some(*i),
                    Op::PtrAdd(p, _) | Op::Conv(p) => root[p.0 as usize],
                    _ => None,
                };
            }
            Node::If { then, els, .. } => {
                roots(then, root);
                roots(els, root);
            }
            Node::Loop { body, latch } => {
                roots(body, root);
                roots(latch, root);
            }
            _ => {}
        }
    }
}

fn stores(nodes: &[Node], root: &[Option<u32>], out: &mut HashSet<u32>) {
    for n in nodes {
        match n {
            Node::Store { ptr, .. } | Node::Def(_, Op::Atomic(_, ptr, _)) => {
                if let Some(p) = root[ptr.0 as usize] {
                    out.insert(p);
                }
            }
            Node::If { then, els, .. } => {
                stores(then, root, out);
                stores(els, root, out);
            }
            Node::Loop { body, latch } => {
                stores(body, root, out);
                stores(latch, root, out);
            }
            _ => {}
        }
    }
}
