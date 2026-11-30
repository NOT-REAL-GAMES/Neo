//! Kernel bodies as a syntax tree.
//!
//! The CUDA and HLSL backends rewrite body text line by line; backends that generate machine
//! code (neo-amd) need the structure. This parser covers the C-like subset neo kernels use:
//! `let` and C-style declarations, assignment and compound assignment, if/else, for, while,
//! break, continue, return, `shared` arrays, inline `struct` declarations, casts, pointer
//! indexing, `.` / `->` field access, calls, and the usual C operators with C precedence.

use crate::{Diagnostic, ParseError, Span};

#[derive(Debug, Clone, PartialEq)]
pub struct TypeExpr {
    /// Base type name as written: `u32`, `f32`, `unsigned int`, `float4`, a struct name, ...
    pub base: String,
    pub pointer_depth: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Shl,
    Shr,
    BitAnd,
    BitOr,
    BitXor,
    And,
    Or,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
    BitNot,
    Plus,
    /// `&x`: the address of an lvalue (atomics take one).
    AddrOf,
    /// `*p`
    Deref,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ExprKind {
    /// Integer literal with its suffix (`u`, `U`, `ul`, ...; empty for none).
    Int(u64, String),
    Float(f64),
    Bool(bool),
    Ident(String),
    Unary(UnOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
    Index(Box<Expr>, Box<Expr>),
    Field(Box<Expr>, String),
    Arrow(Box<Expr>, String),
    Cast(TypeExpr, Box<Expr>),
    /// `++x` / `--x` (true = increment) and `x++` / `x--`.
    PreIncDec(bool, Box<Expr>),
    PostIncDec(bool, Box<Expr>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StructField {
    pub ty: TypeExpr,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StmtKind {
    /// `let name: ty = init;` or C-style `ty name = init;` / `ty name;`.
    Let {
        name: String,
        ty: TypeExpr,
        init: Option<Expr>,
    },
    /// `shared ty name[len];`
    Shared {
        name: String,
        ty: TypeExpr,
        len: u32,
    },
    /// `ty name[len];`: a per-thread array (registers or scratch).
    LocalArray {
        name: String,
        ty: TypeExpr,
        len: u32,
    },
    Struct {
        name: String,
        fields: Vec<StructField>,
    },
    /// `lhs = rhs` (op None) or `lhs op= rhs`.
    Assign {
        lhs: Expr,
        op: Option<BinOp>,
        rhs: Expr,
    },
    Expr(Expr),
    If {
        cond: Expr,
        then: Vec<Stmt>,
        els: Vec<Stmt>,
    },
    For {
        init: Option<Box<Stmt>>,
        cond: Option<Expr>,
        step: Option<Box<Stmt>>,
        body: Vec<Stmt>,
    },
    While {
        cond: Expr,
        body: Vec<Stmt>,
    },
    Break,
    Continue,
    /// `return;` in kernels; graphics stages may return a value.
    Return(Option<Expr>),
    Block(Vec<Stmt>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stmt {
    pub kind: StmtKind,
    pub span: Span,
}

// ---------------------------------------------------------------- lexer

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Int(u64, String),
    Float(f64),
    Punct(&'static str),
    Eof,
}

const PUNCT: [&str; 46] = [
    "<<=", ">>=", "->", "++", "--", "<<", ">>", "<=", ">=", "==", "!=", "&&", "||", "+=", "-=",
    "*=", "/=", "%=", "&=", "|=", "^=", "(", ")", "{", "}", "[", "]", ",", ":", ";", "*", ".", "+",
    "-", "/", "<", ">", "=", "%", "!", "&", "|", "@", "?", "^", "~",
];

fn lex(src: &str, base: usize) -> Result<Vec<(Tok, Span)>, ParseError> {
    let b = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    let err = |msg: String, at: usize| ParseError {
        diagnostic: Diagnostic::new(
            msg,
            Span {
                start: base + at,
                end: base + at + 1,
            },
        ),
    };
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'/' && b.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                i += 1;
            }
            i += 2;
            continue;
        }
        let start = i;
        if c.is_ascii_alphabetic() || c == b'_' {
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            out.push((
                Tok::Ident(src[start..i].to_string()),
                Span {
                    start: base + start,
                    end: base + i,
                },
            ));
            continue;
        }
        if c.is_ascii_digit() || (c == b'.' && b.get(i + 1).is_some_and(|d| d.is_ascii_digit())) {
            let hex = c == b'0' && matches!(b.get(i + 1), Some(b'x') | Some(b'X'));
            if hex {
                i += 2;
                while i < b.len() && b[i].is_ascii_hexdigit() {
                    i += 1;
                }
                let v = u64::from_str_radix(&src[start + 2..i], 16)
                    .map_err(|e| err(e.to_string(), start))?;
                let s = i;
                while i < b.len() && matches!(b[i], b'u' | b'U' | b'l' | b'L') {
                    i += 1;
                }
                out.push((
                    Tok::Int(v, src[s..i].to_lowercase()),
                    Span {
                        start: base + start,
                        end: base + i,
                    },
                ));
                continue;
            }
            let mut float = false;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
                float |= b[i] == b'.';
                i += 1;
            }
            if i < b.len() && matches!(b[i], b'e' | b'E') {
                float = true;
                i += 1;
                if i < b.len() && matches!(b[i], b'+' | b'-') {
                    i += 1;
                }
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let text = &src[start..i];
            if float || (i < b.len() && matches!(b[i], b'f' | b'F')) {
                let v: f64 = text
                    .parse()
                    .map_err(|_| err(format!("bad number `{text}`"), start))?;
                if i < b.len() && matches!(b[i], b'f' | b'F') {
                    i += 1;
                }
                out.push((
                    Tok::Float(v),
                    Span {
                        start: base + start,
                        end: base + i,
                    },
                ));
            } else {
                let v: u64 = text
                    .parse()
                    .map_err(|_| err(format!("bad number `{text}`"), start))?;
                let s = i;
                while i < b.len() && matches!(b[i], b'u' | b'U' | b'l' | b'L') {
                    i += 1;
                }
                out.push((
                    Tok::Int(v, src[s..i].to_lowercase()),
                    Span {
                        start: base + start,
                        end: base + i,
                    },
                ));
            }
            continue;
        }
        let rest = &src[i..];
        match PUNCT.iter().find(|p| rest.starts_with(**p)) {
            Some(p) => {
                i += p.len();
                out.push((
                    Tok::Punct(p),
                    Span {
                        start: base + start,
                        end: base + i,
                    },
                ));
            }
            None => {
                return Err(err(
                    format!("unexpected character `{}`", rest.chars().next().unwrap()),
                    start,
                ));
            }
        }
    }
    out.push((
        Tok::Eof,
        Span {
            start: base + src.len(),
            end: base + src.len(),
        },
    ));
    Ok(out)
}

// ---------------------------------------------------------------- parser

/// Base type names a declaration can start with (C spellings and neo spellings).
fn is_type_word(w: &str) -> bool {
    matches!(
        w,
        "bool"
            | "i32"
            | "u32"
            | "u8"
            | "f32"
            | "vec2f"
            | "vec3f"
            | "vec4f"
            | "u8x4_unorm"
            | "int"
            | "unsigned"
            | "float"
            | "char"
            | "long"
            | "short"
            | "signed"
            | "float2"
            | "float3"
            | "float4"
            | "uint2"
            | "uint3"
            | "uint4"
            | "int2"
            | "int3"
            | "int4"
            | "uint"
    )
}

struct P<'a> {
    toks: Vec<(Tok, Span)>,
    i: usize,
    structs: Vec<String>,
    _src: &'a str,
}

type R<T> = Result<T, ParseError>;

impl<'a> P<'a> {
    fn peek(&self) -> &Tok {
        &self.toks[self.i].0
    }
    fn peek_at(&self, n: usize) -> &Tok {
        &self.toks[(self.i + n).min(self.toks.len() - 1)].0
    }
    fn span(&self) -> Span {
        self.toks[self.i].1
    }
    fn prev_end(&self) -> usize {
        self.toks[self.i.saturating_sub(1)].1.end
    }
    fn bump(&mut self) -> Tok {
        let t = self.toks[self.i].0.clone();
        if self.i < self.toks.len() - 1 {
            self.i += 1;
        }
        t
    }
    fn is(&self, p: &str) -> bool {
        matches!(self.peek(), Tok::Punct(q) if *q == p)
    }
    fn is_word(&self, w: &str) -> bool {
        matches!(self.peek(), Tok::Ident(q) if q == w)
    }
    fn eat(&mut self, p: &str) -> bool {
        if self.is(p) {
            self.bump();
            true
        } else {
            false
        }
    }
    fn err<T>(&self, msg: impl Into<String>) -> R<T> {
        Err(ParseError {
            diagnostic: Diagnostic::new(msg, self.span()),
        })
    }
    fn expect(&mut self, p: &str) -> R<()> {
        if self.eat(p) {
            Ok(())
        } else {
            self.err(format!("expected `{p}`, found {:?}", self.peek()))
        }
    }
    fn ident(&mut self) -> R<String> {
        match self.bump() {
            Tok::Ident(s) => Ok(s),
            t => {
                self.i -= 1;
                self.err(format!("expected a name, found {t:?}"))
            }
        }
    }

    /// Does a type start here (for declarations and casts)?
    fn type_starts(&self, at: usize) -> bool {
        match self.peek_at(at) {
            Tok::Ident(w) => is_type_word(w) || self.structs.contains(w) || w == "const",
            _ => false,
        }
    }

    fn parse_type(&mut self) -> R<TypeExpr> {
        while self.is_word("const") {
            self.bump();
        }
        const C_WORDS: [&str; 6] = ["unsigned", "signed", "long", "short", "int", "char"];
        let mut base = self.ident()?;
        if C_WORDS.contains(&base.as_str()) {
            while let Tok::Ident(w) = self.peek() {
                if !C_WORDS.contains(&w.as_str()) {
                    break;
                }
                base = format!("{base} {w}");
                self.bump();
            }
            if base == "unsigned" {
                base = "unsigned int".into();
            }
        }
        let mut pointer_depth = 0;
        while self.eat("*") {
            pointer_depth += 1;
        }
        Ok(TypeExpr {
            base,
            pointer_depth,
        })
    }

    fn block(&mut self) -> R<Vec<Stmt>> {
        self.expect("{")?;
        let mut out = Vec::new();
        while !self.is("}") {
            if matches!(self.peek(), Tok::Eof) {
                return self.err("unclosed `{`");
            }
            out.push(self.stmt()?);
        }
        self.bump();
        Ok(out)
    }

    fn body_or_stmt(&mut self) -> R<Vec<Stmt>> {
        if self.is("{") {
            self.block()
        } else {
            Ok(vec![self.stmt()?])
        }
    }

    fn stmt(&mut self) -> R<Stmt> {
        let start = self.span().start;
        let kind = self.stmt_kind(true)?;
        Ok(Stmt {
            kind,
            span: Span {
                start,
                end: self.prev_end(),
            },
        })
    }

    /// `semi`: whether a trailing `;` belongs to this statement (false inside `for (...)`).
    fn stmt_kind(&mut self, semi: bool) -> R<StmtKind> {
        let end = |p: &mut Self| if semi { p.expect(";") } else { Ok(()) };
        if self.is("{") {
            return Ok(StmtKind::Block(self.block()?));
        }
        if self.eat(";") {
            return Ok(StmtKind::Block(vec![]));
        }
        if let Tok::Ident(w) = self.peek().clone() {
            match w.as_str() {
                "let" => {
                    self.bump();
                    let name = self.ident()?;
                    self.expect(":")?;
                    let ty = self.parse_type()?;
                    let init = if self.eat("=") {
                        Some(self.expr()?)
                    } else {
                        None
                    };
                    end(self)?;
                    return Ok(StmtKind::Let { name, ty, init });
                }
                "shared" | "__shared__" => {
                    self.bump();
                    let ty = self.parse_type()?;
                    let name = self.ident()?;
                    self.expect("[")?;
                    let len = match self.bump() {
                        Tok::Int(v, _) => v as u32,
                        _ => return self.err("shared array length must be an integer literal"),
                    };
                    self.expect("]")?;
                    end(self)?;
                    return Ok(StmtKind::Shared { name, ty, len });
                }
                "struct" => {
                    self.bump();
                    let name = self.ident()?;
                    self.expect("{")?;
                    let mut fields = Vec::new();
                    while !self.eat("}") {
                        let ty = self.parse_type()?;
                        loop {
                            fields.push(StructField {
                                ty: ty.clone(),
                                name: self.ident()?,
                            });
                            if !self.eat(",") {
                                break;
                            }
                        }
                        self.expect(";")?;
                    }
                    self.eat(";");
                    self.structs.push(name.clone());
                    return Ok(StmtKind::Struct { name, fields });
                }
                "if" => {
                    self.bump();
                    self.expect("(")?;
                    let cond = self.expr()?;
                    self.expect(")")?;
                    let then = self.body_or_stmt()?;
                    let els = if self.is_word("else") {
                        self.bump();
                        self.body_or_stmt()?
                    } else {
                        vec![]
                    };
                    return Ok(StmtKind::If { cond, then, els });
                }
                "for" => {
                    self.bump();
                    self.expect("(")?;
                    let init = if self.is(";") {
                        None
                    } else {
                        Some(Box::new(self.simple_stmt()?))
                    };
                    self.expect(";")?;
                    let cond = if self.is(";") {
                        None
                    } else {
                        Some(self.expr()?)
                    };
                    self.expect(";")?;
                    let step = if self.is(")") {
                        None
                    } else {
                        Some(Box::new(self.simple_stmt()?))
                    };
                    self.expect(")")?;
                    let body = self.body_or_stmt()?;
                    return Ok(StmtKind::For {
                        init,
                        cond,
                        step,
                        body,
                    });
                }
                "while" => {
                    self.bump();
                    self.expect("(")?;
                    let cond = self.expr()?;
                    self.expect(")")?;
                    let body = self.body_or_stmt()?;
                    return Ok(StmtKind::While { cond, body });
                }
                "break" => {
                    self.bump();
                    end(self)?;
                    return Ok(StmtKind::Break);
                }
                "continue" => {
                    self.bump();
                    end(self)?;
                    return Ok(StmtKind::Continue);
                }
                "return" => {
                    self.bump();
                    let v = if self.is(";") {
                        None
                    } else {
                        Some(self.expr()?)
                    };
                    end(self)?;
                    return Ok(StmtKind::Return(v));
                }
                _ => {}
            }
        }
        let k = self.simple_stmt_kind()?;
        end(self)?;
        Ok(k)
    }

    fn simple_stmt(&mut self) -> R<Stmt> {
        let start = self.span().start;
        let kind = self.simple_stmt_kind()?;
        Ok(Stmt {
            kind,
            span: Span {
                start,
                end: self.prev_end(),
            },
        })
    }

    /// A C-style declaration, an assignment, or an expression statement (no trailing `;`).
    fn simple_stmt_kind(&mut self) -> R<StmtKind> {
        if self.is_word("let") {
            self.bump();
            let name = self.ident()?;
            self.expect(":")?;
            let ty = self.parse_type()?;
            let init = if self.eat("=") {
                Some(self.expr()?)
            } else {
                None
            };
            return Ok(StmtKind::Let { name, ty, init });
        }
        // `T name ...` where T is a type word or a declared struct (and not a cast `(T)`).
        if self.type_starts(0) {
            let save = self.i;
            let ty = self.parse_type()?;
            if let Tok::Ident(_) = self.peek() {
                let name = self.ident()?;
                if self.eat("[") {
                    let len = match self.bump() {
                        Tok::Int(v, _) => v as u32,
                        _ => return self.err("array length must be an integer literal"),
                    };
                    self.expect("]")?;
                    return Ok(StmtKind::LocalArray { name, ty, len });
                }
                let init = if self.eat("=") {
                    Some(self.expr()?)
                } else {
                    None
                };
                return Ok(StmtKind::Let { name, ty, init });
            }
            self.i = save;
        }
        let lhs = self.expr()?;
        let ops = [
            ("=", None),
            ("+=", Some(BinOp::Add)),
            ("-=", Some(BinOp::Sub)),
            ("*=", Some(BinOp::Mul)),
            ("/=", Some(BinOp::Div)),
            ("%=", Some(BinOp::Rem)),
            ("&=", Some(BinOp::BitAnd)),
            ("|=", Some(BinOp::BitOr)),
            ("^=", Some(BinOp::BitXor)),
            ("<<=", Some(BinOp::Shl)),
            (">>=", Some(BinOp::Shr)),
        ];
        for (p, op) in ops {
            if self.eat(p) {
                let rhs = self.expr()?;
                return Ok(StmtKind::Assign { lhs, op, rhs });
            }
        }
        Ok(StmtKind::Expr(lhs))
    }

    // ---- expressions, C precedence ----

    fn expr(&mut self) -> R<Expr> {
        let c = self.binary(0)?;
        if self.eat("?") {
            let a = self.expr()?;
            self.expect(":")?;
            let b = self.expr()?;
            let span = Span {
                start: c.span.start,
                end: b.span.end,
            };
            return Ok(Expr {
                kind: ExprKind::Ternary(Box::new(c), Box::new(a), Box::new(b)),
                span,
            });
        }
        Ok(c)
    }

    fn binop(&self) -> Option<(BinOp, u8)> {
        let Tok::Punct(p) = self.peek() else {
            return None;
        };
        Some(match *p {
            "||" => (BinOp::Or, 1),
            "&&" => (BinOp::And, 2),
            "|" => (BinOp::BitOr, 3),
            "^" => (BinOp::BitXor, 4),
            "&" => (BinOp::BitAnd, 5),
            "==" => (BinOp::Eq, 6),
            "!=" => (BinOp::Ne, 6),
            "<" => (BinOp::Lt, 7),
            "<=" => (BinOp::Le, 7),
            ">" => (BinOp::Gt, 7),
            ">=" => (BinOp::Ge, 7),
            "<<" => (BinOp::Shl, 8),
            ">>" => (BinOp::Shr, 8),
            "+" => (BinOp::Add, 9),
            "-" => (BinOp::Sub, 9),
            "*" => (BinOp::Mul, 10),
            "/" => (BinOp::Div, 10),
            "%" => (BinOp::Rem, 10),
            _ => return None,
        })
    }

    fn binary(&mut self, min: u8) -> R<Expr> {
        let mut lhs = self.unary()?;
        while let Some((op, prec)) = self.binop() {
            if prec <= min {
                break;
            }
            self.bump();
            let rhs = self.binary(prec)?;
            let span = Span {
                start: lhs.span.start,
                end: rhs.span.end,
            };
            lhs = Expr {
                kind: ExprKind::Binary(op, Box::new(lhs), Box::new(rhs)),
                span,
            };
        }
        Ok(lhs)
    }

    fn unary(&mut self) -> R<Expr> {
        let start = self.span().start;
        let un = |p: &mut Self, op: UnOp| -> R<Expr> {
            p.bump();
            let e = p.unary()?;
            let span = Span {
                start,
                end: e.span.end,
            };
            Ok(Expr {
                kind: ExprKind::Unary(op, Box::new(e)),
                span,
            })
        };
        if self.is("-") {
            return un(self, UnOp::Neg);
        }
        if self.is("+") {
            return un(self, UnOp::Plus);
        }
        if self.is("!") {
            return un(self, UnOp::Not);
        }
        if self.is("~") {
            return un(self, UnOp::BitNot);
        }
        if self.is("&") {
            return un(self, UnOp::AddrOf);
        }
        if self.is("*") {
            return un(self, UnOp::Deref);
        }
        if self.is("++") || self.is("--") {
            let inc = self.is("++");
            self.bump();
            let e = self.unary()?;
            let span = Span {
                start,
                end: e.span.end,
            };
            return Ok(Expr {
                kind: ExprKind::PreIncDec(inc, Box::new(e)),
                span,
            });
        }
        // Cast: `(type) expr`.
        if self.is("(") && self.type_starts(1) {
            let save = self.i;
            self.bump();
            let ty = self.parse_type()?;
            if self.eat(")") {
                let e = self.unary()?;
                let span = Span {
                    start,
                    end: e.span.end,
                };
                return Ok(Expr {
                    kind: ExprKind::Cast(ty, Box::new(e)),
                    span,
                });
            }
            self.i = save;
        }
        self.postfix()
    }

    fn postfix(&mut self) -> R<Expr> {
        let mut e = self.primary()?;
        loop {
            let start = e.span.start;
            if self.eat("[") {
                let i = self.expr()?;
                self.expect("]")?;
                e = Expr {
                    kind: ExprKind::Index(Box::new(e), Box::new(i)),
                    span: Span {
                        start,
                        end: self.prev_end(),
                    },
                };
            } else if self.eat(".") {
                let f = self.ident()?;
                e = Expr {
                    kind: ExprKind::Field(Box::new(e), f),
                    span: Span {
                        start,
                        end: self.prev_end(),
                    },
                };
            } else if self.eat("->") {
                let f = self.ident()?;
                e = Expr {
                    kind: ExprKind::Arrow(Box::new(e), f),
                    span: Span {
                        start,
                        end: self.prev_end(),
                    },
                };
            } else if self.is("++") || self.is("--") {
                let inc = self.is("++");
                self.bump();
                e = Expr {
                    kind: ExprKind::PostIncDec(inc, Box::new(e)),
                    span: Span {
                        start,
                        end: self.prev_end(),
                    },
                };
            } else {
                return Ok(e);
            }
        }
    }

    fn primary(&mut self) -> R<Expr> {
        let span = self.span();
        let kind = match self.bump() {
            Tok::Int(v, s) => ExprKind::Int(v, s),
            Tok::Float(v) => ExprKind::Float(v),
            Tok::Ident(w) if w == "true" => ExprKind::Bool(true),
            Tok::Ident(w) if w == "false" => ExprKind::Bool(false),
            Tok::Ident(w) => {
                if self.eat("(") {
                    let mut args = Vec::new();
                    if !self.is(")") {
                        loop {
                            args.push(self.expr()?);
                            if !self.eat(",") {
                                break;
                            }
                        }
                    }
                    self.expect(")")?;
                    ExprKind::Call(w, args)
                } else {
                    ExprKind::Ident(w)
                }
            }
            Tok::Punct("(") => {
                let e = self.expr()?;
                self.expect(")")?;
                return Ok(Expr {
                    kind: e.kind,
                    span: Span {
                        start: span.start,
                        end: self.prev_end(),
                    },
                });
            }
            t => {
                self.i -= 1;
                return self.err(format!("expected an expression, found {t:?}"));
            }
        };
        Ok(Expr {
            kind,
            span: Span {
                start: span.start,
                end: self.prev_end(),
            },
        })
    }
}

/// Parses a kernel body. `base` is the body's byte offset in the source file, so spans point
/// into the original source.
pub fn parse_body(body: &str, base: usize) -> Result<Vec<Stmt>, ParseError> {
    parse_body_with_structs(body, base, &[])
}

/// Like [`parse_body`], with struct names declared elsewhere (the prelude) known as types.
pub fn parse_body_with_structs(
    body: &str,
    base: usize,
    structs: &[String],
) -> Result<Vec<Stmt>, ParseError> {
    let toks = lex(body, base)?;
    let mut p = P {
        toks,
        i: 0,
        structs: structs.to_vec(),
        _src: body,
    };
    let mut out = Vec::new();
    while !matches!(p.peek(), Tok::Eof) {
        out.push(p.stmt()?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(src: &str) -> Expr {
        match &parse_body(&format!("{src};"), 0).unwrap()[0].kind {
            StmtKind::Expr(e) => e.clone(),
            k => panic!("{k:?}"),
        }
    }

    fn show(e: &Expr) -> String {
        match &e.kind {
            ExprKind::Int(v, s) => format!("{v}{s}"),
            ExprKind::Float(v) => format!("{v}f"),
            ExprKind::Bool(b) => b.to_string(),
            ExprKind::Ident(n) => n.clone(),
            ExprKind::Unary(op, a) => format!("({op:?} {})", show(a)),
            ExprKind::Binary(op, a, b) => format!("({op:?} {} {})", show(a), show(b)),
            ExprKind::Ternary(c, a, b) => format!("(? {} {} {})", show(c), show(a), show(b)),
            ExprKind::Call(f, args) => format!(
                "{f}({})",
                args.iter().map(show).collect::<Vec<_>>().join(", ")
            ),
            ExprKind::Index(a, i) => format!("{}[{}]", show(a), show(i)),
            ExprKind::Field(a, f) => format!("{}.{f}", show(a)),
            ExprKind::Arrow(a, f) => format!("{}->{f}", show(a)),
            ExprKind::Cast(t, a) => format!(
                "(cast {}{} {})",
                t.base,
                "*".repeat(t.pointer_depth),
                show(a)
            ),
            ExprKind::PreIncDec(i, a) => {
                format!("(pre{} {})", if *i { "++" } else { "--" }, show(a))
            }
            ExprKind::PostIncDec(i, a) => {
                format!("(post{} {})", if *i { "++" } else { "--" }, show(a))
            }
        }
    }

    #[test]
    fn precedence() {
        assert_eq!(show(&e("a + b * c - d")), "(Sub (Add a (Mul b c)) d)");
        assert_eq!(
            show(&e("x >= w || y >= h && z")),
            "(Or (Ge x w) (And (Ge y h) z))"
        );
        assert_eq!(
            show(&e("b | (g << 8u) | 0xff000000u")),
            "(BitOr (BitOr b (Shl g 8u)) 4278190080u)"
        );
        assert_eq!(show(&e("-a * b")), "(Mul (Neg a) b)");
        assert_eq!(show(&e("a < b ? 1.0f : 2.5f")), "(? (Lt a b) 1f 2.5f)");
    }

    #[test]
    fn postfix_and_casts() {
        assert_eq!(
            show(&e("((unsigned int*)pixels)[idx]")),
            "(cast unsigned int* pixels)[idx]"
        );
        assert_eq!(show(&e("cam->grid.z")), "cam->grid.z");
        assert_eq!(
            show(&e("block_id().x * block_dim().x")),
            "(Mul block_id().x block_dim().x)"
        );
        assert_eq!(show(&e("(float)x / 2")), "(Div (cast float x) 2)");
        assert_eq!(show(&e("(a)")), "a");
    }

    #[test]
    fn statements() {
        let b = parse_body(
            "let x: u32 = 1u; unsigned int y = x; for (int i = 0; i < 5; ++i) { if (i == 2) continue; y += i; } \
             struct S { float4 a; uint4 g; }; let s: S* = (S*)p; shared i32 t[4]; while (y > 0u) { y >>= 1u; break; } return;",
            0,
        )
        .unwrap();
        let kinds: Vec<&str> = b
            .iter()
            .map(|s| match s.kind {
                StmtKind::Let { .. } => "let",
                StmtKind::For { .. } => "for",
                StmtKind::Struct { .. } => "struct",
                StmtKind::Shared { .. } => "shared",
                StmtKind::While { .. } => "while",
                StmtKind::Return(_) => "return",
                _ => "?",
            })
            .collect();
        assert_eq!(
            kinds,
            [
                "let", "let", "for", "struct", "let", "shared", "while", "return"
            ]
        );
    }

    /// Every example kernel in the repository parses.
    #[test]
    fn all_examples_parse() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples");
        let mut n = 0;
        let mut stack = vec![std::path::PathBuf::from(root)];
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|x| x == "neo") {
                    let src = std::fs::read_to_string(&p).unwrap();
                    let prog = crate::parse(&src).unwrap();
                    for k in &prog.kernels {
                        let base = k.span.start + src[k.span.start..].find('{').unwrap() + 1;
                        if let Err(e) = parse_body(&k.body, base) {
                            panic!("{}: {}: {e}", p.display(), k.name);
                        }
                        n += 1;
                    }
                }
            }
        }
        assert!(n >= 16, "only {n} kernels found");
    }
}
