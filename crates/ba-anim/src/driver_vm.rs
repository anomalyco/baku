//! Zero-Python Blender 5.3 driver expression compiler and flat bytecode VM.
//!
//! Expressions are compiled once into a flat `Vec<Op>` bytecode stream.
//! Scalar-only expressions (the vast majority of production rig drivers) run
//! on a stack-allocated `[f64; 64]` register stack with zero heap allocation
//! per evaluation. Expressions using tuples, lists, slicing, membership tests,
//! `sum`, `len`, or `noise.*` run on the value-stack interpreter over the same
//! compiled bytecode.

use crate::driver_noise::{self, NoiseBasis};
use std::fmt;

/// `ChannelDriver.expression` is `char[256]` in Blender DNA (255 bytes + NUL).
pub const MAX_EXPRESSION_BYTES: usize = 255;
const INLINE_STACK: usize = 64;

/// Error returned when compiling a driver expression.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileError {
    /// Syntax, unknown identifier, or wrong argument count.
    Syntax(String),
    /// Expression genuinely requires the Python runtime (`bpy`, imports,
    /// multi-statement code, etc.). Callers may warn and fall back to the
    /// stored `curval`.
    RequiresPython(String),
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax(msg) | Self::RequiresPython(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for CompileError {}

/// Error returned while evaluating a compiled driver expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalError {
    Math,
    Type,
    Index,
    Limit,
}

/// A compiled Blender 5.3 driver expression.
#[derive(Clone, Debug)]
pub struct CompiledExpr {
    ops: Vec<Op>,
    consts: Vec<f64>,
    self_paths: Vec<String>,
    scalar_only: bool,
    max_stack: usize,
}

impl CompiledExpr {
    /// Compile `expression` where `names[0]` is `"frame"` and `names[1..]` are
    /// the driver's variable names in order.
    pub fn compile(expression: &str, names: &[String]) -> Result<Self, CompileError> {
        Self::compile_with_options(expression, names, false, true)
    }

    /// Compile `expression` with optional `self` RNA-path capture (`use_self`).
    pub fn compile_with_self(
        expression: &str,
        names: &[String],
        allow_self: bool,
    ) -> Result<Self, CompileError> {
        Self::compile_with_options(expression, names, allow_self, true)
    }

    /// Compile `expression` with explicit `allow_self` and DNA length check.
    pub fn compile_with_options(
        expression: &str,
        names: &[String],
        allow_self: bool,
        enforce_dna_len: bool,
    ) -> Result<Self, CompileError> {
        if enforce_dna_len && expression.len() > MAX_EXPRESSION_BYTES {
            return Err(CompileError::Syntax(
                "expression exceeds length limit".into(),
            ));
        }
        let mut parser = Parser::new(expression, names, allow_self)?;
        let ast = parser.parse_expr()?;
        if !matches!(parser.token, Token::Eof) {
            if matches!(parser.token, Token::Semi) {
                return Err(CompileError::RequiresPython(
                    "multi-statement Python expressions are not supported".into(),
                ));
            }
            return Err(CompileError::Syntax("unexpected trailing tokens".into()));
        }
        let self_paths = parser.self_paths;
        let ast = fold_constants(ast);
        let mut compiler = Compiler {
            ops: Vec::with_capacity(16),
            consts: Vec::new(),
            scalar_only: true,
            depth: 0,
            max_depth: 0,
        };
        compiler.emit_expr(&ast);
        Ok(Self {
            ops: compiler.ops,
            consts: compiler.consts,
            self_paths,
            scalar_only: compiler.scalar_only,
            max_stack: compiler.max_depth.max(1),
        })
    }

    /// RNA paths referenced through `self` (relative to the driven owner struct).
    pub fn self_paths(&self) -> &[String] {
        &self.self_paths
    }

    /// Whether this expression executes on the zero-allocation scalar fast path.
    pub fn is_scalar_only(&self) -> bool {
        self.scalar_only
    }

    /// Number of bytecode instructions.
    pub fn op_count(&self) -> usize {
        self.ops.len()
    }

    /// Evaluate with `frame` and driver variable values `vars`.
    #[inline]
    pub fn eval(&self, frame: f64, vars: &[f64]) -> Result<f64, EvalError> {
        self.eval_with_self(frame, vars, &[])
    }

    /// Evaluate with `frame`, driver variable values `vars`, and resolved
    /// `self` property values matching [`Self::self_paths`].
    #[inline]
    pub fn eval_with_self(
        &self,
        frame: f64,
        vars: &[f64],
        self_vals: &[f64],
    ) -> Result<f64, EvalError> {
        if self.scalar_only {
            if self.max_stack <= INLINE_STACK {
                let mut stack = [0.0f64; INLINE_STACK];
                self.eval_scalar(frame, vars, self_vals, &mut stack)
            } else {
                let mut stack = vec![0.0f64; self.max_stack];
                self.eval_scalar(frame, vars, self_vals, &mut stack)
            }
        } else {
            self.eval_value(frame, vars, self_vals)
        }
    }

    /// Evaluate and convert to `f32`, returning `0.0` on math error or
    /// non-finite output (matching Blender's driver evaluator).
    #[inline]
    pub fn eval_f32(&self, frame: f64, vars: &[f64], self_vals: &[f64]) -> f32 {
        match self.eval_with_self(frame, vars, self_vals) {
            Ok(v) if v.is_finite() => v as f32,
            _ => 0.0,
        }
    }

    #[inline]
    fn eval_scalar(
        &self,
        frame: f64,
        vars: &[f64],
        self_vals: &[f64],
        stack: &mut [f64],
    ) -> Result<f64, EvalError> {
        let ops = self.ops.as_slice();
        let consts = self.consts.as_slice();
        let mut sp = 0usize;
        let mut pc = 0usize;
        while pc < ops.len() {
            let op = ops[pc];
            pc += 1;
            match op {
                Op::Const(i) => {
                    stack[sp] = consts[i as usize];
                    sp += 1;
                }
                Op::ConstZero => {
                    stack[sp] = 0.0;
                    sp += 1;
                }
                Op::ConstOne => {
                    stack[sp] = 1.0;
                    sp += 1;
                }
                Op::LoadFrame => {
                    stack[sp] = frame;
                    sp += 1;
                }
                Op::LoadVar(i) => {
                    stack[sp] = vars.get(i as usize).copied().unwrap_or(0.0);
                    sp += 1;
                }
                Op::LoadSelf(i) => {
                    stack[sp] = self_vals.get(i as usize).copied().unwrap_or(0.0);
                    sp += 1;
                }
                Op::Tuck => {
                    let b = stack[sp - 1];
                    let a = stack[sp - 2];
                    stack[sp - 2] = b;
                    stack[sp - 1] = a;
                    stack[sp] = b;
                    sp += 1;
                }
                Op::Pop => {
                    sp -= 1;
                }
                Op::Neg => {
                    let v = stack[sp - 1];
                    stack[sp - 1] = finish1(-v, v)?;
                }
                Op::BitNot => {
                    let v = stack[sp - 1];
                    if !v.is_finite() {
                        return Err(EvalError::Math);
                    }
                    stack[sp - 1] = (!(v.trunc() as i64)) as f64;
                }
                Op::Not => {
                    stack[sp - 1] = if stack[sp - 1] == 0.0 { 1.0 } else { 0.0 };
                }
                Op::Bin(bop) => {
                    sp -= 1;
                    let b = stack[sp];
                    let a = stack[sp - 1];
                    stack[sp - 1] = eval_bin(bop, a, b)?;
                }
                Op::Cmp(cop) => {
                    sp -= 1;
                    let b = stack[sp];
                    let a = stack[sp - 1];
                    stack[sp - 1] = if eval_cmp_num(cop, a, b) { 1.0 } else { 0.0 };
                }
                Op::Jump(target) => {
                    pc = target as usize;
                }
                Op::JumpIfFalsePop(target) => {
                    sp -= 1;
                    if stack[sp] == 0.0 {
                        pc = target as usize;
                    }
                }
                Op::JumpIfFalseKeep(target) => {
                    if stack[sp - 1] == 0.0 {
                        pc = target as usize;
                    } else {
                        sp -= 1;
                    }
                }
                Op::JumpIfTrueKeep(target) => {
                    if stack[sp - 1] != 0.0 {
                        pc = target as usize;
                    } else {
                        sp -= 1;
                    }
                }
                Op::Func1(f) => {
                    stack[sp - 1] = eval_func1(f, stack[sp - 1])?;
                }
                Op::Func2(f) => {
                    sp -= 1;
                    let b = stack[sp];
                    let a = stack[sp - 1];
                    stack[sp - 1] = eval_func2(f, a, b)?;
                }
                Op::Func3(f) => {
                    sp -= 2;
                    let c = stack[sp + 1];
                    let b = stack[sp];
                    let a = stack[sp - 1];
                    stack[sp - 1] = eval_func3(f, a, b, c)?;
                }
                Op::Min(n) => {
                    let n = n as usize;
                    let base = sp - n;
                    let mut best = stack[base];
                    for &v in &stack[base + 1..sp] {
                        if best > v {
                            best = v;
                        }
                    }
                    stack[base] = best;
                    sp = base + 1;
                }
                Op::Max(n) => {
                    let n = n as usize;
                    let base = sp - n;
                    let mut best = stack[base];
                    for &v in &stack[base + 1..sp] {
                        if best < v {
                            best = v;
                        }
                    }
                    stack[base] = best;
                    sp = base + 1;
                }
                Op::Hypot(n) => {
                    let n = n as usize;
                    let base = sp - n;
                    let mut sum = 0.0f64;
                    let mut has_inf = false;
                    let mut has_nan = false;
                    for &v in &stack[base..sp] {
                        if v.is_infinite() {
                            has_inf = true;
                        } else if v.is_nan() {
                            has_nan = true;
                        } else {
                            sum += v * v;
                        }
                    }
                    stack[base] = if has_inf {
                        f64::INFINITY
                    } else if has_nan {
                        f64::NAN
                    } else {
                        sum.sqrt()
                    };
                    sp = base + 1;
                }
                Op::NoiseRandom => {
                    stack[sp] = driver_noise::random();
                    sp += 1;
                }
                Op::BuildSeq(_)
                | Op::Index
                | Op::Slice(_)
                | Op::Attr(_)
                | Op::In(_)
                | Op::Sum(_)
                | Op::Len
                | Op::Noise1(_)
                | Op::NoiseTurb(_)
                | Op::NoiseFractal(_) => return Err(EvalError::Type),
            }
        }
        if sp == 1 {
            Ok(stack[0])
        } else {
            Err(EvalError::Limit)
        }
    }

    fn eval_value(&self, frame: f64, vars: &[f64], self_vals: &[f64]) -> Result<f64, EvalError> {
        let mut stack: Vec<Val> = Vec::with_capacity(self.max_stack);
        let ops = self.ops.as_slice();
        let consts = self.consts.as_slice();
        let mut pc = 0usize;
        while pc < ops.len() {
            let op = ops[pc];
            pc += 1;
            match op {
                Op::Const(i) => stack.push(Val::Num(consts[i as usize])),
                Op::ConstZero => stack.push(Val::Num(0.0)),
                Op::ConstOne => stack.push(Val::Num(1.0)),
                Op::LoadFrame => stack.push(Val::Num(frame)),
                Op::LoadVar(i) => {
                    stack.push(Val::Num(vars.get(i as usize).copied().unwrap_or(0.0)))
                }
                Op::LoadSelf(i) => {
                    stack.push(Val::Num(self_vals.get(i as usize).copied().unwrap_or(0.0)));
                }
                Op::Tuck => {
                    let b = stack.pop().ok_or(EvalError::Limit)?;
                    let a = stack.pop().ok_or(EvalError::Limit)?;
                    stack.push(b.clone());
                    stack.push(a);
                    stack.push(b);
                }
                Op::Pop => {
                    stack.pop().ok_or(EvalError::Limit)?;
                }
                Op::Neg => {
                    let v = pop_num(&mut stack)?;
                    stack.push(Val::Num(finish1(-v, v)?));
                }
                Op::BitNot => {
                    let v = pop_num(&mut stack)?;
                    if !v.is_finite() {
                        return Err(EvalError::Math);
                    }
                    stack.push(Val::Num((!(v.trunc() as i64)) as f64));
                }
                Op::Not => {
                    let v = stack.pop().ok_or(EvalError::Limit)?;
                    stack.push(Val::Num(if v.is_truthy() { 0.0 } else { 1.0 }));
                }
                Op::Bin(bop) => {
                    let b = stack.pop().ok_or(EvalError::Limit)?;
                    let a = stack.pop().ok_or(EvalError::Limit)?;
                    match (bop, a, b) {
                        (BinOp::Add, Val::Seq(mut x), Val::Seq(y)) => {
                            x.extend(y);
                            stack.push(Val::Seq(x));
                        }
                        (_, Val::Num(x), Val::Num(y)) => stack.push(Val::Num(eval_bin(bop, x, y)?)),
                        _ => return Err(EvalError::Type),
                    }
                }
                Op::Cmp(cop) => {
                    let b = stack.pop().ok_or(EvalError::Limit)?;
                    let a = stack.pop().ok_or(EvalError::Limit)?;
                    let ok = match (a, b) {
                        (Val::Num(x), Val::Num(y)) => eval_cmp_num(cop, x, y),
                        (Val::Seq(x), Val::Seq(y)) => match cop {
                            CmpOp::Eq => x == y,
                            CmpOp::Ne => x != y,
                            CmpOp::Lt => x < y,
                            CmpOp::Le => x <= y,
                            CmpOp::Gt => x > y,
                            CmpOp::Ge => x >= y,
                        },
                        _ => match cop {
                            CmpOp::Eq => false,
                            CmpOp::Ne => true,
                            _ => return Err(EvalError::Type),
                        },
                    };
                    stack.push(Val::Num(if ok { 1.0 } else { 0.0 }));
                }
                Op::Jump(target) => pc = target as usize,
                Op::JumpIfFalsePop(target) => {
                    let v = stack.pop().ok_or(EvalError::Limit)?;
                    if !v.is_truthy() {
                        pc = target as usize;
                    }
                }
                Op::JumpIfFalseKeep(target) => {
                    let truthy = stack.last().ok_or(EvalError::Limit)?.is_truthy();
                    if !truthy {
                        pc = target as usize;
                    } else {
                        stack.pop();
                    }
                }
                Op::JumpIfTrueKeep(target) => {
                    let truthy = stack.last().ok_or(EvalError::Limit)?.is_truthy();
                    if truthy {
                        pc = target as usize;
                    } else {
                        stack.pop();
                    }
                }
                Op::Func1(f) => {
                    if matches!(f, Func1::Bool) {
                        let v = stack.pop().ok_or(EvalError::Limit)?;
                        stack.push(Val::Num(if v.is_truthy() { 1.0 } else { 0.0 }));
                    } else {
                        let a = pop_num(&mut stack)?;
                        stack.push(Val::Num(eval_func1(f, a)?));
                    }
                }
                Op::Func2(f) => {
                    let b = pop_num(&mut stack)?;
                    let a = pop_num(&mut stack)?;
                    stack.push(Val::Num(eval_func2(f, a, b)?));
                }
                Op::Func3(f) => {
                    let c = pop_num(&mut stack)?;
                    let b = pop_num(&mut stack)?;
                    let a = pop_num(&mut stack)?;
                    stack.push(Val::Num(eval_func3(f, a, b, c)?));
                }
                Op::Min(n) | Op::Max(n) => {
                    let is_max = matches!(op, Op::Max(_));
                    let n = n as usize;
                    if n == 1 {
                        match stack.pop().ok_or(EvalError::Limit)? {
                            Val::Seq(items) => {
                                let mut it = items.into_iter();
                                let mut best = it.next().ok_or(EvalError::Math)?;
                                for v in it {
                                    if (is_max && best < v) || (!is_max && best > v) {
                                        best = v;
                                    }
                                }
                                stack.push(Val::Num(best));
                            }
                            Val::Num(v) => stack.push(Val::Num(v)),
                        }
                    } else {
                        let base = stack.len().checked_sub(n).ok_or(EvalError::Limit)?;
                        let mut best = stack[base].as_num()?;
                        for item in &stack[base + 1..] {
                            let v = item.as_num()?;
                            if (is_max && best < v) || (!is_max && best > v) {
                                best = v;
                            }
                        }
                        stack.truncate(base);
                        stack.push(Val::Num(best));
                    }
                }
                Op::Hypot(n) => {
                    let n = n as usize;
                    let base = stack.len().checked_sub(n).ok_or(EvalError::Limit)?;
                    let mut sum = 0.0f64;
                    let mut has_inf = false;
                    let mut has_nan = false;
                    for item in &stack[base..] {
                        let v = item.as_num()?;
                        if v.is_infinite() {
                            has_inf = true;
                        } else if v.is_nan() {
                            has_nan = true;
                        } else {
                            sum += v * v;
                        }
                    }
                    stack.truncate(base);
                    let out = if has_inf {
                        f64::INFINITY
                    } else if has_nan {
                        f64::NAN
                    } else {
                        sum.sqrt()
                    };
                    stack.push(Val::Num(out));
                }
                Op::BuildSeq(n) => {
                    let n = n as usize;
                    let base = stack.len().checked_sub(n).ok_or(EvalError::Limit)?;
                    let mut items = Vec::with_capacity(n);
                    for item in stack.drain(base..) {
                        items.push(item.as_num()?);
                    }
                    stack.push(Val::Seq(items));
                }
                Op::Index => {
                    let idx_f = pop_num(&mut stack)?;
                    let seq = pop_seq(&mut stack)?;
                    if !idx_f.is_finite() {
                        return Err(EvalError::Index);
                    }
                    let mut idx = idx_f.trunc() as isize;
                    let len = seq.len() as isize;
                    if idx < 0 {
                        idx += len;
                    }
                    if idx < 0 || idx >= len {
                        return Err(EvalError::Index);
                    }
                    stack.push(Val::Num(seq[idx as usize]));
                }
                Op::Slice(mask) => {
                    let step = if mask & 4 != 0 {
                        Some(pop_num(&mut stack)?.trunc() as isize)
                    } else {
                        None
                    };
                    let stop = if mask & 2 != 0 {
                        Some(pop_num(&mut stack)?.trunc() as isize)
                    } else {
                        None
                    };
                    let start = if mask & 1 != 0 {
                        Some(pop_num(&mut stack)?.trunc() as isize)
                    } else {
                        None
                    };
                    let seq = pop_seq(&mut stack)?;
                    let step = step.unwrap_or(1);
                    if step == 0 {
                        return Err(EvalError::Math);
                    }
                    let len = seq.len() as isize;
                    let mut out = Vec::new();
                    if step > 0 {
                        let mut i = match start {
                            Some(s) if s < 0 => (s + len).max(0),
                            Some(s) => s.min(len),
                            None => 0,
                        };
                        let end = match stop {
                            Some(s) if s < 0 => (s + len).max(0),
                            Some(s) => s.min(len),
                            None => len,
                        };
                        while i < end {
                            out.push(seq[i as usize]);
                            i += step;
                        }
                    } else {
                        let mut i = match start {
                            Some(s) if s < 0 => (s + len).max(-1),
                            Some(s) => s.min(len - 1),
                            None => len - 1,
                        };
                        let end = match stop {
                            Some(s) if s < 0 => (s + len).max(-1),
                            Some(s) => s.min(len - 1),
                            None => -1,
                        };
                        while i > end {
                            out.push(seq[i as usize]);
                            i += step;
                        }
                    }
                    stack.push(Val::Seq(out));
                }
                Op::Attr(idx) => {
                    let seq = pop_seq(&mut stack)?;
                    let v = *seq.get(idx as usize).ok_or(EvalError::Index)?;
                    stack.push(Val::Num(v));
                }
                Op::In(negated) => {
                    let seq = pop_seq(&mut stack)?;
                    let needle = pop_num(&mut stack)?;
                    let found = seq.contains(&needle);
                    let ok = if negated { !found } else { found };
                    stack.push(Val::Num(if ok { 1.0 } else { 0.0 }));
                }
                Op::Sum(has_start) => {
                    let start = if has_start { pop_num(&mut stack)? } else { 0.0 };
                    let seq = pop_seq(&mut stack)?;
                    let mut acc = start;
                    for v in seq {
                        acc = finish2(acc + v, acc, v)?;
                    }
                    stack.push(Val::Num(acc));
                }
                Op::Len => {
                    let seq = pop_seq(&mut stack)?;
                    stack.push(Val::Num(seq.len() as f64));
                }
                Op::NoiseRandom => stack.push(Val::Num(driver_noise::random())),
                Op::Noise1(basis) => {
                    let v = pop_vec3(&mut stack)?;
                    stack.push(Val::Num(driver_noise::noise(v, basis)));
                }
                Op::NoiseTurb(basis) => {
                    let freq = pop_num(&mut stack)? as f32;
                    let amp = pop_num(&mut stack)? as f32;
                    let hard = pop_num(&mut stack)? != 0.0;
                    let oct = pop_num(&mut stack)?.trunc() as i32;
                    let v = pop_vec3(&mut stack)?;
                    stack.push(Val::Num(driver_noise::turbulence(
                        v, oct, hard, basis, amp, freq,
                    )));
                }
                Op::NoiseFractal(basis) => {
                    let oct = pop_num(&mut stack)? as f32;
                    let lac = pop_num(&mut stack)? as f32;
                    let h = pop_num(&mut stack)? as f32;
                    let v = pop_vec3(&mut stack)?;
                    stack.push(Val::Num(driver_noise::fractal(v, h, lac, oct, basis)));
                }
            }
        }
        if stack.len() == 1 {
            stack[0].as_num()
        } else {
            Err(EvalError::Limit)
        }
    }
}

#[derive(Clone, Debug)]
enum Val {
    Num(f64),
    Seq(Vec<f64>),
}

impl Val {
    #[inline]
    fn is_truthy(&self) -> bool {
        match self {
            Self::Num(v) => *v != 0.0,
            Self::Seq(s) => !s.is_empty(),
        }
    }

    #[inline]
    fn as_num(&self) -> Result<f64, EvalError> {
        match self {
            Self::Num(v) => Ok(*v),
            Self::Seq(_) => Err(EvalError::Type),
        }
    }
}

fn pop_num(stack: &mut Vec<Val>) -> Result<f64, EvalError> {
    stack.pop().ok_or(EvalError::Limit)?.as_num()
}

fn pop_seq(stack: &mut Vec<Val>) -> Result<Vec<f64>, EvalError> {
    match stack.pop().ok_or(EvalError::Limit)? {
        Val::Seq(s) => Ok(s),
        Val::Num(_) => Err(EvalError::Type),
    }
}

fn pop_vec3(stack: &mut Vec<Val>) -> Result<[f32; 3], EvalError> {
    let s = pop_seq(stack)?;
    if s.len() != 3 {
        return Err(EvalError::Type);
    }
    Ok([s[0] as f32, s[1] as f32, s[2] as f32])
}

#[derive(Clone, Copy, Debug)]
enum Op {
    Const(u32),
    ConstZero,
    ConstOne,
    LoadFrame,
    LoadVar(u32),
    LoadSelf(u32),
    Tuck,
    Pop,
    Neg,
    BitNot,
    Not,
    Bin(BinOp),
    Cmp(CmpOp),
    Jump(u32),
    JumpIfFalsePop(u32),
    JumpIfFalseKeep(u32),
    JumpIfTrueKeep(u32),
    Func1(Func1),
    Func2(Func2),
    Func3(Func3),
    Min(u16),
    Max(u16),
    Hypot(u16),
    BuildSeq(u16),
    Index,
    Slice(u8),
    Attr(u8),
    In(bool),
    Sum(bool),
    Len,
    NoiseRandom,
    Noise1(NoiseBasis),
    NoiseTurb(NoiseBasis),
    NoiseFractal(NoiseBasis),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChainCmp {
    Ord(CmpOp),
    In,
    NotIn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Func1 {
    Radians,
    Degrees,
    Abs,
    Floor,
    Ceil,
    Trunc,
    Round,
    Float,
    Bool,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
    Exp,
    Exp2,
    Expm1,
    Log,
    Log2,
    Log10,
    Log1p,
    Sqrt,
    Cbrt,
    Clamp01,
    IsFinite,
    IsInf,
    IsNan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Func2 {
    Atan2,
    LogBase,
    Pow,
    Fmod,
    Remainder,
    Copysign,
    RoundN,
    ClampMin,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Func3 {
    Lerp,
    Clamp,
    Smoothstep,
}

#[inline]
fn finish1(result: f64, a: f64) -> Result<f64, EvalError> {
    if result.is_nan() && !a.is_nan() {
        Err(EvalError::Math)
    } else {
        Ok(result)
    }
}

#[inline]
fn finish2(result: f64, a: f64, b: f64) -> Result<f64, EvalError> {
    if result.is_nan() && !a.is_nan() && !b.is_nan() {
        Err(EvalError::Math)
    } else {
        Ok(result)
    }
}

#[inline]
fn eval_cmp_num(op: CmpOp, a: f64, b: f64) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

#[inline]
fn eval_bin(op: BinOp, a: f64, b: f64) -> Result<f64, EvalError> {
    match op {
        BinOp::Add => finish2(a + b, a, b),
        BinOp::Sub => finish2(a - b, a, b),
        BinOp::Mul => finish2(a * b, a, b),
        BinOp::Div => {
            if b == 0.0 && !a.is_nan() {
                return Err(EvalError::Math);
            }
            finish2(a / b, a, b)
        }
        BinOp::FloorDiv => {
            if b == 0.0 && !a.is_nan() {
                return Err(EvalError::Math);
            }
            if a.is_nan() || b.is_nan() {
                return Ok(f64::NAN);
            }
            let r = a % b;
            let mut q = (a - r) / b;
            if r != 0.0 && ((r < 0.0) != (b < 0.0)) {
                q -= 1.0;
            }
            if q == 0.0 {
                q = 0.0f64.copysign(a / b);
            } else {
                q = q.floor();
            }
            finish2(q, a, b)
        }
        BinOp::Mod => {
            if b == 0.0 && !a.is_nan() {
                return Err(EvalError::Math);
            }
            if a.is_nan() || b.is_nan() {
                return Ok(f64::NAN);
            }
            let mut r = a % b;
            if r != 0.0 && ((r < 0.0) != (b < 0.0)) {
                r += b;
            } else if r == 0.0 {
                r = 0.0f64.copysign(b);
            }
            finish2(r, a, b)
        }
        BinOp::Pow => {
            if a == 0.0 && b < 0.0 {
                return Err(EvalError::Math);
            }
            finish2(a.powf(b), a, b)
        }
        BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr => {
            if !a.is_finite() || !b.is_finite() {
                return Err(EvalError::Math);
            }
            let (ia, ib) = (a.trunc() as i64, b.trunc() as i64);
            let out = match op {
                BinOp::BitAnd => ia & ib,
                BinOp::BitOr => ia | ib,
                BinOp::BitXor => ia ^ ib,
                BinOp::Shl => {
                    if ib < 0 {
                        return Err(EvalError::Math);
                    }
                    ia.checked_shl(ib as u32).unwrap_or(0)
                }
                BinOp::Shr => {
                    if ib < 0 {
                        return Err(EvalError::Math);
                    }
                    if ib >= 64 {
                        if ia < 0 { -1 } else { 0 }
                    } else {
                        ia >> (ib as u32)
                    }
                }
                _ => unreachable!(),
            };
            Ok(out as f64)
        }
    }
}

#[inline]
fn clamp_value(value: f64, min: f64, max: f64) -> f64 {
    if value < min {
        min
    } else if value > max {
        max
    } else {
        value
    }
}

#[inline]
fn eval_func1(f: Func1, a: f64) -> Result<f64, EvalError> {
    match f {
        Func1::Radians => finish1(a * std::f64::consts::PI / 180.0, a),
        Func1::Degrees => finish1(a * 180.0 / std::f64::consts::PI, a),
        Func1::Abs => finish1(a.abs(), a),
        Func1::Floor => finish1(a.floor(), a),
        Func1::Ceil => finish1(a.ceil(), a),
        Func1::Trunc => finish1(a.trunc(), a),
        Func1::Round => finish1(a.round(), a),
        Func1::Float => Ok(a),
        Func1::Bool => Ok(if a != 0.0 { 1.0 } else { 0.0 }),
        Func1::Sin => finish1(a.sin(), a),
        Func1::Cos => finish1(a.cos(), a),
        Func1::Tan => finish1(a.tan(), a),
        Func1::Asin => finish1(a.asin(), a),
        Func1::Acos => finish1(a.acos(), a),
        Func1::Atan => finish1(a.atan(), a),
        Func1::Sinh => finish1(a.sinh(), a),
        Func1::Cosh => finish1(a.cosh(), a),
        Func1::Tanh => finish1(a.tanh(), a),
        Func1::Asinh => finish1(a.asinh(), a),
        Func1::Acosh => {
            if a < 1.0 {
                return Err(EvalError::Math);
            }
            finish1(a.acosh(), a)
        }
        Func1::Atanh => {
            if !(-1.0 < a && a < 1.0) && !a.is_nan() {
                return Err(EvalError::Math);
            }
            finish1(a.atanh(), a)
        }
        Func1::Exp => finish1(a.exp(), a),
        Func1::Exp2 => finish1(a.exp2(), a),
        Func1::Expm1 => finish1(a.exp_m1(), a),
        Func1::Log => {
            if a <= 0.0 {
                return Err(EvalError::Math);
            }
            finish1(a.ln(), a)
        }
        Func1::Log2 => {
            if a <= 0.0 {
                return Err(EvalError::Math);
            }
            finish1(a.log2(), a)
        }
        Func1::Log10 => {
            if a <= 0.0 {
                return Err(EvalError::Math);
            }
            finish1(a.log10(), a)
        }
        Func1::Log1p => {
            if a <= -1.0 {
                return Err(EvalError::Math);
            }
            finish1(a.ln_1p(), a)
        }
        Func1::Sqrt => {
            if a < 0.0 {
                return Err(EvalError::Math);
            }
            finish1(a.sqrt(), a)
        }
        Func1::Cbrt => finish1(a.cbrt(), a),
        Func1::Clamp01 => Ok(clamp_value(a, 0.0, 1.0)),
        Func1::IsFinite => Ok(if a.is_finite() { 1.0 } else { 0.0 }),
        Func1::IsInf => Ok(if a.is_infinite() { 1.0 } else { 0.0 }),
        Func1::IsNan => Ok(if a.is_nan() { 1.0 } else { 0.0 }),
    }
}

#[inline]
fn eval_func2(f: Func2, a: f64, b: f64) -> Result<f64, EvalError> {
    match f {
        Func2::Atan2 => finish2(a.atan2(b), a, b),
        Func2::LogBase => {
            if a <= 0.0 || b <= 0.0 {
                return Err(EvalError::Math);
            }
            let la = a.ln();
            let lb = b.ln();
            if lb == 0.0 {
                return Err(EvalError::Math);
            }
            finish2(la / lb, a, b)
        }
        Func2::Pow => {
            if a == 0.0 && b < 0.0 {
                return Err(EvalError::Math);
            }
            finish2(a.powf(b), a, b)
        }
        Func2::Fmod => {
            if !a.is_nan() && !b.is_nan() {
                if b == 0.0 || a.is_infinite() {
                    return Err(EvalError::Math);
                }
                if b.is_infinite() {
                    return Ok(a);
                }
            }
            finish2(a % b, a, b)
        }
        Func2::Remainder => {
            if !a.is_nan() && !b.is_nan() && (b == 0.0 || a.is_infinite()) {
                return Err(EvalError::Math);
            }
            if b.is_infinite() {
                return Ok(a);
            }
            let n = (a / b).round_ties_even();
            finish2(a - n * b, a, b)
        }
        Func2::Copysign => Ok(a.copysign(b)),
        Func2::RoundN => {
            if !b.is_finite() {
                return Err(EvalError::Math);
            }
            let digits = b.trunc() as i32;
            let factor = 10.0f64.powi(digits);
            if !factor.is_finite() || factor == 0.0 {
                return Ok(if digits > 0 { a } else { 0.0 });
            }
            finish2((a * factor).round_ties_even() / factor, a, b)
        }
        Func2::ClampMin => Ok(clamp_value(a, b, 1.0)),
    }
}

#[inline]
fn eval_func3(f: Func3, a: f64, b: f64, c: f64) -> Result<f64, EvalError> {
    match f {
        Func3::Lerp => {
            let r = a * (1.0 - c) + b * c;
            if r.is_nan() && !a.is_nan() && !b.is_nan() && !c.is_nan() {
                Err(EvalError::Math)
            } else {
                Ok(r)
            }
        }
        Func3::Clamp => Ok(clamp_value(a, b, c)),
        Func3::Smoothstep => {
            let denom = b - a;
            if denom == 0.0 && !(c - a).is_nan() {
                return Err(EvalError::Math);
            }
            let t = clamp_value((c - a) / denom, 0.0, 1.0);
            let r = t * t * (3.0 - 2.0 * t);
            if r.is_nan() && !a.is_nan() && !b.is_nan() && !c.is_nan() {
                Err(EvalError::Math)
            } else {
                Ok(r)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// AST & constant folding

enum Ast {
    Const(f64),
    Frame,
    Var(u32),
    SelfSlot(u32),
    Neg(Box<Ast>),
    BitNot(Box<Ast>),
    Not(Box<Ast>),
    Bin(BinOp, Box<Ast>, Box<Ast>),
    Compare(Vec<ChainCmp>, Vec<Ast>),
    And(Box<Ast>, Box<Ast>),
    Or(Box<Ast>, Box<Ast>),
    Cond {
        cond: Box<Ast>,
        then_e: Box<Ast>,
        else_e: Box<Ast>,
    },
    Func1(Func1, Box<Ast>),
    Func2(Func2, Box<Ast>, Box<Ast>),
    Func3(Func3, Box<Ast>, Box<Ast>, Box<Ast>),
    Min(Vec<Ast>),
    Max(Vec<Ast>),
    Hypot(Vec<Ast>),
    Seq(Vec<Ast>),
    Index(Box<Ast>, Box<Ast>),
    Slice {
        target: Box<Ast>,
        start: Option<Box<Ast>>,
        stop: Option<Box<Ast>>,
        step: Option<Box<Ast>>,
    },
    Attr(Box<Ast>, u8),
    Sum(Box<Ast>, Option<Box<Ast>>),
    Len(Box<Ast>),
    NoiseRandom,
    Noise1(NoiseBasis, Box<Ast>),
    NoiseTurb {
        basis: NoiseBasis,
        pos: Box<Ast>,
        oct: Box<Ast>,
        hard: Box<Ast>,
        amp: Box<Ast>,
        freq: Box<Ast>,
    },
    NoiseFractal {
        basis: NoiseBasis,
        pos: Box<Ast>,
        h: Box<Ast>,
        lac: Box<Ast>,
        oct: Box<Ast>,
    },
}

fn fold_constants(ast: Ast) -> Ast {
    match ast {
        Ast::Neg(a) => {
            let a = fold_constants(*a);
            if let Ast::Const(v) = a
                && let Ok(r) = finish1(-v, v)
            {
                return Ast::Const(r);
            }
            Ast::Neg(Box::new(a))
        }
        Ast::BitNot(a) => {
            let a = fold_constants(*a);
            if let Ast::Const(v) = a
                && v.is_finite()
            {
                return Ast::Const((!(v.trunc() as i64)) as f64);
            }
            Ast::BitNot(Box::new(a))
        }
        Ast::Not(a) => {
            let a = fold_constants(*a);
            if let Ast::Const(v) = a {
                return Ast::Const(if v == 0.0 { 1.0 } else { 0.0 });
            }
            Ast::Not(Box::new(a))
        }
        Ast::Bin(op, a, b) => {
            let a = fold_constants(*a);
            let b = fold_constants(*b);
            if let (Ast::Const(x), Ast::Const(y)) = (&a, &b)
                && let Ok(r) = eval_bin(op, *x, *y)
            {
                return Ast::Const(r);
            }
            Ast::Bin(op, Box::new(a), Box::new(b))
        }
        Ast::Func1(f, a) => {
            let a = fold_constants(*a);
            if let Ast::Const(x) = a
                && let Ok(r) = eval_func1(f, x)
            {
                return Ast::Const(r);
            }
            Ast::Func1(f, Box::new(a))
        }
        Ast::Func2(f, a, b) => {
            let a = fold_constants(*a);
            let b = fold_constants(*b);
            if let (Ast::Const(x), Ast::Const(y)) = (&a, &b)
                && let Ok(r) = eval_func2(f, *x, *y)
            {
                return Ast::Const(r);
            }
            Ast::Func2(f, Box::new(a), Box::new(b))
        }
        Ast::Func3(f, a, b, c) => {
            let a = fold_constants(*a);
            let b = fold_constants(*b);
            let c = fold_constants(*c);
            if let (Ast::Const(x), Ast::Const(y), Ast::Const(z)) = (&a, &b, &c)
                && let Ok(r) = eval_func3(f, *x, *y, *z)
            {
                return Ast::Const(r);
            }
            Ast::Func3(f, Box::new(a), Box::new(b), Box::new(c))
        }
        Ast::Cond {
            cond,
            then_e,
            else_e,
        } => {
            let cond = fold_constants(*cond);
            let then_e = fold_constants(*then_e);
            let else_e = fold_constants(*else_e);
            if let Ast::Const(c) = cond {
                return if c != 0.0 { then_e } else { else_e };
            }
            Ast::Cond {
                cond: Box::new(cond),
                then_e: Box::new(then_e),
                else_e: Box::new(else_e),
            }
        }
        Ast::And(a, b) => Ast::And(Box::new(fold_constants(*a)), Box::new(fold_constants(*b))),
        Ast::Or(a, b) => Ast::Or(Box::new(fold_constants(*a)), Box::new(fold_constants(*b))),
        Ast::Compare(ops, vals) => {
            Ast::Compare(ops, vals.into_iter().map(fold_constants).collect())
        }
        Ast::Min(vals) => Ast::Min(vals.into_iter().map(fold_constants).collect()),
        Ast::Max(vals) => Ast::Max(vals.into_iter().map(fold_constants).collect()),
        Ast::Hypot(vals) => Ast::Hypot(vals.into_iter().map(fold_constants).collect()),
        Ast::Seq(vals) => Ast::Seq(vals.into_iter().map(fold_constants).collect()),
        Ast::Index(a, b) => Ast::Index(Box::new(fold_constants(*a)), Box::new(fold_constants(*b))),
        Ast::Slice {
            target,
            start,
            stop,
            step,
        } => Ast::Slice {
            target: Box::new(fold_constants(*target)),
            start: start.map(|e| Box::new(fold_constants(*e))),
            stop: stop.map(|e| Box::new(fold_constants(*e))),
            step: step.map(|e| Box::new(fold_constants(*e))),
        },
        Ast::Attr(a, i) => Ast::Attr(Box::new(fold_constants(*a)), i),
        Ast::Sum(a, s) => Ast::Sum(
            Box::new(fold_constants(*a)),
            s.map(|e| Box::new(fold_constants(*e))),
        ),
        Ast::Len(a) => Ast::Len(Box::new(fold_constants(*a))),
        other => other,
    }
}

// ---------------------------------------------------------------------------
// Bytecode emitter

struct Compiler {
    ops: Vec<Op>,
    consts: Vec<f64>,
    scalar_only: bool,
    depth: usize,
    max_depth: usize,
}

impl Compiler {
    fn push_depth(&mut self, n: usize) {
        self.depth += n;
        if self.depth > self.max_depth {
            self.max_depth = self.depth;
        }
    }

    fn emit(&mut self, op: Op) -> usize {
        let idx = self.ops.len();
        self.ops.push(op);
        idx
    }

    fn patch_jump(&mut self, at: usize, target: usize) {
        let t = target as u32;
        match &mut self.ops[at] {
            Op::Jump(d)
            | Op::JumpIfFalsePop(d)
            | Op::JumpIfFalseKeep(d)
            | Op::JumpIfTrueKeep(d) => *d = t,
            _ => unreachable!(),
        }
    }

    fn emit_const(&mut self, v: f64) {
        if v.to_bits() == 0.0f64.to_bits() {
            self.emit(Op::ConstZero);
        } else if v.to_bits() == 1.0f64.to_bits() {
            self.emit(Op::ConstOne);
        } else {
            let bits = v.to_bits();
            let idx = self
                .consts
                .iter()
                .position(|c| c.to_bits() == bits)
                .unwrap_or_else(|| {
                    let i = self.consts.len();
                    self.consts.push(v);
                    i
                });
            self.emit(Op::Const(idx as u32));
        }
        self.push_depth(1);
    }

    fn emit_cmp_op(&mut self, op: ChainCmp) {
        match op {
            ChainCmp::Ord(c) => {
                self.emit(Op::Cmp(c));
            }
            ChainCmp::In => {
                self.scalar_only = false;
                self.emit(Op::In(false));
            }
            ChainCmp::NotIn => {
                self.scalar_only = false;
                self.emit(Op::In(true));
            }
        }
        self.depth -= 1;
    }

    fn emit_expr(&mut self, ast: &Ast) {
        match ast {
            Ast::Const(v) => self.emit_const(*v),
            Ast::Frame => {
                self.emit(Op::LoadFrame);
                self.push_depth(1);
            }
            Ast::Var(i) => {
                self.emit(Op::LoadVar(*i));
                self.push_depth(1);
            }
            Ast::SelfSlot(i) => {
                self.emit(Op::LoadSelf(*i));
                self.push_depth(1);
            }
            Ast::Neg(a) => {
                self.emit_expr(a);
                self.emit(Op::Neg);
            }
            Ast::BitNot(a) => {
                self.emit_expr(a);
                self.emit(Op::BitNot);
            }
            Ast::Not(a) => {
                self.emit_expr(a);
                self.emit(Op::Not);
            }
            Ast::Bin(op, a, b) => {
                self.emit_expr(a);
                self.emit_expr(b);
                self.emit(Op::Bin(*op));
                self.depth -= 1;
            }
            Ast::Compare(ops, vals) => {
                if ops.len() == 1 {
                    self.emit_expr(&vals[0]);
                    self.emit_expr(&vals[1]);
                    self.emit_cmp_op(ops[0]);
                    return;
                }
                // Short-circuiting chained comparison: a op0 b op1 c ...
                // Stack invariant before each step: [left]
                let base_depth = self.depth;
                self.emit_expr(&vals[0]);
                let mut fail_jumps = Vec::with_capacity(ops.len() - 1);
                for (i, &op) in ops.iter().enumerate() {
                    let is_last = i + 1 == ops.len();
                    self.emit_expr(&vals[i + 1]); // [left, right]
                    if is_last {
                        self.emit_cmp_op(op); // [result]
                    } else {
                        // [left, right] -> Tuck [right, left, right] -> cmp [right, bool]
                        self.emit(Op::Tuck);
                        self.push_depth(1);
                        self.emit_cmp_op(op);
                        let j = self.emit(Op::JumpIfFalsePop(0));
                        self.depth -= 1;
                        fail_jumps.push(j);
                    }
                }
                let j_end = self.emit(Op::Jump(0));
                let fail_pc = self.ops.len();
                for j in fail_jumps {
                    self.patch_jump(j, fail_pc);
                }
                self.emit(Op::Pop);
                self.emit(Op::ConstZero);
                let end_pc = self.ops.len();
                self.patch_jump(j_end, end_pc);
                self.depth = base_depth + 1;
            }
            Ast::And(a, b) => {
                self.emit_expr(a);
                let j = self.emit(Op::JumpIfFalseKeep(0));
                self.depth -= 1;
                self.emit_expr(b);
                let end = self.ops.len();
                self.patch_jump(j, end);
            }
            Ast::Or(a, b) => {
                self.emit_expr(a);
                let j = self.emit(Op::JumpIfTrueKeep(0));
                self.depth -= 1;
                self.emit_expr(b);
                let end = self.ops.len();
                self.patch_jump(j, end);
            }
            Ast::Cond {
                cond,
                then_e,
                else_e,
            } => {
                self.emit_expr(cond);
                let j_else = self.emit(Op::JumpIfFalsePop(0));
                self.depth -= 1;
                self.emit_expr(then_e);
                let j_end = self.emit(Op::Jump(0));
                self.depth -= 1;
                let else_pc = self.ops.len();
                self.patch_jump(j_else, else_pc);
                self.emit_expr(else_e);
                let end_pc = self.ops.len();
                self.patch_jump(j_end, end_pc);
            }
            Ast::Func1(f, a) => {
                self.emit_expr(a);
                self.emit(Op::Func1(*f));
            }
            Ast::Func2(f, a, b) => {
                self.emit_expr(a);
                self.emit_expr(b);
                self.emit(Op::Func2(*f));
                self.depth -= 1;
            }
            Ast::Func3(f, a, b, c) => {
                self.emit_expr(a);
                self.emit_expr(b);
                self.emit_expr(c);
                self.emit(Op::Func3(*f));
                self.depth -= 2;
            }
            Ast::Min(args) => {
                for a in args {
                    self.emit_expr(a);
                }
                self.emit(Op::Min(args.len() as u16));
                self.depth -= args.len() - 1;
            }
            Ast::Max(args) => {
                for a in args {
                    self.emit_expr(a);
                }
                self.emit(Op::Max(args.len() as u16));
                self.depth -= args.len() - 1;
            }
            Ast::Hypot(args) => {
                for a in args {
                    self.emit_expr(a);
                }
                self.emit(Op::Hypot(args.len() as u16));
                self.depth -= args.len() - 1;
            }
            Ast::Seq(items) => {
                self.scalar_only = false;
                for item in items {
                    self.emit_expr(item);
                }
                self.emit(Op::BuildSeq(items.len() as u16));
                if items.is_empty() {
                    self.push_depth(1);
                } else {
                    self.depth -= items.len() - 1;
                }
            }
            Ast::Index(target, idx) => {
                self.scalar_only = false;
                self.emit_expr(target);
                self.emit_expr(idx);
                self.emit(Op::Index);
                self.depth -= 1;
            }
            Ast::Slice {
                target,
                start,
                stop,
                step,
            } => {
                self.scalar_only = false;
                self.emit_expr(target);
                let mut mask = 0u8;
                let mut extra = 0usize;
                if let Some(s) = start {
                    self.emit_expr(s);
                    mask |= 1;
                    extra += 1;
                }
                if let Some(s) = stop {
                    self.emit_expr(s);
                    mask |= 2;
                    extra += 1;
                }
                if let Some(s) = step {
                    self.emit_expr(s);
                    mask |= 4;
                    extra += 1;
                }
                self.emit(Op::Slice(mask));
                self.depth -= extra;
            }
            Ast::Attr(target, idx) => {
                self.scalar_only = false;
                self.emit_expr(target);
                self.emit(Op::Attr(*idx));
            }
            Ast::Sum(seq, start) => {
                self.scalar_only = false;
                self.emit_expr(seq);
                if let Some(s) = start {
                    self.emit_expr(s);
                    self.emit(Op::Sum(true));
                    self.depth -= 1;
                } else {
                    self.emit(Op::Sum(false));
                }
            }
            Ast::Len(seq) => {
                self.scalar_only = false;
                self.emit_expr(seq);
                self.emit(Op::Len);
            }
            Ast::NoiseRandom => {
                self.emit(Op::NoiseRandom);
                self.push_depth(1);
            }
            Ast::Noise1(basis, pos) => {
                self.scalar_only = false;
                self.emit_expr(pos);
                self.emit(Op::Noise1(*basis));
            }
            Ast::NoiseTurb {
                basis,
                pos,
                oct,
                hard,
                amp,
                freq,
            } => {
                self.scalar_only = false;
                self.emit_expr(pos);
                self.emit_expr(oct);
                self.emit_expr(hard);
                self.emit_expr(amp);
                self.emit_expr(freq);
                self.emit(Op::NoiseTurb(*basis));
                self.depth -= 4;
            }
            Ast::NoiseFractal {
                basis,
                pos,
                h,
                lac,
                oct,
            } => {
                self.scalar_only = false;
                self.emit_expr(pos);
                self.emit_expr(h);
                self.emit_expr(lac);
                self.emit_expr(oct);
                self.emit(Op::NoiseFractal(*basis));
                self.depth -= 3;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Lexer

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Eof,
    Number(f64),
    Str(String),
    Ident(String),
    Plus,
    Minus,
    Star,
    StarStar,
    Slash,
    SlashSlash,
    Percent,
    Tilde,
    Amp,
    Pipe,
    Caret,
    Shl,
    Shr,
    Comma,
    Dot,
    Colon,
    Semi,
    Assign,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Not,
    In,
    If,
    Else,
}

struct Lexer<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Lexer<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    fn next_token(&mut self) -> Result<Token, CompileError> {
        loop {
            while self
                .peek(0)
                .is_some_and(|b| matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r'))
            {
                self.pos += 1;
            }
            if self.peek(0) == Some(b'#') {
                while self.peek(0).is_some_and(|b| b != b'\n') {
                    self.pos += 1;
                }
                continue;
            }
            break;
        }
        let Some(byte) = self.peek(0) else {
            return Ok(Token::Eof);
        };
        if byte.is_ascii_digit()
            || (byte == b'.' && self.peek(1).is_some_and(|b| b.is_ascii_digit()))
        {
            return self.lex_number();
        }
        if byte == b'"' || byte == b'\'' {
            return self.lex_string(byte);
        }
        if let Some(next) = self.peek(1) {
            let two = match (byte, next) {
                (b'*', b'*') => Some(Token::StarStar),
                (b'/', b'/') => Some(Token::SlashSlash),
                (b'<', b'<') => Some(Token::Shl),
                (b'>', b'>') => Some(Token::Shr),
                (b'=', b'=') => Some(Token::Eq),
                (b'!', b'=') => Some(Token::Ne),
                (b'<', b'=') => Some(Token::Le),
                (b'>', b'=') => Some(Token::Ge),
                _ => None,
            };
            if let Some(tok) = two {
                self.pos += 2;
                return Ok(tok);
            }
        }
        let one = match byte {
            b'+' => Some(Token::Plus),
            b'-' => Some(Token::Minus),
            b'*' => Some(Token::Star),
            b'/' => Some(Token::Slash),
            b'%' => Some(Token::Percent),
            b'~' => Some(Token::Tilde),
            b'&' => Some(Token::Amp),
            b'|' => Some(Token::Pipe),
            b'^' => Some(Token::Caret),
            b',' => Some(Token::Comma),
            b'.' => Some(Token::Dot),
            b':' => Some(Token::Colon),
            b';' => Some(Token::Semi),
            b'=' => Some(Token::Assign),
            b'(' => Some(Token::LParen),
            b')' => Some(Token::RParen),
            b'[' => Some(Token::LBracket),
            b']' => Some(Token::RBracket),
            b'<' => Some(Token::Lt),
            b'>' => Some(Token::Gt),
            _ => None,
        };
        if let Some(tok) = one {
            self.pos += 1;
            return Ok(tok);
        }
        if byte.is_ascii_alphabetic() || byte == b'_' {
            let start = self.pos;
            while self
                .peek(0)
                .is_some_and(|b| b.is_ascii_alphanumeric() || b == b'_')
            {
                self.pos += 1;
            }
            let text = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| CompileError::Syntax("invalid identifier".into()))?;
            return Ok(match text {
                "and" => Token::And,
                "or" => Token::Or,
                "not" => Token::Not,
                "in" => Token::In,
                "if" => Token::If,
                "else" => Token::Else,
                _ => Token::Ident(text.to_owned()),
            });
        }
        Err(CompileError::Syntax("invalid character".into()))
    }

    fn lex_number(&mut self) -> Result<Token, CompileError> {
        if self.peek(0) == Some(b'0')
            && let Some(prefix) = self.peek(1)
        {
            let radix = match prefix {
                b'x' | b'X' => Some(16u32),
                b'o' | b'O' => Some(8u32),
                b'b' | b'B' => Some(2u32),
                _ => None,
            };
            if let Some(radix) = radix {
                self.pos += 2;
                let mut digits = String::new();
                while let Some(b) = self.peek(0) {
                    if b == b'_' {
                        self.pos += 1;
                        continue;
                    }
                    if (b as char).is_digit(radix) {
                        digits.push(b as char);
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                if digits.is_empty() {
                    return Err(CompileError::Syntax("invalid integer literal".into()));
                }
                let val = u64::from_str_radix(&digits, radix)
                    .map(|v| v as f64)
                    .unwrap_or(f64::INFINITY);
                return Ok(Token::Number(val));
            }
        }
        let start = self.pos;
        let mut is_float = false;
        while self
            .peek(0)
            .is_some_and(|b| b.is_ascii_digit() || b == b'_')
        {
            self.pos += 1;
        }
        if self.peek(0) == Some(b'.') {
            is_float = true;
            self.pos += 1;
            while self
                .peek(0)
                .is_some_and(|b| b.is_ascii_digit() || b == b'_')
            {
                self.pos += 1;
            }
        }
        if matches!(self.peek(0), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(0), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !self.peek(0).is_some_and(|b| b.is_ascii_digit()) {
                return Err(CompileError::Syntax("invalid number exponent".into()));
            }
            while self
                .peek(0)
                .is_some_and(|b| b.is_ascii_digit() || b == b'_')
            {
                self.pos += 1;
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| CompileError::Syntax("invalid number".into()))?;
        let cleaned: std::borrow::Cow<'_, str> = if raw.contains('_') {
            raw.replace('_', "").into()
        } else {
            raw.into()
        };
        if !is_float && cleaned.starts_with('0') && cleaned.bytes().any(|b| b != b'0') {
            return Err(CompileError::Syntax(
                "octal literals are not supported".into(),
            ));
        }
        let value = cleaned.parse::<f64>().unwrap_or(f64::INFINITY);
        Ok(Token::Number(value))
    }

    fn lex_string(&mut self, quote: u8) -> Result<Token, CompileError> {
        self.pos += 1;
        let mut out = String::new();
        while let Some(b) = self.peek(0) {
            self.pos += 1;
            if b == quote {
                return Ok(Token::Str(out));
            }
            if b == b'\\' {
                let Some(esc) = self.peek(0) else {
                    return Err(CompileError::Syntax("unterminated string".into()));
                };
                self.pos += 1;
                match esc {
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'\\' => out.push('\\'),
                    b'\'' => out.push('\''),
                    b'"' => out.push('"'),
                    other => {
                        out.push('\\');
                        out.push(other as char);
                    }
                }
            } else {
                out.push(b as char);
            }
        }
        Err(CompileError::Syntax("unterminated string".into()))
    }
}

// ---------------------------------------------------------------------------
// Parser

enum CallArg {
    Pos(Ast),
    PosStr,
    Kw(String, Ast),
    KwStr(String, String),
}

struct Parser<'a> {
    lexer: Lexer<'a>,
    token: Token,
    names: &'a [String],
    allow_self: bool,
    self_paths: Vec<String>,
}

fn is_python_only_ident(name: &str) -> bool {
    matches!(
        name,
        "bpy"
            | "import"
            | "from"
            | "__import__"
            | "lambda"
            | "eval"
            | "exec"
            | "compile"
            | "open"
            | "getattr"
            | "setattr"
            | "delattr"
            | "hasattr"
            | "globals"
            | "locals"
            | "vars"
            | "def"
            | "class"
            | "depsgraph"
            | "os"
            | "sys"
            | "mathutils"
    )
}

fn swizzle_index(name: &str) -> Option<u8> {
    match name {
        "x" | "r" => Some(0),
        "y" | "g" => Some(1),
        "z" | "b" => Some(2),
        "w" | "a" => Some(3),
        _ => None,
    }
}

fn known_vec_len(path: &str) -> Option<usize> {
    let tail = path.rsplit('.').next().unwrap_or(path);
    match tail {
        "location"
        | "rotation_euler"
        | "scale"
        | "delta_location"
        | "delta_rotation_euler"
        | "delta_scale"
        | "gravity" => Some(3),
        "rotation_quaternion"
        | "rotation_axis_angle"
        | "delta_rotation_quaternion"
        | "color"
        | "diffuse_color" => Some(4),
        _ => None,
    }
}

impl<'a> Parser<'a> {
    fn new(src: &'a str, names: &'a [String], allow_self: bool) -> Result<Self, CompileError> {
        let mut lexer = Lexer::new(src);
        let token = lexer.next_token()?;
        Ok(Self {
            lexer,
            token,
            names,
            allow_self,
            self_paths: Vec::new(),
        })
    }

    fn advance(&mut self) -> Result<(), CompileError> {
        self.token = self.lexer.next_token()?;
        Ok(())
    }

    fn intern_self_path(&mut self, path: String) -> u32 {
        if let Some(i) = self.self_paths.iter().position(|p| p == &path) {
            i as u32
        } else {
            let i = self.self_paths.len() as u32;
            self.self_paths.push(path);
            i
        }
    }

    fn parse_expr(&mut self) -> Result<Ast, CompileError> {
        let body = self.parse_or()?;
        if matches!(self.token, Token::If) {
            self.advance()?;
            let cond = self.parse_or()?;
            if !matches!(self.token, Token::Else) {
                return Err(CompileError::Syntax("expected else".into()));
            }
            self.advance()?;
            let else_e = self.parse_expr()?;
            return Ok(Ast::Cond {
                cond: Box::new(cond),
                then_e: Box::new(body),
                else_e: Box::new(else_e),
            });
        }
        Ok(body)
    }

    fn parse_or(&mut self) -> Result<Ast, CompileError> {
        let mut left = self.parse_and()?;
        while matches!(self.token, Token::Or) {
            self.advance()?;
            let right = self.parse_and()?;
            left = Ast::Or(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<Ast, CompileError> {
        let mut left = self.parse_not()?;
        while matches!(self.token, Token::And) {
            self.advance()?;
            let right = self.parse_not()?;
            left = Ast::And(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_not(&mut self) -> Result<Ast, CompileError> {
        if matches!(self.token, Token::Not) {
            self.advance()?;
            return Ok(Ast::Not(Box::new(self.parse_not()?)));
        }
        self.parse_cmp()
    }

    fn next_cmp_op(&mut self) -> Result<Option<ChainCmp>, CompileError> {
        let op = match &self.token {
            Token::Eq => Some(ChainCmp::Ord(CmpOp::Eq)),
            Token::Ne => Some(ChainCmp::Ord(CmpOp::Ne)),
            Token::Lt => Some(ChainCmp::Ord(CmpOp::Lt)),
            Token::Le => Some(ChainCmp::Ord(CmpOp::Le)),
            Token::Gt => Some(ChainCmp::Ord(CmpOp::Gt)),
            Token::Ge => Some(ChainCmp::Ord(CmpOp::Ge)),
            Token::In => Some(ChainCmp::In),
            Token::Not => {
                self.advance()?;
                if matches!(self.token, Token::In) {
                    self.advance()?;
                    return Ok(Some(ChainCmp::NotIn));
                }
                return Err(CompileError::Syntax("expected 'in' after 'not'".into()));
            }
            _ => return Ok(None),
        };
        if op.is_some() {
            self.advance()?;
        }
        Ok(op)
    }

    fn parse_cmp(&mut self) -> Result<Ast, CompileError> {
        let first = self.parse_bitor()?;
        let Some(op) = self.next_cmp_op()? else {
            return Ok(first);
        };
        let mut ops = vec![op];
        let mut vals = vec![first, self.parse_bitor()?];
        while let Some(op) = self.next_cmp_op()? {
            ops.push(op);
            vals.push(self.parse_bitor()?);
        }
        Ok(Ast::Compare(ops, vals))
    }

    fn parse_bitor(&mut self) -> Result<Ast, CompileError> {
        let mut left = self.parse_bitxor()?;
        while matches!(self.token, Token::Pipe) {
            self.advance()?;
            left = Ast::Bin(BinOp::BitOr, Box::new(left), Box::new(self.parse_bitxor()?));
        }
        Ok(left)
    }

    fn parse_bitxor(&mut self) -> Result<Ast, CompileError> {
        let mut left = self.parse_bitand()?;
        while matches!(self.token, Token::Caret) {
            self.advance()?;
            left = Ast::Bin(
                BinOp::BitXor,
                Box::new(left),
                Box::new(self.parse_bitand()?),
            );
        }
        Ok(left)
    }

    fn parse_bitand(&mut self) -> Result<Ast, CompileError> {
        let mut left = self.parse_shift()?;
        while matches!(self.token, Token::Amp) {
            self.advance()?;
            left = Ast::Bin(BinOp::BitAnd, Box::new(left), Box::new(self.parse_shift()?));
        }
        Ok(left)
    }

    fn parse_shift(&mut self) -> Result<Ast, CompileError> {
        let mut left = self.parse_add()?;
        loop {
            let op = match self.token {
                Token::Shl => BinOp::Shl,
                Token::Shr => BinOp::Shr,
                _ => break,
            };
            self.advance()?;
            left = Ast::Bin(op, Box::new(left), Box::new(self.parse_add()?));
        }
        Ok(left)
    }

    fn parse_add(&mut self) -> Result<Ast, CompileError> {
        let mut left = self.parse_mul()?;
        loop {
            let op = match self.token {
                Token::Plus => BinOp::Add,
                Token::Minus => BinOp::Sub,
                _ => break,
            };
            self.advance()?;
            left = Ast::Bin(op, Box::new(left), Box::new(self.parse_mul()?));
        }
        Ok(left)
    }

    fn parse_mul(&mut self) -> Result<Ast, CompileError> {
        let mut left = self.parse_unary()?;
        loop {
            let op = match self.token {
                Token::Star => BinOp::Mul,
                Token::Slash => BinOp::Div,
                Token::SlashSlash => BinOp::FloorDiv,
                Token::Percent => BinOp::Mod,
                _ => break,
            };
            self.advance()?;
            left = Ast::Bin(op, Box::new(left), Box::new(self.parse_unary()?));
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<Ast, CompileError> {
        match self.token {
            Token::Plus => {
                self.advance()?;
                self.parse_unary()
            }
            Token::Minus => {
                self.advance()?;
                Ok(Ast::Neg(Box::new(self.parse_unary()?)))
            }
            Token::Tilde => {
                self.advance()?;
                Ok(Ast::BitNot(Box::new(self.parse_unary()?)))
            }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> Result<Ast, CompileError> {
        let base = self.parse_postfix()?;
        if matches!(self.token, Token::StarStar) {
            self.advance()?;
            let exp = self.parse_unary()?;
            return Ok(Ast::Bin(BinOp::Pow, Box::new(base), Box::new(exp)));
        }
        Ok(base)
    }

    fn parse_postfix(&mut self) -> Result<Ast, CompileError> {
        let mut expr = self.parse_atom()?;
        loop {
            match &self.token {
                Token::LBracket => {
                    self.advance()?;
                    expr = self.parse_subscript(expr)?;
                }
                Token::Dot => {
                    self.advance()?;
                    let Token::Ident(attr) = self.token.clone() else {
                        return Err(CompileError::Syntax("expected attribute name".into()));
                    };
                    self.advance()?;
                    let Some(idx) = swizzle_index(&attr) else {
                        return Err(CompileError::RequiresPython(format!(
                            "unsupported attribute '.{attr}'"
                        )));
                    };
                    expr = Ast::Attr(Box::new(expr), idx);
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_subscript(&mut self, target: Ast) -> Result<Ast, CompileError> {
        let mut start = None;
        let mut is_slice = false;
        if matches!(self.token, Token::Colon) {
            is_slice = true;
        } else {
            start = Some(Box::new(self.parse_expr()?));
            if matches!(self.token, Token::Colon) {
                is_slice = true;
            }
        }
        if !is_slice {
            if !matches!(self.token, Token::RBracket) {
                return Err(CompileError::Syntax("expected ']'".into()));
            }
            self.advance()?;
            return Ok(Ast::Index(Box::new(target), start.unwrap()));
        }
        self.advance()?; // consume first ':'
        let stop = if matches!(self.token, Token::Colon | Token::RBracket) {
            None
        } else {
            Some(Box::new(self.parse_expr()?))
        };
        let step = if matches!(self.token, Token::Colon) {
            self.advance()?;
            if matches!(self.token, Token::RBracket) {
                None
            } else {
                Some(Box::new(self.parse_expr()?))
            }
        } else {
            None
        };
        if !matches!(self.token, Token::RBracket) {
            return Err(CompileError::Syntax("expected ']'".into()));
        }
        self.advance()?;
        Ok(Ast::Slice {
            target: Box::new(target),
            start,
            stop,
            step,
        })
    }

    fn parse_self_access(&mut self) -> Result<Ast, CompileError> {
        let mut path = String::new();
        loop {
            match &self.token {
                Token::Dot => {
                    self.advance()?;
                    let Token::Ident(member) = self.token.clone() else {
                        return Err(CompileError::Syntax(
                            "expected attribute after 'self.'".into(),
                        ));
                    };
                    self.advance()?;
                    if matches!(self.token, Token::LParen) {
                        return Err(CompileError::RequiresPython(format!(
                            "method call 'self.{member}()' requires Python"
                        )));
                    }
                    if !path.is_empty() {
                        path.push('.');
                    }
                    path.push_str(&member);
                }
                Token::LBracket => {
                    self.advance()?;
                    match self.token.clone() {
                        Token::Str(key) => {
                            self.advance()?;
                            if !matches!(self.token, Token::RBracket) {
                                return Err(CompileError::Syntax("expected ']'".into()));
                            }
                            self.advance()?;
                            let escaped = key.replace('\\', "\\\\").replace('"', "\\\"");
                            path.push_str(&format!("[\"{escaped}\"]"));
                        }
                        Token::Number(n) if n.fract() == 0.0 && n >= 0.0 => {
                            let saved_pos = self.lexer.pos;
                            let saved_tok = self.token.clone();
                            self.advance()?;
                            if matches!(self.token, Token::RBracket) {
                                self.advance()?;
                                path.push_str(&format!("[{}]", n as i64));
                            } else {
                                // Dynamic slice or expression like self.location[0:2] or [0 + i]
                                self.lexer.pos = saved_pos;
                                self.token = saved_tok;
                                let Some(len) = known_vec_len(&path) else {
                                    return Err(CompileError::Syntax(
                                        "dynamic subscript on non-vector self property".into(),
                                    ));
                                };
                                let seq = self.self_vec_ast(&path, len);
                                return self.parse_subscript(seq);
                            }
                        }
                        _ => {
                            let Some(len) = known_vec_len(&path) else {
                                return Err(CompileError::Syntax(
                                    "dynamic subscript on non-vector self property".into(),
                                ));
                            };
                            let seq = self.self_vec_ast(&path, len);
                            return self.parse_subscript(seq);
                        }
                    }
                }
                _ => break,
            }
        }
        if path.is_empty() {
            return Err(CompileError::RequiresPython(
                "bare 'self' reference requires Python".into(),
            ));
        }
        if let Some(len) = known_vec_len(&path) {
            return Ok(self.self_vec_ast(&path, len));
        }
        let slot = self.intern_self_path(path);
        Ok(Ast::SelfSlot(slot))
    }

    fn self_vec_ast(&mut self, path: &str, len: usize) -> Ast {
        let items = (0..len)
            .map(|i| Ast::SelfSlot(self.intern_self_path(format!("{path}[{i}]"))))
            .collect();
        Ast::Seq(items)
    }

    fn parse_atom(&mut self) -> Result<Ast, CompileError> {
        match self.token.clone() {
            Token::Number(v) => {
                self.advance()?;
                Ok(Ast::Const(v))
            }
            Token::LParen => {
                self.advance()?;
                if matches!(self.token, Token::RParen) {
                    self.advance()?;
                    return Ok(Ast::Seq(Vec::new()));
                }
                let first = self.parse_expr()?;
                if matches!(self.token, Token::Comma) {
                    let mut items = vec![first];
                    while matches!(self.token, Token::Comma) {
                        self.advance()?;
                        if matches!(self.token, Token::RParen) {
                            break;
                        }
                        items.push(self.parse_expr()?);
                    }
                    if !matches!(self.token, Token::RParen) {
                        return Err(CompileError::Syntax("expected closing parenthesis".into()));
                    }
                    self.advance()?;
                    return Ok(Ast::Seq(items));
                }
                if !matches!(self.token, Token::RParen) {
                    return Err(CompileError::Syntax("expected closing parenthesis".into()));
                }
                self.advance()?;
                Ok(first)
            }
            Token::LBracket => {
                self.advance()?;
                let mut items = Vec::new();
                if !matches!(self.token, Token::RBracket) {
                    loop {
                        items.push(self.parse_expr()?);
                        if matches!(self.token, Token::Comma) {
                            self.advance()?;
                            if matches!(self.token, Token::RBracket) {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }
                if !matches!(self.token, Token::RBracket) {
                    return Err(CompileError::Syntax("expected ']'".into()));
                }
                self.advance()?;
                Ok(Ast::Seq(items))
            }
            Token::Ident(name) => {
                if let Some(index) = self.names.iter().rposition(|item| item == &name) {
                    self.advance()?;
                    return Ok(if index == 0 {
                        Ast::Frame
                    } else {
                        Ast::Var((index - 1) as u32)
                    });
                }
                if name == "self" && self.allow_self {
                    self.advance()?;
                    return self.parse_self_access();
                }
                if is_python_only_ident(&name) {
                    return Err(CompileError::RequiresPython(format!(
                        "'{name}' requires the Python runtime"
                    )));
                }
                if name == "math" {
                    self.advance()?;
                    if !matches!(self.token, Token::Dot) {
                        return Err(CompileError::RequiresPython(
                            "bare 'math' module reference".into(),
                        ));
                    }
                    self.advance()?;
                    let Token::Ident(member) = self.token.clone() else {
                        return Err(CompileError::Syntax("expected member after 'math.'".into()));
                    };
                    if let Some(c) = math_const(&member) {
                        self.advance()?;
                        return Ok(Ast::Const(c));
                    }
                    let args = self.parse_call_args()?;
                    return make_builtin(&member, args);
                }
                if name == "noise" {
                    self.advance()?;
                    if !matches!(self.token, Token::Dot) {
                        return Err(CompileError::RequiresPython(
                            "bare 'noise' module reference".into(),
                        ));
                    }
                    self.advance()?;
                    let Token::Ident(member) = self.token.clone() else {
                        return Err(CompileError::Syntax(
                            "expected member after 'noise.'".into(),
                        ));
                    };
                    let args = self.parse_call_args()?;
                    return make_noise_call(&member, args);
                }
                if let Some(c) = builtin_const(&name) {
                    self.advance()?;
                    return Ok(Ast::Const(c));
                }
                let args = self.parse_call_args()?;
                make_builtin(&name, args)
            }
            Token::Semi => Err(CompileError::RequiresPython(
                "multi-statement Python expressions are not supported".into(),
            )),
            _ => Err(CompileError::Syntax("expected expression".into())),
        }
    }

    fn parse_call_args(&mut self) -> Result<Vec<CallArg>, CompileError> {
        self.advance()?;
        if !matches!(self.token, Token::LParen) {
            return Err(CompileError::Syntax("expected function arguments".into()));
        }
        self.advance()?;
        let mut args = Vec::new();
        if matches!(self.token, Token::RParen) {
            self.advance()?;
            return Ok(args);
        }
        loop {
            if let Token::Ident(kw) = self.token.clone() {
                let saved_pos = self.lexer.pos;
                let saved_tok = self.token.clone();
                self.advance()?;
                if matches!(self.token, Token::Assign) {
                    self.advance()?;
                    if let Token::Str(s) = self.token.clone() {
                        self.advance()?;
                        args.push(CallArg::KwStr(kw, s));
                    } else {
                        args.push(CallArg::Kw(kw, self.parse_expr()?));
                    }
                } else {
                    self.lexer.pos = saved_pos;
                    self.token = saved_tok;
                    args.push(CallArg::Pos(self.parse_expr()?));
                }
            } else if matches!(self.token, Token::Str(_)) {
                self.advance()?;
                args.push(CallArg::PosStr);
            } else {
                args.push(CallArg::Pos(self.parse_expr()?));
            }
            match self.token {
                Token::Comma => {
                    self.advance()?;
                    if matches!(self.token, Token::RParen) {
                        self.advance()?;
                        return Ok(args);
                    }
                }
                Token::RParen => {
                    self.advance()?;
                    return Ok(args);
                }
                _ => {
                    return Err(CompileError::Syntax(
                        "invalid function argument list".into(),
                    ));
                }
            }
        }
    }
}

fn math_const(name: &str) -> Option<f64> {
    match name {
        "pi" => Some(std::f64::consts::PI),
        "e" => Some(std::f64::consts::E),
        "tau" => Some(std::f64::consts::TAU),
        "inf" => Some(f64::INFINITY),
        "nan" => Some(f64::NAN),
        _ => None,
    }
}

fn builtin_const(name: &str) -> Option<f64> {
    match name {
        "True" => Some(1.0),
        "False" => Some(0.0),
        _ => math_const(name),
    }
}

fn make_noise_call(name: &str, args: Vec<CallArg>) -> Result<Ast, CompileError> {
    let mut pos_args = Vec::new();
    let mut basis = NoiseBasis::default();
    let mut amp: Option<Ast> = None;
    let mut freq: Option<Ast> = None;
    for arg in args {
        match arg {
            CallArg::Pos(e) => pos_args.push(e),
            CallArg::KwStr(k, v) if k == "noise_basis" => {
                basis = NoiseBasis::parse(&v).ok_or_else(|| {
                    CompileError::Syntax(format!("unsupported noise_basis '{v}'"))
                })?;
            }
            CallArg::Kw(k, e) if k == "amplitude_scale" => amp = Some(e),
            CallArg::Kw(k, e) if k == "frequency_scale" => freq = Some(e),
            _ => {
                return Err(CompileError::Syntax(format!(
                    "invalid argument to noise.{name}"
                )));
            }
        }
    }
    match (name, pos_args.len()) {
        ("random", 0) => Ok(Ast::NoiseRandom),
        ("noise", 1) => {
            let mut it = pos_args.into_iter();
            Ok(Ast::Noise1(basis, Box::new(it.next().unwrap())))
        }
        ("turbulence", 3) => {
            let mut it = pos_args.into_iter();
            Ok(Ast::NoiseTurb {
                basis,
                pos: Box::new(it.next().unwrap()),
                oct: Box::new(it.next().unwrap()),
                hard: Box::new(it.next().unwrap()),
                amp: Box::new(amp.unwrap_or(Ast::Const(0.5))),
                freq: Box::new(freq.unwrap_or(Ast::Const(2.0))),
            })
        }
        ("fractal", 4) => {
            let mut it = pos_args.into_iter();
            Ok(Ast::NoiseFractal {
                basis,
                pos: Box::new(it.next().unwrap()),
                h: Box::new(it.next().unwrap()),
                lac: Box::new(it.next().unwrap()),
                oct: Box::new(it.next().unwrap()),
            })
        }
        _ => Err(CompileError::Syntax(format!(
            "unknown noise function or wrong argument count: noise.{name}"
        ))),
    }
}

fn make_builtin(name: &str, raw_args: Vec<CallArg>) -> Result<Ast, CompileError> {
    let mut args = Vec::with_capacity(raw_args.len());
    for arg in raw_args {
        match arg {
            CallArg::Pos(e) => args.push(e),
            _ => {
                return Err(CompileError::Syntax(format!(
                    "unexpected keyword or string argument to '{name}'"
                )));
            }
        }
    }
    let count = args.len();
    match name {
        "min" if count > 0 => return Ok(Ast::Min(args)),
        "max" if count > 0 => return Ok(Ast::Max(args)),
        "hypot" if count > 0 => return Ok(Ast::Hypot(args)),
        "sum" | "fsum" if count == 1 => {
            return Ok(Ast::Sum(Box::new(args.into_iter().next().unwrap()), None));
        }
        "sum" if count == 2 => {
            let mut it = args.into_iter();
            return Ok(Ast::Sum(
                Box::new(it.next().unwrap()),
                Some(Box::new(it.next().unwrap())),
            ));
        }
        "len" if count == 1 => return Ok(Ast::Len(Box::new(args.into_iter().next().unwrap()))),
        _ => {}
    }
    if count == 1 {
        let f = match name {
            "radians" => Some(Func1::Radians),
            "degrees" => Some(Func1::Degrees),
            "abs" | "fabs" => Some(Func1::Abs),
            "floor" => Some(Func1::Floor),
            "ceil" => Some(Func1::Ceil),
            "trunc" | "int" => Some(Func1::Trunc),
            "round" => Some(Func1::Round),
            "float" => Some(Func1::Float),
            "bool" => Some(Func1::Bool),
            "sin" => Some(Func1::Sin),
            "cos" => Some(Func1::Cos),
            "tan" => Some(Func1::Tan),
            "asin" => Some(Func1::Asin),
            "acos" => Some(Func1::Acos),
            "atan" => Some(Func1::Atan),
            "sinh" => Some(Func1::Sinh),
            "cosh" => Some(Func1::Cosh),
            "tanh" => Some(Func1::Tanh),
            "asinh" => Some(Func1::Asinh),
            "acosh" => Some(Func1::Acosh),
            "atanh" => Some(Func1::Atanh),
            "exp" => Some(Func1::Exp),
            "exp2" => Some(Func1::Exp2),
            "expm1" => Some(Func1::Expm1),
            "log" => Some(Func1::Log),
            "log2" => Some(Func1::Log2),
            "log10" => Some(Func1::Log10),
            "log1p" => Some(Func1::Log1p),
            "sqrt" => Some(Func1::Sqrt),
            "cbrt" => Some(Func1::Cbrt),
            "clamp" => Some(Func1::Clamp01),
            "isfinite" => Some(Func1::IsFinite),
            "isinf" => Some(Func1::IsInf),
            "isnan" => Some(Func1::IsNan),
            _ => None,
        };
        if let Some(f) = f {
            return Ok(Ast::Func1(f, Box::new(args.into_iter().next().unwrap())));
        }
    } else if count == 2 {
        let f = match name {
            "atan2" => Some(Func2::Atan2),
            "log" => Some(Func2::LogBase),
            "pow" => Some(Func2::Pow),
            "fmod" => Some(Func2::Fmod),
            "remainder" => Some(Func2::Remainder),
            "copysign" => Some(Func2::Copysign),
            "round" => Some(Func2::RoundN),
            "clamp" => Some(Func2::ClampMin),
            _ => None,
        };
        if let Some(f) = f {
            let mut it = args.into_iter();
            return Ok(Ast::Func2(
                f,
                Box::new(it.next().unwrap()),
                Box::new(it.next().unwrap()),
            ));
        }
    } else if count == 3 {
        let f = match name {
            "lerp" => Some(Func3::Lerp),
            "clamp" => Some(Func3::Clamp),
            "smoothstep" => Some(Func3::Smoothstep),
            _ => None,
        };
        if let Some(f) = f {
            let mut it = args.into_iter();
            return Ok(Ast::Func3(
                f,
                Box::new(it.next().unwrap()),
                Box::new(it.next().unwrap()),
                Box::new(it.next().unwrap()),
            ));
        }
    }
    Err(CompileError::Syntax(
        "unknown function or wrong argument count".into(),
    ))
}
