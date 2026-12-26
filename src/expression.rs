//! Bounded, pure-Rust elementwise expression compiler and safe evaluator.
//!
//! Enforces strict source byte length, AST nesting depth, and operation/node counts before
//! execution. Supports finite `f32` literals, variables (`x`, `y`, `i`, `n`, `iter`, `pi`, `e`),
//! unary/binary arithmetic, ternary comparison guards (`cond ? yes : no`), and bounded math
//! builtins while rejecting statements, indexing, raw shader code, division by zero, and
//! non-finite values fail-closed.

mod parser;

use std::{cmp::Ordering, fmt};

use self::parser::parse_expression;
use crate::{
    error::GpuError,
    limits::{ComputeLimits, exact_usize_to_f32},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Variable {
    ValX,
    ValY,
    Index,
    Length,
    Iteration,
    ConstPi,
    ConstE,
}

impl Variable {
    fn as_str(self) -> &'static str {
        match self {
            Self::ValX => "x",
            Self::ValY => "y",
            Self::Index => "i",
            Self::Length => "n",
            Self::Iteration => "iter",
            Self::ConstPi => "pi",
            Self::ConstE => "e",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
}

impl ArithOp {
    fn symbol(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CompareOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CompareOp {
    fn symbol(self) -> &'static str {
        match self {
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum UnaryFn {
    Abs,
    Sqrt,
    Sin,
    Cos,
    Tan,
    Tanh,
    Exp,
    Log,
    Log2,
    Log10,
    Floor,
    Ceil,
    Round,
    Sign,
    Relu,
    Sigmoid,
}

impl UnaryFn {
    pub(super) fn from_name(name: &str) -> Option<Self> {
        match name {
            "abs" => Some(Self::Abs),
            "sqrt" => Some(Self::Sqrt),
            "sin" => Some(Self::Sin),
            "cos" => Some(Self::Cos),
            "tan" => Some(Self::Tan),
            "tanh" => Some(Self::Tanh),
            "exp" => Some(Self::Exp),
            "log" => Some(Self::Log),
            "log2" => Some(Self::Log2),
            "log10" => Some(Self::Log10),
            "floor" => Some(Self::Floor),
            "ceil" => Some(Self::Ceil),
            "round" => Some(Self::Round),
            "sign" => Some(Self::Sign),
            "relu" => Some(Self::Relu),
            "sigmoid" => Some(Self::Sigmoid),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Abs => "abs",
            Self::Sqrt => "sqrt",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tan => "tan",
            Self::Tanh => "tanh",
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Log2 => "log2",
            Self::Log10 => "log10",
            Self::Floor => "floor",
            Self::Ceil => "ceil",
            Self::Round => "round",
            Self::Sign => "sign",
            Self::Relu => "relu",
            Self::Sigmoid => "sigmoid",
        }
    }

    fn apply(self, arg: f32) -> f32 {
        match self {
            Self::Abs => arg.abs(),
            Self::Sqrt => arg.sqrt(),
            Self::Sin => arg.sin(),
            Self::Cos => arg.cos(),
            Self::Tan => arg.tan(),
            Self::Tanh => arg.tanh(),
            Self::Exp => arg.exp(),
            Self::Log => arg.ln(),
            Self::Log2 => arg.log2(),
            Self::Log10 => arg.log10(),
            Self::Floor => arg.floor(),
            Self::Ceil => arg.ceil(),
            Self::Round => arg.round(),
            Self::Sign => {
                if arg > 0.0 {
                    1.0
                } else if arg < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }
            Self::Relu => {
                if arg > 0.0 {
                    arg
                } else {
                    0.0
                }
            }
            Self::Sigmoid => 1.0 / (1.0 + (-arg).exp()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BinaryFn {
    Min,
    Max,
    Pow,
    Atan2,
    Hypot,
}

impl BinaryFn {
    pub(super) fn from_name(name: &str) -> Option<Self> {
        match name {
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            "pow" => Some(Self::Pow),
            "atan2" => Some(Self::Atan2),
            "hypot" => Some(Self::Hypot),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Min => "min",
            Self::Max => "max",
            Self::Pow => "pow",
            Self::Atan2 => "atan2",
            Self::Hypot => "hypot",
        }
    }

    fn apply(self, lhs: f32, rhs: f32) -> f32 {
        match self {
            Self::Min => {
                if lhs < rhs {
                    lhs
                } else {
                    rhs
                }
            }
            Self::Max => {
                if lhs > rhs {
                    lhs
                } else {
                    rhs
                }
            }
            Self::Pow => lhs.powf(rhs),
            Self::Atan2 => lhs.atan2(rhs),
            Self::Hypot => lhs.hypot(rhs),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TernaryFn {
    Clamp,
    Lerp,
    Mix,
}

impl TernaryFn {
    pub(super) fn from_name(name: &str) -> Option<Self> {
        match name {
            "clamp" => Some(Self::Clamp),
            "lerp" => Some(Self::Lerp),
            "mix" => Some(Self::Mix),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Clamp => "clamp",
            Self::Lerp => "lerp",
            Self::Mix => "mix",
        }
    }
}

#[derive(Debug, Clone)]
pub(super) enum ScalarExpr {
    Literal(f32),
    Var(Variable),
    Neg(Box<ScalarExpr>),
    Binary {
        op: ArithOp,
        lhs: Box<ScalarExpr>,
        rhs: Box<ScalarExpr>,
    },
    UnaryCall {
        func: UnaryFn,
        arg: Box<ScalarExpr>,
    },
    BinaryCall {
        func: BinaryFn,
        first: Box<ScalarExpr>,
        second: Box<ScalarExpr>,
    },
    TernaryCall {
        func: TernaryFn,
        first: Box<ScalarExpr>,
        second: Box<ScalarExpr>,
        third: Box<ScalarExpr>,
    },
    Conditional {
        cond: Box<PredicateExpr>,
        when_true: Box<ScalarExpr>,
        when_false: Box<ScalarExpr>,
    },
}

#[derive(Debug, Clone)]
pub(super) struct PredicateExpr {
    pub(super) op: CompareOp,
    pub(super) lhs: ScalarExpr,
    pub(super) rhs: ScalarExpr,
}

/// Evaluation inputs for one scalar element inside [`CompiledExpression::evaluate_element`].
#[derive(Debug, Clone, Copy)]
pub struct ElementEvalContext {
    /// Element `a[idx]`.
    pub val_x: f32,
    /// Element `b[idx]` or `0.0` when `b` is omitted.
    pub val_y: f32,
    /// Zero-based element index as exact `f32`.
    pub index_f32: f32,
    /// Total vector length as exact `f32`.
    pub length_f32: f32,
    /// Zero-based iteration counter as exact `f32`.
    pub iter_f32: f32,
}

impl ElementEvalContext {
    /// Construct an evaluation context from finite inputs and integer indices.
    pub fn from_indices(
        val_x: f32,
        val_y: f32,
        idx: usize,
        len: usize,
        iteration: u32,
    ) -> Result<Self, GpuError> {
        if !val_x.is_finite() {
            return Err(GpuError::NonFiniteValue(format!(
                "input `a` is non-finite at index {idx}"
            )));
        }
        if !val_y.is_finite() {
            return Err(GpuError::NonFiniteValue(format!(
                "input `b` is non-finite at index {idx}"
            )));
        }
        let iter_usize = usize::try_from(iteration).map_err(|_| {
            GpuError::LimitExceeded(format!("iteration {iteration} overflows usize"))
        })?;
        Ok(Self {
            val_x,
            val_y,
            index_f32: exact_usize_to_f32(idx, "element index")?,
            length_f32: exact_usize_to_f32(len, "vector length")?,
            iter_f32: exact_usize_to_f32(iter_usize, "iteration index")?,
        })
    }
}

/// Compiled, immutable, resource-bounded elementwise expression.
#[derive(Debug, Clone)]
pub struct CompiledExpression {
    root: ScalarExpr,
    canonical: String,
    depth: usize,
    node_count: usize,
}

impl CompiledExpression {
    /// Compile and validate `source` against `limits` (`max_expr_bytes`, `max_expr_depth`,
    /// `max_expr_nodes`).
    pub fn compile(source: &str, limits: &ComputeLimits) -> Result<Self, GpuError> {
        let trimmed = source.trim();
        if trimmed.is_empty() {
            return Err(GpuError::ExpressionSyntax(
                "expression must not be empty".to_owned(),
            ));
        }
        if source.len() > limits.max_expr_bytes {
            return Err(GpuError::LimitExceeded(format!(
                "expression length ({} bytes) exceeds max_expr_bytes ({})",
                source.len(),
                limits.max_expr_bytes
            )));
        }

        let parsed = parse_expression(trimmed, limits.max_expr_depth, limits.max_expr_nodes)?;
        let mut canonical = String::new();
        format_scalar(&parsed.root, &mut canonical);

        Ok(Self {
            root: parsed.root,
            canonical,
            depth: parsed.depth,
            node_count: parsed.node_count,
        })
    }

    /// Canonical normalized string form of the compiled expression.
    pub fn canonical_source(&self) -> &str {
        &self.canonical
    }

    /// Maximum AST nesting depth.
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Total AST operation/node count.
    pub fn node_count(&self) -> usize {
        self.node_count
    }

    /// Evaluate the expression for one element context, failing closed on division by zero or any
    /// non-finite evaluated intermediate or final value.
    pub fn evaluate_element(&self, eval_ctx: ElementEvalContext) -> Result<f32, GpuError> {
        let result = eval_scalar(&self.root, eval_ctx)?;
        if !result.is_finite() {
            return Err(GpuError::NonFiniteValue(
                "expression evaluated to a non-finite f32 value".to_owned(),
            ));
        }
        Ok(result)
    }
}

impl fmt::Display for CompiledExpression {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.canonical)
    }
}

fn check_finite_step(value: f32, label: &str) -> Result<f32, GpuError> {
    if !value.is_finite() {
        return Err(GpuError::NonFiniteValue(format!(
            "`{label}` produced a non-finite f32 value"
        )));
    }
    Ok(value)
}

fn eval_predicate(pred: &PredicateExpr, eval_ctx: ElementEvalContext) -> Result<bool, GpuError> {
    let lhs = eval_scalar(&pred.lhs, eval_ctx)?;
    let rhs = eval_scalar(&pred.rhs, eval_ctx)?;
    Ok(match pred.op {
        CompareOp::Eq => lhs.partial_cmp(&rhs) == Some(Ordering::Equal),
        CompareOp::Ne => lhs.partial_cmp(&rhs) != Some(Ordering::Equal),
        CompareOp::Lt => lhs < rhs,
        CompareOp::Le => lhs <= rhs,
        CompareOp::Gt => lhs > rhs,
        CompareOp::Ge => lhs >= rhs,
    })
}

fn eval_scalar(expr: &ScalarExpr, eval_ctx: ElementEvalContext) -> Result<f32, GpuError> {
    match expr {
        ScalarExpr::Literal(val) => check_finite_step(*val, "literal"),
        ScalarExpr::Var(var) => Ok(match var {
            Variable::ValX => eval_ctx.val_x,
            Variable::ValY => eval_ctx.val_y,
            Variable::Index => eval_ctx.index_f32,
            Variable::Length => eval_ctx.length_f32,
            Variable::Iteration => eval_ctx.iter_f32,
            Variable::ConstPi => std::f32::consts::PI,
            Variable::ConstE => std::f32::consts::E,
        }),
        ScalarExpr::Neg(inner) => {
            let val = eval_scalar(inner, eval_ctx)?;
            check_finite_step(-val, "negation")
        }
        ScalarExpr::Binary { op, lhs, rhs } => {
            let lhs_val = eval_scalar(lhs, eval_ctx)?;
            let rhs_val = eval_scalar(rhs, eval_ctx)?;
            match op {
                ArithOp::Add => check_finite_step(lhs_val + rhs_val, "+"),
                ArithOp::Sub => check_finite_step(lhs_val - rhs_val, "-"),
                ArithOp::Mul => check_finite_step(lhs_val * rhs_val, "*"),
                ArithOp::Div => {
                    if rhs_val == 0.0 {
                        return Err(GpuError::DivisionByZero(
                            "division by zero in expression".to_owned(),
                        ));
                    }
                    check_finite_step(lhs_val / rhs_val, "/")
                }
            }
        }
        ScalarExpr::UnaryCall { func, arg } => {
            let arg_val = eval_scalar(arg, eval_ctx)?;
            check_finite_step(func.apply(arg_val), func.as_str())
        }
        ScalarExpr::BinaryCall {
            func,
            first,
            second,
        } => {
            let lhs_val = eval_scalar(first, eval_ctx)?;
            let rhs_val = eval_scalar(second, eval_ctx)?;
            check_finite_step(func.apply(lhs_val, rhs_val), func.as_str())
        }
        ScalarExpr::TernaryCall {
            func,
            first,
            second,
            third,
        } => {
            let first_val = eval_scalar(first, eval_ctx)?;
            let second_val = eval_scalar(second, eval_ctx)?;
            let third_val = eval_scalar(third, eval_ctx)?;
            let out = match func {
                TernaryFn::Clamp => {
                    if second_val > third_val {
                        return Err(GpuError::InvalidArgument(
                            "clamp requires low <= high".to_owned(),
                        ));
                    }
                    first_val.clamp(second_val, third_val)
                }
                TernaryFn::Lerp | TernaryFn::Mix => {
                    first_val + (second_val - first_val) * third_val
                }
            };
            check_finite_step(out, func.as_str())
        }
        ScalarExpr::Conditional {
            cond,
            when_true,
            when_false,
        } => {
            if eval_predicate(cond, eval_ctx)? {
                eval_scalar(when_true, eval_ctx)
            } else {
                eval_scalar(when_false, eval_ctx)
            }
        }
    }
}

fn format_compact_f32(val: f32) -> String {
    let dec = format!("{val}");
    let compact_dec = dec.strip_prefix("0.").map_or(dec.as_str(), |rest| {
        if rest.is_empty() {
            dec.as_str()
        } else {
            // Keep leading dot form (e.g. `.5`) when shorter than `0.5`.
            dec.get(1..).unwrap_or(dec.as_str())
        }
    });
    let sci = format!("{val:e}");
    if sci.len() < compact_dec.len() {
        sci
    } else {
        compact_dec.to_owned()
    }
}

fn scalar_precedence(expr: &ScalarExpr) -> u8 {
    match expr {
        ScalarExpr::Conditional { .. } => 0,
        ScalarExpr::Binary { op, .. } => match op {
            ArithOp::Add | ArithOp::Sub => 2,
            ArithOp::Mul | ArithOp::Div => 3,
        },
        ScalarExpr::Neg(_) => 4,
        ScalarExpr::Literal(_)
        | ScalarExpr::Var(_)
        | ScalarExpr::UnaryCall { .. }
        | ScalarExpr::BinaryCall { .. }
        | ScalarExpr::TernaryCall { .. } => 5,
    }
}

fn format_scalar(expr: &ScalarExpr, out: &mut String) {
    format_scalar_prec(expr, 0, out);
}

fn format_scalar_prec(expr: &ScalarExpr, min_prec: u8, out: &mut String) {
    let prec = scalar_precedence(expr);
    let wrap = prec < min_prec;
    if wrap {
        out.push('(');
    }

    match expr {
        ScalarExpr::Literal(val) => {
            out.push_str(&format_compact_f32(*val));
        }
        ScalarExpr::Var(var) => out.push_str(var.as_str()),
        ScalarExpr::Neg(inner) => {
            out.push('-');
            format_scalar_prec(inner, 4, out);
        }
        ScalarExpr::Binary { op, lhs, rhs } => {
            format_scalar_prec(lhs, prec, out);
            out.push_str(op.symbol());
            // Left-associative binary ops preserve exact IEEE-754 evaluation order by wrapping
            // right children of equal or lower precedence while emitting zero extra parens for
            // left-associative chains such as `x+1+2+3+4`.
            let rhs_min = prec.saturating_add(1);
            format_scalar_prec(rhs, rhs_min, out);
        }
        ScalarExpr::UnaryCall { func, arg } => {
            out.push_str(func.as_str());
            out.push('(');
            format_scalar_prec(arg, 0, out);
            out.push(')');
        }
        ScalarExpr::BinaryCall {
            func,
            first,
            second,
        } => {
            out.push_str(func.as_str());
            out.push('(');
            format_scalar_prec(first, 0, out);
            out.push(',');
            format_scalar_prec(second, 0, out);
            out.push(')');
        }
        ScalarExpr::TernaryCall {
            func,
            first,
            second,
            third,
        } => {
            out.push_str(func.as_str());
            out.push('(');
            format_scalar_prec(first, 0, out);
            out.push(',');
            format_scalar_prec(second, 0, out);
            out.push(',');
            format_scalar_prec(third, 0, out);
            out.push(')');
        }
        ScalarExpr::Conditional {
            cond,
            when_true,
            when_false,
        } => {
            format_scalar_prec(&cond.lhs, 2, out);
            out.push_str(cond.op.symbol());
            format_scalar_prec(&cond.rhs, 2, out);
            out.push('?');
            format_scalar_prec(when_true, 0, out);
            out.push(':');
            format_scalar_prec(when_false, 0, out);
        }
    }

    if wrap {
        out.push(')');
    }
}
