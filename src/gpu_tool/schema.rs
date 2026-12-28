//! Argument schema, operation parsing, and pre-dispatch output shape estimation for [`super::GpuTool`].

use oms_sdk::sanitize_terminal_text;
use serde_json::{Value, json};

use crate::{
    backend::ComputeOpRequest,
    error::GpuError,
    limits::ComputeLimits,
    types::{BinaryOp, ComplexF32, ConvPadding, FftDirection, ReduceOp},
};

pub(super) const GPU_ALLOWED_KEYS: &[&str] = &[
    "op",
    "a",
    "b",
    "a_buffer",
    "b_buffer",
    "complex_buffer",
    "complex_values",
    "buffer_id",
    "label",
    "store_as",
    "offset",
    "limit",
    "rows",
    "inner",
    "cols",
    "stride",
    "padding",
    "direction",
    "reduce_op",
    "expression",
    "device",
    "timeout_ms",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GpuOp {
    Info,
    Warm,
    Add,
    Sub,
    Mul,
    Div,
    Dot,
    Reduce,
    Sum,
    Mean,
    Min,
    Max,
    Stats,
    Cosine,
    Distance,
    Matmul,
    Conv1d,
    Fft,
    Eval,
    ResidentAlloc,
    ResidentAppend,
    ResidentRead,
    ResidentFree,
    ResidentList,
}

impl GpuOp {
    pub(super) fn parse(raw: &str) -> Result<Self, GpuError> {
        match raw {
            "info" | "status" => Ok(Self::Info),
            "warm" => Ok(Self::Warm),
            "add" => Ok(Self::Add),
            "sub" => Ok(Self::Sub),
            "mul" => Ok(Self::Mul),
            "div" => Ok(Self::Div),
            "dot" => Ok(Self::Dot),
            "reduce" => Ok(Self::Reduce),
            "sum" => Ok(Self::Sum),
            "mean" => Ok(Self::Mean),
            "min" => Ok(Self::Min),
            "max" => Ok(Self::Max),
            "stats" => Ok(Self::Stats),
            "cosine" => Ok(Self::Cosine),
            "distance" => Ok(Self::Distance),
            "matmul" => Ok(Self::Matmul),
            "conv1d" => Ok(Self::Conv1d),
            "fft" => Ok(Self::Fft),
            "eval" => Ok(Self::Eval),
            "resident_alloc" => Ok(Self::ResidentAlloc),
            "resident_append" => Ok(Self::ResidentAppend),
            "resident_read" => Ok(Self::ResidentRead),
            "resident_free" => Ok(Self::ResidentFree),
            "resident_list" => Ok(Self::ResidentList),
            other => Err(GpuError::InvalidArgument(format!(
                "unsupported gpu op `{}`",
                sanitize_terminal_text(other)
            ))),
        }
    }

    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Info => "info",
            Self::Warm => "warm",
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Dot => "dot",
            Self::Reduce => "reduce",
            Self::Sum => "sum",
            Self::Mean => "mean",
            Self::Min => "min",
            Self::Max => "max",
            Self::Stats => "stats",
            Self::Cosine => "cosine",
            Self::Distance => "distance",
            Self::Matmul => "matmul",
            Self::Conv1d => "conv1d",
            Self::Fft => "fft",
            Self::Eval => "eval",
            Self::ResidentAlloc => "resident_alloc",
            Self::ResidentAppend => "resident_append",
            Self::ResidentRead => "resident_read",
            Self::ResidentFree => "resident_free",
            Self::ResidentList => "resident_list",
        }
    }
}

pub(super) fn parse_reduce_op(raw: &str) -> Result<ReduceOp, GpuError> {
    match raw {
        "sum" => Ok(ReduceOp::Sum),
        "mean" => Ok(ReduceOp::Mean),
        "min" => Ok(ReduceOp::Min),
        "max" => Ok(ReduceOp::Max),
        "l2_norm" => Ok(ReduceOp::L2Norm),
        other => Err(GpuError::InvalidArgument(format!(
            "unsupported `reduce_op` value `{}`",
            sanitize_terminal_text(other)
        ))),
    }
}

pub(super) fn parse_conv_padding(raw: Option<&str>) -> Result<ConvPadding, GpuError> {
    match raw {
        None | Some("valid") => Ok(ConvPadding::Valid),
        Some("same") => Ok(ConvPadding::Same),
        Some("full") => Ok(ConvPadding::Full),
        Some(other) => Err(GpuError::InvalidArgument(format!(
            "unsupported conv1d `padding` value `{}` (expected `valid`, `same`, or `full`)",
            sanitize_terminal_text(other)
        ))),
    }
}

pub(super) fn parse_fft_direction(raw: Option<&str>) -> Result<FftDirection, GpuError> {
    match raw {
        None | Some("forward") => Ok(FftDirection::Forward),
        Some("inverse") => Ok(FftDirection::Inverse),
        Some(other) => Err(GpuError::InvalidArgument(format!(
            "unsupported fft `direction` value `{}` (expected `forward` or `inverse`)",
            sanitize_terminal_text(other)
        ))),
    }
}

pub(super) fn split_complex_bins(bins: &[ComplexF32]) -> (Vec<f32>, Option<Vec<f32>>) {
    let mut real = Vec::with_capacity(bins.len());
    let mut imag = Vec::with_capacity(bins.len());
    for bin in bins {
        real.push(bin.re);
        imag.push(bin.im);
    }
    (real, Some(imag))
}

pub(super) fn expected_op_output_shape(
    request: &ComputeOpRequest,
    limits: &ComputeLimits,
) -> Result<(usize, bool), GpuError> {
    match request {
        ComputeOpRequest::Binary { op, lhs, rhs } => {
            if lhs.len() != rhs.len() {
                return Err(GpuError::InvalidArgument(format!(
                    "binary op requires equal vector lengths: a.len()={}, b.len()={}",
                    lhs.len(),
                    rhs.len()
                )));
            }
            if *op == BinaryOp::Dot {
                Ok((1, false))
            } else {
                Ok((lhs.len(), false))
            }
        }
        ComputeOpRequest::Reduce { .. } => Ok((1, false)),
        ComputeOpRequest::Stats { .. } => Ok((5, false)),
        ComputeOpRequest::Similarity { rows, query, .. } => {
            if rows.len().checked_rem(query.len()) != Some(0) {
                return Err(GpuError::InvalidArgument(format!(
                    "similarity requires `a.len()` ({}) to be a multiple of `b.len()` ({})",
                    rows.len(),
                    query.len()
                )));
            }
            Ok((rows.len().checked_div(query.len()).unwrap_or(0), false))
        }
        ComputeOpRequest::Matmul {
            lhs,
            rhs,
            rows,
            inner,
            cols,
        } => {
            let shape = limits.checked_matmul_shape(*rows, *inner, *cols, lhs.len(), rhs.len())?;
            Ok((shape.output_len, false))
        }
        ComputeOpRequest::Conv1d {
            signal,
            kernel,
            stride,
            padding,
        } => {
            let klen = kernel.len();
            let (pad_left, pad_right) = match padding {
                ConvPadding::Valid => (0, 0),
                ConvPadding::Same => {
                    let total = klen.saturating_sub(1);
                    let left = total.checked_div(2).unwrap_or(0);
                    (left, total.saturating_sub(left))
                }
                ConvPadding::Full => {
                    let edge = klen.saturating_sub(1);
                    (edge, edge)
                }
            };
            let shape =
                limits.checked_conv1d_shape(signal.len(), klen, *stride, pad_left, pad_right)?;
            Ok((shape.output_len, false))
        }
        ComputeOpRequest::Fft { real, imag, .. } => {
            if let Some(im_vec) = imag {
                if im_vec.len() != real.len() {
                    return Err(GpuError::InvalidArgument(format!(
                        "fft imaginary vector length ({}) must match real vector length ({})",
                        im_vec.len(),
                        real.len()
                    )));
                }
            }
            Ok((real.len(), true))
        }
        ComputeOpRequest::Eval { lhs, .. } => Ok((lhs.len(), false)),
    }
}

pub(super) fn gpu_input_schema_json() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["op"],
        "properties": {
            "op": {
                "type": "string",
                "enum": [
                    "info", "status", "warm",
                    "add", "sub", "mul", "div", "dot",
                    "reduce", "sum", "mean", "min", "max", "stats",
                    "cosine", "distance", "matmul", "conv1d", "fft", "eval",
                    "resident_alloc", "resident_append", "resident_read", "resident_free", "resident_list"
                ]
            },
            "a": { "type": "array", "items": { "type": "number" } },
            "b": { "type": "array", "items": { "type": "number" } },
            "a_buffer": { "type": "string" },
            "b_buffer": { "type": "string" },
            "complex_buffer": { "type": "string" },
            "complex_values": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["re", "im"],
                    "properties": {
                        "re": { "type": "number" },
                        "im": { "type": "number" }
                    }
                }
            },
            "buffer_id": { "type": "string" },
            "label": { "type": "string" },
            "store_as": { "type": "string" },
            "offset": { "type": "integer", "minimum": 0 },
            "limit": { "type": "integer", "minimum": 1 },
            "rows": { "type": "integer", "minimum": 1 },
            "inner": { "type": "integer", "minimum": 1 },
            "cols": { "type": "integer", "minimum": 1 },
            "stride": { "type": "integer", "minimum": 1 },
            "padding": { "type": "string", "enum": ["valid", "same", "full"] },
            "direction": { "type": "string", "enum": ["forward", "inverse"] },
            "reduce_op": { "type": "string", "enum": ["sum", "mean", "min", "max", "l2_norm"] },
            "expression": { "type": "string" },
            "device": { "type": "string", "enum": ["auto", "cpu", "worker", "vulkan", "gpu"] },
            "timeout_ms": { "type": "integer", "minimum": 100 }
        }
    })
}
