//! Wire frames, bounded NDJSON framing, and fail-closed request/response validation for
//! [`super::ConfinedComputeWorker`].

use std::time::Instant;

use oms_sdk::CancelSignal;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt as _, AsyncRead, AsyncWrite, AsyncWriteExt as _, BufReader};

use crate::{
    backend::{ComputeOpRequest, KernelOpRequest},
    error::GpuError,
    expression::CompiledExpression,
    limits::{ComputeLimits, assert_all_finite_with_check},
    types::{BinaryOp, ComplexF32, ConvPadding, VectorStats},
};

/// Check cooperative cancellation and deadline every `VALIDATION_CANCEL_STRIDE` elements during
/// worker request/response validation loops.
pub(super) const VALIDATION_CANCEL_STRIDE: usize = 4_096;

/// Check cooperative cancellation and deadline inside worker pre/post validation loops.
pub(super) fn check_worker_cancel_or_deadline(
    cancel: &CancelSignal,
    deadline: Option<Instant>,
) -> Result<(), GpuError> {
    if cancel.is_cancelled() {
        return Err(GpuError::Cancelled(
            "confined worker request cancelled".to_owned(),
        ));
    }
    if let Some(limit_time) = deadline {
        if Instant::now() >= limit_time {
            return Err(GpuError::TimedOut(
                "confined worker request exceeded deadline".to_owned(),
            ));
        }
    }
    Ok(())
}

/// NDJSON request frame sent from host to confined compute worker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerRequestFrame {
    /// Initialize or probe the worker device.
    Warm {
        /// Monotonic request correlation identifier.
        request_id: u64,
    },
    /// Execute a bounded compute operation.
    Compute {
        /// Monotonic request correlation identifier.
        request_id: u64,
        /// Operation payload.
        request: ComputeOpRequest,
    },
    /// Execute a bounded kernel pipeline.
    Kernel {
        /// Monotonic request correlation identifier.
        request_id: u64,
        /// Kernel payload.
        request: KernelOpRequest,
    },
}

/// NDJSON response frame received from a confined compute worker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerResponseFrame {
    /// Worker ready/warm acknowledgment.
    Ready {
        /// Matching request correlation identifier.
        request_id: u64,
        /// Worker-reported device name (sanitized by the host).
        device_name: String,
        /// Optional diagnostic note (sanitized by the host).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        note: Option<String>,
    },
    /// Compute or kernel execution result.
    Result {
        /// Matching request correlation identifier.
        request_id: u64,
        /// Worker-reported device name (sanitized by the host).
        device_name: String,
        /// Output `f32` vector (validated finite and shape-checked by the host).
        values: Vec<f32>,
        /// Optional complex FFT bins (validated finite by the host).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        complex_values: Option<Vec<ComplexF32>>,
        /// Optional descriptive statistics (validated finite by the host).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stats: Option<VectorStats>,
        /// Worker-reported executed step count.
        #[serde(default)]
        steps_executed: u64,
    },
    /// Worker-reported execution failure.
    Error {
        /// Matching request correlation identifier.
        request_id: u64,
        /// Untrusted error text (sanitized by the host before returning).
        message: String,
    },
}

impl WorkerResponseFrame {
    /// Return the correlation `request_id` carried by this response frame.
    pub(super) fn request_id(&self) -> u64 {
        match self {
            Self::Ready { request_id, .. }
            | Self::Result { request_id, .. }
            | Self::Error { request_id, .. } => *request_id,
        }
    }
}

/// Read a single `\n`-terminated line without ever buffering more than `max_bytes` bytes.
async fn read_bounded_ndjson_line<R>(
    reader: &mut BufReader<R>,
    max_bytes: usize,
) -> Result<Vec<u8>, GpuError>
where
    R: AsyncRead + Unpin,
{
    let mut line = Vec::new();
    loop {
        let available = reader
            .fill_buf()
            .await
            .map_err(|err| GpuError::TransportClosed(format!("worker stdout read error: {err}")))?;
        if available.is_empty() {
            if line.is_empty() {
                return Err(GpuError::TransportClosed(
                    "worker closed stdout before responding".to_owned(),
                ));
            }
            return Ok(line);
        }

        if let Some(newline_pos) = available.iter().position(|byte| *byte == b'\n') {
            let take_len = newline_pos.saturating_add(1);
            let next_total = line
                .len()
                .checked_add(take_len)
                .ok_or_else(|| GpuError::WorkerProtocol("frame length overflow".to_owned()))?;
            if next_total > max_bytes {
                return Err(GpuError::WorkerProtocol(format!(
                    "worker response frame exceeded max_worker_frame_bytes ({max_bytes})"
                )));
            }
            if let Some(chunk) = available.get(..newline_pos) {
                line.extend_from_slice(chunk);
            }
            reader.consume(take_len);
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            return Ok(line);
        }

        let avail_len = available.len();
        let next_total = line
            .len()
            .checked_add(avail_len)
            .ok_or_else(|| GpuError::WorkerProtocol("frame length overflow".to_owned()))?;
        if next_total > max_bytes {
            return Err(GpuError::WorkerProtocol(format!(
                "worker response frame exceeded max_worker_frame_bytes ({max_bytes})"
            )));
        }
        line.extend_from_slice(available);
        reader.consume(avail_len);
    }
}

/// Serialize, transmit, and receive one bounded NDJSON request/response round-trip.
pub(super) async fn exchange_ndjson_frame<R, W>(
    writer: &mut W,
    reader: &mut BufReader<R>,
    frame: &WorkerRequestFrame,
    max_frame_bytes: usize,
) -> Result<WorkerResponseFrame, GpuError>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let mut payload = serde_json::to_vec(frame).map_err(|err| {
        GpuError::WorkerProtocol(format!("failed to serialize worker request: {err}"))
    })?;
    if payload.len().saturating_add(1) > max_frame_bytes {
        return Err(GpuError::LimitExceeded(format!(
            "worker request size ({} bytes) exceeds max_worker_frame_bytes ({max_frame_bytes})",
            payload.len()
        )));
    }
    payload.push(b'\n');

    writer
        .write_all(&payload)
        .await
        .map_err(|err| GpuError::TransportClosed(format!("worker stdin write error: {err}")))?;
    writer
        .flush()
        .await
        .map_err(|err| GpuError::TransportClosed(format!("worker stdin flush error: {err}")))?;

    let raw_line = read_bounded_ndjson_line(reader, max_frame_bytes).await?;
    serde_json::from_slice::<WorkerResponseFrame>(&raw_line)
        .map_err(|err| GpuError::WorkerProtocol(format!("malformed worker JSON response: {err}")))
}

/// Validate worker-returned [`VectorStats`] fields are all finite.
pub(super) fn validate_worker_stats(stats: &VectorStats) -> Result<(), GpuError> {
    let fields = [
        stats.sum,
        stats.mean,
        stats.variance,
        stats.std_dev,
        stats.min,
        stats.max,
        stats.median,
        stats.l2_norm,
    ];
    assert_all_finite_with_check(&fields, "worker_stats", VALIDATION_CANCEL_STRIDE, || Ok(()))
}

/// Validate worker-returned complex FFT bins have the expected length and finite components,
/// checking cooperative cancellation and deadline periodically.
pub(super) fn validate_worker_complex(
    bins: &[ComplexF32],
    expected_len: usize,
    cancel: &CancelSignal,
    deadline: Option<Instant>,
) -> Result<(), GpuError> {
    if bins.len() != expected_len {
        return Err(GpuError::WorkerProtocol(format!(
            "worker returned {} FFT bins, expected {expected_len}",
            bins.len()
        )));
    }
    for (idx, bin) in bins.iter().enumerate() {
        if idx.checked_rem(VALIDATION_CANCEL_STRIDE) == Some(0) {
            check_worker_cancel_or_deadline(cancel, deadline)?;
        }
        if !bin.re.is_finite() || !bin.im.is_finite() {
            return Err(GpuError::NonFiniteValue(format!(
                "worker returned non-finite complex bin at index {idx}"
            )));
        }
    }
    Ok(())
}

/// Validated worker op request along with expected output dimensions.
pub(super) struct ValidatedWorkerOp {
    pub(super) request: ComputeOpRequest,
    pub(super) expected_len: usize,
    pub(super) is_fft: bool,
    pub(super) expected_stats_count: Option<usize>,
}

/// Enforce `limits.max_step_budget` on an operation's scalar step count.
fn check_step_budget(steps: u64, label: &str, limits: &ComputeLimits) -> Result<(), GpuError> {
    if steps > limits.max_step_budget {
        return Err(GpuError::LimitExceeded(format!(
            "{label} step count ({steps}) exceeds max_step_budget ({})",
            limits.max_step_budget
        )));
    }
    Ok(())
}

/// Validate all inputs, pre-allocation bounds, finiteness, and expressions before dispatching to
/// an external worker, respecting cooperative cancellation and deadline checks.
pub(super) fn validate_and_normalize_op_request(
    request: ComputeOpRequest,
    limits: &ComputeLimits,
    cancel: &CancelSignal,
    deadline: Option<Instant>,
) -> Result<ValidatedWorkerOp, GpuError> {
    check_worker_cancel_or_deadline(cancel, deadline)?;
    match request {
        ComputeOpRequest::Binary { op, lhs, rhs } => {
            let _lhs_bytes = limits.checked_element_bytes(lhs.len())?;
            let _rhs_bytes = limits.checked_element_bytes(rhs.len())?;
            if lhs.len() != rhs.len() {
                return Err(GpuError::InvalidArgument(
                    "binary op requires equal input vector lengths".to_owned(),
                ));
            }
            let steps = u64::try_from(lhs.len()).unwrap_or(u64::MAX);
            check_step_budget(steps, "binary op", limits)?;
            assert_all_finite_with_check(&lhs, "a", VALIDATION_CANCEL_STRIDE, || {
                check_worker_cancel_or_deadline(cancel, deadline)
            })?;
            assert_all_finite_with_check(&rhs, "b", VALIDATION_CANCEL_STRIDE, || {
                check_worker_cancel_or_deadline(cancel, deadline)
            })?;
            if op == BinaryOp::Div {
                for (idx, &val) in rhs.iter().enumerate() {
                    if idx.checked_rem(VALIDATION_CANCEL_STRIDE) == Some(0) {
                        check_worker_cancel_or_deadline(cancel, deadline)?;
                    }
                    if val == 0.0 {
                        return Err(GpuError::DivisionByZero(
                            "division by zero in binary op".to_owned(),
                        ));
                    }
                }
            }
            let expected_len = if op == BinaryOp::Dot { 1 } else { lhs.len() };
            Ok(ValidatedWorkerOp {
                request: ComputeOpRequest::Binary { op, lhs, rhs },
                expected_len,
                is_fft: false,
                expected_stats_count: None,
            })
        }
        ComputeOpRequest::Reduce { op, input } => {
            let _bytes = limits.checked_element_bytes(input.len())?;
            let steps = u64::try_from(input.len()).unwrap_or(u64::MAX);
            check_step_budget(steps, "reduce", limits)?;
            assert_all_finite_with_check(&input, "a", VALIDATION_CANCEL_STRIDE, || {
                check_worker_cancel_or_deadline(cancel, deadline)
            })?;
            Ok(ValidatedWorkerOp {
                request: ComputeOpRequest::Reduce { op, input },
                expected_len: 1,
                is_fft: false,
                expected_stats_count: None,
            })
        }
        ComputeOpRequest::Stats { input } => {
            let _steps = limits.checked_stats_steps(input.len())?;
            assert_all_finite_with_check(&input, "a", VALIDATION_CANCEL_STRIDE, || {
                check_worker_cancel_or_deadline(cancel, deadline)
            })?;
            let count = input.len();
            Ok(ValidatedWorkerOp {
                request: ComputeOpRequest::Stats { input },
                expected_len: 5,
                is_fft: false,
                expected_stats_count: Some(count),
            })
        }
        ComputeOpRequest::Similarity { op, rows, query } => {
            let _rows_bytes = limits.checked_element_bytes(rows.len())?;
            let _query_bytes = limits.checked_element_bytes(query.len())?;
            if rows.len().checked_rem(query.len()) != Some(0) {
                return Err(GpuError::InvalidArgument(
                    "similarity rows length must be a multiple of query length".to_owned(),
                ));
            }
            let steps = u64::try_from(rows.len()).unwrap_or(u64::MAX);
            check_step_budget(steps, "similarity", limits)?;
            assert_all_finite_with_check(&rows, "a", VALIDATION_CANCEL_STRIDE, || {
                check_worker_cancel_or_deadline(cancel, deadline)
            })?;
            assert_all_finite_with_check(&query, "b", VALIDATION_CANCEL_STRIDE, || {
                check_worker_cancel_or_deadline(cancel, deadline)
            })?;
            let expected_len = rows.len().checked_div(query.len()).unwrap_or(0);
            Ok(ValidatedWorkerOp {
                request: ComputeOpRequest::Similarity { op, rows, query },
                expected_len,
                is_fft: false,
                expected_stats_count: None,
            })
        }
        ComputeOpRequest::Matmul {
            lhs,
            rhs,
            rows,
            inner,
            cols,
        } => {
            let shape = limits.checked_matmul_shape(rows, inner, cols, lhs.len(), rhs.len())?;
            assert_all_finite_with_check(&lhs, "a", VALIDATION_CANCEL_STRIDE, || {
                check_worker_cancel_or_deadline(cancel, deadline)
            })?;
            assert_all_finite_with_check(&rhs, "b", VALIDATION_CANCEL_STRIDE, || {
                check_worker_cancel_or_deadline(cancel, deadline)
            })?;
            Ok(ValidatedWorkerOp {
                request: ComputeOpRequest::Matmul {
                    lhs,
                    rhs,
                    rows,
                    inner,
                    cols,
                },
                expected_len: shape.output_len,
                is_fft: false,
                expected_stats_count: None,
            })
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
                limits.checked_conv1d_shape(signal.len(), klen, stride, pad_left, pad_right)?;
            assert_all_finite_with_check(&signal, "a", VALIDATION_CANCEL_STRIDE, || {
                check_worker_cancel_or_deadline(cancel, deadline)
            })?;
            assert_all_finite_with_check(&kernel, "b", VALIDATION_CANCEL_STRIDE, || {
                check_worker_cancel_or_deadline(cancel, deadline)
            })?;
            Ok(ValidatedWorkerOp {
                request: ComputeOpRequest::Conv1d {
                    signal,
                    kernel,
                    stride,
                    padding,
                },
                expected_len: shape.output_len,
                is_fft: false,
                expected_stats_count: None,
            })
        }
        ComputeOpRequest::Fft {
            real,
            imag,
            direction,
        } => {
            let _ops = limits.checked_fft_len(real.len())?;
            assert_all_finite_with_check(&real, "a", VALIDATION_CANCEL_STRIDE, || {
                check_worker_cancel_or_deadline(cancel, deadline)
            })?;
            if let Some(ref im_vec) = imag {
                if im_vec.len() != real.len() {
                    return Err(GpuError::InvalidArgument(
                        "fft imaginary vector length must match real vector length".to_owned(),
                    ));
                }
                assert_all_finite_with_check(im_vec, "b", VALIDATION_CANCEL_STRIDE, || {
                    check_worker_cancel_or_deadline(cancel, deadline)
                })?;
            }
            let expected_len = real.len();
            Ok(ValidatedWorkerOp {
                request: ComputeOpRequest::Fft {
                    real,
                    imag,
                    direction,
                },
                expected_len,
                is_fft: true,
                expected_stats_count: None,
            })
        }
        ComputeOpRequest::Eval {
            expression,
            lhs,
            rhs,
        } => {
            let _bytes = limits.checked_element_bytes(lhs.len())?;
            assert_all_finite_with_check(&lhs, "a", VALIDATION_CANCEL_STRIDE, || {
                check_worker_cancel_or_deadline(cancel, deadline)
            })?;
            if let Some(ref rhs_vec) = rhs {
                let _rhs_bytes = limits.checked_element_bytes(rhs_vec.len())?;
                if rhs_vec.len() != lhs.len() {
                    return Err(GpuError::InvalidArgument(
                        "eval secondary vector length must match primary vector length".to_owned(),
                    ));
                }
                assert_all_finite_with_check(rhs_vec, "b", VALIDATION_CANCEL_STRIDE, || {
                    check_worker_cancel_or_deadline(cancel, deadline)
                })?;
            }
            let compiled = CompiledExpression::compile(&expression, limits)?;
            let len_u64 = u64::try_from(lhs.len()).unwrap_or(u64::MAX);
            let nodes_u64 = u64::try_from(compiled.node_count()).unwrap_or(1);
            let estimated_steps = len_u64.checked_mul(nodes_u64).ok_or_else(|| {
                GpuError::LimitExceeded("eval step budget overflows u64".to_owned())
            })?;
            check_step_budget(estimated_steps, "eval", limits)?;
            let expected_len = lhs.len();
            Ok(ValidatedWorkerOp {
                request: ComputeOpRequest::Eval {
                    expression: compiled.canonical_source().to_owned(),
                    lhs,
                    rhs,
                },
                expected_len,
                is_fft: false,
                expected_stats_count: None,
            })
        }
    }
}

/// Validate and canonicalize a [`KernelOpRequest`] before transmitting it to an external worker,
/// respecting cooperative cancellation and deadline checks.
pub(super) fn validate_and_normalize_kernel_request(
    request: KernelOpRequest,
    limits: &ComputeLimits,
    cancel: &CancelSignal,
    deadline: Option<Instant>,
) -> Result<(KernelOpRequest, usize), GpuError> {
    check_worker_cancel_or_deadline(cancel, deadline)?;
    if request.stages.is_empty() || request.stages.len() > limits.max_pipeline_stages {
        return Err(GpuError::LimitExceeded(format!(
            "kernel pipeline stage count ({}) must be in 1..={}",
            request.stages.len(),
            limits.max_pipeline_stages
        )));
    }
    let expected_len = request.lhs.len();
    let _bytes = limits.checked_element_bytes(expected_len)?;
    assert_all_finite_with_check(&request.lhs, "a", VALIDATION_CANCEL_STRIDE, || {
        check_worker_cancel_or_deadline(cancel, deadline)
    })?;
    if let Some(ref rhs) = request.rhs {
        if rhs.len() != expected_len {
            return Err(GpuError::InvalidArgument(
                "kernel secondary vector length must match primary vector length".to_owned(),
            ));
        }
        assert_all_finite_with_check(rhs, "b", VALIDATION_CANCEL_STRIDE, || {
            check_worker_cancel_or_deadline(cancel, deadline)
        })?;
    }
    let mut canonical_stages = Vec::with_capacity(request.stages.len());
    let mut total_nodes: usize = 0;
    for stage_src in &request.stages {
        check_worker_cancel_or_deadline(cancel, deadline)?;
        let compiled = CompiledExpression::compile(stage_src, limits)?;
        total_nodes = total_nodes
            .checked_add(compiled.node_count())
            .ok_or_else(|| {
                GpuError::LimitExceeded("pipeline AST node count overflow".to_owned())
            })?;
        canonical_stages.push(compiled.canonical_source().to_owned());
    }
    let dispatch = limits.checked_kernel_dispatch(
        expected_len,
        total_nodes,
        Some(request.dispatch.workgroups),
        Some(request.dispatch.workgroup_size),
        Some(request.dispatch.iterations),
    )?;
    Ok((
        KernelOpRequest {
            stages: canonical_stages,
            lhs: request.lhs,
            rhs: request.rhs,
            dispatch,
        },
        expected_len,
    ))
}
