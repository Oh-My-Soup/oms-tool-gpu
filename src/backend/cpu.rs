//! Pure-Rust deterministic safe CPU compute backend (`SafeCpuComputeBackend`).
//!
//! Performs all pre-allocation limit checks, checked integer arithmetic, finite floating-point
//! validation, Welford variance, Cooley-Tukey radix-2 FFT, 1D convolution, matrix multiplication,
//! expression evaluation, and multi-stage kernel pipelines with zero `unsafe` code.

mod ops;

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use oms_sdk::CancelSignal;

use self::ops::{execute_conv1d, execute_eval, execute_fft, execute_matmul};
use crate::{
    backend::{
        ComputeBackendPort, ComputeOpOutput, ComputeOpRequest, KernelOpOutput, KernelOpRequest,
        supported_gpu_operations,
    },
    error::GpuError,
    expression::{CompiledExpression, ElementEvalContext},
    limits::{ComputeLimits, assert_all_finite_with_check, narrow_f64_to_finite_f32},
    types::{
        BackendState, BinaryOp, ComputeBackendKind, GpuDeviceInfo, ReduceOp, SimilarityOp,
        VectorStats,
    },
};

/// Human-readable identifier reported by [`SafeCpuComputeBackend`].
pub const SAFE_CPU_DEVICE_NAME: &str = "safe-cpu-f32";

/// Check cancellation and deadline every `CANCEL_CHECK_STRIDE` iterations to keep long loops
/// responsive.
pub(super) const CANCEL_CHECK_STRIDE: usize = 4_096;

/// Flips an atomic cancellation flag on [`Drop`] so an aborted or timed-out async caller never
/// leaves a `spawn_blocking` CPU task consuming CPU indefinitely.
struct AbortOnDrop(Arc<AtomicBool>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Shared per-call execution limits, cancellation signal, drop-abort flag, and deadline passed to
/// CPU kernels.
#[derive(Clone, Copy)]
pub(super) struct CpuExecContext<'ctx> {
    pub(super) limits: &'ctx ComputeLimits,
    pub(super) cancel: &'ctx CancelSignal,
    pub(super) aborted: Option<&'ctx AtomicBool>,
    pub(super) deadline: Option<Instant>,
}

impl CpuExecContext<'_> {
    pub(super) fn check_budget(self) -> Result<(), GpuError> {
        check_cancelled_or_timed_out(self.cancel, self.aborted, self.deadline)
    }
}

/// Deterministic pure-Rust safe CPU implementation of [`ComputeBackendPort`].
#[derive(Debug, Default)]
pub struct SafeCpuComputeBackend {
    warmed: AtomicBool,
}

impl SafeCpuComputeBackend {
    /// Construct a new deterministic pure-Rust CPU compute backend.
    pub fn new() -> Self {
        Self::default()
    }

    /// Execute a compute request synchronously (also invoked by the async [`ComputeBackendPort`]
    /// implementation).
    pub fn execute_op_sync(
        &self,
        request: &ComputeOpRequest,
        limits: &ComputeLimits,
        cancel: &CancelSignal,
    ) -> Result<ComputeOpOutput, GpuError> {
        self.warmed.store(true, Ordering::Relaxed);
        execute_op_with_limits(request, limits, cancel, None)
    }

    /// Execute a validated multi-stage kernel pipeline synchronously.
    pub fn execute_kernel_sync(
        &self,
        request: &KernelOpRequest,
        limits: &ComputeLimits,
        cancel: &CancelSignal,
    ) -> Result<KernelOpOutput, GpuError> {
        self.warmed.store(true, Ordering::Relaxed);
        execute_kernel_with_limits(request, limits, cancel, None)
    }
}

fn execute_op_with_limits(
    request: &ComputeOpRequest,
    limits: &ComputeLimits,
    cancel: &CancelSignal,
    aborted: Option<&AtomicBool>,
) -> Result<ComputeOpOutput, GpuError> {
    limits.validate()?;
    let deadline = Instant::now().checked_add(Duration::from_millis(limits.timeout_ms));
    check_cancelled_or_timed_out(cancel, aborted, deadline)?;

    let exec_ctx = CpuExecContext {
        limits,
        cancel,
        aborted,
        deadline,
    };
    match request {
        ComputeOpRequest::Binary { op, lhs, rhs } => execute_binary(*op, lhs, rhs, exec_ctx),
        ComputeOpRequest::Reduce { op, input } => execute_reduce(*op, input, exec_ctx),
        ComputeOpRequest::Stats { input } => execute_stats(input, exec_ctx),
        ComputeOpRequest::Similarity { op, rows, query } => {
            execute_similarity(*op, rows, query, exec_ctx)
        }
        ComputeOpRequest::Matmul {
            lhs,
            rhs,
            rows,
            inner,
            cols,
        } => execute_matmul(lhs, rhs, (*rows, *inner, *cols), exec_ctx),
        ComputeOpRequest::Conv1d {
            signal,
            kernel,
            stride,
            padding,
        } => execute_conv1d(signal, kernel, *stride, *padding, exec_ctx),
        ComputeOpRequest::Fft {
            real,
            imag,
            direction,
        } => execute_fft(real, imag.as_deref(), *direction, exec_ctx),
        ComputeOpRequest::Eval {
            expression,
            lhs,
            rhs,
        } => execute_eval(expression, lhs, rhs.as_deref(), exec_ctx),
    }
}

fn execute_kernel_with_limits(
    request: &KernelOpRequest,
    limits: &ComputeLimits,
    cancel: &CancelSignal,
    aborted: Option<&AtomicBool>,
) -> Result<KernelOpOutput, GpuError> {
    limits.validate()?;
    let deadline = Instant::now().checked_add(Duration::from_millis(limits.timeout_ms));
    check_cancelled_or_timed_out(cancel, aborted, deadline)?;

    if request.stages.is_empty() {
        return Err(GpuError::InvalidArgument(
            "kernel pipeline requires at least one expression stage".to_owned(),
        ));
    }
    if request.stages.len() > limits.max_pipeline_stages {
        return Err(GpuError::LimitExceeded(format!(
            "kernel pipeline has {} stages, exceeding max_pipeline_stages ({})",
            request.stages.len(),
            limits.max_pipeline_stages
        )));
    }

    let _lhs_bytes = limits.checked_element_bytes(request.lhs.len())?;
    assert_all_finite_with_check(&request.lhs, "a", CANCEL_CHECK_STRIDE, || {
        check_cancelled_or_timed_out(cancel, aborted, deadline)
    })?;
    if let Some(ref rhs) = request.rhs {
        let _rhs_bytes = limits.checked_element_bytes(rhs.len())?;
        if rhs.len() != request.lhs.len() {
            return Err(GpuError::InvalidArgument(format!(
                "kernel input `b` length ({}) must match `a` length ({})",
                rhs.len(),
                request.lhs.len()
            )));
        }
        assert_all_finite_with_check(rhs, "b", CANCEL_CHECK_STRIDE, || {
            check_cancelled_or_timed_out(cancel, aborted, deadline)
        })?;
    }

    let mut compiled = Vec::with_capacity(request.stages.len());
    let mut total_nodes: usize = 0;
    for stage_src in &request.stages {
        check_cancelled_or_timed_out(cancel, aborted, deadline)?;
        let expr = CompiledExpression::compile(stage_src, limits)?;
        total_nodes = total_nodes.checked_add(expr.node_count()).ok_or_else(|| {
            GpuError::LimitExceeded("pipeline AST node count overflows usize".to_owned())
        })?;
        compiled.push(expr);
    }

    // Re-verify dispatch budget independently inside the backend so direct callers cannot
    // bypass ComputeLimits.
    let validated = limits.checked_kernel_dispatch(
        request.lhs.len(),
        total_nodes,
        Some(request.dispatch.workgroups),
        Some(request.dispatch.workgroup_size),
        Some(request.dispatch.iterations),
    )?;

    let len = request.lhs.len();
    let mut current = request.lhs.clone();
    let mut scratch = vec![0.0_f32; len];
    let mut steps_executed: u64 = 0;

    for iter_idx in 0..validated.iterations {
        check_cancelled_or_timed_out(cancel, aborted, deadline)?;
        for expr in &compiled {
            let stage_cost = u64::try_from(expr.node_count()).unwrap_or(1);
            for (elem_idx, dst) in scratch.iter_mut().enumerate() {
                if elem_idx.checked_rem(CANCEL_CHECK_STRIDE) == Some(0) {
                    check_cancelled_or_timed_out(cancel, aborted, deadline)?;
                }
                let val_x = current.get(elem_idx).copied().ok_or_else(|| {
                    GpuError::InvalidArgument("kernel buffer index out of range".to_owned())
                })?;
                let val_y = match request.rhs.as_ref() {
                    Some(rhs_slice) => rhs_slice.get(elem_idx).copied().ok_or_else(|| {
                        GpuError::InvalidArgument(
                            "kernel secondary buffer index out of range".to_owned(),
                        )
                    })?,
                    None => 0.0,
                };
                let eval_ctx =
                    ElementEvalContext::from_indices(val_x, val_y, elem_idx, len, iter_idx)?;
                *dst = expr.evaluate_element(eval_ctx)?;
                steps_executed = steps_executed.checked_add(stage_cost).ok_or_else(|| {
                    GpuError::LimitExceeded("kernel step counter overflowed u64".to_owned())
                })?;
                if steps_executed > limits.max_step_budget {
                    return Err(GpuError::LimitExceeded(format!(
                        "kernel execution exceeded max_step_budget ({})",
                        limits.max_step_budget
                    )));
                }
            }
            std::mem::swap(&mut current, &mut scratch);
        }
    }

    assert_all_finite_with_check(&current, "kernel_output", CANCEL_CHECK_STRIDE, || {
        check_cancelled_or_timed_out(cancel, aborted, deadline)
    })?;

    Ok(KernelOpOutput {
        device_name: SAFE_CPU_DEVICE_NAME.to_owned(),
        backend: ComputeBackendKind::SafeCpu,
        values: current,
        steps_executed,
    })
}

#[async_trait]
impl ComputeBackendPort for SafeCpuComputeBackend {
    fn backend_kind(&self) -> ComputeBackendKind {
        ComputeBackendKind::SafeCpu
    }

    fn device_info(
        &self,
        limits: &ComputeLimits,
        resident_bytes: u64,
        resident_count: usize,
        allow_custom_kernels: bool,
    ) -> GpuDeviceInfo {
        let state = if self.warmed.load(Ordering::Relaxed) {
            BackendState::Warm
        } else {
            BackendState::Cold
        };
        GpuDeviceInfo {
            backend: ComputeBackendKind::SafeCpu,
            device_name: SAFE_CPU_DEVICE_NAME.to_owned(),
            state,
            worker_available: false,
            supports_custom_kernels: allow_custom_kernels,
            supported_ops: supported_gpu_operations(),
            limits: limits.clone(),
            resident_bytes_in_use: resident_bytes,
            resident_buffer_count: resident_count,
            note: Some("deterministic pure-Rust CPU compute backend".to_owned()),
        }
    }

    async fn warm(
        &self,
        limits: &ComputeLimits,
        resident_bytes: u64,
        resident_count: usize,
        allow_custom_kernels: bool,
    ) -> Result<GpuDeviceInfo, GpuError> {
        limits.validate()?;
        self.warmed.store(true, Ordering::Relaxed);
        Ok(self.device_info(limits, resident_bytes, resident_count, allow_custom_kernels))
    }

    fn manages_internal_deadline(&self) -> bool {
        true
    }

    async fn execute_op(
        &self,
        request: ComputeOpRequest,
        limits: &ComputeLimits,
        cancel: &CancelSignal,
    ) -> Result<ComputeOpOutput, GpuError> {
        limits.validate()?;
        if cancel.is_cancelled() {
            return Err(GpuError::Cancelled(
                "compute operation cancelled".to_owned(),
            ));
        }
        self.warmed.store(true, Ordering::Relaxed);
        let limits_owned = limits.clone();
        let cancel_owned = cancel.clone();
        let aborted = Arc::new(AtomicBool::new(false));
        let _abort_guard = AbortOnDrop(Arc::clone(&aborted));
        tokio::task::spawn_blocking(move || {
            execute_op_with_limits(&request, &limits_owned, &cancel_owned, Some(&aborted))
        })
        .await
        .map_err(|err| GpuError::Io(format!("cpu compute blocking task failed: {err}")))?
    }

    async fn execute_kernel(
        &self,
        request: KernelOpRequest,
        limits: &ComputeLimits,
        cancel: &CancelSignal,
    ) -> Result<KernelOpOutput, GpuError> {
        limits.validate()?;
        if cancel.is_cancelled() {
            return Err(GpuError::Cancelled(
                "compute operation cancelled".to_owned(),
            ));
        }
        self.warmed.store(true, Ordering::Relaxed);
        let limits_owned = limits.clone();
        let cancel_owned = cancel.clone();
        let aborted = Arc::new(AtomicBool::new(false));
        let _abort_guard = AbortOnDrop(Arc::clone(&aborted));
        tokio::task::spawn_blocking(move || {
            execute_kernel_with_limits(&request, &limits_owned, &cancel_owned, Some(&aborted))
        })
        .await
        .map_err(|err| GpuError::Io(format!("cpu kernel blocking task failed: {err}")))?
    }
}

pub(super) fn check_cancelled_or_timed_out(
    cancel: &CancelSignal,
    aborted: Option<&AtomicBool>,
    deadline: Option<Instant>,
) -> Result<(), GpuError> {
    if cancel.is_cancelled() || aborted.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err(GpuError::Cancelled(
            "compute operation cancelled".to_owned(),
        ));
    }
    if let Some(limit_time) = deadline {
        if Instant::now() >= limit_time {
            return Err(GpuError::TimedOut(
                "cpu compute operation exceeded deadline".to_owned(),
            ));
        }
    }
    Ok(())
}

pub(super) fn cpu_output(values: Vec<f32>, steps_executed: u64) -> ComputeOpOutput {
    ComputeOpOutput {
        device_name: SAFE_CPU_DEVICE_NAME.to_owned(),
        backend: ComputeBackendKind::SafeCpu,
        values,
        complex_values: None,
        stats: None,
        steps_executed,
    }
}

fn execute_binary(
    op: BinaryOp,
    lhs: &[f32],
    rhs: &[f32],
    exec_ctx: CpuExecContext<'_>,
) -> Result<ComputeOpOutput, GpuError> {
    let _lhs_bytes = exec_ctx.limits.checked_element_bytes(lhs.len())?;
    let _rhs_bytes = exec_ctx.limits.checked_element_bytes(rhs.len())?;
    if lhs.len() != rhs.len() {
        return Err(GpuError::InvalidArgument(format!(
            "binary op requires equal vector lengths: a.len()={}, b.len()={}",
            lhs.len(),
            rhs.len()
        )));
    }
    assert_all_finite_with_check(lhs, "a", CANCEL_CHECK_STRIDE, || exec_ctx.check_budget())?;
    assert_all_finite_with_check(rhs, "b", CANCEL_CHECK_STRIDE, || exec_ctx.check_budget())?;

    let steps = u64::try_from(lhs.len()).unwrap_or(u64::MAX);
    if steps > exec_ctx.limits.max_step_budget {
        return Err(GpuError::LimitExceeded(format!(
            "operation step count ({steps}) exceeds max_step_budget ({})",
            exec_ctx.limits.max_step_budget
        )));
    }

    if op == BinaryOp::Dot {
        let mut acc = 0.0_f64;
        for (idx, (lv, rv)) in lhs.iter().zip(rhs.iter()).enumerate() {
            if idx.checked_rem(CANCEL_CHECK_STRIDE) == Some(0) {
                exec_ctx.check_budget()?;
            }
            acc += f64::from(*lv) * f64::from(*rv);
        }
        let dot_val = narrow_f64_to_finite_f32(acc, "dot product")?;
        return Ok(cpu_output(vec![dot_val], steps));
    }

    let mut out = Vec::with_capacity(lhs.len());
    for (idx, (lv, rv)) in lhs.iter().zip(rhs.iter()).enumerate() {
        if idx.checked_rem(CANCEL_CHECK_STRIDE) == Some(0) {
            exec_ctx.check_budget()?;
        }
        let val = match op {
            BinaryOp::Add => *lv + *rv,
            BinaryOp::Sub => *lv - *rv,
            BinaryOp::Mul => *lv * *rv,
            BinaryOp::Div => {
                if *rv == 0.0 {
                    return Err(GpuError::DivisionByZero(format!(
                        "division by zero at index {idx}"
                    )));
                }
                *lv / *rv
            }
            BinaryOp::Dot => 0.0,
        };
        if !val.is_finite() {
            return Err(GpuError::NonFiniteValue(format!(
                "binary op produced non-finite f32 at index {idx}"
            )));
        }
        out.push(val);
    }

    Ok(cpu_output(out, steps))
}

fn execute_reduce(
    op: ReduceOp,
    input: &[f32],
    exec_ctx: CpuExecContext<'_>,
) -> Result<ComputeOpOutput, GpuError> {
    let _bytes = exec_ctx.limits.checked_element_bytes(input.len())?;
    assert_all_finite_with_check(input, "a", CANCEL_CHECK_STRIDE, || exec_ctx.check_budget())?;
    let steps = u64::try_from(input.len()).unwrap_or(u64::MAX);
    if steps > exec_ctx.limits.max_step_budget {
        return Err(GpuError::LimitExceeded(format!(
            "reduce step count ({steps}) exceeds max_step_budget ({})",
            exec_ctx.limits.max_step_budget
        )));
    }

    let result = match op {
        ReduceOp::Sum => {
            let mut sum = 0.0_f64;
            for (idx, val) in input.iter().enumerate() {
                if idx.checked_rem(CANCEL_CHECK_STRIDE) == Some(0) {
                    exec_ctx.check_budget()?;
                }
                sum += f64::from(*val);
            }
            narrow_f64_to_finite_f32(sum, "sum")?
        }
        ReduceOp::Mean => {
            let mut sum = 0.0_f64;
            for (idx, val) in input.iter().enumerate() {
                if idx.checked_rem(CANCEL_CHECK_STRIDE) == Some(0) {
                    exec_ctx.check_budget()?;
                }
                sum += f64::from(*val);
            }
            let len_u32 = u32::try_from(input.len()).map_err(|_| {
                GpuError::LimitExceeded("vector length exceeds u32 for mean".to_owned())
            })?;
            narrow_f64_to_finite_f32(sum / f64::from(len_u32), "mean")?
        }
        ReduceOp::Min => {
            let mut best = input.first().copied().ok_or_else(|| {
                GpuError::InvalidArgument("min requires non-empty input".to_owned())
            })?;
            for (idx, val) in input.iter().enumerate().skip(1) {
                if idx.checked_rem(CANCEL_CHECK_STRIDE) == Some(0) {
                    exec_ctx.check_budget()?;
                }
                if *val < best {
                    best = *val;
                }
            }
            best
        }
        ReduceOp::Max => {
            let mut best = input.first().copied().ok_or_else(|| {
                GpuError::InvalidArgument("max requires non-empty input".to_owned())
            })?;
            for (idx, val) in input.iter().enumerate().skip(1) {
                if idx.checked_rem(CANCEL_CHECK_STRIDE) == Some(0) {
                    exec_ctx.check_budget()?;
                }
                if *val > best {
                    best = *val;
                }
            }
            best
        }
        ReduceOp::L2Norm => {
            let mut sum_sq = 0.0_f64;
            for (idx, val) in input.iter().enumerate() {
                if idx.checked_rem(CANCEL_CHECK_STRIDE) == Some(0) {
                    exec_ctx.check_budget()?;
                }
                let fv = f64::from(*val);
                sum_sq += fv * fv;
            }
            narrow_f64_to_finite_f32(sum_sq.sqrt(), "l2_norm")?
        }
    };

    Ok(cpu_output(vec![result], steps))
}

fn sift_down_max_heap<F>(
    buf: &mut [f32],
    mut root: usize,
    end: usize,
    ops_since_check: &mut usize,
    check_budget: &mut F,
) -> Result<(), GpuError>
where
    F: FnMut() -> Result<(), GpuError>,
{
    loop {
        *ops_since_check = ops_since_check.saturating_add(1);
        if *ops_since_check >= CANCEL_CHECK_STRIDE {
            check_budget()?;
            *ops_since_check = 0;
        }
        let Some(left) = root.checked_mul(2).and_then(|dbl| dbl.checked_add(1)) else {
            return Ok(());
        };
        if left >= end {
            return Ok(());
        }
        let mut swap_idx = root;
        let Some(&root_val) = buf.get(root) else {
            return Ok(());
        };
        let mut best_val = root_val;
        if let Some(&left_val) = buf.get(left) {
            if left_val.total_cmp(&best_val).is_gt() {
                swap_idx = left;
                best_val = left_val;
            }
        }
        if let Some(right) = left.checked_add(1) {
            if right < end {
                if let Some(&right_val) = buf.get(right) {
                    if right_val.total_cmp(&best_val).is_gt() {
                        swap_idx = right;
                    }
                }
            }
        }
        if swap_idx == root {
            return Ok(());
        }
        buf.swap(root, swap_idx);
        root = swap_idx;
    }
}

fn select_median_heapsort<F>(working: &mut [f32], check_budget: &mut F) -> Result<f64, GpuError>
where
    F: FnMut() -> Result<(), GpuError>,
{
    let count = working.len();
    if count == 0 {
        return Err(GpuError::InvalidArgument(
            "stats requires non-empty input".to_owned(),
        ));
    }
    if count == 1 {
        return Ok(f64::from(working.first().copied().unwrap_or(0.0)));
    }

    let mut ops_since_check: usize = 0;
    let first_parent = count.checked_div(2).unwrap_or(0);
    for start in (0..first_parent).rev() {
        sift_down_max_heap(working, start, count, &mut ops_since_check, check_budget)?;
    }

    let mid = count.checked_div(2).unwrap_or(0);
    let stop_after = mid.saturating_add(1);
    for end in (stop_after..count).rev() {
        working.swap(0, end);
        sift_down_max_heap(working, 0, end, &mut ops_since_check, check_budget)?;
    }

    let high = f64::from(working.first().copied().unwrap_or(0.0));
    if count.checked_rem(2) == Some(1) {
        Ok(high)
    } else {
        working.swap(0, mid);
        sift_down_max_heap(working, 0, mid, &mut ops_since_check, check_budget)?;
        let low = f64::from(working.first().copied().unwrap_or(0.0));
        Ok(f64::midpoint(low, high))
    }
}

fn execute_stats(input: &[f32], exec_ctx: CpuExecContext<'_>) -> Result<ComputeOpOutput, GpuError> {
    let count = input.len();
    let estimated_steps = exec_ctx.limits.checked_stats_steps(count)?;
    assert_all_finite_with_check(input, "a", CANCEL_CHECK_STRIDE, || exec_ctx.check_budget())?;
    let count_u32 = u32::try_from(count)
        .map_err(|_| GpuError::LimitExceeded("stats input length exceeds u32".to_owned()))?;

    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut mean_acc = 0.0_f64;
    let mut m2_acc = 0.0_f64;
    let mut min_val = input
        .first()
        .copied()
        .ok_or_else(|| GpuError::InvalidArgument("stats requires non-empty input".to_owned()))?;
    let mut max_val = min_val;

    for (idx, val) in input.iter().enumerate() {
        if idx.checked_rem(CANCEL_CHECK_STRIDE) == Some(0) {
            exec_ctx.check_budget()?;
        }
        let fv = f64::from(*val);
        sum += fv;
        sum_sq += fv * fv;
        if *val < min_val {
            min_val = *val;
        }
        if *val > max_val {
            max_val = *val;
        }
        let step_u32 = u32::try_from(idx.saturating_add(1))
            .map_err(|_| GpuError::LimitExceeded("stats index exceeds u32".to_owned()))?;
        let delta = fv - mean_acc;
        mean_acc += delta / f64::from(step_u32);
        let delta2 = fv - mean_acc;
        m2_acc += delta * delta2;
    }

    // Copy into working median buffer in cancellable chunks, then run worst-case O(n log n)
    // iterative partial max-heapsort with periodic cancellation and deadline checks.
    let mut working = Vec::with_capacity(count);
    for chunk in input.chunks(CANCEL_CHECK_STRIDE) {
        exec_ctx.check_budget()?;
        working.extend_from_slice(chunk);
    }
    let median_f64 = select_median_heapsort(&mut working, &mut || exec_ctx.check_budget())?;

    let variance_f64 = (m2_acc / f64::from(count_u32)).max(0.0);
    let stats = VectorStats {
        count,
        sum: narrow_f64_to_finite_f32(sum, "stats.sum")?,
        mean: narrow_f64_to_finite_f32(mean_acc, "stats.mean")?,
        variance: narrow_f64_to_finite_f32(variance_f64, "stats.variance")?,
        std_dev: narrow_f64_to_finite_f32(variance_f64.sqrt(), "stats.std_dev")?,
        min: min_val,
        max: max_val,
        median: narrow_f64_to_finite_f32(median_f64, "stats.median")?,
        l2_norm: narrow_f64_to_finite_f32(sum_sq.sqrt(), "stats.l2_norm")?,
    };

    Ok(ComputeOpOutput {
        device_name: SAFE_CPU_DEVICE_NAME.to_owned(),
        backend: ComputeBackendKind::SafeCpu,
        values: vec![
            stats.mean,
            stats.std_dev,
            stats.min,
            stats.median,
            stats.max,
        ],
        complex_values: None,
        stats: Some(stats),
        steps_executed: estimated_steps,
    })
}

fn execute_similarity(
    op: SimilarityOp,
    rows: &[f32],
    query: &[f32],
    exec_ctx: CpuExecContext<'_>,
) -> Result<ComputeOpOutput, GpuError> {
    let _rows_bytes = exec_ctx.limits.checked_element_bytes(rows.len())?;
    let _query_bytes = exec_ctx.limits.checked_element_bytes(query.len())?;
    if rows.len().checked_rem(query.len()) != Some(0) {
        return Err(GpuError::InvalidArgument(format!(
            "similarity requires `a.len()` ({}) to be a multiple of `b.len()` ({})",
            rows.len(),
            query.len()
        )));
    }
    assert_all_finite_with_check(rows, "a", CANCEL_CHECK_STRIDE, || exec_ctx.check_budget())?;
    assert_all_finite_with_check(query, "b", CANCEL_CHECK_STRIDE, || exec_ctx.check_budget())?;

    let row_count = rows.len().checked_div(query.len()).unwrap_or(0);
    let steps = u64::try_from(rows.len()).unwrap_or(u64::MAX);
    if steps > exec_ctx.limits.max_step_budget {
        return Err(GpuError::LimitExceeded(format!(
            "similarity step count ({steps}) exceeds max_step_budget ({})",
            exec_ctx.limits.max_step_budget
        )));
    }

    let mut out = Vec::with_capacity(row_count);
    let mut ops_since_check: usize = 0;
    match op {
        SimilarityOp::Distance => {
            for row_slice in rows.chunks_exact(query.len()) {
                let mut sq_dist = 0.0_f64;
                for (rv, qv) in row_slice.iter().zip(query.iter()) {
                    ops_since_check = ops_since_check.saturating_add(1);
                    if ops_since_check >= CANCEL_CHECK_STRIDE {
                        exec_ctx.check_budget()?;
                        ops_since_check = 0;
                    }
                    let diff = f64::from(*rv) - f64::from(*qv);
                    sq_dist += diff * diff;
                }
                out.push(narrow_f64_to_finite_f32(sq_dist.sqrt(), "distance")?);
            }
        }
        SimilarityOp::Cosine => {
            let mut query_norm_sq = 0.0_f64;
            for qv in query {
                ops_since_check = ops_since_check.saturating_add(1);
                if ops_since_check >= CANCEL_CHECK_STRIDE {
                    exec_ctx.check_budget()?;
                    ops_since_check = 0;
                }
                let fq = f64::from(*qv);
                query_norm_sq += fq * fq;
            }
            let query_norm = query_norm_sq.sqrt();
            for row_slice in rows.chunks_exact(query.len()) {
                if query_norm == 0.0 {
                    ops_since_check = ops_since_check.saturating_add(1);
                    if ops_since_check >= CANCEL_CHECK_STRIDE {
                        exec_ctx.check_budget()?;
                        ops_since_check = 0;
                    }
                    out.push(0.0);
                    continue;
                }
                let mut row_norm_sq = 0.0_f64;
                let mut dot = 0.0_f64;
                for (rv, qv) in row_slice.iter().zip(query.iter()) {
                    ops_since_check = ops_since_check.saturating_add(1);
                    if ops_since_check >= CANCEL_CHECK_STRIDE {
                        exec_ctx.check_budget()?;
                        ops_since_check = 0;
                    }
                    let fr = f64::from(*rv);
                    let fq = f64::from(*qv);
                    row_norm_sq += fr * fr;
                    dot += fr * fq;
                }
                let row_norm = row_norm_sq.sqrt();
                if row_norm == 0.0 {
                    out.push(0.0);
                } else {
                    let cos_val = dot / (row_norm * query_norm);
                    out.push(narrow_f64_to_finite_f32(cos_val, "cosine")?);
                }
            }
        }
    }

    Ok(cpu_output(out, steps))
}
