//! Pluggable compute backend port ([`ComputeBackendPort`]), pure-Rust safe CPU backend
//! ([`SafeCpuComputeBackend`]), and confined external compute worker adapter
//! ([`ConfinedComputeWorker`]).

pub mod cpu;
pub mod worker;

use async_trait::async_trait;
use oms_sdk::CancelSignal;
use serde::{Deserialize, Serialize};

pub use self::{
    cpu::SafeCpuComputeBackend,
    worker::{
        ConfinedComputeWorker, ConfinedWorkerConfig, DuplexWorkerTransport,
        OsConfinedWorkerTransport, WorkerRequestFrame, WorkerResponseFrame, WorkerTransport,
        build_worker_confinement_policy, worker_stdio_config,
    },
};
use crate::{
    error::GpuError,
    limits::{ComputeLimits, ValidatedDispatchBudget},
    types::{
        BinaryOp, ComplexF32, ComputeBackendKind, ConvPadding, FftDirection, GpuDeviceInfo,
        ReduceOp, SimilarityOp, VectorStats,
    },
};

/// Canonical list of operations supported by [`crate::GpuTool`].
pub fn supported_gpu_operations() -> Vec<String> {
    [
        "info",
        "status",
        "warm",
        "add",
        "sub",
        "mul",
        "div",
        "dot",
        "reduce",
        "sum",
        "mean",
        "min",
        "max",
        "stats",
        "cosine",
        "distance",
        "matmul",
        "conv1d",
        "fft",
        "eval",
        "resident_alloc",
        "resident_append",
        "resident_read",
        "resident_free",
        "resident_list",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}

/// Structured compute operation request dispatched to a [`ComputeBackendPort`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ComputeOpRequest {
    /// Elementwise binary vector operation or scalar inner product (`dot`).
    Binary {
        /// Binary operation variant.
        op: BinaryOp,
        /// Left input vector `a`.
        lhs: Vec<f32>,
        /// Right input vector `b`.
        rhs: Vec<f32>,
    },
    /// Scalar reduction over a single vector.
    Reduce {
        /// Reduction operation variant.
        op: ReduceOp,
        /// Input vector `a`.
        input: Vec<f32>,
    },
    /// Full descriptive statistics over a single vector.
    Stats {
        /// Input vector `a`.
        input: Vec<f32>,
    },
    /// Row-wise cosine similarity or Euclidean distance against query vector `query`.
    Similarity {
        /// Similarity metric variant.
        op: SimilarityOp,
        /// Row-major matrix rows `a`.
        rows: Vec<f32>,
        /// Query vector `b`.
        query: Vec<f32>,
    },
    /// Row-major matrix multiplication `lhs[rows, inner] * rhs[inner, cols]`.
    Matmul {
        /// Left matrix `a`.
        lhs: Vec<f32>,
        /// Right matrix `b`.
        rhs: Vec<f32>,
        /// Output row count.
        rows: usize,
        /// Contraction dimension.
        inner: usize,
        /// Output column count.
        cols: usize,
    },
    /// 1D discrete convolution with bounded kernel and padding mode.
    Conv1d {
        /// Input signal `a`.
        signal: Vec<f32>,
        /// Convolution kernel `b`.
        kernel: Vec<f32>,
        /// Stride (`>= 1`).
        stride: usize,
        /// Zero-padding mode.
        padding: ConvPadding,
    },
    /// Radix-2 1D discrete Fourier transform (forward or inverse).
    Fft {
        /// Real input samples `a`.
        real: Vec<f32>,
        /// Optional imaginary input samples `b`.
        imag: Option<Vec<f32>>,
        /// Forward or inverse transform direction.
        direction: FftDirection,
    },
    /// Bounded elementwise expression evaluation.
    Eval {
        /// Bounded expression source string.
        expression: String,
        /// Primary input vector `a`.
        lhs: Vec<f32>,
        /// Optional secondary input vector `b`.
        rhs: Option<Vec<f32>>,
    },
}

/// Output returned by [`ComputeBackendPort::execute_op`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComputeOpOutput {
    /// Sanitized backend device name.
    pub device_name: String,
    /// Executing backend kind.
    pub backend: ComputeBackendKind,
    /// Finite `f32` output values (magnitudes for `fft`, summary values for `stats`).
    pub values: Vec<f32>,
    /// Complex output bins for `fft`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub complex_values: Option<Vec<ComplexF32>>,
    /// Descriptive statistics payload for `stats`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stats: Option<VectorStats>,
    /// Scalar operations executed for accounting.
    pub steps_executed: u64,
}

/// Validated kernel pipeline execution request dispatched to a [`ComputeBackendPort`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KernelOpRequest {
    /// Ordered stage expression strings (validated by the compiler before execution).
    pub stages: Vec<String>,
    /// Primary input vector `a`.
    pub lhs: Vec<f32>,
    /// Optional secondary input vector `b`.
    pub rhs: Option<Vec<f32>>,
    /// Pre-validated workgroup, iteration, and step-budget envelope.
    pub dispatch: ValidatedDispatchBudget,
}

/// Output returned by [`ComputeBackendPort::execute_kernel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KernelOpOutput {
    /// Sanitized backend device name.
    pub device_name: String,
    /// Executing backend kind.
    pub backend: ComputeBackendKind,
    /// Finite `f32` output elements matching `lhs.len()`.
    pub values: Vec<f32>,
    /// Actual scalar steps executed.
    pub steps_executed: u64,
}

/// Pluggable safe compute backend abstraction implemented by [`SafeCpuComputeBackend`] and
/// [`ConfinedComputeWorker`].
#[async_trait]
pub trait ComputeBackendPort: Send + Sync {
    /// Return the kind of this compute backend.
    fn backend_kind(&self) -> ComputeBackendKind;

    /// Inspect current device status without triggering worker startup.
    fn device_info(
        &self,
        limits: &ComputeLimits,
        resident_bytes: u64,
        resident_count: usize,
        allow_custom_kernels: bool,
    ) -> GpuDeviceInfo;

    /// Initialize or probe the backend and return an updated [`GpuDeviceInfo`].
    async fn warm(
        &self,
        limits: &ComputeLimits,
        resident_bytes: u64,
        resident_count: usize,
        allow_custom_kernels: bool,
    ) -> Result<GpuDeviceInfo, GpuError>;

    /// Initialize or probe the backend with cooperative cancellation propagation.
    async fn warm_with_cancel(
        &self,
        limits: &ComputeLimits,
        resident_bytes: u64,
        resident_count: usize,
        allow_custom_kernels: bool,
        cancel: &CancelSignal,
    ) -> Result<GpuDeviceInfo, GpuError> {
        if cancel.is_cancelled() {
            return Err(GpuError::Cancelled(
                "backend warm cancelled before dispatch".to_owned(),
            ));
        }
        self.warm(limits, resident_bytes, resident_count, allow_custom_kernels)
            .await
    }

    /// Returns `true` when this backend enforces `limits.timeout_ms` internally and performs
    /// bounded teardown on timeout/cancellation, so tool callers should grant teardown headroom on
    /// outer safety-net timeouts instead of dropping the backend future at the exact same instant.
    fn manages_internal_deadline(&self) -> bool {
        false
    }

    /// Await any pending backend teardown (such as reaping a killed worker process tree) after an
    /// outer timeout or interrupt.
    async fn cleanup_after_interrupt(&self) {}

    /// Execute a bounded compute operation subject to `limits` and cooperative `cancel`.
    async fn execute_op(
        &self,
        request: ComputeOpRequest,
        limits: &ComputeLimits,
        cancel: &CancelSignal,
    ) -> Result<ComputeOpOutput, GpuError>;

    /// Execute a bounded multi-stage kernel pipeline subject to `limits` and cooperative `cancel`.
    async fn execute_kernel(
        &self,
        request: KernelOpRequest,
        limits: &ComputeLimits,
        cancel: &CancelSignal,
    ) -> Result<KernelOpOutput, GpuError>;
}
