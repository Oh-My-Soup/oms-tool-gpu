//! Public domain types, identifiers, and structured result DTOs for `oms-tool-gpu`.

use serde::{Deserialize, Serialize};

use crate::limits::{ComputeLimits, ValidatedDispatchBudget};

/// Canonical OMS tool identifier for [`crate::GpuTool`].
pub const GPU_TOOL_ID: &str = "gpu";

/// Canonical OMS tool identifier for [`crate::GpuKernelTool`].
pub const GPU_KERNEL_TOOL_ID: &str = "gpu_kernel";

/// Capability program handle required for [`crate::GpuTool`] operations.
pub const GPU_COMPUTE_HANDLE: &str = "gpu-compute";

/// Capability program handle required for [`crate::GpuKernelTool`] custom kernel execution.
pub const GPU_KERNEL_HANDLE: &str = "gpu-kernel";

/// Additional capability program handle required when explicitly routing work to an external
/// confined worker process.
pub const GPU_WORKER_HANDLE: &str = "gpu-worker";

/// Compute execution backend implementation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeBackendKind {
    /// Deterministic pure-Rust safe CPU compute backend (`SafeCpuComputeBackend`).
    SafeCpu,
    /// Out-of-process OS-confined external compute worker (`ConfinedComputeWorker`).
    ConfinedWorker,
}

/// Lifecycle state of a compute backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendState {
    /// Backend is ready to initialize on first request.
    Cold,
    /// Backend is initialized and ready for immediate dispatch.
    Warm,
    /// Backend failed initialization or is not configured.
    Unavailable,
}

/// Caller preference for selecting the compute backend on a single invocation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DevicePreference {
    /// Use the configured primary backend and fall back to the safe CPU backend when appropriate.
    #[default]
    Auto,
    /// Force deterministic pure-Rust CPU execution.
    Cpu,
    /// Require the confined external compute worker (aliases: `"vulkan"`, `"gpu"`).
    #[serde(alias = "vulkan", alias = "gpu")]
    Worker,
}

/// Structured capability, limit, and resident-memory snapshot returned by `gpu` (`info`/`warm`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDeviceInfo {
    /// Active compute backend kind.
    pub backend: ComputeBackendKind,
    /// Sanitized human-readable device or backend name.
    pub device_name: String,
    /// Current lifecycle state (`cold`, `warm`, `unavailable`).
    pub state: BackendState,
    /// Whether an external confined worker adapter is configured and available.
    pub worker_available: bool,
    /// Whether programmable `gpu_kernel` dispatches are enabled by configuration.
    pub supports_custom_kernels: bool,
    /// Supported `gpu` operation names.
    pub supported_ops: Vec<String>,
    /// Active pre-allocation and execution limits.
    pub limits: ComputeLimits,
    /// Total resident buffer bytes currently held across active sessions.
    pub resident_bytes_in_use: u64,
    /// Total resident buffer handles currently allocated across active sessions.
    pub resident_buffer_count: usize,
    /// Optional sanitized status or diagnostic note.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Elementwise binary vector operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinaryOp {
    /// Elementwise `a[i] + b[i]`.
    Add,
    /// Elementwise `a[i] - b[i]`.
    Sub,
    /// Elementwise `a[i] * b[i]`.
    Mul,
    /// Elementwise `a[i] / b[i]` (fails closed on zero divisor).
    Div,
    /// Scalar inner product `sum(a[i] * b[i])`.
    Dot,
}

/// Scalar reduction operations over a single vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReduceOp {
    /// Sum of all elements.
    Sum,
    /// Arithmetic mean of all elements.
    Mean,
    /// Minimum element value.
    Min,
    /// Maximum element value.
    Max,
    /// Euclidean L2 norm `sqrt(sum(a[i]^2))`.
    L2Norm,
}

/// Row-wise similarity or distance operations between row-major matrix `a` and query vector `b`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SimilarityOp {
    /// Row-wise cosine similarity (returns `0.0` when either vector has zero norm).
    Cosine,
    /// Row-wise Euclidean distance.
    Distance,
}

/// Zero-padding mode for 1D convolution (`conv1d`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConvPadding {
    /// No padding: output only where the full kernel overlaps the signal.
    #[default]
    Valid,
    /// Symmetric zero-padding preserving signal length when `stride == 1`.
    Same,
    /// Full zero-padding (`kernel_len - 1` on both ends).
    Full,
}

/// Transform direction for radix-2 1D `fft`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FftDirection {
    /// Forward discrete Fourier transform.
    #[default]
    Forward,
    /// Inverse discrete Fourier transform normalized by `1 / N`.
    Inverse,
}

/// Complex `f32` sample emitted by `fft`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ComplexF32 {
    /// Real component.
    pub re: f32,
    /// Imaginary component.
    pub im: f32,
}

/// Comprehensive finite descriptive statistics returned by `stats`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VectorStats {
    /// Element count.
    pub count: usize,
    /// Sum of elements.
    pub sum: f32,
    /// Arithmetic mean.
    pub mean: f32,
    /// Population variance computed via Welford's algorithm.
    pub variance: f32,
    /// Population standard deviation (`sqrt(variance)`).
    pub std_dev: f32,
    /// Minimum element value.
    pub min: f32,
    /// Maximum element value.
    pub max: f32,
    /// Exact median of the sorted values.
    pub median: f32,
    /// Euclidean L2 norm.
    pub l2_norm: f32,
}

/// Element representation stored inside a session-fenced resident buffer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidentBufferKind {
    /// Contiguous finite `f32` scalars (`4` bytes per element).
    #[default]
    F32,
    /// Contiguous finite [`ComplexF32`] `{ re, im }` pairs (`8` bytes per element).
    ComplexF32,
}

/// Metadata describing one session-owned resident buffer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentBufferInfo {
    /// Opaque unique resident buffer handle (e.g. `"res_buf_1"`).
    pub buffer_id: String,
    /// Optional sanitized caller label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Stored element representation (`f32` or `complex_f32`).
    #[serde(default)]
    pub kind: ResidentBufferKind,
    /// Number of stored elements (`f32` scalars or [`ComplexF32`] bins).
    pub elements: usize,
    /// Exact byte size (`elements * 4` for `f32`, `elements * 8` for `complex_f32`).
    pub byte_size: u64,
    /// Monotonic creation sequence number.
    pub created_seq: u64,
}

/// Single stage in a `gpu_kernel` expression pipeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelStageSpec {
    /// Bounded mathematical expression evaluated elementwise.
    pub expression: String,
    /// Optional sanitized stage label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

/// Validated execution plan for a `gpu_kernel` invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelExecutionPlan {
    /// Validated workgroup grid and step budget.
    pub dispatch: ValidatedDispatchBudget,
    /// Number of pipeline stages.
    pub stage_count: usize,
    /// Total AST node count across all stages.
    pub total_ast_nodes: usize,
    /// Maximum AST nesting depth across all stages.
    pub max_ast_depth: usize,
    /// Normalized canonical expression strings produced by the compiler.
    pub canonical_expressions: Vec<String>,
    /// Input element count.
    pub elements: usize,
}
