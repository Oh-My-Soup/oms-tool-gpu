//! Pre-allocation compute resource limits (`ComputeLimits`) and checked numeric guards.
//!
//! All element counts, resident buffer byte quotas, matrix dimensions, convolution budgets,
//! FFT lengths, expression AST limits, workgroup grids, step budgets, and timeouts are validated
//! via checked integer arithmetic before any output or staging buffer is allocated.

mod numeric;

use serde::{Deserialize, Serialize};

pub(crate) use self::numeric::assert_all_finite_with_check;
pub use self::numeric::{
    assert_all_complex_finite, assert_all_finite, exact_usize_to_f32, narrow_f64_to_finite_f32,
};
use crate::{error::GpuError, types::ResidentBufferKind};

/// Bytes per single-precision `f32` element.
pub const F32_BYTES: u64 = 4;

/// Bytes per single-precision [`crate::types::ComplexF32`] element (`re: f32, im: f32`).
pub const COMPLEX_F32_BYTES: u64 = 8;

/// Default maximum `f32` elements per vector or tensor buffer (`1,048,576` = 4 MiB).
pub const DEFAULT_MAX_ELEMENTS: usize = 1_048_576;
/// Hard upper ceiling on elements per vector or tensor buffer (`4,194,304` = 16 MiB).
pub const HARD_MAX_ELEMENTS: usize = 4_194_304;

/// Default maximum dimension along any matrix axis.
pub const DEFAULT_MAX_MATRIX_DIM: usize = 4_096;
/// Hard upper ceiling on any matrix axis.
pub const HARD_MAX_MATRIX_DIM: usize = 16_384;

/// Default maximum multiply-accumulate operations for `matmul` (`268,435,456`).
pub const DEFAULT_MAX_MATMUL_MACS: u64 = 268_435_456;
/// Hard upper ceiling on `matmul` multiply-accumulates (`1,073,741,824`).
pub const HARD_MAX_MATMUL_MACS: u64 = 1_073_741_824;

/// Default maximum 1D convolution kernel length.
pub const DEFAULT_MAX_CONV_KERNEL_LEN: usize = 4_096;
/// Hard upper ceiling on 1D convolution kernel length.
pub const HARD_MAX_CONV_KERNEL_LEN: usize = 16_384;

/// Default maximum multiply-accumulates for `conv1d`.
pub const DEFAULT_MAX_CONV_OPS: u64 = 67_108_864;
/// Hard upper ceiling on multiply-accumulates for `conv1d`.
pub const HARD_MAX_CONV_OPS: u64 = 268_435_456;

/// Default maximum power-of-two FFT length (`65,536`).
pub const DEFAULT_MAX_FFT_LEN: usize = 65_536;
/// Hard upper ceiling on power-of-two FFT length (`262,144`).
pub const HARD_MAX_FFT_LEN: usize = 262_144;

/// Default maximum expression source length in bytes.
pub const DEFAULT_MAX_EXPR_BYTES: usize = 1_024;
/// Hard upper ceiling on expression source length in bytes.
pub const HARD_MAX_EXPR_BYTES: usize = 4_096;

/// Default maximum expression AST nesting depth.
pub const DEFAULT_MAX_EXPR_DEPTH: usize = 32;
/// Hard upper ceiling on expression AST nesting depth.
pub const HARD_MAX_EXPR_DEPTH: usize = 64;

/// Default maximum AST operation/node count per expression.
pub const DEFAULT_MAX_EXPR_NODES: usize = 128;
/// Hard upper ceiling on AST operation/node count per expression.
pub const HARD_MAX_EXPR_NODES: usize = 512;

/// Default maximum number of stages in a `gpu_kernel` pipeline.
pub const DEFAULT_MAX_PIPELINE_STAGES: usize = 8;
/// Hard upper ceiling on `gpu_kernel` pipeline stages.
pub const HARD_MAX_PIPELINE_STAGES: usize = 32;

/// Default maximum workgroup grid dimensions `[x, y, z]`.
pub const DEFAULT_MAX_WORKGROUPS: [u32; 3] = [65_535, 65_535, 64];
/// Hard upper ceiling on workgroup grid dimensions `[x, y, z]`.
pub const HARD_MAX_WORKGROUPS: [u32; 3] = [65_535, 65_535, 256];

/// Default maximum workgroup local size `[x, y, z]`.
pub const DEFAULT_MAX_WORKGROUP_SIZE: [u32; 3] = [256, 256, 64];
/// Hard upper ceiling on workgroup local size `[x, y, z]`.
pub const HARD_MAX_WORKGROUP_SIZE: [u32; 3] = [1_024, 1_024, 64];

/// Default maximum invocations per workgroup (`x * y * z`).
pub const DEFAULT_MAX_INVOCATIONS_PER_WORKGROUP: u32 = 1_024;
/// Hard upper ceiling on invocations per workgroup.
pub const HARD_MAX_INVOCATIONS_PER_WORKGROUP: u32 = 1_024;

/// Default maximum total thread invocations across a kernel dispatch.
pub const DEFAULT_MAX_TOTAL_INVOCATIONS: u64 = 1_048_576;
/// Hard upper ceiling on total thread invocations across a kernel dispatch.
pub const HARD_MAX_TOTAL_INVOCATIONS: u64 = 4_194_304;

/// Default maximum kernel pipeline iterations.
pub const DEFAULT_MAX_ITERATIONS: u32 = 64;
/// Hard upper ceiling on kernel pipeline iterations.
pub const HARD_MAX_ITERATIONS: u32 = 1_024;

/// Default maximum scalar step budget per compute/kernel dispatch.
pub const DEFAULT_MAX_STEP_BUDGET: u64 = 134_217_728;
/// Hard upper ceiling on scalar step budget per compute/kernel dispatch.
pub const HARD_MAX_STEP_BUDGET: u64 = 536_870_912;

/// Default maximum resident buffer bytes per OMS session (64 MiB).
pub const DEFAULT_MAX_RESIDENT_BYTES_PER_SESSION: u64 = 64 * 1024 * 1024;
/// Hard upper ceiling on resident buffer bytes per OMS session (256 MiB).
pub const HARD_MAX_RESIDENT_BYTES_PER_SESSION: u64 = 256 * 1024 * 1024;

/// Default maximum resident buffers per OMS session.
pub const DEFAULT_MAX_RESIDENT_BUFFERS_PER_SESSION: usize = 64;
/// Hard upper ceiling on resident buffers per OMS session.
pub const HARD_MAX_RESIDENT_BUFFERS_PER_SESSION: usize = 256;

/// Default maximum total resident bytes across all sessions (256 MiB).
pub const DEFAULT_MAX_TOTAL_RESIDENT_BYTES: u64 = 256 * 1024 * 1024;
/// Hard upper ceiling on total resident bytes across all sessions (1 GiB).
pub const HARD_MAX_TOTAL_RESIDENT_BYTES: u64 = 1024 * 1024 * 1024;

/// Default maximum number of values rendered inline in text summaries.
pub const DEFAULT_MAX_OUTPUT_PREVIEW_ELEMENTS: usize = 256;
/// Hard upper ceiling on inline preview elements.
pub const HARD_MAX_OUTPUT_PREVIEW_ELEMENTS: usize = 4_096;

/// Default maximum NDJSON frame size for confined worker IPC (16 MiB).
pub const DEFAULT_MAX_WORKER_FRAME_BYTES: usize = 16 * 1024 * 1024;
/// Hard upper ceiling on NDJSON frame size for confined worker IPC (32 MiB).
pub const HARD_MAX_WORKER_FRAME_BYTES: usize = 32 * 1024 * 1024;

/// Minimum allowed serialized RPC tool response budget in bytes (4 KiB).
pub const MIN_RESPONSE_BYTES: usize = 4 * 1024;
/// Default maximum serialized RPC tool response budget in bytes (512 KiB), leaving >= 512 KiB
/// headroom inside the 1 MiB default OMS wire frame limit.
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 512 * 1024;
/// Hard upper ceiling on serialized RPC tool response budget in bytes (768 KiB), strictly below
/// the 1 MiB default OMS wire frame limit.
pub const HARD_MAX_RESPONSE_BYTES: usize = 768 * 1024;

const fn default_max_response_bytes() -> usize {
    DEFAULT_MAX_RESPONSE_BYTES
}

/// Minimum allowed execution timeout in milliseconds.
pub const MIN_TIMEOUT_MS: u64 = 100;
/// Default execution timeout in milliseconds (30 s).
pub const DEFAULT_TIMEOUT_MS: u64 = 30_000;
/// Hard upper ceiling on execution timeout in milliseconds (120 s).
pub const HARD_MAX_TIMEOUT_MS: u64 = 120_000;

/// Strict pre-allocation resource, geometry, expression, dispatch, and timeout bounds for
/// [`crate::GpuTool`] and [`crate::GpuKernelTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComputeLimits {
    /// Maximum number of `f32` elements allowed in any single input or output vector.
    pub max_elements: usize,
    /// Maximum rows, inner dimension, or columns for `matmul`.
    pub max_matrix_dim: usize,
    /// Maximum multiply-accumulate operations (`rows * inner * cols`) for `matmul`.
    pub max_matmul_macs: u64,
    /// Maximum kernel length for `conv1d`.
    pub max_conv_kernel_len: usize,
    /// Maximum multiply-accumulate operations (`out_len * kernel_len`) for `conv1d`.
    pub max_conv_ops: u64,
    /// Maximum power-of-two length for `fft`.
    pub max_fft_len: usize,
    /// Maximum UTF-8 byte length of a single expression source string.
    pub max_expr_bytes: usize,
    /// Maximum AST nesting depth of a compiled expression.
    pub max_expr_depth: usize,
    /// Maximum AST node/operation count of a compiled expression.
    pub max_expr_nodes: usize,
    /// Maximum number of stages in a `gpu_kernel` pipeline.
    pub max_pipeline_stages: usize,
    /// Maximum workgroup dispatch counts `[x, y, z]`.
    pub max_workgroups: [u32; 3],
    /// Maximum workgroup local dimensions `[x, y, z]`.
    pub max_workgroup_size: [u32; 3],
    /// Maximum invocations per workgroup (`size_x * size_y * size_z`).
    pub max_invocations_per_workgroup: u32,
    /// Maximum total logical invocations across a single kernel dispatch.
    pub max_total_invocations: u64,
    /// Maximum number of sequential iterations for a `gpu_kernel` dispatch.
    pub max_iterations: u32,
    /// Maximum estimated scalar step budget for a single dispatch.
    pub max_step_budget: u64,
    /// Maximum resident buffer memory (bytes) owned by one OMS session.
    pub max_resident_bytes_per_session: u64,
    /// Maximum resident buffer handles owned by one OMS session.
    pub max_resident_buffers_per_session: usize,
    /// Maximum resident buffer memory (bytes) across all sessions combined.
    pub max_total_resident_bytes: u64,
    /// Maximum values rendered inline in human-readable summary text.
    pub max_output_preview_elements: usize,
    /// Maximum frame size in bytes exchanged with a confined external worker.
    pub max_worker_frame_bytes: usize,
    /// Maximum serialized byte budget for a single RPC `ToolOutput` payload (strictly below the
    /// 1 MiB OMS wire frame limit).
    #[serde(default = "default_max_response_bytes")]
    pub max_response_bytes: usize,
    /// Maximum wall-clock execution deadline in milliseconds.
    pub timeout_ms: u64,
}

impl Default for ComputeLimits {
    fn default() -> Self {
        Self {
            max_elements: DEFAULT_MAX_ELEMENTS,
            max_matrix_dim: DEFAULT_MAX_MATRIX_DIM,
            max_matmul_macs: DEFAULT_MAX_MATMUL_MACS,
            max_conv_kernel_len: DEFAULT_MAX_CONV_KERNEL_LEN,
            max_conv_ops: DEFAULT_MAX_CONV_OPS,
            max_fft_len: DEFAULT_MAX_FFT_LEN,
            max_expr_bytes: DEFAULT_MAX_EXPR_BYTES,
            max_expr_depth: DEFAULT_MAX_EXPR_DEPTH,
            max_expr_nodes: DEFAULT_MAX_EXPR_NODES,
            max_pipeline_stages: DEFAULT_MAX_PIPELINE_STAGES,
            max_workgroups: DEFAULT_MAX_WORKGROUPS,
            max_workgroup_size: DEFAULT_MAX_WORKGROUP_SIZE,
            max_invocations_per_workgroup: DEFAULT_MAX_INVOCATIONS_PER_WORKGROUP,
            max_total_invocations: DEFAULT_MAX_TOTAL_INVOCATIONS,
            max_iterations: DEFAULT_MAX_ITERATIONS,
            max_step_budget: DEFAULT_MAX_STEP_BUDGET,
            max_resident_bytes_per_session: DEFAULT_MAX_RESIDENT_BYTES_PER_SESSION,
            max_resident_buffers_per_session: DEFAULT_MAX_RESIDENT_BUFFERS_PER_SESSION,
            max_total_resident_bytes: DEFAULT_MAX_TOTAL_RESIDENT_BYTES,
            max_output_preview_elements: DEFAULT_MAX_OUTPUT_PREVIEW_ELEMENTS,
            max_worker_frame_bytes: DEFAULT_MAX_WORKER_FRAME_BYTES,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            timeout_ms: DEFAULT_TIMEOUT_MS,
        }
    }
}

/// Validated pre-allocation dispatch geometry and step estimate for `gpu_kernel`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatedDispatchBudget {
    /// Validated workgroup counts `[x, y, z]`.
    pub workgroups: [u32; 3],
    /// Validated workgroup local size `[x, y, z]`.
    pub workgroup_size: [u32; 3],
    /// Product `workgroup_size[0] * workgroup_size[1] * workgroup_size[2]`.
    pub invocations_per_workgroup: u32,
    /// Total logical thread invocations across the grid.
    pub total_invocations: u64,
    /// Number of iterations that will execute.
    pub iterations: u32,
    /// Estimated total scalar operations across elements, stages, and iterations.
    pub estimated_steps: u64,
}

/// Validated pre-allocation matrix multiplication dimensions and operation count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidatedMatmulShape {
    /// Number of output rows.
    pub rows: usize,
    /// Shared contraction dimension.
    pub inner: usize,
    /// Number of output columns.
    pub cols: usize,
    /// Exact output element count (`rows * cols`).
    pub output_len: usize,
    /// Exact multiply-accumulate count (`rows * inner * cols`).
    pub mac_count: u64,
}

/// Validated pre-allocation 1D convolution geometry and operation count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidatedConv1dShape {
    /// Output length in elements.
    pub output_len: usize,
    /// Left zero-padding in elements.
    pub pad_left: usize,
    /// Right zero-padding in elements.
    pub pad_right: usize,
    /// Stride in elements (`>= 1`).
    pub stride: usize,
    /// Exact multiply-accumulate count (`output_len * kernel_len`).
    pub op_count: u64,
}

fn check_usize_bound(name: &str, value: usize, hard_max: usize) -> Result<(), GpuError> {
    if value == 0 || value > hard_max {
        return Err(GpuError::LimitExceeded(format!(
            "`{name}` ({value}) must be in 1..={hard_max}"
        )));
    }
    Ok(())
}

fn check_u64_bound(name: &str, value: u64, min_val: u64, hard_max: u64) -> Result<(), GpuError> {
    if value < min_val || value > hard_max {
        return Err(GpuError::LimitExceeded(format!(
            "`{name}` ({value}) must be in {min_val}..={hard_max}"
        )));
    }
    Ok(())
}

fn check_u32_triplet(name: &str, dims: [u32; 3], hard_max: [u32; 3]) -> Result<(), GpuError> {
    for (axis, (val, cap)) in dims.into_iter().zip(hard_max).enumerate() {
        if val == 0 || val > cap {
            return Err(GpuError::LimitExceeded(format!(
                "`{name}[{axis}]` ({val}) must be in 1..={cap}"
            )));
        }
    }
    Ok(())
}

impl ComputeLimits {
    /// Validate that every configured limit is non-zero and does not exceed hard safety ceilings.
    pub fn validate(&self) -> Result<(), GpuError> {
        check_usize_bound("max_elements", self.max_elements, HARD_MAX_ELEMENTS)?;
        check_usize_bound("max_matrix_dim", self.max_matrix_dim, HARD_MAX_MATRIX_DIM)?;
        check_u64_bound(
            "max_matmul_macs",
            self.max_matmul_macs,
            1,
            HARD_MAX_MATMUL_MACS,
        )?;
        check_usize_bound(
            "max_conv_kernel_len",
            self.max_conv_kernel_len,
            HARD_MAX_CONV_KERNEL_LEN,
        )?;
        check_u64_bound("max_conv_ops", self.max_conv_ops, 1, HARD_MAX_CONV_OPS)?;
        check_usize_bound("max_fft_len", self.max_fft_len, HARD_MAX_FFT_LEN)?;
        if !self.max_fft_len.is_power_of_two() {
            return Err(GpuError::LimitExceeded(format!(
                "`max_fft_len` ({}) must be a power of two",
                self.max_fft_len
            )));
        }
        check_usize_bound("max_expr_bytes", self.max_expr_bytes, HARD_MAX_EXPR_BYTES)?;
        check_usize_bound("max_expr_depth", self.max_expr_depth, HARD_MAX_EXPR_DEPTH)?;
        check_usize_bound("max_expr_nodes", self.max_expr_nodes, HARD_MAX_EXPR_NODES)?;
        check_usize_bound(
            "max_pipeline_stages",
            self.max_pipeline_stages,
            HARD_MAX_PIPELINE_STAGES,
        )?;
        check_u32_triplet("max_workgroups", self.max_workgroups, HARD_MAX_WORKGROUPS)?;
        check_u32_triplet(
            "max_workgroup_size",
            self.max_workgroup_size,
            HARD_MAX_WORKGROUP_SIZE,
        )?;
        check_u64_bound(
            "max_invocations_per_workgroup",
            u64::from(self.max_invocations_per_workgroup),
            1,
            u64::from(HARD_MAX_INVOCATIONS_PER_WORKGROUP),
        )?;
        check_u64_bound(
            "max_total_invocations",
            self.max_total_invocations,
            1,
            HARD_MAX_TOTAL_INVOCATIONS,
        )?;
        check_u64_bound(
            "max_iterations",
            u64::from(self.max_iterations),
            1,
            u64::from(HARD_MAX_ITERATIONS),
        )?;
        check_u64_bound(
            "max_step_budget",
            self.max_step_budget,
            1,
            HARD_MAX_STEP_BUDGET,
        )?;
        check_u64_bound(
            "max_resident_bytes_per_session",
            self.max_resident_bytes_per_session,
            F32_BYTES,
            HARD_MAX_RESIDENT_BYTES_PER_SESSION,
        )?;
        check_usize_bound(
            "max_resident_buffers_per_session",
            self.max_resident_buffers_per_session,
            HARD_MAX_RESIDENT_BUFFERS_PER_SESSION,
        )?;
        check_u64_bound(
            "max_total_resident_bytes",
            self.max_total_resident_bytes,
            F32_BYTES,
            HARD_MAX_TOTAL_RESIDENT_BYTES,
        )?;
        if self.max_resident_bytes_per_session > self.max_total_resident_bytes {
            return Err(GpuError::LimitExceeded(
                "`max_resident_bytes_per_session` cannot exceed `max_total_resident_bytes`"
                    .to_owned(),
            ));
        }
        check_usize_bound(
            "max_output_preview_elements",
            self.max_output_preview_elements,
            HARD_MAX_OUTPUT_PREVIEW_ELEMENTS,
        )?;
        check_usize_bound(
            "max_worker_frame_bytes",
            self.max_worker_frame_bytes,
            HARD_MAX_WORKER_FRAME_BYTES,
        )?;
        let resp_u64 = u64::try_from(self.max_response_bytes).map_err(|_| {
            GpuError::LimitExceeded("`max_response_bytes` overflows u64".to_owned())
        })?;
        check_u64_bound(
            "max_response_bytes",
            resp_u64,
            u64::try_from(MIN_RESPONSE_BYTES).unwrap_or(4_096),
            u64::try_from(HARD_MAX_RESPONSE_BYTES).unwrap_or(768 * 1024),
        )?;
        check_u64_bound(
            "timeout_ms",
            self.timeout_ms,
            MIN_TIMEOUT_MS,
            HARD_MAX_TIMEOUT_MS,
        )?;
        Ok(())
    }

    /// Check that `elements` is non-zero and `<= max_elements`, returning its exact `f32` byte
    /// footprint using checked multiplication.
    pub fn checked_element_bytes(&self, elements: usize) -> Result<u64, GpuError> {
        if elements == 0 {
            return Err(GpuError::InvalidArgument(
                "vector must contain at least 1 element".to_owned(),
            ));
        }
        let effective_max = self.max_elements.min(HARD_MAX_ELEMENTS);
        if elements > effective_max {
            return Err(GpuError::LimitExceeded(format!(
                "vector element count {elements} exceeds limit {effective_max}"
            )));
        }
        let count_u64 = u64::try_from(elements).map_err(|_| {
            GpuError::LimitExceeded(format!("element count {elements} overflows u64"))
        })?;
        count_u64.checked_mul(F32_BYTES).ok_or_else(|| {
            GpuError::LimitExceeded(format!(
                "byte footprint for {elements} elements overflows u64"
            ))
        })
    }

    /// Check that `elements` is non-zero and `<= max_elements`, returning its exact
    /// [`crate::types::ComplexF32`] byte footprint (`elements * 8`) using checked multiplication.
    pub fn checked_complex_element_bytes(&self, elements: usize) -> Result<u64, GpuError> {
        if elements == 0 {
            return Err(GpuError::InvalidArgument(
                "complex vector must contain at least 1 element".to_owned(),
            ));
        }
        let effective_max = self.max_elements.min(HARD_MAX_ELEMENTS);
        if elements > effective_max {
            return Err(GpuError::LimitExceeded(format!(
                "complex vector element count {elements} exceeds limit {effective_max}"
            )));
        }
        let count_u64 = u64::try_from(elements).map_err(|_| {
            GpuError::LimitExceeded(format!("complex element count {elements} overflows u64"))
        })?;
        count_u64.checked_mul(COMPLEX_F32_BYTES).ok_or_else(|| {
            GpuError::LimitExceeded(format!(
                "byte footprint for {elements} complex elements overflows u64"
            ))
        })
    }

    /// Return the checked byte footprint for a typed resident buffer of `kind` and `elements`.
    pub fn checked_buffer_bytes(
        &self,
        kind: ResidentBufferKind,
        elements: usize,
    ) -> Result<u64, GpuError> {
        match kind {
            ResidentBufferKind::F32 => self.checked_element_bytes(elements),
            ResidentBufferKind::ComplexF32 => self.checked_complex_element_bytes(elements),
        }
    }

    /// Pre-allocation validation for row-major `matmul(a[rows, inner], b[inner, cols])`.
    pub fn checked_matmul_shape(
        &self,
        rows: usize,
        inner: usize,
        cols: usize,
        lhs_len: usize,
        rhs_len: usize,
    ) -> Result<ValidatedMatmulShape, GpuError> {
        let dim_cap = self.max_matrix_dim.min(HARD_MAX_MATRIX_DIM);
        for (label, dim) in [("rows", rows), ("inner", inner), ("cols", cols)] {
            if dim == 0 {
                return Err(GpuError::InvalidArgument(format!(
                    "matmul `{label}` must be >= 1"
                )));
            }
            if dim > dim_cap {
                return Err(GpuError::LimitExceeded(format!(
                    "matmul `{label}` ({dim}) exceeds max_matrix_dim ({dim_cap})"
                )));
            }
        }

        let expected_lhs = rows.checked_mul(inner).ok_or_else(|| {
            GpuError::LimitExceeded("matmul `rows * inner` overflows usize".to_owned())
        })?;
        let expected_rhs = inner.checked_mul(cols).ok_or_else(|| {
            GpuError::LimitExceeded("matmul `inner * cols` overflows usize".to_owned())
        })?;
        if lhs_len != expected_lhs || rhs_len != expected_rhs {
            return Err(GpuError::InvalidArgument(format!(
                "matmul shape mismatch: expected a.len()={expected_lhs} and b.len()={expected_rhs}, got a.len()={lhs_len} and b.len()={rhs_len}"
            )));
        }

        let output_len = rows.checked_mul(cols).ok_or_else(|| {
            GpuError::LimitExceeded("matmul `rows * cols` overflows usize".to_owned())
        })?;
        let _output_bytes = self.checked_element_bytes(output_len)?;

        let rows_u64 = u64::try_from(rows)
            .map_err(|_| GpuError::LimitExceeded("matmul `rows` overflows u64".to_owned()))?;
        let inner_u64 = u64::try_from(inner)
            .map_err(|_| GpuError::LimitExceeded("matmul `inner` overflows u64".to_owned()))?;
        let cols_u64 = u64::try_from(cols)
            .map_err(|_| GpuError::LimitExceeded("matmul `cols` overflows u64".to_owned()))?;
        let mac_count = rows_u64
            .checked_mul(inner_u64)
            .and_then(|prod| prod.checked_mul(cols_u64))
            .ok_or_else(|| GpuError::LimitExceeded("matmul MAC count overflows u64".to_owned()))?;
        let mac_cap = self.max_matmul_macs.min(HARD_MAX_MATMUL_MACS);
        if mac_count > mac_cap {
            return Err(GpuError::LimitExceeded(format!(
                "matmul multiply-accumulate count {mac_count} exceeds max_matmul_macs ({mac_cap})"
            )));
        }

        Ok(ValidatedMatmulShape {
            rows,
            inner,
            cols,
            output_len,
            mac_count,
        })
    }

    /// Pre-allocation validation for 1D convolution.
    pub fn checked_conv1d_shape(
        &self,
        signal_len: usize,
        kernel_len: usize,
        stride: usize,
        pad_left: usize,
        pad_right: usize,
    ) -> Result<ValidatedConv1dShape, GpuError> {
        let _sig_bytes = self.checked_element_bytes(signal_len)?;
        if kernel_len == 0 {
            return Err(GpuError::InvalidArgument(
                "conv1d kernel must contain at least 1 element".to_owned(),
            ));
        }
        let kernel_cap = self.max_conv_kernel_len.min(HARD_MAX_CONV_KERNEL_LEN);
        if kernel_len > kernel_cap {
            return Err(GpuError::LimitExceeded(format!(
                "conv1d kernel length {kernel_len} exceeds max_conv_kernel_len ({kernel_cap})"
            )));
        }
        if stride == 0 {
            return Err(GpuError::InvalidArgument(
                "conv1d stride must be >= 1".to_owned(),
            ));
        }
        let padded_len = signal_len
            .checked_add(pad_left)
            .and_then(|sum| sum.checked_add(pad_right))
            .ok_or_else(|| {
                GpuError::LimitExceeded("conv1d padded length overflows usize".to_owned())
            })?;
        if padded_len < kernel_len {
            return Err(GpuError::InvalidArgument(format!(
                "conv1d padded signal length ({padded_len}) is smaller than kernel length ({kernel_len})"
            )));
        }
        let span = padded_len
            .checked_sub(kernel_len)
            .ok_or_else(|| GpuError::InvalidArgument("conv1d padded span underflow".to_owned()))?;
        let steps = span
            .checked_div(stride)
            .ok_or_else(|| GpuError::InvalidArgument("conv1d stride division failed".to_owned()))?;
        let output_len = steps.checked_add(1).ok_or_else(|| {
            GpuError::LimitExceeded("conv1d output length overflows usize".to_owned())
        })?;
        let _out_bytes = self.checked_element_bytes(output_len)?;

        let out_u64 = u64::try_from(output_len).map_err(|_| {
            GpuError::LimitExceeded("conv1d output length overflows u64".to_owned())
        })?;
        let kern_u64 = u64::try_from(kernel_len).map_err(|_| {
            GpuError::LimitExceeded("conv1d kernel length overflows u64".to_owned())
        })?;
        let op_count = out_u64.checked_mul(kern_u64).ok_or_else(|| {
            GpuError::LimitExceeded("conv1d operation count overflows u64".to_owned())
        })?;
        let op_cap = self.max_conv_ops.min(HARD_MAX_CONV_OPS);
        if op_count > op_cap {
            return Err(GpuError::LimitExceeded(format!(
                "conv1d operation count {op_count} exceeds max_conv_ops ({op_cap})"
            )));
        }

        Ok(ValidatedConv1dShape {
            output_len,
            pad_left,
            pad_right,
            stride,
            op_count,
        })
    }

    /// Pre-allocation validation for radix-2 1D FFT length and work budget.
    pub fn checked_fft_len(&self, len: usize) -> Result<u64, GpuError> {
        if len == 0 {
            return Err(GpuError::InvalidArgument(
                "fft input must contain at least 1 element".to_owned(),
            ));
        }
        if !len.is_power_of_two() {
            return Err(GpuError::InvalidArgument(format!(
                "fft length ({len}) must be a power of two"
            )));
        }
        let fft_cap = self.max_fft_len.min(HARD_MAX_FFT_LEN);
        if len > fft_cap {
            return Err(GpuError::LimitExceeded(format!(
                "fft length {len} exceeds max_fft_len ({fft_cap})"
            )));
        }
        let _bytes = self.checked_element_bytes(len)?;
        let stages = u64::from(len.trailing_zeros()).max(1);
        let len_u64 = u64::try_from(len)
            .map_err(|_| GpuError::LimitExceeded("fft length overflows u64".to_owned()))?;
        let estimated_ops = len_u64.checked_mul(stages).ok_or_else(|| {
            GpuError::LimitExceeded("fft operation estimate overflows u64".to_owned())
        })?;
        let budget_cap = self.max_step_budget.min(HARD_MAX_STEP_BUDGET);
        if estimated_ops > budget_cap {
            return Err(GpuError::LimitExceeded(format!(
                "fft estimated operations {estimated_ops} exceed max_step_budget ({budget_cap})"
            )));
        }
        Ok(estimated_ops)
    }

    /// Pre-allocation validation for `stats`: checks input bounds, accounts for the working copy
    /// required by median selection, and charges conservative `O(n log2 n)` sort/selection cost
    /// against `max_step_budget`.
    pub fn checked_stats_steps(&self, len: usize) -> Result<u64, GpuError> {
        let bytes = self.checked_element_bytes(len)?;
        let _working_bytes = bytes.checked_mul(2).ok_or_else(|| {
            GpuError::LimitExceeded(format!(
                "stats working buffer byte footprint for {len} elements overflows u64"
            ))
        })?;
        let len_u64 = u64::try_from(len)
            .map_err(|_| GpuError::LimitExceeded("stats length overflows u64".to_owned()))?;
        let log2_ceil: u64 = if len <= 1 {
            0
        } else {
            u64::from(len.saturating_sub(1).ilog2().saturating_add(1))
        };
        // 1 Welford pass + 1 working copy + O(n log2 n) median heapify/selection work.
        let per_elem = log2_ceil.checked_add(2).ok_or_else(|| {
            GpuError::LimitExceeded("stats step multiplier overflows u64".to_owned())
        })?;
        let estimated_steps = len_u64
            .checked_mul(per_elem)
            .ok_or_else(|| GpuError::LimitExceeded("stats step budget overflows u64".to_owned()))?;
        let budget_cap = self.max_step_budget.min(HARD_MAX_STEP_BUDGET);
        if estimated_steps > budget_cap {
            return Err(GpuError::LimitExceeded(format!(
                "stats estimated steps ({estimated_steps}) exceed max_step_budget ({budget_cap})"
            )));
        }
        Ok(estimated_steps)
    }

    /// Pre-allocation validation for a `gpu_kernel` workgroup dispatch, iteration count, and step
    /// budget.
    pub fn checked_kernel_dispatch(
        &self,
        elements: usize,
        total_ast_nodes: usize,
        workgroups_opt: Option<[u32; 3]>,
        workgroup_size_opt: Option<[u32; 3]>,
        iterations_opt: Option<u32>,
    ) -> Result<ValidatedDispatchBudget, GpuError> {
        let _elem_bytes = self.checked_element_bytes(elements)?;
        if total_ast_nodes == 0 {
            return Err(GpuError::InvalidArgument(
                "kernel pipeline must contain at least one operation".to_owned(),
            ));
        }

        let workgroup_size = workgroup_size_opt.unwrap_or([64, 1, 1]);
        let elements_u32 = u32::try_from(elements).map_err(|_| {
            GpuError::LimitExceeded(format!("element count {elements} exceeds u32"))
        })?;

        for (axis, (dim, cap)) in workgroup_size
            .into_iter()
            .zip(self.max_workgroup_size)
            .enumerate()
        {
            let hard_cap = HARD_MAX_WORKGROUP_SIZE
                .get(axis)
                .copied()
                .unwrap_or(1)
                .min(cap);
            if dim == 0 {
                return Err(GpuError::InvalidArgument(format!(
                    "workgroup_size[{axis}] must be >= 1"
                )));
            }
            if dim > hard_cap {
                return Err(GpuError::LimitExceeded(format!(
                    "workgroup_size[{axis}] ({dim}) exceeds limit ({hard_cap})"
                )));
            }
        }

        let invocations_per_workgroup = workgroup_size[0]
            .checked_mul(workgroup_size[1])
            .and_then(|prod| prod.checked_mul(workgroup_size[2]))
            .ok_or_else(|| {
                GpuError::LimitExceeded("workgroup invocation count overflows u32".to_owned())
            })?;
        let wg_inv_cap = self
            .max_invocations_per_workgroup
            .min(HARD_MAX_INVOCATIONS_PER_WORKGROUP);
        if invocations_per_workgroup > wg_inv_cap {
            return Err(GpuError::LimitExceeded(format!(
                "workgroup invocations ({invocations_per_workgroup}) exceed max_invocations_per_workgroup ({wg_inv_cap})"
            )));
        }

        let workgroups = if let Some(explicit) = workgroups_opt {
            explicit
        } else {
            let groups_x = elements_u32.div_ceil(invocations_per_workgroup);
            [groups_x.max(1), 1, 1]
        };

        for (axis, (dim, cap)) in workgroups.into_iter().zip(self.max_workgroups).enumerate() {
            let hard_cap = HARD_MAX_WORKGROUPS.get(axis).copied().unwrap_or(1).min(cap);
            if dim == 0 {
                return Err(GpuError::InvalidArgument(format!(
                    "workgroups[{axis}] must be >= 1"
                )));
            }
            if dim > hard_cap {
                return Err(GpuError::LimitExceeded(format!(
                    "workgroups[{axis}] ({dim}) exceeds limit ({hard_cap})"
                )));
            }
        }

        let total_groups = u64::from(workgroups[0])
            .checked_mul(u64::from(workgroups[1]))
            .and_then(|prod| prod.checked_mul(u64::from(workgroups[2])))
            .ok_or_else(|| {
                GpuError::LimitExceeded("total workgroup count overflows u64".to_owned())
            })?;
        let total_invocations = total_groups
            .checked_mul(u64::from(invocations_per_workgroup))
            .ok_or_else(|| {
                GpuError::LimitExceeded("total kernel invocations overflow u64".to_owned())
            })?;
        let inv_cap = self.max_total_invocations.min(HARD_MAX_TOTAL_INVOCATIONS);
        if total_invocations > inv_cap {
            return Err(GpuError::LimitExceeded(format!(
                "total kernel invocations ({total_invocations}) exceed max_total_invocations ({inv_cap})"
            )));
        }

        let elements_u64 = u64::from(elements_u32);
        if total_invocations < elements_u64 {
            return Err(GpuError::InvalidArgument(format!(
                "dispatch grid ({total_invocations} invocations) does not cover input element count ({elements_u64})"
            )));
        }

        let iterations = iterations_opt.unwrap_or(1);
        let iter_cap = self.max_iterations.min(HARD_MAX_ITERATIONS);
        if iterations == 0 {
            return Err(GpuError::InvalidArgument(
                "kernel iterations must be >= 1".to_owned(),
            ));
        }
        if iterations > iter_cap {
            return Err(GpuError::LimitExceeded(format!(
                "kernel iterations ({iterations}) exceed max_iterations ({iter_cap})"
            )));
        }

        let nodes_u64 = u64::try_from(total_ast_nodes)
            .map_err(|_| GpuError::LimitExceeded("AST node count overflows u64".to_owned()))?;
        let estimated_steps = elements_u64
            .checked_mul(nodes_u64)
            .and_then(|prod| prod.checked_mul(u64::from(iterations)))
            .ok_or_else(|| {
                GpuError::LimitExceeded("estimated kernel step budget overflows u64".to_owned())
            })?;
        let budget_cap = self.max_step_budget.min(HARD_MAX_STEP_BUDGET);
        if estimated_steps > budget_cap {
            return Err(GpuError::LimitExceeded(format!(
                "estimated kernel steps ({estimated_steps}) exceed max_step_budget ({budget_cap})"
            )));
        }

        Ok(ValidatedDispatchBudget {
            workgroups,
            workgroup_size,
            invocations_per_workgroup,
            total_invocations,
            iterations,
            estimated_steps,
        })
    }

    /// Resolve a requested timeout in milliseconds, failing closed if it is below
    /// [`MIN_TIMEOUT_MS`] or exceeds `self.timeout_ms`.
    pub fn resolve_timeout_ms(&self, requested: Option<u64>) -> Result<u64, GpuError> {
        let cap = self.timeout_ms.min(HARD_MAX_TIMEOUT_MS);
        let effective = requested.unwrap_or(cap);
        if effective < MIN_TIMEOUT_MS {
            return Err(GpuError::InvalidArgument(format!(
                "timeout_ms ({effective}) must be at least {MIN_TIMEOUT_MS}"
            )));
        }
        if effective > cap {
            return Err(GpuError::LimitExceeded(format!(
                "requested timeout_ms ({effective}) exceeds configured limit ({cap})"
            )));
        }
        Ok(effective)
    }
}
