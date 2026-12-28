//! `oms-tool-gpu` — Bounded safe GPU/compute (`gpu`) and sandboxed kernel (`gpu_kernel`) tools
//! for OMS with pure-Rust CPU execution, optional OS-confined external compute worker transport,
//! session-fenced resident buffers, pre-allocation resource limits, and Protobuf stdio RPC server.
//!
//! # Security Invariants
//! - `#![forbid(unsafe_code)]` and `#![warn(clippy::arithmetic_side_effects)]` across the crate.
//! - `trust_class = "confined_native"` declared in `oms-module.toml`.
//! - Fail-closed R13 capability enforcement: every [`GpuTool`] and [`GpuKernelTool`] invocation
//!   fails closed with [`oms_sdk::SdkError::CapabilityDenied`] on empty `granted_capabilities` or
//!   missing explicit `ProcessSpawn` handles (`gpu-compute`, `gpu-kernel`, `gpu-worker`).
//! - Both tools declare `SchedulingClass::Exec` and `ApprovalSeverity::High`.
//! - Strict pre-allocation caps via [`ComputeLimits`] validated with checked arithmetic before
//!   allocating output, staging, or resident buffers.
//! - Session ownership fencing in [`ResidentBufferStore`] prevents cross-session access to
//!   resident buffers.
//! - All error diagnostics and output text are sanitized via [`oms_sdk::sanitize_terminal_text`].

#![forbid(unsafe_code)]
#![warn(clippy::arithmetic_side_effects)]

pub mod backend;
pub mod error;
pub mod expression;
pub mod gpu_tool;
mod input;
pub mod kernel_tool;
pub mod limits;
mod output;
pub mod policy;
pub mod resident;
pub mod types;

use std::sync::Arc;

use oms_contracts::{ConnectionEpoch, ContractSlot, TrustClass};
pub use oms_sdk::Tool as ToolExecutor;
use oms_sdk::{RpcToolServer, SdkError, default_handshake_info};
use oms_wire::{WireLimits, proto::HandshakeInfo};
use tokio::io::{AsyncRead, AsyncWrite};

pub use crate::{
    backend::{
        ComputeBackendPort, ComputeOpOutput, ComputeOpRequest, ConfinedComputeWorker,
        ConfinedWorkerConfig, DuplexWorkerTransport, KernelOpOutput, KernelOpRequest,
        OsConfinedWorkerTransport, SafeCpuComputeBackend, WorkerRequestFrame, WorkerResponseFrame,
        WorkerTransport, build_worker_confinement_policy, supported_gpu_operations,
        worker_stdio_config,
    },
    error::{GpuError, MAX_SANITIZED_ERROR_CHARS, sanitize_diagnostic_text},
    expression::{CompiledExpression, ElementEvalContext},
    gpu_tool::GpuTool,
    kernel_tool::{GpuKernelTool, validate_kernel_pipeline},
    limits::{
        COMPLEX_F32_BYTES, ComputeLimits, DEFAULT_MAX_CONV_KERNEL_LEN, DEFAULT_MAX_CONV_OPS,
        DEFAULT_MAX_ELEMENTS, DEFAULT_MAX_EXPR_BYTES, DEFAULT_MAX_EXPR_DEPTH,
        DEFAULT_MAX_EXPR_NODES, DEFAULT_MAX_FFT_LEN, DEFAULT_MAX_INVOCATIONS_PER_WORKGROUP,
        DEFAULT_MAX_ITERATIONS, DEFAULT_MAX_MATMUL_MACS, DEFAULT_MAX_MATRIX_DIM,
        DEFAULT_MAX_OUTPUT_PREVIEW_ELEMENTS, DEFAULT_MAX_PIPELINE_STAGES,
        DEFAULT_MAX_RESIDENT_BUFFERS_PER_SESSION, DEFAULT_MAX_RESIDENT_BYTES_PER_SESSION,
        DEFAULT_MAX_RESPONSE_BYTES, DEFAULT_MAX_STEP_BUDGET, DEFAULT_MAX_TOTAL_INVOCATIONS,
        DEFAULT_MAX_TOTAL_RESIDENT_BYTES, DEFAULT_MAX_WORKER_FRAME_BYTES,
        DEFAULT_MAX_WORKGROUP_SIZE, DEFAULT_MAX_WORKGROUPS, DEFAULT_TIMEOUT_MS, F32_BYTES,
        HARD_MAX_CONV_KERNEL_LEN, HARD_MAX_CONV_OPS, HARD_MAX_ELEMENTS, HARD_MAX_EXPR_BYTES,
        HARD_MAX_EXPR_DEPTH, HARD_MAX_EXPR_NODES, HARD_MAX_FFT_LEN,
        HARD_MAX_INVOCATIONS_PER_WORKGROUP, HARD_MAX_ITERATIONS, HARD_MAX_MATMUL_MACS,
        HARD_MAX_MATRIX_DIM, HARD_MAX_OUTPUT_PREVIEW_ELEMENTS, HARD_MAX_PIPELINE_STAGES,
        HARD_MAX_RESIDENT_BUFFERS_PER_SESSION, HARD_MAX_RESIDENT_BYTES_PER_SESSION,
        HARD_MAX_RESPONSE_BYTES, HARD_MAX_STEP_BUDGET, HARD_MAX_TIMEOUT_MS,
        HARD_MAX_TOTAL_INVOCATIONS, HARD_MAX_TOTAL_RESIDENT_BYTES, HARD_MAX_WORKER_FRAME_BYTES,
        HARD_MAX_WORKGROUP_SIZE, HARD_MAX_WORKGROUPS, MIN_RESPONSE_BYTES, MIN_TIMEOUT_MS,
        ValidatedConv1dShape, ValidatedDispatchBudget, ValidatedMatmulShape,
        assert_all_complex_finite, assert_all_finite, exact_usize_to_f32, narrow_f64_to_finite_f32,
    },
    policy::{
        DEFAULT_AUTHORIZATION_DOMAIN_ID, GpuToolConfig, authorize_gpu_invocation,
        authorize_gpu_kernel_invocation, gpu_kernel_required_capabilities,
        gpu_required_capabilities, has_worker_capability,
    },
    resident::{MAX_BUFFER_LABEL_CHARS, ResidentBufferStore},
    types::{
        BackendState, BinaryOp, ComplexF32, ComputeBackendKind, ConvPadding, DevicePreference,
        FftDirection, GPU_COMPUTE_HANDLE, GPU_KERNEL_HANDLE, GPU_KERNEL_TOOL_ID, GPU_TOOL_ID,
        GPU_WORKER_HANDLE, GpuDeviceInfo, KernelExecutionPlan, KernelStageSpec, ReduceOp,
        ResidentBufferInfo, ResidentBufferKind, SimilarityOp, VectorStats,
    },
};

/// Canonical OMS module identifier advertised in `oms-module.toml` and RPC `Hello`.
pub const MODULE_ID: &str = "oms/tool-gpu";

/// Canonical OMS publisher identifier advertised in `oms-module.toml`.
pub const PUBLISHER_ID: &str = "oms-dev";

/// Semantic package version of `oms-tool-gpu`.
pub const MODULE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Embedded `oms-module.toml` manifest for this tool module.
pub fn module_manifest_toml() -> &'static str {
    include_str!("../oms-module.toml")
}

/// Build the RPC [`HandshakeInfo`] advertised by `oms-tool-gpu`.
pub fn handshake_info(limits: &WireLimits) -> HandshakeInfo {
    default_handshake_info(
        MODULE_ID,
        MODULE_VERSION,
        TrustClass::ConfinedNative,
        &[ContractSlot::Tool],
        limits,
    )
}

use crate::resident::ConnectionSessionScope;

/// Build a ready-to-serve [`RpcToolServer`] hosting [`GpuTool`] and [`GpuKernelTool`] sharing one
/// session-fenced [`ResidentBufferStore`].
///
/// Every session that executes on the returned server is bound to a per-connection lifecycle
/// scope that releases and zeroizes all of that connection's resident buffers via
/// [`ResidentBufferStore::release_session`] as soon as the RPC connection terminates.
pub fn build_rpc_server(config: GpuToolConfig) -> RpcToolServer {
    let worker_backend = config.worker_binary.as_ref().map(|binary| {
        let worker_cfg = ConfinedWorkerConfig::new(binary, &config.authorization_domain_id);
        Arc::new(ConfinedComputeWorker::from_config(worker_cfg)) as Arc<dyn ComputeBackendPort>
    });
    build_rpc_server_with_backends(
        config,
        Arc::new(SafeCpuComputeBackend::new()),
        worker_backend,
        Arc::new(ResidentBufferStore::new()),
    )
}

/// Build an [`RpcToolServer`] with explicit CPU backend, optional external worker backend, and
/// shared [`ResidentBufferStore`].
///
/// Sessions served on the returned server are tracked by a per-connection cleanup scope so
/// disconnecting the RPC transport releases ONLY the sessions served by that connection via
/// [`ResidentBufferStore::release_session`].
pub fn build_rpc_server_with_backends(
    config: GpuToolConfig,
    cpu_backend: Arc<SafeCpuComputeBackend>,
    worker_backend: Option<Arc<dyn ComputeBackendPort>>,
    resident_store: Arc<ResidentBufferStore>,
) -> RpcToolServer {
    let limits = WireLimits::default();
    let scope = Arc::new(ConnectionSessionScope::new(Arc::clone(&resident_store)));
    let gpu_tool = Arc::new(
        GpuTool::with_backends(
            config.clone(),
            Arc::clone(&cpu_backend),
            worker_backend.clone(),
            Arc::clone(&resident_store),
        )
        .with_connection_scope(Arc::clone(&scope)),
    );
    let kernel_tool = Arc::new(
        GpuKernelTool::with_backends(config, cpu_backend, worker_backend, resident_store)
            .with_connection_scope(scope),
    );

    RpcToolServer::new(handshake_info(&limits))
        .with_limits(limits)
        .with_tool(gpu_tool)
        .with_tool(kernel_tool)
}

/// Serve [`GpuTool`] and [`GpuKernelTool`] over an arbitrary full-duplex RPC transport, releasing
/// all session resident buffers via [`ResidentBufferStore::release_session`] and shutting down any
/// external confined worker upon disconnect.
pub async fn serve_tool_io<R, W>(
    config: GpuToolConfig,
    reader: R,
    writer: W,
    connection_epoch: ConnectionEpoch,
) -> Result<(), SdkError>
where
    R: AsyncRead + Unpin + Send + 'static,
    W: AsyncWrite + Unpin + Send + 'static,
{
    let worker = config.worker_binary.as_ref().map(|binary| {
        let worker_cfg = ConfinedWorkerConfig::new(binary, &config.authorization_domain_id);
        Arc::new(ConfinedComputeWorker::from_config(worker_cfg))
    });
    let worker_port = worker
        .as_ref()
        .map(|concrete| Arc::clone(concrete) as Arc<dyn ComputeBackendPort>);
    let store = Arc::new(ResidentBufferStore::new());
    let outcome = serve_tool_io_with_backends(
        config,
        Arc::new(SafeCpuComputeBackend::new()),
        worker_port,
        store,
        reader,
        writer,
        connection_epoch,
    )
    .await;
    if let Some(confined_worker) = worker {
        confined_worker.shutdown().await;
    }
    outcome
}

/// Serve [`GpuTool`] and [`GpuKernelTool`] over an arbitrary full-duplex RPC transport with
/// explicit backends and a caller-supplied [`ResidentBufferStore`], automatically releasing every
/// session served on this connection via [`ResidentBufferStore::release_session`] when the
/// connection disconnects or is dropped.
pub async fn serve_tool_io_with_backends<R, W>(
    config: GpuToolConfig,
    cpu_backend: Arc<SafeCpuComputeBackend>,
    worker_backend: Option<Arc<dyn ComputeBackendPort>>,
    resident_store: Arc<ResidentBufferStore>,
    reader: R,
    writer: W,
    connection_epoch: ConnectionEpoch,
) -> Result<(), SdkError>
where
    R: AsyncRead + Unpin + Send + 'static,
    W: AsyncWrite + Unpin + Send + 'static,
{
    let server =
        build_rpc_server_with_backends(config, cpu_backend, worker_backend, resident_store);
    server.serve(reader, writer, connection_epoch).await
}

/// Serve [`GpuTool`] and [`GpuKernelTool`] over confined Protobuf stdio RPC for
/// `connection_epoch`, cleaning up all session resident buffers and confined workers on
/// disconnect.
pub async fn serve_tool_stdio(
    config: GpuToolConfig,
    connection_epoch: ConnectionEpoch,
) -> Result<(), SdkError> {
    serve_tool_io(
        config,
        tokio::io::stdin(),
        tokio::io::stdout(),
        connection_epoch,
    )
    .await
}
