//! Optional confined external compute worker adapter (`ConfinedComputeWorker`).
//!
//! Spawns an external compute worker executable under `oms-confinement` (`Landlock`/`Seatbelt`/
//! `AppContainer`, seccomp-BPF, clean environment, zero network, zero subprocesses, and resource
//! limits) after canonicalizing paths with `oms-platform-user`. Every inbound worker frame is
//! bounded prior to allocation, validated for finiteness and shape, and sanitized via
//! `oms_sdk::sanitize_terminal_text`.

mod validation;

use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_confinement::{
    CHILD_LOCALE, ConfinedChild, ConfinementPolicy, ResourceLimits, StdioConfig, StdioMode,
    spawn_confined_with_stdio,
};
use oms_platform_user::canonicalize;
use oms_sdk::CancelSignal;
use serde::{Deserialize, Serialize};
use tokio::{
    io::{AsyncRead, AsyncWrite, BufReader},
    sync::Mutex,
};

pub use self::validation::{WorkerRequestFrame, WorkerResponseFrame};
use self::validation::{
    exchange_ndjson_frame, validate_and_normalize_kernel_request,
    validate_and_normalize_op_request, validate_worker_complex, validate_worker_stats,
};
use crate::{
    backend::{
        ComputeBackendPort, ComputeOpOutput, ComputeOpRequest, KernelOpOutput, KernelOpRequest,
        supported_gpu_operations,
    },
    error::{GpuError, sanitize_diagnostic_text},
    limits::{ComputeLimits, assert_all_finite},
    types::{BackendState, ComputeBackendKind, GpuDeviceInfo},
};

/// Default virtual address space ceiling for confined external compute workers (512 MiB).
pub const DEFAULT_WORKER_MAX_ADDRESS_SPACE_BYTES: u64 = 512 * 1024 * 1024;

/// Default CPU time limit for confined external compute workers (60 seconds).
pub const DEFAULT_WORKER_MAX_CPU_SECONDS: u64 = 60;

/// Configuration for launching a confined external compute worker subprocess.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfinedWorkerConfig {
    /// Path to the external compute worker binary (canonicalized prior to confinement).
    pub executable: PathBuf,
    /// Explicit CLI arguments passed to the worker binary.
    #[serde(default)]
    pub args: Vec<String>,
    /// Non-empty OMS authorization domain preventing cross-domain worker reuse.
    pub authorization_domain_id: String,
    /// Additional read-only filesystem paths required by the worker (e.g. driver ICD configs).
    #[serde(default)]
    pub read_only_paths: Vec<PathBuf>,
    /// Maximum virtual address space (`RLIMIT_AS`) in bytes.
    pub max_address_space_bytes: u64,
    /// Optional CPU time limit (`RLIMIT_CPU`) in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cpu_seconds: Option<u64>,
}

impl ConfinedWorkerConfig {
    /// Create a minimal confined worker configuration for `executable` in `authorization_domain_id`.
    pub fn new(executable: impl Into<PathBuf>, authorization_domain_id: impl Into<String>) -> Self {
        Self {
            executable: executable.into(),
            args: Vec::new(),
            authorization_domain_id: authorization_domain_id.into(),
            read_only_paths: Vec::new(),
            max_address_space_bytes: DEFAULT_WORKER_MAX_ADDRESS_SPACE_BYTES,
            max_cpu_seconds: Some(DEFAULT_WORKER_MAX_CPU_SECONDS),
        }
    }

    /// Append CLI arguments passed to the worker binary.
    pub fn with_args(mut self, args: impl IntoIterator<Item = String>) -> Self {
        self.args.extend(args);
        self
    }

    /// Add an explicitly authorized read-only path to the worker confinement policy.
    pub fn with_read_only_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.read_only_paths.push(path.into());
        self
    }

    /// Override `RLIMIT_AS` in bytes.
    pub fn with_max_address_space_bytes(mut self, bytes: u64) -> Self {
        self.max_address_space_bytes = bytes;
        self
    }

    /// Override optional `RLIMIT_CPU` in seconds.
    pub fn with_max_cpu_seconds(mut self, seconds: Option<u64>) -> Self {
        self.max_cpu_seconds = seconds;
        self
    }
}

/// Return the fail-safe [`StdioConfig`] used for confined external compute workers:
/// `stdin` and `stdout` are piped for bounded NDJSON IPC while `stderr` is attached to `/dev/null`
/// so verbose worker diagnostics can never deadlock a full 64 KiB OS pipe buffer.
pub const fn worker_stdio_config() -> StdioConfig {
    StdioConfig::Custom {
        stdin: StdioMode::Piped,
        stdout: StdioMode::Piped,
        stderr: StdioMode::Null,
    }
}

/// Construct and validate a fail-closed [`ConfinementPolicy`] for an external compute worker.
///
/// Canonicalizes the executable and any explicit read-only paths via
/// [`oms_platform_user::canonicalize`], denies network and subprocess creation, clears the parent
/// environment (preserving only deterministic `LANG`/`LC_ALL`), and enforces `RLIMIT_FSIZE = 0`
/// and `RLIMIT_CORE = 0`.
pub fn build_worker_confinement_policy(
    config: &ConfinedWorkerConfig,
) -> Result<ConfinementPolicy, GpuError> {
    if config.authorization_domain_id.trim().is_empty() {
        return Err(GpuError::InvalidArgument(
            "confined worker authorization_domain_id must be non-empty".to_owned(),
        ));
    }
    let canonical_exec = canonicalize(&config.executable).map_err(|err| {
        GpuError::Io(format!(
            "cannot canonicalize worker executable `{}`: {err}",
            config.executable.display()
        ))
    })?;

    let mut canonical_ro = Vec::with_capacity(config.read_only_paths.len());
    for ro_path in &config.read_only_paths {
        let resolved = canonicalize(ro_path).map_err(|err| {
            GpuError::Io(format!(
                "cannot canonicalize worker read-only path `{}`: {err}",
                ro_path.display()
            ))
        })?;
        canonical_ro.push(resolved);
    }

    let mut rlimits = ResourceLimits::read_only_default();
    rlimits.max_address_space_bytes = Some(config.max_address_space_bytes);
    rlimits.max_cpu_seconds = config.max_cpu_seconds;

    let policy = ConfinementPolicy::new(canonical_exec, &config.authorization_domain_id)
        .with_read_only_paths(canonical_ro)
        .with_allow_network(false)
        .with_allow_subprocess(false)
        .with_allow_standard_devices(false)
        .with_rlimits(rlimits)
        .with_env("LANG", CHILD_LOCALE)
        .with_env("LC_ALL", CHILD_LOCALE);

    policy.validate()?;
    Ok(policy)
}

/// Pluggable transport abstraction for [`ConfinedComputeWorker`].
#[async_trait]
pub trait WorkerTransport: Send + Sync {
    /// Exchange one bounded NDJSON request/response round-trip with the worker.
    async fn round_trip(
        &self,
        frame: &WorkerRequestFrame,
        max_frame_bytes: usize,
        timeout: Duration,
        cancel: &CancelSignal,
    ) -> Result<WorkerResponseFrame, GpuError>;

    /// Terminate any active worker process or stream cleanly.
    async fn shutdown(&self);
}

struct DuplexInner<R, W> {
    reader: BufReader<R>,
    writer: W,
}

/// Deterministic in-memory / async stream [`WorkerTransport`] for confined worker tests and
/// custom stream pipes.
pub struct DuplexWorkerTransport<R, W> {
    io: Mutex<Option<DuplexInner<R, W>>>,
}

impl<R, W> std::fmt::Debug for DuplexWorkerTransport<R, W> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DuplexWorkerTransport")
            .finish_non_exhaustive()
    }
}

impl<R, W> DuplexWorkerTransport<R, W>
where
    R: AsyncRead + Unpin + Send + 'static,
    W: AsyncWrite + Unpin + Send + 'static,
{
    /// Wrap paired async reader/writer streams as a [`WorkerTransport`].
    pub fn new(reader: R, writer: W) -> Self {
        Self {
            io: Mutex::new(Some(DuplexInner {
                reader: BufReader::new(reader),
                writer,
            })),
        }
    }
}

#[async_trait]
impl<R, W> WorkerTransport for DuplexWorkerTransport<R, W>
where
    R: AsyncRead + Unpin + Send + 'static,
    W: AsyncWrite + Unpin + Send + 'static,
{
    async fn round_trip(
        &self,
        frame: &WorkerRequestFrame,
        max_frame_bytes: usize,
        timeout: Duration,
        cancel: &CancelSignal,
    ) -> Result<WorkerResponseFrame, GpuError> {
        if cancel.is_cancelled() {
            return Err(GpuError::Cancelled(
                "worker request cancelled before dispatch".to_owned(),
            ));
        }

        let mut guard = self.io.lock().await;
        let Some(inner) = guard.as_mut() else {
            return Err(GpuError::TransportClosed(
                "worker transport has been shut down".to_owned(),
            ));
        };

        let mut cancel_watch = cancel.clone();
        let outcome = tokio::select! {
            biased;
            () = cancel_watch.cancelled() => {
                Err(GpuError::Cancelled("worker request cancelled".to_owned()))
            }
            timed = tokio::time::timeout(
                timeout,
                exchange_ndjson_frame(&mut inner.writer, &mut inner.reader, frame, max_frame_bytes),
            ) => {
                match timed {
                    Ok(res) => res,
                    Err(_) => Err(GpuError::TimedOut(format!(
                        "confined worker request timed out after {} ms",
                        timeout.as_millis()
                    ))),
                }
            }
        };

        if outcome.is_err() {
            *guard = None;
        }
        outcome
    }

    async fn shutdown(&self) {
        let mut guard = self.io.lock().await;
        *guard = None;
    }
}

struct LiveConfinedProcess {
    child: ConfinedChild,
    stdin: tokio::process::ChildStdin,
    stdout: BufReader<tokio::process::ChildStdout>,
}

impl LiveConfinedProcess {
    async fn kill_and_cleanup(mut self) {
        drop(self.child.kill_tree().await);
    }
}

/// Production [`WorkerTransport`] that spawns an external compute worker under
/// [`oms_confinement::spawn_confined_with_stdio`].
pub struct OsConfinedWorkerTransport {
    config: ConfinedWorkerConfig,
    live: Mutex<Option<LiveConfinedProcess>>,
}

impl std::fmt::Debug for OsConfinedWorkerTransport {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OsConfinedWorkerTransport")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl OsConfinedWorkerTransport {
    /// Construct a lazy OS-confined worker transport. The subprocess is spawned on first use.
    pub fn new(config: ConfinedWorkerConfig) -> Self {
        Self {
            config,
            live: Mutex::new(None),
        }
    }

    async fn spawn_live(&self) -> Result<LiveConfinedProcess, GpuError> {
        let policy = build_worker_confinement_policy(&self.config)?;
        let mut child =
            spawn_confined_with_stdio(&policy, &self.config.args, worker_stdio_config())?;
        let Some(stdin) = child.take_stdin() else {
            drop(child.kill_tree().await);
            return Err(GpuError::Io(
                "confined compute worker missing piped stdin".to_owned(),
            ));
        };
        let Some(stdout_pipe) = child.take_stdout() else {
            drop(child.kill_tree().await);
            return Err(GpuError::Io(
                "confined compute worker missing piped stdout".to_owned(),
            ));
        };

        Ok(LiveConfinedProcess {
            child,
            stdin,
            stdout: BufReader::new(stdout_pipe),
        })
    }
}

#[async_trait]
impl WorkerTransport for OsConfinedWorkerTransport {
    async fn round_trip(
        &self,
        frame: &WorkerRequestFrame,
        max_frame_bytes: usize,
        timeout: Duration,
        cancel: &CancelSignal,
    ) -> Result<WorkerResponseFrame, GpuError> {
        if cancel.is_cancelled() {
            return Err(GpuError::Cancelled(
                "confined worker request cancelled".to_owned(),
            ));
        }

        let mut guard = self.live.lock().await;
        if guard.is_none() {
            *guard = Some(self.spawn_live().await?);
        }

        let Some(process) = guard.as_mut() else {
            return Err(GpuError::BackendUnavailable(
                "confined worker failed to start".to_owned(),
            ));
        };

        let mut cancel_watch = cancel.clone();
        let outcome = tokio::select! {
            biased;
            () = cancel_watch.cancelled() => {
                Err(GpuError::Cancelled("confined worker request cancelled".to_owned()))
            }
            timed = tokio::time::timeout(
                timeout,
                exchange_ndjson_frame(&mut process.stdin, &mut process.stdout, frame, max_frame_bytes),
            ) => {
                match timed {
                    Ok(res) => res,
                    Err(_) => Err(GpuError::TimedOut(format!(
                        "confined compute worker timed out after {} ms",
                        timeout.as_millis()
                    ))),
                }
            }
        };

        if outcome.is_err() {
            if let Some(failed) = guard.take() {
                failed.kill_and_cleanup().await;
            }
        }
        outcome
    }

    async fn shutdown(&self) {
        let mut guard = self.live.lock().await;
        if let Some(process) = guard.take() {
            process.kill_and_cleanup().await;
        }
    }
}

#[derive(Debug, Clone)]
struct CachedWorkerStatus {
    state: BackendState,
    device_name: String,
    note: Option<String>,
}

/// Optional OS-confined external compute worker adapter implementing [`ComputeBackendPort`].
pub struct ConfinedComputeWorker {
    transport: Arc<dyn WorkerTransport>,
    next_request_id: AtomicU64,
    status: std::sync::Mutex<CachedWorkerStatus>,
}

impl std::fmt::Debug for ConfinedComputeWorker {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ConfinedComputeWorker")
            .field("status", &self.status)
            .finish_non_exhaustive()
    }
}

impl ConfinedComputeWorker {
    /// Construct a confined compute worker backed by [`OsConfinedWorkerTransport`].
    pub fn from_config(config: ConfinedWorkerConfig) -> Self {
        Self::with_transport(Arc::new(OsConfinedWorkerTransport::new(config)))
    }

    /// Construct a confined compute worker with an injected [`WorkerTransport`].
    pub fn with_transport(transport: Arc<dyn WorkerTransport>) -> Self {
        Self {
            transport,
            next_request_id: AtomicU64::new(0),
            status: std::sync::Mutex::new(CachedWorkerStatus {
                state: BackendState::Cold,
                device_name: "confined-worker".to_owned(),
                note: None,
            }),
        }
    }

    /// Shut down the underlying external worker cleanly.
    pub async fn shutdown(&self) {
        self.transport.shutdown().await;
        let mut guard = self
            .status
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.state = BackendState::Cold;
    }

    fn allocate_request_id(&self) -> Result<u64, GpuError> {
        let prev = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        prev.checked_add(1).ok_or_else(|| {
            GpuError::LimitExceeded("worker request ID counter overflowed".to_owned())
        })
    }

    fn update_status(&self, state: BackendState, device_name: String, note: Option<String>) {
        let mut guard = self
            .status
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.state = state;
        guard.device_name = device_name;
        guard.note = note;
    }

    async fn fail_protocol<T>(&self, err: GpuError) -> Result<T, GpuError> {
        self.shutdown().await;
        Err(err)
    }
}

#[async_trait]
impl ComputeBackendPort for ConfinedComputeWorker {
    fn backend_kind(&self) -> ComputeBackendKind {
        ComputeBackendKind::ConfinedWorker
    }

    fn device_info(
        &self,
        limits: &ComputeLimits,
        resident_bytes: u64,
        resident_count: usize,
        allow_custom_kernels: bool,
    ) -> GpuDeviceInfo {
        let snapshot = self
            .status
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        GpuDeviceInfo {
            backend: ComputeBackendKind::ConfinedWorker,
            device_name: snapshot.device_name,
            state: snapshot.state,
            worker_available: snapshot.state != BackendState::Unavailable,
            supports_custom_kernels: allow_custom_kernels,
            supported_ops: supported_gpu_operations(),
            limits: limits.clone(),
            resident_bytes_in_use: resident_bytes,
            resident_buffer_count: resident_count,
            note: snapshot.note,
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
        let request_id = self.allocate_request_id()?;
        let timeout = Duration::from_millis(limits.timeout_ms);
        let cancel = CancelSignal::never();
        let response = self
            .transport
            .round_trip(
                &WorkerRequestFrame::Warm { request_id },
                limits.max_worker_frame_bytes,
                timeout,
                &cancel,
            )
            .await?;

        if response.request_id() != request_id {
            return self
                .fail_protocol(GpuError::WorkerProtocol(format!(
                    "worker returned mismatched request_id {} (expected {request_id})",
                    response.request_id()
                )))
                .await;
        }

        match response {
            WorkerResponseFrame::Ready {
                device_name, note, ..
            } => {
                let clean_device = sanitize_diagnostic_text(&device_name);
                let clean_note = note.as_deref().map(sanitize_diagnostic_text);
                self.update_status(BackendState::Warm, clean_device, clean_note);
                Ok(self.device_info(limits, resident_bytes, resident_count, allow_custom_kernels))
            }
            WorkerResponseFrame::Error { message, .. } => {
                let clean = sanitize_diagnostic_text(&message);
                self.transport.shutdown().await;
                self.update_status(
                    BackendState::Unavailable,
                    "confined-worker".to_owned(),
                    Some(clean.clone()),
                );
                Err(GpuError::WorkerOperation(clean))
            }
            WorkerResponseFrame::Result { .. } => {
                self.fail_protocol(GpuError::WorkerProtocol(
                    "unexpected result frame in response to warm".to_owned(),
                ))
                .await
            }
        }
    }

    async fn execute_op(
        &self,
        request: ComputeOpRequest,
        limits: &ComputeLimits,
        cancel: &CancelSignal,
    ) -> Result<ComputeOpOutput, GpuError> {
        limits.validate()?;
        let validated = validate_and_normalize_op_request(request, limits)?;
        let request_id = self.allocate_request_id()?;
        let timeout = Duration::from_millis(limits.timeout_ms);

        let response = self
            .transport
            .round_trip(
                &WorkerRequestFrame::Compute {
                    request_id,
                    request: validated.request,
                },
                limits.max_worker_frame_bytes,
                timeout,
                cancel,
            )
            .await?;

        if response.request_id() != request_id {
            return self
                .fail_protocol(GpuError::WorkerProtocol(format!(
                    "worker returned mismatched request_id {} (expected {request_id})",
                    response.request_id()
                )))
                .await;
        }

        match response {
            WorkerResponseFrame::Result {
                device_name,
                values,
                complex_values,
                stats,
                steps_executed,
                ..
            } => {
                if values.len() != validated.expected_len {
                    return self
                        .fail_protocol(GpuError::WorkerProtocol(format!(
                            "worker returned {} values, expected {}",
                            values.len(),
                            validated.expected_len
                        )))
                        .await;
                }
                if let Err(err) = assert_all_finite(&values, "worker_output") {
                    return self.fail_protocol(err).await;
                }
                if let Some(ref bins) = complex_values {
                    if let Err(err) = validate_worker_complex(bins, validated.expected_len) {
                        return self.fail_protocol(err).await;
                    }
                } else if validated.is_fft {
                    return self
                        .fail_protocol(GpuError::WorkerProtocol(
                            "worker FFT response missing complex_values".to_owned(),
                        ))
                        .await;
                }
                if let Some(ref stat_val) = stats {
                    if let Err(err) = validate_worker_stats(stat_val) {
                        return self.fail_protocol(err).await;
                    }
                    if let Some(expected_count) = validated.expected_stats_count {
                        if stat_val.count != expected_count {
                            return self
                                .fail_protocol(GpuError::WorkerProtocol(format!(
                                    "worker stats count ({}) did not match input length ({expected_count})",
                                    stat_val.count
                                )))
                                .await;
                        }
                    }
                } else if validated.expected_stats_count.is_some() {
                    return self
                        .fail_protocol(GpuError::WorkerProtocol(
                            "worker stats response missing stats payload".to_owned(),
                        ))
                        .await;
                }
                let clean_device = sanitize_diagnostic_text(&device_name);
                self.update_status(BackendState::Warm, clean_device.clone(), None);
                Ok(ComputeOpOutput {
                    device_name: clean_device,
                    backend: ComputeBackendKind::ConfinedWorker,
                    values,
                    complex_values,
                    stats,
                    steps_executed,
                })
            }
            WorkerResponseFrame::Error { message, .. } => Err(GpuError::WorkerOperation(
                sanitize_diagnostic_text(&message),
            )),
            WorkerResponseFrame::Ready { .. } => {
                self.fail_protocol(GpuError::WorkerProtocol(
                    "unexpected ready frame in response to compute".to_owned(),
                ))
                .await
            }
        }
    }

    async fn execute_kernel(
        &self,
        request: KernelOpRequest,
        limits: &ComputeLimits,
        cancel: &CancelSignal,
    ) -> Result<KernelOpOutput, GpuError> {
        limits.validate()?;
        let (normalized_request, expected_len) =
            validate_and_normalize_kernel_request(request, limits)?;
        let request_id = self.allocate_request_id()?;
        let timeout = Duration::from_millis(limits.timeout_ms);

        let response = self
            .transport
            .round_trip(
                &WorkerRequestFrame::Kernel {
                    request_id,
                    request: normalized_request,
                },
                limits.max_worker_frame_bytes,
                timeout,
                cancel,
            )
            .await?;

        if response.request_id() != request_id {
            return self
                .fail_protocol(GpuError::WorkerProtocol(format!(
                    "worker returned mismatched request_id {} (expected {request_id})",
                    response.request_id()
                )))
                .await;
        }

        match response {
            WorkerResponseFrame::Result {
                device_name,
                values,
                steps_executed,
                ..
            } => {
                if values.len() != expected_len {
                    return self
                        .fail_protocol(GpuError::WorkerProtocol(format!(
                            "worker kernel returned {} values, expected {expected_len}",
                            values.len()
                        )))
                        .await;
                }
                if let Err(err) = assert_all_finite(&values, "worker_kernel_output") {
                    return self.fail_protocol(err).await;
                }
                let clean_device = sanitize_diagnostic_text(&device_name);
                self.update_status(BackendState::Warm, clean_device.clone(), None);
                Ok(KernelOpOutput {
                    device_name: clean_device,
                    backend: ComputeBackendKind::ConfinedWorker,
                    values,
                    steps_executed,
                })
            }
            WorkerResponseFrame::Error { message, .. } => Err(GpuError::WorkerOperation(
                sanitize_diagnostic_text(&message),
            )),
            WorkerResponseFrame::Ready { .. } => {
                self.fail_protocol(GpuError::WorkerProtocol(
                    "unexpected ready frame in response to kernel".to_owned(),
                ))
                .await
            }
        }
    }
}
