//! Confined external worker configuration, OS confinement policy builder, and cancellation-safe
//! transports ([`WorkerTransport`], [`DuplexWorkerTransport`], [`OsConfinedWorkerTransport`]).

use std::{path::PathBuf, time::Duration};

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
    sync::{Mutex, MutexGuard},
    task::JoinHandle,
};

use super::validation::{WorkerRequestFrame, WorkerResponseFrame, exchange_ndjson_frame};
use crate::error::GpuError;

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

/// Pluggable transport abstraction for [`super::ConfinedComputeWorker`].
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

    /// Await any in-progress asynchronous worker teardown (e.g., process-tree reaping triggered
    /// by a mid-flight future drop) without disturbing an idle healthy worker.
    async fn await_pending_cleanup(&self) {}

    /// Terminate any active worker process or stream cleanly.
    async fn shutdown(&self);
}

fn tokio_deadline(timeout: Duration) -> Result<tokio::time::Instant, GpuError> {
    tokio::time::Instant::now()
        .checked_add(timeout)
        .ok_or_else(|| GpuError::LimitExceeded("worker deadline overflow".to_owned()))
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

        let mut cancel_watch = cancel.clone();
        let deadline = tokio_deadline(timeout)?;
        let mut guard = tokio::select! {
            biased;
            () = cancel_watch.cancelled() => {
                return Err(GpuError::Cancelled(
                    "worker request cancelled while waiting for transport".to_owned(),
                ));
            }
            timed_lock = tokio::time::timeout_at(deadline, self.io.lock()) => {
                if let Ok(locked) = timed_lock {
                    locked
                } else {
                    return Err(GpuError::TimedOut(format!(
                        "confined worker request timed out after {} ms",
                        timeout.as_millis()
                    )));
                }
            }
        };
        // Take stream ownership OUT of `self.io` before awaiting I/O so dropping this future
        // mid-flight closes the stream immediately and can never leave stale responses for the
        // next caller.
        let Some(mut inner) = guard.take() else {
            return Err(GpuError::TransportClosed(
                "worker transport has been shut down".to_owned(),
            ));
        };

        let outcome = tokio::select! {
            biased;
            () = cancel_watch.cancelled() => {
                Err(GpuError::Cancelled("worker request cancelled".to_owned()))
            }
            timed = tokio::time::timeout_at(
                deadline,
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

        if outcome.is_ok() {
            *guard = Some(inner);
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
        drop(self.stdin);
        drop(self.stdout);
        drop(self.child.kill_tree().await);
    }
}

enum WorkerSlot {
    Empty,
    Idle(Box<LiveConfinedProcess>),
    Reaping(JoinHandle<()>),
}

async fn drain_reaping(slot: &mut WorkerSlot) {
    if let WorkerSlot::Reaping(handle) = slot {
        // Await `&mut *handle` in place so dropping this future never loses the reap task.
        drop(handle.await);
        *slot = WorkerSlot::Empty;
    }
}

/// Cancellation-safe guard owning the active [`LiveConfinedProcess`] while a request is in flight.
///
/// If the enclosing future is dropped mid-flight (e.g., RPC cancellation or outer safety-net
/// timeout), [`Drop`] synchronously closes stdio pipes, sends `SIGKILL` to the entire worker
/// process tree (`start_kill_tree`), and registers an async reap handle in `WorkerSlot::Reaping`
/// so the next call or shutdown waits until OS reaping completes before spawning a clean worker.
struct InFlightProcessGuard<'slot> {
    process: Option<LiveConfinedProcess>,
    slot: MutexGuard<'slot, WorkerSlot>,
}

impl Drop for InFlightProcessGuard<'_> {
    fn drop(&mut self) {
        if let Some(LiveConfinedProcess {
            mut child,
            stdin,
            stdout,
        }) = self.process.take()
        {
            drop(stdin);
            drop(stdout);
            drop(child.start_kill_tree());
            if let Ok(rt) = tokio::runtime::Handle::try_current() {
                let reap_task = rt.spawn(async move {
                    drop(child.kill_tree().await);
                });
                *self.slot = WorkerSlot::Reaping(reap_task);
            }
        }
    }
}

/// Production [`WorkerTransport`] that spawns an external compute worker under
/// [`oms_confinement::spawn_confined_with_stdio`].
pub struct OsConfinedWorkerTransport {
    config: ConfinedWorkerConfig,
    slot: Mutex<WorkerSlot>,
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
            slot: Mutex::new(WorkerSlot::Empty),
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

        let mut cancel_watch = cancel.clone();
        let deadline = tokio_deadline(timeout)?;
        let mut guard = tokio::select! {
            biased;
            () = cancel_watch.cancelled() => {
                return Err(GpuError::Cancelled(
                    "confined worker request cancelled while waiting for worker lock".to_owned(),
                ));
            }
            timed_lock = tokio::time::timeout_at(deadline, self.slot.lock()) => {
                if let Ok(locked) = timed_lock {
                    locked
                } else {
                    return Err(GpuError::TimedOut(format!(
                        "confined compute worker timed out after {} ms",
                        timeout.as_millis()
                    )));
                }
            }
        };

        tokio::select! {
            biased;
            () = cancel_watch.cancelled() => {
                return Err(GpuError::Cancelled(
                    "confined worker request cancelled during prior teardown".to_owned(),
                ));
            }
            timed_reap = tokio::time::timeout_at(deadline, drain_reaping(&mut guard)) => {
                if timed_reap.is_err() {
                    return Err(GpuError::TimedOut(format!(
                        "confined compute worker timed out after {} ms",
                        timeout.as_millis()
                    )));
                }
            }
        }

        let process = match std::mem::replace(&mut *guard, WorkerSlot::Empty) {
            WorkerSlot::Idle(existing) => *existing,
            WorkerSlot::Empty => self.spawn_live().await?,
            WorkerSlot::Reaping(handle) => {
                *guard = WorkerSlot::Reaping(handle);
                drain_reaping(&mut guard).await;
                self.spawn_live().await?
            }
        };

        let mut in_flight = InFlightProcessGuard {
            process: Some(process),
            slot: guard,
        };
        let Some(proc_ref) = in_flight.process.as_mut() else {
            return Err(GpuError::BackendUnavailable(
                "confined worker failed to start".to_owned(),
            ));
        };

        let outcome = tokio::select! {
            biased;
            () = cancel_watch.cancelled() => {
                Err(GpuError::Cancelled("confined worker request cancelled".to_owned()))
            }
            timed = tokio::time::timeout_at(
                deadline,
                exchange_ndjson_frame(
                    &mut proc_ref.stdin,
                    &mut proc_ref.stdout,
                    frame,
                    max_frame_bytes,
                ),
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

        if outcome.is_ok() {
            if let Some(live) = in_flight.process.take() {
                *in_flight.slot = WorkerSlot::Idle(Box::new(live));
            }
        } else if let Some(failed) = in_flight.process.take() {
            failed.kill_and_cleanup().await;
        }
        outcome
    }

    async fn await_pending_cleanup(&self) {
        let mut guard = self.slot.lock().await;
        drain_reaping(&mut guard).await;
    }

    async fn shutdown(&self) {
        let mut guard = self.slot.lock().await;
        match std::mem::replace(&mut *guard, WorkerSlot::Empty) {
            WorkerSlot::Idle(process) => process.kill_and_cleanup().await,
            WorkerSlot::Reaping(handle) => {
                *guard = WorkerSlot::Reaping(handle);
                drain_reaping(&mut guard).await;
            }
            WorkerSlot::Empty => {}
        }
    }
}
