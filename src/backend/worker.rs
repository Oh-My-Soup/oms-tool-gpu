//! Optional confined external compute worker adapter (`ConfinedComputeWorker`).
//!
//! Spawns an external compute worker executable under `oms-confinement` (`Landlock`/`Seatbelt`/
//! `AppContainer`, seccomp-BPF, clean environment, zero network, zero subprocesses, and resource
//! limits) after canonicalizing paths with `oms-platform-user`. Every inbound worker frame is
//! bounded prior to allocation, validated for finiteness and shape, and sanitized via
//! `oms_sdk::sanitize_terminal_text`.

mod transport;
mod validation;

use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use oms_sdk::CancelSignal;

use self::validation::{
    VALIDATION_CANCEL_STRIDE, check_worker_cancel_or_deadline,
    validate_and_normalize_kernel_request, validate_and_normalize_op_request,
    validate_worker_complex, validate_worker_stats,
};
pub use self::{
    transport::{
        ConfinedWorkerConfig, DEFAULT_WORKER_MAX_ADDRESS_SPACE_BYTES,
        DEFAULT_WORKER_MAX_CPU_SECONDS, DuplexWorkerTransport, OsConfinedWorkerTransport,
        WorkerTransport, build_worker_confinement_policy, worker_stdio_config,
    },
    validation::{WorkerRequestFrame, WorkerResponseFrame},
};
use crate::{
    backend::{
        ComputeBackendPort, ComputeOpOutput, ComputeOpRequest, KernelOpOutput, KernelOpRequest,
        supported_gpu_operations,
    },
    error::{GpuError, sanitize_diagnostic_text},
    limits::{ComputeLimits, assert_all_finite_with_check},
    types::{BackendState, ComputeBackendKind, GpuDeviceInfo},
};

struct ResetColdOnDrop<'status> {
    status: &'status std::sync::Mutex<CachedWorkerStatus>,
    armed: bool,
}

impl<'status> ResetColdOnDrop<'status> {
    fn armed(status: &'status std::sync::Mutex<CachedWorkerStatus>) -> Self {
        Self {
            status,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ResetColdOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut guard = self
                .status
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.state = BackendState::Cold;
        }
    }
}

fn remaining_timeout(deadline: Option<Instant>, fallback_ms: u64) -> Result<Duration, GpuError> {
    match deadline {
        Some(limit_time) => {
            let now = Instant::now();
            if now >= limit_time {
                Err(GpuError::TimedOut(format!(
                    "confined compute worker timed out after {fallback_ms} ms"
                )))
            } else {
                Ok(limit_time.saturating_duration_since(now))
            }
        }
        None => Ok(Duration::from_millis(fallback_ms)),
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
        self.warm_with_cancel(
            limits,
            resident_bytes,
            resident_count,
            allow_custom_kernels,
            &CancelSignal::never(),
        )
        .await
    }

    async fn warm_with_cancel(
        &self,
        limits: &ComputeLimits,
        resident_bytes: u64,
        resident_count: usize,
        allow_custom_kernels: bool,
        cancel: &CancelSignal,
    ) -> Result<GpuDeviceInfo, GpuError> {
        limits.validate()?;
        let request_id = self.allocate_request_id()?;
        let timeout = Duration::from_millis(limits.timeout_ms);
        let mut reset_guard = ResetColdOnDrop::armed(&self.status);
        let response = self
            .transport
            .round_trip(
                &WorkerRequestFrame::Warm { request_id },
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
            WorkerResponseFrame::Ready {
                device_name, note, ..
            } => {
                let clean_device = sanitize_diagnostic_text(&device_name);
                let clean_note = note.as_deref().map(sanitize_diagnostic_text);
                self.update_status(BackendState::Warm, clean_device, clean_note);
                reset_guard.disarm();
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
                reset_guard.disarm();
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

    fn manages_internal_deadline(&self) -> bool {
        true
    }

    async fn cleanup_after_interrupt(&self) {
        self.transport.await_pending_cleanup().await;
        let mut guard = self
            .status
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.state = BackendState::Cold;
    }

    async fn execute_op(
        &self,
        request: ComputeOpRequest,
        limits: &ComputeLimits,
        cancel: &CancelSignal,
    ) -> Result<ComputeOpOutput, GpuError> {
        limits.validate()?;
        let deadline = Instant::now().checked_add(Duration::from_millis(limits.timeout_ms));
        let validated = validate_and_normalize_op_request(request, limits, cancel, deadline)?;
        let request_id = self.allocate_request_id()?;
        let timeout = remaining_timeout(deadline, limits.timeout_ms)?;
        let mut reset_guard = ResetColdOnDrop::armed(&self.status);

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
                if let Err(err) = assert_all_finite_with_check(
                    &values,
                    "worker_output",
                    VALIDATION_CANCEL_STRIDE,
                    || check_worker_cancel_or_deadline(cancel, deadline),
                ) {
                    return self.fail_protocol(err).await;
                }
                if let Some(ref bins) = complex_values {
                    if let Err(err) =
                        validate_worker_complex(bins, validated.expected_len, cancel, deadline)
                    {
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
                reset_guard.disarm();
                Ok(ComputeOpOutput {
                    device_name: clean_device,
                    backend: ComputeBackendKind::ConfinedWorker,
                    values,
                    complex_values,
                    stats,
                    steps_executed,
                })
            }
            WorkerResponseFrame::Error { message, .. } => {
                reset_guard.disarm();
                Err(GpuError::WorkerOperation(sanitize_diagnostic_text(
                    &message,
                )))
            }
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
        let deadline = Instant::now().checked_add(Duration::from_millis(limits.timeout_ms));
        let (normalized_request, expected_len) =
            validate_and_normalize_kernel_request(request, limits, cancel, deadline)?;
        let request_id = self.allocate_request_id()?;
        let timeout = remaining_timeout(deadline, limits.timeout_ms)?;
        let mut reset_guard = ResetColdOnDrop::armed(&self.status);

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
                if let Err(err) = assert_all_finite_with_check(
                    &values,
                    "worker_kernel_output",
                    VALIDATION_CANCEL_STRIDE,
                    || check_worker_cancel_or_deadline(cancel, deadline),
                ) {
                    return self.fail_protocol(err).await;
                }
                let clean_device = sanitize_diagnostic_text(&device_name);
                self.update_status(BackendState::Warm, clean_device.clone(), None);
                reset_guard.disarm();
                Ok(KernelOpOutput {
                    device_name: clean_device,
                    backend: ComputeBackendKind::ConfinedWorker,
                    values,
                    steps_executed,
                })
            }
            WorkerResponseFrame::Error { message, .. } => {
                reset_guard.disarm();
                Err(GpuError::WorkerOperation(sanitize_diagnostic_text(
                    &message,
                )))
            }
            WorkerResponseFrame::Ready { .. } => {
                self.fail_protocol(GpuError::WorkerProtocol(
                    "unexpected ready frame in response to kernel".to_owned(),
                ))
                .await
            }
        }
    }
}
