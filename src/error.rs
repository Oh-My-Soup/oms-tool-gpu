//! Typed error surface and sanitized error mapping for `oms-tool-gpu`.

use oms_confinement::ConfinementError;
use oms_contracts::SessionId;
use oms_sdk::{SdkError, sanitize_terminal_text};
use thiserror::Error;

/// Maximum UTF-8 character count preserved in a sanitized error diagnostic.
pub const MAX_SANITIZED_ERROR_CHARS: usize = 512;

/// Sanitize untrusted error or diagnostic text via [`oms_sdk::sanitize_terminal_text`] and bound
/// its length so external workers or malformed inputs cannot inject ANSI/control sequences or
/// unbounded error payloads.
pub fn sanitize_diagnostic_text(raw: &str) -> String {
    let cleaned = sanitize_terminal_text(raw);
    let mut bounded = String::new();
    let mut count: usize = 0;
    for ch in cleaned.chars() {
        if count >= MAX_SANITIZED_ERROR_CHARS {
            bounded.push_str("...");
            break;
        }
        bounded.push(ch);
        count = count.saturating_add(1);
    }
    if bounded.trim().is_empty() {
        "compute operation failed".to_owned()
    } else {
        bounded
    }
}

/// Typed error enum for bounded GPU/compute operations, kernel compilation, resident buffer
/// fencing, capability checks, and confined worker transport.
#[derive(Debug, Error)]
pub enum GpuError {
    /// Required capability grant is missing, empty, or does not cover the requested operation.
    #[error("capability denied: {0}")]
    CapabilityDenied(String),

    /// Another OMS session owns the targeted resident buffer.
    #[error(
        "foreign session ownership conflict on resident buffer `{buffer_id}`: owned by {owner}, attempted by {attempted}"
    )]
    ForeignOwnerConflict {
        /// Identifier of the session-fenced resident buffer.
        buffer_id: String,
        /// Owning OMS [`SessionId`].
        owner: SessionId,
        /// Calling OMS [`SessionId`] that attempted unauthorized access.
        attempted: SessionId,
    },

    /// Caller supplied missing, malformed, unknown, or shape-mismatched arguments.
    #[error("invalid compute argument: {0}")]
    InvalidArgument(String),

    /// Request exceeded configured [`crate::ComputeLimits`] prior to allocation or execution.
    #[error("compute limit exceeded: {0}")]
    LimitExceeded(String),

    /// Kernel or `eval` expression failed lexical, grammar, or semantic validation.
    #[error("expression syntax error: {0}")]
    ExpressionSyntax(String),

    /// Input, intermediate, or output floating-point value was `NaN`, `+Inf`, or `-Inf`.
    #[error("non-finite floating-point value: {0}")]
    NonFiniteValue(String),

    /// Division by zero detected during vector division or expression evaluation.
    #[error("division by zero: {0}")]
    DivisionByZero(String),

    /// Requested resident buffer was not found.
    #[error("not found: {0}")]
    NotFound(String),

    /// Execution was cancelled via cooperative [`oms_sdk::CancelSignal`].
    #[error("cancelled: {0}")]
    Cancelled(String),

    /// Compute or confined worker execution exceeded its deadline.
    #[error("timed out: {0}")]
    TimedOut(String),

    /// Requested backend (such as an external confined worker) is not configured or unavailable.
    #[error("compute backend unavailable: {0}")]
    BackendUnavailable(String),

    /// OS confinement failed or refused to launch the external compute worker.
    #[error("worker confinement failed: {0}")]
    WorkerConfinement(#[from] ConfinementError),

    /// External worker emitted malformed, oversized, or protocol-violating frames.
    #[error("worker protocol violation: {0}")]
    WorkerProtocol(String),

    /// External worker returned an execution error.
    #[error("worker execution failed: {0}")]
    WorkerOperation(String),

    /// External worker pipe or transport closed while a request was in flight.
    #[error("worker transport closed: {0}")]
    TransportClosed(String),

    /// Host I/O error interacting with a confined worker executable or pipe.
    #[error("compute I/O error: {0}")]
    Io(String),
}

impl From<GpuError> for SdkError {
    fn from(error: GpuError) -> Self {
        match error {
            GpuError::CapabilityDenied(reason) => {
                Self::CapabilityDenied(sanitize_diagnostic_text(&reason))
            }
            GpuError::ForeignOwnerConflict { .. } => {
                Self::CapabilityDenied(sanitize_diagnostic_text(&error.to_string()))
            }
            GpuError::WorkerConfinement(inner) => {
                Self::CapabilityDenied(sanitize_diagnostic_text(&inner.to_string()))
            }
            GpuError::InvalidArgument(reason)
            | GpuError::LimitExceeded(reason)
            | GpuError::ExpressionSyntax(reason)
            | GpuError::NonFiniteValue(reason)
            | GpuError::DivisionByZero(reason) => {
                Self::InvalidArgument(sanitize_diagnostic_text(&reason))
            }
            GpuError::NotFound(reason) => Self::NotFound(sanitize_diagnostic_text(&reason)),
            GpuError::Cancelled(reason) => Self::Cancelled(sanitize_diagnostic_text(&reason)),
            GpuError::TimedOut(reason) => Self::TimedOut(sanitize_diagnostic_text(&reason)),
            GpuError::TransportClosed(reason) => {
                Self::connection_lost(sanitize_diagnostic_text(&reason))
            }
            GpuError::BackendUnavailable(reason)
            | GpuError::WorkerProtocol(reason)
            | GpuError::WorkerOperation(reason)
            | GpuError::Io(reason) => Self::Internal(sanitize_diagnostic_text(&reason)),
        }
    }
}
