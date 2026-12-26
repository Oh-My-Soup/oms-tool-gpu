//! R13 fail-closed capability verification and configuration for `oms-tool-gpu`.
//!
//! Both [`crate::GpuTool`] and [`crate::GpuKernelTool`] require explicit `ProcessSpawn` grants:
//! - Empty `granted_capabilities` ALWAYS fails closed with [`GpuError::CapabilityDenied`].
//! - `gpu` requires `gpu-compute` (plus `gpu-worker` when explicitly targeting an external worker).
//! - `gpu_kernel` requires `gpu-kernel` (plus `gpu-worker` when explicitly targeting an external
//!   worker); having only `gpu-compute` does NOT authorize programmable kernel execution.

use std::path::PathBuf;

use oms_contracts::{CapabilitySpec, ResourceHandleId};
use serde::{Deserialize, Serialize};

use crate::{
    error::GpuError,
    limits::ComputeLimits,
    types::{DevicePreference, GPU_COMPUTE_HANDLE, GPU_KERNEL_HANDLE, GPU_WORKER_HANDLE},
};

/// Default authorization domain identifier isolating confined compute workers.
pub const DEFAULT_AUTHORIZATION_DOMAIN_ID: &str = "oms/tool-gpu";

/// Top-level runtime configuration for [`crate::GpuTool`] and [`crate::GpuKernelTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuToolConfig {
    /// Pre-allocation, expression, dispatch, resident-buffer, and timeout limits.
    pub limits: ComputeLimits,
    /// Whether programmable [`crate::GpuKernelTool`] execution is enabled (`true` by default).
    pub allow_custom_kernels: bool,
    /// Authorization domain bound into confined worker policies.
    pub authorization_domain_id: String,
    /// Optional path to an external confined compute worker executable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_binary: Option<PathBuf>,
}

impl Default for GpuToolConfig {
    fn default() -> Self {
        Self {
            limits: ComputeLimits::default(),
            allow_custom_kernels: true,
            authorization_domain_id: DEFAULT_AUTHORIZATION_DOMAIN_ID.to_owned(),
            worker_binary: None,
        }
    }
}

impl GpuToolConfig {
    /// Create a default configuration with standard [`ComputeLimits`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Override [`ComputeLimits`].
    pub fn with_limits(mut self, limits: ComputeLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Enable or disable custom programmable kernel execution in [`crate::GpuKernelTool`].
    pub fn with_allow_custom_kernels(mut self, allow: bool) -> Self {
        self.allow_custom_kernels = allow;
        self
    }

    /// Set the authorization domain identifier bound into confined worker policies.
    pub fn with_authorization_domain_id(mut self, domain_id: impl Into<String>) -> Self {
        self.authorization_domain_id = domain_id.into();
        self
    }

    /// Configure an external confined compute worker executable path.
    pub fn with_worker_binary(mut self, path: impl Into<PathBuf>) -> Self {
        self.worker_binary = Some(path.into());
        self
    }

    /// Validate all configuration invariants fail-closed.
    pub fn validate(&self) -> Result<(), GpuError> {
        self.limits.validate()?;
        if self.authorization_domain_id.trim().is_empty() {
            return Err(GpuError::InvalidArgument(
                "authorization_domain_id must be non-empty".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Build validated [`ResourceHandleId`]s from static handle names without panicking.
pub(crate) fn resource_handles(names: &[&str]) -> Vec<ResourceHandleId> {
    names
        .iter()
        .filter_map(|name| ResourceHandleId::new(*name).ok())
        .collect()
}

/// Build the required [`CapabilitySpec`] list for a `gpu` invocation.
pub fn gpu_required_capabilities(device: DevicePreference) -> Vec<CapabilitySpec> {
    let handles: &[&str] = match device {
        DevicePreference::Worker => &[GPU_COMPUTE_HANDLE, GPU_WORKER_HANDLE],
        DevicePreference::Auto | DevicePreference::Cpu => &[GPU_COMPUTE_HANDLE],
    };
    vec![CapabilitySpec::ProcessSpawn {
        allowed_program_handles: resource_handles(handles),
        allow_network: false,
    }]
}

/// Build the required [`CapabilitySpec`] list for a `gpu_kernel` invocation.
pub fn gpu_kernel_required_capabilities(device: DevicePreference) -> Vec<CapabilitySpec> {
    let handles: &[&str] = match device {
        DevicePreference::Worker => &[GPU_KERNEL_HANDLE, GPU_WORKER_HANDLE],
        DevicePreference::Auto | DevicePreference::Cpu => &[GPU_KERNEL_HANDLE],
    };
    vec![CapabilitySpec::ProcessSpawn {
        allowed_program_handles: resource_handles(handles),
        allow_network: false,
    }]
}

fn has_program_handle(granted: &[CapabilitySpec], required_handle: &str) -> bool {
    granted.iter().any(|cap| match cap {
        CapabilitySpec::ProcessSpawn {
            allowed_program_handles,
            ..
        } => allowed_program_handles
            .iter()
            .any(|handle| handle.as_str() == required_handle),
        CapabilitySpec::FsRead { .. }
        | CapabilitySpec::FsWrite { .. }
        | CapabilitySpec::NetworkConnect { .. }
        | CapabilitySpec::SecretUse { .. }
        | CapabilitySpec::SessionRead { .. }
        | CapabilitySpec::SessionAppend { .. }
        | CapabilitySpec::ArtifactRead { .. }
        | CapabilitySpec::Delegate { .. } => false,
    })
}

/// Returns `true` iff `granted` includes an explicit `ProcessSpawn` grant for `gpu-worker`.
pub fn has_worker_capability(granted: &[CapabilitySpec]) -> bool {
    has_program_handle(granted, GPU_WORKER_HANDLE)
}

/// Enforce R13 fail-closed capability checks for a [`crate::GpuTool`] invocation.
pub fn authorize_gpu_invocation(
    granted: &[CapabilitySpec],
    device: DevicePreference,
) -> Result<(), GpuError> {
    if granted.is_empty() {
        return Err(GpuError::CapabilityDenied(format!(
            "gpu invocation denied: empty granted_capabilities; requires ProcessSpawn handle `{GPU_COMPUTE_HANDLE}`"
        )));
    }
    if !has_program_handle(granted, GPU_COMPUTE_HANDLE) {
        return Err(GpuError::CapabilityDenied(format!(
            "gpu invocation denied: missing ProcessSpawn grant for handle `{GPU_COMPUTE_HANDLE}`"
        )));
    }
    if device == DevicePreference::Worker && !has_program_handle(granted, GPU_WORKER_HANDLE) {
        return Err(GpuError::CapabilityDenied(format!(
            "gpu invocation targeting confined worker denied: missing ProcessSpawn grant for handle `{GPU_WORKER_HANDLE}`"
        )));
    }
    Ok(())
}

/// Enforce R13 fail-closed capability checks for a [`crate::GpuKernelTool`] invocation.
pub fn authorize_gpu_kernel_invocation(
    granted: &[CapabilitySpec],
    device: DevicePreference,
    allow_custom_kernels: bool,
) -> Result<(), GpuError> {
    if !allow_custom_kernels {
        return Err(GpuError::CapabilityDenied(
            "gpu_kernel execution is disabled by configuration".to_owned(),
        ));
    }
    if granted.is_empty() {
        return Err(GpuError::CapabilityDenied(format!(
            "gpu_kernel invocation denied: empty granted_capabilities; requires ProcessSpawn handle `{GPU_KERNEL_HANDLE}`"
        )));
    }
    if !has_program_handle(granted, GPU_KERNEL_HANDLE) {
        return Err(GpuError::CapabilityDenied(format!(
            "gpu_kernel invocation denied: missing ProcessSpawn grant for handle `{GPU_KERNEL_HANDLE}`"
        )));
    }
    if device == DevicePreference::Worker && !has_program_handle(granted, GPU_WORKER_HANDLE) {
        return Err(GpuError::CapabilityDenied(format!(
            "gpu_kernel invocation targeting confined worker denied: missing ProcessSpawn grant for handle `{GPU_WORKER_HANDLE}`"
        )));
    }
    Ok(())
}
