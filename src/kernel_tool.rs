//! Slot 3 [`GpuKernelTool`] implementing [`oms_sdk::Tool`] for bounded sandboxed kernel
//! expression and multi-stage pipeline validation and execution.
//!
//! Enforces R13 fail-closed capability checks (`gpu-kernel`, plus `gpu-worker` when explicitly
//! targeting an external confined worker), strict pre-allocation workgroup/thread/element/
//! iteration/step-budget/timeout caps (`ComputeLimits`), session-fenced resident buffer access,
//! and fail-closed rejection of non-finite or unbounded dispatches.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, CapabilitySpec, MountMode, SchedulingClass, SessionId, SpeculationClass,
    ToolDescriptor, ToolInvocation, ToolOutput,
};
use oms_sdk::{SdkError, Tool, ToolExecutionContext, sanitize_terminal_text};
use serde_json::{Map, Value, json};

use crate::{
    backend::{ComputeBackendPort, KernelOpRequest, SafeCpuComputeBackend},
    error::GpuError,
    expression::CompiledExpression,
    input::{
        expect_strict_object, extract_bounded_f32_vector, extract_device_preference,
        extract_optional_bool, extract_optional_str, extract_optional_u32,
        extract_optional_u32_triplet, extract_optional_u64,
    },
    limits::ComputeLimits,
    output::{build_validated_tool_output, finalize_kernel_response, will_exceed_inline_budget},
    policy::{
        GpuToolConfig, authorize_gpu_kernel_invocation, gpu_kernel_required_capabilities,
        has_worker_capability,
    },
    resident::{ConnectionSessionScope, ResidentBufferStore},
    types::{DevicePreference, GPU_KERNEL_TOOL_ID, KernelExecutionPlan, KernelStageSpec},
};

/// Teardown headroom added to the outer safety-net timeout when a backend manages its own inner
/// deadline and process-tree cleanup.
const BACKEND_TEARDOWN_HEADROOM_MS: u64 = 2_000;

const KERNEL_ALLOWED_KEYS: &[&str] = &[
    "expression",
    "pipeline",
    "a",
    "b",
    "a_buffer",
    "b_buffer",
    "workgroups",
    "workgroup_size",
    "iterations",
    "validate_only",
    "store_as",
    "device",
    "timeout_ms",
];

/// Slot 3 bounded sandboxed kernel expression/pipeline validator and executor (`oms_sdk::Tool`).
#[derive(Clone)]
pub struct GpuKernelTool {
    config: Arc<GpuToolConfig>,
    cpu_backend: Arc<SafeCpuComputeBackend>,
    worker_backend: Option<Arc<dyn ComputeBackendPort>>,
    resident_store: Arc<ResidentBufferStore>,
    connection_scope: Option<Arc<ConnectionSessionScope>>,
}

impl std::fmt::Debug for GpuKernelTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GpuKernelTool")
            .field("config", &self.config)
            .field("has_worker_backend", &self.worker_backend.is_some())
            .finish_non_exhaustive()
    }
}

impl GpuKernelTool {
    /// Construct a new [`GpuKernelTool`] backed by [`SafeCpuComputeBackend`].
    pub fn new(config: GpuToolConfig) -> Self {
        Self::with_backends(
            config,
            Arc::new(SafeCpuComputeBackend::new()),
            None,
            Arc::new(ResidentBufferStore::new()),
        )
    }

    /// Construct a [`GpuKernelTool`] sharing backends and a session-fenced
    /// [`ResidentBufferStore`] with [`crate::GpuTool`].
    pub fn with_backends(
        config: GpuToolConfig,
        cpu_backend: Arc<SafeCpuComputeBackend>,
        worker_backend: Option<Arc<dyn ComputeBackendPort>>,
        resident_store: Arc<ResidentBufferStore>,
    ) -> Self {
        Self {
            config: Arc::new(config),
            cpu_backend,
            worker_backend,
            resident_store,
            connection_scope: None,
        }
    }

    pub(crate) fn with_connection_scope(mut self, scope: Arc<ConnectionSessionScope>) -> Self {
        self.connection_scope = Some(scope);
        self
    }

    /// Borrow the tool's [`GpuToolConfig`].
    pub fn config(&self) -> &GpuToolConfig {
        &self.config
    }

    /// Borrow the shared session-fenced [`ResidentBufferStore`].
    pub fn resident_store(&self) -> &Arc<ResidentBufferStore> {
        &self.resident_store
    }

    /// Authoritatively revoke `session_id`: immediately release and zeroize all resident buffers
    /// owned by `session_id` and deny every future invocation from that session fail-closed.
    pub fn revoke_session(&self, session_id: SessionId) -> usize {
        self.resident_store.revoke_session(session_id)
    }

    fn select_backend(
        &self,
        preference: DevicePreference,
        worker_authorized: bool,
    ) -> Result<&dyn ComputeBackendPort, GpuError> {
        match preference {
            DevicePreference::Cpu => Ok(self.cpu_backend.as_ref()),
            DevicePreference::Worker => self.worker_backend.as_deref().ok_or_else(|| {
                GpuError::BackendUnavailable(
                    "no confined external compute worker is configured".to_owned(),
                )
            }),
            DevicePreference::Auto => {
                if worker_authorized {
                    Ok(self
                        .worker_backend
                        .as_deref()
                        .unwrap_or_else(|| self.cpu_backend.as_ref()))
                } else {
                    Ok(self.cpu_backend.as_ref())
                }
            }
        }
    }

    fn resolve_vector(
        &self,
        obj: &Map<String, Value>,
        inline_key: &str,
        buffer_key: &str,
        caller: SessionId,
        limits: &ComputeLimits,
    ) -> Result<Option<Vec<f32>>, GpuError> {
        let inline_val = obj.get(inline_key).filter(|val| !val.is_null());
        let buffer_id = extract_optional_str(obj, buffer_key)?;

        match (inline_val, buffer_id) {
            (Some(_), Some(_)) => Err(GpuError::InvalidArgument(format!(
                "specify either `{inline_key}` or `{buffer_key}`, not both"
            ))),
            (Some(val), None) => Ok(Some(extract_bounded_f32_vector(val, inline_key, limits)?)),
            (None, Some(buf_id)) => {
                let (_info, data) = self.resident_store.read(caller, buf_id)?;
                let _bytes = limits.checked_element_bytes(data.len())?;
                Ok(Some(data))
            }
            (None, None) => Ok(None),
        }
    }
}

fn extract_stages(
    obj: &Map<String, Value>,
    limits: &ComputeLimits,
) -> Result<Vec<KernelStageSpec>, GpuError> {
    let single = extract_optional_str(obj, "expression")?;
    let pipeline_val = obj.get("pipeline").filter(|val| !val.is_null());

    match (single, pipeline_val) {
        (Some(_), Some(_)) => Err(GpuError::InvalidArgument(
            "specify either `expression` or `pipeline`, not both".to_owned(),
        )),
        (None, None) => Err(GpuError::InvalidArgument(
            "gpu_kernel requires either `expression` or `pipeline`".to_owned(),
        )),
        (Some(expr), None) => Ok(vec![KernelStageSpec {
            expression: expr.to_owned(),
            label: None,
        }]),
        (None, Some(raw_pipeline)) => {
            let items = raw_pipeline.as_array().ok_or_else(|| {
                GpuError::InvalidArgument(
                    "`pipeline` must be a non-empty array of stages".to_owned(),
                )
            })?;
            if items.is_empty() {
                return Err(GpuError::InvalidArgument(
                    "`pipeline` must contain at least 1 stage".to_owned(),
                ));
            }
            if items.len() > limits.max_pipeline_stages {
                return Err(GpuError::LimitExceeded(format!(
                    "`pipeline` stage count ({}) exceeds max_pipeline_stages ({})",
                    items.len(),
                    limits.max_pipeline_stages
                )));
            }
            let mut stages = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                if let Some(expr_str) = item.as_str() {
                    stages.push(KernelStageSpec {
                        expression: expr_str.to_owned(),
                        label: None,
                    });
                } else if let Some(stage_obj) = item.as_object() {
                    let stage_map = expect_strict_object(
                        item,
                        "gpu_kernel.pipeline",
                        &["expression", "label"],
                    )?;
                    let expr_str =
                        extract_optional_str(stage_map, "expression")?.ok_or_else(|| {
                            GpuError::InvalidArgument(format!(
                                "pipeline stage {idx} requires `expression`"
                            ))
                        })?;
                    let label =
                        extract_optional_str(stage_obj, "label")?.map(sanitize_terminal_text);
                    stages.push(KernelStageSpec {
                        expression: expr_str.to_owned(),
                        label,
                    });
                } else {
                    return Err(GpuError::InvalidArgument(format!(
                        "pipeline stage {idx} must be a string or stage object"
                    )));
                }
            }
            Ok(stages)
        }
    }
}

/// Compile and validate a kernel pipeline against [`ComputeLimits`] prior to dispatch.
pub fn validate_kernel_pipeline(
    stages: &[KernelStageSpec],
    elements: usize,
    workgroups: Option<[u32; 3]>,
    workgroup_size: Option<[u32; 3]>,
    iterations: Option<u32>,
    limits: &ComputeLimits,
) -> Result<KernelExecutionPlan, GpuError> {
    limits.validate()?;
    if stages.is_empty() {
        return Err(GpuError::InvalidArgument(
            "kernel pipeline requires at least 1 stage".to_owned(),
        ));
    }
    if stages.len() > limits.max_pipeline_stages {
        return Err(GpuError::LimitExceeded(format!(
            "kernel pipeline stage count ({}) exceeds max_pipeline_stages ({})",
            stages.len(),
            limits.max_pipeline_stages
        )));
    }

    let mut canonical_expressions = Vec::with_capacity(stages.len());
    let mut total_ast_nodes: usize = 0;
    let mut max_ast_depth: usize = 0;

    for stage in stages {
        let compiled = CompiledExpression::compile(&stage.expression, limits)?;
        total_ast_nodes = total_ast_nodes
            .checked_add(compiled.node_count())
            .ok_or_else(|| {
                GpuError::LimitExceeded("pipeline AST node count overflow".to_owned())
            })?;
        max_ast_depth = max_ast_depth.max(compiled.depth());
        canonical_expressions.push(compiled.canonical_source().to_owned());
    }

    let dispatch = limits.checked_kernel_dispatch(
        elements,
        total_ast_nodes,
        workgroups,
        workgroup_size,
        iterations,
    )?;

    Ok(KernelExecutionPlan {
        dispatch,
        stage_count: stages.len(),
        total_ast_nodes,
        max_ast_depth,
        canonical_expressions,
        elements,
    })
}

fn gpu_kernel_input_schema_json() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "expression": { "type": "string" },
            "pipeline": {
                "type": "array",
                "items": {
                    "oneOf": [
                        { "type": "string" },
                        {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["expression"],
                            "properties": {
                                "expression": { "type": "string" },
                                "label": { "type": "string" }
                            }
                        }
                    ]
                }
            },
            "a": { "type": "array", "items": { "type": "number" } },
            "b": { "type": "array", "items": { "type": "number" } },
            "a_buffer": { "type": "string" },
            "b_buffer": { "type": "string" },
            "workgroups": {
                "type": "array",
                "minItems": 3,
                "maxItems": 3,
                "items": { "type": "integer", "minimum": 1 }
            },
            "workgroup_size": {
                "type": "array",
                "minItems": 3,
                "maxItems": 3,
                "items": { "type": "integer", "minimum": 1 }
            },
            "iterations": { "type": "integer", "minimum": 1 },
            "validate_only": { "type": "boolean" },
            "store_as": { "type": "string" },
            "device": { "type": "string", "enum": ["auto", "cpu", "worker", "vulkan", "gpu"] },
            "timeout_ms": { "type": "integer", "minimum": 100 }
        }
    })
}

#[async_trait]
impl Tool for GpuKernelTool {
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: GPU_KERNEL_TOOL_ID.to_owned(),
            description: "Validate and execute a bounded sandboxed numeric expression or multi-stage kernel pipeline with strict workgroup, thread, element, iteration, memory, step-budget, and timeout limits."
                .to_owned(),
            input_schema_json: gpu_kernel_input_schema_json(),
            scheduling_class: SchedulingClass::Exec,
            conflict_footprint: None,
            approval_severity: ApprovalSeverity::High,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::LazyXdev,
            required_capabilities: gpu_kernel_required_capabilities(DevicePreference::Auto),
        }
    }

    fn invocation_capabilities(&self, arguments: &Value) -> Result<Vec<CapabilitySpec>, SdkError> {
        let obj = expect_strict_object(arguments, GPU_KERNEL_TOOL_ID, KERNEL_ALLOWED_KEYS)?;
        let device = extract_device_preference(obj)?;
        Ok(gpu_kernel_required_capabilities(device))
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "gpu_kernel invocation cancelled before execution".to_owned(),
            ));
        }

        // Fail closed immediately on empty granted_capabilities or disabled programmable kernels.
        if invocation.granted_capabilities.is_empty() || !self.config.allow_custom_kernels {
            authorize_gpu_kernel_invocation(
                &invocation.granted_capabilities,
                DevicePreference::Auto,
                self.config.allow_custom_kernels,
            )?;
        }

        self.config.validate()?;
        let limits = &self.config.limits;
        let obj = expect_strict_object(
            &invocation.arguments_json,
            GPU_KERNEL_TOOL_ID,
            KERNEL_ALLOWED_KEYS,
        )?;
        let device_pref = extract_device_preference(obj)?;
        authorize_gpu_kernel_invocation(
            &invocation.granted_capabilities,
            device_pref,
            self.config.allow_custom_kernels,
        )?;

        let timeout_ms = limits.resolve_timeout_ms(extract_optional_u64(obj, "timeout_ms")?)?;
        let stages = extract_stages(obj, limits)?;
        let caller = invocation.session_id;
        let _superseded = self
            .resident_store
            .enforce_session_active(caller, invocation.binding.as_ref())?;
        if let Some(ref scope) = self.connection_scope {
            scope.track(caller);
        }

        let lhs = self
            .resolve_vector(obj, "a", "a_buffer", caller, limits)?
            .ok_or_else(|| {
                GpuError::InvalidArgument("gpu_kernel requires `a` or `a_buffer`".to_owned())
            })?;
        let rhs = self.resolve_vector(obj, "b", "b_buffer", caller, limits)?;
        if let Some(ref rhs_vec) = rhs {
            if rhs_vec.len() != lhs.len() {
                return Err(GpuError::InvalidArgument(format!(
                    "gpu_kernel `b` length ({}) must match `a` length ({})",
                    rhs_vec.len(),
                    lhs.len()
                ))
                .into());
            }
        }

        let workgroups = extract_optional_u32_triplet(obj, "workgroups")?;
        let workgroup_size = extract_optional_u32_triplet(obj, "workgroup_size")?;
        let iterations = extract_optional_u32(obj, "iterations")?;
        let validate_only = extract_optional_bool(obj, "validate_only")?.unwrap_or(false);
        let store_as = extract_optional_str(obj, "store_as")?.map(str::to_owned);

        let plan = validate_kernel_pipeline(
            &stages,
            lhs.len(),
            workgroups,
            workgroup_size,
            iterations,
            limits,
        )?;

        ctx.progress
            .emit(
                format!(
                    "gpu_kernel {} stage(s) x {} iter(s)",
                    plan.stage_count, plan.dispatch.iterations
                ),
                None,
                None,
            )
            .await?;

        if validate_only {
            let summary = json!({
                "valid": true,
                "validate_only": true,
                "plan": plan,
            });
            return Ok(build_validated_tool_output(
                &summary,
                summary.clone(),
                limits,
            )?);
        }

        // Budget serialized response and required resident storage BEFORE dispatching kernel.
        if store_as.is_some() || will_exceed_inline_budget(lhs.len(), false, limits) {
            let label = store_as.as_deref().or(Some("overflow:gpu_kernel"));
            let _bytes =
                self.resident_store
                    .check_alloc_capacity(caller, lhs.len(), label, limits)?;
        }

        let worker_authorized = has_worker_capability(&invocation.granted_capabilities);
        let backend = self.select_backend(device_pref, worker_authorized)?;
        let request = KernelOpRequest {
            stages: plan.canonical_expressions.clone(),
            lhs,
            rhs,
            dispatch: plan.dispatch.clone(),
        };

        let mut scoped_limits = limits.clone();
        scoped_limits.timeout_ms = timeout_ms;
        let outer_ms = if backend.manages_internal_deadline() {
            timeout_ms.saturating_add(BACKEND_TEARDOWN_HEADROOM_MS)
        } else {
            timeout_ms
        };
        let started = Instant::now();
        let output = if let Ok(res) = tokio::time::timeout(
            Duration::from_millis(outer_ms),
            backend.execute_kernel(request, &scoped_limits, &ctx.cancel),
        )
        .await
        {
            res?
        } else {
            backend.cleanup_after_interrupt().await;
            return Err(
                GpuError::TimedOut(format!("gpu_kernel timed out after {timeout_ms} ms")).into(),
            );
        };
        let elapsed_micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);

        Ok(finalize_kernel_response(
            output,
            &plan,
            elapsed_micros,
            caller,
            store_as.as_deref(),
            &self.resident_store,
            limits,
        )?)
    }
}
