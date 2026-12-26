//! Slot 3 [`GpuTool`] implementing [`oms_sdk::Tool`] for bounded vectorized math, tensor,
//! signal-processing, expression evaluation, and session-fenced resident buffer operations.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, CapabilitySpec, MountMode, SchedulingClass, SessionId, SpeculationClass,
    ToolDescriptor, ToolInvocation, ToolOutput,
};
use oms_sdk::{CancelSignal, SdkError, Tool, ToolExecutionContext, sanitize_terminal_text};
use serde_json::{Map, Value, json};

use crate::{
    backend::{ComputeBackendPort, ComputeOpOutput, ComputeOpRequest, SafeCpuComputeBackend},
    error::GpuError,
    input::{
        build_sanitized_tool_output, expect_strict_object, extract_bounded_f32_vector,
        extract_device_preference, extract_optional_str, extract_optional_u64,
        extract_optional_usize, preview_values_json,
    },
    limits::ComputeLimits,
    policy::{
        GpuToolConfig, authorize_gpu_invocation, gpu_required_capabilities, has_worker_capability,
    },
    resident::ResidentBufferStore,
    types::{
        BinaryOp, ConvPadding, DevicePreference, FftDirection, GPU_TOOL_ID, ReduceOp,
        ResidentBufferInfo, SimilarityOp,
    },
};

const GPU_ALLOWED_KEYS: &[&str] = &[
    "op",
    "a",
    "b",
    "a_buffer",
    "b_buffer",
    "buffer_id",
    "label",
    "store_as",
    "rows",
    "inner",
    "cols",
    "stride",
    "padding",
    "direction",
    "reduce_op",
    "expression",
    "device",
    "timeout_ms",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GpuOp {
    Info,
    Warm,
    Add,
    Sub,
    Mul,
    Div,
    Dot,
    Reduce,
    Sum,
    Mean,
    Min,
    Max,
    Stats,
    Cosine,
    Distance,
    Matmul,
    Conv1d,
    Fft,
    Eval,
    ResidentAlloc,
    ResidentRead,
    ResidentFree,
    ResidentList,
}

impl GpuOp {
    fn parse(raw: &str) -> Result<Self, GpuError> {
        match raw {
            "info" | "status" => Ok(Self::Info),
            "warm" => Ok(Self::Warm),
            "add" => Ok(Self::Add),
            "sub" => Ok(Self::Sub),
            "mul" => Ok(Self::Mul),
            "div" => Ok(Self::Div),
            "dot" => Ok(Self::Dot),
            "reduce" => Ok(Self::Reduce),
            "sum" => Ok(Self::Sum),
            "mean" => Ok(Self::Mean),
            "min" => Ok(Self::Min),
            "max" => Ok(Self::Max),
            "stats" => Ok(Self::Stats),
            "cosine" => Ok(Self::Cosine),
            "distance" => Ok(Self::Distance),
            "matmul" => Ok(Self::Matmul),
            "conv1d" => Ok(Self::Conv1d),
            "fft" => Ok(Self::Fft),
            "eval" => Ok(Self::Eval),
            "resident_alloc" => Ok(Self::ResidentAlloc),
            "resident_read" => Ok(Self::ResidentRead),
            "resident_free" => Ok(Self::ResidentFree),
            "resident_list" => Ok(Self::ResidentList),
            other => Err(GpuError::InvalidArgument(format!(
                "unsupported gpu op `{}`",
                sanitize_terminal_text(other)
            ))),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Info => "info",
            Self::Warm => "warm",
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Dot => "dot",
            Self::Reduce => "reduce",
            Self::Sum => "sum",
            Self::Mean => "mean",
            Self::Min => "min",
            Self::Max => "max",
            Self::Stats => "stats",
            Self::Cosine => "cosine",
            Self::Distance => "distance",
            Self::Matmul => "matmul",
            Self::Conv1d => "conv1d",
            Self::Fft => "fft",
            Self::Eval => "eval",
            Self::ResidentAlloc => "resident_alloc",
            Self::ResidentRead => "resident_read",
            Self::ResidentFree => "resident_free",
            Self::ResidentList => "resident_list",
        }
    }
}

/// Slot 3 bounded GPU/compute tool (`oms_sdk::Tool`) backed by [`SafeCpuComputeBackend`] and an
/// optional [`ComputeBackendPort`] external confined worker, with session-fenced resident buffers.
#[derive(Clone)]
pub struct GpuTool {
    config: Arc<GpuToolConfig>,
    cpu_backend: Arc<SafeCpuComputeBackend>,
    worker_backend: Option<Arc<dyn ComputeBackendPort>>,
    resident_store: Arc<ResidentBufferStore>,
}

impl std::fmt::Debug for GpuTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GpuTool")
            .field("config", &self.config)
            .field("has_worker_backend", &self.worker_backend.is_some())
            .finish_non_exhaustive()
    }
}

impl GpuTool {
    /// Construct a new [`GpuTool`] backed by [`SafeCpuComputeBackend`] and a fresh
    /// [`ResidentBufferStore`].
    pub fn new(config: GpuToolConfig) -> Self {
        Self::with_backends(
            config,
            Arc::new(SafeCpuComputeBackend::new()),
            None,
            Arc::new(ResidentBufferStore::new()),
        )
    }

    /// Construct a [`GpuTool`] with explicit CPU backend, optional confined external worker
    /// backend, and shared [`ResidentBufferStore`].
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
        }
    }

    /// Borrow the tool's [`GpuToolConfig`].
    pub fn config(&self) -> &GpuToolConfig {
        &self.config
    }

    /// Borrow the shared session-fenced [`ResidentBufferStore`].
    pub fn resident_store(&self) -> &Arc<ResidentBufferStore> {
        &self.resident_store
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

    fn require_vector(
        &self,
        obj: &Map<String, Value>,
        inline_key: &str,
        buffer_key: &str,
        caller: SessionId,
        limits: &ComputeLimits,
        op_name: &str,
    ) -> Result<Vec<f32>, GpuError> {
        self.resolve_vector(obj, inline_key, buffer_key, caller, limits)?
            .ok_or_else(|| {
                GpuError::InvalidArgument(format!(
                    "`{op_name}` requires `{inline_key}` or `{buffer_key}`"
                ))
            })
    }

    async fn run_compute_op(
        &self,
        backend: &dyn ComputeBackendPort,
        request: ComputeOpRequest,
        limits: &ComputeLimits,
        timeout_ms: u64,
        cancel: &CancelSignal,
    ) -> Result<ComputeOpOutput, GpuError> {
        let mut scoped_limits = limits.clone();
        scoped_limits.timeout_ms = timeout_ms;
        let deadline = Duration::from_millis(timeout_ms);
        match tokio::time::timeout(
            deadline,
            backend.execute_op(request, &scoped_limits, cancel),
        )
        .await
        {
            Ok(res) => res,
            Err(_) => Err(GpuError::TimedOut(format!(
                "gpu compute timed out after {timeout_ms} ms"
            ))),
        }
    }

    fn handle_resident_op(
        &self,
        op: GpuOp,
        obj: &Map<String, Value>,
        caller: SessionId,
        limits: &ComputeLimits,
    ) -> Result<ToolOutput, GpuError> {
        match op {
            GpuOp::ResidentAlloc => {
                let data =
                    self.require_vector(obj, "a", "a_buffer", caller, limits, "resident_alloc")?;
                let label = extract_optional_str(obj, "label")?;
                let info = self.resident_store.alloc(caller, data, label, limits)?;
                let summary = json!({
                    "op": "resident_alloc",
                    "buffer": info,
                });
                Ok(build_sanitized_tool_output(&summary, summary.clone()))
            }
            GpuOp::ResidentRead => {
                let buffer_id = extract_optional_str(obj, "buffer_id")?
                    .or(extract_optional_str(obj, "a_buffer")?)
                    .ok_or_else(|| {
                        GpuError::InvalidArgument("`resident_read` requires `buffer_id`".to_owned())
                    })?;
                let (info, values) = self.resident_store.read(caller, buffer_id)?;
                let preview = preview_values_json(&values, limits.max_output_preview_elements);
                let summary = json!({
                    "op": "resident_read",
                    "buffer": info,
                    "result": preview,
                });
                let details = json!({
                    "op": "resident_read",
                    "buffer": info,
                    "values": values,
                });
                Ok(build_sanitized_tool_output(&summary, details))
            }
            GpuOp::ResidentFree => {
                let buffer_id = extract_optional_str(obj, "buffer_id")?
                    .or(extract_optional_str(obj, "a_buffer")?)
                    .ok_or_else(|| {
                        GpuError::InvalidArgument("`resident_free` requires `buffer_id`".to_owned())
                    })?;
                let info = self.resident_store.free(caller, buffer_id)?;
                let summary = json!({
                    "op": "resident_free",
                    "freed": info,
                });
                Ok(build_sanitized_tool_output(&summary, summary.clone()))
            }
            GpuOp::ResidentList => {
                let buffers = self.resident_store.list(caller);
                let session_bytes: u64 = buffers
                    .iter()
                    .fold(0_u64, |acc, item| acc.saturating_add(item.byte_size));
                let summary = json!({
                    "op": "resident_list",
                    "count": buffers.len(),
                    "session_bytes": session_bytes,
                    "buffers": buffers,
                });
                Ok(build_sanitized_tool_output(&summary, summary.clone()))
            }
            _ => Err(GpuError::InvalidArgument(
                "unexpected non-resident op routed to resident handler".to_owned(),
            )),
        }
    }
}

fn parse_reduce_op(raw: &str) -> Result<ReduceOp, GpuError> {
    match raw {
        "sum" => Ok(ReduceOp::Sum),
        "mean" => Ok(ReduceOp::Mean),
        "min" => Ok(ReduceOp::Min),
        "max" => Ok(ReduceOp::Max),
        "l2_norm" => Ok(ReduceOp::L2Norm),
        other => Err(GpuError::InvalidArgument(format!(
            "unsupported `reduce_op` value `{}`",
            sanitize_terminal_text(other)
        ))),
    }
}

fn parse_conv_padding(raw: Option<&str>) -> Result<ConvPadding, GpuError> {
    match raw {
        None | Some("valid") => Ok(ConvPadding::Valid),
        Some("same") => Ok(ConvPadding::Same),
        Some("full") => Ok(ConvPadding::Full),
        Some(other) => Err(GpuError::InvalidArgument(format!(
            "unsupported conv1d `padding` value `{}` (expected `valid`, `same`, or `full`)",
            sanitize_terminal_text(other)
        ))),
    }
}

fn parse_fft_direction(raw: Option<&str>) -> Result<FftDirection, GpuError> {
    match raw {
        None | Some("forward") => Ok(FftDirection::Forward),
        Some("inverse") => Ok(FftDirection::Inverse),
        Some(other) => Err(GpuError::InvalidArgument(format!(
            "unsupported fft `direction` value `{}` (expected `forward` or `inverse`)",
            sanitize_terminal_text(other)
        ))),
    }
}

fn gpu_input_schema_json() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["op"],
        "properties": {
            "op": {
                "type": "string",
                "enum": [
                    "info", "status", "warm",
                    "add", "sub", "mul", "div", "dot",
                    "reduce", "sum", "mean", "min", "max", "stats",
                    "cosine", "distance", "matmul", "conv1d", "fft", "eval",
                    "resident_alloc", "resident_read", "resident_free", "resident_list"
                ]
            },
            "a": { "type": "array", "items": { "type": "number" } },
            "b": { "type": "array", "items": { "type": "number" } },
            "a_buffer": { "type": "string" },
            "b_buffer": { "type": "string" },
            "buffer_id": { "type": "string" },
            "label": { "type": "string" },
            "store_as": { "type": "string" },
            "rows": { "type": "integer", "minimum": 1 },
            "inner": { "type": "integer", "minimum": 1 },
            "cols": { "type": "integer", "minimum": 1 },
            "stride": { "type": "integer", "minimum": 1 },
            "padding": { "type": "string", "enum": ["valid", "same", "full"] },
            "direction": { "type": "string", "enum": ["forward", "inverse"] },
            "reduce_op": { "type": "string", "enum": ["sum", "mean", "min", "max", "l2_norm"] },
            "expression": { "type": "string" },
            "device": { "type": "string", "enum": ["auto", "cpu", "worker", "vulkan", "gpu"] },
            "timeout_ms": { "type": "integer", "minimum": 100 }
        }
    })
}

#[async_trait]
impl Tool for GpuTool {
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: GPU_TOOL_ID.to_owned(),
            description: "Bounded vectorized math, tensor linear algebra, 1D convolution, radix-2 FFT, descriptive statistics, expression evaluation, and session-fenced resident buffers over a safe CPU backend or confined external compute worker."
                .to_owned(),
            input_schema_json: gpu_input_schema_json(),
            scheduling_class: SchedulingClass::Exec,
            conflict_footprint: None,
            approval_severity: ApprovalSeverity::High,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::LazyXdev,
            required_capabilities: gpu_required_capabilities(DevicePreference::Auto),
        }
    }

    fn invocation_capabilities(&self, arguments: &Value) -> Result<Vec<CapabilitySpec>, SdkError> {
        let obj = expect_strict_object(arguments, GPU_TOOL_ID, GPU_ALLOWED_KEYS)?;
        let device = extract_device_preference(obj)?;
        Ok(gpu_required_capabilities(device))
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "gpu invocation cancelled before execution".to_owned(),
            ));
        }

        // Fail closed immediately on empty granted_capabilities before touching any state.
        if invocation.granted_capabilities.is_empty() {
            authorize_gpu_invocation(&invocation.granted_capabilities, DevicePreference::Auto)?;
        }

        self.config.validate()?;
        let limits = &self.config.limits;
        let obj = expect_strict_object(&invocation.arguments_json, GPU_TOOL_ID, GPU_ALLOWED_KEYS)?;
        let device_pref = extract_device_preference(obj)?;
        authorize_gpu_invocation(&invocation.granted_capabilities, device_pref)?;

        let op_raw = extract_optional_str(obj, "op")?
            .ok_or_else(|| GpuError::InvalidArgument("gpu invocation requires `op`".to_owned()))?;
        let op = GpuOp::parse(op_raw)?;
        let timeout_ms = limits.resolve_timeout_ms(extract_optional_u64(obj, "timeout_ms")?)?;

        ctx.progress
            .emit(format!("gpu {}", op.as_str()), None, None)
            .await?;

        let caller = invocation.session_id;
        if matches!(
            op,
            GpuOp::ResidentAlloc | GpuOp::ResidentRead | GpuOp::ResidentFree | GpuOp::ResidentList
        ) {
            return Ok(self.handle_resident_op(op, obj, caller, limits)?);
        }

        let worker_authorized = has_worker_capability(&invocation.granted_capabilities);
        let backend = self.select_backend(device_pref, worker_authorized)?;
        let (res_bytes, res_count) = self.resident_store.global_stats();

        if op == GpuOp::Info {
            let mut info = backend.device_info(
                limits,
                res_bytes,
                res_count,
                self.config.allow_custom_kernels,
            );
            info.worker_available = self.worker_backend.is_some();
            let summary = json!({
                "op": "info",
                "device_info": info,
            });
            return Ok(build_sanitized_tool_output(&summary, summary.clone()));
        }

        if op == GpuOp::Warm {
            let mut scoped_limits = limits.clone();
            scoped_limits.timeout_ms = timeout_ms;
            let mut cancel_watch = ctx.cancel.clone();
            let warm_res = tokio::select! {
                biased;
                () = cancel_watch.cancelled() => {
                    Err(GpuError::Cancelled("gpu warm cancelled".to_owned()))
                }
                timed = tokio::time::timeout(
                    Duration::from_millis(timeout_ms),
                    backend.warm(
                        &scoped_limits,
                        res_bytes,
                        res_count,
                        self.config.allow_custom_kernels,
                    ),
                ) => {
                    match timed {
                        Ok(res) => res,
                        Err(_) => Err(GpuError::TimedOut(format!(
                            "gpu warm timed out after {timeout_ms} ms"
                        ))),
                    }
                }
            };
            let mut info = warm_res?;
            info.worker_available = self.worker_backend.is_some();
            let summary = json!({
                "op": "warm",
                "device_info": info,
            });
            return Ok(build_sanitized_tool_output(&summary, summary.clone()));
        }

        let store_as = extract_optional_str(obj, "store_as")?.map(str::to_owned);
        let request = self.build_compute_request(op, obj, caller, limits)?;

        let started = Instant::now();
        let output = self
            .run_compute_op(backend, request, limits, timeout_ms, &ctx.cancel)
            .await?;
        let elapsed_micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);

        let stored_buffer: Option<ResidentBufferInfo> = match store_as.as_deref() {
            Some(label) => Some(self.resident_store.alloc(
                caller,
                output.values.clone(),
                Some(label),
                limits,
            )?),
            None => None,
        };

        let clean_device = sanitize_terminal_text(&output.device_name);
        let preview = preview_values_json(&output.values, limits.max_output_preview_elements);
        let summary = json!({
            "op": op.as_str(),
            "device": clean_device,
            "backend": output.backend,
            "result": preview,
            "stats": output.stats,
            "stored_buffer": stored_buffer,
            "steps_executed": output.steps_executed,
            "elapsed_micros": elapsed_micros,
        });
        let details = json!({
            "op": op.as_str(),
            "device": clean_device,
            "backend": output.backend,
            "values": output.values,
            "complex_values": output.complex_values,
            "stats": output.stats,
            "stored_buffer": stored_buffer,
            "steps_executed": output.steps_executed,
            "elapsed_micros": elapsed_micros,
        });
        Ok(build_sanitized_tool_output(&summary, details))
    }
}

impl GpuTool {
    fn build_compute_request(
        &self,
        op: GpuOp,
        obj: &Map<String, Value>,
        caller: SessionId,
        limits: &ComputeLimits,
    ) -> Result<ComputeOpRequest, GpuError> {
        let name = op.as_str();
        let has_key = |key: &str| obj.get(key).is_some_and(|val| !val.is_null());
        if op != GpuOp::Matmul && (has_key("rows") || has_key("inner") || has_key("cols")) {
            return Err(GpuError::InvalidArgument(format!(
                "`{name}` does not accept `rows`, `inner`, or `cols`"
            )));
        }
        if op != GpuOp::Conv1d && (has_key("stride") || has_key("padding")) {
            return Err(GpuError::InvalidArgument(format!(
                "`{name}` does not accept `stride` or `padding`"
            )));
        }
        if op != GpuOp::Fft && has_key("direction") {
            return Err(GpuError::InvalidArgument(format!(
                "`{name}` does not accept `direction`"
            )));
        }
        if op != GpuOp::Eval && has_key("expression") {
            return Err(GpuError::InvalidArgument(format!(
                "`{name}` does not accept `expression`"
            )));
        }
        if op != GpuOp::Reduce && has_key("reduce_op") {
            return Err(GpuError::InvalidArgument(format!(
                "`{name}` does not accept `reduce_op`"
            )));
        }
        if matches!(
            op,
            GpuOp::Reduce | GpuOp::Sum | GpuOp::Mean | GpuOp::Min | GpuOp::Max | GpuOp::Stats
        ) && (has_key("b") || has_key("b_buffer"))
        {
            return Err(GpuError::InvalidArgument(format!(
                "`{name}` is unary and does not accept `b` or `b_buffer`"
            )));
        }

        match op {
            GpuOp::Add | GpuOp::Sub | GpuOp::Mul | GpuOp::Div | GpuOp::Dot => {
                let lhs = self.require_vector(obj, "a", "a_buffer", caller, limits, name)?;
                let rhs = self.require_vector(obj, "b", "b_buffer", caller, limits, name)?;
                let bin_op = match op {
                    GpuOp::Add => BinaryOp::Add,
                    GpuOp::Sub => BinaryOp::Sub,
                    GpuOp::Mul => BinaryOp::Mul,
                    GpuOp::Div => BinaryOp::Div,
                    _ => BinaryOp::Dot,
                };
                Ok(ComputeOpRequest::Binary {
                    op: bin_op,
                    lhs,
                    rhs,
                })
            }
            GpuOp::Reduce => {
                let reduce_raw = extract_optional_str(obj, "reduce_op")?.ok_or_else(|| {
                    GpuError::InvalidArgument(
                        "`reduce` requires `reduce_op` (`sum`, `mean`, `min`, `max`, or `l2_norm`)"
                            .to_owned(),
                    )
                })?;
                let reduce_op = parse_reduce_op(reduce_raw)?;
                let input = self.require_vector(obj, "a", "a_buffer", caller, limits, name)?;
                Ok(ComputeOpRequest::Reduce {
                    op: reduce_op,
                    input,
                })
            }
            GpuOp::Sum | GpuOp::Mean | GpuOp::Min | GpuOp::Max => {
                let input = self.require_vector(obj, "a", "a_buffer", caller, limits, name)?;
                let reduce_op = match op {
                    GpuOp::Sum => ReduceOp::Sum,
                    GpuOp::Mean => ReduceOp::Mean,
                    GpuOp::Min => ReduceOp::Min,
                    _ => ReduceOp::Max,
                };
                Ok(ComputeOpRequest::Reduce {
                    op: reduce_op,
                    input,
                })
            }
            GpuOp::Stats => {
                let input = self.require_vector(obj, "a", "a_buffer", caller, limits, name)?;
                Ok(ComputeOpRequest::Stats { input })
            }
            GpuOp::Cosine | GpuOp::Distance => {
                let rows = self.require_vector(obj, "a", "a_buffer", caller, limits, name)?;
                let query = self.require_vector(obj, "b", "b_buffer", caller, limits, name)?;
                let sim_op = if op == GpuOp::Cosine {
                    SimilarityOp::Cosine
                } else {
                    SimilarityOp::Distance
                };
                Ok(ComputeOpRequest::Similarity {
                    op: sim_op,
                    rows,
                    query,
                })
            }
            GpuOp::Matmul => {
                let rows = extract_optional_usize(obj, "rows")?.ok_or_else(|| {
                    GpuError::InvalidArgument("`matmul` requires `rows`".to_owned())
                })?;
                let inner = extract_optional_usize(obj, "inner")?.ok_or_else(|| {
                    GpuError::InvalidArgument("`matmul` requires `inner`".to_owned())
                })?;
                let cols = extract_optional_usize(obj, "cols")?.ok_or_else(|| {
                    GpuError::InvalidArgument("`matmul` requires `cols`".to_owned())
                })?;
                let lhs = self.require_vector(obj, "a", "a_buffer", caller, limits, name)?;
                let rhs = self.require_vector(obj, "b", "b_buffer", caller, limits, name)?;
                // Pre-allocation shape & MAC validation before forwarding to backend.
                let _shape =
                    limits.checked_matmul_shape(rows, inner, cols, lhs.len(), rhs.len())?;
                Ok(ComputeOpRequest::Matmul {
                    lhs,
                    rhs,
                    rows,
                    inner,
                    cols,
                })
            }
            GpuOp::Conv1d => {
                let signal = self.require_vector(obj, "a", "a_buffer", caller, limits, name)?;
                let kernel = self.require_vector(obj, "b", "b_buffer", caller, limits, name)?;
                let stride = extract_optional_usize(obj, "stride")?.unwrap_or(1);
                let padding = parse_conv_padding(extract_optional_str(obj, "padding")?)?;
                Ok(ComputeOpRequest::Conv1d {
                    signal,
                    kernel,
                    stride,
                    padding,
                })
            }
            GpuOp::Fft => {
                let real = self.require_vector(obj, "a", "a_buffer", caller, limits, name)?;
                let imag = self.resolve_vector(obj, "b", "b_buffer", caller, limits)?;
                let direction = parse_fft_direction(extract_optional_str(obj, "direction")?)?;
                let _ops = limits.checked_fft_len(real.len())?;
                Ok(ComputeOpRequest::Fft {
                    real,
                    imag,
                    direction,
                })
            }
            GpuOp::Eval => {
                let expression = extract_optional_str(obj, "expression")?
                    .ok_or_else(|| {
                        GpuError::InvalidArgument("`eval` requires `expression`".to_owned())
                    })?
                    .to_owned();
                let lhs = self.require_vector(obj, "a", "a_buffer", caller, limits, name)?;
                let rhs = self.resolve_vector(obj, "b", "b_buffer", caller, limits)?;
                Ok(ComputeOpRequest::Eval {
                    expression,
                    lhs,
                    rhs,
                })
            }
            GpuOp::Info
            | GpuOp::Warm
            | GpuOp::ResidentAlloc
            | GpuOp::ResidentRead
            | GpuOp::ResidentFree
            | GpuOp::ResidentList => Err(GpuError::InvalidArgument(format!(
                "op `{name}` is not a vector compute request"
            ))),
        }
    }
}
