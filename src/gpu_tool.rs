//! Slot 3 [`GpuTool`] implementing [`oms_sdk::Tool`] for bounded vectorized math, tensor,
//! signal-processing, expression evaluation, and session-fenced resident buffer operations.

mod schema;

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, CapabilitySpec, MountMode, SchedulingClass, SessionId, SpeculationClass,
    ToolDescriptor, ToolInvocation, ToolOutput,
};
use oms_sdk::{CancelSignal, SdkError, Tool, ToolExecutionContext};
use serde_json::{Map, Value, json};

use self::schema::{
    GPU_ALLOWED_KEYS, GpuOp, expected_op_output_shape, gpu_input_schema_json, parse_conv_padding,
    parse_fft_direction, parse_reduce_op, split_complex_bins,
};
use crate::{
    backend::{ComputeBackendPort, ComputeOpOutput, ComputeOpRequest, SafeCpuComputeBackend},
    error::GpuError,
    input::{
        expect_strict_object, extract_bounded_complex_vector, extract_bounded_f32_vector,
        extract_device_preference, extract_optional_str, extract_optional_u64,
        extract_optional_usize,
    },
    limits::ComputeLimits,
    output::{
        build_resident_read_response, build_validated_tool_output, finalize_compute_response,
        will_exceed_inline_budget,
    },
    policy::{
        GpuToolConfig, authorize_gpu_invocation, gpu_required_capabilities, has_worker_capability,
    },
    resident::{
        ConnectionSessionScope, ResidentBufferStore, ResidentTypedBuffer, derive_complex_label,
    },
    types::{BinaryOp, DevicePreference, GPU_TOOL_ID, ReduceOp, ResidentBufferKind, SimilarityOp},
};

/// Teardown headroom added to the outer safety-net timeout when a backend manages its own inner
/// deadline and process-tree cleanup, preventing the outer future from dropping before worker
/// teardown finishes.
const BACKEND_TEARDOWN_HEADROOM_MS: u64 = 2_000;

/// Slot 3 bounded GPU/compute tool (`oms_sdk::Tool`) backed by [`SafeCpuComputeBackend`] and an
/// optional [`ComputeBackendPort`] external confined worker, with session-fenced resident buffers.
#[derive(Clone)]
pub struct GpuTool {
    config: Arc<GpuToolConfig>,
    cpu_backend: Arc<SafeCpuComputeBackend>,
    worker_backend: Option<Arc<dyn ComputeBackendPort>>,
    resident_store: Arc<ResidentBufferStore>,
    connection_scope: Option<Arc<ConnectionSessionScope>>,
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
        let outer_ms = if backend.manages_internal_deadline() {
            timeout_ms.saturating_add(BACKEND_TEARDOWN_HEADROOM_MS)
        } else {
            timeout_ms
        };
        let deadline = Duration::from_millis(outer_ms);
        if let Ok(res) = tokio::time::timeout(
            deadline,
            backend.execute_op(request, &scoped_limits, cancel),
        )
        .await
        {
            res
        } else {
            backend.cleanup_after_interrupt().await;
            Err(GpuError::TimedOut(format!(
                "gpu compute timed out after {timeout_ms} ms"
            )))
        }
    }

    fn handle_resident_op(
        &self,
        op: GpuOp,
        obj: &Map<String, Value>,
        caller: SessionId,
        limits: &ComputeLimits,
    ) -> Result<ToolOutput, GpuError> {
        let has_key = |key: &str| obj.get(key).is_some_and(|val| !val.is_null());
        if op != GpuOp::ResidentRead && (has_key("offset") || has_key("limit")) {
            return Err(GpuError::InvalidArgument(format!(
                "`{}` does not accept `offset` or `limit`",
                op.as_str()
            )));
        }
        if has_key("complex_buffer") {
            return Err(GpuError::InvalidArgument(format!(
                "`{}` does not accept `complex_buffer` (use `buffer_id`)",
                op.as_str()
            )));
        }
        if !matches!(op, GpuOp::ResidentAlloc | GpuOp::ResidentAppend) && has_key("complex_values")
        {
            return Err(GpuError::InvalidArgument(format!(
                "`{}` does not accept `complex_values`",
                op.as_str()
            )));
        }
        match op {
            GpuOp::ResidentAlloc => {
                if has_key("b") || has_key("b_buffer") {
                    return Err(GpuError::InvalidArgument(
                        "`resident_alloc` does not accept `b` or `b_buffer`".to_owned(),
                    ));
                }
                let label = extract_optional_str(obj, "label")?;
                let staged = if let Some(raw_bins) =
                    obj.get("complex_values").filter(|val| !val.is_null())
                {
                    if has_key("a") || has_key("a_buffer") {
                        return Err(GpuError::InvalidArgument(
                            "specify either `complex_values` or `a`/`a_buffer`, not both"
                                .to_owned(),
                        ));
                    }
                    let bins = extract_bounded_complex_vector(raw_bins, "complex_values", limits)?;
                    self.resident_store
                        .stage_alloc_complex(caller, bins, label, limits)?
                } else {
                    let data = self.require_vector(
                        obj,
                        "a",
                        "a_buffer",
                        caller,
                        limits,
                        "resident_alloc",
                    )?;
                    self.resident_store
                        .stage_alloc(caller, data, label, limits)?
                };
                let info = staged.info();
                let summary = json!({
                    "op": "resident_alloc",
                    "buffer": info,
                });
                let output = build_validated_tool_output(&summary, summary.clone(), limits)?;
                let _committed = staged.commit()?;
                Ok(output)
            }
            GpuOp::ResidentAppend => {
                if has_key("b")
                    || has_key("b_buffer")
                    || has_key("a_buffer")
                    || has_key("label")
                    || has_key("store_as")
                {
                    return Err(GpuError::InvalidArgument(
                        "`resident_append` accepts `buffer_id` with either `a` or `complex_values`"
                            .to_owned(),
                    ));
                }
                let buffer_id = extract_optional_str(obj, "buffer_id")?.ok_or_else(|| {
                    GpuError::InvalidArgument("`resident_append` requires `buffer_id`".to_owned())
                })?;
                let raw_a = obj.get("a").filter(|val| !val.is_null());
                let raw_bins = obj.get("complex_values").filter(|val| !val.is_null());
                match (raw_a, raw_bins) {
                    (Some(_), Some(_)) => Err(GpuError::InvalidArgument(
                        "specify either `a` or `complex_values` for `resident_append`, not both"
                            .to_owned(),
                    )),
                    (None, None) => Err(GpuError::InvalidArgument(
                        "`resident_append` requires `a` or `complex_values`".to_owned(),
                    )),
                    (Some(vals_json), None) => {
                        let chunk = extract_bounded_f32_vector(vals_json, "a", limits)?;
                        let appended = chunk.len();
                        let (_info, output) = self.resident_store.append_f32_checked(
                            caller,
                            buffer_id,
                            chunk,
                            limits,
                            |projected| {
                                let summary = json!({
                                    "op": "resident_append",
                                    "buffer": projected,
                                    "appended_elements": appended,
                                });
                                build_validated_tool_output(&summary, summary.clone(), limits)
                            },
                        )?;
                        Ok(output)
                    }
                    (None, Some(bins_json)) => {
                        let chunk =
                            extract_bounded_complex_vector(bins_json, "complex_values", limits)?;
                        let appended = chunk.len();
                        let (_info, output) = self.resident_store.append_complex_checked(
                            caller,
                            buffer_id,
                            chunk,
                            limits,
                            |projected| {
                                let summary = json!({
                                    "op": "resident_append",
                                    "buffer": projected,
                                    "appended_elements": appended,
                                });
                                build_validated_tool_output(&summary, summary.clone(), limits)
                            },
                        )?;
                        Ok(output)
                    }
                }
            }
            GpuOp::ResidentRead => {
                let buffer_id = extract_optional_str(obj, "buffer_id")?
                    .or(extract_optional_str(obj, "a_buffer")?)
                    .ok_or_else(|| {
                        GpuError::InvalidArgument("`resident_read` requires `buffer_id`".to_owned())
                    })?;
                let offset = extract_optional_usize(obj, "offset")?.unwrap_or(0);
                let explicit_limit = extract_optional_usize(obj, "limit")?;
                build_resident_read_response(
                    &self.resident_store,
                    caller,
                    buffer_id,
                    offset,
                    explicit_limit,
                    limits,
                )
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
                build_validated_tool_output(&summary, summary.clone(), limits)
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
                build_validated_tool_output(&summary, summary.clone(), limits)
            }
            _ => Err(GpuError::InvalidArgument(
                "unexpected non-resident op routed to resident handler".to_owned(),
            )),
        }
    }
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
        let _superseded = self
            .resident_store
            .enforce_session_active(caller, invocation.binding.as_ref())?;
        if let Some(ref scope) = self.connection_scope {
            scope.track(caller);
        }

        if matches!(
            op,
            GpuOp::ResidentAlloc
                | GpuOp::ResidentAppend
                | GpuOp::ResidentRead
                | GpuOp::ResidentFree
                | GpuOp::ResidentList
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
            return Ok(build_validated_tool_output(
                &summary,
                summary.clone(),
                limits,
            )?);
        }

        if op == GpuOp::Warm {
            let mut scoped_limits = limits.clone();
            scoped_limits.timeout_ms = timeout_ms;
            let warm_res = if backend.manages_internal_deadline() {
                let outer_ms = timeout_ms.saturating_add(BACKEND_TEARDOWN_HEADROOM_MS);
                if let Ok(res) = tokio::time::timeout(
                    Duration::from_millis(outer_ms),
                    backend.warm_with_cancel(
                        &scoped_limits,
                        res_bytes,
                        res_count,
                        self.config.allow_custom_kernels,
                        &ctx.cancel,
                    ),
                )
                .await
                {
                    res
                } else {
                    backend.cleanup_after_interrupt().await;
                    Err(GpuError::TimedOut(format!(
                        "gpu warm timed out after {timeout_ms} ms"
                    )))
                }
            } else {
                let mut cancel_watch = ctx.cancel.clone();
                let res = tokio::select! {
                    biased;
                    () = cancel_watch.cancelled() => {
                        Err(GpuError::Cancelled("gpu warm cancelled".to_owned()))
                    }
                    timed = tokio::time::timeout(
                        Duration::from_millis(timeout_ms),
                        backend.warm_with_cancel(
                            &scoped_limits,
                            res_bytes,
                            res_count,
                            self.config.allow_custom_kernels,
                            &ctx.cancel,
                        ),
                    ) => {
                        match timed {
                            Ok(inner) => inner,
                            Err(_) => Err(GpuError::TimedOut(format!(
                                "gpu warm timed out after {timeout_ms} ms"
                            ))),
                        }
                    }
                };
                if matches!(res, Err(GpuError::TimedOut(_) | GpuError::Cancelled(_))) {
                    backend.cleanup_after_interrupt().await;
                }
                res
            };
            let mut info = warm_res?;
            info.worker_available = self.worker_backend.is_some();
            let summary = json!({
                "op": "warm",
                "device_info": info,
            });
            return Ok(build_validated_tool_output(
                &summary,
                summary.clone(),
                limits,
            )?);
        }

        let store_as = extract_optional_str(obj, "store_as")?.map(str::to_owned);
        let request = self.build_compute_request(op, obj, caller, limits)?;

        // Budget serialized response and required resident storage BEFORE dispatching compute.
        let (expected_output_len, has_complex) = expected_op_output_shape(&request, limits)?;
        let overflow_label = format!("overflow:{}", op.as_str());
        if store_as.is_some() || will_exceed_inline_budget(expected_output_len, has_complex, limits)
        {
            let label = store_as.as_deref().or(Some(overflow_label.as_str()));
            if has_complex {
                let complex_label = derive_complex_label(store_as.as_deref(), op.as_str());
                let _bytes = self.resident_store.check_batch_alloc_capacity(
                    caller,
                    &[
                        (ResidentBufferKind::F32, expected_output_len, label),
                        (
                            ResidentBufferKind::ComplexF32,
                            expected_output_len,
                            Some(complex_label.as_str()),
                        ),
                    ],
                    limits,
                )?;
            } else {
                let _bytes = self.resident_store.check_alloc_capacity(
                    caller,
                    expected_output_len,
                    label,
                    limits,
                )?;
            }
        }

        let started = Instant::now();
        let output = self
            .run_compute_op(backend, request, limits, timeout_ms, &ctx.cancel)
            .await?;
        let elapsed_micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);

        Ok(finalize_compute_response(
            op.as_str(),
            output,
            elapsed_micros,
            caller,
            store_as.as_deref(),
            &self.resident_store,
            limits,
        )?)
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
        if has_key("offset") || has_key("limit") {
            return Err(GpuError::InvalidArgument(format!(
                "`{name}` does not accept `offset` or `limit`"
            )));
        }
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
        if op != GpuOp::Fft && (has_key("complex_buffer") || has_key("complex_values")) {
            return Err(GpuError::InvalidArgument(format!(
                "`{name}` does not accept `complex_buffer` or `complex_values`"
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
                let direction = parse_fft_direction(extract_optional_str(obj, "direction")?)?;
                let complex_buf_id = extract_optional_str(obj, "complex_buffer")?;
                let complex_inline = obj.get("complex_values").filter(|val| !val.is_null());
                let has_real_or_imag =
                    has_key("a") || has_key("a_buffer") || has_key("b") || has_key("b_buffer");

                let (real, imag) = match (complex_buf_id, complex_inline) {
                    (Some(_), Some(_)) => {
                        return Err(GpuError::InvalidArgument(
                            "specify only one of `complex_buffer`, `complex_values`, or `a`/`a_buffer`"
                                .to_owned(),
                        ));
                    }
                    (Some(buf_id), None) => {
                        if has_real_or_imag {
                            return Err(GpuError::InvalidArgument(
                                "cannot combine `complex_buffer` with `a`, `b`, `a_buffer`, or `b_buffer`"
                                    .to_owned(),
                            ));
                        }
                        let (_info, bins) = self.resident_store.read_complex(caller, buf_id)?;
                        let _ops = limits.checked_fft_len(bins.len())?;
                        split_complex_bins(&bins)
                    }
                    (None, Some(raw_bins)) => {
                        if has_real_or_imag {
                            return Err(GpuError::InvalidArgument(
                                "cannot combine `complex_values` with `a`, `b`, `a_buffer`, or `b_buffer`"
                                    .to_owned(),
                            ));
                        }
                        let bins =
                            extract_bounded_complex_vector(raw_bins, "complex_values", limits)?;
                        let _ops = limits.checked_fft_len(bins.len())?;
                        split_complex_bins(&bins)
                    }
                    (None, None) => {
                        let inline_a = obj.get("a").filter(|val| !val.is_null());
                        let a_buf_id = extract_optional_str(obj, "a_buffer")?;
                        match (inline_a, a_buf_id) {
                            (Some(_), Some(_)) => {
                                return Err(GpuError::InvalidArgument(
                                    "specify either `a` or `a_buffer`, not both".to_owned(),
                                ));
                            }
                            (None, Some(buf_id)) => {
                                let (_info, typed) =
                                    self.resident_store.read_typed(caller, buf_id)?;
                                match typed {
                                    ResidentTypedBuffer::ComplexF32(bins) => {
                                        if has_key("b") || has_key("b_buffer") {
                                            return Err(GpuError::InvalidArgument(
                                                "cannot combine complex `a_buffer` with `b` or `b_buffer`"
                                                    .to_owned(),
                                            ));
                                        }
                                        let _ops = limits.checked_fft_len(bins.len())?;
                                        split_complex_bins(&bins)
                                    }
                                    ResidentTypedBuffer::F32(real_vec) => {
                                        let _bytes =
                                            limits.checked_element_bytes(real_vec.len())?;
                                        let imag_vec = self
                                            .resolve_vector(obj, "b", "b_buffer", caller, limits)?;
                                        let _ops = limits.checked_fft_len(real_vec.len())?;
                                        (real_vec, imag_vec)
                                    }
                                }
                            }
                            (Some(raw_a), None) => {
                                let real_vec = extract_bounded_f32_vector(raw_a, "a", limits)?;
                                let imag_vec =
                                    self.resolve_vector(obj, "b", "b_buffer", caller, limits)?;
                                let _ops = limits.checked_fft_len(real_vec.len())?;
                                (real_vec, imag_vec)
                            }
                            (None, None) => {
                                return Err(GpuError::InvalidArgument(
                                    "`fft` requires `a`, `a_buffer`, `complex_values`, or `complex_buffer`"
                                        .to_owned(),
                                ));
                            }
                        }
                    }
                };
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
            | GpuOp::ResidentAppend
            | GpuOp::ResidentRead
            | GpuOp::ResidentFree
            | GpuOp::ResidentList => Err(GpuError::InvalidArgument(format!(
                "op `{name}` is not a vector compute request"
            ))),
        }
    }
}
