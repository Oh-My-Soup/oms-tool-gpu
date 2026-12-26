//! Behavioral and security verification tests for `GpuTool`, `GpuKernelTool`, `ComputeLimits`,
//! `CompiledExpression`, `SafeCpuComputeBackend`, and `ResidentBufferStore`.

use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, BranchId, CapabilitySpec, ContentBlock, FsConstraints, LogicalCallId,
    ModuleManifest, ModuleTransport, MountMode, NetworkProtocol, RedirectPolicy,
    RelativeResourcePath, ResourceHandleId, SchedulingClass, SessionId, SpeculationClass,
    ToolInvocation, ToolOutput, TrustClass, TurnId,
};
use oms_sdk::{
    CancelSignal, DenyAllHostCapProxy, EarlierSettled, ProgressReporter, SdkError, Tool as _,
    ToolExecutionContext,
};
use oms_tool_gpu::{
    BinaryOp, CompiledExpression, ComputeBackendKind, ComputeBackendPort, ComputeLimits,
    ComputeOpOutput, ComputeOpRequest, DevicePreference, FftDirection, GPU_COMPUTE_HANDLE,
    GPU_KERNEL_HANDLE, GPU_KERNEL_TOOL_ID, GPU_TOOL_ID, GPU_WORKER_HANDLE, GpuDeviceInfo, GpuError,
    GpuKernelTool, GpuTool, GpuToolConfig, KernelOpOutput, KernelOpRequest, KernelStageSpec,
    MIN_TIMEOUT_MS, MODULE_ID, PUBLISHER_ID, ResidentBufferStore, SafeCpuComputeBackend,
    module_manifest_toml, narrow_f64_to_finite_f32, validate_kernel_pipeline,
};
use serde_json::{Value, json};

fn make_ctx(cancel: CancelSignal) -> ToolExecutionContext {
    ToolExecutionContext {
        host_caps: Arc::new(DenyAllHostCapProxy::new("gpu test denies host fs")),
        progress: ProgressReporter::noop(LogicalCallId::initial()),
        cancel,
        earlier_settled: EarlierSettled::default(),
    }
}

fn make_invocation(
    tool_id: &str,
    session_id: SessionId,
    arguments_json: Value,
    granted_capabilities: Vec<CapabilitySpec>,
) -> ToolInvocation {
    ToolInvocation {
        logical_call_id: LogicalCallId::initial(),
        tool_id: tool_id.to_owned(),
        arguments_json,
        session_id,
        branch_id: BranchId::initial(),
        turn_id: TurnId::initial(),
        binding: None,
        granted_capabilities,
    }
}

fn spawn_grant(handles: &[&str]) -> Vec<CapabilitySpec> {
    vec![CapabilitySpec::ProcessSpawn {
        allowed_program_handles: handles
            .iter()
            .map(|name| ResourceHandleId::new(*name).unwrap())
            .collect(),
        allow_network: false,
    }]
}

fn first_text(output: &ToolOutput) -> &str {
    match output.content_blocks.first() {
        Some(ContentBlock::Text { text }) => text.as_str(),
        _ => "",
    }
}

fn details_values(output: &ToolOutput) -> Vec<f32> {
    output
        .details_json
        .get("values")
        .and_then(Value::as_array)
        .unwrap()
        .iter()
        .map(|item| narrow_f64_to_finite_f32(item.as_f64().unwrap(), "details_values").unwrap())
        .collect()
}

fn assert_approx_slice(actual: &[f32], expected: &[f32], eps: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "length mismatch: actual={actual:?} expected={expected:?}"
    );
    for (idx, (act, exp)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (act - exp).abs() <= eps,
            "mismatch at index {idx}: actual={act}, expected={exp}, eps={eps}"
        );
    }
}

#[test]
fn oms_module_manifest_parses_and_declares_confined_native_trust_class() {
    let manifest = ModuleManifest::from_toml_str(module_manifest_toml()).unwrap();
    assert_eq!(manifest.module_id.as_str(), MODULE_ID);
    assert_eq!(manifest.publisher_id.as_str(), PUBLISHER_ID);
    assert_eq!(manifest.trust_class, TrustClass::ConfinedNative);
    assert_eq!(manifest.transport, ModuleTransport::NativeRpcStdio);
    assert_eq!(
        manifest
            .entrypoint
            .as_ref()
            .map(RelativeResourcePath::as_str),
        Some("bin/oms-tool-gpu")
    );
    assert_eq!(manifest.interfaces.len(), 1);
    let caps = &manifest.interfaces[0].capabilities;
    assert_eq!(caps.len(), 1);
    match &caps[0] {
        CapabilitySpec::ProcessSpawn {
            allowed_program_handles,
            allow_network,
        } => {
            assert!(!allow_network);
            let names: Vec<&str> = allowed_program_handles
                .iter()
                .map(ResourceHandleId::as_str)
                .collect();
            assert_eq!(
                names,
                vec![GPU_COMPUTE_HANDLE, GPU_KERNEL_HANDLE, GPU_WORKER_HANDLE]
            );
        }
        other => panic!("unexpected capability spec in manifest: {other:?}"),
    }
}

#[test]
fn gpu_and_kernel_descriptors_declare_exec_scheduling_and_high_approval_severity() {
    let gpu = GpuTool::new(GpuToolConfig::new());
    let kernel = GpuKernelTool::new(GpuToolConfig::new());

    let gpu_desc = gpu.descriptor();
    assert_eq!(gpu_desc.tool_id, GPU_TOOL_ID);
    assert_eq!(gpu_desc.scheduling_class, SchedulingClass::Exec);
    assert_eq!(gpu_desc.approval_severity, ApprovalSeverity::High);
    assert_eq!(gpu_desc.speculation_class, SpeculationClass::None);
    assert_eq!(gpu_desc.mount_mode, MountMode::LazyXdev);
    assert_eq!(
        gpu_desc.required_capabilities,
        spawn_grant(&[GPU_COMPUTE_HANDLE])
    );

    let kernel_desc = kernel.descriptor();
    assert_eq!(kernel_desc.tool_id, GPU_KERNEL_TOOL_ID);
    assert_eq!(kernel_desc.scheduling_class, SchedulingClass::Exec);
    assert_eq!(kernel_desc.approval_severity, ApprovalSeverity::High);
    assert_eq!(kernel_desc.speculation_class, SpeculationClass::None);
    assert_eq!(kernel_desc.mount_mode, MountMode::LazyXdev);
    assert_eq!(
        kernel_desc.required_capabilities,
        spawn_grant(&[GPU_KERNEL_HANDLE])
    );

    let worker_caps = gpu
        .invocation_capabilities(&json!({"op": "sum", "a": [1.0], "device": "worker"}))
        .unwrap();
    assert_eq!(
        worker_caps,
        spawn_grant(&[GPU_COMPUTE_HANDLE, GPU_WORKER_HANDLE])
    );

    let kernel_worker_caps = kernel
        .invocation_capabilities(&json!({"expression": "x + 1", "a": [1.0], "device": "vulkan"}))
        .unwrap();
    assert_eq!(
        kernel_worker_caps,
        spawn_grant(&[GPU_KERNEL_HANDLE, GPU_WORKER_HANDLE])
    );
}

#[tokio::test]
async fn gpu_tool_fails_closed_on_empty_or_wrong_grants_for_every_operation() {
    let gpu = GpuTool::new(GpuToolConfig::new());
    let session = SessionId::new(1);

    let payloads = [
        json!({"op": "info"}),
        json!({"op": "status"}),
        json!({"op": "warm"}),
        json!({"op": "add", "a": [1.0], "b": [2.0]}),
        json!({"op": "sub", "a": [1.0], "b": [2.0]}),
        json!({"op": "mul", "a": [1.0], "b": [2.0]}),
        json!({"op": "div", "a": [1.0], "b": [2.0]}),
        json!({"op": "dot", "a": [1.0], "b": [2.0]}),
        json!({"op": "reduce", "reduce_op": "sum", "a": [1.0]}),
        json!({"op": "sum", "a": [1.0]}),
        json!({"op": "stats", "a": [1.0, 2.0]}),
        json!({"op": "cosine", "a": [1.0, 0.0], "b": [1.0, 0.0]}),
        json!({"op": "distance", "a": [1.0, 0.0], "b": [0.0, 1.0]}),
        json!({"op": "matmul", "rows": 1, "inner": 1, "cols": 1, "a": [2.0], "b": [3.0]}),
        json!({"op": "conv1d", "a": [1.0, 2.0], "b": [1.0]}),
        json!({"op": "fft", "a": [1.0, 0.0]}),
        json!({"op": "eval", "expression": "x * 2", "a": [1.0]}),
        json!({"op": "resident_alloc", "a": [1.0]}),
        json!({"op": "resident_read", "buffer_id": "res_buf_1"}),
        json!({"op": "resident_free", "buffer_id": "res_buf_1"}),
        json!({"op": "resident_list"}),
    ];

    for payload in payloads {
        let err = gpu
            .execute(
                make_invocation(GPU_TOOL_ID, session, payload.clone(), Vec::new()),
                make_ctx(CancelSignal::never()),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, SdkError::CapabilityDenied(_)),
            "expected CapabilityDenied on empty grants for {payload}, got {err:?}"
        );
    }

    // Non-matching grants (FsRead, NetworkConnect, wrong ProcessSpawn handle) also fail closed.
    let unrelated_grants = vec![
        vec![CapabilitySpec::FsRead {
            root_handle: ResourceHandleId::new("workspace").unwrap(),
            subpath: None,
            constraints: FsConstraints::default(),
        }],
        vec![CapabilitySpec::NetworkConnect {
            origin: "https://example.com".to_owned(),
            protocol: NetworkProtocol::Https,
            redirect_policy: RedirectPolicy::DenyAll,
        }],
        spawn_grant(&[GPU_KERNEL_HANDLE]),
        spawn_grant(&["unrelated-program"]),
    ];
    for grants in unrelated_grants {
        let err = gpu
            .execute(
                make_invocation(GPU_TOOL_ID, session, json!({"op": "info"}), grants.clone()),
                make_ctx(CancelSignal::never()),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, SdkError::CapabilityDenied(_)),
            "expected CapabilityDenied for grants {grants:?}, got {err:?}"
        );
    }

    // Requesting worker device without gpu-worker handle fails closed.
    let err = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({"op": "sum", "a": [1.0], "device": "worker"}),
                spawn_grant(&[GPU_COMPUTE_HANDLE]),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, SdkError::CapabilityDenied(_)));
}

#[tokio::test]
async fn gpu_kernel_tool_fails_closed_on_empty_or_insufficient_grants_and_disabled_config() {
    let kernel = GpuKernelTool::new(GpuToolConfig::new());
    let session = SessionId::new(1);

    // Empty grants denied even for validate_only.
    for payload in [
        json!({"expression": "x * 2", "a": [1.0, 2.0]}),
        json!({"expression": "x * 2", "a": [1.0, 2.0], "validate_only": true}),
    ] {
        let err = kernel
            .execute(
                make_invocation(GPU_KERNEL_TOOL_ID, session, payload, Vec::new()),
                make_ctx(CancelSignal::never()),
            )
            .await
            .unwrap_err();
        assert!(matches!(err, SdkError::CapabilityDenied(_)));
    }

    // Having only `gpu-compute` does NOT authorize `gpu_kernel`.
    let err = kernel
        .execute(
            make_invocation(
                GPU_KERNEL_TOOL_ID,
                session,
                json!({"expression": "x + 1", "a": [1.0]}),
                spawn_grant(&[GPU_COMPUTE_HANDLE]),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, SdkError::CapabilityDenied(_)));

    // Requesting `device: "worker"` without `gpu-worker` fails closed.
    let err = kernel
        .execute(
            make_invocation(
                GPU_KERNEL_TOOL_ID,
                session,
                json!({"expression": "x + 1", "a": [1.0], "device": "worker"}),
                spawn_grant(&[GPU_KERNEL_HANDLE]),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, SdkError::CapabilityDenied(_)));

    // Disabled programmable kernels fail closed even with full grants.
    let disabled = GpuKernelTool::new(GpuToolConfig::new().with_allow_custom_kernels(false));
    let err = disabled
        .execute(
            make_invocation(
                GPU_KERNEL_TOOL_ID,
                session,
                json!({"expression": "x + 1", "a": [1.0]}),
                spawn_grant(&[GPU_KERNEL_HANDLE, GPU_WORKER_HANDLE]),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, SdkError::CapabilityDenied(_)));
}

#[tokio::test]
async fn vector_binary_reduce_stats_and_similarity_operations_produce_exact_results() {
    let gpu = GpuTool::new(GpuToolConfig::new());
    let session = SessionId::new(10);
    let grants = spawn_grant(&[GPU_COMPUTE_HANDLE]);

    let info = gpu
        .execute(
            make_invocation(GPU_TOOL_ID, session, json!({"op": "info"}), grants.clone()),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    assert!(!info.is_error);
    assert_eq!(info.details_json["device_info"]["state"], "cold");

    let warm = gpu
        .execute(
            make_invocation(GPU_TOOL_ID, session, json!({"op": "warm"}), grants.clone()),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    assert_eq!(warm.details_json["device_info"]["state"], "warm");

    let cases: &[(&str, Value, &[f32])] = &[
        (
            "add",
            json!({"op": "add", "a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]}),
            &[5.0, 7.0, 9.0],
        ),
        (
            "sub",
            json!({"op": "sub", "a": [10.0, 2.0], "b": [3.0, 5.0]}),
            &[7.0, -3.0],
        ),
        (
            "mul",
            json!({"op": "mul", "a": [2.0, -3.0], "b": [4.0, 5.0]}),
            &[8.0, -15.0],
        ),
        (
            "div",
            json!({"op": "div", "a": [9.0, 10.0], "b": [3.0, 4.0]}),
            &[3.0, 2.5],
        ),
        (
            "dot",
            json!({"op": "dot", "a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]}),
            &[32.0],
        ),
        (
            "sum",
            json!({"op": "sum", "a": [1.0, 2.0, 3.0, 4.0]}),
            &[10.0],
        ),
        (
            "mean",
            json!({"op": "mean", "a": [2.0, 4.0, 6.0, 8.0]}),
            &[5.0],
        ),
        ("min", json!({"op": "min", "a": [5.0, -2.0, 8.0]}), &[-2.0]),
        ("max", json!({"op": "max", "a": [5.0, -2.0, 8.0]}), &[8.0]),
        (
            "reduce_l2",
            json!({"op": "reduce", "reduce_op": "l2_norm", "a": [3.0, 4.0]}),
            &[5.0],
        ),
        (
            "cosine",
            json!({"op": "cosine", "a": [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], "b": [1.0, 0.0]}),
            &[1.0, 0.0, 0.0],
        ),
        (
            "cosine_zero_query",
            json!({"op": "cosine", "a": [1.0, 2.0], "b": [0.0, 0.0]}),
            &[0.0],
        ),
        (
            "distance",
            json!({"op": "distance", "a": [0.0, 0.0, 3.0, 4.0], "b": [3.0, 4.0]}),
            &[5.0, 0.0],
        ),
    ];

    for (label, payload, expected) in cases {
        let out = gpu
            .execute(
                make_invocation(GPU_TOOL_ID, session, payload.clone(), grants.clone()),
                make_ctx(CancelSignal::never()),
            )
            .await
            .unwrap_or_else(|err| panic!("case `{label}` failed: {err:?}"));
        assert_approx_slice(&details_values(&out), expected, 1e-5);
    }

    let stats_out = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({"op": "stats", "a": [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]}),
                grants,
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    let stats = &stats_out.details_json["stats"];
    assert_eq!(stats["count"], 8);
    assert!((stats["mean"].as_f64().unwrap() - 5.0).abs() < 1e-5);
    assert!((stats["variance"].as_f64().unwrap() - 4.0).abs() < 1e-5);
    assert!((stats["std_dev"].as_f64().unwrap() - 2.0).abs() < 1e-5);
    assert!((stats["median"].as_f64().unwrap() - 4.5).abs() < 1e-5);
    assert!((stats["min"].as_f64().unwrap() - 2.0).abs() < 1e-5);
    assert!((stats["max"].as_f64().unwrap() - 9.0).abs() < 1e-5);
}

#[tokio::test]
async fn matmul_conv1d_and_fft_roundtrip_match_reference_mathematics() {
    let gpu = GpuTool::new(GpuToolConfig::new());
    let session = SessionId::new(11);
    let grants = spawn_grant(&[GPU_COMPUTE_HANDLE]);

    // [1 2 3; 4 5 6] * [7 8; 9 10; 11 12] = [58 64; 139 154]
    let matmul = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({
                    "op": "matmul",
                    "rows": 2,
                    "inner": 3,
                    "cols": 2,
                    "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                    "b": [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
                }),
                grants.clone(),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    assert_approx_slice(&details_values(&matmul), &[58.0, 64.0, 139.0, 154.0], 1e-5);

    // Discrete convolution: [1, 2, 3] * [1, 2]
    let conv_full = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({"op": "conv1d", "a": [1.0, 2.0, 3.0], "b": [1.0, 2.0], "padding": "full"}),
                grants.clone(),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    assert_approx_slice(&details_values(&conv_full), &[1.0, 4.0, 7.0, 6.0], 1e-5);

    let conv_valid = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({"op": "conv1d", "a": [1.0, 2.0, 3.0], "b": [1.0, 2.0], "padding": "valid"}),
                grants.clone(),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    assert_approx_slice(&details_values(&conv_valid), &[4.0, 7.0], 1e-5);

    let conv_strided = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({
                    "op": "conv1d",
                    "a": [1.0, 2.0, 3.0, 4.0],
                    "b": [1.0, 1.0],
                    "padding": "same",
                    "stride": 2
                }),
                grants.clone(),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    assert_approx_slice(&details_values(&conv_strided), &[3.0, 7.0], 1e-5);

    // FFT forward + inverse roundtrip
    let original = vec![1.0_f32, -2.0, 3.5, 0.25, -1.5, 4.0, 0.0, 2.25];
    let fwd = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({"op": "fft", "a": original, "direction": "forward"}),
                grants.clone(),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    let bins = fwd.details_json["complex_values"].as_array().unwrap();
    assert_eq!(bins.len(), 8);
    // DC bin equals sum of original samples (7.5).
    assert!((bins[0]["re"].as_f64().unwrap() - 7.5).abs() < 1e-4);
    assert!(bins[0]["im"].as_f64().unwrap().abs() < 1e-4);

    let re_bins: Vec<f64> = bins.iter().map(|bin| bin["re"].as_f64().unwrap()).collect();
    let im_bins: Vec<f64> = bins.iter().map(|bin| bin["im"].as_f64().unwrap()).collect();

    let inv = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({"op": "fft", "a": re_bins, "b": im_bins, "direction": "inverse"}),
                grants,
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    let inv_bins = inv.details_json["complex_values"].as_array().unwrap();
    let recovered_re: Vec<f32> = inv_bins
        .iter()
        .map(|bin| narrow_f64_to_finite_f32(bin["re"].as_f64().unwrap(), "fft_re").unwrap())
        .collect();
    let recovered_im: Vec<f32> = inv_bins
        .iter()
        .map(|bin| narrow_f64_to_finite_f32(bin["im"].as_f64().unwrap(), "fft_im").unwrap())
        .collect();
    assert_approx_slice(&recovered_re, &original, 1e-4);
    assert_approx_slice(&recovered_im, &[0.0; 8], 1e-4);
}

#[tokio::test]
async fn eval_and_kernel_pipelines_support_builtins_lazy_masking_and_dry_run_validation() {
    let gpu = GpuTool::new(GpuToolConfig::new());
    let kernel = GpuKernelTool::new(GpuToolConfig::new());
    let session = SessionId::new(12);

    // Lazy ternary masking prevents division by zero on the untaken branch.
    let masked = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({
                    "op": "eval",
                    "expression": "x > 0 ? 1 / x : 0",
                    "a": [0.0, 2.0, -4.0, 0.5]
                }),
                spawn_grant(&[GPU_COMPUTE_HANDLE]),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    assert_approx_slice(&details_values(&masked), &[0.0, 0.5, 0.0, 2.0], 1e-5);

    // Multi-stage pipeline with iterations using `iter`, `clamp`, `lerp`, and `relu`.
    let pipe_out = kernel
        .execute(
            make_invocation(
                GPU_KERNEL_TOOL_ID,
                session,
                json!({
                    "pipeline": [
                        {"expression": "relu(x + y) + iter", "label": "activate"},
                        "clamp(x * 0.5, 0, 10)"
                    ],
                    "a": [-2.0, 2.0, 6.0],
                    "b": [1.0, 2.0, 2.0],
                    "iterations": 2,
                    "workgroups": [1, 1, 1],
                    "workgroup_size": [8, 1, 1]
                }),
                spawn_grant(&[GPU_KERNEL_HANDLE]),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    // Iter 0: stage0 -> [0, 4, 8], stage1 -> [0, 2, 4]
    // Iter 1: stage0 -> [relu(1)+1=2, relu(4)+1=5, relu(6)+1=7], stage1 -> [1, 2.5, 3.5]
    assert_approx_slice(&details_values(&pipe_out), &[1.0, 2.5, 3.5], 1e-5);
    assert_eq!(pipe_out.details_json["plan"]["stage_count"], 2);
    assert_eq!(pipe_out.details_json["plan"]["dispatch"]["iterations"], 2);

    // Dry-run validation returns plan without executing.
    let dry_run = kernel
        .execute(
            make_invocation(
                GPU_KERNEL_TOOL_ID,
                session,
                json!({
                    "expression": "lerp(x, y, 0.25)",
                    "a": [0.0, 4.0],
                    "b": [4.0, 8.0],
                    "validate_only": true
                }),
                spawn_grant(&[GPU_KERNEL_HANDLE]),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    assert_eq!(dry_run.details_json["valid"], true);
    assert_eq!(dry_run.details_json["validate_only"], true);
    assert!(dry_run.details_json.get("values").is_none());
}

#[tokio::test]
async fn nan_infinity_overflow_and_division_by_zero_are_rejected_fail_closed() {
    let cpu = SafeCpuComputeBackend::new();
    let limits = ComputeLimits::default();
    let cancel = CancelSignal::never();

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = cpu
            .execute_op_sync(
                &ComputeOpRequest::Binary {
                    op: BinaryOp::Add,
                    lhs: vec![1.0, bad],
                    rhs: vec![1.0, 2.0],
                },
                &limits,
                &cancel,
            )
            .unwrap_err();
        assert!(matches!(err, GpuError::NonFiniteValue(_)));

        let err_fft = cpu
            .execute_op_sync(
                &ComputeOpRequest::Fft {
                    real: vec![bad, 0.0],
                    imag: None,
                    direction: FftDirection::Forward,
                },
                &limits,
                &cancel,
            )
            .unwrap_err();
        assert!(matches!(err_fft, GpuError::NonFiniteValue(_)));
    }

    // Division by +0.0 and -0.0 rejected explicitly.
    for zero in [0.0_f32, -0.0_f32] {
        let err = cpu
            .execute_op_sync(
                &ComputeOpRequest::Binary {
                    op: BinaryOp::Div,
                    lhs: vec![1.0],
                    rhs: vec![zero],
                },
                &limits,
                &cancel,
            )
            .unwrap_err();
        assert!(matches!(err, GpuError::DivisionByZero(_)));
    }

    // Overflow to infinity in matmul rejected fail-closed.
    let err_overflow = cpu
        .execute_op_sync(
            &ComputeOpRequest::Matmul {
                lhs: vec![1e38_f32],
                rhs: vec![1e38_f32],
                rows: 1,
                inner: 1,
                cols: 1,
            },
            &limits,
            &cancel,
        )
        .unwrap_err();
    assert!(matches!(err_overflow, GpuError::NonFiniteValue(_)));

    // Tool boundary catches f64->f32 overflow (1e40), div-by-zero, sqrt(-1), exp(1000), and
    // NaN inside min(...) without swallowing NaN.
    let gpu = GpuTool::new(GpuToolConfig::new());
    let kernel = GpuKernelTool::new(GpuToolConfig::new());
    let session = SessionId::new(13);

    let json_inf = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({"op": "sum", "a": [1e40]}),
                spawn_grant(&[GPU_COMPUTE_HANDLE]),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap_err();
    assert!(matches!(json_inf, SdkError::InvalidArgument(_)));

    for bad_expr in [
        "1 / x",
        "sqrt(-1)",
        "log(-1)",
        "exp(1000)",
        "min(sqrt(-1), 0)",
        "1e38 * 1e38",
    ] {
        let err = kernel
            .execute(
                make_invocation(
                    GPU_KERNEL_TOOL_ID,
                    session,
                    json!({"expression": bad_expr, "a": [0.0]}),
                    spawn_grant(&[GPU_KERNEL_HANDLE]),
                ),
                make_ctx(CancelSignal::never()),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, SdkError::InvalidArgument(_)),
            "expected InvalidArgument for bad expression `{bad_expr}`, got {err:?}"
        );
    }

    // Unknown extra JSON fields are rejected fail-closed.
    let unknown_field = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({"op": "info", "unexpected_key": true}),
                spawn_grant(&[GPU_COMPUTE_HANDLE]),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap_err();
    assert!(matches!(unknown_field, SdkError::InvalidArgument(_)));
}

#[tokio::test]
async fn pre_allocation_limits_reject_oversized_dimensions_ast_workgroups_and_budgets() {
    let tight_limits = ComputeLimits {
        max_elements: 8,
        max_matrix_dim: 4,
        max_matmul_macs: 16,
        max_conv_kernel_len: 3,
        max_conv_ops: 8,
        max_fft_len: 8,
        max_expr_bytes: 64,
        max_expr_depth: 4,
        max_expr_nodes: 8,
        max_pipeline_stages: 2,
        max_workgroups: [2, 2, 1],
        max_workgroup_size: [4, 4, 1],
        max_invocations_per_workgroup: 8,
        max_total_invocations: 16,
        max_iterations: 3,
        max_step_budget: 24,
        timeout_ms: 5_000,
        ..ComputeLimits::default()
    };

    // Checked arithmetic guards prevent usize/u64 overflow BEFORE allocating.
    assert!(matches!(
        tight_limits.checked_matmul_shape(usize::MAX, 2, 2, 1, 1),
        Err(GpuError::LimitExceeded(_))
    ));
    assert!(matches!(
        tight_limits.checked_matmul_shape(4, 4, 4, 16, 16),
        Err(GpuError::LimitExceeded(_))
    ));
    assert!(matches!(
        tight_limits.checked_conv1d_shape(usize::MAX, 2, 1, 1, 1),
        Err(GpuError::LimitExceeded(_))
    ));
    assert!(matches!(
        tight_limits.checked_fft_len(6),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(matches!(
        tight_limits.checked_fft_len(16),
        Err(GpuError::LimitExceeded(_))
    ));

    // Expression AST depth, node count, byte length, and forbidden constructs rejected.
    assert!(matches!(
        CompiledExpression::compile("((((((x))))))", &tight_limits),
        Err(GpuError::LimitExceeded(_))
    ));
    assert!(matches!(
        CompiledExpression::compile("x + x + x + x + x + x + x + x + x", &tight_limits),
        Err(GpuError::LimitExceeded(_))
    ));
    assert!(matches!(
        CompiledExpression::compile(&"x + ".repeat(30), &tight_limits),
        Err(GpuError::LimitExceeded(_))
    ));
    for forbidden in ["x; y", "a[0]", "shader_fn(x)", "x > 0", ""] {
        assert!(
            matches!(
                CompiledExpression::compile(forbidden, &tight_limits),
                Err(GpuError::ExpressionSyntax(_))
            ),
            "expected syntax rejection for `{forbidden}`"
        );
    }

    let config = GpuToolConfig::new().with_limits(tight_limits.clone());
    let gpu = GpuTool::new(config.clone());
    let kernel = GpuKernelTool::new(config);
    let session = SessionId::new(14);

    // Oversized input array rejected prior to Vec<f32> allocation.
    let too_long = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({"op": "sum", "a": [1, 2, 3, 4, 5, 6, 7, 8, 9]}),
                spawn_grant(&[GPU_COMPUTE_HANDLE]),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap_err();
    assert!(matches!(too_long, SdkError::InvalidArgument(_)));

    // Unbounded / invalid kernel dispatches all fail closed.
    let bad_kernel_calls = [
        // Exceeds max_workgroups
        json!({"expression": "x + 1", "a": [1.0, 2.0], "workgroups": [3, 1, 1], "workgroup_size": [2, 1, 1]}),
        // Zero workgroup dimension
        json!({"expression": "x + 1", "a": [1.0, 2.0], "workgroups": [0, 1, 1], "workgroup_size": [2, 1, 1]}),
        // Workgroup local invocations 4*4=16 > max_invocations_per_workgroup(8)
        json!({"expression": "x + 1", "a": [1.0, 2.0], "workgroups": [1, 1, 1], "workgroup_size": [4, 4, 1]}),
        // Total invocations 2*2*8=32 > max_total_invocations(16)
        json!({"expression": "x + 1", "a": [1.0, 2.0], "workgroups": [2, 2, 1], "workgroup_size": [4, 2, 1]}),
        // Dispatch grid too small to cover 4 elements
        json!({"expression": "x + 1", "a": [1.0, 2.0, 3.0, 4.0], "workgroups": [1, 1, 1], "workgroup_size": [2, 1, 1]}),
        // Iterations exceed max_iterations(3)
        json!({"expression": "x + 1", "a": [1.0], "iterations": 4}),
        // Step budget exceeded: 8 elements * 3 nodes * 2 iters = 48 > 24
        json!({"expression": "x + 1", "a": [1, 2, 3, 4, 5, 6, 7, 8], "iterations": 2, "workgroups": [2, 1, 1], "workgroup_size": [4, 1, 1]}),
        // Pipeline stages exceed max_pipeline_stages(2)
        json!({"pipeline": ["x + 1", "x + 1", "x + 1"], "a": [1.0]}),
        // Timeout below minimum
        json!({"expression": "x + 1", "a": [1.0], "timeout_ms": MIN_TIMEOUT_MS - 1}),
        // Timeout above configured cap
        json!({"expression": "x + 1", "a": [1.0], "timeout_ms": 6_000}),
    ];

    for payload in bad_kernel_calls {
        let err = kernel
            .execute(
                make_invocation(
                    GPU_KERNEL_TOOL_ID,
                    session,
                    payload.clone(),
                    spawn_grant(&[GPU_KERNEL_HANDLE]),
                ),
                make_ctx(CancelSignal::never()),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, SdkError::InvalidArgument(_)),
            "expected InvalidArgument for invalid kernel payload {payload}, got {err:?}"
        );
    }

    // Direct pipeline validator also enforces bounds.
    let stage = KernelStageSpec {
        expression: "x + 1".to_owned(),
        label: None,
    };
    let plan = validate_kernel_pipeline(
        &[stage],
        4,
        Some([1, 1, 1]),
        Some([4, 1, 1]),
        Some(1),
        &tight_limits,
    )
    .unwrap();
    assert_eq!(plan.dispatch.total_invocations, 4);
}

#[tokio::test]
async fn resident_buffers_enforce_session_isolation_fencing_and_byte_quotas() {
    let limits = ComputeLimits {
        max_resident_bytes_per_session: 32, // 8 f32 elements per session
        max_resident_buffers_per_session: 2,
        max_total_resident_bytes: 48, // 12 f32 elements globally
        ..ComputeLimits::default()
    };

    let store = Arc::new(ResidentBufferStore::new());
    let cpu = Arc::new(SafeCpuComputeBackend::new());
    let config = GpuToolConfig::new().with_limits(limits);
    let gpu = GpuTool::with_backends(config.clone(), Arc::clone(&cpu), None, Arc::clone(&store));
    let kernel = GpuKernelTool::with_backends(config, cpu, None, Arc::clone(&store));

    let session_a = SessionId::new(100);
    let session_b = SessionId::new(200);
    let gpu_grants = spawn_grant(&[GPU_COMPUTE_HANDLE]);
    let kernel_grants = spawn_grant(&[GPU_KERNEL_HANDLE]);

    // Session A allocates a resident buffer with ANSI escape sequences in label (must be sanitized).
    let alloc_out = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session_a,
                json!({
                    "op": "resident_alloc",
                    "a": [1.0, 2.0, 3.0, 4.0],
                    "label": "\u{001b}[31mweights\u{001b}[0m"
                }),
                gpu_grants.clone(),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    let buf_id = alloc_out.details_json["buffer"]["buffer_id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(alloc_out.details_json["buffer"]["label"], "weights");
    assert_eq!(alloc_out.details_json["buffer"]["byte_size"], 16);

    // Session A can compute using `a_buffer` and persist output with `store_as`.
    let computed = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session_a,
                json!({
                    "op": "mul",
                    "a_buffer": buf_id,
                    "b": [2.0, 2.0, 2.0, 2.0],
                    "store_as": "scaled"
                }),
                gpu_grants.clone(),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    assert_approx_slice(&details_values(&computed), &[2.0, 4.0, 6.0, 8.0], 1e-5);
    let scaled_id = computed.details_json["stored_buffer"]["buffer_id"]
        .as_str()
        .unwrap()
        .to_owned();

    // Session A can also execute `GpuKernelTool` over its own resident buffer.
    let kernel_res = kernel
        .execute(
            make_invocation(
                GPU_KERNEL_TOOL_ID,
                session_a,
                json!({"expression": "x + 10", "a_buffer": scaled_id}),
                kernel_grants.clone(),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    assert_approx_slice(
        &details_values(&kernel_res),
        &[12.0, 14.0, 16.0, 18.0],
        1e-5,
    );

    // Session A hits max_resident_buffers_per_session (2) on third allocation.
    let over_count = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session_a,
                json!({"op": "resident_alloc", "a": [1.0]}),
                gpu_grants.clone(),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap_err();
    assert!(matches!(over_count, SdkError::InvalidArgument(_)));

    // Session B MUST NOT see Session A's buffers in `resident_list`.
    let list_b = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session_b,
                json!({"op": "resident_list"}),
                gpu_grants.clone(),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    assert_eq!(list_b.details_json["count"], 0);

    // Session B attempting to read, compute over, kernel-run over, or free Session A's buffer
    // MUST fail closed with CapabilityDenied (ForeignOwnerConflict).
    for foreign_call in [
        json!({"op": "resident_read", "buffer_id": buf_id}),
        json!({"op": "sum", "a_buffer": buf_id}),
        json!({"op": "resident_free", "buffer_id": buf_id}),
    ] {
        let err = gpu
            .execute(
                make_invocation(GPU_TOOL_ID, session_b, foreign_call, gpu_grants.clone()),
                make_ctx(CancelSignal::never()),
            )
            .await
            .unwrap_err();
        assert!(matches!(err, SdkError::CapabilityDenied(_)));
    }

    let foreign_kernel = kernel
        .execute(
            make_invocation(
                GPU_KERNEL_TOOL_ID,
                session_b,
                json!({"expression": "x * 2", "a_buffer": buf_id}),
                kernel_grants,
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap_err();
    assert!(matches!(foreign_kernel, SdkError::CapabilityDenied(_)));

    // Session B attempting 20 bytes exceeds global cap (32 + 20 = 52 > 48).
    let over_global = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session_b,
                json!({"op": "resident_alloc", "a": [1.0, 2.0, 3.0, 4.0, 5.0]}),
                gpu_grants.clone(),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap_err();
    assert!(matches!(over_global, SdkError::InvalidArgument(_)));

    // Session A frees one buffer, restoring quota cleanly.
    let freed = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session_a,
                json!({"op": "resident_free", "buffer_id": buf_id}),
                gpu_grants,
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    assert_eq!(freed.details_json["freed"]["buffer_id"], buf_id);
    assert_eq!(store.global_stats(), (16, 1));
    assert_eq!(store.release_session(session_a), 1);
    assert_eq!(store.global_stats(), (0, 0));
}

struct SlowSanitizingBackend;

#[async_trait]
impl ComputeBackendPort for SlowSanitizingBackend {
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
        SafeCpuComputeBackend::new().device_info(
            limits,
            resident_bytes,
            resident_count,
            allow_custom_kernels,
        )
    }

    async fn warm(
        &self,
        _limits: &ComputeLimits,
        _resident_bytes: u64,
        _resident_count: usize,
        _allow_custom_kernels: bool,
    ) -> Result<GpuDeviceInfo, GpuError> {
        tokio::time::sleep(Duration::from_millis(500)).await;
        Err(GpuError::WorkerOperation(
            "\u{001b}[31mboom\u{001b}[0m\u{202E}evil".to_owned(),
        ))
    }

    async fn execute_op(
        &self,
        _request: ComputeOpRequest,
        _limits: &ComputeLimits,
        _cancel: &CancelSignal,
    ) -> Result<ComputeOpOutput, GpuError> {
        tokio::time::sleep(Duration::from_millis(500)).await;
        Ok(ComputeOpOutput {
            device_name: "\u{001b}[32mfake\u{001b}[0m".to_owned(),
            backend: ComputeBackendKind::ConfinedWorker,
            values: vec![1.0],
            complex_values: None,
            stats: None,
            steps_executed: 1,
        })
    }

    async fn execute_kernel(
        &self,
        _request: KernelOpRequest,
        _limits: &ComputeLimits,
        _cancel: &CancelSignal,
    ) -> Result<KernelOpOutput, GpuError> {
        tokio::time::sleep(Duration::from_millis(500)).await;
        Ok(KernelOpOutput {
            device_name: "slow".to_owned(),
            backend: ComputeBackendKind::ConfinedWorker,
            values: vec![1.0],
            steps_executed: 1,
        })
    }
}

#[tokio::test]
async fn cancellation_timeout_preview_truncation_and_text_sanitization_are_enforced() {
    let (tx, signal) = CancelSignal::channel();
    tx.send(true).unwrap();

    let gpu = GpuTool::new(GpuToolConfig::new());
    let kernel = GpuKernelTool::new(GpuToolConfig::new());
    let session = SessionId::new(15);

    assert!(matches!(
        gpu.execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({"op": "sum", "a": [1.0, 2.0]}),
                spawn_grant(&[GPU_COMPUTE_HANDLE]),
            ),
            make_ctx(signal.clone()),
        )
        .await
        .unwrap_err(),
        SdkError::Cancelled(_)
    ));

    assert!(matches!(
        kernel
            .execute(
                make_invocation(
                    GPU_KERNEL_TOOL_ID,
                    session,
                    json!({"expression": "x + 1", "a": [1.0]}),
                    spawn_grant(&[GPU_KERNEL_HANDLE]),
                ),
                make_ctx(signal),
            )
            .await
            .unwrap_err(),
        SdkError::Cancelled(_)
    ));

    // Timeout enforcement via slow backend.
    let timeout_limits = ComputeLimits {
        timeout_ms: 120,
        ..ComputeLimits::default()
    };
    let slow_cfg = GpuToolConfig::new().with_limits(timeout_limits);
    let slow_worker: Arc<dyn ComputeBackendPort> = Arc::new(SlowSanitizingBackend);
    let slow_gpu = GpuTool::with_backends(
        slow_cfg.clone(),
        Arc::new(SafeCpuComputeBackend::new()),
        Some(Arc::clone(&slow_worker)),
        Arc::new(ResidentBufferStore::new()),
    );
    let slow_kernel = GpuKernelTool::with_backends(
        slow_cfg,
        Arc::new(SafeCpuComputeBackend::new()),
        Some(slow_worker),
        Arc::new(ResidentBufferStore::new()),
    );

    assert!(matches!(
        slow_gpu
            .execute(
                make_invocation(
                    GPU_TOOL_ID,
                    session,
                    json!({"op": "sum", "a": [1.0], "device": "worker", "timeout_ms": 100}),
                    spawn_grant(&[GPU_COMPUTE_HANDLE, GPU_WORKER_HANDLE]),
                ),
                make_ctx(CancelSignal::never()),
            )
            .await
            .unwrap_err(),
        SdkError::TimedOut(_)
    ));

    assert!(matches!(
        slow_kernel
            .execute(
                make_invocation(
                    GPU_KERNEL_TOOL_ID,
                    session,
                    json!({"expression": "x + 1", "a": [1.0], "device": "worker", "timeout_ms": 100}),
                    spawn_grant(&[GPU_KERNEL_HANDLE, GPU_WORKER_HANDLE]),
                ),
                make_ctx(CancelSignal::never()),
            )
            .await
            .unwrap_err(),
        SdkError::TimedOut(_)
    ));

    // Error text sanitization strips ANSI CSI and BiDi override sequences.
    let sdk_err: SdkError =
        GpuError::WorkerOperation("\u{001b}[31mdriver\u{001b}[0m \u{202E}bad".to_owned()).into();
    let msg = sdk_err.to_string();
    assert!(!msg.contains('\u{001b}'));
    assert!(!msg.contains('\u{202E}'));
    assert!(msg.contains("driver"));

    // Output preview truncates inline text while preserving full values in details_json.
    let preview_limits = ComputeLimits {
        max_output_preview_elements: 4,
        ..ComputeLimits::default()
    };
    let preview_gpu = GpuTool::new(GpuToolConfig::new().with_limits(preview_limits));
    let out = preview_gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({"op": "add", "a": [1, 2, 3, 4, 5, 6], "b": [1, 1, 1, 1, 1, 1]}),
                spawn_grant(&[GPU_COMPUTE_HANDLE]),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    let summary: Value = serde_json::from_str(first_text(&out)).unwrap();
    assert_eq!(summary["result"]["truncated"], true);
    assert_eq!(summary["result"]["count"], 6);
    assert_eq!(summary["result"]["preview"].as_array().unwrap().len(), 4);
    assert_eq!(details_values(&out).len(), 6);

    // Ensure DevicePreference::Auto/Cpu/Worker roundtrip serialization cleanly.
    let pref: DevicePreference = serde_json::from_str("\"vulkan\"").unwrap();
    assert_eq!(pref, DevicePreference::Worker);

    // `device: "auto"` with a configured external worker MUST NOT dispatch to the worker unless
    // the caller holds `gpu-worker`; it runs cleanly on SafeCpuComputeBackend instead!
    let auto_without_worker_grant = slow_gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({"op": "sum", "a": [2.0, 3.0], "device": "auto"}),
                spawn_grant(&[GPU_COMPUTE_HANDLE]),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    assert_eq!(
        auto_without_worker_grant.details_json["backend"],
        "safe_cpu"
    );
    assert_approx_slice(&details_values(&auto_without_worker_grant), &[5.0], 1e-5);

    // Mismatched op-specific fields fail closed.
    for bad_op_args in [
        json!({"op": "sum", "a": [1.0], "b": [2.0]}),
        json!({"op": "add", "a": [1.0], "b": [2.0], "rows": 1}),
        json!({"op": "add", "a": [1.0], "b": [2.0], "stride": 1}),
        json!({"op": "add", "a": [1.0], "b": [2.0], "direction": "forward"}),
        json!({"op": "add", "a": [1.0], "b": [2.0], "expression": "x + 1"}),
        json!({"op": "sum", "a": [1.0], "reduce_op": "sum"}),
    ] {
        let err = preview_gpu
            .execute(
                make_invocation(
                    GPU_TOOL_ID,
                    session,
                    bad_op_args.clone(),
                    spawn_grant(&[GPU_COMPUTE_HANDLE]),
                ),
                make_ctx(CancelSignal::never()),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, SdkError::InvalidArgument(_)),
            "expected InvalidArgument for mismatched op fields {bad_op_args}, got {err:?}"
        );
    }

    // Extreme opposite-sign equality comparison in expression does not overflow on subtraction.
    let extreme_cmp = preview_gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({"op": "eval", "expression": "x == y ? 1 : 0", "a": [3e38, -0.0], "b": [-3e38, 0.0]}),
                spawn_grant(&[GPU_COMPUTE_HANDLE]),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    assert_approx_slice(&details_values(&extreme_cmp), &[0.0, 1.0], 1e-5);
}

#[tokio::test]
async fn canonical_expression_roundtrip_preserves_depth_bytes_and_associativity_under_tight_limits()
{
    let depth_4_limits = ComputeLimits {
        max_expr_depth: 4,
        ..ComputeLimits::default()
    };
    let kernel_d4 = GpuKernelTool::new(GpuToolConfig::new().with_limits(depth_4_limits.clone()));
    let session = SessionId::new(30);
    let grants = spawn_grant(&[GPU_KERNEL_HANDLE]);

    // `x + 1 + 2 + 3 + 4` has AST depth 4 and MUST both validate_only and execute cleanly.
    for expr in ["x + 1 + 2 + 3 + 4", "----x"] {
        let dry = kernel_d4
            .execute(
                make_invocation(
                    GPU_KERNEL_TOOL_ID,
                    session,
                    json!({"expression": expr, "a": [2.0], "validate_only": true}),
                    grants.clone(),
                ),
                make_ctx(CancelSignal::never()),
            )
            .await
            .unwrap();
        assert_eq!(dry.details_json["valid"], true);

        let ran = kernel_d4
            .execute(
                make_invocation(
                    GPU_KERNEL_TOOL_ID,
                    session,
                    json!({"expression": expr, "a": [2.0]}),
                    grants.clone(),
                ),
                make_ctx(CancelSignal::never()),
            )
            .await
            .unwrap();
        let expected = if expr == "----x" { 2.0 } else { 12.0 };
        assert_approx_slice(&details_values(&ran), &[expected], 1e-5);
    }

    // Deeply nested redundant parens MUST still be rejected under max_expr_depth = 4.
    assert!(matches!(
        CompiledExpression::compile("((((((x))))))", &depth_4_limits),
        Err(GpuError::LimitExceeded(_))
    ));

    // 32-term left-associative sum executes cleanly under default max_expr_depth = 32.
    let sum32 = format!("x{}", " + 1".repeat(32));
    let kernel_default = GpuKernelTool::new(GpuToolConfig::new());
    let sum32_out = kernel_default
        .execute(
            make_invocation(
                GPU_KERNEL_TOOL_ID,
                session,
                json!({"expression": sum32, "a": [10.0]}),
                grants.clone(),
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    assert_approx_slice(&details_values(&sum32_out), &[42.0], 1e-5);

    // Compact scientific and leading-dot expressions never grow past max_expr_bytes on round-trip.
    for (expr, cap, expected) in [
        ("1e-30+1e-30+1e-30", 17_usize, 3e-30_f32),
        (".5+.5+.5", 8_usize, 1.5_f32),
        ("mix(x,y,.5)", 11_usize, 3.0_f32),
    ] {
        let byte_limits = ComputeLimits {
            max_expr_bytes: cap,
            ..ComputeLimits::default()
        };
        let compiled = CompiledExpression::compile(expr, &byte_limits).unwrap();
        assert!(
            compiled.canonical_source().len() <= cap,
            "canonical `{}` ({} bytes) exceeded cap {cap} for `{expr}`",
            compiled.canonical_source(),
            compiled.canonical_source().len()
        );
        let kernel_bytes = GpuKernelTool::new(GpuToolConfig::new().with_limits(byte_limits));
        let out = kernel_bytes
            .execute(
                make_invocation(
                    GPU_KERNEL_TOOL_ID,
                    session,
                    json!({"expression": expr, "a": [2.0], "b": [4.0]}),
                    grants.clone(),
                ),
                make_ctx(CancelSignal::never()),
            )
            .await
            .unwrap();
        assert_approx_slice(&details_values(&out), &[expected], 1e-5);
    }

    // Explicit right-associative grouping preserves IEEE-754 floating-point evaluation order.
    let assoc_out = kernel_default
        .execute(
            make_invocation(
                GPU_KERNEL_TOOL_ID,
                session,
                json!({"expression": "1e20 + (-1e20 + 1)", "a": [0.0]}),
                grants,
            ),
            make_ctx(CancelSignal::never()),
        )
        .await
        .unwrap();
    assert_approx_slice(&details_values(&assoc_out), &[0.0], 1e-5);
}

#[tokio::test(flavor = "current_thread")]
async fn cpu_stats_enforces_max_step_budget_and_async_offload_cancels_skewed_shapes() {
    let cpu = SafeCpuComputeBackend::new();
    let tight_budget = ComputeLimits {
        max_elements: 16,
        max_step_budget: 4,
        ..ComputeLimits::default()
    };
    let stats_err = cpu
        .execute_op_sync(
            &ComputeOpRequest::Stats {
                input: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            },
            &tight_budget,
            &CancelSignal::never(),
        )
        .unwrap_err();
    assert!(matches!(stats_err, GpuError::LimitExceeded(_)));

    // Running on a single-threaded Tokio executor verifies SafeCpuComputeBackend::execute_op
    // offloads onto spawn_blocking and cancels a skewed 1-row matmul mid-row without starving the
    // async runtime.
    let backend = Arc::new(SafeCpuComputeBackend::new());
    let (tx, signal) = CancelSignal::channel();
    let limits = ComputeLimits::default();
    // Skewed shape: 1 row x 1024 inner x 1024 cols = 1,048,576 MACs in a single row.
    let req = ComputeOpRequest::Matmul {
        lhs: vec![1.0_f32; 1_024],
        rhs: vec![1.0_f32; 1_024 * 1_024],
        rows: 1,
        inner: 1_024,
        cols: 1_024,
    };
    let backend_clone = Arc::clone(&backend);
    let compute_task =
        tokio::spawn(async move { backend_clone.execute_op(req, &limits, &signal).await });
    tokio::time::sleep(Duration::from_millis(2)).await;
    tx.send(true).unwrap();
    let cancel_outcome = compute_task.await.unwrap();
    assert!(matches!(cancel_outcome, Err(GpuError::Cancelled(_))));
}
