//! Integration tests for `ConfinedComputeWorker` policy/transport validation and full Protobuf
//! RPC round-trips over both in-memory duplex streams and the standalone `oms-tool-gpu` binary.

use std::{path::PathBuf, sync::Arc, time::Duration};

use oms_confinement::{StdioConfig, StdioMode};
use oms_contracts::{
    ApprovalSeverity, BranchId, CapabilitySpec, ConnectionEpoch, ContentBlock, ContractSlot,
    LogicalCallId, ResourceHandleId, SchedulingClass, SessionId, ToolInvocation, ToolOutput,
    TrustClass, TurnId,
};
use oms_sdk::{
    CancelSignal, DenyAllHostCapProxy, EarlierSettled, ProgressReporter, RpcToolClient, SdkError,
    Tool as _, ToolExecutionContext, default_handshake_info,
};
use oms_tool_gpu::{
    BackendState, BinaryOp, ComplexF32, ComputeBackendKind, ComputeBackendPort, ComputeLimits,
    ComputeOpRequest, ConfinedComputeWorker, ConfinedWorkerConfig, DuplexWorkerTransport,
    GPU_COMPUTE_HANDLE, GPU_KERNEL_HANDLE, GPU_KERNEL_TOOL_ID, GPU_TOOL_ID, GPU_WORKER_HANDLE,
    GpuError, GpuKernelTool, GpuTool, GpuToolConfig, MODULE_ID, MODULE_VERSION, ReduceOp,
    ResidentBufferStore, SafeCpuComputeBackend, SimilarityOp, WorkerRequestFrame,
    WorkerResponseFrame, build_rpc_server, build_worker_confinement_policy,
    narrow_f64_to_finite_f32, serve_tool_io_with_backends, worker_stdio_config,
};
use oms_wire::{WireDeadlines, WireLimits};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};

fn make_ctx() -> ToolExecutionContext {
    ToolExecutionContext {
        host_caps: Arc::new(DenyAllHostCapProxy::new("rpc test denies host fs")),
        progress: ProgressReporter::noop(LogicalCallId::initial()),
        cancel: CancelSignal::never(),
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

#[test]
fn confined_worker_policy_enforces_no_network_no_subprocess_clean_env_and_rlimits() {
    let bin_path = PathBuf::from(env!("CARGO_BIN_EXE_oms-tool-gpu"));
    let cfg = ConfinedWorkerConfig::new(&bin_path, "oms/tool-gpu-test")
        .with_max_address_space_bytes(256 * 1024 * 1024)
        .with_max_cpu_seconds(Some(30));

    let policy = build_worker_confinement_policy(&cfg).unwrap();
    assert!(!policy.allow_network);
    assert!(!policy.allow_subprocess);
    assert!(!policy.allow_standard_devices);
    assert_eq!(policy.authorization_domain_id, "oms/tool-gpu-test");
    assert_eq!(policy.rlimits.max_file_size_bytes, Some(0));
    assert!(policy.rlimits.disable_core_dumps);
    assert_eq!(
        policy.rlimits.max_address_space_bytes,
        Some(256 * 1024 * 1024)
    );
    assert_eq!(policy.rlimits.max_cpu_seconds, Some(30));
    assert!(policy.exec_path.is_absolute());
    assert!(
        policy
            .allowed_env
            .iter()
            .all(|(key, _)| key == "LANG" || key == "LC_ALL")
    );
    // Worker stdio pipes stdin/stdout and sends stderr to /dev/null so unread stderr never
    // deadlocks on a full 64 KiB OS pipe buffer.
    assert_eq!(
        worker_stdio_config(),
        StdioConfig::Custom {
            stdin: StdioMode::Piped,
            stdout: StdioMode::Piped,
            stderr: StdioMode::Null,
        }
    );

    // Empty authorization domain and nonexistent executable fail closed.
    let bad_domain = ConfinedWorkerConfig::new(&bin_path, "   ");
    assert!(matches!(
        build_worker_confinement_policy(&bad_domain),
        Err(GpuError::InvalidArgument(_))
    ));

    let missing_bin = ConfinedWorkerConfig::new(
        "/nonexistent/oms-gpu-worker-binary-xyz",
        "oms/tool-gpu-test",
    );
    assert!(matches!(
        build_worker_confinement_policy(&missing_bin),
        Err(GpuError::Io(_))
    ));
}

#[tokio::test]
async fn confined_compute_worker_roundtrip_validates_outputs_sanitizes_and_enforces_frame_caps() {
    let (host_to_worker, worker_stdin) = tokio::io::duplex(64 * 1024);
    let (mut worker_stdout, host_from_worker) = tokio::io::duplex(64 * 1024);

    // Deterministic mock confined worker forwarding compute work to SafeCpuComputeBackend while
    // injecting ANSI escape sequences in device_name to verify host-side sanitization.
    let worker_task = tokio::spawn(async move {
        let cpu = SafeCpuComputeBackend::new();
        let limits = ComputeLimits::default();
        let mut reader = BufReader::new(worker_stdin);
        let mut line = String::new();
        while reader.read_line(&mut line).await.unwrap_or(0) > 0 {
            let req: WorkerRequestFrame = serde_json::from_str(line.trim()).unwrap();
            line.clear();
            let resp = match req {
                WorkerRequestFrame::Warm { request_id } => WorkerResponseFrame::Ready {
                    request_id,
                    device_name: "\u{001b}[32mconfined-gpu-0\u{001b}[0m".to_owned(),
                    note: Some("ready\u{202E}ok".to_owned()),
                },
                WorkerRequestFrame::Compute {
                    request_id,
                    request,
                } => match cpu.execute_op_sync(&request, &limits, &CancelSignal::never()) {
                    Ok(out) => WorkerResponseFrame::Result {
                        request_id,
                        device_name: "\u{001b}[36mconfined-gpu-0\u{001b}[0m".to_owned(),
                        values: out.values,
                        complex_values: out.complex_values,
                        stats: out.stats,
                        steps_executed: out.steps_executed,
                    },
                    Err(err) => WorkerResponseFrame::Error {
                        request_id,
                        message: format!("\u{001b}[31m{err}\u{001b}[0m"),
                    },
                },
                WorkerRequestFrame::Kernel {
                    request_id,
                    request,
                } => match cpu.execute_kernel_sync(&request, &limits, &CancelSignal::never()) {
                    Ok(out) => WorkerResponseFrame::Result {
                        request_id,
                        device_name: "confined-gpu-0".to_owned(),
                        values: out.values,
                        complex_values: None,
                        stats: None,
                        steps_executed: out.steps_executed,
                    },
                    Err(err) => WorkerResponseFrame::Error {
                        request_id,
                        message: err.to_string(),
                    },
                },
            };
            let mut payload = serde_json::to_vec(&resp).unwrap();
            payload.push(b'\n');
            worker_stdout.write_all(&payload).await.unwrap();
            worker_stdout.flush().await.unwrap();
        }
    });

    let transport = Arc::new(DuplexWorkerTransport::new(host_from_worker, host_to_worker));
    let worker = Arc::new(ConfinedComputeWorker::with_transport(transport));
    let worker_port: Arc<dyn ComputeBackendPort> =
        Arc::clone(&worker) as Arc<dyn ComputeBackendPort>;

    let config = GpuToolConfig::new();
    let store = Arc::new(ResidentBufferStore::new());
    let gpu = GpuTool::with_backends(
        config.clone(),
        Arc::new(SafeCpuComputeBackend::new()),
        Some(Arc::clone(&worker_port)),
        Arc::clone(&store),
    );
    let kernel = GpuKernelTool::with_backends(
        config,
        Arc::new(SafeCpuComputeBackend::new()),
        Some(worker_port),
        store,
    );

    let session = SessionId::new(42);
    let warm_out = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({"op": "warm", "device": "worker"}),
                spawn_grant(&[GPU_COMPUTE_HANDLE, GPU_WORKER_HANDLE]),
            ),
            make_ctx(),
        )
        .await
        .unwrap();
    assert_eq!(warm_out.details_json["device_info"]["state"], "warm");
    assert_eq!(
        warm_out.details_json["device_info"]["device_name"],
        "confined-gpu-0"
    );
    let note = warm_out.details_json["device_info"]["note"]
        .as_str()
        .unwrap();
    assert!(!note.contains('\u{202E}'));

    let add_out = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({"op": "add", "a": [1.5, 2.5], "b": [3.5, 4.5], "device": "worker"}),
                spawn_grant(&[GPU_COMPUTE_HANDLE, GPU_WORKER_HANDLE]),
            ),
            make_ctx(),
        )
        .await
        .unwrap();
    assert_eq!(add_out.details_json["backend"], "confined_worker");
    assert_eq!(add_out.details_json["device"], "confined-gpu-0");
    assert_eq!(add_out.details_json["values"], json!([5.0, 7.0]));
    assert!(!first_text(&add_out).contains('\u{001b}'));

    let kernel_out = kernel
        .execute(
            make_invocation(
                GPU_KERNEL_TOOL_ID,
                session,
                json!({"expression": "x * 3 + y", "a": [1.0, 2.0], "b": [10.0, 20.0], "device": "worker"}),
                spawn_grant(&[GPU_KERNEL_HANDLE, GPU_WORKER_HANDLE]),
            ),
            make_ctx(),
        )
        .await
        .unwrap();
    assert_eq!(kernel_out.details_json["backend"], "confined_worker");
    assert_eq!(kernel_out.details_json["values"], json!([13.0, 26.0]));

    worker.shutdown().await;
    let info_after = worker.device_info(&ComputeLimits::default(), 0, 0, true);
    assert_eq!(info_after.state, BackendState::Cold);
    assert_eq!(info_after.backend, ComputeBackendKind::ConfinedWorker);

    drop(tokio::time::timeout(Duration::from_secs(2), worker_task).await);
}

#[tokio::test]
async fn confined_worker_rejects_oversized_mismatched_and_wrong_shape_responses() {
    // 1) Oversized frame exceeds max_worker_frame_bytes before full buffering.
    let (host_to_worker, worker_stdin) = tokio::io::duplex(4 * 1024);
    let (mut worker_stdout, host_from_worker) = tokio::io::duplex(4 * 1024);
    let oversized_task = tokio::spawn(async move {
        let mut reader = BufReader::new(worker_stdin);
        let mut line = String::new();
        drop(reader.read_line(&mut line).await);
        let huge = format!(
            "{{\"type\":\"ready\",\"request_id\":1,\"device_name\":\"{}\"}}\n",
            "A".repeat(2048)
        );
        drop(worker_stdout.write_all(huge.as_bytes()).await);
        drop(worker_stdout.flush().await);
    });

    let small_frame_limits = ComputeLimits {
        max_worker_frame_bytes: 256,
        ..ComputeLimits::default()
    };
    let worker = ConfinedComputeWorker::with_transport(Arc::new(DuplexWorkerTransport::new(
        host_from_worker,
        host_to_worker,
    )));
    let err = worker
        .warm(&small_frame_limits, 0, 0, true)
        .await
        .unwrap_err();
    assert!(matches!(err, GpuError::WorkerProtocol(_)));
    drop(tokio::time::timeout(Duration::from_secs(2), oversized_task).await);

    // 2) Mismatched output shape from worker is rejected fail-closed.
    let (host_to_worker, worker_stdin) = tokio::io::duplex(4 * 1024);
    let (mut worker_stdout, host_from_worker) = tokio::io::duplex(4 * 1024);
    let bad_shape_task = tokio::spawn(async move {
        let mut reader = BufReader::new(worker_stdin);
        let mut line = String::new();
        drop(reader.read_line(&mut line).await);
        let resp = WorkerResponseFrame::Result {
            request_id: 1,
            device_name: "bad-worker".to_owned(),
            values: vec![1.0, 2.0, 3.0], // Expected 2 values for add([1,2], [3,4])
            complex_values: None,
            stats: None,
            steps_executed: 2,
        };
        let mut bytes = serde_json::to_vec(&resp).unwrap();
        bytes.push(b'\n');
        drop(worker_stdout.write_all(&bytes).await);
        drop(worker_stdout.flush().await);
    });

    let bad_worker = ConfinedComputeWorker::with_transport(Arc::new(DuplexWorkerTransport::new(
        host_from_worker,
        host_to_worker,
    )));
    let shape_err = bad_worker
        .execute_op(
            ComputeOpRequest::Binary {
                op: BinaryOp::Add,
                lhs: vec![1.0, 2.0],
                rhs: vec![3.0, 4.0],
            },
            &ComputeLimits::default(),
            &CancelSignal::never(),
        )
        .await
        .unwrap_err();
    assert!(matches!(shape_err, GpuError::WorkerProtocol(_)));
    drop(tokio::time::timeout(Duration::from_secs(2), bad_shape_task).await);
}

#[tokio::test]
async fn rpc_tool_server_serves_gpu_and_kernel_over_duplex_protobuf_rpc() {
    let server = build_rpc_server(GpuToolConfig::new());
    let (client_to_server, server_rx) = tokio::io::duplex(256 * 1024);
    let (server_tx, server_to_client) = tokio::io::duplex(256 * 1024);

    let server_task = tokio::spawn(async move {
        drop(
            server
                .serve(server_rx, server_tx, ConnectionEpoch::initial())
                .await,
        );
    });

    let limits = WireLimits::default();
    let host_info = default_handshake_info(
        "oms/test-host",
        "0.1.0",
        TrustClass::TrustedStatic,
        &[ContractSlot::Tool],
        &limits,
    );
    let client = RpcToolClient::connect(
        server_to_client,
        client_to_server,
        ConnectionEpoch::initial(),
        host_info,
        Arc::new(DenyAllHostCapProxy::new("duplex rpc test")),
        limits,
        WireDeadlines::default(),
    )
    .await
    .unwrap();

    client
        .verify_identity(MODULE_ID, MODULE_VERSION, TrustClass::ConfinedNative)
        .unwrap();
    let tools = client.list_tools().await.unwrap();
    assert_eq!(tools.len(), 2);
    for desc in &tools {
        assert_eq!(desc.scheduling_class, SchedulingClass::Exec);
        assert_eq!(desc.approval_severity, ApprovalSeverity::High);
    }

    // Allocate resident buffer in session 1 via `gpu`, then transform it via `gpu_kernel`!
    let alloc = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            SessionId::new(1),
            json!({"op": "resident_alloc", "a": [1.0, 4.0, 9.0, 16.0], "label": "squares"}),
            spawn_grant(&[GPU_COMPUTE_HANDLE]),
        ))
        .await
        .unwrap();
    let buf_id = alloc.details_json["buffer"]["buffer_id"]
        .as_str()
        .unwrap()
        .to_owned();

    let sqrt_out = client
        .invoke_tool(make_invocation(
            GPU_KERNEL_TOOL_ID,
            SessionId::new(1),
            json!({"expression": "sqrt(x)", "a_buffer": buf_id}),
            spawn_grant(&[GPU_KERNEL_HANDLE]),
        ))
        .await
        .unwrap();
    assert_eq!(sqrt_out.details_json["values"], json!([1.0, 2.0, 3.0, 4.0]));

    // Foreign session 2 cannot read session 1's buffer over RPC.
    let foreign_err = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            SessionId::new(2),
            json!({"op": "resident_read", "buffer_id": buf_id}),
            spawn_grant(&[GPU_COMPUTE_HANDLE]),
        ))
        .await
        .unwrap_err();
    assert!(matches!(foreign_err, SdkError::CapabilityDenied(_)));

    // Empty grants fail closed over RPC for both tools.
    for tool_id in [GPU_TOOL_ID, GPU_KERNEL_TOOL_ID] {
        let args = if tool_id == GPU_TOOL_ID {
            json!({"op": "info"})
        } else {
            json!({"expression": "x + 1", "a": [1.0]})
        };
        let denied = client
            .invoke_tool(make_invocation(
                tool_id,
                SessionId::new(1),
                args,
                Vec::new(),
            ))
            .await
            .unwrap_err();
        assert!(matches!(denied, SdkError::CapabilityDenied(_)));
    }

    drop(client);
    drop(tokio::time::timeout(Duration::from_secs(5), server_task).await);
}

#[tokio::test]
async fn standalone_binary_performs_stdio_rpc_roundtrip_and_enforces_fail_closed_grants() {
    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_oms-tool-gpu"))
        .args(["--connection-epoch", "1", "--max-elements", "16"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();

    let limits = WireLimits::default();
    let host_info = default_handshake_info(
        "oms/test-host",
        "0.1.0",
        TrustClass::TrustedStatic,
        &[ContractSlot::Tool],
        &limits,
    );
    let client = RpcToolClient::from_child(
        &mut child,
        ConnectionEpoch::initial(),
        host_info,
        Arc::new(DenyAllHostCapProxy::new("stdio binary test")),
        limits,
        WireDeadlines::default(),
    )
    .await
    .unwrap();

    client
        .verify_identity(MODULE_ID, MODULE_VERSION, TrustClass::ConfinedNative)
        .unwrap();
    let tools = client.list_tools().await.unwrap();
    assert_eq!(tools.len(), 2);

    // Authorized `gpu` matmul over real stdio RPC.
    let matmul = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            SessionId::new(7),
            json!({
                "op": "matmul",
                "rows": 2,
                "inner": 2,
                "cols": 1,
                "a": [1.0, 2.0, 3.0, 4.0],
                "b": [5.0, 6.0]
            }),
            spawn_grant(&[GPU_COMPUTE_HANDLE]),
        ))
        .await
        .unwrap();
    assert_eq!(matmul.details_json["values"], json!([17.0, 39.0]));

    // Authorized `gpu_kernel` over real stdio RPC.
    let kernel = client
        .invoke_tool(make_invocation(
            GPU_KERNEL_TOOL_ID,
            SessionId::new(7),
            json!({"expression": "clamp(x * 2 + y, 0, 1)", "a": [0.25, 0.75], "b": [0.1, 0.5]}),
            spawn_grant(&[GPU_KERNEL_HANDLE]),
        ))
        .await
        .unwrap();
    let vals: Vec<f64> = kernel.details_json["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_f64().unwrap())
        .collect();
    assert!((vals[0] - 0.6).abs() < 1e-5);
    assert!((vals[1] - 1.0).abs() < 1e-5);

    // CLI `--max-elements 16` cap enforced over stdio RPC.
    let oversized = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            SessionId::new(7),
            json!({"op": "sum", "a": vec![1.0; 17]}),
            spawn_grant(&[GPU_COMPUTE_HANDLE]),
        ))
        .await
        .unwrap_err();
    assert!(matches!(oversized, SdkError::InvalidArgument(_)));

    // Empty grants fail closed over real stdio RPC for both tools.
    let denied_gpu = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            SessionId::new(7),
            json!({"op": "info"}),
            Vec::new(),
        ))
        .await
        .unwrap_err();
    assert!(matches!(denied_gpu, SdkError::CapabilityDenied(_)));

    let denied_kernel = client
        .invoke_tool(make_invocation(
            GPU_KERNEL_TOOL_ID,
            SessionId::new(7),
            json!({"expression": "x + 1", "a": [1.0]}),
            Vec::new(),
        ))
        .await
        .unwrap_err();
    assert!(matches!(denied_kernel, SdkError::CapabilityDenied(_)));

    drop(client);
    drop(child.kill().await);
    drop(child.wait().await);
}

#[tokio::test]
async fn confined_worker_tears_down_desynchronized_worker_and_enforces_step_budgets() {
    // 1) After warming up, a mismatched request_id MUST tear down the transport and reset status
    // to Cold so the host never reads shifted/stale frames on subsequent calls.
    let (host_to_worker, worker_stdin) = tokio::io::duplex(8 * 1024);
    let (mut worker_stdout, host_from_worker) = tokio::io::duplex(8 * 1024);
    let bad_seq_task = tokio::spawn(async move {
        let mut reader = BufReader::new(worker_stdin);
        let mut line = String::new();
        // Reply 1: valid warm ready for request_id 1.
        drop(reader.read_line(&mut line).await);
        line.clear();
        let ready = WorkerResponseFrame::Ready {
            request_id: 1,
            device_name: "sync-gpu".to_owned(),
            note: None,
        };
        let mut bytes = serde_json::to_vec(&ready).unwrap();
        bytes.push(b'\n');
        drop(worker_stdout.write_all(&bytes).await);
        drop(worker_stdout.flush().await);

        // Reply 2: wrong request_id (999 instead of 2) for compute.
        drop(reader.read_line(&mut line).await);
        let shifted = WorkerResponseFrame::Result {
            request_id: 999,
            device_name: "sync-gpu".to_owned(),
            values: vec![3.0],
            complex_values: None,
            stats: None,
            steps_executed: 1,
        };
        let mut bytes2 = serde_json::to_vec(&shifted).unwrap();
        bytes2.push(b'\n');
        drop(worker_stdout.write_all(&bytes2).await);
        drop(worker_stdout.flush().await);
    });

    let worker = ConfinedComputeWorker::with_transport(Arc::new(DuplexWorkerTransport::new(
        host_from_worker,
        host_to_worker,
    )));
    let limits = ComputeLimits::default();
    let warm_info = worker.warm(&limits, 0, 0, true).await.unwrap();
    assert_eq!(warm_info.state, BackendState::Warm);

    let err = worker
        .execute_op(
            ComputeOpRequest::Reduce {
                op: ReduceOp::Sum,
                input: vec![1.0, 2.0],
            },
            &limits,
            &CancelSignal::never(),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, GpuError::WorkerProtocol(_)));
    assert_eq!(
        worker.device_info(&limits, 0, 0, true).state,
        BackendState::Cold
    );

    // Subsequent call sees the shut-down transport rather than reading a desynchronized pipe.
    let after_err = worker
        .execute_op(
            ComputeOpRequest::Reduce {
                op: ReduceOp::Sum,
                input: vec![1.0],
            },
            &limits,
            &CancelSignal::never(),
        )
        .await
        .unwrap_err();
    assert!(matches!(after_err, GpuError::TransportClosed(_)));
    drop(tokio::time::timeout(Duration::from_secs(2), bad_seq_task).await);

    // 2) `max_step_budget` is enforced BEFORE dispatching to the worker for Binary, Reduce,
    // Stats, Similarity, and Eval (and compact Eval expressions round-trip within max_expr_bytes).
    let (host_to_worker, _worker_stdin) = tokio::io::duplex(4 * 1024);
    let (_worker_stdout, host_from_worker) = tokio::io::duplex(4 * 1024);
    let budget_worker = ConfinedComputeWorker::with_transport(Arc::new(
        DuplexWorkerTransport::new(host_from_worker, host_to_worker),
    ));
    let tight_budget = ComputeLimits {
        max_elements: 16,
        max_step_budget: 4,
        ..ComputeLimits::default()
    };

    let over_budget_ops = [
        ComputeOpRequest::Binary {
            op: BinaryOp::Add,
            lhs: vec![1.0; 5],
            rhs: vec![1.0; 5],
        },
        ComputeOpRequest::Reduce {
            op: ReduceOp::Sum,
            input: vec![1.0; 5],
        },
        ComputeOpRequest::Stats {
            input: vec![1.0; 5],
        },
        ComputeOpRequest::Similarity {
            op: SimilarityOp::Distance,
            rows: vec![1.0; 6],
            query: vec![1.0; 2],
        },
        ComputeOpRequest::Eval {
            expression: "x + 1".to_owned(), // 3 nodes * 2 elems = 6 > 4
            lhs: vec![1.0, 2.0],
            rhs: None,
        },
    ];
    for req in over_budget_ops {
        let res = budget_worker
            .execute_op(req, &tight_budget, &CancelSignal::never())
            .await
            .unwrap_err();
        assert!(
            matches!(res, GpuError::LimitExceeded(_)),
            "expected LimitExceeded before worker dispatch, got {res:?}"
        );
    }

    // 3) Real confined worker child shutdown cleanly reaps without hanging when supported.
    if oms_confinement::probe_confinement_support().is_ok() {
        let bin_path = PathBuf::from(env!("CARGO_BIN_EXE_oms-tool-gpu"));
        let worker_cfg = ConfinedWorkerConfig::new(&bin_path, "oms/tool-gpu-reap-test");
        let os_worker = ConfinedComputeWorker::from_config(worker_cfg);
        let short_limits = ComputeLimits {
            timeout_ms: 150,
            ..ComputeLimits::default()
        };
        // `oms-tool-gpu` speaks Protobuf RPC rather than worker NDJSON, so `warm` times out or
        // errors cleanly and `kill_and_cleanup().await` must reap the child without hanging.
        let outcome = os_worker.warm(&short_limits, 0, 0, true).await;
        assert!(outcome.is_err());
        os_worker.shutdown().await;
    }
}

#[tokio::test]
async fn large_matmul_and_kernel_outputs_spill_to_resident_handles_and_paginate_over_stdio_rpc() {
    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_oms-tool-gpu"))
        .args(["--connection-epoch", "1"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();

    let limits = WireLimits::default();
    let host_info = default_handshake_info(
        "oms/test-host",
        "0.1.0",
        TrustClass::TrustedStatic,
        &[ContractSlot::Tool],
        &limits,
    );
    let client = RpcToolClient::from_child(
        &mut child,
        ConnectionEpoch::initial(),
        host_info,
        Arc::new(DenyAllHostCapProxy::new("stdio large output test")),
        limits,
        WireDeadlines::default(),
    )
    .await
    .unwrap();

    let session = SessionId::new(71);
    let gpu_grants = spawn_grant(&[GPU_COMPUTE_HANDLE]);
    let kernel_grants = spawn_grant(&[GPU_KERNEL_HANDLE]);

    // Valid 512x512 outer product (512x1 * 1x512 = 262,144 f32 values; ~2+ MiB if serialized
    // inline, exceeding the 1 MiB default OMS wire frame). Must succeed cleanly over actual stdio
    // RPC by spilling to the session-fenced resident handle and returning a bounded preview.
    let lhs: Vec<f32> = (1..=512_u16).map(f32::from).collect();
    let rhs: Vec<f32> = (1..=512_u16).map(|idx| f32::from(idx) * 0.5).collect();
    let matmul = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({
                "op": "matmul",
                "rows": 512,
                "inner": 1,
                "cols": 512,
                "a": lhs,
                "b": rhs,
                "store_as": "mat_512"
            }),
            gpu_grants.clone(),
        ))
        .await
        .unwrap();

    assert_eq!(matmul.details_json["values_omitted"], true);
    assert_eq!(matmul.details_json["total_elements"], 262_144);
    assert!(matmul.details_json.get("values").is_none());
    let stored = &matmul.details_json["stored_buffer"];
    let mat_id = stored["buffer_id"].as_str().unwrap().to_owned();
    assert_eq!(stored["label"], "mat_512");
    assert_eq!(stored["elements"], 262_144);
    assert_eq!(stored["byte_size"], 262_144 * 4);
    let preview = matmul.details_json["result"]["preview"].as_array().unwrap();
    assert_eq!(preview.len(), 256);
    assert!((preview[0].as_f64().unwrap() - 0.5).abs() < 1e-5);
    assert!((preview[1].as_f64().unwrap() - 1.0).abs() < 1e-5);

    // Bare `resident_read` on the 262,144-element buffer must also fit inside the 1 MiB wire
    // frame and return a bounded first page with `truncated: true` and `next_offset`.
    let first_page = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({"op": "resident_read", "buffer_id": mat_id}),
            gpu_grants.clone(),
        ))
        .await
        .unwrap();
    assert_eq!(first_page.details_json["truncated"], true);
    assert_eq!(first_page.details_json["offset"], 0);
    assert_eq!(first_page.details_json["total_elements"], 262_144);
    let returned = first_page.details_json["returned_elements"]
        .as_u64()
        .unwrap();
    assert!(returned > 0 && returned < 262_144);
    assert_eq!(first_page.details_json["next_offset"], returned);
    let page_vals = first_page.details_json["values"].as_array().unwrap();
    assert!((page_vals[0].as_f64().unwrap() - 0.5).abs() < 1e-5);

    // Explicit paginated tail read recovers exact final entries (`512 * (512 * 0.5) = 131072.0`).
    let tail_page = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({
                "op": "resident_read",
                "buffer_id": mat_id,
                "offset": 262_000,
                "limit": 144
            }),
            gpu_grants.clone(),
        ))
        .await
        .unwrap();
    assert_eq!(tail_page.details_json["truncated"], false);
    assert_eq!(tail_page.details_json["returned_elements"], 144);
    assert!(tail_page.details_json["next_offset"].is_null());
    let tail_vals = tail_page.details_json["values"].as_array().unwrap();
    assert!((tail_vals[143].as_f64().unwrap() - 131_072.0).abs() < 1e-2);

    // Explicit oversized `limit` that would blow the wire frame is rejected fail-closed.
    let too_big_read = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({
                "op": "resident_read",
                "buffer_id": mat_id,
                "offset": 0,
                "limit": 262_144
            }),
            gpu_grants.clone(),
        ))
        .await
        .unwrap_err();
    assert!(matches!(too_big_read, SdkError::InvalidArgument(_)));

    // `gpu_kernel` over the 262,144-element resident buffer also spills cleanly over stdio RPC.
    let kernel_big = client
        .invoke_tool(make_invocation(
            GPU_KERNEL_TOOL_ID,
            session,
            json!({
                "expression": "x + 1",
                "a_buffer": mat_id,
                "store_as": "mat_512_plus_1"
            }),
            kernel_grants,
        ))
        .await
        .unwrap();
    assert_eq!(kernel_big.details_json["values_omitted"], true);
    assert_eq!(kernel_big.details_json["total_elements"], 262_144);
    assert!(kernel_big.details_json.get("values").is_none());
    let shifted_id = kernel_big.details_json["stored_buffer"]["buffer_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let shifted_preview = kernel_big.details_json["result"]["preview"]
        .as_array()
        .unwrap();
    assert!((shifted_preview[0].as_f64().unwrap() - 1.5).abs() < 1e-5);

    // Verify shifted tail entry (`131072.0 + 1.0 = 131073.0`) via paginated `resident_read`.
    let shifted_tail = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({
                "op": "resident_read",
                "buffer_id": shifted_id,
                "offset": 262_143,
                "limit": 1
            }),
            gpu_grants.clone(),
        ))
        .await
        .unwrap();
    let last_val = shifted_tail.details_json["values"][0].as_f64().unwrap();
    assert!((last_val - 131_073.0).abs() < 1e-2);

    // 512x512 `matmul` WITHOUT `store_as` also auto-spills to an `output_buffer` handle cleanly.
    let auto_spill = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({
                "op": "matmul",
                "rows": 512,
                "inner": 1,
                "cols": 512,
                "a": vec![1.0_f32; 512],
                "b": vec![2.0_f32; 512]
            }),
            gpu_grants,
        ))
        .await
        .unwrap();
    assert_eq!(auto_spill.details_json["values_omitted"], true);
    assert_eq!(
        auto_spill.details_json["output_buffer"]["elements"],
        262_144
    );

    drop(client);
    drop(child.kill().await);
    drop(child.wait().await);
}

#[tokio::test]
async fn unframable_response_and_insufficient_spill_quota_never_commit_store_as_over_stdio_rpc() {
    // 1) Tight `--max-response-bytes 4096`: an 8-stage pipeline whose `plan` metadata alone
    // exceeds 4,096 bytes MUST fail framing validation BEFORE committing `store_as`.
    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_oms-tool-gpu"))
        .args(["--connection-epoch", "1", "--max-response-bytes", "4096"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();

    let limits = WireLimits::default();
    let host_info = default_handshake_info(
        "oms/test-host",
        "0.1.0",
        TrustClass::TrustedStatic,
        &[ContractSlot::Tool],
        &limits,
    );
    let client = RpcToolClient::from_child(
        &mut child,
        ConnectionEpoch::initial(),
        host_info.clone(),
        Arc::new(DenyAllHostCapProxy::new("stdio rollback test")),
        limits.clone(),
        WireDeadlines::default(),
    )
    .await
    .unwrap();

    let session = SessionId::new(72);
    // 8 stages, each ~300 bytes of canonical source -> `plan` appears in both summary and details
    // (> 4,800 bytes > 4,096 byte response cap).
    let long_expr = format!("x{}", "+1".repeat(120));
    let stages: Vec<Value> = (0..8)
        .map(|idx| json!({"expression": long_expr, "label": format!("stage_{idx}")}))
        .collect();
    let err = client
        .invoke_tool(make_invocation(
            GPU_KERNEL_TOOL_ID,
            session,
            json!({
                "pipeline": stages,
                "a": [1.0, 2.0],
                "store_as": "must_never_commit"
            }),
            spawn_grant(&[GPU_KERNEL_HANDLE]),
        ))
        .await
        .unwrap_err();
    assert!(matches!(err, SdkError::InvalidArgument(_)));

    // Resident store MUST have 0 committed buffers and 0 bytes (atomic rollback!).
    let list_after = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({"op": "resident_list"}),
            spawn_grant(&[GPU_COMPUTE_HANDLE]),
        ))
        .await
        .unwrap();
    assert_eq!(list_after.details_json["count"], 0);
    assert_eq!(list_after.details_json["session_bytes"], 0);

    drop(client);
    drop(child.kill().await);
    drop(child.wait().await);

    // 2) Tight `--max-resident-bytes 65536`: a 512x512 `matmul` (requires 1 MiB spill buffer)
    // fails closed BEFORE compute and leaves 0 committed buffers.
    let mut child2 = tokio::process::Command::new(env!("CARGO_BIN_EXE_oms-tool-gpu"))
        .args(["--connection-epoch", "1", "--max-resident-bytes", "65536"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();

    let client2 = RpcToolClient::from_child(
        &mut child2,
        ConnectionEpoch::initial(),
        host_info,
        Arc::new(DenyAllHostCapProxy::new("stdio quota precheck test")),
        limits,
        WireDeadlines::default(),
    )
    .await
    .unwrap();

    let precheck_err = client2
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({
                "op": "matmul",
                "rows": 512,
                "inner": 1,
                "cols": 512,
                "a": vec![1.0_f32; 512],
                "b": vec![1.0_f32; 512],
                "store_as": "too_big_for_quota"
            }),
            spawn_grant(&[GPU_COMPUTE_HANDLE]),
        ))
        .await
        .unwrap_err();
    assert!(matches!(precheck_err, SdkError::InvalidArgument(_)));

    let list_after2 = client2
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({"op": "resident_list"}),
            spawn_grant(&[GPU_COMPUTE_HANDLE]),
        ))
        .await
        .unwrap();
    assert_eq!(list_after2.details_json["count"], 0);
    assert_eq!(list_after2.details_json["session_bytes"], 0);

    drop(client2);
    drop(child2.kill().await);
    drop(child2.wait().await);
}

fn parse_mock_worker_pid(device_name: &str) -> u32 {
    device_name
        .strip_prefix("mock-gpu-worker-pid-")
        .unwrap_or_else(|| panic!("unexpected mock worker device_name `{device_name}`"))
        .parse::<u32>()
        .unwrap()
}

#[tokio::test]
async fn real_confined_worker_timeout_and_midflight_rpc_cancel_reap_child_and_recover_cleanly() {
    // 1) Portable cancellation-safety test for DuplexWorkerTransport: dropping an in-flight
    // round-trip future MUST close the transport immediately so a late stale reply can never
    // desynchronize a subsequent call.
    let (host_to_worker, worker_stdin) = tokio::io::duplex(8 * 1024);
    let (mut worker_stdout, host_from_worker) = tokio::io::duplex(8 * 1024);
    let late_writer = tokio::spawn(async move {
        let mut reader = BufReader::new(worker_stdin);
        let mut line = String::new();
        drop(reader.read_line(&mut line).await);
        tokio::time::sleep(Duration::from_millis(80)).await;
        let stale = WorkerResponseFrame::Result {
            request_id: 1,
            device_name: "stale-worker".to_owned(),
            values: vec![999.0],
            complex_values: None,
            stats: None,
            steps_executed: 1,
        };
        let mut bytes = serde_json::to_vec(&stale).unwrap();
        bytes.push(b'\n');
        drop(worker_stdout.write_all(&bytes).await);
        drop(worker_stdout.flush().await);
    });

    let duplex_worker = Arc::new(ConfinedComputeWorker::with_transport(Arc::new(
        DuplexWorkerTransport::new(host_from_worker, host_to_worker),
    )));
    let limits = ComputeLimits::default();
    let dropped_call = tokio::time::timeout(
        Duration::from_millis(25),
        duplex_worker.execute_op(
            ComputeOpRequest::Reduce {
                op: ReduceOp::Sum,
                input: vec![1.0, 2.0],
            },
            &limits,
            &CancelSignal::never(),
        ),
    )
    .await;
    assert!(dropped_call.is_err());
    assert_eq!(
        duplex_worker.device_info(&limits, 0, 0, true).state,
        BackendState::Cold
    );
    drop(tokio::time::timeout(Duration::from_secs(2), late_writer).await);

    // Subsequent request sees TransportClosed instead of reading the stale reply (`999.0`).
    let follow_err = duplex_worker
        .execute_op(
            ComputeOpRequest::Reduce {
                op: ReduceOp::Sum,
                input: vec![3.0, 4.0],
            },
            &limits,
            &CancelSignal::never(),
        )
        .await
        .unwrap_err();
    assert!(matches!(follow_err, GpuError::TransportClosed(_)));

    // 2) Live OS-confined worker subprocess tests (`oms_mock_gpu_worker`):
    //    - Timeout via `GpuTool` and `GpuKernelTool` kills and reaps the stalled child tree
    //      before returning `TimedOut`, and the very next call spawns a clean fresh worker PID
    //      with zero stale-response desynchronization.
    //    - Mid-flight RPC `Cancel` over `RpcToolServer`/`RpcToolClient` drops `tool.execute`,
    //      synchronously kills & reaps the stalled child tree, and a follow-up RPC call succeeds
    //      cleanly on a brand-new worker PID.
    if oms_confinement::probe_confinement_support().is_err() {
        return;
    }

    let mock_bin = PathBuf::from(env!("CARGO_BIN_EXE_oms_mock_gpu_worker"));
    let worker_cfg = ConfinedWorkerConfig::new(&mock_bin, "oms/tool-gpu-timeout-cancel-test")
        .with_args([
            "--delay-ms".to_owned(),
            "1500".to_owned(),
            "--delay-when-len".to_owned(),
            "3".to_owned(),
        ]);
    let worker = Arc::new(ConfinedComputeWorker::from_config(worker_cfg));
    let worker_port: Arc<dyn ComputeBackendPort> =
        Arc::clone(&worker) as Arc<dyn ComputeBackendPort>;

    let config = GpuToolConfig::new();
    let store = Arc::new(ResidentBufferStore::new());
    let gpu = GpuTool::with_backends(
        config.clone(),
        Arc::new(SafeCpuComputeBackend::new()),
        Some(Arc::clone(&worker_port)),
        Arc::clone(&store),
    );
    let kernel = GpuKernelTool::with_backends(
        config.clone(),
        Arc::new(SafeCpuComputeBackend::new()),
        Some(Arc::clone(&worker_port)),
        Arc::clone(&store),
    );

    let session = SessionId::new(80);
    let gpu_grants = spawn_grant(&[GPU_COMPUTE_HANDLE, GPU_WORKER_HANDLE]);
    let kernel_grants = spawn_grant(&[GPU_KERNEL_HANDLE, GPU_WORKER_HANDLE]);

    // Warm confined worker and record initial OS PID.
    let warm = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({"op": "warm", "device": "worker"}),
                gpu_grants.clone(),
            ),
            make_ctx(),
        )
        .await
        .unwrap();
    let pid_1 = parse_mock_worker_pid(
        warm.details_json["device_info"]["device_name"]
            .as_str()
            .unwrap(),
    );

    // Timeout on `gpu` (`len == 3` sleeps 1500ms, timeout_ms == 120ms): inner timeout fires first,
    // kills & reaps `pid_1` cleanly before returning `TimedOut`.
    let gpu_timeout = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({
                    "op": "add",
                    "a": [1.0, 2.0, 3.0],
                    "b": [4.0, 5.0, 6.0],
                    "device": "worker",
                    "timeout_ms": 120
                }),
                gpu_grants.clone(),
            ),
            make_ctx(),
        )
        .await
        .unwrap_err();
    assert!(matches!(gpu_timeout, SdkError::TimedOut(_)));
    assert!(!oms_confinement::process_is_running(pid_1));
    assert_eq!(
        worker.device_info(&limits, 0, 0, true).state,
        BackendState::Cold
    );

    // Next call spawns a fresh worker (`pid_2 != pid_1`) and returns exact results with zero stale
    // response from the timed-out request.
    let clean_after_gpu_timeout = gpu
        .execute(
            make_invocation(
                GPU_TOOL_ID,
                session,
                json!({
                    "op": "add",
                    "a": [1.0, 2.0],
                    "b": [3.0, 4.0],
                    "device": "worker"
                }),
                gpu_grants.clone(),
            ),
            make_ctx(),
        )
        .await
        .unwrap();
    let pid_2 = parse_mock_worker_pid(
        clean_after_gpu_timeout.details_json["device"]
            .as_str()
            .unwrap(),
    );
    assert_ne!(pid_2, pid_1);
    assert_eq!(
        clean_after_gpu_timeout.details_json["values"],
        json!([4.0, 6.0])
    );

    // Timeout on `gpu_kernel` (`len == 3`, `timeout_ms == 120ms`) kills & reaps `pid_2`, and the
    // follow-up kernel call succeeds cleanly on `pid_3 != pid_2`.
    let kernel_timeout = kernel
        .execute(
            make_invocation(
                GPU_KERNEL_TOOL_ID,
                session,
                json!({
                    "expression": "x + 1",
                    "a": [1.0, 2.0, 3.0],
                    "device": "worker",
                    "timeout_ms": 120
                }),
                kernel_grants.clone(),
            ),
            make_ctx(),
        )
        .await
        .unwrap_err();
    assert!(matches!(kernel_timeout, SdkError::TimedOut(_)));
    assert!(!oms_confinement::process_is_running(pid_2));

    let clean_after_kernel_timeout = kernel
        .execute(
            make_invocation(
                GPU_KERNEL_TOOL_ID,
                session,
                json!({
                    "expression": "x * 2",
                    "a": [5.0, 6.0],
                    "device": "worker"
                }),
                kernel_grants,
            ),
            make_ctx(),
        )
        .await
        .unwrap();
    let pid_3 = parse_mock_worker_pid(
        clean_after_kernel_timeout.details_json["device"]
            .as_str()
            .unwrap(),
    );
    assert_ne!(pid_3, pid_2);
    assert_eq!(
        clean_after_kernel_timeout.details_json["values"],
        json!([10.0, 12.0])
    );

    // Mid-flight RPC cancellation over actual `RpcToolServer` / `RpcToolClient`:
    // cancelling an in-flight worker invocation drops `tool.execute`, triggers cancellation-safe
    // `InFlightProcessGuard` kill+reap of `pid_3`, and the next RPC request succeeds cleanly on a
    // brand-new worker PID (`pid_4 != pid_3`).
    let (client_to_server, server_rx) = tokio::io::duplex(256 * 1024);
    let (server_tx, server_to_client) = tokio::io::duplex(256 * 1024);
    let rpc_store = Arc::new(ResidentBufferStore::new());
    let server_worker = Arc::clone(&worker_port);
    let server_task = tokio::spawn(async move {
        drop(
            serve_tool_io_with_backends(
                config,
                Arc::new(SafeCpuComputeBackend::new()),
                Some(server_worker),
                rpc_store,
                server_rx,
                server_tx,
                ConnectionEpoch::initial(),
            )
            .await,
        );
    });

    let wire_limits = WireLimits::default();
    let host_info = default_handshake_info(
        "oms/test-host",
        "0.1.0",
        TrustClass::TrustedStatic,
        &[ContractSlot::Tool],
        &wire_limits,
    );
    let client = RpcToolClient::connect(
        server_to_client,
        client_to_server,
        ConnectionEpoch::initial(),
        host_info,
        Arc::new(DenyAllHostCapProxy::new("midflight rpc cancel test")),
        wire_limits,
        WireDeadlines::default(),
    )
    .await
    .unwrap();

    // Launch slow request (`len == 3`, sleeps 1500ms) over RPC and cancel it while genuinely in
    // flight inside the confined worker process (`pid_3`).
    let stream = client
        .invoke_tool_streaming(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({
                "op": "add",
                "a": [1.0, 2.0, 3.0],
                "b": [9.0, 9.0, 9.0],
                "device": "worker",
                "timeout_ms": 5000
            }),
            gpu_grants.clone(),
        ))
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(60)).await;
    stream.cancel("host cancelled mid-flight").await.unwrap();
    let cancel_res = stream.wait_output().await.unwrap_err();
    assert!(matches!(cancel_res, SdkError::Cancelled(_)));

    // Follow-up clean RPC request must await complete reaping of `pid_3`, spawn a fresh worker
    // `pid_4 != pid_3`, and return exact values with zero stale frame leakage.
    let clean_after_cancel = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({
                "op": "add",
                "a": [10.0, 20.0],
                "b": [1.0, 2.0],
                "device": "worker"
            }),
            gpu_grants,
        ))
        .await
        .unwrap();
    let pid_4 = parse_mock_worker_pid(clean_after_cancel.details_json["device"].as_str().unwrap());
    assert_ne!(pid_4, pid_3);
    assert!(!oms_confinement::process_is_running(pid_3));
    assert_eq!(
        clean_after_cancel.details_json["values"],
        json!([11.0, 22.0])
    );

    drop(client);
    drop(tokio::time::timeout(Duration::from_secs(5), server_task).await);
    worker.shutdown().await;
    assert!(!oms_confinement::process_is_running(pid_4));
}

#[tokio::test]
async fn rpc_disconnect_releases_session_resident_buffers_and_restores_global_quota() {
    let tight_quota = ComputeLimits {
        max_resident_bytes_per_session: 32,
        max_total_resident_bytes: 32, // 8 f32 elements across all sessions combined
        ..ComputeLimits::default()
    };
    let config = GpuToolConfig::new().with_limits(tight_quota);
    let shared_store = Arc::new(ResidentBufferStore::new());
    let shared_cpu = Arc::new(SafeCpuComputeBackend::new());

    let wire_limits = WireLimits::default();
    let host_info = default_handshake_info(
        "oms/test-host",
        "0.1.0",
        TrustClass::TrustedStatic,
        &[ContractSlot::Tool],
        &wire_limits,
    );

    // Spawn two independent RPC connections sharing one `ResidentBufferStore`.
    let (c1_to_s1, s1_rx) = tokio::io::duplex(64 * 1024);
    let (s1_tx, s1_to_c1) = tokio::io::duplex(64 * 1024);
    let server1_task = tokio::spawn({
        let cfg = config.clone();
        let cpu = Arc::clone(&shared_cpu);
        let store = Arc::clone(&shared_store);
        async move {
            drop(
                serve_tool_io_with_backends(
                    cfg,
                    cpu,
                    None,
                    store,
                    s1_rx,
                    s1_tx,
                    ConnectionEpoch::initial(),
                )
                .await,
            );
        }
    });

    let (c2_to_s2, s2_rx) = tokio::io::duplex(64 * 1024);
    let (s2_tx, s2_to_c2) = tokio::io::duplex(64 * 1024);
    let server2_task = tokio::spawn({
        let cfg = config;
        let cpu = Arc::clone(&shared_cpu);
        let store = Arc::clone(&shared_store);
        async move {
            drop(
                serve_tool_io_with_backends(
                    cfg,
                    cpu,
                    None,
                    store,
                    s2_rx,
                    s2_tx,
                    ConnectionEpoch::initial(),
                )
                .await,
            );
        }
    });

    let client1 = RpcToolClient::connect(
        s1_to_c1,
        c1_to_s1,
        ConnectionEpoch::initial(),
        host_info.clone(),
        Arc::new(DenyAllHostCapProxy::new("disconnect test 1")),
        wire_limits.clone(),
        WireDeadlines::default(),
    )
    .await
    .unwrap();

    let client2 = RpcToolClient::connect(
        s2_to_c2,
        c2_to_s2,
        ConnectionEpoch::initial(),
        host_info,
        Arc::new(DenyAllHostCapProxy::new("disconnect test 2")),
        wire_limits,
        WireDeadlines::default(),
    )
    .await
    .unwrap();

    let session_1 = SessionId::new(901);
    let session_2 = SessionId::new(902);
    let grants = spawn_grant(&[GPU_COMPUTE_HANDLE]);

    // Session 1 allocates 24 bytes (6 f32s) on Connection 1.
    let alloc1 = client1
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session_1,
            json!({"op": "resident_alloc", "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "label": "s1"}),
            grants.clone(),
        ))
        .await
        .unwrap();
    let buf1_id = alloc1.details_json["buffer"]["buffer_id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(shared_store.global_stats(), (24, 1));

    // Session 2 allocates the remaining 8 bytes (2 f32s) on Connection 2 -> global quota full (32).
    let alloc2 = client2
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session_2,
            json!({"op": "resident_alloc", "a": [10.0, 20.0], "label": "s2"}),
            grants.clone(),
        ))
        .await
        .unwrap();
    let buf2_id = alloc2.details_json["buffer"]["buffer_id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(shared_store.global_stats(), (32, 2));

    // Session 2 cannot allocate more while Connection 1 holds Session 1's 24 bytes.
    let exhausted = client2
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session_2,
            json!({"op": "resident_alloc", "a": [1.0, 2.0, 3.0, 4.0]}),
            grants.clone(),
        ))
        .await
        .unwrap_err();
    assert!(matches!(exhausted, SdkError::InvalidArgument(_)));

    // Disconnect Connection 1 -> MUST release Session 1's handle & 24 bytes without touching
    // Session 2's buffer!
    drop(client1);
    tokio::time::timeout(Duration::from_secs(5), server1_task)
        .await
        .unwrap()
        .unwrap();

    assert_eq!(shared_store.global_stats(), (8, 1));
    assert!(matches!(
        shared_store.read(session_1, &buf1_id),
        Err(GpuError::NotFound(_))
    ));
    assert!(shared_store.read(session_2, &buf2_id).is_ok());

    // Session 2 can immediately claim the reclaimed global quota on Connection 2.
    let reclaimed = client2
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session_2,
            json!({"op": "resident_alloc", "a": [1.0, 2.0, 3.0, 4.0], "label": "reclaimed"}),
            grants,
        ))
        .await
        .unwrap();
    assert_eq!(reclaimed.details_json["buffer"]["byte_size"], 16);
    assert_eq!(shared_store.global_stats(), (24, 2));

    // Disconnect Connection 2 -> ALL handles and bytes drop to (0, 0).
    drop(client2);
    tokio::time::timeout(Duration::from_secs(5), server2_task)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(shared_store.global_stats(), (0, 0));
}

async fn upload_f32_vector_via_rpc(
    client: &RpcToolClient,
    session: SessionId,
    values: &[f32],
    label: &str,
    grants: &[CapabilitySpec],
) -> String {
    const CHUNK_ELEMS: usize = 16_384;
    let mut chunks = values.chunks(CHUNK_ELEMS);
    let first = chunks.next().unwrap();
    let alloc = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({
                "op": "resident_alloc",
                "a": first,
                "label": label
            }),
            grants.to_vec(),
        ))
        .await
        .unwrap();
    let buf_id = alloc.details_json["buffer"]["buffer_id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(alloc.details_json["buffer"]["kind"], "f32");

    let mut uploaded = first.len();
    for chunk in chunks {
        let app = client
            .invoke_tool(make_invocation(
                GPU_TOOL_ID,
                session,
                json!({
                    "op": "resident_append",
                    "buffer_id": buf_id,
                    "a": chunk
                }),
                grants.to_vec(),
            ))
            .await
            .unwrap();
        uploaded += chunk.len();
        assert_eq!(app.details_json["buffer"]["kind"], "f32");
        assert_eq!(app.details_json["buffer"]["elements"], uploaded);
        assert_eq!(app.details_json["buffer"]["byte_size"], uploaded * 4);
        assert_eq!(app.details_json["appended_elements"], chunk.len());
    }
    assert_eq!(uploaded, values.len());
    buf_id
}

async fn upload_complex_bins_via_rpc(
    client: &RpcToolClient,
    session: SessionId,
    bins: &[ComplexF32],
    label: &str,
    grants: &[CapabilitySpec],
) -> String {
    const CHUNK_BINS: usize = 4_096;
    let mut chunks = bins.chunks(CHUNK_BINS);
    let first = chunks.next().unwrap();
    let alloc = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({
                "op": "resident_alloc",
                "complex_values": first,
                "label": label
            }),
            grants.to_vec(),
        ))
        .await
        .unwrap();
    let buf_id = alloc.details_json["buffer"]["buffer_id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(alloc.details_json["buffer"]["kind"], "complex_f32");

    let mut uploaded = first.len();
    for chunk in chunks {
        let app = client
            .invoke_tool(make_invocation(
                GPU_TOOL_ID,
                session,
                json!({
                    "op": "resident_append",
                    "buffer_id": buf_id,
                    "complex_values": chunk
                }),
                grants.to_vec(),
            ))
            .await
            .unwrap();
        uploaded += chunk.len();
        assert_eq!(app.details_json["buffer"]["kind"], "complex_f32");
        assert_eq!(app.details_json["buffer"]["elements"], uploaded);
        assert_eq!(app.details_json["buffer"]["byte_size"], uploaded * 8);
        assert_eq!(app.details_json["appended_elements"], chunk.len());
    }
    assert_eq!(uploaded, bins.len());
    buf_id
}

async fn read_all_complex_bins_via_rpc(
    client: &RpcToolClient,
    session: SessionId,
    buffer_id: &str,
    expected_len: usize,
    grants: &[CapabilitySpec],
) -> (Vec<ComplexF32>, usize) {
    let mut recovered = Vec::with_capacity(expected_len);
    let mut offset: usize = 0;
    let mut pages: usize = 0;

    loop {
        let page = client
            .invoke_tool(make_invocation(
                GPU_TOOL_ID,
                session,
                json!({
                    "op": "resident_read",
                    "buffer_id": buffer_id,
                    "offset": offset
                }),
                grants.to_vec(),
            ))
            .await
            .unwrap();
        assert_eq!(page.details_json["kind"], "complex_f32");
        assert_eq!(page.details_json["buffer"]["kind"], "complex_f32");
        assert_eq!(page.details_json["offset"], offset);
        assert_eq!(page.details_json["total_elements"], expected_len);
        assert!(page.details_json.get("values").is_none());

        let page_bins = page.details_json["complex_values"].as_array().unwrap();
        let returned =
            usize::try_from(page.details_json["returned_elements"].as_u64().unwrap()).unwrap();
        assert_eq!(page_bins.len(), returned);
        assert!(
            returned > 0,
            "pagination page at offset {offset} made no progress"
        );

        for bin in page_bins {
            let re = narrow_f64_to_finite_f32(bin["re"].as_f64().unwrap(), "rpc_fft_re").unwrap();
            let im = narrow_f64_to_finite_f32(bin["im"].as_f64().unwrap(), "rpc_fft_im").unwrap();
            recovered.push(ComplexF32 { re, im });
        }

        pages += 1;
        let truncated = page.details_json["truncated"].as_bool().unwrap();
        if truncated {
            let next_offset =
                usize::try_from(page.details_json["next_offset"].as_u64().unwrap()).unwrap();
            assert_eq!(next_offset, offset + returned);
            offset = next_offset;
        } else {
            assert!(page.details_json["next_offset"].is_null());
            assert_eq!(offset + returned, expected_len);
            break;
        }
    }

    assert_eq!(recovered.len(), expected_len);
    (recovered, pages)
}

#[tokio::test]
async fn large_65536_point_fft_forward_recover_and_inverse_roundtrip_over_stdio_rpc() {
    const FFT_LEN: usize = 65_536;
    const FFT_LEN_F64: f64 = 65_536.0;

    // Build a deterministic 65,536-point real signal combining DC, cosine (real spectrum), and
    // sine (imaginary spectrum) tones so both magnitude and phase are rigorously exercised.
    let original: Vec<f32> = (0..FFT_LEN)
        .map(|idx| {
            let idx_f64 = f64::from(u32::try_from(idx).unwrap());
            let phase_base = std::f64::consts::TAU * idx_f64 / FFT_LEN_F64;
            let sample = 1.25 + 2.0 * (13.0 * phase_base).cos() - 1.5 * (137.0 * phase_base).sin()
                + 0.75 * (2_048.0 * phase_base).cos()
                + 0.5 * (12_345.0 * phase_base).sin();
            narrow_f64_to_finite_f32(sample, "fft_signal").unwrap()
        })
        .collect();

    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_oms-tool-gpu"))
        .args(["--connection-epoch", "1"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();

    let limits = WireLimits::default();
    let host_info = default_handshake_info(
        "oms/test-host",
        "0.1.0",
        TrustClass::TrustedStatic,
        &[ContractSlot::Tool],
        &limits,
    );
    let client = RpcToolClient::from_child(
        &mut child,
        ConnectionEpoch::initial(),
        host_info.clone(),
        Arc::new(DenyAllHostCapProxy::new(
            "stdio 65536-pt fft roundtrip test",
        )),
        limits.clone(),
        WireDeadlines::default(),
    )
    .await
    .unwrap();

    let session = SessionId::new(91);
    let gpu_grants = spawn_grant(&[GPU_COMPUTE_HANDLE]);

    // Upload the 65,536-point real input signal in bounded wire-safe chunks (`resident_alloc` +
    // `resident_append`) so every RPC request stays strictly below the 1 MiB default wire cap.
    let sig_id =
        upload_f32_vector_via_rpc(&client, session, &original, "sig_65536", &gpu_grants).await;

    // 1) Forward 65,536-point FFT spills BOTH magnitudes (`f32`) AND full complex bins
    // (`complex_f32`) within the 1 MiB stdio RPC frame limit.
    let fwd = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({
                "op": "fft",
                "a_buffer": sig_id,
                "direction": "forward",
                "store_as": "spec_65536"
            }),
            gpu_grants.clone(),
        ))
        .await
        .unwrap();
    assert_eq!(fwd.details_json["values_omitted"], true);
    assert_eq!(fwd.details_json["complex_values_omitted"], true);
    assert_eq!(fwd.details_json["total_elements"], FFT_LEN);
    assert!(fwd.details_json.get("values").is_none());
    assert!(fwd.details_json.get("complex_values").is_none());

    let mag_info = &fwd.details_json["output_buffer"];
    let mag_id = mag_info["buffer_id"].as_str().unwrap().to_owned();
    assert_eq!(mag_info["kind"], "f32");
    assert_eq!(mag_info["label"], "spec_65536");
    assert_eq!(mag_info["elements"], FFT_LEN);
    assert_eq!(mag_info["byte_size"], FFT_LEN * 4);

    let complex_info = &fwd.details_json["complex_buffer"];
    let complex_id = complex_info["buffer_id"].as_str().unwrap().to_owned();
    assert_eq!(complex_info["kind"], "complex_f32");
    assert_eq!(complex_info["label"], "spec_65536:complex");
    assert_eq!(complex_info["elements"], FFT_LEN);
    assert_eq!(complex_info["byte_size"], FFT_LEN * 8);
    assert_eq!(fwd.details_json["complex_preview"]["count"], FFT_LEN);
    assert_eq!(fwd.details_json["complex_preview"]["truncated"], true);

    // 2) Recover ALL 65,536 complex bins over real stdio RPC via paginated `resident_read`.
    let (spectrum, fwd_pages) =
        read_all_complex_bins_via_rpc(&client, session, &complex_id, FFT_LEN, &gpu_grants).await;
    assert!(
        fwd_pages >= 8,
        "expected multi-page complex recovery (>= 8 pages for 65,536 bins), got {fwd_pages}"
    );

    // Verify exact real AND imaginary spectral components (proving phase is preserved!).
    assert!((spectrum[0].re - 81_920.0).abs() < 1.0);
    assert!(spectrum[0].im.abs() < 1.0);
    assert!((spectrum[13].re - 65_536.0).abs() < 1.0);
    assert!(spectrum[13].im.abs() < 1.0);
    assert!((spectrum[FFT_LEN - 13].re - 65_536.0).abs() < 1.0);
    assert!(spectrum[137].re.abs() < 1.0);
    assert!((spectrum[137].im - 49_152.0).abs() < 1.0);
    assert!((spectrum[FFT_LEN - 137].im + 49_152.0).abs() < 1.0);
    assert!((spectrum[2_048].re - 24_576.0).abs() < 1.0);
    assert!(spectrum[2_048].im.abs() < 1.0);
    assert!(spectrum[12_345].re.abs() < 1.0);
    assert!((spectrum[12_345].im + 16_384.0).abs() < 1.0);
    assert!((spectrum[FFT_LEN - 12_345].im - 16_384.0).abs() < 1.0);

    // Verify Parseval's energy identity across ALL 65,536 recovered bins.
    let time_energy: f64 = original
        .iter()
        .map(|val| f64::from(*val) * f64::from(*val))
        .sum();
    let freq_energy: f64 = spectrum
        .iter()
        .map(|bin| f64::from(bin.re) * f64::from(bin.re) + f64::from(bin.im) * f64::from(bin.im))
        .sum::<f64>()
        / FFT_LEN_F64;
    assert!(
        (time_energy - freq_energy).abs() / time_energy < 1e-5,
        "Parseval energy mismatch: time={time_energy} freq={freq_energy}"
    );

    // Spot-check magnitudes buffer against `hypot(re, im)` of recovered complex bins.
    for probe_idx in [0_usize, 13, 137, 12_345, FFT_LEN - 137] {
        let mag_read = client
            .invoke_tool(make_invocation(
                GPU_TOOL_ID,
                session,
                json!({
                    "op": "resident_read",
                    "buffer_id": mag_id,
                    "offset": probe_idx,
                    "limit": 1
                }),
                gpu_grants.clone(),
            ))
            .await
            .unwrap();
        let stored_mag = mag_read.details_json["values"][0].as_f64().unwrap();
        let expected_mag =
            f64::from(spectrum[probe_idx].re).hypot(f64::from(spectrum[probe_idx].im));
        assert!((stored_mag - expected_mag).abs() < 1e-2);
    }

    // Explicit oversized `limit` on a `complex_f32` buffer fails closed before allocation.
    let too_big_complex_read = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({
                "op": "resident_read",
                "buffer_id": complex_id,
                "offset": 0,
                "limit": 20_000
            }),
            gpu_grants.clone(),
        ))
        .await
        .unwrap_err();
    assert!(matches!(too_big_complex_read, SdkError::InvalidArgument(_)));

    // 3) Inverse 65,536-point FFT directly from the typed `complex_buffer` handle over stdio RPC.
    let inv_direct = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({
                "op": "fft",
                "direction": "inverse",
                "complex_buffer": complex_id
            }),
            gpu_grants.clone(),
        ))
        .await
        .unwrap();
    assert_eq!(inv_direct.details_json["values_omitted"], true);
    assert_eq!(inv_direct.details_json["complex_values_omitted"], true);
    let inv_complex_id = inv_direct.details_json["complex_buffer"]["buffer_id"]
        .as_str()
        .unwrap()
        .to_owned();

    // Recover ALL 65,536 inverse-transformed samples over stdio RPC and verify exact recovery.
    let (reconstructed, inv_pages) =
        read_all_complex_bins_via_rpc(&client, session, &inv_complex_id, FFT_LEN, &gpu_grants)
            .await;
    assert!(inv_pages >= 8);
    let mut max_re_err: f32 = 0.0;
    let mut max_im_err: f32 = 0.0;
    for (idx, (&expected, bin)) in original.iter().zip(reconstructed.iter()).enumerate() {
        let re_err = (bin.re - expected).abs();
        let im_err = bin.im.abs();
        if re_err > max_re_err {
            max_re_err = re_err;
        }
        if im_err > max_im_err {
            max_im_err = im_err;
        }
        assert!(
            re_err < 1e-3 && im_err < 1e-3,
            "inverse FFT sample {idx} mismatch: got ({}, {}), expected ({expected}, 0.0)",
            bin.re,
            bin.im
        );
    }
    assert!(max_re_err < 1e-3 && max_im_err < 1e-3);

    // 4) Also prove full external roundtrip: feed the CLIENT-RECOVERED 65,536 complex bins back
    // over stdio RPC (`resident_alloc` real + imag -> `fft` inverse) AND `a_buffer: complex_id`.
    let inv_via_a_buf = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({
                "op": "fft",
                "direction": "inverse",
                "a_buffer": complex_id
            }),
            gpu_grants.clone(),
        ))
        .await
        .unwrap();
    let inv_via_a_id = inv_via_a_buf.details_json["complex_buffer"]["buffer_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let inv_a_tail = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({
                "op": "resident_read",
                "buffer_id": inv_via_a_id,
                "offset": FFT_LEN - 4,
                "limit": 4
            }),
            gpu_grants.clone(),
        ))
        .await
        .unwrap();
    for (tail_offset, bin_json) in inv_a_tail.details_json["complex_values"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let orig_val = original[FFT_LEN - 4 + tail_offset];
        assert!((bin_json["re"].as_f64().unwrap() - f64::from(orig_val)).abs() < 1e-3);
        assert!(bin_json["im"].as_f64().unwrap().abs() < 1e-3);
    }

    // Upload the CLIENT-RECOVERED 65,536 complex bins back into a brand-new typed `complex_f32`
    // resident buffer over bounded stdio RPC frames (`resident_alloc` + `resident_append`) and
    // run inverse FFT on that re-uploaded complex spectrum to prove full external roundtrip.
    let reuploaded_complex_id = upload_complex_bins_via_rpc(
        &client,
        session,
        &spectrum,
        "spectrum_from_client",
        &gpu_grants,
    )
    .await;
    let inv_external = client
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({
                "op": "fft",
                "direction": "inverse",
                "complex_buffer": reuploaded_complex_id
            }),
            gpu_grants.clone(),
        ))
        .await
        .unwrap();
    let inv_ext_id = inv_external.details_json["complex_buffer"]["buffer_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let (ext_reconstructed, _) =
        read_all_complex_bins_via_rpc(&client, session, &inv_ext_id, FFT_LEN, &gpu_grants).await;
    for (&expected, bin) in original.iter().zip(ext_reconstructed.iter()) {
        assert!((bin.re - expected).abs() < 1e-3);
        assert!(bin.im.abs() < 1e-3);
    }

    drop(client);
    drop(child.kill().await);
    drop(child.wait().await);

    // 5) Insufficient resident quota for BOTH magnitudes (256 KiB) + complex (512 KiB) = 768 KiB:
    // with `--max-resident-bytes 524288` (512 KiB), a 65,536-pt FFT fails closed BEFORE compute
    // and commits 0 handles / 0 bytes (never leaks a partial magnitudes-only buffer).
    let mut child_quota = tokio::process::Command::new(env!("CARGO_BIN_EXE_oms-tool-gpu"))
        .args(["--connection-epoch", "1", "--max-resident-bytes", "524288"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let client_quota = RpcToolClient::from_child(
        &mut child_quota,
        ConnectionEpoch::initial(),
        host_info.clone(),
        Arc::new(DenyAllHostCapProxy::new("stdio fft quota rollback test")),
        limits.clone(),
        WireDeadlines::default(),
    )
    .await
    .unwrap();
    let quota_err = client_quota
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({
                "op": "fft",
                "a": vec![1.0_f32; FFT_LEN],
                "direction": "forward",
                "store_as": "must_rollback_fft"
            }),
            gpu_grants.clone(),
        ))
        .await
        .unwrap_err();
    assert!(matches!(quota_err, SdkError::InvalidArgument(_)));
    let list_after_quota = client_quota
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({"op": "resident_list"}),
            gpu_grants.clone(),
        ))
        .await
        .unwrap();
    assert_eq!(list_after_quota.details_json["count"], 0);
    assert_eq!(list_after_quota.details_json["session_bytes"], 0);
    drop(client_quota);
    drop(child_quota.kill().await);
    drop(child_quota.wait().await);

    // 6) Tight `--max-response-bytes 4096` (minimum allowed wire budget): a large FFT STILL
    // spills cleanly and pages complex bins inside 4,096-byte responses.
    let mut child_tight = tokio::process::Command::new(env!("CARGO_BIN_EXE_oms-tool-gpu"))
        .args(["--connection-epoch", "1", "--max-response-bytes", "4096"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let client_tight = RpcToolClient::from_child(
        &mut child_tight,
        ConnectionEpoch::initial(),
        host_info,
        Arc::new(DenyAllHostCapProxy::new("stdio fft tight 4k response test")),
        limits,
        WireDeadlines::default(),
    )
    .await
    .unwrap();
    let tight_fwd = client_tight
        .invoke_tool(make_invocation(
            GPU_TOOL_ID,
            session,
            json!({
                "op": "fft",
                "a": vec![1.0_f32; 256],
                "direction": "forward",
                "store_as": "tight_fft_256"
            }),
            gpu_grants.clone(),
        ))
        .await
        .unwrap();
    assert_eq!(tight_fwd.details_json["values_omitted"], true);
    assert_eq!(tight_fwd.details_json["complex_values_omitted"], true);
    let tight_complex_id = tight_fwd.details_json["complex_buffer"]["buffer_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let (tight_bins, tight_pages) =
        read_all_complex_bins_via_rpc(&client_tight, session, &tight_complex_id, 256, &gpu_grants)
            .await;
    assert!(tight_pages > 1);
    assert!((tight_bins[0].re - 256.0).abs() < 1e-3);
    assert!(tight_bins[0].im.abs() < 1e-3);

    drop(client_tight);
    drop(child_tight.kill().await);
    drop(child_tight.wait().await);
}
