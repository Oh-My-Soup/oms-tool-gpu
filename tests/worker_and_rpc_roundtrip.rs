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
    BackendState, BinaryOp, ComputeBackendKind, ComputeBackendPort, ComputeLimits,
    ComputeOpRequest, ConfinedComputeWorker, ConfinedWorkerConfig, DuplexWorkerTransport,
    GPU_COMPUTE_HANDLE, GPU_KERNEL_HANDLE, GPU_KERNEL_TOOL_ID, GPU_TOOL_ID, GPU_WORKER_HANDLE,
    GpuError, GpuKernelTool, GpuTool, GpuToolConfig, MODULE_ID, MODULE_VERSION, ReduceOp,
    ResidentBufferStore, SafeCpuComputeBackend, SimilarityOp, WorkerRequestFrame,
    WorkerResponseFrame, build_rpc_server, build_worker_confinement_policy, worker_stdio_config,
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
