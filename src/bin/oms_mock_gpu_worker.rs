//! Confined-safe NDJSON compute worker mock binary (`oms_mock_gpu_worker`) for live OS-confined
//! subprocess timeout, cancellation, kill-and-reap, and post-interrupt recovery tests.
//!
//! Performs zero filesystem, network, or subprocess syscalls so it runs cleanly inside
//! `oms-confinement` (Landlock + seccomp-BPF, Seatbelt, or `AppContainer`).

#![forbid(unsafe_code)]
#![warn(clippy::arithmetic_side_effects)]

use std::{
    env,
    io::{self, BufRead as _, BufReader, Write as _},
    process::{self, ExitCode},
    thread,
    time::Duration,
};

use oms_sdk::CancelSignal;
use oms_tool_gpu::{
    ComputeLimits, ComputeOpRequest, SafeCpuComputeBackend, WorkerRequestFrame, WorkerResponseFrame,
};

struct MockWorkerOptions {
    compute_delay_ms: u64,
    trigger_len: Option<usize>,
    warm_delay_ms: u64,
}

fn next_flag_value<I>(iter: &mut I, flag: &str) -> Result<String, String>
where
    I: Iterator<Item = String>,
{
    iter.next()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_options<I>(args: I) -> Result<MockWorkerOptions, String>
where
    I: IntoIterator<Item = String>,
{
    let mut iter = args.into_iter().skip(1);
    let mut delay_ms: u64 = 0;
    let mut delay_when_len: Option<usize> = None;
    let mut delay_warm_ms: u64 = 0;

    while let Some(arg) = iter.next() {
        if arg == "--delay-ms" {
            let raw = next_flag_value(&mut iter, "--delay-ms")?;
            delay_ms = raw
                .parse::<u64>()
                .map_err(|err| format!("invalid --delay-ms `{raw}`: {err}"))?;
        } else if let Some(raw) = arg.strip_prefix("--delay-ms=") {
            delay_ms = raw
                .parse::<u64>()
                .map_err(|err| format!("invalid --delay-ms `{raw}`: {err}"))?;
        } else if arg == "--delay-when-len" {
            let raw = next_flag_value(&mut iter, "--delay-when-len")?;
            delay_when_len = Some(
                raw.parse::<usize>()
                    .map_err(|err| format!("invalid --delay-when-len `{raw}`: {err}"))?,
            );
        } else if let Some(raw) = arg.strip_prefix("--delay-when-len=") {
            delay_when_len = Some(
                raw.parse::<usize>()
                    .map_err(|err| format!("invalid --delay-when-len `{raw}`: {err}"))?,
            );
        } else if arg == "--delay-warm-ms" {
            let raw = next_flag_value(&mut iter, "--delay-warm-ms")?;
            delay_warm_ms = raw
                .parse::<u64>()
                .map_err(|err| format!("invalid --delay-warm-ms `{raw}`: {err}"))?;
        } else if let Some(raw) = arg.strip_prefix("--delay-warm-ms=") {
            delay_warm_ms = raw
                .parse::<u64>()
                .map_err(|err| format!("invalid --delay-warm-ms `{raw}`: {err}"))?;
        } else {
            return Err(format!("unknown argument `{arg}`"));
        }
    }

    Ok(MockWorkerOptions {
        compute_delay_ms: delay_ms,
        trigger_len: delay_when_len,
        warm_delay_ms: delay_warm_ms,
    })
}

fn primary_input_len(request: &ComputeOpRequest) -> usize {
    match request {
        ComputeOpRequest::Binary { lhs, .. }
        | ComputeOpRequest::Matmul { lhs, .. }
        | ComputeOpRequest::Eval { lhs, .. } => lhs.len(),
        ComputeOpRequest::Reduce { input, .. } | ComputeOpRequest::Stats { input } => input.len(),
        ComputeOpRequest::Similarity { rows, .. } => rows.len(),
        ComputeOpRequest::Conv1d { signal, .. } => signal.len(),
        ComputeOpRequest::Fft { real, .. } => real.len(),
    }
}

fn maybe_sleep_for_len(opts: &MockWorkerOptions, len: usize) {
    if opts.compute_delay_ms > 0 && opts.trigger_len.is_some_and(|target| target == len) {
        thread::sleep(Duration::from_millis(opts.compute_delay_ms));
    }
}

fn run_loop(opts: &MockWorkerOptions) -> io::Result<()> {
    let device_name = format!("mock-gpu-worker-pid-{}", process::id());
    let cpu = SafeCpuComputeBackend::new();
    let limits = ComputeLimits::default();
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();
    let mut line = String::new();

    loop {
        line.clear();
        let bytes_read = reader.read_line(&mut line)?;
        if bytes_read == 0 {
            return Ok(());
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let frame: WorkerRequestFrame = serde_json::from_str(trimmed)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;

        let response = match frame {
            WorkerRequestFrame::Warm { request_id } => {
                if opts.warm_delay_ms > 0 {
                    thread::sleep(Duration::from_millis(opts.warm_delay_ms));
                }
                WorkerResponseFrame::Ready {
                    request_id,
                    device_name: device_name.clone(),
                    note: Some(format!("pid={}", process::id())),
                }
            }
            WorkerRequestFrame::Compute {
                request_id,
                request,
            } => {
                maybe_sleep_for_len(opts, primary_input_len(&request));
                match cpu.execute_op_sync(&request, &limits, &CancelSignal::never()) {
                    Ok(out) => WorkerResponseFrame::Result {
                        request_id,
                        device_name: device_name.clone(),
                        values: out.values,
                        complex_values: out.complex_values,
                        stats: out.stats,
                        steps_executed: out.steps_executed,
                    },
                    Err(err) => WorkerResponseFrame::Error {
                        request_id,
                        message: err.to_string(),
                    },
                }
            }
            WorkerRequestFrame::Kernel {
                request_id,
                request,
            } => {
                maybe_sleep_for_len(opts, request.lhs.len());
                match cpu.execute_kernel_sync(&request, &limits, &CancelSignal::never()) {
                    Ok(out) => WorkerResponseFrame::Result {
                        request_id,
                        device_name: device_name.clone(),
                        values: out.values,
                        complex_values: None,
                        stats: None,
                        steps_executed: out.steps_executed,
                    },
                    Err(err) => WorkerResponseFrame::Error {
                        request_id,
                        message: err.to_string(),
                    },
                }
            }
        };

        let mut payload = serde_json::to_vec(&response)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
        payload.push(b'\n');
        writer.write_all(&payload)?;
        writer.flush()?;
    }
}

fn main() -> ExitCode {
    let opts = match parse_options(env::args()) {
        Ok(parsed) => parsed,
        Err(msg) => {
            drop(writeln!(io::stderr(), "oms_mock_gpu_worker: {msg}"));
            return ExitCode::from(2);
        }
    };

    match run_loop(&opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => ExitCode::FAILURE,
    }
}
