//! `oms-tool-gpu` — Standalone confined Protobuf stdio RPC server binary hosting `gpu` and
//! `gpu_kernel`.
//!
//! Performs zero filesystem I/O before tool invocation so zero-capability confined RPC handshakes
//! succeed immediately.

#![forbid(unsafe_code)]
#![warn(clippy::arithmetic_side_effects)]

use std::{
    env,
    io::{self, Write as _},
    path::PathBuf,
    process::ExitCode,
};

use oms_contracts::ConnectionEpoch;
use oms_sdk::{parse_connection_epoch, run_stdio_server};
use oms_tool_gpu::{ComputeLimits, GpuToolConfig, serve_tool_stdio};

struct CliOptions {
    connection_epoch: ConnectionEpoch,
    config: GpuToolConfig,
}

fn next_flag_value<I>(iter: &mut I, flag: &str) -> Result<String, String>
where
    I: Iterator<Item = String>,
{
    iter.next()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_cli_args<I>(args: I) -> Result<CliOptions, String>
where
    I: IntoIterator<Item = String>,
{
    let mut iter = args.into_iter().skip(1);
    let mut connection_epoch = ConnectionEpoch::initial();
    let mut limits = ComputeLimits::default();
    let mut allow_custom_kernels = true;
    let mut worker_binary: Option<PathBuf> = None;

    while let Some(arg) = iter.next() {
        if arg == "--handshake" {
            // Accepted for confined startup probe compatibility.
        } else if arg == "--connection-epoch" {
            let val = next_flag_value(&mut iter, "--connection-epoch")?;
            connection_epoch = parse_connection_epoch(&val)?;
        } else if let Some(val) = arg.strip_prefix("--connection-epoch=") {
            connection_epoch = parse_connection_epoch(val)?;
        } else if arg == "--max-elements" {
            let val = next_flag_value(&mut iter, "--max-elements")?;
            limits.max_elements = val
                .parse::<usize>()
                .map_err(|err| format!("invalid --max-elements `{val}`: {err}"))?;
        } else if let Some(val) = arg.strip_prefix("--max-elements=") {
            limits.max_elements = val
                .parse::<usize>()
                .map_err(|err| format!("invalid --max-elements `{val}`: {err}"))?;
        } else if arg == "--max-resident-bytes" {
            let val = next_flag_value(&mut iter, "--max-resident-bytes")?;
            limits.max_resident_bytes_per_session = val
                .parse::<u64>()
                .map_err(|err| format!("invalid --max-resident-bytes `{val}`: {err}"))?;
        } else if let Some(val) = arg.strip_prefix("--max-resident-bytes=") {
            limits.max_resident_bytes_per_session = val
                .parse::<u64>()
                .map_err(|err| format!("invalid --max-resident-bytes `{val}`: {err}"))?;
        } else if arg == "--max-response-bytes" {
            let val = next_flag_value(&mut iter, "--max-response-bytes")?;
            limits.max_response_bytes = val
                .parse::<usize>()
                .map_err(|err| format!("invalid --max-response-bytes `{val}`: {err}"))?;
        } else if let Some(val) = arg.strip_prefix("--max-response-bytes=") {
            limits.max_response_bytes = val
                .parse::<usize>()
                .map_err(|err| format!("invalid --max-response-bytes `{val}`: {err}"))?;
        } else if arg == "--timeout-ms" {
            let val = next_flag_value(&mut iter, "--timeout-ms")?;
            limits.timeout_ms = val
                .parse::<u64>()
                .map_err(|err| format!("invalid --timeout-ms `{val}`: {err}"))?;
        } else if let Some(val) = arg.strip_prefix("--timeout-ms=") {
            limits.timeout_ms = val
                .parse::<u64>()
                .map_err(|err| format!("invalid --timeout-ms `{val}`: {err}"))?;
        } else if arg == "--worker-bin" {
            let val = next_flag_value(&mut iter, "--worker-bin")?;
            worker_binary = Some(PathBuf::from(val));
        } else if let Some(val) = arg.strip_prefix("--worker-bin=") {
            worker_binary = Some(PathBuf::from(val));
        } else if arg == "--disable-kernels" {
            allow_custom_kernels = false;
        } else {
            return Err(format!("unknown argument `{arg}`"));
        }
    }

    let mut config = GpuToolConfig::new()
        .with_limits(limits)
        .with_allow_custom_kernels(allow_custom_kernels);
    if let Some(binary) = worker_binary {
        config = config.with_worker_binary(binary);
    }
    config
        .validate()
        .map_err(|err| format!("invalid configuration: {err}"))?;

    Ok(CliOptions {
        connection_epoch,
        config,
    })
}

fn main() -> ExitCode {
    let opts = match parse_cli_args(env::args()) {
        Ok(parsed) => parsed,
        Err(msg) => {
            drop(writeln!(io::stderr(), "oms-tool-gpu: {msg}"));
            return ExitCode::from(2);
        }
    };

    run_stdio_server(
        "oms-tool-gpu",
        serve_tool_stdio(opts.config, opts.connection_epoch),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_args(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_owned()).collect()
    }

    #[test]
    fn cli_parser_accepts_defaults_and_validated_overrides() {
        let default_opts = parse_cli_args(to_args(&["oms-tool-gpu"])).unwrap();
        assert_eq!(default_opts.connection_epoch, ConnectionEpoch::initial());
        assert!(default_opts.config.allow_custom_kernels);

        let custom = parse_cli_args(to_args(&[
            "oms-tool-gpu",
            "--handshake",
            "--connection-epoch=3",
            "--max-elements",
            "4096",
            "--max-resident-bytes=65536",
            "--max-response-bytes=8192",
            "--timeout-ms=5000",
            "--disable-kernels",
        ]))
        .unwrap();
        assert_eq!(custom.connection_epoch, ConnectionEpoch::new(3));
        assert_eq!(custom.config.limits.max_elements, 4096);
        assert_eq!(custom.config.limits.max_resident_bytes_per_session, 65_536);
        assert_eq!(custom.config.limits.max_response_bytes, 8_192);
        assert_eq!(custom.config.limits.timeout_ms, 5_000);
        assert!(!custom.config.allow_custom_kernels);
    }

    #[test]
    fn cli_parser_rejects_unknown_flags_and_out_of_range_limits() {
        assert!(parse_cli_args(to_args(&["oms-tool-gpu", "--bogus"])).is_err());
        assert!(parse_cli_args(to_args(&["oms-tool-gpu", "--max-elements", "0"])).is_err());
        assert!(parse_cli_args(to_args(&["oms-tool-gpu", "--max-response-bytes", "512"])).is_err());
        assert!(parse_cli_args(to_args(&["oms-tool-gpu", "--timeout-ms", "10"])).is_err());
        assert!(parse_cli_args(to_args(&["oms-tool-gpu", "--connection-epoch", "0"])).is_err());
    }
}
