# `oms-tool-gpu`

Standalone opt-in safe compute and sandboxed kernel execution module for OMS (`oms/tool-gpu`),
providing two Slot 3 [`oms_sdk::Tool`] implementations and a confined Protobuf stdio RPC server
binary (`oms-tool-gpu`).

## Tools

### `gpu` (`GpuTool`)

Bounded vectorized math, tensor, signal-processing, and session-fenced resident buffer operations
over a pluggable [`ComputeBackendPort`]:

- **Inspection & warmup**: `info` / `status`, `warm`
- **Elementwise & dot operations**: `add`, `sub`, `mul`, `div`, `dot`
- **Reductions & statistics**: `reduce` (`sum`, `mean`, `min`, `max`, `l2_norm`), `sum`, `mean`,
  `min`, `max`, `stats` (count, sum, mean, variance, standard deviation, min, max, median, L2 norm)
- **Similarity & linear algebra**: `cosine`, `distance`, `matmul`
- **Signal processing**: `conv1d` (`valid` / `same` / `full` padding, configurable stride), `fft`
  (radix-2 forward and inverse transform)
- **Bounded expression evaluation**: `eval`
- **Session-fenced resident buffers**: `resident_alloc`, `resident_read`, `resident_free`,
  `resident_list` (compute ops can also reference session-owned buffers via `a_buffer`/`b_buffer`
  and persist outputs via `store_as`)

### `gpu_kernel` (`GpuKernelTool`)

Bounded sandboxed kernel expression and multi-stage pipeline validator & executor with strict
workgroup, thread, element, iteration, memory, step-budget, and timeout enforcement
(`ComputeLimits`). Supports dry-run `validate_only` inspection, multi-stage pipelines, iterative
passes, and session-fenced resident buffer bindings.

## Backends

- **`SafeCpuComputeBackend`**: Pure-Rust deterministic safe CPU compute backend with checked
  arithmetic, pre-allocation limits, Welford variance, Cooley-Tukey radix-2 FFT, cooperative
  cancellation, and strict finite-value validation.
- **`ConfinedComputeWorker`**: Optional confined external compute worker adapter built on
  `oms-confinement` (Landlock/Seatbelt/AppContainer, seccomp-BPF, zero network, zero subprocesses,
  clean environment, resource limits) with bounded NDJSON framing and strict output validation.

## Security Guarantees

- `#![forbid(unsafe_code)]` and `#![warn(clippy::arithmetic_side_effects)]` across the entire crate.
- `trust_class = "confined_native"` declared in `oms-module.toml`.
- Fail-closed R13 capability checks on every invocation of both `gpu` and `gpu_kernel`: empty
  `granted_capabilities` or missing explicit `ProcessSpawn` handles (`gpu-compute`, `gpu-kernel`,
  `gpu-worker`) always return `SdkError::CapabilityDenied`.
- Both tools declare `SchedulingClass::Exec` and `ApprovalSeverity::High`.
- Strict pre-allocation bounds on element counts, resident buffer bytes per session and globally,
  matrix dimensions and MAC budgets, convolution work, FFT lengths, expression AST depth and node
  counts, workgroup dimensions, step budgets, and deadlines.
- Strict session ownership fencing on resident buffers: sessions can only read, compute over, list,
  or free their own buffers.
- All error and output text is sanitized through `oms_sdk::sanitize_terminal_text`.
