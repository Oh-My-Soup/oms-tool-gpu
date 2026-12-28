//! Wire-frame response budgeting, bounded preview sizing, and pre-commit `ToolOutput` validation.
//!
//! Ensures no `gpu`, `gpu_kernel`, or `resident_read` response can ever exceed the 1 MiB OMS
//! default wire frame (`oms_wire::WireLimits::default().max_frame_bytes`) or the wire JSON decode
//! memory budget (`MAX_DECODED_JSON_BUDGET_BYTES`), and validates serialized framing BEFORE
//! committing any staged resident buffer.

use std::{io, sync::Arc};

use oms_contracts::{LogicalCallId, SessionId, ToolOutput};
use oms_sdk::sanitize_terminal_text;
use oms_wire::{WireLimits, tool_output_to_wire};
use serde::Serialize;
use serde_json::{Value, json};

use crate::{
    backend::{ComputeOpOutput, KernelOpOutput},
    error::GpuError,
    input::{build_sanitized_tool_output, preview_values_json},
    limits::{ComputeLimits, HARD_MAX_RESPONSE_BYTES},
    resident::{
        ResidentBufferStore, ResidentSliceData, StagedResidentBuffer, TypedSliceLimit,
        commit_staged_pair, derive_complex_label,
    },
    types::{ComplexF32, KernelExecutionPlan, ResidentBufferInfo},
};

/// Conservative overhead reserved for Protobuf `Envelope` + `Finish` + `ToolResult` framing.
pub(crate) const WIRE_ENVELOPE_HEADROOM_BYTES: usize = 512;

/// Maximum inline `f32` elements allowed in a single `details_json` response so decoded JSON
/// stays comfortably within `oms-wire`'s 32 MiB JSON decode budget (`32,768 * 128 B = 4 MiB`).
pub(crate) const MAX_INLINE_F32_ELEMENTS: usize = 32_768;

/// Maximum inline `ComplexF32` elements allowed in a single `details_json` response so decoded
/// JSON stays comfortably within `oms-wire`'s 32 MiB JSON decode budget.
pub(crate) const MAX_INLINE_COMPLEX_ELEMENTS: usize = 8_192;

/// Conservative decoded JSON budget cap matching `oms-wire` (`32 MiB` minus 4 MiB safety margin).
const SAFE_DECODED_JSON_BUDGET_BYTES: usize = 28 * 1024 * 1024;

/// Matches `oms-wire/src/decode_limits.rs` per-object decoded tree charge.
const JSON_OBJECT_DECODE_COST: usize = 640;

/// Matches `oms-wire/src/decode_limits.rs` per-value decoded tree charge.
const JSON_VALUE_DECODE_COST: usize = 128;

struct ByteCounterWriter {
    written: usize,
    limit: usize,
}

impl io::Write for ByteCounterWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let next = self
            .written
            .checked_add(buf.len())
            .ok_or_else(|| io::Error::new(io::ErrorKind::WriteZero, "byte counter overflow"))?;
        if next > self.limit {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "serialized payload exceeded byte budget",
            ));
        }
        self.written = next;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Measure exact compact JSON byte length of `value` without allocating, returning `None` as soon
/// as serialization would exceed `limit`.
pub(crate) fn serialized_size_within<T: Serialize + ?Sized>(
    value: &T,
    limit: usize,
) -> Option<usize> {
    let mut counter = ByteCounterWriter { written: 0, limit };
    serde_json::to_writer(&mut counter, value)
        .ok()
        .map(|()| counter.written)
}

/// Effective maximum serialized response byte budget enforced for a single `ToolOutput`.
pub(crate) fn effective_response_budget(limits: &ComputeLimits) -> usize {
    let wire_cap = usize::try_from(WireLimits::default().max_frame_bytes)
        .unwrap_or(1024 * 1024)
        .saturating_sub(WIRE_ENVELOPE_HEADROOM_BYTES);
    limits
        .max_response_bytes
        .min(HARD_MAX_RESPONSE_BYTES)
        .min(wire_cap)
}

/// Conservative pre-computation check for whether an operation output of `output_len` elements
/// (plus optional complex FFT bins) cannot fit inline in a single wire frame and will therefore
/// require a session-owned resident handle.
pub(crate) fn will_exceed_inline_budget(
    output_len: usize,
    has_complex: bool,
    limits: &ComputeLimits,
) -> bool {
    let budget = effective_response_budget(limits);
    if output_len > MAX_INLINE_F32_ELEMENTS {
        return true;
    }
    if has_complex && output_len > MAX_INLINE_COMPLEX_ELEMENTS {
        return true;
    }
    // Even minimal JSON numbers (`0,`) need >= 2 bytes; complex objects (`{"re":0,"im":0},`) need
    // >= 16 bytes. Reserve 1 KiB for non-value envelope metadata.
    let min_bytes_per_elem: usize = if has_complex { 18 } else { 2 };
    let usable_budget = budget.saturating_sub(1_024);
    output_len.saturating_mul(min_bytes_per_elem) > usable_budget
}

/// Exact post-computation check for whether `values` (and optional `complex_values`) can be
/// serialized inline alongside `metadata_overhead_bytes` without exceeding the wire budget.
pub(crate) fn can_inline_values(
    values: &[f32],
    complex_values: Option<&[ComplexF32]>,
    metadata_overhead_bytes: usize,
    limits: &ComputeLimits,
) -> bool {
    if values.len() > MAX_INLINE_F32_ELEMENTS {
        return false;
    }
    if let Some(bins) = complex_values {
        if bins.len() > MAX_INLINE_COMPLEX_ELEMENTS {
            return false;
        }
    }
    let budget = effective_response_budget(limits);
    let Some(avail) = budget.checked_sub(metadata_overhead_bytes) else {
        return false;
    };
    // Quick O(1) lower-bound rejection before formatting floats.
    if values.len().saturating_mul(2) > avail {
        return false;
    }
    let Some(val_bytes) = serialized_size_within(values, avail) else {
        return false;
    };
    if let Some(bins) = complex_values {
        let Some(rem) = avail.checked_sub(val_bytes) else {
            return false;
        };
        if bins.len().saturating_mul(16) > rem {
            return false;
        }
        if serialized_size_within(bins, rem).is_none() {
            return false;
        }
    }
    true
}

/// Compute the largest prefix length (`<= limits.max_output_preview_elements`) of `values` whose
/// serialized JSON fits within `max_preview_bytes`.
pub(crate) fn bounded_preview_len(
    values: &[f32],
    limits: &ComputeLimits,
    max_preview_bytes: usize,
) -> usize {
    let mut len = values.len().min(limits.max_output_preview_elements);
    while len > 0 {
        let slice = values.get(..len).unwrap_or(values);
        if serialized_size_within(&slice, max_preview_bytes).is_some() {
            return len;
        }
        len >>= 1;
    }
    0
}

/// Compute the largest prefix length (`<= values.len().min(MAX_INLINE_F32_ELEMENTS)`) of `values`
/// whose serialized JSON fits within `max_page_bytes`.
pub(crate) fn bounded_page_len(values: &[f32], max_page_bytes: usize) -> usize {
    let high_cap = values.len().min(MAX_INLINE_F32_ELEMENTS);
    if high_cap == 0 {
        return 0;
    }
    let full_slice = values.get(..high_cap).unwrap_or(values);
    if serialized_size_within(&full_slice, max_page_bytes).is_some() {
        return high_cap;
    }
    let mut low: usize = 0;
    let mut high = high_cap;
    while low < high {
        let mid = low.saturating_add(high.saturating_sub(low).div_ceil(2));
        let candidate = values.get(..mid).unwrap_or(values);
        if serialized_size_within(&candidate, max_page_bytes).is_some() {
            low = mid;
        } else {
            high = mid.saturating_sub(1);
        }
    }
    low
}

/// Compute the largest prefix length (`<= bins.len().min(MAX_INLINE_COMPLEX_ELEMENTS)`) of
/// complex bins whose serialized JSON fits within `max_page_bytes`.
pub(crate) fn bounded_complex_page_len(bins: &[ComplexF32], max_page_bytes: usize) -> usize {
    let high_cap = bins.len().min(MAX_INLINE_COMPLEX_ELEMENTS);
    if high_cap == 0 {
        return 0;
    }
    let full_slice = bins.get(..high_cap).unwrap_or(bins);
    if serialized_size_within(&full_slice, max_page_bytes).is_some() {
        return high_cap;
    }
    let mut low: usize = 0;
    let mut high = high_cap;
    while low < high {
        let mid = low.saturating_add(high.saturating_sub(low).div_ceil(2));
        let candidate = bins.get(..mid).unwrap_or(bins);
        if serialized_size_within(&candidate, max_page_bytes).is_some() {
            low = mid;
        } else {
            high = mid.saturating_sub(1);
        }
    }
    low
}

/// Compute the largest prefix length (`<= max_elements`) of complex FFT bins whose serialized JSON
/// fits within `max_preview_bytes`.
pub(crate) fn bounded_complex_preview_len(
    bins: &[ComplexF32],
    max_elements: usize,
    max_preview_bytes: usize,
) -> usize {
    let mut len = bins.len().min(max_elements);
    while len > 0 {
        let slice = bins.get(..len).unwrap_or(bins);
        if serialized_size_within(&slice, max_preview_bytes).is_some() {
            return len;
        }
        len >>= 1;
    }
    0
}

/// Build a bounded inline preview object for FFT `complex_values`.
pub(crate) fn preview_complex_json(bins: &[ComplexF32], max_preview: usize) -> Value {
    if bins.len() <= max_preview {
        json!({
            "count": bins.len(),
            "truncated": false,
            "values": bins,
        })
    } else {
        let preview = bins.get(..max_preview).unwrap_or(bins);
        json!({
            "count": bins.len(),
            "truncated": true,
            "preview": preview,
        })
    }
}

/// Estimate decoded JSON tree memory using the same accounting model as `oms-wire`.
fn estimate_decoded_json_bytes(text: &str) -> usize {
    let mut bytes = text.len();
    let mut in_string = false;
    let mut escaped = false;
    for byte in text.bytes() {
        if in_string {
            match byte {
                _ if escaped => escaped = false,
                b'\\' => escaped = true,
                b'"' => in_string = false,
                _ => {}
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' => bytes = bytes.saturating_add(JSON_OBJECT_DECODE_COST),
            b'[' | b',' => bytes = bytes.saturating_add(JSON_VALUE_DECODE_COST),
            _ => {}
        }
    }
    bytes
}

/// Validate that `output` can be wire-encoded into a single OMS Protobuf `Finish` frame within
/// both `limits.max_response_bytes` and `oms-wire`'s 1 MiB frame and 32 MiB JSON decode limits.
pub(crate) fn validate_tool_output_wire_budget(
    output: &ToolOutput,
    limits: &ComputeLimits,
) -> Result<usize, GpuError> {
    let wire = tool_output_to_wire(LogicalCallId::new(u64::MAX), output).map_err(|err| {
        GpuError::LimitExceeded(format!("tool output failed wire encoding: {err}"))
    })?;

    let payload_bytes = wire
        .content_blocks_json
        .len()
        .checked_add(wire.details_json.len())
        .and_then(|sum| sum.checked_add(wire.artifacts_json.len()))
        .and_then(|sum| sum.checked_add(WIRE_ENVELOPE_HEADROOM_BYTES))
        .ok_or_else(|| GpuError::LimitExceeded("tool output wire size overflow".to_owned()))?;

    let wire_cap = usize::try_from(WireLimits::default().max_frame_bytes).unwrap_or(1024 * 1024);
    let configured_cap = limits.max_response_bytes.min(HARD_MAX_RESPONSE_BYTES);
    let effective_cap = configured_cap.min(wire_cap);
    if payload_bytes > effective_cap {
        return Err(GpuError::LimitExceeded(format!(
            "serialized tool output ({payload_bytes} bytes with wire headroom) exceeds max_response_bytes ({effective_cap} bytes)"
        )));
    }

    let decoded_bytes = estimate_decoded_json_bytes(&wire.content_blocks_json)
        .saturating_add(estimate_decoded_json_bytes(&wire.details_json))
        .saturating_add(estimate_decoded_json_bytes(&wire.artifacts_json));
    if decoded_bytes > SAFE_DECODED_JSON_BUDGET_BYTES {
        return Err(GpuError::LimitExceeded(format!(
            "decoded JSON output estimate ({decoded_bytes} bytes) exceeds wire decode budget ({SAFE_DECODED_JSON_BUDGET_BYTES} bytes)"
        )));
    }

    Ok(payload_bytes)
}

/// Build a sanitized [`ToolOutput`] and verify its exact wire-serialized size fits within
/// `limits.max_response_bytes` and the OMS wire frame cap.
pub(crate) fn build_validated_tool_output(
    summary_json: &Value,
    details_json: Value,
    limits: &ComputeLimits,
) -> Result<ToolOutput, GpuError> {
    let output = build_sanitized_tool_output(summary_json, details_json);
    let _wire_bytes = validate_tool_output_wire_budget(&output, limits)?;
    Ok(output)
}

/// Finalize a [`ComputeOpOutput`] into a wire-bounded [`ToolOutput`], spilling oversized vector
/// results (and full complex FFT spectra via typed `complex_f32` handles) into session-fenced
/// resident buffers and committing `store_as` / overflow storage atomically ONLY AFTER wire-frame
/// validation succeeds.
pub(crate) fn finalize_compute_response(
    op_name: &str,
    output: ComputeOpOutput,
    elapsed_micros: u64,
    caller: SessionId,
    store_as: Option<&str>,
    resident_store: &Arc<ResidentBufferStore>,
    limits: &ComputeLimits,
) -> Result<ToolOutput, GpuError> {
    let clean_device = sanitize_terminal_text(&output.device_name);
    let budget = effective_response_budget(limits);
    let has_complex = output.complex_values.is_some();
    let preview_budget = if budget < 16_384 {
        (budget / 8).max(64)
    } else {
        (budget / 4).max(256)
    };
    let preview_len = bounded_preview_len(&output.values, limits, preview_budget);
    let preview = preview_values_json(&output.values, preview_len);

    // Reserve conservative overhead for summary + non-value details fields + wire framing.
    let summary_overhead = serialized_size_within(&preview, budget).unwrap_or(budget);
    let base_overhead = WIRE_ENVELOPE_HEADROOM_BYTES
        .saturating_add(summary_overhead)
        .saturating_add(2_048);
    let inline_fits = can_inline_values(
        &output.values,
        output.complex_values.as_deref(),
        base_overhead,
        limits,
    );

    let overflow_label = format!("overflow:{op_name}");
    let complex_label = derive_complex_label(store_as, op_name);
    let mut staged_values: Option<StagedResidentBuffer> = None;
    let mut staged_complex: Option<StagedResidentBuffer> = None;

    if inline_fits {
        if let Some(label) = store_as {
            staged_values = Some(resident_store.stage_alloc(
                caller,
                output.values.clone(),
                Some(label),
                limits,
            )?);
            if let Some(ref bins) = output.complex_values {
                staged_complex = Some(resident_store.stage_alloc_complex(
                    caller,
                    bins.clone(),
                    Some(complex_label.as_str()),
                    limits,
                )?);
            }
        }

        let stored_buffer: Option<ResidentBufferInfo> =
            staged_values.as_ref().map(StagedResidentBuffer::info);
        let complex_buffer: Option<ResidentBufferInfo> =
            staged_complex.as_ref().map(StagedResidentBuffer::info);
        let summary = json!({
            "op": op_name,
            "device": clean_device,
            "backend": output.backend,
            "result": preview,
            "stats": output.stats,
            "stored_buffer": stored_buffer,
            "complex_buffer": complex_buffer,
            "steps_executed": output.steps_executed,
            "elapsed_micros": elapsed_micros,
        });
        let details = json!({
            "op": op_name,
            "device": clean_device,
            "backend": output.backend,
            "values": output.values,
            "complex_values": output.complex_values,
            "stats": output.stats,
            "stored_buffer": stored_buffer,
            "complex_buffer": complex_buffer,
            "steps_executed": output.steps_executed,
            "elapsed_micros": elapsed_micros,
        });
        if let Ok(tool_out) = build_validated_tool_output(&summary, details, limits) {
            commit_staged_pair(staged_values, staged_complex)?;
            return Ok(tool_out);
        }
    }

    // Spill oversized output to session-fenced resident handles by moving `output.values` and any
    // `output.complex_values` without extra multi-MiB clones, returning bounded previews plus
    // typed resident handles so every scalar and complex bin is losslessly recoverable.
    let total_elements = output.values.len();
    let complex_preview_budget = if budget < 16_384 {
        (budget / 16).max(64)
    } else {
        (preview_budget / 2).max(128)
    };
    let complex_preview = output.complex_values.as_deref().map(|bins| {
        let max_bins =
            bounded_complex_preview_len(bins, preview_len.min(64), complex_preview_budget);
        preview_complex_json(bins, max_bins)
    });
    if staged_values.is_none() {
        let label = store_as.or(Some(overflow_label.as_str()));
        staged_values = Some(resident_store.stage_alloc(caller, output.values, label, limits)?);
    }
    if staged_complex.is_none() {
        if let Some(bins) = output.complex_values {
            staged_complex = Some(resident_store.stage_alloc_complex(
                caller,
                bins,
                Some(complex_label.as_str()),
                limits,
            )?);
        }
    }
    let stored_buffer: Option<ResidentBufferInfo> =
        staged_values.as_ref().map(StagedResidentBuffer::info);
    let complex_buffer: Option<ResidentBufferInfo> =
        staged_complex.as_ref().map(StagedResidentBuffer::info);
    let summary = json!({
        "op": op_name,
        "device": clean_device,
        "backend": output.backend,
        "result": preview,
        "values_omitted": true,
        "complex_values_omitted": has_complex,
        "total_elements": total_elements,
        "stats": output.stats,
        "stored_buffer": stored_buffer,
        "output_buffer": stored_buffer,
        "complex_buffer": complex_buffer,
        "steps_executed": output.steps_executed,
        "elapsed_micros": elapsed_micros,
    });
    let details = json!({
        "op": op_name,
        "device": clean_device,
        "backend": output.backend,
        "result": preview,
        "values_omitted": true,
        "complex_values_omitted": has_complex,
        "total_elements": total_elements,
        "complex_preview": complex_preview,
        "stats": output.stats,
        "stored_buffer": stored_buffer,
        "output_buffer": stored_buffer,
        "complex_buffer": complex_buffer,
        "steps_executed": output.steps_executed,
        "elapsed_micros": elapsed_micros,
    });
    let tool_out = build_validated_tool_output(&summary, details, limits)?;
    commit_staged_pair(staged_values, staged_complex)?;
    Ok(tool_out)
}

/// Finalize a [`KernelOpOutput`] into a wire-bounded [`ToolOutput`], committing `store_as` or
/// overflow resident storage ONLY AFTER wire-frame validation succeeds.
pub(crate) fn finalize_kernel_response(
    output: KernelOpOutput,
    plan: &KernelExecutionPlan,
    elapsed_micros: u64,
    caller: SessionId,
    store_as: Option<&str>,
    resident_store: &Arc<ResidentBufferStore>,
    limits: &ComputeLimits,
) -> Result<ToolOutput, GpuError> {
    let clean_device = sanitize_terminal_text(&output.device_name);
    let budget = effective_response_budget(limits);
    let preview_budget = (budget / 4).max(256);
    let preview_len = bounded_preview_len(&output.values, limits, preview_budget);
    let preview = preview_values_json(&output.values, preview_len);

    let plan_bytes = serialized_size_within(plan, budget).unwrap_or(budget);
    let preview_bytes = serialized_size_within(&preview, budget).unwrap_or(budget);
    let base_overhead = WIRE_ENVELOPE_HEADROOM_BYTES
        .saturating_add(plan_bytes.saturating_mul(2))
        .saturating_add(preview_bytes)
        .saturating_add(2_048);
    let inline_fits = can_inline_values(&output.values, None, base_overhead, limits);

    let mut staged: Option<StagedResidentBuffer> = if inline_fits {
        match store_as {
            Some(label) => Some(resident_store.stage_alloc(
                caller,
                output.values.clone(),
                Some(label),
                limits,
            )?),
            None => None,
        }
    } else {
        None
    };

    if inline_fits {
        let stored_buffer: Option<ResidentBufferInfo> =
            staged.as_ref().map(StagedResidentBuffer::info);
        let summary = json!({
            "device": clean_device,
            "backend": output.backend,
            "result": preview,
            "plan": plan,
            "stored_buffer": stored_buffer,
            "steps_executed": output.steps_executed,
            "elapsed_micros": elapsed_micros,
        });
        let details = json!({
            "device": clean_device,
            "backend": output.backend,
            "values": output.values,
            "plan": plan,
            "stored_buffer": stored_buffer,
            "steps_executed": output.steps_executed,
            "elapsed_micros": elapsed_micros,
        });
        if let Ok(tool_out) = build_validated_tool_output(&summary, details, limits) {
            if let Some(reservation) = staged {
                let _committed = reservation.commit()?;
            }
            return Ok(tool_out);
        }
    }

    let total_elements = output.values.len();
    if staged.is_none() {
        let label = store_as.or(Some("overflow:gpu_kernel"));
        staged = Some(resident_store.stage_alloc(caller, output.values, label, limits)?);
    }
    let stored_buffer: Option<ResidentBufferInfo> = staged.as_ref().map(StagedResidentBuffer::info);
    let summary = json!({
        "device": clean_device,
        "backend": output.backend,
        "result": preview,
        "values_omitted": true,
        "total_elements": total_elements,
        "plan": plan,
        "stored_buffer": stored_buffer,
        "output_buffer": stored_buffer,
        "steps_executed": output.steps_executed,
        "elapsed_micros": elapsed_micros,
    });
    let details = json!({
        "device": clean_device,
        "backend": output.backend,
        "result": preview,
        "values_omitted": true,
        "total_elements": total_elements,
        "plan": plan,
        "stored_buffer": stored_buffer,
        "output_buffer": stored_buffer,
        "steps_executed": output.steps_executed,
        "elapsed_micros": elapsed_micros,
    });
    let tool_out = build_validated_tool_output(&summary, details, limits)?;
    if let Some(reservation) = staged {
        let _committed = reservation.commit()?;
    }
    Ok(tool_out)
}

/// Read and format a wire-bounded (optionally paginated) typed resident buffer response supporting
/// both `f32` and `complex_f32` resident buffers.
pub(crate) fn build_resident_read_response(
    resident_store: &ResidentBufferStore,
    caller: SessionId,
    buffer_id: &str,
    offset: usize,
    explicit_limit: Option<usize>,
    limits: &ComputeLimits,
) -> Result<ToolOutput, GpuError> {
    if explicit_limit == Some(0) {
        return Err(GpuError::InvalidArgument(
            "`resident_read` `limit` must be >= 1".to_owned(),
        ));
    }

    let budget = effective_response_budget(limits);
    let slice_limit = TypedSliceLimit {
        explicit_limit,
        max_f32_elements: MAX_INLINE_F32_ELEMENTS,
        max_complex_elements: MAX_INLINE_COMPLEX_ELEMENTS,
        budget_bytes: budget,
    };
    let (info, data) = resident_store.read_typed_slice(caller, buffer_id, offset, &slice_limit)?;

    match data {
        ResidentSliceData::F32(values) => {
            build_f32_resident_read_response(&info, values, offset, explicit_limit, budget, limits)
        }
        ResidentSliceData::ComplexF32(bins) => build_complex_resident_read_response(
            &info,
            bins,
            offset,
            explicit_limit,
            budget,
            limits,
        ),
    }
}

fn build_f32_resident_read_response(
    info: &ResidentBufferInfo,
    mut values: Vec<f32>,
    offset: usize,
    explicit_limit: Option<usize>,
    budget: usize,
    limits: &ComputeLimits,
) -> Result<ToolOutput, GpuError> {
    if explicit_limit.is_none() {
        let page_budget = (budget / 2).max(512);
        let page_len = bounded_page_len(&values, page_budget);
        values.truncate(page_len);
    }
    if offset < info.elements && values.is_empty() {
        return Err(GpuError::LimitExceeded(format!(
            "`resident_read` could not fit even 1 `f32` element within response budget ({budget} bytes)"
        )));
    }

    let returned = values.len();
    let end = offset.saturating_add(returned);
    let truncated = end < info.elements;
    let next_offset = truncated.then_some(end);

    let preview_budget = (budget / 4).max(256);
    let preview_len = bounded_preview_len(&values, limits, preview_budget);
    let preview = preview_values_json(&values, preview_len);

    let summary = json!({
        "op": "resident_read",
        "buffer": info,
        "kind": info.kind,
        "offset": offset,
        "returned_elements": returned,
        "total_elements": info.elements,
        "truncated": truncated,
        "next_offset": next_offset,
        "result": preview,
    });
    let details = json!({
        "op": "resident_read",
        "buffer": info,
        "kind": info.kind,
        "offset": offset,
        "returned_elements": returned,
        "total_elements": info.elements,
        "truncated": truncated,
        "next_offset": next_offset,
        "values": values,
    });
    match build_validated_tool_output(&summary, details, limits) {
        Ok(out) => Ok(out),
        Err(err) if explicit_limit.is_some() => Err(err),
        Err(_) => {
            let safe_len = bounded_page_len(&values, budget / 4);
            values.truncate(safe_len);
            if offset < info.elements && values.is_empty() {
                return Err(GpuError::LimitExceeded(format!(
                    "`resident_read` could not fit even 1 `f32` element within response budget ({budget} bytes)"
                )));
            }
            let new_end = offset.saturating_add(values.len());
            let new_truncated = new_end < info.elements;
            let new_next = new_truncated.then_some(new_end);
            let small_preview_len = bounded_preview_len(&values, limits, (budget / 8).max(128));
            let small_preview = preview_values_json(&values, small_preview_len);
            let shrunk_summary = json!({
                "op": "resident_read",
                "buffer": info,
                "kind": info.kind,
                "offset": offset,
                "returned_elements": values.len(),
                "total_elements": info.elements,
                "truncated": new_truncated,
                "next_offset": new_next,
                "result": small_preview,
            });
            let shrunk_details = json!({
                "op": "resident_read",
                "buffer": info,
                "kind": info.kind,
                "offset": offset,
                "returned_elements": values.len(),
                "total_elements": info.elements,
                "truncated": new_truncated,
                "next_offset": new_next,
                "values": values,
            });
            build_validated_tool_output(&shrunk_summary, shrunk_details, limits)
        }
    }
}

fn build_complex_resident_read_response(
    info: &ResidentBufferInfo,
    mut bins: Vec<ComplexF32>,
    offset: usize,
    explicit_limit: Option<usize>,
    budget: usize,
    limits: &ComputeLimits,
) -> Result<ToolOutput, GpuError> {
    if explicit_limit.is_none() {
        let page_budget = (budget / 2).max(512);
        let page_len = bounded_complex_page_len(&bins, page_budget);
        bins.truncate(page_len);
    }
    if offset < info.elements && bins.is_empty() {
        return Err(GpuError::LimitExceeded(format!(
            "`resident_read` could not fit even 1 `complex_f32` bin within response budget ({budget} bytes)"
        )));
    }

    let returned = bins.len();
    let end = offset.saturating_add(returned);
    let truncated = end < info.elements;
    let next_offset = truncated.then_some(end);

    let preview_cap = limits.max_output_preview_elements.min(64);
    let preview_budget = (budget / 4).max(256);
    let preview_len = bounded_complex_preview_len(&bins, preview_cap, preview_budget);
    let preview = preview_complex_json(&bins, preview_len);

    let summary = json!({
        "op": "resident_read",
        "buffer": info,
        "kind": info.kind,
        "offset": offset,
        "returned_elements": returned,
        "total_elements": info.elements,
        "truncated": truncated,
        "next_offset": next_offset,
        "result": preview,
    });
    let details = json!({
        "op": "resident_read",
        "buffer": info,
        "kind": info.kind,
        "offset": offset,
        "returned_elements": returned,
        "total_elements": info.elements,
        "truncated": truncated,
        "next_offset": next_offset,
        "complex_values": bins,
    });
    match build_validated_tool_output(&summary, details, limits) {
        Ok(out) => Ok(out),
        Err(err) if explicit_limit.is_some() => Err(err),
        Err(_) => {
            let safe_len = bounded_complex_page_len(&bins, budget / 4);
            bins.truncate(safe_len);
            if offset < info.elements && bins.is_empty() {
                return Err(GpuError::LimitExceeded(format!(
                    "`resident_read` could not fit even 1 `complex_f32` bin within response budget ({budget} bytes)"
                )));
            }
            let new_end = offset.saturating_add(bins.len());
            let new_truncated = new_end < info.elements;
            let new_next = new_truncated.then_some(new_end);
            let small_preview_len =
                bounded_complex_preview_len(&bins, preview_cap, (budget / 8).max(128));
            let small_preview = preview_complex_json(&bins, small_preview_len);
            let shrunk_summary = json!({
                "op": "resident_read",
                "buffer": info,
                "kind": info.kind,
                "offset": offset,
                "returned_elements": bins.len(),
                "total_elements": info.elements,
                "truncated": new_truncated,
                "next_offset": new_next,
                "result": small_preview,
            });
            let shrunk_details = json!({
                "op": "resident_read",
                "buffer": info,
                "kind": info.kind,
                "offset": offset,
                "returned_elements": bins.len(),
                "total_elements": info.elements,
                "truncated": new_truncated,
                "next_offset": new_next,
                "complex_values": bins,
            });
            build_validated_tool_output(&shrunk_summary, shrunk_details, limits)
        }
    }
}
