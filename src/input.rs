//! Pre-allocation JSON argument parsing and sanitized [`ToolOutput`] formatting helpers.

use oms_contracts::{ContentBlock, ToolOutput};
use oms_sdk::sanitize_terminal_text;
use serde_json::{Map, Value, json};

use crate::{
    error::GpuError,
    limits::{ComputeLimits, narrow_f64_to_finite_f32},
    types::{ComplexF32, DevicePreference},
};

/// Extract a JSON object map and reject any key not present in `allowed_keys` fail-closed.
pub(crate) fn expect_strict_object<'val>(
    arguments: &'val Value,
    tool_name: &str,
    allowed_keys: &[&str],
) -> Result<&'val Map<String, Value>, GpuError> {
    let obj = arguments.as_object().ok_or_else(|| {
        GpuError::InvalidArgument(format!("{tool_name} arguments must be a JSON object"))
    })?;
    for key in obj.keys() {
        if !allowed_keys.contains(&key.as_str()) {
            return Err(GpuError::InvalidArgument(format!(
                "{tool_name} received unsupported field `{}`",
                sanitize_terminal_text(key)
            )));
        }
    }
    Ok(obj)
}

/// Extract an optional [`DevicePreference`] field (`"auto"`, `"cpu"`, `"worker"`, `"vulkan"`, `"gpu"`).
pub(crate) fn extract_device_preference(
    obj: &Map<String, Value>,
) -> Result<DevicePreference, GpuError> {
    let Some(val) = obj.get("device") else {
        return Ok(DevicePreference::Auto);
    };
    if val.is_null() {
        return Ok(DevicePreference::Auto);
    }
    let raw = val.as_str().ok_or_else(|| {
        GpuError::InvalidArgument("`device` must be one of `auto`, `cpu`, or `worker`".to_owned())
    })?;
    match raw {
        "auto" => Ok(DevicePreference::Auto),
        "cpu" => Ok(DevicePreference::Cpu),
        "worker" | "vulkan" | "gpu" => Ok(DevicePreference::Worker),
        other => Err(GpuError::InvalidArgument(format!(
            "unknown `device` value `{}` (expected `auto`, `cpu`, or `worker`)",
            sanitize_terminal_text(other)
        ))),
    }
}

/// Extract an optional non-empty string field.
pub(crate) fn extract_optional_str<'val>(
    obj: &'val Map<String, Value>,
    field: &str,
) -> Result<Option<&'val str>, GpuError> {
    let Some(val) = obj.get(field) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let text = val
        .as_str()
        .ok_or_else(|| GpuError::InvalidArgument(format!("`{field}` must be a string")))?;
    Ok(Some(text))
}

/// Extract an optional `bool` field.
pub(crate) fn extract_optional_bool(
    obj: &Map<String, Value>,
    field: &str,
) -> Result<Option<bool>, GpuError> {
    let Some(val) = obj.get(field) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let flag = val
        .as_bool()
        .ok_or_else(|| GpuError::InvalidArgument(format!("`{field}` must be a boolean")))?;
    Ok(Some(flag))
}

/// Extract an optional unsigned `usize` integer field.
pub(crate) fn extract_optional_usize(
    obj: &Map<String, Value>,
    field: &str,
) -> Result<Option<usize>, GpuError> {
    let Some(val) = obj.get(field) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let raw = val.as_u64().ok_or_else(|| {
        GpuError::InvalidArgument(format!("`{field}` must be a non-negative integer"))
    })?;
    let converted = usize::try_from(raw)
        .map_err(|_| GpuError::LimitExceeded(format!("`{field}` ({raw}) exceeds usize")))?;
    Ok(Some(converted))
}

/// Extract an optional `u32` integer field.
pub(crate) fn extract_optional_u32(
    obj: &Map<String, Value>,
    field: &str,
) -> Result<Option<u32>, GpuError> {
    let Some(val) = obj.get(field) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let raw = val.as_u64().ok_or_else(|| {
        GpuError::InvalidArgument(format!("`{field}` must be a non-negative integer"))
    })?;
    let converted = u32::try_from(raw)
        .map_err(|_| GpuError::LimitExceeded(format!("`{field}` ({raw}) exceeds u32")))?;
    Ok(Some(converted))
}

/// Extract an optional `u64` integer field.
pub(crate) fn extract_optional_u64(
    obj: &Map<String, Value>,
    field: &str,
) -> Result<Option<u64>, GpuError> {
    let Some(val) = obj.get(field) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let raw = val.as_u64().ok_or_else(|| {
        GpuError::InvalidArgument(format!("`{field}` must be a non-negative integer"))
    })?;
    Ok(Some(raw))
}

/// Extract an optional `[u32; 3]` workgroup or local-size triplet.
pub(crate) fn extract_optional_u32_triplet(
    obj: &Map<String, Value>,
    field: &str,
) -> Result<Option<[u32; 3]>, GpuError> {
    let Some(val) = obj.get(field) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let items = val.as_array().ok_or_else(|| {
        GpuError::InvalidArgument(format!(
            "`{field}` must be a 3-element integer array [x, y, z]"
        ))
    })?;
    if items.len() != 3 {
        return Err(GpuError::InvalidArgument(format!(
            "`{field}` must have exactly 3 elements [x, y, z], got {}",
            items.len()
        )));
    }
    let mut triplet = [0_u32; 3];
    for (axis, (item, slot)) in items.iter().zip(triplet.iter_mut()).enumerate() {
        let raw = item.as_u64().ok_or_else(|| {
            GpuError::InvalidArgument(format!("`{field}[{axis}]` must be a non-negative integer"))
        })?;
        *slot = u32::try_from(raw).map_err(|_| {
            GpuError::LimitExceeded(format!("`{field}[{axis}]` ({raw}) exceeds u32"))
        })?;
    }
    Ok(Some(triplet))
}

/// Extract a bounded vector of finite `f32` numbers from JSON, checking `limits` BEFORE allocating
/// the output `Vec<f32>`.
pub(crate) fn extract_bounded_f32_vector(
    value: &Value,
    field: &str,
    limits: &ComputeLimits,
) -> Result<Vec<f32>, GpuError> {
    let items = value.as_array().ok_or_else(|| {
        GpuError::InvalidArgument(format!("`{field}` must be an array of finite numbers"))
    })?;
    if items.is_empty() {
        return Err(GpuError::InvalidArgument(format!(
            "`{field}` must contain at least 1 element"
        )));
    }
    let _bytes = limits.checked_element_bytes(items.len())?;

    let mut out = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let raw = item.as_f64().ok_or_else(|| {
            GpuError::InvalidArgument(format!(
                "`{field}` element {idx} must be a finite JSON number"
            ))
        })?;
        let val = narrow_f64_to_finite_f32(raw, &format!("`{field}`[{idx}]"))?;
        out.push(val);
    }
    Ok(out)
}

/// Extract a bounded vector of finite [`ComplexF32`] `{ re, im }` objects from JSON, checking
/// `limits` BEFORE allocating the output `Vec<ComplexF32>`.
pub(crate) fn extract_bounded_complex_vector(
    value: &Value,
    field: &str,
    limits: &ComputeLimits,
) -> Result<Vec<ComplexF32>, GpuError> {
    let items = value.as_array().ok_or_else(|| {
        GpuError::InvalidArgument(format!(
            "`{field}` must be an array of finite complex `{{re, im}}` objects"
        ))
    })?;
    if items.is_empty() {
        return Err(GpuError::InvalidArgument(format!(
            "`{field}` must contain at least 1 complex element"
        )));
    }
    let _bytes = limits.checked_complex_element_bytes(items.len())?;

    let mut out = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let obj = expect_strict_object(item, field, &["re", "im"])?;
        let re_raw = obj.get("re").and_then(Value::as_f64).ok_or_else(|| {
            GpuError::InvalidArgument(format!("`{field}`[{idx}].re must be a finite JSON number"))
        })?;
        let im_raw = obj.get("im").and_then(Value::as_f64).ok_or_else(|| {
            GpuError::InvalidArgument(format!("`{field}`[{idx}].im must be a finite JSON number"))
        })?;
        let re = narrow_f64_to_finite_f32(re_raw, &format!("`{field}`[{idx}].re"))?;
        let im = narrow_f64_to_finite_f32(im_raw, &format!("`{field}`[{idx}].im"))?;
        out.push(ComplexF32 { re, im });
    }
    Ok(out)
}

/// Build a sanitized [`ToolOutput`] carrying bounded preview text and structured `details_json`.
pub(crate) fn build_sanitized_tool_output(summary_json: &Value, details_json: Value) -> ToolOutput {
    let raw_text = serde_json::to_string(summary_json).unwrap_or_else(|_| "{}".to_owned());
    let clean_text = sanitize_terminal_text(&raw_text);
    ToolOutput {
        content_blocks: vec![ContentBlock::Text { text: clean_text }],
        details_json,
        is_error: false,
        artifacts: Vec::new(),
    }
}

/// Build a bounded inline summary payload for a vector result, truncating `preview` when `values`
/// exceeds `max_preview`.
pub(crate) fn preview_values_json(values: &[f32], max_preview: usize) -> Value {
    if values.len() <= max_preview {
        json!({
            "count": values.len(),
            "truncated": false,
            "values": values,
        })
    } else {
        let preview = values.get(..max_preview).unwrap_or(values);
        json!({
            "count": values.len(),
            "truncated": true,
            "preview": preview,
        })
    }
}
