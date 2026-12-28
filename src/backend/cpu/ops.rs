//! Matrix multiplication, 1D convolution, radix-2 FFT, and expression evaluation kernels for
//! [`super::SafeCpuComputeBackend`].

use super::{CANCEL_CHECK_STRIDE, CpuExecContext, SAFE_CPU_DEVICE_NAME, cpu_output};
use crate::{
    backend::ComputeOpOutput,
    error::GpuError,
    expression::{CompiledExpression, ElementEvalContext},
    limits::{assert_all_finite_with_check, narrow_f64_to_finite_f32},
    types::{ComplexF32, ComputeBackendKind, ConvPadding, FftDirection},
};

pub(super) fn execute_matmul(
    lhs: &[f32],
    rhs: &[f32],
    dims: (usize, usize, usize),
    exec_ctx: CpuExecContext<'_>,
) -> Result<ComputeOpOutput, GpuError> {
    let (rows, inner, cols) = dims;
    let shape = exec_ctx
        .limits
        .checked_matmul_shape(rows, inner, cols, lhs.len(), rhs.len())?;
    assert_all_finite_with_check(lhs, "a", CANCEL_CHECK_STRIDE, || exec_ctx.check_budget())?;
    assert_all_finite_with_check(rhs, "b", CANCEL_CHECK_STRIDE, || exec_ctx.check_budget())?;

    let mut out = Vec::with_capacity(shape.output_len);
    let mut ops_since_check: usize = 0;
    for row_idx in 0..shape.rows {
        let row_offset = row_idx
            .checked_mul(shape.inner)
            .ok_or_else(|| GpuError::LimitExceeded("matmul row offset overflow".to_owned()))?;
        for col_idx in 0..shape.cols {
            let mut acc = 0.0_f64;
            for k_idx in 0..shape.inner {
                ops_since_check = ops_since_check.saturating_add(1);
                if ops_since_check >= CANCEL_CHECK_STRIDE {
                    exec_ctx.check_budget()?;
                    ops_since_check = 0;
                }
                let lhs_idx = row_offset.checked_add(k_idx).ok_or_else(|| {
                    GpuError::LimitExceeded("matmul lhs index overflow".to_owned())
                })?;
                let rhs_idx = k_idx
                    .checked_mul(shape.cols)
                    .and_then(|prod| prod.checked_add(col_idx))
                    .ok_or_else(|| {
                        GpuError::LimitExceeded("matmul rhs index overflow".to_owned())
                    })?;
                let lv = lhs.get(lhs_idx).copied().ok_or_else(|| {
                    GpuError::InvalidArgument("matmul lhs index out of bounds".to_owned())
                })?;
                let rv = rhs.get(rhs_idx).copied().ok_or_else(|| {
                    GpuError::InvalidArgument("matmul rhs index out of bounds".to_owned())
                })?;
                acc += f64::from(lv) * f64::from(rv);
            }
            out.push(narrow_f64_to_finite_f32(acc, "matmul")?);
        }
    }

    Ok(cpu_output(out, shape.mac_count))
}

pub(super) fn execute_conv1d(
    signal: &[f32],
    kernel: &[f32],
    stride: usize,
    padding: ConvPadding,
    exec_ctx: CpuExecContext<'_>,
) -> Result<ComputeOpOutput, GpuError> {
    let klen = kernel.len();
    let (pad_left, pad_right) = match padding {
        ConvPadding::Valid => (0, 0),
        ConvPadding::Same => {
            let total_pad = klen.saturating_sub(1);
            let left = total_pad.checked_div(2).unwrap_or(0);
            let right = total_pad.saturating_sub(left);
            (left, right)
        }
        ConvPadding::Full => {
            let edge = klen.saturating_sub(1);
            (edge, edge)
        }
    };

    let shape =
        exec_ctx
            .limits
            .checked_conv1d_shape(signal.len(), klen, stride, pad_left, pad_right)?;
    assert_all_finite_with_check(signal, "a", CANCEL_CHECK_STRIDE, || exec_ctx.check_budget())?;
    assert_all_finite_with_check(kernel, "b", CANCEL_CHECK_STRIDE, || exec_ctx.check_budget())?;

    let mut out = Vec::with_capacity(shape.output_len);
    let mut ops_since_check: usize = 0;
    for out_idx in 0..shape.output_len {
        let base_pos = out_idx
            .checked_mul(shape.stride)
            .ok_or_else(|| GpuError::LimitExceeded("conv1d position overflow".to_owned()))?;
        let mut acc = 0.0_f64;
        for tap_idx in 0..klen {
            ops_since_check = ops_since_check.saturating_add(1);
            if ops_since_check >= CANCEL_CHECK_STRIDE {
                exec_ctx.check_budget()?;
                ops_since_check = 0;
            }
            let padded_idx = base_pos.checked_add(tap_idx).ok_or_else(|| {
                GpuError::LimitExceeded("conv1d tap position overflow".to_owned())
            })?;
            if let Some(sig_idx) = padded_idx.checked_sub(shape.pad_left) {
                if let Some(&sig_val) = signal.get(sig_idx) {
                    // Standard discrete convolution flips the kernel (`kernel[klen - 1 - tap_idx]`).
                    let flipped_idx = klen.saturating_sub(1).saturating_sub(tap_idx);
                    let kern_val = kernel.get(flipped_idx).copied().unwrap_or(0.0);
                    acc += f64::from(sig_val) * f64::from(kern_val);
                }
            }
        }
        out.push(narrow_f64_to_finite_f32(acc, "conv1d")?);
    }

    Ok(cpu_output(out, shape.op_count))
}

pub(super) fn execute_fft(
    real: &[f32],
    imag_opt: Option<&[f32]>,
    direction: FftDirection,
    exec_ctx: CpuExecContext<'_>,
) -> Result<ComputeOpOutput, GpuError> {
    let estimated_ops = exec_ctx.limits.checked_fft_len(real.len())?;
    assert_all_finite_with_check(real, "a", CANCEL_CHECK_STRIDE, || exec_ctx.check_budget())?;
    if let Some(imag) = imag_opt {
        if imag.len() != real.len() {
            return Err(GpuError::InvalidArgument(format!(
                "fft imaginary vector length ({}) must match real vector length ({})",
                imag.len(),
                real.len()
            )));
        }
        assert_all_finite_with_check(imag, "b", CANCEL_CHECK_STRIDE, || exec_ctx.check_budget())?;
    }

    let len = real.len();
    let mut bins: Vec<(f64, f64)> = Vec::with_capacity(len);
    for (idx, &re_val) in real.iter().enumerate() {
        if idx.checked_rem(CANCEL_CHECK_STRIDE) == Some(0) {
            exec_ctx.check_budget()?;
        }
        let im_val = imag_opt
            .and_then(|slice| slice.get(idx).copied())
            .unwrap_or(0.0);
        bins.push((f64::from(re_val), f64::from(im_val)));
    }

    let log_len = len.trailing_zeros();
    if log_len > 0 {
        let shift = usize::BITS.saturating_sub(log_len);
        for idx in 0..len {
            if idx.checked_rem(CANCEL_CHECK_STRIDE) == Some(0) {
                exec_ctx.check_budget()?;
            }
            let rev = idx.reverse_bits() >> shift;
            if idx < rev && rev < len {
                bins.swap(idx, rev);
            }
        }
    }

    let sign = match direction {
        FftDirection::Forward => -1.0_f64,
        FftDirection::Inverse => 1.0_f64,
    };

    let mut stage_size: usize = 2;
    let mut ops_since_check: usize = 0;
    while stage_size <= len {
        exec_ctx.check_budget()?;
        let half = stage_size >> 1;
        let stage_u32 = u32::try_from(stage_size)
            .map_err(|_| GpuError::LimitExceeded("fft stage size exceeds u32".to_owned()))?;
        let angle_step = sign * std::f64::consts::TAU / f64::from(stage_u32);

        let mut block_start: usize = 0;
        while block_start < len {
            for offset in 0..half {
                ops_since_check = ops_since_check.saturating_add(1);
                if ops_since_check >= CANCEL_CHECK_STRIDE {
                    exec_ctx.check_budget()?;
                    ops_since_check = 0;
                }
                let offset_u32 = u32::try_from(offset).map_err(|_| {
                    GpuError::LimitExceeded("fft butterfly offset exceeds u32".to_owned())
                })?;
                let angle = angle_step * f64::from(offset_u32);
                let (tw_im, tw_re) = angle.sin_cos();

                let even_idx = block_start
                    .checked_add(offset)
                    .ok_or_else(|| GpuError::LimitExceeded("fft index overflow".to_owned()))?;
                let odd_idx = even_idx
                    .checked_add(half)
                    .ok_or_else(|| GpuError::LimitExceeded("fft odd index overflow".to_owned()))?;

                let (even_re, even_im) = bins.get(even_idx).copied().ok_or_else(|| {
                    GpuError::InvalidArgument("fft even index out of range".to_owned())
                })?;
                let (odd_re, odd_im) = bins.get(odd_idx).copied().ok_or_else(|| {
                    GpuError::InvalidArgument("fft odd index out of range".to_owned())
                })?;

                let prod_re = tw_re * odd_re - tw_im * odd_im;
                let prod_im = tw_re * odd_im + tw_im * odd_re;

                if let Some(slot) = bins.get_mut(even_idx) {
                    *slot = (even_re + prod_re, even_im + prod_im);
                }
                if let Some(slot) = bins.get_mut(odd_idx) {
                    *slot = (even_re - prod_re, even_im - prod_im);
                }
            }
            block_start = block_start
                .checked_add(stage_size)
                .ok_or_else(|| GpuError::LimitExceeded("fft block cursor overflow".to_owned()))?;
        }

        stage_size = stage_size
            .checked_mul(2)
            .ok_or_else(|| GpuError::LimitExceeded("fft stage size overflow".to_owned()))?;
    }

    let scale = match direction {
        FftDirection::Forward => 1.0_f64,
        FftDirection::Inverse => {
            let len_u32 = u32::try_from(len)
                .map_err(|_| GpuError::LimitExceeded("fft length exceeds u32".to_owned()))?;
            1.0_f64 / f64::from(len_u32)
        }
    };

    let mut complex_values = Vec::with_capacity(len);
    let mut magnitudes = Vec::with_capacity(len);
    for (idx, (re_raw, im_raw)) in bins.into_iter().enumerate() {
        if idx.checked_rem(CANCEL_CHECK_STRIDE) == Some(0) {
            exec_ctx.check_budget()?;
        }
        let re_scaled = re_raw * scale;
        let im_scaled = im_raw * scale;
        let re = narrow_f64_to_finite_f32(re_scaled, "fft.re")?;
        let im = narrow_f64_to_finite_f32(im_scaled, "fft.im")?;
        let mag = narrow_f64_to_finite_f32(re_scaled.hypot(im_scaled), "fft.magnitude")?;
        complex_values.push(ComplexF32 { re, im });
        magnitudes.push(mag);
    }

    Ok(ComputeOpOutput {
        device_name: SAFE_CPU_DEVICE_NAME.to_owned(),
        backend: ComputeBackendKind::SafeCpu,
        values: magnitudes,
        complex_values: Some(complex_values),
        stats: None,
        steps_executed: estimated_ops,
    })
}

pub(super) fn execute_eval(
    expression: &str,
    lhs: &[f32],
    rhs_opt: Option<&[f32]>,
    exec_ctx: CpuExecContext<'_>,
) -> Result<ComputeOpOutput, GpuError> {
    let _lhs_bytes = exec_ctx.limits.checked_element_bytes(lhs.len())?;
    assert_all_finite_with_check(lhs, "a", CANCEL_CHECK_STRIDE, || exec_ctx.check_budget())?;
    if let Some(rhs) = rhs_opt {
        let _rhs_bytes = exec_ctx.limits.checked_element_bytes(rhs.len())?;
        if rhs.len() != lhs.len() {
            return Err(GpuError::InvalidArgument(format!(
                "eval requires `b.len()` ({}) to match `a.len()` ({})",
                rhs.len(),
                lhs.len()
            )));
        }
        assert_all_finite_with_check(rhs, "b", CANCEL_CHECK_STRIDE, || exec_ctx.check_budget())?;
    }

    let compiled = CompiledExpression::compile(expression, exec_ctx.limits)?;
    let len = lhs.len();
    let len_u64 = u64::try_from(len).unwrap_or(u64::MAX);
    let nodes_u64 = u64::try_from(compiled.node_count()).unwrap_or(1);
    let estimated_steps = len_u64
        .checked_mul(nodes_u64)
        .ok_or_else(|| GpuError::LimitExceeded("eval step budget overflows u64".to_owned()))?;
    if estimated_steps > exec_ctx.limits.max_step_budget {
        return Err(GpuError::LimitExceeded(format!(
            "eval estimated steps ({estimated_steps}) exceed max_step_budget ({})",
            exec_ctx.limits.max_step_budget
        )));
    }

    let mut out = Vec::with_capacity(len);
    for (idx, &val_x) in lhs.iter().enumerate() {
        if idx.checked_rem(CANCEL_CHECK_STRIDE) == Some(0) {
            exec_ctx.check_budget()?;
        }
        let val_y = rhs_opt
            .and_then(|slice| slice.get(idx).copied())
            .unwrap_or(0.0);
        let eval_ctx = ElementEvalContext::from_indices(val_x, val_y, idx, len, 0)?;
        out.push(compiled.evaluate_element(eval_ctx)?);
    }

    Ok(cpu_output(out, estimated_steps))
}
