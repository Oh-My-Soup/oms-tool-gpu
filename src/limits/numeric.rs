//! Safe finite floating-point narrowing, exact bounded integer-to-`f32` conversion, and slice
//! finiteness guards.

use crate::{error::GpuError, types::ComplexF32};

/// Narrow a finite `f64` to a finite `f32` using exact IEEE-754 round-to-nearest-ties-to-even
/// semantics, failing closed on `NaN`, `+Inf`, `-Inf`, or overflow beyond `f32::MAX`.
pub fn narrow_f64_to_finite_f32(raw: f64, context: &str) -> Result<f32, GpuError> {
    if !raw.is_finite() {
        return Err(GpuError::NonFiniteValue(format!(
            "{context} produced non-finite f64 value"
        )));
    }
    let bits = raw.to_bits();
    let sign_bit = u32::try_from(bits >> 63).unwrap_or(0) << 31;
    let exp64 = (bits >> 52) & 0x7FF;
    let frac64 = bits & 0x000F_FFFF_FFFF_FFFF;

    // Zero or binary64 subnormal (< 2^-1022) always rounds to signed zero in binary32.
    if exp64 == 0 {
        return Ok(f32::from_bits(sign_bit));
    }

    let exp_i32 = i32::try_from(exp64)
        .map_err(|_| GpuError::NonFiniteValue(format!("{context} exponent overflow")))?;
    let unbiased = exp_i32
        .checked_sub(1023)
        .ok_or_else(|| GpuError::NonFiniteValue(format!("{context} exponent underflow")))?;

    if unbiased > 127 {
        return Err(GpuError::NonFiniteValue(format!(
            "{context} overflowed finite f32 range"
        )));
    }

    if unbiased >= -126 {
        let biased_i32 = unbiased
            .checked_add(127)
            .ok_or_else(|| GpuError::NonFiniteValue(format!("{context} bias overflow")))?;
        let exp32 = u32::try_from(biased_i32)
            .map_err(|_| GpuError::NonFiniteValue(format!("{context} biased exponent invalid")))?;
        let mant = u32::try_from(frac64 >> 29)
            .map_err(|_| GpuError::NonFiniteValue(format!("{context} mantissa overflow")))?;
        let rem = frac64 & 0x1FFF_FFFF;
        let round_up = rem > 0x1000_0000 || (rem == 0x1000_0000 && (mant & 1) == 1);
        let combined = (exp32 << 23)
            .checked_add(mant)
            .and_then(|val| val.checked_add(u32::from(round_up)))
            .ok_or_else(|| {
                GpuError::NonFiniteValue(format!("{context} overflowed finite f32 range"))
            })?;
        if (combined >> 23) >= 255 {
            return Err(GpuError::NonFiniteValue(format!(
                "{context} overflowed finite f32 range"
            )));
        }
        return Ok(f32::from_bits(sign_bit | combined));
    }

    if unbiased >= -150 {
        let sig = (1_u64 << 52) | frac64;
        let sub_shift_i32 = (-126_i32)
            .checked_sub(unbiased)
            .ok_or_else(|| GpuError::NonFiniteValue(format!("{context} subnormal shift error")))?;
        let sub_shift = u32::try_from(sub_shift_i32)
            .map_err(|_| GpuError::NonFiniteValue(format!("{context} subnormal shift invalid")))?;
        let shift = sub_shift
            .checked_add(29)
            .ok_or_else(|| GpuError::NonFiniteValue(format!("{context} shift overflow")))?;
        let half_shift = shift
            .checked_sub(1)
            .ok_or_else(|| GpuError::NonFiniteValue(format!("{context} half shift underflow")))?;
        let mant = u32::try_from(sig >> shift)
            .map_err(|_| GpuError::NonFiniteValue(format!("{context} subnormal mantissa error")))?;
        let half = 1_u64 << half_shift;
        let mask = (1_u64 << shift)
            .checked_sub(1)
            .ok_or_else(|| GpuError::NonFiniteValue(format!("{context} mask underflow")))?;
        let rem = sig & mask;
        let round_up = rem > half || (rem == half && (mant & 1) == 1);
        let rounded = mant
            .checked_add(u32::from(round_up))
            .ok_or_else(|| GpuError::NonFiniteValue(format!("{context} subnormal carry error")))?;
        return Ok(f32::from_bits(sign_bit | rounded));
    }

    Ok(f32::from_bits(sign_bit))
}

/// Convert a bounded `usize` (at most `2^24`, exact in IEEE-754 `f32`) into `f32` without
/// precision loss.
pub fn exact_usize_to_f32(value: usize, context: &str) -> Result<f32, GpuError> {
    let as_u32 = u32::try_from(value)
        .map_err(|_| GpuError::LimitExceeded(format!("{context} ({value}) exceeds u32")))?;
    if as_u32 > 16_777_216 {
        return Err(GpuError::LimitExceeded(format!(
            "{context} ({as_u32}) exceeds exact f32 integer range"
        )));
    }
    let high = u16::try_from(as_u32 >> 16)
        .map_err(|_| GpuError::LimitExceeded(format!("{context} high bits overflow u16")))?;
    let low = u16::try_from(as_u32 & 0xFFFF)
        .map_err(|_| GpuError::LimitExceeded(format!("{context} low bits overflow u16")))?;
    Ok(f32::from(high) * 65_536.0 + f32::from(low))
}

/// Verify that every element in `values` is a finite `f32`, failing closed on the first `NaN` or
/// infinity.
pub fn assert_all_finite(values: &[f32], field_name: &str) -> Result<(), GpuError> {
    assert_all_finite_with_check(values, field_name, usize::MAX, || Ok(()))
}

/// Verify that every [`ComplexF32`] bin in `bins` has finite `re` and `im` components, failing
/// closed on the first `NaN` or infinity.
pub fn assert_all_complex_finite(bins: &[ComplexF32], field_name: &str) -> Result<(), GpuError> {
    for (idx, bin) in bins.iter().enumerate() {
        if !bin.re.is_finite() || !bin.im.is_finite() {
            return Err(GpuError::NonFiniteValue(format!(
                "`{field_name}` contains non-finite complex value at index {idx}"
            )));
        }
    }
    Ok(())
}

/// Verify that every element in `values` is a finite `f32`, invoking `on_stride` every `stride`
/// elements (and before index `0`) for cooperative cancellation and deadline checks.
pub(crate) fn assert_all_finite_with_check<F>(
    values: &[f32],
    field_name: &str,
    stride: usize,
    mut on_stride: F,
) -> Result<(), GpuError>
where
    F: FnMut() -> Result<(), GpuError>,
{
    let effective_stride = stride.max(1);
    for (idx, val) in values.iter().enumerate() {
        if idx.checked_rem(effective_stride) == Some(0) {
            on_stride()?;
        }
        if !val.is_finite() {
            return Err(GpuError::NonFiniteValue(format!(
                "`{field_name}` contains non-finite f32 value at index {idx}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "test oracle compares bit-exact converter against hardware f64 as f32"
    )]
    fn narrow_f64_to_finite_f32_matches_ieee754_rounding_bit_for_bit() {
        let samples = [
            0.0_f64,
            -0.0_f64,
            1.0,
            -1.0,
            0.5,
            0.1,
            std::f64::consts::PI,
            -std::f64::consts::E,
            f64::from(f32::MAX),
            f64::from(f32::MIN),
            f64::from(f32::MIN_POSITIVE),
            -f64::from(f32::MIN_POSITIVE),
            1.0 + 2.0_f64.powi(-24),
            1.0 + 2.0_f64.powi(-23) + 2.0_f64.powi(-24),
            2.0_f64.powi(-126) - 2.0_f64.powi(-150),
            2.0_f64.powi(-126) - 2.0_f64.powi(-151),
            2.0_f64.powi(-149),
            2.0_f64.powi(-150),
            2.0_f64.powi(-150) * (1.0 + 2.0_f64.powi(-52)),
            -2.0_f64.powi(-150) * (1.0 + 2.0_f64.powi(-52)),
            2.0_f64.powi(-200),
            -2.0_f64.powi(-200),
            f64::MIN_POSITIVE,
            f64::from(f32::MAX) + 2.0_f64.powi(103) - 2.0_f64.powi(80),
        ];

        for sample in samples {
            let expected = sample as f32;
            let actual = narrow_f64_to_finite_f32(sample, "test").unwrap();
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "bit mismatch for {sample:?}: actual={actual:?} expected={expected:?}"
            );
        }

        for bad in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1e40_f64,
            -1e40_f64,
            f64::from(f32::MAX) + 2.0_f64.powi(103),
            -(f64::from(f32::MAX) + 2.0_f64.powi(103)),
        ] {
            assert!(
                matches!(
                    narrow_f64_to_finite_f32(bad, "test"),
                    Err(GpuError::NonFiniteValue(_))
                ),
                "expected NonFiniteValue for {bad:?}"
            );
        }
    }
}
