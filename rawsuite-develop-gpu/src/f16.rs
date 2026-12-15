/// Converts an IEEE-754 `f32` to IEEE-754 binary16 (`f16` bits as `u16`).
/// Clamps finite values outside `[-65504.0, 65504.0]` to avoid overflowing to `Inf`.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let clamped = if val.is_nan() {
        0.0
    } else {
        val.clamp(-65504.0, 65504.0)
    };
    let bits = clamped.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0 {
        return sign;
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF; // max finite f16
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp + 13);
        return sign | (m as u16);
    }

    let half_mant = (mant + 0x1000) >> 13;
    if half_mant >= 0x0400 {
        let e = (new_exp + 1) as u16;
        if e >= 31 {
            return sign | 0x7BFF;
        }
        return sign | (e << 10);
    }

    sign | ((new_exp as u16) << 10) | (half_mant as u16)
}

/// Converts a slice of `f32` values into packed `u16` (`f16` bits) for `Rgba16Float` upload.
pub fn f32_slice_to_f16_bytes(data: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(data.len() * 2);
    for &v in data {
        bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_known_values() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-2.0), 0xC000);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        // Large HDR value clamped cleanly to max finite f16 rather than Inf
        assert_eq!(f32_to_f16(100_000.0), 0x7BFF);
    }

    #[test]
    fn f16_negative_zero_and_sign() {
        assert_eq!(f32_to_f16(-0.0), 0x8000, "sign of zero is preserved");
        assert_eq!(f32_to_f16(-1.0), 0xBC00);
        assert_eq!(f32_to_f16(-65504.0), 0xFBFF);
    }

    #[test]
    fn f16_clamps_overflow_and_special_values() {
        assert_eq!(f32_to_f16(65_520.0), 0x7BFF);
        assert_eq!(f32_to_f16(1.0e30), 0x7BFF);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7BFF);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFBFF);
        assert_eq!(f32_to_f16(-1.0e30), 0xFBFF);
        assert_eq!(f32_to_f16(f32::NAN), 0x0000, "NaN maps to zero bits");
        assert_eq!(f32_to_f16(f32::MAX), 0x7BFF);
        assert_eq!(f32_to_f16(-f32::MAX), 0xFBFF);
    }

    #[test]
    fn f16_rounds_mantissa_half_up() {
        // 1 + 2^-11 is exactly half an f16 ULP above 1.0 -> rounds up.
        assert_eq!(f32_to_f16(1.000_488_3), 0x3C01);
        // Just below half an ULP rounds down.
        assert_eq!(f32_to_f16(1.000_2), 0x3C00);
        // 1 + 2^-10 is exactly one ULP.
        assert_eq!(f32_to_f16(1.000_976_6), 0x3C01);
        // Negative values round by magnitude (sign handled separately).
        assert_eq!(f32_to_f16(-1.000_488_3), 0xBC01);
    }

    #[test]
    fn f16_subnormals_and_smallest_values() {
        // Use exact powers of two: decimal approximations just below 2^-14
        // correctly round to the largest subnormal (0x03FF) instead.
        assert_eq!(f32_to_f16(2.0f32.powi(-14)), 0x0400, "2^-14 smallest normal");
        assert_eq!(f32_to_f16(2.0f32.powi(-15)), 0x0200, "2^-15 subnormal step");
        assert_eq!(f32_to_f16(2.0f32.powi(-24)), 0x0001, "2^-24 smallest subnormal");
        assert_eq!(f32_to_f16(2.0f32.powi(-25)), 0x0000, "2^-25 rounds to zero");
        assert_eq!(f32_to_f16(1.0e-8), 0x0000);
        assert_eq!(f32_to_f16(-2.0f32.powi(-24)), 0x8001);
    }

    #[test]
    fn f32_slice_to_f16_bytes_layout() {
        assert!(f32_slice_to_f16_bytes(&[]).is_empty());
        let bytes = f32_slice_to_f16_bytes(&[1.0, -2.0, 0.5]);
        assert_eq!(bytes, vec![0x00, 0x3C, 0x00, 0xC0, 0x00, 0x38]);
        // Length is always exactly 2 * n and matches per-element conversion.
        let values: Vec<f32> = (0..17).map(|i| i as f32 * 0.25 - 2.0).collect();
        let bytes = f32_slice_to_f16_bytes(&values);
        assert_eq!(bytes.len(), values.len() * 2);
        for (i, v) in values.iter().enumerate() {
            assert_eq!(
                u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]),
                f32_to_f16(*v),
                "element {i}"
            );
        }
    }

    #[test]
    fn f16_powers_of_two_sweep() {
        // Every power of two in the normal f16 range maps to exponent-only bits.
        for e in -14..=15 {
            let value = (2.0f32).powi(e);
            let bits = f32_to_f16(value);
            let expected_exp = (e + 15) as u16;
            assert_eq!(bits >> 10, expected_exp, "2^{e} = {value}");
            assert_eq!(bits & 0x3FF, 0, "2^{e} mantissa must be zero");
            assert_eq!(f32_to_f16(-value), bits | 0x8000, "negative 2^{e}");
        }
    }
}
