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
}
