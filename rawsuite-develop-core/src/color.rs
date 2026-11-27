use crate::params::{WhiteBalance, WorkingColorSpace};

/// Type alias for a 3x3 matrix stored row-major.
pub type Mat3 = [[f32; 3]; 3];

/// Row-major identity matrix.
pub const IDENTITY_MAT3: Mat3 = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
];

// ─── Rec. 2020 <-> CIE XYZ ──────────────────────────────────────────────

/// CIE XYZ -> linear Rec. 2020 (D65 white, 2 deg observer).
pub const XYZ_TO_LINEAR_REC2020: Mat3 = [
    [1.7166512, -0.3556708, -0.2533663],
    [-0.6666844, 1.6164812, 0.0157685],
    [0.0176399, -0.0427706, 0.9421031],
];

/// Linear Rec. 2020 -> CIE XYZ (D65 white).
pub const LINEAR_REC2020_TO_XYZ: Mat3 = [
    [0.6369580, 0.1446169, 0.1688810],
    [0.2627002, 0.6779981, 0.0593017],
    [0.0000000, 0.0280727, 1.0609851],
];

// ─── ACEScg (AP1, D65-adapted for consistent pipeline white) <-> CIE XYZ ──

/// CIE XYZ (D65) -> ACEScg (AP1 primaries, adapted to D65).
pub const XYZ_TO_ACESCG: Mat3 = [
    [1.6410234, -0.3248033, -0.2364247],
    [-0.6636629, 1.6153316, 0.0167563],
    [0.0117219, -0.0082844, 0.9883948],
];

/// ACEScg (AP1) -> CIE XYZ (D65).
pub const ACESCG_TO_XYZ: Mat3 = [
    [0.6624542, 0.1340042, 0.1561877],
    [0.2722287, 0.6740818, 0.0536895],
    [-0.0055746, 0.0040607, 1.0103391],
];

// ─── sRGB <-> CIE XYZ ───────────────────────────────────────────────────

/// CIE XYZ -> linear sRGB (D65 white).
pub const XYZ_TO_LINEAR_SRGB: Mat3 = [
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
];

/// Linear sRGB -> CIE XYZ (D65 white).
pub const LINEAR_SRGB_TO_XYZ: Mat3 = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
];

// ─── CAT16 (CIE 2016 chromatic adaptation) ──────────────────────────────

/// XYZ -> CAT16 LMS forward matrix.
pub const CAT16_FORWARD: Mat3 = [
    [0.401288, 0.650173, -0.051461],
    [-0.250268, 1.204414, 0.045854],
    [-0.002079, 0.048952, 0.953127],
];

/// CAT16 LMS -> XYZ inverse matrix.
pub const CAT16_INVERSE: Mat3 = [
    [1.862068, -1.011255, 0.149187],
    [0.387527, 0.621447, -0.008974],
    [-0.015841, -0.034123, 1.049964],
];

/// Standard D65 white point (CIE 1931 2 deg).
pub const D65_XY: [f32; 2] = [0.3127, 0.3290];

// ─── Matrix utilities ───────────────────────────────────────────────────

/// Multiply two 3x3 matrices: C = A x B.
pub fn mat3_multiply(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut c = [[0.0_f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

/// Transform a 3-vector by a 3x3 matrix: result = M x v.
pub fn mat3_transform(mat: &Mat3, v: &[f32; 3]) -> [f32; 3] {
    [
        mat[0][0] * v[0] + mat[0][1] * v[1] + mat[0][2] * v[2],
        mat[1][0] * v[0] + mat[1][1] * v[1] + mat[1][2] * v[2],
        mat[2][0] * v[0] + mat[2][1] * v[1] + mat[2][2] * v[2],
    ]
}

/// Invert a 3x3 matrix if non-singular.
pub fn mat3_invert(m: &Mat3) -> Option<Mat3> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    Some([
        [
            c00 * inv_det,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_det,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det,
        ],
        [
            c01 * inv_det,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_det,
        ],
        [
            c02 * inv_det,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_det,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det,
        ],
    ])
}

fn mat3_diagonal(d0: f32, d1: f32, d2: f32) -> Mat3 {
    [[d0, 0.0, 0.0], [0.0, d1, 0.0], [0.0, 0.0, d2]]
}

/// Compute a CAT16 chromatic adaptation matrix from source white to destination white.
///
/// Both white points are given as CIE xy chromaticity coordinates.
/// Returns the 3x3 matrix M such that `XYZ_adapted = M x XYZ_source`.
pub fn chromatic_adaptation_matrix(src_white: [f32; 2], dst_white: [f32; 2]) -> Mat3 {
    let src_xyz = xy_to_xyz(src_white);
    let dst_xyz = xy_to_xyz(dst_white);

    let src_lms = mat3_transform(&CAT16_FORWARD, &src_xyz);
    let dst_lms = mat3_transform(&CAT16_FORWARD, &dst_xyz);

    let gain = mat3_diagonal(
        dst_lms[0] / src_lms[0].max(1e-6),
        dst_lms[1] / src_lms[1].max(1e-6),
        dst_lms[2] / src_lms[2].max(1e-6),
    );

    let tmp = mat3_multiply(&gain, &CAT16_FORWARD);
    mat3_multiply(&CAT16_INVERSE, &tmp)
}

/// Convert CIE xy chromaticity to XYZ with Y = 1.
pub fn xy_to_xyz(xy: [f32; 2]) -> [f32; 3] {
    let x = xy[0];
    let y = xy[1];
    if y.abs() < 1e-10 {
        return [0.0, 1.0, 0.0];
    }
    [x / y, 1.0, (1.0 - x - y) / y]
}

/// Convert correlated colour temperature (CCT, Kelvin) to CIE xy chromaticity.
///
/// Uses CIE Daylight illuminant locus for >= 4000 K (matching D50/D55/D65/D75)
/// and Kang et al. (2002) Planckian locus for < 4000 K (tungsten/candlelight).
pub fn cct_to_xy(cct_kelvin: f32) -> (f32, f32) {
    let t = (cct_kelvin as f64).clamp(1667.0, 25000.0);
    if t >= 4000.0 {
        let t2 = t * t;
        let t3 = t2 * t;
        let x = if t <= 7000.0 {
            -4.6070e9 / t3 + 2.9678e6 / t2 + 0.09911e3 / t + 0.244063
        } else {
            -2.0064e9 / t3 + 1.9018e6 / t2 + 0.24748e3 / t + 0.237040
        };
        let y = -3.000 * x * x + 2.870 * x - 0.275;
        (x as f32, y as f32)
    } else {
        let t2 = t * t;
        let t3 = t2 * t;
        let x = -0.2661239e9 / t3 - 0.2343589e6 / t2 + 0.8776956e3 / t + 0.179910;
        let x2 = x * x;
        let x3 = x2 * x;
        let y = if t <= 2222.0 {
            -1.1063814 * x3 - 1.34811020 * x2 + 2.18555832 * x - 0.20219683
        } else {
            -0.9549476 * x3 - 1.37418593 * x2 + 2.09137015 * x - 0.16748867
        };
        (x as f32, y as f32)
    }
}

/// Convert CCT (Kelvin) + green/magenta tint (-150..=150) to CIE xy chromaticity.
///
/// Positive tint shifts toward magenta; negative tint shifts toward green.
pub fn cct_tint_to_xy(cct_kelvin: f32, tint: f32) -> [f32; 2] {
    let (x, y) = cct_to_xy(cct_kelvin);
    let denom = (-2.0 * x + 12.0 * y + 3.0).max(1e-6);
    let u = 4.0 * x / denom;
    let v = 6.0 * y / denom;

    let dv = -(tint.clamp(-150.0, 150.0) / 150.0) * 0.035;
    let v_adj = (v + dv).max(0.05);

    let d_uv = (2.0 * u - 8.0 * v_adj + 4.0).max(1e-6);
    let x_out = (3.0 * u / d_uv).clamp(0.05, 0.75);
    let y_out = (2.0 * v_adj / d_uv).clamp(0.05, 0.75);
    [x_out, y_out]
}

/// Returns the CIE XYZ -> working space 3x3 matrix for the chosen working color space.
pub fn xyz_to_working_matrix(space: WorkingColorSpace) -> Mat3 {
    match space {
        WorkingColorSpace::LinearRec2020 => XYZ_TO_LINEAR_REC2020,
        WorkingColorSpace::ACEScg => XYZ_TO_ACESCG,
    }
}

/// Computes the fused 3x3 GPU matrix for Stage 5 of the scene-referred pipeline:
/// `M_fused = M_xyz_to_working x M_cat16(assumed_illuminant -> reference_white)`.
pub fn compute_wb_working_matrix(
    wb: &WhiteBalance,
    reference_temp: f32,
    working_space: WorkingColorSpace,
) -> Mat3 {
    let src_xy = cct_tint_to_xy(wb.temperature, wb.tint);
    let ref_xy = cct_tint_to_xy(reference_temp, 0.0);
    let cat16 = chromatic_adaptation_matrix(src_xy, ref_xy);
    let to_working = xyz_to_working_matrix(working_space);
    mat3_multiply(&to_working, &cat16)
}

/// Convert sRGB gamma-encoded scalar [0, 1] to linear light.
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Convert linear light scalar [0, 1] to sRGB gamma-encoded.
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rec2020_roundtrip_is_identity() {
        let product = mat3_multiply(&XYZ_TO_LINEAR_REC2020, &LINEAR_REC2020_TO_XYZ);
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (product[i][j] - expected).abs() < 1e-4,
                    "product[{i}][{j}] = {} (expected {expected})",
                    product[i][j],
                );
            }
        }
    }

    #[test]
    fn acescg_roundtrip_is_identity() {
        let product = mat3_multiply(&XYZ_TO_ACESCG, &ACESCG_TO_XYZ);
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (product[i][j] - expected).abs() < 1e-4,
                    "product[{i}][{j}] = {} (expected {expected})",
                    product[i][j],
                );
            }
        }
    }

    #[test]
    fn srgb_roundtrip_is_identity() {
        let product = mat3_multiply(&XYZ_TO_LINEAR_SRGB, &LINEAR_SRGB_TO_XYZ);
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (product[i][j] - expected).abs() < 1e-4,
                    "product[{i}][{j}] = {} (expected {expected})",
                    product[i][j],
                );
            }
        }
    }

    #[test]
    fn d65_to_d65_is_identity() {
        let m = chromatic_adaptation_matrix(D65_XY, D65_XY);
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (m[i][j] - expected).abs() < 1e-4,
                    "m[{i}][{j}] = {} (expected {expected})",
                    m[i][j],
                );
            }
        }
    }

    #[test]
    fn cct_6500k_near_d65() {
        let (x, y) = cct_to_xy(6500.0);
        assert!((x - 0.3127).abs() < 0.002, "x = {x}");
        assert!((y - 0.3290).abs() < 0.002, "y = {y}");
    }

    #[test]
    fn fused_wb_default_matches_xyz_to_rec2020() {
        let wb = WhiteBalance::default();
        let m = compute_wb_working_matrix(&wb, 5500.0, WorkingColorSpace::LinearRec2020);
        for i in 0..3 {
            for j in 0..3 {
                assert!((m[i][j] - XYZ_TO_LINEAR_REC2020[i][j]).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn mat3_invert_roundtrip() {
        let inv = mat3_invert(&LINEAR_SRGB_TO_XYZ).expect("invertible");
        let prod = mat3_multiply(&LINEAR_SRGB_TO_XYZ, &inv);
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((prod[i][j] - expected).abs() < 1e-4);
            }
        }
    }
}
