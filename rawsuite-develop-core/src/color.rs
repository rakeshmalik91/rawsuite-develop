use rayon::prelude::*;

use crate::params::{DevelopParams, WhiteBalance, WorkingColorSpace};

/// Type alias for a 3x3 matrix stored row-major.
pub type Mat3 = [[f32; 3]; 3];

/// Row-major identity matrix.
pub const IDENTITY_MAT3: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

// ─── Rec. 2020 <-> CIE XYZ ──────────────────────────────────────────────

/// CIE XYZ -> linear Rec. 2020 (D65 white, 2 deg observer).
pub const XYZ_TO_LINEAR_REC2020: Mat3 = [
    [1.7166512, -0.3556708, -0.2533663],
    [-0.6666844, 1.6164812, 0.0157685],
    [0.0176399, -0.0427706, 0.9421031],
];

/// Linear Rec. 2020 -> CIE XYZ (D65 white).
pub const LINEAR_REC2020_TO_XYZ: Mat3 = [
    [0.636_958, 0.1446169, 0.168_881],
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
    [-0.969_266, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
];

/// Linear sRGB -> CIE XYZ (D65 white).
pub const LINEAR_SRGB_TO_XYZ: Mat3 = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.119_192, 0.9503041],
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

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Applies `DevelopParams` (white balance, exposure, dehaze, tone shaping, saturation, vibrance)
/// in scene-referred linear sRGB space so `Develop` layers can precede AI stages in layer order.
pub fn apply_develop_to_linear_rgb(
    rgb: &mut [f32],
    params: &DevelopParams,
    working_space: WorkingColorSpace,
) {
    if *params == DevelopParams::default() {
        return;
    }
    let wb_working = compute_wb_working_matrix(&params.white_balance, 5500.0, working_space);
    let srgb_to_working = mat3_multiply(&wb_working, &LINEAR_SRGB_TO_XYZ);
    let working_to_xyz = match working_space {
        WorkingColorSpace::LinearRec2020 => LINEAR_REC2020_TO_XYZ,
        WorkingColorSpace::ACEScg => ACESCG_TO_XYZ,
    };
    let working_to_srgb = mat3_multiply(&XYZ_TO_LINEAR_SRGB, &working_to_xyz);

    let exposure_mul = 2.0_f32.powf(params.exposure);
    let contrast = params.contrast / 100.0;
    let highlights = params.highlights / 100.0;
    let shadows = params.shadows / 100.0;
    let whites = params.whites / 100.0;
    let blacks = params.blacks / 100.0;
    let saturation = params.saturation / 100.0;
    let vibrance = params.vibrance / 100.0;
    let dehaze = params.dehaze / 100.0;

    let ev_shift = exposure_mul.max(1e-4).log2();
    let effective_contrast = contrast + (ev_shift * 0.06).clamp(-0.15, 0.20);

    rgb.par_chunks_exact_mut(3).for_each(|px| {
        let mut w = mat3_transform(&srgb_to_working, &[px[0], px[1], px[2]]);
        w[0] *= exposure_mul;
        w[1] *= exposure_mul;
        w[2] *= exposure_mul;

        if dehaze.abs() > 0.001 {
            let min_c = w[0].min(w[1]).min(w[2]);
            let t = (1.0 - 0.75 * dehaze * (min_c / (min_c + 0.18)).clamp(0.0, 1.0)).clamp(0.2, 2.0);
            let airlight = 0.02 * dehaze.max(0.0);
            let add_back = if dehaze > 0.0 { 0.0 } else { airlight };
            for c in &mut w {
                *c = ((*c - airlight) / t + add_back).max(0.0);
                if dehaze < 0.0 {
                    *c += -dehaze * 0.06;
                }
            }
        }

        let luma = (w[0] * 0.2627 + w[1] * 0.6780 + w[2] * 0.0593).max(1e-5);
        let ev = (luma / 0.18).log2();
        let black_weight = 1.0 - smoothstep(-6.0, -2.5, ev);
        if blacks >= 0.0 {
            let lift = blacks * 0.025 * black_weight;
            w[0] += lift;
            w[1] += lift;
            w[2] += lift;
        } else {
            let mul = (1.0 + blacks * 0.85 * black_weight).max(0.0);
            w[0] *= mul;
            w[1] *= mul;
            w[2] *= mul;
        }

        let shadow_weight = 1.0 - smoothstep(-3.0, -0.05, ev);
        let highlight_weight = smoothstep(0.25, 2.8, ev);
        let shadow_ev = if shadows >= 0.0 {
            shadows * 2.25
        } else {
            shadows * 0.75
        };
        let sh_mul = 2.0_f32.powf(shadow_ev * shadow_weight)
            * 2.0_f32.powf(highlights * 0.75 * highlight_weight);
        let white_weight = smoothstep(1.6, 3.8, ev);
        let wh_mul = (1.0 + whites * 0.35 * white_weight).max(0.0);
        let tone_mul = sh_mul * wh_mul;
        w[0] *= tone_mul;
        w[1] *= tone_mul;
        w[2] *= tone_mul;

        if ev_shift > 1e-4 {
            let shoulder_start = 0.85;
            let l_post = w[0] * 0.2627 + w[1] * 0.6780 + w[2] * 0.0593;
            if l_post > shoulder_start {
                let excess = l_post - shoulder_start;
                let strength = (ev_shift * 0.18).clamp(0.0, 0.45);
                let rolled = shoulder_start + excess / (1.0 + excess * strength);
                let r = rolled / l_post;
                w[0] *= r;
                w[1] *= r;
                w[2] *= r;
            }
        }

        if effective_contrast.abs() > 1e-4 {
            let pivot = 0.18_f32;
            let power = 1.0 + effective_contrast * 0.75;
            for c in &mut w {
                let ratio = c.max(1e-6) / pivot;
                *c = pivot * ratio.powf(power);
            }
        }

        let new_luma = w[0] * 0.2627 + w[1] * 0.6780 + w[2] * 0.0593;
        let sat_factor = 1.0 + saturation;
        let max_c = w[0].max(w[1]).max(w[2]);
        let min_c = w[0].min(w[1]).min(w[2]);
        let cur_sat = if max_c > 1e-5 {
            (max_c - min_c) / max_c
        } else {
            0.0
        };
        let hue_sum = (w[0] + w[1] + w[2]).max(1e-5);
        let r_norm = w[0] / hue_sum;
        let g_norm = w[1] / hue_sum;
        let skin_r = 1.0 - smoothstep(0.08, 0.22, (r_norm - 0.44).abs());
        let skin_g = 1.0 - smoothstep(0.06, 0.16, (g_norm - 0.34).abs());
        let skin_mask = if w[0] > w[1] && w[1] > w[2] {
            skin_r * skin_g
        } else {
            0.0
        };
        let vib_amt = if vibrance > 0.0 {
            vibrance * (1.0 - 0.65 * skin_mask)
        } else {
            vibrance
        };
        let vib_factor = 1.0 + vib_amt * (1.0 - cur_sat.clamp(0.0, 1.0));
        let chroma_scale = sat_factor * vib_factor;
        for c in &mut w {
            *c = (new_luma + (*c - new_luma) * chroma_scale).max(0.0);
        }

        let srgb = mat3_transform(&working_to_srgb, &w);
        px[0] = srgb[0].max(0.0);
        px[1] = srgb[1].max(0.0);
        px[2] = srgb[2].max(0.0);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_mat3_identity(actual: &Mat3) {
        for (i, row) in actual.iter().enumerate() {
            for (j, &val) in row.iter().enumerate() {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (val - expected).abs() < 1e-4,
                    "mat[{i}][{j}] = {val} (expected {expected})",
                );
            }
        }
    }

    #[test]
    fn rec2020_roundtrip_is_identity() {
        let product = mat3_multiply(&XYZ_TO_LINEAR_REC2020, &LINEAR_REC2020_TO_XYZ);
        assert_mat3_identity(&product);
    }

    #[test]
    fn acescg_roundtrip_is_identity() {
        let product = mat3_multiply(&XYZ_TO_ACESCG, &ACESCG_TO_XYZ);
        assert_mat3_identity(&product);
    }

    #[test]
    fn srgb_roundtrip_is_identity() {
        let product = mat3_multiply(&XYZ_TO_LINEAR_SRGB, &LINEAR_SRGB_TO_XYZ);
        assert_mat3_identity(&product);
    }

    #[test]
    fn d65_to_d65_is_identity() {
        let m = chromatic_adaptation_matrix(D65_XY, D65_XY);
        assert_mat3_identity(&m);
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
        for (i, row) in m.iter().enumerate() {
            for (j, &val) in row.iter().enumerate() {
                assert!((val - XYZ_TO_LINEAR_REC2020[i][j]).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn mat3_invert_roundtrip() {
        let inv = mat3_invert(&LINEAR_SRGB_TO_XYZ).expect("invertible");
        let prod = mat3_multiply(&LINEAR_SRGB_TO_XYZ, &inv);
        assert_mat3_identity(&prod);
        // And in the opposite multiplication order.
        assert_mat3_identity(&mat3_multiply(&inv, &LINEAR_SRGB_TO_XYZ));
    }

    fn assert_vec3_near(actual: [f32; 3], expected: [f32; 3], tol: f32) {
        for i in 0..3 {
            assert!(
                (actual[i] - expected[i]).abs() < tol,
                "component {i}: {} vs {}",
                actual[i],
                expected[i]
            );
        }
    }

    const IDENTITY3: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    #[test]
    fn mat3_multiply_and_transform_with_identity() {
        assert_eq!(mat3_multiply(&IDENTITY3, &XYZ_TO_LINEAR_REC2020), XYZ_TO_LINEAR_REC2020);
        assert_eq!(mat3_multiply(&XYZ_TO_LINEAR_REC2020, &IDENTITY3), XYZ_TO_LINEAR_REC2020);
        assert_eq!(mat3_transform(&IDENTITY3, &[1.0, -2.0, 3.5]), [1.0, -2.0, 3.5]);
        assert_eq!(mat3_transform(&XYZ_TO_LINEAR_REC2020, &[0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
        // CAT16 forward/inverse constants are mutual inverses.
        assert_mat3_identity(&mat3_multiply(&CAT16_INVERSE, &CAT16_FORWARD));
        assert_mat3_identity(&mat3_multiply(&CAT16_FORWARD, &CAT16_INVERSE));
    }

    #[test]
    fn mat3_invert_rejects_singular_and_tiny_determinants() {
        assert_eq!(mat3_invert(&[[0.0; 3]; 3]), None);
        // Row 2 duplicates row 1 -> determinant exactly zero.
        assert_eq!(
            mat3_invert(&[[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            None
        );
        // Determinant 1e-15 is below the 1e-12 singularity threshold.
        assert_eq!(
            mat3_invert(&[[1e-5, 0.0, 0.0], [0.0, 1e-5, 0.0], [0.0, 0.0, 1e-5]]),
            None
        );
        let inv = mat3_invert(&[[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]])
            .expect("diagonal invertible");
        assert_vec3_near(inv[0], [0.5, 0.0, 0.0], 1e-6);
        assert_vec3_near(inv[1], [0.0, 1.0 / 3.0, 0.0], 1e-6);
        assert_vec3_near(inv[2], [0.0, 0.0, 0.25], 1e-6);
    }

    #[test]
    fn xy_to_xyz_known_white_and_degenerate_y() {
        assert_eq!(xy_to_xyz([0.3, 0.0]), [0.0, 1.0, 0.0]);
        assert_eq!(xy_to_xyz([0.3, 1e-11]), [0.0, 1.0, 0.0]);
        // D65 xy (0.3127, 0.3290) -> XYZ approx (0.9505, 1.0, 1.0888).
        assert_vec3_near(xy_to_xyz(D65_XY), [0.9505, 1.0, 1.0888], 1e-3);
        // Equal-energy white E (1/3, 1/3) -> XYZ (1, 1, 1).
        assert_vec3_near(xy_to_xyz([1.0 / 3.0, 1.0 / 3.0]), [1.0, 1.0, 1.0], 1e-6);
    }

    #[test]
    fn chromatic_adaptation_maps_source_white_to_destination_white() {
        let d50 = [0.3457f32, 0.3585f32];
        let m = chromatic_adaptation_matrix(D65_XY, d50);
        let adapted = mat3_transform(&m, &xy_to_xyz(D65_XY));
        assert_vec3_near(adapted, xy_to_xyz(d50), 2e-3);

        // Reverse adaptation round-trips back to the source white.
        let back = chromatic_adaptation_matrix(d50, D65_XY);
        let restored = mat3_transform(&back, &adapted);
        assert_vec3_near(restored, xy_to_xyz(D65_XY), 2e-3);
    }

    #[test]
    fn cct_to_xy_clamps_range_and_sweep_is_sane() {
        assert_eq!(cct_to_xy(0.0), cct_to_xy(1667.0));
        assert_eq!(cct_to_xy(100_000.0), cct_to_xy(25_000.0));

        let mut prev_x = f32::INFINITY;
        for temp in [1800.0, 2500.0, 3200.0, 4000.0, 5000.0, 6500.0, 8000.0, 12_000.0] {
            let (x, y) = cct_to_xy(temp);
            assert!((0.15..0.65).contains(&x), "{temp}K x={x}");
            assert!((0.10..0.55).contains(&y), "{temp}K y={y}");
            assert!(x < prev_x, "{temp}K x must decrease along the locus, got {x} after {prev_x}");
            prev_x = x;
        }
        // Tungsten and candlelight x values are warmer (larger) than daylight.
        assert!(cct_to_xy(2000.0).0 > cct_to_xy(6500.0).0);
    }

    #[test]
    fn cct_tint_roundtrip_zero_and_direction_and_clamp() {
        for temp in [3200.0, 5500.0, 6500.0] {
            let (x, y) = cct_to_xy(temp);
            let tinted = cct_tint_to_xy(temp, 0.0);
            assert!((tinted[0] - x).abs() < 1e-4, "{temp}K x {} vs {x}", tinted[0]);
            assert!((tinted[1] - y).abs() < 1e-4, "{temp}K y {} vs {y}", tinted[1]);
        }

        let magenta = cct_tint_to_xy(5500.0, 150.0);
        let green = cct_tint_to_xy(5500.0, -150.0);
        let neutral = cct_tint_to_xy(5500.0, 0.0);
        assert!(magenta[1] < neutral[1], "positive tint lowers y (magenta)");
        assert!(green[1] > neutral[1], "negative tint raises y (green)");

        // Tint clamps at +-150.
        assert_eq!(cct_tint_to_xy(5500.0, 999.0), magenta);
        assert_eq!(cct_tint_to_xy(5500.0, -999.0), green);
    }

    #[test]
    fn srgb_transfer_roundtrips_and_endpoints() {
        assert_eq!(srgb_to_linear(0.0), 0.0);
        assert!((srgb_to_linear(1.0) - 1.0).abs() < 1e-6);
        assert_eq!(linear_to_srgb(0.0), 0.0);
        assert!((linear_to_srgb(1.0) - 1.0).abs() < 1e-6);
        assert_eq!(linear_to_srgb(-0.5), 0.0, "negative clamps to 0");
        assert!((linear_to_srgb(2.0) - 1.0).abs() < 1e-6, "over-range clamps to 1");

        for i in 0..=100 {
            let c = i as f32 / 100.0;
            let roundtrip = linear_to_srgb(srgb_to_linear(c));
            assert!((roundtrip - c).abs() < 1e-4, "srgb roundtrip at {c}: {roundtrip}");
            let linear_roundtrip = srgb_to_linear(linear_to_srgb(c));
            assert!(
                (linear_roundtrip - c).abs() < 1e-4,
                "linear roundtrip at {c}: {linear_roundtrip}"
            );
        }

        // The piecewise breakpoint is continuous on both sides.
        assert!((srgb_to_linear(0.04045) - 0.0031308).abs() < 1e-5);
        assert!((linear_to_srgb(0.0031308) - 0.04045).abs() < 1e-4);
        assert!(srgb_to_linear(0.5) < 0.5 && srgb_to_linear(0.5) > 0.2);
    }

    #[test]
    fn smoothstep_clamps_and_midpoint() {
        assert_eq!(smoothstep(0.0, 1.0, -1.0), 0.0);
        assert_eq!(smoothstep(0.0, 1.0, 2.0), 1.0);
        assert_eq!(smoothstep(2.0, 4.0, 3.0), 0.5);
        assert!((smoothstep(0.0, 1.0, 0.25) - 0.15625).abs() < 1e-6);
    }

    #[test]
    fn apply_develop_default_params_are_bit_exact_noop() {
        let mut rgb = vec![0.18f32, 0.25, 0.4, 0.9, 0.05, 0.01];
        let before = rgb.clone();
        apply_develop_to_linear_rgb(&mut rgb, &DevelopParams::default(), WorkingColorSpace::LinearRec2020);
        assert_eq!(rgb, before);

        // Empty buffers are accepted with non-default params too.
        let mut empty: Vec<f32> = Vec::new();
        let p = DevelopParams {
            exposure: 1.0,
            ..Default::default()
        };
        apply_develop_to_linear_rgb(&mut empty, &p, WorkingColorSpace::ACEScg);
        assert!(empty.is_empty());
    }

    #[test]
    fn apply_develop_exposure_doubles_mid_gray_and_saturation_removes_color() {
        let p = DevelopParams {
            exposure: 1.0,
            ..Default::default()
        };
        let mut rgb = vec![0.18f32, 0.18, 0.18];
        apply_develop_to_linear_rgb(&mut rgb, &p, WorkingColorSpace::LinearRec2020);
        for &channel in &rgb {
            assert!((channel - 0.36).abs() < 0.03, "+1EV on 0.18 -> {channel}");
        }

        let p = DevelopParams {
            saturation: -100.0,
            ..Default::default()
        };
        let mut rgb = vec![0.40f32, 0.20, 0.10];
        apply_develop_to_linear_rgb(&mut rgb, &p, WorkingColorSpace::LinearRec2020);
        let spread = rgb.iter().cloned().fold(0.0f32, f32::max)
            - rgb.iter().cloned().fold(f32::INFINITY, f32::min);
        assert!(spread < 0.02, "zero saturation must desaturate: {rgb:?}");
        assert!(rgb.iter().all(|v| *v >= 0.0));
    }

    #[test]
    fn xyz_to_working_matrix_covers_both_spaces() {
        assert_eq!(
            xyz_to_working_matrix(WorkingColorSpace::LinearRec2020),
            XYZ_TO_LINEAR_REC2020
        );
        assert_eq!(xyz_to_working_matrix(WorkingColorSpace::ACEScg), XYZ_TO_ACESCG);
    }
}
