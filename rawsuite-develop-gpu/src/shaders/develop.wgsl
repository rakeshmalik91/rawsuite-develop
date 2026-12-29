// RawSuite: Develop Scene-Referred Develop Compute Shader (WGSL)
// Input: Linear CIE XYZ Rgba16Float/Rgba32Float texture
// Output: Display-referred sRGB Rgba8Unorm storage texture

struct DevelopUniforms {
    // Rows 0..2 hold the 3x3 fused (CAT16 WB + XYZ -> Working Space) matrix;
    // Row 3 holds (working_to_srgb row0.. or flags) -> actually we pass working_to_srgb explicitly below.
    wb_working_mat: mat4x4<f32>,
    working_to_srgb_mat: mat4x4<f32>,
    crop_rect: vec4<f32>,      // (x, y, width, height) in normalized 0..1 coords
    exposure_mul: f32,
    contrast: f32,             // -1.0 .. 1.0
    highlights: f32,           // -1.0 .. 1.0
    shadows: f32,              // -1.0 .. 1.0
    whites: f32,               // -1.0 .. 1.0
    blacks: f32,               // -1.0 .. 1.0
    saturation: f32,           // -1.0 .. 1.0
    vibrance: f32,             // -1.0 .. 1.0
    rotation_rad: f32,
    tone_mapper: u32,          // 0 = AgX, 1 = Sigmoid, 2 = Neutral
    clipping_overlay: u32,     // 0 = off, 1 = on
    out_width: u32,
    out_height: u32,
    tile_offset_x: u32,
    tile_offset_y: u32,
    full_width: u32,
    full_height: u32,
    clarity: f32,
    dehaze: f32,
    sharpen: f32,
    denoise: f32,
    has_tone_curve: u32,
    rot_center_x: f32,
    rot_center_y: f32,
    focus_peaking: u32,
    texture: f32,
    clarity_radius: f32,
    grain: f32,
    vignette: f32,
    scale_x: f32,
    scale_y: f32,
    shear_x: f32,
    shear_y: f32,
    grain_offset_x: u32,
    grain_offset_y: u32,
    render_width: u32,
    render_height: u32,
    color_grain: f32,
    sharpen_radius: f32,
    texture_radius: f32,
    blur: f32,
    _pad_lut0: f32,
    _pad_lut1: f32,
    _pad_lut2: f32,
    tone_curve_lut: array<vec4<f32>, 64>,
}

@group(0) @binding(0) var<uniform> u: DevelopUniforms;
@group(0) @binding(1) var input_tex: texture_2d<f32>;
@group(0) @binding(2) var input_sampler: sampler;
@group(0) @binding(3) var output_tex: texture_storage_2d<rgba8unorm, write>;

fn srgb_oetf(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn srgb_oetf_vec3(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(srgb_oetf(v.x), srgb_oetf(v.y), srgb_oetf(v.z));
}

// Blender / Troy Sobotka AgX default curve approximation (6th order polynomial on log2 EV)
fn agx_default_contrast_approx(x_in: vec3<f32>) -> vec3<f32> {
    let x = clamp(x_in, vec3<f32>(0.0), vec3<f32>(1.0));
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - 0.00232;
}

fn agx_tonemap_srgb(linear_srgb: vec3<f32>) -> vec3<f32> {
    // AgX inset matrix (linear sRGB -> AgX compressed working primaries)
    let agx_mat = mat3x3<f32>(
        vec3<f32>(0.842479062253094,  0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772,  0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104)
    );
    // AgX outset matrix (AgX -> linear sRGB)
    let agx_mat_inv = mat3x3<f32>(
        vec3<f32>( 1.19687900512017,  -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417,   -0.0980434501171241),
        vec3<f32>(-0.0990297440797205,-0.0989611768448433,  1.15107367264116)
    );

    let min_ev = -9.6;
    let max_ev = 0.85;

    var val = max(linear_srgb, vec3<f32>(1e-10));
    val = agx_mat * val;
    val = clamp(log2(max(val, vec3<f32>(1e-10))), vec3<f32>(min_ev), vec3<f32>(max_ev));
    val = (val - min_ev) / (max_ev - min_ev);
    val = agx_default_contrast_approx(val);
    val = agx_mat_inv * val;
    val = clamp(val, vec3<f32>(0.0), vec3<f32>(1.0));
    // AgX polynomial curve outputs gamma-2.2 encoded values; linearize before Stage 11 sRGB OETF.
    return pow(val, vec3<f32>(2.2));
}

fn sigmoid_tonemap(x_in: vec3<f32>) -> vec3<f32> {
    let x = max(x_in, vec3<f32>(0.0));
    // Smooth filmic S-curve preserving 0.18 mid-grey nicely
    let k = 1.15;
    let num = pow(x, vec3<f32>(k));
    let den = num + vec3<f32>(pow(0.28, k));
    return clamp(num / max(den, vec3<f32>(1e-6)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn apply_tone_shaping(rgb_in: vec3<f32>) -> vec3<f32> {
    var rgb = max(rgb_in, vec3<f32>(0.0));
    let luma = dot(rgb, vec3<f32>(0.2627, 0.6780, 0.0593));
    if (luma <= 1e-6) {
        return rgb;
    }

    // EV zones relative to 0.18 mid-grey prevent low-end sliders from leaking into midtones/sky.
    let ev = log2(max(luma, 1e-5) / 0.18);

    // Blacks affect only the deep toe; negative Blacks smoothly crush toward zero.
    let black_weight = 1.0 - smoothstep(-6.5, -2.5, ev);
    if (u.blacks >= 0.0) {
        rgb += vec3<f32>(u.blacks * 0.025 * black_weight);
    } else {
        rgb *= max(1.0 + u.blacks * 0.85 * black_weight, 0.0);
    }

    // Shadows taper off by -0.05 EV (~0.174 linear) so midtones and bright sky stay completely untouched.
    // Positive Shadows reaches +2.25 EV (~4.76x) in deep shadows to match LRC-style backlit recovery.
    let shadow_weight = 1.0 - smoothstep(-3.0, -0.05, ev);
    let highlight_weight = smoothstep(0.25, 2.8, ev);
    let shadow_ev = select(u.shadows * 0.75, u.shadows * 2.25, u.shadows >= 0.0);
    rgb *= exp2(shadow_ev * shadow_weight);
    rgb *= exp2(u.highlights * 0.75 * highlight_weight);

    let white_weight = smoothstep(1.6, 3.8, ev);
    rgb *= max(1.0 + u.whites * 0.35 * white_weight, 0.0);

    // Photographic exposure coupling: subtle contrast boost & highlight shoulder roll-off.
    let ev_shift = log2(max(u.exposure_mul, 1e-4));
    if (ev_shift > 1e-4) {
        let shoulder_start = 0.85;
        let l_post = dot(rgb, vec3<f32>(0.2627, 0.6780, 0.0593));
        if (l_post > shoulder_start) {
            let excess = l_post - shoulder_start;
            let strength = clamp(ev_shift * 0.18, 0.0, 0.45);
            let rolled = shoulder_start + excess / (1.0 + excess * strength);
            rgb *= rolled / l_post;
        }
    }

    // Scene-linear contrast around 0.18 mid-grey in log domain
    let effective_contrast = u.contrast + clamp(ev_shift * 0.06, -0.15, 0.20);
    if (abs(effective_contrast) > 1e-4) {
        let pivot = 0.18;
        let power = 1.0 + effective_contrast * 0.75;
        let ratio = max(rgb, vec3<f32>(1e-6)) / pivot;
        rgb = pivot * pow(ratio, vec3<f32>(power));
    }

    // Saturation & Vibrance (with skin-tone protection for positive vibrance)
    let new_luma = dot(rgb, vec3<f32>(0.2627, 0.6780, 0.0593));
    let chroma = rgb - vec3<f32>(new_luma);
    let sat_factor = 1.0 + u.saturation;

    let max_c = max(rgb.x, max(rgb.y, rgb.z));
    let min_c = min(rgb.x, min(rgb.y, rgb.z));
    let cur_sat = select(0.0, (max_c - min_c) / max_c, max_c > 1e-5);

    let hue_sum = max(rgb.x + rgb.y + rgb.z, 1e-5);
    let r_norm = rgb.x / hue_sum;
    let g_norm = rgb.y / hue_sum;
    let skin_r = 1.0 - smoothstep(0.08, 0.22, abs(r_norm - 0.44));
    let skin_g = 1.0 - smoothstep(0.06, 0.16, abs(g_norm - 0.34));
    let skin_mask = skin_r * skin_g * select(0.0, 1.0, rgb.x > rgb.y && rgb.y > rgb.z);
    let vib_amt = select(u.vibrance, u.vibrance * (1.0 - 0.65 * skin_mask), u.vibrance > 0.0);
    let vib_factor = 1.0 + vib_amt * (1.0 - clamp(cur_sat, 0.0, 1.0));

    rgb = vec3<f32>(new_luma) + chroma * (sat_factor * vib_factor);
    return max(rgb, vec3<f32>(0.0));
}

fn sample_xyz_at(px: u32, py: u32, dx: f32, dy: f32) -> vec4<f32> {
    let gx = f32(u.tile_offset_x + px) + 0.5 + dx;
    let gy = f32(u.tile_offset_y + py) + 0.5 + dy;
    let uv_base = vec2<f32>(gx / f32(u.full_width), gy / f32(u.full_height));

    // Apply crop rect
    var uv = u.crop_rect.xy + uv_base * u.crop_rect.zw;

    // Apply straighten rotation around crop center if non-zero
    if (abs(u.rotation_rad) > 1e-5) {
        let aspect = f32(u.full_width) / f32(max(u.full_height, 1u));
        let center = vec2<f32>(u.rot_center_x, u.rot_center_y);
        var p = uv - center;
        p.x *= aspect;
        let c = cos(u.rotation_rad);
        let s = sin(u.rotation_rad);
        let r = vec2<f32>(p.x * c - p.y * s, p.x * s + p.y * c);
        uv = vec2<f32>(r.x / aspect, r.y) + center;
    }

    let center = vec2<f32>(u.rot_center_x, u.rot_center_y);
    if (abs(u.scale_x - 1.0) > 1e-5 || abs(u.scale_y - 1.0) > 1e-5
        || abs(u.shear_x) > 1e-5 || abs(u.shear_y) > 1e-5) {
        let aspect = f32(u.full_width) / f32(max(u.full_height, 1u));
        let p = vec2<f32>((uv.x - center.x) * aspect, uv.y - center.y);
        let det = max(u.scale_x * u.scale_y - u.shear_x * u.shear_y, 0.05);
        let source = vec2<f32>(
            (u.scale_y * p.x - u.shear_x * p.y) / det,
            (-u.shear_y * p.x + u.scale_x * p.y) / det
        );
        uv = vec2<f32>(source.x / aspect, source.y) + center;
    }

    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    // When uncropped, unrotated, and 1:1, textureSampleLevel still samples exact texel centers cleanly.
    return textureSampleLevel(input_tex, input_sampler, uv, 0.0);
}

fn sample_xyz(px: u32, py: u32) -> vec4<f32> {
    return sample_xyz_at(px, py, 0.0, 0.0);
}

fn sample_xyz_offset(px: u32, py: u32, dx: f32, dy: f32) -> vec3<f32> {
    return sample_xyz_at(px, py, dx, dy).xyz;
}

fn eval_curve_lut(x: f32) -> f32 {
    let clamped = clamp(x, 0.0, 1.0) * 255.0;
    let idx0 = u32(floor(clamped));
    let idx1 = min(idx0 + 1u, 255u);
    let frac = clamped - f32(idx0);
    let v0 = u.tone_curve_lut[idx0 >> 2u][idx0 & 3u];
    let v1 = u.tone_curve_lut[idx1 >> 2u][idx1 & 3u];
    return mix(v0, v1, frac);
}

fn grain_hash(x: u32, y: u32) -> f32 {
    var n = x * 1664525u + y * 1013904223u + 374761393u;
    n = (n ^ (n >> 16u)) * 2246822519u;
    n = (n ^ (n >> 13u)) * 3266489917u;
    n = n ^ (n >> 16u);
    return f32(n & 0x00ffffffu) / 16777215.0;
}

@compute @workgroup_size(16, 16, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.out_width || gid.y >= u.out_height) {
        return;
    }

    var xyz = sample_xyz(gid.x, gid.y).xyz;

    // Edge-preserving bilateral-style denoise in scene-linear XYZ
    if (u.denoise > 0.001) {
        let sigma = 0.015 + u.denoise * 0.09;
        let inv_s2 = 1.0 / (sigma * sigma);
        var acc = xyz;
        var wsum = 1.0;
        for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
            for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
                if (ox == 0 && oy == 0) { continue; }
                let n = sample_xyz_offset(gid.x, gid.y, f32(ox), f32(oy));
                let diff = n - xyz;
                let dist2 = dot(diff, diff);
                let w = exp(-dist2 * inv_s2) * u.denoise;
                acc += n * w;
                wsum += w;
            }
        }
        xyz = acc / wsum;
    }

    // Multi-ring Gaussian blur in scene-linear XYZ when blur slider > 0.
    if (u.blur > 0.001) {
        let b = clamp(u.blur, 0.0, 1.0);
        let radius = b * 18.0;
        let dirs = array<vec2<f32>, 8>(
            vec2<f32>(-1.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, -1.0), vec2<f32>(0.0, 1.0),
            vec2<f32>(-0.7071, -0.7071), vec2<f32>(0.7071, -0.7071), vec2<f32>(-0.7071, 0.7071), vec2<f32>(0.7071, 0.7071)
        );
        let ring_r = array<f32, 3>(radius * 0.33, radius * 0.67, radius);
        let ring_w = array<f32, 3>(0.42, 0.30, 0.16);
        var sum = xyz * 0.12;
        var wsum = 0.12;
        for (var ri = 0; ri < 3; ri = ri + 1) {
            let rad = ring_r[ri];
            let rw = ring_w[ri] * 0.125;
            for (var di = 0; di < 8; di = di + 1) {
                let off = dirs[di] * rad;
                sum += sample_xyz_offset(gid.x, gid.y, off.x, off.y) * rw;
                wsum += rw;
            }
        }
        xyz = sum / max(wsum, 1e-5);
    }

    // Luminance-only capture + user sharpening in scene-linear XYZ (preserves exact hue/chroma).
    // Fade out baseline capture sharpen when blur is active so blurred areas look genuinely soft.
    let blur_fade = 1.0 - clamp(u.blur * 4.0, 0.0, 1.0);
    let total_sharpen = (0.35 + u.sharpen * 1.6) * blur_fade;
    if (total_sharpen > 0.001) {
        let sr = clamp(u.sharpen_radius, 0.5, 3.0);
        let n0 = sample_xyz_offset(gid.x, gid.y, -sr,  0.0);
        let n1 = sample_xyz_offset(gid.x, gid.y,  sr,  0.0);
        let n2 = sample_xyz_offset(gid.x, gid.y,  0.0, -sr);
        let n3 = sample_xyz_offset(gid.x, gid.y,  0.0,  sr);
        let blur_y = (n0.y + n1.y + n2.y + n3.y) * 0.25;
        let y = xyz.y;
        if (y > 1e-5) {
            let detail_y = y - blur_y;
            let scale = max((y + detail_y * total_sharpen) / y, 0.0);
            xyz = max(xyz * scale, vec3<f32>(0.0));
        }
    }

    // Stage 5: Fused CAT16 White Balance + Working Space (Linear Rec.2020 or ACEScg)
    let wb_mat = mat3x3<f32>(
        u.wb_working_mat[0].xyz,
        u.wb_working_mat[1].xyz,
        u.wb_working_mat[2].xyz
    );
    // Note: WGSL mat3x3 constructor takes columns; our host sends rows in matrix rows or transposes.
    // We pack rows into columns on host so `wb_mat * xyz` gives row-major multiplication!
    var working = wb_mat * xyz;

    // Stage 7: Exposure
    working *= u.exposure_mul;

    // Texture: multi-ring Gaussian bilateral local contrast in log-EV space (fine surface detail, zero edge outlines).
    if (abs(u.texture) > 0.001) {
        let luma_w = vec3<f32>(0.2627, 0.6780, 0.0593);
        let luma_c = dot(working, luma_w);
        if (luma_c > 1e-5) {
            let ev_c = log2(luma_c / 0.18);
            let r = clamp(u.texture_radius, 0.5, 6.0);
            let inv_2sig2 = 1.0 / (2.0 * 0.55 * 0.55);
            let dirs = array<vec2<f32>, 8>(
                vec2<f32>(-1.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, -1.0), vec2<f32>(0.0, 1.0),
                vec2<f32>(-0.7071, -0.7071), vec2<f32>(0.7071, -0.7071), vec2<f32>(-0.7071, 0.7071), vec2<f32>(0.7071, 0.7071)
            );
            let ring_r = array<f32, 2>(r * 0.5, r);
            let ring_w = array<f32, 2>(0.55, 0.30);
            var sum_ev = ev_c * 0.15;
            var sum_w = 0.15;
            for (var ri = 0; ri < 2; ri = ri + 1) {
                let rad = ring_r[ri];
                let rw = ring_w[ri] * 0.125;
                for (var di = 0; di < 8; di = di + 1) {
                    let off = dirs[di] * rad;
                    let n_l = max(dot(wb_mat * sample_xyz_offset(gid.x, gid.y, off.x, off.y) * u.exposure_mul, luma_w), 1e-5);
                    let n_ev = log2(n_l / 0.18);
                    let diff = n_ev - ev_c;
                    let w = rw * exp(-(diff * diff) * inv_2sig2);
                    sum_ev += n_ev * w;
                    sum_w += w;
                }
            }
            let base_ev = sum_ev / max(sum_w, 1e-5);
            let detail_ev = (ev_c - base_ev) * u.texture * 1.85;
            let delta_ev = tanh(detail_ev / 0.9) * 0.9;
            working = max(working * exp2(delta_ev), vec3<f32>(0.0));
        }
    }

    // Clarity: broad multi-ring Gaussian bilateral midtone local contrast in log-EV space (per clarity.md).
    if (abs(u.clarity) > 0.001) {
        let luma_w = vec3<f32>(0.2627, 0.6780, 0.0593);
        let luma_c = dot(working, luma_w);
        if (luma_c > 1e-5) {
            let ev_c = log2(luma_c / 0.18);
            let r = clamp(u.clarity_radius, 1.5, 12.0) * 2.5;
            let inv_2sig2 = 1.0 / (2.0 * 1.35 * 1.35);
            let dirs = array<vec2<f32>, 8>(
                vec2<f32>(-1.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, -1.0), vec2<f32>(0.0, 1.0),
                vec2<f32>(-0.7071, -0.7071), vec2<f32>(0.7071, -0.7071), vec2<f32>(-0.7071, 0.7071), vec2<f32>(0.7071, 0.7071)
            );
            let ring_r = array<f32, 3>(r * 0.4, r * 0.85, r * 1.45);
            let ring_w = array<f32, 3>(0.42, 0.30, 0.16);
            var sum_ev = ev_c * 0.12;
            var sum_w = 0.12;
            for (var ri = 0; ri < 3; ri = ri + 1) {
                let rad = ring_r[ri];
                let rw = ring_w[ri] * 0.125;
                for (var di = 0; di < 8; di = di + 1) {
                    let off = dirs[di] * rad;
                    let n_l = max(dot(wb_mat * sample_xyz_offset(gid.x, gid.y, off.x, off.y) * u.exposure_mul, luma_w), 1e-5);
                    let n_ev = log2(n_l / 0.18);
                    let diff = n_ev - ev_c;
                    let w = rw * exp(-(diff * diff) * inv_2sig2);
                    sum_ev += n_ev * w;
                    sum_w += w;
                }
            }
            let base_ev = sum_ev / max(sum_w, 1e-5);
            let mid_weight = exp(-(ev_c * ev_c) / (2.0 * 1.8 * 1.8));
            let detail_ev = (ev_c - base_ev) * u.clarity * (0.45 + 0.95 * mid_weight);
            let delta_ev = tanh(detail_ev / 1.1) * 1.1;
            working = max(working * exp2(delta_ev), vec3<f32>(0.0));
        }
    }

    // Dehaze: dark-channel atmospheric veil removal/addition
    if (abs(u.dehaze) > 0.001) {
        let min_c = min(working.x, min(working.y, working.z));
        let t = clamp(1.0 - 0.75 * u.dehaze * clamp(min_c / (min_c + 0.18), 0.0, 1.0), 0.2, 2.0);
        let airlight = vec3<f32>(0.02 * max(u.dehaze, 0.0));
        working = max((working - airlight) / t + airlight * select(1.0, 0.0, u.dehaze > 0.0), vec3<f32>(0.0));
        if (u.dehaze < 0.0) {
            working += vec3<f32>(-u.dehaze * 0.06);
        }
    }

    // Scene-linear tonal & color grading
    working = apply_tone_shaping(working);

    // Convert Working Space -> Linear sRGB for display transform
    let to_srgb_mat = mat3x3<f32>(
        u.working_to_srgb_mat[0].xyz,
        u.working_to_srgb_mat[1].xyz,
        u.working_to_srgb_mat[2].xyz
    );
    var lin_srgb = to_srgb_mat * working;

    // Stage 10: Tone Mapping
    var display_lin: vec3<f32>;
    if (u.tone_mapper == 0u) {
        display_lin = agx_tonemap_srgb(lin_srgb);
    } else if (u.tone_mapper == 1u) {
        display_lin = sigmoid_tonemap(lin_srgb);
    } else {
        display_lin = clamp(lin_srgb, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    let output_uv = (vec2<f32>(
        f32(u.grain_offset_x + gid.x),
        f32(u.grain_offset_y + gid.y)
    ) + vec2<f32>(0.5)) / vec2<f32>(f32(u.render_width), f32(u.render_height));
    let vignette_edge = smoothstep(0.25, 1.0, length((output_uv - vec2<f32>(0.5)) * 2.0));
    display_lin *= exp2(u.vignette * 0.8 * vignette_edge);

    // Stage 11: sRGB OETF -> Tone Curve -> Rgba8Unorm
    var srgb = srgb_oetf_vec3(display_lin);
    if (u.has_tone_curve != 0u) {
        srgb = vec3<f32>(
            eval_curve_lut(srgb.x),
            eval_curve_lut(srgb.y),
            eval_curve_lut(srgb.z)
        );
    }
    if (u.grain > 0.001 || u.color_grain > 0.001) {
        let gx = u.grain_offset_x + gid.x;
        let gy = u.grain_offset_y + gid.y;
        var grain_delta = vec3<f32>(0.0);
        if (u.grain > 0.001) {
            let luma_noise = grain_hash(gx, gy) - 0.5;
            grain_delta += vec3<f32>(luma_noise * u.grain * 0.07);
        }
        if (u.color_grain > 0.001) {
            let r_noise = grain_hash(gx + 104729u, gy + 7919u) - 0.5;
            let g_noise = grain_hash(gx + 224737u, gy + 15485863u) - 0.5;
            let b_noise = grain_hash(gx + 350377u, gy + 32452843u) - 0.5;
            let chroma_raw = vec3<f32>(r_noise, g_noise, b_noise);
            let chroma_zero_mean = chroma_raw - vec3<f32>((chroma_raw.x + chroma_raw.y + chroma_raw.z) / 3.0);
            grain_delta += chroma_zero_mean * u.color_grain * 0.14;
        }
        srgb = clamp(srgb + grain_delta, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // Optional focus peaking ('K' shortcut): highlight high-frequency edges in bright green
    if (u.focus_peaking != 0u) {
        let c_y = xyz.y * u.exposure_mul;
        let n0_y = sample_xyz_offset(gid.x, gid.y, -1.0,  0.0).y * u.exposure_mul;
        let n1_y = sample_xyz_offset(gid.x, gid.y,  1.0,  0.0).y * u.exposure_mul;
        let n2_y = sample_xyz_offset(gid.x, gid.y,  0.0, -1.0).y * u.exposure_mul;
        let n3_y = sample_xyz_offset(gid.x, gid.y,  0.0,  1.0).y * u.exposure_mul;
        let lap = abs(4.0 * c_y - (n0_y + n1_y + n2_y + n3_y));
        let rel_edge = lap / max(c_y, 0.04);
        if (rel_edge > 0.30) {
            let strength = clamp((rel_edge - 0.30) * 2.5, 0.35, 0.95);
            srgb = mix(srgb, vec3<f32>(0.15, 1.0, 0.35), strength);
        }
    }

    // Optional clipping indicators ('J' shortcut)
    if (u.clipping_overlay != 0u) {
        if (srgb.x >= 0.996 || srgb.y >= 0.996 || srgb.z >= 0.996) {
            textureStore(output_tex, vec2<i32>(gid.xy), vec4<f32>(1.0, 0.12, 0.12, 1.0));
            return;
        }
        if (srgb.x <= 0.001 && srgb.y <= 0.001 && srgb.z <= 0.001) {
            textureStore(output_tex, vec2<i32>(gid.xy), vec4<f32>(0.15, 0.35, 1.0, 1.0));
            return;
        }
    }

    textureStore(output_tex, vec2<i32>(gid.xy), vec4<f32>(srgb, 1.0));
}
