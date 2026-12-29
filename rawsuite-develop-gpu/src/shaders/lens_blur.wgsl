struct LensBlurUniforms {
    out_width: u32,
    out_height: u32,
    amount: f32,        // 0.0..=1.0
    focal_depth: f32,   // 0.0 = near, 1.0 = far
    focal_range: f32,   // 0.0..=0.5 half-width of in-focus band
    bokeh_boost: f32,   // 0.0..=1.0 specular highlight boost
    max_radius_px: f32, // maximum bokeh radius in pixels
    sample_count: u32,  // 32 for preview, 64 for export
    // Crop rect (x, y, width, height) in normalized source UVs
    crop_rect: vec4<f32>,
    rotation_rad: f32,
    rot_center_x: f32,
    rot_center_y: f32,
    scale_x: f32,
    scale_y: f32,
    shear_x: f32,
    shear_y: f32,
    _pad0: f32,
    visualize_mode: u32, // 0 = blur, 1 = depth overlay, 2 = focus band overlay
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
}

@group(0) @binding(0) var<uniform> u: LensBlurUniforms;
@group(0) @binding(1) var input_tex: texture_2d<f32>;
@group(0) @binding(2) var depth_tex: texture_2d<f32>;
@group(0) @binding(3) var tex_sampler: sampler;
@group(0) @binding(4) var output_tex: texture_storage_2d<rgba8unorm, write>;

const GOLDEN_ANGLE: f32 = 2.39996323;

fn output_uv_to_source_uv(uv_base: vec2<f32>) -> vec2<f32> {
    var uv = u.crop_rect.xy + uv_base * u.crop_rect.zw;
    let aspect = f32(u.out_width) / f32(max(u.out_height, 1u));
    let center = vec2<f32>(u.rot_center_x, u.rot_center_y);

    if (abs(u.rotation_rad) > 1e-5) {
        var p = uv - center;
        p.x *= aspect;
        let c = cos(u.rotation_rad);
        let s = sin(u.rotation_rad);
        let r = vec2<f32>(p.x * c - p.y * s, p.x * s + p.y * c);
        uv = vec2<f32>(r.x / aspect, r.y) + center;
    }

    if (abs(u.scale_x - 1.0) > 1e-5 || abs(u.scale_y - 1.0) > 1e-5
        || abs(u.shear_x) > 1e-5 || abs(u.shear_y) > 1e-5) {
        let p = vec2<f32>((uv.x - center.x) * aspect, uv.y - center.y);
        let det = max(u.scale_x * u.scale_y - u.shear_x * u.shear_y, 0.05);
        let src = vec2<f32>(
            (u.scale_y * p.x - u.shear_x * p.y) / det,
            (-u.shear_y * p.x + u.scale_x * p.y) / det
        );
        uv = vec2<f32>(src.x / aspect, src.y) + center;
    }
    return uv;
}

fn signed_coc(depth: f32) -> f32 {
    let dist = depth - u.focal_depth;
    let ad = abs(dist);
    if (ad <= u.focal_range) {
        return 0.0;
    }
    let denom = max(1.0 - u.focal_range, 0.05);
    let mag = clamp((ad - u.focal_range) / denom, 0.0, 1.0);
    return select(-mag, mag, dist >= 0.0);
}

fn depth_colormap(d: f32) -> vec3<f32> {
    // Near (0.0) = warm amber/red, Mid = green/cyan, Far (1.0) = deep blue
    let t = clamp(d, 0.0, 1.0);
    let r = clamp(1.4 - 2.4 * t, 0.0, 1.0);
    let g = clamp(1.0 - 2.0 * abs(t - 0.5), 0.0, 1.0);
    let b = clamp(2.0 * t - 0.4, 0.0, 1.0);
    return vec3<f32>(r, g, b);
}

@compute @workgroup_size(16, 16, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.out_width || gid.y >= u.out_height) {
        return;
    }
    let dims = vec2<f32>(f32(u.out_width), f32(u.out_height));
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / dims;
    let src_uv = clamp(output_uv_to_source_uv(uv), vec2<f32>(0.0), vec2<f32>(1.0));

    let center_rgba = textureSampleLevel(input_tex, tex_sampler, uv, 0.0);
    let center_depth = textureSampleLevel(depth_tex, tex_sampler, src_uv, 0.0).r;

    if (u.visualize_mode == 1u) {
        let cmap = depth_colormap(center_depth);
        let blended = mix(center_rgba.rgb, cmap, 0.65);
        textureStore(output_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(blended, center_rgba.a));
        return;
    }
    if (u.visualize_mode == 2u) {
        let coc_abs = abs(signed_coc(center_depth));
        let in_focus = 1.0 - clamp(coc_abs * 4.0, 0.0, 1.0);
        let tint = vec3<f32>(0.15, 0.95, 0.45);
        let blended = mix(center_rgba.rgb, tint, in_focus * 0.45);
        textureStore(output_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(blended, center_rgba.a));
        return;
    }

    let center_coc = signed_coc(center_depth);
    let radius_px = abs(center_coc) * u.amount * u.max_radius_px;

    if (u.amount <= 0.001 || radius_px < 0.35 || u.sample_count == 0u) {
        textureStore(output_tex, vec2<i32>(i32(gid.x), i32(gid.y)), center_rgba);
        return;
    }

    let inv_dims = vec2<f32>(1.0) / dims;
    let count = max(u.sample_count, 8u);
    let boost = clamp(u.bokeh_boost, 0.0, 1.0) * 3.0;

    var acc = center_rgba.rgb;
    var wsum = 1.0;

    for (var i: u32 = 1u; i <= count; i = i + 1u) {
        let frac = sqrt((f32(i) - 0.5) / f32(count));
        let theta = f32(i) * GOLDEN_ANGLE;
        let offset_px = vec2<f32>(cos(theta), sin(theta)) * (frac * radius_px);
        let suv = clamp(uv + offset_px * inv_dims, vec2<f32>(0.0), vec2<f32>(1.0));
        let d_suv = clamp(output_uv_to_source_uv(suv), vec2<f32>(0.0), vec2<f32>(1.0));

        let s_rgb = textureSampleLevel(input_tex, tex_sampler, suv, 0.0).rgb;
        let s_depth = textureSampleLevel(depth_tex, tex_sampler, d_suv, 0.0).r;
        let s_coc = signed_coc(s_depth);

        // Edge-aware rejection:
        // Do not let a sharp foreground pixel bleed onto a blurred background pixel.
        var w = 1.0;
        if (center_depth > u.focal_depth + u.focal_range && s_depth < center_depth - 0.04) {
            let s_rad = abs(s_coc) * u.amount * u.max_radius_px;
            if (s_rad < frac * radius_px * 0.85) {
                w = 0.05;
            }
        }
        // When on a sharp foreground pixel, never gather from far behind it.
        if (abs(center_coc) < 0.1 && s_depth > center_depth + 0.06) {
            w = 0.0;
        }

        // Specular bokeh highlight boost on bright out-of-focus pixels.
        if (boost > 0.001 && w > 0.0) {
            let luma = dot(s_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
            let hi = max(luma - 0.55, 0.0);
            w *= 1.0 + hi * hi * boost;
        }

        acc += s_rgb * w;
        wsum += w;
    }

    let out_rgb = acc / max(wsum, 1e-5);
    textureStore(output_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(out_rgb, center_rgba.a));
}
