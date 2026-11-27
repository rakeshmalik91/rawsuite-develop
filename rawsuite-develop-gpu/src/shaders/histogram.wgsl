// RawSuite: Develop GPU Compute Histogram (256 bins x 4 channels: R, G, B, Luma)

struct HistParams {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> hp: HistParams;
@group(0) @binding(1) var input_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> bins: array<atomic<u32>, 1024>;

@compute @workgroup_size(16, 16, 1)
fn cs_histogram(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= hp.width || gid.y >= hp.height) {
        return;
    }

    let c = textureLoad(input_tex, vec2<i32>(gid.xy), 0);
    let r = u32(clamp(c.x * 255.0 + 0.5, 0.0, 255.0));
    let g = u32(clamp(c.y * 255.0 + 0.5, 0.0, 255.0));
    let b = u32(clamp(c.z * 255.0 + 0.5, 0.0, 255.0));
    let luma_f = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
    let l = u32(clamp(luma_f * 255.0 + 0.5, 0.0, 255.0));

    atomicAdd(&bins[r], 1u);
    atomicAdd(&bins[256u + g], 1u);
    atomicAdd(&bins[512u + b], 1u);
    atomicAdd(&bins[768u + l], 1u);
}
