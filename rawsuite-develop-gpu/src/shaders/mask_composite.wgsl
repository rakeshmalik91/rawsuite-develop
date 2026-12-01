@group(0) @binding(0) var base_image: texture_2d<f32>;
@group(0) @binding(1) var local_image: texture_2d<f32>;
@group(0) @binding(2) var mask_image: texture_2d<f32>;
@group(0) @binding(3) var output_image: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(16, 16, 1)
fn cs_main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let dimensions = textureDimensions(output_image);
    if (global_id.x >= dimensions.x || global_id.y >= dimensions.y) {
        return;
    }

    let coord = vec2<i32>(global_id.xy);
    let base = textureLoad(base_image, coord, 0);
    let local = textureLoad(local_image, coord, 0);
    let amount = textureLoad(mask_image, coord, 0).r;
    textureStore(output_image, coord, mix(base, local, amount));
}
