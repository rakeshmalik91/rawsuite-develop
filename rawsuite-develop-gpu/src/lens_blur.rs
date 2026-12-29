//! GPU depth-aware bokeh (Lens Blur) compute pipeline.

use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};

use crate::context::GpuContext;

/// Uniform payload matching `shaders/lens_blur.wgsl::LensBlurUniforms` (96 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct LensBlurUniforms {
    pub out_width: u32,
    pub out_height: u32,
    pub amount: f32,
    pub focal_depth: f32,
    pub focal_range: f32,
    pub bokeh_boost: f32,
    pub max_radius_px: f32,
    pub sample_count: u32,
    pub crop_rect: [f32; 4],
    pub rotation_rad: f32,
    pub rot_center_x: f32,
    pub rot_center_y: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub shear_x: f32,
    pub shear_y: f32,
    pub _pad0: f32,
    pub visualize_mode: u32,
    pub _pad1: u32,
    pub _pad2: u32,
    pub _pad3: u32,
}

impl Default for LensBlurUniforms {
    fn default() -> Self {
        Self {
            out_width: 1,
            out_height: 1,
            amount: 0.0,
            focal_depth: 0.25,
            focal_range: 0.12,
            bokeh_boost: 0.25,
            max_radius_px: 28.0,
            sample_count: 32,
            crop_rect: [0.0, 0.0, 1.0, 1.0],
            rotation_rad: 0.0,
            rot_center_x: 0.5,
            rot_center_y: 0.5,
            scale_x: 1.0,
            scale_y: 1.0,
            shear_x: 0.0,
            shear_y: 0.0,
            _pad0: 0.0,
            visualize_mode: 0,
            _pad1: 0,
            _pad2: 0,
            _pad3: 0,
        }
    }
}

pub struct LensBlurPipeline {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform_buffer: wgpu::Buffer,
}

impl LensBlurPipeline {
    pub fn new(ctx: &GpuContext) -> Self {
        let shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rawsuite_develop_lens_blur_wgsl"),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                    "shaders/lens_blur.wgsl"
                ))),
            });

        let sampler = ctx.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rawsuite_develop_lens_blur_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let uniform_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawsuite_develop_lens_blur_uniforms"),
            size: std::mem::size_of::<LensBlurUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout =
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("rawsuite_develop_lens_blur_bgl"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: std::num::NonZeroU64::new(
                                    std::mem::size_of::<LensBlurUniforms>() as u64,
                                ),
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Texture {
                                multisampled: false,
                                view_dimension: wgpu::TextureViewDimension::D2,
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Texture {
                                multisampled: false,
                                view_dimension: wgpu::TextureViewDimension::D2,
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 3,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 4,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::StorageTexture {
                                access: wgpu::StorageTextureAccess::WriteOnly,
                                format: wgpu::TextureFormat::Rgba8Unorm,
                                view_dimension: wgpu::TextureViewDimension::D2,
                            },
                            count: None,
                        },
                    ],
                });

        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rawsuite_develop_lens_blur_layout"),
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });

        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("rawsuite_develop_lens_blur_pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("cs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        Self {
            pipeline,
            bind_group_layout,
            sampler,
            uniform_buffer,
        }
    }

    pub fn execute(
        &self,
        ctx: &GpuContext,
        input: &wgpu::Texture,
        depth: &wgpu::Texture,
        output: &wgpu::Texture,
        uniforms: &LensBlurUniforms,
    ) {
        ctx.queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(uniforms));

        let input_view = input.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
        let output_view = output.create_view(&wgpu::TextureViewDescriptor::default());

        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rawsuite_develop_lens_blur_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&input_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&output_view),
                },
            ],
        });

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rawsuite_develop_lens_blur_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rawsuite_develop_lens_blur_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(
                uniforms.out_width.div_ceil(16),
                uniforms.out_height.div_ceil(16),
                1,
            );
        }
        ctx.queue.submit(std::iter::once(encoder.finish()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{create_output_texture, readback_rgba8};

    fn upload_tex(
        ctx: &GpuContext,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        bpp: u32,
        data: &[u8],
    ) -> wgpu::Texture {
        let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("lens_blur_test_tex"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        ctx.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * bpp),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        tex
    }

    #[test]
    fn lens_blur_uniforms_is_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<LensBlurUniforms>(), 96);
        assert_eq!(std::mem::size_of::<LensBlurUniforms>() % 16, 0);
    }

    #[test]
    fn gpu_lens_blur_identity_and_edge_rejection() {
        let Ok(ctx) = GpuContext::new_blocking() else {
            return;
        };
        let (w, h) = (16u32, 16u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        let mut depth = vec![0u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                let o = idx * 4;
                if x < 8 {
                    // Sharp foreground (red) at depth 20
                    rgba[o] = 220;
                    rgba[o + 1] = 20;
                    rgba[o + 2] = 20;
                    rgba[o + 3] = 255;
                    depth[idx] = 20;
                } else {
                    // Background (checker of blue & cyan) at depth 240
                    let bright = (x + y) % 2 == 0;
                    rgba[o] = 0;
                    rgba[o + 1] = if bright { 220 } else { 40 };
                    rgba[o + 2] = 220;
                    rgba[o + 3] = 255;
                    depth[idx] = 240;
                }
            }
        }

        let input_tex = upload_tex(&ctx, wgpu::TextureFormat::Rgba8Unorm, w, h, 4, &rgba);
        let depth_tex = upload_tex(&ctx, wgpu::TextureFormat::R8Unorm, w, h, 1, &depth);
        let out_tex = create_output_texture(&ctx, w, h);
        let pipeline = LensBlurPipeline::new(&ctx);

        // 1. Identity when amount == 0
        let uniforms_id = LensBlurUniforms {
            out_width: w,
            out_height: h,
            amount: 0.0,
            focal_depth: 20.0 / 255.0,
            focal_range: 0.1,
            bokeh_boost: 0.0,
            max_radius_px: 6.0,
            sample_count: 16,
            ..Default::default()
        };
        pipeline.execute(&ctx, &input_tex, &depth_tex, &out_tex, &uniforms_id);
        let got_id = readback_rgba8(&ctx, &out_tex, w, h).unwrap();
        assert_eq!(got_id, rgba, "amount=0 must be identity");

        // 2. Blur background while keeping foreground sharp and free of blue bleed
        let uniforms_blur = LensBlurUniforms {
            amount: 1.0,
            ..uniforms_id
        };
        pipeline.execute(&ctx, &input_tex, &depth_tex, &out_tex, &uniforms_blur);
        let got_blur = readback_rgba8(&ctx, &out_tex, w, h).unwrap();

        // Foreground pixel near the edge (x=7, y=8) stays pure red
        let fg = ((8 * w + 7) * 4) as usize;
        assert_eq!(&got_blur[fg..fg + 3], &[220, 20, 20]);

        // Background pixel (x=12, y=8) blends green channel between 40 and 220
        let bg = ((8 * w + 12) * 4) as usize;
        assert!(
            got_blur[bg + 1] > 70 && got_blur[bg + 1] < 190,
            "expected blurred green channel, got {}",
            got_blur[bg + 1]
        );
        // Background pixel right at edge (x=8, y=8) resists red foreground bleed
        let bg_edge = ((8 * w + 8) * 4) as usize;
        assert!(
            got_blur[bg_edge] < 40,
            "expected edge rejection to limit red bleed onto background, got {}",
            got_blur[bg_edge]
        );
    }
}
