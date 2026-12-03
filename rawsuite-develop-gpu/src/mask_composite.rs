use std::borrow::Cow;

use crate::context::GpuContext;

pub struct MaskCompositePipeline {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl MaskCompositePipeline {
    pub fn new(ctx: &GpuContext) -> Self {
        let shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rawsuite_develop_mask_composite_wgsl"),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                    "shaders/mask_composite.wgsl"
                ))),
            });
        let bind_group_layout =
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("rawsuite_develop_mask_composite_bgl"),
                    entries: &[
                        sampled_texture_layout_entry(0),
                        sampled_texture_layout_entry(1),
                        sampled_texture_layout_entry(2),
                        wgpu::BindGroupLayoutEntry {
                            binding: 3,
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
                label: Some("rawsuite_develop_mask_composite_layout"),
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("rawsuite_develop_mask_composite_pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("cs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        Self {
            pipeline,
            bind_group_layout,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute(
        &self,
        ctx: &GpuContext,
        base: &wgpu::Texture,
        local: &wgpu::Texture,
        mask: &wgpu::Texture,
        output: &wgpu::Texture,
        width: u32,
        height: u32,
    ) {
        let base_view = base.create_view(&wgpu::TextureViewDescriptor::default());
        let local_view = local.create_view(&wgpu::TextureViewDescriptor::default());
        let mask_view = mask.create_view(&wgpu::TextureViewDescriptor::default());
        let output_view = output.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rawsuite_develop_mask_composite_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                texture_entry(0, &base_view),
                texture_entry(1, &local_view),
                texture_entry(2, &mask_view),
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&output_view),
                },
            ],
        });
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rawsuite_develop_mask_composite_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rawsuite_develop_mask_composite_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
        }
        ctx.queue.submit(std::iter::once(encoder.finish()));
    }
}

fn sampled_texture_layout_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            multisampled: false,
            view_dimension: wgpu::TextureViewDimension::D2,
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
        },
        count: None,
    }
}

fn texture_entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{create_output_texture, readback_rgba8};

    fn upload_texture(
        ctx: &GpuContext,
        format: wgpu::TextureFormat,
        bytes_per_pixel: u32,
        data: &[u8],
    ) -> wgpu::Texture {
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mask_composite_test_input"),
            size: wgpu::Extent3d {
                width: 2,
                height: 1,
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
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(2 * bytes_per_pixel),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 2,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        texture
    }

    #[test]
    fn compute_composites_only_covered_pixels() {
        let Ok(ctx) = GpuContext::new_blocking() else {
            return;
        };
        let base = upload_texture(
            &ctx,
            wgpu::TextureFormat::Rgba8Unorm,
            4,
            &[10, 20, 30, 255, 40, 50, 60, 255],
        );
        let local = upload_texture(
            &ctx,
            wgpu::TextureFormat::Rgba8Unorm,
            4,
            &[110, 120, 130, 255, 140, 150, 160, 255],
        );
        let mask = upload_texture(&ctx, wgpu::TextureFormat::R8Unorm, 1, &[0, 255]);
        let output = create_output_texture(&ctx, 2, 1);
        let pipeline = MaskCompositePipeline::new(&ctx);
        pipeline.execute(&ctx, &base, &local, &mask, &output, 2, 1);

        assert_eq!(
            readback_rgba8(&ctx, &output, 2, 1).unwrap(),
            vec![10, 20, 30, 255, 140, 150, 160, 255]
        );
    }
}
