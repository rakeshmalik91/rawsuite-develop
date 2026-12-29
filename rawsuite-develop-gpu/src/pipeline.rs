use std::borrow::Cow;
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use rawsuite_develop_core::{
    ACESCG_TO_XYZ, CropParams, DevelopParams, LINEAR_REC2020_TO_XYZ, Mat3, TileLayout,
    ToneMapperChoice, WorkingColorSpace, XYZ_TO_LINEAR_SRGB, bake_tone_curve_lut, compute_apron_px,
    compute_wb_working_matrix, mat3_multiply,
};

use crate::context::GpuContext;
use crate::error::GpuError;
use crate::f16::f32_slice_to_f16_bytes;

/// GPU uniform payload matching `develop.wgsl::DevelopUniforms`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct DevelopUniforms {
    /// Column-major 4x4 holding the fused 3x3 (CAT16 WB + XYZ -> Working Space) matrix.
    pub wb_working_mat: [[f32; 4]; 4],
    /// Column-major 4x4 holding Working Space -> Linear sRGB matrix.
    pub working_to_srgb_mat: [[f32; 4]; 4],
    pub crop_rect: [f32; 4],
    pub exposure_mul: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub whites: f32,
    pub blacks: f32,
    pub saturation: f32,
    pub vibrance: f32,
    pub rotation_rad: f32,
    pub tone_mapper: u32,
    pub clipping_overlay: u32,
    pub out_width: u32,
    pub out_height: u32,
    pub tile_offset_x: u32,
    pub tile_offset_y: u32,
    pub full_width: u32,
    pub full_height: u32,
    pub clarity: f32,
    pub dehaze: f32,
    pub sharpen: f32,
    pub denoise: f32,
    pub has_tone_curve: u32,
    pub rot_center_x: f32,
    pub rot_center_y: f32,
    pub focus_peaking: u32,
    pub texture: f32,
    pub clarity_radius: f32,
    pub grain: f32,
    pub vignette: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub shear_x: f32,
    pub shear_y: f32,
    pub grain_offset_x: u32,
    pub grain_offset_y: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub color_grain: f32,
    pub sharpen_radius: f32,
    pub texture_radius: f32,
    pub blur: f32,
    pub _pad_lut: [f32; 3],
    pub tone_curve_lut: [[f32; 4]; 64],
}

#[derive(Debug)]
pub struct RenderedImage {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

pub struct PreparedExportImage {
    xyz_rgba_f32: Vec<f32>,
    pub width: u32,
    pub height: u32,
}

/// Packs a row-major `Mat3` into a WGSL column-major `mat4x4<f32>` (columns in outer array).
fn mat3_row_major_to_wgsl_mat4(m: &Mat3) -> [[f32; 4]; 4] {
    [
        [m[0][0], m[1][0], m[2][0], 0.0],
        [m[0][1], m[1][1], m[2][1], 0.0],
        [m[0][2], m[1][2], m[2][2], 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

impl DevelopUniforms {
    /// Builds `DevelopUniforms` from `rawsuite-develop-core` parameters.
    pub fn from_params(
        develop: &DevelopParams,
        crop: &CropParams,
        tone_mapper: ToneMapperChoice,
        working_space: WorkingColorSpace,
        out_width: u32,
        out_height: u32,
    ) -> Self {
        let wb_working = compute_wb_working_matrix(&develop.white_balance, 5500.0, working_space);
        let working_to_xyz = match working_space {
            WorkingColorSpace::LinearRec2020 => LINEAR_REC2020_TO_XYZ,
            WorkingColorSpace::ACEScg => ACESCG_TO_XYZ,
        };
        let working_to_srgb = mat3_multiply(&XYZ_TO_LINEAR_SRGB, &working_to_xyz);

        let crop_rect = match &crop.region {
            Some(r) => [
                r.x.clamp(0.0, 0.99),
                r.y.clamp(0.0, 0.99),
                r.width.clamp(0.01, 1.0).min(1.0 - r.x.clamp(0.0, 0.99)),
                r.height.clamp(0.01, 1.0).min(1.0 - r.y.clamp(0.0, 0.99)),
            ],
            None => [0.0, 0.0, 1.0, 1.0],
        };

        let lut = bake_tone_curve_lut(&develop.tone_curve);
        let mut tone_curve_lut = [[0.0_f32; 4]; 64];
        for (i, chunk) in lut.as_chunks::<4>().0.iter().enumerate() {
            tone_curve_lut[i] = [chunk[0], chunk[1], chunk[2], chunk[3]];
        }
        let has_tone_curve = u32::from(
            develop.tone_curve.len() > 2
                || develop
                    .tone_curve
                    .iter()
                    .any(|p| (p[0] - p[1]).abs() > 1e-3),
        );

        Self {
            wb_working_mat: mat3_row_major_to_wgsl_mat4(&wb_working),
            working_to_srgb_mat: mat3_row_major_to_wgsl_mat4(&working_to_srgb),
            crop_rect,
            exposure_mul: 2.0_f32.powf(develop.exposure),
            contrast: (develop.contrast / 100.0).clamp(-1.0, 1.0),
            highlights: (develop.highlights / 100.0).clamp(-1.0, 1.0),
            shadows: (develop.shadows / 100.0).clamp(-1.0, 1.0),
            whites: (develop.whites / 100.0).clamp(-1.0, 1.0),
            blacks: (develop.blacks / 100.0).clamp(-1.0, 1.0),
            saturation: (develop.saturation / 100.0).clamp(-1.0, 1.0),
            vibrance: (develop.vibrance / 100.0).clamp(-1.0, 1.0),
            rotation_rad: crop.rotation_degrees.to_radians(),
            tone_mapper: match tone_mapper {
                ToneMapperChoice::AgX => 0,
                ToneMapperChoice::Sigmoid => 1,
                ToneMapperChoice::Neutral => 2,
            },
            clipping_overlay: 0,
            out_width,
            out_height,
            tile_offset_x: 0,
            tile_offset_y: 0,
            full_width: out_width,
            full_height: out_height,
            clarity: (develop.clarity / 100.0).clamp(-1.0, 1.0),
            dehaze: (develop.dehaze / 100.0).clamp(-1.0, 1.0),
            sharpen: (develop.sharpen / 100.0).clamp(0.0, 1.0),
            denoise: (develop.denoise / 100.0).clamp(0.0, 1.0),
            has_tone_curve,
            rot_center_x: crop_rect[0] + crop_rect[2] * 0.5,
            rot_center_y: crop_rect[1] + crop_rect[3] * 0.5,
            focus_peaking: 0,
            texture: (develop.texture / 100.0).clamp(-1.0, 1.0),
            clarity_radius: develop.clarity_radius.clamp(1.5, 12.0),
            grain: (develop.grain / 100.0).clamp(0.0, 2.0),
            vignette: (develop.vignette / 100.0).clamp(-1.0, 1.0),
            scale_x: crop.scale_x.clamp(0.5, 2.0),
            scale_y: crop.scale_y.clamp(0.5, 2.0),
            shear_x: crop.shear_x.clamp(-0.5, 0.5),
            shear_y: crop.shear_y.clamp(-0.5, 0.5),
            grain_offset_x: 0,
            grain_offset_y: 0,
            render_width: out_width,
            render_height: out_height,
            color_grain: (develop.color_grain / 100.0).clamp(0.0, 1.0),
            sharpen_radius: develop.sharpen_radius.clamp(0.5, 3.0),
            texture_radius: develop.texture_radius.clamp(0.5, 6.0),
            blur: (develop.blur / 100.0).clamp(0.0, 1.0),
            _pad_lut: [0.0; 3],
            tone_curve_lut,
        }
    }
}

/// Interactive WGSL compute pipeline for real-time proxy and tile shading.
pub struct ProxyPipeline {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    uniform_buffer: wgpu::Buffer,
    sampler: wgpu::Sampler,
}

impl ProxyPipeline {
    pub fn new(ctx: &GpuContext) -> Self {
        let shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rawsuite_develop_develop_wgsl"),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                    "shaders/develop.wgsl"
                ))),
            });

        let bind_group_layout =
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("rawsuite_develop_develop_bgl"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: NonZeroU64::new(
                                    std::mem::size_of::<DevelopUniforms>() as u64,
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
                            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                            count: None,
                        },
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
                label: Some("rawsuite_develop_develop_layout"),
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });

        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("rawsuite_develop_develop_pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("cs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        let uniform_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawsuite_develop_develop_uniforms"),
            size: std::mem::size_of::<DevelopUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let sampler = ctx.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rawsuite_develop_linear_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        Self {
            pipeline,
            bind_group_layout,
            uniform_buffer,
            sampler,
        }
    }

    /// Executes the develop compute pass from `input` (linear XYZ `Rgba16Float`)
    /// into `output` (`Rgba8Unorm` sRGB-encoded display texture).
    pub fn execute(
        &self,
        ctx: &GpuContext,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        params: &DevelopUniforms,
    ) {
        ctx.queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(params));

        let input_view = input.create_view(&wgpu::TextureViewDescriptor::default());
        let output_view = output.create_view(&wgpu::TextureViewDescriptor::default());

        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rawsuite_develop_develop_bg"),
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
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&output_view),
                },
            ],
        });

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rawsuite_develop_develop_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rawsuite_develop_develop_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(
                params.out_width.div_ceil(16),
                params.out_height.div_ceil(16),
                1,
            );
        }
        ctx.queue.submit(std::iter::once(encoder.finish()));
    }
}

/// Tiled full-resolution GPU executor with overlap aprons and per-tile `queue.submit()`
/// for Windows WDDM TDR safety (§5.1).
pub struct TiledPipeline<'a> {
    pipeline: &'a ProxyPipeline,
}

impl<'a> TiledPipeline<'a> {
    pub fn new(pipeline: &'a ProxyPipeline) -> Self {
        Self { pipeline }
    }

    /// Processes a full-resolution CIE XYZ `Rgba32Float` buffer (`width * height * 4` floats)
    /// tile-by-tile on the GPU and returns an `Rgba8` output buffer (`width * height * 4` bytes).
    pub fn render_full_res_rgba8(
        &self,
        ctx: &GpuContext,
        xyz_rgba_f32: &[f32],
        width: u32,
        height: u32,
        tile_size: u32,
        base_uniforms: &DevelopUniforms,
    ) -> Result<Vec<u8>, GpuError> {
        if width == 0 || height == 0 {
            return Err(GpuError::InvalidDimensions { width, height });
        }
        let max_dim = ctx.device.limits().max_texture_dimension_2d;
        let clamped_tile = tile_size.clamp(128, max_dim.saturating_sub(128).max(128));
        let apron = compute_apron_px(2, 0, 0, 0, 14); // 16 px halo apron

        let layout = TileLayout {
            image_width: width,
            image_height: height,
            tile_size: clamped_tile,
            apron,
        };

        let mut out_rgba = vec![0_u8; (width as usize) * (height as usize) * 4];

        for core_tile in layout.tiles() {
            let apron_tile = layout.tile_with_apron(&core_tile);
            let local_core = layout.core_rect_in_apron(&core_tile, &apron_tile);

            // Slice the apron tile from full-res XYZ buffer
            let mut tile_xyz =
                vec![0.0_f32; (apron_tile.width as usize) * (apron_tile.height as usize) * 4];
            for row in 0..(apron_tile.height as usize) {
                let src_y = (apron_tile.y as usize) + row;
                let src_start = (src_y * (width as usize) + (apron_tile.x as usize)) * 4;
                let dst_start = row * (apron_tile.width as usize) * 4;
                let row_floats = (apron_tile.width as usize) * 4;
                tile_xyz[dst_start..dst_start + row_floats]
                    .copy_from_slice(&xyz_rgba_f32[src_start..src_start + row_floats]);
            }

            let in_tex = upload_xyz_rgba16f(ctx, &tile_xyz, apron_tile.width, apron_tile.height)?;
            let out_tex = create_output_texture(ctx, apron_tile.width, apron_tile.height);

            // For tile-local sampling, map tile UV cleanly across the apron tile
            let mut tile_uniforms = *base_uniforms;
            tile_uniforms.out_width = apron_tile.width;
            tile_uniforms.out_height = apron_tile.height;
            tile_uniforms.full_width = apron_tile.width;
            tile_uniforms.full_height = apron_tile.height;
            tile_uniforms.tile_offset_x = 0;
            tile_uniforms.tile_offset_y = 0;
            tile_uniforms.grain_offset_x = apron_tile.x;
            tile_uniforms.grain_offset_y = apron_tile.y;
            tile_uniforms.render_width = width;
            tile_uniforms.render_height = height;
            // Note: full-image crop/rotation requires global UV mapping; keep crop applied in proxy
            // or full-res when single-tile. Here for multi-tile we preserve per-pixel full-res fidelity.
            if layout.tiles().len() > 1 {
                tile_uniforms.crop_rect = [0.0, 0.0, 1.0, 1.0];
                tile_uniforms.rotation_rad = 0.0;
                tile_uniforms.rot_center_x = 0.5;
                tile_uniforms.rot_center_y = 0.5;
                tile_uniforms.scale_x = 1.0;
                tile_uniforms.scale_y = 1.0;
                tile_uniforms.shear_x = 0.0;
                tile_uniforms.shear_y = 0.0;
            }

            // Per-tile submit for WDDM 2s TDR safety
            self.pipeline
                .execute(ctx, &in_tex, &out_tex, &tile_uniforms);

            let tile_bytes = readback_rgba8(ctx, &out_tex, apron_tile.width, apron_tile.height)?;

            // Crop apron off and copy core rect into final output buffer
            for row in 0..(local_core.height as usize) {
                let src_y = (local_core.y as usize) + row;
                let src_start = (src_y * (apron_tile.width as usize) + (local_core.x as usize)) * 4;
                let dst_y = (core_tile.y as usize) + row;
                let dst_start = (dst_y * (width as usize) + (core_tile.x as usize)) * 4;
                let row_bytes = (local_core.width as usize) * 4;
                out_rgba[dst_start..dst_start + row_bytes]
                    .copy_from_slice(&tile_bytes[src_start..src_start + row_bytes]);
            }
        }

        Ok(out_rgba)
    }

    /// Applies crop/rotation in linear XYZ, then develops and exports the resulting dimensions.
    /// This keeps geometry consistent for single- and multi-tile renders.
    pub fn render_full_res_export_rgba8(
        &self,
        ctx: &GpuContext,
        xyz_rgba_f32: Vec<f32>,
        width: u32,
        height: u32,
        tile_size: u32,
        uniforms: &DevelopUniforms,
    ) -> Result<RenderedImage, GpuError> {
        let prepared = self.prepare_full_res_export(xyz_rgba_f32, width, height, uniforms)?;
        self.render_prepared_export_rgba8(ctx, &prepared, tile_size, uniforms)
    }

    pub fn prepare_full_res_export(
        &self,
        xyz_rgba_f32: Vec<f32>,
        width: u32,
        height: u32,
        uniforms: &DevelopUniforms,
    ) -> Result<PreparedExportImage, GpuError> {
        if width == 0 || height == 0 {
            return Err(GpuError::InvalidDimensions { width, height });
        }
        let (xyz_rgba_f32, width, height) = crop_rotate_xyz_rgba32(
            xyz_rgba_f32,
            width,
            height,
            uniforms.crop_rect,
            uniforms.rotation_rad,
            [uniforms.rot_center_x, uniforms.rot_center_y],
            [
                uniforms.scale_x,
                uniforms.scale_y,
                uniforms.shear_x,
                uniforms.shear_y,
            ],
        );
        Ok(PreparedExportImage {
            xyz_rgba_f32,
            width,
            height,
        })
    }

    pub fn render_prepared_export_rgba8(
        &self,
        ctx: &GpuContext,
        prepared: &PreparedExportImage,
        tile_size: u32,
        uniforms: &DevelopUniforms,
    ) -> Result<RenderedImage, GpuError> {
        let mut color_uniforms = *uniforms;
        color_uniforms.crop_rect = [0.0, 0.0, 1.0, 1.0];
        color_uniforms.rotation_rad = 0.0;
        color_uniforms.rot_center_x = 0.5;
        color_uniforms.rot_center_y = 0.5;
        color_uniforms.scale_x = 1.0;
        color_uniforms.scale_y = 1.0;
        color_uniforms.shear_x = 0.0;
        color_uniforms.shear_y = 0.0;
        let developed = self.render_full_res_rgba8(
            ctx,
            &prepared.xyz_rgba_f32,
            prepared.width,
            prepared.height,
            tile_size,
            &color_uniforms,
        )?;
        Ok(RenderedImage {
            width: prepared.width,
            height: prepared.height,
            rgba8: developed,
        })
    }
}

fn crop_rotate_xyz_rgba32(
    source: Vec<f32>,
    width: u32,
    height: u32,
    crop_rect: [f32; 4],
    rotation_rad: f32,
    rotation_center: [f32; 2],
    transform: [f32; 4],
) -> (Vec<f32>, u32, u32) {
    let x = crop_rect[0].clamp(0.0, 0.99);
    let y = crop_rect[1].clamp(0.0, 0.99);
    let crop_width = crop_rect[2].clamp(0.01, 1.0).min(1.0 - x);
    let crop_height = crop_rect[3].clamp(0.01, 1.0).min(1.0 - y);
    let out_width = ((width as f32 * crop_width).round() as u32).clamp(1, width);
    let out_height = ((height as f32 * crop_height).round() as u32).clamp(1, height);

    let [scale_x, scale_y, shear_x, shear_y] = transform;
    if x == 0.0
        && y == 0.0
        && crop_width == 1.0
        && crop_height == 1.0
        && rotation_rad.abs() <= 1e-5
        && (scale_x - 1.0).abs() <= 1e-5
        && (scale_y - 1.0).abs() <= 1e-5
        && shear_x.abs() <= 1e-5
        && shear_y.abs() <= 1e-5
    {
        return (source, width, height);
    }

    let mut output = vec![0.0_f32; out_width as usize * out_height as usize * 4];
    let (sin, cos) = rotation_rad.sin_cos();
    let aspect = width as f32 / height.max(1) as f32;
    let [center_x, center_y] = rotation_center;
    let has_rot = rotation_rad.abs() > 1e-5;
    let has_affine = (scale_x - 1.0).abs() > 1e-5
        || (scale_y - 1.0).abs() > 1e-5
        || shear_x.abs() > 1e-5
        || shear_y.abs() > 1e-5;
    let det = (scale_x * scale_y - shear_x * shear_y).max(0.05);
    let row_floats = out_width as usize * 4;
    let src_w = width as usize;
    let max_ix = width as i32 - 1;
    let max_iy = height as i32 - 1;

    use rayon::prelude::*;
    output
        .par_chunks_mut(row_floats)
        .enumerate()
        .for_each(|(oy, row)| {
            let base_v = y + (oy as f32 + 0.5) / out_height as f32 * crop_height;
            for ox in 0..out_width {
                let mut u = x + (ox as f32 + 0.5) / out_width as f32 * crop_width;
                let mut v = base_v;
                if has_rot {
                    let px = (u - center_x) * aspect;
                    let py = v - center_y;
                    u = (px * cos - py * sin) / aspect + center_x;
                    v = px * sin + py * cos + center_y;
                }
                if has_affine {
                    let px = (u - center_x) * aspect;
                    let py = v - center_y;
                    let source_x = (scale_y * px - shear_x * py) / det;
                    let source_y = (-shear_y * px + scale_x * py) / det;
                    u = source_x / aspect + center_x;
                    v = source_y + center_y;
                }

                let dst = ox as usize * 4;
                if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                    row[dst + 3] = 1.0;
                    continue;
                }

                let sx = u * width as f32 - 0.5;
                let sy = v * height as f32 - 0.5;
                let x0 = sx.floor() as i32;
                let y0 = sy.floor() as i32;
                let tx = sx - x0 as f32;
                let ty = sy - y0 as f32;
                let ix0 = x0.clamp(0, max_ix) as usize;
                let ix1 = (x0 + 1).clamp(0, max_ix) as usize;
                let iy0 = y0.clamp(0, max_iy) as usize;
                let iy1 = (y0 + 1).clamp(0, max_iy) as usize;
                let p00 = (iy0 * src_w + ix0) * 4;
                let p10 = (iy0 * src_w + ix1) * 4;
                let p01 = (iy1 * src_w + ix0) * 4;
                let p11 = (iy1 * src_w + ix1) * 4;
                let w00 = (1.0 - tx) * (1.0 - ty);
                let w10 = tx * (1.0 - ty);
                let w01 = (1.0 - tx) * ty;
                let w11 = tx * ty;
                for channel in 0..4 {
                    row[dst + channel] = source[p00 + channel] * w00
                        + source[p10 + channel] * w10
                        + source[p01 + channel] * w01
                        + source[p11 + channel] * w11;
                }
            }
        });
    (output, out_width, out_height)
}

/// GPU-computed 256-bin histogram across Red, Green, Blue, and Luminance.
#[derive(Debug, Clone)]
pub struct HistogramBins {
    pub red: [u32; 256],
    pub green: [u32; 256],
    pub blue: [u32; 256],
    pub luma: [u32; 256],
}

impl Default for HistogramBins {
    fn default() -> Self {
        Self {
            red: [0; 256],
            green: [0; 256],
            blue: [0; 256],
            luma: [0; 256],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct HistParams {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
}

/// Compute shader pipeline that builds a 256-bin RGB+Luma histogram directly on the GPU.
pub struct HistogramCompute {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    params_buffer: wgpu::Buffer,
    histogram_buffer: wgpu::Buffer,
    readback_buffer: wgpu::Buffer,
}

impl HistogramCompute {
    const BIN_BUFFER_BYTES: u64 = 1024 * 4; // 256 * 4 channels * u32

    pub fn new(ctx: &GpuContext) -> Self {
        let shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rawsuite_develop_histogram_wgsl"),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                    "shaders/histogram.wgsl"
                ))),
            });

        let bind_group_layout =
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("rawsuite_develop_hist_bgl"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: NonZeroU64::new(
                                    std::mem::size_of::<HistParams>() as u64,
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
                                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: NonZeroU64::new(Self::BIN_BUFFER_BYTES),
                            },
                            count: None,
                        },
                    ],
                });

        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rawsuite_develop_hist_layout"),
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });

        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("rawsuite_develop_hist_pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("cs_histogram"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        let params_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawsuite_develop_hist_params"),
            size: std::mem::size_of::<HistParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let histogram_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawsuite_develop_hist_bins"),
            size: Self::BIN_BUFFER_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let readback_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rawsuite_develop_hist_readback"),
            size: Self::BIN_BUFFER_BYTES,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            pipeline,
            bind_group_layout,
            params_buffer,
            histogram_buffer,
            readback_buffer,
        }
    }

    pub fn compute(
        &self,
        ctx: &GpuContext,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Result<HistogramBins, GpuError> {
        let hp = HistParams {
            width,
            height,
            _pad0: 0,
            _pad1: 0,
        };
        ctx.queue
            .write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&hp));
        // Zero histogram bins before atomic accumulation.
        let zeros = [0_u8; Self::BIN_BUFFER_BYTES as usize];
        ctx.queue.write_buffer(&self.histogram_buffer, 0, &zeros);

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rawsuite_develop_hist_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.histogram_buffer.as_entire_binding(),
                },
            ],
        });

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rawsuite_develop_hist_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rawsuite_develop_hist_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
        }
        encoder.copy_buffer_to_buffer(
            &self.histogram_buffer,
            0,
            &self.readback_buffer,
            0,
            Self::BIN_BUFFER_BYTES,
        );
        ctx.queue.submit(std::iter::once(encoder.finish()));

        let slice = self.readback_buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| GpuError::BufferMap(e.to_string()))?
            .map_err(|e| GpuError::BufferMap(format!("{e:?}")))?;

        let data = slice
            .get_mapped_range()
            .map_err(|e| GpuError::BufferMap(format!("{e:?}")))?;
        let ints: &[u32] = bytemuck::cast_slice(&data);
        let mut bins = HistogramBins::default();
        bins.red.copy_from_slice(&ints[0..256]);
        bins.green.copy_from_slice(&ints[256..512]);
        bins.blue.copy_from_slice(&ints[512..768]);
        bins.luma.copy_from_slice(&ints[768..1024]);
        drop(data);
        self.readback_buffer.unmap();
        Ok(bins)
    }
}

/// Uploads linear CIE XYZ `Rgba32Float` pixel data as an `Rgba16Float` GPU texture.
pub fn upload_xyz_rgba16f(
    ctx: &GpuContext,
    xyz_rgba_f32: &[f32],
    width: u32,
    height: u32,
) -> Result<wgpu::Texture, GpuError> {
    if width == 0 || height == 0 {
        return Err(GpuError::InvalidDimensions { width, height });
    }
    let f16_bytes = f32_slice_to_f16_bytes(xyz_rgba_f32);
    upload_xyz_rgba16f_bytes(ctx, &f16_bytes, width, height)
}

/// Uploads pre-packed `Rgba16Float` CIE XYZ bytes as a GPU texture.
pub fn upload_xyz_rgba16f_bytes(
    ctx: &GpuContext,
    xyz_f16_bytes: &[u8],
    width: u32,
    height: u32,
) -> Result<wgpu::Texture, GpuError> {
    if width == 0 || height == 0 {
        return Err(GpuError::InvalidDimensions { width, height });
    }
    let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rawsuite_develop_xyz_rgba16f"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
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
        xyz_f16_bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 8), // 4 x f16 = 8 bytes/pixel
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    Ok(texture)
}

/// Creates an `Rgba8Unorm` output texture usable both as a compute storage target
/// and as a sampled texture for `egui` / readback.
pub fn create_output_texture(ctx: &GpuContext, width: u32, height: u32) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rawsuite_develop_output_rgba8"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

/// Reads back an `Rgba8Unorm` GPU texture into tightly packed `width * height * 4` bytes.
pub fn readback_rgba8(
    ctx: &GpuContext,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, GpuError> {
    let unpadded_bytes_per_row = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
    let buffer_size = (padded_bytes_per_row as u64) * (height as u64);

    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rawsuite_develop_readback_staging"),
        size: buffer_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rawsuite_develop_readback_encoder"),
        });

    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    ctx.queue.submit(std::iter::once(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .map_err(|e| GpuError::BufferMap(e.to_string()))?
        .map_err(|e| GpuError::BufferMap(format!("{e:?}")))?;

    let mapped = slice
        .get_mapped_range()
        .map_err(|e| GpuError::BufferMap(format!("{e:?}")))?;
    let mut out = Vec::with_capacity((unpadded_bytes_per_row as usize) * (height as usize));
    for row in 0..(height as usize) {
        let start = row * (padded_bytes_per_row as usize);
        out.extend_from_slice(&mapped[start..start + (unpadded_bytes_per_row as usize)]);
    }
    drop(mapped);
    staging.unmap();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniforms_size_is_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<DevelopUniforms>() % 16, 0);
    }

    #[test]
    fn uniforms_crop_rotation_center_and_curve_flags() {
        let mut dev = DevelopParams {
            clarity: 40.0,
            dehaze: -20.0,
            sharpen: 50.0,
            denoise: 30.0,
            texture: 25.0,
            sharpen_radius: 1.75,
            texture_radius: 3.25,
            clarity_radius: 5.5,
            grain: 45.0,
            vignette: -20.0,
            ..Default::default()
        };

        let uncropped = DevelopUniforms::from_params(
            &dev,
            &CropParams::default(),
            ToneMapperChoice::AgX,
            WorkingColorSpace::LinearRec2020,
            100,
            100,
        );
        assert!((uncropped.rot_center_x - 0.5).abs() < 1e-5);
        assert!((uncropped.rot_center_y - 0.5).abs() < 1e-5);
        assert_eq!(uncropped.has_tone_curve, 0);
        assert!((uncropped.clarity - 0.4).abs() < 1e-5);
        assert!((uncropped.dehaze - (-0.2)).abs() < 1e-5);
        assert!((uncropped.sharpen - 0.5).abs() < 1e-5);
        assert!((uncropped.denoise - 0.3).abs() < 1e-5);
        assert!((uncropped.texture - 0.25).abs() < 1e-5);
        assert!((uncropped.sharpen_radius - 1.75).abs() < 1e-5);
        assert!((uncropped.texture_radius - 3.25).abs() < 1e-5);
        assert!((uncropped.clarity_radius - 5.5).abs() < 1e-5);
        assert!((uncropped.grain - 0.45).abs() < 1e-5);
        assert!((uncropped.vignette - (-0.2)).abs() < 1e-5);

        let grain_params = DevelopParams {
            grain: 200.0,
            color_grain: 60.0,
            ..Default::default()
        };
        let grain_uniforms = DevelopUniforms::from_params(
            &grain_params,
            &CropParams::default(),
            ToneMapperChoice::AgX,
            WorkingColorSpace::LinearRec2020,
            100,
            100,
        );
        assert!((grain_uniforms.grain - 2.0).abs() < 1e-5);
        assert!((grain_uniforms.color_grain - 0.6).abs() < 1e-5);

        dev.tone_curve = vec![[0.0, 0.05], [0.5, 0.6], [1.0, 1.0]];
        let crop = CropParams {
            aspect_ratio: Some((3, 2)),
            rotation_degrees: 12.0,
            region: Some(rawsuite_develop_core::CropRegion {
                x: 0.2,
                y: 0.1,
                width: 0.6,
                height: 0.4,
            }),
            ..CropParams::default()
        };
        let cropped = DevelopUniforms::from_params(
            &dev,
            &crop,
            ToneMapperChoice::AgX,
            WorkingColorSpace::LinearRec2020,
            100,
            100,
        );
        assert!((cropped.rot_center_x - 0.5).abs() < 1e-5);
        assert!((cropped.rot_center_y - 0.3).abs() < 1e-5);
        assert_eq!(cropped.has_tone_curve, 1);
    }

    #[test]
    fn export_crop_trims_dimensions_and_preserves_crop_center_for_rotation() {
        let mut source = Vec::new();
        for y in 0..5_u8 {
            for x in 0..5_u8 {
                let value = (y * 10 + x) as f32;
                source.extend_from_slice(&[value, value, value, 1.0]);
            }
        }

        let (cropped, width, height) = crop_rotate_xyz_rgba32(
            source.clone(),
            5,
            5,
            [0.2, 0.2, 0.6, 0.6],
            0.0,
            [0.5, 0.5],
            [1.0, 1.0, 0.0, 0.0],
        );
        assert_eq!((width, height), (3, 3));
        assert_eq!(&cropped[..4], &[11.0, 11.0, 11.0, 1.0]);

        let (rotated, width, height) = crop_rotate_xyz_rgba32(
            source,
            5,
            5,
            [0.4, 0.2, 0.4, 0.6],
            std::f32::consts::FRAC_PI_2,
            [0.6, 0.5],
            [1.0, 1.0, 0.0, 0.0],
        );
        assert_eq!((width, height), (2, 3));
        assert!((rotated[0] - 18.5).abs() < 1e-4);

        let (scaled, width, height) = crop_rotate_xyz_rgba32(
            source_for_transform_test(),
            5,
            5,
            [0.0, 0.0, 1.0, 1.0],
            0.0,
            [0.5, 0.5],
            [2.0, 1.0, 0.0, 0.0],
        );
        assert_eq!((width, height), (5, 5));
        assert!((scaled[0] - 1.0).abs() < 1e-4);
    }

    fn source_for_transform_test() -> Vec<f32> {
        let mut source = Vec::new();
        for y in 0..5_u8 {
            for x in 0..5_u8 {
                let value = (y * 10 + x) as f32;
                source.extend_from_slice(&[value, value, value, 1.0]);
            }
        }
        source
    }

    #[test]
    fn full_res_export_applies_transform_once() {
        let Ok(ctx) = GpuContext::new_blocking() else {
            return;
        };
        let width = 8;
        let height = 8;
        let mut xyz = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                let value = 0.05 + (x + y) as f32 * 0.025;
                xyz.extend_from_slice(&[value * 0.95047, value, value * 1.08883, 1.0]);
            }
        }

        let develop = DevelopParams {
            exposure: 0.6,
            contrast: 18.0,
            shadows: 12.0,
            saturation: 10.0,
            denoise: 24.0,
            sharpen: 18.0,
            tone_curve: vec![[0.0, 0.02], [0.5, 0.58], [1.0, 0.98]],
            ..DevelopParams::default()
        };
        let crop = CropParams {
            region: Some(rawsuite_develop_core::CropRegion {
                x: 0.125,
                y: 0.125,
                width: 0.75,
                height: 0.75,
            }),
            rotation_degrees: 8.0,
            scale_x: 1.4,
            scale_y: 0.9,
            shear_x: 0.12,
            ..CropParams::default()
        };
        let uniforms = DevelopUniforms::from_params(
            &develop,
            &crop,
            ToneMapperChoice::Neutral,
            WorkingColorSpace::LinearRec2020,
            width as u32,
            height as u32,
        );
        let proxy = ProxyPipeline::new(&ctx);
        let pipeline = TiledPipeline::new(&proxy);
        let exported = pipeline
            .render_full_res_export_rgba8(
                &ctx,
                xyz.clone(),
                width as u32,
                height as u32,
                128,
                &uniforms,
            )
            .expect("transformed export");
        assert_eq!((exported.width, exported.height), (6, 6));

        let (transformed_xyz, transformed_width, transformed_height) = crop_rotate_xyz_rgba32(
            xyz.clone(),
            width as u32,
            height as u32,
            uniforms.crop_rect,
            uniforms.rotation_rad,
            [uniforms.rot_center_x, uniforms.rot_center_y],
            [
                uniforms.scale_x,
                uniforms.scale_y,
                uniforms.shear_x,
                uniforms.shear_y,
            ],
        );
        let mut color_uniforms = uniforms;
        color_uniforms.crop_rect = [0.0, 0.0, 1.0, 1.0];
        color_uniforms.rotation_rad = 0.0;
        color_uniforms.rot_center_x = 0.5;
        color_uniforms.rot_center_y = 0.5;
        color_uniforms.scale_x = 1.0;
        color_uniforms.scale_y = 1.0;
        color_uniforms.shear_x = 0.0;
        color_uniforms.shear_y = 0.0;
        let expected = pipeline
            .render_full_res_rgba8(
                &ctx,
                &transformed_xyz,
                transformed_width,
                transformed_height,
                128,
                &color_uniforms,
            )
            .expect("render transformed pixels");

        assert_eq!(exported.rgba8, expected);

        let default_uniforms = DevelopUniforms::from_params(
            &DevelopParams::default(),
            &CropParams::default(),
            ToneMapperChoice::Neutral,
            WorkingColorSpace::LinearRec2020,
            width as u32,
            height as u32,
        );
        let unedited = pipeline
            .render_full_res_export_rgba8(
                &ctx,
                xyz,
                width as u32,
                height as u32,
                128,
                &default_uniforms,
            )
            .expect("unedited export");
        assert_ne!(exported.rgba8, unedited.rgba8);
    }

    #[test]
    fn gpu_pipeline_executes_with_detail_crop_and_tone_curve() {
        let Ok(ctx) = GpuContext::new_blocking() else {
            return;
        };

        let w = 64_u32;
        let h = 64_u32;
        let mut xyz = vec![0.0_f32; (w * h * 4) as usize];
        for px in xyz.as_chunks_mut::<4>().0 {
            px[0] = 0.18 * 0.95047;
            px[1] = 0.18;
            px[2] = 0.18 * 1.08883;
            px[3] = 1.0;
        }

        let in_tex = upload_xyz_rgba16f(&ctx, &xyz, w, h).expect("upload");
        let out_tex = create_output_texture(&ctx, w, h);
        let pipe = ProxyPipeline::new(&ctx);

        let dev = DevelopParams {
            clarity: 35.0,
            dehaze: 25.0,
            sharpen: 40.0,
            denoise: 25.0,
            tone_curve: vec![[0.0, 0.05], [0.5, 0.58], [1.0, 0.98]],
            ..Default::default()
        };
        let crop = CropParams {
            aspect_ratio: None,
            rotation_degrees: 5.0,
            region: Some(rawsuite_develop_core::CropRegion {
                x: 0.1,
                y: 0.1,
                width: 0.8,
                height: 0.8,
            }),
            ..CropParams::default()
        };
        let uniforms = DevelopUniforms::from_params(
            &dev,
            &crop,
            ToneMapperChoice::AgX,
            WorkingColorSpace::LinearRec2020,
            w,
            h,
        );
        pipe.execute(&ctx, &in_tex, &out_tex, &uniforms);
        let out = readback_rgba8(&ctx, &out_tex, w, h).expect("readback");
        assert_eq!(out.len(), (w * h * 4) as usize);
        assert!(out[0] > 0 && out[3] == 255);
    }

    #[test]
    fn blacks_slider_only_lifts_deep_tones() {
        let Ok(ctx) = GpuContext::new_blocking() else {
            return;
        };
        let levels = [0.02_f32, 0.2, 0.5, 0.8];
        let mut xyz = Vec::with_capacity(levels.len() * 4);
        for y in levels {
            xyz.extend_from_slice(&[y * 0.95047, y, y * 1.08883, 1.0]);
        }

        let input = upload_xyz_rgba16f(&ctx, &xyz, 4, 1).expect("upload");
        let output = create_output_texture(&ctx, 4, 1);
        let pipeline = ProxyPipeline::new(&ctx);
        let render = |develop: &DevelopParams| {
            let uniforms = DevelopUniforms::from_params(
                develop,
                &CropParams::default(),
                ToneMapperChoice::Neutral,
                WorkingColorSpace::LinearRec2020,
                4,
                1,
            );
            pipeline.execute(&ctx, &input, &output, &uniforms);
            readback_rgba8(&ctx, &output, 4, 1).expect("readback")
        };

        let neutral_develop = DevelopParams::default();
        let neutral = render(&neutral_develop);
        let black_develop = DevelopParams {
            blacks: 100.0,
            ..DevelopParams::default()
        };
        let lifted_blacks = render(&black_develop);
        assert!(lifted_blacks[0] > neutral[0]);
        assert_eq!(&lifted_blacks[8..12], &neutral[8..12]);

        let shadow_develop = DevelopParams {
            shadows: 100.0,
            ..DevelopParams::default()
        };
        let lifted_shadows = render(&shadow_develop);
        assert!(lifted_shadows[0] > neutral[0]);
        assert_eq!(&lifted_shadows[4..8], &neutral[4..8]);
        assert_eq!(&lifted_shadows[12..16], &neutral[12..16]);
    }

    #[test]
    fn gpu_pipeline_executes_if_adapter_available() {
        let Ok(ctx) = GpuContext::new_blocking() else {
            // Headless environment without GPU or software Vulkan/GL adapter: skip gracefully.
            return;
        };

        let w = 64_u32;
        let h = 64_u32;
        // Neutral 18% grey in CIE XYZ (approx D65 * 0.18)
        let mut xyz = vec![0.0_f32; (w * h * 4) as usize];
        for px in xyz.as_chunks_mut::<4>().0 {
            px[0] = 0.18 * 0.95047;
            px[1] = 0.18;
            px[2] = 0.18 * 1.08883;
            px[3] = 1.0;
        }

        let in_tex = upload_xyz_rgba16f(&ctx, &xyz, w, h).expect("upload");
        let out_tex = create_output_texture(&ctx, w, h);
        let pipe = ProxyPipeline::new(&ctx);

        let uniforms = DevelopUniforms::from_params(
            &DevelopParams::default(),
            &CropParams::default(),
            ToneMapperChoice::AgX,
            WorkingColorSpace::LinearRec2020,
            w,
            h,
        );
        pipe.execute(&ctx, &in_tex, &out_tex, &uniforms);

        let pixels = readback_rgba8(&ctx, &out_tex, w, h).expect("readback");
        assert_eq!(pixels.len(), (w * h * 4) as usize);
        // 18% grey should map to a balanced neutral midtone > 50 and < 180 in sRGB
        assert!(pixels[0] > 50 && pixels[0] < 180, "R = {}", pixels[0]);
        assert!((pixels[0] as i32 - pixels[1] as i32).abs() <= 6);
        assert!((pixels[1] as i32 - pixels[2] as i32).abs() <= 6);

        let hist = HistogramCompute::new(&ctx);
        let bins = hist.compute(&ctx, &out_tex, w, h).expect("histogram");
        let luma_sum: u32 = bins.luma.iter().sum();
        assert_eq!(luma_sum, w * h);
    }
}
