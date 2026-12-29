use std::io::{Read, Write};

use flate2::{Compression, read::ZlibDecoder, write::ZlibEncoder};
use rayon::prelude::*;

use crate::params::{BrushStroke, CropParams, MaskLayer, MaskRaster};

const MAX_MASK_RASTER_PIXELS: usize = 64_000_000;
const MAX_SEGMENTATION_FEATHER: f32 = 0.125;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum MaskError {
    #[error("mask dimensions must be nonzero")]
    InvalidDimensions,
    #[error("brush stroke contains invalid values")]
    InvalidStroke,
    #[error("mask buffers have inconsistent lengths")]
    BufferMismatch,
    #[error("segmentation mask data is invalid")]
    InvalidRaster,
}

/// Rasterizes normalized brush strokes into 8-bit soft coverage.
pub fn rasterize_brush_strokes(
    strokes: &[BrushStroke],
    width: u32,
    height: u32,
) -> Result<Vec<u8>, MaskError> {
    if width == 0 || height == 0 {
        return Err(MaskError::InvalidDimensions);
    }
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or(MaskError::InvalidDimensions)?;
    let mut coverage = vec![0.0_f32; pixel_count];
    apply_brush_strokes(&mut coverage, width as usize, height as usize, strokes)?;

    Ok(coverage
        .into_iter()
        .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect())
}

fn apply_brush_strokes(
    coverage: &mut [f32],
    width: usize,
    height: usize,
    strokes: &[BrushStroke],
) -> Result<(), MaskError> {
    for stroke in strokes {
        validate_stroke(stroke)?;
        let radius = stroke.radius * width.min(height) as f32;
        let points: Vec<(f32, f32)> = stroke
            .points
            .iter()
            .map(|point| (point[0] * width as f32, point[1] * height as f32))
            .collect();
        if points.len() == 1 {
            stamp(coverage, width, height, points[0], radius, stroke);
            continue;
        }
        for segment in points.windows(2) {
            let (x0, y0) = segment[0];
            let (x1, y1) = segment[1];
            let length = (x1 - x0).hypot(y1 - y0);
            let steps = (length / (radius * 0.35).max(0.5)).ceil().max(1.0) as usize;
            for step in 0..=steps {
                let t = step as f32 / steps as f32;
                stamp(
                    coverage,
                    width,
                    height,
                    (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t),
                    radius,
                    stroke,
                );
            }
        }
    }

    Ok(())
}

pub fn compress_mask_raster(
    width: u32,
    height: u32,
    coverage: &[u8],
) -> Result<MaskRaster, MaskError> {
    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .ok_or(MaskError::InvalidDimensions)?;
    if width == 0 || height == 0 {
        return Err(MaskError::InvalidDimensions);
    }
    if expected_len > MAX_MASK_RASTER_PIXELS {
        return Err(MaskError::InvalidDimensions);
    }
    if coverage.len() != expected_len {
        return Err(MaskError::BufferMismatch);
    }
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    encoder
        .write_all(coverage)
        .map_err(|_| MaskError::InvalidRaster)?;
    let compressed_coverage = encoder.finish().map_err(|_| MaskError::InvalidRaster)?;
    Ok(MaskRaster {
        width,
        height,
        compressed_coverage,
    })
}

pub fn rasterize_mask_layer(
    mask: &MaskLayer,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, MaskError> {
    if width == 0 || height == 0 {
        return Err(MaskError::InvalidDimensions);
    }
    let output_len = (width as usize)
        .checked_mul(height as usize)
        .ok_or(MaskError::InvalidDimensions)?;
    if output_len > MAX_MASK_RASTER_PIXELS {
        return Err(MaskError::InvalidDimensions);
    }
    let mut coverage = if let Some(raster) = &mask.segmentation {
        let raster_len = (raster.width as usize)
            .checked_mul(raster.height as usize)
            .ok_or(MaskError::InvalidRaster)?;
        if raster.width == 0
            || raster.height == 0
            || raster_len == 0
            || raster_len > MAX_MASK_RASTER_PIXELS
        {
            return Err(MaskError::InvalidRaster);
        }
        let decoder = ZlibDecoder::new(raster.compressed_coverage.as_slice());
        let mut base = Vec::with_capacity(raster_len);
        decoder
            .take(raster_len as u64 + 1)
            .read_to_end(&mut base)
            .map_err(|_| MaskError::InvalidRaster)?;
        if base.len() != raster_len {
            return Err(MaskError::InvalidRaster);
        }
        if !mask.segmentation_feather.is_finite()
            || !(0.0..=MAX_SEGMENTATION_FEATHER).contains(&mask.segmentation_feather)
        {
            return Err(MaskError::InvalidRaster);
        }
        if mask.segmentation_feather > 0.0 {
            let radius = (mask.segmentation_feather * raster.width.max(raster.height) as f32)
                .round()
                .max(1.0) as usize;
            feather_mask(
                &mut base,
                raster.width as usize,
                raster.height as usize,
                radius,
            );
        }
        resize_mask(
            &base,
            raster.width as usize,
            raster.height as usize,
            width as usize,
            height as usize,
        )
    } else {
        let mut base = vec![0.0; output_len];
        match mask.kind {
            crate::MaskKind::LinearGradient => {
                if let Some(grad) = &mask.linear_gradient {
                    apply_linear_gradient(&mut base, width as usize, height as usize, grad);
                }
            }
            crate::MaskKind::RadialGradient => {
                if let Some(rad) = &mask.radial_gradient {
                    apply_radial_gradient(&mut base, width as usize, height as usize, rad);
                }
            }
            _ => {}
        }
        base
    };

    apply_brush_strokes(
        &mut coverage,
        width as usize,
        height as usize,
        &mask.brush_strokes,
    )?;
    if mask.segmentation.is_none() && !mask.brush_strokes.is_empty() && mask.segmentation_feather > 0.0 {
        if !mask.segmentation_feather.is_finite()
            || !(0.0..=MAX_SEGMENTATION_FEATHER).contains(&mask.segmentation_feather)
        {
            return Err(MaskError::InvalidRaster);
        }
        let radius = (mask.segmentation_feather * width.max(height) as f32)
            .round()
            .max(1.0) as usize;
        let mut tmp: Vec<u8> = coverage
            .iter()
            .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        feather_mask(&mut tmp, width as usize, height as usize, radius);
        for (dst, &src) in coverage.iter_mut().zip(tmp.iter()) {
            *dst = src as f32 / 255.0;
        }
    }
    if mask.invert {
        coverage.iter_mut().for_each(|value| *value = 1.0 - *value);
    }
    let opacity = mask.opacity.clamp(0.0, 1.0);
    Ok(coverage
        .into_iter()
        .map(|value| (value.clamp(0.0, 1.0) * opacity * 255.0).round() as u8)
        .collect())
}

fn apply_linear_gradient(
    coverage: &mut [f32],
    width: usize,
    height: usize,
    grad: &crate::LinearGradientMask,
) {
    let dx = grad.end[0] - grad.start[0];
    let dy = grad.end[1] - grad.start[1];
    let len_sq = dx * dx + dy * dy;
    let inv_w = 1.0 / width.max(1) as f32;
    let inv_h = 1.0 / height.max(1) as f32;
    for y in 0..height {
        let ny = (y as f32 + 0.5) * inv_h;
        let row = y * width;
        for x in 0..width {
            let nx = (x as f32 + 0.5) * inv_w;
            let t = if len_sq <= 1e-8 {
                if ny <= grad.start[1] { 0.0 } else { 1.0 }
            } else {
                (((nx - grad.start[0]) * dx + (ny - grad.start[1]) * dy) / len_sq).clamp(0.0, 1.0)
            };
            let s = 1.0 - t * t * (3.0 - 2.0 * t);
            coverage[row + x] = s;
        }
    }
}

fn apply_radial_gradient(
    coverage: &mut [f32],
    width: usize,
    height: usize,
    rad: &crate::RadialGradientMask,
) {
    let rx = rad.radius[0].abs().max(1e-4);
    let ry = rad.radius[1].abs().max(1e-4);
    let inner = (1.0_f32 - rad.feather.clamp(0.0, 1.0)).clamp(0.0, 0.999);
    let inv_span = 1.0 / (1.0 - inner);
    let inv_w = 1.0 / width.max(1) as f32;
    let inv_h = 1.0 / height.max(1) as f32;
    for y in 0..height {
        let dy = ((y as f32 + 0.5) * inv_h - rad.center[1]) / ry;
        let row = y * width;
        for x in 0..width {
            let dx = ((x as f32 + 0.5) * inv_w - rad.center[0]) / rx;
            let d = (dx * dx + dy * dy).sqrt();
            let t = ((d - inner) * inv_span).clamp(0.0, 1.0);
            let s = 1.0 - t * t * (3.0 - 2.0 * t);
            coverage[row + x] = s;
        }
    }
}

fn combine_mask_layers(
    masks: &[MaskLayer],
    new_id: u64,
    width: u32,
    height: u32,
    union: bool,
) -> Result<MaskLayer, MaskError> {
    if masks.is_empty() || width == 0 || height == 0 {
        return Err(MaskError::InvalidDimensions);
    }
    let output_len = (width as usize)
        .checked_mul(height as usize)
        .ok_or(MaskError::InvalidDimensions)?;
    if output_len > MAX_MASK_RASTER_PIXELS {
        return Err(MaskError::InvalidDimensions);
    }
    let mut combined = vec![if union { 0u8 } else { 255u8 }; output_len];
    for mask in masks {
        let layer = rasterize_mask_layer(mask, width, height)?;
        for (dst, &src) in combined.iter_mut().zip(layer.iter()) {
            *dst = if union { (*dst).max(src) } else { (*dst).min(src) };
        }
    }
    let raster = compress_mask_raster(width, height, &combined)?;
    let first = &masks[0];
    let sep = if union { " + " } else { " & " };
    let joined = masks
        .iter()
        .map(|m| m.label.trim())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(sep);
    let label = if joined.is_empty() {
        format!(
            "{} ({})",
            if union { "Merged" } else { "Intersected" },
            masks.len()
        )
    } else {
        joined
    };
    Ok(MaskLayer {
        id: new_id,
        label,
        kind: crate::MaskKind::AiSelection,
        enabled: true,
        brush_strokes: Vec::new(),
        linear_gradient: None,
        radial_gradient: None,
        segmentation: Some(raster),
        segmentation_model_id: None,
        segmentation_feather: 0.0,
        invert: false,
        develop_override: first.develop_override.clone(),
        local_adjustments_enabled: first.local_adjustments_enabled,
        opacity: 1.0,
    })
}

/// Merges multiple masks into a single rasterized union (`max` coverage) `MaskLayer`.
pub fn merge_mask_layers(
    masks: &[MaskLayer],
    new_id: u64,
    width: u32,
    height: u32,
) -> Result<MaskLayer, MaskError> {
    combine_mask_layers(masks, new_id, width, height, true)
}

/// Intersects multiple masks into a single rasterized intersection (`min` coverage) `MaskLayer`.
pub fn intersect_mask_layers(
    masks: &[MaskLayer],
    new_id: u64,
    width: u32,
    height: u32,
) -> Result<MaskLayer, MaskError> {
    combine_mask_layers(masks, new_id, width, height, false)
}

pub fn rasterize_mask_layer_for_output(
    mask: &MaskLayer,
    source_width: u32,
    source_height: u32,
    output_width: u32,
    output_height: u32,
    crop: &CropParams,
) -> Result<Vec<u8>, MaskError> {
    rasterize_mask_layer_for_output_with_center(
        mask,
        source_width,
        source_height,
        output_width,
        output_height,
        crop,
        None,
    )
}

pub fn rasterize_mask_layer_for_output_with_center(
    mask: &MaskLayer,
    source_width: u32,
    source_height: u32,
    output_width: u32,
    output_height: u32,
    crop: &CropParams,
    rotation_center: Option<[f32; 2]>,
) -> Result<Vec<u8>, MaskError> {
    let source = rasterize_mask_layer(mask, source_width, source_height)?;
    let output_len = (output_width as usize)
        .checked_mul(output_height as usize)
        .ok_or(MaskError::InvalidDimensions)?;
    if output_width == 0 || output_height == 0 || output_len > MAX_MASK_RASTER_PIXELS {
        return Err(MaskError::InvalidDimensions);
    }
    let mut output = vec![0; output_len];
    let ow = output_width as usize;
    let sw = source_width as usize;
    let sh = source_height as usize;
    output
        .par_chunks_mut(ow)
        .enumerate()
        .for_each(|(y, row)| {
            let v = (y as f32 + 0.5) / output_height as f32;
            for (x, pixel) in row.iter_mut().enumerate() {
                let source_uv = output_uv_to_source_uv_with_center(
                    [(x as f32 + 0.5) / output_width as f32, v],
                    source_width,
                    source_height,
                    crop,
                    rotation_center,
                );
                *pixel = sample_mask(&source, sw, sh, source_uv);
            }
        });
    Ok(output)
}

fn sample_mask(coverage: &[u8], width: usize, height: usize, uv: [f32; 2]) -> u8 {
    if !(0.0..=1.0).contains(&uv[0]) || !(0.0..=1.0).contains(&uv[1]) {
        return 0;
    }
    let x = uv[0] * width as f32 - 0.5;
    let y = uv[1] * height as f32 - 0.5;
    let x_floor = x.floor();
    let y_floor = y.floor();
    let x0 = (x_floor as isize).clamp(0, width as isize - 1) as usize;
    let y0 = (y_floor as isize).clamp(0, height as isize - 1) as usize;
    let x1 = (x_floor as isize + 1).clamp(0, width as isize - 1) as usize;
    let y1 = (y_floor as isize + 1).clamp(0, height as isize - 1) as usize;
    let fx = (x - x_floor).clamp(0.0, 1.0);
    let fy = (y - y_floor).clamp(0.0, 1.0);
    let top = coverage[y0 * width + x0] as f32 * (1.0 - fx) + coverage[y0 * width + x1] as f32 * fx;
    let bottom =
        coverage[y1 * width + x0] as f32 * (1.0 - fx) + coverage[y1 * width + x1] as f32 * fx;
    (top * (1.0 - fy) + bottom * fy).round() as u8
}

fn resize_mask(
    input: &[u8],
    input_width: usize,
    input_height: usize,
    output_width: usize,
    output_height: usize,
) -> Vec<f32> {
    let mut output = vec![0.0; output_width * output_height];
    output
        .par_chunks_mut(output_width)
        .enumerate()
        .for_each(|(y, row)| {
            let source_y = ((y as f32 + 0.5) * input_height as f32 / output_height as f32 - 0.5)
                .clamp(0.0, (input_height - 1) as f32);
            let y0 = source_y.floor() as usize;
            let y1 = (y0 + 1).min(input_height - 1);
            let fy = source_y - y0 as f32;
            let row0 = y0 * input_width;
            let row1 = y1 * input_width;
            for (x, pixel) in row.iter_mut().enumerate() {
                let source_x = ((x as f32 + 0.5) * input_width as f32 / output_width as f32 - 0.5)
                    .clamp(0.0, (input_width - 1) as f32);
                let x0 = source_x.floor() as usize;
                let x1 = (x0 + 1).min(input_width - 1);
                let fx = source_x - x0 as f32;
                let top = input[row0 + x0] as f32 * (1.0 - fx)
                    + input[row0 + x1] as f32 * fx;
                let bottom = input[row1 + x0] as f32 * (1.0 - fx)
                    + input[row1 + x1] as f32 * fx;
                *pixel = (top * (1.0 - fy) + bottom * fy) / 255.0;
            }
        });
    output
}

/// Maps an output-image UV through crop and geometry to source-image UV.
pub fn output_uv_to_source_uv(
    output_uv: [f32; 2],
    image_width: u32,
    image_height: u32,
    crop: &CropParams,
) -> [f32; 2] {
    output_uv_to_source_uv_with_center(output_uv, image_width, image_height, crop, None)
}

pub fn output_uv_to_source_uv_with_center(
    output_uv: [f32; 2],
    image_width: u32,
    image_height: u32,
    crop: &CropParams,
    rotation_center: Option<[f32; 2]>,
) -> [f32; 2] {
    let aspect = image_width as f32 / image_height.max(1) as f32;
    let region = crop.region.as_ref().cloned().unwrap_or_default();
    let center = rotation_center.unwrap_or([
        region.x + region.width * 0.5,
        region.y + region.height * 0.5,
    ]);
    let mut uv = [
        region.x + output_uv[0] * region.width,
        region.y + output_uv[1] * region.height,
    ];

    let mut p = [(uv[0] - center[0]) * aspect, uv[1] - center[1]];
    let angle = crop.rotation_degrees.to_radians();
    let (sin, cos) = angle.sin_cos();
    p = [p[0] * cos - p[1] * sin, p[0] * sin + p[1] * cos];
    uv = [p[0] / aspect + center[0], p[1] + center[1]];

    if (crop.scale_x - 1.0).abs() > 1e-5
        || (crop.scale_y - 1.0).abs() > 1e-5
        || crop.shear_x.abs() > 1e-5
        || crop.shear_y.abs() > 1e-5
    {
        let p = [(uv[0] - center[0]) * aspect, uv[1] - center[1]];
        let det = (crop.scale_x * crop.scale_y - crop.shear_x * crop.shear_y).max(0.05);
        let source = [
            (crop.scale_y * p[0] - crop.shear_x * p[1]) / det,
            (-crop.shear_y * p[0] + crop.scale_x * p[1]) / det,
        ];
        uv = [source[0] / aspect + center[0], source[1] + center[1]];
    }

    uv
}

/// Maps source-image UV to output-image UV, the inverse of `output_uv_to_source_uv`.
pub fn source_uv_to_output_uv(
    source_uv: [f32; 2],
    image_width: u32,
    image_height: u32,
    crop: &CropParams,
) -> [f32; 2] {
    let aspect = image_width as f32 / image_height.max(1) as f32;
    let region = crop.region.as_ref().cloned().unwrap_or_default();
    let center = [
        region.x + region.width * 0.5,
        region.y + region.height * 0.5,
    ];
    let mut p = [
        (source_uv[0] - center[0]) * aspect,
        source_uv[1] - center[1],
    ];

    if (crop.scale_x - 1.0).abs() > 1e-5
        || (crop.scale_y - 1.0).abs() > 1e-5
        || crop.shear_x.abs() > 1e-5
        || crop.shear_y.abs() > 1e-5
    {
        p = [
            crop.scale_x * p[0] + crop.shear_x * p[1],
            crop.shear_y * p[0] + crop.scale_y * p[1],
        ];
    }

    let angle = -crop.rotation_degrees.to_radians();
    let (sin, cos) = angle.sin_cos();
    p = [p[0] * cos - p[1] * sin, p[0] * sin + p[1] * cos];
    let uv = [p[0] / aspect + center[0], p[1] + center[1]];
    [
        (uv[0] - region.x) / region.width.max(1e-6),
        (uv[1] - region.y) / region.height.max(1e-6),
    ]
}

/// Blends processed RGB into the original according to per-pixel mask coverage.
pub fn apply_masked_rgb(
    original: &[f32],
    processed: &[f32],
    coverage: &[u8],
) -> Result<Vec<f32>, MaskError> {
    if original.len() != processed.len()
        || !original.len().is_multiple_of(3)
        || original.len() / 3 != coverage.len()
    {
        return Err(MaskError::BufferMismatch);
    }
    let mut output = vec![0.0_f32; original.len()];
    output
        .par_chunks_exact_mut(3)
        .zip(coverage.par_iter())
        .zip(original.par_chunks_exact(3))
        .zip(processed.par_chunks_exact(3))
        .for_each(|(((out, pixel), orig), proc_px)| {
            let amount = *pixel as f32 / 255.0;
            for channel in 0..3 {
                out[channel] = orig[channel] + (proc_px[channel] - orig[channel]) * amount;
            }
        });
    Ok(output)
}

pub fn apply_masked_rgba8(
    base: &[u8],
    local: &[u8],
    coverage: &[u8],
) -> Result<Vec<u8>, MaskError> {
    let expected_len = coverage
        .len()
        .checked_mul(4)
        .ok_or(MaskError::BufferMismatch)?;
    if base.len() != expected_len || local.len() != expected_len {
        return Err(MaskError::BufferMismatch);
    }
    let mut output = vec![0_u8; expected_len];
    output
        .par_chunks_exact_mut(4)
        .zip(base.par_chunks_exact(4))
        .zip(local.par_chunks_exact(4))
        .zip(coverage.par_iter())
        .for_each(|(((out, base_px), local_px), cov)| {
            let amount = *cov as f32 / 255.0;
            for channel in 0..4 {
                out[channel] =
                    (base_px[channel] as f32 * (1.0 - amount) + local_px[channel] as f32 * amount)
                        .round() as u8;
            }
        });
    Ok(output)
}

fn validate_stroke(stroke: &BrushStroke) -> Result<(), MaskError> {
    if stroke.points.is_empty()
        || !stroke.radius.is_finite()
        || !(0.0..=0.5).contains(&stroke.radius)
        || stroke.radius == 0.0
        || !stroke.hardness.is_finite()
        || !(-2.0..=1.0).contains(&stroke.hardness)
        || stroke.points.iter().any(|point| {
            point
                .iter()
                .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
        })
    {
        return Err(MaskError::InvalidStroke);
    }
    Ok(())
}

fn stamp(
    coverage: &mut [f32],
    width: usize,
    height: usize,
    center: (f32, f32),
    radius: f32,
    stroke: &BrushStroke,
) {
    let falloff_radius = radius * (1.0 - stroke.hardness.min(0.0));
    let min_x = (center.0 - falloff_radius).floor().max(0.0) as usize;
    let max_x = (center.0 + falloff_radius).ceil().min(width as f32) as usize;
    let min_y = (center.1 - falloff_radius).floor().max(0.0) as usize;
    let max_y = (center.1 + falloff_radius).ceil().min(height as f32) as usize;
    let hard_radius = radius * stroke.hardness.max(0.0);

    for y in min_y..max_y {
        for x in min_x..max_x {
            let distance =
                ((x as f32 + 0.5 - center.0).powi(2) + (y as f32 + 0.5 - center.1).powi(2)).sqrt();
            if distance > falloff_radius {
                continue;
            }
            let amount = if distance <= hard_radius || stroke.hardness >= 1.0 {
                1.0
            } else {
                let t = ((distance - hard_radius) / (falloff_radius - hard_radius).max(1e-6))
                    .clamp(0.0, 1.0);
                1.0 - t * t * (3.0 - 2.0 * t)
            };
            let index = y * width + x;
            coverage[index] = if stroke.subtract {
                coverage[index] * (1.0 - amount)
            } else {
                amount + coverage[index] * (1.0 - amount)
            };
        }
    }
}

fn feather_mask(mask: &mut [u8], width: usize, height: usize, radius: usize) {
    let mut horizontal = vec![0; mask.len()];
    let mut next = vec![0; mask.len()];
    for _ in 0..3 {
        blur_axis(mask, &mut horizontal, width, height, radius, true);
        blur_axis(&horizontal, &mut next, width, height, radius, false);
        mask.swap_with_slice(&mut next);
    }
}

fn blur_axis(
    input: &[u8],
    output: &mut [u8],
    width: usize,
    height: usize,
    radius: usize,
    horizontal: bool,
) {
    let (outer, inner) = if horizontal {
        (height, width)
    } else {
        (width, height)
    };
    let window = radius.saturating_mul(2).saturating_add(1) as u64;
    for outer_index in 0..outer {
        let line_start = if horizontal {
            outer_index * width
        } else {
            outer_index
        };
        let stride = if horizontal { 1 } else { width };
        let mut sum = 0_u64;
        for offset in 0..=radius.saturating_mul(2) {
            let sample = (offset as isize - radius as isize).clamp(0, inner as isize - 1) as usize;
            sum += input[line_start + sample * stride] as u64;
        }
        for inner_index in 0..inner {
            if inner_index > 0 {
                let leaving = (inner_index as isize - radius as isize - 1)
                    .clamp(0, inner as isize - 1) as usize;
                let entering = (inner_index + radius).min(inner - 1);
                sum -= input[line_start + leaving * stride] as u64;
                sum += input[line_start + entering * stride] as u64;
            }
            let index = line_start + inner_index * stride;
            output[index] = (sum / window).min(255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::{EditDocument, SourceId};
    use crate::params::{CropRegion, DevelopParams, MaskKind, MaskLayer};
    use std::path::PathBuf;

    fn stroke(subtract: bool, points: Vec<[f32; 2]>) -> BrushStroke {
        BrushStroke {
            subtract,
            points,
            radius: 0.2,
            hardness: 1.0,
        }
    }

    #[test]
    fn brush_strokes_add_and_subtract_coverage() {
        let add = BrushStroke {
            radius: 0.3,
            ..stroke(false, vec![[0.5, 0.5]])
        };
        let subtract = BrushStroke {
            radius: 0.1,
            ..stroke(true, vec![[0.5, 0.5]])
        };
        let strokes = [add, subtract];
        let coverage = rasterize_brush_strokes(&strokes, 20, 20).unwrap();
        assert_eq!(coverage[10 * 20 + 10], 0);
        assert!(coverage[10 * 20 + 6] > 0);
    }

    #[test]
    fn brush_feather_controls_soft_edge_coverage() {
        let hard = stroke(false, vec![[0.5, 0.5]]);
        let feathered = BrushStroke {
            hardness: 0.0,
            ..hard.clone()
        };
        let hard_mask = rasterize_brush_strokes(&[hard], 20, 20).unwrap();
        let feathered_mask = rasterize_brush_strokes(&[feathered], 20, 20).unwrap();
        let edge_pixel = 10 * 20 + 13;

        assert_eq!(hard_mask[edge_pixel], 255);
        assert!(feathered_mask[edge_pixel] > 0);
        assert!(feathered_mask[edge_pixel] < hard_mask[edge_pixel]);
    }

    #[test]
    fn brush_feather_can_extend_beyond_the_brush_radius() {
        let stroke = BrushStroke {
            radius: 0.1,
            hardness: -1.0,
            ..stroke(false, vec![[0.5, 0.5]])
        };
        let coverage = rasterize_brush_strokes(&[stroke], 100, 100).unwrap();
        assert!(coverage[50 * 100 + 50] > 240);
        assert!(coverage[50 * 100 + 50] < 255);
        assert!(coverage[50 * 100 + 34] > 0);
        assert_eq!(coverage[50 * 100 + 30], 0);
    }

    #[test]
    fn compressed_segmentation_mask_resizes_and_can_be_inverted() {
        let raster = compress_mask_raster(2, 2, &[0, 0, 255, 255]).unwrap();
        let mask = MaskLayer {
            id: 2,
            label: "Selection".into(),
            kind: MaskKind::AiSelection,
            develop_override: DevelopParams::default(),
            local_adjustments_enabled: false,
            enabled: true,
            brush_strokes: Vec::new(),
            linear_gradient: None,
            radial_gradient: None,
            segmentation: Some(raster),
            segmentation_model_id: Some("test-model".into()),
            segmentation_feather: 0.0,
            invert: true,
            opacity: 1.0,
        };
        assert_eq!(
            rasterize_mask_layer(&mask, 2, 2).unwrap(),
            vec![255, 255, 0, 0]
        );
        assert_eq!(rasterize_mask_layer(&mask, 4, 4).unwrap().len(), 16);
    }

    #[test]
    fn generated_mask_feather_softens_edges() {
        let raster = compress_mask_raster(
            5,
            5,
            &[
                0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 255, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0,
            ],
        )
        .unwrap();
        let mask = MaskLayer {
            id: 1,
            label: "Feathered".into(),
            kind: MaskKind::AiSelection,
            develop_override: DevelopParams::default(),
            local_adjustments_enabled: false,
            enabled: true,
            brush_strokes: Vec::new(),
            linear_gradient: None,
            radial_gradient: None,
            segmentation: Some(raster),
            segmentation_model_id: Some("test-model".into()),
            segmentation_feather: 0.1,
            invert: false,
            opacity: 1.0,
        };
        let result = rasterize_mask_layer(&mask, 5, 5).unwrap();
        assert!(result[2 * 5 + 2] > result[2 * 5 + 1]);
        assert!(result[2 * 5 + 1] > 0);
        assert!(result[2 * 5 + 1] < 255);
    }

    #[test]
    fn rgba8_mask_blend_preserves_unmasked_pixels() {
        let base = [10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255];
        let local = [110, 120, 130, 255, 140, 150, 160, 255, 170, 180, 190, 255];
        let result = apply_masked_rgba8(&base, &local, &[0, 128, 255]).unwrap();
        assert_eq!(&result[..4], &base[..4]);
        assert!(result[4] > base[4] && result[4] < local[4]);
        assert_eq!(&result[8..], &local[8..]);
        assert!(apply_masked_rgba8(&base, &local, &[0]).is_err());
    }

    #[test]
    fn output_mask_raster_follows_crop_transform() {
        let raster = compress_mask_raster(4, 2, &[0, 0, 255, 255, 0, 0, 255, 255]).unwrap();
        let mask = MaskLayer {
            id: 1,
            label: "Right side".into(),
            kind: MaskKind::AiSelection,
            develop_override: DevelopParams::default(),
            local_adjustments_enabled: false,
            enabled: true,
            brush_strokes: Vec::new(),
            linear_gradient: None,
            radial_gradient: None,
            segmentation: Some(raster),
            segmentation_model_id: Some("test-model".into()),
            segmentation_feather: 0.0,
            invert: false,
            opacity: 1.0,
        };
        let crop = CropParams {
            region: Some(CropRegion {
                x: 0.5,
                y: 0.0,
                width: 0.5,
                height: 1.0,
            }),
            ..CropParams::default()
        };

        assert_eq!(
            rasterize_mask_layer_for_output(&mask, 4, 2, 2, 2, &crop).unwrap(),
            vec![255; 4]
        );
    }

    #[test]
    fn masked_rgb_blends_original_and_processed_values() {
        let original = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let processed = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
        let output = apply_masked_rgb(&original, &processed, &[255, 0]).unwrap();
        assert_eq!(output, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn crop_transform_coordinate_mapping_round_trips() {
        let crop = CropParams {
            region: Some(CropRegion {
                x: 0.1,
                y: 0.15,
                width: 0.7,
                height: 0.6,
            }),
            rotation_degrees: 7.0,
            scale_x: 1.2,
            scale_y: 0.9,
            shear_x: 0.1,
            shear_y: -0.05,
            ..Default::default()
        };
        let output = [0.4, 0.55];
        let source = output_uv_to_source_uv(output, 4000, 3000, &crop);
        let round_trip = source_uv_to_output_uv(source, 4000, 3000, &crop);
        assert!((round_trip[0] - output[0]).abs() < 1e-5);
        assert!((round_trip[1] - output[1]).abs() < 1e-5);
    }

    #[test]
    fn output_mapping_accepts_crop_mode_rotation_center() {
        let crop = CropParams {
            rotation_degrees: 90.0,
            ..CropParams::default()
        };
        let default_center = output_uv_to_source_uv([0.5, 0.25], 100, 100, &crop);
        let crop_center =
            output_uv_to_source_uv_with_center([0.5, 0.25], 100, 100, &crop, Some([0.25, 0.5]));
        assert!((default_center[0] - 0.75).abs() < 1e-5);
        assert!((default_center[1] - 0.5).abs() < 1e-5);
        assert!((crop_center[0] - 0.5).abs() < 1e-5);
        assert!((crop_center[1] - 0.75).abs() < 1e-5);
    }

    #[test]
    fn empty_mask_is_all_zero_and_invalid_dimensions_are_rejected() {
        assert_eq!(rasterize_brush_strokes(&[], 3, 2).unwrap(), vec![0; 6]);
        assert_eq!(
            rasterize_brush_strokes(&[], 0, 2),
            Err(MaskError::InvalidDimensions)
        );
    }

    #[test]
    fn old_mask_documents_deserialize_with_mask_field_defaults() {
        let mut document = EditDocument::new(
            PathBuf::from("photo.arw"),
            SourceId {
                filename: "photo.arw".into(),
                file_size: 1,
                partial_hash: [0; 16],
            },
        );
        document.masks.push(MaskLayer {
            id: 1,
            label: "Legacy brush".into(),
            kind: MaskKind::Brush,
            develop_override: DevelopParams::default(),
            local_adjustments_enabled: false,
            enabled: true,
            brush_strokes: Vec::new(),
            linear_gradient: None,
            radial_gradient: None,
            segmentation: None,
            segmentation_model_id: None,
            segmentation_feather: 0.0,
            invert: false,
            opacity: 1.0,
        });
        let mut value = serde_json::to_value(document).unwrap();
        value["masks"][0]
            .as_object_mut()
            .unwrap()
            .remove("brush_strokes");
        value["masks"][0]
            .as_object_mut()
            .unwrap()
            .remove("segmentation");
        value["masks"][0]
            .as_object_mut()
            .unwrap()
            .remove("segmentation_feather");
        value["masks"][0]
            .as_object_mut()
            .unwrap()
            .remove("local_adjustments_enabled");
        value["masks"][0].as_object_mut().unwrap().remove("invert");
        let parsed: EditDocument = serde_json::from_value(value).unwrap();
        assert!(parsed.masks[0].brush_strokes.is_empty());
        assert!(!parsed.masks[0].local_adjustments_enabled);
        assert!((parsed.masks[0].segmentation_feather - 0.0).abs() < 1e-6);
    }

    #[test]
    fn merge_mask_layers_unions_checked_masks() {
        let mut m1 = MaskLayer {
            id: 1,
            label: "Left".into(),
            kind: crate::MaskKind::AiSelection,
            enabled: true,
            brush_strokes: Vec::new(),
            linear_gradient: None,
            radial_gradient: None,
            segmentation: Some(compress_mask_raster(4, 2, &[255, 255, 0, 0, 255, 255, 0, 0]).unwrap()),
            segmentation_model_id: None,
            segmentation_feather: 0.0,
            invert: false,
            develop_override: DevelopParams::default(),
            local_adjustments_enabled: false,
            opacity: 1.0,
        };
        m1.develop_override.exposure = 0.5;
        let m2 = MaskLayer {
            id: 2,
            label: "Right".into(),
            kind: crate::MaskKind::Brush,
            enabled: true,
            brush_strokes: vec![BrushStroke {
                points: vec![[0.875, 0.25]],
                radius: 0.25,
                hardness: 1.0,
                subtract: false,
            }],
            linear_gradient: None,
            radial_gradient: None,
            segmentation: None,
            segmentation_model_id: None,
            segmentation_feather: 0.0,
            invert: false,
            develop_override: DevelopParams::default(),
            local_adjustments_enabled: false,
            opacity: 1.0,
        };
        let merged = merge_mask_layers(&[m1, m2], 99, 4, 2).unwrap();
        assert_eq!(merged.id, 99);
        assert_eq!(merged.label, "Left + Right");
        assert_eq!(merged.kind, crate::MaskKind::AiSelection);
        assert!((merged.develop_override.exposure - 0.5).abs() < 1e-5);
        let cov = rasterize_mask_layer(&merged, 4, 2).unwrap();
        assert_eq!(cov[0], 255);
        assert!(cov[3] > 200);
    }

    #[test]
    fn intersect_mask_layers_takes_minimum_coverage() {
        let m1 = MaskLayer {
            id: 1,
            label: "Left".into(),
            kind: crate::MaskKind::AiSelection,
            enabled: true,
            brush_strokes: Vec::new(),
            linear_gradient: None,
            radial_gradient: None,
            segmentation: Some(compress_mask_raster(4, 1, &[255, 255, 0, 0]).unwrap()),
            segmentation_model_id: None,
            segmentation_feather: 0.0,
            invert: false,
            develop_override: DevelopParams::default(),
            local_adjustments_enabled: false,
            opacity: 1.0,
        };
        let m2 = MaskLayer {
            id: 2,
            label: "Middle".into(),
            kind: crate::MaskKind::AiSelection,
            enabled: true,
            brush_strokes: Vec::new(),
            linear_gradient: None,
            radial_gradient: None,
            segmentation: Some(compress_mask_raster(4, 1, &[0, 255, 255, 0]).unwrap()),
            segmentation_model_id: None,
            segmentation_feather: 0.0,
            invert: false,
            develop_override: DevelopParams::default(),
            local_adjustments_enabled: false,
            opacity: 1.0,
        };
        let intersected = intersect_mask_layers(&[m1, m2], 100, 4, 1).unwrap();
        assert_eq!(intersected.label, "Left & Middle");
        let cov = rasterize_mask_layer(&intersected, 4, 1).unwrap();
        assert_eq!(cov, vec![0, 255, 0, 0]);
    }

    #[test]
    fn linear_and_radial_gradient_masks_rasterize_smoothly() {
        let lin = MaskLayer {
            id: 1,
            label: "Linear".into(),
            kind: MaskKind::LinearGradient,
            develop_override: DevelopParams::default(),
            local_adjustments_enabled: false,
            enabled: true,
            brush_strokes: Vec::new(),
            linear_gradient: Some(crate::LinearGradientMask {
                start: [0.0, 0.0],
                end: [1.0, 0.0],
            }),
            radial_gradient: None,
            segmentation: None,
            segmentation_model_id: None,
            segmentation_feather: 0.0,
            invert: false,
            opacity: 1.0,
        };
        let lin_cov = rasterize_mask_layer(&lin, 4, 1).unwrap();
        assert!(lin_cov[0] > lin_cov[1] && lin_cov[1] > lin_cov[2] && lin_cov[2] > lin_cov[3]);

        let rad = MaskLayer {
            id: 2,
            label: "Radial".into(),
            kind: MaskKind::RadialGradient,
            develop_override: DevelopParams::default(),
            local_adjustments_enabled: false,
            enabled: true,
            brush_strokes: Vec::new(),
            linear_gradient: None,
            radial_gradient: Some(crate::RadialGradientMask {
                center: [0.5, 0.5],
                radius: [0.25, 0.25],
                feather: 0.5,
            }),
            segmentation: None,
            segmentation_model_id: None,
            segmentation_feather: 0.0,
            invert: false,
            opacity: 1.0,
        };
        let rad_cov = rasterize_mask_layer(&rad, 5, 5).unwrap();
        assert_eq!(rad_cov[2 * 5 + 2], 255);
        assert_eq!(rad_cov[0], 0);
    }

    fn brush_mask(id: u64, label: &str, strokes: Vec<BrushStroke>) -> MaskLayer {
        MaskLayer {
            id,
            label: label.to_string(),
            kind: crate::params::MaskKind::Brush,
            develop_override: DevelopParams::default(),
            local_adjustments_enabled: false,
            enabled: true,
            brush_strokes: strokes,
            linear_gradient: None,
            radial_gradient: None,
            segmentation: None,
            segmentation_model_id: None,
            segmentation_feather: 0.0,
            invert: false,
            opacity: 1.0,
        }
    }

    #[test]
    fn compress_mask_raster_roundtrips_through_rasterize() {
        let coverage: Vec<u8> = (0..16).map(|i| (i * 17) as u8).collect();
        let raster = compress_mask_raster(4, 4, &coverage).expect("compress");
        assert_eq!((raster.width, raster.height), (4, 4));
        assert!(!raster.compressed_coverage.is_empty());

        let layer = brush_mask(1, "seg", Vec::new());
        let layer = MaskLayer {
            segmentation: Some(raster),
            ..layer
        };
        let restored = rasterize_mask_layer(&layer, 4, 4).expect("rasterize seg");
        assert_eq!(restored, coverage);
    }

    #[test]
    fn compress_mask_raster_error_cases() {
        assert_eq!(
            compress_mask_raster(0, 4, &[]),
            Err(MaskError::InvalidDimensions)
        );
        assert_eq!(
            compress_mask_raster(4, 0, &[]),
            Err(MaskError::InvalidDimensions)
        );
        assert_eq!(
            compress_mask_raster(4, 4, &[0u8; 15]),
            Err(MaskError::BufferMismatch)
        );
        assert_eq!(
            compress_mask_raster(4, 4, &[0u8; 17]),
            Err(MaskError::BufferMismatch)
        );
        // >64M pixels is rejected before the length check (no huge alloc).
        assert_eq!(
            compress_mask_raster(8000, 8001, &[]),
            Err(MaskError::InvalidDimensions)
        );
    }

    #[test]
    fn merge_and_intersect_mask_layers_union_and_intersection() {
        let left = brush_mask(
            1,
            "Left",
            vec![BrushStroke {
                subtract: false,
                points: vec![[0.25, 0.5]],
                radius: 0.25,
                hardness: 1.0,
            }],
        );
        let right = brush_mask(
            2,
            "Right",
            vec![BrushStroke {
                subtract: false,
                points: vec![[0.75, 0.5]],
                radius: 0.25,
                hardness: 1.0,
            }],
        );

        let merged = merge_mask_layers(&[left.clone(), right.clone()], 42, 20, 20).expect("merge");
        assert_eq!(merged.id, 42);
        assert_eq!(merged.label, "Left + Right");
        assert_eq!(merged.kind, crate::params::MaskKind::AiSelection);
        assert!(merged.segmentation.is_some());
        let merged_cov = rasterize_mask_layer(&merged, 20, 20).expect("merged raster");
        // Both lobes covered in the union...
        assert!(merged_cov[10 * 20 + 5] > 0);
        assert!(merged_cov[10 * 20 + 15] > 0);

        let intersected =
            intersect_mask_layers(&[left, right], 7, 20, 20).expect("intersect");
        assert_eq!(intersected.id, 7);
        assert_eq!(intersected.label, "Left & Right");
        let inter_cov = rasterize_mask_layer(&intersected, 20, 20).expect("inter raster");
        let left_cov = rasterize_mask_layer(
            &brush_mask(
                1,
                "Left",
                vec![BrushStroke {
                    subtract: false,
                    points: vec![[0.25, 0.5]],
                    radius: 0.25,
                    hardness: 1.0,
                }],
            ),
            20,
            20,
        )
        .unwrap();
        // Intersection is everywhere <= the left mask alone.
        assert!(inter_cov.iter().zip(&left_cov).all(|(i, l)| i <= l));
        // The far-right lobe is only in `right`, so the intersection is empty there.
        assert_eq!(inter_cov[10 * 20 + 18], 0);
    }

    #[test]
    fn merge_mask_layers_rejects_empty_and_zero_dims() {
        assert_eq!(
            merge_mask_layers(&[], 1, 20, 20),
            Err(MaskError::InvalidDimensions)
        );
        let one = brush_mask(1, "One", vec![stroke(false, vec![[0.5, 0.5]])]);
        assert_eq!(
            merge_mask_layers(std::slice::from_ref(&one), 1, 0, 20),
            Err(MaskError::InvalidDimensions)
        );
        assert_eq!(
            intersect_mask_layers(&[one], 1, 20, 0),
            Err(MaskError::InvalidDimensions)
        );
    }

    #[test]
    fn merge_mask_layers_blank_labels_fall_back_to_count_label() {
        let a = brush_mask(1, "  ", vec![stroke(false, vec![[0.5, 0.5]])]);
        let b = brush_mask(2, "", vec![stroke(false, vec![[0.5, 0.5]])]);
        let merged = merge_mask_layers(&[a, b], 3, 10, 10).expect("merge blank");
        assert_eq!(merged.label, "Merged (2)");
    }

    #[test]
    fn uv_mapping_identity_region_and_roundtrip() {
        let identity = CropParams::default();
        assert_eq!(
            output_uv_to_source_uv([0.3, 0.7], 4000, 3000, &identity),
            [0.3, 0.7]
        );
        assert_eq!(
            source_uv_to_output_uv([0.3, 0.7], 4000, 3000, &identity),
            [0.3, 0.7]
        );

        // Pure region crop (no rotation/scale): output (0,0) is region origin.
        let region_crop = CropParams {
            region: Some(CropRegion {
                x: 0.25,
                y: 0.1,
                width: 0.5,
                height: 0.8,
            }),
            ..CropParams::default()
        };
        let mapped = output_uv_to_source_uv([0.0, 0.0], 4000, 3000, &region_crop);
        assert!((mapped[0] - 0.25).abs() < 1e-6 && (mapped[1] - 0.1).abs() < 1e-6);
        let mapped = output_uv_to_source_uv([1.0, 1.0], 4000, 3000, &region_crop);
        assert!((mapped[0] - 0.75).abs() < 1e-6 && (mapped[1] - 0.9).abs() < 1e-6);

        // Full transform (rotation + scale + shear): source->output->source
        // round-trips back to the start point.
        let transformed = CropParams {
            region: Some(CropRegion {
                x: 0.1,
                y: 0.05,
                width: 0.8,
                height: 0.9,
            }),
            rotation_degrees: 7.0,
            scale_x: 1.25,
            scale_y: 0.8,
            shear_x: 0.05,
            shear_y: -0.03,
            ..CropParams::default()
        };
        for point in [[0.2, 0.3], [0.5, 0.5], [0.8, 0.65]] {
            let output = source_uv_to_output_uv(point, 6000, 4000, &transformed);
            let back = output_uv_to_source_uv(output, 6000, 4000, &transformed);
            assert!((back[0] - point[0]).abs() < 1e-4, "{point:?} -> {output:?} -> {back:?}");
            assert!((back[1] - point[1]).abs() < 1e-4, "{point:?} -> {output:?} -> {back:?}");
        }
    }

    #[test]
    fn uv_mapping_custom_rotation_center_is_honored() {
        let crop = CropParams {
            rotation_degrees: 90.0,
            ..CropParams::default()
        };
        // Rotating about the (0.25, 0.5) center instead of the default center
        // moves the mapping.
        let default_center = output_uv_to_source_uv([0.6, 0.5], 1000, 1000, &crop);
        let custom = output_uv_to_source_uv_with_center(
            [0.6, 0.5],
            1000,
            1000,
            &crop,
            Some([0.25, 0.5]),
        );
        assert!(
            (custom[0] - default_center[0]).abs() > 0.05
                || (custom[1] - default_center[1]).abs() > 0.05,
            "custom center must change the mapping: {default_center:?} vs {custom:?}"
        );
        // The center itself is a fixed point of the rotation.
        let center_fixed = output_uv_to_source_uv_with_center(
            [0.25, 0.5],
            1000,
            1000,
            &crop,
            Some([0.25, 0.5]),
        );
        assert!((center_fixed[0] - 0.25).abs() < 1e-6);
        assert!((center_fixed[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn apply_masked_rgb_and_rgba8_blend_values() {
        let original = vec![0.0f32, 1.0, 0.5];
        let processed = vec![1.0f32, 0.0, 0.5];
        // Full coverage -> processed; zero coverage -> original.
        assert_eq!(
            apply_masked_rgb(&original, &processed, &[255]).unwrap(),
            processed
        );
        assert_eq!(
            apply_masked_rgb(&original, &processed, &[0]).unwrap(),
            original
        );
        // 128/255 coverage interpolates linearly.
        let mid = apply_masked_rgb(&original, &processed, &[128]).unwrap();
        let amount = 128.0f32 / 255.0;
        assert!((mid[0] - amount).abs() < 1e-6);
        assert!((mid[1] - (1.0 - amount)).abs() < 1e-6);
        assert_eq!(mid[2], 0.5);

        // Empty buffers are a valid no-op blend.
        assert_eq!(
            apply_masked_rgb(&[], &[], &[]),
            Ok(Vec::<f32>::new())
        );

        let base = vec![0u8, 100, 200, 255];
        let local = vec![255u8, 100, 0, 0];
        assert_eq!(apply_masked_rgba8(&base, &local, &[255]).unwrap(), local);
        assert_eq!(apply_masked_rgba8(&base, &local, &[0]).unwrap(), base);
        let blended = apply_masked_rgba8(&base, &local, &[128]).unwrap();
        assert!((blended[0] as i32 - 128).abs() <= 1);
        assert_eq!(blended[1], 100, "equal channels stay put");
    }

    #[test]
    fn apply_masked_error_cases() {
        assert_eq!(
            apply_masked_rgb(&[0.0; 3], &[0.0; 6], &[0]),
            Err(MaskError::BufferMismatch)
        );
        assert_eq!(
            apply_masked_rgb(&[0.0; 4], &[0.0; 4], &[0, 0]),
            Err(MaskError::BufferMismatch),
            "length not a multiple of 3"
        );
        assert_eq!(
            apply_masked_rgb(&[0.0; 6], &[0.0; 6], &[0]),
            Err(MaskError::BufferMismatch),
            "coverage length must equal pixel count"
        );
        assert_eq!(
            apply_masked_rgba8(&[0u8; 4], &[0u8; 8], &[0]),
            Err(MaskError::BufferMismatch)
        );
        assert_eq!(
            apply_masked_rgba8(&[0u8; 4], &[0u8; 4], &[0, 0]),
            Err(MaskError::BufferMismatch)
        );
    }

    #[test]
    fn rasterize_for_output_identity_matches_source_raster() {
        let layer = brush_mask(
            1,
            "Dot",
            vec![BrushStroke {
                subtract: false,
                points: vec![[0.5, 0.5]],
                radius: 0.2,
                hardness: 1.0,
            }],
        );
        let src = rasterize_mask_layer(&layer, 20, 20).unwrap();
        let out =
            rasterize_mask_layer_for_output(&layer, 20, 20, 20, 20, &CropParams::default())
                .unwrap();
        assert_eq!(out, src);

        // Zero output dims are rejected.
        assert_eq!(
            rasterize_mask_layer_for_output(&layer, 20, 20, 0, 20, &CropParams::default()),
            Err(MaskError::InvalidDimensions)
        );
        assert_eq!(
            rasterize_mask_layer_for_output(&layer, 20, 20, 20, 0, &CropParams::default()),
            Err(MaskError::InvalidDimensions)
        );
    }

    #[test]
    fn rasterize_for_output_downscale_preserves_center_coverage() {
        let layer = brush_mask(
            1,
            "Dot",
            vec![BrushStroke {
                subtract: false,
                points: vec![[0.5, 0.5]],
                radius: 0.3,
                hardness: 1.0,
            }],
        );
        let out = rasterize_mask_layer_for_output(&layer, 40, 40, 10, 10, &CropParams::default())
            .unwrap();
        assert_eq!(out.len(), 100);
        assert!(out[5 * 10 + 5] > 200, "center stays covered when downscaled");
        assert_eq!(out[0], 0, "corner outside the brush stays empty");
    }
}
