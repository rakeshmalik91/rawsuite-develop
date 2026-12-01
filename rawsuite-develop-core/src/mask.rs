use std::io::{Read, Write};

use flate2::{Compression, read::ZlibDecoder, write::ZlibEncoder};

use crate::params::{BrushStroke, CropParams, MaskLayer, MaskRaster};

const MAX_MASK_RASTER_PIXELS: usize = 64_000_000;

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
        resize_mask(
            &base,
            raster.width as usize,
            raster.height as usize,
            width as usize,
            height as usize,
        )
    } else {
        vec![0.0; output_len]
    };

    apply_brush_strokes(
        &mut coverage,
        width as usize,
        height as usize,
        &mask.brush_strokes,
    )?;
    if mask.invert {
        coverage.iter_mut().for_each(|value| *value = 1.0 - *value);
    }
    Ok(coverage
        .into_iter()
        .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect())
}

fn resize_mask(
    input: &[u8],
    input_width: usize,
    input_height: usize,
    output_width: usize,
    output_height: usize,
) -> Vec<f32> {
    let mut output = vec![0.0; output_width * output_height];
    for y in 0..output_height {
        let source_y = ((y as f32 + 0.5) * input_height as f32 / output_height as f32 - 0.5)
            .clamp(0.0, (input_height - 1) as f32);
        let y0 = source_y.floor() as usize;
        let y1 = (y0 + 1).min(input_height - 1);
        let fy = source_y - y0 as f32;
        for x in 0..output_width {
            let source_x = ((x as f32 + 0.5) * input_width as f32 / output_width as f32 - 0.5)
                .clamp(0.0, (input_width - 1) as f32);
            let x0 = source_x.floor() as usize;
            let x1 = (x0 + 1).min(input_width - 1);
            let fx = source_x - x0 as f32;
            let top = input[y0 * input_width + x0] as f32 * (1.0 - fx)
                + input[y0 * input_width + x1] as f32 * fx;
            let bottom = input[y1 * input_width + x0] as f32 * (1.0 - fx)
                + input[y1 * input_width + x1] as f32 * fx;
            output[y * output_width + x] = (top * (1.0 - fy) + bottom * fy) / 255.0;
        }
    }
    output
}

/// Maps an output-image UV through crop and geometry to source-image UV.
pub fn output_uv_to_source_uv(
    output_uv: [f32; 2],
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
        || original.len() % 3 != 0
        || original.len() / 3 != coverage.len()
    {
        return Err(MaskError::BufferMismatch);
    }
    let mut output = Vec::with_capacity(original.len());
    for (pixel, (original, processed)) in coverage
        .iter()
        .zip(original.chunks_exact(3).zip(processed.chunks_exact(3)))
    {
        let amount = *pixel as f32 / 255.0;
        for channel in 0..3 {
            output.push(original[channel] + (processed[channel] - original[channel]) * amount);
        }
    }
    Ok(output)
}

fn validate_stroke(stroke: &BrushStroke) -> Result<(), MaskError> {
    if stroke.points.is_empty()
        || !stroke.radius.is_finite()
        || !(0.0..=0.5).contains(&stroke.radius)
        || stroke.radius == 0.0
        || !stroke.hardness.is_finite()
        || !(0.0..=1.0).contains(&stroke.hardness)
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
    let min_x = (center.0 - radius).floor().max(0.0) as usize;
    let max_x = (center.0 + radius).ceil().min(width as f32) as usize;
    let min_y = (center.1 - radius).floor().max(0.0) as usize;
    let max_y = (center.1 + radius).ceil().min(height as f32) as usize;
    let hard_radius = radius * stroke.hardness;

    for y in min_y..max_y {
        for x in min_x..max_x {
            let distance =
                ((x as f32 + 0.5 - center.0).powi(2) + (y as f32 + 0.5 - center.1).powi(2)).sqrt();
            if distance > radius {
                continue;
            }
            let amount = if distance <= hard_radius || stroke.hardness >= 1.0 {
                1.0
            } else {
                let t =
                    ((distance - hard_radius) / (radius - hard_radius).max(1e-6)).clamp(0.0, 1.0);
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
    fn compressed_segmentation_mask_resizes_and_can_be_inverted() {
        let raster = compress_mask_raster(2, 2, &[0, 0, 255, 255]).unwrap();
        let mask = MaskLayer {
            id: 2,
            label: "Selection".into(),
            kind: MaskKind::AiSelection,
            develop_override: DevelopParams::default(),
            enabled: true,
            brush_strokes: Vec::new(),
            segmentation: Some(raster),
            segmentation_model_id: Some("test-model".into()),
            invert: true,
        };
        assert_eq!(
            rasterize_mask_layer(&mask, 2, 2).unwrap(),
            vec![255, 255, 0, 0]
        );
        assert_eq!(rasterize_mask_layer(&mask, 4, 4).unwrap().len(), 16);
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
        let mut crop = CropParams::default();
        crop.region = Some(CropRegion {
            x: 0.1,
            y: 0.15,
            width: 0.7,
            height: 0.6,
        });
        crop.rotation_degrees = 7.0;
        crop.scale_x = 1.2;
        crop.scale_y = 0.9;
        crop.shear_x = 0.1;
        crop.shear_y = -0.05;
        let output = [0.4, 0.55];
        let source = output_uv_to_source_uv(output, 4000, 3000, &crop);
        let round_trip = source_uv_to_output_uv(source, 4000, 3000, &crop);
        assert!((round_trip[0] - output[0]).abs() < 1e-5);
        assert!((round_trip[1] - output[1]).abs() < 1e-5);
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
    fn old_mask_documents_deserialize_without_brush_strokes() {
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
            enabled: true,
            brush_strokes: Vec::new(),
            segmentation: None,
            segmentation_model_id: None,
            invert: false,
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
        value["masks"][0].as_object_mut().unwrap().remove("invert");
        let parsed: EditDocument = serde_json::from_value(value).unwrap();
        assert!(parsed.masks[0].brush_strokes.is_empty());
    }
}
