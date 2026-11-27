use serde::{Deserialize, Serialize};

/// An axis-aligned rectangle in pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Computes the required overlap apron in pixels from active spatial kernel radii (§5.1).
pub fn compute_apron_px(
    sharpen_radius: u32,
    local_contrast_radius: u32,
    lens_warp_max_disp: u32,
    denoise_radius: u32,
    safety_margin: u32,
) -> u32 {
    sharpen_radius
        .max(local_contrast_radius)
        .max(lens_warp_max_disp)
        .max(denoise_radius)
        .saturating_add(safety_margin)
}

/// Describes how a large image is subdivided into fixed-size tiles with an
/// overlap "apron" halo used for filter kernels that read neighbouring pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileLayout {
    pub image_width: u32,
    pub image_height: u32,
    /// Tile edge length (e.g. 1024).
    pub tile_size: u32,
    /// Overlap / halo in pixels added around each tile for filter support.
    pub apron: u32,
}

impl TileLayout {
    /// Enumerate all core tiles covering the image (without apron).
    pub fn tiles(&self) -> Vec<TileRect> {
        let mut out = Vec::new();
        if self.image_width == 0 || self.image_height == 0 || self.tile_size == 0 {
            return out;
        }
        let mut y = 0u32;
        while y < self.image_height {
            let h = (self.image_height - y).min(self.tile_size);
            let mut x = 0u32;
            while x < self.image_width {
                let w = (self.image_width - x).min(self.tile_size);
                out.push(TileRect {
                    x,
                    y,
                    width: w,
                    height: h,
                });
                x += self.tile_size;
            }
            y += self.tile_size;
        }
        out
    }

    /// Return the tile expanded by the apron, clamped to the image bounds.
    pub fn tile_with_apron(&self, tile: &TileRect) -> TileRect {
        let x0 = tile.x.saturating_sub(self.apron);
        let y0 = tile.y.saturating_sub(self.apron);
        let x1 = (tile.x + tile.width + self.apron).min(self.image_width);
        let y1 = (tile.y + tile.height + self.apron).min(self.image_height);
        TileRect {
            x: x0,
            y: y0,
            width: x1 - x0,
            height: y1 - y0,
        }
    }

    /// Returns the local coordinates of `core_tile` inside its `apron_tile`.
    pub fn core_rect_in_apron(&self, core_tile: &TileRect, apron_tile: &TileRect) -> TileRect {
        TileRect {
            x: core_tile.x.saturating_sub(apron_tile.x),
            y: core_tile.y.saturating_sub(apron_tile.y),
            width: core_tile.width,
            height: core_tile.height,
        }
    }

    /// Number of tile columns.
    pub fn cols(&self) -> u32 {
        if self.tile_size == 0 {
            return 0;
        }
        self.image_width.div_ceil(self.tile_size)
    }

    /// Number of tile rows.
    pub fn rows(&self) -> u32 {
        if self.tile_size == 0 {
            return 0;
        }
        self.image_height.div_ceil(self.tile_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_count_9504x6336() {
        let layout = TileLayout {
            image_width: 9504,
            image_height: 6336,
            tile_size: 1024,
            apron: 64,
        };
        let tiles = layout.tiles();
        let expected_cols = 9504_u32.div_ceil(1024);
        let expected_rows = 6336_u32.div_ceil(1024);
        assert_eq!(layout.cols(), expected_cols);
        assert_eq!(layout.rows(), expected_rows);
        assert_eq!(tiles.len() as u32, expected_cols * expected_rows);
    }

    #[test]
    fn apron_clamps_to_bounds() {
        let layout = TileLayout {
            image_width: 2048,
            image_height: 2048,
            tile_size: 1024,
            apron: 64,
        };
        let tl = TileRect {
            x: 0,
            y: 0,
            width: 1024,
            height: 1024,
        };
        let expanded = layout.tile_with_apron(&tl);
        assert_eq!(expanded.x, 0);
        assert_eq!(expanded.y, 0);
        assert_eq!(expanded.width, 1024 + 64);
        assert_eq!(expanded.height, 1024 + 64);

        let br = TileRect {
            x: 1024,
            y: 1024,
            width: 1024,
            height: 1024,
        };
        let br_exp = layout.tile_with_apron(&br);
        let core_in_apron = layout.core_rect_in_apron(&br, &br_exp);
        assert_eq!(core_in_apron.x, 64);
        assert_eq!(core_in_apron.y, 64);
        assert_eq!(core_in_apron.width, 1024);
        assert_eq!(core_in_apron.height, 1024);
    }

    #[test]
    fn tiles_cover_full_image() {
        let layout = TileLayout {
            image_width: 3000,
            image_height: 2000,
            tile_size: 1024,
            apron: 0,
        };
        let tiles = layout.tiles();
        let total_pixels: u64 = tiles.iter().map(|t| t.width as u64 * t.height as u64).sum();
        assert_eq!(total_pixels, 3000 * 2000);
    }

    #[test]
    fn apron_formula_matches_spec() {
        assert_eq!(compute_apron_px(4, 16, 40, 12, 8), 48);
    }
}
