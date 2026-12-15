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

    fn layout(w: u32, h: u32, tile: u32, apron: u32) -> TileLayout {
        TileLayout {
            image_width: w,
            image_height: h,
            tile_size: tile,
            apron,
        }
    }

    #[test]
    fn apron_px_takes_max_radius_plus_margin_and_saturates() {
        assert_eq!(compute_apron_px(0, 0, 0, 0, 0), 0);
        assert_eq!(compute_apron_px(5, 0, 0, 0, 0), 5);
        assert_eq!(compute_apron_px(0, 9, 0, 0, 3), 12);
        assert_eq!(compute_apron_px(0, 0, 7, 0, 0), 7);
        assert_eq!(compute_apron_px(0, 0, 0, 11, 1), 12);
        // Saturating add: no wraparound to a small apron on huge radii.
        assert_eq!(compute_apron_px(u32::MAX, 0, 0, 0, 16), u32::MAX);
        assert_eq!(compute_apron_px(10, 0, 0, 0, u32::MAX), u32::MAX);
    }

    #[test]
    fn degenerate_layouts_produce_no_tiles() {
        for l in [
            layout(0, 100, 1024, 64),
            layout(100, 0, 1024, 64),
            layout(0, 0, 1024, 64),
            layout(100, 100, 0, 64),
        ] {
            assert!(l.tiles().is_empty(), "{l:?}");
        }
        assert_eq!(layout(0, 100, 1024, 0).cols(), 0);
        assert_eq!(layout(100, 0, 1024, 0).rows(), 0);
        assert_eq!(layout(100, 100, 0, 0).cols(), 0);
        assert_eq!(layout(100, 100, 0, 0).rows(), 0);
    }

    #[test]
    fn tiles_exact_multiples_and_single_pixel() {
        let exact = layout(2048, 2048, 1024, 0);
        let tiles = exact.tiles();
        assert_eq!(tiles.len(), 4);
        assert!(tiles.iter().all(|t| t.width == 1024 && t.height == 1024));
        assert_eq!(exact.cols(), 2);
        assert_eq!(exact.rows(), 2);

        let single = layout(1, 1, 1024, 64);
        assert_eq!(
            single.tiles(),
            vec![TileRect {
                x: 0,
                y: 0,
                width: 1,
                height: 1
            }]
        );
        assert_eq!(single.cols(), 1);
        assert_eq!(single.rows(), 1);

        // Image smaller than one tile still yields exactly one partial tile.
        let small = layout(500, 300, 1024, 0);
        assert_eq!(small.tiles().len(), 1);
        assert_eq!((small.tiles()[0].width, small.tiles()[0].height), (500, 300));
    }

    #[test]
    fn tiles_are_row_major_without_gaps_or_overlap() {
        let l = layout(2500, 1200, 1024, 32);
        let tiles = l.tiles();
        assert_eq!(tiles.len() as u32, l.cols() * l.rows());
        // Row-major: x cycles fastest, y advances per row.
        assert_eq!(
            tiles.iter().map(|t| (t.x, t.y)).collect::<Vec<_>>(),
            vec![
                (0, 0),
                (1024, 0),
                (2048, 0),
                (0, 1024),
                (1024, 1024),
                (2048, 1024),
            ]
        );
        // Edge tiles are partial.
        assert_eq!(tiles[2].width, 452);
        assert_eq!(tiles[3].height, 176);
        // No two tiles overlap.
        for (i, a) in tiles.iter().enumerate() {
            for b in tiles.iter().skip(i + 1) {
                let disjoint = a.x + a.width <= b.x
                    || b.x + b.width <= a.x
                    || a.y + a.height <= b.y
                    || b.y + b.height <= a.y;
                assert!(disjoint, "{a:?} overlaps {b:?}");
            }
        }
    }

    #[test]
    fn tile_with_apron_interior_zero_and_oversized() {
        let l = layout(4096, 4096, 1024, 64);
        // Interior tile expands on all four sides.
        let mid = TileRect {
            x: 1024,
            y: 1024,
            width: 1024,
            height: 1024,
        };
        assert_eq!(
            l.tile_with_apron(&mid),
            TileRect {
                x: 960,
                y: 960,
                width: 1152,
                height: 1152
            }
        );

        // Zero apron is the identity.
        let plain = layout(4096, 4096, 1024, 0);
        assert_eq!(plain.tile_with_apron(&mid), mid);

        // Apron larger than the image clamps to the whole frame.
        let huge = layout(300, 200, 1024, 10_000);
        let only = huge.tiles()[0];
        assert_eq!(
            huge.tile_with_apron(&only),
            TileRect {
                x: 0,
                y: 0,
                width: 300,
                height: 200
            }
        );

        // Partial right-edge tile expands left but not past the edge.
        let edge = layout(2500, 1024, 1024, 64);
        let right = edge.tiles()[2];
        assert_eq!(right.width, 452);
        let expanded = edge.tile_with_apron(&right);
        assert_eq!(expanded.x, 2048 - 64);
        assert_eq!(expanded.width, 452 + 64);
        assert_eq!(expanded.x + expanded.width, 2500);
    }

    #[test]
    fn core_rect_in_apron_offsets_and_saturates() {
        let l = layout(4096, 4096, 1024, 64);
        let core = TileRect {
            x: 2048,
            y: 1024,
            width: 1024,
            height: 1024,
        };
        let apron_tile = l.tile_with_apron(&core);
        let local = l.core_rect_in_apron(&core, &apron_tile);
        assert_eq!((local.x, local.y), (64, 64));
        assert_eq!((local.width, local.height), (1024, 1024));
        // Reconstructing the core from the apron tile + local rect is exact.
        assert_eq!(apron_tile.x + local.x, core.x);
        assert_eq!(apron_tile.y + local.y, core.y);

        // Apron tile origin beyond the core saturates to zero instead of
        // underflowing.
        let stray = TileRect {
            x: 3000,
            y: 3000,
            width: 10,
            height: 10,
        };
        let local = l.core_rect_in_apron(&core, &stray);
        assert_eq!((local.x, local.y), (0, 0));
        assert_eq!((local.width, local.height), (core.width, core.height));
    }
}
