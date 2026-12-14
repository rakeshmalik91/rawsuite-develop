# Color & GPU Processing Pipeline

RawSuite: Develop splits **CPU RAW decoding/demosaicing** (executed once per image load) from the **GPU scene-referred look pipeline** (re-executed interactively on every parameter edit in < 1 ms at 2.5K proxy resolution).

## Pipeline Stages

```mermaid
flowchart LR
    subgraph CPU["CPU Stage (rawsuite-develop-io)"]
        C1["RAW / Raster Decode<br/>(rawler / image)"]
        C2["EXIF Orientation<br/>Normalization"]
        C3["Linear RGB -> CIE XYZ<br/>(Proxy or Full-Res)"]
        C1 --> C2 --> C3
    end

    subgraph GPU["GPU Compute Stage (rawsuite-develop-gpu / develop.wgsl)"]
        G1["Sample XYZ + Crop/Rotate<br/>(Rgba16Float Bilinear)"]
        G2["Fused 3x3 WB + Working Space<br/>(CAT16 -> Rec.2020 / ACEScg)"]
        G3["Exposure (2^EV) +<br/>Range-Weighted Tone Controls"]
        G4["Texture / Clarity<br/>+ Contrast, Vibrance & Saturation"]
        G5["Working Space -> Linear sRGB"]
        G6["Tone Mapper<br/>(AgX / Sigmoid / Neutral)"]
        G7["Clipping Overlay + sRGB OETF<br/>-> Rgba8Unorm"]
        G1 --> G2 --> G3 --> G4 --> G5 --> G6 --> G7
    end

    C3 -->|"upload_xyz_rgba16f"| G1
    G7 --> Hist["histogram.wgsl<br/>(256-Bin R/G/B/Luma)"]
```

## 1. CPU Decode & Linear XYZ Preparation

- **Camera RAW (`RawlerDecoder`):** Opens files via `rawler::RawSource`, runs `RawDevelop` with `Rescale`, `Demosaic`, `FujiRotate`, `CropActiveArea`, `WhiteBalance`, `Calibrate`, and `CropDefault`—intentionally omitting `ProcessingStep::SRgb` so pixel values remain in **scene-referred linear light**.
- **Raster Fallback (`jpg`, `png`, `tif`):** Decodes via `image::ImageReader` and inverts the sRGB transfer function (`srgb_to_linear`) so standard images enter the same linear XYZ pipeline.
- **Synthetic Test Generator (`StubDecoder`):** Generates a deterministic HDR test chart containing smooth ramps (`0.01..2.5+` linear intensity) and saturated color bands for headless verification and benchmarking.
- **CIE XYZ Conversion:** `RawImage::to_xyz_rgba_f32` and `RawImage::build_linear_proxy_xyz` transform linear RGB into interleaved 4-channel CIE XYZ (`f32`), packed into IEEE-754 `f16` (`Rgba16Float`, 8 bytes/pixel) via `f32_slice_to_f16_bytes` with finite clamping (`[-65504, 65504]`).

## 2. Color Space & Chromatic Adaptation Math

Implemented in [rawsuite-develop-core/src/color.rs](../rawsuite-develop-core/src/color.rs):

- **Correlated Color Temperature (`cct_to_xy`):** Uses the CIE Daylight illuminant locus for `T >= 4000 K` (matching D50/D55/D65/D75) and Kang et al. (2002) Planckian locus for `T < 4000 K`.
- **Green/Magenta Tint (`cct_tint_to_xy`):** Converts `(x, y)` to CIE 1960 `(u, v)` and shifts along `v` proportional to `tint` (`-150..+150`).
- **Fused Stage-5 Matrix (`compute_wb_working_matrix`):** Pre-multiplies `M_xyz_to_working × M_cat16(assumed_illuminant -> 5500 K)` into a single 3×3 matrix uploaded in `DevelopUniforms.wb_working_mat`.
- **Working Spaces (`WorkingColorSpace`):**
  - `LinearRec2020` (default)
  - `ACEScg` (AP1 primaries, D65-adapted)

## 3. WGSL Compute Shader (`develop.wgsl`)

Implemented in [rawsuite-develop-gpu/src/shaders/develop.wgsl](../rawsuite-develop-gpu/src/shaders/develop.wgsl) (`@workgroup_size(16, 16, 1)`):

1. **Crop & Straighten:** Maps normalized crop coordinates (`crop_rect`) and optional aspect-corrected `rotation_rad` via bilinear `textureSampleLevel`.
2. **Fused White Balance + Working Space:** Transforms CIE XYZ to linear `Rec.2020` or `ACEScg`.
3. **EV Exposure:** Multiplies linear RGB by `2.0^exposure`.
4. **Tone Shaping (`apply_tone_shaping`):**
   - `blacks`: localized toe lift/crush; `whites`: highlight-weighted gain.
   - `shadows` / `highlights`: smooth, separately weighted low-mid and highlight gains (`+2.25 EV` positive shadow recovery, `-0.75 EV` negative), distinct from global EV exposure.
   - `contrast`: log-domain power curve pivoted around `0.18` mid-grey.
   - `sharpen` / `texture` / `clarity`: fine sharpening (`sharpen_radius`), multi-ring Gaussian bilateral log-EV surface detail (`texture_radius`, `sigma = 0.55 EV`), and broad 3-ring Gaussian bilateral log-EV midtone local contrast (`clarity_radius * 2.5`, `sigma = 1.35 EV`, Gaussian midtone weighting, `tanh`-bounded EV scaling).
   - `saturation` & `vibrance`: saturation-adaptive chroma scaling around Rec.2020 luminance.
   - `vignette` and deterministic monochromatic `grain` are applied to the display output with image-global coordinates across tiles.
   - Crop-centered scale and shear are inverse-mapped with crop/rotation for interactive preview; full-resolution export applies the geometry in linear XYZ before tiled development.
5. **Display Tone Mapping (`ToneMapperChoice`):**
   - `AgX` (`0`): Applies the AgX inset matrix, log2 EV normalization (`[-12.47393, +4.026069]`), 6th-order polynomial contrast curve, AgX outset matrix, and `pow(val, 2.2)` linearization prior to Stage 11 sRGB encoding.
   - `Sigmoid` (`1`): Smooth power-ratio curve (`x^1.15 / (x^1.15 + 0.28^1.15)`).
   - `Neutral` (`2`): Direct linear-to-sRGB clamp `[0, 1]`.
6. **Clipping Overlay (`J`):** Highlights clipped whites (`>= 0.996`) in red and crushed blacks (`<= 0.001`) in blue when enabled.
7. **Output:** Applies the exact sRGB OETF (`srgb_oetf_vec3`) and writes to `Rgba8Unorm`.

## 4. Mask-Local Develop Compositing

The Masks Inspector can enable a `DevelopParams` override per mask. For preview, the app renders
the global Develop result, renders each enabled local override from the same source texture, and
uses `MaskCompositePipeline` (`mask_composite.wgsl`) to blend the local result over the current
composite through transformed `R8Unorm` mask coverage. Masks are applied in list order.

Full-resolution export prepares crop/rotation/scale/shear geometry once in linear XYZ, renders
global and local Develop values through the same tiled pipeline, then blends their `Rgba8` results
using source-aligned mask coverage mapped to the final output dimensions. AI Denoise's separate
optional mask remains an independent preprocessing selection.

## 5. Tiled Full-Resolution Execution & TDR Safety

Implemented in `TiledPipeline::render_full_res_rgba8` ([rawsuite-develop-gpu/src/pipeline.rs](../rawsuite-develop-gpu/src/pipeline.rs)) using `TileLayout` ([rawsuite-develop-core/src/tile.rs](../rawsuite-develop-core/src/tile.rs)):

- Partitions full-resolution images into fixed `tile_size × tile_size` regions (default `1024 × 1024`, clamped to device `max_texture_dimension_2d`).
- Expands each tile by an overlap halo (`apron_px = max(sharpen, local_contrast, lens_warp, denoise) + safety_margin`, currently `16 px`).
- Uploads and executes **one tile per `queue.submit()`** to keep individual GPU command buffers well below Windows WDDM's 2-second TDR timeout, then crops the apron back to `core_rect_in_apron` before assembling the final image.

## 6. GPU Histogram (`histogram.wgsl`)

Implemented in [rawsuite-develop-gpu/src/shaders/histogram.wgsl](../rawsuite-develop-gpu/src/shaders/histogram.wgsl) (`HistogramCompute`):

- Reads the developed `Rgba8Unorm` texture and atomically accumulates 256-bin counts for Red, Green, Blue, and Rec.709 Luminance into a 4 KB (`1024 × u32`) storage buffer.
