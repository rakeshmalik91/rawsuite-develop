# Tone, Color, Detail Sliders & Export Metadata Specification

> Reference specification for [`TODO.md`](./TODO.md) (04-12-2026 items: tone/detail slider behavior and EXIF/XMP export metadata standards).

---

## Part 1: Expected Behavior of Tone, Color & Detail Sliders

### 1.1 Why Current Sliders Behave Unexpectedly

Inspecting [`develop.wgsl`](../rawsuite-develop-gpu/src/shaders/develop.wgsl) reveals two structural issues in the current scene-linear pipeline:

1. **Shadows affects well-lit areas (including bright sky)** (`DSC08993.ARW`):
   - In scene-referred linear space (where 18% mid-grey is `0.18`), [`apply_tone_shaping`](../rawsuite-develop-gpu/src/shaders/develop.wgsl#L122-L161) computes:
     ```wgsl
     let shadow_weight = 1.0 - smoothstep(0.035, 0.65, luma);
     rgb *= exp2(u.shadows * 0.75 * shadow_weight);
     ```
   - Because `0.65` in linear light is nearly 2 stops *above* mid-grey, a normal sunlit sky or midtone (`luma ≈ 0.18..0.45`) still receives `shadow_weight ≈ 0.25..0.75`! Lifting Shadows therefore brightens midtones and skies instead of staying confined to true shadow regions.
   - By contrast, `highlight_weight = smoothstep(0.35, 1.8, luma)` starts at `0.35` and `white_weight = smoothstep(0.8, 2.5, luma)` starts at `0.8` — all using hardcoded linear thresholds rather than perceptual/log-luma zones.

2. **Exposure behaves like flat brightness instead of photographic exposure (brightness + contrast)**:
   - Currently Stage 7 applies pure linear scaling:
     ```wgsl
     working *= u.exposure_mul; // 2^EV
     ```
   - While true optical exposure in linear light *is* `2^EV`, perceptual photographic editors (Lightroom / ACR / darktable Filmic) pair EV gain with a **highlight-preserving shoulder and subtle S-curve / midtone contrast**, and evaluate `Shadows` / `Highlights` / `Blacks` / `Whites` in a **perceptual (log/gamma) tonal domain** relative to mid-grey (`0.18`). Without that perceptual curve, raising Exposure looks like a flat brightness/lift and shifts pixels across the hardcoded `smoothstep` boundaries.

3. **Texture / Clarity / Structure use 4-tap point offsets**:
   - Currently `texture` samples 4 pixels at `±1 px`, `clarity` samples 4 diagonal pixels at `±2.5 px`, and `structure` samples 4 pixels at `±6 px`. Point-sampling at large radii without blurring causes aliasing/ringing on fine patterns instead of smooth frequency-band separation.

---

### 1.2 Expected Per-Slider Behavior (Industry Standard vs. Current)

| Slider | Range | Expected Photographic Behavior | Current Implementation | Gap / Fix Needed |
|---|---|---|---|---|
| **Exposure** | `-5.0 .. +5.0 EV` | Photographic EV gain (`2^EV`) combined with a gentle filmic/S-curve contrast response so midtones brighten/darken naturally while deep shadows anchor and highlights roll off smoothly instead of clipping or washing out. | Pure linear multiply `working *= 2^EV` before fixed-threshold `apply_tone_shaping` and tone mapper. | Pair linear EV gain with perceptual contrast / soft shoulder (or tone-curve-aware pivot) so +EV adds punch + brightness and -EV recovers highlights without flattening. |
| **Contrast** | `-100 .. +100` | S-curve around perceptual mid-grey (`0.18` linear / `~0.46` sRGB): positive values deepen shadows and lift upper midtones/highlights smoothly without hard clipping; negative values compress dynamic range toward mid-grey. | `pivot * pow(rgb / 0.18, 1.0 + contrast * 0.75)` in linear space. | Power around `0.18` can blow out highlights >1.0 when `contrast > 0`; use a bounded/filmic S-curve in log/perceptual space with highlight roll-off. |
| **Highlights** | `-100 .. +100` | Targets **bright tones and near-clipped highlights** (`~0.50 .. 1.0+` perceptual) to recover sky/cloud/specular detail while leaving shadows and midtones untouched. | `exp2(u.highlights * 0.75 * smoothstep(0.35, 1.8, luma))` in linear space. | Operate in perceptual/log-luma space (e.g. `luma_log = log2(luma / 0.18)`) so `Highlights` starts cleanly above mid-grey and recovers compressed detail without greying out midtones. |
| **Shadows** | `-100 .. +100` | Targets **dark tones only** (roughly `0.02 .. 0.25` perceptual, i.e., linear `0.002 .. 0.08`) to reveal detail in dark foregrounds/foliage **without** shifting midtones or bright sky. | `1.0 - smoothstep(0.035, 0.65, luma)` in linear space — reaches well into midtones and sky (`luma` up to `0.65`). | Move shadow mask to perceptual/log-luma space (or tighten linear upper bound from `0.65` down to `~0.14–0.18` with smooth falloff) and apply an edge-aware/local-tonemapping lift or smooth curve so lifted shadows retain local contrast. |
| **Whites** | `-100 .. +100` | Sets the **white point / specular ceiling** (top ~10–15% of tonal range) to control clipping and crispness without shifting overall midtone exposure. | `rgb *= 1.0 + u.whites * 0.35 * smoothstep(0.8, 2.5, luma)`. | Make it a true white-point stretch/compression on the upper toe/shoulder in perceptual space so `-100` pulls back clipping cleanly and `+100` pushes brights to pure white. |
| **Blacks** | `-100 .. +100` | Sets the **black point / toe** (bottom ~5–10% of tonal range) to anchor contrast or lift faded blacks without muddying upper shadows. | Additive `u.blacks * 0.025 * (1.0 - smoothstep(0.0, 0.075, luma))`. | Additive offset works for lifting blacks, but negative `Blacks` should smoothly crush the toe cleanly toward `0.0` (e.g. black-point offset / toe power) rather than hard-clamping. |
| **Vibrance** | `-100 .. +100` | Boosts **less-saturated colors** more than already-saturated colors, and applies **skin-tone protection** (attenuating boost on warm orange/red skin hues) to avoid garish faces. | `1.0 + u.vibrance * (1.0 - cur_sat)` on `rgb - luma` chroma; no skin-tone protection. | Add hue-based skin-tone attenuation (warm orange-red sector) and perceptual chroma scaling (OkLab / CIE LCh) to prevent hue shifts. |
| **Saturation** | `-100 .. +100` | Uniformly scales chroma of all colors equally (`-100` = neutral monochrome). | `chroma * (1.0 + u.saturation)` on `rgb - luma`. | Computing saturation in perceptual space (OkLab / IPT) avoids hue/luminance skew on highly saturated blues and reds. |
| **Texture** | `-100 .. +100` | Enhances or smooths **medium-fine surface detail** (skin pores, fabric, feathers, bark) while leaving broad tonal transitions and edges halo-free. | 4-tap `±1 px` luma difference `* 1.2`. | Use a small-radius (~2–3 px) separable Gaussian / edge-aware high-pass band so fine detail scales smoothly with resolution without pixel-grid aliasing. |
| **Clarity** | `-100 .. +100` | Adjusts **midtone local contrast** (broad ~10–25 px neighborhood) to add depth/punch without haloing high-contrast edges or clipping blacks/whites. | 4-tap `±2.5 px` diagonal sample with midtone weight. | Replace 4-tap diagonal sample with a true multi-scale / bilateral (edge-preserving) midtone local-contrast pass so edges don't halo. |
| **Structure** | `-100 .. +100` | Enhances **broad micro-contrast / architectural & landscape crispness** between Texture and Clarity scales. | 4-tap `±6 px` cross sample. | Replace 4-tap `±6 px` cross with a proper blurred neighborhood (separable Gaussian pass or mip-sampled blur) to eliminate cross-shaped ghosting/halos. |

### 1.3 Recommended Fix Plan for Tone & Detail
1. **Unify tonal zones in perceptual / log2-luma space**:
   - Convert linear `luma` to normalized stops around `0.18`: `ev = log2(max(luma, 1e-5) / 0.18)` (where `-4 EV ≈ 0.011`, `-2 EV ≈ 0.045`, `0 EV = 0.18`, `+2 EV = 0.72`).
   - Define non-overlapping, smooth zone weights in EV space:
     - `Blacks`: `ev < -2.5`
     - `Shadows`: `-3.5 .. -0.3` (zero above `~0.15–0.18` linear, so **bright sky is completely untouched**)
     - `Highlights`: `+0.3 .. +3.5`
     - `Whites`: `ev > +2.0`
2. **Photographic Exposure curve**:
   - Apply `2^EV` linear gain, and route through a soft-shoulder / midtone-preserving tone curve (so `+EV` doesn't look flat and highlights roll off naturally).
3. **True multi-tap / separable blur for Texture, Clarity, Structure**:
   - Replace the 4-tap fixed-offset samples in `develop.wgsl` with a fast separable blur (or mipmap / 9–13-tap Gaussian) and edge-aware clamping to prevent halos.

---

## Part 2: Standard EXIF / XMP / IPTC Metadata for Developed Exports

### 2.1 Current Behavior
In [`rawsuite-develop-io/src/export.rs`](../rawsuite-develop-io/src/export.rs#L335-L341):
- `copy_exif_from_source(source_path, output_path)` extracts raw EXIF bytes from the source RAW/image and embeds them into JPEG/PNG/TIFF.
- It does **not** set `Software` / `ProcessingSoftware`, does **not** update `ModifyDate`, and does **not** embed XMP edit parameters or edit history (`crs:*` / `xmp:*` / `xmpMM:History`).

### 2.2 Industry Standards for Developed Image Metadata

Photographic editors (Adobe Lightroom / Camera Raw, Capture One, darktable, DxO PhotoLab) follow **EXIF 2.32**, **Adobe XMP Specification**, and **IPTC Photo Metadata** conventions:

#### A. EXIF / TIFF IFD0 Tags
| Tag | ID | Value Convention | Notes |
|---|---|---|---|
| `Software` | `0x0131` (IFD0) | `"RawSuite: Develop <version>"` | Standard tag read by OS file properties, Lightroom, Flickr, 500px, and asset managers to identify the developing software. |
| `ProcessingSoftware` | `0x000B` (IFD0) | `"RawSuite: Develop <version>"` | Specifically indicates post-processing software (used by darktable/digiKam/ExifTool while keeping camera firmware if needed). |
| `DateTime` (`ModifyDate`) | `0x0132` (IFD0) | `"YYYY:MM:DD HH:MM:SS"` (export timestamp) | Export/modification time. **Preserve** `DateTimeOriginal` (`0x9003`) and `DateTimeDigitized` / `CreateDate` (`0x9004`) untouched from the camera! |
| `Orientation` | `0x0112` (IFD0) | `1` (Normal) | Since exported pixels are already rotated/cropped, set `Orientation = 1` so viewers don't double-rotate. |
| `ColorSpace` | `0xA001` (ExifIFD) | `1` (sRGB) or `65535` (Uncalibrated + embedded ICC profile) | Match the exported ICC profile. |

#### B. XMP Core & Media Management (`xmp:`, `xmpMM:`, `tiff:`)
Embed an XMP packet (`<?xpacket ...?>`) alongside EXIF:
- `xmp:CreatorTool`: `"RawSuite: Develop <version>"`
- `xmp:CreateDate`: original capture timestamp (ISO 8601, e.g. `2026-11-07T08:15:12+05:30`)
- `xmp:ModifyDate` & `xmp:MetadataDate`: export timestamp (ISO 8601)
- `tiff:Software`: `"RawSuite: Develop <version>"`
- `xmpMM:DerivedFrom`: references original source filename / `DocumentID`
- `xmpMM:History`: `rdf:Seq` of `stEvt` entries (`stEvt:action="derived"` / `"saved"`, `stEvt:when`, `stEvt:softwareAgent="RawSuite: Develop <version>"`, `stEvt:changed="/"`).

#### C. Edit Recipe Metadata (`crs:` + `rawsuite:`)
1. **Adobe Camera Raw namespace (`crs:`, `http://ns.adobe.com/camera-raw-settings/1.0/`)** — widely understood by Lightroom, Bridge, DAMs, and ExifTool:
   - `crs:Version`, `crs:ProcessVersion="15.4"` (or `"11.0"`)
   - `crs:HasSettings="True"`
   - Standard develop parameters mapped from `DevelopParams`:
     - `crs:WhiteBalance="Custom"` (or `"As Shot"`), `crs:Temperature`, `crs:Tint`
     - `crs:Exposure2012`, `crs:Contrast2012`, `crs:Highlights2012`, `crs:Shadows2012`, `crs:Whites2012`, `crs:Blacks2012`
     - `crs:Texture`, `crs:Clarity2012`, `crs:Dehaze`, `crs:Vibrance`, `crs:Saturation`
     - `crs:Sharpness`, `crs:LuminanceSmoothing`, `crs:ColorNoiseReduction`
     - `crs:HasCrop="True/False"`, `crs:CropTop`, `crs:CropLeft`, `crs:CropBottom`, `crs:CropRight`, `crs:CropAngle`
2. **RawSuite namespace (`rawsuite:`, `http://ns.rawsuite.io/develop/1.0/`)** — lossless roundtrip for RawSuite-specific features:
   - `rawsuite:ToneMapper`, `rawsuite:WorkingColorSpace`, `rawsuite:Structure`
   - `rawsuite:AiDenoiseEnabled`, `rawsuite:AiDenoiseModel`, `rawsuite:AiDenoiseStrength`
   - `rawsuite:AiSharpenEnabled`, `rawsuite:AiSharpenModel`, `rawsuite:AiSharpenStrength`
   - `rawsuite:MasksJson` (or summary of active masks/adjustments)

#### D. Container Embedding Details
| Export Format | EXIF Embedding | XMP Embedding |
|---|---|---|
| **JPEG** | `APP1` (`Exif\0\0` + TIFF payload) | `APP1` (`http://ns.adobe.com/xap/1.0/\0` + UTF-8 XMP packet) |
| **PNG** | `eXIf` chunk (raw TIFF payload) | `iTXt` chunk with keyword `"XML:com.adobe.xmp"` (uncompressed UTF-8 XMP packet) |
| **TIFF / DNG** | IFD0 tags directly in TIFF header | Tag `700` (`0x02BC`, `XMLPacket`, `BYTE` array) in IFD0 |

### 2.3 Implementation Checklist (`rawsuite-develop-io`)
1. Update `extract_clean_exif_bytes` / add `build_export_exif_bytes(source_path, app_version, export_timestamp)`:
   - Copy camera/lens/capture tags from source, force `Orientation = 1`, set `Software = "RawSuite: Develop <version>"`, `ProcessingSoftware = "RawSuite: Develop <version>"`, and `DateTime = export_timestamp`.
2. Add `build_export_xmp_packet(source_path, doc: &EditDocument, app_version, export_timestamp) -> String`:
   - Populate `xmp:*`, `tiff:Software`, `xmpMM:History`, `crs:*` mapped from `doc.develop`, and `rawsuite:*` for RawSuite-specific parameters (including AI Denoise/Sharpen).
3. Embed the XMP packet into exported **JPEG** (`APP1` XMP marker), **PNG** (`iTXt` `XML:com.adobe.xmp`), and **TIFF/DNG** (`XMLPacket` tag `700`), controlled by an export option (e.g. `"Embed edit metadata (EXIF + XMP)"`, enabled by default).
