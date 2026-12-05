# Auto Mode for AI Denoise & AI Sharpen — Specification

> Reference design for [`TODO.md`](./TODO.md) (`to create docs for auto mode for denoise and sharpen`).

---

## 1. Goal & UX

Today, enabling **AI Denoise** or **AI Sharpen** uses a fixed default model and a static `100%` strength, regardless of whether the photo is ISO 100 in bright daylight or ISO 12800 at night, or whether softness comes from optical diffraction, missed focus, or camera shake.

**Auto Mode** provides a one-click **Auto** button (and optional auto-on-enable mode) in the **AI Denoise** and **AI Sharpen** sections of the Inspector that:
1. Inspects EXIF metadata (`iso`, `shutter_speed`, `focal_length`, `aperture`, `focus_point`) plus fast pixel-level noise/blur diagnostics on the proxy image.
2. Chooses the most appropriate bundled model and recommended strength (`%`).
3. Populates the model selector and strength slider with those concrete values (plus a brief diagnostic reason label, e.g., `ISO 6400 · High noise` or `1/15s @ 200mm · Motion blur`), so:
   - The user can fine-tune or override at any time.
   - Sidecars and exports remain **100% deterministic** without re-guessing on export.

---

## 2. Available Bundled Models

From [`params.rs`](../rawsuite-develop-core/src/params.rs):

### AI Denoise Models
| Model ID | Display Name | Best Suited For |
|---|---|---|
| `ivme/ivme-denoise-v1` | `Ivme Denoise v1` | Noise-map-conditioned RAW/linear denoising across general ISO ranges |
| `deepghs/scunet-psnr@b0f8c12f` | `SCUNet PSNR` | Clean, conservative denoising where smooth gradients matter |
| `deepghs/scunet-gan@79ae6073` | `SCUNet GAN` | Detail/texture preservation at low-to-moderate noise (keep strength `<= 100%` to avoid synthetic grain) |
| `deepghs/nafnet-sidd-width64@9b8d0cf8` | `NAFNet SIDD` | Low-light, high-ISO real camera sensor noise |

### AI Sharpen Models
| Model ID | Display Name | Best Suited For |
|---|---|---|
| `rawsuite/fast_deconvolution_v1` | `Fast Deconvolution` | Mild optical/AA-filter softness on already well-focused images; safe on low-res crops |
| `deepghs/nafnet-reds-width64@fb5b2649` | `NAFNet REDS` | General-purpose moderate blur recovery |
| `swz30/restormer-defocus@a67b476a` | `Restormer Defocus` | Out-of-focus / shallow-DOF softness |
| `swz30/restormer-motion@2a2ecfe1` | `Restormer Motion` | Directional camera shake / subject motion blur |
| `ivme/ivme-sharpen-v1` | `Ivme Sharpen v1` | General neural sharpening |

---

## 3. Auto AI Denoise Algorithm

### 3.1 Inputs
1. **EXIF Telemetry** (from [`RawMetadata`](../rawsuite-develop-io/src/raw.rs)):
   - `iso` (e.g., `100 .. 102400`)
2. **Edit Amplification Factor**:
   - `effective_ev_push = max(0.0, develop.exposure) + max(0.0, develop.shadows / 100.0) * 1.25`
   - Lifting exposure or deep shadows amplifies shadow noise by ~`2^ev_push` (e.g., `+2 EV` on ISO 800 behaves like ISO 3200 in the shadows).
   - `effective_iso = iso * 2.0_f32.powf(effective_ev_push)`
3. **Pixel Noise Floor (`sigma_est`)**:
   - Sample 16×16 blocks on the linear/proxy buffer, select the lowest-gradient 20% of blocks (smooth/flat regions), and compute the Median Absolute Deviation (MAD) of Laplacian residuals: `sigma_est = MAD / 0.6745`.
   - This catches noisy underexposed shots even when EXIF `iso` is missing or low.

### 3.2 Model & Strength Selection
| Condition | Recommended Model | Recommended Strength | Notes |
|---|---|---|---|
| `effective_iso <= 400` and low `sigma_est` | `SCUNet PSNR` or `SCUNet GAN` | `20% – 40%` | Minimal intervention; preserves fine micro-texture |
| `400 < effective_iso <= 2500` (moderate noise) | `SCUNet GAN` (detail) or `Ivme Denoise v1` | `55% – 90%` | Cap `SCUNet GAN` at `<= 100%` |
| `effective_iso > 2500` or high `sigma_est` (low-light / heavy push) | `NAFNet SIDD` | `70% – 100%` | Specifically trained on real high-ISO camera noise |

Strength scales monotonically with `log2(effective_iso / 100)` and `sigma_est`, clamped to safe model bounds (`0..=100%` for `NAFNet SIDD` and `SCUNet GAN`).

---

## 4. Auto AI Sharpen Algorithm

### 4.1 Inputs
1. **EXIF Telemetry**:
   - `shutter_speed` (parsed to seconds `t_exp`)
   - `focal_length_mm` (`f_mm`)
   - **Motion-blur risk ratio**: `shake_risk = t_exp * f_mm` (reciprocal rule: `shake_risk > 1.0` indicates hand-held motion-blur risk, e.g. `1/30s` at `200mm` gives `6.67`).
   - `focus_point` (normalized AF point, if available, to weight blur measurement toward the subject rather than out-of-focus background bokeh!).
2. **Pixel Blur & Resolution Diagnostics** (computed inside AF/subject ROI or center-weighted high-contrast edges):
   - **Edge Width / MTF Proxy**: Ratio of 2nd-derivative / Sobel gradient energy to local contrast (`edge_sharpness`).
   - **Gradient Anisotropy (`aniso`)**: Compare directional gradient energy along 0°, 45°, 90°, 135°. High anisotropy (`max_dir / min_dir >> 1`) indicates **directional motion blur**. Low anisotropy with wide edge spread indicates **isotropic defocus blur**.
   - **Effective Resolution & Noise Guard**:
     - Check cropped/target region pixel dimensions and `sigma_est` (or whether AI Denoise is enabled).
     - Heavy neural deblurring models (`Restormer` / `NAFNet-REDS`) degrade on very small/low-resolution crops or un-denoised noisy inputs.

### 4.2 Model & Strength Selection
| Condition | Recommended Model | Recommended Strength | Notes |
|---|---|---|---|
| **Low-res crop** (`min(crop_w, crop_h) < 512 px`) or **very noisy without AI Denoise** | `Fast Deconvolution` | `40% – 75%` | Avoids neural smearing/ringing on low-res regions |
| **Motion blur** (`aniso` high, or `shake_risk > 1.5` with soft edges) | `Restormer Motion` | `70% – 120%` | Targets directional camera/subject shake |
| **Defocus / missed focus** (`edge_sharpness` low, `aniso` low, `focus_point` ROI soft) | `Restormer Defocus` | `70% – 120%` | Targets isotropic out-of-focus PSF |
| **Already crisp / mild optical softness** | `Fast Deconvolution` | `50% – 85%` | Fast, artifact-free micro-crispness |

### 4.3 Interaction with AI Denoise
- If **Auto** is run for both Denoise and Sharpen (or Sharpen Auto runs when `sigma_est` is high), Auto Sharpen should:
  - Keep strength conservative when AI Denoise is disabled on a noisy image (to avoid amplifying noise).
  - Rely on the already-configured order: **AI Denoise runs before AI Sharpen** in [`ai_worker.rs`](../rawsuite-develop-app/src/app/ai_worker.rs), so Auto Sharpen can safely apply higher recovery strength when AI Denoise is enabled.

---

## 5. UI & Pipeline Integration Checklist

1. **Core (`rawsuite-develop-core`)**:
   - Keep `AiDenoiseParams` and `AiSharpenParams` storing the concrete resolved `model_id` and `strength` (optionally add `auto_reason: Option<String>` in transient UI state, not required in sidecar).
2. **Analysis (`rawsuite-develop-ai` or `rawsuite-develop-io`)**:
   - Add `recommend_auto_denoise(rgb, width, height, exif, develop) -> AutoDenoiseRecommendation { model_id, strength, reason }`.
   - Add `recommend_auto_sharpen(rgb, width, height, exif, develop, ai_denoise_enabled) -> AutoSharpenRecommendation { model_id, strength, reason }`.
3. **App UI (`rawsuite-develop-app/src/app/inspector.rs`)**:
   - Add an **Auto** button next to **Enable AI Denoise** and **Enable AI Sharpen**.
   - Clicking **Auto** enables the effect, applies the recommended `model_id` + `strength`, displays the short diagnostic reason below the slider, and triggers a single preview render.
