# Ordered Edit Pipeline Layers — RawSuite: Develop

The **Layers** section (located above **Masks** in the right-hand **Develop** panel) represents each image's non-destructive edit pipeline as an ordered, toggleable list of layers.

Source: [rawsuite-develop-core/src/params.rs](../rawsuite-develop-core/src/params.rs), [rawsuite-develop-core/src/document.rs](../rawsuite-develop-core/src/document.rs), [rawsuite-develop-app/src/app/inspector.rs](../rawsuite-develop-app/src/app/inspector.rs), [rawsuite-develop-app/src/app/ai_worker.rs](../rawsuite-develop-app/src/app/ai_worker.rs), [rawsuite-develop-app/src/app/export_ops.rs](../rawsuite-develop-app/src/app/export_ops.rs).

---

## 1. Layer Types (`EditLayerKind`)

Every `EditDocument` stores `layers: Vec<EditLayer>`. Each `EditLayer` has an `id`, `label`, `enabled` flag, `mask_ids: Vec<u64>`, `mask_opacities: HashMap<u64, f32>`, and a `kind`:

1. **`Develop(DevelopParams)`** — Standard color, tone, white balance, tone curve, and detail adjustments.
   - When `mask_ids` is empty (**Whole Image**), enabled whole-image Develop layers combine into the base develop pass.
   - When `mask_ids` is non-empty, the layer applies its adjustments additively inside the union of its assigned masks via `MaskCompositePipeline` in layer order.
2. **`AiDenoise(AiDenoiseParams)`** — Always created as its own layer. Stores its own `enabled`, `strength` (`0–2000%`), `model_id`, and `mask_ids`.
3. **`AiSharpen(AiSharpenParams)`** — Always created as its own layer. Stores its own `enabled`, `strength` (`0–500%`), `model_id`, and `mask_ids`.

Because **AI Denoise** and **AI Sharpen** are independent layers, you can stack **multiple** AI Denoise or AI Sharpen layers (for example, `NAFNet SIDD` masked to the background followed by `SCUNet GAN` or `Restormer Defocus` masked to the subject) and control the exact order in which they execute.

---

## 2. Managing Layers in the Develop Panel

- **Add Layers:**
  - `+ Develop Layer`: Adds a new `Develop` adjustment layer and selects it.
  - `+ AI Denoise`: Adds a new `AiDenoise` layer and selects it.
  - `+ AI Sharpen`: Adds a new `AiSharpen` layer and selects it.
- **Select a Layer:** Click any layer button to select it (highlighted in blue).
  - The **Masks** section checkboxes reflect and edit the `mask_ids` of the **currently selected layer**.
  - **Presets**, **White Balance**, **Light**, **Color & Tone Mapping**, **Tone Curve**, and **Presence & Detail** edit the selected `Develop` layer (or the primary `Develop` layer when an AI layer is selected, immediately selecting that `Develop` layer).
  - **AI Denoise** / **AI Sharpen** sections edit the selected AI layer (or the first AI layer of that kind; quick switcher pills appear when multiple AI layers exist).
- **Enable / Disable:** Use the checkbox on each layer row to toggle that layer on or off in both live preview and export.
- **Reorder:** Use `↑` and `↓` on each layer row to change execution order.
- **Rename (`✎`):** Click the pencil (`✎`) button on a layer row to edit its label inline; press `Enter`, `Esc`, lose focus, or click `✓` to finish.
- **Delete (`🗑`):** Removes the layer (at least one layer is always kept).

---

## 3. Coordination & Section Indicators

- **Masks ↔ Layers Sync:** Checking or unchecking a mask in **Masks**, or inside **AI Denoise** / **AI Sharpen**, updates the mask badge on that layer in **Layers** (`Whole Image`, `<Mask>`, or `<Mask> +N`) and updates the mask badges on edit section headers (`• <Mask>`).
- **Collapsed & Active Section Indicators:**
  - **Layers:** Shows `• N active` in the header even when collapsed.
  - **Masks:** Shows `• N active` (when the selected layer has masks) or `• N total`.
  - **Crop & Rotate**, **White Balance**, **Light**, **Color & Tone Mapping**, **Tone Curve**, **Presence & Detail:** Show `• Edited` whenever values differ from defaults, plus the active mask badge when masked.
  - **AI Denoise** / **AI Sharpen:** Show `• ON` (or `• N ON` when multiple layers are active) plus the active mask badge.
- **Legacy Document Migration:** `EditDocument::ensure_layers()` automatically migrates older `.rawsuite-develop.json` documents without a `layers` array into ordered `AiDenoise`, `AiSharpen`, `Base Develop`, and per-mask `Develop` layers, while `sync_legacy_from_layers()` keeps legacy fields synchronized for XMP/snapshot interop.

---

## 4. Preview & Export Execution

- **Exact Visible Order (`ai_worker.rs`, `mod.rs`, `export_ops.rs`):** Enabled layers execute in the exact order shown in **Layers**:
  - Any `Develop` layers placed **before** the last enabled AI layer are evaluated on the linear RGB image (`apply_develop_to_linear_rgb`) prior to each downstream AI stage, so moving `Base Develop` above vs. below `AI Denoise` / `AI Sharpen` visibly changes what the AI model sees.
  - Enabled `AiDenoise` and `AiSharpen` layers run sequentially in order with per-stage full-output LRU caching.
  - Remaining `Develop` layers **after** the last enabled AI layer (or all `Develop` layers when no AI layers are active) execute in the GPU `Develop` / `TiledPipeline` pass.
