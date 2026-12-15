# RawSuite: Develop

A fast, non-destructive, scene-referred RAW photo editor written in Rust using `wgpu` compute shaders and `eframe`/`egui`, with local ONNX Runtime AI denoise, sharpen, masking, and upscale.

## Quick Start

- **Desktop App:** Run `rawsuite-develop` (`rawsuite-develop.exe` on Windows, `RawSuite Develop.app` on macOS, or `rawsuite-develop` on Linux).
- **CLI Renderer:** Run `rawsuite-develop-cli` (`rawsuite-develop-cli.exe` on Windows) for headless batch/CLI exports.

```text
rawsuite-develop "D:\Photos\photo.arw"
rawsuite-develop-cli render "D:\Photos\photo.arw" --out "D:\Photos\photo_edit.jpg" --exposure 0.5 --tone-mapper agx
```

## Key Shortcuts & Features

- **Navigation & Views:** `←` / `→` switch filmstrip photos, `Z` / double-click (`1:1` ↔ `Fit`), `\` Before/After split compare, `C` Crop & Rotate, `F11` Fullscreen (`Esc` exit)
- **GPU Inspection:** `J` Highlight/Shadow clipping alerts, `K` Focus peaking, double-click any slider or click `↺` to reset
- **Masks & Layers:** Add `Develop`, `AI Denoise`, or `AI Sharpen` layers; create Semantic (`Detect Subject` / `Sky` / `Background`), point-prompted `AI Select`, or manual Brush (`Alt`-drag erase) masks, and toggle each mask's overlay with its `👁` button
- **Save & Export:** `Ctrl+S` saves `.rawsuite-develop.json` and `.xmp` sidecars; export JPEG, PNG, 16-bit TIFF, or 16-bit linear DNG

## Bundled AI Assets & Optional Tools

- **`resources/ai/`:** Contains the ONNX Runtime libraries and bundled `.onnx` AI models with their license/notice files. Keep this folder next to the binaries (for `.app` bundles it lives under `Contents/Resources/ai/`, and for Linux `.deb`/`.AppImage` under `/usr/share/rawsuite-develop/resources/ai/`).
- **`ffmpeg` / `ffprobe` (optional):** Required only if opening `.heic`/`.heif` files.

## Documentation & Source

Full documentation, guides, and source code are available on GitHub:

- Repository: https://github.com/rakeshmalik91/rawsuite-develop
- Quick Start: https://github.com/rakeshmalik91/rawsuite-develop/blob/main/docs/quick-start.md
- User Guide: https://github.com/rakeshmalik91/rawsuite-develop/blob/main/docs/user-guide.md

## License

MIT — see [LICENSE](LICENSE).
