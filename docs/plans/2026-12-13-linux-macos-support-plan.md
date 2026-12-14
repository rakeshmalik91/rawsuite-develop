# Linux & macOS Support Plan — RawSuite: Develop

Status: **in progress (CI + core cross-platform portability implemented 2026-12-14; packaging/release pending)**. Scope: RawSuite: Develop
only (StarStacker is out of scope). Windows remains the primary platform;
nothing in this plan may regress Windows behavior.

Implemented so far:
- Cross-platform GitHub Actions CI (`.github/workflows/ci.yml`) for `windows-latest`, `ubuntu-latest`, and `macos-latest` (clippy, workspace tests, CLI smoke check).
- OS-aware ONNX Runtime dynamic library loading (`onnxruntime.dll` / `libonnxruntime.dylib` / `libonnxruntime.so`) in `rawsuite-develop-ai`.
- `modifiers.command` shortcuts for macOS `Cmd` + Windows/Linux `Ctrl` parity.
- Cross-platform sibling `rawsuite-pick` autodetect (`/Applications/RawSuitePick.app`, `~/.local/bin`, `/usr/local/bin`, `/usr/bin`) and OS-aware updater asset selection/launch (`.dmg` / `.AppImage` / `.tar.gz`).

## Goals

1. Develop runs natively on Linux (x86_64 first) and macOS (Apple Silicon
   first) with feature parity: RAW develop pipeline, GPU preview, layers/
   masks, XMP sidecars, export, AI denoise/sharpen/masks, CLI batch export,
   single-instance IPC forwarding, Explorer-equivalent integration, and the
   in-app updater.
2. The CLI (`rawsuite-develop-cli`) — already headless — is the first
   milestone on each OS: it proves the color/GPU/export stack without GUI
   risk.
3. Reproducible per-OS packaging from the same release flow
   (`package-release`-style scripts + GitHub Release assets).

## Non-goals (v1)

- StarStacker on Linux/macOS.
- DirectML (Windows-only execution provider) parity — Linux/macOS use
  CPU/CoreML execution providers instead (see Phase 2).
- Distro store submissions (Snap/Flatpak/App Store) — evaluate after
  tarball/AppImage/DMG prove out.
- Intel-Mac or ARM-Linux builds unless they fall out of CI almost for free.

## Current state (audit, 2026-12)

Already portable — no change expected:

- UI/GPU stack is cross-platform: `eframe`/`egui` + `wgpu` (Vulkan/Metal),
  `rawler` decoding, `moxcms` color management (pure Rust), XMP sidecars
  are plain files.
- Settings/UI-state/cache paths already go through the `directories`
  crate (`rawsuite-develop-io/src/settings.rs`: `BaseDirs`/`ProjectDirs`),
  resolving XDG and `~/Library/Application Support` correctly; the
  `~/.rawsuite-develop` fallback also works unchanged.
- Single-instance + IPC forwarding is pure `std`
  (`rawsuite-develop-app/src/single_instance.rs`: file lock + loopback
  TCP) — already portable.
- Window icon embedding in `build.rs` early-returns on non-Windows, and
  256/512 PNG icons already exist under `resources/icons/`.
- `egui_system_font_provider`, `arboard`, and `rfd` are cross-platform.

Windows-only today — the work items:

| Area | Where | Notes |
| --- | --- | --- |
| Explorer file context menu + file associations | `rawsuite-develop-app/src/app/win_shell.rs` | HKCU registry; stubbed off-Windows already |
| AI runtime loading | `rawsuite-develop-ai` (`lib.rs`: `onnxruntime.dll` beside the model, `segment.rs`) | `ort` is loaded dynamically from `resources/ai/`; DirectML EP is Windows-only |
| OS trash (delete mask/image file ops) | `rawsuite-develop-app/src/app/file_ops.rs` | `#[cfg(windows)]` SHFileOpW path |
| Drive enumeration in folder tree | `rawsuite-develop-app/src/app/folder_tree.rs` | Windows drives; Unix needs a roots/home model |
| Pick sibling autodetect (culling-map import) | `rawsuite-develop-app/src/app/filmstrip.rs` | Scans `LOCALAPPDATA`/`ProgramFiles` for the Pick install |
| Updater install-version + MSI launch | `rawsuite-develop-app/src/app/updater.rs` | Reads `InstallVersion`, shells to `msiexec` |
| Hidden-console child processes | `rawsuite-develop-io/src/raw.rs` (ExifTool subprocess) | `#[cfg(target_os = "windows")]` `CREATE_NO_WINDOW` |
| Packaging + model payload | `package-release.bat`, `installer/rawsuite-develop.wxs` | Windows-only; AI payload is ~1.1 GB in `resources/ai/` |

## Target platforms (tiers)

- **Tier 1 (v1):** Linux x86_64 (Ubuntu 24.04+ baseline, X11 and Wayland),
  macOS `aarch64` (Apple Silicon, macOS 14+).
- **Tier 2 (stretch):** macOS x86_64 (universal binary if CI cost is low),
  Linux `aarch64`.

## Phases

### Phase 0 — Compile-only CI & cfg hygiene (~2–4 days)

- Add GitHub Actions jobs (ubuntu-latest, macos-latest) running
  `cargo clippy --workspace --all-targets -- -D warnings` and
  `cargo test --workspace` on every PR. No packaging yet.
- Fix fallout: gate remaining Windows-only code the way `win_shell.rs`
  already does (functional stubs off-Windows — never `compile_error!`),
  fix path-separator assumptions in tests.
- Exit criteria: green CI on all three OSes from a clean checkout.

### Phase 1 — CLI-first bring-up (~1 week)

- `rawsuite-develop-cli` (info/export) builds and runs on Linux/macOS
  headlessly: this exercises rawler decode, the full develop pipeline,
  XMP I/O, and export presets with zero GUI risk. Add a CI smoke test
  exporting a known sample RAW to JPEG/PNG and comparing dimensions
  (not pixels — GPU-less CI) .
- Verify settings/XMP/cache paths land in XDG/macOS locations.
- Exit criteria: CLI export smoke test green on Linux + macOS CI.

### Phase 2 — AI runtime per OS (~1 week, spike first)

- The `ort` dynamic-loading path currently looks for `onnxruntime.dll`
  beside the model (`rawsuite-develop-ai/src/lib.rs`, `segment.rs`).
  Per-OS native libraries: `libonnxruntime.so` (Linux),
  `libonnxruntime.dylib` (macOS), shipped in the platform bundle's
  `resources/ai/` (same relative layout as Windows — loaders already
  resolve relative to the model path).
- Execution providers: Windows DirectML → macOS CoreML → Linux CPU
  (CUDA EP only if a later phase justifies the driver surface).
- Spike (2 days): run denoise + segmentation on Apple Silicon and on a
  Linux CPU-only box; record latency vs the Windows/DirectML baseline and
  confirm output parity within tolerance.
- Pinned model files, licenses, and notices in `resources/ai/` are
  platform-neutral and carry over unchanged.
- Exit criteria: AI denoise/sharpen/mask smoke tests pass on both OSes at
  acceptable latency (documented numbers).

### Phase 3 — GUI bring-up (~1–2 weeks)

- Linux: X11 first, then Wayland (winit handles both; watch clipboard,
  drag-and-drop, and IME differences). macOS: Metal via wgpu, Retina
  scaling verification, Cmd-vs-Ctrl keyboard audit (Develop shortcuts use
  Ctrl in several places — map to `modifiers.command` on macOS).
- Folder tree: replace drive enumeration with Unix roots behind the
  existing cfg boundary.
- GPU parity: run the color/GPU pipeline tests on Vulkan (Linux) and
  Metal (macOS); software-rendering fallback must still open the app.
  The system font provider already handles font discovery off-Windows.
- Exit criteria: interactive develop session (open RAW → adjust → export)
  works end-to-end on both OSes; rendering reviewed for font/zoom
  regressions.

### Phase 4 — OS integration (~1 week)

- File associations: Linux — `rawsuite-develop.desktop` with the
  supported RAW/image MimeTypes + `update-desktop-database`; macOS —
  `Info.plist` `CFBundleDocumentTypes` in the `.app` bundle. Settings
  toggles gain per-OS backends beside the registry ones in `win_shell.rs`.
- "Edit in RawSuite: Develop" context menu: deferred like Pick's (Linux
  Nautilus/Python extension and macOS Finder Sync extension are separate
  optional components — not v1 blockers; decide after the core ships).
- OS trash: implement freedesktop Trash (or adopt the `trash` crate) on
  Linux and `NSFileManager` trash on macOS behind the `file_ops` cfg
  boundary (today: SHFileOpW).
- Pick sibling discovery: replace `LOCALAPPDATA`/`ProgramFiles` scanning
  (`filmstrip.rs`) with `/Applications/RawSuitePick.app`, Linux install
  locations, and `PATH` lookup; keep the explicit user-set path.
- Exit criteria: associations toggle from Settings on each OS; delete-to-
  trash behaves natively; Pick culling-map import finds a locally
  installed Pick on each OS.

### Phase 5 — Packaging & signing (~1–2 weeks, AI payload is the risk)

- Linux: `.tar.gz` mirroring the Windows zip layout (exe + CLI +
  `resources/ai/`) first; AppImage (linuxdeploy) second — the 1.1 GB AI
  payload makes compression choices (zstd) and CI cache strategy
  first-order concerns. `.deb` only if asked.
- macOS: `.app` bundle (`Info.plist`, PNG-derived `.icns`, `resources/ai`
  inside `Contents/Resources`) → `.dmg`; Developer ID signing +
  notarization (`notarytool`/`stapler`) so Gatekeeper opens it cleanly.
  Decide universal-binary vs arm64-only by CI time and bundle size.
- Exit criteria: clean-machine install on Ubuntu 24.04 and macOS 14+
  launches, develops a RAW, runs one AI operation, and uninstalls cleanly.

### Phase 6 — Updates parity (~2–4 days)

- Release assets gain OS suffixes (e.g.
  `rawsuite-develop-v<ver>-linux-x64.tar.gz`,
  `rawsuite-develop-v<ver>-macos-arm64.dmg`); `updater.rs` asset
  selection becomes OS/arch-aware (today: `.msi` / `-win64.zip`).
- Install v1: download + open installer/manual swap (macOS `.app`
  replacement is a user drag-and-drop unless we adopt Sparkle later;
  Linux AppImage/tarball self-replace is scriptable but opt-in).
- Existing check flow (unauthenticated API → `gh` fallback) works
  unchanged cross-platform.

## Testing / QA matrix

- CI: clippy + workspace tests on Windows/Ubuntu/macOS per PR; CLI export
  smoke test headless (Xvfb on Linux).
- Corpus regression: the same sample RAWs (incl. the denoise/sharpen test
  images under `resources/`) developed on all three OSes; XMP sidecars and
  edit documents must round-trip across OSes.
- AI: denoise/sharpen/mask outputs compared numerically per EP
  (DirectML/CoreML/CPU tolerances documented in Phase 2 spike).
- Display: X11 + Wayland (GNOME/KDE), macOS Retina + external monitor,
  software rendering fallback.
- Packaging: clean-VM installs per OS per release (extends
  `docs/releasing.md`).

## Risks & open questions

- **ONNX Runtime per-OS builds:** matching `ort` crate version ↔
  native-runtime version per platform, and CoreML EP quirks on Apple
  Silicon (op coverage, first-run shader compile latency).
- **Bundle size / CI time:** the AI payload dominates every artifact;
  zstd compression and CI caching need care on Linux/macOS runners.
- **Wayland:** clipboard ownership, global shortcuts, drag-and-drop
  differ from X11/Win32; budget a spike in Phase 3.
- **Apple signing costs/tooling:** Developer ID enrollment + notarization
  is mandatory for a frictionless DMG; unsigned fallback is
  "right-click → Open" documentation.
- **GPU variance:** Metal/Vulkan feature differences may expose wgpu
  assumptions D3D hid; software fallback keeps the app usable.

## Effort summary

| Phase | Estimate |
| --- | --- |
| 0 CI/cfg hygiene | 2–4 days |
| 1 CLI-first bring-up | ~1 week |
| 2 AI runtime per OS | ~1 week |
| 3 GUI bring-up | 1–2 weeks |
| 4 OS integration | ~1 week |
| 5 Packaging/signing | 1–2 weeks |
| 6 Updates parity | 2–4 days |
| **Total to v1** | **~6–9 weeks** |
