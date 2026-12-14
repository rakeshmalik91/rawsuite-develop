# Platform Support Matrix — RawSuite: Develop

Windows is the primary, fully tested platform. Linux and macOS support is in active bring-up via [2026-12-13-linux-macos-support-plan.md](plans/2026-12-13-linux-macos-support-plan.md).

## Feature Status by OS

| Area | Windows | Linux (`x86_64`) | macOS (`arm64`) | Notes |
| --- | --- | --- | --- | --- |
| RAW/raster decode (`rawler`, `image`) & XMP/sidecars | Supported & tested | Supported (CI-tested) | Supported (CI-tested) | Pure Rust / cross-platform |
| GPU Develop pipeline (`wgpu`: DX12 / Vulkan / Metal) | Supported & tested | Supported (untested on hardware GPU) | Supported (untested on hardware GPU) | CI runs headless without physical GPU |
| CLI (`rawsuite-develop-cli`) | Supported & tested | Supported (CI smoke-checked) | Supported (CI smoke-checked) | Headless CPU/GPU export |
| Single-instance IPC (`single_instance.rs`) | Supported & tested | Supported | Supported | File lock + loopback TCP |
| Keyboard shortcuts (`Ctrl` / `Cmd`) | Supported & tested | Supported (`Ctrl`) | Supported (`Cmd` via `modifiers.command`) | — |
| AI Denoise / Sharpen / Upscale / Masks (`ort`) | Supported & tested (DirectML + CPU) | CPU only (untested on CI; requires `libonnxruntime.so`) | CPU only (untested on CI; requires `libonnxruntime.dylib`) | DirectML is Windows-only; CoreML EP not yet enabled |
| Sibling `rawsuite-pick` auto-detect | Supported & tested | Supported (`~/.local/bin`, `/usr/local/bin`, `/usr/bin`, `PATH`) | Supported (`/Applications/RawSuitePick.app`, `PATH`) | Manual path override works on all OSes |
| Folder tree roots | Supported (drive letters) | Supported (`/`) | Supported (`/`) | Untested interactively on Linux/macOS |
| OS file-list clipboard (`Ctrl+C` / `Cmd+C`) | Supported (`CF_HDROP`) | In-app only (**OS clipboard unimplemented**) | In-app only (**OS clipboard unimplemented**) | `copy_file_to_os_clipboard` / `read_file_from_os_clipboard` are Windows-only |
| OS Trash / Recycle Bin (`file_ops.rs`) | Supported (`SHFileOperationW`) | Supported (`trash` crate: freedesktop.org) | Supported (`trash` crate: Finder/NSFileManager) | Untested interactively on Linux/macOS |
| File associations & Explorer context menu (`win_shell.rs`) | Supported & tested (`HKCU` registry) | **Unimplemented** (`.desktop` pending) | **Unimplemented** (`Info.plist` pending) | Settings toggles are Windows-only stubs off-Windows |
| External file drag-and-drop (`DoDragDrop`) | Supported (OLE `CF_HDROP`) | **Unsupported** | **Unsupported** | Windows OLE-only |
| In-app Updater check & download | Supported (`.msi` / `-win64.zip`) | Asset matching CI-tested (`.AppImage` / `-linux*.tar.gz`); live launch **untested** | Asset matching CI-tested (`.dmg` / `-macos*.tar.gz`); live launch **untested** | Linux/macOS release bundles not yet published |
| Packaging & Installers | `.msi` + `-win64.zip` | **Unimplemented** | **Unimplemented** | Tarball/AppImage/DMG + signing planned |

## Untested on Linux / macOS
- Interactive GUI rendering on X11, Wayland, and macOS Retina/Metal.
- `tray-icon` system tray integration on GNOME/KDE (StatusNotifier) and macOS menu bar.
- End-to-end AI model execution with `libonnxruntime.so` / `libonnxruntime.dylib` payloads.
- End-to-end auto-update download and package launch on Linux/macOS.
