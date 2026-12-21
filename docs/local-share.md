# Local Network Fullscreen Share

RawSuite: Develop and RawSuite: Pick include a built-in **Local Network Fullscreen Share** server that streams the live fullscreen UI to an iPad, tablet, or secondary browser on your Wi-Fi network while keeping the desktop window in normal windowed mode.

## How to Start

1. Click the **Local Share** icon button (broadcast waves icon next to Fullscreen) in the top toolbar — **or** open **Settings → General → Local Network Fullscreen Share**.
2. Clicking the toolbar button starts sharing immediately and copies the URL (e.g. `http://192.168.1.42:7878/?app=develop`) to your clipboard.
3. Open that URL in Safari, Chrome, or Edge on any device connected to the same local network.
4. Click the **Local Share** icon button again (or **Stop Sharing** in Settings) to stop.

> On iPad, you can tap **Share → Add to Home Screen** to install RawSuite as a standalone fullscreen web app with its own icon.

## Unified Port & App Switching

Both **RawSuite: Develop** and **RawSuite: Pick** share a single port (`7878`):

- Each app runs a loopback backend on `127.0.0.1:0` and registers itself in `~/.rawsuite-lan-share/<app>.json`.
- Whichever app binds `0.0.0.0:7878` acts as the **unified Hub**, serving the floating **Pick | Develop** tab switcher at the top of the viewer.
- Requests to `/develop/*` and `/pick/*` are handled locally or transparently proxied over loopback to the peer app.
- If only one app is sharing, the tab switcher automatically highlights the online app.

## Architecture & Performance

- **Offscreen Fullscreen UI Pass**: A dedicated `egui::Context` and `egui_wgpu::Renderer` share the desktop's `wgpu::Device` and live application state, rendering the full fullscreen UI (viewport, floating Controls bar, Develop/Inspector panels, Filmstrip, Folders, Crop, Masks, Compare mode) without changing the desktop window.
- **Instant Remote Updates**: Animations are disabled on the remote context (`animation_time = 0.0`) so panels, menus, and collapsing sections snap open and closed crisply over Wi-Fi.
- **Reusable Staging Buffer & Background JPEG Encoder**: GPU readbacks reuse a single staging buffer per viewport size and hand off raw RGBA frames to a dedicated background encoder thread (single-slot latest-frame queue, dropping stale intermediate frames under load).
- **Canvas Long-Poll Streaming**: The browser draws frames onto a hardware-accelerated `<canvas>` via `GET /api/frame.jpg?after=<seq>` with `X-Frame-Seq`, `X-Remote-Width`, and `X-Remote-Height` headers — avoiding iPadOS Safari's MJPEG `<img>` freeze bug.
- **Touch & Pointer Input**: A dedicated transparent `#input-layer` overlay forwards native touch (including 2-finger pinch zoom), Apple Pencil, mouse, scroll/wheel, keyboard shortcuts, and text input (via the bottom-right keyboard button). Release (`pointer_up`/`pointer_gone`) and subsequent press (`pointer_down`) events are separated across frames so dragging one widget never locks onto the next.

## Security & Network Notes

- The server is intended for **trusted local networks (LAN / home Wi-Fi)** only.
- It binds `0.0.0.0:7878` with no authentication; stop sharing when finished or on public Wi-Fi.
- Windows Firewall may prompt you once to allow access on **Private networks**.
