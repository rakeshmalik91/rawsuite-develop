//! Local-network HTTP server providing a full interactive fullscreen screenshare
//! of RawSuite: Develop in a browser (e.g., iPad / tablet) while the desktop
//! window remains in windowed mode.

use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, TcpListener, TcpStream, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

use eframe::egui;
use eframe::egui_wgpu::{Renderer as EguiRenderer, RendererOptions, ScreenDescriptor};
use eframe::wgpu;
use rawsuite_develop_gpu::GpuContext;
use serde::{Deserialize, Serialize};

pub const DEFAULT_LAN_PORT: u16 = 7878;
pub const DEFAULT_REMOTE_WIDTH: u32 = 1280;
pub const DEFAULT_REMOTE_HEIGHT: u32 = 800;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LanShareState {
    pub frame_seq: u64,
    pub width: u32,
    pub height: u32,
    pub has_image: bool,
}

impl Default for LanShareState {
    fn default() -> Self {
        Self {
            frame_seq: 0,
            width: DEFAULT_REMOTE_WIDTH,
            height: DEFAULT_REMOTE_HEIGHT,
            has_image: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LanInputEvent {
    Resize {
        width: f32,
        height: f32,
    },
    PointerMove {
        x: f32,
        y: f32,
    },
    PointerDown {
        x: f32,
        y: f32,
        #[serde(default)]
        button: u8,
    },
    PointerUp {
        x: f32,
        y: f32,
        #[serde(default)]
        button: u8,
    },
    PointerGone,
    Wheel {
        dx: f32,
        dy: f32,
        #[serde(default)]
        ctrl: bool,
        #[serde(default)]
        shift: bool,
        #[serde(default)]
        alt: bool,
    },
    Key {
        key: String,
        pressed: bool,
        #[serde(default)]
        ctrl: bool,
        #[serde(default)]
        shift: bool,
        #[serde(default)]
        alt: bool,
        #[serde(default)]
        meta: bool,
    },
    Text {
        text: String,
    },
}

pub fn convert_remote_events(
    events: &[LanInputEvent],
    current_modifiers: &mut egui::Modifiers,
) -> (Vec<egui::Event>, Option<[u32; 2]>) {
    let mut out = Vec::with_capacity(events.len());
    let mut resize = None;
    for ev in events {
        match ev {
            LanInputEvent::Resize { width, height } => {
                if width.is_finite() && height.is_finite() {
                    let w = width.round().clamp(360.0, 1920.0) as u32;
                    let h = height.round().clamp(240.0, 1200.0) as u32;
                    resize = Some([w, h]);
                }
            }
            LanInputEvent::PointerMove { x, y } => {
                if x.is_finite() && y.is_finite() {
                    out.push(egui::Event::PointerMoved(egui::pos2(*x, *y)));
                }
            }
            LanInputEvent::PointerDown { x, y, button } => {
                if x.is_finite() && y.is_finite() {
                    let pos = egui::pos2(*x, *y);
                    out.push(egui::Event::PointerMoved(pos));
                    out.push(egui::Event::PointerButton {
                        pos,
                        button: map_pointer_button(*button),
                        pressed: true,
                        modifiers: *current_modifiers,
                    });
                }
            }
            LanInputEvent::PointerUp { x, y, button } => {
                if x.is_finite() && y.is_finite() {
                    let pos = egui::pos2(*x, *y);
                    out.push(egui::Event::PointerMoved(pos));
                    out.push(egui::Event::PointerButton {
                        pos,
                        button: map_pointer_button(*button),
                        pressed: false,
                        modifiers: *current_modifiers,
                    });
                }
            }
            LanInputEvent::PointerGone => {
                out.push(egui::Event::PointerGone);
            }
            LanInputEvent::Wheel {
                dx,
                dy,
                ctrl,
                shift,
                alt,
            } => {
                let mods = egui::Modifiers {
                    alt: *alt,
                    ctrl: *ctrl,
                    shift: *shift,
                    mac_cmd: false,
                    command: *ctrl,
                };
                *current_modifiers = mods;
                out.push(egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: egui::vec2(*dx, *dy),
                    phase: egui::TouchPhase::Move,
                    source: egui::MouseWheelSource::Unknown,
                    modifiers: mods,
                });
            }
            LanInputEvent::Key {
                key,
                pressed,
                ctrl,
                shift,
                alt,
                meta,
            } => {
                let mods = egui::Modifiers {
                    alt: *alt,
                    ctrl: *ctrl,
                    shift: *shift,
                    mac_cmd: *meta,
                    command: *ctrl || *meta,
                };
                *current_modifiers = mods;
                if let Some(egui_key) = map_web_key(key) {
                    out.push(egui::Event::Key {
                        key: egui_key,
                        physical_key: None,
                        pressed: *pressed,
                        repeat: false,
                        modifiers: mods,
                    });
                }
            }
            LanInputEvent::Text { text } => {
                if !text.is_empty() {
                    out.push(egui::Event::Text(text.clone()));
                }
            }
        }
    }
    (out, resize)
}

fn map_pointer_button(button: u8) -> egui::PointerButton {
    match button {
        1 => egui::PointerButton::Middle,
        2 => egui::PointerButton::Secondary,
        _ => egui::PointerButton::Primary,
    }
}

fn map_web_key(key: &str) -> Option<egui::Key> {
    use egui::Key;
    match key {
        "ArrowDown" => Some(Key::ArrowDown),
        "ArrowLeft" => Some(Key::ArrowLeft),
        "ArrowRight" => Some(Key::ArrowRight),
        "ArrowUp" => Some(Key::ArrowUp),
        "Escape" => Some(Key::Escape),
        "Tab" => Some(Key::Tab),
        "Backspace" => Some(Key::Backspace),
        "Enter" => Some(Key::Enter),
        " " | "Space" => Some(Key::Space),
        "Insert" => Some(Key::Insert),
        "Delete" => Some(Key::Delete),
        "Home" => Some(Key::Home),
        "End" => Some(Key::End),
        "PageUp" => Some(Key::PageUp),
        "PageDown" => Some(Key::PageDown),
        "\\" | "Backslash" => Some(Key::Backslash),
        "-" => Some(Key::Minus),
        "=" | "+" => Some(Key::Equals),
        "[" => Some(Key::OpenBracket),
        "]" => Some(Key::CloseBracket),
        "," => Some(Key::Comma),
        "." => Some(Key::Period),
        "/" => Some(Key::Slash),
        "F11" => Some(Key::F11),
        s if s.len() == 1 => {
            let ch = s.chars().next()?.to_ascii_uppercase();
            match ch {
                '0' => Some(Key::Num0),
                '1' => Some(Key::Num1),
                '2' => Some(Key::Num2),
                '3' => Some(Key::Num3),
                '4' => Some(Key::Num4),
                '5' => Some(Key::Num5),
                '6' => Some(Key::Num6),
                '7' => Some(Key::Num7),
                '8' => Some(Key::Num8),
                '9' => Some(Key::Num9),
                'A' => Some(Key::A),
                'B' => Some(Key::B),
                'C' => Some(Key::C),
                'D' => Some(Key::D),
                'E' => Some(Key::E),
                'F' => Some(Key::F),
                'G' => Some(Key::G),
                'H' => Some(Key::H),
                'I' => Some(Key::I),
                'J' => Some(Key::J),
                'K' => Some(Key::K),
                'L' => Some(Key::L),
                'M' => Some(Key::M),
                'N' => Some(Key::N),
                'O' => Some(Key::O),
                'P' => Some(Key::P),
                'Q' => Some(Key::Q),
                'R' => Some(Key::R),
                'S' => Some(Key::S),
                'T' => Some(Key::T),
                'U' => Some(Key::U),
                'V' => Some(Key::V),
                'W' => Some(Key::W),
                'X' => Some(Key::X),
                'Y' => Some(Key::Y),
                'Z' => Some(Key::Z),
                _ => None,
            }
        }
        _ => None,
    }
}

#[derive(Default)]
struct SharedSnapshot {
    state: LanShareState,
    frame_jpeg: Option<Vec<u8>>,
}

pub struct LanShareServer {
    port: u16,
    local_ip: IpAddr,
    stop: Arc<AtomicBool>,
    shared: Arc<RwLock<SharedSnapshot>>,
    event_rx: mpsc::Receiver<LanInputEvent>,
    thread: Option<JoinHandle<()>>,
}

impl LanShareServer {
    pub fn start(preferred_port: u16) -> Result<Self, String> {
        let listener = TcpListener::bind(("0.0.0.0", preferred_port))
            .or_else(|_| TcpListener::bind(("0.0.0.0", 0)))
            .map_err(|e| format!("Failed to bind local share server: {e}"))?;
        let port = listener
            .local_addr()
            .map_err(|e| format!("Failed to read bound port: {e}"))?
            .port();
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("Failed to configure non-blocking listener: {e}"))?;

        let local_ip = detect_local_ipv4();
        let stop = Arc::new(AtomicBool::new(false));
        let shared = Arc::new(RwLock::new(SharedSnapshot::default()));
        let (event_tx, event_rx) = mpsc::channel();

        let bg_stop = Arc::clone(&stop);
        let bg_shared = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("lan-share-http".into())
            .spawn(move || {
                while !bg_stop.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                            let _ = stream.set_write_timeout(Some(Duration::from_secs(4)));
                            let shared_clone = Arc::clone(&bg_shared);
                            let tx_clone = event_tx.clone();
                            handle_connection(stream, &shared_clone, &tx_clone);
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(8));
                        }
                        Err(_) => {
                            std::thread::sleep(Duration::from_millis(25));
                        }
                    }
                }
            })
            .map_err(|e| format!("Failed to spawn local share thread: {e}"))?;

        Ok(Self {
            port,
            local_ip,
            stop,
            shared,
            event_rx,
            thread: Some(thread),
        })
    }

    pub fn url(&self) -> String {
        format!("http://{}:{}/", self.local_ip, self.port)
    }

#[cfg(test)]
    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn publish_frame_jpeg(&self, jpeg: Vec<u8>, width: u32, height: u32) {
        if let Ok(mut guard) = self.shared.write() {
            guard.frame_jpeg = Some(jpeg);
            guard.state.width = width;
            guard.state.height = height;
            guard.state.frame_seq = guard.state.frame_seq.wrapping_add(1);
            guard.state.has_image = true;
        }
    }

    pub fn drain_events(&self) -> Vec<LanInputEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.event_rx.try_recv() {
            out.push(ev);
        }
        out
    }
}

impl Drop for LanShareServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn detect_local_ipv4() -> IpAddr {
    if let Ok(socket) = UdpSocket::bind("0.0.0.0:0")
        && socket.connect("8.8.8.8:80").is_ok()
        && let Ok(addr) = socket.local_addr()
    {
        return addr.ip();
    }
    IpAddr::V4(Ipv4Addr::LOCALHOST)
}

fn read_http_request(stream: &mut TcpStream) -> Option<(String, String, Vec<u8>)> {
    let mut data = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let mut header_end = None;
    let mut content_length = 0usize;
    loop {
        let n = match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => break,
        };
        data.extend_from_slice(&chunk[..n]);
        if header_end.is_none()
            && let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n")
        {
            header_end = Some(pos + 4);
            let header_str = String::from_utf8_lossy(&data[..pos]);
            for line in header_str.lines().skip(1) {
                if let Some((k, v)) = line.split_once(':')
                    && k.trim().eq_ignore_ascii_case("content-length")
                {
                    content_length = v.trim().parse().unwrap_or(0).min(1024 * 1024);
                }
            }
        }
        if let Some(end) = header_end
            && data.len() >= end + content_length
        {
            break;
        }
        if data.len() > 1024 * 1024 {
            return None;
        }
    }
    let end = header_end?;
    let header_str = String::from_utf8_lossy(&data[..end - 4]);
    let first_line = header_str.lines().next()?;
    let mut parts = first_line.split_whitespace();
    let method = parts.next()?.to_string();
    let target = parts.next()?.to_string();
    let body_end = (end + content_length).min(data.len());
    Some((method, target, data[end..body_end].to_vec()))
}

fn handle_connection(
    mut stream: TcpStream,
    shared: &Arc<RwLock<SharedSnapshot>>,
    event_tx: &mpsc::Sender<LanInputEvent>,
) {
    let Some((method, target, body)) = read_http_request(&mut stream) else {
        return;
    };
    let path = target.split('?').next().unwrap_or(&target);

    match (method.as_str(), path) {
        ("GET", "/") | ("GET", "/index.html") => {
            let _ = write_response(
                &mut stream,
                "200 OK",
                "text/html; charset=utf-8",
                VIEWER_HTML.as_bytes(),
            );
        }
        ("GET", "/api/state") => {
            let resp = shared
                .read()
                .ok()
                .and_then(|g| serde_json::to_vec(&g.state).ok())
                .unwrap_or_else(|| b"{}".to_vec());
            let _ = write_response(&mut stream, "200 OK", "application/json", &resp);
        }
        ("GET", "/api/frame.jpg") => {
            let frame = shared.read().ok().and_then(|g| g.frame_jpeg.clone());
            if let Some(jpeg) = frame {
                let _ = write_response(&mut stream, "200 OK", "image/jpeg", &jpeg);
            } else {
                let _ = write_response(&mut stream, "204 No Content", "text/plain", b"");
            }
        }
        ("POST", "/api/events") => {
            if let Ok(events) = serde_json::from_slice::<Vec<LanInputEvent>>(&body) {
                for ev in events {
                    let _ = event_tx.send(ev);
                }
                let _ = write_response(&mut stream, "200 OK", "application/json", br#"{"ok":true}"#);
            } else {
                let _ = write_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"invalid events json"}"#,
                );
            }
        }
        _ => {
            let _ = write_response(&mut stream, "404 Not Found", "text/plain", b"Not Found");
        }
    }
}

fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

const VIEWER_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no,viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<title>RawSuite: Develop â€” Fullscreen Share</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%;
    background: #141416; color: #e2e8f0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    overflow: hidden; user-select: none; -webkit-user-select: none;
    touch-action: none;
  }
  #screen {
    position: fixed; inset: 0; width: 100%; height: 100%;
    object-fit: contain; touch-action: none; display: block;
    background: #141416;
  }
  #status {
    position: fixed; inset: 0; display: flex; align-items: center; justify-content: center;
    color: #cbd5e1; font-size: 16px; pointer-events: none;
  }
  #kbd-btn {
    position: fixed; right: 12px; bottom: calc(env(safe-area-inset-bottom, 8px) + 8px);
    width: 40px; height: 40px; border-radius: 999px;
    border: 1px solid rgba(148,163,184,0.35);
    background: rgba(15,23,42,0.55); color: #f8fafc;
    font-size: 18px; line-height: 1; display: flex; align-items: center; justify-content: center;
    backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
    z-index: 10; cursor: pointer;
  }
  #kbd-input {
    position: fixed; left: -9999px; top: 0; width: 1px; height: 1px; opacity: 0;
  }
  .hidden { display: none !important; }
</style>
</head>
<body>
  <img id="screen" draggable="false" alt="RawSuite: Develop fullscreen screenshare">
  <div id="status">Connecting to RawSuite: Develop...</div>
  <button id="kbd-btn" title="Toggle Keyboard" aria-label="Toggle Keyboard">&#9000;</button>
  <input id="kbd-input" type="text" autocomplete="off" autocorrect="off" autocapitalize="off" spellcheck="false">
<script>
const screen = document.getElementById('screen');
const statusEl = document.getElementById('status');
const kbdBtn = document.getElementById('kbd-btn');
const kbdInput = document.getElementById('kbd-input');

let remoteW = 1280;
let remoteH = 800;
let lastSeq = -1;
let queue = [];
let flushing = false;
let activePointers = new Map();
let lastPinchDist = null;
let fetchingFrame = false;

function enqueue(ev) {
  queue.push(ev);
  if (!flushing) flushQueue();
}

async function flushQueue() {
  if (flushing || queue.length === 0) return;
  flushing = true;
  while (queue.length > 0) {
    const batch = queue.splice(0, 64);
    try {
      await fetch('/api/events', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(batch),
        keepalive: true
      });
    } catch (_) {
      break;
    }
  }
  flushing = false;
}

function sendResize() {
  const w = Math.max(360, Math.min(1920, Math.round(window.innerWidth)));
  const h = Math.max(240, Math.min(1200, Math.round(window.innerHeight)));
  enqueue({ type: 'resize', width: w, height: h });
}

function mapCoords(clientX, clientY) {
  const rect = screen.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return [0, 0];
  const imgAspect = remoteW / Math.max(1, remoteH);
  const boxAspect = rect.width / rect.height;
  let drawW = rect.width, drawH = rect.height, offX = 0, offY = 0;
  if (imgAspect > boxAspect) {
    drawH = rect.width / imgAspect;
    offY = (rect.height - drawH) * 0.5;
  } else {
    drawW = rect.height * imgAspect;
    offX = (rect.width - drawW) * 0.5;
  }
  const rx = ((clientX - rect.left - offX) / Math.max(1, drawW)) * remoteW;
  const ry = ((clientY - rect.top - offY) / Math.max(1, drawH)) * remoteH;
  return [
    Math.max(0, Math.min(remoteW, rx)),
    Math.max(0, Math.min(remoteH, ry))
  ];
}

screen.addEventListener('contextmenu', (e) => e.preventDefault());

screen.addEventListener('pointerdown', (e) => {
  e.preventDefault();
  screen.setPointerCapture(e.pointerId);
  activePointers.set(e.pointerId, [e.clientX, e.clientY]);
  if (activePointers.size === 2) {
    const pts = [...activePointers.values()];
    lastPinchDist = Math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1]);
    return;
  }
  const [x, y] = mapCoords(e.clientX, e.clientY);
  enqueue({ type: 'pointer_down', x, y, button: e.button || 0 });
});

screen.addEventListener('pointermove', (e) => {
  e.preventDefault();
  if (activePointers.has(e.pointerId)) {
    activePointers.set(e.pointerId, [e.clientX, e.clientY]);
  }
  if (activePointers.size === 2) {
    const pts = [...activePointers.values()];
    const dist = Math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1]);
    if (lastPinchDist !== null) {
      const delta = (dist - lastPinchDist) * 1.5;
      if (Math.abs(delta) > 0.5) {
        enqueue({ type: 'wheel', dx: 0, dy: delta, ctrl: false, shift: false, alt: false });
      }
    }
    lastPinchDist = dist;
    return;
  }
  const [x, y] = mapCoords(e.clientX, e.clientY);
  enqueue({ type: 'pointer_move', x, y });
});

function endPointer(e) {
  e.preventDefault();
  const wasTwo = activePointers.size >= 2;
  activePointers.delete(e.pointerId);
  if (activePointers.size < 2) lastPinchDist = null;
  if (!wasTwo) {
    const [x, y] = mapCoords(e.clientX, e.clientY);
    enqueue({ type: 'pointer_up', x, y, button: e.button || 0 });
  }
}

screen.addEventListener('pointerup', endPointer);
screen.addEventListener('pointercancel', endPointer);
screen.addEventListener('pointerleave', (e) => {
  if (activePointers.size === 0) enqueue({ type: 'pointer_gone' });
});

screen.addEventListener('wheel', (e) => {
  e.preventDefault();
  enqueue({
    type: 'wheel',
    dx: -e.deltaX,
    dy: -e.deltaY,
    ctrl: !!e.ctrlKey || !!e.metaKey,
    shift: !!e.shiftKey,
    alt: !!e.altKey
  });
}, { passive: false });

function forwardKey(e, pressed) {
  if (e.target === kbdInput && !e.ctrlKey && !e.metaKey && e.key.length === 1) return;
  enqueue({
    type: 'key',
    key: e.key,
    pressed,
    ctrl: !!e.ctrlKey,
    shift: !!e.shiftKey,
    alt: !!e.altKey,
    meta: !!e.metaKey
  });
}

window.addEventListener('keydown', (e) => forwardKey(e, true));
window.addEventListener('keyup', (e) => forwardKey(e, false));

kbdBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  kbdInput.focus();
});

kbdInput.addEventListener('input', () => {
  if (kbdInput.value) {
    enqueue({ type: 'text', text: kbdInput.value });
    kbdInput.value = '';
  }
});

window.addEventListener('resize', () => sendResize());

async function pollLoop() {
  try {
    const res = await fetch('/api/state', { cache: 'no-store' });
    if (res.ok) {
      const s = await res.json();
      if (s.width > 0 && s.height > 0) {
        remoteW = s.width;
        remoteH = s.height;
      }
      if (s.has_image && s.frame_seq !== lastSeq && !fetchingFrame) {
        fetchingFrame = true;
        const seq = s.frame_seq;
        const fres = await fetch('/api/frame.jpg?seq=' + seq, { cache: 'no-store' });
        if (fres.ok) {
          const blob = await fres.blob();
          const url = URL.createObjectURL(blob);
          const prev = screen.dataset.blobUrl;
          screen.onload = () => {
            if (prev) URL.revokeObjectURL(prev);
            statusEl.classList.add('hidden');
          };
          screen.dataset.blobUrl = url;
          screen.src = url;
          lastSeq = seq;
        }
        fetchingFrame = false;
      }
    }
  } catch (_) {
    fetchingFrame = false;
  }
  setTimeout(pollLoop, 33);
}

sendResize();
pollLoop();
</script>
</body>
</html>
"#;

pub struct LanShareRenderer {
    pub ctx: egui::Context,
    pub renderer: EguiRenderer,
    pub width: u32,
    pub height: u32,
    pub target_tex: wgpu::Texture,
    pub target_view: wgpu::TextureView,
    pub icons: super::icons::Icons,
    pub splash_logo: Option<egui::TextureHandle>,
    pub registered_source: Option<(std::path::PathBuf, u32, u32)>,
    pub tex_id: Option<egui::TextureId>,
    pub before_tex_id: Option<egui::TextureId>,
    pub mask_overlay_texture: Option<egui::TextureHandle>,
    pub mask_overlay_key: Option<u64>,
    pub modifiers: egui::Modifiers,
    pub last_rendered_at: std::time::Instant,
}

impl LanShareRenderer {
    pub fn new(gpu_ctx: &GpuContext, width: u32, height: u32) -> Self {
        let width = width.clamp(360, 1920);
        let height = height.clamp(240, 1200);
        let ctx = egui::Context::default();
        ctx.set_visuals(egui::Visuals::dark());
        let icons = super::icons::Icons::load(&ctx);
        let splash_logo = super::load_splash_logo(&ctx);
        let renderer = EguiRenderer::new(
            &gpu_ctx.device,
            wgpu::TextureFormat::Rgba8Unorm,
            RendererOptions::default(),
        );
        let (target_tex, target_view) = create_target_texture(&gpu_ctx.device, width, height);
        Self {
            ctx,
            renderer,
            width,
            height,
            target_tex,
            target_view,
            icons,
            splash_logo,
            registered_source: None,
            tex_id: None,
            before_tex_id: None,
            mask_overlay_texture: None,
            mask_overlay_key: None,
            modifiers: egui::Modifiers::NONE,
            last_rendered_at: std::time::Instant::now() - Duration::from_secs(10),
        }
    }

    pub fn resize_if_needed(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        let width = width.clamp(360, 1920);
        let height = height.clamp(240, 1200);
        if self.width == width && self.height == height {
            return false;
        }
        let (tex, view) = create_target_texture(device, width, height);
        self.target_tex = tex;
        self.target_view = view;
        self.width = width;
        self.height = height;
        true
    }

    pub fn ensure_image_textures(
        &mut self,
        device: &wgpu::Device,
        path: &std::path::Path,
        proxy_w: u32,
        proxy_h: u32,
        output_tex: &wgpu::Texture,
        before_tex: Option<&wgpu::Texture>,
    ) {
        let key = (path.to_path_buf(), proxy_w, proxy_h);
        if self.registered_source.as_ref() == Some(&key) && self.tex_id.is_some() {
            return;
        }
        if let Some(old) = self.tex_id.take() {
            self.renderer.free_texture(&old);
        }
        if let Some(old) = self.before_tex_id.take() {
            self.renderer.free_texture(&old);
        }
        let view = output_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let id = self
            .renderer
            .register_native_texture(device, &view, wgpu::FilterMode::Linear);
        let before_id = before_tex.map(|bt| {
            let bv = bt.create_view(&wgpu::TextureViewDescriptor::default());
            self.renderer
                .register_native_texture(device, &bv, wgpu::FilterMode::Linear)
        });
        self.tex_id = Some(id);
        self.before_tex_id = before_id;
        self.registered_source = Some(key);
    }

    pub fn clear_image_textures(&mut self) {
        if let Some(old) = self.tex_id.take() {
            self.renderer.free_texture(&old);
        }
        if let Some(old) = self.before_tex_id.take() {
            self.renderer.free_texture(&old);
        }
        self.registered_source = None;
    }

    pub fn render_and_encode_jpeg(
        &mut self,
        gpu_ctx: &GpuContext,
        full_output: egui::FullOutput,
    ) -> Option<Vec<u8>> {
        let textures_delta = full_output.textures_delta;
        let clipped_primitives = self
            .ctx
            .tessellate(full_output.shapes, 1.0);
        let screen_descriptor = ScreenDescriptor {
            size_in_pixels: [self.width, self.height],
            pixels_per_point: 1.0,
        };
        for (id, image_deltas) in &textures_delta.set {
            for image_delta in image_deltas {
                self.renderer
                    .update_texture(&gpu_ctx.device, &gpu_ctx.queue, *id, image_delta);
            }
        }
        let mut encoder =
            gpu_ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rawsuite_lan_share_egui_encoder"),
                });
        let user_cmds = self.renderer.update_buffers(
            &gpu_ctx.device,
            &gpu_ctx.queue,
            &mut encoder,
            &clipped_primitives,
            &screen_descriptor,
        );
        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rawsuite_lan_share_egui_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.08,
                            g: 0.08,
                            b: 0.09,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            let mut rpass = rpass.forget_lifetime();
            self.renderer
                .render(&mut rpass, &clipped_primitives, &screen_descriptor);
        }
        gpu_ctx
            .queue
            .submit(user_cmds.into_iter().chain(std::iter::once(encoder.finish())));
        for id in &textures_delta.free {
            self.renderer.free_texture(id);
        }
        let rgba = rawsuite_develop_gpu::readback_rgba8(
            gpu_ctx,
            &self.target_tex,
            self.width,
            self.height,
        )
        .ok()?;
        rawsuite_develop_io::encode_rgba_jpeg_bytes(self.width, self.height, &rgba, 0, 78).ok()
    }
}

fn create_target_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rawsuite_lan_share_target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convert_remote_events_maps_pointer_resize_and_keys() {
        let mut mods = egui::Modifiers::NONE;
        let input = vec![
            LanInputEvent::Resize {
                width: 1194.0,
                height: 834.0,
            },
            LanInputEvent::PointerDown {
                x: 100.0,
                y: 200.0,
                button: 0,
            },
            LanInputEvent::Key {
                key: "z".to_string(),
                pressed: true,
                ctrl: true,
                shift: false,
                alt: false,
                meta: false,
            },
        ];
        let (events, resize) = convert_remote_events(&input, &mut mods);
        assert_eq!(resize, Some([1194, 834]));
        assert!(matches!(events[0], egui::Event::PointerMoved(_)));
        assert!(matches!(
            events[1],
            egui::Event::PointerButton { pressed: true, .. }
        ));
        assert!(matches!(
            events[2],
            egui::Event::Key {
                key: egui::Key::Z,
                pressed: true,
                ..
            }
        ));
    }

    #[test]
    fn server_serves_html_state_and_receives_batched_events() {
        let server = LanShareServer::start(0).expect("start server");
        let port = server.port();
        server.publish_frame_jpeg(vec![0xFF, 0xD8, 0xFF, 0xD9], 1024, 768);

        let http_call = |req: &str| {
            let mut s = TcpStream::connect(("127.0.0.1", port)).expect("connect");
            s.write_all(req.as_bytes()).expect("write");
            let mut resp = Vec::new();
            s.read_to_end(&mut resp).expect("read");
            String::from_utf8_lossy(&resp).into_owned()
        };

        let index = http_call("GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(index.starts_with("HTTP/1.1 200 OK"));
        assert!(index.contains("RawSuite: Develop"));

        let state = http_call("GET /api/state HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(state.contains("\"width\":1024"));
        assert!(state.contains("\"height\":768"));
        assert!(state.contains("\"frame_seq\":1"));

        let body = r#"[{"type":"pointer_move","x":42.5,"y":10.0},{"type":"resize","width":1366,"height":1024}]"#;
        let post = format!(
            "POST /api/events HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let resp = http_call(&post);
        assert!(resp.contains("\"ok\":true"));
        let drained = server.drain_events();
        assert_eq!(drained.len(), 2);
    }
}
