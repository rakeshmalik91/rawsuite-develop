//! Local-network HTTP server that mirrors the current image in a touch-friendly
//! fullscreen browser viewer (e.g. iPad / tablet) while the desktop stays in
//! windowed mode.

use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, TcpListener, TcpStream, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

use serde::{Deserialize, Serialize};

pub const DEFAULT_LAN_PORT: u16 = 7878;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LanShareState {
    pub filename: String,
    pub index: usize,
    pub total: usize,
    pub compare_mode: bool,
    pub can_undo: bool,
    pub can_redo: bool,
    pub clipping_overlay: bool,
    pub focus_peaking: bool,
    pub show_focus_point: bool,
    pub frame_seq: u64,
    pub has_image: bool,
}

impl Default for LanShareState {
    fn default() -> Self {
        Self {
            filename: "No image loaded".to_string(),
            index: 0,
            total: 0,
            compare_mode: false,
            can_undo: false,
            can_redo: false,
            clipping_overlay: false,
            focus_peaking: false,
            show_focus_point: false,
            frame_seq: 0,
            has_image: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LanAction {
    Prev,
    Next,
    ToggleCompare,
    Undo,
    Redo,
    FitToScreen,
    ToggleClipping,
    ToggleFocusPeaking,
    ToggleFocusPoint,
    SaveSidecar,
}

impl LanAction {
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim() {
            "prev" => Some(Self::Prev),
            "next" => Some(Self::Next),
            "toggle_compare" => Some(Self::ToggleCompare),
            "undo" => Some(Self::Undo),
            "redo" => Some(Self::Redo),
            "fit" => Some(Self::FitToScreen),
            "toggle_clipping" => Some(Self::ToggleClipping),
            "toggle_focus_peaking" => Some(Self::ToggleFocusPeaking),
            "toggle_focus_point" => Some(Self::ToggleFocusPoint),
            "save_sidecar" => Some(Self::SaveSidecar),
            _ => None,
        }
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
    action_rx: mpsc::Receiver<LanAction>,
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
        let (action_tx, action_rx) = mpsc::channel();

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
                            let tx_clone = action_tx.clone();
                            handle_connection(stream, &shared_clone, &tx_clone);
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(25));
                        }
                        Err(_) => {
                            std::thread::sleep(Duration::from_millis(50));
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
            action_rx,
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

    pub fn update_state(&self, mut state: LanShareState) {
        if let Ok(mut guard) = self.shared.write() {
            state.frame_seq = guard.state.frame_seq;
            guard.state = state;
        }
    }

    pub fn publish_frame_jpeg(&self, jpeg: Vec<u8>) {
        if let Ok(mut guard) = self.shared.write() {
            guard.frame_jpeg = Some(jpeg);
            guard.state.frame_seq = guard.state.frame_seq.wrapping_add(1);
            guard.state.has_image = true;
        }
    }

    pub fn drain_actions(&self) -> Vec<LanAction> {
        let mut out = Vec::new();
        while let Ok(action) = self.action_rx.try_recv() {
            out.push(action);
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

fn parse_request_line(request: &str) -> Option<(&str, &str)> {
    let first_line = request.lines().next()?;
    let mut parts = first_line.split_whitespace();
    let method = parts.next()?;
    let target = parts.next()?;
    Some((method, target))
}

fn handle_connection(
    mut stream: TcpStream,
    shared: &Arc<RwLock<SharedSnapshot>>,
    action_tx: &mpsc::Sender<LanAction>,
) {
    let mut buf = [0u8; 4096];
    let n = match stream.read(&mut buf) {
        Ok(n) if n > 0 => n,
        _ => return,
    };
    let req = String::from_utf8_lossy(&buf[..n]);
    let Some((method, target)) = parse_request_line(&req) else {
        let _ = write_response(&mut stream, "400 Bad Request", "text/plain", b"Bad Request");
        return;
    };
    let path = target.split('?').next().unwrap_or(target);
    let query = target.split_once('?').map(|(_, q)| q).unwrap_or("");

    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => {
            let _ = write_response(
                &mut stream,
                "200 OK",
                "text/html; charset=utf-8",
                VIEWER_HTML.as_bytes(),
            );
        }
        ("GET", "/api/state") => {
            let body = shared
                .read()
                .ok()
                .and_then(|g| serde_json::to_vec(&g.state).ok())
                .unwrap_or_else(|| b"{}".to_vec());
            let _ = write_response(&mut stream, "200 OK", "application/json", &body);
        }
        ("GET", "/api/frame.jpg") => {
            let frame = shared.read().ok().and_then(|g| g.frame_jpeg.clone());
            if let Some(jpeg) = frame {
                let _ = write_response(&mut stream, "200 OK", "image/jpeg", &jpeg);
            } else {
                let _ = write_response(&mut stream, "204 No Content", "text/plain", b"");
            }
        }
        ("POST", "/api/action") => {
            let action_name = query
                .split('&')
                .find_map(|pair| pair.strip_prefix("name="))
                .or_else(|| {
                    req.split_once("\r\n\r\n")
                        .map(|(_, body)| body.trim())
                        .filter(|b| !b.is_empty())
                });
            if let Some(name) = action_name
                && let Some(action) = LanAction::parse(name)
            {
                let _ = action_tx.send(action);
                let _ = write_response(&mut stream, "200 OK", "application/json", br#"{"ok":true}"#);
            } else {
                let _ = write_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"unknown action"}"#,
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
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=5,viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<title>RawSuite: Develop — Fullscreen Share</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%;
    background: #0b0e14; color: #e2e8f0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    overflow: hidden; user-select: none;
  }
  #stage {
    position: fixed; inset: 0; display: flex; align-items: center; justify-content: center;
    background: #0b0e14;
  }
  #photo {
    max-width: 100%; max-height: 100%; object-fit: contain;
    touch-action: pinch-zoom pan-x pan-y;
  }
  #empty { color: #94a3b8; font-size: 15px; }
  #topbar {
    position: fixed; top: env(safe-area-inset-top, 8px); left: 12px; right: 12px;
    display: flex; align-items: center; justify-content: space-between;
    pointer-events: none;
  }
  .pill {
    pointer-events: auto;
    background: rgba(15, 23, 42, 0.72); border: 1px solid rgba(148, 163, 184, 0.28);
    backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
    padding: 6px 12px; border-radius: 999px; font-size: 13px; color: #f8fafc;
  }
  #controls {
    position: fixed; bottom: calc(env(safe-area-inset-bottom, 10px) + 8px);
    left: 50%; transform: translateX(-50%);
    display: flex; flex-wrap: nowrap; gap: 8px; padding: 8px 10px;
    background: rgba(15, 23, 42, 0.78); border: 1px solid rgba(148, 163, 184, 0.28);
    backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
    border-radius: 18px; max-width: calc(100vw - 20px); overflow-x: auto;
  }
  button {
    min-width: 48px; height: 44px; padding: 0 12px;
    border-radius: 12px; border: 1px solid rgba(148, 163, 184, 0.25);
    background: rgba(30, 41, 59, 0.9); color: #f8fafc;
    font-size: 14px; font-weight: 600; white-space: nowrap; cursor: pointer;
  }
  button:active { transform: scale(0.96); }
  button.active { background: #2563eb; border-color: #60a5fa; }
  button:disabled { opacity: 0.4; }
  .hidden { display: none !important; }
</style>
</head>
<body>
  <div id="stage">
    <img id="photo" class="hidden" alt="RawSuite preview">
    <div id="empty">Waiting for image from RawSuite: Develop...</div>
  </div>
  <div id="topbar">
    <div class="pill" id="title">RawSuite: Develop</div>
    <div class="pill" id="counter">0 / 0</div>
  </div>
  <div id="controls">
    <button onclick="send('prev')">Prev</button>
    <button onclick="send('next')">Next</button>
    <button id="btnCompare" onclick="send('toggle_compare')">Compare</button>
    <button id="btnUndo" onclick="send('undo')">Undo</button>
    <button id="btnRedo" onclick="send('redo')">Redo</button>
    <button id="btnClip" onclick="send('toggle_clipping')">Clip</button>
    <button id="btnPeak" onclick="send('toggle_focus_peaking')">Peak</button>
    <button id="btnFocus" onclick="send('toggle_focus_point')">AF</button>
    <button onclick="send('fit')">Fit</button>
    <button onclick="send('save_sidecar')">Save</button>
  </div>
<script>
let lastSeq = -1;
async function send(action) {
  try {
    await fetch('/api/action?name=' + encodeURIComponent(action), { method: 'POST' });
    setTimeout(poll, 80);
  } catch (e) {}
}
async function poll() {
  try {
    const res = await fetch('/api/state', { cache: 'no-store' });
    if (!res.ok) return;
    const s = await res.json();
    document.getElementById('title').textContent = s.filename || 'RawSuite: Develop';
    document.getElementById('counter').textContent = s.total > 0 ? ((s.index + 1) + ' / ' + s.total) : '0 / 0';
    document.getElementById('btnCompare').classList.toggle('active', !!s.compare_mode);
    document.getElementById('btnUndo').disabled = !s.can_undo;
    document.getElementById('btnRedo').disabled = !s.can_redo;
    document.getElementById('btnClip').classList.toggle('active', !!s.clipping_overlay);
    document.getElementById('btnPeak').classList.toggle('active', !!s.focus_peaking);
    document.getElementById('btnFocus').classList.toggle('active', !!s.show_focus_point);
    const img = document.getElementById('photo');
    const empty = document.getElementById('empty');
    if (s.has_image && s.frame_seq !== lastSeq) {
      lastSeq = s.frame_seq;
      const next = new Image();
      next.onload = () => {
        img.src = next.src;
        img.classList.remove('hidden');
        empty.classList.add('hidden');
      };
      next.src = '/api/frame.jpg?seq=' + s.frame_seq;
    }
  } catch (e) {}
}
poll();
setInterval(poll, 350);
</script>
</body>
</html>
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_request_line_extracts_method_and_target() {
        assert_eq!(
            parse_request_line("GET /api/state HTTP/1.1\r\nHost: localhost\r\n\r\n"),
            Some(("GET", "/api/state"))
        );
        assert_eq!(parse_request_line(""), None);
    }

    #[test]
    fn lan_action_parse_covers_known_and_unknown_actions() {
        assert_eq!(LanAction::parse("prev"), Some(LanAction::Prev));
        assert_eq!(LanAction::parse("next"), Some(LanAction::Next));
        assert_eq!(
            LanAction::parse("toggle_compare"),
            Some(LanAction::ToggleCompare)
        );
        assert_eq!(LanAction::parse("unknown"), None);
    }

    #[test]
    fn server_serves_html_state_and_receives_actions() {
        let server = LanShareServer::start(0).expect("start server");
        let port = server.port();
        server.update_state(LanShareState {
            filename: "test.ARW".to_string(),
            index: 1,
            total: 5,
            has_image: true,
            ..Default::default()
        });
        server.publish_frame_jpeg(vec![0xFF, 0xD8, 0xFF, 0xD9]);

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
        assert!(state.contains("\"filename\":\"test.ARW\""));
        assert!(state.contains("\"frame_seq\":1"));

        let post = http_call("POST /api/action?name=next HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(post.contains("\"ok\":true"));
        assert_eq!(server.drain_actions(), vec![LanAction::Next]);
    }
}
