"""Mobile-first presentation helpers (device detection, QR, PWA tags, CSS).

Kept separate from ``app.py`` so the UI shell can be tested and tweaked without
touching the analysis pipeline.
"""

from __future__ import annotations

import io
import re
import socket
from urllib.parse import urlparse

import qrcode
import streamlit as st
import streamlit.components.v1 as components

_MOBILE_RE = re.compile(r"Mobi|Android|iPhone|iPad|iPod", re.IGNORECASE)


def is_mobile(headers=None) -> bool:
    """True when the request looks like it came from a phone or tablet."""
    try:
        if st.query_params.get("layout") == "phone":
            return True
    except Exception:
        pass
    if headers is None:
        try:
            headers = st.context.headers
        except Exception:
            headers = {}
    user_agent = ""
    try:
        user_agent = headers.get("User-Agent") or headers.get("user-agent") or ""
    except Exception:
        user_agent = ""
    return bool(_MOBILE_RE.search(user_agent))


def _lan_ip() -> str:
    """Best-effort local network address (no traffic is actually sent)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def _current_origin() -> str | None:
    """The origin the browser used, when Streamlit exposes it."""
    try:
        url = st.context.url
    except Exception:
        url = None
    if not url:
        return None
    parsed = urlparse(url)
    if not parsed.scheme or not parsed.hostname:
        return None
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    default_port = 443 if parsed.scheme == "https" else 80
    suffix = "" if port == default_port else f":{port}"
    return f"{parsed.scheme}://{parsed.hostname}{suffix}"


def phone_url() -> str:
    """URL for the phone to open: the LAN address, never ``localhost``."""
    origin = _current_origin()
    if origin is None:
        return f"http://{_lan_ip()}:8501"

    parsed = urlparse(origin)
    if parsed.hostname in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}:
        port = parsed.port or 8501
        return f"{parsed.scheme}://{_lan_ip()}:{port}"
    return origin.rstrip("/")


def qr_png(url: str) -> bytes:
    """Render a QR code as PNG bytes."""
    code = qrcode.QRCode(border=2, box_size=12)
    code.add_data(url)
    code.make(fit=True)
    image = code.make_image(fill_color="#0f172a", back_color="white")
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def inject_pwa() -> None:
    """Add a web-app manifest and iOS home-screen tags.

    Streamlit has no official head-injection API, so a zero-height component
    appends the tags to the parent document. Failure is harmless (the app still
    works; it just won't offer the home-screen icon).
    """
    origin = _current_origin()
    if not origin:
        return

    script = """
    <script>
    (function () {
      try {
        var head = window.parent.document.head;
        var origin = %r;
        function add(selector, element) {
          if (!head.querySelector(selector)) head.appendChild(element);
        }
        var manifest = head.ownerDocument.createElement("link");
        manifest.rel = "manifest";
        manifest.href = origin + "/app/static/manifest.webmanifest";
        add('link[rel="manifest"]', manifest);

        var apple = head.ownerDocument.createElement("link");
        apple.rel = "apple-touch-icon";
        apple.sizes = "180x180";
        apple.href = origin + "/app/static/apple-touch-icon.png";
        add('link[rel="apple-touch-icon"]', apple);

        var meta = [
          ["apple-mobile-web-app-capable", "yes"],
          ["apple-mobile-web-app-status-bar-style", "default"],
          ["apple-mobile-web-app-title", "Aegis"],
          ["theme-color", "#0b1220"]
        ];
        meta.forEach(function (pair) {
          var tag = head.ownerDocument.createElement("meta");
          tag.name = pair[0];
          tag.content = pair[1];
          add('meta[name="' + pair[0] + '"]', tag);
        });
      } catch (err) { /* sandboxed iframe - ignore */ }
    })();
    </script>
    """ % origin
    components.html(script, height=0)


def apply_style() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


CSS = """
:root {
  --ink: #0f172a;
  --muted: #64748b;
  --line: #e6ebf2;
  --brand: #1d4ed8;
}

html, body, .stApp {
  background:
    radial-gradient(900px 380px at 100% -5%, #e0f2fe 0%, rgba(224,242,254,0) 65%),
    radial-gradient(700px 320px at -10% 0%, #eef2ff 0%, rgba(238,242,255,0) 60%),
    #f6f8fc;
}

[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }

.block-container, [data-testid="stMainBlockContainer"] {
  max-width: 1080px;
  padding-top: 1.6rem;
  padding-bottom: calc(4rem + env(safe-area-inset-bottom));
}

h1, h2, h3 { color: var(--ink); letter-spacing: -0.025em; }
h2 { font-size: 1.65rem; }
p, li { color: #334155; }

/* ---------- hero ---------- */
.hero-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.55fr) minmax(0, 0.65fr);
  gap: 26px;
  align-items: center;
}
.hero-qr { display: flex; justify-content: flex-end; }
.qr-card {
  width: 218px;
  background: #ffffff;
  border-radius: 20px;
  padding: 14px 14px 12px;
  text-align: center;
  box-shadow: 0 22px 50px rgba(2, 6, 23, 0.35);
}
.qr-card img { width: 100%; display: block; border-radius: 10px; }
.qr-card .qr-title {
  color: #0f172a; font-weight: 700; font-size: 0.86rem;
  margin-top: 10px; line-height: 1.25;
}
.qr-card .qr-url {
  color: #475569; font-size: 0.7rem; margin-top: 3px;
  word-break: break-all; line-height: 1.3;
}
.qr-card .qr-sub {
  color: #64748b; font-size: 0.68rem; margin-top: 4px;
  text-transform: uppercase; letter-spacing: 0.08em;
}
.hero {
  position: relative;
  overflow: hidden;
  background:
    radial-gradient(900px 340px at 8% -30%, #1e3a8a 0%, rgba(30,58,138,0) 62%),
    linear-gradient(135deg, #0b1220 0%, #101b35 55%, #0b1220 100%);
  border-radius: 24px;
  padding: 34px 32px 30px;
  color: #e2e8f0;
  box-shadow: 0 24px 60px rgba(2, 6, 23, 0.28);
  margin-bottom: 12px;
}
.hero:after {
  content: "";
  position: absolute;
  inset: 0;
  background-image:
    linear-gradient(rgba(148,163,184,.09) 1px, transparent 1px),
    linear-gradient(90deg, rgba(148,163,184,.09) 1px, transparent 1px);
  background-size: 44px 44px;
  -webkit-mask-image: radial-gradient(620px 280px at 88% -5%, #000 0%, transparent 76%);
  mask-image: radial-gradient(620px 280px at 88% -5%, #000 0%, transparent 76%);
  pointer-events: none;
}
.hero > * { position: relative; z-index: 1; }
.eyebrow {
  color: #93c5fd;
  text-transform: uppercase;
  letter-spacing: 0.18em;
  font-size: 0.72rem;
  font-weight: 700;
}
.hero h1 {
  color: #f8fafc;
  font-size: clamp(2rem, 5vw, 3.25rem);
  line-height: 1.02;
  margin: 0.45rem 0 0.7rem;
  font-weight: 750;
}
.hero .grad {
  background: linear-gradient(90deg, #93c5fd, #67e8f9);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}
.hero p {
  color: #cbd5e1;
  max-width: 36rem;
  font-size: 1rem;
  line-height: 1.55;
  margin: 0 0 1rem;
}
.chips { display: flex; flex-wrap: wrap; gap: 8px; }
.chips span {
  background: rgba(255,255,255,.07);
  border: 1px solid rgba(255,255,255,.14);
  color: #dbeafe;
  border-radius: 999px;
  padding: 5px 11px;
  font-size: 0.75rem;
  font-weight: 550;
}

/* ---------- app bar ---------- */
.appbar { display: flex; align-items: center; gap: 10px; margin: 0 0 14px; }
.appbar-mark {
  width: 38px; height: 38px; border-radius: 12px;
  background: linear-gradient(135deg, #1d4ed8, #0891b2);
  display: grid; place-items: center; color: #fff; font-size: 1.05rem;
  box-shadow: 0 6px 18px rgba(29, 78, 216, 0.25);
  flex: 0 0 auto;
}
.appbar-title { font-weight: 700; color: var(--ink); line-height: 1.15; }
.appbar-sub { color: var(--muted); font-size: 0.75rem; }

/* ---------- disclaimer ---------- */
.disclaimer {
  background: #fff7ed;
  border: 1px solid #fdba74;
  border-radius: 12px;
  padding: 10px 14px;
  color: #7c2d12;
  font-size: 0.86rem;
  line-height: 1.4;
  margin: 0 0 1.4rem;
}

/* ---------- generic section text ---------- */
.section-title { font-size: 1.05rem; font-weight: 700; color: var(--ink); margin: 0 0 2px; }
.section-sub { font-size: 0.88rem; color: var(--muted); margin: 0 0 10px; line-height: 1.45; }
.micro { font-size: 0.8rem; color: var(--muted); line-height: 1.45; }
.micro b { color: #334155; }

/* ---------- bordered cards (st.container(border=True)) ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 20px;
  box-shadow: 0 12px 34px rgba(15, 23, 42, 0.055);
}

/* ---------- uploader ---------- */
[data-testid="stFileUploaderDropzone"] {
  background: #f8fbff;
  border: 1.6px dashed #93c5fd;
  border-radius: 16px;
  padding: 1.15rem 1rem;
  transition: border-color .15s ease, background .15s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: #2563eb;
  background: #f0f7ff;
}
[data-testid="stFileUploaderDropzone"] button {
  border-radius: 999px;
  font-weight: 600;
}
[data-testid="stFileUploaderDropzoneInstructions"] span { color: #475569; }

/* ---------- buttons ---------- */
.stButton > button, .stDownloadButton > button {
  border-radius: 999px;
  font-weight: 620;
  padding: 0.5rem 1.05rem;
  transition: transform .12s ease, box-shadow .12s ease;
}
.stButton p, .stDownloadButton p, .stButton span, .stDownloadButton span { color: inherit; }
.stButton > button:hover, .stDownloadButton > button:hover {
  transform: translateY(-1px);
  box-shadow: 0 8px 22px rgba(29, 78, 216, 0.18);
}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
  background: linear-gradient(135deg, #1d4ed8, #2563eb 55%, #0891b2);
  border: 0;
}

/* ---------- metrics ---------- */
[data-testid="stMetric"] {
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 16px;
  padding: 14px 16px;
  box-shadow: 0 8px 26px rgba(15, 23, 42, 0.045);
}
[data-testid="stMetricLabel"] { color: var(--muted); }
[data-testid="stMetricValue"] { color: var(--ink); letter-spacing: -0.03em; }

/* ---------- status banner ---------- */
.status {
  display: flex;
  align-items: flex-start;
  gap: 12px;
  border-radius: 16px;
  padding: 14px 16px;
  margin: 4px 0 14px;
  border: 1px solid;
}
.status .dot { width: 10px; height: 10px; border-radius: 999px; margin-top: 7px; flex: 0 0 auto; }
.status .status-title { font-weight: 700; font-size: 1rem; }
.status .status-sub { font-size: 0.86rem; opacity: .85; margin-top: 2px; line-height: 1.4; }
.status.green { background: #f0fdf4; border-color: #bbf7d0; color: #166534; }
.status.green .dot { background: #22c55e; }
.status.amber { background: #fffbeb; border-color: #fde68a; color: #92400e; }
.status.amber .dot { background: #f59e0b; }
.status.red { background: #fef2f2; border-color: #fecaca; color: #991b1b; }
.status.red .dot { background: #ef4444; }

/* ---------- flags ---------- */
.flag-card {
  border-radius: 14px; padding: 12px 14px; margin-bottom: 8px;
  border-left: 6px solid; line-height: 1.35;
}
.flag-title {
  font-weight: 650; font-size: 0.98rem; display: flex;
  justify-content: space-between; gap: 8px;
}
.flag-badge {
  font-size: 0.72rem; text-transform: uppercase;
  letter-spacing: 0.04em; opacity: 0.85; white-space: nowrap;
}
.flag-body { font-size: 0.9rem; margin-top: 4px; opacity: 0.92; }

/* ---------- report header ---------- */
.st-key-newclip { display: flex; justify-content: flex-end; }

/* preview GIF: phone-shaped, never upscaled into a blurry billboard */
.st-key-preview img {
  display: block;
  width: 100%;
  max-width: 460px;
  height: auto;
  margin: 0 auto;
  border-radius: 14px;
}
.st-key-preview [data-testid="stImageCaption"] { text-align: center; }

/* ---------- demo / info blocks ---------- */
.demo-note {
  border: 1px dashed #a5b4fc; background: #eef2ff; color: #3730a3;
  border-radius: 14px; padding: 18px; font-size: 0.9rem; line-height: 1.5;
}

/* ---------- privacy ---------- */
.privacy {
  background: #fff; border: 1px solid var(--line); border-radius: 16px;
  padding: 14px 16px; font-size: 0.84rem; color: #475569; line-height: 1.5;
  margin-top: 1rem;
}
.privacy b { color: var(--ink); }

/* ---------- benefit cards ---------- */
.benefits { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin: 4px 0 6px; }
.benefit {
  background: #fff; border: 1px solid var(--line); border-radius: 16px;
  padding: 14px 15px; box-shadow: 0 8px 26px rgba(15,23,42,.04);
}
.benefit .ico { font-size: 1.1rem; }
.benefit b { display: block; margin: 6px 0 3px; color: var(--ink); font-size: 0.94rem; }
.benefit span { color: var(--muted); font-size: 0.82rem; line-height: 1.4; }

/* ---------- filming guide ---------- */
.guides { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin: 4px 0 6px; }
.guide {
  background: #fff; border: 1px solid var(--line); border-radius: 16px; padding: 15px 16px;
}
.guide b { color: var(--ink); font-size: 0.95rem; }
.guide ul { margin: 6px 0 0; padding-left: 1.05rem; }
.guide li { color: var(--muted); font-size: 0.83rem; margin: 2px 0; }

/* ---------- rep table (mobile) ---------- */
.rep-table { width: 100%; border-collapse: collapse; font-size: 0.82rem; background: #fff; }
.rep-table th {
  text-align: right; color: #64748b; font-weight: 600; font-size: 0.72rem;
  text-transform: uppercase; letter-spacing: .04em; padding: 8px 8px;
  border-bottom: 1px solid var(--line); white-space: nowrap;
}
.rep-table td { text-align: right; padding: 8px; border-bottom: 1px solid #f1f5f9; color: #1e293b; }
.rep-table th:first-child, .rep-table td:first-child { text-align: left; }

/* ---------- chart / dataframe / expander polish ---------- */
[data-testid="stPlotlyChart"] {
  background: #fff; border: 1px solid var(--line); border-radius: 18px;
  padding: 6px 6px 2px; box-shadow: 0 10px 30px rgba(15,23,42,.045);
}
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }
[data-testid="stExpander"] details {
  background: #fff; border: 1px solid var(--line); border-radius: 14px;
}

/* ---------- phone ---------- */
@media (max-width: 900px) {
  .hero-grid { grid-template-columns: 1fr; }
  .hero-qr { display: none; }
}

@media (max-width: 720px) {
  .block-container, [data-testid="stMainBlockContainer"] {
    padding: 0.7rem 0.85rem calc(3rem + env(safe-area-inset-bottom));
  }
  .hero { padding: 24px 20px 22px; border-radius: 20px; }
  .hero h1 { font-size: 2.15rem; }
  .hero p { font-size: 0.94rem; }
  .chips span { font-size: 0.7rem; }
  .disclaimer { font-size: 0.8rem; }
  h2 { font-size: 1.35rem; }

  .benefits, .guides { grid-template-columns: 1fr; }

  [data-testid="stFileUploaderDropzone"] { padding: 1.35rem 0.9rem; }
  [data-testid="stFileUploaderDropzone"] button { width: 100%; }
  .stButton > button, .stDownloadButton > button { width: 100%; }

  /* 2x2 metric grid instead of a tall stack */
  .st-key-metrics [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: 0.55rem; }
  .st-key-metrics [data-testid="stColumn"] {
    flex: 1 1 calc(50% - 0.3rem);
    width: calc(50% - 0.3rem);
    min-width: calc(50% - 0.3rem);
  }
  .flag-title { font-size: 0.92rem; }
  .flag-body { font-size: 0.84rem; }
  .st-key-newclip { justify-content: stretch; }
  .st-key-newclip button { width: 100%; }

  /* mobile browsers use overlay scrollbars; hide the gutter for full width */
  [data-testid="stMain"] { scrollbar-width: none; }
  [data-testid="stMain"]::-webkit-scrollbar { display: none; }
}
"""


def benefit_cards() -> str:
    return """
    <div class="benefits">
      <div class="benefit"><div class="ico">🔁</div><b>Reps &amp; tempo</b>
        <span>Every squat bottom counted from the knee-angle signal, with seconds per rep.</span></div>
      <div class="benefit"><div class="ico">📐</div><b>Depth &amp; symmetry</b>
        <span>Knee angle at the bottom, trunk lean, and left/right differences.</span></div>
      <div class="benefit"><div class="ico">🚦</div><b>Coach flags</b>
        <span>Plain-language checks with green, amber and red, plus a CSV report.</span></div>
    </div>
    """


def filming_guide() -> str:
    return """
    <div class="guides">
      <div class="guide"><b>🎥 Side view</b>
        <ul><li>Depth, tempo and trunk lean</li><li>Phone at hip height, 2–3 m away</li>
        <li>Whole body, shoulders to feet</li></ul></div>
      <div class="guide"><b>🧍 Front view</b>
        <ul><li>Knee tracking and left/right symmetry</li><li>Camera straight on, hip height</li>
        <li>Whole body, shoulders to feet</li></ul></div>
    </div>
    """
