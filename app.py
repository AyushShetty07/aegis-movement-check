"""Aegis Movement Check - mobile-first Streamlit app.

Run with:  streamlit run app.py

Flow: phone records/uploads a clip -> pose.py extracts landmarks -> metrics.py
computes angles, reps and flags -> this file renders the report.
"""

from __future__ import annotations

import base64
import html
import io
import os
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

import config
import metrics
import pose
import ui
from demo_data import make_demo_sequence

CONFIG = config.CONFIG
APP_DIR = Path(__file__).resolve().parent
SAMPLE_PATH = APP_DIR / "assets" / "sample_squat.mp4"
SS = st.session_state

DISCLAIMER = (
    "Prototype for demonstration only. Not a medical device and not validated "
    "for clinical use."
)

STATUS = {
    "green": {
        "emoji": "🟢",
        "label": "Looks good",
        "fg": "#166534",
        "bg": "#f0fdf4",
        "border": "#22c55e",
    },
    "amber": {
        "emoji": "🟡",
        "label": "Review",
        "fg": "#92400e",
        "bg": "#fffbeb",
        "border": "#f59e0b",
    },
    "red": {
        "emoji": "🔴",
        "label": "Flag",
        "fg": "#991b1b",
        "bg": "#fef2f2",
        "border": "#ef4444",
    },
    "info": {
        "emoji": "⚪",
        "label": "Info",
        "fg": "#3730a3",
        "bg": "#eef2ff",
        "border": "#818cf8",
    },
}

HERO_COPY = """
  <div class="eyebrow">🛡️ Aegis Movement Check</div>
  <h1>Squat screening.<br><span class="grad">Thirty seconds.</span></h1>
  <p>Film five squats on your phone. Pose tracking counts your reps, measures
  depth and tempo, and flags what a coach should look at.</p>
  <div class="chips">
    <span>Runs on your Wi-Fi</span>
    <span>No sign-up</span>
    <span>Prototype</span>
  </div>
"""


def hero_html(qr_png_bytes=None, url: str | None = None) -> str:
    """Landing hero, with an inline QR card on desktop."""
    qr = ""
    if qr_png_bytes and url:
        encoded = base64.b64encode(qr_png_bytes).decode("ascii")
        qr = f"""
        <div class="hero-qr">
          <div class="qr-card">
            <img src="data:image/png;base64,{encoded}" alt="QR code to open on a phone">
            <div class="qr-title">Scan to open on your phone</div>
            <div class="qr-url">{html.escape(url)}</div>
            <div class="qr-sub">Same Wi-Fi</div>
          </div>
        </div>
        """
    return f'<div class="hero"><div class="hero-grid"><div>{HERO_COPY}</div>{qr}</div></div>'

DISCLAIMER_HTML = (
    f'<div class="disclaimer">⚠️ <b>{DISCLAIMER}</b></div>'
)

st.set_page_config(
    page_title="Aegis Movement Check",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)
ui.apply_style()
ui.inject_pwa()


# --------------------------------------------------------------------------- #
# Durable session state
#
# Streamlit drops the state of widgets that are not rendered in a run. The
# uploader, sample checkbox and demo checkbox disappear when the results view
# takes over, so their values are mirrored into normal (non-widget) keys.
# --------------------------------------------------------------------------- #
def _remember_upload() -> None:
    file = SS.get("upload")
    if file is None:
        SS["_upload_bytes"] = None
        SS["_upload_name"] = None
        return
    SS["_upload_bytes"] = file.getvalue()
    SS["_upload_name"] = file.name


def _remember_sample() -> None:
    SS["_use_sample"] = bool(SS.get("use_sample"))


def _remember_demo() -> None:
    SS["demo_active"] = bool(SS.get("demo_mode"))


def _reset() -> None:
    """Schedule a clean return to the landing page on the next run."""
    SS["_reset"] = True
    st.rerun()


if SS.pop("_reset", False):
    for key in (
        "upload",
        "use_sample",
        "demo_mode",
        "_upload_bytes",
        "_upload_name",
        "_use_sample",
        "demo_active",
    ):
        SS.pop(key, None)

if SS.pop("_start_demo", False):
    SS["demo_active"] = True
    SS["demo_mode"] = True

# Deep link used by the PWA shortcut: /?demo=1
if st.query_params.get("demo") in {"1", "true", "yes"} and not SS.get("_demo_url_done"):
    SS["_demo_url_done"] = True
    SS["demo_active"] = True
    SS["demo_mode"] = True


def current_source():
    """Return (filename, bytes) from the durable state, or None."""
    if SS.get("_upload_bytes") is not None:
        return SS.get("_upload_name") or "clip.mp4", SS["_upload_bytes"]
    if SS.get("_use_sample") and SAMPLE_PATH.exists():
        return SAMPLE_PATH.name, SAMPLE_PATH.read_bytes()
    return None


# --------------------------------------------------------------------------- #
# Processing (cached)
# --------------------------------------------------------------------------- #
def _gif_from_frames(frames, fps):
    """Encode the annotated preview frames as an animated GIF (bytes)."""
    if not frames:
        return None
    try:
        images = [Image.fromarray(np.asarray(frame)) for frame in frames]
        buffer = io.BytesIO()
        images[0].save(
            buffer,
            format="GIF",
            save_all=True,
            append_images=images[1:],
            duration=max(40, int(1000 / max(fps, 1))),
            loop=0,
            optimize=True,
        )
        return buffer.getvalue()
    except Exception:  # preview is optional - never fail the analysis for it
        return None


@st.cache_data(show_spinner=False, max_entries=3)
def analyse_video(file_bytes: bytes, filename: str, _progress=None):
    """Extract landmarks, compute metrics and build the preview GIF.

    Cached on the file bytes, so re-uploading the same clip is instant. The
    clip is written to a temp file only for the duration of the call and
    deleted in the ``finally`` block - nothing is persisted.
    """
    suffix = Path(filename).suffix.lower()
    handle, temp_path = tempfile.mkstemp(suffix=suffix or ".mp4")
    try:
        with os.fdopen(handle, "wb") as temp_file:
            temp_file.write(file_bytes)
        seq, preview = pose.extract_landmarks(
            temp_path, CONFIG, progress_cb=_progress
        )
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass

    session = metrics.compute_session(seq, CONFIG)
    gif = _gif_from_frames(preview, CONFIG["video"]["preview_fps"])
    return session, gif


@st.cache_data(show_spinner=False)
def demo_session():
    return metrics.compute_session(make_demo_sequence(), CONFIG)


@st.cache_data(show_spinner=False)
def qr_image(url: str) -> bytes:
    return ui.qr_png(url)


def validate_upload(file_bytes: bytes, filename: str):
    suffix = Path(filename).suffix.lower()
    if suffix not in CONFIG["video"]["allowed_extensions"]:
        raise pose.UnreadableVideo(
            f"Unsupported file type '{suffix or 'unknown'}'. "
            "Please upload an MP4 or MOV clip."
        )
    limit = CONFIG["video"]["max_size_mb"] * 1024 * 1024
    if len(file_bytes) > limit:
        raise pose.UnreadableVideo(
            f"That file is {len(file_bytes) / (1024 * 1024):.0f} MB. "
            f"Please keep it under {CONFIG['video']['max_size_mb']} MB."
        )


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def fmt(value, suffix="", decimals=0, fallback="n/a"):
    if value is None or not np.isfinite(value):
        return fallback
    return f"{value:.{decimals}f}{suffix}"


def app_bar():
    st.markdown(
        """
        <div class="appbar">
          <div class="appbar-mark">🛡️</div>
          <div>
            <div class="appbar-title">Aegis Movement Check</div>
            <div class="appbar-sub">Squat screening prototype</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_flags(flags):
    cards = []
    for flag in flags:
        style = STATUS.get(flag.status, STATUS["info"])
        cards.append(
            f"""
            <div class="flag-card" style="background:{style['bg']};
                 border-left-color:{style['border']}; color:{style['fg']};">
              <div class="flag-title">
                <span>{style['emoji']} {html.escape(flag.title)}</span>
                <span class="flag-badge">{style['label']}</span>
              </div>
              <div class="flag-body">{html.escape(flag.message)}</div>
            </div>
            """
        )
    st.markdown("".join(cards), unsafe_allow_html=True)
    st.caption(
        "🟢 no action · 🟡 discuss with a coach · 🔴 prioritise a review. "
        "All thresholds are heuristic (see config.py)."
    )


def _title_list(flags) -> str:
    titles = [flag.title for flag in flags]
    if not titles:
        return ""
    if len(titles) == 1:
        return titles[0]
    return ", ".join(titles[:-1]) + " and " + titles[-1]


def render_status(session):
    flags = session.flags
    reds = [flag for flag in flags if flag.status == "red"]
    ambers = [flag for flag in flags if flag.status == "amber"]

    if session.summary["n_reps"] == 0:
        tone = "amber"
        title = "No complete reps found"
        sub = (
            "The clip may be too short, too far away, or missing a full squat. "
            "Try five clear reps with the whole body in frame."
        )
    elif reds:
        tone = "red"
        title = f"{len(reds)} check{'s' if len(reds) > 1 else ''} flagged"
        sub = (
            f"Start with {_title_list(reds)}. These are coaching prompts, "
            "not a diagnosis."
        )
    elif ambers:
        tone = "amber"
        title = f"{len(ambers)} area{'s' if len(ambers) > 1 else ''} to review"
        sub = f"Worth a look: {_title_list(ambers)}. Discuss with a coach."
    else:
        tone = "green"
        title = "No flags raised"
        sub = (
            "Depth, symmetry, knee tracking and fatigue stayed inside the "
            "demo thresholds for this clip."
        )

    st.markdown(
        f"""
        <div class="status {tone}">
          <div class="dot"></div>
          <div>
            <div class="status-title">{html.escape(title)}</div>
            <div class="status-sub">{html.escape(sub)}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def knee_chart(session):
    frames = session.frames
    reps = session.reps

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=frames.t,
            y=frames.left_knee,
            mode="lines",
            name="Left knee",
            line=dict(color="#2563eb", width=1.4),
            opacity=0.45,
            hovertemplate="%{y:.0f}°<extra>Left</extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=frames.t,
            y=frames.right_knee,
            mode="lines",
            name="Right knee",
            line=dict(color="#ea580c", width=1.4),
            opacity=0.45,
            hovertemplate="%{y:.0f}°<extra>Right</extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=frames.t,
            y=frames.mean_knee_smoothed,
            mode="lines",
            name="Mean (smoothed)",
            line=dict(color="#111827", width=2.6),
            hovertemplate="%{y:.0f}°<extra>Mean</extra>",
        )
    )

    if len(reps):
        bottom_idx = np.searchsorted(frames.t, reps["bottom_s"].to_numpy())
        bottom_idx = np.clip(bottom_idx, 0, len(frames.t) - 1)
        figure.add_trace(
            go.Scatter(
                x=frames.t[bottom_idx],
                y=frames.mean_knee_smoothed[bottom_idx],
                mode="markers+text",
                text=[str(int(r)) for r in reps["rep"]],
                textposition="bottom center",
                textfont=dict(size=11, color="#111827"),
                marker=dict(size=9, color="#111827", line=dict(width=1.5, color="white")),
                name="Rep bottom",
                hovertemplate="Rep %{text}<br>%{y:.0f}°<extra></extra>",
            )
        )

    figure.add_hline(
        y=CONFIG["flags"]["depth"]["shallow_deg"],
        line_dash="dot",
        line_color="#9ca3af",
        annotation_text="depth target",
        annotation_position="top left",
        annotation_font_size=10,
        annotation_font_color="#6b7280",
    )
    figure.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=30, b=10),
        template="plotly_white",
        font=dict(color="#111827"),
        xaxis_title="Time (s)",
        yaxis_title="Knee angle (°)",
        yaxis=dict(range=[35, 195], zeroline=False),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0.0,
            bgcolor="rgba(255,255,255,0.7)",
        ),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    figure.update_xaxes(showgrid=True, gridcolor="#f1f5f9")
    figure.update_yaxes(showgrid=True, gridcolor="#f1f5f9")
    return figure


def _mobile_rep_table(session):
    rows = []
    for row in session.reps.to_dict("records"):
        rows.append(
            "<tr>"
            f"<td>{int(row['rep'])}</td>"
            f"<td>{row['bottom_s']:.1f}</td>"
            f"<td>{fmt(row['left_depth_deg'], '°')}</td>"
            f"<td>{fmt(row['right_depth_deg'], '°')}</td>"
            f"<td>{fmt(row['duration_s'], ' s', 1)}</td>"
            f"<td>{fmt(row['trunk_lean_deg'], '°')}</td>"
            "</tr>"
        )
    st.markdown(
        """
        <table class="rep-table">
          <thead>
            <tr>
              <th>Rep</th><th>Bottom (s)</th><th>L depth</th>
              <th>R depth</th><th>Tempo</th><th>Trunk</th>
            </tr>
          </thead>
          <tbody>
        """
        + "".join(rows)
        + """
          </tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Full detail (start/end times, asymmetry, valgus) is in the CSV."
    )


def rep_table(session):
    if ui.is_mobile():
        _mobile_rep_table(session)
        return

    table = session.reps.copy()
    table = table.rename(
        columns={
            "rep": "Rep",
            "start_s": "Start (s)",
            "bottom_s": "Bottom (s)",
            "end_s": "End (s)",
            "duration_s": "Tempo (s)",
            "left_depth_deg": "Depth L (°)",
            "right_depth_deg": "Depth R (°)",
            "asymmetry_deg": "Asymmetry (°)",
            "trunk_lean_deg": "Trunk lean (°)",
            "left_valgus_pct": "Valgus L (% hip)",
            "right_valgus_pct": "Valgus R (% hip)",
        }
    )
    for column in table.columns:
        if column != "Rep":
            table[column] = table[column].astype(float).round(1)
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(
        "Depth = lowest knee angle in the rep (smaller is deeper). "
        "Valgus is only meaningful in a front view."
    )


def render_results(session, gif, source_name, is_demo):
    summary = session.summary
    reps = session.reps

    app_bar()

    head_left, head_right = st.columns([2.7, 1.0], vertical_alignment="center")
    with head_left:
        st.markdown(
            """
            <div class="eyebrow" style="color:#1d4ed8">Movement report</div>
            <h2 style="margin:2px 0 4px">Squat session</h2>
            """,
            unsafe_allow_html=True,
        )
    with head_right:
        with st.container(key="newclip"):
            if st.button("↺ New clip", width="content", help="Analyse a different video"):
                _reset()

    view_label = {"side": "Side view", "front": "Front view"}.get(
        session.view, "Unknown view"
    )
    st.caption(
        f"{view_label} · {len(session.frames.t)} frames analysed · {source_name}"
    )

    if is_demo:
        st.info(
            "Synthetic demo data: these numbers come from a generated stick "
            "figure, not a real video. Use it to preview the UI only.",
            icon="🧪",
        )

    render_status(session)

    with st.container(key="metrics"):
        metric_cols = st.columns(4, gap="small")
        metric_cols[0].metric(
            "Repetitions",
            f"{summary['n_reps']}",
            help="Squat bottoms detected in the smoothed knee-angle signal.",
        )
        metric_cols[1].metric(
            "Squat depth",
            fmt(summary["mean_depth_deg"], "°"),
            help="Average lowest knee angle at the bottom of each rep. "
            "180° is a straight leg; ~90° is thighs near parallel.",
        )
        metric_cols[2].metric(
            "Tempo",
            fmt(summary["mean_tempo_s"], " s", 1),
            help="Average time per full down-and-up cycle.",
        )
        metric_cols[3].metric(
            "L/R asymmetry",
            fmt(summary["mean_asymmetry_deg"], "°")
            if session.view == "front"
            else "n/a",
            help="Average difference between left and right knee depth at the "
            "bottom. Only reported for front-view clips.",
        )

    st.markdown(
        """
        <div class="section-title" style="margin-top:1.3rem">What to review</div>
        <div class="section-sub">Four checks, each with a traffic light.</div>
        """,
        unsafe_allow_html=True,
    )
    render_flags(session.flags)

    st.markdown(
        '<div class="section-title" style="margin-top:1.2rem">Skeleton preview</div>',
        unsafe_allow_html=True,
    )
    if gif:
        with st.container(key="preview"):
            st.image(
                gif,
                width="stretch",
                caption="Skeleton overlay · first 5 seconds",
            )
    elif is_demo:
        st.markdown(
            '<div class="demo-note">🧪 <b>Synthetic demo</b><br>'
            "No video is analysed here - the landmarks are generated so the "
            "metrics, chart and flags can be previewed without a camera.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.info("No preview frames were captured for this clip.")

    st.markdown(
        '<div class="section-title" style="margin-top:1.2rem">Knee angle over time</div>',
        unsafe_allow_html=True,
    )
    st.plotly_chart(
        knee_chart(session),
        width="stretch",
        theme=None,
        config={"displayModeBar": False},
    )

    st.markdown(
        '<div class="section-title" style="margin-top:1.2rem">Per-rep detail</div>',
        unsafe_allow_html=True,
    )
    if len(reps):
        rep_table(session)
    else:
        st.info(
            "No complete repetitions were found. Try a longer clip with "
            "clearer squats, filmed from further back."
        )

    st.divider()

    download_col, warning_col = st.columns([1.0, 1.6], gap="large")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    csv_text = metrics.session_to_csv(session, source_name, timestamp)
    with download_col:
        st.download_button(
            "⬇️ Download report (CSV)",
            data=csv_text.encode("utf-8"),
            file_name=f"aegis_movement_report_{datetime.now():%Y%m%d_%H%M}.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )
    with warning_col:
        if session.warnings:
            for warning in session.warnings:
                st.warning(warning, icon="⚠️")

    with st.expander("How each metric is computed (for the call)"):
        st.markdown(
            f"""
**Landmarks** — MediaPipe Pose finds 33 body points in every frame. We keep
shoulders, hips, knees and ankles (8 points) and convert them to pixel
coordinates, so the video's aspect ratio cannot distort the angles.

**Knee angle** — the angle at the knee between the hip and the ankle
(`hip → knee → ankle`). 180° is a straight leg; ~90° means the thigh is close
to parallel with the floor. Left and right are computed separately.

**Repetition** — the mean knee-angle signal is smoothed with a
{CONFIG['smoothing']['window_s']} s centred moving average. A squat bottom is a
local minimum that is at least {CONFIG['reps']['min_prominence_deg']:.0f}° deeper
than the surrounding standing pose and goes below
{CONFIG['reps']['min_depth_deg']:.0f}°. Rep boundaries sit halfway between
adjacent bottoms, so one rep is one full down-and-up cycle.

**Depth** — the lowest knee angle inside each rep, averaged across reps.

**Tempo** — seconds per rep (full cycle). The CSV also contains the per-rep
values, so consistency is visible.

**Trunk lean** — the angle of the mid-shoulder → mid-hip line away from
vertical, measured at the bottom of the squat.

**Left/right asymmetry** — `|left depth − right depth|` at each bottom, averaged.
Only valid from the front; a side view stacks the legs on top of each other.

**Knee valgus (inward collapse)** — for each leg, take the straight line from
hip to ankle and measure how far the knee sits inside that line at the knee's
height. Normalised by hip width, worst frame per rep, front view only.

**Flags** — every threshold lives in `config.py`:
depth amber above {CONFIG['flags']['depth']['shallow_deg']:.0f}°,
asymmetry amber above {CONFIG['flags']['asymmetry']['amber_deg']:.0f}° and red
above {CONFIG['flags']['asymmetry']['red_deg']:.0f}°,
knee tracking amber above {CONFIG['flags']['valgus']['amber_pct']:.0f}% and red
above {CONFIG['flags']['valgus']['red_pct']:.0f}% of hip width,
fatigue amber when trunk lean grows by
{CONFIG['flags']['fatigue']['amber_deg']:.0f}° between the early and late reps.
            """
        )

    with st.expander("Limitations"):
        st.markdown(
            """
- One person, one fixed camera, whole body in frame.
- 2D landmarks only: depth and valgus are projections, not 3D joint angles.
- Thresholds are heuristics chosen for a demo, not clinical cut-offs.
- Not validated against coaches, force plates or injury outcomes.
- Filming angle matters: side view for depth and trunk lean, front view for
  knee tracking and left/right symmetry.
            """
        )

    st.button("↺ Analyse another clip", width="stretch", on_click=_reset)

    st.caption(f"⚠️ {DISCLAIMER} · Processed locally on this machine.")


def render_landing():
    phone = ui.phone_url() if not ui.is_mobile() else None
    have_qr = bool(phone and "127.0.0.1" not in phone)
    st.markdown(
        hero_html(qr_image(phone) if have_qr else None, phone if have_qr else None),
        unsafe_allow_html=True,
    )
    st.markdown(DISCLAIMER_HTML, unsafe_allow_html=True)

    left, right = st.columns([1.35, 0.85], gap="medium")

    with left:
        with st.container(border=True):
            st.markdown(
                """
                <div class="eyebrow" style="color:#1d4ed8">Start here</div>
                <div class="section-title">Record or upload a squat video</div>
                <div class="section-sub">Five controlled squats, whole body in
                frame, 10–30 seconds.</div>
                """,
                unsafe_allow_html=True,
            )
            st.file_uploader(
                "Squat video",
                type="video",
                key="upload",
                on_change=_remember_upload,
                label_visibility="collapsed",
                help="MP4 or MOV, up to 30 seconds, one person, shoulders to feet. "
                "On a phone this opens the camera or your video library.",
            )
            st.markdown(
                '<div class="micro">📱 On your phone, tap the upload button and '
                "choose <b>Camera</b> / <b>Take video</b>. On a laptop, drag a clip "
                "in. A 10-second clip is plenty.</div>",
                unsafe_allow_html=True,
            )
            if SAMPLE_PATH.exists():
                st.checkbox(
                    "Use bundled sample video",
                    key="use_sample",
                    on_change=_remember_sample,
                    help=f"Reads {SAMPLE_PATH.relative_to(APP_DIR)}",
                )

    with right:
        with st.container(border=True):
            st.markdown(
                """
                <div class="eyebrow" style="color:#0e7490">No video handy?</div>
                <div class="section-title">Try the synthetic demo</div>
                <div class="section-sub">Generated landmarks, clearly labelled,
                for previewing the report without a camera.</div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("▶ Run synthetic demo", type="primary", width="stretch"):
                SS["_start_demo"] = True
                st.rerun()

    if not ui.is_mobile() and not have_qr:
        st.caption(
            "Couldn't detect a network address for the phone QR code. Use the "
            "Network URL printed in the terminal to open this app on your phone."
        )

    st.markdown(
        '<div class="section-title" style="margin-top:1.4rem">What you get</div>',
        unsafe_allow_html=True,
    )
    st.markdown(ui.benefit_cards(), unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title" style="margin-top:1.4rem">How to film</div>'
        '<div class="section-sub">Pose detection needs a clear, steady, '
        "full-body view.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(ui.filming_guide(), unsafe_allow_html=True)

    st.markdown(
        """
        <div class="privacy">
          🔒 <b>Private by design.</b> The clip goes from your phone to this
          machine over your own Wi-Fi. It is written to a temporary file,
          analysed, then deleted. Nothing is uploaded to a cloud service and no
          account or health record is created.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Developer options"):
        st.checkbox(
            "Synthetic demo data (no video)",
            key="demo_mode",
            on_change=_remember_demo,
            help="Generated stick-figure landmarks to preview the UI and flags. "
            "Not a real athlete and not a real video.",
        )
        if st.button("Clear analysis cache", width="stretch"):
            st.cache_data.clear()
            st.toast("Cache cleared")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
if SS.get("demo_active"):
    with st.spinner("Generating synthetic demo data…"):
        session = demo_session()
    render_results(session, None, "Synthetic demo (generated landmarks)", True)
    st.stop()

source = current_source()
if source is None:
    render_landing()
    st.stop()

filename, file_bytes = source
try:
    validate_upload(file_bytes, filename)
except pose.UnreadableVideo as exc:
    app_bar()
    st.error(f"**Can't use this file.** {exc}")
    st.button("↺ Choose another clip", on_click=_reset)
    st.stop()

app_bar()
progress = st.progress(0.0, text="Analysing movement… this can take a few seconds.")
try:
    session, gif = analyse_video(
        file_bytes,
        filename,
        _progress=lambda value: progress.progress(
            min(max(float(value), 0.0), 1.0), text="Analysing movement…"
        ),
    )
except pose.PoseError as exc:
    progress.empty()
    st.error(f"**Couldn't analyse this video.** {exc}")
    with st.expander("Tips for a good clip", expanded=True):
        st.markdown(
            """
- Keep the whole body in frame from shoulders to feet.
- Use a plain background and good lighting.
- Film from the side (depth, tempo, trunk lean) or the front (knee tracking,
  left/right symmetry).
- One person only, 5 controlled reps, 30 seconds maximum.
- iPhone HEVC clips sometimes fail to decode: Camera → Formats →
  **Most Compatible**, or export the clip as H.264 MP4.
            """
        )
    st.button("↺ Choose another clip", on_click=_reset)
    st.stop()
except Exception as exc:  # unexpected - keep the UI friendly
    progress.empty()
    st.error("Something went wrong while analysing this video.")
    with st.expander("Technical details"):
        st.exception(exc)
    st.button("↺ Choose another clip", on_click=_reset)
    st.stop()
finally:
    progress.empty()

render_results(session, gif, filename, False)
