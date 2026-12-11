# 🛡️ Aegis Movement Check

A phone-first prototype of **AI movement analysis for athlete injury-risk
screening**. Film a short squat set on your phone, open the app on the same
Wi-Fi, and get repetitions, squat depth, tempo, left/right asymmetry, trunk
lean, an inward-knee (valgus) indicator, and plain-language flags with a
traffic light.

Built with Streamlit + MediaPipe Pose. The phone is the camera; the analysis
runs on your laptop. Nothing goes to a cloud service.

> ⚠️ **Prototype for demonstration only. Not a medical device and not validated
> for clinical use.**

<p>
  <img src="docs/phone-landing.jpg" width="300" alt="Phone landing screen">
  &nbsp;&nbsp;
  <img src="docs/phone-report.jpg" width="300" alt="Phone results screen">
</p>

Both screenshots are the clearly-labelled **synthetic demo mode**; the numbers
are generated. Real clips show the uploaded video with a skeleton overlay.

---

## Quick start

This is a normal Python/Streamlit app — no editor or special tool is needed at
runtime.

**Windows, one click:** double-click **`start.bat`** (or run `.\start.ps1`).
It creates the virtualenv, installs dependencies on first run, and starts the
server with the laptop and phone URLs printed.

**Manual (any OS):**

Requires **Python 3.12** (tested on 3.12.4, Windows 11). The pinned NumPy/SciPy
versions require 3.12; on 3.10/3.11 loosen those two pins.

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt

streamlit run app.py
```

Open <http://localhost:8501> on the laptop.

### Open it on your phone

1. Keep the phone and laptop on the **same Wi-Fi**.
2. The desktop landing page shows a **QR code** and a URL such as
   `http://192.168.1.125:8501`.
3. Scan the QR with the phone camera (or type the URL).

If the QR is missing, use the **Network URL** printed in the terminal. If the
phone cannot connect, allow Python/Streamlit through the Windows firewall or
start with:

```bash
streamlit run app.py --server.address 0.0.0.0
```

![Desktop landing page with QR code](docs/desktop-landing.jpg)

### Home-screen app

The app ships a web manifest, icons and iOS meta tags. On iOS use
**Share → Add to Home Screen**; on Android use **Add to Home screen**. It opens
full-screen like an app.

True offline installation (install prompt / cached shell) needs HTTPS;
local-network HTTP is not a secure context. The home-screen shortcut still
works, and the analysis always needs the laptop anyway.

### Pose model

MediaPipe 1.x uses the Tasks API, which needs a model file. A copy of the
**Pose Landmarker Lite** model (Apache-2.0) is bundled at
`models/pose_landmarker_lite.task`. Nothing is downloaded at runtime. See
[`models/README.md`](models/README.md) if the file is missing.

### Optional: bundled sample video

Drop your own clip at `assets/sample_squat.mp4` and a **Use bundled sample video**
checkbox appears in the upload card. Videos in `assets/` are git-ignored.

---

## How to use it

1. On the phone, tap **Upload** in the **Record or upload a squat video** card.
2. Choose **Camera / Take video** (wording varies) and film 5 controlled
   bodyweight squats, whole body in frame, 10–30 seconds.
3. Wait a few seconds while MediaPipe processes every frame (progress bar).
4. Review the traffic-light flags, the 2×2 metric grid, the skeleton preview,
   the knee-angle chart and the per-rep table.
5. Download the CSV report.

**Recording goes through the phone's native camera** via the file picker. A
live in-browser camera would need HTTPS (`getUserMedia` is blocked on plain
HTTP LAN), so that is deliberately out of scope for this demo.

**Filming tips**

| Goal | Camera |
| --- | --- |
| Squat depth, tempo, trunk lean | Side view |
| Knee tracking (valgus), left/right asymmetry | Front view |
| Everything | Film both clips |

Plain background, steady phone at hip height, 2–3 m away, one person only,
shoulders to feet visible. The app detects the view and marks front-only checks
as **Info** when you film from the side (and vice versa).

---

## Project structure

```
app.py            Mobile-first Streamlit UI: upload, report, flags, chart, CSV
ui.py             Phone detection, QR code, PWA tags, CSS design system
pose.py           MediaPipe Tasks pose extraction -> SequenceData
metrics.py        Geometry, rep detection, per-rep metrics, flag rules, CSV
config.py         Every threshold in one auditable dictionary
demo_data.py      Synthetic stick-figure landmarks for UI preview / tests
static/           Manifest, icons, phone-preview.html
models/           Bundled MediaPipe pose model (Apache-2.0)
assets/           Optional sample video (git-ignored) + instructions
docs/             Screenshots
tests/            Unit tests and headless Streamlit smoke tests
.streamlit/       Upload limit, static serving, theme, telemetry off
requirements.txt  Pinned runtime dependencies
```

### Data flow

```
phone video
  -> upload over local Wi-Fi (never leaves the network)
  -> temp file (deleted in a finally block)
  -> pose.extract_landmarks()        MediaPipe, 8 landmarks per frame
  -> metrics.compute_session()       angles -> reps -> summary -> flags
  -> st.cache_data                   cached on the file bytes
  -> UI: preview GIF, KPIs, flags, Plotly chart, table, CSV
```

The analysis result is cached with `st.cache_data`, so re-uploading the same
clip is instant. The uploaded video is deleted after processing.

---

## How the metrics are computed

All geometry is done in **pixel coordinates**, so the video's aspect ratio
cannot distort angles. Landmarks are 2D (`x`, `y`) from a single camera.

| Metric | Definition |
| --- | --- |
| **Knee angle** | Angle at the knee between hip and ankle (`hip → knee → ankle`). 180° = straight leg, ~90° = thigh near parallel with the floor. |
| **Rep detection** | Mean knee-angle signal, smoothed with a 0.25 s centred moving average. Squat bottoms are local minima ≥ 15° deeper than standing and below 150°. Rep boundaries sit halfway between adjacent bottoms (one full down-and-up cycle). |
| **Depth** | Lowest knee angle inside each rep; averaged across reps. |
| **Tempo** | Seconds per full rep cycle. |
| **Trunk lean** | Angle of the mid-shoulder → mid-hip line away from vertical, measured at the bottom. |
| **L/R asymmetry** | `|left depth − right depth|` at each bottom, averaged. Front view only. |
| **Knee valgus** | Horizontal distance from the knee to the hip → ankle line, signed towards the body midline and normalised by hip width. Worst frame per rep. Front view only. |

![Knee angle chart](docs/screenshot-chart.jpg)

The chart shows raw left/right knee angles, the smoothed mean used for rep
detection, numbered squat bottoms, and the depth target line.

**View detection** uses the ratio of hip width to torso length: a side view
stacks the hips, so the ratio collapses. Below 0.40 the clip is treated as a
side view and the front-only checks are marked *Info* instead of guessed.

### Thresholds

All values live in [`config.py`](config.py). Defaults:

| Flag | Green | Amber | Red |
| --- | --- | --- | --- |
| Squat depth | 60–110° at the bottom | >110° (shallow) or <60° (very deep), or rep-to-rep SD >10° | — |
| Left/right asymmetry | <10° | ≥10° | ≥20° |
| Knee tracking (valgus) | <5% of hip width | ≥5% | ≥12% |
| Fatigue pattern | trunk lean change <8° | ≥8° | ≥15° (needs ≥4 reps) |

These are **heuristics chosen for a demo**, not clinical cut-offs.

---

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The suite covers:

- angle and trunk-lean geometry, including vectorised inputs,
- valgus sign conventions,
- rep detection on synthetic knee-angle signals (count, depth, tempo, noise
  rejection, NaNs),
- end-to-end metrics and flags on the synthetic demo sequence,
- CSV export,
- phone detection and QR rendering,
- headless Streamlit smoke tests (landing page + demo results, via
  `streamlit.testing.v1.AppTest`).

---

## Limitations

- **Single person, fixed camera.** No multi-person or moving-camera support.
- **2D landmarks only.** Depth, valgus and asymmetry are projections, not 3D
  joint angles. A front-view knee angle under-estimates how deep a squat is
  because the knee travels towards the camera.
- **Heuristic thresholds.** Not derived from injury outcomes and not validated
  against coaches, force plates or clinicians.
- **Filming angle matters.** Side view for depth/trunk, front view for knee
  tracking/symmetry.
- **No diagnosis.** The flags describe movement patterns a coach may want to
  review. They do not predict injuries.
- **Confidence filtering.** Joints below 0.5 visibility are ignored; clips where
  the body is visible in fewer than 50% of frames are rejected.
- **Phone compatibility.** iPhone HEVC clips can fail to decode. If that
  happens, set Camera → Formats → **Most Compatible** (H.264), or export an
  MP4. The app shows this hint in the error state.
- **PWA limits.** Home-screen shortcut works on iOS/Android; full offline
  install and live in-browser recording need HTTPS.

---

## Privacy

- The clip travels only from the phone to your laptop over your own Wi-Fi.
  Nothing is uploaded to a cloud service.
- The uploaded file is written to a temporary file only for MediaPipe to read,
  then deleted in a `finally` block. It is never stored or logged.
- No personal or health data is stored; the CSV is generated in memory.
- Use your own footage, or footage you have permission to use.

---

## Next steps

- Live in-browser capture: HTTPS + a small camera component, so the clip never
  leaves the phone before analysis.
- More exercises: lunge, split squat, jump landing, single-leg squat.
- 3D pose (multi-camera or monocular 3D) for real joint angles and knee valgus.
- A training-history database so trends across sessions are visible.
- Personalised baselines per athlete instead of fixed thresholds.
- Validation study with coaches: agreement, test–retest reliability and
  whether flags change coaching decisions.
- Rep-level tempo phases (descent / bottom / ascent) and velocity loss.

---

## Demo script (2 minutes)

1. **Frame it honestly:** "I built this prototype in a day with AI coding tools,
   using MediaPipe for pose estimation. The rules are simple heuristics and not
   validated. It flags movement patterns a coach may want to review — it does
   not predict injuries."
2. Show the QR code, scan it, and open the app on the phone. "This is a web app
   — no store install, no account. The phone is the camera; the laptop does the
   analysis."
3. Film a real side-view clip: skeleton overlay, reps, depth and tempo. Point at
   the fatigue card: trunk lean grows in later reps.
4. Show a front-view clip: the knee-tracking and symmetry flags become active,
   and the app says why the side view could not measure them.
5. Download the CSV: "the same numbers, ready for a coach's spreadsheet."
6. Close on the limitation: "single person, fixed camera, 2D landmarks,
   heuristic thresholds — the next step is validation with coaches."

The synthetic demo is labelled in the UI; it is not real athlete data.

---

<p align="center"><sub>Built with Streamlit, MediaPipe Pose and Plotly · runs locally</sub></p>
