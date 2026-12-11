"""Movement metrics computed from 2D pose landmarks.

Pipeline
--------
1. Convert normalised MediaPipe landmarks to pixel coordinates (square pixels,
   so angles are not distorted by the video's aspect ratio).
2. Per frame: knee angles, trunk lean, and an inward-knee (valgus) offset.
3. Smooth the knee-angle signal and find squat bottoms -> repetitions.
4. Per rep: depth, left/right asymmetry, trunk lean, worst valgus.
5. Turn the summary into plain-language flags using the thresholds in config.py.

All angle helpers follow image coordinates: x grows to the right, y grows
downwards. Angles are still geometric angles, so the direction convention only
matters for trunk lean and valgus (documented below).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from config import CONFIG


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def joint_angle(a, b, c):
    """Angle at joint ``b`` between the rays ``b -> a`` and ``b -> c``.

    Accepts arrays of shape (..., 2) or (..., 3); only x and y are used, which
    is the honest choice for single-camera 2D landmarks. Returns degrees in
    [0, 180]. Straight limb = 180 deg, right angle = 90 deg.

    Example: knee angle uses a=hip, b=knee, c=ankle.
    """
    a = np.asarray(a, dtype=float)[..., :2]
    b = np.asarray(b, dtype=float)[..., :2]
    c = np.asarray(c, dtype=float)[..., :2]

    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1)

    with np.errstate(invalid="ignore", divide="ignore"):
        cos_angle = np.sum(ba * bc, axis=-1) / denom
        angle = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))

    return np.where(denom > 0, angle, np.nan)


def trunk_lean(shoulder_mid, hip_mid):
    """Angle of the shoulder-to-hip line away from vertical, in degrees.

    0 deg = shoulders directly above the hips. Larger = more forward/sideways
    lean. We take the absolute horizontal offset so the sign does not matter;
    in a side view this is forward lean, in a front view it is sideways sway.
    """
    s = np.asarray(shoulder_mid, dtype=float)[..., :2]
    h = np.asarray(hip_mid, dtype=float)[..., :2]

    dx = np.abs(s[..., 0] - h[..., 0])
    dy = h[..., 1] - s[..., 1]  # positive when shoulders are above the hips
    lean = np.degrees(np.arctan2(dx, dy))
    return np.where(np.abs(dy) > 1e-9, lean, 90.0)


def knee_inward_offset(hip, knee, ankle, midline_x):
    """How far the knee sits *inside* the hip-ankle line, in pixels.

    We draw the straight line from hip to ankle, find where the knee's height
    intersects that line, and measure the horizontal distance from that point
    to the actual knee. The value is then signed so that "towards the body
    midline" is positive. Positive values are the movement pattern people call
    knee valgus / knee collapse inward; negative values are knees tracking out.

    This only makes sense from the front or 3/4 front. In a pure side view the
    camera sees the two legs overlap, so callers should skip it (see frame_series).
    """
    hip = np.asarray(hip, dtype=float)[:2]
    knee = np.asarray(knee, dtype=float)[:2]
    ankle = np.asarray(ankle, dtype=float)[:2]

    vertical_span = ankle[1] - hip[1]
    if abs(vertical_span) < 1e-6:
        return np.nan

    frac = (knee[1] - hip[1]) / vertical_span
    line_x = hip[0] + frac * (ankle[0] - hip[0])
    offset = knee[0] - line_x
    inward_sign = np.sign(midline_x - hip[0])
    if inward_sign == 0:
        return np.nan
    return float(offset * inward_sign)


# --------------------------------------------------------------------------- #
# Signal processing and rep detection
# --------------------------------------------------------------------------- #
def smooth_signal(values, fps, window_s):
    """Centred moving average with NaN-tolerant interpolation.

    A short window removes per-frame jitter from MediaPipe without hiding a
    real squat (a rep takes ~2 s, the window is 0.25 s).
    """
    values = np.asarray(values, dtype=float)
    window = max(1, int(round(window_s * fps)))
    if window <= 1 or values.size == 0:
        return values.copy()

    series = pd.Series(values).interpolate(limit_direction="both")
    if series.isna().all():
        return values.copy()
    return series.rolling(window, center=True, min_periods=1).mean().to_numpy()


@dataclass
class Rep:
    """One detected repetition, as frame indices and seconds."""

    index: int
    start_i: int
    bottom_i: int
    end_i: int
    start_s: float
    bottom_s: float
    end_s: float
    min_angle: float

    @property
    def duration_s(self):
        return self.end_s - self.start_s


def detect_reps(times, knee_angle, cfg=CONFIG):
    """Find squat repetitions in the knee-angle signal.

    The knee angle drops towards ~90 deg at the bottom of a squat and returns
    to ~170 deg standing. We smooth the signal, invert it, and use
    ``scipy.signal.find_peaks`` to locate the bottoms (minima of the original
    signal). A bottom only counts if it is at least ``min_prominence_deg``
    deeper than the surrounding standing pose and goes below ``min_depth_deg``.

    Rep boundaries sit halfway between two adjacent bottoms, so one rep is a
    full down-and-up cycle. That is robust to a pause at the top and does not
    need a clean standing peak at the start of the clip; the first and last
    reps mirror the spacing of their neighbour.
    """
    times = np.asarray(times, dtype=float)
    angle = np.asarray(knee_angle, dtype=float)
    n = angle.size
    if n < 3:
        return []

    diffs = np.diff(times)
    fps = 1.0 / np.median(diffs) if np.median(diffs) > 0 else 30.0

    smoothed = smooth_signal(angle, fps, cfg["smoothing"]["window_s"])
    repaired = pd.Series(smoothed).interpolate(limit_direction="both").to_numpy()
    if np.isnan(repaired).all():
        return []

    rep_cfg = cfg["reps"]
    min_gap = max(1, int(rep_cfg["min_rep_gap_s"] * fps))
    bottoms, _ = find_peaks(
        -repaired,
        distance=min_gap,
        prominence=rep_cfg["min_prominence_deg"],
    )
    bottoms = [int(i) for i in bottoms if repaired[i] < rep_cfg["min_depth_deg"]]
    if not bottoms:
        return []

    bottom_times = times[bottoms]
    gaps = np.diff(bottom_times)
    fallback_gap = float(times[-1] - times[0])

    reps: list[Rep] = []
    for k, bottom_i in enumerate(bottoms):
        gap_before = gaps[k - 1] if k > 0 else (gaps[0] if gaps.size else fallback_gap)
        gap_after = gaps[k] if k < gaps.size else (gaps[-1] if gaps.size else fallback_gap)

        start_s = max(float(times[0]), float(bottom_times[k] - gap_before / 2.0))
        end_s = min(float(times[-1]), float(bottom_times[k] + gap_after / 2.0))
        if end_s - start_s < rep_cfg["min_rep_duration_s"]:
            continue

        start_i = int(np.searchsorted(times, start_s, side="left"))
        end_i = int(np.searchsorted(times, end_s, side="right") - 1)
        start_i = max(0, min(start_i, n - 1))
        end_i = max(start_i, min(end_i, n - 1))

        reps.append(
            Rep(
                index=len(reps) + 1,
                start_i=start_i,
                bottom_i=bottom_i,
                end_i=end_i,
                start_s=float(times[start_i]),
                bottom_s=float(times[bottom_i]),
                end_s=float(times[end_i]),
                min_angle=float(np.nanmin(angle[start_i : end_i + 1])),
            )
        )

    return reps


# --------------------------------------------------------------------------- #
# Per-frame series
# --------------------------------------------------------------------------- #
@dataclass
class FrameSeries:
    """Per-frame metric signals, aligned to the video timeline."""

    t: np.ndarray
    left_knee: np.ndarray
    right_knee: np.ndarray
    mean_knee: np.ndarray
    mean_knee_smoothed: np.ndarray
    trunk: np.ndarray
    left_valgus: np.ndarray  # fraction of hip width (+ = inward)
    right_valgus: np.ndarray
    hip_width: np.ndarray
    view: str  # "front" | "side" | "unknown"


def _pixel_points(seq):
    """Normalised landmarks -> pixel coordinates (x * width, y * height)."""
    pts = np.asarray(seq.xyz, dtype=float).copy()
    pts[..., 0] *= seq.width
    pts[..., 1] *= seq.height
    return pts


def frame_series(seq, cfg=CONFIG):
    """Compute the per-frame knee, trunk and valgus signals for a sequence."""
    px = _pixel_points(seq)
    vis = np.asarray(seq.visibility, dtype=float) >= cfg["pose"]["min_visibility"]
    detected = np.asarray(seq.detected, dtype=bool)

    idx = {name: i for i, name in enumerate(seq.names)}
    n = px.shape[0]

    def point(name):
        return px[:, idx[name], :2]

    def visible(name):
        return vis[:, idx[name]] & detected

    left_hip, right_hip = point("left_hip"), point("right_hip")
    left_knee, right_knee = point("left_knee"), point("right_knee")
    left_ankle, right_ankle = point("left_ankle"), point("right_ankle")
    left_shoulder, right_shoulder = point("left_shoulder"), point("right_shoulder")

    ok_left_leg = visible("left_hip") & visible("left_knee") & visible("left_ankle")
    ok_right_leg = visible("right_hip") & visible("right_knee") & visible("right_ankle")

    # Knee angle (hip - knee - ankle).
    left_knee_angle = np.full(n, np.nan)
    right_knee_angle = np.full(n, np.nan)
    left_knee_angle[ok_left_leg] = joint_angle(
        left_hip[ok_left_leg], left_knee[ok_left_leg], left_ankle[ok_left_leg]
    )
    right_knee_angle[ok_right_leg] = joint_angle(
        right_hip[ok_right_leg], right_knee[ok_right_leg], right_ankle[ok_right_leg]
    )

    # Trunk lean uses the mid-shoulder to mid-hip line.
    ok_trunk = (
        visible("left_shoulder")
        & visible("right_shoulder")
        & visible("left_hip")
        & visible("right_hip")
    )
    trunk = np.full(n, np.nan)
    if ok_trunk.any():
        shoulder_mid = (left_shoulder[ok_trunk] + right_shoulder[ok_trunk]) / 2.0
        hip_mid = (left_hip[ok_trunk] + right_hip[ok_trunk]) / 2.0
        trunk[ok_trunk] = trunk_lean(shoulder_mid, hip_mid)

    # Body scale, used both to detect the camera view and normalise valgus.
    hip_width = np.full(n, np.nan)
    torso_len = np.full(n, np.nan)
    both_hips = visible("left_hip") & visible("right_hip")
    hip_width[both_hips] = np.linalg.norm(
        left_hip[both_hips] - right_hip[both_hips], axis=1
    )
    torso_len[ok_trunk] = np.linalg.norm(
        (left_shoulder[ok_trunk] + right_shoulder[ok_trunk]) / 2.0
        - (left_hip[ok_trunk] + right_hip[ok_trunk]) / 2.0,
        axis=1,
    )

    if np.isfinite(hip_width).any() and np.isfinite(torso_len).any():
        ratio = np.nanmedian(hip_width) / max(np.nanmedian(torso_len), 1e-6)
        view = "front" if ratio >= cfg["view"]["front_hip_width_ratio"] else "side"
    else:
        view = "unknown"

    # Inward knee offset, normalised by hip width so it is scale-independent.
    left_valgus = np.full(n, np.nan)
    right_valgus = np.full(n, np.nan)
    ok_valgus = ok_left_leg & ok_right_leg
    for i in np.flatnonzero(ok_valgus):
        width = hip_width[i]
        # A narrow hip line means the camera is side-on (legs overlap), where
        # this front-view metric would be meaningless noise.
        min_width = max(20.0, cfg["view"]["valgus_min_hip_width_ratio"] * torso_len[i])
        if not np.isfinite(width) or not np.isfinite(torso_len[i]) or width < min_width:
            continue

        midline_x = (left_hip[i, 0] + right_hip[i, 0]) / 2.0
        left_offset = knee_inward_offset(
            left_hip[i], left_knee[i], left_ankle[i], midline_x
        )
        right_offset = knee_inward_offset(
            right_hip[i], right_knee[i], right_ankle[i], midline_x
        )
        left_valgus[i] = left_offset / width
        right_valgus[i] = right_offset / width

    with np.errstate(invalid="ignore"):
        mean_knee = np.nanmean(np.vstack([left_knee_angle, right_knee_angle]), axis=0)
    mean_knee[np.isnan(left_knee_angle) & np.isnan(right_knee_angle)] = np.nan

    diffs = np.diff(np.asarray(seq.t, dtype=float))
    fps = 1.0 / np.median(diffs) if diffs.size and np.median(diffs) > 0 else 30.0
    mean_smoothed = smooth_signal(mean_knee, fps, cfg["smoothing"]["window_s"])

    return FrameSeries(
        t=np.asarray(seq.t, dtype=float),
        left_knee=left_knee_angle,
        right_knee=right_knee_angle,
        mean_knee=mean_knee,
        mean_knee_smoothed=mean_smoothed,
        trunk=trunk,
        left_valgus=left_valgus,
        right_valgus=right_valgus,
        hip_width=hip_width,
        view=view,
    )


# --------------------------------------------------------------------------- #
# Session summary, per-rep table and flags
# --------------------------------------------------------------------------- #
@dataclass
class Flag:
    key: str
    title: str
    status: str  # "green" | "amber" | "red" | "info"
    message: str


@dataclass
class SessionMetrics:
    frames: FrameSeries
    reps: pd.DataFrame
    summary: dict
    flags: list[Flag]
    view: str
    warnings: list[str] = field(default_factory=list)


REP_COLUMNS = [
    "rep",
    "start_s",
    "bottom_s",
    "end_s",
    "duration_s",
    "left_depth_deg",
    "right_depth_deg",
    "asymmetry_deg",
    "trunk_lean_deg",
    "left_valgus_pct",
    "right_valgus_pct",
]


def _nan_slice_stats(values, start_i, end_i, reducer=np.nanmin):
    window = np.asarray(values, dtype=float)[start_i : end_i + 1]
    if window.size == 0 or np.isnan(window).all():
        return np.nan
    return float(reducer(window))


def _window_mean(values, times, centre_s, half_width_s=0.15):
    times = np.asarray(times, dtype=float)
    mask = np.abs(times - centre_s) <= half_width_s
    window = np.asarray(values, dtype=float)[mask]
    if window.size == 0 or np.isnan(window).all():
        return np.nan
    return float(np.nanmean(window))


def compute_session(seq, cfg=CONFIG):
    """Full analysis for one video: frames -> reps -> summary -> flags."""
    frames = frame_series(seq, cfg)
    reps = detect_reps(frames.t, frames.mean_knee, cfg)

    rows = []
    for rep in reps:
        left_depth = _nan_slice_stats(frames.left_knee, rep.start_i, rep.end_i)
        right_depth = _nan_slice_stats(frames.right_knee, rep.start_i, rep.end_i)
        asymmetry = (
            abs(left_depth - right_depth)
            if np.isfinite(left_depth) and np.isfinite(right_depth)
            else np.nan
        )
        left_valgus = _nan_slice_stats(frames.left_valgus, rep.start_i, rep.end_i)
        right_valgus = _nan_slice_stats(frames.right_valgus, rep.start_i, rep.end_i)

        rows.append(
            {
                "rep": rep.index,
                "start_s": rep.start_s,
                "bottom_s": rep.bottom_s,
                "end_s": rep.end_s,
                "duration_s": rep.duration_s,
                "left_depth_deg": left_depth,
                "right_depth_deg": right_depth,
                "asymmetry_deg": asymmetry,
                "trunk_lean_deg": _window_mean(
                    frames.trunk, frames.t, rep.bottom_s
                ),
                "left_valgus_pct": left_valgus * 100.0,
                "right_valgus_pct": right_valgus * 100.0,
            }
        )

    reps_df = pd.DataFrame(rows, columns=REP_COLUMNS)
    summary = summarize(frames, reps_df, cfg)
    flags = build_flags(summary, reps_df, frames.view, cfg)

    warnings = []
    valid_ratio = float(np.mean(np.asarray(seq.detected, dtype=bool)))
    if valid_ratio < 0.8:
        warnings.append(
            f"The body was only clearly visible in {valid_ratio:.0%} of frames. "
            "Results improve when the whole body stays in frame."
        )
    if frames.view == "side":
        warnings.append(
            "Side view detected: knee tracking (valgus) and left/right asymmetry "
            "cannot be judged reliably from this angle. Film from the front too."
        )
    elif frames.view == "front":
        warnings.append(
            "Front view detected: a 2D knee angle under-estimates squat depth "
            "when the knees travel towards the camera. Film from the side for "
            "the cleanest depth reading."
        )

    return SessionMetrics(
        frames=frames,
        reps=reps_df,
        summary=summary,
        flags=flags,
        view=frames.view,
        warnings=warnings,
    )


def summarize(frames, reps_df, cfg=CONFIG):
    """Aggregate per-rep numbers into the session-level summary dictionary."""
    n_reps = len(reps_df)
    with np.errstate(invalid="ignore"):
        # Report the mean of the two knee angles at the bottom of each rep,
        # which is the same signal rep detection uses.
        bottom_angles = []
        for _, row in reps_df.iterrows():
            sides = [row["left_depth_deg"], row["right_depth_deg"]]
            finite = [v for v in sides if np.isfinite(v)]
            bottom_angles.append(float(np.mean(finite)) if finite else np.nan)
        bottom_angles = np.asarray(bottom_angles, dtype=float)
        mean_depth = float(np.nanmean(bottom_angles)) if n_reps else np.nan
        depth_sd = float(np.nanstd(bottom_angles)) if n_reps else np.nan

        asym = reps_df["asymmetry_deg"].to_numpy(dtype=float)
        signed = (
            reps_df["left_depth_deg"].to_numpy(dtype=float)
            - reps_df["right_depth_deg"].to_numpy(dtype=float)
        )
        mean_asym = float(np.nanmean(asym)) if n_reps else np.nan
        max_asym = float(np.nanmax(asym)) if n_reps else np.nan
        bias = float(np.nanmean(signed)) if n_reps else np.nan

        tempo = reps_df["duration_s"].to_numpy(dtype=float)
        mean_tempo = float(np.nanmean(tempo)) if n_reps else np.nan
        tempo_cv = (
            float(np.nanstd(tempo) / np.nanmean(tempo))
            if n_reps and np.nanmean(tempo) > 0
            else np.nan
        )

        # Worst inward-knee offset per rep (max of left and right), ignoring
        # NaN when the view is too side-on to measure it.
        valgus_by_rep = np.full(n_reps, np.nan)
        if n_reps:
            left_vals = reps_df["left_valgus_pct"].to_numpy(dtype=float)
            right_vals = reps_df["right_valgus_pct"].to_numpy(dtype=float)
            for k in range(n_reps):
                pair = np.array([left_vals[k], right_vals[k]], dtype=float)
                pair = pair[np.isfinite(pair)]
                if pair.size:
                    valgus_by_rep[k] = float(pair.max())
        max_valgus = (
            float(np.nanmax(valgus_by_rep))
            if n_reps and np.isfinite(valgus_by_rep).any()
            else np.nan
        )

    valgus_reps = []
    if n_reps:
        threshold = cfg["flags"]["valgus"]["amber_pct"]
        valgus_reps = [
            int(rep)
            for rep, value in zip(reps_df["rep"], valgus_by_rep)
            if np.isfinite(value) and value >= threshold
        ]

    early_lean = late_lean = lean_delta = np.nan
    fatigue_cfg = cfg["flags"]["fatigue"]
    if n_reps >= fatigue_cfg["min_reps"]:
        k = max(1, int(round(n_reps * fatigue_cfg["window_fraction"])))
        leans = reps_df["trunk_lean_deg"].to_numpy(dtype=float)
        early_lean = float(np.nanmean(leans[:k]))
        late_lean = float(np.nanmean(leans[-k:]))
        if np.isfinite(early_lean) and np.isfinite(late_lean):
            lean_delta = late_lean - early_lean

    return {
        "n_reps": int(n_reps),
        "mean_depth_deg": mean_depth,
        "depth_sd_deg": depth_sd,
        "mean_asymmetry_deg": mean_asym,
        "max_asymmetry_deg": max_asym,
        "asymmetry_bias_deg": bias,  # + = left knee reaches a smaller angle (deeper)
        "mean_tempo_s": mean_tempo,
        "tempo_cv": tempo_cv,
        "max_valgus_pct": max_valgus,
        "valgus_reps": valgus_reps,
        "early_trunk_lean_deg": early_lean,
        "late_trunk_lean_deg": late_lean,
        "trunk_lean_delta_deg": lean_delta,
        "view": frames.view,
    }


def _fmt(value, suffix="", decimals=0):
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.{decimals}f}{suffix}"


def _rep_list(reps):
    """'3' for one rep, '3-5' for a run, '2, 4' otherwise."""
    reps = sorted(set(int(r) for r in reps))
    if not reps:
        return ""
    runs = []
    start = prev = reps[0]
    for rep in reps[1:]:
        if rep == prev + 1:
            prev = rep
            continue
        runs.append((start, prev))
        start = prev = rep
    runs.append((start, prev))
    return ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs)


def build_flags(summary, reps_df, view, cfg=CONFIG):
    """Turn the summary into four plain-language traffic-light flags.

    Thresholds come from ``config.CONFIG["flags"]``; the comments in that file
    are the single source of truth for what each status means.
    """
    flags: list[Flag] = []
    n = summary["n_reps"]
    depth_cfg = cfg["flags"]["depth"]
    asym_cfg = cfg["flags"]["asymmetry"]
    valgus_cfg = cfg["flags"]["valgus"]
    fatigue_cfg = cfg["flags"]["fatigue"]

    # 1) Depth and depth consistency --------------------------------------
    if n == 0:
        flags.append(
            Flag(
                "depth",
                "Squat depth",
                "red",
                "No complete repetitions were detected, so depth could not be "
                "measured. Film the full body and make each squat clearly deeper "
                "and slower than a fidget.",
            )
        )
    else:
        mean_depth = summary["mean_depth_deg"]
        sd = summary["depth_sd_deg"]
        if mean_depth > depth_cfg["shallow_deg"]:
            flags.append(
                Flag(
                    "depth",
                    "Squat depth",
                    "amber",
                    f"Shallow squats: the knees average {_fmt(mean_depth, '°')} at "
                    f"the bottom (target is below {depth_cfg['shallow_deg']:.0f}°). "
                    "A chair-touch cue may help the athlete sit lower.",
                )
            )
        elif mean_depth < depth_cfg["excessive_deg"]:
            flags.append(
                Flag(
                    "depth",
                    "Squat depth",
                    "amber",
                    f"Very deep squats: the knees average {_fmt(mean_depth, '°')} at "
                    "the bottom. Depth itself is not bad, but check that the "
                    "athlete can control it without the pelvis tucking under.",
                )
            )
        elif sd > depth_cfg["consistency_sd_deg"]:
            flags.append(
                Flag(
                    "depth",
                    "Squat depth",
                    "amber",
                    f"Depth wanders between reps (standard deviation "
                    f"{_fmt(sd, '°', 1)}). Aim for the same bottom position each rep.",
                )
            )
        else:
            flags.append(
                Flag(
                    "depth",
                    "Squat depth",
                    "green",
                    f"Consistent squat depth across {n} reps (average knee angle "
                    f"{_fmt(mean_depth, '°')} at the bottom).",
                )
            )

    # 2) Left/right asymmetry ---------------------------------------------
    if view == "side":
        flags.append(
            Flag(
                "asymmetry",
                "Left / right symmetry",
                "info",
                "A side view stacks the two legs on top of each other, so "
                "left/right depth cannot be compared. Film from the front for "
                "this check.",
            )
        )
    elif n < 2 or not np.isfinite(summary["mean_asymmetry_deg"]):
        flags.append(
            Flag(
                "asymmetry",
                "Left / right symmetry",
                "info",
                "At least two reps with both legs visible are needed to compare "
                "left and right depth.",
            )
        )
    else:
        mean_asym = summary["mean_asymmetry_deg"]
        max_asym = summary["max_asymmetry_deg"]
        bias = summary["asymmetry_bias_deg"]
        side = ""
        if np.isfinite(bias) and abs(bias) >= 2.0:
            side = "The left knee reaches a deeper angle." if bias < 0 else (
                "The right knee reaches a deeper angle."
            )
            side = " " + side
        if mean_asym >= asym_cfg["red_deg"]:
            flags.append(
                Flag(
                    "asymmetry",
                    "Left / right symmetry",
                    "red",
                    f"Large left/right difference: {_fmt(mean_asym, '°')} on average "
                    f"(worst rep {_fmt(max_asym, '°')}).{side}",
                )
            )
        elif mean_asym >= asym_cfg["amber_deg"]:
            flags.append(
                Flag(
                    "asymmetry",
                    "Left / right symmetry",
                    "amber",
                    f"Left/right depth differs by {_fmt(mean_asym, '°')} on average "
                    f"(worst rep {_fmt(max_asym, '°')}).{side}",
                )
            )
        else:
            flags.append(
                Flag(
                    "asymmetry",
                    "Left / right symmetry",
                    "green",
                    f"Left and right knees reach similar depth (average difference "
                    f"{_fmt(mean_asym, '°', 1)}).",
                )
            )

    # 3) Knee tracking / valgus --------------------------------------------
    if view != "front":
        flags.append(
            Flag(
                "valgus",
                "Knee tracking",
                "info",
                "Knee tracking is only assessed from the front. This clip looks "
                "like a side view, so inward knee movement was not evaluated.",
            )
        )
    elif n == 0:
        flags.append(
            Flag("valgus", "Knee tracking", "info", "No reps available to assess.")
        )
    else:
        max_valgus = summary["max_valgus_pct"]
        rep_list = _rep_list(summary["valgus_reps"])
        if max_valgus >= valgus_cfg["red_pct"]:
            flags.append(
                Flag(
                    "valgus",
                    "Knee tracking",
                    "red",
                    f"Possible knee collapse inward in rep(s) {rep_list} "
                    f"(up to {_fmt(max_valgus, '%')} of hip width past the "
                    "hip-to-ankle line).",
                )
            )
        elif max_valgus >= valgus_cfg["amber_pct"]:
            flags.append(
                Flag(
                    "valgus",
                    "Knee tracking",
                    "amber",
                    f"Mild inward knee movement in rep(s) {rep_list} "
                    f"(up to {_fmt(max_valgus, '%')} of hip width). Cue: "
                    "\"knees over toes\".",
                )
            )
        else:
            flags.append(
                Flag(
                    "valgus",
                    "Knee tracking",
                    "green",
                    "Knees stay roughly in line with the hips and ankles "
                    f"(worst offset {_fmt(max_valgus, '%', 1)} of hip width).",
                )
            )

    # 4) Fatigue pattern: trunk lean early vs late -------------------------
    if n < fatigue_cfg["min_reps"]:
        flags.append(
            Flag(
                "fatigue",
                "Fatigue pattern",
                "info",
                f"At least {fatigue_cfg['min_reps']} reps are needed to compare "
                "early and late form.",
            )
        )
    else:
        delta = summary["trunk_lean_delta_deg"]
        early = summary["early_trunk_lean_deg"]
        late = summary["late_trunk_lean_deg"]
        if not np.isfinite(delta):
            flags.append(
                Flag(
                    "fatigue",
                    "Fatigue pattern",
                    "info",
                    "Trunk lean could not be measured at the bottom of the reps.",
                )
            )
        elif delta >= fatigue_cfg["red_deg"]:
            flags.append(
                Flag(
                    "fatigue",
                    "Fatigue pattern",
                    "red",
                    f"Trunk lean grows from {_fmt(early, '°')} to {_fmt(late, '°')} "
                    "in the later reps. That is a possible fatigue signature; "
                    "review technique under load.",
                )
            )
        elif np.isfinite(delta) and delta >= fatigue_cfg["amber_deg"]:
            flags.append(
                Flag(
                    "fatigue",
                    "Fatigue pattern",
                    "amber",
                    f"Trunk lean increases in the last reps "
                    f"({_fmt(early, '°')} early vs {_fmt(late, '°')} late). "
                    "Possible fatigue pattern.",
                )
            )
        else:
            flags.append(
                Flag(
                    "fatigue",
                    "Fatigue pattern",
                    "green",
                    f"Trunk position is stable from the first to the last rep "
                    f"({_fmt(early, '°')} vs {_fmt(late, '°')}).",
                )
            )

    return flags


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def session_to_csv(session: SessionMetrics, source_name="", generated_at=""):
    """Build the downloadable CSV: summary header + per-rep metrics table."""
    lines = [
        "Aegis Movement Check - movement report",
        f"Source,{source_name}",
        f"Generated,{generated_at}",
        f"Camera view,{session.view}",
        f"Repetitions,{session.summary['n_reps']}",
        f"Mean bottom knee angle (deg),{session.summary['mean_depth_deg']:.1f}"
        if np.isfinite(session.summary["mean_depth_deg"])
        else "Mean bottom knee angle (deg),",
        f"Mean tempo (s per rep),{session.summary['mean_tempo_s']:.2f}"
        if np.isfinite(session.summary["mean_tempo_s"])
        else "Mean tempo (s per rep),",
        f"Mean L/R asymmetry (deg),{session.summary['mean_asymmetry_deg']:.1f}"
        if np.isfinite(session.summary["mean_asymmetry_deg"])
        else "Mean L/R asymmetry (deg),",
        f"Max inward knee offset (% of hip width),{session.summary['max_valgus_pct']:.1f}"
        if np.isfinite(session.summary["max_valgus_pct"])
        else "Max inward knee offset (% of hip width),",
        "Disclaimer,Prototype for demonstration only. Not a medical device and "
        "not validated for clinical use.",
        "",
    ]
    body = session.reps.copy()
    for column in ("start_s", "bottom_s", "end_s", "duration_s"):
        body[column] = body[column].round(2)
    for column in body.columns:
        if column not in ("rep", "start_s", "bottom_s", "end_s", "duration_s"):
            body[column] = body[column].round(1)
    return "\n".join(lines) + body.to_csv(index=False)
