"""Unit tests for the geometry, rep detection and flag rules.

Run with:  python -m pytest -q
"""

import numpy as np
import pandas as pd
import pytest

import metrics
from config import CONFIG
from demo_data import make_demo_sequence


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def test_joint_angle_straight_limb_is_180():
    a, b, c = (0.0, 0.0), (1.0, 0.0), (2.0, 0.0)
    assert metrics.joint_angle(a, b, c) == pytest.approx(180.0)


def test_joint_angle_right_angle_is_90():
    a, b, c = (0.0, 1.0), (0.0, 0.0), (1.0, 0.0)
    assert metrics.joint_angle(a, b, c) == pytest.approx(90.0)


def test_joint_angle_known_triangle():
    # Isosceles: hip (0,0), knee (0.5, 1), ankle (1, 0)
    angle = metrics.joint_angle((0.0, 0.0), (0.5, 1.0), (1.0, 0.0))
    assert angle == pytest.approx(53.13, abs=1e-2)


def test_joint_angle_is_vectorised():
    a = np.array([[-1.0, 0.0], [0.0, 1.0]])
    b = np.zeros((2, 2))
    c = np.array([[1.0, 0.0], [1.0, 0.0]])
    angles = metrics.joint_angle(a, b, c)
    assert angles.shape == (2,)
    assert angles[0] == pytest.approx(180.0)
    assert angles[1] == pytest.approx(90.0)


def test_trunk_lean_upright_and_ten_degrees():
    upright = metrics.trunk_lean((0.0, 0.0), (0.0, 10.0))
    assert upright == pytest.approx(0.0)

    lean = metrics.trunk_lean((1.0, 0.0), (0.0, 10.0))
    assert lean == pytest.approx(5.71, abs=1e-2)


def test_knee_inward_offset_signs():
    # Left leg: knee 10 px inside the hip-ankle line -> positive (valgus-ish)
    left = metrics.knee_inward_offset((0, 0), (10, 50), (0, 100), midline_x=50)
    assert left == pytest.approx(10.0)

    # Right leg: midline is to the left, knee moved towards it -> positive
    right = metrics.knee_inward_offset((100, 0), (90, 50), (100, 100), midline_x=50)
    assert right == pytest.approx(10.0)

    # Knee tracking outside the line -> negative
    outside = metrics.knee_inward_offset((0, 0), (-10, 50), (0, 100), midline_x=50)
    assert outside == pytest.approx(-10.0)


# --------------------------------------------------------------------------- #
# Rep detection
# --------------------------------------------------------------------------- #
def _synthetic_squat_signal(n_reps=5, fps=30, cycle_s=2.0, top=170.0, bottom=90.0):
    t = np.arange(0.0, n_reps * cycle_s, 1.0 / fps)
    phase = (t % cycle_s) / cycle_s
    squat = 0.5 * (1.0 - np.cos(2.0 * np.pi * phase))
    angle = top - (top - bottom) * squat
    return t, angle


def test_detect_reps_counts_five_clean_reps():
    t, angle = _synthetic_squat_signal()
    reps = metrics.detect_reps(t, angle, CONFIG)
    assert len(reps) == 5
    assert [r.index for r in reps] == [1, 2, 3, 4, 5]
    for rep in reps:
        assert rep.min_angle == pytest.approx(90.0, abs=1.0)
        # One full cycle is 2 s; boundaries are the standing peaks.
        assert rep.duration_s == pytest.approx(2.0, abs=0.3)
        assert rep.start_s < rep.bottom_s < rep.end_s


def test_detect_reps_ignores_small_noise_dips():
    t = np.arange(0.0, 8.0, 1.0 / 30.0)
    angle = 170.0 + 2.0 * np.sin(2.0 * np.pi * t)  # wobble, no real reps
    assert metrics.detect_reps(t, angle, CONFIG) == []


def test_detect_reps_ignores_shallow_dips():
    t = np.arange(0.0, 8.0, 1.0 / 30.0)
    angle = 170.0 - 10.0 * np.abs(np.sin(2.0 * np.pi * t))  # only 160 deg
    assert metrics.detect_reps(t, angle, CONFIG) == []


def test_detect_reps_handles_nans():
    t, angle = _synthetic_squat_signal(n_reps=3)
    angle = angle.copy()
    angle[20:25] = np.nan
    reps = metrics.detect_reps(t, angle, CONFIG)
    assert len(reps) == 3


# --------------------------------------------------------------------------- #
# End-to-end metrics on the synthetic demo sequence
# --------------------------------------------------------------------------- #
def test_demo_sequence_end_to_end():
    seq = make_demo_sequence()
    session = metrics.compute_session(seq, CONFIG)

    assert session.summary["n_reps"] == 5
    assert 90.0 <= session.summary["mean_depth_deg"] <= 105.0
    assert session.summary["mean_tempo_s"] == pytest.approx(2.6, abs=0.4)
    assert session.view == "side"
    assert len(session.reps) == 5

    statuses = {flag.key: flag.status for flag in session.flags}
    assert statuses["depth"] == "green"
    assert statuses["fatigue"] == "amber"
    # A side view cannot separate the two legs, so these are marked info.
    assert statuses["asymmetry"] == "info"
    assert statuses["valgus"] == "info"

    assert list(session.reps.columns) == metrics.REP_COLUMNS
    assert session.reps["duration_s"].between(2.0, 3.2).all()


def test_demo_sequence_trunk_lean_grows():
    session = metrics.compute_session(make_demo_sequence(), CONFIG)
    assert session.summary["late_trunk_lean_deg"] > session.summary["early_trunk_lean_deg"] + 5.0


# --------------------------------------------------------------------------- #
# Flag rules (unit-level, no video needed)
# --------------------------------------------------------------------------- #
def _base_summary(**overrides):
    summary = {
        "n_reps": 5,
        "mean_depth_deg": 100.0,
        "depth_sd_deg": 3.0,
        "mean_asymmetry_deg": 4.0,
        "max_asymmetry_deg": 6.0,
        "asymmetry_bias_deg": 1.0,
        "mean_tempo_s": 2.5,
        "tempo_cv": 0.05,
        "max_valgus_pct": 2.0,
        "valgus_reps": [],
        "early_trunk_lean_deg": 6.0,
        "late_trunk_lean_deg": 7.0,
        "trunk_lean_delta_deg": 1.0,
        "view": "front",
    }
    summary.update(overrides)
    return summary


def _empty_reps():
    return pd.DataFrame(columns=metrics.REP_COLUMNS)


def test_flags_all_green_for_clean_front_view():
    flags = metrics.build_flags(_base_summary(), _empty_reps(), "front", CONFIG)
    assert {f.status for f in flags} == {"green"}
    assert len(flags) == 4


def test_flag_asymmetry_amber_and_side_bias_text():
    summary = _base_summary(mean_asymmetry_deg=14.0, asymmetry_bias_deg=-6.0)
    flags = {f.key: f for f in metrics.build_flags(summary, _empty_reps(), "front", CONFIG)}
    assert flags["asymmetry"].status == "amber"
    assert "left" in flags["asymmetry"].message.lower()


def test_flag_valgus_red_reports_rep_range():
    summary = _base_summary(max_valgus_pct=15.0, valgus_reps=[3, 4, 5])
    flags = {f.key: f for f in metrics.build_flags(summary, _empty_reps(), "front", CONFIG)}
    assert flags["valgus"].status == "red"
    assert "3-5" in flags["valgus"].message


def test_flag_shallow_depth_is_amber():
    summary = _base_summary(mean_depth_deg=135.0)
    flags = {f.key: f for f in metrics.build_flags(summary, _empty_reps(), "front", CONFIG)}
    assert flags["depth"].status == "amber"
    assert "shallow" in flags["depth"].message.lower()


def test_flags_need_enough_reps_for_fatigue():
    summary = _base_summary(n_reps=2, trunk_lean_delta_deg=20.0)
    flags = {f.key: f for f in metrics.build_flags(summary, _empty_reps(), "front", CONFIG)}
    assert flags["fatigue"].status == "info"


def test_no_reps_marks_depth_red():
    summary = _base_summary(n_reps=0)
    flags = {f.key: f for f in metrics.build_flags(summary, _empty_reps(), "front", CONFIG)}
    assert flags["depth"].status == "red"


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def test_csv_export_contains_summary_and_reps():
    session = metrics.compute_session(make_demo_sequence(), CONFIG)
    csv = metrics.session_to_csv(session, "demo.mp4", "2026-01-01 12:00")
    assert csv.startswith("Aegis Movement Check - movement report")
    assert "Not a medical device" in csv
    assert csv.count("\n") > 10
    assert "rep,start_s,bottom_s,end_s,duration_s" in csv
