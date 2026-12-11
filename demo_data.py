"""Synthetic landmark generator used for UI previews and smoke tests.

This is NOT a video and NOT real athlete data. It draws a simple stick figure
doing five side-view squats and converts it to the same ``SequenceData`` that
``pose.extract_landmarks`` produces, so the whole metrics + UI pipeline can be
exercised without a camera. It is clearly labelled in the app.

Keeping it side-on is deliberate: depth and trunk lean are measurable from the
side, while knee tracking (valgus) is not - which is exactly what the app
reports for a side-view clip.
"""

from __future__ import annotations

import numpy as np

from pose import LANDMARK_NAMES, SequenceData

FPS = 30
WIDTH = 720
HEIGHT = 1280
REPS = 5
CYCLE_S = 2.6
LEAD_S = 1.0

# Per-rep variation used to make the demo look like a real set.
TRUNK_LEAN_BOTTOM = (5.0, 7.0, 10.0, 14.0, 17.0)
ASYM_DEG = (2.0, 4.0, 6.0, 8.0, 10.0)


def _frame_points(squat: float, rep: int):
    """Return landmark positions for one frame.

    ``squat`` is 0 (standing) to 1 (bottom of the rep). Geometry is chosen so
    the hip-knee-ankle angle equals the intended target (170 deg standing,
    95 deg at the bottom) for the near leg.
    """
    hip_y = 620.0 + 95.0 * squat
    ankle_y = 1150.0
    shoulder_y = 380.0 + 40.0 * squat
    leg_length = ankle_y - hip_y

    lean_target = 3.0 + (TRUNK_LEAN_BOTTOM[rep] - 3.0) * squat
    lean_rad = np.radians(lean_target)
    torso_vertical = hip_y - shoulder_y
    shoulder_x = 290.0 + np.tan(lean_rad) * torso_vertical

    points = {
        "left_shoulder": (shoulder_x - 20.0, shoulder_y),
        "right_shoulder": (shoulder_x + 20.0, shoulder_y),
        "left_hip": (290.0, hip_y),
        "right_hip": (310.0, hip_y),
        "left_knee": (290.0, (hip_y + ankle_y) / 2.0),
        "right_knee": (310.0, (hip_y + ankle_y) / 2.0),
        "left_ankle": (290.0, ankle_y),
        "right_ankle": (310.0, ankle_y),
    }

    # Knee angle 170 deg standing -> 95 deg at the bottom (near leg).
    theta_near = 170.0 - 75.0 * squat
    theta_far = theta_near + ASYM_DEG[rep] * squat
    for side, hip_x, theta in (
        ("left", 290.0, theta_near),
        ("right", 310.0, theta_far),
    ):
        half = leg_length / 2.0
        offset = half / np.tan(np.radians(theta) / 2.0)
        points[f"{side}_knee"] = (hip_x + offset, (hip_y + ankle_y) / 2.0)

    return points


def make_demo_sequence() -> SequenceData:
    """Build the synthetic clip as a SequenceData object."""
    n_frames = int(round((LEAD_S + REPS * CYCLE_S + 1.0) * FPS))
    t = np.arange(n_frames, dtype=np.float64) / FPS

    xyz = np.full((n_frames, len(LANDMARK_NAMES), 3), np.nan, dtype=np.float32)
    visibility = np.zeros((n_frames, len(LANDMARK_NAMES)), dtype=np.float32)
    detected = np.zeros(n_frames, dtype=bool)
    index = {name: i for i, name in enumerate(LANDMARK_NAMES)}

    for frame, seconds in enumerate(t):
        local = seconds - LEAD_S
        if 0.0 <= local < REPS * CYCLE_S:
            rep = int(local // CYCLE_S)
            phase = (local % CYCLE_S) / CYCLE_S
            squat = 0.5 * (1.0 - np.cos(2.0 * np.pi * phase))
        else:
            rep = 0
            squat = 0.0

        points = _frame_points(squat, rep)
        for name, (x, y) in points.items():
            i = index[name]
            xyz[frame, i] = (x / WIDTH, y / HEIGHT, 0.0)
            visibility[frame, i] = 0.99
        detected[frame] = True

    return SequenceData(
        fps=FPS,
        duration=n_frames / FPS,
        width=WIDTH,
        height=HEIGHT,
        t=t,
        xyz=xyz,
        visibility=visibility,
        detected=detected,
    )
