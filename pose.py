"""Pose extraction with MediaPipe Pose (Tasks API).

One video in -> one ``SequenceData`` out, containing eight body landmarks per
frame (shoulders, hips, knees, ankles) plus timestamps and a short skeleton
preview. Everything stays local: the file is opened read-only and the caller
deletes it afterwards.

MediaPipe 1.x ships pose estimation through the Tasks API, which needs a model
file. A copy lives in ``models/pose_landmarker_lite.task`` (Apache-2.0, from
Google's MediaPipe model zoo), so no download happens at runtime.

Only the landmarks the metrics need are kept, which keeps the cached result
small and makes the rest of the code explicit about what it uses.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from config import CONFIG

MODEL_PATH = Path(__file__).resolve().parent / "models" / "pose_landmarker_lite.task"

# MediaPipe Pose landmark indices we care about.
KEYPOINTS = {
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}
LANDMARK_NAMES = tuple(KEYPOINTS)

# Bones drawn in the preview; the tuple is (start, end, colour group).
SKELETON = (
    ("left_shoulder", "right_shoulder", "centre"),
    ("left_shoulder", "left_hip", "left"),
    ("right_shoulder", "right_hip", "right"),
    ("left_hip", "right_hip", "centre"),
    ("left_hip", "left_knee", "left"),
    ("right_hip", "right_knee", "right"),
    ("left_knee", "left_ankle", "left"),
    ("right_knee", "right_ankle", "right"),
)
COLOURS = {
    "left": (255, 160, 60),  # BGR
    "right": (60, 120, 255),
    "centre": (200, 200, 200),
}


class PoseError(RuntimeError):
    """Base class for errors we can explain to the user in the app."""


class UnreadableVideo(PoseError):
    pass


class VideoTooLong(PoseError):
    pass


class NoPersonDetected(PoseError):
    pass


@dataclass
class SequenceData:
    """Landmarks for one clip, aligned to a shared time axis.

    ``xyz`` is normalised MediaPipe output in [0, 1] (x by width, y by height,
    z relative depth). ``metrics`` converts to pixels before doing geometry.
    """

    fps: float
    duration: float
    width: int
    height: int
    t: np.ndarray  # (N,)
    xyz: np.ndarray  # (N, 8, 3)
    visibility: np.ndarray  # (N, 8)
    detected: np.ndarray  # (N,) bool
    names: tuple = LANDMARK_NAMES

    @property
    def n_frames(self):
        return int(self.xyz.shape[0])


def _draw(frame, points, visibility):
    """Draw the lower-body skeleton on a copy of the frame."""
    out = frame.copy()
    height, width = out.shape[:2]
    index = {name: i for i, name in enumerate(LANDMARK_NAMES)}

    def pix(name):
        i = index[name]
        return int(points[i, 0] * width), int(points[i, 1] * height)

    for start, end, group in SKELETON:
        if visibility[index[start]] < 0.3 or visibility[index[end]] < 0.3:
            continue
        cv2.line(out, pix(start), pix(end), COLOURS[group], 3, cv2.LINE_AA)
    for name, i in index.items():
        if visibility[i] < 0.3:
            continue
        colour = COLOURS["left"] if name.startswith("left") else COLOURS["right"]
        if "shoulder" in name or "hip" in name:
            colour = COLOURS["centre"]
        cv2.circle(out, pix(name), 5, colour, -1, cv2.LINE_AA)
    return out


def _make_landmarker(cfg):
    if not MODEL_PATH.exists():
        raise PoseError(
            "Pose model not found. Expected "
            f"{MODEL_PATH} — see README for the one-line download step."
        )
    pose_cfg = cfg["pose"]
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=pose_cfg["min_detection_confidence"],
        min_pose_presence_confidence=pose_cfg["min_detection_confidence"],
        min_tracking_confidence=pose_cfg["min_tracking_confidence"],
        output_segmentation_masks=False,
    )
    return vision.PoseLandmarker.create_from_options(options)


def extract_landmarks(path, cfg=CONFIG, progress_cb=None):
    """Run MediaPipe Pose over every frame of ``path``.

    Returns ``(SequenceData, preview_frames)`` where ``preview_frames`` is a
    list of RGB images (downscaled, skeleton drawn) covering the first few
    seconds - enough for the in-app preview without re-reading the video.

    ``progress_cb`` receives a fraction between 0 and 1 roughly every 5 frames.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise UnreadableVideo(
            "Could not open the video. Try re-exporting it as MP4 (H.264)."
        )

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 1.0 or fps > 240:
            fps = 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        video_cfg = cfg["video"]
        if total_frames > 0:
            duration = total_frames / fps
            if duration > video_cfg["max_duration_s"] + 0.5:
                raise VideoTooLong(
                    f"This clip is {duration:.1f} s long. Please upload "
                    f"{video_cfg['max_duration_s']:.0f} s or less."
                )
            if duration < video_cfg["min_duration_s"]:
                raise UnreadableVideo(
                    f"This clip is only {duration:.1f} s long. Please upload a "
                    "few full repetitions."
                )

        preview_step = max(1, int(round(fps / video_cfg["preview_fps"])))
        max_preview_frames = int(
            video_cfg["preview_max_seconds"] * video_cfg["preview_fps"]
        )

        n = total_frames if total_frames > 0 else max(1, int(fps * 60))
        xyz = np.full((n, len(LANDMARK_NAMES), 3), np.nan, dtype=np.float32)
        visibility = np.zeros((n, len(LANDMARK_NAMES)), dtype=np.float32)
        detected = np.zeros(n, dtype=bool)
        preview = []

        landmarker = _make_landmarker(cfg)
        try:
            i = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if i / fps > video_cfg["max_duration_s"] + 1.0:
                    raise VideoTooLong(
                        f"Video is longer than {video_cfg['max_duration_s']:.0f} s. "
                        "Please trim it to one set."
                    )
                if i >= xyz.shape[0]:  # frame count was wrong/unknown
                    xyz = np.concatenate(
                        [xyz, np.full((n, len(LANDMARK_NAMES), 3), np.nan, np.float32)]
                    )
                    visibility = np.concatenate(
                        [visibility, np.zeros((n, len(LANDMARK_NAMES)), np.float32)]
                    )
                    detected = np.concatenate([detected, np.zeros(n, dtype=bool)])

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(rgb),
                )
                result = landmarker.detect_for_video(image, int(round(i * 1000.0 / fps)))

                if result.pose_landmarks:
                    landmarks = result.pose_landmarks[0]
                    for j, name in enumerate(LANDMARK_NAMES):
                        lm = landmarks[KEYPOINTS[name]]
                        xyz[i, j] = (lm.x, lm.y, lm.z)
                        # Tasks landmarks expose visibility and presence; take
                        # the stronger signal so a tracked joint is not dropped.
                        visibility[i, j] = max(lm.visibility, lm.presence)
                    detected[i] = True

                    if (
                        len(preview) < max_preview_frames
                        and i % preview_step == 0
                        and i / fps <= video_cfg["preview_max_seconds"]
                    ):
                        drawn = _draw(frame, xyz[i], visibility[i])
                        scale = video_cfg["preview_width"] / drawn.shape[1]
                        if scale < 1.0:
                            drawn = cv2.resize(
                                drawn,
                                None,
                                fx=scale,
                                fy=scale,
                                interpolation=cv2.INTER_AREA,
                            )
                        preview.append(cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB))

                i += 1
                if progress_cb is not None and i % 5 == 0:
                    progress_cb(min(1.0, i / max(n, 1)))
        finally:
            landmarker.close()

        if i == 0:
            raise UnreadableVideo("No frames could be decoded from this file.")

        xyz = xyz[:i]
        visibility = visibility[:i]
        detected = detected[:i]
        duration = i / fps
        if duration > cfg["video"]["max_duration_s"] + 0.5:
            raise VideoTooLong(
                f"This clip is {duration:.1f} s long. Please upload "
                f"{cfg['video']['max_duration_s']:.0f} s or less."
            )

        valid_ratio = float(np.mean(detected))
        if valid_ratio < cfg["pose"]["min_valid_frame_ratio"]:
            raise NoPersonDetected(
                "No person was detected for most of the clip. Use a plain "
                "background, keep the whole body in frame, and make sure the "
                "lighting is decent."
            )

        seq = SequenceData(
            fps=fps,
            duration=duration,
            width=width or 720,
            height=height or 1280,
            t=np.arange(i, dtype=np.float64) / fps,
            xyz=xyz,
            visibility=visibility,
            detected=detected,
        )
        if progress_cb is not None:
            progress_cb(1.0)
        return seq, preview

    finally:
        cap.release()


def annotate_frame(seq, frame_index, frame_bgr):
    """Public helper (used by tests) to annotate one decoded frame."""
    return _draw(frame_bgr, seq.xyz[frame_index], seq.visibility[frame_index])
