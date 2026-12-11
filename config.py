"""Central configuration for Aegis Movement Check.

Every threshold that drives a traffic-light flag lives here, with a comment
explaining what it means. Angles are in degrees, lengths are in pixels unless
the name says "ratio" (fraction of hip width) or "pct" (percent of hip width).

These numbers are heuristics chosen for a demo, not clinical cut-offs.
Change a value here and the flags in the app change with it.
"""

CONFIG = {
    "video": {
        "max_duration_s": 30.0,  # longer uploads are rejected
        "min_duration_s": 2.0,  # too short to contain a full rep
        "max_size_mb": 100,
        "allowed_extensions": (".mp4", ".mov", ".m4v", ".avi"),
        "preview_max_seconds": 5.0,  # length of the skeleton preview
        "preview_fps": 10,  # preview frames per second (keeps GIF small)
        "preview_width": 400,  # preview is downscaled to this width
    },
    "pose": {
        # MediaPipe options (model_complexity 1 = decent speed/accuracy balance)
        "model_complexity": 1,
        "min_detection_confidence": 0.5,
        "min_tracking_confidence": 0.5,
        # A joint counts as usable only if MediaPipe is at least this confident
        "min_visibility": 0.5,
        # Reject the clip if the body is visible in fewer than this share of frames
        "min_valid_frame_ratio": 0.5,
    },
    "smoothing": {
        # Centred moving-average window used before rep detection, in seconds
        "window_s": 0.25,
    },
    "reps": {
        # A rep must reach a knee angle below this value (smaller = deeper)
        "min_depth_deg": 150.0,
        # A dip must be this pronounced to count as a rep, not noise
        "min_prominence_deg": 15.0,
        # Reject reps shorter than this (guards against jitter)
        "min_rep_duration_s": 0.6,
        # Minimum spacing between two squat bottoms
        "min_rep_gap_s": 0.8,
    },
    "view": {
        # Front view if median hip width >= this fraction of torso length.
        # In a side view the hips overlap and this ratio collapses.
        "front_hip_width_ratio": 0.40,
        # Valgus is only computed when hip width is at least this fraction of
        # torso length; below it the camera is too side-on to read knee x.
        "valgus_min_hip_width_ratio": 0.25,
    },
    "flags": {
        "depth": {
            "shallow_deg": 110.0,  # average bottom angle above this = shallow
            "excessive_deg": 60.0,  # average bottom angle below this = very deep
            "consistency_sd_deg": 10.0,  # rep-to-rep depth SD above this = variable
        },
        "asymmetry": {
            "amber_deg": 10.0,  # average left/right depth difference
            "red_deg": 20.0,
        },
        "valgus": {
            # Inward knee offset as a fraction of hip width, worst frame per rep
            "amber_pct": 5.0,
            "red_pct": 12.0,
        },
        "fatigue": {
            # Change in trunk lean (bottom of squat) between early and late reps
            "amber_deg": 8.0,
            "red_deg": 15.0,
            # Only compare early vs late if there are at least this many reps
            "min_reps": 4,
            # Fraction of reps averaged for "early" and "late" form
            "window_fraction": 0.34,
        },
    },
}
