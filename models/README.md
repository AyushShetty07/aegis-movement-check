# MediaPipe pose model

`pose_landmarker_lite.task` is the MediaPipe Pose Landmarker (lite, float16)
model from Google's MediaPipe model zoo, licensed under Apache-2.0.

It is bundled here so the app needs no network access at runtime.

If the file is missing, re-download it:

```bash
curl -L -o models/pose_landmarker_lite.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task
```

On Windows PowerShell:

```powershell
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task" `
  -OutFile "models\pose_landmarker_lite.task"
```

Source: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
