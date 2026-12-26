# VisionGuard — Real-Time 6-Signal Device & 3D Head-Pose Compliance Monitor

> Modular real-time computer vision engine fusing **YOLOv8 multi-object tracking**, **mobile device detection**, **MediaPipe + OpenCV `solvePnP` 3D head-pose estimation**, **hand landmarks**, and **screen-glow photometry** through a spatial IoU association and temporal validation rule engine.

---

## Problem & Multi-Signal Architecture

Single-model phone detectors produce frequent false positives on calculators, wallets, or resting hands in dense multi-person rooms. **VisionGuard** fuses six independent visual signals per frame on a threaded capture loop and validates state transitions across a temporal window before raising an alert.

```mermaid
flowchart LR
    Cam(["Threaded Video<br/>Capture"]) --> Pre["Centralized Frame<br/>Preprocessor"]
    Pre --> P1["YOLOv8 Person Detection<br/>+ Persistent ID Tracking"]
    Pre --> P2["YOLOv8 Mobile Device<br/>Detector"]
    Pre --> P3["MediaPipe Face Mesh +<br/>OpenCV solvePnP (Pitch/Yaw/Roll)"]
    Pre --> P4["MediaPipe Hand<br/>Landmark Tracker"]
    P2 --> P5["ROI Screen-Glow<br/>Luminance Analyzer"]
    P1 & P2 & P3 & P4 & P5 --> Assoc["IoU + Spatial-Distance<br/>Subject-to-Device Associator"]
    Assoc --> Engine["Temporal Rule Engine<br/>(Safe / Suspicious / Alert)"]
```

---

## Quickstart

```bash
git clone https://github.com/Ahad-Khan25/AI-Mobile-Detector.git
cd AI-Mobile-Detector
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Standard YOLOv8 base weights (yolov8n.pt) download automatically via Ultralytics on first run,
# while custom student-detector weights reside in models/student_detector/best.pt.
python -m src.main
```

### Run Smoke Tests

```bash
pytest -q
```

## License

Released under the [MIT License](./LICENSE).
