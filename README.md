# Real-Time Accident Detection and Traffic Analysis using Computer Vision and Sensors

A real-time computer vision project that detects vehicles and pedestrians, tracks objects across frames, estimates virtual sensor signals (speed and acceleration), detects accident events, and analyzes traffic conditions.

## Features

- YOLOv8-based object detection (vehicles + person)
- Multi-object tracking across frames
- Virtual sensor estimation:
  - Speed (m/s)
  - Acceleration (m/s²)
- Accident logic:
  - Sudden speed-drop events
  - Proximity-risk events
  - Explicit accident detection (including pedestrian impact scenarios)
- Traffic analytics:
  - Vehicle count
  - Average speed
  - Congestion status
- Real-time dashboard:
  - FPS
  - Risk score
  - Alert totals and recent alerts
  - Trend charts
- Optional heatmap overlay of risk zones
- Optional CSV event logging
- Optional recording of annotated output video

## Project Structure

- `main.py` - Main application loop, visualization, CLI options
- `detector.py` - YOLOv8 detection module
- `tracker.py` - Object tracking across frames
- `sensors.py` - Speed and acceleration estimation
- `logic.py` - Accident detection and traffic analysis logic
- `dashboard.py` - Dashboard rendering and metrics state

## Requirements

- Python 3.10+
- Webcam (for live mode)
- Packages:
  - ultralytics
  - opencv-python
  - numpy
  - torch

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install ultralytics opencv-python numpy torch
```

## Run

### 1) Live Webcam Mode (Real-Time)

```bash
python main.py
```

### 2) Video File Mode

```bash
python main.py --source accident.mp4
```

### Useful Options

```bash
python main.py --source accident.mp4 --heatmap --log-events --record
```

- `--source` Camera index (0,1,...) or video file path
- `--heatmap` Enable risk heatmap overlay
- `--log-events` Save alerts to `events.csv`
- `--record` Save annotated output to `output.avi`
- `--hide-dashboard` Disable side dashboard panel
- `--detect-every` Run detection every N frames (default 3)

Press `q` to quit while running.

## Notes for Submission

- This project is a complete MVP/baseline system using a pre-trained YOLOv8 model.
- No custom training/fine-tuning is required to run the pipeline.
- Accuracy can be improved by training/fine-tuning on accident-focused datasets and scene-specific data.

## Future Improvements

- Fine-tune YOLO on accident + local traffic datasets
- Lane/ROI calibration for better speed realism
- Severity classification (minor/major)
- Automatic accident clip extraction around incident time
