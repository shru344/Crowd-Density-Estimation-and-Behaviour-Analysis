# Real-Time Crowd Analytics & Crush Prediction System

This is an advanced, AI-powered desktop application for crowd density estimation, behavior analysis, and **Stampede/Crush Prediction**. It utilizes YOLOv8 for detection, Optical Flow for movement tracking, and a custom Physics Pressure Engine to calculate localized kinetic energy. The app is built with a high-performance, native PyQt6 Windows dashboard.

## Features
- **Native Desktop UI**: Built with PyQt6 for zero-lag, asynchronous multi-threaded video processing.
- **Crush Risk Engine**: Fuses spatial density (YOLO) with crowd velocity (Optical Flow) to calculate "Crowd Pressure" and warn of imminent stampede risks.
- **Glowing Pressure Map**: Real-time *Inferno* colormap overlay highlighting dangerous gridlock bottlenecks.
- **Hardware Monitoring**: Live tracking of CPU, RAM, and GPU (VRAM) utilization built right into the dashboard.
- **Automatic Fallback**: Out-of-the-box support for webcams, with automatic fallback to a local YouTube sample video if no camera is detected.
- **CSV Logging**: Automatically logs alerts (WARNING / CRITICAL) to `alerts_log.csv`.

## Project Structure
```text
/crowd_analysis
├── app.py                     # Main PyQt6 Desktop Application & Multi-threading Logic
├── detection/
│   └── yolo_detector.py       # YOLOv8 Person detection (Optimized for CPU)
├── heatmap/
│   └── generator.py           # Legacy standard Heatmap generation
├── behavior/
│   ├── optical_flow.py        # Optical Flow calculations (Magnitude & Variance)
│   └── pressure.py            # Physics Engine for Crowd Pressure & Crush Risk
├── alerts/
│   └── manager.py             # Alert logic and CSV logging
├── requirements.txt           # Python dependencies
└── README.md
```

## Setup Instructions

### 1. Prerequisites
You need Python 3.9+ installed on your system.

### 2. Environment Setup (Recommended)
It is highly recommended to use a virtual environment.
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Note: Upon first run, the Ultralytics YOLO library will automatically download the `yolov8n.pt` model file.)*

## How to Run

Simply launch the native desktop application by running:
```bash
python app.py
```

### Video Sources
By default, the application will attempt to open your primary webcam (`Source 0`). 
*   **Automatic Fallback:** If your webcam is disabled or disconnected, the app will automatically load `youtube_sample.mp4` so you can test the features immediately.
*   **Switching Sources:** Once the dashboard opens, you can click the **"Switch Camera"** button and enter an index (e.g., `1`), an RTSP URL, or a local file path (e.g., `street_crowd.mp4`).

## Testing the Features
1. Run `python app.py`.
2. Observe the live metric cards on the right (Crowd Count, Avg Velocity, Crush Risk, CPU/RAM stats).
3. Click **"Pressure Map: OFF"** to toggle the visual crush predictor. Watch as dense, fast-moving areas glow yellow/white!
4. The Alert state will automatically shift from NORMAL -> WARNING -> CRITICAL if the pressure exceeds safe thresholds. Historical events are saved in `alerts_log.csv`.
