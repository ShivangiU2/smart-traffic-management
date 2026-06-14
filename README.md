# Smart Traffic Management System (STMS)
**Real-Time Computer Vision & GPS-Based Adaptive Intersection Signal Control**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![YOLOv8](https://img.shields.io/badge/YOLO-v8-green.svg)](https://github.com/ultralytics/ultralytics)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-orange.svg)](https://opencv.org/)

The **Smart Traffic Management System (STMS)** is an end-to-end intelligent transportation solution designed to minimize gridlock and prioritize emergency responses at urban road intersections. 

---

## 1. System Architecture

```text
                               +-----------------------------+
                               |    CCTV / Video Input       |
                               +--------------+--------------+
                                              |
                                              v
                               +-----------------------------+
                               |     YOLOv8 Detector         |
                               | (Vehicle Detection & Track) |
                               +--------------+--------------+
                                              |
                                              v
                               +-----------------------------+
                               |      Lane Manager           |
                               | (Point-in-Polygon Mapping)  |
                               +-------+--------------+------+
                                       |              |
                +----------------------+              +---------------------+
                |                                                           |
                v                                                           v
  +---------------------------+                               +---------------------------+
  |  Signal Control Engine    |                               | Emergency GPS Simulator   |
  |  - Adaptive Timing        | <============================ |  - Haversine Calculations |
  |  - Starvation Prevention  |     Priority Override         |  - State Manager          |
  +-------------+-------------+                               +-------------+-------------+
                |                                                           |
                v                                                           v
  +---------------------------+                               +---------------------------+
  |    CSV Event Logger       |                               |      Industrial HUD       |
  |   (signal_events.csv)     |                               | (Dashboard Visual Overlays|
  +---------------------------+                               +---------------------------+
```

---

## 2. Key Features

- **Real-Time Detection & Multi-Object Tracking**: Utilizes **YOLOv8** to count and track Cars, Buses, Trucks, and Motorcycles.
- **Interactive Lane Calibration**: Allows lanes to be adjusted interactively using drag-and-drop handles. Lane configurations are automatically saved and loaded from `lanes_config.json`.
- **Dynamic Signal Timing**: Calculates Green Light phase durations on-the-fly based on queuing vehicle volumes.
- **Starvation Prevention**: A scheduler overrides round-robin sequences if a lane waits longer than `MAX_WAIT_TIME`.
- **Emergency Priority Overrides**: Simulates GPS-enabled emergency vehicles and triggers immediate Green Corridors for priority lanes when they approach within 200 meters.
- **Dual CSV Auditing Logs**: Logs traffic signal switches and priority overrides.
- **Premium Multi-Panel Dashboard HUD**: Visualizes statistics, lane details, signal countdowns, emergency statuses, and system diagnostics in real-time.

---

## 3. Directory Layout

```text
smart traffic management/
├── config.py             # Configuration parameters, thresholds, and styles
├── detector.py           # YOLOv8 object detector wrapper
├── lane_manager.py       # Spatial lane polygon ROIs and densities
├── emergency_vehicle_manager.py # Simulated emergency routes and GPS coordinates
├── signal_controller.py   # Adaptive signals state machine and overrides
├── signal_event_logger.py # Signal and emergency transition CSV writers
├── main.py               # Main execution script and UI dashboard builder
├── requirements.txt      # Required packages list
├── README.md             # This file
├── PROJECT_SUMMARY.md    # Portfolio summary for resumes/interviews
└── PROJECT_REPORT.md     # Detailed engineering and algorithm report
```

---

## 4. Installation & Setup

### Prerequisites
- Python 3.8 or higher.
- Standard webcam or sample video stream files.

### 1. Create a Virtual Environment
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 5. Usage Guide

### Basic Run
Run the application by passing your traffic video stream path:
```bash
python main.py --input "path/to/traffic_video.mp4"
```

### Run Calibration Direct
To calibrate the lane boundary polygons before playing the video:
```bash
python main.py --input "path/to/traffic_video.mp4" --calibrate
```

### Custom Threshold Override
```bash
python main.py --input "path/to/traffic_video.mp4" --confidence 0.45
```

---

## 6. Interactive Shortcut Keys

During simulation, the following shortcuts can be pressed:
- **`Spacebar`**: Pause / Resume video stream playback (pauses all signal and emergency timers).
- **`C`**: Open **Lane Calibration Mode** to adjust vertices using mouse drags (Press **`S`** to Save, **`Esc`** to cancel).
- **`E`**: Spawn a simulated GPS-enabled emergency vehicle heading towards the intersection.
- **`R`**: Force reset the override state to clear emergency vehicles.
- **`P`**: Capture a high-quality screen screenshot of the live dashboard and save it as a PNG file.
- **`Q`**: Quit the application and output a final traffic statistics summary in the terminal.

---

## 7. CSV Event Auditing Logs

The system automatically initializes and appends events to two CSV log files:
1. **`signal_events.csv`**: Logs standard signal swaps.
   - Columns: `Timestamp, Previous Lane, New Lane, Vehicle Count, Calculated Green Time`
2. **`emergency_events.csv`**: Logs priority overrides.
   - Columns: `Timestamp, Vehicle ID, Route, Assigned Lane, Distance (m), State Change, Signal Override Duration (s)`

---

## 8. Future Scope
- **Reinforcement Learning Scheduler**: Replacing linear heuristic formulas with neural networks that learn signal patterns.
- **Multi-Intersection Green Corridors**: Synchronizing multiple intersections consecutively to clear paths ahead of emergency vehicles.
- **Physical LED Controller Support**: Connecting the controller's logic to physical LED signal lights using Raspberry Pi GPIO pins.
