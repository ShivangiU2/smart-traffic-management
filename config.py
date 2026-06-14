"""
Configuration settings for the Smart Traffic Management System.
This file contains paths, target class IDs, model configurations,
and custom visualization styles for a premium user interface.
"""

import cv2

# ==========================================
# Model & Detection Configuration
# ==========================================
# YOLOv8 nano model for fast real-time inference
MODEL_NAME = "yolov8n.pt"

# Confidence and Intersection-Over-Union thresholds
DEFAULT_CONF_THRESHOLD = 0.3
DEFAULT_IOU_THRESHOLD = 0.45

# COCO Dataset class IDs for target vehicles:
# 2: car, 3: motorcycle, 5: bus, 7: truck
TARGET_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

# ==========================================
# Aesthetic & Visualization Settings
# ==========================================
# Curated, modern BGR colors (OpenCV format) for bounding boxes
CLASS_COLORS = {
    "car": (127, 255, 0),        # Spring Green
    "motorcycle": (255, 191, 0), # Bright Blue
    "bus": (0, 165, 255),        # Vibrant Orange
    "truck": (255, 0, 127),      # Deep Rose
}

# Default color for fallback/unrecognized classes
DEFAULT_COLOR = (255, 255, 255)

# Bounding box & text styles
BOX_THICKNESS = 2
TEXT_FONT = cv2.FONT_HERSHEY_DUPLEX
TEXT_SCALE = 0.5
TEXT_THICKNESS = 1

# Maximum window width for display scaling (to fit standard monitors)
MAX_DISPLAY_WIDTH = 1280

# Statistics HUD (Heads-Up Display) Settings
HUD_BG_COLOR = (20, 20, 20)      # Dark grey/black background
HUD_ALPHA = 0.75                 # Translucency level (0.0 to 1.0)
HUD_BORDER_COLOR = (127, 255, 0) # Spring Green border accent
HUD_TITLE_COLOR = (255, 255, 255) # White
HUD_LABEL_COLOR = (200, 200, 200) # Muted light grey
HUD_VALUE_COLOR = (0, 255, 255)  # Cyan value indicator
HUD_TOTAL_COLOR = (0, 255, 127)  # Vibrant green highlight for totals

# Key Mappings for Interactive Window
KEY_QUIT = ord('q')
KEY_PAUSE = ord(' ')       # Spacebar to pause/resume
KEY_CALIBRATE = ord('c')   # Press 'c' during video to calibrate

# Lane Calibration Storage
CALIBRATION_FILE = "lanes_config.json"

# Default Lane Polygons in normalized coordinates (0.0 to 1.0)
# A typical tapered 4-lane setup suitable for perspective highway views
DEFAULT_LANE_POLYGONS = {
    "Lane 1": [(0.05, 0.95), (0.28, 0.50), (0.42, 0.50), (0.28, 0.95)],
    "Lane 2": [(0.28, 0.95), (0.42, 0.50), (0.55, 0.50), (0.51, 0.95)],
    "Lane 3": [(0.51, 0.95), (0.55, 0.50), (0.68, 0.50), (0.74, 0.95)],
    "Lane 4": [(0.74, 0.95), (0.68, 0.50), (0.82, 0.50), (0.95, 0.95)]
}

# Unique BGR colors for drawing the 4 lanes on-screen
LANE_COLORS = [
    (255, 128, 0),    # Lane 1: Blue-Cyan
    (0, 255, 255),    # Lane 2: Yellow
    (255, 0, 255),    # Lane 3: Magenta
    (0, 255, 0)       # Lane 4: Green
]

# Density Classification Thresholds (number of vehicles in a lane)
LOW_DENSITY_THRESHOLD = 5       # < 5: Low
MEDIUM_DENSITY_THRESHOLD = 15   # 5 to 14: Medium, >= 15: High

# Colors representing density levels in the HUD
DENSITY_STYLES = {
    "Low": {
        "label": "Low",
        "color": (0, 255, 127),      # Light Green
    },
    "Medium": {
        "label": "Medium",
        "color": (0, 165, 255),     # Amber/Orange
    },
    "High": {
        "label": "High",
        "color": (0, 0, 255),       # Red
    }
}

# ==========================================
# Adaptive Signal Timing Configuration
# ==========================================
# Exposing timing variables in seconds
BASE_GREEN_TIME = 15.0      # Base green duration with 0 vehicles
VEHICLE_TIME_FACTOR = 3.0   # Added seconds per vehicle
MIN_GREEN_TIME = 10.0       # Minimum green duration
MAX_GREEN_TIME = 60.0       # Maximum green duration
YELLOW_DURATION = 4.0       # Standard yellow light transition duration
MAX_WAIT_TIME = 120.0       # Max wait time for starvation prevention

# Signal Event Logging
SIGNAL_LOG_FILE = "signal_events.csv"

# ==========================================
# GPS-Based Emergency Vehicle Priority
# ==========================================
# Keyboard simulation triggers
KEY_EMERGENCY = ord('e')   # Press 'e' to spawn an emergency vehicle
KEY_RESET = ord('r')       # Press 'r' to reset simulation and override

# Distance thresholds in meters
ALERT_DISTANCE = 500.0
PRIORITY_DISTANCE = 200.0

# Current intersection GPS coordinates and identifier
INTERSECTION_ID = "INT_001"
INTERSECTION_GPS = (37.774900, -122.419400) # (Latitude, Longitude)

# CSV Log file name
EMERGENCY_LOG_FILE = "emergency_events.csv"

# Predefined route maps: maps route labels to approach heading and lane index
EMERGENCY_ROUTES = {
    "North -> South": {"lane_index": 0, "start_heading": "North"},
    "South -> North": {"lane_index": 1, "start_heading": "South"},
    "East -> West": {"lane_index": 2, "start_heading": "East"},
    "West -> East": {"lane_index": 3, "start_heading": "West"}
}
