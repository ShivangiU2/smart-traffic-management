"""
Lane Manager module for the Smart Traffic Management System.
Handles road segmentation into 4 lanes using polygon ROIs, loads/saves 
lane calibrations via JSON, assigns vehicles to lanes, and classifies traffic density.
"""

import os
import json
import cv2
import numpy as np
import config

class Lane:
    def __init__(self, name, polygon_normalized, color):
        """
        Represents a single traffic lane.
        
        Args:
            name (str): Lane identifier (e.g. "Lane 1").
            polygon_normalized (list): List of 4 normalized (x, y) tuples (values 0.0 to 1.0).
            color (tuple): BGR color code for drawing this lane.
        """
        self.name = name
        # A list of 4 points: [(x1,y1), (x2,y2), (x3,y3), (x4,y4)] in normalized space
        self.polygon_normalized = list(polygon_normalized)
        self.color = color
        
        # Absolute pixel coordinates calculated dynamically when frame size is known
        self.polygon_scaled = None
        
        # Lane-wise statistics
        self.current_vehicles = 0
        self.seen_vehicle_ids = set()  # Set of unique tracking IDs to prevent duplicates
        self.density = "Low"

    def scale_coordinates(self, width, height):
        """Scales the normalized coordinates to match the current frame size."""
        self.polygon_scaled = np.array([
            [int(pt[0] * width), int(pt[1] * height)] 
            for pt in self.polygon_normalized
        ], dtype=np.int32)

    def get_centroid(self):
        """Calculates the center of the lane polygon to place text labels."""
        if self.polygon_scaled is None:
            return (0, 0)
        M = cv2.moments(self.polygon_scaled)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
        else:
            # Fallback to mean coordinates if moment calculation fails
            cx = int(np.mean(self.polygon_scaled[:, 0]))
            cy = int(np.mean(self.polygon_scaled[:, 1]))
        return (cx, cy)


class LaneManager:
    def __init__(self, calibration_file=config.CALIBRATION_FILE):
        """Initializes the LaneManager and loads configurations."""
        self.calibration_file = calibration_file
        self.width = None
        self.height = None
        self.lanes = []
        self.load_lanes()

    def load_lanes(self):
        """Loads lane configurations from JSON, or falls back to default settings with robust validation."""
        polygons = config.DEFAULT_LANE_POLYGONS.copy()
        fallback_reason = None
        
        if os.path.exists(self.calibration_file):
            try:
                with open(self.calibration_file, 'r') as f:
                    loaded_polygons = json.load(f)
                    
                    # Validate JSON structure
                    if not isinstance(loaded_polygons, dict):
                        raise ValueError("Configuration file root must be a dictionary object.")
                    
                    # Verify we have the 4 required lanes
                    required_lanes = ["Lane 1", "Lane 2", "Lane 3", "Lane 4"]
                    for lane_name in required_lanes:
                        if lane_name not in loaded_polygons:
                            raise ValueError(f"Missing configuration mapping for '{lane_name}'.")
                        
                        poly = loaded_polygons[lane_name]
                        if not isinstance(poly, (list, tuple)) or len(poly) != 4:
                            raise ValueError(f"'{lane_name}' must be a polygon containing exactly 4 vertices.")
                        
                        for idx, pt in enumerate(poly):
                            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                                raise ValueError(f"Vertex {idx} of '{lane_name}' must be a coordinate list/tuple of size 2 (x, y).")
                            if not (0.0 <= pt[0] <= 1.0) or not (0.0 <= pt[1] <= 1.0):
                                raise ValueError(f"Vertex {idx} of '{lane_name}' ({pt}) coordinates must be normalized (0.0 - 1.0).")
                                
                    # All checks passed successfully
                    polygons = loaded_polygons
                    print(f"[*] Loaded calibrated lane coordinates from {self.calibration_file}")
            except (json.JSONDecodeError, ValueError) as e:
                fallback_reason = f"Invalid/Corrupted configuration layout: {e}"
            except Exception as e:
                fallback_reason = f"Read error: {e}"
                
            if fallback_reason:
                print(f"[-] Warning: {fallback_reason}. Reverting to default lane presets.")
        else:
            print(f"[*] No lane calibration file found. Initializing with default coordinates.")

        # Create Lane objects
        self.lanes = []
        for i, name in enumerate(["Lane 1", "Lane 2", "Lane 3", "Lane 4"]):
            poly = polygons[name]
            color = config.LANE_COLORS[i % len(config.LANE_COLORS)]
            poly_tuples = [tuple(pt) for pt in poly]
            self.lanes.append(Lane(name, poly_tuples, color))

    def save_lanes(self):
        """Saves current lane coordinates to JSON file in normalized format."""
        try:
            data = {lane.name: lane.polygon_normalized for lane in self.lanes}
            with open(self.calibration_file, 'w') as f:
                json.dump(data, f, indent=4)
            print(f"[*] Lane calibration successfully saved to {self.calibration_file}")
            return True
        except Exception as e:
            print(f"[-] Error saving lane configuration: {e}")
            return False

    def update_frame_dimensions(self, width, height):
        """Updates internal frame sizes and scales all lane polygons."""
        if self.width != width or self.height != height:
            self.width = width
            self.height = height
            for lane in self.lanes:
                lane.scale_coordinates(width, height)

    def reset_frame_counts(self):
        """Resets the live counts for the current frame."""
        for lane in self.lanes:
            lane.current_vehicles = 0

    def assign_vehicle_to_lane(self, cx, cy, track_id=None):
        """
        Determines which lane contains the vehicle center point (cx, cy).
        
        Args:
            cx (int): X-coordinate of vehicle center.
            cy (int): Y-coordinate of vehicle center.
            track_id (int, optional): Unique vehicle tracking ID.
            
        Returns:
            Lane: The lane object assigned, or None if outside all lanes.
        """
        if self.width is None or self.height is None:
            return None

        for lane in self.lanes:
            if lane.polygon_scaled is None:
                continue
            
            # Perform point-in-polygon test (>= 0 means inside or on boundary)
            result = cv2.pointPolygonTest(lane.polygon_scaled, (float(cx), float(cy)), False)
            if result >= 0:
                lane.current_vehicles += 1
                if track_id is not None:
                    lane.seen_vehicle_ids.add(track_id)
                return lane
                
        return None

    def update_densities(self):
        """Updates the traffic density classification for each lane."""
        for lane in self.lanes:
            count = lane.current_vehicles
            if count < config.LOW_DENSITY_THRESHOLD:
                lane.density = "Low"
            elif count < config.MEDIUM_DENSITY_THRESHOLD:
                lane.density = "Medium"
            else:
                lane.density = "High"
