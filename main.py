"""
Main execution script for the Smart Traffic Management System (Module 5).
Processes a video stream, performs real-time vehicle detection/tracking with YOLOv8,
maps vehicles to configurable lane ROIs, calculates traffic densities, and
manages adaptive traffic signals with GPS emergency vehicle overrides.
Features a premium industrial-grade multi-panel dashboard UI, screenshot capture,
and robust diagnostics.
"""

import argparse
import os
import time
import cv2
import numpy as np

import config
from detector import VehicleDetector
from lane_manager import LaneManager
from signal_controller import TrafficSignalController, SignalState
from signal_event_logger import SignalEventLogger
from emergency_vehicle_manager import EmergencyVehicleManager

def parse_arguments():
    """Parses command-line arguments for the application."""
    parser = argparse.ArgumentParser(
        description="Smart Traffic Management System - Module 5 (Polishing & Integration)"
    )
    parser.add_argument(
        "-i", "--input",
        type=str,
        required=True,
        help="Path to the input video file (e.g. traffic.mp4)"
    )
    parser.add_argument(
        "-c", "--confidence",
        type=float,
        default=config.DEFAULT_CONF_THRESHOLD,
        help=f"Confidence threshold for detection (default: {config.DEFAULT_CONF_THRESHOLD})"
    )
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="Disable vehicle tracking (only run per-frame detection)"
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Start directly in Lane Calibration Mode before processing video"
    )
    return parser.parse_args()

def resize_frame(frame, max_width=config.MAX_DISPLAY_WIDTH):
    """Resizes the frame to fit screen resolution while keeping aspect ratio."""
    height, width = frame.shape[:2]
    if width > max_width:
        scale = max_width / width
        new_width = max_width
        new_height = int(height * scale)
        return cv2.resize(frame, (new_width, new_height)), scale
    return frame, 1.0

def draw_labeled_box(frame, bbox, label, color):
    """
    Draws a premium styled bounding box with an opaque label tag above it.
    Ensures no overlap with the bounding box borders.
    """
    x1, y1, x2, y2 = bbox
    
    # Draw primary bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, config.BOX_THICKNESS)
    
    # Determine size of the label text for the tag background
    (text_w, text_h), baseline = cv2.getTextSize(
        label, config.TEXT_FONT, config.TEXT_SCALE, config.TEXT_THICKNESS
    )
    
    padding = 4
    tag_height = text_h + padding * 2
    
    if y1 - tag_height >= 0:
        tag_y1 = y1 - tag_height - 1
        tag_y2 = y1 - 1
        text_y = tag_y2 - padding
    else:
        tag_y1 = y1 + 1
        tag_y2 = y1 + tag_height + 1
        text_y = tag_y2 - padding
        
    tag_x2 = min(x1 + text_w + 8, frame.shape[1])
    
    # Draw solid tag background
    cv2.rectangle(frame, (x1, tag_y1), (tag_x2, tag_y2), color, -1)
    
    # Draw label text inside the tag
    cv2.putText(
        frame, label, (x1 + 4, text_y),
        config.TEXT_FONT, config.TEXT_SCALE, (255, 255, 255),
        config.TEXT_THICKNESS, cv2.LINE_AA
    )

def pluralize(cls_name):
    """Returns plural form of the class name, handling exceptions like 'bus'."""
    if cls_name.lower() == "bus":
        return "Buses"
    return cls_name.capitalize() + "s"

def draw_fps(frame, fps_value):
    """Draws a premium styled FPS counter in the top-right corner."""
    hud_x2 = frame.shape[1] - 20
    hud_x1 = hud_x2 - 120
    hud_y1 = 20
    hud_y2 = 55

    # Draw translucent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (hud_x1, hud_y1), (hud_x2, hud_y2), config.HUD_BG_COLOR, -1)
    cv2.addWeighted(overlay, config.HUD_ALPHA, frame, 1.0 - config.HUD_ALPHA, 0, frame)

    # Draw green left indicator line
    cv2.rectangle(frame, (hud_x1, hud_y1), (hud_x1 + 4, hud_y2), config.HUD_BORDER_COLOR, -1)

    # Draw FPS text
    fps_text = f"FPS: {fps_value:.1f}"
    cv2.putText(
        frame, fps_text, (hud_x1 + 15, hud_y1 + 22),
        config.TEXT_FONT, 0.45, config.HUD_TITLE_COLOR, 1, cv2.LINE_AA
    )

def draw_panel_background(frame, x1, y1, x2, y2, title, accent_color=config.HUD_BORDER_COLOR):
    """Draws a premium styled dashboard card container with a title and border accent."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), config.HUD_BG_COLOR, -1)
    cv2.addWeighted(overlay, config.HUD_ALPHA, frame, 1.0 - config.HUD_ALPHA, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x1 + 5, y2), accent_color, -1)
    
    # Title
    cv2.putText(
        frame, title, (x1 + 15, y1 + 22),
        config.TEXT_FONT, 0.42, config.HUD_TITLE_COLOR, 1, cv2.LINE_AA
    )
    cv2.line(frame, (x1 + 12, y1 + 30), (x2 - 12, y1 + 30), (80, 80, 80), 1)

def draw_vehicle_stats_panel(frame, current_counts, cumulative_counts, use_tracking):
    """Draws a premium dashboard card showing classified vehicle statistics."""
    draw_panel_background(frame, 20, 20, 380, 220, "VEHICLE CLASSIFICATION")
    
    header_y = 70
    cv2.putText(frame, "VEHICLE TYPE", (40, header_y), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    cv2.putText(frame, "LIVE", (190, header_y), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    cv2.putText(frame, "CUMULATIVE", (255, header_y), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    
    classes_list = list(config.TARGET_CLASSES.values())
    y_offset = header_y + 20
    row_gap = 18
    total_curr = 0
    total_cum = 0
    
    for cls in classes_list:
        curr = current_counts.get(cls, 0)
        total_curr += curr
        cum = cumulative_counts.get(cls, 0) if (use_tracking and cumulative_counts) else 0
        total_cum += cum
        cum_str = f"{cum}" if use_tracking else "N/A"
        
        cv2.putText(frame, pluralize(cls), (40, y_offset), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
        cv2.putText(frame, f"{curr}", (195, y_offset), config.TEXT_FONT, 0.4, config.HUD_VALUE_COLOR, 1, cv2.LINE_AA)
        cv2.putText(frame, cum_str, (280, y_offset), config.TEXT_FONT, 0.4, config.HUD_VALUE_COLOR, 1, cv2.LINE_AA)
        y_offset += row_gap
        
    # Total Row
    cv2.line(frame, (35, y_offset - 8), (365, y_offset - 8), (60, 60, 60), 1)
    cv2.putText(frame, "TOTAL VEHICLES", (40, y_offset + 5), config.TEXT_FONT, 0.4, config.HUD_TOTAL_COLOR, 2, cv2.LINE_AA)
    cv2.putText(frame, f"{total_curr}", (195, y_offset + 5), config.TEXT_FONT, 0.4, config.HUD_TOTAL_COLOR, 2, cv2.LINE_AA)
    cum_total_str = f"{total_cum}" if use_tracking else "N/A"
    cv2.putText(frame, cum_total_str, (280, y_offset + 5), config.TEXT_FONT, 0.4, config.HUD_TOTAL_COLOR, 2, cv2.LINE_AA)

def draw_lane_stats_panel(frame, lane_manager, use_tracking):
    """Draws a premium dashboard card showing active traffic lanes volumes and densities."""
    draw_panel_background(frame, 20, 230, 380, 420, "LANE DENSITY ESTIMATES")
    
    header_y = 275
    cv2.putText(frame, "LANE", (40, header_y), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    cv2.putText(frame, "LIVE", (130, header_y), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    cv2.putText(frame, "TOTAL", (195, header_y), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    cv2.putText(frame, "DENSITY STATE", (260, header_y), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    
    y_offset = header_y + 20
    row_gap = 18
    for lane in lane_manager.lanes:
        live = lane.current_vehicles
        cum = len(lane.seen_vehicle_ids) if use_tracking else 0
        cum_str = f"{cum}" if use_tracking else "N/A"
        density = lane.density
        density_style = config.DENSITY_STYLES.get(density, {"label": density, "color": (255, 255, 255)})
        
        cv2.putText(frame, lane.name, (40, y_offset), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
        cv2.putText(frame, f"{live}", (135, y_offset), config.TEXT_FONT, 0.4, config.HUD_VALUE_COLOR, 1, cv2.LINE_AA)
        cv2.putText(frame, cum_str, (205, y_offset), config.TEXT_FONT, 0.4, config.HUD_VALUE_COLOR, 1, cv2.LINE_AA)
        cv2.putText(frame, density_style["label"], (260, y_offset), config.TEXT_FONT, 0.4, density_style["color"], 2, cv2.LINE_AA)
        y_offset += row_gap

def draw_system_status_panel(frame, use_tracking, signal_controller, emergency_manager):
    """Draws a System diagnostics panel showing the status of each system module."""
    draw_panel_background(frame, 20, 430, 380, 550, "SYSTEM DIAGNOSTICS STATUS")
    
    y_offset = 475
    row_gap = 16
    
    status_det = ("ACTIVE", (0, 255, 0))
    status_track = ("ACTIVE", (0, 255, 0)) if use_tracking else ("INACTIVE", (0, 0, 255))
    
    if signal_controller.is_override_active:
        status_sig = ("PRIORITY OVERRIDE", (0, 0, 255))
    else:
        status_sig = ("ADAPTIVE CYCLE", (0, 255, 0))
        
    if emergency_manager.active_vehicle is not None:
        status_emg = ("SIMULATION RUNNING", (0, 165, 255))
    else:
        status_emg = ("READY / STBY", (0, 255, 0))
        
    label_x = 40
    val_x = 210
    
    cv2.putText(frame, "DETECTION STATUS:", (label_x, y_offset), config.TEXT_FONT, 0.38, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    cv2.putText(frame, status_det[0], (val_x, y_offset), config.TEXT_FONT, 0.4, status_det[1], 2, cv2.LINE_AA)
    
    cv2.putText(frame, "TRACKING STATUS:", (label_x, y_offset + row_gap), config.TEXT_FONT, 0.38, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    cv2.putText(frame, status_track[0], (val_x, y_offset + row_gap), config.TEXT_FONT, 0.4, status_track[1], 2, cv2.LINE_AA)
    
    cv2.putText(frame, "SIGNAL CONTROLLER:", (label_x, y_offset + row_gap * 2), config.TEXT_FONT, 0.38, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    cv2.putText(frame, status_sig[0], (val_x, y_offset + row_gap * 2), config.TEXT_FONT, 0.4, status_sig[1], 2, cv2.LINE_AA)
    
    cv2.putText(frame, "EMERGENCY MODULE:", (label_x, y_offset + row_gap * 3), config.TEXT_FONT, 0.38, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    cv2.putText(frame, status_emg[0], (val_x, y_offset + row_gap * 3), config.TEXT_FONT, 0.4, status_emg[1], 2, cv2.LINE_AA)

def draw_traffic_light(frame, center_x, center_y, state):
    """
    Draws a virtual 3-light traffic signal housing on the frame.
    """
    w, h = 16, 46
    x1, y1 = center_x - w // 2, center_y - h // 2
    x2, y2 = center_x + w // 2, center_y + h // 2
    
    cv2.rectangle(frame, (x1, y1), (x2, y2), (30, 30, 30), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 80, 80), 1)
    
    r = 4
    red_pos = (center_x, center_y - 13)
    yellow_pos = (center_x, center_y)
    green_pos = (center_x, center_y + 13)
    
    red_color = (0, 0, 255) if state == SignalState.RED else (0, 0, 60)
    yellow_color = (0, 255, 255) if state == SignalState.YELLOW else (0, 60, 60)
    green_color = (0, 255, 0) if state == SignalState.GREEN else (0, 60, 0)
    
    cv2.circle(frame, red_pos, r, red_color, -1, cv2.LINE_AA)
    cv2.circle(frame, yellow_pos, r, yellow_color, -1, cv2.LINE_AA)
    cv2.circle(frame, green_pos, r, green_color, -1, cv2.LINE_AA)

def draw_signal_controller_panel(frame, signal_controller, logger):
    """Draws a premium dashboard card showing adaptive traffic signals control data."""
    hud_x2 = frame.shape[1] - 20
    hud_x1 = hud_x2 - 280
    hud_y1 = 75
    hud_y2 = 305
    
    state = signal_controller.state
    if state == SignalState.GREEN:
        border_color = (0, 255, 0)
        state_label = "GREEN"
    elif state == SignalState.YELLOW:
        border_color = (0, 255, 255)
        state_label = "YELLOW"
    else:
        border_color = (0, 0, 255)
        state_label = "RED"
        
    draw_panel_background(frame, hud_x1, hud_y1, hud_x2, hud_y2, "SIGNAL CONTROLLER", accent_color=border_color)
    
    active_lane = signal_controller.lane_manager.lanes[signal_controller.active_lane_idx].name
    timer_str = "OVERRIDE HOLD" if signal_controller.is_override_active else f"{signal_controller.time_remaining:.1f}s remaining"
    next_lane = signal_controller.get_next_lane_name()
    
    label_x = hud_x1 + 18
    val_x = hud_x1 + 120
    y_start = hud_y1 + 50
    row_gap = 18
    
    cv2.putText(frame, "ACTIVE LANE:", (label_x, y_start), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    cv2.putText(frame, active_lane, (val_x, y_start), config.TEXT_FONT, 0.45, config.HUD_TITLE_COLOR, 2, cv2.LINE_AA)
    
    cv2.putText(frame, "STATE:", (label_x, y_start + row_gap), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    cv2.putText(frame, state_label, (val_x, y_start + row_gap), config.TEXT_FONT, 0.45, border_color, 2, cv2.LINE_AA)
    
    cv2.putText(frame, "TIMER:", (label_x, y_start + row_gap * 2), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    cv2.putText(frame, timer_str, (val_x, y_start + row_gap * 2), config.TEXT_FONT, 0.45, config.HUD_VALUE_COLOR, 1, cv2.LINE_AA)
    
    cv2.putText(frame, "NEXT LANE:", (label_x, y_start + row_gap * 3), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    cv2.putText(frame, next_lane, (val_x, y_start + row_gap * 3), config.TEXT_FONT, 0.45, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    
    cv2.line(frame, (hud_x1 + 15, int(y_start + row_gap * 3.5)), (hud_x2 - 15, int(y_start + row_gap * 3.5)), (80, 80, 80), 1)
    
    avg_wait = signal_controller.get_average_wait_time()
    cv2.putText(frame, f"Avg Wait: {avg_wait:.1f}s", (label_x, int(y_start + row_gap * 4.4)), config.TEXT_FONT, 0.38, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    cv2.putText(frame, f"Switches: {signal_controller.switch_count}  |  Cycle: {signal_controller.cycle_duration:.1f}s", (label_x, int(y_start + row_gap * 4.4 + 14)), config.TEXT_FONT, 0.38, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    
    cv2.line(frame, (hud_x1 + 15, int(y_start + row_gap * 4.4 + 23)), (hud_x2 - 15, int(y_start + row_gap * 4.4 + 23)), (80, 80, 80), 1)
    
    log_y = int(y_start + row_gap * 4.4 + 34)
    cv2.putText(frame, "LOG:", (label_x, log_y), config.TEXT_FONT, 0.35, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    cv2.putText(frame, logger.latest_event_str, (hud_x1 + 55, log_y), config.TEXT_FONT, 0.35, config.HUD_VALUE_COLOR, 1, cv2.LINE_AA)

def draw_emergency_status_panel(frame, emergency_manager, frame_tick):
    """Draws a premium dashboard card showing emergency corridor coordinates/distance and overrides."""
    hud_x2 = frame.shape[1] - 20
    hud_x1 = hud_x2 - 280
    hud_y1 = 315
    hud_y2 = 475
    
    vehicle = emergency_manager.active_vehicle
    if vehicle is not None:
        if vehicle.state == "PRIORITY":
            border_color = (0, 0, 255) if (frame_tick // 6) % 2 == 0 else (255, 0, 0)
        elif vehicle.state == "ALERT":
            border_color = (0, 165, 255)
        elif vehicle.state == "NORMAL":
            border_color = (0, 255, 127)
        else:
            border_color = (100, 100, 100)
    else:
        border_color = (50, 50, 50)
        
    draw_panel_background(frame, hud_x1, hud_y1, hud_x2, hud_y2, "EMERGENCY VEHICLE STATUS", accent_color=border_color)
    
    label_x = hud_x1 + 18
    val_x = hud_x1 + 120
    y_start = hud_y1 + 50
    row_gap = 18
    
    if vehicle is not None:
        if vehicle.state == "PRIORITY":
            state_color = (0, 0, 255)
            state_text = "PRIORITY OVERRIDE"
        elif vehicle.state == "ALERT":
            state_color = (0, 165, 255)
            state_text = "ALERT APPROACH"
        elif vehicle.state == "NORMAL":
            state_color = (0, 255, 127)
            state_text = "NORMAL EN-ROUTE"
        else:
            state_color = (100, 100, 100)
            state_text = "CLEARED PASS"
            
        lane_name = emergency_manager.lane_manager.lanes[vehicle.current_lane].name
        
        cv2.putText(frame, "VEHICLE ID:", (label_x, y_start), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
        cv2.putText(frame, vehicle.vehicle_id, (val_x, y_start), config.TEXT_FONT, 0.45, config.HUD_TITLE_COLOR, 2, cv2.LINE_AA)
        
        cv2.putText(frame, "ROUTE:", (label_x, y_start + row_gap), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
        cv2.putText(frame, vehicle.assigned_route, (val_x, y_start + row_gap), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
        
        cv2.putText(frame, "DISTANCE:", (label_x, y_start + row_gap * 2), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
        cv2.putText(frame, f"{vehicle.distance:.1f} m", (val_x, y_start + row_gap * 2), config.TEXT_FONT, 0.45, config.HUD_VALUE_COLOR, 1, cv2.LINE_AA)
        
        cv2.putText(frame, "LANE:", (label_x, y_start + row_gap * 3), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
        cv2.putText(frame, lane_name, (val_x, y_start + row_gap * 3), config.TEXT_FONT, 0.45, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
        
        cv2.putText(frame, "STATE:", (label_x, y_start + row_gap * 4), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
        cv2.putText(frame, state_text, (val_x, y_start + row_gap * 4), config.TEXT_FONT, 0.45, state_color, 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "NO EMERGENCY SIMULATION", (hud_x1 + 18, hud_y1 + 55), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
        cv2.putText(frame, "Press [E] to spawn simulator", (hud_x1 + 18, hud_y1 + 80), config.TEXT_FONT, 0.35, (130, 130, 130), 1, cv2.LINE_AA)
        cv2.putText(frame, "Press [R] to force reset override", (hud_x1 + 18, hud_y1 + 100), config.TEXT_FONT, 0.35, (130, 130, 130), 1, cv2.LINE_AA)

def draw_system_analytics_panel(frame, lane_manager, signal_controller):
    """Draws a premium dashboard card showing calculated system analytics and metrics."""
    hud_x2 = frame.shape[1] - 20
    hud_x1 = hud_x2 - 280
    hud_y1 = 485
    hud_y2 = 615
    
    draw_panel_background(frame, hud_x1, hud_y1, hud_x2, hud_y2, "SYSTEM ANALYTICS")
    
    lane_vehicles = [lane.current_vehicles for lane in lane_manager.lanes]
    avg_load = sum(lane_vehicles) / len(lane_vehicles) if lane_vehicles else 0.0
    peak_load = max(lane_vehicles) if lane_vehicles else 0
    
    avg_wait = signal_controller.get_average_wait_time()
    efficiency = max(40.0, min(99.5, 100.0 - avg_wait * 0.4)) if avg_wait > 0 else 95.0
    
    label_x = hud_x1 + 18
    val_x = hud_x1 + 150
    y_start = hud_y1 + 50
    row_gap = 18
    
    cv2.putText(frame, "AVG LANE LOAD:", (label_x, y_start), config.TEXT_FONT, 0.38, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    cv2.putText(frame, f"{avg_load:.1f} vehicles", (val_x, y_start), config.TEXT_FONT, 0.4, config.HUD_VALUE_COLOR, 1, cv2.LINE_AA)
    
    cv2.putText(frame, "PEAK LANE LOAD:", (label_x, y_start + row_gap), config.TEXT_FONT, 0.38, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    cv2.putText(frame, f"{peak_load} vehicles", (val_x, y_start + row_gap), config.TEXT_FONT, 0.4, config.HUD_VALUE_COLOR, 1, cv2.LINE_AA)
    
    cv2.putText(frame, "EFFICIENCY INDEX:", (label_x, y_start + row_gap * 2), config.TEXT_FONT, 0.38, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    cv2.putText(frame, f"{efficiency:.1f}%", (val_x, y_start + row_gap * 2), config.TEXT_FONT, 0.4, (0, 255, 0), 2, cv2.LINE_AA)
    
    cv2.putText(frame, "ACTIVE LOGS SAVED:", (label_x, y_start + row_gap * 3), config.TEXT_FONT, 0.38, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)
    cv2.putText(frame, "2 (CSV Files)", (val_x, y_start + row_gap * 3), config.TEXT_FONT, 0.4, config.HUD_LABEL_COLOR, 1, cv2.LINE_AA)

def draw_control_bar(frame):
    """Draws a unified bottom bar containing system control shortcut instructions."""
    h, w = frame.shape[:2]
    bar_h = 30
    
    # Semi-transparent dark background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    
    cv2.line(frame, (0, h - bar_h), (w, h - bar_h), (50, 50, 50), 1)
    
    help_text = "SHORTCUTS: [Space] Pause/Resume | [C] Calibrate Lanes | [E] Spawn Emergency | [R] Reset Simulation | [P] Capture Screenshot | [Q] Exit"
    cv2.putText(
        frame, help_text, (20, h - 10),
        config.TEXT_FONT, 0.35, (200, 200, 200), 1, cv2.LINE_AA
    )

def print_startup_banner():
    """Prints the startup information banner to the console."""
    banner = """
============================================================
*         SMART TRAFFIC MANAGEMENT SYSTEM (STMS)           *
*                      Version 1.0                         *
============================================================
[*] Initializing all system components...
[*] Detection, Tracking, and Spatial Analysis Ready.
[*] Adaptive Traffic Signal Engine Ready.
[*] GPS Emergency Corridor Simulation Ready.
============================================================
"""
    print(banner)

def run_calibration(cap, lane_manager, window_name, current_frame=None):
    """
    Runs the interactive mouse-driven lane calibration.
    Allows user to drag lane polygon vertices on-screen.
    """
    print("[*] Entering Lane Calibration Mode. Drag vertices with mouse.")
    
    # Read a frame to calibrate on if none is provided
    if current_frame is None:
        pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
        ret, frame = cap.read()
        if not ret:
            print("[-] Error: Could not read frame for calibration.")
            return
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
    else:
        frame = current_frame.copy()
        
    display_frame, scale = resize_frame(frame)
    h, w = display_frame.shape[:2]
    lane_manager.update_frame_dimensions(w, h)
    
    selected_lane_idx = None
    selected_point_idx = None
    is_dragging = False
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal selected_lane_idx, selected_point_idx, is_dragging
        
        if event == cv2.EVENT_LBUTTONDOWN:
            min_dist = 15
            for l_idx, lane in enumerate(lane_manager.lanes):
                if lane.polygon_scaled is None:
                    continue
                for p_idx, pt in enumerate(lane.polygon_scaled):
                    dist = np.hypot(x - pt[0], y - pt[1])
                    if dist < min_dist:
                        min_dist = dist
                        selected_lane_idx = l_idx
                        selected_point_idx = p_idx
                        is_dragging = True
                        
        elif event == cv2.EVENT_MOUSEMOVE:
            if is_dragging and selected_lane_idx is not None and selected_point_idx is not None:
                x_clamped = max(0, min(x, w - 1))
                y_clamped = max(0, min(y, h - 1))
                
                lane = lane_manager.lanes[selected_lane_idx]
                lane.polygon_normalized[selected_point_idx] = (x_clamped / w, y_clamped / h)
                lane.scale_coordinates(w, h)
                
        elif event == cv2.EVENT_LBUTTONUP:
            is_dragging = False
            selected_lane_idx = None
            selected_point_idx = None
            
    cv2.setMouseCallback(window_name, mouse_callback)
    
    while True:
        draw_img = display_frame.copy()
        overlay = draw_img.copy()
        
        for lane in lane_manager.lanes:
            if lane.polygon_scaled is not None:
                cv2.fillPoly(overlay, [lane.polygon_scaled], lane.color)
        cv2.addWeighted(overlay, 0.15, draw_img, 0.85, 0, draw_img)
        
        for lane in lane_manager.lanes:
            if lane.polygon_scaled is not None:
                cv2.polylines(draw_img, [lane.polygon_scaled], True, lane.color, 2, cv2.LINE_AA)
                cx, cy = lane.get_centroid()
                cv2.putText(
                    draw_img, lane.name, (cx - 20, cy),
                    config.TEXT_FONT, 0.5, (255, 255, 255), 2, cv2.LINE_AA
                )
                for pt in lane.polygon_scaled:
                    cv2.circle(draw_img, tuple(pt), 6, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(draw_img, tuple(pt), 6, (0, 0, 0), 1, cv2.LINE_AA)
                    
        cv2.rectangle(draw_img, (10, 10), (450, 85), (20, 20, 20), -1)
        cv2.rectangle(draw_img, (10, 10), (450, 85), config.HUD_BORDER_COLOR, 1)
        cv2.putText(
            draw_img, "LANE CALIBRATION MODE", (20, 30),
            config.TEXT_FONT, 0.55, config.HUD_BORDER_COLOR, 2, cv2.LINE_AA
        )
        cv2.putText(
            draw_img, "- Drag handles (circles) to modify lanes.", (20, 50),
            config.TEXT_FONT, 0.40, (200, 200, 200), 1, cv2.LINE_AA
        )
        cv2.putText(
            draw_img, "- Press [S] to Save  |  Press [Esc] to Discard.", (20, 70),
            config.TEXT_FONT, 0.40, (200, 200, 200), 1, cv2.LINE_AA
        )
        
        cv2.imshow(window_name, draw_img)
        key = cv2.waitKey(20) & 0xFF
        
        if key == ord('s') or key == 13:
            lane_manager.save_lanes()
            print("[*] Lane calibration saved.")
            break
        elif key == 27:
            print("[*] Calibration changes discarded. Reloading previous coordinates.")
            lane_manager.load_lanes()
            break
            
    cv2.setMouseCallback(window_name, lambda *args: None)

def main():
    print_startup_banner()
    args = parse_arguments()
    
    # 1. Validate Input Video File Path
    video_path = args.input
    if not os.path.exists(video_path):
        print(f"\n[-] ERROR: Input video file not found at path: {video_path}")
        print("[*] Please provide a valid traffic video path using --input argument.\n")
        return

    # 2. Initialize Video Stream
    print(f"[*] Opening video file: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("[-] ERROR: OpenCV could not open video file.")
        return
        
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[*] Video Details: {width}x{height} @ {fps} FPS, Total Frames: {total_frames}")

    # Compute step time delta (dt) based on video frame rate
    dt = 1.0 / fps if fps > 0 else 1.0 / 30.0

    # 3. Initialize Vehicle Detector with graceful troubleshooting error handling
    try:
        detector = VehicleDetector()
    except Exception as e:
        print("\n" + "="*60)
        print("[-] ERROR: Failed to initialize YOLOv8 Vehicle Detector!")
        print(f"[-] Details: {e}")
        print("="*60)
        print("[*] Troubleshooting Guide:")
        print("  1. Verify you have installed the required dependencies ('pip install ultralytics').")
        print("  2. Ensure you have an active internet connection to download the YOLOv8 weight file.")
        print("  3. Check that the weight file path (e.g. 'yolov8n.pt') is correct and writeable.")
        print("="*60 + "\n")
        cap.release()
        return

    # 4. Initialize Lane Manager
    lane_manager = LaneManager()

    # 5. Initialize Logging, Control, and Emergency Simulation Systems
    event_logger = SignalEventLogger()
    signal_controller = TrafficSignalController(lane_manager, event_logger)
    emergency_manager = EmergencyVehicleManager(event_logger)

    # 6. Initialize Window
    window_name = "Smart Traffic Management System"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    # 7. Read first frame to initialize resolution scaling
    ret, first_frame = cap.read()
    if not ret:
        print("[-] Error: Could not read first frame from video.")
        cap.release()
        cv2.destroyAllWindows()
        return
        
    # Get displays resolution scaled dimensions
    display_frame, scale = resize_frame(first_frame)
    disp_h, disp_w = display_frame.shape[:2]
    lane_manager.update_frame_dimensions(disp_w, disp_h)
    
    # Reset stream back to frame 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Check for direct calibration launch
    if args.calibrate:
        run_calibration(cap, lane_manager, window_name, current_frame=first_frame)

    use_tracking = not args.no_track
    
    # Tracking registers
    seen_vehicles = {
        "car": set(),
        "motorcycle": set(),
        "bus": set(),
        "truck": set()
    }
    
    final_counts = {
        "car": 0,
        "motorcycle": 0,
        "bus": 0,
        "truck": 0
    }
    
    is_paused = False
    fps_ema = 0.0
    prev_time = time.time()
    frame_tick = 0
    
    # 8. Main Processing Loop
    while cap.isOpened():
        if not is_paused:
            ret, frame = cap.read()
            if not ret:
                print("[*] End of video file reached.")
                break
                
            frame_tick += 1
            
            # Resize frame for standard screens
            display_frame, scale = resize_frame(frame)
            
            # Reset current stats
            current_counts = {cls: 0 for cls in seen_vehicles}
            lane_manager.reset_frame_counts()
            
            # Detect vehicles
            detections = detector.process_frame(
                display_frame,
                use_tracking=use_tracking,
                conf_threshold=args.confidence
            )
            
            # Process detections
            for det in detections:
                bbox = det["bbox"]
                cls_name = det["class_name"]
                conf = det["confidence"]
                track_id = det["track_id"]
                
                # Increment vehicle class count
                if cls_name in current_counts:
                    current_counts[cls_name] += 1
                
                if use_tracking and track_id is not None:
                    seen_vehicles[cls_name].add(track_id)
                
                # Calculate bounding box center point
                cx = int((bbox[0] + bbox[2]) / 2)
                cy = int((bbox[1] + bbox[3]) / 2)
                
                # Assign vehicle to lane
                assigned_lane = lane_manager.assign_vehicle_to_lane(cx, cy, track_id=track_id)
                
                # Bounding box color based on class
                box_color = config.CLASS_COLORS.get(cls_name, config.DEFAULT_COLOR)
                
                # Center point color matches assigned lane, or defaults to white
                dot_color = assigned_lane.color if assigned_lane is not None else (255, 255, 255)
                
                # Build label text
                label = f"{cls_name.capitalize()}"
                if use_tracking and track_id is not None:
                    label += f" #{track_id}"
                label += f" {conf:.1%}"
                
                # Draw vehicle box and center dot
                draw_labeled_box(display_frame, bbox, label, box_color)
                cv2.circle(display_frame, (cx, cy), 4, dot_color, -1, cv2.LINE_AA)
                cv2.circle(display_frame, (cx, cy), 4, (0, 0, 0), 1, cv2.LINE_AA)
                
            # Compile cumulative counts
            if use_tracking:
                cumulative_counts = {cls: len(seen_vehicles[cls]) for cls in seen_vehicles}
                final_counts = cumulative_counts
            else:
                cumulative_counts = None
                for cls in current_counts:
                    final_counts[cls] = max(final_counts[cls], current_counts[cls])
            
            # Update density level status classifications
            lane_manager.update_densities()

            # Advance emergency GPS simulation coordinates
            emergency_manager.update(dt)

            # Advance the adaptive traffic signal state machine step
            signal_controller.update(dt, emergency_manager=emergency_manager)

            # Render Lane Boundaries
            # A) Draw translucent filled lane overlays
            overlay = display_frame.copy()
            for lane in lane_manager.lanes:
                if lane.polygon_scaled is not None:
                    cv2.fillPoly(overlay, [lane.polygon_scaled], lane.color)
            cv2.addWeighted(overlay, 0.12, display_frame, 0.88, 0, display_frame)

            # B) Draw outlines, lane labels, and virtual traffic lights
            for i, lane in enumerate(lane_manager.lanes):
                if lane.polygon_scaled is not None:
                    cv2.polylines(display_frame, [lane.polygon_scaled], True, lane.color, 1, cv2.LINE_AA)
                    
                    lc_x, lc_y = lane.get_centroid()
                    cv2.putText(
                        display_frame, lane.name, (lc_x - 25, lc_y),
                        config.TEXT_FONT, 0.45, (255, 255, 255), 1, cv2.LINE_AA
                    )
                    
                    pt1 = lane.polygon_scaled[1]
                    pt2 = lane.polygon_scaled[2]
                    tx = int((pt1[0] + pt2[0]) / 2)
                    ty = int((pt1[1] + pt2[1]) / 2)
                    
                    lane_state = signal_controller.get_lane_signal_state(i)
                    draw_traffic_light(display_frame, tx, ty - 25, lane_state)
            
            # Render Premium Multi-Panel Dashboard HUDs
            draw_vehicle_stats_panel(display_frame, current_counts, cumulative_counts, use_tracking)
            draw_lane_stats_panel(display_frame, lane_manager, use_tracking)
            draw_system_status_panel(display_frame, use_tracking, signal_controller, emergency_manager)
            
            draw_signal_controller_panel(display_frame, signal_controller, event_logger)
            draw_emergency_status_panel(display_frame, emergency_manager, frame_tick)
            draw_system_analytics_panel(display_frame, lane_manager, signal_controller)
            
            # Draw bottom shortcuts banner
            draw_control_bar(display_frame)
            
            # Calculate loop time & update FPS EMA
            curr_time = time.time()
            frame_time = curr_time - prev_time
            prev_time = curr_time
            
            fps_val = 1.0 / frame_time if frame_time > 0 else 0.0
            alpha_fps = 0.05
            if fps_ema == 0.0:
                fps_ema = fps_val
            else:
                fps_ema = alpha_fps * fps_val + (1.0 - alpha_fps) * fps_ema
                
            # Render FPS in the top-right corner
            draw_fps(display_frame, fps_ema)
            
            # Show final frame
            cv2.imshow(window_name, display_frame)

        # 9. Key Interactions Handler
        key = cv2.waitKey(1) & 0xFF
        
        if key == config.KEY_QUIT:
            print("[*] Quit signal received. Exiting...")
            break
        elif key == config.KEY_PAUSE:
            is_paused = not is_paused
            state = "PAUSED" if is_paused else "RESUMED"
            print(f"[*] Processing {state}")
        elif key == config.KEY_CALIBRATE:
            pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
            run_calibration(cap, lane_manager, window_name, current_frame=frame)
            prev_time = time.time()
        elif key == config.KEY_EMERGENCY:
            if emergency_manager.active_vehicle is None:
                emergency_manager.spawn_emergency_vehicle()
            else:
                print("[-] Warning: An emergency vehicle simulation is already active.")
        elif key == config.KEY_RESET:
            emergency_manager.reset()
        elif key == ord('p') or key == ord('P'):
            # Save screenshot of current display frame
            screenshot_name = f"screenshot_{int(time.time())}.png"
            cv2.imwrite(screenshot_name, display_frame)
            print(f"[+] Screenshot captured successfully: {screenshot_name}")

    # 10. Cleanup & Print Final Statistics
    cap.release()
    cv2.destroyAllWindows()
    
    total_vehicles = sum(final_counts.values())
    avg_wait_time = signal_controller.get_average_wait_time()
    
    print("\n" + "="*45)
    print("      FINAL TRAFFIC ANALYSIS SUMMARY")
    print("="*45)
    print(" VEHICLE CLASSIFICATION COUNTS:")
    print("-"*45)
    print(f"Cars: {final_counts.get('car', 0)}")
    print(f"Buses: {final_counts.get('bus', 0)}")
    print(f"Trucks: {final_counts.get('truck', 0)}")
    print(f"Motorcycles: {final_counts.get('motorcycle', 0)}")
    print(f"Total Vehicles Detected: {total_vehicles}")
    print("-"*45)
    print(" LANE-WISE STATISTICS:")
    print("-"*45)
    for lane in lane_manager.lanes:
        lane_cum = len(lane.seen_vehicle_ids) if use_tracking else "N/A"
        print(f"{lane.name}: {lane.current_vehicles} live / {lane_cum} total ({lane.density} Density)")
    print("-"*45)
    print(" ADAPTIVE SIGNAL CONTROL METRICS:")
    print("-"*45)
    print(f"Total Signal Switches: {signal_controller.switch_count}")
    print(f"Average Lane Wait Time: {avg_wait_time:.2f} seconds")
    print(f"Transitions Logged: {config.SIGNAL_LOG_FILE}")
    print("-"*45)
    print(" EMERGENCY SIMULATION AUDIT:")
    print("-"*45)
    print(f"Emergency Activity Logged: {config.EMERGENCY_LOG_FILE}")
    print("="*45 + "\n")

if __name__ == "__main__":
    main()
