"""
Signal Event Logger module for the Smart Traffic Management System.
Logs all traffic signal transitions (active lane switches) with timing data 
and lane traffic loads to a CSV file for analytics.
"""

import os
import csv
from datetime import datetime
import config

class SignalEventLogger:
    def __init__(self, filename=config.SIGNAL_LOG_FILE, emergency_filename=config.EMERGENCY_LOG_FILE):
        """
        Initializes the logger and creates the CSV files with headers if they don't exist.
        """
        self.filename = filename
        self.emergency_filename = emergency_filename
        self.latest_event_str = "No transitions logged yet"
        
        # Check if directories exist; if not, create them
        for fpath in [self.filename, self.emergency_filename]:
            dir_name = os.path.dirname(fpath)
            if dir_name and not os.path.exists(dir_name):
                os.makedirs(dir_name)
            
        # Initialize standard transition headers
        if not os.path.exists(self.filename):
            try:
                with open(self.filename, mode='w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        "Timestamp", 
                        "Previous Lane", 
                        "New Active Lane", 
                        "Vehicle Count", 
                        "Calculated Green Time (s)"
                    ])
            except Exception as e:
                print(f"[-] Error creating signal event log file: {e}")

        # Initialize emergency event headers
        if not os.path.exists(self.emergency_filename):
            try:
                with open(self.emergency_filename, mode='w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        "Timestamp", 
                        "Vehicle ID", 
                        "Route", 
                        "Assigned Lane", 
                        "Distance (m)", 
                        "State Change", 
                        "Signal Override Duration (s)"
                    ])
            except Exception as e:
                print(f"[-] Error creating emergency event log file: {e}")

    def log_transition(self, prev_lane_name, new_lane_name, vehicle_count, green_time):
        """
        Logs a signal transition event to the CSV file and updates the latest event string.
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        try:
            with open(self.filename, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    timestamp, 
                    prev_lane_name, 
                    new_lane_name, 
                    vehicle_count, 
                    f"{green_time:.1f}"
                ])
                
            # Update latest transition status message for HUD rendering
            self.latest_event_str = f"{prev_lane_name} -> {new_lane_name} ({green_time:.1f}s, {vehicle_count} veh)"
            print(f"[*] Logged transition: {self.latest_event_str}")
        except Exception as e:
            print(f"[-] Error writing to signal log: {e}")
            self.latest_event_str = "Error writing log file"

    def log_emergency_event(self, vehicle_id, route, lane_name, distance, state_change, override_duration=0.0):
        """
        Logs an emergency vehicle Priority / Alert event to the CSV log file.
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            with open(self.emergency_filename, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    timestamp, 
                    vehicle_id, 
                    route, 
                    lane_name, 
                    f"{distance:.1f}", 
                    state_change, 
                    f"{override_duration:.1f}"
                ])
            print(f"[*] Logged Emergency Event: {vehicle_id} | {route} | State: {state_change} | Override: {override_duration:.1f}s")
        except Exception as e:
            print(f"[-] Error writing to emergency log: {e}")
