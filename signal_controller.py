"""
Signal Controller module for the Smart Traffic Management System.
Implements the adaptive traffic light state machine, dynamic timing formula,
round-robin scheduling, and emergency vehicle priority override logic.
"""

from enum import Enum
import config

class SignalState(Enum):
    RED = 1
    YELLOW = 2
    GREEN = 3

class TrafficSignalController:
    def __init__(self, lane_manager, event_logger):
        """
        Initializes the Adaptive Traffic Signal Controller.
        
        Args:
            lane_manager (LaneManager): Reference to the system's LaneManager.
            event_logger (SignalEventLogger): Logger for signal transition events.
        """
        self.lane_manager = lane_manager
        self.logger = event_logger
        self.intersection_id = config.INTERSECTION_ID
        
        # Scheduler State
        self.active_lane_idx = 0
        self.state = SignalState.GREEN
        
        # Timing Parameters loaded from config
        self.base_green = config.BASE_GREEN_TIME
        self.vehicle_factor = config.VEHICLE_TIME_FACTOR
        self.min_green = config.MIN_GREEN_TIME
        self.max_green = config.MAX_GREEN_TIME
        self.yellow_duration = config.YELLOW_DURATION
        self.max_wait = config.MAX_WAIT_TIME
        
        # Phase Counters
        active_lane = self.lane_manager.lanes[self.active_lane_idx]
        self.time_remaining = self.calculate_green_time(active_lane.current_vehicles)
        
        # Signal Statistics
        self.switch_count = 0
        self.cycle_duration = 0.0
        self.lane_wait_timers = [0.0] * len(self.lane_manager.lanes)
        self.wait_time_history = []
        
        # Emergency Override Registers
        self.is_override_active = False
        self.pre_override_lane_idx = None
        self.pre_override_state = None
        self.pre_override_time_remaining = None
        self.override_duration = 0.0

    def calculate_green_time(self, vehicle_count):
        """
        Calculates the Green Light duration using the linear formula:
        Green Time = BASE_GREEN_TIME + (vehicle_count * VEHICLE_TIME_FACTOR)
        constrained between MIN_GREEN_TIME and MAX_GREEN_TIME.
        """
        green_time = self.base_green + (vehicle_count * self.vehicle_factor)
        return max(self.min_green, min(green_time, self.max_green))

    def update(self, dt, emergency_manager=None):
        """
        Advances the signal controller timers by step dt (in seconds).
        Handles normal round-robin scheduling and emergency overrides.
        
        Args:
            dt (float): Time delta (typically 1.0 / FPS of the video frame).
            emergency_manager (EmergencyVehicleManager, optional): Tracks emergency vehicle locations.
        """
        if not self.lane_manager.lanes:
            return

        # Query if there is an active emergency vehicle requesting priority at this intersection
        vehicle = emergency_manager.active_vehicle if emergency_manager else None
        
        is_priority_active = (
            vehicle is not None and 
            vehicle.state == "PRIORITY" and 
            vehicle.get_active_target_intersection() == self.intersection_id
        )

        if is_priority_active:
            if not self.is_override_active:
                # 1. Trigger priority override: suspend normal schedule
                self.is_override_active = True
                self.pre_override_lane_idx = self.active_lane_idx
                self.pre_override_state = self.state
                self.pre_override_time_remaining = max(self.time_remaining, 0.0)
                self.override_duration = 0.0
                
                # Instantly force green signal for the emergency vehicle's lane
                self.active_lane_idx = vehicle.current_lane
                self.state = SignalState.GREEN
                self.time_remaining = 999.0  # Constant green holding value
                
                print(f"[!] Priority Override Active: Green Corridor granted to {self.lane_manager.lanes[self.active_lane_idx].name} for {vehicle.vehicle_id}")
            else:
                # 2. Maintain override
                self.override_duration += dt
                self.active_lane_idx = vehicle.current_lane
                self.state = SignalState.GREEN
                self.time_remaining = 999.0
                
            # Force all other lanes to RED (accumulate their wait times)
            for i in range(len(self.lane_manager.lanes)):
                if i != self.active_lane_idx:
                    self.lane_wait_timers[i] += dt
        else:
            # No emergency priority override active
            if self.is_override_active:
                # 3. Restore normal schedule exactly where it was interrupted
                print(f"[!] Priority Override Ended. Restoring scheduler state. Duration: {self.override_duration:.1f}s")
                
                # Fetch details for logging
                log_vehicle_id = vehicle.vehicle_id if vehicle else "EMG-UNK"
                log_route = vehicle.assigned_route if vehicle else "Unknown"
                
                self.logger.log_emergency_event(
                    vehicle_id=log_vehicle_id,
                    route=log_route,
                    lane_name=self.lane_manager.lanes[self.active_lane_idx].name,
                    distance=0.0,
                    state_change="OVERRIDE_COMPLETED",
                    override_duration=self.override_duration
                )
                
                # Restore previous registers
                self.is_override_active = False
                self.active_lane_idx = self.pre_override_lane_idx
                self.state = self.pre_override_state
                self.time_remaining = self.pre_override_time_remaining
                
                # Clear override state registers
                self.pre_override_lane_idx = None
                self.pre_override_state = None
                self.pre_override_time_remaining = None
                self.override_duration = 0.0
            else:
                # 4. Standard Scheduling Update
                self.time_remaining -= dt
                self.cycle_duration += dt
                
                for i in range(len(self.lane_manager.lanes)):
                    if i != self.active_lane_idx or self.state == SignalState.YELLOW:
                        self.lane_wait_timers[i] += dt
                        
                if self.time_remaining <= 0.0:
                    self._transition_next_state()

    def _transition_next_state(self):
        """Transitions the signal controller to the next state (Green -> Yellow -> Next Green)."""
        num_lanes = len(self.lane_manager.lanes)
        
        if self.state == SignalState.GREEN:
            # Green expired -> transition active lane to Yellow
            self.state = SignalState.YELLOW
            self.time_remaining = self.yellow_duration
            
        elif self.state == SignalState.YELLOW:
            # Yellow expired -> Switch Active Lane in circular round-robin sequence
            prev_idx = self.active_lane_idx
            prev_lane = self.lane_manager.lanes[prev_idx]
            
            # Starvation prevention check: Check if any lane has exceeded MAX_WAIT_TIME
            starved_lane_idx = None
            for i in range(num_lanes):
                check_idx = (prev_idx + 1 + i) % num_lanes
                if self.lane_wait_timers[check_idx] >= self.max_wait:
                    starved_lane_idx = check_idx
                    break
            
            if starved_lane_idx is not None:
                print(f"[!] Starvation Prevention Triggered for {self.lane_manager.lanes[starved_lane_idx].name} (Waited: {self.lane_wait_timers[starved_lane_idx]:.1f}s)")
                self.active_lane_idx = starved_lane_idx
            else:
                # Normal circular queue step
                self.active_lane_idx = (prev_idx + 1) % num_lanes
            
            # Reset cycle timer when wrapping back to the first lane
            if self.active_lane_idx == 0:
                self.cycle_duration = 0.0
                
            new_lane = self.lane_manager.lanes[self.active_lane_idx]
            self.state = SignalState.GREEN
            self.switch_count += 1
            
            # Determine green timing dynamically based on vehicle count
            green_time = self.calculate_green_time(new_lane.current_vehicles)
            self.time_remaining = green_time
            
            # Log transition to CSV
            self.logger.log_transition(
                prev_lane.name, 
                new_lane.name, 
                new_lane.current_vehicles, 
                green_time
            )
            
            # Record wait duration for the lane that just received green
            waited_time = self.lane_wait_timers[self.active_lane_idx]
            self.wait_time_history.append(waited_time)
            self.lane_wait_timers[self.active_lane_idx] = 0.0  # Reset wait time

    def get_average_wait_time(self):
        """Calculates the average wait time of lanes before receiving green."""
        if not self.wait_time_history:
            return 0.0
        return sum(self.wait_time_history) / len(self.wait_time_history)

    def get_next_lane_name(self):
        """Returns the name of the next lane scheduled to receive green."""
        num_lanes = len(self.lane_manager.lanes)
        next_idx = (self.active_lane_idx + 1) % num_lanes
        return self.lane_manager.lanes[next_idx].name

    def get_lane_signal_state(self, lane_index):
        """Returns the active SignalState for a given lane index."""
        if lane_index == self.active_lane_idx:
            return self.state
        return SignalState.RED
