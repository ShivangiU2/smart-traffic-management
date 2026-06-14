"""
Emergency Vehicle Manager module for the Smart Traffic Management System.
Simulates GPS-enabled emergency vehicles approaching the intersection,
calculates physical distances using the Haversine formula, and updates emergency priority states.
"""

import math
import random
import config

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculates the great-circle distance between two GPS coordinates in meters.
    Uses the Haversine formula.
    """
    R = 6371000.0  # Earth's radius in meters
    
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    
    a = (math.sin(delta_phi / 2.0) ** 2 + 
         math.cos(phi1) * math.cos(phi2) * (math.sin(delta_lambda / 2.0) ** 2))
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    
    return R * c


class EmergencyVehicle:
    def __init__(self, vehicle_id, route_name, lane_index, speed, start_distance=750.0):
        """
        Represents a simulated GPS-enabled emergency vehicle.
        """
        self.vehicle_id = vehicle_id
        self.assigned_route = route_name
        self.current_lane = lane_index
        self.speed = speed  # Speed in m/s
        self.distance = start_distance  # Distance to intersection in meters
        self.state = "NORMAL"
        
        # Multi-intersection route sequence: targets INT_001 first
        self.target_intersections = [config.INTERSECTION_ID]
        self.active_intersection_idx = 0
        
        # GPS coordinates coordinates
        self.latitude = 0.0
        self.longitude = 0.0
        self.update_gps_coordinates(config.INTERSECTION_GPS[0], config.INTERSECTION_GPS[1])

    def update_gps_coordinates(self, lat0, lon0):
        """
        Calculates the active simulated GPS coordinates of the vehicle 
        based on its approach heading and distance to the intersection.
        """
        d = self.distance
        rad_lat0 = math.radians(lat0)
        
        # Approximation factors for meters to degrees conversion
        lat_factor = 111139.0
        lon_factor = 111139.0 * math.cos(rad_lat0)
        
        # Spawning paths heading directions
        if "North" in self.assigned_route:
            self.latitude = lat0 + (d / lat_factor)
            self.longitude = lon0
        elif "South" in self.assigned_route:
            self.latitude = lat0 - (d / lat_factor)
            self.longitude = lon0
        elif "East" in self.assigned_route:
            self.latitude = lat0
            self.longitude = lon0 + (d / lon_factor)
        elif "West" in self.assigned_route:
            self.latitude = lat0
            self.longitude = lon0 - (d / lon_factor)
        else:
            self.latitude = lat0
            self.longitude = lon0

    def get_active_target_intersection(self):
        """Returns the ID of the current target intersection."""
        if self.active_intersection_idx < len(self.target_intersections):
            return self.target_intersections[self.active_intersection_idx]
        return None


class EmergencyVehicleManager:
    def __init__(self, event_logger, intersection_lat=config.INTERSECTION_GPS[0], intersection_lon=config.INTERSECTION_GPS[1]):
        """
        Manages active emergency vehicles and coordinates simulation events.
        """
        self.logger = event_logger
        self.intersection_lat = intersection_lat
        self.intersection_lon = intersection_lon
        self.active_vehicle = None

    def spawn_emergency_vehicle(self, route_name=None, vehicle_id=None, speed=22.0):
        """
        Spawns a new emergency vehicle on a route and assigns its targets.
        """
        if route_name is None:
            route_name = random.choice(list(config.EMERGENCY_ROUTES.keys()))
            
        if vehicle_id is None:
            vehicle_id = f"EMG-{random.randint(100, 999)}"

        route_info = config.EMERGENCY_ROUTES[route_name]
        lane_idx = route_info["lane_index"]

        self.active_vehicle = EmergencyVehicle(
            vehicle_id=vehicle_id,
            route_name=route_name,
            lane_index=lane_idx,
            speed=speed
        )
        
        # Log vehicle spawn event
        self.logger.log_emergency_event(
            vehicle_id=self.active_vehicle.vehicle_id,
            route=self.active_vehicle.assigned_route,
            lane_name=f"Lane {lane_idx + 1}",
            distance=self.active_vehicle.distance,
            state_change="SPAWNED (NORMAL)"
        )
        print(f"[+] Emergency vehicle {vehicle_id} spawned on route: {route_name} heading to {config.INTERSECTION_ID}")
        return self.active_vehicle

    def reset(self):
        """Clears active emergency vehicles and resets systems."""
        if self.active_vehicle is not None:
            self.logger.log_emergency_event(
                vehicle_id=self.active_vehicle.vehicle_id,
                route=self.active_vehicle.assigned_route,
                lane_name=f"Lane {self.active_vehicle.current_lane + 1}",
                distance=self.active_vehicle.distance,
                state_change="FORCE_CLEARED"
            )
            print("[-] Active emergency vehicle simulation force-cleared.")
        self.active_vehicle = None

    def update(self, dt):
        """
        Updates simulated coordinates and detects state boundary changes.
        """
        if self.active_vehicle is None:
            return

        vehicle = self.active_vehicle
        
        # Handle CLEARED vehicle fadeout
        if vehicle.state == "CLEARED":
            vehicle.distance -= vehicle.speed * dt
            # Let the vehicle drive past for 2 seconds before removing it
            if vehicle.distance < -45.0:
                self.active_vehicle = None
            return

        # Progress distance
        vehicle.distance -= vehicle.speed * dt
        
        if vehicle.distance <= 0.0:
            vehicle.distance = 0.0  # Clamp at intersection cross-point
            
        # Update coordinates based on distance
        vehicle.update_gps_coordinates(self.intersection_lat, self.intersection_lon)
        
        # Haversine cross-check distance verification
        calculated_distance = haversine_distance(
            vehicle.latitude, vehicle.longitude, 
            self.intersection_lat, self.intersection_lon
        )
        
        # Transition checks
        old_state = vehicle.state
        new_state = "NORMAL"
        
        if vehicle.distance <= 0.0:
            new_state = "CLEARED"
        elif vehicle.distance <= config.PRIORITY_DISTANCE:
            new_state = "PRIORITY"
        elif vehicle.distance <= config.ALERT_DISTANCE:
            new_state = "ALERT"
            
        if new_state != old_state:
            vehicle.state = new_state
            # Log state change
            self.logger.log_emergency_event(
                vehicle_id=vehicle.vehicle_id,
                route=vehicle.assigned_route,
                lane_name=f"Lane {vehicle.current_lane + 1}",
                distance=vehicle.distance,
                state_change=new_state
            )
