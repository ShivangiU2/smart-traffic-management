# ENGINEERING REPORT: Smart Traffic Management System (STMS)
**Real-Time Computer Vision & GPS-Based Adaptive Intersection Signal Control**

---

## 1. Introduction & Project Scope
Urban traffic congestion remains a critical driver of economic inefficiency, carbon emissions, and delayed emergency responses. Conventional traffic signal systems operate on static pre-programmed timers that do not adapt to fluctuating vehicle loads. 

The **Smart Traffic Management System (STMS)** replaces static signaling with an adaptive, vision-guided approach. It segments road intersections into lanes, measures queuing vehicle counts, adjusts green light durations dynamically, and integrates a simulated GPS module to prioritize emergency vehicles using a dedicated priority corridor.

---

## 2. Architecture & Data Flow
The system is designed with a modular, decoupled architecture consisting of five core managers:

```mermaid
graph TD
    A[Video Stream / Input] --> B[VehicleDetector YOLOv8]
    B -->|Bounding Box Centers| C[LaneManager]
    C -->|Lane Vehicle Counts| D[TrafficSignalController]
    E[EmergencyVehicleManager] -->|Simulated GPS Coordinates| E2[Haversine distance calculation]
    E2 -->|Emergency Priority Trigger| D
    D -->|Signal Phase Switch Events| F[SignalEventLogger CSV]
    D -->|Virtual Light Render States| G[Display Dashboard HUD]
    B & C & E --> G
```

### Components and Interactions:
1. **`config.py`**: Centralizes all thresholds, styles, colors, key bindings, and timing parameters.
2. **`detector.py`**: Runs YOLOv8 inference and tracking.
3. **`lane_manager.py`**: Maps centers of bounding boxes to spatial polygons.
4. **`signal_controller.py`**: Implements the traffic light state machine (Green -> Yellow -> Red) and controls prioritization overrides.
5. **`emergency_vehicle_manager.py`**: Simulates emergency vehicle approach speeds, tracks GPS coordinates, and computes intersection distances.
6. **`signal_event_logger.py`**: Manages file-write streams for event logging.
7. **`main.py`**: Handles video capture, HUD overlays, mouse calibration handlers, and keyboard controls.

---

## 3. Algorithms & Calculations

### A. Point-in-Polygon (PIP) Lane Assignment
To assign vehicles to lanes, the system computes the centroid of each bounding box and runs a Point-in-Polygon test:
$$P = \left( \frac{x_1+x_2}{2}, \frac{y_1+y_2}{2} \right)$$
Using OpenCV's `pointPolygonTest`, it checks:
$$\text{Inside} \ge 0 \iff P \text{ is within lane polygon boundary}$$

### B. Adaptive Timing Formula
Green light durations are calculated linearly depending on vehicle volume:
$$t_{\text{green}} = \text{BASE\_GREEN} + (N \times \text{FACTOR})$$
subject to clamping boundaries:
$$t_{\text{green\_final}} = \max\left(\text{MIN\_GREEN}, \min\left(t_{\text{green}}, \text{MAX\_GREEN}\right)\right)$$

### C. Haversine Distance Calculation
Physical distance from the emergency vehicle's GPS coordinate to the intersection is calculated using the Haversine equation:
$$a = \sin^2\left(\frac{\Delta \phi}{2}\right) + \cos(\phi_1)\cos(\phi_2)\sin^2\left(\frac{\Delta \lambda}{2}\right)$$
$$c = 2 \cdot \text{atan2}\left(\sqrt{a}, \sqrt{1-a}\right)$$
$$d = R \cdot c$$
Where $R = 6,371,000$ meters, $\phi$ is latitude in radians, and $\lambda$ is longitude in radians.

---

## 4. Design Decisions & Rationale

1. **Resolution-Independent Calibration**:
   - *Decision*: Lane coordinates are saved as normalized ratios (0.0 to 1.0) and scaled dynamically upon load.
   - *Rationale*: Allows lane calibrations to persist and remain perfectly scaled even if the input video source or crop resolution changes.
2. **State Suspension & Restoration**:
   - *Decision*: Emergency priority overrides suspend the active state machine, caching parameters (active lane, countdown, phase) to restore them immediately upon clearance.
   - *Rationale*: Prevents timing starvation or sudden phase snaps, preserving the flow of normal scheduling.
3. **Decoupled Simulation & Controllers**:
   - *Decision*: The emergency manager simulates vehicles independently. The signal controller polls the manager on each tick.
   - *Rationale*: Prepares the code for future multi-intersection synchronization, where multiple signal controllers can poll a single centralized emergency coordinator.

---

## 5. Future Improvements
- **Multi-Intersection Coordination**: Implementing wireless mesh network communication to clear sequential traffic intersections ahead of an emergency vehicle's route.
- **Physical Hardware Interfaces**: Integrating the controller with Raspberry Pi GPIO libraries to trigger physical LED signal lights.
- **Deep Reinforcement Learning**: Replacing the linear formula with a Q-learning agent that optimizes signal timings by predicting traffic surges.
