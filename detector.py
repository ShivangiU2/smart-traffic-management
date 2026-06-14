"""
Vehicle Detector module for the Smart Traffic Management System.
This module uses YOLOv8 to perform real-time object detection and tracking,
filtering results for target classes (car, motorcycle, bus, truck).
"""

import logging
import numpy as np
from ultralytics import YOLO
import config

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class VehicleDetector:
    def __init__(self, model_name=config.MODEL_NAME):
        """
        Initializes the YOLOv8 model for vehicle detection.
        
        Args:
            model_name (str): The name or path of the YOLO model file.
        """
        logger.info(f"Initializing YOLOv8 model: {model_name}")
        try:
            self.model = YOLO(model_name)
            logger.info("Model loaded successfully.")
        except Exception as e:
            logger.error(f"Error loading model {model_name}: {e}")
            raise e
        
        # Load configuration settings
        self.target_classes = config.TARGET_CLASSES
        self.conf_threshold = config.DEFAULT_CONF_THRESHOLD
        self.iou_threshold = config.DEFAULT_IOU_THRESHOLD

    def process_frame(self, frame, use_tracking=True, conf_threshold=None):
        """
        Processes a single video frame to detect and track vehicles.
        
        Args:
            frame (np.ndarray): The input image/frame from the video.
            use_tracking (bool): Whether to track vehicles across frames using YOLOv8 tracking.
            conf_threshold (float, optional): Custom confidence threshold override.
            
        Returns:
            list: A list of dicts, each representing a detected vehicle with:
                  - 'bbox': [x1, y1, x2, y2] (coordinates)
                  - 'class_id': int
                  - 'class_name': str
                  - 'confidence': float
                  - 'track_id': int or None (if tracking is disabled or unavailable)
        """
        threshold = conf_threshold if conf_threshold is not None else self.conf_threshold
        detections = []

        # Convert target class IDs to list for YOLO filtering
        target_ids = list(self.target_classes.keys())

        try:
            if use_tracking:
                # Run YOLOv8 tracker (using ByteTrack or BoT-SORT natively)
                # persist=True ensures tracks are updated across frames
                results = self.model.track(
                    source=frame,
                    conf=threshold,
                    iou=self.iou_threshold,
                    persist=True,
                    classes=target_ids,
                    verbose=False
                )
            else:
                # Run standard detector prediction
                results = self.model.predict(
                    source=frame,
                    conf=threshold,
                    iou=self.iou_threshold,
                    classes=target_ids,
                    verbose=False
                )

            if not results or len(results) == 0:
                return detections

            result = results[0]
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:
                # Extract box details
                xyxy = boxes.xyxy.cpu().numpy()
                confidences = boxes.conf.cpu().numpy()
                classes = boxes.cls.cpu().numpy().astype(int)
                
                # Check if tracking IDs are available
                track_ids = None
                if use_tracking and boxes.id is not None:
                    track_ids = boxes.id.cpu().numpy().astype(int)

                for i in range(len(boxes)):
                    class_id = classes[i]
                    class_name = self.target_classes.get(class_id, "unknown")
                    confidence = float(confidences[i])
                    
                    bbox = [int(coord) for coord in xyxy[i]]
                    track_id = int(track_ids[i]) if track_ids is not None else None

                    detections.append({
                        "bbox": bbox,
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": confidence,
                        "track_id": track_id
                    })

        except Exception as e:
            # Fallback warning if tracking fails (e.g. if tracker dependencies are missing)
            if use_tracking:
                logger.warning(f"Tracking failed or not supported in this environment: {e}. Falling back to standard detection.")
                # Recursively call process_frame with tracking disabled
                return self.process_frame(frame, use_tracking=False, conf_threshold=threshold)
            else:
                logger.error(f"Error processing frame: {e}")

        return detections
