from typing import Dict, List
 
import cv2
import torch
from ultralytics import YOLO
 
 
class YOLOVehicleDetector:
    """
    YOLOv8 vehicle detector with GPU support, input resizing, and frame skipping
    for improved real-time performance.
    """
 
    DETECT_WIDTH = 640
    DETECT_HEIGHT = 360
 
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.35,
        detect_every: int = 3,
        include_person: bool = True,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.detect_every = detect_every
        self._frame_count = 0
        self._last_detections: List[Dict] = []
 
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = YOLO(model_path)
        self.model.to(self.device)
 
        names = self.model.names
        self.vehicle_class_ids = {
            class_id
            for class_id, label in names.items()
            if label in {"car", "motorcycle", "bus", "truck"}
        }
        self.person_class_ids = {
            class_id for class_id, label in names.items() if label == "person"
        }

        if not self.vehicle_class_ids:
            self.vehicle_class_ids = {2, 3, 5, 7}
        if include_person and not self.person_class_ids:
            self.person_class_ids = {0}

        self.target_class_ids = set(self.vehicle_class_ids)
        if include_person:
            self.target_class_ids |= set(self.person_class_ids)
 
        print(f"[Detector] Running on: {self.device.upper()}")
        print(f"[Detector] Vehicle class IDs: {self.vehicle_class_ids}")
        if include_person:
            print(f"[Detector] Person class IDs: {self.person_class_ids}")
 
    def detect(self, frame) -> List[Dict]:
        """
        Run detection on the frame. Skips inference on non-keyframes and
        returns the last known detections instead, scaled back to original
        frame resolution.
        """
        self._frame_count += 1
 
        if self._frame_count % self.detect_every != 0:
            return self._last_detections
 
        orig_h, orig_w = frame.shape[:2]
        small = cv2.resize(frame, (self.DETECT_WIDTH, self.DETECT_HEIGHT))
 
        scale_x = orig_w / self.DETECT_WIDTH
        scale_y = orig_h / self.DETECT_HEIGHT
 
        results = self.model(small, verbose=False)[0]
        detections: List[Dict] = []
 
        if results.boxes is None:
            self._last_detections = detections
            return detections
 
        for box in results.boxes:
            conf = float(box.conf[0].item())
            class_id = int(box.cls[0].item())
            if conf < self.conf_threshold or class_id not in self.target_class_ids:
                continue
 
            x1, y1, x2, y2 = box.xyxy[0].tolist()
 
            # Scale bounding box back to original frame resolution
            x1 = int(x1 * scale_x)
            y1 = int(y1 * scale_y)
            x2 = int(x2 * scale_x)
            y2 = int(y2 * scale_y)
 
            label = self.model.names.get(class_id, str(class_id))
            detections.append(
                {
                    "bbox": (x1, y1, x2, y2),
                    "conf": conf,
                    "class_id": class_id,
                    "label": label,
                }
            )
 
        self._last_detections = detections
        return detections