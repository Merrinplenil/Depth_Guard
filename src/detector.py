"""
detector.py — Object detection using YOLOv8 (ultralytics)
Falls back to simulated detections if ultralytics is not installed.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[Detector] ultralytics not found — will use simulated detections")


@dataclass
class Detection:
    object_id: str
    label: str
    confidence: float
    bbox: tuple           # (x1, y1, x2, y2) pixels
    bbox_pixels: tuple    # same as bbox, explicit
    depth_m: float = 0.0
    volume_cm3: float = 0.0
    status: str = "UNKNOWN"   # HAZARD | IGNORE | SAFE


class ObjectDetector:
    def __init__(self, config: dict):
        self.config = config["detection"]
        self.model_name = self.config.get("model", "yolov8n.pt")
        self.confidence = self.config.get("confidence", 0.4)
        self.iou_threshold = self.config.get("iou_threshold", 0.45)
        self.model = None
        self._load_model()

    def _load_model(self):
        if not YOLO_AVAILABLE:
            print("[Detector] Running in SIMULATED mode")
            return
        try:
            print(f"[Detector] Loading {self.model_name} ...")
            self.model = YOLO(self.model_name)
            print("[Detector] YOLOv8 ready")
        except Exception as e:
            print(f"[Detector] Could not load YOLO: {e}")
            self.model = None

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run detection on a BGR frame.
        Returns a list of Detection objects with bounding boxes.
        """
        if self.model is None or not YOLO_AVAILABLE:
            return self._simulate_detections(frame)

        results = self.model(
            frame,
            conf=self.confidence,
            iou=self.iou_threshold,
            verbose=False,
        )[0]

        detections = []
        for i, box in enumerate(results.boxes):
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = results.names[cls_id]

            detections.append(Detection(
                object_id=f"OBJ_{i+1:03d}",
                label=label,
                confidence=conf,
                bbox=(x1, y1, x2, y2),
                bbox_pixels=(x1, y1, x2, y2),
            ))

        return detections

    def _simulate_detections(self, frame: np.ndarray) -> List[Detection]:
        """Generate plausible mock detections for demo/testing."""
        h, w = frame.shape[:2]
        mock = [
            Detection(
                object_id="OBJ_001",
                label="person",
                confidence=0.91,
                bbox=(int(w * 0.1), int(h * 0.1), int(w * 0.35), int(h * 0.9)),
                bbox_pixels=(int(w * 0.1), int(h * 0.1), int(w * 0.35), int(h * 0.9)),
            ),
            Detection(
                object_id="OBJ_002",
                label="backpack",
                confidence=0.78,
                bbox=(int(w * 0.4), int(h * 0.3), int(w * 0.6), int(h * 0.8)),
                bbox_pixels=(int(w * 0.4), int(h * 0.3), int(w * 0.6), int(h * 0.8)),
            ),
            Detection(
                object_id="OBJ_003",
                label="chair",
                confidence=0.65,
                bbox=(int(w * 0.65), int(h * 0.4), int(w * 0.9), int(h * 0.95)),
                bbox_pixels=(int(w * 0.65), int(h * 0.4), int(w * 0.9), int(h * 0.95)),
            ),
        ]
        return mock
