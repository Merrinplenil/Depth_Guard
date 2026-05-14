"""
occupancy_engine.py — 3D volume estimation + hazard classification rules
"""

import numpy as np
from typing import List
from src.detector import Detection


class OccupancyEngine:
    """
    Applies spatial rules to each detected object:
      - Estimates real-world 3D volume from bbox + depth
      - Classifies as HAZARD / IGNORE / SAFE
    """

    def __init__(self, config: dict):
        cap = config["capacity"]
        cam = config["camera"]

        self.CRITICAL_DISTANCE = cap.get("CRITICAL_DISTANCE", 1.0)   # metres
        self.MIN_VOLUME_SIZE   = cap.get("MIN_VOLUME_SIZE", 20)       # cm³
        self.MAX_OBJECTS       = cap.get("MAX_OBJECTS", 10)

        # Camera intrinsics for back-projection
        self.fx = cam.get("fx", 525.0)
        self.fy = cam.get("fy", 525.0)
        self.cx = cam.get("cx", 320.0)
        self.cy = cam.get("cy", 240.0)

    def estimate_volume(self, detection: Detection, depth_m: float) -> float:
        """
        Project pixel bounding box to real-world dimensions using pinhole model.
        Returns estimated volume in cm³.

        Real width  = (pixel_width  / fx) * depth
        Real height = (pixel_height / fy) * depth
        Depth dim   = estimated as min(real_w, real_h) * 0.5 (heuristic)
        """
        x1, y1, x2, y2 = detection.bbox
        pixel_w = max(x2 - x1, 1)
        pixel_h = max(y2 - y1, 1)

        real_w_m = (pixel_w / self.fx) * depth_m   # metres
        real_h_m = (pixel_h / self.fy) * depth_m   # metres
        real_d_m = min(real_w_m, real_h_m) * 0.5   # heuristic depth

        volume_m3 = real_w_m * real_h_m * real_d_m
        volume_cm3 = volume_m3 * 1_000_000           # m³ → cm³
        return round(volume_cm3, 2)

    def classify(self, detection: Detection) -> str:
        """
        Apply the occupancy rules from Dataset B:
          - Volume < MIN_VOLUME_SIZE  → IGNORE  (too small to matter)
          - Depth  < CRITICAL_DISTANCE → HAZARD  (dangerously close)
          - Otherwise                 → SAFE
        """
        if detection.volume_cm3 < self.MIN_VOLUME_SIZE:
            return "IGNORE"
        if detection.depth_m < self.CRITICAL_DISTANCE:
            return "HAZARD"
        return "SAFE"

    def process(self, detections: List[Detection], depth_map: np.ndarray,
                depth_estimator) -> List[Detection]:
        """
        For each detection:
          1. Extract region depth from the depth map
          2. Estimate 3D volume
          3. Classify status
        Returns enriched detections.
        """
        enriched = []
        for det in detections:
            depth_m = depth_estimator.get_region_depth(depth_map, det.bbox)
            volume_cm3 = self.estimate_volume(det, depth_m)

            det.depth_m = round(depth_m, 3)
            det.volume_cm3 = volume_cm3
            det.status = self.classify(det)
            enriched.append(det)

        # Sort: HAZARD first, then SAFE, then IGNORE
        priority = {"HAZARD": 0, "SAFE": 1, "IGNORE": 2, "UNKNOWN": 3}
        enriched.sort(key=lambda d: priority.get(d.status, 3))
        return enriched

    def scene_summary(self, detections: List[Detection]) -> dict:
        """Aggregate scene-level statistics."""
        statuses = [d.status for d in detections]
        return {
            "total_objects": len(detections),
            "hazard_count": statuses.count("HAZARD"),
            "safe_count": statuses.count("SAFE"),
            "ignored_count": statuses.count("IGNORE"),
            "scene_alert": statuses.count("HAZARD") > 0,
            "overcrowded": len(detections) > self.MAX_OBJECTS,
        }
