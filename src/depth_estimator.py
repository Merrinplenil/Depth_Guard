"""
depth_estimator.py — Monocular depth estimation using MiDaS
Supports: DPT_Large | DPT_Hybrid | MiDaS_small
"""

import numpy as np
import cv2

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[DepthEstimator] torch not found — will use simulated depth")


class DepthEstimator:
    def __init__(self, config: dict):
        self.config = config["depth"]
        self.model_type = self.config.get("model", "MiDaS_small")
        self.scale_factor = self.config.get("scale_factor", 5.0)
        self.min_depth = self.config.get("min_depth", 0.2)
        self.max_depth = self.config.get("max_depth", 10.0)
        self.model = None
        self.transform = None
        self.device = None
        self._load_model()

    def _load_model(self):
        """Load MiDaS model from torch hub."""
        if not TORCH_AVAILABLE:
            print("[DepthEstimator] Running in SIMULATED mode (no torch)")
            return

        try:
            print(f"[DepthEstimator] Loading {self.model_type} ...")
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = torch.hub.load("intel-isl/MiDaS", self.model_type, trust_repo=True)
            self.model.to(self.device)
            self.model.eval()

            midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
            if self.model_type in ("DPT_Large", "DPT_Hybrid"):
                self.transform = midas_transforms.dpt_transform
            else:
                self.transform = midas_transforms.small_transform

            print(f"[DepthEstimator] Model ready on {self.device}")
        except Exception as e:
            print(f"[DepthEstimator] Could not load MiDaS: {e}")
            print("[DepthEstimator] Falling back to simulated depth")
            self.model = None

    def estimate(self, frame: np.ndarray) -> np.ndarray:
        """
        Estimate per-pixel depth for a BGR frame.
        Returns a float32 depth map (same H×W as input) in approximate metres.
        """
        if self.model is None or not TORCH_AVAILABLE:
            return self._simulate_depth(frame)

        import torch
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_batch = self.transform(rgb).to(self.device)

        with torch.no_grad():
            prediction = self.model(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=frame.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        depth_raw = prediction.cpu().numpy()

        # MiDaS outputs inverse depth — normalize and scale to metres
        depth_min, depth_max = depth_raw.min(), depth_raw.max()
        if depth_max - depth_min > 1e-6:
            depth_norm = (depth_raw - depth_min) / (depth_max - depth_min)
        else:
            depth_norm = depth_raw

        # Invert: bright = close, dark = far
        depth_metres = (1.0 - depth_norm) * self.scale_factor
        depth_metres = np.clip(depth_metres, self.min_depth, self.max_depth)
        return depth_metres.astype(np.float32)

    def _simulate_depth(self, frame: np.ndarray) -> np.ndarray:
        """
        Generate plausible simulated depth using image brightness heuristic.
        Darker regions = farther, brighter regions = closer (rough approximation).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray_norm = gray / 255.0
        depth = self.min_depth + (1.0 - gray_norm) * (self.max_depth - self.min_depth)
        # Add slight spatial gradient (objects tend to be closer at bottom)
        h, w = depth.shape
        gradient = np.linspace(1.2, 0.8, h).reshape(-1, 1) * np.ones((1, w))
        depth = depth * gradient
        depth = np.clip(depth, self.min_depth, self.max_depth)
        return depth.astype(np.float32)

    def get_region_depth(self, depth_map: np.ndarray, bbox: tuple) -> float:
        """
        Extract the median depth within a bounding box region.
        bbox: (x1, y1, x2, y2) in pixels
        Returns depth in metres.
        """
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h, w = depth_map.shape
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        region = depth_map[y1:y2, x1:x2]
        if region.size == 0:
            return self.max_depth
        return float(np.median(region))
