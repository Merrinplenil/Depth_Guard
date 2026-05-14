"""
pipeline.py — Orchestrates the full Depth-Guard processing pipeline
"""

import os
import cv2
import numpy as np
from typing import Optional

from src.config_loader import load_config
from src.detector import ObjectDetector
from src.depth_estimator import DepthEstimator
from src.occupancy_engine import OccupancyEngine
from src.visualizer import Visualizer
from src.reporter import Reporter


class DepthGuardPipeline:
    def __init__(
        self,
        config_path: str = "config.yaml",
        output_dir: str = "outputs/",
        visualize: bool = True,
    ):
        self.config = load_config(config_path)
        self.output_dir = output_dir
        self.do_visualize = visualize

        print("\n[Pipeline] Initializing modules...")
        self.detector   = ObjectDetector(self.config)
        self.depth_est  = DepthEstimator(self.config)
        self.engine     = OccupancyEngine(self.config)
        self.visualizer = Visualizer(self.config, output_dir)
        self.reporter   = Reporter(self.config, output_dir)
        print("[Pipeline] All modules ready.\n")

    # ─────────────────────────────────────────────────────
    # Core processing for a single frame
    # ─────────────────────────────────────────────────────

    def process_frame(self, frame: np.ndarray, source: str = "frame"):
        """
        Full pipeline on one BGR frame:
          detect → depth → occupancy → report → visualize
        """
        detections  = self.detector.detect(frame)
        depth_map   = self.depth_est.estimate(frame)
        enriched    = self.engine.process(detections, depth_map, self.depth_est)
        summary     = self.engine.scene_summary(enriched)

        self.reporter.print_table(enriched, summary)

        if self.config["output"]["save_report"]:
            self.reporter.save(enriched, summary, source=source)

        vis_frame = None
        if self.do_visualize:
            vis_frame = self.visualizer.draw_frame(frame, enriched, depth_map)
            if self.config["output"]["save_visualization"]:
                self.visualizer.save_frame(vis_frame, f"{source}_annotated.jpg")
            self.visualizer.plot_3d_occupancy(
                enriched,
                frame_shape=frame.shape,
                filename=f"{source}_occupancy_3d.png",
            )

        return enriched, summary, vis_frame

    # ─────────────────────────────────────────────────────
    # Run modes
    # ─────────────────────────────────────────────────────

    def run_simulated(self):
        """
        Generate a synthetic test frame and run the full pipeline.
        Demonstrates all status categories: HAZARD, SAFE, IGNORE.
        """
        print("[Pipeline] Running SIMULATED mode...\n")

        # Build a synthetic scene — coloured rectangles at different depths
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Background gradient
        for i in range(480):
            val = int(30 + (i / 480) * 60)
            frame[i, :] = (val, val // 2, val // 3)

        # Objects (simulated as coloured blobs)
        cv2.rectangle(frame, (50,  50),  (220, 430), (180, 90, 40),  -1)   # person
        cv2.rectangle(frame, (260, 120), (390, 360), (40, 140, 200), -1)   # backpack
        cv2.rectangle(frame, (420, 150), (600, 450), (60, 180, 60),  -1)   # chair

        enriched, summary, vis_frame = self.process_frame(frame, source="simulated")

        if vis_frame is not None:
            print("\n[Pipeline] Visualization saved to outputs/")

        print("[Pipeline] Simulated run complete.")
        return enriched, summary

    def run_image(self, image_path: str):
        """Run on a single image file."""
        if not os.path.exists(image_path):
            print(f"[Pipeline] ERROR: File not found: {image_path}")
            return

        print(f"[Pipeline] Running IMAGE mode: {image_path}\n")
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"[Pipeline] ERROR: Could not read image: {image_path}")
            return

        name = os.path.splitext(os.path.basename(image_path))[0]
        enriched, summary, vis_frame = self.process_frame(frame, source=name)

        if vis_frame is not None and self.do_visualize:
            self.visualizer.show(vis_frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return enriched, summary

    def run_webcam(self, camera_id: int = 0):
        """Run live on webcam feed. Press Q to quit."""
        print("[Pipeline] Running WEBCAM mode. Press Q to quit.\n")

        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print(f"[Pipeline] ERROR: Cannot open camera {camera_id}")
            return

        frame_idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("[Pipeline] Lost camera feed.")
                    break

                enriched, summary, vis_frame = self.process_frame(
                    frame, source=f"webcam_frame_{frame_idx:04d}"
                )

                if vis_frame is not None:
                    self.visualizer.show(vis_frame, "Depth-Guard | Q to quit")

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

                frame_idx += 1
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("[Pipeline] Webcam session ended.")
