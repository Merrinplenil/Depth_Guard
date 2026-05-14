"""
visualizer.py — OpenCV frame overlay + Matplotlib 3D occupancy scatter plot
"""

import numpy as np
import cv2
import os
from typing import List
from src.detector import Detection

try:
    import matplotlib
    matplotlib.use("Agg")   # headless-safe backend
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D   # noqa: F401
    MPL_AVAILABLE = True
except ImportError:
    MPL_AVAILABLE = False
    print("[Visualizer] matplotlib not found — skipping 3D plot")


STATUS_COLORS = {
    "HAZARD": (0, 0, 255),     # BGR Red
    "SAFE":   (0, 200, 0),     # BGR Green
    "IGNORE": (180, 180, 0),   # BGR Yellow
    "UNKNOWN":(128, 128, 128),
}

MPL_COLORS = {
    "HAZARD": "#FF3333",
    "SAFE":   "#33CC55",
    "IGNORE": "#DDCC00",
    "UNKNOWN":"#888888",
}


class Visualizer:
    def __init__(self, config: dict, output_dir: str = "outputs/"):
        self.config = config
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    # ─────────────────────────────────────────────
    # OpenCV Frame Overlay
    # ─────────────────────────────────────────────

    def draw_frame(self, frame: np.ndarray, detections: List[Detection],
                   depth_map: np.ndarray = None) -> np.ndarray:
        """Draw bounding boxes, labels, depth, and status on the frame."""
        vis = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            color = STATUS_COLORS.get(det.status, (128, 128, 128))

            # Bounding box
            thickness = 3 if det.status == "HAZARD" else 2
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)

            # Label bar
            label = (
                f"{det.label} | {det.status} | "
                f"{det.depth_m:.2f}m | {det.volume_cm3:.0f}cm³"
            )
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(vis, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(
                vis, label, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
            )

            # HAZARD warning overlay
            if det.status == "HAZARD":
                overlay = vis.copy()
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
                vis = cv2.addWeighted(overlay, 0.15, vis, 0.85, 0)

        # HUD top-left
        hazard_n = sum(1 for d in detections if d.status == "HAZARD")
        hud = f"Objects: {len(detections)}  |  HAZARDS: {hazard_n}"
        hud_color = (0, 0, 255) if hazard_n > 0 else (0, 200, 0)
        cv2.rectangle(vis, (0, 0), (380, 30), (0, 0, 0), -1)
        cv2.putText(vis, hud, (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, hud_color, 2, cv2.LINE_AA)

        # Depth map mini-preview (bottom-right corner)
        if depth_map is not None:
            h, w = vis.shape[:2]
            dm_norm = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
            dm_color = cv2.applyColorMap(dm_norm.astype(np.uint8), cv2.COLORMAP_INFERNO)
            thumb_h, thumb_w = h // 5, w // 5
            dm_thumb = cv2.resize(dm_color, (thumb_w, thumb_h))
            vis[h - thumb_h:h, w - thumb_w:w] = dm_thumb
            cv2.putText(vis, "Depth Map", (w - thumb_w + 4, h - thumb_h + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        return vis

    def save_frame(self, vis_frame: np.ndarray, filename: str = "output_frame.jpg"):
        path = os.path.join(self.output_dir, filename)
        cv2.imwrite(path, vis_frame)
        print(f"[Visualizer] Frame saved → {path}")
        return path

    # ─────────────────────────────────────────────
    # Matplotlib 3D Scatter Plot
    # ─────────────────────────────────────────────

    def plot_3d_occupancy(self, detections: List[Detection],
                          frame_shape: tuple = (480, 640),
                          filename: str = "occupancy_3d.png"):
        """
        3D scatter: X = horizontal position, Y = vertical position, Z = depth
        Color-coded by HAZARD / SAFE / IGNORE status.
        """
        if not MPL_AVAILABLE:
            print("[Visualizer] Skipping 3D plot (matplotlib unavailable)")
            return None

        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection="3d")
        fig.patch.set_facecolor("#0d0d1a")
        ax.set_facecolor("#0d0d1a")

        plotted = False
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            cx = (x1 + x2) / 2   # centre x
            cy = (y1 + y2) / 2   # centre y
            depth = det.depth_m

            color = MPL_COLORS.get(det.status, "#888888")
            size = max(30, min(300, det.volume_cm3 * 2))   # bubble size ∝ volume

            ax.scatter(
                cx, cy, depth,
                c=color, s=size, alpha=0.85,
                edgecolors="white", linewidths=0.5,
                label=f"{det.object_id}: {det.label} ({det.status})",
                depthshade=True,
            )

            # Vertical drop line to ground plane
            ax.plot(
                [cx, cx], [cy, cy], [0, depth],
                color=color, alpha=0.3, linewidth=1, linestyle="--"
            )

            # Label annotation
            ax.text(cx, cy, depth + 0.05,
                    f"{det.label}\n{depth:.2f}m",
                    color="white", fontsize=7, ha="center")
            plotted = True

        # Critical distance plane
        h, w = frame_shape[:2]
        xx, yy = np.meshgrid(
            np.linspace(0, w, 10),
            np.linspace(0, h, 10)
        )
        crit = self.config["capacity"]["CRITICAL_DISTANCE"]
        zz = np.full_like(xx, crit)
        ax.plot_surface(xx, yy, zz, alpha=0.08, color="#FF3333")
        ax.text(w * 0.05, h * 0.05, crit + 0.05,
                f"Critical Zone ({crit}m)", color="#FF6666", fontsize=8)

        # Axes styling
        ax.set_xlabel("X (px)", color="white", labelpad=8)
        ax.set_ylabel("Y (px)", color="white", labelpad=8)
        ax.set_zlabel("Depth (m)", color="white", labelpad=8)
        ax.tick_params(colors="white")
        for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
            pane.fill = False
            pane.set_edgecolor("#333355")
        ax.grid(True, color="#222244", linewidth=0.5)

        plt.title("Depth-Guard | 3D Spatial Occupancy Map",
                  color="white", fontsize=14, pad=15, fontweight="bold")

        if plotted:
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles, labels, loc="upper left",
                      framealpha=0.3, labelcolor="white",
                      facecolor="#111133", fontsize=8)

        plt.tight_layout()
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close()
        print(f"[Visualizer] 3D plot saved → {path}")
        return path

    # ─────────────────────────────────────────────
    # Live display (webcam / image mode)
    # ─────────────────────────────────────────────

    def show(self, vis_frame: np.ndarray, window_name: str = "Depth-Guard"):
        """Display frame in an OpenCV window. Press Q to quit."""
        cv2.imshow(window_name, vis_frame)
