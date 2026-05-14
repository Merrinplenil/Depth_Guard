"""
dataset_runner.py — Process a JSON dataset through the occupancy rules engine
"""

import json
from src.detector import Detection
from src.occupancy_engine import OccupancyEngine
from src.reporter import Reporter


class DatasetRunner:
    def __init__(self, config: dict, output_dir: str = "outputs/"):
        self.config = config
        self.engine = OccupancyEngine(config)
        self.reporter = Reporter(config, output_dir)

    def load_dataset(self, dataset_path: str) -> list:
        with open(dataset_path, "r") as f:
            data = json.load(f)
        print(f"[Dataset] Loaded {len(data)} objects from {dataset_path}")
        return data

    def load_constraints(self, constraints_path: str) -> dict:
        with open(constraints_path, "r") as f:
            constraints = json.load(f)
        print(f"[Dataset] Constraints: CRITICAL_DISTANCE={constraints['CRITICAL_DISTANCE']}m, "
              f"MIN_VOLUME_SIZE={constraints['MIN_VOLUME_SIZE']}cm³")
        return constraints

    def run(self, dataset_path: str = "data/sample_dataset.json",
            constraints_path: str = "data/constraints.json") -> dict:
        print("\n" + "=" * 55)
        print("   DEPTH-GUARD | Dataset Processing Mode")
        print("=" * 55)

        raw_objects = self.load_dataset(dataset_path)
        constraints = self.load_constraints(constraints_path)

        self.config["capacity"]["CRITICAL_DISTANCE"] = constraints["CRITICAL_DISTANCE"]
        self.config["capacity"]["MIN_VOLUME_SIZE"]   = constraints["MIN_VOLUME_SIZE"]
        self.config["capacity"]["MAX_OBJECTS"]       = constraints["MAX_OBJECTS"]
        self.engine = OccupancyEngine(self.config)

        detections = []
        for obj in raw_objects:
            det = Detection(
                object_id=obj["object_id"],
                label=obj["label"],
                confidence=obj.get("confidence", 1.0),
                bbox=tuple(obj.get("bbox", [0, 0, 100, 100])),
                bbox_pixels=tuple(obj.get("bbox", [0, 0, 100, 100])),
                depth_m=obj["depth_m"],
                volume_cm3=obj["volume_cm3"],
            )
            det.status = self.engine.classify(det)
            detections.append(det)

        priority = {"HAZARD": 0, "SAFE": 1, "IGNORE": 2}
        detections.sort(key=lambda d: priority.get(d.status, 3))

        summary = self.engine.scene_summary(detections)
        self.reporter.print_table(detections, summary)

        report_path = self.reporter.save(
            detections, summary,
            source="dataset",
            filename="status_report.json"
        )

        self._plot_dataset(detections)
        print(f"\n[Dataset] Status Report saved → {report_path}")
        return {"detections": detections, "summary": summary}

    def _plot_dataset(self, detections):
        try:
            from src.visualizer import Visualizer
            viz = Visualizer(self.config, "outputs/")
            viz.plot_3d_occupancy(
                detections,
                frame_shape=(480, 640),
                filename="dataset_occupancy_3d.png"
            )
        except Exception as e:
            print(f"[Dataset] Visualization skipped: {e}")