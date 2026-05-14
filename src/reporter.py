"""
reporter.py — Generate JSON / CSV status reports from processed detections
"""

import json
import csv
import os
from datetime import datetime
from typing import List
from src.detector import Detection


class Reporter:
    def __init__(self, config: dict, output_dir: str = "outputs/"):
        self.config = config
        self.output_dir = output_dir
        self.fmt = config["output"].get("report_format", "json")
        os.makedirs(output_dir, exist_ok=True)

    def _build_report(self, detections: List[Detection], summary: dict,
                      source: str = "unknown") -> dict:
        return {
            "report_meta": {
                "timestamp": datetime.now().isoformat(),
                "source": source,
                "constraints": {
                    "CRITICAL_DISTANCE_m": self.config["capacity"]["CRITICAL_DISTANCE"],
                    "MIN_VOLUME_SIZE_cm3": self.config["capacity"]["MIN_VOLUME_SIZE"],
                },
            },
            "scene_summary": {
                **summary,
                "final_decision": "Loading Zone Blocked" if summary["scene_alert"] else "Loading Zone Clear",
            },
            "detections": [
                {
                    "object_id": d.object_id,
                    "label": d.label,
                    "confidence": round(d.confidence, 3),
                    "depth_m": d.depth_m,
                    "volume_cm3": d.volume_cm3,
                    "status": d.status,
                    "bbox": list(d.bbox),
                }
                for d in detections
            ],
        }

    def save(self, detections: List[Detection], summary: dict,
             source: str = "unknown", filename: str = None) -> str:
        report = self._build_report(detections, summary, source)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        if self.fmt == "csv":
            fname = filename or f"report_{ts}.csv"
            path = os.path.join(self.output_dir, fname)
            self._save_csv(report["detections"], path)
        else:
            fname = filename or f"report_{ts}.json"
            path = os.path.join(self.output_dir, fname)
            self._save_json(report, path)

        return path

    def _save_json(self, report: dict, path: str):
        with open(path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"[Reporter] JSON report saved → {path}")

    def _save_csv(self, detections: list, path: str):
        if not detections:
            return
        keys = detections[0].keys()
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(detections)
        print(f"[Reporter] CSV report saved → {path}")

    def print_table(self, detections: List[Detection], summary: dict):
        """Pretty-print results to console."""
        print("\n" + "─" * 72)
        print(f"{'ID':<10} {'Label':<14} {'Conf':>5}  {'Depth':>7}  {'Volume':>10}  {'Status'}")
        print("─" * 72)
        for d in detections:
            status_icon = {"HAZARD": "🔴", "SAFE": "🟢", "IGNORE": "🟡"}.get(d.status, "⚪")
            print(
                f"{d.object_id:<10} {d.label:<14} {d.confidence:>5.2f}  "
                f"{d.depth_m:>6.2f}m  {d.volume_cm3:>9.1f}cm³  "
                f"{status_icon} {d.status}"
            )
        print("─" * 72)
        print(f"\n  Total: {summary['total_objects']}  |  "
              f"🔴 HAZARD: {summary['hazard_count']}  |  "
              f"🟢 SAFE: {summary['safe_count']}  |  "
              f"🟡 IGNORED: {summary['ignored_count']}")
        if summary["scene_alert"]:
            print("\n  ⚠️  ALERT: HAZARD OBJECTS DETECTED IN CRITICAL ZONE")
            print("Loading Zone Blocked")
        if summary["overcrowded"]:
            print("  ⚠️  ALERT: SCENE OVERCROWDING DETECTED")
        print()
