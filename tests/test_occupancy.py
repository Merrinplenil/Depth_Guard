"""
test_occupancy.py — Unit tests for OccupancyEngine rules

Run with:  python -m pytest tests/test_occupancy.py -v
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from src.occupancy_engine import OccupancyEngine
from src.detector import Detection

# ── Fixtures ────────────────────────────────────────────

CONFIG = {
    "capacity": {
        "CRITICAL_DISTANCE": 1.0,
        "MIN_VOLUME_SIZE": 20,
        "MAX_OBJECTS": 10,
    },
    "camera": {
        "fx": 525.0,
        "fy": 525.0,
        "cx": 320.0,
        "cy": 240.0,
    },
}


def make_detection(label="person", conf=0.9, bbox=(100, 100, 300, 400),
                   depth=0.0, volume=0.0):
    d = Detection(
        object_id="TEST_001",
        label=label,
        confidence=conf,
        bbox=bbox,
        bbox_pixels=bbox,
        depth_m=depth,
        volume_cm3=volume,
    )
    return d


# ── Tests ────────────────────────────────────────────────

class TestClassifyRules:
    engine = OccupancyEngine(CONFIG)

    def test_hazard_when_too_close(self):
        """Object within critical distance and large enough → HAZARD."""
        det = make_detection(depth=0.5, volume=500.0)
        assert self.engine.classify(det) == "HAZARD"

    def test_safe_when_far_enough(self):
        """Object beyond critical distance and large enough → SAFE."""
        det = make_detection(depth=2.0, volume=500.0)
        assert self.engine.classify(det) == "SAFE"

    def test_ignore_when_too_small(self):
        """Object below MIN_VOLUME_SIZE → IGNORE regardless of depth."""
        det = make_detection(depth=0.3, volume=5.0)  # even very close
        assert self.engine.classify(det) == "IGNORE"

    def test_boundary_exactly_at_critical_distance(self):
        """Exactly AT critical distance → SAFE (not strictly less than)."""
        det = make_detection(depth=1.0, volume=500.0)
        assert self.engine.classify(det) == "SAFE"

    def test_just_inside_critical_distance(self):
        """Just inside critical distance → HAZARD."""
        det = make_detection(depth=0.99, volume=500.0)
        assert self.engine.classify(det) == "HAZARD"

    def test_exactly_at_min_volume(self):
        """Volume exactly at MIN_VOLUME_SIZE (20 cm³) — not below → SAFE."""
        det = make_detection(depth=2.0, volume=20.0)
        assert self.engine.classify(det) == "SAFE"

    def test_zero_volume(self):
        """Zero volume → IGNORE."""
        det = make_detection(depth=0.1, volume=0.0)
        assert self.engine.classify(det) == "IGNORE"


class TestVolumeEstimation:
    engine = OccupancyEngine(CONFIG)

    def test_volume_increases_with_depth(self):
        """Deeper objects appear larger — volume should be greater at depth=3 vs depth=1."""
        det = make_detection(bbox=(100, 100, 200, 300))
        vol_near = self.engine.estimate_volume(det, depth_m=1.0)
        vol_far  = self.engine.estimate_volume(det, depth_m=3.0)
        assert vol_far > vol_near

    def test_volume_positive(self):
        """Volume must always be positive."""
        det = make_detection(bbox=(50, 50, 150, 250))
        vol = self.engine.estimate_volume(det, depth_m=2.0)
        assert vol > 0

    def test_volume_zero_size_bbox(self):
        """Degenerate bbox (zero area) should not crash."""
        det = make_detection(bbox=(100, 100, 100, 100))
        vol = self.engine.estimate_volume(det, depth_m=2.0)
        assert vol >= 0


class TestSceneSummary:
    engine = OccupancyEngine(CONFIG)

    def _make_enriched(self, statuses):
        dets = []
        for i, s in enumerate(statuses):
            d = make_detection(depth=0.5 if s == "HAZARD" else 2.0,
                               volume=500.0 if s != "IGNORE" else 1.0)
            d.object_id = f"OBJ_{i:03d}"
            d.status = s
            dets.append(d)
        return dets

    def test_summary_counts(self):
        dets = self._make_enriched(["HAZARD", "SAFE", "SAFE", "IGNORE"])
        summary = self.engine.scene_summary(dets)
        assert summary["total_objects"] == 4
        assert summary["hazard_count"]  == 1
        assert summary["safe_count"]    == 2
        assert summary["ignored_count"] == 1

    def test_scene_alert_when_hazard(self):
        dets = self._make_enriched(["HAZARD", "SAFE"])
        summary = self.engine.scene_summary(dets)
        assert summary["scene_alert"] is True

    def test_no_scene_alert_without_hazard(self):
        dets = self._make_enriched(["SAFE", "SAFE"])
        summary = self.engine.scene_summary(dets)
        assert summary["scene_alert"] is False

    def test_overcrowding_flag(self):
        dets = self._make_enriched(["SAFE"] * 11)
        summary = self.engine.scene_summary(dets)
        assert summary["overcrowded"] is True

    def test_no_overcrowding_within_limit(self):
        dets = self._make_enriched(["SAFE"] * 5)
        summary = self.engine.scene_summary(dets)
        assert summary["overcrowded"] is False
