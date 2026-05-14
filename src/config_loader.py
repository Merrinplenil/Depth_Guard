"""
config_loader.py — Load and validate config.yaml
"""

import yaml
from pathlib import Path


DEFAULT_CONFIG = {
    "capacity": {
        "CRITICAL_DISTANCE": 1.0,
        "MIN_VOLUME_SIZE": 20,
        "MAX_OBJECTS": 10,
    },
    "depth": {
        "model": "MiDaS_small",
        "scale_factor": 5.0,
        "min_depth": 0.2,
        "max_depth": 10.0,
    },
    "detection": {
        "model": "yolov8n.pt",
        "confidence": 0.4,
        "iou_threshold": 0.45,
    },
    "camera": {
        "fx": 525.0,
        "fy": 525.0,
        "cx": 320.0,
        "cy": 240.0,
    },
    "output": {
        "save_report": True,
        "save_visualization": True,
        "report_format": "json",
    },
}


def load_config(config_path: str = "config.yaml") -> dict:
    """Load config from YAML, falling back to defaults for missing keys."""
    config = DEFAULT_CONFIG.copy()

    path = Path(config_path)
    if path.exists():
        with open(path, "r") as f:
            user_config = yaml.safe_load(f) or {}
        # Deep merge
        for section, values in user_config.items():
            if section in config and isinstance(values, dict):
                config[section].update(values)
            else:
                config[section] = values
        print(f"[Config] Loaded from {config_path}")
    else:
        print(f"[Config] {config_path} not found — using defaults")

    return config
