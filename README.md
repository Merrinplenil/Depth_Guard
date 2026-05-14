# Depth-Guard
### 3D Spatial Occupancy & Hazard Detection System

Depth-Guard uses monocular depth estimation (MiDaS) and real-time object detection (YOLOv8) to identify objects, estimate their 3D position and volume, and classify each as **HAZARD**, **SAFE**, or **IGNORE** based on configurable spatial rules.

---

## Architecture

```
Input (image / webcam / simulation / dataset)
        |
        v
+---------------+     +------------------+
|  ObjectDetect |     |  DepthEstimator  |
|  (YOLOv8)    |     |  (MiDaS)         |
|  -> bboxes   |     |  -> depth map    |
+------+--------+     +--------+---------+
       |                       |
       +----------+------------+
                  v
        +------------------+
        |  OccupancyEngine |
        |  volume estimate |
        |  HAZARD/SAFE/    |
        |  IGNORE rules    |
        +------+-----------+
               |
       +-------+--------+
       v                v
  Reporter          Visualizer
  (JSON/CSV)    (OpenCV + 3D plot)
```

---

## Rules Engine (Dataset B)

| Parameter | Value | Logic |
|---|---|---|
| `CRITICAL_DISTANCE` | 1.0 m | Object closer than this -> **HAZARD** |
| `MIN_VOLUME_SIZE` | 20 cm3 | Object smaller than this -> **IGNORE** |
| `MAX_OBJECTS` | 10 | More objects than this -> overcrowding alert |
| `ZONES` | Zone A (0-2m) / Zone B (2m+) | Categorize by depth range |

## Volume Estimation (Pinhole Camera Model)

```
real_width  = (pixel_width  / fx) x depth
real_height = (pixel_height / fy) x depth
real_depth  = min(real_width, real_height) x 0.5
volume_cm3  = real_width x real_height x real_depth x 1,000,000
```

---

## Setup

```bash
# 1. Open project in VS Code
cd depth_guard

# 2. Create virtual environment
python -m venv venv

# 3. Activate (Windows)
venv\Scripts\activate
# or use directly without activating:
# venv\Scripts\python.exe main.py ...

# 4. Install dependencies
pip install -r requirements.txt
```

---

## Usage

```bash
# Dataset mode — process Dataset A + B JSON files (matches challenge spec)
venv\Scripts\python.exe main.py --mode dataset

# Simulated mode — synthetic scene, no camera needed
venv\Scripts\python.exe main.py --mode simulated

# Single image
venv\Scripts\python.exe main.py --mode image --input photo.jpg

# Live webcam (press Q to quit)
venv\Scripts\python.exe main.py --mode webcam

# Headless — save outputs without display window
venv\Scripts\python.exe main.py --mode image --input photo.jpg --no-viz

# Custom dataset paths
venv\Scripts\python.exe main.py --mode dataset --dataset data/sample_dataset.json --constraints data/constraints.json
```

---

## Sample Datasets

### Dataset A — `data/sample_dataset.json`
Simulates what the AI sees in a single frame:

| Object ID | Label | Bounding Box | Depth |
|---|---|---|---|
| Obj_101 | Cardboard Box | [100, 200, 50, 50] | 0.8m |
| Obj_102 | Human | [400, 150, 60, 180] | 2.5m |
| Obj_103 | Pallet | [600, 500, 100, 30] | 1.2m |
| Obj_104 | Small Tool | [250, 300, 10, 10] | 0.5m |

### Dataset B — `data/constraints.json`
Rules the AI must follow:

| Parameter | Value |
|---|---|
| CRITICAL_DISTANCE | 1.0m |
| MIN_VOLUME_SIZE | 20 cm3 |
| MAX_OBJECTS | 10 |

---

## Output

After each run, `outputs/` contains:

| File | Description |
|---|---|
| `*_annotated.jpg` | Frame with bounding boxes, depth labels, status overlay |
| `*_occupancy_3d.png` | 3D scatter plot of all objects in space |
| `status_report.json` | Full structured status report (dataset mode) |
| `report_*.json` | Full structured status report (other modes) |

### Sample Console Output (Dataset Mode)

```
Frame Analysis:
----------------------------------------------------------------------
ID          Label            Conf   Depth       Volume   Status
----------------------------------------------------------------------
Obj_101     Cardboard Box    1.00   0.80m      125.0cm3  [HAZARD]
Obj_104     Small Tool       1.00   0.50m       10.0cm3  [IGNORE]
Obj_103     Pallet           1.00   1.20m     3000.0cm3  [SAFE]
Obj_102     Human            1.00   2.50m    10800.0cm3  [SAFE]
----------------------------------------------------------------------

  Total: 4  |  HAZARD: 1  |  SAFE: 2  |  IGNORED: 1

  WARNING: HAZARD OBJECTS DETECTED IN CRITICAL ZONE
  [BLOCKED] Loading Zone Blocked
```

### Sample JSON Report

```json
{
  "report_meta": {
    "timestamp": "2026-05-13T12:39:42",
    "source": "dataset",
    "constraints": {
      "CRITICAL_DISTANCE_m": 1.0,
      "MIN_VOLUME_SIZE_cm3": 20
    }
  },
  "scene_summary": {
    "total_objects": 4,
    "hazard_count": 1,
    "safe_count": 2,
    "ignored_count": 1,
    "scene_alert": true,
    "overcrowded": false,
    "final_decision": "[BLOCKED] Loading Zone Blocked"
  },
  "detections": [
    {"object_id": "Obj_101", "label": "Cardboard Box", "depth_m": 0.8, "volume_cm3": 125.0, "status": "HAZARD"},
    {"object_id": "Obj_104", "label": "Small Tool", "depth_m": 0.5, "volume_cm3": 10.0, "status": "IGNORE"},
    {"object_id": "Obj_103", "label": "Pallet", "depth_m": 1.2, "volume_cm3": 3000.0, "status": "SAFE"},
    {"object_id": "Obj_102", "label": "Human", "depth_m": 2.5, "volume_cm3": 10800.0, "status": "SAFE"}
  ]
}
```

---

## Config Tuning (`config.yaml`)

```yaml
capacity:
  CRITICAL_DISTANCE: 1.0    # metres -- tighten to 0.5 for strict safety
  MIN_VOLUME_SIZE: 20       # cm3  -- lower to catch smaller objects
  MAX_OBJECTS: 10           # overcrowding threshold

depth:
  model: "MiDaS_small"      # swap to DPT_Large for higher accuracy (slower)
  scale_factor: 5.0         # adjust if depth values seem off

detection:
  confidence: 0.4           # lower -> catch more objects (more false positives)
```

---

## Project Structure

```
depth_guard/
├── main.py                   # Entry point (argparse)
├── config.yaml               # All tunable parameters
├── requirements.txt
├── data/
│   ├── sample_dataset.json   # Dataset A -- objects + depth (challenge spec)
│   └── constraints.json      # Dataset B -- rules (challenge spec)
├── src/
│   ├── pipeline.py           # Orchestrator
│   ├── dataset_runner.py     # Dataset A+B processor
│   ├── detector.py           # YOLOv8 wrapper
│   ├── depth_estimator.py    # MiDaS wrapper
│   ├── occupancy_engine.py   # Volume estimation + rules
│   ├── visualizer.py         # OpenCV + Matplotlib 3D
│   ├── reporter.py           # JSON/CSV output
│   └── config_loader.py      # YAML config loader
├── outputs/                  # Auto-created on first run
└── tests/
    └── test_occupancy.py     # Unit tests (15 tests, all passing)
```

---

## Tech Stack

| Layer | Library |
|---|---|
| Object Detection | YOLOv8 (ultralytics) |
| Depth Estimation | MiDaS (torch hub) |
| Image Processing | OpenCV |
| 3D Visualization | Matplotlib (mpl_toolkits) |
| Numerics | NumPy |
| Config | PyYAML |

---

## Run Modes Summary

| Mode | Command | Use Case |
|---|---|---|
| `dataset` | `--mode dataset` | Process challenge Dataset A + B |
| `simulated` | `--mode simulated` | Quick demo, no camera needed |
| `image` | `--mode image --input photo.jpg` | Test on any real photo |
| `webcam` | `--mode webcam` | Live real-time detection |

---

## Fallback / Offline Mode

If `torch` or `ultralytics` are not installed, the system automatically falls back to simulated depth maps and mock detections — so the full pipeline and rules engine can be demonstrated without GPU or internet access.