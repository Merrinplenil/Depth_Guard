"""
Depth-Guard: 3D Spatial Occupancy & Hazard Detection System
============================================================
Usage:
    python main.py --mode simulated          # Run on built-in sample datasets
    python main.py --mode dataset            # Process sample_dataset.json
    python main.py --mode image --input path/to/image.jpg
    python main.py --mode webcam             # Live camera feed
"""

import argparse
import sys
from src.pipeline import DepthGuardPipeline


def parse_args():
    parser = argparse.ArgumentParser(
        description="Depth-Guard: 3D Spatial Occupancy & Hazard Detection"
    )
    parser.add_argument(
        "--mode",
        choices=["simulated", "image", "webcam", "dataset"],
        default="simulated",
        help="Run mode: simulated | image | webcam | dataset",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input image (required for --mode image)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/sample_dataset.json",
        help="Path to Dataset A JSON file",
    )
    parser.add_argument(
        "--constraints",
        type=str,
        default="data/constraints.json",
        help="Path to Dataset B constraints JSON",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config file (default: config.yaml)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/",
        help="Directory to save output reports and visualizations",
    )
    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="Disable visualization (headless mode)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.mode == "image" and not args.input:
        print("[ERROR] --input is required when --mode is 'image'")
        sys.exit(1)

    print("\n" + "=" * 55)
    print("   DEPTH-GUARD | 3D Spatial Occupancy System")
    print("=" * 55)
    print(f"   Mode     : {args.mode.upper()}")
    print(f"   Output   : {args.output}")
    print(f"   Visualize: {not args.no_viz}")
    print("=" * 55 + "\n")

    if args.mode == "dataset":
        from src.config_loader import load_config
        from src.dataset_runner import DatasetRunner
        config = load_config(args.config)
        runner = DatasetRunner(config, output_dir=args.output)
        runner.run(
            dataset_path=args.dataset,
            constraints_path=args.constraints,
        )
        return

    pipeline = DepthGuardPipeline(
        config_path=args.config,
        output_dir=args.output,
        visualize=not args.no_viz,
    )

    if args.mode == "simulated":
        pipeline.run_simulated()
    elif args.mode == "image":
        pipeline.run_image(args.input)
    elif args.mode == "webcam":
        pipeline.run_webcam()


if __name__ == "__main__":
    main()