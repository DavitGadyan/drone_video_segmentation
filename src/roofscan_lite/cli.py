from __future__ import annotations

import argparse
from pathlib import Path

from roofscan_lite.config import load_config
from roofscan_lite.pipeline import run_demo
from roofscan_lite.train_yolo import train_yolo


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RoofScan Lite sample CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="Run the synthetic roof-triage demo")
    demo.add_argument("--config", required=True, help="Path to the YAML config file")

    yolo = subparsers.add_parser("train-yolo", help="Train a YOLO11 segmentation model")
    yolo.add_argument("--data", required=True, help="Ultralytics dataset YAML")
    yolo.add_argument("--model", default="yolo11n-seg.pt", help="YOLO11 checkpoint")
    yolo.add_argument("--epochs", type=int, default=50, help="Training epochs")
    yolo.add_argument("--imgsz", type=int, default=1024, help="Training tile size")
    yolo.add_argument("--project", default="runs/roofscan", help="Output directory")

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "demo":
        config = load_config(args.config)
        planes, property_scores = run_demo(config)
        print(f"Generated {len(planes)} roof planes")
        print(f"Scored {len(property_scores)} properties")
        print(f"GeoJSON: {Path(config.outputs.planes_geojson)}")
        print(f"Scores: {Path(config.outputs.property_scores_json)}")
        return

    if args.command == "train-yolo":
        train_yolo(
            data_yaml=args.data,
            model_name=args.model,
            epochs=args.epochs,
            image_size=args.imgsz,
            project_dir=args.project,
        )
        return

    parser.error(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
