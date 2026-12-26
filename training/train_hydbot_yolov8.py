#!/usr/bin/env python3
"""
1-Command YOLOv8-Nano / YOLOv8-Small Training & Jetson Orin Nano Export Script
for HydBot-4W (14-Class Real + Synthetic Indian Gated-Society Dataset).

Usage (on GeForce laptop or Cloud GPU / Colab):
  pip install ultralytics
  python3 training/train_hydbot_yolov8.py --data /path/to/HydBot_4W_YOLOv8_Dataset_v1/data.yaml --epochs 60
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HydBot-4W 14-class YOLOv8 camera detector.")
    parser.add_argument("--data", type=str, required=True, help="Path to HydBot_4W_YOLOv8_Dataset_v1/data.yaml")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Pretrained backbone (yolov8n.pt or yolov8s.pt)")
    parser.add_argument("--epochs", type=int, default=60, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input resolution (640 optimal for Jetson Orin Nano)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (use 8 for 4GB VRAM, 16-32 for 8GB+)")
    parser.add_argument("--project", type=str, default="runs/hydbot_vision", help="Output run directory")
    parser.add_argument("--export-onnx", action="store_true", help="Export FP16/INT8-ready ONNX for Jetson TensorRT")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name="hydbot_4w_14class_v1",
        # Domain-aware augmentations tuned for Hyderabad noon glare, night Cellar B1 & speed-breaker vibration
        hsv_h=0.015,
        hsv_s=0.65,
        hsv_v=0.55,       # Strong brightness swings (100k lux noon <-> dark Cellar B1!)
        degrees=3.0,      # Mild camera tilt jitter on ramps
        translate=0.10,
        scale=0.50,
        fliplr=0.50,      # Mirror flip doubles effective dataset
        mosaic=1.0,       # Dense crowd & tiny distant obstacle detection
        close_mosaic=10,
        patience=20,
        workers=4,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\nTraining complete! Best weights: {best_pt}")

    # Evaluate on 100% REAL held-out test split
    best_model = YOLO(str(best_pt))
    metrics = best_model.val(data=args.data, split="test")
    print(f"Real Held-Out Test Set -> mAP50: {metrics.box.map50:.4f} | mAP50-95: {metrics.box.map:.4f}")

    if args.export_onnx:
        onnx_path = best_model.export(format="onnx", imgsz=args.imgsz, simplify=True, half=False)
        print(f"Exported Jetson TensorRT-ready ONNX: {onnx_path}")


if __name__ == "__main__":
    main()
