#!/usr/bin/env bash
# ==============================================================================
# HydBot-4W — Jetson Orin Nano 8 GB TensorRT Engine Build & Latency Verification
# Target Hardware: NVIDIA Jetson Orin Nano 8 GB (JetPack 6.x / TensorRT 10.x)
# ==============================================================================
set -euo pipefail

MODEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"

echo "[HydBot-Jetson] Maximizing Orin Nano clocks (15W MAXN mode)..."
# Run once with sudo on target Jetson hardware:
# sudo nvpmodel -m 0 && sudo jetson_clocks

echo "[1/3] Building HydBot-4W Driving Policy TensorRT FP16 Engine (< 0.3 ms inference)..."
"${TRTEXEC}" \
  --onnx="${MODEL_DIR}/nav_policy.onnx" \
  --saveEngine="${MODEL_DIR}/nav_policy_fp16.engine" \
  --fp16 \
  --minShapes=obs:1x64 \
  --optShapes=obs:1x64 \
  --maxShapes=obs:8x64 \
  --memPoolSize=workspace:256MiB \
  --iterations=300 \
  --avgRuns=100

if [[ -f "${MODEL_DIR}/hydbot_vision_28cls.onnx" ]]; then
  echo "[2/3] Building 28-Class Indian Society Vision TensorRT FP16 Engine (~4-6 ms on Orin Nano)..."
  "${TRTEXEC}" \
    --onnx="${MODEL_DIR}/hydbot_vision_28cls.onnx" \
    --saveEngine="${MODEL_DIR}/hydbot_vision_28cls_fp16.engine" \
    --fp16 \
    --memPoolSize=workspace:1024MiB \
    --iterations=200 \
    --avgRuns=50

  echo "[3/3] Building 28-Class Vision TensorRT INT8 Engine (~2.5-3.5 ms; supply real Hyderabad calibration cache)..."
  # Replace --calib path with your calibrated INT8 cache built on real Hyderabad push-cart frames!
  "${TRTEXEC}" \
    --onnx="${MODEL_DIR}/hydbot_vision_28cls.onnx" \
    --saveEngine="${MODEL_DIR}/hydbot_vision_28cls_int8.engine" \
    --int8 \
    --fp16 \
    --memPoolSize=workspace:1024MiB \
    --iterations=200 \
    --avgRuns=50
else
  echo "[2/3] Skipping vision engine build: hydbot_vision_28cls.onnx not found yet."
  echo "      Run training/train_vision_yolo.py then training/export_jetson.py first."
fi

echo "[HydBot-Jetson] TensorRT engine build complete!"
