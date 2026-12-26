#!/usr/bin/env python3
"""
RTX 3050 4 GB VRAM-Optimized 28-Class Vision Trainer for HydBot-4W (`ultralytics`).

Trains a lightweight YOLO Nano detector (`yolo11n.pt` or `yolov8n.pt`) across
all 28 semantic Indian gated-society classes defined in
`config/indian_society_v2_catalog.json` (pillars, Indian vehicles, speed breakers,
frameless glass doors, puddles, toddlers/kids/elderly/saree adults, dogs/cats/pet
leashes, rangolis, safety grill doors, barricades, water hoses/EV cables, etc.).

Safe 4 GB VRAM defaults:
  imgsz=640, batch=8, amp=True, workers=2, cache=False, device=0 (auto CPU fallback)

Dataset auto-discovery:
  1. Uses `--data <path/to/dataset.yaml>` if provided and present.
  2. Auto-detects `exports/blender_dataset_v4/dataset.yaml` if present.
  3. Otherwise builds a valid 28-class YOLO train/val dataset & `dataset.yaml`
     directly from `exports/synthetic_dataset_v2/` (remapping legacy 16-class IDs
     into the canonical 28-class Indian Society v2 taxonomy!).

Usage:
  python training/train_vision_yolo.py --epochs 30 --device auto
  python training/train_vision_yolo.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CATALOG_PATH = ROOT / "config" / "indian_society_v2_catalog.json"

# Maps legacy `exports/synthetic_dataset_v2/classes.txt` IDs -> canonical 28-class v2 IDs
LEGACY_V2_CLASS_REMAP: dict[int, int] = {
    0: 0,    # pillar -> pillar
    1: 1,    # car -> car
    2: 2,    # scooter -> scooter
    3: 5,    # speed_breaker -> speed_breaker
    4: 6,    # glass_door -> glass_door
    5: 7,    # puddle -> puddle
    6: 8,    # smart_locker -> smart_locker
    7: 9,    # human_adult -> human_adult
    8: 10,   # human_child -> human_child
    9: 16,   # corridor_clutter -> shoe_rack (corridor clutter)
    10: 18,  # plant -> potted_plant
    11: 21,  # fire_door -> fire_door
    12: 24,  # caution_cone -> caution_cone
    13: 4,   # water_tanker -> water_tanker
    14: 23,  # festival_tent -> barricade (dynamic blockage)
    15: 13,  # stray_dog -> dog
}


def load_28_class_names() -> dict[int, str]:
    """Load exact 28-class taxonomy `{id: name}` from `indian_society_v2_catalog.json`."""
    if CATALOG_PATH.exists():
        cat = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        return {int(c["id"]): str(c["name"]) for c in cat.get("semantic_classes", [])}
    return {
        0: "pillar", 1: "car", 2: "scooter", 3: "auto_rickshaw", 4: "water_tanker",
        5: "speed_breaker", 6: "glass_door", 7: "puddle", 8: "smart_locker",
        9: "human_adult", 10: "human_child", 11: "human_toddler", 12: "human_elderly",
        13: "dog", 14: "cat", 15: "pet_leash_pair", 16: "shoe_rack", 17: "loose_footwear",
        18: "potted_plant", 19: "rangoli_nogo", 20: "safety_grill_door", 21: "fire_door",
        22: "lift_door", 23: "barricade", 24: "caution_cone", 25: "water_hose_or_cable",
        26: "bicycle_or_stroller", 27: "service_cart_or_bin",
    }


def _write_dataset_yaml(yaml_path: Path, dataset_root: Path, class_names: dict[int, str]) -> None:
    lines = [
        f"path: {dataset_root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(class_names)}",
        "names:",
    ]
    for cid in sorted(class_names.keys()):
        lines.append(f"  {cid}: {class_names[cid]}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare_yolo_dataset(
    data_arg: str | None,
    out_yolo_dir: Path,
    val_ratio: float = 0.2,
) -> tuple[Path, dict[str, Any]]:
    """
    Resolve an existing YOLO `dataset.yaml` OR build a canonical 28-class YOLO
    dataset from `exports/blender_dataset_v4/` or `exports/synthetic_dataset_v2/`.
    """
    class_names = load_28_class_names()

    # 1. Explicit --data path
    if data_arg:
        p = Path(data_arg)
        if p.is_file() and p.suffix in (".yaml", ".yml"):
            return (p, {"source": str(p), "auto_generated": False, "num_classes": len(class_names)})
        if p.is_dir() and (p / "dataset.yaml").exists():
            return (p / "dataset.yaml", {"source": str(p / "dataset.yaml"), "auto_generated": False, "num_classes": len(class_names)})

    # 2. Check Blender v4 photorealistic dataset first
    blender_yaml = ROOT / "exports" / "blender_dataset_v4" / "dataset.yaml"
    if blender_yaml.exists():
        return (blender_yaml, {"source": str(blender_yaml), "auto_generated": False, "num_classes": len(class_names)})

    # 3. Auto-build valid 28-class YOLO dataset from `exports/synthetic_dataset_v2/`
    synth_dir = ROOT / "exports" / "synthetic_dataset_v2"
    if not synth_dir.exists():
        raise FileNotFoundError(
            f"No YOLO dataset found at `{data_arg or blender_yaml}` or `{synth_dir}`."
        )

    rgb_files = sorted(synth_dir.glob("frame_*_rgb.png"))
    if not rgb_files:
        rgb_files = sorted(synth_dir.glob("*.png"))
    if not rgb_files:
        raise FileNotFoundError(f"No PNG images found in {synth_dir}")

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out_yolo_dir / sub).mkdir(parents=True, exist_ok=True)

    # Check if legacy 16-class classes.txt is present -> remap to 28-class IDs
    legacy_classes_file = synth_dir / "classes.txt"
    remap_legacy = legacy_classes_file.exists() and len(legacy_classes_file.read_text(encoding="utf-8").splitlines()) <= 18

    n_val = max(1, int(round(len(rgb_files) * val_ratio))) if len(rgb_files) > 1 else 0
    train_count = 0
    val_count = 0
    total_boxes = 0

    for idx, img_path in enumerate(rgb_files):
        split = "val" if (idx >= len(rgb_files) - n_val and n_val > 0) else "train"
        stem = img_path.name.replace("_rgb.png", "")
        dst_img = out_yolo_dir / "images" / split / f"{stem}.png"
        if not dst_img.exists():
            shutil.copy2(img_path, dst_img)

        src_lbl = synth_dir / "labels" / f"{stem}.txt"
        dst_lbl = out_yolo_dir / "labels" / split / f"{stem}.txt"
        remapped_lines: list[str] = []
        if src_lbl.exists():
            for raw_line in src_lbl.read_text(encoding="utf-8").splitlines():
                parts = raw_line.strip().split()
                if len(parts) != 5:
                    continue
                old_cid = int(parts[0])
                new_cid = LEGACY_V2_CLASS_REMAP.get(old_cid, old_cid) if remap_legacy else old_cid
                if 0 <= new_cid < len(class_names):
                    remapped_lines.append(f"{new_cid} {parts[1]} {parts[2]} {parts[3]} {parts[4]}")
                    total_boxes += 1
        dst_lbl.write_text("\n".join(remapped_lines) + ("\n" if remapped_lines else ""), encoding="utf-8")

        if split == "train":
            train_count += 1
        else:
            val_count += 1

    yaml_path = out_yolo_dir / "dataset.yaml"
    _write_dataset_yaml(yaml_path, out_yolo_dir, class_names)

    info = {
        "source": str(synth_dir),
        "auto_generated": True,
        "dataset_yaml": str(yaml_path),
        "num_classes": len(class_names),
        "remapped_legacy_16_to_28": remap_legacy,
        "train_images": train_count,
        "val_images": val_count,
        "total_bboxes": total_boxes,
    }
    return (yaml_path, info)


def resolve_yolo_device(device_arg: str) -> tuple[str | int, str]:
    """Select GPU 0 (RTX 3050 4GB) when CUDA is available, else 'cpu'."""
    try:
        import torch

        has_cuda = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if has_cuda else "CPU"
    except Exception:
        has_cuda = False
        gpu_name = "CPU"

    if device_arg == "auto":
        return (0 if has_cuda else "cpu", gpu_name)
    if device_arg in ("0", "cuda", "cuda:0"):
        if has_cuda:
            return (0, gpu_name)
        print("[train_vision_yolo] Warning: CUDA requested but unavailable; falling back to CPU.")
        return ("cpu", "CPU")
    return (device_arg, gpu_name)


def build_vram_safe_train_kwargs(
    dataset_yaml: Path,
    epochs: int,
    imgsz: int,
    batch: int,
    device: str | int,
    project_dir: Path,
    run_name: str,
) -> dict[str, Any]:
    """Safe 4 GB RTX 3050 Laptop GPU Ultralytics training configuration."""
    return {
        "data": str(dataset_yaml),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "amp": (device != "cpu"),     # FP16 AMP cuts 4 GB VRAM usage nearly in half!
        "workers": 2,                 # Safe Windows DataLoader workers without RAM bloat
        "cache": False,               # Avoid caching frames in 4 GB VRAM / tight RAM
        "mosaic": 0.8,
        "hsv_h": 0.02,                # Hyderabad noon/sunset/monsoon/B1 lighting jitter
        "hsv_s": 0.60,
        "hsv_v": 0.45,
        "degrees": 4.0,
        "translate": 0.10,
        "scale": 0.35,
        "fliplr": 0.50,
        "patience": 15,
        "project": str(project_dir),
        "name": run_name,
        "exist_ok": True,
        "verbose": True,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RTX 3050 4GB 28-Class HydBot-4W Vision Trainer (Ultralytics YOLO).")
    p.add_argument("--model", type=str, default="yolo11n.pt", help="Pretrained YOLO nano weights (yolo11n.pt or yolov8n.pt).")
    p.add_argument("--data", type=str, default=None, help="Path to dataset.yaml (auto-builds from synthetic_dataset_v2 if omitted).")
    p.add_argument("--epochs", type=int, default=30, help="Training epochs.")
    p.add_argument("--imgsz", type=int, default=640, help="Input resolution (640 fits comfortably in 4 GB VRAM).")
    p.add_argument("--batch", type=int, default=8, help="Batch size tuned for RTX 3050 4 GB VRAM.")
    p.add_argument("--device", type=str, default="auto", help="CUDA device ('0', 'auto', or 'cpu').")
    p.add_argument("--dry-run", action="store_true", help="Prepare dataset & validate 4 GB VRAM config without running training.")
    p.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT / "training" / "checkpoints"),
        help="Output directory for best weights and vision_metrics.json.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    yolo_dataset_dir = ROOT / "exports" / "yolo_dataset_28cls"
    dataset_yaml, ds_info = prepare_yolo_dataset(args.data, yolo_dataset_dir)
    device, gpu_name = resolve_yolo_device(args.device)

    train_kwargs = build_vram_safe_train_kwargs(
        dataset_yaml=dataset_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project_dir=ROOT / "training" / "runs_vision",
        run_name="hydbot_28cls_rtx3050",
    )

    print(f"[train_vision_yolo] Dataset YAML: {dataset_yaml}")
    print(f"[train_vision_yolo] Dataset Info: {json.dumps(ds_info)}")
    print(f"[train_vision_yolo] Target Device: {device} ({gpu_name}) | batch={args.batch} imgsz={args.imgsz} amp={train_kwargs['amp']}")

    metrics_path = out_dir / "vision_metrics.json"
    best_dest = out_dir / "hydbot_vision_best.pt"

    if args.dry_run:
        ultralytics_ver = "not_installed"
        try:
            import ultralytics

            ultralytics_ver = getattr(ultralytics, "__version__", "installed")
        except ImportError:
            pass

        metrics = {
            "mode": "dry_run",
            "model_backbone": args.model,
            "ultralytics_version": ultralytics_ver,
            "device": str(device),
            "gpu_name": gpu_name,
            "vram_profile": "RTX_3050_4GB_SAFE",
            "train_config": {k: str(v) if isinstance(v, Path) else v for k, v in train_kwargs.items()},
            "dataset": ds_info,
            "best_weights_path": str(best_dest),
            "status": "validated_ready_for_gpu_training",
        }
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"[train_vision_yolo] Dry-run validated! Saved config & dataset report -> {metrics_path}")
        return

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "ultralytics is not installed in this Python environment. "
            "Install it with `pip install ultralytics` or run with `--dry-run`."
        ) from exc

    t0 = time.perf_counter()
    # Try requested model (e.g. yolo11n.pt), fallback cleanly to yolov8n.pt if unavailable
    model_name = args.model
    try:
        model = YOLO(model_name)
    except Exception:
        if model_name != "yolov8n.pt":
            print(f"[train_vision_yolo] Could not load {model_name}; falling back to yolov8n.pt.")
            model_name = "yolov8n.pt"
            model = YOLO(model_name)
        else:
            raise

    results = model.train(**train_kwargs)
    elapsed = time.perf_counter() - t0

    # Copy best weights to canonical checkpoint location
    save_dir = Path(getattr(results, "save_dir", train_kwargs["project"]))
    cand_best = save_dir / "weights" / "best.pt"
    if not cand_best.exists():
        cand_best = save_dir / "weights" / "last.pt"
    if cand_best.exists():
        shutil.copy2(cand_best, best_dest)
        print(f"[train_vision_yolo] Saved best weights -> {best_dest}")

    res_dict = getattr(results, "results_dict", {}) or {}
    metrics = {
        "mode": "trained",
        "model_backbone": model_name,
        "device": str(device),
        "gpu_name": gpu_name,
        "vram_profile": "RTX_3050_4GB_SAFE",
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "amp": train_kwargs["amp"],
        "dataset": ds_info,
        "wall_time_s": round(elapsed, 2),
        "best_weights_path": str(best_dest) if best_dest.exists() else "",
        "mAP50": round(float(res_dict.get("metrics/mAP50(B)", 0.0)), 4),
        "mAP50_95": round(float(res_dict.get("metrics/mAP50-95(B)", 0.0)), 4),
        "precision": round(float(res_dict.get("metrics/precision(B)", 0.0)), 4),
        "recall": round(float(res_dict.get("metrics/recall(B)", 0.0)), 4),
        "raw_results": {str(k): round(float(v), 5) for k, v in res_dict.items() if isinstance(v, (int, float))},
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[train_vision_yolo] Saved vision metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
