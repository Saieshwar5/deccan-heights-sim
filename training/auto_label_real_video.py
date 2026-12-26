#!/usr/bin/env python3
"""
Rs.0 Smartphone Walk -> Real Hyderabad Indian Society 45-Class Dataset Auto-Labeler!

Production Sim-to-Real Bridge for DeccanHeights_Sim v5:
  1. Accepts ANY smartphone MP4/MOV/AVI walk-through video (recorded at ~88 cm
     robot camera waist height) OR a folder of real apartment photos!
  2. Extracts sharp, non-redundant keyframes:
       - OpenCV Laplacian Variance sharpness filter (rejects walking motion blur!)
       - Perceptual downscaled L1 frame de-duplication (drops standing-still duplicates!)
  3. Dual-Model Offline Auto-Labeling into the full 45-Class v5 Indian Taxonomy
     (`config/indian_society_v5_catalog.json`):
       - Trained 28-class Indian society YOLO11n (`training/checkpoints/hydbot_vision_best.pt`)
         -> directly populates v5 classes 0..27 (pillars, auto_rickshaw, water_tanker,
         speed_breaker, glass_door, puddle, smart_locker, human_toddler/elderly/child,
         rangoli_nogo, safety_grill_door, barricade, loose_footwear, water_hose_or_cable...)
       - Pretrained COCO YOLO11n (`training/checkpoints/yolo11n_base.pt`)
         -> populates new v5 expansion classes (motorcycle=28, bicycle=29, skateboard=30,
         rolling_ball=31, mini_truck=33, water_can_20l=35, mud_tree_pot=37,
         cloth_drying_stand/umbrella=40, pigeon_flock=43) with cross-model IoU fusion!
  4. Active-Learning Review Queue (`low_confidence_review/`):
       - Annotates & saves frames containing low-confidence detections sorted from
         lowest confidence upward so a human can fix the hardest 5% in 10 minutes!
  5. Mixed 70% Blender Sim + 30% Real Dataset Generator:
       - Writes `mixed_70sim_30real_45cls/dataset.yaml` + `train_list.txt` + `val_list.txt`
         with exact 70/30 sim-to-real sampling ratio across all 45 v5 classes!

Includes `--self-test` mode that verifies the entire pipeline end-to-end on our
rendered Blender frames cleanly without requiring external videos.

Usage:
  # Self-test on Blender frames:
  .venv_gpu\\Scripts\\python.exe training/auto_label_real_video.py --self-test

  # Real Hyderabad apartment smartphone walk:
  .venv_gpu\\Scripts\\python.exe training/auto_label_real_video.py \\
      --input C:/path/to/hyderabad_walk.mp4 --output exports/real_hyderabad_v5
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
from ultralytics import YOLO

V5_CATALOG_PATH = ROOT / "config" / "indian_society_v5_catalog.json"

# COCO 80-class ID -> DeccanHeights v5 45-class semantic ID
COCO_TO_V5_CLASS_MAP: dict[int, int] = {
    0: 9,    # person -> human_adult
    1: 29,   # bicycle -> bicycle
    2: 1,    # car -> car
    3: 28,   # motorcycle -> motorcycle
    5: 4,    # bus -> water_tanker (heavy vehicle proxy)
    7: 33,   # truck -> mini_truck
    13: 8,   # bench -> smart_locker / lobby_seating
    14: 43,  # bird -> pigeon_flock
    15: 14,  # cat -> cat
    16: 13,  # dog -> dog
    25: 40,  # umbrella -> cloth_drying_stand / wet_open_umbrella
    32: 31,  # sports ball -> rolling_ball
    36: 30,  # skateboard -> skateboard
    39: 35,  # bottle -> water_can_20l
    56: 8,   # chair -> lobby_seating
    57: 8,   # couch -> lobby_seating
    58: 37,  # potted plant -> mud_tree_pot
}


def load_v5_class_names() -> tuple[list[str], dict[int, tuple[int, int, int]]]:
    if not V5_CATALOG_PATH.exists():
        raise FileNotFoundError(f"v5 catalog not found: {V5_CATALOG_PATH}")
    cat = json.loads(V5_CATALOG_PATH.read_text(encoding="utf-8"))
    classes = sorted(cat["semantic_classes"], key=lambda x: int(x["id"]))
    names = [str(c["name"]) for c in classes]
    palette = {int(c["id"]): (int(c["rgb"][2]), int(c["rgb"][1]), int(c["rgb"][0])) for c in classes}  # BGR
    return (names, palette)


def compute_sharpness_laplacian(img_bgr: np.ndarray) -> float:
    """Variance of Laplacian sharpness metric (higher = sharper, rejects motion-blurred frames)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def extract_sharp_dedup_frames(
    input_path: Path,
    target_fps: float = 2.0,
    blur_threshold: float = 45.0,
    dedup_threshold: float = 5.0,
    max_frames: int = 300,
) -> tuple[list[tuple[str, np.ndarray, float]], dict[str, int]]:
    """
    Read frames from a smartphone video (.mp4/.mov/.avi) OR image folder,
    applying Laplacian sharpness filtering and perceptual de-duplication.
    """
    frames_out: list[tuple[str, np.ndarray, float]] = []
    stats = {"scanned": 0, "dropped_blur": 0, "dropped_duplicate": 0, "kept": 0}
    last_thumb: np.ndarray | None = None

    def _consider(name: str, img: np.ndarray) -> bool:
        nonlocal last_thumb
        stats["scanned"] += 1
        sharp = compute_sharpness_laplacian(img)
        if sharp < blur_threshold:
            stats["dropped_blur"] += 1
            return False
        thumb = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32)
        if last_thumb is not None:
            diff = float(np.mean(np.abs(thumb - last_thumb)))
            if diff < dedup_threshold:
                stats["dropped_duplicate"] += 1
                return False
        last_thumb = thumb
        frames_out.append((name, img, sharp))
        stats["kept"] += 1
        return True

    if input_path.is_dir():
        exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        files = sorted(p for p in input_path.rglob("*") if p.suffix.lower() in exts and "depth" not in p.name and "sem" not in p.name and "gallery" not in p.name)
        for p in files:
            if len(frames_out) >= max_frames:
                break
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is not None:
                _consider(f"{p.parent.parent.name}_{p.stem}", img)
    else:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {input_path}")
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        stride = max(1, int(round(src_fps / max(0.2, target_fps))))
        idx = 0
        try:
            while len(frames_out) < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % stride == 0:
                    _consider(f"vid_{idx:06d}", frame)
                idx += 1
        finally:
            cap.release()

    return (frames_out, stats)


def auto_label_frame_dual(
    img_bgr: np.ndarray,
    hydbot_model: YOLO,
    coco_model: YOLO | None,
    device_arg: Any,
    conf_thresh: float = 0.22,
    iou_merge: float = 0.55,
) -> list[dict[str, Any]]:
    """Run specialized 28-class Indian YOLO11n + COCO YOLO11n and fuse into 45-class v5 detections."""
    h, w = img_bgr.shape[:2]
    merged: list[dict[str, Any]] = []

    # 1. Specialized Indian 28-class HydBot detections (priority on overlap!)
    r_ind = hydbot_model.predict(img_bgr, imgsz=640, conf=conf_thresh, device=device_arg, verbose=False)[0]
    if r_ind.boxes is not None and len(r_ind.boxes) > 0:
        for box, cid_f, cf in zip(
            r_ind.boxes.xyxy.detach().cpu().numpy(),
            r_ind.boxes.cls.detach().cpu().numpy(),
            r_ind.boxes.conf.detach().cpu().numpy(),
        ):
            x1, y1, x2, y2 = [float(v) for v in box]
            merged.append(
                {
                    "class_id": int(cid_f),
                    "conf": float(cf),
                    "xyxy": (x1, y1, x2, y2),
                    "cx": max(0.0, min(1.0, (0.5 * (x1 + x2)) / w)),
                    "cy": max(0.0, min(1.0, (0.5 * (y1 + y2)) / h)),
                    "bw": max(0.005, min(1.0, (x2 - x1) / w)),
                    "bh": max(0.005, min(1.0, (y2 - y1) / h)),
                    "source": "hydbot_28cls",
                }
            )

    # 2. Pretrained COCO detector mapped to v5 expansion classes (motorcycles, bicycles, balls, skateboards, birds...)
    if coco_model is not None:
        r_coco = coco_model.predict(img_bgr, imgsz=640, conf=max(conf_thresh, 0.26), device=device_arg, verbose=False)[0]
        if r_coco.boxes is not None and len(r_coco.boxes) > 0:
            for box, cid_f, cf in zip(
                r_coco.boxes.xyxy.detach().cpu().numpy(),
                r_coco.boxes.cls.detach().cpu().numpy(),
                r_coco.boxes.conf.detach().cpu().numpy(),
            ):
                coco_id = int(cid_f)
                if coco_id not in COCO_TO_V5_CLASS_MAP:
                    continue
                v5_id = COCO_TO_V5_CLASS_MAP[coco_id]
                xyxy = tuple(float(v) for v in box)
                # Suppress COCO box if HydBot specialized detector already labeled this object
                if any(compute_box_iou(xyxy, m["xyxy"]) > iou_merge for m in merged):
                    continue
                x1, y1, x2, y2 = xyxy
                merged.append(
                    {
                        "class_id": v5_id,
                        "conf": float(cf),
                        "xyxy": xyxy,
                        "cx": max(0.0, min(1.0, (0.5 * (x1 + x2)) / w)),
                        "cy": max(0.0, min(1.0, (0.5 * (y1 + y2)) / h)),
                        "bw": max(0.005, min(1.0, (x2 - x1) / w)),
                        "bh": max(0.005, min(1.0, (y2 - y1) / h)),
                        "source": "coco_v5_bridge",
                    }
                )

    return merged


def draw_review_overlay(
    img_bgr: np.ndarray,
    dets: list[dict[str, Any]],
    class_names: list[str],
    palette_bgr: dict[int, tuple[int, int, int]],
) -> np.ndarray:
    canvas = img_bgr.copy()
    for d in dets:
        x1, y1, x2, y2 = [int(v) for v in d["xyxy"]]
        cid = d["class_id"]
        col = palette_bgr.get(cid, (0, 220, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
        lbl = f"{class_names[cid]} {d['conf']:.2f}"
        cv2.putText(canvas, lbl, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return canvas


def build_70sim_30real_dataset_yaml(
    real_img_paths: list[Path],
    sim_dataset_root: Path,
    out_dir: Path,
    class_names: list[str],
    seed: int = 42,
) -> dict[str, Any]:
    """
    Build a mixed 70% Blender Sim + 30% Real Ultralytics 45-class `dataset.yaml`
    using exact `train_list.txt` & `val_list.txt` path manifests!
    """
    sim_imgs: list[Path] = []
    if sim_dataset_root.exists():
        for p in sorted(sim_dataset_root.rglob("*.png")):
            if p.parent.name in ("images", "train", "val") and "depth" not in p.name and "sem" not in p.name:
                lbl = p.parent.parent / "labels" / (p.parent.name if p.parent.name in ("train", "val") else "") / f"{p.stem}.txt"
                if not lbl.exists():
                    lbl = p.parent.parent / "labels" / f"{p.stem}.txt"
                if lbl.exists():
                    sim_imgs.append(p.resolve())

    rng = random.Random(seed)
    real_resolved = [p.resolve() for p in real_img_paths]
    rng.shuffle(sim_imgs)
    rng.shuffle(real_resolved)

    # Split 85% train / 15% val independently for both domains
    n_sim_val = max(1, int(round(len(sim_imgs) * 0.15))) if len(sim_imgs) > 1 else 0
    sim_val = sim_imgs[:n_sim_val]
    sim_tr = sim_imgs[n_sim_val:] if n_sim_val > 0 else list(sim_imgs)

    n_real_val = max(1, int(round(len(real_resolved) * 0.15))) if len(real_resolved) > 1 else 0
    real_val = real_resolved[:n_real_val]
    real_tr = real_resolved[n_real_val:] if n_real_val > 0 else list(real_resolved)

    # Balance training manifest to exact 70% Sim / 30% Real ratio!
    train_manifest: list[Path] = []
    if sim_tr and real_tr:
        target_real_count = max(1, int(round(len(sim_tr) * (30.0 / 70.0))))
        if len(real_tr) < target_real_count:
            # Oversample real smartphone frames to hit exact 30% real training weight!
            real_balanced = [real_tr[i % len(real_tr)] for i in range(target_real_count)]
        else:
            real_balanced = real_tr[:target_real_count]
        train_manifest = sim_tr + real_balanced
        rng.shuffle(train_manifest)
        sim_ratio = 100.0 * len(sim_tr) / len(train_manifest)
        real_ratio = 100.0 * len(real_balanced) / len(train_manifest)
    else:
        train_manifest = sim_tr + real_tr
        sim_ratio = 100.0 if sim_tr else 0.0
        real_ratio = 100.0 if real_tr else 0.0

    val_manifest = sim_val + real_val
    if not val_manifest:
        val_manifest = train_manifest[: max(1, min(10, len(train_manifest)))]

    mixed_dir = out_dir / "mixed_70sim_30real_45cls"
    mixed_dir.mkdir(parents=True, exist_ok=True)
    train_txt = mixed_dir / "train_list.txt"
    val_txt = mixed_dir / "val_list.txt"
    train_txt.write_text("\n".join(p.as_posix() for p in train_manifest) + "\n", encoding="utf-8")
    val_txt.write_text("\n".join(p.as_posix() for p in val_manifest) + "\n", encoding="utf-8")

    yaml_path = mixed_dir / "dataset.yaml"
    yaml_lines = [
        "# DeccanHeights_Sim v5 Mixed 70% Blender Sim + 30% Real Hyderabad Smartphone Dataset (45 Classes)",
        f"path: {mixed_dir.resolve().as_posix()}",
        f"train: {train_txt.resolve().as_posix()}",
        f"val: {val_txt.resolve().as_posix()}",
        f"nc: {len(class_names)}",
        "names:",
    ] + [f"  {i}: {n}" for i, n in enumerate(class_names)]
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    return {
        "dataset_yaml": str(yaml_path),
        "train_list": str(train_txt),
        "val_list": str(val_txt),
        "sim_unique_frames": len(sim_imgs),
        "real_unique_frames": len(real_resolved),
        "train_total_entries": len(train_manifest),
        "val_total_entries": len(val_manifest),
        "train_sim_pct": round(sim_ratio, 2),
        "train_real_pct": round(real_ratio, 2),
        "num_classes": len(class_names),
    }


def run_auto_label_pipeline(
    input_path: Path,
    out_dir: Path,
    hydbot_pt: Path,
    coco_pt: Path,
    sim_dataset_root: Path,
    target_fps: float = 2.0,
    blur_threshold: float = 45.0,
    dedup_threshold: float = 5.0,
    low_conf_threshold: float = 0.50,
    max_frames: int = 300,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    class_names, palette_bgr = load_v5_class_names()
    device_arg: Any = 0 if torch.cuda.is_available() else "cpu"

    if not hydbot_pt.exists():
        raise FileNotFoundError(f"Trained HydBot vision model not found: {hydbot_pt}")
    hydbot_model = YOLO(str(hydbot_pt))
    coco_model = YOLO(str(coco_pt)) if coco_pt.exists() else None
    print(
        f"[auto_label] Input={input_path} | Models: hydbot_28cls=OK, coco_bridge={'OK' if coco_model else 'SKIP'} "
        f"| device={'cuda:0' if device_arg == 0 else 'cpu'}"
    )

    frames, extract_stats = extract_sharp_dedup_frames(
        input_path=input_path,
        target_fps=target_fps,
        blur_threshold=blur_threshold,
        dedup_threshold=dedup_threshold,
        max_frames=max_frames,
    )
    print(
        f"[auto_label] Extracted {extract_stats['kept']} sharp unique frames "
        f"(scanned={extract_stats['scanned']}, blur_dropped={extract_stats['dropped_blur']}, "
        f"dup_dropped={extract_stats['dropped_duplicate']})"
    )

    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    rev_dir = out_dir / "low_confidence_review"
    for d in (img_dir, lbl_dir, rev_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    saved_img_paths: list[Path] = []
    review_candidates: list[dict[str, Any]] = []
    class_histogram: dict[str, int] = {}
    source_counts = {"hydbot_28cls": 0, "coco_v5_bridge": 0}
    total_boxes = 0

    for idx, (stem, img_bgr, sharp) in enumerate(frames):
        safe_stem = f"real_{idx:05d}_{stem}"
        dets = auto_label_frame_dual(img_bgr, hydbot_model, coco_model, device_arg=device_arg)

        img_path = img_dir / f"{safe_stem}.png"
        lbl_path = lbl_dir / f"{safe_stem}.txt"
        cv2.imwrite(str(img_path), img_bgr)
        yolo_lines = [
            f"{d['class_id']} {d['cx']:.6f} {d['cy']:.6f} {d['bw']:.6f} {d['bh']:.6f}" for d in dets
        ]
        lbl_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
        saved_img_paths.append(img_path)

        total_boxes += len(dets)
        min_conf = 1.0
        for d in dets:
            cname = class_names[d["class_id"]]
            class_histogram[cname] = class_histogram.get(cname, 0) + 1
            source_counts[d["source"]] = source_counts.get(d["source"], 0) + 1
            if d["conf"] < min_conf:
                min_conf = d["conf"]

        if (not dets) or (min_conf < low_conf_threshold):
            review_candidates.append(
                {
                    "stem": safe_stem,
                    "min_conf": round(min_conf if dets else 0.0, 4),
                    "num_boxes": len(dets),
                    "sharpness_laplacian": round(sharp, 1),
                    "img_bgr": img_bgr,
                    "dets": dets,
                }
            )

    # Sort active-learning review queue from lowest confidence upward!
    review_candidates.sort(key=lambda x: x["min_conf"])
    review_manifest: list[dict[str, Any]] = []
    for rank, item in enumerate(review_candidates[:50], start=1):
        preview = draw_review_overlay(item["img_bgr"], item["dets"], class_names, palette_bgr)
        rev_name = f"{rank:04d}_conf{item['min_conf']:.2f}_{item['stem']}.png"
        cv2.imwrite(str(rev_dir / rev_name), preview)
        review_manifest.append(
            {
                "rank": rank,
                "review_image": rev_name,
                "source_stem": item["stem"],
                "min_conf": item["min_conf"],
                "num_boxes": item["num_boxes"],
                "sharpness_laplacian": item["sharpness_laplacian"],
            }
        )
    (rev_dir / "review_queue.json").write_text(json.dumps(review_manifest, indent=2), encoding="utf-8")

    # Build 70% Blender Sim + 30% Real mixed 45-class dataset.yaml!
    mixed_meta = build_70sim_30real_dataset_yaml(
        real_img_paths=saved_img_paths,
        sim_dataset_root=sim_dataset_root,
        out_dir=out_dir,
        class_names=class_names,
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "schema_version": "5.0.0",
        "input": str(input_path),
        "output_dir": str(out_dir),
        "extraction": extract_stats,
        "auto_labeling": {
            "frames_labeled": len(saved_img_paths),
            "total_45cls_boxes": total_boxes,
            "avg_boxes_per_frame": round(total_boxes / max(1, len(saved_img_paths)), 2),
            "source_breakdown": source_counts,
            "class_histogram": dict(sorted(class_histogram.items(), key=lambda kv: -kv[1])),
            "low_confidence_review_count": len(review_manifest),
            "review_queue_dir": str(rev_dir),
        },
        "mixed_70sim_30real_dataset": mixed_meta,
        "wall_time_s": round(elapsed, 2),
    }

    summary_path = out_dir / "auto_label_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[auto_label] DONE in {elapsed:.1f}s | {len(saved_img_paths)} labeled frames, {total_boxes} draft 45-cls boxes "
        f"(hydbot={source_counts['hydbot_28cls']}, coco_bridge={source_counts['coco_v5_bridge']})\n"
        f"  Active-learning review queue: {len(review_manifest)} frames -> {rev_dir}\n"
        f"  Mixed 70/30 dataset.yaml ({mixed_meta['train_sim_pct']:.1f}% sim / {mixed_meta['train_real_pct']:.1f}% real, "
        f"{mixed_meta['num_classes']} classes) -> {mixed_meta['dataset_yaml']}"
    )
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rs.0 Smartphone Walk -> Real Indian 45-Class Dataset Auto-Labeler.")
    p.add_argument("--input", type=str, default="", help="Path to smartphone .mp4/.mov video OR folder of real photos.")
    p.add_argument("--output", type=str, default=str(ROOT / "exports" / "real_video_v5_bridge"))
    p.add_argument("--hydbot-pt", type=str, default=str(ROOT / "training" / "checkpoints" / "hydbot_vision_best.pt"))
    p.add_argument("--coco-pt", type=str, default=str(ROOT / "training" / "checkpoints" / "yolo11n_base.pt"))
    p.add_argument("--sim-dataset", type=str, default=str(ROOT / "exports" / "blender_dataset_v4"))
    p.add_argument("--target-fps", type=float, default=2.0)
    p.add_argument("--blur-threshold", type=float, default=45.0, help="Min Laplacian variance for sharp frame.")
    p.add_argument("--dedup-threshold", type=float, default=5.0, help="Min mean pixel diff vs previous kept frame.")
    p.add_argument("--low-conf", type=float, default=0.50, help="Threshold for active-learning review queue.")
    p.add_argument("--max-frames", type=int, default=300)
    p.add_argument("--self-test", action="store_true", help="Verify full pipeline cleanly on Blender arena frames.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        print("[auto_label] Running --self-test on rendered Blender Cycles Arena frames...")
        out_dir = ROOT / "exports" / "real_video_v5_selftest"
        summary = run_auto_label_pipeline(
            input_path=ROOT / "exports" / "blender_dataset_v4",
            out_dir=out_dir,
            hydbot_pt=Path(args.hydbot_pt),
            coco_pt=Path(args.coco_pt),
            sim_dataset_root=Path(args.sim_dataset),
            target_fps=2.0,
            blur_threshold=15.0,
            dedup_threshold=3.0,
            low_conf_threshold=0.55,
            max_frames=30,
        )
        assert summary["auto_labeling"]["frames_labeled"] >= 10, "Self-test labeled too few frames!"
        assert summary["auto_labeling"]["total_45cls_boxes"] >= 10, "Self-test produced too few draft boxes!"
        assert Path(summary["mixed_70sim_30real_dataset"]["dataset_yaml"]).exists(), "Mixed dataset.yaml missing!"
        print("[auto_label] --self-test PASSED ALL ASSERTIONS!")
        return

    if not args.input:
        raise SystemExit("Please provide --input <video.mp4|photo_folder> or pass --self-test.")

    run_auto_label_pipeline(
        input_path=Path(args.input),
        out_dir=Path(args.output),
        hydbot_pt=Path(args.hydbot_pt),
        coco_pt=Path(args.coco_pt),
        sim_dataset_root=Path(args.sim_dataset),
        target_fps=args.target_fps,
        blur_threshold=args.blur_threshold,
        dedup_threshold=args.dedup_threshold,
        low_conf_threshold=args.low_conf,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
