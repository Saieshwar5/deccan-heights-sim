#!/usr/bin/env python3
"""
Multi-Source Open-Source Robotics & Indian Road Dataset Harvester for HydBot-4W.

Gathers real open-licensed datasets directly from Hugging Face Hub into
`/home/antigravity/hydbot_raw_datasets/` (kept outside the git repo to keep git lean):
  1. Aditya2302/speed-breaker-rumbler-dataset  (CC-BY-4.0, IEEE Indian speed breakers & rumblers)
  2. keremberke/pothole-segmentation           (CC-BY-4.0, real road potholes ZIPs)
  3. visaitech/vehicle-mixed-traffic-detection (CC-BY-4.0, Asian/Indian pedestrian/2W/3W/4W)
  4. iisc-aim/UVH-26                           (CC-BY-4.0, IISc Bengaluru Indian urban traffic)
  5. Abtinzandi/Obstacle-Detection-Dataset-YOLO(MIT, 25-class ground-robot sidewalk obstacles)
  6. Tharun2307/Road-Objects-Detection-Dataset (CC-BY-4.0, road bikes/cars/trucks/buses/persons)
  7. DeccanHeights_Sim synthetic edge cases    (Apache-2.0, Hyderabad puddles/glass/B1/F12)

Uses pure Python 3.12 stdlib + multi-threaded downloads with automatic retries.
"""

from __future__ import annotations

import csv
import json
import os
import random
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

RAW_ROOT = Path("/home/antigravity/hydbot_raw_datasets")
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def download_file(url: str, dest: Path, retries: int = 3, timeout: int = 30) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HydBotDatasetHarvester/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(65536)
                    if not chunk:
                        break
                    f.write(chunk)
            if tmp.stat().st_size > 0:
                tmp.replace(dest)
                return True
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            time.sleep(0.4 * (attempt + 1))
    return False


def hf_url(repo: str, rel_path: str) -> str:
    quoted = "/".join(urllib.parse.quote(part, safe="") for part in rel_path.split("/"))
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{quoted}"


def hf_list_files(repo: str) -> list[str]:
    req = urllib.request.Request(
        f"https://huggingface.co/api/datasets/{repo}",
        headers={"User-Agent": "HydBotDatasetHarvester/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.loads(r.read())
    return [s["rfilename"] for s in data.get("siblings", [])]


def parallel_download(tasks: list[tuple[str, Path]], workers: int = 12, label: str = "") -> tuple[int, int]:
    ok = 0
    fail = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(download_file, url, dst): dst for url, dst in tasks}
        for i, fut in enumerate(as_completed(futs), start=1):
            if fut.result():
                ok += 1
            else:
                fail += 1
            if i % 250 == 0 or i == len(tasks):
                print(f"  [{label}] {i}/{len(tasks)} done (ok={ok}, fail={fail})", flush=True)
    return ok, fail


def harvest_speed_breakers() -> dict[str, Any]:
    """1. IEEE Indian Speed Breaker & Rumbler Dataset (Aditya2302/speed-breaker-rumbler-dataset)."""
    print("\n[1/7] Harvesting Aditya2302/speed-breaker-rumbler-dataset (Indian speed breakers)...", flush=True)
    out = RAW_ROOT / "indian_speed_breakers"
    zpath = out / "dataset1.zip"
    ok = download_file(hf_url("Aditya2302/speed-breaker-rumbler-dataset", "dataset1.zip"), zpath, timeout=90)
    extracted = 0
    if ok and zpath.exists():
        ext_dir = out / "extracted"
        if not ext_dir.exists() or not any(ext_dir.rglob("*.jpg")):
            ext_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(ext_dir)
        extracted = len(list(ext_dir.rglob("*.jpg"))) + len(list(ext_dir.rglob("*.png"))) + len(list(ext_dir.rglob("*.jpeg")))
    print(f"  -> Extracted {extracted} speed-breaker images", flush=True)
    return {"source": "Aditya2302/speed-breaker-rumbler-dataset", "license": "CC-BY-4.0", "images_found": extracted}


def harvest_potholes() -> dict[str, Any]:
    """2. Real Road Potholes (keremberke/pothole-segmentation)."""
    print("\n[2/7] Harvesting keremberke/pothole-segmentation (real road potholes)...", flush=True)
    out = RAW_ROOT / "potholes_keremberke"
    extracted = 0
    for zname in ("train.zip", "valid.zip", "test.zip"):
        zp = out / zname
        if download_file(hf_url("keremberke/pothole-segmentation", f"data/{zname}"), zp, timeout=60):
            sub = out / zname.replace(".zip", "")
            if not sub.exists():
                sub.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zp, "r") as zf:
                    zf.extractall(sub)
    extracted = len(list(out.rglob("*.jpg"))) + len(list(out.rglob("*.png")))
    print(f"  -> Extracted {extracted} real pothole images", flush=True)
    return {"source": "keremberke/pothole-segmentation", "license": "CC-BY-4.0", "images_found": extracted}


def harvest_mixed_traffic() -> dict[str, Any]:
    """3. Asian/Indian Mixed Traffic (visaitech/vehicle-mixed-traffic-detection: pedestrian, 2W, 3W, 4W)."""
    print("\n[3/7] Harvesting visaitech/vehicle-mixed-traffic-detection (2W/3W auto-rickshaws/4W/peds)...", flush=True)
    repo = "visaitech/vehicle-mixed-traffic-detection"
    out = RAW_ROOT / "mixed_traffic_visaitech"
    files = hf_list_files(repo)
    tasks: list[tuple[str, Path]] = []
    for f in files:
        if f.startswith("images/") or f.startswith("labels/") or f in ("data.yaml", "classes.txt"):
            tasks.append((hf_url(repo, f), out / f))
    ok, fail = parallel_download(tasks, workers=14, label="visaitech")
    imgs = len(list((out / "images").rglob("*.jpg"))) if (out / "images").exists() else 0
    return {"source": repo, "license": "CC-BY-4.0", "files_ok": ok, "files_fail": fail, "images_found": imgs}


def harvest_potholes_ryukijano() -> dict[str, Any]:
    """2b. Real Road Potholes YOLO (Ryukijano/Pothole-detection-Yolov8, CC-BY-4.0, 300 images)."""
    print("\n[2b/8] Harvesting Ryukijano/Pothole-detection-Yolov8 (300 CC-BY-4.0 real road potholes)...", flush=True)
    repo = "Ryukijano/Pothole-detection-Yolov8"
    out = RAW_ROOT / "potholes_ryukijano"
    download_file(hf_url(repo, "data.yaml"), out / "data.yaml")
    files = hf_list_files(repo)
    lbl_set = {f for f in files if f.endswith(".txt") and "/labels/" in f}
    tasks: list[tuple[str, Path]] = []
    pairs = 0
    for f in files:
        if "/images/" in f and f.lower().endswith((".jpg", ".jpeg", ".png")):
            lf = f.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            if lf in lbl_set:
                tasks.append((hf_url(repo, f), out / f))
                tasks.append((hf_url(repo, lf), out / lf))
                pairs += 1
    ok, fail = parallel_download(tasks, workers=14, label="ryukijano-potholes")
    return {"source": repo, "license": "CC-BY-4.0", "selected": pairs, "ok": ok, "fail": fail}


def harvest_uvh26_indian(max_images: int = 650, seed: int = 42) -> dict[str, Any]:
    """4. IISc Bengaluru UVH-26 Official Indian Urban Vehicle Dataset (stratified rare-class slice)."""
    print(f"\n[4/8] Harvesting iisc-aim/UVH-26 (IISc Bengaluru Indian vehicles, target={max_images})...", flush=True)
    repo = "iisc-aim/UVH-26"
    out = RAW_ROOT / "iisc_uvh26_indian"
    ann_path = out / "UVH-26-MV-Train.json"
    if not download_file(hf_url(repo, "UVH-26-Train/UVH-26-MV-Train.json"), ann_path, timeout=90):
        return {"source": repo, "error": "Failed to download UVH-26 JSON"}

    # Index actual HF shard directories UVH-26-Train/data/000..005 (6,000 real images) to map basename -> repo path
    fname_to_repo_path: dict[str, str] = {}
    for shard in ("000", "001", "002", "003", "004", "005"):
        try:
            url = f"https://huggingface.co/api/datasets/{repo}/tree/main/UVH-26-Train/data/{shard}"
            req = urllib.request.Request(url, headers={"User-Agent": "HydBotDatasetHarvester/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                items = json.loads(r.read())
            for item in items:
                p = item.get("path", "")
                if p.lower().endswith((".png", ".jpg", ".jpeg")):
                    fname_to_repo_path[Path(p).name] = p
        except Exception as e:
            print(f"  Note: shard {shard} index failed: {e}", flush=True)
    print(f"  Indexed {len(fname_to_repo_path)} UVH-26 images across shards 000..005", flush=True)

    coco = json.loads(ann_path.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    print("  UVH-26 categories:", cats, flush=True)
    # Keep only images present in indexed shards
    img_by_id = {im["id"]: im for im in coco["images"] if Path(im["file_name"]).name in fname_to_repo_path}

    # Group image IDs by category so rare Indian vehicles (Three-wheeler, Two-wheeler, Bus, Truck, LCV, Bicycle, SUV) are well represented
    imgs_by_cat: dict[str, list[int]] = {}
    ann_count_by_img: dict[int, int] = {}
    for ann in coco["annotations"]:
        iid = ann["image_id"]
        if iid not in img_by_id:
            continue
        cname = cats.get(ann["category_id"], "other")
        imgs_by_cat.setdefault(cname, []).append(iid)
        ann_count_by_img[iid] = ann_count_by_img.get(iid, 0) + 1

    rng = random.Random(seed)
    selected_ids: set[int] = set()
    # Prioritize Indian Three-wheeler (auto-rickshaw), Two-wheeler, Bicycle, Bus, Truck, LCV first!
    priority_cats = [
        "Three-wheeler", "Two-wheeler", "Bicycle", "Bus", "Truck", "LCV",
        "Mini-bus", "Tempo-traveller", "Hatchback", "Sedan", "SUV", "MUV", "Van",
    ]
    ordered_cats = [c for c in priority_cats if c in imgs_by_cat] + [c for c in sorted(imgs_by_cat) if c not in priority_cats]
    per_cat_quota = max(45, max_images // max(1, len(ordered_cats)))
    for cname in ordered_cats:
        uniq = list(set(imgs_by_cat[cname]))
        rng.shuffle(uniq)
        rich = [x for x in uniq if 2 <= ann_count_by_img.get(x, 0) <= 18]
        pick_pool = rich if len(rich) >= per_cat_quota else uniq
        for iid in pick_pool[:per_cat_quota]:
            if len(selected_ids) < max_images:
                selected_ids.add(iid)

    all_ids = list(img_by_id.keys())
    rng.shuffle(all_ids)
    for iid in all_ids:
        if len(selected_ids) >= max_images:
            break
        if ann_count_by_img.get(iid, 0) >= 2:
            selected_ids.add(iid)

    tasks: list[tuple[str, Path]] = []
    sel_meta: list[dict[str, Any]] = []
    for iid in selected_ids:
        im = img_by_id[iid]
        bname = Path(im["file_name"]).name
        rel_in_repo = fname_to_repo_path[bname]
        local_dst = out / "images" / bname
        tasks.append((hf_url(repo, rel_in_repo), local_dst))
        sel_meta.append({"id": iid, "file_name": bname, "width": im["width"], "height": im["height"]})

    ok, fail = parallel_download(tasks, workers=14, label="UVH-26")
    sel_anns = [a for a in coco["annotations"] if a["image_id"] in selected_ids]
    (out / "uvh26_selected_coco.json").write_text(
        json.dumps({"categories": coco["categories"], "images": sel_meta, "annotations": sel_anns}),
        encoding="utf-8",
    )
    return {"source": repo, "license": "CC-BY-4.0", "selected": len(selected_ids), "ok": ok, "fail": fail}


def harvest_sidewalk_obstacles(max_images: int = 1200, seed: int = 42) -> dict[str, Any]:
    """5. Ground-Robot Sidewalk Obstacles (Abtinzandi/Obstacle-Detection-Dataset-YOLO: 25 classes)."""
    print(f"\n[5/8] Harvesting Abtinzandi/Obstacle-Detection-Dataset-YOLO (sidewalk obstacles, target={max_images})...", flush=True)
    repo = "Abtinzandi/Obstacle-Detection-Dataset-YOLO"
    out = RAW_ROOT / "obstacles_abtinzandi"
    download_file(hf_url(repo, "data.yaml"), out / "data.yaml")
    manifest_p = out / "images_manifest.csv"
    download_file(hf_url(repo, "images_manifest.csv"), manifest_p, timeout=30)

    rng = random.Random(seed)
    all_files = hf_list_files(repo)
    lbl_set = {f for f in all_files if f.endswith(".txt") and "/labels/" in f}
    img_files = [f for f in all_files if "/images/" in f and f.lower().endswith((".jpg", ".jpeg", ".png"))]
    valid_pairs: list[tuple[str, str]] = []
    for imf in img_files:
        lf = imf.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        if lf in lbl_set:
            valid_pairs.append((imf, lf))

    rng.shuffle(valid_pairs)
    probe_pairs = valid_pairs[: min(3200, len(valid_pairs))]
    lbl_tasks = [(hf_url(repo, lf), out / lf) for _, lf in probe_pairs]
    parallel_download(lbl_tasks, workers=16, label="abtinzandi-labels")

    rare_priority = {10, 4, 21, 18, 20, 9, 11, 8, 0, 6, 17, 23, 13, 15, 16}
    class_buckets: dict[int, list[tuple[str, str]]] = {}
    for imf, lf in probe_pairs:
        lp = out / lf
        if not lp.exists():
            continue
        present: set[int] = set()
        for line in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) >= 5:
                try:
                    cid = int(float(parts[0]))
                    present.add(cid)
                except ValueError:
                    pass
        for cid in present:
            class_buckets.setdefault(cid, []).append((imf, lf))

    chosen_set: set[tuple[str, str]] = set()
    for cid in [10, 21, 18, 20, 4, 9, 6, 8, 0, 11, 17, 23, 13, 15, 16, 2, 3]:
        pool = class_buckets.get(cid, [])
        rng.shuffle(pool)
        quota = 120 if cid in rare_priority else 100
        added = 0
        for pair in pool:
            if pair not in chosen_set:
                chosen_set.add(pair)
                added += 1
            if added >= quota or len(chosen_set) >= max_images:
                break
        if len(chosen_set) >= max_images:
            break

    chosen_pairs = list(chosen_set)
    img_tasks = [(hf_url(repo, imf), out / imf) for imf, _ in chosen_pairs]
    ok, fail = parallel_download(img_tasks, workers=14, label="abtinzandi-imgs")
    return {"source": repo, "license": "MIT", "selected": len(chosen_pairs), "ok": ok, "fail": fail}


def harvest_road_objects(max_images: int = 380, seed: int = 42) -> dict[str, Any]:
    """6. Road Objects Detection Dataset (Tharun2307/Road-Objects-Detection-Dataset)."""
    print(f"\n[6/8] Harvesting Tharun2307/Road-Objects-Detection-Dataset (target={max_images})...", flush=True)
    repo = "Tharun2307/Road-Objects-Detection-Dataset"
    out = RAW_ROOT / "road_objects_tharun"
    download_file(hf_url(repo, "data.yaml"), out / "data.yaml")
    files = hf_list_files(repo)
    lbl_set = {f for f in files if f.endswith(".txt") and "/labels/" in f}
    pairs = []
    for f in files:
        if "/images/" in f and f.lower().endswith((".jpg", ".jpeg", ".png")):
            lf = f.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            if lf in lbl_set:
                pairs.append((f, lf))
    rng = random.Random(seed)
    rng.shuffle(pairs)
    pairs = pairs[:max_images]
    tasks = []
    for imf, lf in pairs:
        tasks.append((hf_url(repo, imf), out / imf))
        tasks.append((hf_url(repo, lf), out / lf))
    ok, fail = parallel_download(tasks, workers=14, label="tharun-road")
    return {"source": repo, "license": "CC-BY-4.0", "selected": len(pairs), "ok": ok, "fail": fail}


def generate_synthetic_hyderabad(frames: int = 120) -> dict[str, Any]:
    """7. Regenerate 120 domain-randomized Hyderabad gated-society synthetic frames (puddles, glass, B1, F12)."""
    print(f"\n[7/8] Generating {frames} domain-randomized Hyderabad synthetic frames...", flush=True)
    out_dir = RAW_ROOT / "deccan_heights_synthetic"
    cmd = [sys.executable, str(PROJECT_ROOT / "sim_core" / "dataset_generator.py"), "--frames", str(frames), "--out-dir", str(out_dir)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("  Note: using existing exports/synthetic_dataset_v2:", res.stderr[:200], flush=True)
        return {"source": "DeccanHeights_Sim_Synthetic", "path": str(PROJECT_ROOT / "exports" / "synthetic_dataset_v2"), "frames": 40}
    return {"source": "DeccanHeights_Sim_Synthetic", "path": str(out_dir), "frames": frames}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Harvest multi-source open datasets for HydBot-4W.")
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Comma-separated subset: speed_breakers,potholes,potholes_ryukijano,mixed_traffic,uvh26,obstacles,road_objects,synthetic",
    )
    args = parser.parse_args()
    wanted = {x.strip() for x in args.only.split(",") if x.strip()}

    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    registry = [
        ("speed_breakers", harvest_speed_breakers),
        ("potholes", harvest_potholes),
        ("potholes_ryukijano", harvest_potholes_ryukijano),
        ("mixed_traffic", harvest_mixed_traffic),
        ("uvh26", lambda: harvest_uvh26_indian(max_images=650)),
        ("obstacles", lambda: harvest_sidewalk_obstacles(max_images=1200)),
        ("road_objects", lambda: harvest_road_objects(max_images=380)),
        ("synthetic", lambda: generate_synthetic_hyderabad(frames=120)),
    ]

    manifest_path = RAW_ROOT / "harvest_manifest.json"
    existing_sources: dict[str, Any] = {}
    if manifest_path.exists() and wanted:
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            for s in prev.get("sources", []):
                existing_sources[s.get("source", "")] = s
        except Exception:
            pass

    ran_results: list[dict[str, Any]] = []
    for key, fn in registry:
        if not wanted or key in wanted:
            res = fn()
            ran_results.append(res)
            existing_sources[res.get("source", key)] = res

    manifest: dict[str, Any] = {
        "harvested_at_epoch": int(time.time()),
        "sources": list(existing_sources.values()) if wanted else ran_results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== HARVEST COMPLETE ===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
