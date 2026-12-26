#!/usr/bin/env python3
"""
Production Multi-Source v2 Dataset Harvester for HydBot-4W (4-Pack Vision Suite).

Streams Parquet shards (via PyArrow) and direct Hugging Face / Pascal VOC datasets into
`/home/antigravity/hydbot_raw_v2/` (deleting raw multi-hundred-MB .parquet files right after
extracting clean resized JPEGs + labels to keep disk lean):

Parquet Sources (Step 2):
  1. idd_hyderabad      - izzako/IDD_Detection_CPPE5 (IIIT-Hyderabad + Bengaluru Indian Driving Dataset)
  2. openimages_v7      - finedet/openimages (Kids Boy/Girl, Doors, Handles, Bicycles, Stairs, Dogs, Wheelchairs, Carts, Plants, Bins, Footwear)
  3. coco2017           - finedet/coco2017 (Bicycles, Dogs, Persons, Potted Plants, Benches, Suitcases, Backpacks, Hydrants, Vehicles)
  4. indoorvg           - maelic/IndoorVG-coco-format (Indoor doors, handles, knobs, buttons, corridor shoes, boxes, bags, plants, chairs, glass/mirrors)
  5. wheelchairs        - Falah/wheel-chair-images-annotation4object-detec (Real wheelchairs)
  6. svhn_door_numbers  - ufldl-stanford/svhn full_numbers (Real multi-digit house/door numbers with 0-9 bboxes)
  7. roomnumber_ocr     - w11342900/roomnumber (1,080 real corridor/apartment doorplates with unit_number JSON)

Direct HF / VOC Sources (Step 3):
  8. night_pedestrians  - ArjunTags/llvip-zerodce-pedestrian-yolo (Low-light / night pedestrians for dark Cellar B1)
  9. dogs_yolo          - bohan666/cat-dog-yolo-dataset (Real dogs)
 10. indian_stairs      - Dataclusterlabspvtltd/Stairs_Image_Dataset_Parts_of_House_Indoor (Indian house stairs VOC XML)
 11. indian_trash       - Dataclusterlabspvtltd/Domestic-Trash-Garbage-Dataset (Indian domestic trash/garbage VOC XML)
 12. open_close_doors   - faraji/open-close-doors (Open vs. Closed door-state classifier)
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image, ImageOps

RAW_V2 = Path("/home/antigravity/hydbot_raw_v2")
TMP_PARQUET = RAW_V2 / "_tmp_parquet"


def hf_url(repo: str, rel_path: str) -> str:
    quoted = "/".join(urllib.parse.quote(p, safe="") for p in rel_path.split("/"))
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{quoted}"


def download_file(url: str, dest: Path, retries: int = 3, timeout: int = 120) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HydBotHarvesterV2/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(262144)
                    if not chunk:
                        break
                    f.write(chunk)
            if tmp.stat().st_size > 0:
                tmp.replace(dest)
                return True
        except Exception as e:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt == retries - 1:
                print(f"    [download fail] {dest.name}: {e}", flush=True)
            time.sleep(0.8 * (attempt + 1))
    return False


def parallel_download(tasks: list[tuple[str, Path]], workers: int = 10, label: str = "") -> tuple[int, int]:
    ok, fail = 0, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(download_file, u, d, 3, 45): d for u, d in tasks}
        for i, fut in enumerate(as_completed(futs), start=1):
            if fut.result():
                ok += 1
            else:
                fail += 1
            if i % 200 == 0 or i == len(tasks):
                print(f"  [{label}] {i}/{len(tasks)} done (ok={ok}, fail={fail})", flush=True)
    return ok, fail


def decode_parquet_image(img_field: Any) -> Image.Image | None:
    """Decode HF Parquet Image struct ({bytes: ..., path: ...}) or raw bytes -> RGB PIL Image."""
    raw_bytes = img_field.get("bytes") if isinstance(img_field, dict) else img_field
    if not raw_bytes:
        return None
    try:
        im = Image.open(io.BytesIO(raw_bytes))
        return ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        return None


def save_resized_jpg(im: Image.Image, out_path: Path, max_side: int = 1024, quality: int = 90) -> tuple[int, int]:
    if max(im.size) > max_side:
        im = im.copy()
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format="JPEG", quality=quality, optimize=True)
    return im.size


def coco_box_to_yolo(bx: float, by: float, bw: float, bh: float, iw: float, ih: float) -> tuple[float, float, float, float] | None:
    if iw <= 0 or ih <= 0 or bw <= 0 or bh <= 0:
        return None
    x0 = max(0.0, min(iw, bx))
    y0 = max(0.0, min(ih, by))
    x1 = max(0.0, min(iw, bx + bw))
    y1 = max(0.0, min(ih, by + bh))
    nw, nh = (x1 - x0) / iw, (y1 - y0) / ih
    if nw < 0.006 or nh < 0.006:
        return None
    xc, yc = ((x0 + x1) / 2.0) / iw, ((y0 + y1) / 2.0) / ih
    return (xc, yc, nw, nh)


def write_yaml(out_dir: Path, names: dict[int, str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["path: .", "train: images", "val: images", f"nc: {len(names)}", "names:"]
    for cid in sorted(names):
        lines.append(f"  {cid}: {names[cid]}")
    (out_dir / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. IIIT-Hyderabad + Bengaluru Official Indian Driving Dataset (IDD)
# ---------------------------------------------------------------------------
def harvest_idd_hyderabad(target: int = 1800) -> dict[str, Any]:
    print(f"\n[1/12] Harvesting izzako/IDD_Detection_CPPE5 (IIIT-Hyderabad Indian Driving Dataset, target={target})...", flush=True)
    repo = "izzako/IDD_Detection_CPPE5"
    out = RAW_V2 / "idd_hyderabad"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    id2name = {
        0: "traffic sign", 1: "motorcycle", 2: "car", 3: "rider", 4: "person",
        5: "truck", 6: "autorickshaw", 7: "vehicle fallback", 8: "bus",
    }
    write_yaml(out, id2name)

    shards = [
        "data/train-00000-of-00034.parquet",
        "data/train-00005-of-00034.parquet",
        "data/train-00012-of-00034.parquet",
        "data/validation-00000-of-00011.parquet",
    ]
    saved = 0
    cat_counts: Counter = Counter()
    per_shard_cap = max(350, target // len(shards) + 50)

    for sidx, shard in enumerate(shards):
        if saved >= target:
            break
        local_pq = TMP_PARQUET / f"idd_{sidx}.parquet"
        print(f"  Downloading {shard}...", flush=True)
        if not download_file(hf_url(repo, shard), local_pq, timeout=240):
            continue
        pf = pq.ParquetFile(local_pq)
        shard_saved = 0
        for rg in range(pf.num_row_groups):
            if saved >= target or shard_saved >= per_shard_cap:
                break
            tbl = pf.read_row_group(rg)
            rows = tbl.to_pylist()
            for ridx, row in enumerate(rows):
                if saved >= target or shard_saved >= per_shard_cap:
                    break
                objs = row.get("objects") or {}
                cats = objs.get("category") or []
                bboxes = objs.get("bbox") or []
                if not cats:
                    continue
                # Prioritize frames rich in autorickshaw(6), person(4), bus(8), truck(5), motorcycle(1)
                has_priority = any(c in (6, 4, 8, 5) for c in cats)
                if not has_priority and (ridx % 3 != 0):
                    continue
                im = decode_parquet_image(row.get("image"))
                if im is None:
                    continue
                iw, ih = float(im.size[0]), float(im.size[1])
                lines: list[str] = []
                for cid, bb in zip(cats, bboxes):
                    if cid == 0:  # ignore traffic sign
                        continue
                    ybox = coco_box_to_yolo(bb[0], bb[1], bb[2], bb[3], iw, ih)
                    if ybox:
                        lines.append(f"{cid} {ybox[0]:.6f} {ybox[1]:.6f} {ybox[2]:.6f} {ybox[3]:.6f}")
                        cat_counts[id2name.get(cid, str(cid))] += 1
                if not lines:
                    continue
                # Preserve sequence clip prefix from IDD filename for leak-free split!
                raw_fn = str(row.get("filename") or f"idd_{sidx}_{rg}_{ridx}")
                clip_prefix = raw_fn.split("_side")[0].replace("/", "_")[:28]
                stem = f"{clip_prefix}__{saved:05d}"
                save_resized_jpg(im, out / "images" / f"{stem}.jpg", max_side=1024)
                (out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                saved += 1
                shard_saved += 1
        local_pq.unlink(missing_ok=True)
        print(f"  [IDD] Shard {sidx+1}/{len(shards)} extracted -> total saved={saved}", flush=True)

    return {"source": repo, "saved": saved, "box_counts": dict(cat_counts)}


# ---------------------------------------------------------------------------
# 2. Google Open Images V7 (Kids Boy/Girl, Doors, Handles, Bicycles, Stairs, Dogs, Wheelchairs, Carts, Plants, Bins, Shoes)
# ---------------------------------------------------------------------------
def harvest_openimages_v7(target: int = 2600) -> dict[str, Any]:
    print(f"\n[2/12] Harvesting finedet/openimages (OpenImages V7: Kids, Doors, Handles, Bicycles, Stairs, Dogs, Wheelchairs, target={target})...", flush=True)
    repo = "finedet/openimages"
    out = RAW_V2 / "openimages_v7"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    # Exact OpenImages V7 class indices verified from schema
    oi_keep: dict[int, str] = {
        50: "boy",                # -> child_kid!
        332: "girl",              # -> child_kid!
        160: "door",              # -> door_or_entrance!
        230: "door handle",       # -> door_handle_or_panel!
        38: "bicycle",            # -> bicycle!
        92: "stairs",             # -> stairs_or_curb!
        448: "dog",               # -> dog!
        596: "wheelchair",        # -> wheelchair_or_cart!
        35: "cart",               # -> wheelchair_or_cart!
        447: "waste container",   # -> bin_or_furniture!
        234: "houseplant",        # -> potted_plant_or_tree!
        515: "flowerpot",         # -> potted_plant_or_tree!
        107: "suitcase",          # -> bin_or_furniture!
        554: "luggage and bags",  # -> bin_or_furniture!
        477: "bench",             # -> bin_or_furniture!
        96: "chair",              # -> bin_or_furniture!
        433: "footwear",          # -> trash_or_floor_clutter! (corridor shoes/slippers!)
        280: "motorcycle",        # -> two_wheeler!
        68: "person",             # -> person_adult!
        229: "woman",             # -> person_adult!
        307: "man",               # -> person_adult!
    }
    # Priority rare robotics classes we actively want to fill quotas for
    quotas: dict[int, int] = {
        50: 420,   # Boy (kids!)
        332: 420,  # Girl (kids!)
        160: 380,  # Door
        230: 250,  # Door handle
        38: 400,   # Bicycle
        92: 320,   # Stairs
        448: 360,  # Dog
        596: 220,  # Wheelchair
        35: 180,   # Cart
        447: 180,  # Waste container
        234: 220,  # Houseplant
        515: 220,  # Flowerpot
        107: 150,  # Suitcase
        477: 150,  # Bench
    }
    filled: Counter = Counter()
    remap_idx = {oi_id: idx for idx, oi_id in enumerate(sorted(oi_keep))}
    write_yaml(out, {idx: oi_keep[oi_id] for oi_id, idx in remap_idx.items()})

    # Use test shards (780 MB each, clean verified high-res human-annotated images!)
    shards = [
        "data/test-00000-of-00045.parquet",
        "data/test-00001-of-00045.parquet",
        "data/test-00002-of-00045.parquet",
        "data/test-00003-of-00045.parquet",
    ]
    saved = 0
    box_counts: Counter = Counter()

    for sidx, shard in enumerate(shards):
        if saved >= target:
            break
        local_pq = TMP_PARQUET / f"oi_{sidx}.parquet"
        print(f"  Downloading {shard}...", flush=True)
        if not download_file(hf_url(repo, shard), local_pq, timeout=240):
            continue
        pf = pq.ParquetFile(local_pq)
        for rg in range(pf.num_row_groups):
            if saved >= target:
                break
            tbl = pf.read_row_group(rg)
            for row in tbl.to_pylist():
                if saved >= target:
                    break
                objs = row.get("objects") or {}
                cats = objs.get("category") or []
                bboxes = objs.get("bbox") or []
                present_priority = [c for c in set(cats) if c in quotas and filled[c] < quotas[c]]
                if not present_priority:
                    continue
                im = decode_parquet_image(row.get("image"))
                if im is None:
                    continue
                iw, ih = float(im.size[0]), float(im.size[1])
                # Skip duplicate Person box when Boy/Girl already labels the same child!
                has_kid = (50 in cats) or (332 in cats)
                lines: list[str] = []
                for cid, bb in zip(cats, bboxes):
                    if cid not in remap_idx:
                        continue
                    # Avoid double-labeling a Boy/Girl as generic Person/Man/Woman if image is a kid frame
                    if has_kid and cid == 68:
                        continue
                    ybox = coco_box_to_yolo(bb[0], bb[1], bb[2], bb[3], iw, ih)
                    if ybox:
                        lines.append(f"{remap_idx[cid]} {ybox[0]:.6f} {ybox[1]:.6f} {ybox[2]:.6f} {ybox[3]:.6f}")
                        box_counts[oi_keep[cid]] += 1
                if not lines:
                    continue
                for c in present_priority:
                    filled[c] += 1
                stem = f"oiv7_{sidx}_{saved:05d}"
                save_resized_jpg(im, out / "images" / f"{stem}.jpg", max_side=1024)
                (out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                saved += 1
        local_pq.unlink(missing_ok=True)
        print(f"  [OpenImagesV7] Shard {sidx+1}/{len(shards)} done -> saved={saved}, kids(boy/girl)={filled[50]}/{filled[332]}, doors={filled[160]}, bikes={filled[38]}, stairs={filled[92]}, dogs={filled[448]}", flush=True)

    return {"source": repo, "saved": saved, "box_counts": dict(box_counts)}


# ---------------------------------------------------------------------------
# 3. MS-COCO 2017 (Bicycles, Dogs, Potted Plants, Suitcases, Backpacks, Benches, Hydrants, Pedestrians, Vehicles)
# ---------------------------------------------------------------------------
def harvest_coco2017(target: int = 1400) -> dict[str, Any]:
    print(f"\n[3/12] Harvesting finedet/coco2017 (Bicycles, Dogs, Plants, Benches, Suitcases, Persons, target={target})...", flush=True)
    repo = "finedet/coco2017"
    out = RAW_V2 / "coco2017_curated"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    coco_keep: dict[int, str] = {
        0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck",
        10: "fire hydrant", 13: "bench", 16: "dog", 24: "backpack", 28: "suitcase",
        56: "chair", 58: "potted plant",
    }
    quotas: dict[int, int] = {
        1: 350,   # bicycle
        16: 350,  # dog
        58: 250,  # potted plant
        13: 200,  # bench
        28: 180,  # suitcase
        10: 140,  # fire hydrant
        56: 180,  # chair
        3: 180,   # motorcycle
    }
    filled: Counter = Counter()
    remap_idx = {cid: i for i, cid in enumerate(sorted(coco_keep))}
    write_yaml(out, {i: coco_keep[cid] for cid, i in remap_idx.items()})

    shards = [
        "data/train-00000-of-00048.parquet",
        "data/train-00001-of-00048.parquet",
        "data/train-00002-of-00048.parquet",
    ]
    saved = 0
    box_counts: Counter = Counter()
    for sidx, shard in enumerate(shards):
        if saved >= target:
            break
        local_pq = TMP_PARQUET / f"coco_{sidx}.parquet"
        print(f"  Downloading {shard}...", flush=True)
        if not download_file(hf_url(repo, shard), local_pq, timeout=240):
            continue
        pf = pq.ParquetFile(local_pq)
        for rg in range(pf.num_row_groups):
            if saved >= target:
                break
            for row in pf.read_row_group(rg).to_pylist():
                if saved >= target:
                    break
                objs = row.get("objects") or {}
                cats = objs.get("category") or []
                bboxes = objs.get("bbox") or []
                present_priority = [c for c in set(cats) if c in quotas and filled[c] < quotas[c]]
                if not present_priority:
                    continue
                im = decode_parquet_image(row.get("image"))
                if im is None:
                    continue
                iw, ih = float(im.size[0]), float(im.size[1])
                lines = []
                for cid, bb in zip(cats, bboxes):
                    if cid not in remap_idx:
                        continue
                    ybox = coco_box_to_yolo(bb[0], bb[1], bb[2], bb[3], iw, ih)
                    if ybox:
                        lines.append(f"{remap_idx[cid]} {ybox[0]:.6f} {ybox[1]:.6f} {ybox[2]:.6f} {ybox[3]:.6f}")
                        box_counts[coco_keep[cid]] += 1
                if not lines:
                    continue
                for c in present_priority:
                    filled[c] += 1
                stem = f"coco17_{sidx}_{saved:05d}"
                save_resized_jpg(im, out / "images" / f"{stem}.jpg", max_side=1024)
                (out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                saved += 1
        local_pq.unlink(missing_ok=True)
        print(f"  [COCO2017] Shard {sidx+1}/{len(shards)} done -> saved={saved}, bikes={filled[1]}, dogs={filled[16]}, plants={filled[58]}", flush=True)

    return {"source": repo, "saved": saved, "box_counts": dict(box_counts)}


# ---------------------------------------------------------------------------
# 4. IndoorVG (Indoor Doors, Handles, Knobs, Buttons, Shoes, Boxes, Bags, Bins, Plants, Chairs, Glass)
# ---------------------------------------------------------------------------
def harvest_indoorvg(target: int = 900) -> dict[str, Any]:
    print(f"\n[4/12] Harvesting maelic/IndoorVG-coco-format (Indoor doors, handles, shoes, boxes, plants, target={target})...", flush=True)
    repo = "maelic/IndoorVG-coco-format"
    out = RAW_V2 / "indoorvg_corridor"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    cat_json_p = out / "categories.json"
    download_file(hf_url(repo, "categories.json"), cat_json_p, timeout=30)
    raw_cats = json.loads(cat_json_p.read_text(encoding="utf-8"))
    # Handle nested dict/list format in IndoorVG categories.json
    cat_list = raw_cats.get("categories", raw_cats) if isinstance(raw_cats, dict) else raw_cats
    if isinstance(cat_list, list) and cat_list and isinstance(cat_list[0], list):
        cat_list = cat_list[0]
    id2name = {int(c["id"]): c["name"].lower() for c in cat_list if isinstance(c, dict) and "id" in c}
    # IndoorVG object category_id can be 0-indexed or 1-indexed — check against max!
    keep_names = {
        "door", "handle", "knob", "button", "shoe", "box", "bag", "bin", "chair",
        "plant", "pot", "person", "luggage", "suitcase", "glass", "mirror", "basket",
    }
    name_to_local = {n: i for i, n in enumerate(sorted(keep_names))}
    write_yaml(out, {i: n for n, i in name_to_local.items()})

    shards = [
        "data/val-00000-of-00001.parquet",
        "data/test-00000-of-00002.parquet",
    ]
    saved = 0
    box_counts: Counter = Counter()
    priority_names = {"door", "handle", "knob", "button", "shoe", "bin", "luggage", "suitcase", "plant", "pot", "box"}

    for sidx, shard in enumerate(shards):
        if saved >= target:
            break
        local_pq = TMP_PARQUET / f"ivg_{sidx}.parquet"
        print(f"  Downloading {shard}...", flush=True)
        if not download_file(hf_url(repo, shard), local_pq, timeout=240):
            continue
        pf = pq.ParquetFile(local_pq)
        for rg in range(pf.num_row_groups):
            if saved >= target:
                break
            for row in pf.read_row_group(rg).to_pylist():
                if saved >= target:
                    break
                objs = row.get("objects") or []
                if not objs:
                    continue
                # Determine names present
                matched_objs = []
                has_prio = False
                for o in objs:
                    cid = int(o.get("category_id", -1))
                    cname = id2name.get(cid) or id2name.get(cid + 1)
                    if cname in name_to_local:
                        matched_objs.append((cname, o["bbox"]))
                        if cname in priority_names:
                            has_prio = True
                if not matched_objs or not has_prio:
                    continue
                im = decode_parquet_image(row.get("image"))
                if im is None:
                    continue
                iw, ih = float(im.size[0]), float(im.size[1])
                lines = []
                for cname, bb in matched_objs:
                    ybox = coco_box_to_yolo(bb[0], bb[1], bb[2], bb[3], iw, ih)
                    if ybox:
                        lines.append(f"{name_to_local[cname]} {ybox[0]:.6f} {ybox[1]:.6f} {ybox[2]:.6f} {ybox[3]:.6f}")
                        box_counts[cname] += 1
                if not lines:
                    continue
                stem = f"indoorvg_{sidx}_{saved:05d}"
                save_resized_jpg(im, out / "images" / f"{stem}.jpg", max_side=1024)
                (out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                saved += 1
        local_pq.unlink(missing_ok=True)
        print(f"  [IndoorVG] Shard {sidx+1}/{len(shards)} done -> saved={saved}", flush=True)

    return {"source": repo, "saved": saved, "box_counts": dict(box_counts)}


# ---------------------------------------------------------------------------
# 5. Wheelchairs (Falah/wheel-chair-images-annotation4object-detec — 25 MB Parquet)
# ---------------------------------------------------------------------------
def harvest_wheelchairs(target: int = 650) -> dict[str, Any]:
    print(f"\n[5/12] Harvesting Falah/wheel-chair-images-annotation4object-detec (target={target})...", flush=True)
    repo = "Falah/wheel-chair-images-annotation4object-detec"
    out = RAW_V2 / "wheelchairs_falah"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    write_yaml(out, {0: "wheelchair"})

    local_pq = TMP_PARQUET / "wheelchairs.parquet"
    if not download_file(hf_url(repo, "data/train-00000-of-00001-5e67f07562ebd641.parquet"), local_pq, timeout=120):
        return {"source": repo, "saved": 0}
    pf = pq.ParquetFile(local_pq)
    saved = 0
    for rg in range(pf.num_row_groups):
        for row in pf.read_row_group(rg).to_pylist():
            if saved >= target:
                break
            insts = row.get("instances") or []
            if not insts:
                continue
            im = decode_parquet_image(row.get("image"))
            if im is None:
                continue
            lines = []
            for inst in insts:
                box = inst.get("box") or []
                if len(box) == 4:
                    xc, yc, bw, bh = [float(v) for v in box]
                    if 0 <= xc <= 1 and 0 <= yc <= 1 and 0.01 < bw <= 1 and 0.01 < bh <= 1:
                        lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            if not lines:
                continue
            stem = f"wheelchair_{saved:05d}"
            save_resized_jpg(im, out / "images" / f"{stem}.jpg", max_side=1024)
            (out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            saved += 1
    local_pq.unlink(missing_ok=True)
    print(f"  [Wheelchairs] saved={saved}", flush=True)
    return {"source": repo, "saved": saved}


# ---------------------------------------------------------------------------
# 6. Stanford SVHN Full Door/House Numbers (Pack 4A — Per-Digit 0-9 Detection!)
# ---------------------------------------------------------------------------
def harvest_svhn_door_numbers(target: int = 4500) -> dict[str, Any]:
    print(f"\n[6/12] Harvesting ufldl-stanford/svhn full_numbers (Real Door/House Number Digits 0-9, target={target})...", flush=True)
    repo = "ufldl-stanford/svhn"
    out = RAW_V2 / "svhn_door_numbers"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    write_yaml(out, {i: str(i) for i in range(10)})

    # test-00000-of-00001.parquet is 271 MB and contains 13,068 full real house/door number scenes!
    local_pq = TMP_PARQUET / "svhn_test.parquet"
    if not download_file(hf_url(repo, "full_numbers/test-00000-of-00001.parquet"), local_pq, timeout=240):
        return {"source": repo, "saved": 0}
    pf = pq.ParquetFile(local_pq)
    saved = 0
    digit_counts: Counter = Counter()
    for rg in range(pf.num_row_groups):
        if saved >= target:
            break
        for row in pf.read_row_group(rg).to_pylist():
            if saved >= target:
                break
            digs = row.get("digits") or {}
            bboxes = digs.get("bbox") or []
            labels = digs.get("label") or []
            if not bboxes or not labels:
                continue
            im = decode_parquet_image(row.get("image"))
            if im is None:
                continue
            iw, ih = im.size
            # Keep crisp readable multi-digit & clear door numbers (>= 72x36 px)
            if iw < 72 or ih < 36:
                continue
            lines = []
            for lbl, bb in zip(labels, bboxes):
                d = int(lbl)
                if not (0 <= d <= 9):
                    continue
                ybox = coco_box_to_yolo(float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]), float(iw), float(ih))
                if ybox:
                    lines.append(f"{d} {ybox[0]:.6f} {ybox[1]:.6f} {ybox[2]:.6f} {ybox[3]:.6f}")
                    digit_counts[str(d)] += 1
            if not lines:
                continue
            stem = f"svhn_{saved:05d}"
            # Keep sharp resolution (upscale very small cleanly only if needed? No, preserve native crisp pixels!)
            im.save(out / "images" / f"{stem}.jpg", format="JPEG", quality=93)
            (out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            saved += 1
    local_pq.unlink(missing_ok=True)
    print(f"  [SVHN Door Numbers] saved={saved}, digit_counts={dict(sorted(digit_counts.items()))}", flush=True)
    return {"source": repo, "saved": saved, "digit_counts": dict(digit_counts)}


# ---------------------------------------------------------------------------
# 7. Real Corridor Apartment Doorplates OCR (w11342900/roomnumber — 1,080 real doorplates!)
# ---------------------------------------------------------------------------
def harvest_roomnumber_ocr() -> dict[str, Any]:
    print("\n[7/12] Harvesting w11342900/roomnumber (1,080 Real Apartment/Corridor Doorplates OCR)...", flush=True)
    repo = "w11342900/roomnumber"
    out = RAW_V2 / "roomnumber_doorplates"
    (out / "images").mkdir(parents=True, exist_ok=True)
    local_pq = TMP_PARQUET / "roomnumber.parquet"
    if not download_file(hf_url(repo, "data/train-00000-of-00001.parquet"), local_pq, timeout=240):
        return {"source": repo, "saved": 0}
    pf = pq.ParquetFile(local_pq)
    records = []
    saved = 0
    for rg in range(pf.num_row_groups):
        for row in pf.read_row_group(rg).to_pylist():
            im = decode_parquet_image(row.get("image"))
            if im is None:
                continue
            ans_raw = str(row.get("answer") or "").strip()
            unit_val = ans_raw
            try:
                parsed = json.loads(ans_raw)
                u = parsed.get("unit_number", ans_raw)
                unit_val = ", ".join(str(x) for x in u) if isinstance(u, list) else str(u)
            except Exception:
                pass
            stem = f"doorplate_{saved:05d}"
            nw, nh = save_resized_jpg(im, out / "images" / f"{stem}.jpg", max_side=1024, quality=92)
            records.append({"file_name": f"images/{stem}.jpg", "unit_number": unit_val, "raw_answer": ans_raw, "width": nw, "height": nh})
            saved += 1
    local_pq.unlink(missing_ok=True)
    (out / "doorplate_annotations.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [RoomNumber Doorplates] saved={saved}", flush=True)
    return {"source": repo, "saved": saved}


# ---------------------------------------------------------------------------
# 8. Low-Light / Night Pedestrians (ArjunTags/llvip-zerodce-pedestrian-yolo)
# ---------------------------------------------------------------------------
def harvest_night_pedestrians(target: int = 550, seed: int = 42) -> dict[str, Any]:
    print(f"\n[8/12] Harvesting ArjunTags/llvip-zerodce-pedestrian-yolo (Night/Cellar B1 Pedestrians, target={target})...", flush=True)
    repo = "ArjunTags/llvip-zerodce-pedestrian-yolo"
    out = RAW_V2 / "night_pedestrians_llvip"
    write_yaml(out, {0: "person"})
    data = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}", timeout=30).read())
    sibs = [s["rfilename"] for s in data.get("siblings", [])]
    lbl_set = {f for f in sibs if f.startswith("labels/") and f.endswith(".txt")}
    pairs = []
    for f in sibs:
        if f.startswith("images/") and f.lower().endswith((".jpg", ".jpeg", ".png")):
            lf = f.replace("images/", "labels/", 1).rsplit(".", 1)[0] + ".txt"
            if lf in lbl_set:
                pairs.append((f, lf))
    # Stride-sample across sequences so we get maximum diversity (not consecutive frames!)
    pairs.sort()
    stride = max(1, len(pairs) // target)
    picked = pairs[::stride][:target]
    tasks = []
    for imf, lf in picked:
        tasks.append((hf_url(repo, imf), out / imf))
        tasks.append((hf_url(repo, lf), out / lf))
    ok, fail = parallel_download(tasks, workers=10, label="llvip-night-peds")
    return {"source": repo, "selected": len(picked), "ok": ok, "fail": fail}


# ---------------------------------------------------------------------------
# 9. Dogs YOLO (bohan666/cat-dog-yolo-dataset — filter specifically to dog frames!)
# ---------------------------------------------------------------------------
def harvest_dogs_yolo(target: int = 420) -> dict[str, Any]:
    print(f"\n[9/12] Harvesting bohan666/cat-dog-yolo-dataset (Dogs only, target={target})...", flush=True)
    repo = "bohan666/cat-dog-yolo-dataset"
    out = RAW_V2 / "dogs_bohan"
    data = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}", timeout=30).read())
    sibs = [s["rfilename"] for s in data.get("siblings", [])]
    lbl_set = {f for f in sibs if f.startswith("labels/") and f.endswith(".txt")}
    # Pick dog images specifically (filename starts with 'dog')
    pairs = []
    for f in sibs:
        if f.startswith("images/") and "dog" in Path(f).name.lower() and f.lower().endswith((".jpg", ".jpeg", ".png")):
            lf = f.replace("images/", "labels/", 1).rsplit(".", 1)[0] + ".txt"
            if lf in lbl_set:
                pairs.append((f, lf))
    pairs = pairs[:target]
    tasks = []
    for imf, lf in pairs:
        tasks.append((hf_url(repo, imf), out / imf))
        tasks.append((hf_url(repo, lf), out / lf))
    ok, fail = parallel_download(tasks, workers=10, label="dogs-yolo")
    # Inspect actual class ID used in downloaded dog labels and write exact data.yaml!
    cid_counts: Counter = Counter()
    for _, lf in pairs[:30]:
        lp = out / lf
        if lp.exists():
            for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
                ps = ln.strip().split()
                if len(ps) >= 5:
                    cid_counts[int(float(ps[0]))] += 1
    dog_cid = cid_counts.most_common(1)[0][0] if cid_counts else 1
    names = {dog_cid: "dog", (1 - dog_cid if dog_cid in (0, 1) else 99): "cat"}
    write_yaml(out, names)
    print(f"  [Dogs YOLO] detected dog class_id={dog_cid} (counts={dict(cid_counts)})", flush=True)
    return {"source": repo, "selected": len(pairs), "ok": ok, "fail": fail, "dog_cid": dog_cid}


# ---------------------------------------------------------------------------
# 10 & 11. Real Indian Indoor House Stairs + Indian Domestic Trash (DataCluster Labs Bengaluru!)
# ---------------------------------------------------------------------------
def parse_voc_xml_to_yolo(xml_path: Path, class_name_map: dict[str, int], default_cid: int = 0) -> list[str]:
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        sz = root.find("size")
        iw = float(sz.findtext("width", "0"))
        ih = float(sz.findtext("height", "0"))
        if iw <= 0 or ih <= 0:
            return []
        lines = []
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "").strip().lower()
            cid = class_name_map.get(name, default_cid)
            bb = obj.find("bndbox")
            if bb is None:
                continue
            x0 = float(bb.findtext("xmin", "0"))
            y0 = float(bb.findtext("ymin", "0"))
            x1 = float(bb.findtext("xmax", "0"))
            y1 = float(bb.findtext("ymax", "0"))
            ybox = coco_box_to_yolo(x0, y0, x1 - x0, y1 - y0, iw, ih)
            if ybox:
                lines.append(f"{cid} {ybox[0]:.6f} {ybox[1]:.6f} {ybox[2]:.6f} {ybox[3]:.6f}")
        return lines
    except Exception:
        return []


def harvest_indian_stairs_and_trash() -> dict[str, Any]:
    print("\n[10-11/12] Harvesting DataCluster Labs India: Indoor House Stairs + Domestic Trash (VOC XML -> YOLO)...", flush=True)
    res_summary = {}
    configs = [
        (
            "indian_stairs_datacluster",
            "Dataclusterlabspvtltd/Stairs_Image_Dataset_Parts_of_House_Indoor",
            "stairs_sample_100/",
            "annotation/stairs annoted/",
            {0: "stairs"},
        ),
        (
            "indian_trash_datacluster",
            "Dataclusterlabspvtltd/Domestic-Trash-Garbage-Dataset",
            "images/",
            "annotations/",
            {0: "domestic_trash"},
        ),
    ]
    for folder_name, repo, img_prefix, xml_prefix, names in configs:
        out = RAW_V2 / folder_name
        (out / "images").mkdir(parents=True, exist_ok=True)
        (out / "labels").mkdir(parents=True, exist_ok=True)
        write_yaml(out, names)
        data = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}", timeout=30).read())
        sibs = [s["rfilename"] for s in data.get("siblings", [])]
        imgs = [f for f in sibs if f.startswith(img_prefix) and f.lower().endswith((".jpg", ".jpeg", ".png"))]
        xmls = [f for f in sibs if f.startswith(xml_prefix) and f.lower().endswith(".xml")]
        # Match by normalized stem (handle .jpg.xml quirk in stairs dataset!)
        def norm_key(p: str) -> str:
            n = Path(p).name.lower()
            for suf in (".xml", ".jpg", ".jpeg", ".png"):
                while n.endswith(suf):
                    n = n[: -len(suf)]
            return n
        xml_by_key = {norm_key(x): x for x in xmls}
        tasks = []
        matched_pairs = []
        for imf in imgs:
            k = norm_key(imf)
            if k in xml_by_key:
                dst_im = out / "raw_imgs" / Path(imf).name
                dst_xml = out / "raw_xmls" / Path(xml_by_key[k]).name
                tasks.append((hf_url(repo, imf), dst_im))
                tasks.append((hf_url(repo, xml_by_key[k]), dst_xml))
                matched_pairs.append((dst_im, dst_xml))
        ok, fail = parallel_download(tasks, workers=10, label=folder_name)
        converted = 0
        for idx, (dst_im, dst_xml) in enumerate(matched_pairs):
            if not (dst_im.exists() and dst_xml.exists()):
                continue
            lines = parse_voc_xml_to_yolo(dst_xml, {}, default_cid=0)
            if not lines:
                continue
            try:
                with Image.open(dst_im) as raw_im:
                    im = ImageOps.exif_transpose(raw_im).convert("RGB")
                    # Re-check XML dimensions vs EXIF-transposed dimensions: if rotated, skip or keep raw orientation!
                    # Actually VOC XML matches raw pixel dims BEFORE exif_transpose — inspect size match!
                    sz_raw = raw_im.size
                    tree = ET.parse(dst_xml)
                    xw = float(tree.getroot().find("size").findtext("width", "0"))
                    xh = float(tree.getroot().find("size").findtext("height", "0"))
                    if abs(sz_raw[0] - xw) <= 2 and abs(sz_raw[1] - xh) <= 2:
                        im_use = raw_im.convert("RGB")
                    else:
                        im_use = im
                    stem = f"{folder_name[:12]}_{converted:04d}"
                    save_resized_jpg(im_use, out / "images" / f"{stem}.jpg", max_side=1024)
                    (out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                    converted += 1
            except Exception:
                continue
        res_summary[folder_name] = {"matched": len(matched_pairs), "converted": converted, "ok": ok, "fail": fail}
        print(f"  [{folder_name}] matched={len(matched_pairs)}, converted={converted}", flush=True)
    return res_summary


# ---------------------------------------------------------------------------
# 12. Open vs. Closed Doors (faraji/open-close-doors -> Pack 2 Door-State Classifier!)
# ---------------------------------------------------------------------------
def harvest_open_close_doors(per_class: int = 550, seed: int = 42) -> dict[str, Any]:
    print(f"\n[12/12] Harvesting faraji/open-close-doors (Open vs. Closed Doors, target={per_class}/class)...", flush=True)
    repo = "faraji/open-close-doors"
    out = RAW_V2 / "open_close_doors"
    samp_p = out / "samples.json"
    if not download_file(hf_url(repo, "samples.json"), samp_p, timeout=60):
        return {"source": repo, "ok": 0}
    data = json.loads(samp_p.read_text(encoding="utf-8"))
    by_cls: dict[str, list[str]] = {"open": [], "closed": []}
    for s in data.get("samples", []):
        lbl = str((s.get("ground_truth") or {}).get("label") or "").strip().lower()
        fp = s.get("filepath") or ""
        if lbl in by_cls and fp:
            by_cls[lbl].append(fp)
    rng = random.Random(seed)
    tasks = []
    for cls_name, fps in by_cls.items():
        rng.shuffle(fps)
        for idx, fp in enumerate(fps[:per_class]):
            ext = Path(fp).suffix or ".jpg"
            tasks.append((hf_url(repo, fp), out / cls_name / f"{cls_name}_{idx:04d}{ext}"))
    ok, fail = parallel_download(tasks, workers=10, label="open-close-doors")
    return {"source": repo, "target": len(tasks), "ok": ok, "fail": fail}


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest v2 multi-source datasets for HydBot-4W 4-Pack Suite.")
    parser.add_argument("--only", type=str, default="", help="Comma-separated steps to run.")
    args = parser.parse_args()
    wanted = {x.strip() for x in args.only.split(",") if x.strip()}

    RAW_V2.mkdir(parents=True, exist_ok=True)
    TMP_PARQUET.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    registry = [
        ("idd", lambda: harvest_idd_hyderabad(target=1800)),
        ("openimages", lambda: harvest_openimages_v7(target=2600)),
        ("coco", lambda: harvest_coco2017(target=1400)),
        ("indoorvg", lambda: harvest_indoorvg(target=900)),
        ("wheelchairs", lambda: harvest_wheelchairs(target=650)),
        ("svhn", lambda: harvest_svhn_door_numbers(target=4500)),
        ("roomnumber", harvest_roomnumber_ocr),
        ("night_peds", lambda: harvest_night_pedestrians(target=550)),
        ("dogs", lambda: harvest_dogs_yolo(target=420)),
        ("indian_stairs_trash", harvest_indian_stairs_and_trash),
        ("open_close_doors", lambda: harvest_open_close_doors(per_class=550)),
    ]

    results = {}
    for key, fn in registry:
        if not wanted or key in wanted:
            results[key] = fn()

    manifest_p = RAW_V2 / "harvest_v2_manifest.json"
    existing = {}
    if manifest_p.exists():
        try:
            existing = json.loads(manifest_p.read_text(encoding="utf-8"))
        except Exception:
            pass
    existing.update(results)
    existing["_elapsed_s"] = round(time.time() - t0, 1)
    manifest_p.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print("\n=== HARVEST V2 STEP COMPLETE ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
