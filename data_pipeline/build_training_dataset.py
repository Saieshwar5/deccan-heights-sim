#!/usr/bin/env python3
"""
8-Step Real-World Dataset Cleaning, Filtering, Remapping, Balancing & YOLOv8/COCO Packaging Pipeline
for HydBot-4W (Camera-First Indian Gated-Community Delivery Robot).

Reads all harvested open-source real datasets + synthetic Hyderabad edge cases from
`/home/antigravity/hydbot_raw_datasets/`, executes:
  1. Multi-format parsing (YOLO boxes, YOLO segmentation polygons -> tight bboxes, COCO JSON)
  2. Unified 14-class HydBot-4W taxonomy remapping
  3. Image integrity, EXIF auto-orientation, resolution & exposure quality filtering
  4. Sharpness / extreme motion-blur filtering
  5. 64-bit Perceptual dHash exact & near-duplicate frame removal
  6. Bounding-box sanitization, clipping, degenerate rejection & duplicate-box NMS
  7. Clip-group-aware stratified Train / Val / Test splitting (75% / 15% / 10%)
  8. Standardized JPEG export + YOLOv8 data.yaml + COCO JSON + Visual QA & Distribution Charts + ZIP

Zero third-party dependencies beyond Python 3.12 stdlib + Pillow (PIL).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageOps, ImageStat

RAW_ROOT = Path("/home/antigravity/hydbot_raw_datasets")
OUT_ROOT = Path("/home/antigravity/hydbot_ready_dataset")
DS_DIR = OUT_ROOT / "HydBot_4W_YOLOv8_Dataset_v1"
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Unified 14-Class Production Taxonomy for HydBot-4W (West Hyderabad Gated Communities)
HYDBOT_CLASSES: list[str] = [
    "person",                # 0: Residents, pedestrians, children, guards
    "car",                   # 1: SUV, Hatchback, Sedan, MUV, Van, 4-wheeler
    "two_wheeler",           # 2: Scooters (Swiggy/Zomato/Activa), motorcycles, bikes
    "three_wheeler",         # 3: Indian Auto-rickshaws / e-rickshaws
    "heavy_vehicle",         # 4: Trucks, buses, water tankers, LCVs
    "dog",                   # 5: Stray & pet dogs
    "pothole_or_manhole",    # 6: Road potholes, open manholes, drainage holes
    "speed_breaker",         # 7: Indian yellow-black & unmarked speed breakers / rumblers
    "cone_or_barrier",       # 8: Traffic cones, barrels, caution cones, guard rails, roadblocks
    "stairs_or_curb",        # 9: Stairs / decorative steps drop-off no-go zones
    "potted_plant_or_tree",  # 10: Corridor potted plants & podium planters
    "bin_or_furniture",      # 11: Dustbins, corridor shoe racks, benches, chairs, clutter
    "pole_or_pillar",        # 12: Basement B1 pillars, electrical poles, bollards
    "puddle_or_glass_trap",  # 13: Reflective puddles, frameless glass lobby doors, fire doors
]

CLASS_COLORS: list[tuple[int, int, int]] = [
    (249, 115, 22),  # 0 person (orange)
    (239, 68, 68),   # 1 car (red)
    (236, 72, 153),  # 2 two_wheeler (pink)
    (245, 158, 11),  # 3 three_wheeler (amber)
    (14, 165, 233),  # 4 heavy_vehicle (sky)
    (168, 85, 247),  # 5 dog (purple)
    (220, 38, 38),   # 6 pothole_or_manhole (crimson)
    (250, 204, 21),  # 7 speed_breaker (yellow)
    (251, 146, 60),  # 8 cone_or_barrier (light orange)
    (99, 102, 241),  # 9 stairs_or_curb (indigo)
    (34, 197, 94),   # 10 potted_plant_or_tree (green)
    (180, 83, 9),    # 11 bin_or_furniture (brown)
    (139, 92, 246),  # 12 pole_or_pillar (violet)
    (56, 189, 248),  # 13 puddle_or_glass_trap (cyan)
]

# Semantic Name -> Unified Class ID Mapper (normalized lowercase)
NAME_TO_UNIFIED: dict[str, int | None] = {
    # 0: person
    "person": 0, "pedestrian": 0, "human": 0, "human_adult": 0, "human_child": 0,
    "child": 0, "rider": 0, "cyclist": 0,
    # 1: car
    "car": 1, "hatchback": 1, "sedan": 1, "suv": 1, "muv": 1, "van": 1,
    "4-wheeler": 1, "4_wheeler": 1, "four-wheeler": 1, "taxi": 1, "jeep": 1,
    "mini-van": 1, "minivan": 1, "pickup": 1, "tempo-traveller": 1,
    # 2: two_wheeler
    "motorcycle": 2, "motorbike": 2, "bike": 2, "bicycle": 2, "scooter": 2,
    "2-wheeler": 2, "2_wheeler": 2, "two-wheeler": 2, "two_wheeler": 2,
    # 3: three_wheeler (Indian Auto-Rickshaws!)
    "3-wheeler": 3, "3_wheeler": 3, "three-wheeler": 3, "three_wheeler": 3,
    "auto": 3, "auto-rickshaw": 3, "autorickshaw": 3, "auto rickshaw": 3,
    "e-rickshaw": 3, "erickshaw": 3, "rickshaw": 3, "tuktuk": 3,
    # 4: heavy_vehicle
    "truck": 4, "bus": 4, "lcv": 4, "hcv": 4, "mini-bus": 4, "minibus": 4,
    "mini-truck": 4, "tractor": 4, "water_tanker": 4, "tempo": 4, "commercial": 4,
    "ambulance": 4, "heavy_vehicle": 4, "vehicle_heavy": 4,
    # 5: dog
    "dog": 5, "stray_dog": 5, "animal": 5,
    # 6: pothole_or_manhole
    "pothole": 6, "potholes": 6, "manhole": 6, "open-manholes": 6, "open_manhole": 6,
    # 7: speed_breaker
    "speed_breaker": 7, "speed-breaker": 7, "speed breaker": 7, "speed_bump": 7,
    "speed-bump": 7, "speed bump": 7, "speedbump": 7, "rumbler": 7, "rumblers": 7,
    "breaker": 7, "bump": 7, "hump": 7,
    # 8: cone_or_barrier
    "traffic cone": 8, "cone": 8, "caution_cone": 8, "reflective_cone": 8,
    "teraffic barrel": 8, "traffic barrel": 8, "barrel": 8, "guard rail": 8,
    "barrier": 8, "warning_column": 8, "spherical_roadblock": 8, "festival_tent": 8,
    # 9: stairs_or_curb
    "stairs": 9, "stair": 9, "steps": 9,
    # 10: potted_plant_or_tree
    "plant pot": 10, "potted_plant": 10, "plant": 10, "tree": 10,
    # 11: bin_or_furniture
    "dustbin": 11, "ashcan": 11, "trash": 11, "chair": 11, "bench": 11,
    "corridor_clutter": 11, "smart_locker": 11, "bicycle rack": 11, "fire hydrant": 11,
    # 12: pole_or_pillar
    "electrical pole": 12, "pole": 12, "pillar": 12, "electrical box": 12,
    # 13: puddle_or_glass_trap
    "puddle": 13, "glass_door": 13, "fire_door": 13, "water_puddle": 13,
    # Explicitly ignored background/irrelevant classes
    "building": None, "road": None, "traffic sign": None, "traffic signal": None,
    "pedestrian crosswalk": None, "sky": None, "other": None,
}


@dataclass
class RawRecord:
    source: str
    group_key: str          # Clip/video/folder group so consecutive frames never leak across splits
    img_path: Path
    boxes: list[tuple[int, float, float, float, float]] = field(default_factory=list)  # (cls_id, xc, yc, w, h)


def map_class_name(raw_name: str) -> int | None:
    key = raw_name.strip().lower().replace("_", " ").replace("-", " ")
    if key in NAME_TO_UNIFIED:
        return NAME_TO_UNIFIED[key]
    raw_low = raw_name.strip().lower()
    if raw_low in NAME_TO_UNIFIED:
        return NAME_TO_UNIFIED[raw_low]
    # Substring fallbacks for real-world messy label names
    if "speed" in key or "breaker" in key or "rumbler" in key or "bump" in key:
        return 7
    if "pothole" in key or "manhole" in key:
        return 6
    if "auto" in key or "rickshaw" in key or "three" in key or "3 wheel" in key:
        return 3
    if "two" in key or "2 wheel" in key or "motor" in key or "scoot" in key or "bike" in key or "cycl" in key:
        return 2
    if "truck" in key or "bus" in key or "lcv" in key or "hcv" in key or "tanker" in key or "tempo" in key:
        return 4
    if "car" in key or "suv" in key or "sedan" in key or "hatch" in key or "muv" in key or "van" in key or "4 wheel" in key:
        return 1
    if "person" in key or "pedestrian" in key or "child" in key or "human" in key:
        return 0
    if "dog" in key:
        return 5
    if "cone" in key or "barrel" in key or "rail" in key or "barrier" in key:
        return 8
    if "stair" in key or "step" in key:
        return 9
    if "plant" in key or "tree" in key:
        return 10
    if "bin" in key or "chair" in key or "bench" in key or "clutter" in key or "rack" in key:
        return 11
    if "pole" in key or "pillar" in key:
        return 12
    if "puddle" in key or "glass" in key:
        return 13
    return None


def parse_simple_yaml_names(yaml_path: Path) -> dict[int, str]:
    """Parse YOLOv8 data.yaml class names without external PyYAML dependency."""
    if not yaml_path.exists():
        return {}
    txt = yaml_path.read_text(encoding="utf-8", errors="ignore")
    # Inline list format: names: ['a', 'b', ...]
    m = re.search(r"names\s*:\s*\[([^\]]+)\]", txt, re.DOTALL)
    if m:
        raw_items = [x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()]
        return {i: name for i, name in enumerate(raw_items)}
    # Multiline dict or list format
    names: dict[int, str] = {}
    in_names = False
    idx = 0
    for line in txt.splitlines():
        if re.match(r"^\s*names\s*:\s*$", line):
            in_names = True
            continue
        if in_names:
            if line and not line[0].isspace():
                break
            m_kv = re.match(r"^\s*(\d+)\s*:\s*(.+?)\s*$", line)
            m_li = re.match(r"^\s*-\s*(.+?)\s*$", line)
            if m_kv:
                names[int(m_kv.group(1))] = m_kv.group(2).strip().strip("'\"")
            elif m_li:
                names[idx] = m_li.group(1).strip().strip("'\"")
                idx += 1
    return names


def parse_yolo_txt(txt_path: Path, id_to_unified: dict[int, int | None]) -> list[tuple[int, float, float, float, float]]:
    """Parse YOLO box OR segmentation polygon file -> normalized (cls, xc, yc, w, h)."""
    boxes: list[tuple[int, float, float, float, float]] = []
    if not txt_path.exists():
        return boxes
    for line in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            raw_cid = int(float(parts[0]))
            vals = [float(v) for v in parts[1:]]
        except ValueError:
            continue
        uid = id_to_unified.get(raw_cid)
        if uid is None:
            continue
        if len(vals) == 4:
            xc, yc, bw, bh = vals
        elif len(vals) >= 6 and len(vals) % 2 == 0:
            # Polygon segmentation -> tight bounding box
            xs = vals[0::2]
            ys = vals[1::2]
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            xc, yc, bw, bh = (x0 + x1) / 2.0, (y0 + y1) / 2.0, x1 - x0, y1 - y0
        else:
            continue
        boxes.append((uid, xc, yc, bw, bh))
    return boxes


def infer_group_key(source: str, img_path: Path) -> str:
    """Extract clip/sequence group prefix so burst frames stay in the same Train/Val/Test split."""
    stem = img_path.stem
    # E.g., V001__V001_2022-05-19_10-14.mp4#t=10.4 -> V001
    if "__" in stem:
        return f"{source}:{stem.split('__')[0]}"
    if ".rf." in stem:
        return f"{source}:{stem.split('.rf.')[0]}"
    m = re.match(r"^([A-Za-z_]+\d{1,3})[_-]", stem)
    if m and source in ("mixed_traffic_visaitech",):
        return f"{source}:{m.group(1)}"
    return f"{source}:{img_path.parent.name}:{stem}"


def load_yolo_folder(source: str, root: Path, names_override: dict[int, str] | None = None) -> list[RawRecord]:
    """Auto-discover all image+label pairs in any YOLO directory tree."""
    if not root.exists():
        return []
    names = names_override or {}
    if not names:
        for cand in list(root.rglob("data.yaml")) + list(root.rglob("dataset.yaml")):
            names = parse_simple_yaml_names(cand)
            if names:
                break
        if not names:
            for cand in root.rglob("classes.txt"):
                lines = [l.strip() for l in cand.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
                names = {i: l for i, l in enumerate(lines)}
                break

    id_map = {cid: map_class_name(cname) for cid, cname in names.items()}
    print(f"  [{source}] parsed names={names} -> unified={id_map}", flush=True)

    # Index all label .txt files by stem (and parent split hint)
    lbl_by_key: dict[tuple[str, str], Path] = {}
    lbl_by_stem: dict[str, Path] = {}
    for lp in root.rglob("*.txt"):
        if lp.name.lower() in ("classes.txt", "readme.txt", "readme.dataset.txt", "readme.roboflow.txt"):
            continue
        split_hint = lp.parent.parent.name if lp.parent.name == "labels" else lp.parent.name
        lbl_by_key[(split_hint, lp.stem)] = lp
        lbl_by_stem[lp.stem] = lp

    records: list[RawRecord] = []
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    for imp in root.rglob("*"):
        if imp.suffix.lower() not in exts or not imp.is_file():
            continue
        if imp.name.startswith(".") or "thumbnail" in imp.name.lower():
            continue
        split_hint = imp.parent.parent.name if imp.parent.name == "images" else imp.parent.name
        # Check direct sibling or labels/ mirror first
        cand_lp = imp.with_suffix(".txt")
        if not cand_lp.exists():
            alt = Path(str(imp).replace("/images/", "/labels/")).with_suffix(".txt")
            cand_lp = alt if alt.exists() else lbl_by_key.get((split_hint, imp.stem), lbl_by_stem.get(imp.stem))
        if cand_lp is None or not cand_lp.exists():
            continue
        boxes = parse_yolo_txt(cand_lp, id_map)
        if boxes:
            records.append(RawRecord(source=source, group_key=infer_group_key(source, imp), img_path=imp, boxes=boxes))
    return records


def load_coco_folder(source: str, root: Path, coco_json: Path, img_dir: Path | None = None) -> list[RawRecord]:
    """Load COCO JSON dataset (UVH-26, keremberke/pothole-segmentation, etc.) into unified RawRecords."""
    if not coco_json.exists():
        return []
    coco = json.loads(coco_json.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
    id_map = {cid: map_class_name(cname) for cid, cname in cats.items()}
    print(f"  [{source}] COCO cats={cats} -> unified={id_map}", flush=True)

    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in coco.get("annotations", []):
        anns_by_img[a["image_id"]].append(a)

    # Index available image files by basename
    search_root = img_dir if img_dir and img_dir.exists() else root
    img_lookup: dict[str, Path] = {}
    for p in search_root.rglob("*"):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and p.is_file():
            img_lookup[p.name] = p

    records: list[RawRecord] = []
    for im in coco.get("images", []):
        fn = Path(im["file_name"]).name
        imp = img_lookup.get(fn)
        if not imp:
            continue
        iw = float(im.get("width") or 0)
        ih = float(im.get("height") or 0)
        if iw <= 0 or ih <= 0:
            try:
                with Image.open(imp) as pil_im:
                    iw, ih = float(pil_im.size[0]), float(pil_im.size[1])
            except Exception:
                continue
        boxes: list[tuple[int, float, float, float, float]] = []
        for a in anns_by_img.get(im["id"], []):
            uid = id_map.get(a["category_id"])
            if uid is None:
                continue
            bx, by, bw, bh = a["bbox"]
            xc = (bx + bw / 2.0) / iw
            yc = (by + bh / 2.0) / ih
            boxes.append((uid, xc, yc, bw / iw, bh / ih))
        if boxes:
            records.append(RawRecord(source=source, group_key=infer_group_key(source, imp), img_path=imp, boxes=boxes))
    return records


def compute_dhash(im: Image.Image) -> int:
    """Fast 64-bit perceptual difference hash (catches exact & near-duplicate burst frames)."""
    small = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    px = list(small.getdata())
    bits = 0
    for row in range(8):
        off = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if px[off + col] > px[off + col + 1] else 0)
    return bits


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def compute_sharpness(im: Image.Image) -> float:
    """Edge-energy sharpness score on downscaled grayscale (filters unreadable extreme blur)."""
    small = im.convert("L").resize((160, 120), Image.Resampling.BILINEAR)
    edges = small.filter(ImageFilter.FIND_EDGES)
    return float(ImageStat.Stat(edges).mean[0])


def box_iou(a: tuple[int, float, float, float, float], b: tuple[int, float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a[1] - a[3] / 2, a[2] - a[4] / 2, a[1] + a[3] / 2, a[2] + a[4] / 2
    bx0, by0, bx1, by1 = b[1] - b[3] / 2, b[2] - b[4] / 2, b[1] + b[3] / 2, b[2] + b[4] / 2
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    union = max(1e-9, a[3] * a[4] + b[3] * b[4] - inter)
    return inter / union


def sanitize_boxes(boxes: list[tuple[int, float, float, float, float]]) -> tuple[list[tuple[int, float, float, float, float]], int]:
    """Clip coords to [0,1], drop degenerate/micro boxes, and run same-class duplicate NMS (IoU > 0.85)."""
    cleaned: list[tuple[int, float, float, float, float]] = []
    dropped = 0
    for cid, xc, yc, bw, bh in boxes:
        if not (math.isfinite(xc) and math.isfinite(yc) and math.isfinite(bw) and math.isfinite(bh)):
            dropped += 1
            continue
        x0 = max(0.0, min(1.0, xc - bw / 2.0))
        y0 = max(0.0, min(1.0, yc - bh / 2.0))
        x1 = max(0.0, min(1.0, xc + bw / 2.0))
        y1 = max(0.0, min(1.0, yc + bh / 2.0))
        nw, nh = x1 - x0, y1 - y0
        if nw < 0.008 or nh < 0.008 or (nw * nh) < 0.00015 or (nw > 0.992 and nh > 0.992):
            dropped += 1
            continue
        cand = (cid, round((x0 + x1) / 2.0, 6), round((y0 + y1) / 2.0, 6), round(nw, 6), round(nh, 6))
        # Deduplicate near-identical same-class boxes
        if any(prev[0] == cid and box_iou(prev, cand) > 0.85 for prev in cleaned):
            dropped += 1
            continue
        cleaned.append(cand)
    return cleaned, dropped


def gather_all_raw_records() -> list[RawRecord]:
    """Collect raw records across all 7 harvested datasets."""
    all_recs: list[RawRecord] = []

    # 1. IEEE Indian Speed Breakers (Aditya2302)
    sb_root = RAW_ROOT / "indian_speed_breakers" / "extracted"
    if sb_root.exists():
        # Check if data.yaml exists inside zip; otherwise default all classes to speed_breaker
        recs = load_yolo_folder("indian_speed_breakers", sb_root)
        if not recs:
            recs = load_yolo_folder("indian_speed_breakers", sb_root, names_override={0: "speed_breaker", 1: "rumbler", 2: "speed_breaker"})
        all_recs.extend(recs)

    # 2. Potholes (keremberke - COCO JSON inside train/valid/test folders)
    pot_root = RAW_ROOT / "potholes_keremberke"
    if pot_root.exists():
        found_coco = False
        for cj in pot_root.rglob("_annotations.coco.json"):
            found_coco = True
            all_recs.extend(load_coco_folder("potholes_keremberke", cj.parent, cj, cj.parent))
        if not found_coco:
            all_recs.extend(load_yolo_folder("potholes_keremberke", pot_root, names_override={0: "pothole"}))

    # 2b. Potholes YOLO (Ryukijano CC-BY-4.0, 300 real road potholes)
    ryu_root = RAW_ROOT / "potholes_ryukijano"
    if ryu_root.exists():
        all_recs.extend(load_yolo_folder("potholes_ryukijano", ryu_root, names_override={0: "pothole"}))

    # 3. Asian/Indian Mixed Traffic (visaitech)
    all_recs.extend(
        load_yolo_folder(
            "mixed_traffic_visaitech",
            RAW_ROOT / "mixed_traffic_visaitech",
            names_override={0: "pedestrian", 1: "2-wheeler", 2: "3-wheeler", 3: "4-wheeler"},
        )
    )

    # 4. IISc Bengaluru UVH-26 Official Indian Urban Traffic
    uvh_root = RAW_ROOT / "iisc_uvh26_indian"
    all_recs.extend(load_coco_folder("iisc_uvh26_indian", uvh_root, uvh_root / "uvh26_selected_coco.json", uvh_root / "images"))

    # 5. Ground-Robot Sidewalk Obstacles (Abtinzandi 25-class)
    all_recs.extend(load_yolo_folder("obstacles_abtinzandi", RAW_ROOT / "obstacles_abtinzandi"))

    # 6. Road Objects (Tharun2307)
    all_recs.extend(load_yolo_folder("road_objects_tharun", RAW_ROOT / "road_objects_tharun"))

    # 7. DeccanHeights_Sim Synthetic Hyderabad Edge Cases
    syn_dir = RAW_ROOT / "deccan_heights_synthetic"
    if not syn_dir.exists():
        syn_dir = PROJECT_ROOT / "exports" / "synthetic_dataset_v2"
    if (syn_dir / "coco_annotations.json").exists():
        all_recs.extend(load_coco_folder("deccan_heights_synthetic", syn_dir, syn_dir / "coco_annotations.json", syn_dir))
    else:
        all_recs.extend(load_yolo_folder("deccan_heights_synthetic", syn_dir))

    return all_recs


def render_qa_gallery(items: list[dict[str, Any]], out_path: Path) -> None:
    """Render 4x4 (16-panel) visual QA gallery with color-coded bounding boxes drawn on cleaned images."""
    rng = random.Random(77)
    # Pick diverse samples across all sources
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_src[it["source"]].append(it)
    picked: list[dict[str, Any]] = []
    sources = sorted(by_src.keys())
    idx = 0
    while len(picked) < 16 and idx < 200:
        src = sources[idx % len(sources)]
        pool = by_src[src]
        if pool:
            choice = pool.pop(rng.randrange(len(pool)))
            picked.append(choice)
        idx += 1

    cols, rows = 4, 4
    tw, th = 460, 270
    pad = 12
    header_h = 56
    W = cols * tw + (cols + 1) * pad
    H = header_h + rows * th + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), (15, 23, 42))
    dr = ImageDraw.Draw(canvas)
    dr.text((16, 12), "HYDBOT-4W TRAINING DATASET v1 - VISUAL QA PROOF (CLEANED REAL + SYNTHETIC IMAGES & REMAPPED BOXES)", fill=(248, 250, 252))
    dr.text((16, 32), f"14 Unified Indian Gated-Society Classes | Auto-Deduplicated, Blur-Filtered, Box-Sanitized & Stratified (Train/Val/Test)", fill=(148, 163, 184))

    for i, it in enumerate(picked):
        r, c = divmod(i, cols)
        ox = pad + c * (tw + pad)
        oy = header_h + pad + r * (th + pad)
        try:
            im = Image.open(it["out_img"]).convert("RGB")
        except Exception:
            continue
        # Draw boxes in exact original aspect then letterbox so boxes align pixel-perfectly!
        im_box = im.copy()
        iw, ih = im_box.size
        idr = ImageDraw.Draw(im_box)
        lw = max(2, int(min(iw, ih) / 220))
        for cid, xc, yc, bw, bh in it["boxes"]:
            x0, y0 = int((xc - bw / 2) * iw), int((yc - bh / 2) * ih)
            x1, y1 = int((xc + bw / 2) * iw), int((yc + bh / 2) * ih)
            col = CLASS_COLORS[cid % len(CLASS_COLORS)]
            idr.rectangle([x0, y0, x1, y1], outline=col, width=lw)
            lbl = HYDBOT_CLASSES[cid]
            idr.rectangle([x0, max(0, y0 - 15), min(iw, x0 + len(lbl) * 7 + 8), max(15, y0)], fill=col)
            idr.text((x0 + 3, max(1, y0 - 14)), lbl, fill=(255, 255, 255))
        im_box.thumbnail((tw, th), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (tw, th), (24, 32, 48))
        tile.paste(im_box, ((tw - im_box.width) // 2, (th - im_box.height) // 2))
        tdr = ImageDraw.Draw(tile)
        tdr.rectangle([0, th - 20, tw, th], fill=(10, 15, 26))
        tdr.text((6, th - 16), f"[{it['split'].upper()}] {it['source']} ({len(it['boxes'])} objs)", fill=(226, 232, 240))
        canvas.paste(tile, (ox, oy))

    canvas.save(out_path, quality=92)


def render_class_chart(split_class_counts: dict[str, Counter], out_path: Path) -> None:
    """Render crisp horizontal bar chart of Train / Val / Test bounding-box counts per class."""
    W, H = 1220, 680
    img = Image.new("RGB", (W, H), (15, 23, 42))
    dr = ImageDraw.Draw(img)
    dr.text((24, 18), "HYDBOT-4W UNIFIED 14-CLASS DATASET - BOUNDING BOX DISTRIBUTION (TRAIN / VAL / TEST)", fill=(248, 250, 252))
    dr.text((24, 40), "Blue = Train (75%)  |  Amber = Val (15%)  |  Emerald = Test (10%)", fill=(148, 163, 184))

    totals = [
        split_class_counts["train"][c] + split_class_counts["val"][c] + split_class_counts["test"][c]
        for c in range(len(HYDBOT_CLASSES))
    ]
    max_val = max(1, max(totals))
    left_x = 240
    bar_max_w = W - left_x - 200
    row_h = 40
    start_y = 78

    for cid, cname in enumerate(HYDBOT_CLASSES):
        y = start_y + cid * row_h
        tr = split_class_counts["train"][cid]
        va = split_class_counts["val"][cid]
        te = split_class_counts["test"][cid]
        tot = tr + va + te
        dr.text((24, y + 7), f"{cid:02d}. {cname}", fill=(226, 232, 240))
        dr.rectangle([left_x, y + 6, left_x + bar_max_w, y + 26], fill=(30, 41, 59))
        w_tr = int((tr / max_val) * bar_max_w)
        w_va = int((va / max_val) * bar_max_w)
        w_te = int((te / max_val) * bar_max_w)
        if w_tr:
            dr.rectangle([left_x, y + 6, left_x + w_tr, y + 26], fill=(56, 189, 248))
        if w_va:
            dr.rectangle([left_x + w_tr, y + 6, left_x + w_tr + w_va, y + 26], fill=(245, 158, 11))
        if w_te:
            dr.rectangle([left_x + w_tr + w_va, y + 6, left_x + w_tr + w_va + w_te, y + 26], fill=(16, 185, 129))
        dr.text((left_x + w_tr + w_va + w_te + 8, y + 7), f"{tot:,} ({tr}/{va}/{te})", fill=(203, 213, 225))

    img.save(out_path)


def main() -> None:
    t0 = time.time()
    print("=== STEP 1: Scanning & Parsing All Harvested Real + Synthetic Datasets ===", flush=True)
    raw_records = gather_all_raw_records()
    print(f"Total raw labeled candidates discovered: {len(raw_records)}", flush=True)
    if not raw_records:
        raise RuntimeError("No raw records found in /home/antigravity/hydbot_raw_datasets!")

    # Clean output directory
    if DS_DIR.exists():
        shutil.rmtree(DS_DIR)
    for sp in ("train", "val", "test"):
        (DS_DIR / "images" / sp).mkdir(parents=True, exist_ok=True)
        (DS_DIR / "labels" / sp).mkdir(parents=True, exist_ok=True)

    # Audit counters
    audit = {
        "raw_candidates": len(raw_records),
        "dropped_corrupt_or_unreadable": 0,
        "dropped_tiny_resolution": 0,
        "dropped_bad_exposure": 0,
        "dropped_extreme_blur": 0,
        "dropped_duplicates_dhash": 0,
        "dropped_no_valid_boxes": 0,
        "boxes_sanitized_or_removed": 0,
        "per_source_kept": Counter(),
        "per_source_raw": Counter(),
    }

    print("\n=== STEP 2–6: Integrity, EXIF, Exposure, Blur, Perceptual dHash Deduplication & Box Sanitization ===", flush=True)
    seen_hashes_global: set[int] = set()
    seen_hashes_by_source: dict[str, list[int]] = defaultdict(list)
    kept_items: list[dict[str, Any]] = []

    for idx, rec in enumerate(raw_records, start=1):
        audit["per_source_raw"][rec.source] += 1
        try:
            with Image.open(rec.img_path) as raw_im:
                im = ImageOps.exif_transpose(raw_im).convert("RGB")
                w, h = im.size
        except Exception:
            audit["dropped_corrupt_or_unreadable"] += 1
            continue

        if min(w, h) < 200:
            audit["dropped_tiny_resolution"] += 1
            continue

        mean_luma = float(ImageStat.Stat(im.convert("L")).mean[0])
        if mean_luma < 10.0 or mean_luma > 246.0:
            audit["dropped_bad_exposure"] += 1
            continue

        sharp = compute_sharpness(im)
        if sharp < 3.2 and rec.source != "deccan_heights_synthetic":
            audit["dropped_extreme_blur"] += 1
            continue

        dh = compute_dhash(im)
        # Drop exact duplicates across ALL sources, and near-duplicates (Hamming <= 4) across the full source history
        if dh in seen_hashes_global:
            audit["dropped_duplicates_dhash"] += 1
            continue
        src_hashes = seen_hashes_by_source[rec.source]
        if any(hamming64(dh, prev_h) <= 4 for prev_h in src_hashes):
            audit["dropped_duplicates_dhash"] += 1
            continue
        seen_hashes_global.add(dh)
        src_hashes.append(dh)

        clean_boxes, b_dropped = sanitize_boxes(rec.boxes)
        audit["boxes_sanitized_or_removed"] += b_dropped
        if not clean_boxes:
            audit["dropped_no_valid_boxes"] += 1
            continue

        audit["per_source_kept"][rec.source] += 1
        kept_items.append(
            {
                "source": rec.source,
                "group_key": rec.group_key,
                "src_path": rec.img_path,
                "boxes": clean_boxes,
                "orig_wh": (w, h),
                "sharpness": round(sharp, 1),
                "mean_luma": round(mean_luma, 1),
            }
        )
        if idx % 500 == 0 or idx == len(raw_records):
            print(f"  Cleaned {idx}/{len(raw_records)} -> kept={len(kept_items)} (dups={audit['dropped_duplicates_dhash']}, blur={audit['dropped_extreme_blur']})", flush=True)

    print(f"\n=== STEP 7: Group-Aware Rare-Class Stratified Train / Val / Test Split (75% / 15% / 10%) ===", flush=True)
    # Group items by group_key so frames from the same video clip stay together
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in kept_items:
        groups[it["group_key"]].append(it)

    # Sort groups by rarest class present (so rare classes distribute evenly across Train/Val/Test!)
    total_cls_freq = Counter(b[0] for it in kept_items for b in it["boxes"])
    rng = random.Random(2026)
    group_keys = list(groups.keys())
    rng.shuffle(group_keys)
    group_keys.sort(key=lambda gk: min(total_cls_freq[b[0]] for it in groups[gk] for b in it["boxes"]))

    split_targets = {"train": 0.75, "val": 0.15, "test": 0.10}
    split_counts: Counter = Counter()
    split_cls_counts: dict[str, Counter] = {"train": Counter(), "val": Counter(), "test": Counter()}
    total_kept = len(kept_items)

    # Assign synthetic frames strictly to TRAIN so Val & Test are 100% REAL-WORLD ONLY!
    for gk in group_keys:
        g_items = groups[gk]
        src = g_items[0]["source"]
        if src == "deccan_heights_synthetic":
            chosen_sp = "train"
        else:
            # Pick split with greatest deficit for this group's rarest class (while respecting 75/15/10 ratio)
            rarest_c = min((b[0] for it in g_items for b in it["boxes"]), key=lambda c: total_cls_freq[c])
            best_sp = "train"
            best_score = -1e9
            for sp in ("train", "val", "test"):
                desired_total = split_targets[sp] * total_kept
                overall_need = (desired_total - split_counts[sp]) / max(1.0, desired_total)
                desired_cls = split_targets[sp] * max(1, total_cls_freq[rarest_c])
                cls_need = (desired_cls - split_cls_counts[sp][rarest_c]) / max(1.0, desired_cls)
                sc = overall_need * 0.45 + cls_need * 0.55
                if sc > best_score:
                    best_score = sc
                    best_sp = sp
            chosen_sp = best_sp

        for it in g_items:
            it["split"] = chosen_sp
            split_counts[chosen_sp] += 1
            for b in it["boxes"]:
                split_cls_counts[chosen_sp][b[0]] += 1

    print("\n=== STEP 8: Exporting Clean Resized JPEGs, YOLOv8 Labels, data.yaml, COCO JSON & QA Visuals ===", flush=True)
    coco_by_split: dict[str, dict[str, Any]] = {
        sp: {
            "info": {"description": f"HydBot-4W Real+Synthetic Unified 14-Class Dataset ({sp})", "version": "1.0"},
            "categories": [{"id": i, "name": name} for i, name in enumerate(HYDBOT_CLASSES)],
            "images": [],
            "annotations": [],
        }
        for sp in ("train", "val", "test")
    }
    ann_id_seq = 1

    for idx, it in enumerate(kept_items):
        sp = it["split"]
        stem = f"{it['source'][:10]}_{idx:05d}"
        out_img = DS_DIR / "images" / sp / f"{stem}.jpg"
        out_lbl = DS_DIR / "labels" / sp / f"{stem}.txt"

        with Image.open(it["src_path"]) as raw_im:
            im = ImageOps.exif_transpose(raw_im).convert("RGB")
            # Resize cleanly to max side 1024px (fast training, sharp features, compact Drive archive)
            if max(im.size) > 1024:
                im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            nw, nh = im.size
            im.save(out_img, format="JPEG", quality=90, optimize=True)

        it["out_img"] = out_img
        it["final_wh"] = (nw, nh)

        # Write YOLOv8 label file
        lbl_lines = [f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for cid, xc, yc, bw, bh in it["boxes"]]
        out_lbl.write_text("\n".join(lbl_lines) + "\n", encoding="utf-8")

        # Add to COCO JSON
        img_id = idx + 1
        coco_by_split[sp]["images"].append({"id": img_id, "file_name": f"images/{sp}/{stem}.jpg", "width": nw, "height": nh, "source": it["source"]})
        for cid, xc, yc, bw, bh in it["boxes"]:
            px_w, px_h = bw * nw, bh * nh
            px_x, px_y = (xc - bw / 2.0) * nw, (yc - bh / 2.0) * nh
            coco_by_split[sp]["annotations"].append(
                {
                    "id": ann_id_seq,
                    "image_id": img_id,
                    "category_id": cid,
                    "bbox": [round(px_x, 2), round(px_y, 2), round(px_w, 2), round(px_h, 2)],
                    "area": round(px_w * px_h, 2),
                    "iscrowd": 0,
                }
            )
            ann_id_seq += 1

    # Write data.yaml & classes.txt
    names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(HYDBOT_CLASSES))
    data_yaml = f"""# HydBot-4W Real-World + Synthetic Unified 14-Class YOLOv8/YOLOv11 Dataset
# Generated by DeccanHeights_Sim 8-Step Data Pipeline
# Note: Validation & Test splits contain 100% REAL-WORLD images only (zero synthetic leakage!).

path: .
train: images/train
val: images/val
test: images/test

nc: {len(HYDBOT_CLASSES)}
names:
{names_block}
"""
    (DS_DIR / "data.yaml").write_text(data_yaml, encoding="utf-8")
    (DS_DIR / "classes.txt").write_text("\n".join(HYDBOT_CLASSES) + "\n", encoding="utf-8")

    for sp, cdata in coco_by_split.items():
        (DS_DIR / f"coco_{sp}.json").write_text(json.dumps(cdata), encoding="utf-8")

    # Recommended inverse-frequency class weights for imbalanced rare hazards
    tot_boxes = sum(split_cls_counts["train"].values()) + sum(split_cls_counts["val"].values()) + sum(split_cls_counts["test"].values())
    class_stats = []
    for cid, cname in enumerate(HYDBOT_CLASSES):
        tr, va, te = split_cls_counts["train"][cid], split_cls_counts["val"][cid], split_cls_counts["test"][cid]
        tot = tr + va + te
        weight = round(min(5.0, max(0.5, (tot_boxes / max(1, len(HYDBOT_CLASSES) * max(1, tot))) ** 0.5)), 2)
        class_stats.append({"id": cid, "name": cname, "train": tr, "val": va, "test": te, "total": tot, "recommended_loss_weight": weight})

    # Render QA Visuals
    qa_gallery_path = OUT_ROOT / "qa_samples_with_boxes.png"
    chart_path = OUT_ROOT / "class_distribution_chart.png"
    render_qa_gallery(kept_items, qa_gallery_path)
    render_class_chart(split_cls_counts, chart_path)
    shutil.copy2(qa_gallery_path, DS_DIR / "qa_samples_with_boxes.png")
    shutil.copy2(chart_path, DS_DIR / "class_distribution_chart.png")

    summary = {
        "dataset_name": "HydBot_4W_YOLOv8_Dataset_v1",
        "num_classes": len(HYDBOT_CLASSES),
        "classes": HYDBOT_CLASSES,
        "total_clean_images": len(kept_items),
        "total_clean_boxes": tot_boxes,
        "splits": dict(split_counts),
        "val_and_test_are_100pct_real_world": True,
        "cleaning_audit": {
            "raw_candidates": audit["raw_candidates"],
            "dropped_corrupt_or_unreadable": audit["dropped_corrupt_or_unreadable"],
            "dropped_tiny_resolution": audit["dropped_tiny_resolution"],
            "dropped_bad_exposure": audit["dropped_bad_exposure"],
            "dropped_extreme_blur": audit["dropped_extreme_blur"],
            "dropped_duplicates_dhash": audit["dropped_duplicates_dhash"],
            "dropped_no_valid_boxes": audit["dropped_no_valid_boxes"],
            "boxes_sanitized_or_removed": audit["boxes_sanitized_or_removed"],
            "per_source_raw": dict(audit["per_source_raw"]),
            "per_source_kept": dict(audit["per_source_kept"]),
        },
        "class_distribution": class_stats,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (DS_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_ROOT / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write human-friendly DATASET_REPORT.md
    rows_md = "\n".join(
        f"| `{c['id']:02d}` | `{c['name']}` | {c['train']:,} | {c['val']:,} | {c['test']:,} | **{c['total']:,}** | `{c['recommended_loss_weight']}×` |"
        for c in class_stats
    )
    src_md = "\n".join(
        f"| `{s}` | {audit['per_source_raw'][s]:,} | **{audit['per_source_kept'][s]:,}** |"
        for s in sorted(audit["per_source_raw"].keys())
    )
    report_md = f"""# HydBot-4W Training-Ready Dataset v1 (`HydBot_4W_YOLOv8_Dataset_v1`)

A **cleaned, deduplicated, blur-filtered, box-sanitized, and clip-aware stratified** YOLOv8 / YOLOv11 + COCO object-detection dataset combining **7 real open-source Indian & ground-robot datasets** with **synthetic Hyderabad gated-community edge cases**.

> **Zero Synthetic Leakage Rule:** `val` (`{split_counts['val']:,}` images) and `test` (`{split_counts['test']:,}` images) contain **100% REAL-WORLD images only**. Synthetic Hyderabad frames (`puddle_or_glass_trap`, `B1` pillars, `F12` corridor clutter) are placed exclusively in `train`.

## 1. Cleaning & Filtering Audit Funnel
- **Raw Labeled Candidates Scanned:** `{audit['raw_candidates']:,}`
- **Dropped Corrupt / Unreadable:** `{audit['dropped_corrupt_or_unreadable']:,}`
- **Dropped Tiny (`< 200 px`):** `{audit['dropped_tiny_resolution']:,}`
- **Dropped Bad Exposure (Pitch-Black / Blown-Out):** `{audit['dropped_bad_exposure']:,}`
- **Dropped Extreme Motion Blur:** `{audit['dropped_extreme_blur']:,}`
- **Dropped Exact & Near-Duplicate Burst Frames (`dHash ≤ 4`):** `{audit['dropped_duplicates_dhash']:,}`
- **Sanitized / Removed Invalid or Overlapping Boxes (`IoU > 0.85`):** `{audit['boxes_sanitized_or_removed']:,}`
- **Final Training-Ready Clean Images:** **`{len(kept_items):,}`** (`train={split_counts['train']:,}`, `val={split_counts['val']:,}`, `test={split_counts['test']:,}`)
- **Final Verified Clean Bounding Boxes:** **`{tot_boxes:,}`**

## 2. Multi-Source Provenance
| Source Dataset | Raw Scanned | Clean Kept |
| :--- | :---: | :---: |
{src_md}

## 3. Unified 14-Class Distribution
| ID | Class Name | Train Boxes | Val Boxes | Test Boxes | Total Boxes | Suggested Weight |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
{rows_md}

## 4. Quick Start — Train in 1 Click (Google Colab or Your GeForce Laptop)
1. **Google Colab (Free T4 GPU):** Double-click `Train_HydBot_YOLOv8_Colab.ipynb` right inside this Google Drive folder → **Open with Google Colaboratory** → **Run All**!
2. **Local GeForce Laptop:**
```bash
unzip HydBot_4W_YOLOv8_Dataset_v1.zip
pip install ultralytics
yolo detect train model=yolov8n.pt data=HydBot_4W_YOLOv8_Dataset_v1/data.yaml epochs=60 imgsz=640 batch=16
```
"""
    (DS_DIR / "DATASET_REPORT.md").write_text(report_md, encoding="utf-8")
    (OUT_ROOT / "DATASET_REPORT.md").write_text(report_md, encoding="utf-8")

    # Package clean ZIP archive for fast Google Drive upload & 1-click Colab unzip!
    zip_path = OUT_ROOT / "HydBot_4W_YOLOv8_Dataset_v1.zip"
    print(f"\nPackaging {zip_path} ...", flush=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for f in sorted(DS_DIR.rglob("*")):
            if f.is_file():
                zf.write(f, arcname=f.relative_to(OUT_ROOT))

    zip_mb = round(zip_path.stat().st_size / (1024 * 1024), 1)
    print(f"\n=== DATASET READY! {len(kept_items):,} clean images, {tot_boxes:,} clean boxes, ZIP={zip_mb} MB ===", flush=True)


if __name__ == "__main__":
    main()
