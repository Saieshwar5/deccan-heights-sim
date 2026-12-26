#!/usr/bin/env python3
"""
Modular 3D Asset & 1K PBR Material Validator for DeccanHeights_Sim (v4 / v5 / v6).

Default mode audits all 75 v5 assets (39 v4 base + 36 v5 expansion) and all 14 1K PBR
flooring materials, writing `assets_library/validation_report.json` (100% backwards-
compatible with `tests/verify_v5_full_stack.py`).

`--v6` mode audits ALL 96 modular Smart Assets (39 v4 + 36 v5 + 21 v6) and all 14 1K PBR
flooring materials against:
  - `config/indian_society_v2_catalog.json` (39 v4 base modular_assets)
  - `config/indian_society_v5_catalog.json` (36 v5_expansion_assets + 14 flooring_materials)
  - `config/indian_society_v6_catalog.json` (21 v6_expansion_assets + 10 extra semantic classes)
and writes `assets_library/validation_report_v6.json` with `assets_passed: 96`,
`v4_assets_passed: 39`, `v5_assets_passed: 36`, `v6_assets_passed: 21`, `materials_passed: 14`.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
V4_CATALOG_PATH = ROOT / "config" / "indian_society_v2_catalog.json"
V5_CATALOG_PATH = ROOT / "config" / "indian_society_v5_catalog.json"
V6_CATALOG_PATH = ROOT / "config" / "indian_society_v6_catalog.json"
CATALOG_PATH = V5_CATALOG_PATH
ASSETS_LIB = ROOT / "assets_library"
MAT_PBR_DIR = ASSETS_LIB / "materials_pbr_1k"
REPORT_PATH = ASSETS_LIB / "validation_report.json"
REPORT_V6_PATH = ASSETS_LIB / "validation_report_v6.json"

HERO_CATEGORIES = {"architecture", "vehicles", "actors"}
PROP_CATEGORIES = {"props_corridor", "props_society"}
REQUIRED_ASSET_JSON_KEYS = {
    "id", "category", "dims_m", "actual_bbox_m", "semantic_id", "semantic_name",
    "triangle_count", "vertex_count", "movable_parts", "traps", "friction", "mass_kg", "origin",
}


def _parse_obj(obj_path: Path) -> dict:
    verts: list[tuple[float, float, float]] = []
    uvs = 0
    norms = 0
    tri_count = 0
    groups: dict[str, int] = {}
    used_mats: set[str] = set()
    mtllibs: list[str] = []
    curr_group = "default"
    index_errors = 0
    missing_uv_or_norm_faces = 0

    for raw in obj_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cmd = parts[0]
        if cmd == "v" and len(parts) >= 4:
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif cmd == "vt":
            uvs += 1
        elif cmd == "vn":
            norms += 1
        elif cmd == "g":
            curr_group = parts[1] if len(parts) > 1 else "default"
            groups.setdefault(curr_group, 0)
        elif cmd == "usemtl" and len(parts) >= 2:
            used_mats.add(parts[1])
        elif cmd == "mtllib" and len(parts) >= 2:
            mtllibs.append(parts[1])
        elif cmd == "f" and len(parts) >= 4:
            face_verts = parts[1:]
            n_tris = len(face_verts) - 2
            tri_count += n_tris
            groups[curr_group] = groups.get(curr_group, 0) + n_tris
            for tok in face_verts:
                comps = tok.split("/")
                vi = int(comps[0])
                if vi == 0 or abs(vi) > len(verts):
                    index_errors += 1
                if len(comps) < 3 or not comps[1] or not comps[2]:
                    missing_uv_or_norm_faces += 1
                else:
                    ti, ni = int(comps[1]), int(comps[2])
                    if ti == 0 or abs(ti) > uvs or ni == 0 or abs(ni) > norms:
                        index_errors += 1

    if verts:
        xs = [p[0] for p in verts]
        ys = [p[1] for p in verts]
        zs = [p[2] for p in verts]
        bbox_min = [min(xs), min(ys), min(zs)]
        bbox_max = [max(xs), max(ys), max(zs)]
        dims = [bbox_max[i] - bbox_min[i] for i in range(3)]
        center_xy = [(bbox_min[0] + bbox_max[0]) * 0.5, (bbox_min[1] + bbox_max[1]) * 0.5]
    else:
        bbox_min = [0.0, 0.0, 0.0]
        bbox_max = [0.0, 0.0, 0.0]
        dims = [0.0, 0.0, 0.0]
        center_xy = [0.0, 0.0]

    return {
        "vertex_count": len(verts),
        "uv_count": uvs,
        "normal_count": norms,
        "triangle_count": tri_count,
        "groups": groups,
        "used_materials": sorted(used_mats),
        "mtllibs": mtllibs,
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "dims": dims,
        "center_xy": center_xy,
        "index_errors": index_errors,
        "missing_uv_or_norm_faces": missing_uv_or_norm_faces,
    }


def _parse_mtl(mtl_path: Path) -> tuple[set[str], list[str]]:
    defined: set[str] = set()
    tex_refs: list[str] = []
    for raw in mtl_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        if parts[0] == "newmtl":
            defined.add(parts[1].strip())
        elif parts[0] in ("map_Kd", "map_Bump", "map_Ks", "map_d", "bump"):
            tex_refs.append(parts[1].strip())
    return defined, tex_refs


def _validate_single_asset(
    cat: str,
    entry: dict,
    tri_budget: int,
    catalog_version: str,
) -> dict:
    aid = entry["id"]
    asset_dir = ASSETS_LIB / cat / aid
    errors: list[str] = []
    warnings: list[str] = []

    req_files = ["visual.obj", "visual.mtl", "collision.obj", "model.sdf", "asset.json"]
    for fn in req_files:
        fp = asset_dir / fn
        if not fp.exists() or fp.stat().st_size == 0:
            errors.append(f"Missing or empty required file: {fn}")

    obj_info: dict = {}
    coll_info: dict = {}
    if not errors:
        # Parse visual.obj
        obj_info = _parse_obj(asset_dir / "visual.obj")
        if obj_info["vertex_count"] == 0 or obj_info["triangle_count"] == 0:
            errors.append("visual.obj has zero vertices or triangles")
        if obj_info["uv_count"] == 0:
            errors.append("visual.obj missing vt UV coordinates")
        if obj_info["normal_count"] == 0:
            errors.append("visual.obj missing vn vertex normals")
        if obj_info["index_errors"] > 0:
            errors.append(f"visual.obj has {obj_info['index_errors']} invalid face indices")
        if obj_info["missing_uv_or_norm_faces"] > 0:
            errors.append(f"visual.obj has {obj_info['missing_uv_or_norm_faces']} face vertices missing vt/vn")
        if obj_info["triangle_count"] > tri_budget:
            errors.append(f"Triangle count {obj_info['triangle_count']} exceeds budget {tri_budget}")
        if "visual.mtl" not in obj_info["mtllibs"]:
            errors.append("visual.obj does not reference mtllib visual.mtl")

        # Bounds & origin checks
        z_min = obj_info["bbox_min"][2]
        if abs(z_min) > 0.05:
            errors.append(f"Origin Z_min={z_min:.4f}m exceeds ±0.05m tolerance")
        cx, cy = obj_info["center_xy"]
        target_dims = [float(x) for x in entry["dims_m"]]
        if abs(cx) > max(0.05, 0.06 * target_dims[0]) or abs(cy) > max(0.05, 0.06 * target_dims[1]):
            errors.append(f"Origin XY center ({cx:.4f}, {cy:.4f}) is not centered near (0, 0)")

        actual_dims = obj_info["dims"]
        for axis_name, act, exp in zip(("X", "Y", "Z"), actual_dims, target_dims):
            rel = abs(act - exp) / max(exp, 1e-6)
            if rel > 0.105:
                errors.append(f"BBox {axis_name}={act:.4f}m differs from catalog {exp:.4f}m by {rel*100:.1f}% (>10%)")

        # Movable parts OBJ groups check
        movable = list(entry.get("movable_parts", []))
        for part in movable:
            if part not in obj_info["groups"] or obj_info["groups"][part] <= 0:
                errors.append(f"Movable part group 'g {part}' missing or empty in visual.obj")

        # Parse visual.mtl
        defined_mats, tex_refs = _parse_mtl(asset_dir / "visual.mtl")
        for um in obj_info["used_materials"]:
            if um not in defined_mats:
                errors.append(f"Material '{um}' used in visual.obj but undefined in visual.mtl")
        for tref in tex_refs:
            tpath = asset_dir / tref
            if not tpath.exists():
                errors.append(f"Referenced texture '{tref}' in visual.mtl does not exist")
            else:
                try:
                    with Image.open(tpath) as im:
                        im.verify()
                except Exception as exc:
                    errors.append(f"Corrupt texture '{tref}': {exc}")

        # Parse collision.obj
        coll_info = _parse_obj(asset_dir / "collision.obj")
        if coll_info["triangle_count"] == 0 or coll_info["index_errors"] > 0:
            errors.append("collision.obj invalid or has zero triangles")

        # Parse & validate model.sdf (Gazebo Harmonic SDF 1.9)
        try:
            tree = ET.parse(asset_dir / "model.sdf")
            root_xml = tree.getroot()
            if root_xml.tag != "sdf" or root_xml.attrib.get("version") != "1.9":
                errors.append(
                    f"model.sdf root must be <sdf version='1.9'>, got <{root_xml.tag} version='{root_xml.attrib.get('version')}'>"
                )
            model_el = root_xml.find("model")
            if model_el is None:
                errors.append("model.sdf missing <model> element")
            else:
                links = {el.attrib.get("name", "") for el in model_el.findall("link")}
                if "base_link" not in links:
                    errors.append("model.sdf missing <link name='base_link'>")
                if model_el.find(".//visual") is None or model_el.find(".//collision") is None:
                    errors.append("model.sdf missing <visual> or <collision>")
                if model_el.find(".//friction/ode/mu") is None:
                    errors.append("model.sdf missing <surface><friction><ode><mu>")
                joints = model_el.findall("joint")
                joint_children = {j.findtext("child", "").strip() for j in joints}
                for j in joints:
                    p_link = j.findtext("parent", "").strip()
                    c_link = j.findtext("child", "").strip()
                    if p_link != "world" and p_link not in links:
                        errors.append(f"model.sdf joint '{j.attrib.get('name')}' references unknown parent link '{p_link}'")
                    if c_link not in links:
                        errors.append(f"model.sdf joint '{j.attrib.get('name')}' references unknown child link '{c_link}'")
                for part in movable:
                    if f"{part}_link" not in joint_children:
                        errors.append(f"model.sdf missing <joint> driving movable part '{part}'")
        except ET.ParseError as exc:
            errors.append(f"model.sdf XML parse error: {exc}")

        # Parse & validate asset.json
        try:
            meta = json.loads((asset_dir / "asset.json").read_text(encoding="utf-8"))
            missing_keys = REQUIRED_ASSET_JSON_KEYS - set(meta.keys())
            if missing_keys:
                errors.append(f"asset.json missing keys: {sorted(missing_keys)}")
            if meta.get("origin") != "bottom_center_z0_facing_plus_x":
                errors.append(f"asset.json origin mismatch: {meta.get('origin')}")
            if meta.get("id") != aid or meta.get("category") != cat:
                errors.append("asset.json id/category mismatch")
        except Exception as exc:
            errors.append(f"asset.json parse error: {exc}")

    return {
        "id": aid,
        "category": cat,
        "catalog_version": catalog_version,
        "passed": len(errors) == 0,
        "triangle_count": obj_info.get("triangle_count", 0),
        "collision_triangle_count": coll_info.get("triangle_count", 0),
        "vertex_count": obj_info.get("vertex_count", 0),
        "triangle_budget": tri_budget,
        "expected_dims_m": entry["dims_m"],
        "actual_dims_m": [round(x, 5) for x in obj_info.get("dims", [0.0, 0.0, 0.0])],
        "z_min_m": round(obj_info.get("bbox_min", [0.0, 0.0, 0.0])[2], 5),
        "movable_parts_checked": entry.get("movable_parts", []),
        "errors": errors,
        "warnings": warnings,
    }


def validate_all(v4_only: bool = False, include_v6: bool = False) -> tuple[dict, bool]:
    v4_catalog = json.loads(V4_CATALOG_PATH.read_text(encoding="utf-8"))
    v5_catalog = None if v4_only or not V5_CATALOG_PATH.exists() else json.loads(V5_CATALOG_PATH.read_text(encoding="utf-8"))
    v6_catalog = None
    if include_v6 and not v4_only:
        if not V6_CATALOG_PATH.exists():
            raise FileNotFoundError(f"v6 catalog not found: {V6_CATALOG_PATH}")
        v6_catalog = json.loads(V6_CATALOG_PATH.read_text(encoding="utf-8"))

    active_catalog = v5_catalog if v5_catalog is not None else v4_catalog
    budget_hero_v4 = int(v4_catalog["gpu_budget"]["max_tris_hero_asset"])
    budget_prop_v4 = int(v4_catalog["gpu_budget"]["max_tris_prop_asset"])
    budget_hero_v5 = int(active_catalog["gpu_budget"]["max_tris_hero_asset"])
    budget_prop_v5 = int(active_catalog["gpu_budget"]["max_tris_prop_asset"])
    budget_hero_v6 = int(v6_catalog["gpu_budget"]["max_tris_hero_asset"]) if v6_catalog is not None else budget_hero_v5
    budget_prop_v6 = int(v6_catalog["gpu_budget"]["max_tris_prop_asset"]) if v6_catalog is not None else budget_prop_v5
    max_tex_floor = int(active_catalog["gpu_budget"]["max_texture_px_floor"])

    asset_results: list[dict] = []
    material_results: list[dict] = []
    all_passed = True

    # 1. Validate all 39 v4 base modular assets
    categories_seen: list[str] = []
    for cat, items in v4_catalog["modular_assets"].items():
        if cat not in categories_seen:
            categories_seen.append(cat)
        tri_budget = budget_hero_v4 if cat in HERO_CATEGORIES else budget_prop_v4
        for entry in items:
            res = _validate_single_asset(cat, entry, tri_budget=tri_budget, catalog_version="v4")
            if not res["passed"]:
                all_passed = False
            asset_results.append(res)

    # 2. Validate all 36 v5 expansion modular assets (when validating v5 or v6)
    if v5_catalog is not None:
        for cat, items in v5_catalog.get("v5_expansion_assets", {}).items():
            if cat not in categories_seen:
                categories_seen.append(cat)
            tri_budget = budget_hero_v5 if cat in HERO_CATEGORIES else budget_prop_v5
            for entry in items:
                res = _validate_single_asset(cat, entry, tri_budget=tri_budget, catalog_version="v5")
                if not res["passed"]:
                    all_passed = False
                asset_results.append(res)

    # 3. Validate all 21 v6 reliability & multi-world expansion assets (when --v6 is enabled)
    if v6_catalog is not None:
        for cat, items in v6_catalog.get("v6_expansion_assets", {}).items():
            if cat not in categories_seen:
                categories_seen.append(cat)
            tri_budget = budget_hero_v6 if cat in HERO_CATEGORIES else budget_prop_v6
            for entry in items:
                res = _validate_single_asset(cat, entry, tri_budget=tri_budget, catalog_version="v6")
                if not res["passed"]:
                    all_passed = False
                asset_results.append(res)

    # 4. Validate all flooring PBR materials (14 in v5/v6, 10 in v4-only)
    for mat_id, spec in active_catalog["flooring_materials"].items():
        mat_dir = MAT_PBR_DIR / mat_id
        errors = []
        sizes: dict[str, list[int]] = {}
        for channel in ("albedo.png", "roughness.png", "normal.png"):
            fp = mat_dir / channel
            if not fp.exists() or fp.stat().st_size == 0:
                errors.append(f"Missing or empty texture: {channel}")
                continue
            try:
                with Image.open(fp) as im:
                    w, h = im.size
                    sizes[channel] = [w, h]
                    if w != h or w not in (1024, 2048):
                        errors.append(f"{channel} expected 1024x1024 (or 2048x2048), got {w}x{h}")
                    if w > max_tex_floor or h > max_tex_floor:
                        errors.append(f"{channel} exceeds max_texture_px_floor ({max_tex_floor})")
            except Exception as exc:
                errors.append(f"Failed to read {channel}: {exc}")

        passed = len(errors) == 0
        if not passed:
            all_passed = False
        material_results.append({
            "id": mat_id,
            "label": spec.get("label", mat_id),
            "roughness_tier": spec.get("roughness_tier"),
            "passed": passed,
            "sizes": sizes,
            "errors": errors,
        })

    # Summary statistics by category and by catalog version
    cat_stats: dict[str, dict] = {}
    for cat in categories_seen:
        rows = [r for r in asset_results if r["category"] == cat]
        tris = [r["triangle_count"] for r in rows]
        c_entry = {
            "count": len(rows),
            "passed": sum(1 for r in rows if r["passed"]),
            "failed": sum(1 for r in rows if not r["passed"]),
            "v4_count": sum(1 for r in rows if r["catalog_version"] == "v4"),
            "v5_count": sum(1 for r in rows if r["catalog_version"] == "v5"),
            "total_triangles": sum(tris),
            "min_triangles": min(tris) if tris else 0,
            "max_triangles": max(tris) if tris else 0,
            "avg_triangles": round(sum(tris) / len(tris), 1) if tris else 0.0,
        }
        if v6_catalog is not None:
            c_entry["v6_count"] = sum(1 for r in rows if r["catalog_version"] == "v6")
        cat_stats[cat] = c_entry

    v4_rows = [r for r in asset_results if r["catalog_version"] == "v4"]
    v5_rows = [r for r in asset_results if r["catalog_version"] == "v5"]
    v6_rows = [r for r in asset_results if r["catalog_version"] == "v6"]
    assets_passed = sum(1 for r in asset_results if r["passed"])
    v4_assets_passed = sum(1 for r in v4_rows if r["passed"])
    v5_assets_passed = sum(1 for r in v5_rows if r["passed"])
    v6_assets_passed = sum(1 for r in v6_rows if r["passed"])
    materials_passed = sum(1 for m in material_results if m["passed"])

    summary_block = {
        "total_assets": len(asset_results),
        "assets_passed": assets_passed,
        "assets_failed": len(asset_results) - assets_passed,
        "v4_total_assets": len(v4_rows),
        "v4_assets_passed": v4_assets_passed,
        "v4_assets_failed": len(v4_rows) - v4_assets_passed,
        "v5_total_assets": len(v5_rows),
        "v5_assets_passed": v5_assets_passed,
        "v5_assets_failed": len(v5_rows) - v5_assets_passed,
        "total_pbr_materials": len(material_results),
        "materials_passed": materials_passed,
        "materials_failed": len(material_results) - materials_passed,
        "total_visual_triangles": sum(r["triangle_count"] for r in asset_results),
        "total_collision_triangles": sum(r["collision_triangle_count"] for r in asset_results),
        "v4_visual_triangles": sum(r["triangle_count"] for r in v4_rows),
        "v5_visual_triangles": sum(r["triangle_count"] for r in v5_rows),
        "by_category": cat_stats,
    }
    if v6_catalog is not None:
        summary_block["v6_total_assets"] = len(v6_rows)
        summary_block["v6_assets_passed"] = v6_assets_passed
        summary_block["v6_assets_failed"] = len(v6_rows) - v6_assets_passed
        summary_block["v6_visual_triangles"] = sum(r["triangle_count"] for r in v6_rows)

    report = {
        "schema_version": v6_catalog.get("schema_version", "6.0.0") if v6_catalog is not None else active_catalog.get("schema_version", "5.0.0"),
        "validated_utc": datetime.now(timezone.utc).isoformat(),
        "overall_passed": all_passed,
        "assets_passed": assets_passed,
        "v4_assets_passed": v4_assets_passed,
        "v5_assets_passed": v5_assets_passed,
        "materials_passed": materials_passed,
        "summary": summary_block,
        "assets": asset_results,
        "materials": material_results,
    }
    if v6_catalog is not None:
        report["v6_assets_passed"] = v6_assets_passed

    out_path = REPORT_V6_PATH if v6_catalog is not None else REPORT_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report, all_passed


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate all DeccanHeights_Sim modular assets & 1K PBR materials.")
    parser.add_argument("--v4-only", action="store_true", help="Validate only the 39 v4 base assets and 10 v4 materials")
    parser.add_argument("--v6", action="store_true", help="Validate ALL 96 assets (39 v4 + 36 v5 + 21 v6) and write validation_report_v6.json")
    args = parser.parse_args()

    report, passed = validate_all(v4_only=args.v4_only, include_v6=args.v6)
    s = report["summary"]
    if args.v4_only:
        label = "v4"
    elif args.v6:
        label = "v6 (39 v4 + 36 v5 + 21 v6 = 96 ASSETS)"
    else:
        label = "v5 (39 v4 + 36 v5 = 75 ASSETS)"
    out_path = REPORT_V6_PATH if (args.v6 and not args.v4_only) else REPORT_PATH

    print("=" * 98)
    print(f"DECCAN HEIGHTS SIM {label} — MODULAR ASSET & 1K PBR MATERIAL VALIDATION REPORT")
    print("=" * 98)
    for r in report["assets"]:
        status = "PASS" if r["passed"] else "FAIL"
        ver = r["catalog_version"]
        print(
            f"  [{status}] [{ver}] {r['category']:15s}/{r['id']:30s} | tris={r['triangle_count']:5d}/{r['triangle_budget']:5d} "
            f"| zmin={r['z_min_m']:+.4f} | dims={r['actual_dims_m']}"
        )
        for err in r["errors"]:
            print(f"         ERROR: {err}")
    print("-" * 98)
    for m in report["materials"]:
        status = "PASS" if m["passed"] else "FAIL"
        print(f"  [{status}] material/{m['id']:30s} | sizes={m['sizes']}")
        for err in m["errors"]:
            print(f"         ERROR: {err}")
    print("=" * 98)
    v6_str = (
        f", v6: {s['v6_assets_passed']}/{s['v6_total_assets']}"
        if "v6_total_assets" in s else ""
    )
    v6_tri_str = f", v6 new: {s['v6_visual_triangles']:,}" if "v6_visual_triangles" in s else ""
    print(
        f"ASSETS: {s['assets_passed']}/{s['total_assets']} passed "
        f"(v4: {s['v4_assets_passed']}/{s['v4_total_assets']}, v5: {s['v5_assets_passed']}/{s['v5_total_assets']}{v6_str}) | "
        f"MATERIALS: {s['materials_passed']}/{s['total_pbr_materials']} passed | "
        f"TOTAL VISUAL TRIS: {s['total_visual_triangles']:,} "
        f"(v5 new: {s['v5_visual_triangles']:,}{v6_tri_str})"
    )
    print(f"Report written: {out_path}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
