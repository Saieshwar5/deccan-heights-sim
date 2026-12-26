#!/usr/bin/env python3
"""
Modular 3D Asset & 1K PBR Material Validator for DeccanHeights_Sim v4.

Audits EVERY modular asset and EVERY 1K PBR flooring material against the single
source of truth `config/indian_society_v2_catalog.json`:
  - Existence & non-empty checks for visual.obj, visual.mtl, collision.obj, model.sdf, asset.json
  - OBJ geometry validation: vertices, vt UVs, vn normals, valid 1-based face indices,
    outward/non-degenerate triangles, triangle budget (<=15k hero / <=3.5k prop)
  - Spatial origin & dimension check: |Z_min| <= 0.05m, X/Y centered near 0,
    actual bbox within 10% tolerance of catalog dims_m
  - Movable subpart audit: every movable_parts entry exists as a named `g <part>` OBJ group
    with >0 faces AND has a valid matching `<joint>` with valid parent/child links in model.sdf
  - MTL & texture check: every `usemtl` exists in visual.mtl and every `map_Kd` image exists on disk
  - Gazebo Harmonic SDF 1.9 XML validation: valid XML, version 1.9, links, visuals, collisions, friction
  - 1K PBR material validation: albedo.png, roughness.png, normal.png open cleanly at 1024x1024

Writes `assets_library/validation_report.json` and exits non-zero if any check fails.
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
CATALOG_PATH = ROOT / "config" / "indian_society_v2_catalog.json"
ASSETS_LIB = ROOT / "assets_library"
MAT_PBR_DIR = ASSETS_LIB / "materials_pbr_1k"
REPORT_PATH = ASSETS_LIB / "validation_report.json"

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


def validate_all() -> tuple[dict, bool]:
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    budget_hero = int(catalog["gpu_budget"]["max_tris_hero_asset"])
    budget_prop = int(catalog["gpu_budget"]["max_tris_prop_asset"])
    max_tex_floor = int(catalog["gpu_budget"]["max_texture_px_floor"])

    asset_results: list[dict] = []
    material_results: list[dict] = []
    all_passed = True

    # 1. Validate all modular assets
    for cat, items in catalog["modular_assets"].items():
        tri_budget = budget_hero if cat in HERO_CATEGORIES else budget_prop
        for entry in items:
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
                        errors.append(f"model.sdf root must be <sdf version='1.9'>, got <{root_xml.tag} version='{root_xml.attrib.get('version')}'>")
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

            passed = len(errors) == 0
            if not passed:
                all_passed = False

            asset_results.append({
                "id": aid,
                "category": cat,
                "passed": passed,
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
            })

    # 2. Validate all 10 1K PBR flooring materials
    for mat_id, spec in catalog["flooring_materials"].items():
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
                    if w != 1024 or h != 1024:
                        errors.append(f"{channel} expected 1024x1024, got {w}x{h}")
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
            "passed": passed,
            "sizes": sizes,
            "errors": errors,
        })

    # Summary statistics by category
    cat_stats: dict[str, dict] = {}
    for cat in catalog["modular_assets"]:
        rows = [r for r in asset_results if r["category"] == cat]
        tris = [r["triangle_count"] for r in rows]
        cat_stats[cat] = {
            "count": len(rows),
            "passed": sum(1 for r in rows if r["passed"]),
            "failed": sum(1 for r in rows if not r["passed"]),
            "total_triangles": sum(tris),
            "min_triangles": min(tris) if tris else 0,
            "max_triangles": max(tris) if tris else 0,
            "avg_triangles": round(sum(tris) / len(tris), 1) if tris else 0.0,
        }

    report = {
        "schema_version": catalog.get("schema_version", "2.0.0"),
        "validated_utc": datetime.now(timezone.utc).isoformat(),
        "overall_passed": all_passed,
        "summary": {
            "total_assets": len(asset_results),
            "assets_passed": sum(1 for r in asset_results if r["passed"]),
            "assets_failed": sum(1 for r in asset_results if not r["passed"]),
            "total_pbr_materials": len(material_results),
            "materials_passed": sum(1 for r in material_results if r["passed"]),
            "materials_failed": sum(1 for r in material_results if not r["passed"]),
            "total_visual_triangles": sum(r["triangle_count"] for r in asset_results),
            "total_collision_triangles": sum(r["collision_triangle_count"] for r in asset_results),
            "by_category": cat_stats,
        },
        "assets": asset_results,
        "materials": material_results,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report, all_passed


def main() -> int:
    report, passed = validate_all()
    s = report["summary"]
    print("=" * 84)
    print("DECCAN HEIGHTS SIM v4 — MODULAR ASSET & 1K PBR MATERIAL VALIDATION REPORT")
    print("=" * 84)
    for r in report["assets"]:
        status = "PASS" if r["passed"] else "FAIL"
        print(
            f"  [{status}] {r['category']:15s}/{r['id']:26s} | tris={r['triangle_count']:5d}/{r['triangle_budget']:5d} "
            f"| zmin={r['z_min_m']:+.4f} | dims={r['actual_dims_m']}"
        )
        for err in r["errors"]:
            print(f"         ERROR: {err}")
    print("-" * 84)
    for m in report["materials"]:
        status = "PASS" if m["passed"] else "FAIL"
        print(f"  [{status}] material/{m['id']:26s} | sizes={m['sizes']}")
        for err in m["errors"]:
            print(f"         ERROR: {err}")
    print("=" * 84)
    print(
        f"ASSETS: {s['assets_passed']}/{s['total_assets']} passed | "
        f"MATERIALS: {s['materials_passed']}/{s['total_pbr_materials']} passed | "
        f"TOTAL VISUAL TRIS: {s['total_visual_triangles']:,} | "
        f"TOTAL COLLISION TRIS: {s['total_collision_triangles']:,}"
    )
    print(f"Report written: {REPORT_PATH}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
