#!/usr/bin/env python3
"""
Resumable High-Throughput Multi-World 55-Class Vision & Metric Depth Dataset Generator
for DeccanHeights_Sim v7 Production (RTX 3050 4GB Tuned).

Dual-mode script:
  1. Orchestrator Mode (run with standard Python / `.venv_gpu/Scripts/python.exe`):
     - Loops cleanly across ALL 5 Society World Archetypes:
         * world_1_deccan_highrise   (`assets_library/arenas/deccan_heights_v5_stitched.blend`)
         * world_2_tight_midsize     (`assets_library/worlds_v6/world_2_tight_midsize.blend`)
         * world_3_villa_community   (`assets_library/worlds_v6/world_3_villa_community.blend`)
         * world_4_luxury_glass_tower(`assets_library/worlds_v6/world_4_luxury_glass_tower.blend`)
         * world_5_heavy_renovation  (`assets_library/worlds_v6/world_5_heavy_renovation.blend`)
     - PLUS builds `--procedural-worlds M` brand-new Procedural Random Societies on the fly
       via `procedural_society_gen.py` + `build_multiworld_blender.py` inside
       `<output>/procedural_worlds/`!
     - Invokes Blender sequentially (1 GPU process at a time -> safe 4 GB VRAM!) in fast
       single-eye mode (~3x faster than stereo+fisheye: ~1.5-2.5 s/frame on Cycles CUDA
       `samples=10`, or ~0.6 s/frame on EEVEE Next), supporting `--resume`.
     - Merges ALL newly rendered worlds PLUS existing `exports/blender_dataset_v5/` (48 frames)
       and `exports/blender_dataset_v6/` (32 frames) into a clean, stratified 85% train / 15% val
       55-class production dataset at `exports/blender_dataset_v7_prod/` with:
         `dataset.yaml`, `classes.txt`, `class_balance_report.json`, `gallery_v7_prod.png`,
         and aligned `images/{train,val}`, `labels/{train,val}`, `depth/{train,val}`!

  2. Blender Worker Mode (invoked automatically with `--blender-worker`):
     - Renders fast single-eye RGB (with 8 extreme weather/lighting regimes + raindrops, dust haze,
       glare bloom, motion blur, low-light noise, and camera pose jitter) + exact 32-bit Z-buffer
       metric depth (`depth_m.npy` float16 + `depth.png`) + 55-class semantic mask + occlusion-
       verified YOLO bounding boxes!

Usage:
  .venv_gpu/Scripts/python.exe blender_sim/batch_render_production_vision.py ^
      --frames-per-world 40 --procedural-worlds 2 --engine CYCLES --samples 10 --resume
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_V5_CATALOG = ROOT / "config" / "indian_society_v5_catalog.json"
DEFAULT_V6_CATALOG = ROOT / "config" / "indian_society_v6_catalog.json"
DEFAULT_OUTPUT_DIR = ROOT / "exports" / "blender_dataset_v7_prod"
HDRI_ROOT = ROOT / "assets_library" / "materials_pbr_1k" / "hdri"
MAX_DEPTH_M = 36.0

ALL_8_REGIMES = [
    "summer_45c_high_noon",
    "sunset_blinding_glare",
    "hdr_ramp_shock",
    "monsoon_storm_overcast",
    "basement_low_light_flicker",
    "night_patrol_streetlamps",
    "night_suv_highbeam_glare",
    "dg_blackout_robot_led",
]

INDIAN_CAR_PAINTS = [
    (0.92, 0.93, 0.95),  # Pearl White
    (0.32, 0.35, 0.39),  # Titan Grey
    (0.08, 0.09, 0.11),  # Abyss Black
    (0.75, 0.11, 0.15),  # Fiery Red
    (0.68, 0.71, 0.75),  # Metallic Silver
    (0.10, 0.24, 0.52),  # Denim Blue
    (0.82, 0.35, 0.11),  # Burnt Orange
    (0.22, 0.34, 0.28),  # Ranger Khaki
]

FIXED_5_WORLDS: list[dict[str, Any]] = [
    {
        "world_id": "world_1_deccan_highrise",
        "blend": ROOT / "assets_library" / "arenas" / "deccan_heights_v5_stitched.blend",
        "layout": ROOT / "assets_library" / "arenas" / "stitched_society_v5_layout.json",
    },
    {
        "world_id": "world_2_tight_midsize",
        "blend": ROOT / "assets_library" / "worlds_v6" / "world_2_tight_midsize.blend",
        "layout": ROOT / "assets_library" / "worlds_v6" / "world_2_tight_midsize_layout.json",
    },
    {
        "world_id": "world_3_villa_community",
        "blend": ROOT / "assets_library" / "worlds_v6" / "world_3_villa_community.blend",
        "layout": ROOT / "assets_library" / "worlds_v6" / "world_3_villa_community_layout.json",
    },
    {
        "world_id": "world_4_luxury_glass_tower",
        "blend": ROOT / "assets_library" / "worlds_v6" / "world_4_luxury_glass_tower.blend",
        "layout": ROOT / "assets_library" / "worlds_v6" / "world_4_luxury_glass_tower_layout.json",
    },
    {
        "world_id": "world_5_heavy_renovation",
        "blend": ROOT / "assets_library" / "worlds_v6" / "world_5_heavy_renovation.blend",
        "layout": ROOT / "assets_library" / "worlds_v6" / "world_5_heavy_renovation_layout.json",
    },
]


def load_55_classes(
    v5_path: Path = DEFAULT_V5_CATALOG,
    v6_path: Path = DEFAULT_V6_CATALOG,
) -> tuple[list[dict[str, Any]], dict[int, tuple[int, int, int]], list[str]]:
    v5 = json.loads(v5_path.read_text(encoding="utf-8"))
    v6 = json.loads(v6_path.read_text(encoding="utf-8"))
    sorted_classes = sorted(
        list(v5["semantic_classes"]) + list(v6["v6_extra_semantic_classes"]),
        key=lambda x: int(x["id"]),
    )
    palette = {int(c["id"]): tuple(int(v) for v in c["rgb"]) for c in sorted_classes}
    names = [str(c["name"]) for c in sorted_classes]
    return sorted_classes, palette, names


# =============================================================================
# PART A: BLENDER WORKER (FAST SINGLE-EYE RGB + Z-BUFFER DEPTH + 55-CLS YOLO)
# =============================================================================
def _run_blender_worker(worker_argv: list[str]) -> None:
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    import bmesh
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Euler, Vector

    from weather_dust_lighting import (
        apply_camera_lens_artifacts_np,
        apply_lighting_regime,
        ensure_node_tree,
        set_bsdf_input,
    )

    p = argparse.ArgumentParser(description="Blender Worker for Fast Single-Eye v7 Production Vision")
    p.add_argument("--blender-worker", action="store_true")
    p.add_argument("--world-id", required=True)
    p.add_argument("--layout", default="")
    p.add_argument("--output", required=True)
    p.add_argument("--frames", type=int, default=40)
    p.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"])
    p.add_argument("--samples", type=int, default=10)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--hfov", type=float, default=110.0)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--v5-catalog", default=str(DEFAULT_V5_CATALOG))
    p.add_argument("--v6-catalog", default=str(DEFAULT_V6_CATALOG))
    args = p.parse_args(worker_argv)

    v5_catalog = json.loads(Path(args.v5_catalog).read_text(encoding="utf-8"))
    sorted_classes, palette_u8, class_names = load_55_classes(Path(args.v5_catalog), Path(args.v6_catalog))

    scene = bpy.context.scene
    layout_path_str = args.layout or str(scene.get("deccan_layout_path", ""))
    if layout_path_str and Path(layout_path_str).exists():
        layout = json.loads(Path(layout_path_str).read_text(encoding="utf-8"))
    else:
        layout = {"world_id": args.world_id, "zones": [], "camera_waypoints": []}

    out_root = Path(args.output).resolve()
    img_dir = out_root / "images"
    dep_dir = out_root / "depth"
    sem_dir = out_root / "semantic"
    lbl_dir = out_root / "labels"
    for d in (img_dir, dep_dir, sem_dir, lbl_dir):
        d.mkdir(parents=True, exist_ok=True)

    meta_jsonl_path = out_root / "frame_meta.jsonl"
    existing_meta: dict[str, dict[str, Any]] = {}
    if args.resume and meta_jsonl_path.exists():
        for line in meta_jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                    existing_meta[rec["stem"]] = rec
                except Exception:
                    pass

    # Check if all frames are already rendered when --resume is enabled
    pending_indices: list[int] = []
    for i in range(args.frames):
        stem = f"frame_{i:04d}"
        ok = (
            args.resume
            and (img_dir / f"{stem}.png").exists()
            and (img_dir / f"{stem}.png").stat().st_size > 512
            and (dep_dir / f"{stem}_depth.png").exists()
            and (dep_dir / f"{stem}_depth_m.npy").exists()
            and (sem_dir / f"{stem}_sem.png").exists()
            and (lbl_dir / f"{stem}.txt").exists()
        )
        if not ok:
            pending_indices.append(i)

    if not pending_indices:
        print(f"[Worker:{args.world_id}] All {args.frames} frames already exist (--resume). Skipping Blender render.")
        return

    # Helper functions inside Blender worker
    def get_eevee_engine_id() -> str:
        prop = scene.render.bl_rna.properties["engine"]
        valid = {item.identifier for item in prop.enum_items}
        return "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in valid else "BLENDER_EEVEE"

    def configure_fast_engine() -> None:
        scene.render.resolution_x = args.width
        scene.render.resolution_y = args.height
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.use_simplify = True
        if hasattr(scene.render, "simplify_texture_limit"):
            scene.render.simplify_texture_limit = "1024"
        if hasattr(scene.render, "simplify_texture_limit_render"):
            scene.render.simplify_texture_limit_render = "1024"

        vl = scene.view_layers[0]
        vl.use_pass_z = True
        vl.use_pass_mist = True
        if hasattr(vl, "use_pass_object_index"):
            vl.use_pass_object_index = True
        if scene.world and hasattr(scene.world, "mist_settings"):
            scene.world.mist_settings.start = 0.0
            scene.world.mist_settings.depth = MAX_DEPTH_M
            scene.world.mist_settings.falloff = "LINEAR"

        if args.engine == "EEVEE":
            scene.render.engine = get_eevee_engine_id()
            if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
                scene.eevee.taa_render_samples = max(6, min(args.samples, 16))
            return

        scene.render.engine = "CYCLES"
        scene.cycles.samples = args.samples
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.05
        scene.cycles.max_bounces = 2
        scene.cycles.diffuse_bounces = 1
        scene.cycles.glossy_bounces = 1
        scene.cycles.transmission_bounces = 2
        scene.cycles.transparent_max_bounces = 4
        scene.cycles.volume_bounces = 0
        scene.cycles.sample_clamp_indirect = 6.0
        scene.cycles.use_denoising = True
        try:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
        except Exception:
            pass
        if hasattr(scene.cycles, "use_persistent_data"):
            scene.cycles.use_persistent_data = True
        if hasattr(scene.cycles, "use_auto_tile"):
            scene.cycles.use_auto_tile = True
            scene.cycles.tile_size = 512

        gpu_ok = False
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for ctype in ("CUDA", "OPTIX"):
                try:
                    prefs.compute_device_type = ctype
                    prefs.get_devices()
                    devs = [d for d in prefs.devices if d.type == ctype]
                    if devs:
                        for d in prefs.devices:
                            d.use = d.type == ctype
                        scene.cycles.device = "GPU"
                        gpu_ok = True
                        print(f"[Worker:{args.world_id}] Cycles GPU active via {ctype} (samples={args.samples})")
                        break
                except Exception:
                    continue
        except Exception:
            pass
        if not gpu_ok:
            scene.cycles.device = "CPU"
            print(f"[Worker:{args.world_id}] Cycles CPU fallback (samples={args.samples})")

    def ensure_camera() -> bpy.types.Object:
        rig_col = bpy.data.collections.get("HydBotRig") or scene.collection
        cam = (
            scene.camera
            or bpy.data.objects.get("HydBot_Stereo_Left")
            or bpy.data.objects.get("HydBot_Stereo_Cam")
        )
        if cam is None:
            cd = bpy.data.cameras.new("HydBot_Prod_Cam")
            cam = bpy.data.objects.new("HydBot_Prod_Cam", cd)
            rig_col.objects.link(cam)
        cam.data.sensor_fit = "HORIZONTAL"
        cam.data.sensor_width = 36.0
        cam.data.angle_x = math.radians(args.hfov)
        cam.data.clip_start = 0.05
        cam.data.clip_end = 160.0
        scene.camera = cam
        return cam

    def separate_basement_bay_pillars() -> None:
        bay_objs = [
            o for o in bpy.data.objects
            if o.type == "MESH"
            and o.get("deccan_asset_id") == "basement_bay_8x8"
            and o.pass_index == 1
            and not any(c.name.startswith("Master") for c in o.users_collection)
        ]
        if not bay_objs or max(bay_objs[0].dimensions) < 6.0:
            return
        src_mesh = bay_objs[0].data
        pillar_quads: dict[str, set[int]] = {}
        for poly in src_mesh.polygons:
            c = poly.center
            if abs(c.x) > 3.05 and abs(c.y) > 3.05 and 0.03 < c.z < 3.15:
                q = f"{'p' if c.x >= 0 else 'm'}{'p' if c.y >= 0 else 'm'}"
                pillar_quads.setdefault(q, set()).add(poly.index)
        if not pillar_quads:
            return
        all_p = set().union(*pillar_quads.values())

        def _extract(name: str, keep: set[int]) -> bpy.types.Mesh:
            nm = src_mesh.copy()
            nm.name = name
            bm = bmesh.new()
            bm.from_mesh(nm)
            bm.faces.ensure_lookup_table()
            del_f = [f for f in bm.faces if f.index not in keep]
            if del_f:
                bmesh.ops.delete(bm, geom=del_f, context="FACES")
            bm.to_mesh(nm)
            bm.free()
            return nm

        shell_mesh = _extract("BasementBay_Shell_BG_v7", {p.index for p in src_mesh.polygons if p.index not in all_p})
        pmeshes = {q: _extract(f"BasementBay_Pillar_{q}_v7", idxs) for q, idxs in pillar_quads.items()}
        for bay_obj in bay_objs:
            bay_obj.data = shell_mesh
            bay_obj.pass_index = 0
            bay_obj["deccan_semantic_id"] = -1
            parent = bay_obj.parent
            inst_name = str(bay_obj.get("deccan_instance_name", parent.name if parent else bay_obj.name))
            tcols = list(bay_obj.users_collection)
            for q, pm in pmeshes.items():
                po = bpy.data.objects.new(f"{inst_name}__pillar_{q}", pm)
                po.parent = parent
                po.location = bay_obj.location.copy()
                po.rotation_euler = bay_obj.rotation_euler.copy()
                po.scale = bay_obj.scale.copy()
                po.pass_index = 1
                po["deccan_semantic_id"] = 0
                po["deccan_asset_id"] = "basement_bay_8x8"
                po["deccan_instance_name"] = f"{inst_name}_pillar_{q}"
                for col in tcols:
                    col.objects.link(po)

    def setup_compositor(tmp_dir: Path, use_cycles_index: bool) -> dict[str, Any]:
        scene.render.use_compositing = True
        if hasattr(scene, "compositing_node_group") and not hasattr(scene, "node_tree"):
            nt = scene.compositing_node_group
            if nt is None:
                nt = bpy.data.node_groups.new("DeccanCompV7", "CompositorNodeTree")
                scene.compositing_node_group = nt
            nt.nodes.clear()
            if not any(getattr(it, "in_out", "") == "OUTPUT" for it in nt.interface.items_tree):
                nt.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
            rl = nt.nodes.new("CompositorNodeRLayers")
            go = nt.nodes.new("NodeGroupOutput")
            nt.links.new(rl.outputs["Image"], go.inputs["Image"])

            depth_sock = rl.outputs.get("Depth") if use_cycles_index else (rl.outputs.get("Mist") or rl.outputs.get("Depth"))
            idx_sock = rl.outputs.get("Object Index") or rl.outputs.get("IndexOB")

            pass_out = nt.nodes.new("CompositorNodeOutputFile")
            pass_out.directory = str(tmp_dir)
            pass_out.file_name = ""
            if hasattr(pass_out.format, "media_type"):
                pass_out.format.media_type = "IMAGE"
            pass_out.format.file_format = "OPEN_EXR"
            pass_out.format.color_depth = "32"
            pass_out.format.color_mode = "RGB"
            pass_out.file_output_items.clear()

            if depth_sock is not None:
                pass_out.file_output_items.new("FLOAT", "depth_")
                nt.links.new(depth_sock, pass_out.inputs["depth_"])
            if use_cycles_index and idx_sock is not None:
                pass_out.file_output_items.new("FLOAT", "index_")
                nt.links.new(idx_sock, pass_out.inputs["index_"])
            return {"uses_mist": not use_cycles_index}

        scene.use_nodes = True
        nt = scene.node_tree
        nt.nodes.clear()
        rl = nt.nodes.new("CompositorNodeRLayers")
        comp = nt.nodes.new("CompositorNodeComposite")
        nt.links.new(rl.outputs["Image"], comp.inputs["Image"])
        depth_out = nt.nodes.new("CompositorNodeOutputFile")
        depth_out.base_path = str(tmp_dir)
        depth_out.format.file_format = "OPEN_EXR"
        depth_out.format.color_depth = "32"
        depth_out.format.color_mode = "RGB"
        depth_out.file_slots[0].path = "depth_"
        depth_sock = rl.outputs.get("Depth") if use_cycles_index else (rl.outputs.get("Mist") or rl.outputs.get("Depth"))
        if depth_sock is not None:
            nt.links.new(depth_sock, depth_out.inputs[0])
        idx_sock = rl.outputs.get("IndexOB") or rl.outputs.get("Object Index")
        if use_cycles_index and idx_sock is not None:
            idx_out = nt.nodes.new("CompositorNodeOutputFile")
            idx_out.base_path = str(tmp_dir)
            idx_out.format.file_format = "OPEN_EXR"
            idx_out.format.color_depth = "32"
            idx_out.format.color_mode = "RGB"
            idx_out.file_slots[0].path = "index_"
            nt.links.new(idx_sock, idx_out.inputs[0])
        return {"uses_mist": not use_cycles_index}

    def find_exr(tmp_dir: Path, prefix: str, frame_num: int) -> Path | None:
        for cand in (
            tmp_dir / f"{prefix}_{frame_num:04d}.exr",
            tmp_dir / f"{prefix}_.exr",
            tmp_dir / f"{prefix}.exr",
        ):
            if cand.exists():
                return cand
        matches = sorted(tmp_dir.glob(f"{prefix}*.exr"))
        return matches[0] if matches else None

    def read_img_arr(fp: Path) -> np.ndarray:
        img = bpy.data.images.load(str(fp), check_existing=False)
        try:
            arr = np.empty(args.width * args.height * 4, dtype=np.float32)
            img.pixels.foreach_get(arr)
            return np.flipud(arr.reshape((args.height, args.width, 4))).copy()
        finally:
            bpy.data.images.remove(img)

    def save_u8_png(arr_u8: np.ndarray, out_p: Path) -> None:
        h, w, _ = arr_u8.shape
        out_p.parent.mkdir(parents=True, exist_ok=True)
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[:, :, :3] = np.flipud(arr_u8).astype(np.float32) / 255.0
        img = bpy.data.images.new(name="__tmp_v7__", width=w, height=h, alpha=False)
        try:
            try:
                img.colorspace_settings.name = "sRGB"
            except Exception:
                pass
            img.pixels.foreach_set(rgba.ravel())
            img.filepath_raw = str(out_p)
            img.file_format = "PNG"
            img.save()
        finally:
            bpy.data.images.remove(img)

    def render_eevee_semantic(tmp_sem: Path) -> tuple[np.ndarray, np.ndarray]:
        orig_mats: dict[bpy.types.Object, list[tuple[str, bpy.types.Material | None]]] = {}
        orig_vt = scene.view_settings.view_transform
        orig_exp = scene.view_settings.exposure
        orig_comp = scene.render.use_compositing
        orig_fp = scene.render.filepath

        bg_node = None
        orig_ws = 1.0
        if scene.world is not None:
            wnt = ensure_node_tree(scene.world)
            if wnt is not None:
                for n in wnt.nodes:
                    if n.type == "BACKGROUND":
                        bg_node = n
                        orig_ws = n.inputs["Strength"].default_value
                        n.inputs["Strength"].default_value = 0.0
                        break

        sem_mats: dict[int, bpy.types.Material] = {}
        for cid, rgb in palette_u8.items():
            m = bpy.data.materials.new(name=f"__sem_v7_{cid}__")
            nt = ensure_node_tree(m)
            nt.nodes.clear()
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            em = nt.nodes.new("ShaderNodeEmission")
            em.inputs["Color"].default_value = (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, 1.0)
            em.inputs["Strength"].default_value = 1.0
            nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
            sem_mats[cid] = m

        bg_mat = bpy.data.materials.new(name="__sem_v7_bg__")
        bnt = ensure_node_tree(bg_mat)
        bnt.nodes.clear()
        bo = bnt.nodes.new("ShaderNodeOutputMaterial")
        be = bnt.nodes.new("ShaderNodeEmission")
        be.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        bnt.links.new(be.outputs["Emission"], bo.inputs["Surface"])

        rain_obj = bpy.data.objects.get("DHV5_RainStreaks")
        rain_hid = rain_obj.hide_render if rain_obj is not None else True
        try:
            if rain_obj is not None:
                rain_obj.hide_render = True
            for obj in bpy.data.objects:
                if obj.type != "MESH" or obj.hide_render:
                    continue
                orig_mats[obj] = [(s.link, s.material) for s in obj.material_slots]
                mat = sem_mats.get(obj.pass_index - 1, bg_mat)
                if len(obj.material_slots) == 0:
                    obj.data.materials.append(mat)
                else:
                    for s in obj.material_slots:
                        s.link = "OBJECT"
                        s.material = mat
            scene.render.use_compositing = False
            try:
                scene.view_settings.view_transform = "Raw"
            except Exception:
                scene.view_settings.view_transform = "Standard"
            scene.view_settings.exposure = 0.0
            orig_taa = getattr(scene.eevee, "taa_render_samples", None) if hasattr(scene, "eevee") else None
            if orig_taa is not None:
                scene.eevee.taa_render_samples = 1
            scene.render.filepath = str(tmp_sem)
            bpy.ops.render.render(write_still=True)
            if orig_taa is not None:
                scene.eevee.taa_render_samples = orig_taa
            arr = read_img_arr(tmp_sem)
            rgb_u8 = np.clip(np.round(arr[:, :, :3] * 255.0), 0, 255).astype(np.uint8)
            cmap = np.full((args.height, args.width), -1, dtype=np.int32)
            for cid, col in palette_u8.items():
                dist = (
                    np.abs(rgb_u8[:, :, 0].astype(np.int32) - col[0])
                    + np.abs(rgb_u8[:, :, 1].astype(np.int32) - col[1])
                    + np.abs(rgb_u8[:, :, 2].astype(np.int32) - col[2])
                )
                cmap[dist <= 10] = cid
            clean = np.full((args.height, args.width, 3), (20, 24, 34), dtype=np.uint8)
            for cid, col in palette_u8.items():
                clean[cmap == cid] = col
            return clean, cmap
        finally:
            if rain_obj is not None:
                rain_obj.hide_render = rain_hid
            for obj, saved in orig_mats.items():
                for idx, (lnk, m) in enumerate(saved):
                    if idx < len(obj.material_slots):
                        obj.material_slots[idx].link = lnk
                        obj.material_slots[idx].material = m
            scene.view_settings.view_transform = orig_vt
            scene.view_settings.exposure = orig_exp
            scene.render.use_compositing = orig_comp
            scene.render.filepath = orig_fp
            if bg_node is not None:
                bg_node.inputs["Strength"].default_value = orig_ws
            for m in list(sem_mats.values()) + [bg_mat]:
                bpy.data.materials.remove(m)

    def extract_yolo_bboxes(cam: bpy.types.Object, class_map: np.ndarray) -> list[dict[str, Any]]:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        cam_pos = cam.matrix_world.translation
        inst_groups: dict[str, tuple[int, list[bpy.types.Object]]] = {}
        for obj in bpy.data.objects:
            if obj.type != "MESH" or obj.hide_render or obj.pass_index <= 0:
                continue
            if any(c.name.startswith("Master") for c in obj.users_collection):
                continue
            cid = obj.pass_index - 1
            if cid < 0 or cid >= len(class_names):
                continue
            ikey = str(obj.get("deccan_instance_name", obj.name))
            if ikey not in inst_groups:
                inst_groups[ikey] = (cid, [])
            inst_groups[ikey][1].append(obj)

        dets: list[dict[str, Any]] = []
        for ikey, (cid, objs) in inst_groups.items():
            if (objs[0].matrix_world.translation - cam_pos).length > MAX_DEPTH_M + 12.0:
                continue
            us: list[float] = []
            vs: list[float] = []
            sample_pts: list[Vector] = []
            min_z = 1e9
            for obj in objs:
                mw = obj.matrix_world
                mesh = obj.data
                nv = len(mesh.vertices)
                if nv == 0:
                    continue
                step = max(1, nv // 120)
                pts = [mw @ mesh.vertices[k].co for k in range(0, nv, step)]
                pts.extend(mw @ Vector(corner) for corner in obj.bound_box)
                for wco in pts:
                    ndc = world_to_camera_view(scene, cam, wco)
                    if 0.08 < ndc.z < MAX_DEPTH_M:
                        us.append(ndc.x)
                        vs.append(1.0 - ndc.y)
                        if ndc.z < min_z:
                            min_z = ndc.z
                        if 0.0 <= ndc.x <= 1.0 and 0.0 <= ndc.y <= 1.0 and len(sample_pts) < 8:
                            sample_pts.append(wco)
            if not us:
                continue
            x1, x2 = max(0.0, min(1.0, min(us))), max(0.0, min(1.0, max(us)))
            y1, y2 = max(0.0, min(1.0, min(vs))), max(0.0, min(1.0, max(vs)))
            bw, bh = x2 - x1, y2 - y1
            if bw < 0.012 or bh < 0.012 or (bw * bh) < 0.0003:
                continue

            px1, px2 = int(x1 * args.width), min(args.width, max(int(x1 * args.width) + 1, int(x2 * args.width)))
            py1, py2 = int(y1 * args.height), min(args.height, max(int(y1 * args.height) + 1, int(y2 * args.height)))
            roi = class_map[py1:py2, px1:px2]
            sem_hits = int(np.count_nonzero(roi == cid))
            sem_ratio = sem_hits / max(1, roi.size)

            ray_hits = 0
            own_set = set(objs)
            for pt in sample_pts[:6]:
                dvec = pt - cam_pos
                dist = dvec.length
                if dist < 1e-4:
                    continue
                hit, _loc, _nrm, _idx, hobj, _mat = scene.ray_cast(depsgraph, cam_pos, dvec.normalized(), distance=dist + 0.05)
                if hit and hobj in own_set:
                    ray_hits += 1

            if sem_hits < 10 and ray_hits == 0:
                continue
            if sem_hits >= 18 and sem_ratio > 0.05:
                ys_h, xs_h = np.nonzero(roi == cid)
                tx1 = (px1 + int(xs_h.min())) / args.width
                tx2 = (px1 + int(xs_h.max()) + 1) / args.width
                ty1 = (py1 + int(ys_h.min())) / args.height
                ty2 = (py1 + int(ys_h.max()) + 1) / args.height
                if (tx2 - tx1) >= 0.012 and (ty2 - ty1) >= 0.012:
                    x1, x2, y1, y2 = tx1, tx2, ty1, ty2
                    bw, bh = x2 - x1, y2 - y1

            dets.append({
                "instance": ikey,
                "class_id": cid,
                "cx": (x1 + x2) * 0.5,
                "cy": (y1 + y2) * 0.5,
                "w": bw,
                "h": bh,
                "min_depth_m": round(min_z, 2),
            })
        return dets

    def randomize_frame(cam: bpy.types.Object, frame_idx: int) -> dict[str, Any]:
        # Deterministic per-frame RNG so --resume generates identical frames!
        rng = random.Random(args.seed + frame_idx * 7919)
        waypoints = layout.get("camera_waypoints", [])
        n_wp = max(1, len(waypoints))
        wp = (
            waypoints[frame_idx % n_wp]
            if waypoints
            else {"pos": [8.0, 10.0, 0.88], "yaw": 0.0, "pitch_deg": -8.0, "zone_id": "default", "tag": "default"}
        )
        zone_id = str(wp.get("zone_id", "default"))
        tag = str(wp.get("tag", f"wp_{frame_idx}"))
        zone_meta = {z["id"]: z for z in layout.get("zones", [])}.get(zone_id, {})
        is_corridor = any(k in zone_id for k in ("corridor", "f12", "f3", "f8", "f4", "f5", "f6", "f7", "f9", "f10"))
        pass_num = frame_idx // n_wp

        # Rich camera pose jitter (tighter inside narrow corridors so camera never clips walls!)
        xy_jit = 0.06 if is_corridor else 0.22
        yaw_jit = 0.10 if is_corridor else 0.20
        p_jit = 4.0
        r_jit = 2.4

        pos = list(wp["pos"])
        # Slight longitudinal shift along waypoint heading on later passes for fresh viewpoints!
        fwd_shift = 0.0 if pass_num == 0 else rng.uniform(-0.35 if is_corridor else -0.85, 0.35 if is_corridor else 0.85)
        base_yaw = float(wp["yaw"])
        cx = pos[0] + math.cos(base_yaw) * fwd_shift + rng.uniform(-xy_jit, xy_jit)
        cy = pos[1] + math.sin(base_yaw) * fwd_shift + rng.uniform(-xy_jit * 0.55, xy_jit * 0.55)
        cz = pos[2] + rng.uniform(-0.03, 0.03)
        cyaw = base_yaw + rng.uniform(-yaw_jit, yaw_jit)
        cpitch = float(wp.get("pitch_deg", -8.0)) + rng.uniform(-p_jit, p_jit)
        croll = rng.uniform(-r_jit, r_jit)

        cam.location = Vector((cx, cy, cz))
        cam.rotation_euler = Euler(
            (math.radians(90.0 + cpitch), math.radians(croll), cyaw - math.pi * 0.5),
            "XYZ",
        )
        scene.camera = cam
        bpy.context.view_layer.update()

        # Cycle ALL 8 extreme weather/lighting regimes with coprime shift across passes!
        regime_idx = (frame_idx + pass_num * 3) % len(ALL_8_REGIMES)
        regime_name = ALL_8_REGIMES[regime_idx]

        # Domain randomization of vehicles, props & articulated parts
        for root in bpy.data.objects:
            if root.type != "EMPTY" or "deccan_asset_id" not in root:
                continue
            rand_raw = root.get("deccan_randomize_json")
            if not rand_raw:
                continue
            rcfg = json.loads(rand_raw)
            base_pos = root.get("deccan_base_pos", list(root.location))
            base_yaw_o = float(root.get("deccan_base_yaw", root.rotation_euler.z))
            j_xy = float(rcfg.get("jitter_xy", 0.0))
            j_yaw = float(rcfg.get("jitter_yaw", 0.0))
            if j_xy > 0.0 or j_yaw > 0.0:
                root.location = Vector((
                    base_pos[0] + rng.uniform(-j_xy, j_xy),
                    base_pos[1] + rng.uniform(-j_xy, j_xy),
                    base_pos[2],
                ))
                root.rotation_euler = Euler((0.0, 0.0, base_yaw_o + rng.uniform(-j_yaw, j_yaw)), "XYZ")

            if rcfg.get("paint"):
                col = rng.choice(INDIAN_CAR_PAINTS)
                for ch in root.children:
                    if ch.type == "MESH" and len(ch.material_slots) > 0 and ch.material_slots[0].link == "OBJECT":
                        m = ch.material_slots[0].material
                        nt = ensure_node_tree(m) if m is not None else None
                        bsdf = nt.nodes.get("Principled BSDF") if nt is not None else None
                        if bsdf is not None:
                            set_bsdf_input(bsdf, ["Base Color"], (col[0], col[1], col[2], 1.0))

            boot_deg = rng.uniform(55.0, 80.0) if (rcfg.get("boot_open_prob", 0.0) > rng.random()) else 0.0
            grill_deg = rng.uniform(*map(float, rcfg["grill_swing_deg"])) if rcfg.get("grill_swing_deg") else None
            gate_deg = rng.uniform(*map(float, rcfg["gate_swing_deg"])) if rcfg.get("gate_swing_deg") else None
            door_frac = rng.uniform(*map(float, rcfg["door_open_frac"])) if rcfg.get("door_open_frac") else None
            boom_deg = rng.uniform(*map(float, rcfg["boom_deg"])) if rcfg.get("boom_deg") else None
            rot_z_deg = rng.uniform(*map(float, rcfg["rot_z_deg"])) if rcfg.get("rot_z_deg") else None
            swing_deg = rng.uniform(*map(float, rcfg["swing_deg"])) if rcfg.get("swing_deg") else None
            spin_deg = rng.uniform(*map(float, rcfg["spin_deg"])) if rcfg.get("spin_deg") else None

            for ch in root.children:
                part = ch.get("deccan_movable_part")
                if not part:
                    continue
                bloc = ch.get("deccan_part_base_loc", [0.0, 0.0, 0.0])
                brot = ch.get("deccan_part_base_rot", [0.0, 0.0, 0.0])
                ch.location = Vector((bloc[0], bloc[1], bloc[2]))
                ch.rotation_euler = Euler((brot[0], brot[1], brot[2]), "XYZ")
                if part == "rear_boot_hatch" and "boot_open_prob" in rcfg:
                    ang = math.radians(boot_deg)
                    ch.rotation_euler = Euler((0.0, -ang, 0.0), "XYZ")
                    if ang > 0.05:
                        ch.location.z += 0.18 * math.sin(ang)
                        ch.location.x -= 0.12 * math.sin(ang)
                elif part == "grill_door_leaf" and grill_deg is not None:
                    ch.rotation_euler = Euler((0.0, 0.0, math.radians(grill_deg)), "XYZ")
                elif part == "iron_gate_leaf" and gate_deg is not None:
                    ch.rotation_euler = Euler((0.0, 0.0, math.radians(gate_deg)), "XYZ")
                elif part in ("cabin_door_l", "landing_door_l", "glass_leaf_l", "door_l", "lift_a_door") and door_frac is not None:
                    ch.location.y -= 0.42 * door_frac
                elif part in ("cabin_door_r", "landing_door_r", "glass_leaf_r", "door_r", "lift_b_door") and door_frac is not None:
                    ch.location.y += 0.42 * door_frac
                elif part == "boom_arm" and boom_deg is not None:
                    ch.rotation_euler = Euler((0.0, -math.radians(boom_deg), 0.0), "XYZ")
                elif part == "glass_rotor" and rot_z_deg is not None:
                    ch.rotation_euler = Euler((0.0, 0.0, math.radians(rot_z_deg)), "XYZ")
                elif part == "curtain_flap" and swing_deg is not None:
                    ch.rotation_euler = Euler((0.0, math.radians(swing_deg), 0.0), "XYZ")
                elif part == "mixer_drum" and spin_deg is not None:
                    ch.rotation_euler = Euler((math.radians(spin_deg), 0.0, 0.0), "XYZ")

        effective_zone = "zone_5_double_basement" if (zone_meta.get("enclosed", False) and cz < 1.5) else zone_id
        w_meta = apply_lighting_regime(scene, regime_name, v5_catalog, HDRI_ROOT, rng=rng, zone_id=effective_zone)
        if "renovation" in args.world_id.lower():
            w_meta["dust"] = round(min(1.0, float(w_meta["dust"]) + 0.25), 3)

        rain_obj = bpy.data.objects.get("DHV5_RainStreaks")
        if rain_obj is not None and not rain_obj.hide_render:
            rain_obj.location = cam.location.copy()
        bpy.context.view_layer.update()

        lux = float(w_meta["lux"])
        low_light_noise = 0.0 if lux >= 150.0 else min(0.85, max(0.20, 1.0 - math.log10(max(1.0, lux)) / 2.25))
        is_bumpy = any(k in tag for k in ("speedbump", "broken_paver", "flood", "drain", "mixer", "gravel", "ramp"))
        motion_blur = rng.uniform(0.14, 0.38) if is_bumpy else rng.uniform(0.0, 0.10)

        w_meta.update({
            "world_id": args.world_id,
            "zone_id": zone_id,
            "waypoint_tag": tag,
            "cam_pos": [round(v, 4) for v in cam.location],
            "cam_yaw_rad": round(cyaw, 4),
            "cam_pitch_deg": round(cpitch, 2),
            "motion_blur": round(motion_blur, 3),
            "low_light_noise": round(low_light_noise, 3),
        })
        return w_meta

    configure_fast_engine()
    separate_basement_bay_pillars()
    cam = ensure_camera()
    use_cycles = args.engine == "CYCLES"
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"deccan_v7_{args.world_id}_"))
    comp_info = setup_compositor(tmp_dir, use_cycles_index=use_cycles)

    t_start = time.perf_counter()
    rendered_now = 0
    try:
        for i in pending_indices:
            t_f = time.perf_counter()
            scene.frame_set(i + 1)
            meta = randomize_frame(cam, i)

            stem = f"frame_{i:04d}"
            rgb_path = img_dir / f"{stem}.png"
            dep_png_path = dep_dir / f"{stem}_depth.png"
            dep_npy_path = dep_dir / f"{stem}_depth_m.npy"
            sem_path = sem_dir / f"{stem}_sem.png"
            lbl_path = lbl_dir / f"{stem}.txt"

            scene.camera = cam
            scene.render.use_compositing = True
            scene.render.filepath = str(rgb_path)
            bpy.ops.render.render(write_still=True)

            rgb_f32 = read_img_arr(rgb_path)
            rgb_raw_u8 = np.clip(np.round(rgb_f32[:, :, :3] * 255.0), 0, 255).astype(np.uint8)
            rgb_u8 = apply_camera_lens_artifacts_np(
                rgb_raw_u8,
                rain=float(meta["rain"]),
                glare=float(meta["glare"]),
                dust=float(meta["dust"]),
                motion_blur=float(meta["motion_blur"]),
                low_light_noise=float(meta["low_light_noise"]),
                rng=random.Random(args.seed + i * 1009 + 1),
            )
            save_u8_png(rgb_u8, rgb_path)

            # Exact 32-bit Z-buffer metric depth -> PNG (0..36m) + float16 .npy!
            depth_exr = find_exr(tmp_dir, "depth", i + 1)
            if depth_exr is not None:
                dep_raw = read_img_arr(depth_exr)[:, :, 0]
                if comp_info["uses_mist"]:
                    depth_m = np.clip(dep_raw, 0.0, 1.0) * MAX_DEPTH_M
                else:
                    depth_m = np.where(np.isfinite(dep_raw) & (dep_raw < 1e5), dep_raw, MAX_DEPTH_M)
                if float(meta["rain"]) > 0.1:
                    pad = np.pad(depth_m, 1, mode="edge")
                    nbrs = np.stack([
                        pad[:-2, :-2], pad[:-2, 1:-1], pad[:-2, 2:],
                        pad[1:-1, :-2],                pad[1:-1, 2:],
                        pad[2:, :-2],  pad[2:, 1:-1],  pad[2:, 2:],
                    ], axis=0)
                    med_nbr = np.median(nbrs, axis=0)
                    far_cnt = np.sum(nbrs > (depth_m[None, :, :] + 4.0), axis=0)
                    depth_m = np.where(far_cnt >= 6, med_nbr, depth_m)
                depth_exr.unlink(missing_ok=True)
            else:
                depth_m = np.full((args.height, args.width), MAX_DEPTH_M, dtype=np.float32)

            dep_norm = (np.clip(depth_m, 0.0, MAX_DEPTH_M) / MAX_DEPTH_M * 255.0).astype(np.uint8)
            save_u8_png(np.stack([dep_norm, dep_norm, dep_norm], axis=-1), dep_png_path)
            np.save(str(dep_npy_path), np.clip(depth_m, 0.0, MAX_DEPTH_M).astype(np.float16))

            # Pixel-exact 55-class semantic mask
            index_exr = find_exr(tmp_dir, "index", i + 1)
            if use_cycles and index_exr is not None:
                idx_raw = read_img_arr(index_exr)[:, :, 0]
                class_map = np.rint(idx_raw).astype(np.int32) - 1
                sem_u8 = np.full((args.height, args.width, 3), (20, 24, 34), dtype=np.uint8)
                for cid, col in palette_u8.items():
                    sem_u8[class_map == cid] = col
                index_exr.unlink(missing_ok=True)
            else:
                sem_u8, class_map = render_eevee_semantic(tmp_dir / f"eevee_sem_{i:04d}.png")
            save_u8_png(sem_u8, sem_path)

            # Occlusion-verified 55-class YOLO boxes
            dets = extract_yolo_bboxes(cam, class_map)
            yolo_lines = [
                f"{d['class_id']} {d['cx']:.6f} {d['cy']:.6f} {d['w']:.6f} {d['h']:.6f}"
                for d in dets
            ]
            lbl_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

            rec = {"stem": stem, "n_boxes": len(dets), "meta": meta}
            existing_meta[stem] = rec
            with meta_jsonl_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")

            rendered_now += 1
            dt = time.perf_counter() - t_f
            print(
                f"[{i + 1:03d}/{args.frames:03d}] {args.world_id:28s} | {meta['lighting_regime']:26s} | "
                f"{len(dets):2d} boxes | {dt:.2f}s",
                flush=True,
            )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    wall = time.perf_counter() - t_start
    print(
        f"[Worker:{args.world_id}] Done: rendered {rendered_now} new frames "
        f"(total {args.frames}) in {wall:.1f}s ({wall / max(1, rendered_now):.2f} s/frame)",
        flush=True,
    )


# =============================================================================
# PART B: ORCHESTRATOR (MULTI-WORLD + PROCEDURAL + STRATIFIED MERGE + GALLERY)
# =============================================================================
def find_blender_executable(override: str = "") -> Path:
    if override and Path(override).exists():
        return Path(override).resolve()
    candidates = [
        ROOT / "tools" / "blender" / "blender-5.3.1-windows-x64" / "blender.exe",
        *sorted((ROOT / "tools" / "blender").glob("**/blender.exe")),
    ]
    for c in candidates:
        if c.exists():
            return c.resolve()
    which = shutil.which("blender")
    if which:
        return Path(which).resolve()
    raise FileNotFoundError("Could not find Blender executable. Pass --blender-exe <path>.")


def _draw_gallery_v7(
    samples: list[dict[str, Any]],
    palette_u8: dict[int, tuple[int, int, int]],
    out_path: Path,
) -> None:
    """Create a rich 4-column contact sheet: [RGB+YOLO | Turbo Depth | RGB+YOLO | Turbo Depth]."""
    from PIL import Image, ImageDraw

    if not samples:
        return
    # Pick up to 16 diverse samples spanning all worlds and regimes
    chosen = samples[:16]
    tw, th = 320, 180
    pad = 8
    rows = math.ceil(len(chosen) / 2)
    cols = 4  # 2 samples per row x (RGB+YOLO, Depth)
    gw = cols * tw + (cols + 1) * pad
    gh = rows * th + (rows + 1) * pad
    canvas = Image.new("RGB", (gw, gh), (14, 18, 26))
    draw = ImageDraw.Draw(canvas)

    def _turbo(depth_m: np.ndarray) -> np.ndarray:
        t = 1.0 - np.clip(depth_m / MAX_DEPTH_M, 0.0, 1.0)
        r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
        g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
        b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
        return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)

    for idx, item in enumerate(chosen):
        r = idx // 2
        pair_c = idx % 2
        y0 = pad + r * (th + pad)
        x_rgb = pad + (pair_c * 2) * (tw + pad)
        x_dep = pad + (pair_c * 2 + 1) * (tw + pad)

        rgb_img = Image.open(item["dst_img"]).convert("RGB").resize((tw, th), Image.BILINEAR)
        d_rgb = ImageDraw.Draw(rgb_img)
        if item["dst_lbl"].exists():
            for line in item["dst_lbl"].read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cid = int(float(parts[0]))
                cx, cy, bw, bh = map(float, parts[1:5])
                x1 = max(0, int((cx - bw * 0.5) * tw))
                y1 = max(0, int((cy - bh * 0.5) * th))
                x2 = min(tw - 1, int((cx + bw * 0.5) * tw))
                y2 = min(th - 1, int((cy + bh * 0.5) * th))
                col = palette_u8.get(cid, (0, 255, 160))
                d_rgb.rectangle([x1, y1, x2, y2], outline=col, width=2)
        tag = f"{item['world_id'][:18]} | {item['regime'][:16]}"
        d_rgb.rectangle([0, 0, tw, 16], fill=(10, 14, 22))
        d_rgb.text((4, 2), tag, fill=(235, 242, 255))
        canvas.paste(rgb_img, (x_rgb, y0))

        if item["dst_dep_npy"] is not None and item["dst_dep_npy"].exists():
            dm = np.load(str(item["dst_dep_npy"])).astype(np.float32)
            dep_img = Image.fromarray(_turbo(dm)).resize((tw, th), Image.BILINEAR)
        elif item["dst_dep_png"] is not None and item["dst_dep_png"].exists():
            gray = np.asarray(Image.open(item["dst_dep_png"]).convert("L"), dtype=np.float32) / 255.0 * MAX_DEPTH_M
            dep_img = Image.fromarray(_turbo(gray)).resize((tw, th), Image.BILINEAR)
        else:
            dep_img = Image.new("RGB", (tw, th), (24, 30, 42))
        canvas.paste(dep_img, (x_dep, y0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path))


def merge_stratified_v7_dataset(
    out_root: Path,
    raw_world_dirs: list[tuple[str, Path]],
    include_v5_v6: bool = True,
    val_ratio: float = 0.15,
    seed: int = 2027,
) -> dict[str, Any]:
    """
    Merge all newly rendered worlds PLUS existing v5 (48 frames) & v6 (32 frames) into a clean
    stratified 85% train / 15% val 55-class dataset with aligned RGB, YOLO labels, and metric depth!
    """
    from PIL import Image

    sorted_classes, palette_u8, class_names = load_55_classes()

    # Collect all source records grouped by world_id for stratified 85/15 split
    records_by_world: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def _add_source_dir(source_tag: str, world_id: str, src_dir: Path) -> int:
        img_d = src_dir / "images"
        lbl_d = src_dir / "labels"
        dep_d = src_dir / "depth"
        if not img_d.is_dir():
            return 0

        # Load optional metadata for regime tracking
        regime_map: dict[str, str] = {}
        meta_jsonl = src_dir / "frame_meta.jsonl"
        if meta_jsonl.exists():
            for ln in meta_jsonl.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    try:
                        rec = json.loads(ln)
                        regime_map[rec["stem"]] = str(rec.get("meta", {}).get("lighting_regime", "unknown"))
                    except Exception:
                        pass
        coco_json = src_dir / "coco_annotations.json"
        if not regime_map and coco_json.exists():
            try:
                cj = json.loads(coco_json.read_text(encoding="utf-8"))
                for im in cj.get("images", []):
                    st = Path(im["file_name"]).stem
                    regime_map[st] = str(im.get("meta", {}).get("lighting_regime", "unknown"))
            except Exception:
                pass

        added = 0
        for img_p in sorted(img_d.glob("*.png")):
            stem = img_p.stem
            lbl_p = lbl_d / f"{stem}.txt"
            dep_npy = dep_d / f"{stem}_depth_m.npy"
            dep_png = dep_d / f"{stem}_depth.png"
            uid = f"{source_tag}__{world_id}__{stem}"
            records_by_world[world_id].append({
                "uid": uid,
                "source": source_tag,
                "world_id": world_id,
                "stem": stem,
                "regime": regime_map.get(stem, "unknown"),
                "src_img": img_p,
                "src_lbl": lbl_p if lbl_p.exists() else None,
                "src_dep_npy": dep_npy if dep_npy.exists() else None,
                "src_dep_png": dep_png if dep_png.exists() else None,
            })
            added += 1
        return added

    # 1. Newly rendered v7_prod worlds
    for wid, wdir in raw_world_dirs:
        _add_source_dir("v7prod", wid, wdir)

    # 2. Existing v5 (48 frames, World 1) and v6 (32 frames, Worlds 2-5)
    if include_v5_v6:
        v5_dir = ROOT / "exports" / "blender_dataset_v5"
        if v5_dir.is_dir():
            _add_source_dir("v5", "world_1_deccan_highrise", v5_dir)
        v6_root = ROOT / "exports" / "blender_dataset_v6"
        for wname in (
            "world_2_tight_midsize",
            "world_3_villa_community",
            "world_4_luxury_glass_tower",
            "world_5_heavy_renovation",
        ):
            wd = v6_root / wname
            if wd.is_dir():
                _add_source_dir("v6", wname, wd)

    # Clean & recreate train/val output dirs cleanly so stale files never linger
    for sub in (
        "images/train", "images/val",
        "labels/train", "labels/val",
        "depth/train", "depth/val",
    ):
        d = out_root / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    split_counts = Counter()
    world_split_counts: dict[str, dict[str, int]] = {}
    regime_counts = Counter()
    source_counts = Counter()
    class_box_counts = Counter()
    class_image_counts = Counter()
    total_boxes = 0
    gallery_candidates: list[dict[str, Any]] = []

    for wid in sorted(records_by_world.keys()):
        recs = list(records_by_world[wid])
        rng.shuffle(recs)
        n_total = len(recs)
        n_val = max(1, int(round(n_total * val_ratio))) if n_total >= 4 else 0
        val_set = set(r["uid"] for r in recs[:n_val])
        world_split_counts[wid] = {"total": n_total, "train": 0, "val": 0}

        picked_for_gallery = 0
        for rec in recs:
            split = "val" if rec["uid"] in val_set else "train"
            uid = rec["uid"]
            dst_img = out_root / "images" / split / f"{uid}.png"
            dst_lbl = out_root / "labels" / split / f"{uid}.txt"
            dst_dep_npy = out_root / "depth" / split / f"{uid}_depth_m.npy"
            dst_dep_png = out_root / "depth" / split / f"{uid}_depth.png"

            shutil.copy2(rec["src_img"], dst_img)

            # Copy & sanitize 55-class YOLO labels
            valid_lines: list[str] = []
            seen_cids_in_img: set[int] = set()
            if rec["src_lbl"] is not None:
                for raw_ln in rec["src_lbl"].read_text(encoding="utf-8").splitlines():
                    parts = raw_ln.strip().split()
                    if len(parts) < 5:
                        continue
                    cid = int(float(parts[0]))
                    if 0 <= cid < len(class_names):
                        valid_lines.append(f"{cid} {parts[1]} {parts[2]} {parts[3]} {parts[4]}")
                        class_box_counts[cid] += 1
                        seen_cids_in_img.add(cid)
                        total_boxes += 1
            dst_lbl.write_text("\n".join(valid_lines) + ("\n" if valid_lines else ""), encoding="utf-8")
            for cid in seen_cids_in_img:
                class_image_counts[cid] += 1

            # Copy exact float16 metric depth (or convert from v5 0..36m depth PNG cleanly!)
            if rec["src_dep_npy"] is not None:
                shutil.copy2(rec["src_dep_npy"], dst_dep_npy)
                if rec["src_dep_png"] is not None:
                    shutil.copy2(rec["src_dep_png"], dst_dep_png)
            elif rec["src_dep_png"] is not None:
                shutil.copy2(rec["src_dep_png"], dst_dep_png)
                g_u8 = np.asarray(Image.open(rec["src_dep_png"]).convert("L"), dtype=np.float32)
                depth_m = (g_u8 / 255.0) * MAX_DEPTH_M
                np.save(str(dst_dep_npy), np.clip(depth_m, 0.0, MAX_DEPTH_M).astype(np.float16))
            else:
                dst_dep_npy = None
                dst_dep_png = None

            split_counts[split] += 1
            world_split_counts[wid][split] += 1
            regime_counts[rec["regime"]] += 1
            source_counts[rec["source"]] += 1

            if picked_for_gallery < 3:
                gallery_candidates.append({
                    "world_id": wid,
                    "regime": rec["regime"],
                    "dst_img": dst_img,
                    "dst_lbl": dst_lbl,
                    "dst_dep_npy": dst_dep_npy,
                    "dst_dep_png": dst_dep_png,
                })
                picked_for_gallery += 1

    # Write classes.txt & dataset.yaml
    (out_root / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")
    yaml_lines = [
        "# DeccanHeights_Sim v7 Production 55-Class Multi-World + Procedural Dataset",
        f"path: {out_root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(class_names)}",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(class_names)]
    (out_root / "dataset.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    # Build gallery_v7_prod.png covering every world!
    # Interleave worlds cleanly so all 7 worlds (5 archetypes + 2 procedural) appear in the gallery
    by_w_gal: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in gallery_candidates:
        by_w_gal[g["world_id"]].append(g)
    interleaved_gal: list[dict[str, Any]] = []
    for k in range(3):
        for wid in sorted(by_w_gal.keys()):
            if k < len(by_w_gal[wid]):
                interleaved_gal.append(by_w_gal[wid][k])
    _draw_gallery_v7(interleaved_gal[:16], palette_u8, out_root / "gallery_v7_prod.png")

    per_class_report = [
        {
            "id": i,
            "name": class_names[i],
            "instances": int(class_box_counts.get(i, 0)),
            "images": int(class_image_counts.get(i, 0)),
        }
        for i in range(len(class_names))
    ]
    present_classes = sum(1 for c in per_class_report if c["instances"] > 0)

    report = {
        "schema_version": "7.0.0",
        "dataset_dir": str(out_root.resolve()),
        "total_frames": int(split_counts["train"] + split_counts["val"]),
        "train_frames": int(split_counts["train"]),
        "val_frames": int(split_counts["val"]),
        "val_ratio_actual": round(split_counts["val"] / max(1, split_counts["train"] + split_counts["val"]), 4),
        "total_annotations": int(total_boxes),
        "mean_boxes_per_frame": round(total_boxes / max(1, split_counts["train"] + split_counts["val"]), 2),
        "num_classes": len(class_names),
        "present_classes": present_classes,
        "by_source": dict(source_counts),
        "by_world": world_split_counts,
        "by_lighting_regime": dict(sorted(regime_counts.items())),
        "per_class": per_class_report,
        "gallery_path": str((out_root / "gallery_v7_prod.png").resolve()),
    }
    (out_root / "class_balance_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_orchestrator() -> None:
    p = argparse.ArgumentParser(description="DeccanHeights_Sim v7 Production Multi-World Vision Dataset Batch Renderer")
    p.add_argument("--frames-per-world", type=int, default=40, help="New frames to render per fixed society world (x5)")
    p.add_argument("--procedural-worlds", type=int, default=2, help="Number of brand-new procedural random societies to build & render")
    p.add_argument("--procedural-frames", type=int, default=20, help="New frames to render per procedural random society")
    p.add_argument("--procedural-seed-base", type=int, default=701, help="Base seed for procedural random societies")
    p.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"])
    p.add_argument("--samples", type=int, default=10, help="Cycles samples per frame (RTX 3050 4GB tuned)")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--output", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--resume", action="store_true", help="Resume cleanly skipping already-built worlds & frames")
    p.add_argument("--no-include-v5-v6", action="store_true", help="Skip merging existing v5/v6 datasets")
    p.add_argument("--merge-only", action="store_true", help="Skip Blender rendering and only run stratified dataset merge")
    p.add_argument("--blender-exe", default="", help="Optional path to blender.exe")
    args = p.parse_args()

    out_root = Path(args.output).resolve()
    raw_root = out_root / "raw_worlds"
    proc_root = out_root / "procedural_worlds"
    raw_root.mkdir(parents=True, exist_ok=True)
    proc_root.mkdir(parents=True, exist_ok=True)

    t_global = time.perf_counter()
    world_jobs: list[dict[str, Any]] = []
    for idx, w in enumerate(FIXED_5_WORLDS):
        world_jobs.append({
            "world_id": w["world_id"],
            "blend": w["blend"],
            "layout": w["layout"],
            "frames": args.frames_per_world,
            "seed": args.seed + idx * 10007,
            "out_dir": raw_root / w["world_id"],
        })

    # Build procedural random society layouts & .blend worlds on the fly
    blender_exe = None if args.merge_only else find_blender_executable(args.blender_exe)
    for pi in range(args.procedural_worlds):
        pseed = args.procedural_seed_base + pi * 101
        wid = f"random_society_seed_{pseed}"
        lpath = proc_root / f"{wid}_layout.json"
        bpath = proc_root / f"{wid}.blend"

        if not args.merge_only and (not args.resume or not bpath.exists() or not lpath.exists()):
            print(f"\n[ProcGen] Building procedural society '{wid}' (seed={pseed}) via build_multiworld_blender.py ...", flush=True)
            cmd_build = [
                str(blender_exe),
                "--background",
                "--python",
                str(THIS_DIR / "build_multiworld_blender.py"),
                "--",
                "--random-seed",
                str(pseed),
                "--worlds-dir",
                str(proc_root),
                "--engine",
                args.engine,
                "--samples",
                str(args.samples),
            ]
            subprocess.run(cmd_build, check=True, cwd=str(ROOT))

        world_jobs.append({
            "world_id": wid,
            "blend": bpath,
            "layout": lpath,
            "frames": args.procedural_frames,
            "seed": args.seed + (10 + pi) * 10007,
            "out_dir": raw_root / wid,
        })

    # Render each world sequentially in Blender (single GPU process -> zero 4 GB VRAM OOM!)
    if not args.merge_only:
        assert blender_exe is not None
        print(
            f"\n[BatchRender v7] Engine={args.engine} samples={args.samples} | "
            f"{len(FIXED_5_WORLDS)} fixed worlds x {args.frames_per_world} frames + "
            f"{args.procedural_worlds} procedural worlds x {args.procedural_frames} frames "
            f"= {len(FIXED_5_WORLDS)*args.frames_per_world + args.procedural_worlds*args.procedural_frames} new frames",
            flush=True,
        )
        for job in world_jobs:
            if not job["blend"].exists():
                raise FileNotFoundError(f"Missing world .blend: {job['blend']}")
            print(f"\n=== Rendering {job['world_id']} ({job['frames']} frames, {args.engine}@{args.samples}spp) ===", flush=True)
            cmd = [
                str(blender_exe),
                "--background",
                str(job["blend"]),
                "--python",
                str(Path(__file__).resolve()),
                "--",
                "--blender-worker",
                "--world-id",
                job["world_id"],
                "--layout",
                str(job["layout"]),
                "--output",
                str(job["out_dir"]),
                "--frames",
                str(job["frames"]),
                "--engine",
                args.engine,
                "--samples",
                str(args.samples),
                "--width",
                str(args.width),
                "--height",
                str(args.height),
                "--seed",
                str(job["seed"]),
            ]
            if args.resume:
                cmd.append("--resume")
            subprocess.run(cmd, check=True, cwd=str(ROOT))

    # Merge into clean stratified 85% train / 15% val 55-class production dataset
    print("\n[Merge v7] Assembling stratified 85/15 55-class dataset + class_balance_report.json + gallery_v7_prod.png ...", flush=True)
    raw_world_dirs = [(j["world_id"], j["out_dir"]) for j in world_jobs if j["out_dir"].is_dir()]
    report = merge_stratified_v7_dataset(
        out_root=out_root,
        raw_world_dirs=raw_world_dirs,
        include_v5_v6=not args.no_include_v5_v6,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    elapsed_total = time.perf_counter() - t_global
    print("=" * 80)
    print(f"  DeccanHeights_Sim v7 Production Vision Dataset READY ({elapsed_total:.1f}s)")
    print(f"  Total Frames : {report['total_frames']} (train={report['train_frames']}, val={report['val_frames']})")
    print(f"  Annotations  : {report['total_annotations']} boxes ({report['mean_boxes_per_frame']} / frame)")
    print(f"  55-Class Cov : {report['present_classes']} / {report['num_classes']} classes active")
    print(f"  By Source    : {report['by_source']}")
    print(f"  Output YAML  : {out_root / 'dataset.yaml'}")
    print(f"  Gallery PNG  : {out_root / 'gallery_v7_prod.png'}")
    print("=" * 80)


if __name__ == "__main__":
    if "--blender-worker" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
        _run_blender_worker(argv)
    else:
        run_orchestrator()
