#!/usr/bin/env python3
"""
Blender 5.3.1 / 4.x Stereo + 140° Fisheye Multi-World Synthetic Vision Dataset Renderer
for DeccanHeights_Sim v6.

Works seamlessly across ANY society `.blend` (World 1 Deccan High-Rise, Worlds 2-5 v6
Archetypes, or any procedurally generated `random_society_seed_<N>.blend`)!

Renders per frame across ALL 8 Extreme Lighting & Weather Regimes:
  - `images/frame_XXXX.png`              : Front Stereo Left RGB (640x360, with weather/lens artifacts)
  - `stereo_right/frame_XXXX_right.png`  : Front Stereo Right RGB (calibrated parallel rectified pair, baseline=0.14m!)
  - `fisheye_side/frame_XXXX_fisheye.png`: (when `--render-fisheye`) 140° Side-BEV view with real Brown-Conrady
                                           radial barrel distortion (`k1=-0.26, k2=0.06`) in pure NumPy!
  - `depth/frame_XXXX_depth.png`         : Exact 32-bit Z-buffer metric depth normalized 0..36m
  - `depth/frame_XXXX_depth_m.npy`       : Exact float16 metric depth in meters (H, W) for quantitative StereoSGBM eval!
  - `semantic/frame_XXXX_sem.png`        : 55-class pixel-exact semantic mask (IDs 0..54)
  - `labels/frame_XXXX.txt`              : 55-class occlusion-verified YOLO boxes

Dataset metadata & summary:
  - `stereo_calib.json` (`fx, fy, cx, cy, baseline_m=0.14, width=640, height=360`, Q-matrix, fisheye coeffs)
  - `classes.txt` (55 classes), `dataset.yaml` (`nc: 55`), `coco_annotations.json`
  - `gallery_v6.png` (4-column contact sheet: Stereo Left | Stereo Right | Metric Depth | 55-Class Semantic!)

Usage:
  .\\tools\\blender\\blender-5.3.1-windows-x64\\blender.exe --background ^
      assets_library/worlds_v6/world_2_tight_midsize.blend ^
      --python blender_sim/render_v6_stereo_multiworld.py -- ^
      --frames 12 --output exports/blender_dataset_v6/world_2 --render-fisheye --samples 16
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=DeprecationWarning)

import bmesh
import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Vector

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from weather_dust_lighting import (  # noqa: E402
    apply_camera_lens_artifacts_np,
    apply_lighting_regime,
    ensure_node_tree,
    set_bsdf_input,
)

ROOT = THIS_DIR.parent
DEFAULT_V5_CATALOG = ROOT / "config" / "indian_society_v5_catalog.json"
DEFAULT_V6_CATALOG = ROOT / "config" / "indian_society_v6_catalog.json"
HDRI_ROOT = ROOT / "assets_library" / "materials_pbr_1k" / "hdri"

MAX_DEPTH_M = 36.0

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


# =============================================================================
# CLI PARSING
# =============================================================================
def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="Render DeccanHeights_Sim v6 Stereo + Fisheye Multi-World Dataset")
    parser.add_argument("--frames", type=int, default=12, help="Frames to render across world waypoints & 8 regimes")
    parser.add_argument("--output", default=str(ROOT / "exports" / "blender_dataset_v6"))
    parser.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"])
    parser.add_argument("--samples", type=int, default=16, help="Cycles samples (RTX 3050 4GB tuned)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--baseline", type=float, default=0.14, help="Stereo camera baseline in meters (default 0.14m)")
    parser.add_argument("--hfov", type=float, default=110.0, help="Front stereo horizontal FOV in degrees")
    parser.add_argument("--fisheye-hfov", type=float, default=140.0, help="Side-BEV fisheye horizontal FOV in degrees")
    parser.add_argument("--fisheye-k1", type=float, default=-0.26, help="Brown-Conrady radial distortion k1")
    parser.add_argument("--fisheye-k2", type=float, default=0.06, help="Brown-Conrady radial distortion k2")
    parser.add_argument("--render-fisheye", action="store_true", help="Also render 140° barrel-distorted side-BEV view")
    parser.add_argument("--v5-catalog", default=str(DEFAULT_V5_CATALOG))
    parser.add_argument("--v6-catalog", default=str(DEFAULT_V6_CATALOG))
    parser.add_argument("--layout", default="", help="Layout JSON path (auto-detected from .blend if omitted)")
    parser.add_argument("--regime", default="all", help="Specific regime name, or 'all' to cycle all 8 regimes")
    return parser.parse_args(argv)


# =============================================================================
# PURE-NUMPY BROWN-CONRADY RADIAL BARREL DISTORTION (140° FISHEYE SIDE-BEV)
# =============================================================================
def apply_brown_conrady_barrel_np(
    rgb_u8: np.ndarray,
    k1: float = -0.26,
    k2: float = 0.06,
) -> np.ndarray:
    """
    Apply real Brown-Conrady radial barrel distortion (`r_d = r_u * (1 + k1*r_u^2 + k2*r_u^4)`)
    to a wide-angle rectilinear RGB image `(H, W, 3) uint8` in pure NumPy with bilinear sampling.

    For `k1 = -0.26, k2 = 0.06`, `g'(r) = 1 - 0.78*r^2 + 0.30*r^4 >= +0.493 > 0` for all r >= 0,
    so the inverse mapping via 6 Newton-Raphson iterations is globally unique and exact to < 1e-6!
    """
    h, w, _ = rgb_u8.shape
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    half_w = max(1.0, w * 0.5)

    # Scale distorted radius so horizontal edge maps cleanly to source horizontal edge (zero black bars)
    edge_scale = 1.0 + k1 + k2  # = 0.80 for k1=-0.26, k2=0.06
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xd = ((xx - cx) / half_w) * edge_scale
    yd = ((yy - cy) / half_w) * edge_scale
    rd = np.sqrt(xd * xd + yd * yd)

    # Solve g(ru) = ru * (1 + k1*ru^2 + k2*ru^4) = rd via vectorized Newton-Raphson
    ru = rd.copy()
    for _ in range(6):
        r2 = ru * ru
        r4 = r2 * r2
        f = ru * (1.0 + k1 * r2 + k2 * r4) - rd
        df = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r4
        ru = np.maximum(0.0, ru - f / np.maximum(df, 1e-4))

    ratio = np.where(rd > 1e-6, ru / np.maximum(rd, 1e-6), 1.0)
    xu = xd * ratio
    yu = yd * ratio

    src_x = np.clip(xu * half_w + cx, 0.0, float(w - 1))
    src_y = np.clip(yu * half_w + cy, 0.0, float(h - 1))

    # Vectorized bilinear interpolation
    x0 = np.floor(src_x).astype(np.int32)
    y0 = np.floor(src_y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    wx = (src_x - x0)[:, :, None]
    wy = (src_y - y0)[:, :, None]

    img_f = rgb_u8.astype(np.float32)
    top = img_f[y0, x0] * (1.0 - wx) + img_f[y0, x1] * wx
    bot = img_f[y1, x0] * (1.0 - wx) + img_f[y1, x1] * wx
    out = top * (1.0 - wy) + bot * wy

    # Subtle authentic fisheye optical edge vignetting
    r_vign = np.clip(rd / max(edge_scale * 1.18, 1e-4), 0.0, 1.2)
    vign = np.clip(1.0 - 0.16 * (r_vign ** 3), 0.72, 1.0)[:, :, None]
    return np.clip(np.rint(out * vign), 0.0, 255.0).astype(np.uint8)


# =============================================================================
# ENGINE, COMPOSITOR & CAMERA RIG UTILITIES (BLENDER 5.3.1 SAFE)
# =============================================================================
def get_eevee_engine_id(scene: bpy.types.Scene) -> str:
    prop = scene.render.bl_rna.properties["engine"]
    valid = {item.identifier for item in prop.enum_items}
    return "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in valid else "BLENDER_EEVEE"


def configure_engine(scene: bpy.types.Scene, engine: str, samples: int, width: int, height: int) -> None:
    scene.render.resolution_x = width
    scene.render.resolution_y = height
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

    if engine == "EEVEE":
        scene.render.engine = get_eevee_engine_id(scene)
        if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = max(8, min(samples, 32))
        return

    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.035
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 3
    scene.cycles.transparent_max_bounces = 4
    scene.cycles.volume_bounces = 0
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    if hasattr(scene.cycles, "use_persistent_data"):
        scene.cycles.use_persistent_data = True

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
                    print(f"[RTX3050] Cycles GPU active via {ctype}")
                    break
            except Exception:
                continue
    except Exception:
        pass
    if not gpu_ok:
        scene.cycles.device = "CPU"


def ensure_stereo_and_fisheye_cameras(
    scene: bpy.types.Scene,
    hfov_deg: float,
    fisheye_hfov_deg: float,
) -> tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object]:
    """Ensure Left Stereo, Right Stereo, and Side-BEV Fisheye cameras exist on ANY loaded .blend."""
    rig_col = bpy.data.collections.get("HydBotRig") or scene.collection

    cam_l = scene.camera or bpy.data.objects.get("HydBot_Stereo_Left") or bpy.data.objects.get("HydBot_Stereo_Cam")
    if cam_l is None:
        cd = bpy.data.cameras.new("HydBot_Stereo_Left")
        cam_l = bpy.data.objects.new("HydBot_Stereo_Left", cd)
        rig_col.objects.link(cam_l)
    cam_l.data.sensor_fit = "HORIZONTAL"
    cam_l.data.sensor_width = 36.0
    cam_l.data.angle_x = math.radians(hfov_deg)
    cam_l.data.clip_start = 0.05
    cam_l.data.clip_end = 160.0
    scene.camera = cam_l

    cam_r = bpy.data.objects.get("HydBot_Stereo_Right")
    if cam_r is None:
        cd_r = bpy.data.cameras.new("HydBot_Stereo_Right")
        cam_r = bpy.data.objects.new("HydBot_Stereo_Right", cd_r)
        rig_col.objects.link(cam_r)
    cam_r.parent = None  # Explicitly positioned in world space from cam_l.matrix_world every frame!
    cam_r.data.sensor_fit = "HORIZONTAL"
    cam_r.data.sensor_width = 36.0
    cam_r.data.angle_x = math.radians(hfov_deg)
    cam_r.data.clip_start = 0.05
    cam_r.data.clip_end = 160.0

    cam_f = bpy.data.objects.get("HydBot_Fisheye_Side_L")
    if cam_f is None:
        cd_f = bpy.data.cameras.new("HydBot_Fisheye_Side_L")
        cam_f = bpy.data.objects.new("HydBot_Fisheye_Side_L", cd_f)
        rig_col.objects.link(cam_f)
    cam_f.parent = None
    cam_f.data.sensor_fit = "HORIZONTAL"
    cam_f.data.sensor_width = 36.0
    cam_f.data.angle_x = math.radians(fisheye_hfov_deg)
    cam_f.data.clip_start = 0.05
    cam_f.data.clip_end = 120.0

    return cam_l, cam_r, cam_f


def setup_compositor_outputs(scene: bpy.types.Scene, tmp_dir: Path, use_cycles_index: bool) -> dict[str, Any]:
    scene.render.use_compositing = True

    if hasattr(scene, "compositing_node_group") and not hasattr(scene, "node_tree"):
        nt = scene.compositing_node_group
        if nt is None:
            nt = bpy.data.node_groups.new("DeccanCompV6", "CompositorNodeTree")
            scene.compositing_node_group = nt
        nt.nodes.clear()
        if not any(getattr(it, "in_out", "") == "OUTPUT" for it in nt.interface.items_tree):
            nt.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")

        rl = nt.nodes.new("CompositorNodeRLayers")
        rl.location = (-300, 0)
        go = nt.nodes.new("NodeGroupOutput")
        go.location = (300, 120)
        nt.links.new(rl.outputs["Image"], go.inputs["Image"])

        depth_sock = rl.outputs.get("Depth") if use_cycles_index else (rl.outputs.get("Mist") or rl.outputs.get("Depth"))
        idx_sock = rl.outputs.get("Object Index") or rl.outputs.get("IndexOB")

        pass_out = nt.nodes.new("CompositorNodeOutputFile")
        pass_out.label = "PassesEXR_v6"
        pass_out.directory = str(tmp_dir)
        pass_out.file_name = ""
        if hasattr(pass_out.format, "media_type"):
            pass_out.format.media_type = "IMAGE"
        pass_out.format.file_format = "OPEN_EXR"
        pass_out.format.color_depth = "32"
        pass_out.format.color_mode = "RGB"
        pass_out.file_output_items.clear()
        pass_out.location = (220, -100)

        if depth_sock is not None:
            pass_out.file_output_items.new("FLOAT", "depth_")
            nt.links.new(depth_sock, pass_out.inputs["depth_"])
        if use_cycles_index and idx_sock is not None:
            pass_out.file_output_items.new("FLOAT", "index_")
            nt.links.new(idx_sock, pass_out.inputs["index_"])

        return {"depth_out": pass_out, "index_out": pass_out, "uses_mist": not use_cycles_index}

    # Blender 4.x fallback
    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    rl.location = (-300, 0)
    comp = nt.nodes.new("CompositorNodeComposite")
    comp.location = (300, 120)
    nt.links.new(rl.outputs["Image"], comp.inputs["Image"])

    depth_out = nt.nodes.new("CompositorNodeOutputFile")
    depth_out.base_path = str(tmp_dir)
    depth_out.format.file_format = "OPEN_EXR"
    depth_out.format.color_depth = "32"
    depth_out.format.color_mode = "RGB"
    depth_out.file_slots[0].path = "depth_"
    depth_out.location = (220, -60)
    depth_sock = rl.outputs.get("Depth") if use_cycles_index else (rl.outputs.get("Mist") or rl.outputs.get("Depth"))
    if depth_sock is not None:
        nt.links.new(depth_sock, depth_out.inputs[0])

    index_out = None
    idx_sock = rl.outputs.get("IndexOB") or rl.outputs.get("Object Index")
    if use_cycles_index and idx_sock is not None:
        index_out = nt.nodes.new("CompositorNodeOutputFile")
        index_out.base_path = str(tmp_dir)
        index_out.format.file_format = "OPEN_EXR"
        index_out.format.color_depth = "32"
        index_out.format.color_mode = "RGB"
        index_out.file_slots[0].path = "index_"
        index_out.location = (220, -240)
        nt.links.new(idx_sock, index_out.inputs[0])

    return {"depth_out": depth_out, "index_out": index_out, "uses_mist": not use_cycles_index}


def find_pass_exr(tmp_dir: Path, prefix: str, frame_num: int) -> Path | None:
    for cand in (
        tmp_dir / f"{prefix}_{frame_num:04d}.exr",
        tmp_dir / f"{prefix}_.exr",
        tmp_dir / f"{prefix}.exr",
    ):
        if cand.exists():
            return cand
    matches = sorted(tmp_dir.glob(f"{prefix}*.exr"))
    return matches[0] if matches else None


def read_image_array(filepath: Path, width: int, height: int) -> np.ndarray:
    img = bpy.data.images.load(str(filepath), check_existing=False)
    try:
        arr = np.empty(width * height * 4, dtype=np.float32)
        img.pixels.foreach_get(arr)
        arr = arr.reshape((height, width, 4))
        return np.flipud(arr).copy()
    finally:
        bpy.data.images.remove(img)


def save_rgb_uint8_png(arr_u8: np.ndarray, out_path: Path) -> None:
    h, w, _ = arr_u8.shape
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flipped = np.flipud(arr_u8).astype(np.float32) / 255.0
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = flipped

    img = bpy.data.images.new(name="__tmp_save_v6__", width=w, height=h, alpha=False)
    try:
        try:
            img.colorspace_settings.name = "sRGB"
        except Exception:
            pass
        img.pixels.foreach_set(rgba.ravel())
        img.filepath_raw = str(out_path)
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)


def depth_meters_to_gray_u8(depth_m: np.ndarray) -> np.ndarray:
    norm = (np.clip(depth_m, 0.0, MAX_DEPTH_M) / MAX_DEPTH_M * 255.0).astype(np.uint8)
    return np.stack([norm, norm, norm], axis=-1)


def depth_meters_to_turbo_u8(depth_m: np.ndarray) -> np.ndarray:
    t = 1.0 - np.clip(depth_m / MAX_DEPTH_M, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


# =============================================================================
# BASEMENT BAY PILLAR SEMANTIC SEPARATION (IDEMPOTENT)
# =============================================================================
def separate_basement_bay_pillars() -> None:
    bay_objs = [
        o for o in bpy.data.objects
        if o.type == "MESH"
        and o.get("deccan_asset_id") == "basement_bay_8x8"
        and o.pass_index == 1
        and not any(c.name.startswith("Master") for c in o.users_collection)
    ]
    if not bay_objs:
        return

    src_mesh = bay_objs[0].data
    if max(bay_objs[0].dimensions) < 6.0:
        return

    def _is_pillar_poly(poly: Any) -> bool:
        c = poly.center
        return abs(c.x) > 3.05 and abs(c.y) > 3.05 and 0.03 < c.z < 3.15

    pillar_quads: dict[str, set[int]] = {}
    for poly in src_mesh.polygons:
        if _is_pillar_poly(poly):
            q = f"{'p' if poly.center.x >= 0 else 'm'}{'p' if poly.center.y >= 0 else 'm'}"
            pillar_quads.setdefault(q, set()).add(poly.index)
    if not pillar_quads:
        return

    all_pillar_indices = set().union(*pillar_quads.values())

    def _extract_submesh(name: str, keep_indices: set[int]) -> bpy.types.Mesh:
        new_mesh = src_mesh.copy()
        new_mesh.name = name
        bm = bmesh.new()
        bm.from_mesh(new_mesh)
        bm.faces.ensure_lookup_table()
        del_faces = [f for f in bm.faces if f.index not in keep_indices]
        if del_faces:
            bmesh.ops.delete(bm, geom=del_faces, context="FACES")
        bm.to_mesh(new_mesh)
        bm.free()
        return new_mesh

    shell_indices = {p.index for p in src_mesh.polygons if p.index not in all_pillar_indices}
    shell_mesh = _extract_submesh("BasementBay_Shell_BG", shell_indices)
    pillar_meshes = {q: _extract_submesh(f"BasementBay_Pillar_{q}", idxs) for q, idxs in pillar_quads.items()}

    for bay_obj in bay_objs:
        bay_obj.data = shell_mesh
        bay_obj.pass_index = 0
        bay_obj["deccan_semantic_id"] = -1
        parent = bay_obj.parent
        inst_name = str(bay_obj.get("deccan_instance_name", parent.name if parent else bay_obj.name))
        target_cols = list(bay_obj.users_collection)

        for q, pmesh in pillar_meshes.items():
            pobj = bpy.data.objects.new(f"{inst_name}__pillar_{q}", pmesh)
            pobj.parent = parent
            pobj.location = bay_obj.location.copy()
            pobj.rotation_euler = bay_obj.rotation_euler.copy()
            pobj.scale = bay_obj.scale.copy()
            pobj.pass_index = 1
            pobj["deccan_semantic_id"] = 0
            pobj["deccan_asset_id"] = "basement_bay_8x8"
            pobj["deccan_instance_name"] = f"{inst_name}_pillar_{q}"
            for col in target_cols:
                col.objects.link(pobj)


# =============================================================================
# DOMAIN RANDOMIZATION + EXACT STEREO & SIDE-BEV CAMERA PLACEMENT
# =============================================================================
def randomize_v6_frame(
    scene: bpy.types.Scene,
    cam_l: bpy.types.Object,
    cam_r: bpy.types.Object,
    cam_f: bpy.types.Object,
    layout: dict[str, Any],
    v5_catalog: dict[str, Any],
    rng: random.Random,
    frame_idx: int,
    regime_override: str,
    baseline_m: float,
) -> dict[str, Any]:
    waypoints = layout.get("camera_waypoints", [])
    rprof = layout.get("randomization_profile", {})
    regimes = rprof.get("lighting_regimes", ALL_8_REGIMES)

    wp = (
        waypoints[frame_idx % len(waypoints)]
        if waypoints
        else {"pos": [8.0, 10.0, 0.88], "yaw": 0.0, "pitch_deg": -8.0, "zone_id": "default", "tag": "default"}
    )
    zone_id = str(wp.get("zone_id", "default"))
    tag = str(wp.get("tag", f"wp_{frame_idx}"))
    zone_meta = {z["id"]: z for z in layout.get("zones", [])}.get(zone_id, {})
    is_corridor_like = "corridor" in zone_id or "f12" in zone_id or "f3" in zone_id or "f8" in zone_id

    xy_jit = 0.05 if is_corridor_like else float(rprof.get("camera_xy_jitter_m", 0.14))
    p_jit = float(rprof.get("camera_pitch_jitter_deg", 3.0))
    r_jit = float(rprof.get("camera_roll_jitter_deg", 1.8))

    pos = list(wp["pos"])
    cx = pos[0] + rng.uniform(-xy_jit, xy_jit)
    cy = pos[1] + rng.uniform(-xy_jit * 0.5, xy_jit * 0.5)
    cz = pos[2] + rng.uniform(-0.02, 0.02)
    cyaw = float(wp["yaw"]) + rng.uniform(-0.08, 0.08)
    cpitch = float(wp.get("pitch_deg", -8.0)) + rng.uniform(-p_jit, p_jit)
    croll = rng.uniform(-r_jit, r_jit)

    # 1. Position Front Stereo Left Camera
    cam_l.location = Vector((cx, cy, cz))
    cam_l.rotation_euler = Euler(
        (math.radians(90.0 + cpitch), math.radians(croll), cyaw - math.pi * 0.5),
        "XYZ",
    )
    scene.camera = cam_l
    bpy.context.view_layer.update()

    # 2. Position Front Stereo Right Camera at EXACT +baseline_m along cam_l local +X (robot right = -Y!)
    #    Identical orientation -> strictly parallel epipolar scanlines (d = u_L - u_R = fx * B / Z > 0)!
    right_world = (cam_l.matrix_world.to_3x3() @ Vector((1.0, 0.0, 0.0))).normalized()
    cam_r.location = cam_l.location + right_world * baseline_m
    cam_r.rotation_euler = cam_l.rotation_euler.copy()

    # 3. Position Side-BEV 140° Fisheye Camera (side_bev_left: looking +90 deg left of robot heading, -12 deg down)
    fwd_2d = Vector((math.cos(cyaw), math.sin(cyaw), 0.0))
    left_2d = Vector((-math.sin(cyaw), math.cos(cyaw), 0.0))
    robot_center = Vector((cx, cy, cz - 0.88)) - fwd_2d * 0.32
    cam_f.location = robot_center + left_2d * 0.245 + Vector((0.0, 0.0, 0.86))
    cam_f.rotation_euler = Euler(
        (math.radians(90.0 - 12.0), 0.0, cyaw),
        "XYZ",
    )
    bpy.context.view_layer.update()

    # 4. Select weather/lighting regime (guarantee all 8 regimes appear cyclically!)
    if regime_override != "all" and regime_override in ALL_8_REGIMES:
        regime_name = regime_override
    elif frame_idx < len(ALL_8_REGIMES):
        regime_name = ALL_8_REGIMES[frame_idx]
    elif zone_meta.get("enclosed", False) or cz < -0.5 or cz > 10.0:
        regime_name = rng.choice([
            "basement_low_light_flicker",
            "night_suv_highbeam_glare",
            "hdr_ramp_shock",
            "dg_blackout_robot_led",
            "summer_45c_high_noon",
        ])
    else:
        regime_name = regimes[frame_idx % len(regimes)]

    # 5. Domain randomization of vehicles, props & v6 articulated parts
    for root in bpy.data.objects:
        if root.type != "EMPTY" or "deccan_asset_id" not in root:
            continue
        rand_raw = root.get("deccan_randomize_json")
        if not rand_raw:
            continue
        rcfg = json.loads(rand_raw)
        base_pos = root.get("deccan_base_pos", list(root.location))
        base_yaw = float(root.get("deccan_base_yaw", root.rotation_euler.z))

        j_xy = float(rcfg.get("jitter_xy", 0.0))
        j_yaw = float(rcfg.get("jitter_yaw", 0.0))
        if j_xy > 0.0 or j_yaw > 0.0:
            root.location = Vector((
                base_pos[0] + rng.uniform(-j_xy, j_xy),
                base_pos[1] + rng.uniform(-j_xy, j_xy),
                base_pos[2],
            ))
            root.rotation_euler = Euler((0.0, 0.0, base_yaw + rng.uniform(-j_yaw, j_yaw)), "XYZ")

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
        grill_range = rcfg.get("grill_swing_deg")
        grill_deg = rng.uniform(float(grill_range[0]), float(grill_range[1])) if grill_range else None
        gate_range = rcfg.get("gate_swing_deg")
        gate_deg = rng.uniform(float(gate_range[0]), float(gate_range[1])) if gate_range else None
        door_range = rcfg.get("door_open_frac")
        door_frac = rng.uniform(float(door_range[0]), float(door_range[1])) if door_range else None
        boom_range = rcfg.get("boom_deg")
        boom_deg = rng.uniform(float(boom_range[0]), float(boom_range[1])) if boom_range else None
        rot_range = rcfg.get("rot_z_deg")
        rot_z_deg = rng.uniform(float(rot_range[0]), float(rot_range[1])) if rot_range else None
        swing_range = rcfg.get("swing_deg")
        swing_deg = rng.uniform(float(swing_range[0]), float(swing_range[1])) if swing_range else None
        spin_range = rcfg.get("spin_deg")
        spin_deg = rng.uniform(float(spin_range[0]), float(spin_range[1])) if spin_range else None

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

    # 6. Apply Weather, Floor Dust, Wetness & 3D Rain Streaks (centered nicely for stereo pair!)
    effective_zone = "zone_5_double_basement" if zone_meta.get("enclosed", False) and cz < 1.5 else zone_id
    w_meta = apply_lighting_regime(scene, regime_name, v5_catalog, HDRI_ROOT, rng=rng, zone_id=effective_zone)

    # Extra dust boost in World 5 Heavy Renovation!
    if "renovation" in str(layout.get("world_id", "")).lower():
        w_meta["dust"] = round(min(1.0, float(w_meta["dust"]) + 0.25), 3)

    # Center rain streaks on stereo midpoint so Left & Right observe coherent 3D parallax!
    rain_obj = bpy.data.objects.get("DHV5_RainStreaks")
    if rain_obj is not None and not rain_obj.hide_render:
        rain_obj.location = (cam_l.location + cam_r.location) * 0.5
    bpy.context.view_layer.update()

    lux = float(w_meta["lux"])
    low_light_noise = 0.0 if lux >= 150.0 else min(0.85, max(0.20, 1.0 - math.log10(max(1.0, lux)) / 2.25))
    is_bumpy = any(k in tag for k in ("speedbump", "broken_paver", "flood", "drain", "mixer", "gravel"))
    motion_blur = rng.uniform(0.16, 0.42) if is_bumpy else rng.uniform(0.0, 0.10)

    w_meta.update({
        "world_id": layout.get("world_id", scene.get("deccan_world_id", "unknown")),
        "zone_id": zone_id,
        "waypoint_tag": tag,
        "cam_left_pos": [round(v, 4) for v in cam_l.location],
        "cam_right_pos": [round(v, 4) for v in cam_r.location],
        "cam_yaw_rad": round(cyaw, 4),
        "cam_pitch_deg": round(cpitch, 2),
        "baseline_m": round(baseline_m, 4),
        "motion_blur": round(motion_blur, 3),
        "low_light_noise": round(low_light_noise, 3),
    })
    return w_meta


# =============================================================================
# EEVEE FLAT-EMISSIVE 55-CLASS SEMANTIC FALLBACK
# =============================================================================
def render_eevee_semantic_mask(
    scene: bpy.types.Scene,
    palette_u8: dict[int, tuple[int, int, int]],
    tmp_sem_path: Path,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    orig_mats: dict[bpy.types.Object, list[tuple[str, bpy.types.Material | None]]] = {}
    orig_view_transform = scene.view_settings.view_transform
    orig_exposure = scene.view_settings.exposure
    orig_use_comp = scene.render.use_compositing
    orig_filepath = scene.render.filepath

    bg_node = None
    orig_world_strength = 1.0
    if scene.world is not None:
        wnt = ensure_node_tree(scene.world)
        if wnt is not None:
            for n in wnt.nodes:
                if n.type == "BACKGROUND":
                    bg_node = n
                    orig_world_strength = n.inputs["Strength"].default_value
                    n.inputs["Strength"].default_value = 0.0
                    break

    sem_mats: dict[int, bpy.types.Material] = {}
    for cid, rgb in palette_u8.items():
        m = bpy.data.materials.new(name=f"__sem_v6_{cid}__")
        nt = ensure_node_tree(m)
        assert nt is not None
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, 1.0)
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        sem_mats[cid] = m

    bg_mat = bpy.data.materials.new(name="__sem_v6_bg__")
    bg_nt = ensure_node_tree(bg_mat)
    assert bg_nt is not None
    bg_nt.nodes.clear()
    _out = bg_nt.nodes.new("ShaderNodeOutputMaterial")
    _em = bg_nt.nodes.new("ShaderNodeEmission")
    _em.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    bg_nt.links.new(_em.outputs["Emission"], _out.inputs["Surface"])

    rain_obj = bpy.data.objects.get("DHV5_RainStreaks")
    rain_was_hidden = rain_obj.hide_render if rain_obj is not None else True

    try:
        if rain_obj is not None:
            rain_obj.hide_render = True
        for obj in bpy.data.objects:
            if obj.type != "MESH" or obj.hide_render:
                continue
            orig_mats[obj] = [(slot.link, slot.material) for slot in obj.material_slots]
            cid = obj.pass_index - 1
            mat = sem_mats.get(cid, bg_mat)
            if len(obj.material_slots) == 0:
                obj.data.materials.append(mat)
            else:
                for slot in obj.material_slots:
                    slot.link = "OBJECT"
                    slot.material = mat

        scene.render.use_compositing = False
        try:
            scene.view_settings.view_transform = "Raw"
        except Exception:
            scene.view_settings.view_transform = "Standard"
        scene.view_settings.exposure = 0.0
        orig_taa = getattr(scene.eevee, "taa_render_samples", None) if hasattr(scene, "eevee") else None
        if orig_taa is not None:
            scene.eevee.taa_render_samples = 1

        scene.render.filepath = str(tmp_sem_path)
        bpy.ops.render.render(write_still=True)

        if orig_taa is not None:
            scene.eevee.taa_render_samples = orig_taa

        arr = read_image_array(tmp_sem_path, width, height)
        rgb_u8 = np.clip(np.round(arr[:, :, :3] * 255.0), 0, 255).astype(np.uint8)
        class_map = np.full((height, width), -1, dtype=np.int32)
        for cid, col in palette_u8.items():
            dist = (
                np.abs(rgb_u8[:, :, 0].astype(np.int32) - col[0])
                + np.abs(rgb_u8[:, :, 1].astype(np.int32) - col[1])
                + np.abs(rgb_u8[:, :, 2].astype(np.int32) - col[2])
            )
            class_map[dist <= 10] = cid

        clean_rgb = np.full((height, width, 3), (20, 24, 34), dtype=np.uint8)
        for cid, col in palette_u8.items():
            clean_rgb[class_map == cid] = col
        return clean_rgb, class_map
    finally:
        if rain_obj is not None:
            rain_obj.hide_render = rain_was_hidden
        for obj, saved in orig_mats.items():
            for idx, (lnk, m) in enumerate(saved):
                if idx < len(obj.material_slots):
                    obj.material_slots[idx].link = lnk
                    obj.material_slots[idx].material = m
        scene.view_settings.view_transform = orig_view_transform
        scene.view_settings.exposure = orig_exposure
        scene.render.use_compositing = orig_use_comp
        scene.render.filepath = orig_filepath
        if bg_node is not None:
            bg_node.inputs["Strength"].default_value = orig_world_strength
        for m in list(sem_mats.values()) + [bg_mat]:
            bpy.data.materials.remove(m)


# =============================================================================
# 55-CLASS OCCLUSION-VERIFIED YOLO BOUNDING BOX EXTRACTION
# =============================================================================
def extract_yolo_bboxes(
    scene: bpy.types.Scene,
    cam: bpy.types.Object,
    class_map: np.ndarray,
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    cam_pos = cam.matrix_world.translation

    instance_groups: dict[str, tuple[int, list[bpy.types.Object]]] = {}
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_render or obj.pass_index <= 0:
            continue
        if any(c.name.startswith("Master") for c in obj.users_collection):
            continue
        cid = obj.pass_index - 1
        inst_key = str(obj.get("deccan_instance_name", obj.name))
        if inst_key not in instance_groups:
            instance_groups[inst_key] = (cid, [])
        instance_groups[inst_key][1].append(obj)

    detections: list[dict[str, Any]] = []
    for inst_key, (cid, objs) in instance_groups.items():
        first_origin = objs[0].matrix_world.translation
        if (first_origin - cam_pos).length > MAX_DEPTH_M + 12.0:
            continue

        us: list[float] = []
        vs: list[float] = []
        sample_world_pts: list[Vector] = []
        min_z = 1e9

        for obj in objs:
            mw = obj.matrix_world
            mesh = obj.data
            n_verts = len(mesh.vertices)
            if n_verts == 0:
                continue
            step = max(1, n_verts // 140)
            pts = [mw @ mesh.vertices[i].co for i in range(0, n_verts, step)]
            pts.extend(mw @ Vector(corner) for corner in obj.bound_box)

            for wco in pts:
                ndc = world_to_camera_view(scene, cam, wco)
                if 0.08 < ndc.z < MAX_DEPTH_M:
                    us.append(ndc.x)
                    vs.append(1.0 - ndc.y)
                    if ndc.z < min_z:
                        min_z = ndc.z
                    if 0.0 <= ndc.x <= 1.0 and 0.0 <= ndc.y <= 1.0 and len(sample_world_pts) < 10:
                        sample_world_pts.append(wco)

        if not us:
            continue

        x1 = max(0.0, min(1.0, min(us)))
        x2 = max(0.0, min(1.0, max(us)))
        y1 = max(0.0, min(1.0, min(vs)))
        y2 = max(0.0, min(1.0, max(vs)))
        bw, bh = x2 - x1, y2 - y1
        if bw < 0.012 or bh < 0.012 or (bw * bh) < 0.0003:
            continue

        px1, px2 = int(x1 * width), min(width, max(int(x1 * width) + 1, int(x2 * width)))
        py1, py2 = int(y1 * height), min(height, max(int(y1 * height) + 1, int(y2 * height)))
        roi = class_map[py1:py2, px1:px2]
        sem_hits = int(np.count_nonzero(roi == cid))
        sem_ratio = sem_hits / max(1, roi.size)

        ray_hits = 0
        own_set = set(objs)
        for pt in sample_world_pts[:8]:
            direction = pt - cam_pos
            dist = direction.length
            if dist < 1e-4:
                continue
            hit, _loc, _nrm, _idx, hit_obj, _mat = scene.ray_cast(
                depsgraph, cam_pos, direction.normalized(), distance=dist + 0.05
            )
            if hit and hit_obj in own_set:
                ray_hits += 1

        if sem_hits < 10 and ray_hits == 0:
            continue

        if sem_hits >= 20 and sem_ratio > 0.05:
            ys_hit, xs_hit = np.nonzero(roi == cid)
            tx1 = (px1 + int(xs_hit.min())) / width
            tx2 = (px1 + int(xs_hit.max()) + 1) / width
            ty1 = (py1 + int(ys_hit.min())) / height
            ty2 = (py1 + int(ys_hit.max()) + 1) / height
            if (tx2 - tx1) >= 0.012 and (ty2 - ty1) >= 0.012:
                x1, x2, y1, y2 = tx1, tx2, ty1, ty2
                bw, bh = x2 - x1, y2 - y1

        detections.append({
            "instance": inst_key,
            "class_id": cid,
            "cx": (x1 + x2) * 0.5,
            "cy": (y1 + y2) * 0.5,
            "w": bw,
            "h": bh,
            "bbox_px": [round(x1 * width, 2), round(y1 * height, 2), round(bw * width, 2), round(bh * height, 2)],
            "area_px": round((bw * width) * (bh * height), 2),
            "min_depth_m": round(min_z, 2),
        })

    return detections


# =============================================================================
# GALLERY_V6.PNG (STEREO LEFT | STEREO RIGHT | METRIC DEPTH | 55-CLASS SEMANTIC)
# =============================================================================
def draw_bbox_on_rgb(
    img_u8: np.ndarray,
    detections: list[dict[str, Any]],
    palette_u8: dict[int, tuple[int, int, int]],
) -> np.ndarray:
    out = img_u8.copy()
    h, w, _ = out.shape
    for d in detections:
        x, y, bw, bh = d["bbox_px"]
        x1 = max(0, min(w - 2, int(x)))
        y1 = max(0, min(h - 2, int(y)))
        x2 = max(x1 + 1, min(w - 1, int(x + bw)))
        y2 = max(y1 + 1, min(h - 1, int(y + bh)))
        col = np.array(palette_u8.get(d["class_id"], (0, 255, 160)), dtype=np.uint8)
        t = 2
        out[y1 : min(h, y1 + t), x1:x2] = col
        out[max(0, y2 - t) : y2, x1:x2] = col
        out[y1:y2, x1 : min(w, x1 + t)] = col
        out[y1:y2, max(0, x2 - t) : x2] = col
    return out


def build_gallery_v6(
    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    """Assemble 4-column contact sheet: [Stereo Left+YOLO | Stereo Right | Metric Depth | 55-Class Semantic]."""
    if not rows:
        return
    sample_rows = rows[: min(8, len(rows))]
    pad = 8
    th = sample_rows[0][0].shape[0] // 2
    tw = sample_rows[0][0].shape[1] // 2
    cols = 4
    gh = len(sample_rows) * th + (len(sample_rows) + 1) * pad
    gw = cols * tw + (cols + 1) * pad
    canvas = np.full((gh, gw, 3), (12, 16, 24), dtype=np.uint8)

    for r_idx, (left_box, right_rgb, dep_col, sem_col) in enumerate(sample_rows):
        y0 = pad + r_idx * (th + pad)
        for c_idx, tile in enumerate((left_box, right_rgb, dep_col, sem_col)):
            x0 = pad + c_idx * (tw + pad)
            small = tile[::2, ::2, :][:th, :tw, :]
            canvas[y0 : y0 + small.shape[0], x0 : x0 + small.shape[1]] = small

    save_rgb_uint8_png(canvas, out_path)


# =============================================================================
# STEREO CALIBRATION EXPORT
# =============================================================================
def write_stereo_calib_json(
    out_path: Path,
    width: int,
    height: int,
    hfov_deg: float,
    baseline_m: float,
    world_id: str,
    v6_catalog: dict[str, Any],
    render_fisheye: bool,
    fisheye_hfov: float,
    fisheye_k1: float,
    fisheye_k2: float,
) -> dict[str, Any]:
    fx = (width * 0.5) / math.tan(math.radians(hfov_deg) * 0.5)
    fy = fx  # Square pixels (pixel_aspect_x == pixel_aspect_y == 1.0)
    cx = width * 0.5
    cy = height * 0.5

    # Standard OpenCV 4x4 stereo reprojection matrix Q (disparity d = u_L - u_R = fx * B / Z)
    q_mat = [
        [1.0, 0.0, 0.0, -cx],
        [0.0, 1.0, 0.0, -cy],
        [0.0, 0.0, 0.0, fx],
        [0.0, 0.0, 1.0 / max(baseline_m, 1e-6), 0.0],
    ]

    calib = {
        "schema_version": "6.0.0",
        "world_id": world_id,
        "width": int(width),
        "height": int(height),
        "hfov_deg": round(float(hfov_deg), 4),
        "fx": round(fx, 6),
        "fy": round(fy, 6),
        "cx": round(cx, 4),
        "cy": round(cy, 4),
        "baseline_m": round(float(baseline_m), 6),
        "max_depth_m": MAX_DEPTH_M,
        "disparity_convention": "d = u_left - u_right = fx * baseline_m / Z_meters",
        "K": [[round(fx, 6), 0.0, round(cx, 4)], [0.0, round(fy, 6), round(cy, 4)], [0.0, 0.0, 1.0]],
        "Q": [[round(v, 6) for v in row] for row in q_mat],
        "fisheye_side": {
            "enabled": bool(render_fisheye),
            "hfov_deg": round(float(fisheye_hfov), 4),
            "k1": round(float(fisheye_k1), 6),
            "k2": round(float(fisheye_k2), 6),
            "mount_xyz_m": [0.0, 0.245, 0.86],
            "mount_rpy_deg": [0.0, 12.0, 90.0],
        },
        "camera_rig_6cam": v6_catalog.get("camera_rig_6cam", {}),
    }
    out_path.write_text(json.dumps(calib, indent=2), encoding="utf-8")
    return calib


# =============================================================================
# MAIN STEREO + FISHEYE MULTI-WORLD RENDER LOOP
# =============================================================================
def main() -> None:
    args = parse_args()
    with open(args.v5_catalog, "r", encoding="utf-8") as f:
        v5_catalog = json.load(f)
    with open(args.v6_catalog, "r", encoding="utf-8") as f:
        v6_catalog = json.load(f)

    scene = bpy.context.scene

    # Resolve layout path automatically from saved .blend metadata if not explicitly passed
    layout_path_str = args.layout or str(scene.get("deccan_layout_path", ""))
    if layout_path_str and Path(layout_path_str).exists():
        with open(layout_path_str, "r", encoding="utf-8") as f:
            layout = json.load(f)
    else:
        fallback_v5 = ROOT / "assets_library" / "arenas" / "stitched_society_v5_layout.json"
        if fallback_v5.exists():
            with open(fallback_v5, "r", encoding="utf-8") as f:
                layout = json.load(f)
        else:
            layout = {"world_id": str(scene.get("deccan_world_id", "unknown")), "zones": [], "camera_waypoints": []}

    world_id = str(layout.get("world_id", scene.get("deccan_world_id", "deccan_v6")))
    out_root = Path(args.output)
    out_root = (Path.cwd() / out_root).resolve() if not out_root.is_absolute() else out_root.resolve()

    img_dir = out_root / "images"
    right_dir = out_root / "stereo_right"
    fish_dir = out_root / "fisheye_side"
    dep_dir = out_root / "depth"
    sem_dir = out_root / "semantic"
    lbl_dir = out_root / "labels"

    dirs = [img_dir, right_dir, dep_dir, sem_dir, lbl_dir]
    if args.render_fisheye:
        dirs.append(fish_dir)
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)

    # Merged 55-Class Taxonomy (0..44 v5 + 45..54 v6)
    sorted_classes = sorted(
        list(v5_catalog["semantic_classes"]) + list(v6_catalog["v6_extra_semantic_classes"]),
        key=lambda x: int(x["id"]),
    )
    palette_u8 = {int(c["id"]): tuple(int(v) for v in c["rgb"]) for c in sorted_classes}
    class_names = [c["name"] for c in sorted_classes]

    (out_root / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")
    yaml_lines = [
        f"# DeccanHeights_Sim v6 Stereo Multi-World Dataset ({world_id}, 55 Classes)",
        f"path: {out_root.as_posix()}",
        "train: images",
        "val: images",
        f"nc: {len(class_names)}",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(class_names)]
    (out_root / "dataset.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    calib = write_stereo_calib_json(
        out_root / "stereo_calib.json",
        width=args.width,
        height=args.height,
        hfov_deg=args.hfov,
        baseline_m=args.baseline,
        world_id=world_id,
        v6_catalog=v6_catalog,
        render_fisheye=args.render_fisheye,
        fisheye_hfov=args.fisheye_hfov,
        fisheye_k1=args.fisheye_k1,
        fisheye_k2=args.fisheye_k2,
    )

    configure_engine(scene, args.engine, args.samples, args.width, args.height)
    separate_basement_bay_pillars()
    cam_l, cam_r, cam_f = ensure_stereo_and_fisheye_cameras(scene, args.hfov, args.fisheye_hfov)
    use_cycles = args.engine == "CYCLES"

    tmp_dir = Path(tempfile.mkdtemp(prefix="deccan_v6_passes_"))
    comp_info = setup_compositor_outputs(scene, tmp_dir, use_cycles_index=use_cycles)

    rng = random.Random(args.seed)
    coco: dict[str, Any] = {
        "info": {
            "description": f"DeccanHeights_Sim v6 Stereo+Fisheye Dataset ({world_id}, 55 Classes, 8 Weather Regimes)",
            "version": "6.0",
            "engine": args.engine,
            "world": world_id,
            "stereo_baseline_m": args.baseline,
            "fx": calib["fx"],
        },
        "licenses": [{"id": 1, "name": "DeccanHeights_Sim Research"}],
        "categories": [
            {"id": int(c["id"]), "name": c["name"], "supercategory": c["category"]}
            for c in sorted_classes
        ],
        "images": [],
        "annotations": [],
    }
    ann_id = 1
    gallery_by_regime: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    fallback_gallery: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    try:
        for i in range(args.frames):
            scene.frame_set(i + 1)
            meta = randomize_v6_frame(
                scene, cam_l, cam_r, cam_f, layout, v5_catalog, rng, i, args.regime, args.baseline
            )

            stem = f"frame_{i:04d}"
            left_path = img_dir / f"{stem}.png"
            right_path = right_dir / f"{stem}_right.png"
            fish_path = fish_dir / f"{stem}_fisheye.png"
            dep_png_path = dep_dir / f"{stem}_depth.png"
            dep_npy_path = dep_dir / f"{stem}_depth_m.npy"
            sem_path = sem_dir / f"{stem}_sem.png"
            lbl_path = lbl_dir / f"{stem}.txt"

            # -----------------------------------------------------------------
            # PASS 1: FRONT STEREO LEFT + FLOAT32 METRIC DEPTH + 55-CLASS INDEX
            # -----------------------------------------------------------------
            scene.camera = cam_l
            scene.render.use_compositing = True
            scene.render.filepath = str(left_path)
            bpy.ops.render.render(write_still=True)

            left_f32 = read_image_array(left_path, args.width, args.height)
            left_raw_u8 = np.clip(np.round(left_f32[:, :, :3] * 255.0), 0, 255).astype(np.uint8)
            left_u8 = apply_camera_lens_artifacts_np(
                left_raw_u8,
                rain=float(meta["rain"]),
                glare=float(meta["glare"]),
                dust=float(meta["dust"]),
                motion_blur=float(meta["motion_blur"]),
                low_light_noise=float(meta["low_light_noise"]),
                rng=random.Random(args.seed + i * 1009 + 1),
            )
            save_rgb_uint8_png(left_u8, left_path)

            # Extract exact 32-bit Z-buffer metric depth -> PNG (0..36m) + exact float16 .npy!
            depth_exr = find_pass_exr(tmp_dir, "depth", i + 1)
            if depth_exr is not None:
                dep_raw = read_image_array(depth_exr, args.width, args.height)[:, :, 0]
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

            save_rgb_uint8_png(depth_meters_to_gray_u8(depth_m), dep_png_path)
            np.save(str(dep_npy_path), np.clip(depth_m, 0.0, MAX_DEPTH_M).astype(np.float16))

            # Extract pixel-exact 55-Class Semantic Mask (untouched by lens artifacts!)
            index_exr = find_pass_exr(tmp_dir, "index", i + 1)
            if use_cycles and index_exr is not None:
                idx_raw = read_image_array(index_exr, args.width, args.height)[:, :, 0]
                class_map = np.rint(idx_raw).astype(np.int32) - 1
                sem_u8 = np.full((args.height, args.width, 3), (20, 24, 34), dtype=np.uint8)
                for cid, col in palette_u8.items():
                    sem_u8[class_map == cid] = col
                index_exr.unlink(missing_ok=True)
            else:
                sem_u8, class_map = render_eevee_semantic_mask(
                    scene, palette_u8, tmp_dir / f"eevee_sem_{i:04d}.png", args.width, args.height
                )
            save_rgb_uint8_png(sem_u8, sem_path)

            # 55-Class Occlusion-Verified YOLO BBoxes (for Left stereo frame)
            detections = extract_yolo_bboxes(scene, cam_l, class_map, args.width, args.height)
            yolo_lines = [
                f"{d['class_id']} {d['cx']:.6f} {d['cy']:.6f} {d['w']:.6f} {d['h']:.6f}"
                for d in detections
            ]
            lbl_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

            # -----------------------------------------------------------------
            # PASS 2: FRONT STEREO RIGHT (EXACT CALIBRATED PARALLEL PAIR!)
            # -----------------------------------------------------------------
            scene.camera = cam_r
            scene.render.use_compositing = False  # Skip duplicate EXR writes!
            scene.render.filepath = str(right_path)
            bpy.ops.render.render(write_still=True)

            right_f32 = read_image_array(right_path, args.width, args.height)
            right_raw_u8 = np.clip(np.round(right_f32[:, :, :3] * 255.0), 0, 255).astype(np.uint8)
            right_u8 = apply_camera_lens_artifacts_np(
                right_raw_u8,
                rain=float(meta["rain"]),
                glare=float(meta["glare"]),
                dust=float(meta["dust"]),
                motion_blur=float(meta["motion_blur"]),
                low_light_noise=float(meta["low_light_noise"]),
                rng=random.Random(args.seed + i * 1009 + 2),
            )
            save_rgb_uint8_png(right_u8, right_path)

            # -----------------------------------------------------------------
            # PASS 3 (OPTIONAL): 140° FISHEYE SIDE-BEV WITH BROWN-CONRADY BARREL
            # -----------------------------------------------------------------
            if args.render_fisheye:
                scene.camera = cam_f
                scene.render.use_compositing = False
                scene.render.filepath = str(fish_path)
                bpy.ops.render.render(write_still=True)

                fish_f32 = read_image_array(fish_path, args.width, args.height)
                fish_raw_u8 = np.clip(np.round(fish_f32[:, :, :3] * 255.0), 0, 255).astype(np.uint8)
                fish_barrel_u8 = apply_brown_conrady_barrel_np(
                    fish_raw_u8, k1=args.fisheye_k1, k2=args.fisheye_k2
                )
                fish_u8 = apply_camera_lens_artifacts_np(
                    fish_barrel_u8,
                    rain=float(meta["rain"]),
                    glare=float(meta["glare"]) * 0.75,
                    dust=float(meta["dust"]),
                    motion_blur=float(meta["motion_blur"]),
                    low_light_noise=float(meta["low_light_noise"]),
                    rng=random.Random(args.seed + i * 1009 + 3),
                )
                save_rgb_uint8_png(fish_u8, fish_path)

            # Restore primary camera & compositor for next frame
            scene.camera = cam_l
            scene.render.use_compositing = True

            img_entry: dict[str, Any] = {
                "id": i + 1,
                "file_name": f"images/{stem}.png",
                "stereo_right_file": f"stereo_right/{stem}_right.png",
                "depth_file": f"depth/{stem}_depth.png",
                "depth_npy_file": f"depth/{stem}_depth_m.npy",
                "semantic_file": f"semantic/{stem}_sem.png",
                "width": args.width,
                "height": args.height,
                "meta": meta,
            }
            if args.render_fisheye:
                img_entry["fisheye_side_file"] = f"fisheye_side/{stem}_fisheye.png"
            coco["images"].append(img_entry)

            for d in detections:
                coco["annotations"].append({
                    "id": ann_id,
                    "image_id": i + 1,
                    "category_id": d["class_id"],
                    "bbox": d["bbox_px"],
                    "area": d["area_px"],
                    "iscrowd": 0,
                    "instance_name": d["instance"],
                    "min_depth_m": d["min_depth_m"],
                })
                ann_id += 1

            row = (
                draw_bbox_on_rgb(left_u8, detections, palette_u8),
                right_u8,
                depth_meters_to_turbo_u8(depth_m),
                sem_u8,
            )
            reg_key = str(meta["lighting_regime"])
            if reg_key not in gallery_by_regime:
                gallery_by_regime[reg_key] = row
            if len(fallback_gallery) < 8:
                fallback_gallery.append(row)

            fish_tag = "+fisheye" if args.render_fisheye else ""
            print(
                f"[{i + 1:02d}/{args.frames:02d}] {stem} (L+R{fish_tag}) | {world_id} | {meta['zone_id']:24s} | "
                f"{reg_key:26s} | {len(detections):2d} boxes"
            )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    (out_root / "coco_annotations.json").write_text(json.dumps(coco, indent=2), encoding="utf-8")

    ordered_rows = [gallery_by_regime[r] for r in ALL_8_REGIMES if r in gallery_by_regime]
    if len(ordered_rows) < 2:
        ordered_rows = fallback_gallery
    build_gallery_v6(ordered_rows, out_root / "gallery_v6.png")

    print(
        f"[Done v6] {world_id}: rendered {args.frames} stereo pairs "
        f"({len(coco['annotations'])} 55-class annotations, {len(gallery_by_regime)} regimes, "
        f"fisheye={args.render_fisheye}) -> {out_root}"
    )


if __name__ == "__main__":
    main()
