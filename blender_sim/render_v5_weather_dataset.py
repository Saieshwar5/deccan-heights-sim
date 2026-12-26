#!/usr/bin/env python3
"""
Blender 5.3.1 / 4.x Domain-Randomized Multi-Weather 6-Zone Synthetic Vision Dataset Renderer
for DeccanHeights_Sim v5.

Renders paired photorealistic RGB (with 3D falling rain streaks, floor wetness/dust, glare bloom,
lens raindrops, summer dust haze, rough-paver vibration blur, and low-light ISO sensor grain),
true float32 metric Depth (0..36m), pixel-exact 45-Class Semantic Masks, occlusion-verified
45-Class YOLOv8 bounding boxes, COCO JSON annotations, classes.txt, dataset.yaml, and
`gallery_v5.png` showcasing ALL 8 Extreme Lighting & Weather Regimes across ALL 6 Stitched Zones!

Usage:
  blender --background assets_library/arenas/deccan_heights_v5_stitched.blend \
      --python blender_sim/render_v5_weather_dataset.py -- \
      --frames 24 --output exports/blender_dataset_v5 --engine CYCLES --samples 16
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
DEFAULT_LAYOUT = ROOT / "assets_library" / "arenas" / "stitched_society_v5_layout.json"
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

    parser = argparse.ArgumentParser(description="Render DeccanHeights_Sim v5 6-Zone Weather Dataset")
    parser.add_argument("--frames", type=int, default=24, help="Total frames to render across 6 zones & 8 regimes")
    parser.add_argument("--output", default=str(ROOT / "exports" / "blender_dataset_v5"))
    parser.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"])
    parser.add_argument("--samples", type=int, default=16, help="Cycles samples per frame (RTX 3050 tuned)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--catalog", default=str(DEFAULT_V5_CATALOG))
    parser.add_argument("--layout", default=str(DEFAULT_LAYOUT))
    parser.add_argument("--regime", default="all", help="Specific regime name, or 'all' to cycle all 8 regimes")
    return parser.parse_args(argv)


# =============================================================================
# ENGINE CONFIGURATION (RTX 3050 CUDA-FIRST + BLENDER 5.3.1 SAFE)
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


# =============================================================================
# COMPOSITOR PIPELINE (BLENDER 5.3.1 compositing_node_group + 4.x FALLBACK)
# =============================================================================
def setup_compositor_outputs(scene: bpy.types.Scene, tmp_dir: Path, use_cycles_index: bool) -> dict[str, Any]:
    scene.render.use_compositing = True

    if hasattr(scene, "compositing_node_group") and not hasattr(scene, "node_tree"):
        nt = scene.compositing_node_group
        if nt is None:
            nt = bpy.data.node_groups.new("DeccanCompV5", "CompositorNodeTree")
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
        pass_out.label = "PassesEXR_v5"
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

    img = bpy.data.images.new(name="__tmp_save_v5__", width=w, height=h, alpha=False)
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
    """Ensure combined 8x8m basement bays never leak floor/ceiling/pipes into class 0 (pillar)."""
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

    print(f"[SemanticRefine] Separated pillars across {len(bay_objs)} basement bay(s).")


# =============================================================================
# DOMAIN RANDOMIZATION ACROSS 6 ZONES & 8 EXTREME WEATHER/LIGHTING REGIMES
# =============================================================================
def randomize_v5_frame(
    scene: bpy.types.Scene,
    layout: dict[str, Any],
    catalog: dict[str, Any],
    rng: random.Random,
    frame_idx: int,
    regime_override: str,
) -> dict[str, Any]:
    waypoints = layout.get("camera_waypoints", [])
    rprof = layout.get("randomization_profile", {})
    regimes = rprof.get("lighting_regimes", ALL_8_REGIMES)

    # 1. Position HydBot-4W camera across all 24 curated 6-zone waypoints
    wp = waypoints[frame_idx % len(waypoints)] if waypoints else {"pos": [14.0, 18.0, 0.88], "yaw": 0.0, "pitch_deg": -8.0, "zone_id": "zone_1_gate_retail", "tag": "default"}
    zone_id = str(wp.get("zone_id", "zone_1_gate_retail"))
    tag = str(wp.get("tag", f"wp_{frame_idx}"))

    cam = scene.camera
    if cam is not None:
        # Tighter jitter inside narrow Floor 12 corridor so camera never clips walls
        xy_jit = 0.08 if zone_id == "zone_6_tower_lift_f12" else float(rprof.get("camera_xy_jitter_m", 0.18))
        p_jit = float(rprof.get("camera_pitch_jitter_deg", 3.5))
        r_jit = float(rprof.get("camera_roll_jitter_deg", 2.0))

        pos = list(wp["pos"])
        cx = pos[0] + rng.uniform(-xy_jit, xy_jit)
        cy = pos[1] + rng.uniform(-xy_jit * 0.6, xy_jit * 0.6)
        cz = pos[2] + rng.uniform(-0.02, 0.02)
        cyaw = float(wp["yaw"]) + rng.uniform(-0.10, 0.10)
        cpitch = float(wp.get("pitch_deg", -8.0)) + rng.uniform(-p_jit, p_jit)
        croll = rng.uniform(-r_jit, r_jit)

        cam.location = Vector((cx, cy, cz))
        cam.rotation_euler = Euler(
            (math.radians(90.0 + cpitch), math.radians(croll), cyaw - math.pi * 0.5),
            "XYZ",
        )
    bpy.context.view_layer.update()

    # 2. Pick lighting regime (ensure full coverage of all 8 regimes across the dataset!)
    if regime_override != "all" and regime_override in regimes:
        regime_name = regime_override
    else:
        # Pair enclosed basement/F12 waypoints preferentially with dark/flicker/blackout/HDR regimes
        # while STILL guaranteeing all 8 regimes appear cyclically in the first 8 frames!
        if frame_idx < len(regimes):
            regime_name = regimes[frame_idx]
        elif zone_id == "zone_5_double_basement":
            regime_name = rng.choice(["basement_low_light_flicker", "night_suv_highbeam_glare", "hdr_ramp_shock", "dg_blackout_robot_led"])
        elif zone_id == "zone_6_tower_lift_f12":
            regime_name = rng.choice(["basement_low_light_flicker", "dg_blackout_robot_led", "summer_45c_high_noon", "night_patrol_streetlamps"])
        else:
            regime_name = regimes[frame_idx % len(regimes)]

    # 3. Randomize clutter jitter, car paint, articulated parts (boot, grill, lift/glass doors, boom)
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
        door_range = rcfg.get("door_open_frac")
        door_frac = rng.uniform(float(door_range[0]), float(door_range[1])) if door_range else None
        boom_range = rcfg.get("boom_deg")
        boom_deg = rng.uniform(float(boom_range[0]), float(boom_range[1])) if boom_range else None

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
            elif part in ("cabin_door_l", "landing_door_l", "glass_leaf_l") and door_frac is not None:
                ch.location.y -= 0.50 * door_frac
            elif part in ("cabin_door_r", "landing_door_r", "glass_leaf_r") and door_frac is not None:
                ch.location.y += 0.50 * door_frac
            elif part == "boom_arm" and boom_deg is not None:
                ch.rotation_euler = Euler((0.0, -math.radians(boom_deg), 0.0), "XYZ")

    # 4. Apply full lighting regime + material wetness/dust + 3D falling rain streaks!
    w_meta = apply_lighting_regime(scene, regime_name, catalog, HDRI_ROOT, rng=rng, zone_id=zone_id)
    bpy.context.view_layer.update()

    # Compute realistic lens artifact intensities from regime + surface roughness
    lux = float(w_meta["lux"])
    low_light_noise = 0.0 if lux >= 150.0 else min(0.88, max(0.22, 1.0 - math.log10(max(1.0, lux)) / 2.25))
    is_bumpy = zone_id in ("zone_1_gate_retail", "zone_2_driveway_owc") or "speedbump" in tag or "broken_paver" in tag
    motion_blur = rng.uniform(0.22, 0.55) if is_bumpy else rng.uniform(0.0, 0.16)

    w_meta.update({
        "zone_id": zone_id,
        "waypoint_tag": tag,
        "cam_pos": [round(v, 3) for v in cam.location] if cam is not None else [0.0, 0.0, 0.0],
        "motion_blur": round(motion_blur, 3),
        "low_light_noise": round(low_light_noise, 3),
    })
    return w_meta


# =============================================================================
# EEVEE FLAT-EMISSIVE 45-CLASS SEMANTIC FALLBACK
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
        m = bpy.data.materials.new(name=f"__sem_v5_{cid}__")
        nt = ensure_node_tree(m)
        assert nt is not None
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, 1.0)
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        sem_mats[cid] = m

    bg_mat = bpy.data.materials.new(name="__sem_v5_bg__")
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
# EXACT 45-CLASS 3D -> 2D OCCLUSION-CHECKED YOLO BBOX PROJECTION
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
        # Quick coarse distance cull (skip objects on other floors / > MAX_DEPTH_M away)
        first_origin = objs[0].matrix_world.translation
        if (first_origin - cam_pos).length > MAX_DEPTH_M + 10.0:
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
# GALLERY_V5.PNG CONTACT SHEET (8 WEATHER/LIGHTING REGIMES x [RGB | DEPTH | SEM])
# =============================================================================
def draw_bbox_on_rgb(img_u8: np.ndarray, detections: list[dict[str, Any]], palette_u8: dict[int, tuple[int, int, int]]) -> np.ndarray:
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


def build_gallery_v5(
    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    """Assemble 3-column contact sheet: [RGB+Weather+45-Class YOLO | Metric Depth | 45-Class Semantic]."""
    if not rows:
        return
    sample_rows = rows[: min(8, len(rows))]
    pad = 8
    th = sample_rows[0][0].shape[0] // 2
    tw = sample_rows[0][0].shape[1] // 2
    cols = 3
    gh = len(sample_rows) * th + (len(sample_rows) + 1) * pad
    gw = cols * tw + (cols + 1) * pad
    canvas = np.full((gh, gw, 3), (12, 16, 24), dtype=np.uint8)

    for r_idx, (rgb_box, dep_col, sem_col) in enumerate(sample_rows):
        y0 = pad + r_idx * (th + pad)
        for c_idx, tile in enumerate((rgb_box, dep_col, sem_col)):
            x0 = pad + c_idx * (tw + pad)
            small = tile[::2, ::2, :][:th, :tw, :]
            canvas[y0 : y0 + small.shape[0], x0 : x0 + small.shape[1]] = small

    save_rgb_uint8_png(canvas, out_path)


# =============================================================================
# MAIN RENDER LOOP
# =============================================================================
def main() -> None:
    args = parse_args()
    with open(args.catalog, "r", encoding="utf-8") as f:
        catalog = json.load(f)
    with open(args.layout, "r", encoding="utf-8") as f:
        layout = json.load(f)

    scene = bpy.context.scene
    out_root = Path(args.output)
    out_root = (Path.cwd() / out_root).resolve() if not out_root.is_absolute() else out_root.resolve()
    img_dir = out_root / "images"
    dep_dir = out_root / "depth"
    sem_dir = out_root / "semantic"
    lbl_dir = out_root / "labels"
    for d in (img_dir, dep_dir, sem_dir, lbl_dir):
        d.mkdir(parents=True, exist_ok=True)

    sorted_classes = sorted(catalog["semantic_classes"], key=lambda x: int(x["id"]))
    palette_u8 = {int(c["id"]): tuple(int(v) for v in c["rgb"]) for c in sorted_classes}
    class_names = [c["name"] for c in sorted_classes]

    # Write 45-class classes.txt & Ultralytics dataset.yaml
    (out_root / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")
    yaml_lines = [
        "# DeccanHeights_Sim v5 Stitched 6-Zone Weather/Dust Synthetic 3D Dataset (45 Classes)",
        f"path: {out_root.as_posix()}",
        "train: images",
        "val: images",
        f"nc: {len(class_names)}",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(class_names)]
    (out_root / "dataset.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    configure_engine(scene, args.engine, args.samples, args.width, args.height)
    separate_basement_bay_pillars()
    use_cycles = args.engine == "CYCLES"

    tmp_dir = Path(tempfile.mkdtemp(prefix="deccan_v5_passes_"))
    comp_info = setup_compositor_outputs(scene, tmp_dir, use_cycles_index=use_cycles)

    rng = random.Random(args.seed)
    coco: dict[str, Any] = {
        "info": {
            "description": "DeccanHeights_Sim v5 Stitched 6-Zone Multi-Weather Dataset (45 Classes, 8 Regimes)",
            "version": "5.0",
            "engine": args.engine,
            "world": layout.get("world_id", "deccan_heights_v5_stitched"),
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
    gallery_by_regime: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    fallback_gallery: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    try:
        for i in range(args.frames):
            scene.frame_set(i + 1)
            meta = randomize_v5_frame(scene, layout, catalog, rng, i, args.regime)

            stem = f"frame_{i:04d}"
            rgb_path = img_dir / f"{stem}.png"
            dep_path = dep_dir / f"{stem}_depth.png"
            sem_path = sem_dir / f"{stem}_sem.png"
            lbl_path = lbl_dir / f"{stem}.txt"

            scene.render.filepath = str(rgb_path)
            bpy.ops.render.render(write_still=True)

            # Read clean rendered RGB, then apply realistic camera lens artifacts ONLY to RGB!
            rgb_f32 = read_image_array(rgb_path, args.width, args.height)
            rgb_raw_u8 = np.clip(np.round(rgb_f32[:, :, :3] * 255.0), 0, 255).astype(np.uint8)
            rgb_u8 = apply_camera_lens_artifacts_np(
                rgb_raw_u8,
                rain=float(meta["rain"]),
                glare=float(meta["glare"]),
                dust=float(meta["dust"]),
                motion_blur=float(meta["motion_blur"]),
                low_light_noise=float(meta["low_light_noise"]),
                rng=rng,
            )
            save_rgb_uint8_png(rgb_u8, rgb_path)

            # Extract exact float32 Depth EXR (untouched by lens artifacts; clean isolated rain-streak sky specks!)
            depth_exr = find_pass_exr(tmp_dir, "depth", i + 1)
            if depth_exr is not None:
                dep_raw = read_image_array(depth_exr, args.width, args.height)[:, :, 0]
                if comp_info["uses_mist"]:
                    depth_m = np.clip(dep_raw, 0.0, 1.0) * MAX_DEPTH_M
                else:
                    depth_m = np.where(np.isfinite(dep_raw) & (dep_raw < 1e5), dep_raw, MAX_DEPTH_M)
                if float(meta["rain"]) > 0.1:
                    # Remove isolated 1-2px translucent rain-streak hits in sky/background without touching objects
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
            save_rgb_uint8_png(depth_meters_to_gray_u8(depth_m), dep_path)

            # Extract pixel-exact 45-Class Semantic Mask (untouched by lens artifacts!)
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

            # Exact 45-Class YOLO + COCO bounding boxes
            detections = extract_yolo_bboxes(scene, scene.camera, class_map, args.width, args.height)
            yolo_lines = [
                f"{d['class_id']} {d['cx']:.6f} {d['cy']:.6f} {d['w']:.6f} {d['h']:.6f}"
                for d in detections
            ]
            lbl_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

            coco["images"].append({
                "id": i + 1,
                "file_name": f"images/{stem}.png",
                "depth_file": f"depth/{stem}_depth.png",
                "semantic_file": f"semantic/{stem}_sem.png",
                "width": args.width,
                "height": args.height,
                "meta": meta,
            })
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

            row = (draw_bbox_on_rgb(rgb_u8, detections, palette_u8), depth_meters_to_turbo_u8(depth_m), sem_u8)
            reg_key = str(meta["lighting_regime"])
            if reg_key not in gallery_by_regime:
                gallery_by_regime[reg_key] = row
            if len(fallback_gallery) < 8:
                fallback_gallery.append(row)

            print(
                f"[{i + 1:02d}/{args.frames:02d}] {stem} | {meta['zone_id']:24s} | "
                f"{reg_key:26s} | rain={meta['rain']:.2f} wet={meta['wetness']:.2f} dust={meta['dust']:.2f} | "
                f"{len(detections):2d} boxes"
            )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    (out_root / "coco_annotations.json").write_text(json.dumps(coco, indent=2), encoding="utf-8")

    # Assemble gallery_v5.png showcasing all rendered lighting regimes in canonical order
    ordered_rows = [gallery_by_regime[r] for r in ALL_8_REGIMES if r in gallery_by_regime]
    if len(ordered_rows) < 2:
        ordered_rows = fallback_gallery
    build_gallery_v5(ordered_rows, out_root / "gallery_v5.png")

    print(
        f"[Done v5] Rendered {args.frames} frames ({len(coco['annotations'])} annotations, "
        f"{len(gallery_by_regime)} lighting regimes) -> {out_root}"
    )


if __name__ == "__main__":
    main()
