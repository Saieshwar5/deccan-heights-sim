#!/usr/bin/env python3
"""
Blender 4.x GPU Domain-Randomized Synthetic Vision Dataset Renderer for DeccanHeights_Sim.

Generates paired 3D photorealistic RGB, true 3D metric Depth (0..36 m), pixel-exact
28-class Semantic Masks, occlusion-verified YOLOv8 bounding boxes, COCO JSON annotations,
Ultralytics dataset.yaml, classes.txt, and a visual gallery.png contact sheet.

Tuned for 4 GB NVIDIA RTX 3050 Laptop GPUs (Cycles OPTIX/CUDA + EEVEE Next preview).

Usage:
  blender --background assets_library/arenas/arena_1_lift_f12.blend \
      --python blender_sim/render_synthetic_dataset.py -- \
      --frames 20 --output exports/blender_dataset_v4 --engine CYCLES

  blender --background assets_library/arenas/arena_2_basement_ramp.blend \
      --python blender_sim/render_synthetic_dataset.py -- \
      --frames 12 --output exports/blender_dataset_v4_preview --engine EEVEE
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Vector

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG = ROOT / "config" / "indian_society_v2_catalog.json"
DEFAULT_LAYOUTS = ROOT / "assets_library" / "arenas" / "arena_layouts.json"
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


# =============================================================================
# CLI PARSING
# =============================================================================
def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="Render 3D Domain-Randomized Dataset from Blender 4.x Arena")
    parser.add_argument("--frames", type=int, default=20, help="Number of randomized frames to render")
    parser.add_argument("--output", default=str(ROOT / "exports" / "blender_dataset_v4"), help="Output dataset folder")
    parser.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"], help="Render engine")
    parser.add_argument("--samples", type=int, default=24, help="Cycles samples per frame (4 GB RTX 3050 friendly)")
    parser.add_argument("--seed", type=int, default=2026, help="Domain randomization seed")
    parser.add_argument("--width", type=int, default=640, help="Output image width")
    parser.add_argument("--height", type=int, default=360, help="Output image height")
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG), help="Path to indian_society_v2_catalog.json")
    parser.add_argument("--layouts", default=str(DEFAULT_LAYOUTS), help="Path to arena_layouts.json")
    parser.add_argument("--arena", default="", help="Override arena ID (auto-detected from .blend if omitted)")
    return parser.parse_args(argv)


# =============================================================================
# BLENDER 4.x HELPERS & ENGINE CONFIG
# =============================================================================
def set_bsdf_input(bsdf: bpy.types.Node, names: list[str], value: Any) -> bool:
    for name in names:
        sock = bsdf.inputs.get(name)
        if sock is not None:
            sock.default_value = value
            return True
    return False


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
                    break
            except Exception:
                continue
    except Exception:
        pass
    if not gpu_ok:
        scene.cycles.device = "CPU"


# =============================================================================
# COMPOSITOR PIPELINE (HEADLESS-SAFE EXR DEPTH + OBJECT INDEX EXTRACTION)
# Supports both Blender 5.x (compositing_node_group + file_output_items)
# and Blender 4.x (scene.node_tree + file_slots).
# =============================================================================
def setup_compositor_outputs(scene: bpy.types.Scene, tmp_dir: Path, use_cycles_index: bool) -> dict[str, Any]:
    """Wire Compositor File Output nodes so headless --background renders exact Z-depth & Object Index."""
    scene.render.use_compositing = True

    if hasattr(scene, "compositing_node_group") and not hasattr(scene, "node_tree"):
        # Blender 5.x Compositor API
        nt = scene.compositing_node_group
        if nt is None:
            nt = bpy.data.node_groups.new("DeccanComp", "CompositorNodeTree")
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
        pass_out.label = "PassesEXR"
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

    # Blender 4.x Compositor API
    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()

    rl = nt.nodes.new("CompositorNodeRLayers")
    rl.location = (-300, 0)

    comp = nt.nodes.new("CompositorNodeComposite")
    comp.location = (300, 120)
    nt.links.new(rl.outputs["Image"], comp.inputs["Image"])

    # Depth EXR output (exact float32 meters for Cycles Z-buffer, or Mist 0..1 for EEVEE)
    depth_out = nt.nodes.new("CompositorNodeOutputFile")
    depth_out.label = "DepthEXR"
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
        index_out.label = "IndexEXR"
        index_out.base_path = str(tmp_dir)
        index_out.format.file_format = "OPEN_EXR"
        index_out.format.color_depth = "32"
        index_out.format.color_mode = "RGB"
        index_out.file_slots[0].path = "index_"
        index_out.location = (220, -240)
        nt.links.new(idx_sock, index_out.inputs[0])

    return {"depth_out": depth_out, "index_out": index_out, "uses_mist": not use_cycles_index}


def find_pass_exr(tmp_dir: Path, prefix: str, frame_num: int) -> Path | None:
    """Locate Compositor EXR output across Blender 4.x (prefix_0001.exr) and 5.x (prefix_.exr)."""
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
    """Load an image/EXR via bpy.data.images into a top-down (H, W, 4) float32 numpy array."""
    img = bpy.data.images.load(str(filepath), check_existing=False)
    try:
        arr = np.empty(width * height * 4, dtype=np.float32)
        img.pixels.foreach_get(arr)
        arr = arr.reshape((height, width, 4))
        # Flip vertically so row 0 is top of image (standard CV / YOLO image space)
        return np.flipud(arr).copy()
    finally:
        bpy.data.images.remove(img)


def save_rgb_uint8_png(arr_u8: np.ndarray, out_path: Path) -> None:
    """Save a top-down (H, W, 3) uint8 numpy array to PNG using Blender's native image saver."""
    h, w, _ = arr_u8.shape
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Flip back to Blender bottom-up RGBA float32
    flipped = np.flipud(arr_u8).astype(np.float32) / 255.0
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = flipped

    img = bpy.data.images.new(name="__tmp_save__", width=w, height=h, alpha=False)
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
    """Normalize metric depth [0..36m] into crisp 8-bit grayscale RGB (near=bright or metric linear)."""
    clamped = np.clip(depth_m, 0.0, MAX_DEPTH_M)
    norm = (clamped / MAX_DEPTH_M * 255.0).astype(np.uint8)
    return np.stack([norm, norm, norm], axis=-1)


def depth_meters_to_turbo_u8(depth_m: np.ndarray) -> np.ndarray:
    """Colorized metric depth heatmap for gallery contact sheet (near=warm yellow/red, far=deep blue)."""
    t = 1.0 - np.clip(depth_m / MAX_DEPTH_M, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


# =============================================================================
# 3D DOMAIN RANDOMIZATION ENGINE
# =============================================================================
def set_lighting_preset(
    scene: bpy.types.Scene,
    preset: str,
    catalog: dict[str, Any],
    arena_cfg: dict[str, Any],
    rng: random.Random,
) -> None:
    """Apply Hyderabad Noon / Sunset Glare / Monsoon Overcast / Night Patrol / B1 Blackout."""
    world = scene.world
    if world and world.use_nodes:
        nt = world.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputWorld")
        bg = nt.nodes.new("ShaderNodeBackground")
        nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

        hdr_key = "night_patrol" if preset == "b1_blackout" else preset
        hdr_path = HDRI_ROOT / f"{hdr_key}.hdr"
        if hdr_path.exists():
            tc = nt.nodes.new("ShaderNodeTexCoord")
            mp = nt.nodes.new("ShaderNodeMapping")
            mp.inputs["Rotation"].default_value = (0.0, 0.0, rng.uniform(0.0, math.tau))
            env = nt.nodes.new("ShaderNodeTexEnvironment")
            env.image = bpy.data.images.load(str(hdr_path), check_existing=True)
            nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
            nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
            nt.links.new(env.outputs["Color"], bg.inputs["Color"])
            strength_map = {
                "hyderabad_noon": 1.15,
                "sunset_glare": 0.95,
                "monsoon_overcast": 0.55,
                "night_patrol": 0.14,
                "b1_blackout": 0.02,
            }
            bg.inputs["Strength"].default_value = strength_map.get(preset, 0.8)
        else:
            sky = nt.nodes.new("ShaderNodeTexSky")
            hdri_info = catalog["hdri_presets"].get(hdr_key, {"elevation_deg": 55})
            try:
                sky.sky_type = "NISHITA"
                elev = float(hdri_info.get("elevation_deg", 55))
                sky.sun_elevation = math.radians(max(2.0, elev))
                sky.sun_rotation = rng.uniform(0.0, math.tau)
                sky.air_density = 1.8 if preset == "monsoon_overcast" else 1.2
                sky.dust_density = 2.2 if preset == "sunset_glare" else 1.3
            except Exception:
                pass
            nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
            strength_map = {
                "hyderabad_noon": 0.85,
                "sunset_glare": 0.70,
                "monsoon_overcast": 0.40,
                "night_patrol": 0.05,
                "b1_blackout": 0.01,
            }
            bg.inputs["Strength"].default_value = strength_map.get(preset, 0.7)

    # Modulate sun, interior tubes, and robot LED headlights
    is_dark = preset in ("night_patrol", "b1_blackout")
    is_blackout = preset == "b1_blackout"

    for obj in bpy.data.objects:
        if obj.type != "LIGHT":
            continue
        lname = obj.name
        if lname.startswith("HydBot_LED_"):
            obj.data.energy = 85.0 if is_blackout else (36.0 if is_dark else 0.0)
            obj.data.spot_size = math.radians(96.0)
            obj.data.spot_blend = 0.85
            # Tilt slightly upward relative to camera pitch so beam illuminates ahead without hot floor glare
            obj.rotation_euler = Euler((math.radians(8.0), 0.0, 0.0), "XYZ")
        elif obj.data.type == "SUN":
            if preset == "hyderabad_noon":
                obj.data.energy = rng.uniform(4.8, 6.2)
                obj.data.color = (1.0, 0.97, 0.91)
                obj.rotation_euler = Euler((math.radians(rng.uniform(12, 24)), math.radians(15), rng.uniform(0, math.tau)), "XYZ")
            elif preset == "sunset_glare":
                obj.data.energy = rng.uniform(3.2, 4.4)
                obj.data.color = (1.0, 0.68, 0.42)
                obj.rotation_euler = Euler((math.radians(rng.uniform(74, 82)), math.radians(8), rng.uniform(0, math.tau)), "XYZ")
            elif preset == "monsoon_overcast":
                obj.data.energy = rng.uniform(0.6, 1.1)
                obj.data.color = (0.78, 0.85, 0.95)
            else:
                obj.data.energy = 0.08
                obj.data.color = (0.55, 0.65, 0.90)
        elif lname == "ramp_daylight_blast":
            obj.data.energy = 2600.0 if not is_dark else 60.0
        elif "HL_" not in lname:
            # Interior ceiling LED tubes / poles
            if is_blackout:
                # 80% of ceiling lights off -> emergency B1 blackout!
                obj.data.energy = 4.0 if rng.random() < 0.2 else 0.0
            elif preset == "night_patrol":
                obj.data.energy = rng.uniform(45.0, 85.0)
            else:
                obj.data.energy = rng.uniform(35.0, 65.0)

    # Adjust exposure slightly for realistic auto-exposure / HDR stress
    scene.view_settings.exposure = rng.uniform(-0.35, 0.35)


def randomize_scene_frame(
    scene: bpy.types.Scene,
    arena_cfg: dict[str, Any],
    catalog: dict[str, Any],
    rng: random.Random,
    frame_idx: int,
    total_frames: int,
) -> dict[str, Any]:
    """Randomize camera viewpoint, lighting, wet roughness, car paint, articulated parts, and clutter."""
    rprof = arena_cfg.get("randomization_profile", {})
    presets = rprof.get("lighting_presets", ["hyderabad_noon", "sunset_glare", "monsoon_overcast", "night_patrol"])
    preset = presets[frame_idx % len(presets)] if frame_idx < len(presets) else rng.choice(presets)
    set_lighting_preset(scene, preset, catalog, arena_cfg, rng)

    # 1. Wetness / floor roughness randomization (0.04..0.65)
    r_lo, r_hi = rprof.get("floor_roughness_range", [0.04, 0.65])
    if preset == "monsoon_overcast":
        target_rough = rng.uniform(0.04, 0.16)
    else:
        target_rough = rng.uniform(float(r_lo), float(r_hi))

    for mat in bpy.data.materials:
        if not mat.get("deccan_floor_material") or mat.get("deccan_floor_material") == "monsoon_puddle_water":
            continue
        if not mat.use_nodes:
            continue
        wet_node = mat.node_tree.nodes.get("WetnessMultiplier")
        if wet_node is not None:
            wet_node.inputs[1].default_value = max(0.08, min(1.35, target_rough / 0.40))
        else:
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf and bsdf.inputs.get("Roughness"):
                bsdf.inputs["Roughness"].default_value = target_rough

    # 2. Randomize articulated parts, car paint colors, and clutter jitter
    for root in bpy.data.objects:
        if root.type != "EMPTY" or "deccan_asset_id" not in root:
            continue
        rand_raw = root.get("deccan_randomize_json")
        if not rand_raw:
            continue
        rcfg = json.loads(rand_raw)
        base_pos = root.get("deccan_base_pos", list(root.location))
        base_yaw = float(root.get("deccan_base_yaw", root.rotation_euler.z))

        # Clutter XY / Yaw jitter
        j_xy = float(rcfg.get("jitter_xy", 0.0))
        j_yaw = float(rcfg.get("jitter_yaw", 0.0))
        if j_xy > 0.0 or j_yaw > 0.0:
            root.location = Vector((
                base_pos[0] + rng.uniform(-j_xy, j_xy),
                base_pos[1] + rng.uniform(-j_xy, j_xy),
                base_pos[2],
            ))
            root.rotation_euler = Euler((0.0, 0.0, base_yaw + rng.uniform(-j_yaw, j_yaw)), "XYZ")

        # Car paint color randomization
        if rcfg.get("paint"):
            col = rng.choice(INDIAN_CAR_PAINTS)
            for ch in root.children:
                if ch.type == "MESH" and len(ch.material_slots) > 0 and ch.material_slots[0].link == "OBJECT":
                    m = ch.material_slots[0].material
                    if m and m.use_nodes:
                        bsdf = m.node_tree.nodes.get("Principled BSDF")
                        if bsdf:
                            set_bsdf_input(bsdf, ["Base Color"], (col[0], col[1], col[2], 1.0))

        # Headlight on/off randomization
        if "headlights_prob" in rcfg:
            hl_on = rng.random() < float(rcfg["headlights_prob"])
            for ch in root.children:
                if ch.type == "LIGHT" and "HL_" in ch.name:
                    ch.data.energy = 480.0 if hl_on else 0.0

        # Movable part randomization (boot hatch, grill swing, lift doors, glass doors, boom arm)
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

    # 3. Randomize HydBot-4W stereo camera viewpoint along arena waypoints (exact z=0.88m + pitch/roll jitter)
    waypoints = arena_cfg.get("camera_waypoints", [])
    cam = scene.camera
    if cam is not None and waypoints:
        wp = waypoints[frame_idx % len(waypoints)]
        # Also occasionally interpolate between adjacent waypoints for dense trajectory coverage
        if frame_idx >= len(waypoints) and len(waypoints) > 1:
            idx_a = rng.randrange(len(waypoints) - 1)
            wp_a, wp_b = waypoints[idx_a], waypoints[idx_a + 1]
            alpha = rng.uniform(0.0, 1.0)
            pos = [wp_a["pos"][i] * (1.0 - alpha) + wp_b["pos"][i] * alpha for i in range(3)]
            yaw = wp_a["yaw"] * (1.0 - alpha) + wp_b["yaw"] * alpha
            pitch_deg = wp_a.get("pitch_deg", -8.0)
            tag = wp_a.get("tag", "interpolated")
        else:
            pos = list(wp["pos"])
            yaw = float(wp["yaw"])
            pitch_deg = float(wp.get("pitch_deg", -8.0))
            tag = wp.get("tag", f"wp_{frame_idx}")

        xy_jit = float(rprof.get("camera_xy_jitter_m", 0.20))
        p_jit = float(rprof.get("camera_pitch_jitter_deg", 3.5))
        r_jit = float(rprof.get("camera_roll_jitter_deg", 2.0))

        cx = pos[0] + rng.uniform(-xy_jit, xy_jit)
        cy = pos[1] + rng.uniform(-xy_jit * 0.6, xy_jit * 0.6)
        cz = pos[2] + rng.uniform(-0.02, 0.02)  # Exact HydBot-4W 0.88m suspension bounce!
        cyaw = yaw + rng.uniform(-0.14, 0.14)
        cpitch = pitch_deg + rng.uniform(-p_jit, p_jit)
        croll = rng.uniform(-r_jit, r_jit)

        cam.location = Vector((cx, cy, cz))
        # Blender camera local -Z forward: Euler(90 + pitch_deg, roll, yaw - 90)
        cam.rotation_euler = Euler(
            (math.radians(90.0 + cpitch), math.radians(croll), cyaw - math.pi * 0.5),
            "XYZ",
        )
    else:
        tag = "default_cam"

    bpy.context.view_layer.update()
    return {
        "lighting_preset": preset,
        "floor_roughness": round(target_rough, 3),
        "waypoint_tag": tag,
        "cam_pos": [round(v, 3) for v in cam.location] if cam else [0, 0, 0],
    }


# =============================================================================
# EEVEE FLAT-EMISSIVE SEMANTIC RENDER PASS (FALLBACK WHEN NOT USING CYCLES)
# =============================================================================
def render_eevee_semantic_mask(
    scene: bpy.types.Scene,
    palette_u8: dict[int, tuple[int, int, int]],
    tmp_sem_path: Path,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Render pixel-exact 28-class semantic mask under EEVEE using raw flat-emission override."""
    orig_mats: dict[bpy.types.Object, list[tuple[str, bpy.types.Material | None]]] = {}
    orig_view_transform = scene.view_settings.view_transform
    orig_exposure = scene.view_settings.exposure
    orig_use_comp = scene.render.use_compositing
    orig_use_nodes = getattr(scene, "use_nodes", False)
    orig_filepath = scene.render.filepath
    orig_world_strength = 1.0
    bg_node = None
    if scene.world and scene.world.use_nodes:
        for n in scene.world.node_tree.nodes:
            if n.type == "BACKGROUND":
                bg_node = n
                orig_world_strength = n.inputs["Strength"].default_value
                n.inputs["Strength"].default_value = 0.0
                break

    # Create cached flat-emission materials per class_id
    sem_mats: dict[int, bpy.types.Material] = {}
    for cid, rgb in palette_u8.items():
        m = bpy.data.materials.new(name=f"__sem_flat_{cid}__")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, 1.0)
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        sem_mats[cid] = m

    bg_mat = bpy.data.materials.new(name="__sem_flat_bg__")
    bg_mat.use_nodes = True
    bg_mat.node_tree.nodes.clear()
    _out = bg_mat.node_tree.nodes.new("ShaderNodeOutputMaterial")
    _em = bg_mat.node_tree.nodes.new("ShaderNodeEmission")
    _em.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    bg_mat.node_tree.links.new(_em.outputs["Emission"], _out.inputs["Surface"])

    try:
        for obj in bpy.data.objects:
            if obj.type != "MESH" or obj.hide_render:
                continue
            saved = [(slot.link, slot.material) for slot in obj.material_slots]
            orig_mats[obj] = saved
            cid = obj.pass_index - 1
            mat = sem_mats.get(cid, bg_mat)
            if len(obj.material_slots) == 0:
                obj.data.materials.append(mat)
            else:
                for slot in obj.material_slots:
                    slot.link = "OBJECT"
                    slot.material = mat

        scene.render.use_compositing = False
        if hasattr(scene, "node_tree"):
            scene.use_nodes = False
        try:
            scene.view_settings.view_transform = "Raw"
        except Exception:
            scene.view_settings.view_transform = "Standard"
        scene.view_settings.exposure = 0.0
        if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
            orig_taa = scene.eevee.taa_render_samples
            scene.eevee.taa_render_samples = 1
        else:
            orig_taa = None

        scene.render.filepath = str(tmp_sem_path)
        bpy.ops.render.render(write_still=True)

        if orig_taa is not None:
            scene.eevee.taa_render_samples = orig_taa

        arr = read_image_array(tmp_sem_path, width, height)
        rgb_u8 = np.clip(np.round(arr[:, :, :3] * 255.0), 0, 255).astype(np.uint8)

        # Recover class_id map by nearest RGB lookup
        class_map = np.full((height, width), -1, dtype=np.int32)
        for cid, col in palette_u8.items():
            dist = (
                np.abs(rgb_u8[:, :, 0].astype(np.int32) - col[0])
                + np.abs(rgb_u8[:, :, 1].astype(np.int32) - col[1])
                + np.abs(rgb_u8[:, :, 2].astype(np.int32) - col[2])
            )
            class_map[dist <= 12] = cid

        # Paint clean background slate for visual clarity
        clean_rgb = np.full((height, width, 3), (20, 24, 34), dtype=np.uint8)
        for cid, col in palette_u8.items():
            clean_rgb[class_map == cid] = col
        return clean_rgb, class_map
    finally:
        for obj, saved in orig_mats.items():
            for idx, (lnk, m) in enumerate(saved):
                if idx < len(obj.material_slots):
                    obj.material_slots[idx].link = lnk
                    obj.material_slots[idx].material = m
        scene.view_settings.view_transform = orig_view_transform
        scene.view_settings.exposure = orig_exposure
        scene.render.use_compositing = orig_use_comp
        if hasattr(scene, "node_tree"):
            scene.use_nodes = orig_use_nodes
        scene.render.filepath = orig_filepath
        if bg_node is not None:
            bg_node.inputs["Strength"].default_value = orig_world_strength
        for m in list(sem_mats.values()) + [bg_mat]:
            bpy.data.materials.remove(m)


# =============================================================================
# EXACT 3D->2D YOLOv8 BOUNDING BOX PROJECTION + OCCLUSION / VISIBILITY CHECK
# =============================================================================
def extract_yolo_bboxes(
    scene: bpy.types.Scene,
    cam: bpy.types.Object,
    class_map: np.ndarray,
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    """Project true 3D world-space vertices of every semantic instance & verify visibility."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    cam_pos = cam.matrix_world.translation

    # Group mesh objects by logical instance name (so multi-part cars/doors yield one clean bbox!)
    instance_groups: dict[str, tuple[int, list[bpy.types.Object]]] = {}
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_render or obj.pass_index <= 0:
            continue
        # Skip hidden MasterAssets collection
        if any(c.name.startswith("Master") for c in obj.users_collection):
            continue
        cid = obj.pass_index - 1
        inst_key = str(obj.get("deccan_instance_name", obj.name))
        if inst_key not in instance_groups:
            instance_groups[inst_key] = (cid, [])
        instance_groups[inst_key][1].append(obj)

    detections: list[dict[str, Any]] = []
    for inst_key, (cid, objs) in instance_groups.items():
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
            # Sample up to 160 vertices per mesh part + all 8 world bbox corners for accuracy & speed
            step = max(1, n_verts // 160)
            pts = [mw @ mesh.vertices[i].co for i in range(0, n_verts, step)]
            pts.extend(mw @ Vector(corner) for corner in obj.bound_box)

            for wco in pts:
                ndc = world_to_camera_view(scene, cam, wco)
                # ndc.z > 0 means in front of camera; ndc.y=0 is bottom, 1 is top
                if ndc.z > 0.08 and ndc.z < MAX_DEPTH_M:
                    us.append(ndc.x)
                    vs.append(1.0 - ndc.y)  # Convert to top-down CV image Y
                    if ndc.z < min_z:
                        min_z = ndc.z
                    if 0.0 <= ndc.x <= 1.0 and 0.0 <= ndc.y <= 1.0 and len(sample_world_pts) < 12:
                        sample_world_pts.append(wco)

        if not us:
            continue

        x1 = max(0.0, min(1.0, min(us)))
        x2 = max(0.0, min(1.0, max(us)))
        y1 = max(0.0, min(1.0, min(vs)))
        y2 = max(0.0, min(1.0, max(vs)))
        bw = x2 - x1
        bh = y2 - y1
        if bw < 0.015 or bh < 0.015 or (bw * bh) < 0.0004:
            continue

        # Occlusion Check 1: Semantic pixel mask overlap inside projected 2D box
        px1, px2 = int(x1 * width), min(width, max(int(x1 * width) + 1, int(x2 * width)))
        py1, py2 = int(y1 * height), min(height, max(int(y1 * height) + 1, int(y2 * height)))
        roi = class_map[py1:py2, px1:px2]
        sem_hits = int(np.count_nonzero(roi == cid))
        sem_ratio = sem_hits / max(1, roi.size)

        # Occlusion Check 2: Direct 3D raycast from camera to sampled surface points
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

        # Require actual visual visibility (either semantic mask pixels OR direct raycast hit)
        if sem_hits < 12 and ray_hits == 0:
            continue

        # Tighten box using semantic pixels when clean non-overlapping match exists
        if sem_hits >= 24 and sem_ratio > 0.05:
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
# CONTACT SHEET GALLERY GENERATOR (ZERO EXTERNAL DEPS - NUMPY + BPY ONLY)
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


def build_gallery_contact_sheet(
    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    """Assemble crisp 3-column contact sheet: [RGB+YOLO | Metric Depth | 28-Class Semantic]."""
    if not rows:
        return
    sample_rows = rows[: min(6, len(rows))]
    # Downsample tiles 2x so gallery stays crisp and compact
    pad = 8
    th = sample_rows[0][0].shape[0] // 2
    tw = sample_rows[0][0].shape[1] // 2
    cols = 3
    gh = len(sample_rows) * th + (len(sample_rows) + 1) * pad
    gw = cols * tw + (cols + 1) * pad
    canvas = np.full((gh, gw, 3), (15, 19, 28), dtype=np.uint8)

    for r_idx, (rgb_box, dep_col, sem_col) in enumerate(sample_rows):
        y0 = pad + r_idx * (th + pad)
        for c_idx, tile in enumerate((rgb_box, dep_col, sem_col)):
            x0 = pad + c_idx * (tw + pad)
            small = tile[::2, ::2, :][:th, :tw, :]
            canvas[y0 : y0 + small.shape[0], x0 : x0 + small.shape[1]] = small

    save_rgb_uint8_png(canvas, out_path)


# =============================================================================
# ARCHITECTURAL SEMANTIC REFINEMENT (SEPARATE B1 PILLARS FROM BAY FLOOR/CEILING)
# =============================================================================
def separate_basement_bay_pillars() -> None:
    """Split combined 8x8m basement bay meshes once (1x VRAM) so ONLY pillars get class 0 (pillar)."""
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
    # Check if this mesh is a combined 8x8 bay (floor + ceiling + pillars)
    if max(bay_objs[0].dimensions) < 6.0:
        return

    def _is_pillar_poly(poly) -> bool:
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
    pillar_meshes = {
        q: _extract_submesh(f"BasementBay_Pillar_{q}", idxs)
        for q, idxs in pillar_quads.items()
    }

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
            pobj.pass_index = 1  # semantic class 0 = pillar
            pobj["deccan_semantic_id"] = 0
            pobj["deccan_asset_id"] = "basement_bay_8x8"
            pobj["deccan_instance_name"] = f"{inst_name}_pillar_{q}"
            for col in target_cols:
                col.objects.link(pobj)

    print(
        f"[SemanticRefine] Separated {len(pillar_meshes)} linked pillar submesh(es) across "
        f"{len(bay_objs)} basement bays (floor/ceiling/pipes -> background, pillars -> class 0)"
    )


# =============================================================================
# MAIN RENDER PIPELINE
# =============================================================================
def main() -> None:
    args = parse_args()
    with open(args.catalog, "r", encoding="utf-8") as f:
        catalog = json.load(f)
    with open(args.layouts, "r", encoding="utf-8") as f:
        layouts = json.load(f)

    scene = bpy.context.scene
    arena_id = args.arena or str(scene.get("deccan_arena_id", "arena_1_lift_f12"))
    arena_cfg = layouts["arenas"][arena_id]

    out_root = Path(args.output)
    if not out_root.is_absolute():
        out_root = (Path.cwd() / out_root).resolve()
    else:
        out_root = out_root.resolve()
    img_dir = out_root / "images"
    dep_dir = out_root / "depth"
    sem_dir = out_root / "semantic"
    lbl_dir = out_root / "labels"
    for d in (img_dir, dep_dir, sem_dir, lbl_dir):
        d.mkdir(parents=True, exist_ok=True)

    palette_u8 = {int(c["id"]): tuple(int(v) for v in c["rgb"]) for c in catalog["semantic_classes"]}
    class_names = [c["name"] for c in sorted(catalog["semantic_classes"], key=lambda x: x["id"])]

    # Write classes.txt & Ultralytics dataset.yaml
    (out_root / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")
    yaml_lines = [
        f"# DeccanHeights_Sim v4 Synthetic 3D Dataset ({arena_id})",
        f"path: {out_root.resolve().as_posix()}",
        "train: images",
        "val: images",
        f"nc: {len(class_names)}",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(class_names)]
    (out_root / "dataset.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    configure_engine(scene, args.engine, args.samples, args.width, args.height)
    separate_basement_bay_pillars()
    use_cycles = args.engine == "CYCLES"

    tmp_dir = Path(tempfile.mkdtemp(prefix="deccan_blender_passes_"))
    comp_info = setup_compositor_outputs(scene, tmp_dir, use_cycles_index=use_cycles)

    rng = random.Random(args.seed)
    coco: dict[str, Any] = {
        "info": {
            "description": f"DeccanHeights_Sim v4 Blender 4.x Synthetic Dataset ({arena_id})",
            "version": "4.0",
            "engine": args.engine,
            "arena": arena_id,
        },
        "licenses": [{"id": 1, "name": "DeccanHeights_Sim Research"}],
        "categories": [
            {"id": int(c["id"]), "name": c["name"], "supercategory": c["category"]}
            for c in sorted(catalog["semantic_classes"], key=lambda x: x["id"])
        ],
        "images": [],
        "annotations": [],
    }
    ann_id = 1
    gallery_rows: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    try:
        for i in range(args.frames):
            scene.frame_set(i + 1)
            meta = randomize_scene_frame(scene, arena_cfg, catalog, rng, i, args.frames)

            stem = f"frame_{i:04d}"
            rgb_path = img_dir / f"{stem}.png"
            dep_path = dep_dir / f"{stem}_depth.png"
            sem_path = sem_dir / f"{stem}_sem.png"
            lbl_path = lbl_dir / f"{stem}.txt"

            scene.render.filepath = str(rgb_path)
            bpy.ops.render.render(write_still=True)

            # Read rendered RGB back for gallery composition
            rgb_f32 = read_image_array(rgb_path, args.width, args.height)
            rgb_u8 = np.clip(np.round(rgb_f32[:, :, :3] * 255.0), 0, 255).astype(np.uint8)

            # Read exact float32 Depth EXR written by Compositor (Blender 4.x & 5.x)
            depth_exr = find_pass_exr(tmp_dir, "depth", i + 1)
            if depth_exr is not None:
                dep_raw = read_image_array(depth_exr, args.width, args.height)[:, :, 0]
                if comp_info["uses_mist"]:
                    depth_m = np.clip(dep_raw, 0.0, 1.0) * MAX_DEPTH_M
                else:
                    # Cycles Z-pass sets background pixels to 1e10 -> clip to MAX_DEPTH_M
                    depth_m = np.where(np.isfinite(dep_raw) & (dep_raw < 1e5), dep_raw, MAX_DEPTH_M)
                depth_exr.unlink(missing_ok=True)
            else:
                depth_m = np.full((args.height, args.width), MAX_DEPTH_M, dtype=np.float32)

            dep_gray_u8 = depth_meters_to_gray_u8(depth_m)
            save_rgb_uint8_png(dep_gray_u8, dep_path)

            # Extract pixel-exact 28-class Semantic Mask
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

            # Project 3D object vertices -> occlusion-checked YOLOv8 + COCO bounding boxes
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

            if len(gallery_rows) < 6:
                gallery_rows.append((
                    draw_bbox_on_rgb(rgb_u8, detections, palette_u8),
                    depth_meters_to_turbo_u8(depth_m),
                    sem_u8,
                ))

            print(
                f"[{i + 1:02d}/{args.frames:02d}] {stem} | {meta['lighting_preset']:16s} | "
                f"rough={meta['floor_roughness']:.2f} | {len(detections):2d} boxes | wp={meta['waypoint_tag']}"
            )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    (out_root / "coco_annotations.json").write_text(json.dumps(coco, indent=2), encoding="utf-8")
    build_gallery_contact_sheet(gallery_rows, out_root / "gallery.png")
    print(
        f"[Done] Rendered {args.frames} frames ({len(coco['annotations'])} annotations) "
        f"-> {out_root.resolve()}"
    )


if __name__ == "__main__":
    main()
