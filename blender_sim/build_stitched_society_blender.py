#!/usr/bin/env python3
"""
Blender 5.3.1 / 4.x Stitched 6-Zone West Hyderabad Society Builder for DeccanHeights_Sim v5.

Builds `assets_library/arenas/deccan_heights_v5_stitched.blend` combining:
  - All 6 continuous stitched society zones (120m x 98m + Cellar B1/B2 at z=-3.6m + Floor 12 at z=38.0m)
  - Linked Object Data instancing (1x mesh VRAM) across ALL 75 Smart Assets (39 v4 + 36 v5)
  - All 14 real 1K PBR Indian flooring materials from `assets_library/materials_pbr_1k/`
  - Pixel-exact 45-class semantic `pass_index = semantic_id + 1` (with separated basement pillars!)
  - RTX 3050 4GB VRAM-budgeted Cycles CUDA-first config (`samples=16`, `max_bounces=3`, `1024` tex limit, OIDN)
  - Zero deprecated `Scene.node_tree` / `Material.use_nodes` calls on Blender 5.3.1

Usage:
  blender --background --python blender_sim/build_stitched_society_blender.py
  blender --background --python blender_sim/build_stitched_society_blender.py -- --samples 16 --regime summer_45c_high_noon
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Vector

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from weather_dust_lighting import (  # noqa: E402
    apply_lighting_regime,
    ensure_node_tree,
    set_bsdf_input,
)

ROOT = THIS_DIR.parent
DEFAULT_V2_CATALOG = ROOT / "config" / "indian_society_v2_catalog.json"
DEFAULT_V5_CATALOG = ROOT / "config" / "indian_society_v5_catalog.json"
DEFAULT_LAYOUT = ROOT / "assets_library" / "arenas" / "stitched_society_v5_layout.json"
ASSETS_ROOT = ROOT / "assets_library"
MATERIALS_PBR_ROOT = ASSETS_ROOT / "materials_pbr_1k"
HDRI_ROOT = MATERIALS_PBR_ROOT / "hdri"
DEFAULT_OUTPUT = ASSETS_ROOT / "arenas" / "deccan_heights_v5_stitched.blend"


# =============================================================================
# CLI PARSING
# =============================================================================
def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="Build DeccanHeights_Sim v5 Stitched 6-Zone .blend")
    parser.add_argument("--v2-catalog", default=str(DEFAULT_V2_CATALOG))
    parser.add_argument("--v5-catalog", default=str(DEFAULT_V5_CATALOG))
    parser.add_argument("--layout", default=str(DEFAULT_LAYOUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"])
    parser.add_argument("--samples", type=int, default=16, help="Cycles samples (RTX 3050 tuned)")
    parser.add_argument(
        "--regime",
        default="summer_45c_high_noon",
        help="Initial lighting regime to bake into saved .blend",
    )
    return parser.parse_args(argv)


# =============================================================================
# SCENE & COLOR UTILITIES
# =============================================================================
def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def get_or_create_collection(name: str, parent: bpy.types.Collection | None = None) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        if parent is None:
            bpy.context.scene.collection.children.link(col)
        else:
            parent.children.link(col)
    return col


def get_eevee_engine_id(scene: bpy.types.Scene) -> str:
    prop = scene.render.bl_rna.properties["engine"]
    valid = {item.identifier for item in prop.enum_items}
    return "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in valid else "BLENDER_EEVEE"


def hex_to_linear_rgba(hex_str: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    h = hex_str.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def srgb_to_lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return (srgb_to_lin(r), srgb_to_lin(g), srgb_to_lin(b), alpha)


def load_merged_asset_specs(v2_catalog: dict[str, Any], v5_catalog: dict[str, Any]) -> dict[str, tuple[str, dict[str, Any]]]:
    """Merge all 39 v4 assets + 36 v5 expansion assets -> 75 Smart Asset specs."""
    specs: dict[str, tuple[str, dict[str, Any]]] = {}
    for cat, items in v2_catalog.get("modular_assets", {}).items():
        for item in items:
            specs[item["id"]] = (cat, item)
    for cat, items in v5_catalog.get("v5_expansion_assets", {}).items():
        for item in items:
            specs[item["id"]] = (cat, item)
    return specs


# =============================================================================
# RTX 3050 4GB VRAM CYCLES CUDA-FIRST CONFIGURATION
# =============================================================================
def configure_render_rtx3050_v5(
    scene: bpy.types.Scene,
    engine: str,
    samples: int,
    res: tuple[int, int],
) -> None:
    scene.render.resolution_x = res[0]
    scene.render.resolution_y = res[1]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    # Strict 4GB VRAM texture & subdivision budget
    scene.render.use_simplify = True
    if hasattr(scene.render, "simplify_texture_limit"):
        scene.render.simplify_texture_limit = "1024"
    if hasattr(scene.render, "simplify_texture_limit_render"):
        scene.render.simplify_texture_limit_render = "1024"
    scene.render.simplify_subdivision = 1
    scene.render.simplify_subdivision_render = 1

    # Passes for metric Depth & 45-Class Semantic Object Index
    vl = scene.view_layers[0]
    vl.use_pass_z = True
    vl.use_pass_mist = True
    if hasattr(vl, "use_pass_object_index"):
        vl.use_pass_object_index = True

    scene.world = scene.world or bpy.data.worlds.new("DeccanWorld_v5")
    if hasattr(scene.world, "mist_settings"):
        scene.world.mist_settings.start = 0.0
        scene.world.mist_settings.depth = 36.0
        scene.world.mist_settings.falloff = "LINEAR"

    # AgX for realistic 100k->150 lux glare and high-beam blowout
    try:
        scene.view_settings.view_transform = "AgX"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = 0.0

    if engine == "EEVEE":
        scene.render.engine = get_eevee_engine_id(scene)
        if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = max(12, min(samples, 32))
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
    scene.cycles.sample_clamp_indirect = 8.0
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

    # CUDA-first (verified on RTX 3050 4GB + Blender 5.3.1!) -> OPTIX -> CPU fallback
    gpu_enabled = False
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for compute_type in ("CUDA", "OPTIX"):
            try:
                prefs.compute_device_type = compute_type
                prefs.get_devices()
                gpu_devs = [d for d in prefs.devices if d.type == compute_type]
                if gpu_devs:
                    for dev in prefs.devices:
                        dev.use = dev.type == compute_type
                    scene.cycles.device = "GPU"
                    gpu_enabled = True
                    print(f"[RTX3050] Enabled Cycles GPU via {compute_type} ({len(gpu_devs)} device(s))")
                    break
            except Exception:
                continue
    except Exception as exc:
        print(f"[RTX3050] Cycles GPU detection note: {exc}")

    if not gpu_enabled:
        scene.cycles.device = "CPU"
        print("[RTX3050] Using Cycles CPU fallback.")


# =============================================================================
# 14 REAL 1K PBR FLOORING MATERIALS + SPECIALIZED SHADERS
# =============================================================================
def _load_image_cached(path: Path, colorspace: str = "sRGB") -> bpy.types.Image | None:
    if not path.exists():
        return None
    target = path.resolve()
    for img in bpy.data.images:
        if img.filepath:
            try:
                if Path(bpy.path.abspath(img.filepath)).resolve() == target:
                    return img
            except Exception:
                continue
    img = bpy.data.images.load(str(path), check_existing=True)
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    return img


def build_pbr_floor_material(
    mat_id: str,
    mat_spec: dict[str, Any],
    uv_scale: tuple[float, float] = (1.0, 1.0),
    color_override: list[float] | None = None,
) -> bpy.types.Material:
    mat_name = f"PBR_{mat_id}_{uv_scale[0]:.1f}x{uv_scale[1]:.1f}"
    if color_override:
        mat_name += "_ov"
    existing = bpy.data.materials.get(mat_name)
    if existing is not None:
        return existing

    mat = bpy.data.materials.new(name=mat_name)
    nt = ensure_node_tree(mat)
    assert nt is not None
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (520, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (220, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Special Case 1: Reflective Monsoon Water Puddle (IOR 1.33, roughness 0.02)
    if mat_id == "monsoon_puddle_water":
        set_bsdf_input(bsdf, ["Base Color"], (0.04, 0.11, 0.16, 1.0))
        set_bsdf_input(bsdf, ["Roughness"], 0.02)
        set_bsdf_input(bsdf, ["IOR"], 1.333)
        set_bsdf_input(bsdf, ["Coat Weight", "Clearcoat"], 1.0)
        set_bsdf_input(bsdf, ["Coat Roughness", "Clearcoat Roughness"], 0.01)
        set_bsdf_input(bsdf, ["Specular IOR Level", "Specular"], 0.85)
        set_bsdf_input(bsdf, ["Alpha"], 0.82)
        mat["deccan_floor_material"] = mat_id
        return mat

    base_rgba = (
        (color_override[0], color_override[1], color_override[2], 1.0)
        if color_override
        else hex_to_linear_rgba(mat_spec.get("albedo_hex", "#808080"))
    )
    roughness_val = float(mat_spec.get("roughness", 0.45))

    set_bsdf_input(bsdf, ["Base Color"], base_rgba)
    set_bsdf_input(bsdf, ["Roughness"], roughness_val)

    if mat_id == "lift_chequered_steel":
        set_bsdf_input(bsdf, ["Metallic"], 0.82)
    elif mat_id in ("polished_lobby_marble", "vitrified_corridor_tile"):
        set_bsdf_input(bsdf, ["Coat Weight", "Clearcoat"], 0.68)
        set_bsdf_input(bsdf, ["Coat Roughness", "Clearcoat Roughness"], max(0.03, roughness_val * 0.5))
    elif mat_id == "soapy_carwash_epoxy":
        set_bsdf_input(bsdf, ["Coat Weight", "Clearcoat"], 0.96)
        set_bsdf_input(bsdf, ["Coat Roughness", "Clearcoat Roughness"], 0.02)
        set_bsdf_input(bsdf, ["Specular IOR Level", "Specular"], 0.78)

    tex_dir = MATERIALS_PBR_ROOT / mat_id
    albedo_path = tex_dir / "albedo.png"
    rough_path = tex_dir / "roughness.png"
    normal_path = tex_dir / "normal.png"

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-740, 0)
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.location = (-540, 0)
    mapping.inputs["Scale"].default_value = (uv_scale[0], uv_scale[1], 1.0)
    nt.links.new(tc.outputs["UV"], mapping.inputs["Vector"])

    if not color_override:
        img_alb = _load_image_cached(albedo_path, "sRGB")
        if img_alb is not None:
            tex_alb = nt.nodes.new("ShaderNodeTexImage")
            tex_alb.location = (-260, 220)
            tex_alb.image = img_alb
            nt.links.new(mapping.outputs["Vector"], tex_alb.inputs["Vector"])
            nt.links.new(tex_alb.outputs["Color"], bsdf.inputs["Base Color"])

    img_rgh = _load_image_cached(rough_path, "Non-Color")
    if img_rgh is not None:
        tex_rgh = nt.nodes.new("ShaderNodeTexImage")
        tex_rgh.location = (-260, -40)
        tex_rgh.image = img_rgh
        nt.links.new(mapping.outputs["Vector"], tex_rgh.inputs["Vector"])
        nt.links.new(tex_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    img_nrm = _load_image_cached(normal_path, "Non-Color")
    if img_nrm is not None:
        tex_nrm = nt.nodes.new("ShaderNodeTexImage")
        tex_nrm.location = (-260, -320)
        tex_nrm.image = img_nrm
        nrm_map = nt.nodes.new("ShaderNodeNormalMap")
        nrm_map.location = (0, -320)
        nrm_map.inputs["Strength"].default_value = min(1.6, max(0.2, float(mat_spec.get("bump_mm", 1.0)) * 0.16))
        nt.links.new(mapping.outputs["Vector"], tex_nrm.inputs["Vector"])
        nt.links.new(tex_nrm.outputs["Color"], nrm_map.inputs["Color"])
        nt.links.new(nrm_map.outputs["Normal"], bsdf.inputs["Normal"])

    mat["deccan_floor_material"] = mat_id
    return mat


def make_glass_material(name: str = "Deccan_Frameless_Glass_IOR152") -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name=name)
    nt = ensure_node_tree(mat)
    assert nt is not None
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_bsdf_input(bsdf, ["Base Color"], (0.82, 0.94, 0.98, 1.0))
    set_bsdf_input(bsdf, ["Roughness"], 0.03)
    set_bsdf_input(bsdf, ["IOR"], 1.52)
    set_bsdf_input(bsdf, ["Transmission Weight", "Transmission"], 0.92)
    set_bsdf_input(bsdf, ["Alpha"], 0.28)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_emissive_material(name: str, rgb: tuple[float, float, float], strength: float) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name=name)
    nt = ensure_node_tree(mat)
    assert nt is not None
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_bsdf_input(bsdf, ["Base Color"], (*rgb, 1.0))
    set_bsdf_input(bsdf, ["Emission Color", "Emission"], (*rgb, 1.0))
    set_bsdf_input(bsdf, ["Emission Strength"], strength)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_car_paint_material(name: str, rgb: list[float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = ensure_node_tree(mat)
    if nt is not None:
        bsdf = nt.nodes.get("Principled BSDF")
        if bsdf is not None:
            set_bsdf_input(bsdf, ["Base Color"], (rgb[0], rgb[1], rgb[2], 1.0))
            set_bsdf_input(bsdf, ["Metallic"], 0.45)
            set_bsdf_input(bsdf, ["Roughness"], 0.18)
            set_bsdf_input(bsdf, ["Coat Weight", "Clearcoat"], 1.0)
            set_bsdf_input(bsdf, ["Coat Roughness", "Clearcoat Roughness"], 0.04)
    return mat


def enhance_imported_materials(asset_id: str, objs: list[bpy.types.Object]) -> None:
    glass_mat = make_glass_material()
    led_mat = make_emissive_material("Deccan_LED_Tube_Emissive", (0.94, 0.97, 1.0), 10.0)
    headlight_mat = make_emissive_material("Deccan_Headlight_LED", (1.0, 0.98, 0.92), 18.0)

    for obj in objs:
        if obj.type != "MESH":
            continue
        lname = obj.name.lower()
        if asset_id == "lobby_glass_entrance" and ("glass" in lname or "leaf" in lname):
            if obj.data.materials:
                obj.data.materials[0] = glass_mat
            else:
                obj.data.materials.append(glass_mat)
            continue

        for slot_idx, slot in enumerate(obj.material_slots):
            mat = slot.material
            if mat is None:
                continue
            mname = mat.name.lower()
            if "glass" in mname or "windshield" in mname or "window" in mname:
                obj.data.materials[slot_idx] = glass_mat
            elif "led" in mname or "lamp" in mname or "tube" in mname or "emissive" in mname:
                obj.data.materials[slot_idx] = led_mat
            elif "headlight" in mname:
                obj.data.materials[slot_idx] = headlight_mat


# =============================================================================
# MASTER ASSET CACHE (IMPORT EACH OF 75 ASSETS ONCE -> 1x VRAM INSTANCING!)
# =============================================================================
def _import_obj_blender5(obj_path: Path) -> list[bpy.types.Object]:
    """Import Z-up +X-forward OBJ using Blender 4.x/5.x wm.obj_import."""
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(
        filepath=str(obj_path),
        forward_axis="Y",
        up_axis="Z",
        use_split_objects=True,
        use_split_groups=True,
    )
    return [o for o in bpy.data.objects if o not in before]


def _build_procedural_fallback_master(
    asset_id: str,
    spec: dict[str, Any],
    semantic_rgb: list[int] | None,
    master_col: bpy.types.Collection,
) -> list[bpy.types.Object]:
    lx, wy, hz = spec.get("dims_m", [1.0, 1.0, 1.0])
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, max(0.01, hz) * 0.5))
    obj = bpy.context.active_object
    obj.name = f"Master_{asset_id}_body"
    obj.scale = (max(0.02, lx), max(0.02, wy), max(0.008, hz))
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    master_col.objects.link(obj)

    mat = bpy.data.materials.new(name=f"Fallback_{asset_id}")
    nt = ensure_node_tree(mat)
    if nt is not None:
        bsdf = nt.nodes.get("Principled BSDF")
        if bsdf is not None:
            rgb = [c / 255.0 for c in (semantic_rgb or [160, 165, 172])]
            set_bsdf_input(bsdf, ["Base Color"], (rgb[0], rgb[1], rgb[2], 1.0))
            set_bsdf_input(bsdf, ["Roughness"], 0.48)
    obj.data.materials.append(mat)
    objs = [obj]

    for part in spec.get("movable_parts", []):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, max(0.05, hz) * 0.5))
        p_obj = bpy.context.active_object
        p_obj.name = f"Master_{asset_id}_{part}"
        p_obj.scale = (max(0.05, lx * 0.25), max(0.05, wy * 0.45), max(0.05, hz * 0.55))
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        for col in list(p_obj.users_collection):
            col.objects.unlink(p_obj)
        master_col.objects.link(p_obj)
        p_obj.data.materials.append(mat)
        objs.append(p_obj)

    return objs


class MasterAssetCache:
    """Loads each unique Smart Asset OBJ ONCE into hidden MasterAssets for 1x VRAM instancing."""

    def __init__(self, asset_specs: dict[str, tuple[str, dict[str, Any]]], v5_catalog: dict[str, Any]) -> None:
        self.asset_specs = asset_specs
        self.sem_by_id = {int(c["id"]): c for c in v5_catalog["semantic_classes"]}
        self.master_root = get_or_create_collection("MasterAssets")
        self.master_root.hide_viewport = True
        self.master_root.hide_render = True
        self.cache: dict[str, list[bpy.types.Object]] = {}
        self.imported_count = 0
        self.fallback_count = 0

    def get_master(self, asset_id: str, category_hint: str | None = None) -> tuple[list[bpy.types.Object], dict[str, Any]]:
        cat, spec = self.asset_specs.get(
            asset_id,
            (category_hint or "props_society", {"dims_m": [1.0, 1.0, 1.0], "semantic_id": -1}),
        )
        if asset_id in self.cache:
            return self.cache[asset_id], spec

        sub_col = get_or_create_collection(f"Master_{asset_id}", self.master_root)
        sub_col.hide_viewport = True
        sub_col.hide_render = True

        obj_path = ASSETS_ROOT / cat / asset_id / "visual.obj"
        if obj_path.exists():
            objs = _import_obj_blender5(obj_path)
            for o in objs:
                for col in list(o.users_collection):
                    col.objects.unlink(o)
                sub_col.objects.link(o)
            enhance_imported_materials(asset_id, objs)
            self.imported_count += 1
        else:
            sem_rgb = self.sem_by_id.get(int(spec.get("semantic_id", -1)), {}).get("rgb")
            objs = _build_procedural_fallback_master(asset_id, spec, sem_rgb, sub_col)
            self.fallback_count += 1

        self.cache[asset_id] = objs
        return objs, spec


# =============================================================================
# ARTICULATION, LINKED INSTANCING & BASEMENT PILLAR SEMANTIC SEPARATION
# =============================================================================
def apply_part_state(part_obj: bpy.types.Object, state: dict[str, Any]) -> None:
    if "open_deg" in state:
        ang = math.radians(float(state["open_deg"]))
        part_obj.rotation_euler = Euler((0.0, -ang, 0.0), "XYZ")
        if abs(ang) > 0.05:
            part_obj.location.z += 0.18 * math.sin(ang)
            part_obj.location.x -= 0.12 * math.sin(ang)
    if "hinge_deg" in state:
        part_obj.rotation_euler = Euler((0.0, 0.0, math.radians(float(state["hinge_deg"]))), "XYZ")
    if "slide_y" in state:
        part_obj.location.y += float(state["slide_y"])
    if "lift_deg" in state:
        part_obj.rotation_euler = Euler((0.0, -math.radians(float(state["lift_deg"])), 0.0), "XYZ")
    if "raise_deg" in state:
        part_obj.rotation_euler = Euler((0.0, -math.radians(float(state["raise_deg"])), 0.0), "XYZ")


def place_linked_instance(
    cache: MasterAssetCache,
    inst: dict[str, Any],
    zone_col: bpy.types.Collection,
) -> bpy.types.Object:
    asset_id = inst["asset_id"]
    category = inst.get("category")
    master_objs, spec = cache.get_master(asset_id, category)
    sem_id = int(spec.get("semantic_id", -1))
    pass_idx = (sem_id + 1) if sem_id >= 0 else 0

    root = bpy.data.objects.new(inst["name"], None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.25
    pos = inst.get("pos", [0.0, 0.0, 0.0])
    yaw = float(inst.get("yaw", 0.0))
    scale = inst.get("scale", [1.0, 1.0, 1.0])
    root.location = Vector((pos[0], pos[1], pos[2]))
    root.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")
    root.scale = Vector((scale[0], scale[1], scale[2]))
    zone_col.objects.link(root)

    root["deccan_asset_id"] = asset_id
    root["deccan_category"] = category or ""
    root["deccan_zone_id"] = inst.get("zone_id", "")
    root["deccan_semantic_id"] = sem_id
    root["deccan_base_pos"] = [float(pos[0]), float(pos[1]), float(pos[2])]
    root["deccan_base_yaw"] = yaw
    root["deccan_dims_m"] = [float(d) for d in spec.get("dims_m", [1.0, 1.0, 1.0])]
    if "randomize" in inst:
        root["deccan_randomize_json"] = json.dumps(inst["randomize"])
    if "part_states" in inst:
        root["deccan_part_states_json"] = json.dumps(inst["part_states"])

    part_states = inst.get("part_states", {})
    paint_rgb = inst.get("paint_rgb")
    paint_mat = make_car_paint_material(f"Paint_{inst['name']}", paint_rgb) if paint_rgb else None

    for idx, m_obj in enumerate(master_objs):
        dup = m_obj.copy()
        dup.data = m_obj.data  # Linked Object Data -> 1x mesh VRAM!
        dup.name = f"{inst['name']}__{m_obj.name.split('Master_')[-1]}_{idx}"
        dup.parent = root
        dup.pass_index = pass_idx
        dup["deccan_semantic_id"] = sem_id
        dup["deccan_asset_id"] = asset_id
        dup["deccan_zone_id"] = inst.get("zone_id", "")
        dup["deccan_instance_name"] = inst["name"]
        zone_col.objects.link(dup)

        if paint_mat is not None and dup.type == "MESH":
            low = m_obj.name.lower()
            if not any(k in low for k in ("wheel", "tire", "glass", "window", "headlight", "tail")):
                if len(dup.material_slots) > 0:
                    dup.material_slots[0].link = "OBJECT"
                    dup.material_slots[0].material = paint_mat
                else:
                    dup.data.materials.append(paint_mat)

        low_name = m_obj.name.lower()
        for part_key, p_state in part_states.items():
            if part_key.lower() in low_name:
                dup["deccan_movable_part"] = part_key
                dup["deccan_part_base_loc"] = list(dup.location)
                dup["deccan_part_base_rot"] = list(dup.rotation_euler)
                apply_part_state(dup, p_state)
                break

    # Attach dual LED headlight spotlights to vehicles with headlights_on
    if inst.get("headlights_on"):
        dims = spec.get("dims_m", [4.35, 1.82, 1.66])
        for side_y in (-dims[1] * 0.34, dims[1] * 0.34):
            ldata = bpy.data.lights.new(name=f"{inst['name']}_HL_{'L' if side_y > 0 else 'R'}", type="SPOT")
            ldata.energy = 420.0
            ldata.color = (0.96, 0.98, 1.0)
            ldata.spot_size = math.radians(50.0)
            ldata.spot_blend = 0.35
            lobj = bpy.data.objects.new(ldata.name, ldata)
            lobj.parent = root
            lobj.location = Vector((dims[0] * 0.49, side_y, 0.68))
            lobj.rotation_euler = Euler((0.0, math.radians(84.0), 0.0), "XYZ")
            lobj["deccan_light_role"] = "suv_highbeam"
            zone_col.objects.link(lobj)

    return root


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
# FLOORS, ENCLOSURES, LIGHTS & HYDBOT STEREO RIG
# =============================================================================
def build_floors_and_enclosures(
    layout: dict[str, Any],
    v5_catalog: dict[str, Any],
    zone_cols: dict[str, bpy.types.Collection],
    default_col: bpy.types.Collection,
) -> None:
    floor_mats = v5_catalog["flooring_materials"]

    for fz in layout.get("floor_zones", []):
        cx, cy, cz = fz["center"]
        sx, sy, sz = fz["size"]
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, cz - sz * 0.5))
        obj = bpy.context.active_object
        obj.name = fz["id"]
        obj.scale = (sx, sy, sz)
        if "pitch_rad" in fz:
            obj.rotation_euler = Euler((0.0, float(fz["pitch_rad"]), 0.0), "XYZ")
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

        tcol = zone_cols.get(fz.get("zone_id", ""), default_col)
        for col in list(obj.users_collection):
            col.objects.unlink(obj)
        tcol.objects.link(obj)

        mat_id = fz["material"]
        uv_scale = tuple(fz.get("uv_scale", [1.0, 1.0]))
        mat = build_pbr_floor_material(
            mat_id,
            floor_mats.get(mat_id, {}),
            uv_scale=(float(uv_scale[0]), float(uv_scale[1])),
            color_override=fz.get("color_override"),
        )
        obj.data.materials.append(mat)

        sem_id = int(fz.get("semantic_id", -1))
        obj.pass_index = (sem_id + 1) if sem_id >= 0 else 0
        obj["deccan_semantic_id"] = sem_id
        obj["deccan_floor_zone"] = True
        obj["deccan_floor_material"] = mat_id
        obj["deccan_instance_name"] = fz["id"]

    for surf in layout.get("enclosure_surfaces", []):
        cx, cy, cz = surf["center"]
        sx, sy, sz = surf["size"]
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, cz))
        obj = bpy.context.active_object
        obj.name = surf["id"]
        obj.scale = (sx, sy, sz)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

        tcol = zone_cols.get(surf.get("zone_id", ""), default_col)
        for col in list(obj.users_collection):
            col.objects.unlink(obj)
        tcol.objects.link(obj)

        mat = bpy.data.materials.new(name=f"Wall_{surf['id']}")
        nt = ensure_node_tree(mat)
        if nt is not None:
            bsdf = nt.nodes.get("Principled BSDF")
            c = surf.get("color", [0.84, 0.82, 0.78])
            if bsdf is not None:
                set_bsdf_input(bsdf, ["Base Color"], (c[0], c[1], c[2], 1.0))
                set_bsdf_input(bsdf, ["Roughness"], 0.74)
        obj.data.materials.append(mat)
        obj.pass_index = 0
        obj["deccan_semantic_id"] = -1


def build_world_lights(layout: dict[str, Any], lights_col: bpy.types.Collection) -> None:
    led_emissive = make_emissive_material("Deccan_Ceiling_LED_Panel", (0.96, 0.98, 1.0), 12.0)

    for lt in layout.get("lights", []):
        ltype = lt.get("type", "AREA")
        ldata = bpy.data.lights.new(name=lt["id"], type=ltype)
        energy = float(lt.get("energy_w", 60.0))
        ldata.energy = energy
        c = lt.get("color", [1.0, 0.98, 0.94])
        ldata.color = (c[0], c[1], c[2])

        if ltype == "AREA":
            sz = lt.get("size", [1.2, 0.25])
            ldata.shape = "RECTANGLE"
            ldata.size = float(sz[0])
            ldata.size_y = float(sz[1])

        lobj = bpy.data.objects.new(lt["id"], ldata)
        pos = lt["pos"]
        lobj.location = Vector((pos[0], pos[1], pos[2]))
        lobj["deccan_light_role"] = lt.get("role", "")
        lobj["deccan_base_energy"] = energy

        if ltype == "SUN":
            lobj.rotation_euler = Euler((math.radians(14.0), math.radians(10.0), math.radians(38.0)), "XYZ")
        elif lt["id"] == "ramp_daylight_blast":
            lobj.rotation_euler = Euler((0.0, math.radians(-78.0), 0.0), "XYZ")
        lights_col.objects.link(lobj)

        # Emissive ceiling batten fixture for interior AREA tube lights
        if ltype == "AREA" and lt.get("role") in ("basement_tube", "corridor_tube"):
            sz = lt.get("size", [1.2, 0.25])
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(pos[0], pos[1], pos[2] + 0.02))
            fixture = bpy.context.active_object
            fixture.name = f"{lt['id']}_fixture"
            fixture.scale = (float(sz[0]), float(sz[1]), 0.03)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            for col in list(fixture.users_collection):
                col.objects.unlink(fixture)
            lights_col.objects.link(fixture)
            fixture.data.materials.append(led_emissive)
            fixture.pass_index = 0


def build_hydbot_camera_rig(
    scene: bpy.types.Scene,
    layout: dict[str, Any],
    rig_col: bpy.types.Collection,
) -> None:
    spawn = layout["robot_spawn"]
    cam_spec = layout["robot_camera_spec"]
    cam_h = float(cam_spec.get("camera_height_m", 0.88))
    hfov_deg = float(cam_spec.get("hfov_deg", 110.0))
    pitch_down_deg = float(cam_spec.get("pitch_down_deg", 8.0))

    cam_data = bpy.data.cameras.new("HydBot_Stereo_Cam")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.angle_x = math.radians(hfov_deg)
    cam_data.clip_start = 0.05
    cam_data.clip_end = 160.0

    cam_obj = bpy.data.objects.new("HydBot_Stereo_Cam", cam_data)
    cam_obj.location = Vector((
        spawn["x"] + 0.32 * math.cos(spawn["yaw"]),
        spawn["y"] + 0.32 * math.sin(spawn["yaw"]),
        spawn["z"] + cam_h,
    ))
    cam_obj.rotation_euler = Euler(
        (math.radians(90.0 - pitch_down_deg), 0.0, float(spawn["yaw"]) - math.pi * 0.5),
        "XYZ",
    )
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    # Dual Robot LED Headlights parented to camera rig (for Night Patrol & DG Blackout!)
    for idx, side_x in enumerate((-0.14, 0.14)):
        ld = bpy.data.lights.new(f"HydBot_LED_{idx}", type="SPOT")
        ld.energy = 0.0
        ld.color = (0.94, 0.97, 1.0)
        ld.spot_size = math.radians(84.0)
        ld.spot_blend = 0.65
        lo = bpy.data.objects.new(ld.name, ld)
        lo.parent = cam_obj
        lo.location = Vector((side_x, -0.10, 0.0))
        lo.rotation_euler = Euler((math.radians(7.0), 0.0, 0.0), "XYZ")
        lo["deccan_light_role"] = "robot_led"
        rig_col.objects.link(lo)

    # Optional HydBot-4W body mesh for viewport inspection (hidden during ego renders)
    hydbot_obj = ROOT / "exports" / "assets" / "meshes" / "hydbot_4w_body.obj"
    if hydbot_obj.exists():
        objs = _import_obj_blender5(hydbot_obj)
        hero_root = bpy.data.objects.new("HydBot_4W_Hero", None)
        hero_root.location = Vector((spawn["x"], spawn["y"], spawn["z"]))
        hero_root.rotation_euler = Euler((0.0, 0.0, float(spawn["yaw"])), "XYZ")
        rig_col.objects.link(hero_root)
        for o in objs:
            for col in list(o.users_collection):
                col.objects.unlink(o)
            rig_col.objects.link(o)
            o.parent = hero_root
            o.pass_index = 0
            o.hide_render = True


# =============================================================================
# MAIN BUILDER
# =============================================================================
def build_stitched_v5_blend(args: argparse.Namespace) -> Path:
    with open(args.v2_catalog, "r", encoding="utf-8") as f:
        v2_catalog = json.load(f)
    with open(args.v5_catalog, "r", encoding="utf-8") as f:
        v5_catalog = json.load(f)
    with open(args.layout, "r", encoding="utf-8") as f:
        layout = json.load(f)

    clear_scene()
    scene = bpy.context.scene
    scene.name = "DeccanHeights_v5_Stitched"
    scene["deccan_world_id"] = layout.get("world_id", "deccan_heights_v5_stitched")
    scene["deccan_layout_path"] = str(Path(args.layout).resolve())
    scene["deccan_v5_catalog_path"] = str(Path(args.v5_catalog).resolve())

    res = layout["robot_camera_spec"].get("render_resolution", [640, 360])
    configure_render_rtx3050_v5(scene, args.engine, args.samples, (int(res[0]), int(res[1])))

    # Per-zone Blender collections
    zone_col_names = {
        "zone_1_gate_retail": "Zone_1_Gate_Retail",
        "zone_2_driveway_owc": "Zone_2_Driveway_OWC",
        "zone_3_podium_kids_park": "Zone_3_Podium_Kids_Park",
        "zone_4_clubhouse_stairs": "Zone_4_Clubhouse_Stairs",
        "zone_5_double_basement": "Zone_5_Double_Basement",
        "zone_6_tower_lift_f12": "Zone_6_Tower_Lift_F12",
    }
    zone_cols = {zid: get_or_create_collection(cname) for zid, cname in zone_col_names.items()}
    default_col = get_or_create_collection("WorldMisc")
    lights_col = get_or_create_collection("WorldLights")
    rig_col = get_or_create_collection("HydBotRig")

    build_floors_and_enclosures(layout, v5_catalog, zone_cols, default_col)
    build_world_lights(layout, lights_col)

    asset_specs = load_merged_asset_specs(v2_catalog, v5_catalog)
    cache = MasterAssetCache(asset_specs, v5_catalog)
    for inst in layout.get("instances", []):
        zcol = zone_cols.get(inst.get("zone_id", ""), default_col)
        place_linked_instance(cache, inst, zcol)

    separate_basement_bay_pillars()
    build_hydbot_camera_rig(scene, layout, rig_col)

    # Apply initial lighting regime cleanly via weather_dust_lighting engine
    apply_lighting_regime(scene, args.regime, v5_catalog, HDRI_ROOT, zone_id="zone_1_gate_retail")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path))

    print(
        f"[Built v5] {out_path} | {len(layout['instances'])} instances | "
        f"{len(cache.cache)} unique Smart Assets ({cache.imported_count} OBJ, {cache.fallback_count} fallback) | "
        f"{len(bpy.data.meshes)} shared mesh datablocks | {len(bpy.data.objects)} scene objects"
    )
    return out_path


def main() -> None:
    args = parse_args()
    build_stitched_v5_blend(args)


if __name__ == "__main__":
    main()
