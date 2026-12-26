#!/usr/bin/env python3
"""
Blender 4.x Modular 3-Arena Builder for DeccanHeights_Sim (v4 Modular).

Builds 4 GB RTX 3050 VRAM-budgeted .blend scenes for all 3 focused Training Arenas:
  - arena_1_lift_f12
  - arena_2_basement_ramp
  - arena_3_gate_podium_lobby

Usage:
  blender --background --python blender_sim/build_arenas_blender.py -- --arena all
  blender --background --python blender_sim/build_arenas_blender.py -- --arena arena_1_lift_f12 --engine CYCLES
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import bpy
from mathutils import Euler, Vector

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG = ROOT / "config" / "indian_society_v2_catalog.json"
DEFAULT_LAYOUTS = ROOT / "assets_library" / "arenas" / "arena_layouts.json"
ASSETS_ROOT = ROOT / "assets_library"
MATERIALS_PBR_ROOT = ASSETS_ROOT / "materials_pbr_1k"
HDRI_ROOT = MATERIALS_PBR_ROOT / "hdri"
OUTPUT_DIR = ASSETS_ROOT / "arenas"


# =============================================================================
# CLI PARSING (handles Blender's `--` argument separator)
# =============================================================================
def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="Build DeccanHeights_Sim 3-Arena .blend scenes (Blender 4.x)")
    parser.add_argument(
        "--arena",
        default="all",
        choices=["all", "arena_1_lift_f12", "arena_2_basement_ramp", "arena_3_gate_podium_lobby"],
        help="Target arena to build, or 'all'.",
    )
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG), help="Path to indian_society_v2_catalog.json")
    parser.add_argument("--layouts", default=str(DEFAULT_LAYOUTS), help="Path to arena_layouts.json")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR), help="Directory for output .blend files")
    parser.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"], help="Default render engine")
    parser.add_argument("--samples", type=int, default=32, help="Cycles render samples (RTX 3050 tuned)")
    return parser.parse_args(argv)


# =============================================================================
# BLENDER 4.x SAFE UTILITIES
# =============================================================================
def set_bsdf_input(bsdf: bpy.types.Node, names: list[str], value: Any) -> bool:
    """Safely set Principled BSDF socket across Blender 3.6 / 4.0 / 4.2 / 4.5."""
    for name in names:
        sock = bsdf.inputs.get(name)
        if sock is not None:
            sock.default_value = value
            return True
    return False


def get_eevee_engine_id(scene: bpy.types.Scene) -> str:
    """Resolve BLENDER_EEVEE_NEXT (Blender 4.2+) or fallback to BLENDER_EEVEE."""
    prop = scene.render.bl_rna.properties["engine"]
    valid = {item.identifier for item in prop.enum_items}
    if "BLENDER_EEVEE_NEXT" in valid:
        return "BLENDER_EEVEE_NEXT"
    return "BLENDER_EEVEE"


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


def hex_to_linear_rgba(hex_str: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    h = hex_str.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def srgb_to_lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return (srgb_to_lin(r), srgb_to_lin(g), srgb_to_lin(b), alpha)


def configure_render_rtx3050(scene: bpy.types.Scene, engine: str, samples: int, res: tuple[int, int]) -> None:
    """Configure Cycles GPU (OPTIX/CUDA with safe CPU fallback) & EEVEE Next for 4 GB RTX 3050."""
    scene.render.resolution_x = res[0]
    scene.render.resolution_y = res[1]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    # 4 GB VRAM budget texture simplification
    scene.render.use_simplify = True
    if hasattr(scene.render, "simplify_texture_limit"):
        scene.render.simplify_texture_limit = "1024"
    if hasattr(scene.render, "simplify_texture_limit_render"):
        scene.render.simplify_texture_limit_render = "1024"
    scene.render.simplify_subdivision = 1
    scene.render.simplify_subdivision_render = 1

    # Enable passes required for metric depth & 28-class semantic masks
    vl = scene.view_layers[0]
    vl.use_pass_z = True
    vl.use_pass_mist = True
    if hasattr(vl, "use_pass_object_index"):
        vl.use_pass_object_index = True
    scene.world = scene.world or bpy.data.worlds.new("DeccanWorld")
    if hasattr(scene.world, "mist_settings"):
        scene.world.mist_settings.start = 0.0
        scene.world.mist_settings.depth = 36.0
        scene.world.mist_settings.falloff = "LINEAR"

    # Color management (AgX in Blender 4.x for realistic HDR 100k->150 lux glare handling)
    try:
        scene.view_settings.view_transform = "AgX"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = 0.0

    # Configure EEVEE Next settings safely regardless of active engine
    eevee_id = get_eevee_engine_id(scene)
    if hasattr(scene, "eevee"):
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = max(16, min(samples, 32))
        if hasattr(scene.eevee, "use_raytracing"):
            scene.eevee.use_raytracing = True

    if engine == "EEVEE":
        scene.render.engine = eevee_id
        return

    # Cycles GPU setup (OPTIX -> CUDA -> CPU fallback)
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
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
        print("[RTX3050] No CUDA/OPTIX GPU detected in this headless host; using safe Cycles CPU fallback.")


# =============================================================================
# 1K PBR MATERIALS & SPECIALIZED SHADERS (GLASS, WATER, EMISSIVE, PAINT)
# =============================================================================
def _load_image_cached(path: Path, colorspace: str = "sRGB") -> bpy.types.Image | None:
    if not path.exists():
        return None
    key = str(path.resolve())
    for img in bpy.data.images:
        if img.filepath and Path(bpy.path.abspath(img.filepath)).resolve() == Path(key):
            return img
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
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (520, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (220, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Special case: reflective monsoon water puddle (IOR 1.33, roughness 0.02)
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
        set_bsdf_input(bsdf, ["Coat Weight", "Clearcoat"], 0.65)
        set_bsdf_input(bsdf, ["Coat Roughness", "Clearcoat Roughness"], max(0.03, roughness_val * 0.5))

    tex_dir = MATERIALS_PBR_ROOT / mat_id
    albedo_path = tex_dir / "albedo.png"
    rough_path = tex_dir / "roughness.png"
    normal_path = tex_dir / "normal.png"

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-740, 0)
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.location = (-540, 0)
    mapping.inputs["Scale"].default_value = (uv_scale[0], uv_scale[1], 1.0)
    nt.links.new(tex_coord.outputs["UV"], mapping.inputs["Vector"])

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
        # Insert a Math Multiply node so domain randomizer can modulate wetness smoothly!
        wet_mult = nt.nodes.new("ShaderNodeMath")
        wet_mult.name = "WetnessMultiplier"
        wet_mult.operation = "MULTIPLY"
        wet_mult.use_clamp = True
        wet_mult.inputs[1].default_value = 1.0
        wet_mult.location = (0, -40)
        nt.links.new(tex_rgh.outputs["Color"], wet_mult.inputs[0])
        nt.links.new(wet_mult.outputs["Value"], bsdf.inputs["Roughness"])

    img_nrm = _load_image_cached(normal_path, "Non-Color")
    if img_nrm is not None:
        tex_nrm = nt.nodes.new("ShaderNodeTexImage")
        tex_nrm.location = (-260, -320)
        tex_nrm.image = img_nrm
        nrm_map = nt.nodes.new("ShaderNodeNormalMap")
        nrm_map.location = (0, -320)
        nrm_map.inputs["Strength"].default_value = min(1.5, max(0.2, float(mat_spec.get("bump_mm", 1.0)) * 0.25))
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
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_bsdf_input(bsdf, ["Base Color"], (0.82, 0.94, 0.98, 1.0))
    set_bsdf_input(bsdf, ["Roughness"], 0.03)
    set_bsdf_input(bsdf, ["IOR"], 1.52)
    set_bsdf_input(bsdf, ["Transmission Weight", "Transmission"], 0.92)
    set_bsdf_input(bsdf, ["Alpha"], 0.28)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    if hasattr(mat, "blend_method"):
        try:
            mat.blend_method = "BLEND"
        except Exception:
            pass
    return mat


def make_emissive_material(name: str, rgb: tuple[float, float, float], strength: float) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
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
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf:
        set_bsdf_input(bsdf, ["Base Color"], (rgb[0], rgb[1], rgb[2], 1.0))
        set_bsdf_input(bsdf, ["Metallic"], 0.45)
        set_bsdf_input(bsdf, ["Roughness"], 0.18)
        set_bsdf_input(bsdf, ["Coat Weight", "Clearcoat"], 1.0)
        set_bsdf_input(bsdf, ["Coat Roughness", "Clearcoat Roughness"], 0.04)
    return mat


def enhance_imported_materials(asset_id: str, objs: list[bpy.types.Object]) -> None:
    """Upgrade imported OBJ/MTL materials for glass doors, LEDs, headlights, and car finishes."""
    glass_mat = make_glass_material()
    led_mat = make_emissive_material("Deccan_LED_Tube_Emissive", (0.94, 0.97, 1.0), 10.0)
    headlight_mat = make_emissive_material("Deccan_Headlight_LED", (1.0, 0.98, 0.92), 16.0)

    for obj in objs:
        if obj.type != "MESH":
            continue
        lname = obj.name.lower()
        # Apply transparent glass BSDF (IOR 1.52) on frameless glass door panels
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
# MASTER ASSET CACHE (IMPORT EACH UNIQUE OBJ ONCE -> 1x VRAM INSTANCING!)
# =============================================================================
def _import_obj_blender4(obj_path: Path) -> list[bpy.types.Object]:
    """Import Z-up +X-forward OBJ using Blender 4.x wm.obj_import with zero axis distortion."""
    before = set(bpy.data.objects)
    if hasattr(bpy.ops.wm, "obj_import"):
        bpy.ops.wm.obj_import(
            filepath=str(obj_path),
            forward_axis="Y",
            up_axis="Z",
            use_split_objects=True,
            use_split_groups=True,
        )
    else:
        # Legacy Blender 3.x fallback
        bpy.ops.import_scene.obj(
            filepath=str(obj_path),
            axis_forward="Y",
            axis_up="Z",
            use_split_objects=True,
            use_split_groups=True,
        )
    imported = [o for o in bpy.data.objects if o not in before]
    return imported


def _build_procedural_fallback_master(
    asset_id: str,
    spec: dict[str, Any],
    semantic_rgb: list[int] | None,
    master_col: bpy.types.Collection,
) -> list[bpy.types.Object]:
    """Create a dimensionally exact procedural placeholder mesh if visual.obj is not yet built."""
    lx, wy, hz = spec.get("dims_m", [1.0, 1.0, 1.0])
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, hz * 0.5))
    obj = bpy.context.active_object
    obj.name = f"Master_{asset_id}_body"
    obj.scale = (lx, wy, hz)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    # Link only to master_col
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    master_col.objects.link(obj)

    mat = bpy.data.materials.new(name=f"Fallback_{asset_id}")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        rgb = [(c / 255.0) for c in (semantic_rgb or [160, 165, 172])]
        set_bsdf_input(bsdf, ["Base Color"], (rgb[0], rgb[1], rgb[2], 1.0))
        set_bsdf_input(bsdf, ["Roughness"], 0.48)
    obj.data.materials.append(mat)
    objs = [obj]

    # Add simple movable subparts so articulation logic works even on fallback meshes
    for part in spec.get("movable_parts", []):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, hz * 0.5))
        p_obj = bpy.context.active_object
        p_obj.name = f"Master_{asset_id}_{part}"
        p_obj.scale = (lx * 0.25, wy * 0.5, hz * 0.6)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        for col in list(p_obj.users_collection):
            col.objects.unlink(p_obj)
        master_col.objects.link(p_obj)
        p_obj.data.materials.append(mat)
        objs.append(p_obj)

    return objs


class MasterAssetCache:
    """Loads each unique modular asset OBJ ONCE into hidden MasterAssets for 1x VRAM instancing."""

    def __init__(self, catalog: dict[str, Any]) -> None:
        self.catalog = catalog
        self.asset_specs: dict[str, tuple[str, dict[str, Any]]] = {}
        for cat, items in catalog["modular_assets"].items():
            for item in items:
                self.asset_specs[item["id"]] = (cat, item)

        self.sem_by_id = {c["id"]: c for c in catalog["semantic_classes"]}
        self.master_root = get_or_create_collection("MasterAssets")
        self.master_root.hide_viewport = True
        self.master_root.hide_render = True
        self.cache: dict[str, list[bpy.types.Object]] = {}

    def get_master(self, asset_id: str, category_hint: str | None = None) -> tuple[list[bpy.types.Object], dict[str, Any]]:
        cat, spec = self.asset_specs.get(asset_id, (category_hint or "props_society", {"dims_m": [1, 1, 1], "semantic_id": -1}))
        if asset_id in self.cache:
            return self.cache[asset_id], spec

        sub_col = get_or_create_collection(f"Master_{asset_id}", self.master_root)
        sub_col.hide_viewport = True
        sub_col.hide_render = True

        obj_path = ASSETS_ROOT / cat / asset_id / "visual.obj"
        if obj_path.exists():
            objs = _import_obj_blender4(obj_path)
            for o in objs:
                for col in list(o.users_collection):
                    col.objects.unlink(o)
                sub_col.objects.link(o)
            enhance_imported_materials(asset_id, objs)
            print(f"[MasterCache] Imported 1x OBJ: {obj_path.relative_to(ROOT)} ({len(objs)} part(s))")
        else:
            sem_rgb = self.sem_by_id.get(spec.get("semantic_id", -1), {}).get("rgb")
            objs = _build_procedural_fallback_master(asset_id, spec, sem_rgb, sub_col)
            print(f"[MasterCache] Procedural fallback (visual.obj pending): {cat}/{asset_id}")

        self.cache[asset_id] = objs
        return objs, spec


# =============================================================================
# ARTICULATION & INSTANCE PLACEMENT
# =============================================================================
def apply_part_state(part_obj: bpy.types.Object, part_name: str, state: dict[str, Any], asset_dims: list[float]) -> None:
    """Apply initial mechanical pose to movable subparts (open boot, outward grill, sliding door, boom)."""
    if "open_deg" in state:
        # Rear boot hatch hinges upward near rear roofline (-X)
        ang = math.radians(float(state["open_deg"]))
        part_obj.rotation_euler = Euler((0.0, -ang, 0.0), "XYZ")
        if abs(ang) > 0.05:
            part_obj.location.z += 0.18 * math.sin(ang)
            part_obj.location.x -= 0.12 * math.sin(ang)
    if "hinge_deg" in state:
        # Outward swinging Indian safety grill door pivots around Z
        ang = math.radians(float(state["hinge_deg"]))
        part_obj.rotation_euler = Euler((0.0, 0.0, ang), "XYZ")
    if "slide_y" in state:
        part_obj.location.y += float(state["slide_y"])
    if "lift_deg" in state:
        # Boom gate arm pitches up around Y
        ang = math.radians(float(state["lift_deg"]))
        part_obj.rotation_euler = Euler((0.0, -ang, 0.0), "XYZ")
    if "raise_deg" in state:
        ang = math.radians(float(state["raise_deg"]))
        part_obj.rotation_euler = Euler((0.0, -ang, 0.0), "XYZ")


def place_linked_instance(
    cache: MasterAssetCache,
    inst: dict[str, Any],
    arena_col: bpy.types.Collection,
) -> bpy.types.Object:
    """Place an instance using Linked Object Data (1x mesh VRAM) with per-instance material & pose overrides."""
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
    arena_col.objects.link(root)

    # Store metadata for render_synthetic_dataset.py domain randomizer
    root["deccan_asset_id"] = asset_id
    root["deccan_category"] = category or ""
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
        dup.data = m_obj.data  # Linked Object Data -> ZERO VRAM duplication!
        dup.name = f"{inst['name']}__{m_obj.name.split('Master_')[-1]}_{idx}"
        dup.parent = root
        dup.pass_index = pass_idx
        dup["deccan_semantic_id"] = sem_id
        dup["deccan_asset_id"] = asset_id
        dup["deccan_instance_name"] = inst["name"]
        arena_col.objects.link(dup)

        # Object-level car paint override (preserves shared mesh datablock!)
        if paint_mat is not None and dup.type == "MESH":
            low = m_obj.name.lower()
            if not any(k in low for k in ("wheel", "tire", "glass", "window", "headlight", "tail")):
                if len(dup.material_slots) > 0:
                    dup.material_slots[0].link = "OBJECT"
                    dup.material_slots[0].material = paint_mat
                else:
                    dup.data.materials.append(paint_mat)

        # Match movable parts by suffix or substring
        low_name = m_obj.name.lower()
        for part_key, p_state in part_states.items():
            if part_key.lower() in low_name:
                dup["deccan_movable_part"] = part_key
                dup["deccan_part_base_loc"] = list(dup.location)
                dup["deccan_part_base_rot"] = list(dup.rotation_euler)
                apply_part_state(dup, part_key, p_state, spec.get("dims_m", [1.0, 1.0, 1.0]))
                break

    # Add live LED headlight cones when headlights_on == True (HDR glare test in B1!)
    if inst.get("headlights_on"):
        dims = spec.get("dims_m", [4.3, 1.8, 1.6])
        for side_y in (-dims[1] * 0.34, dims[1] * 0.34):
            ldata = bpy.data.lights.new(name=f"{inst['name']}_HL_{'L' if side_y > 0 else 'R'}", type="SPOT")
            ldata.energy = 420.0
            ldata.color = (0.96, 0.98, 1.0)
            ldata.spot_size = math.radians(52.0)
            ldata.spot_blend = 0.35
            lobj = bpy.data.objects.new(ldata.name, ldata)
            lobj.parent = root
            lobj.location = Vector((dims[0] * 0.49, side_y, 0.68))
            # Spot points -Z by default; rotate +90 deg around Y to aim along +X
            lobj.rotation_euler = Euler((0.0, math.radians(84.0), 0.0), "XYZ")
            arena_col.objects.link(lobj)

    return root


# =============================================================================
# FLOORS, ENCLOSURES, LIGHTS, HDRI WORLD & HYDBOT CAMERA RIG
# =============================================================================
def build_floors_and_enclosures(
    arena_cfg: dict[str, Any],
    catalog: dict[str, Any],
    arena_col: bpy.types.Collection,
) -> None:
    floor_mats = catalog["flooring_materials"]

    for fz in arena_cfg.get("floor_zones", []):
        cx, cy, cz = fz["center"]
        sx, sy, sz = fz["size"]
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, cz - sz * 0.5))
        obj = bpy.context.active_object
        obj.name = fz["id"]
        obj.scale = (sx, sy, sz)
        if "pitch_rad" in fz:
            obj.rotation_euler = Euler((0.0, float(fz["pitch_rad"]), 0.0), "XYZ")
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

        for col in list(obj.users_collection):
            col.objects.unlink(obj)
        arena_col.objects.link(obj)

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

    for surf in arena_cfg.get("enclosure_surfaces", []):
        cx, cy, cz = surf["center"]
        sx, sy, sz = surf["size"]
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, cz))
        obj = bpy.context.active_object
        obj.name = surf["id"]
        obj.scale = (sx, sy, sz)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        for col in list(obj.users_collection):
            col.objects.unlink(obj)
        arena_col.objects.link(obj)

        mat = bpy.data.materials.new(name=f"Wall_{surf['id']}")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        c = surf.get("color", [0.85, 0.84, 0.80])
        if bsdf:
            set_bsdf_input(bsdf, ["Base Color"], (c[0], c[1], c[2], 1.0))
            set_bsdf_input(bsdf, ["Roughness"], 0.72)
        obj.data.materials.append(mat)
        obj.pass_index = 0
        obj["deccan_semantic_id"] = -1


def build_lights_and_world(
    scene: bpy.types.Scene,
    arena_cfg: dict[str, Any],
    catalog: dict[str, Any],
    lights_col: bpy.types.Collection,
) -> None:
    preset = arena_cfg.get("default_lighting", "hyderabad_noon")
    hdri_spec = catalog["hdri_presets"].get(preset, catalog["hdri_presets"]["hyderabad_noon"])

    world = scene.world or bpy.data.worlds.new("DeccanWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    hdr_path = HDRI_ROOT / f"{preset}.hdr"
    if hdr_path.exists():
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(hdr_path), check_existing=True)
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 0.25 if preset == "night_patrol" else 1.0
        print(f"[World] Loaded HDRI preset: {hdr_path.relative_to(ROOT)}")
    else:
        sky = nt.nodes.new("ShaderNodeTexSky")
        try:
            sky.sky_type = "NISHITA"
            sky.sun_elevation = math.radians(max(2.0, float(hdri_spec.get("elevation_deg", 60.0))))
            sky.sun_rotation = math.radians(125.0)
            sky.air_density = 1.4
            sky.dust_density = 1.6  # Authentic Hyderabad dry-air dust scattering
        except Exception:
            pass
        nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 0.08 if preset == "night_patrol" else 0.75

    led_emissive = make_emissive_material("Deccan_Ceiling_LED_Panel", (0.96, 0.98, 1.0), 14.0)

    for lt in arena_cfg.get("lights", []):
        ltype = lt.get("type", "AREA")
        ldata = bpy.data.lights.new(name=lt["id"], type=ltype)
        ldata.energy = float(lt.get("energy_w", 60.0))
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
        if ltype == "SUN":
            lobj.rotation_euler = Euler((math.radians(22.0), math.radians(18.0), math.radians(40.0)), "XYZ")
        elif lt["id"] == "ramp_daylight_blast":
            # Aim sunlight horizontally into the East ramp tunnel portal (-X)
            lobj.rotation_euler = Euler((0.0, math.radians(-78.0), 0.0), "XYZ")
        lights_col.objects.link(lobj)

        # Add a thin visible emissive LED batten housing for interior ceiling AREA lights
        if ltype == "AREA" and lt["id"] != "ramp_daylight_blast":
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


def build_hydbot_and_camera_rig(
    scene: bpy.types.Scene,
    arena_cfg: dict[str, Any],
    cam_spec: dict[str, Any],
    rig_col: bpy.types.Collection,
) -> None:
    """Create HydBot-4W Stereo Camera (z=0.88m, 110deg HFOV) + LED headlights + optional visual chassis."""
    spawn = arena_cfg["robot_spawn"]
    cam_h = float(cam_spec.get("camera_height_m", 0.88))
    hfov_deg = float(cam_spec.get("hfov_deg", 110.0))
    pitch_down_deg = float(cam_spec.get("pitch_down_deg", 8.0))

    cam_data = bpy.data.cameras.new("HydBot_Stereo_Cam")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.angle_x = math.radians(hfov_deg)
    cam_data.clip_start = 0.05
    cam_data.clip_end = 120.0

    cam_obj = bpy.data.objects.new("HydBot_Stereo_Cam", cam_data)
    cam_obj.location = Vector((spawn["x"] + 0.32 * math.cos(spawn["yaw"]), spawn["y"] + 0.32 * math.sin(spawn["yaw"]), spawn["z"] + cam_h))
    # Blender camera looks along local -Z with +Y up.
    # For facing +X (yaw=0) with slight downward pitch: rot_x = 90 - pitch_down, rot_z = yaw - 90
    cam_obj.rotation_euler = Euler(
        (math.radians(90.0 - pitch_down_deg), 0.0, float(spawn["yaw"]) - math.pi * 0.5),
        "XYZ",
    )
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    # Dual Robot LED Headlights parented to camera rig (activated in Night Patrol / B1 Blackout!)
    for idx, side_x in enumerate((-0.14, 0.14)):
        ld = bpy.data.lights.new(f"HydBot_LED_{idx}", type="SPOT")
        ld.energy = 0.0  # Enabled dynamically by dataset renderer in dark/blackout presets
        ld.color = (0.94, 0.97, 1.0)
        ld.spot_size = math.radians(78.0)
        ld.spot_blend = 0.45
        lo = bpy.data.objects.new(ld.name, ld)
        lo.parent = cam_obj
        lo.location = Vector((side_x, -0.10, 0.0))
        lo.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
        rig_col.objects.link(lo)

    # Also import HydBot-4W body mesh for third-person / inspection views (hidden from ego POV renders)
    hydbot_obj_path = ROOT / "exports" / "assets" / "meshes" / "hydbot_4w_body.obj"
    if hydbot_obj_path.exists():
        objs = _import_obj_blender4(hydbot_obj_path)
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
            o.hide_render = True  # Keep ego camera unobstructed during dataset rendering


# =============================================================================
# MAIN ARENA BUILDER
# =============================================================================
def build_arena_blend(
    arena_name: str,
    catalog: dict[str, Any],
    layouts: dict[str, Any],
    out_dir: Path,
    engine: str,
    samples: int,
) -> Path:
    arena_cfg = layouts["arenas"][arena_name]
    cam_spec = layouts["robot_camera_spec"]

    clear_scene()
    scene = bpy.context.scene
    scene.name = arena_name
    scene["deccan_arena_id"] = arena_name
    scene["deccan_arena_title"] = arena_cfg["title"]
    scene["deccan_layouts_path"] = str(DEFAULT_LAYOUTS)
    scene["deccan_catalog_path"] = str(DEFAULT_CATALOG)

    res = tuple(cam_spec.get("render_resolution", [640, 360]))
    configure_render_rtx3050(scene, engine, samples, (int(res[0]), int(res[1])))

    arena_col = get_or_create_collection(f"Arena_{arena_name}")
    lights_col = get_or_create_collection("ArenaLights")
    rig_col = get_or_create_collection("HydBotRig")

    build_floors_and_enclosures(arena_cfg, catalog, arena_col)
    build_lights_and_world(scene, arena_cfg, catalog, lights_col)

    cache = MasterAssetCache(catalog)
    for inst in arena_cfg.get("instances", []):
        place_linked_instance(cache, inst, arena_col)

    build_hydbot_and_camera_rig(scene, arena_cfg, cam_spec, rig_col)

    out_dir.mkdir(parents=True, exist_ok=True)
    blend_path = out_dir / f"{arena_name}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    unique_meshes = len(bpy.data.meshes)
    total_objs = len(bpy.data.objects)
    print(
        f"[Built] {blend_path.relative_to(ROOT)} | "
        f"{len(arena_cfg['instances'])} instances | {len(cache.cache)} unique master assets | "
        f"{unique_meshes} shared mesh datablocks | {total_objs} scene objects"
    )
    return blend_path


def main() -> None:
    args = parse_args()
    with open(args.catalog, "r", encoding="utf-8") as f:
        catalog = json.load(f)
    with open(args.layouts, "r", encoding="utf-8") as f:
        layouts = json.load(f)

    target_arenas = (
        list(layouts["arenas"].keys()) if args.arena == "all" else [args.arena]
    )
    out_dir = Path(args.output_dir)

    for arena_name in target_arenas:
        build_arena_blend(arena_name, catalog, layouts, out_dir, args.engine, args.samples)


if __name__ == "__main__":
    main()
