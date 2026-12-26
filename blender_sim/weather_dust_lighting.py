#!/usr/bin/env python3
"""
Reusable Blender 5.x / 4.x Weather, Floor Dust, 3D Rain, 8 Extreme Lighting Regimes,
and Pure-NumPy Camera Lens Artifacts Engine for DeccanHeights_Sim v5.

Core Public API:
  - apply_weather_dust_to_materials(wetness: float, dust_level: float)
  - set_rain_particles(scene, camera, rain_intensity: float, rng=None)
  - apply_lighting_regime(scene, regime_name, catalog, hdri_dir, rng=None, zone_id="")
  - apply_camera_lens_artifacts_np(rgb_u8, rain, glare, dust, motion_blur, low_light_noise, rng=None)

Battle-tested for Blender 5.3.1 (zero deprecated Scene.node_tree / Material.use_nodes warnings)
and backward-compatible with Blender 4.x.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import numpy as np

try:
    import bpy
    from mathutils import Euler, Vector
except ImportError:  # Allows importing pure-NumPy lens artifact functions outside Blender
    bpy = None  # type: ignore[assignment]
    Euler = None  # type: ignore[assignment]
    Vector = None  # type: ignore[assignment]


# Warm reddish-brown Hyderabad Deccan soil / construction dust (#8d6044 -> linear sRGB)
DECCAN_DUST_LINEAR_RGBA = (0.265, 0.116, 0.058, 1.0)
DECCAN_DUST_SRGB_U8 = np.array([204.0, 158.0, 122.0], dtype=np.float32)

# Material IDs that should NEVER be dust-coated or rain-darkened
_SKIP_WEATHER_KEYWORDS = (
    "glass",
    "rain",
    "led",
    "emissive",
    "headlight",
    "puddle",
    "lamp",
    "fixture",
)

# Material keywords treated as ground/concrete/floor surfaces that accumulate dust & mirror wetness
_FLOOR_WEATHER_KEYWORDS = (
    "pbr_",
    "floor",
    "concrete",
    "paver",
    "granite",
    "marble",
    "kota",
    "vitrified",
    "epdm",
    "gravel",
    "soil",
    "ramp",
    "bump",
    "wall",
    "road",
    "epoxy",
)


# =============================================================================
# BLENDER 5.x / 4.x SAFE NODE UTILITIES
# =============================================================================
def ensure_node_tree(id_block: Any) -> Any | None:
    """Return node_tree without triggering Blender 5.x deprecation warnings on use_nodes."""
    nt = getattr(id_block, "node_tree", None)
    if nt is not None:
        return nt
    if hasattr(id_block, "use_nodes"):
        try:
            id_block.use_nodes = True
            return id_block.node_tree
        except Exception:
            return None
    return None


def set_bsdf_input(bsdf: Any, names: list[str], value: Any) -> bool:
    """Safely set a Principled BSDF socket across Blender 4.x and 5.x."""
    for name in names:
        sock = bsdf.inputs.get(name)
        if sock is not None:
            sock.default_value = value
            return True
    return False


def resolve_hdri_path(hdri_dir: Path | str, hdri_stem: str) -> Path | None:
    """Locate <hdri_stem>.hdr checking both `hdri/` and `hdris/` sibling folders."""
    base = Path(hdri_dir)
    candidates = [
        base / f"{hdri_stem}.hdr",
        base.parent / "hdri" / f"{hdri_stem}.hdr",
        base.parent / "hdris" / f"{hdri_stem}.hdr",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _get_or_create_collection(name: str) -> Any:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    return col


def _find_principled_bsdf(nt: Any) -> Any | None:
    for node in nt.nodes:
        if node.type == "BSDF_PRINCIPLED":
            return node
    return None


# =============================================================================
# 1. UNIVERSAL WEATHER & HYDERABAD FLOOR DUST SHADER MODIFIER
# =============================================================================
def _inject_floor_weather_nodes(mat: Any, bsdf: Any) -> tuple[Any, Any]:
    """
    Idempotently inject procedural Hyderabad dust (`ShaderNodeTexNoise`) + monsoon wetness
    darkening & mirror-sheen roughness control directly upstream of Principled BSDF.
    Returns `(wet_val_node, dust_val_node)`.
    """
    nt = mat.node_tree
    wet_val = nt.nodes.get("DHV5_Wetness")
    dust_val = nt.nodes.get("DHV5_DustLevel")
    if wet_val is not None and dust_val is not None:
        return wet_val, dust_val

    # Value drivers (updated cheaply on every randomized frame)
    wet_val = nt.nodes.new("ShaderNodeValue")
    wet_val.name = "DHV5_Wetness"
    wet_val.label = "DHV5_Wetness"
    wet_val.outputs[0].default_value = 0.0
    wet_val.location = (-560, 560)

    dust_val = nt.nodes.new("ShaderNodeValue")
    dust_val.name = "DHV5_DustLevel"
    dust_val.label = "DHV5_DustLevel"
    dust_val.outputs[0].default_value = 0.0
    dust_val.location = (-560, 440)

    # Procedural Deccan floor dust mask using world/object coordinates + fractal noise
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.name = "DHV5_DustTexCoord"
    tc.location = (-780, 320)

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.name = "DHV5_DustNoise"
    noise.inputs["Scale"].default_value = 3.2
    if "Detail" in noise.inputs:
        noise.inputs["Detail"].default_value = 6.0
    if "Roughness" in noise.inputs:
        noise.inputs["Roughness"].default_value = 0.65
    noise.location = (-580, 320)
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    # Shape noise into patchy floor dust clumps
    dust_ramp = nt.nodes.new("ShaderNodeMapRange")
    dust_ramp.name = "DHV5_DustRange"
    dust_ramp.clamp = True
    dust_ramp.inputs["From Min"].default_value = 0.34
    dust_ramp.inputs["From Max"].default_value = 0.72
    dust_ramp.inputs["To Min"].default_value = 0.0
    dust_ramp.inputs["To Max"].default_value = 0.72
    dust_ramp.location = (-380, 320)
    nt.links.new(noise.outputs["Fac"], dust_ramp.inputs["Value"])

    # Effective dust factor = noise_clump * dust_level * (1 - 0.55 * wetness)
    wet_wash = nt.nodes.new("ShaderNodeMath")
    wet_wash.name = "DHV5_DustWetWash"
    wet_wash.operation = "MULTIPLY_ADD"
    wet_wash.use_clamp = True
    wet_wash.inputs[1].default_value = -0.55
    wet_wash.inputs[2].default_value = 1.0
    wet_wash.location = (-360, 500)
    nt.links.new(wet_val.outputs[0], wet_wash.inputs[0])

    dust_scaled = nt.nodes.new("ShaderNodeMath")
    dust_scaled.name = "DHV5_DustScaled"
    dust_scaled.operation = "MULTIPLY"
    dust_scaled.use_clamp = True
    dust_scaled.location = (-180, 420)
    nt.links.new(dust_val.outputs[0], dust_scaled.inputs[0])
    nt.links.new(wet_wash.outputs[0], dust_scaled.inputs[1])

    dust_fac = nt.nodes.new("ShaderNodeMath")
    dust_fac.name = "DHV5_DustFactor"
    dust_fac.operation = "MULTIPLY"
    dust_fac.use_clamp = True
    dust_fac.location = (-20, 360)
    nt.links.new(dust_ramp.outputs["Result"], dust_fac.inputs[0])
    nt.links.new(dust_scaled.outputs[0], dust_fac.inputs[1])

    # ---- ALBEDO CHAIN: BaseColor -> Mix(Deccan Dust) -> Darken(1 - 0.42*wetness) -> BSDF ----
    base_sock = bsdf.inputs.get("Base Color")
    if base_sock is not None:
        orig_link = base_sock.links[0].from_socket if base_sock.is_linked else None
        orig_rgba = tuple(base_sock.default_value)

        mix_dust = nt.nodes.new("ShaderNodeMix")
        mix_dust.name = "DHV5_DustColorMix"
        mix_dust.data_type = "RGBA"
        mix_dust.blend_type = "MIX"
        mix_dust.clamp_factor = True
        mix_dust.location = (120, 320)
        # Socket indices for ShaderNodeMix (data_type='RGBA'): 0=Factor, 6=A, 7=B, output 2=Result
        nt.links.new(dust_fac.outputs[0], mix_dust.inputs[0])
        if orig_link is not None:
            nt.links.new(orig_link, mix_dust.inputs[6])
        else:
            mix_dust.inputs[6].default_value = orig_rgba
        mix_dust.inputs[7].default_value = DECCAN_DUST_LINEAR_RGBA

        # Wetness darkening factor: 1.0 - 0.42 * wetness (darkens albedo up to 42%!)
        wet_dark_amt = nt.nodes.new("ShaderNodeMath")
        wet_dark_amt.name = "DHV5_WetDarkFactor"
        wet_dark_amt.operation = "MULTIPLY"
        wet_dark_amt.use_clamp = True
        wet_dark_amt.inputs[1].default_value = 0.42
        wet_dark_amt.location = (120, 520)
        nt.links.new(wet_val.outputs[0], wet_dark_amt.inputs[0])

        mix_wet = nt.nodes.new("ShaderNodeMix")
        mix_wet.name = "DHV5_WetDarkenMix"
        mix_wet.data_type = "RGBA"
        mix_wet.blend_type = "MULTIPLY"
        mix_wet.clamp_factor = True
        mix_wet.location = (300, 340)
        nt.links.new(wet_dark_amt.outputs[0], mix_wet.inputs[0])
        nt.links.new(mix_dust.outputs[2], mix_wet.inputs[6])
        mix_wet.inputs[7].default_value = (0.0, 0.0, 0.0, 1.0)

        # Remove old direct link and attach processed chain
        for lk in list(base_sock.links):
            nt.links.remove(lk)
        nt.links.new(mix_wet.outputs[2], base_sock)

    # ---- ROUGHNESS CHAIN: BaseRough -> Mix(0.95 dust) -> Mix(0.05 wet) -> BSDF ----
    rough_sock = bsdf.inputs.get("Roughness")
    if rough_sock is not None:
        orig_r_link = rough_sock.links[0].from_socket if rough_sock.is_linked else None
        orig_r_val = float(rough_sock.default_value)

        r_dust = nt.nodes.new("ShaderNodeMix")
        r_dust.name = "DHV5_DustRoughMix"
        r_dust.data_type = "FLOAT"
        r_dust.clamp_factor = True
        r_dust.location = (120, 100)
        nt.links.new(dust_fac.outputs[0], r_dust.inputs[0])
        if orig_r_link is not None:
            nt.links.new(orig_r_link, r_dust.inputs[2])
        else:
            r_dust.inputs[2].default_value = orig_r_val
        r_dust.inputs[3].default_value = 0.95  # Dusty soil roughness = 0.95

        # Wetness drives roughness smoothly toward 0.05 mirror-wet sheen
        r_wet = nt.nodes.new("ShaderNodeMix")
        r_wet.name = "DHV5_WetRoughMix"
        r_wet.data_type = "FLOAT"
        r_wet.clamp_factor = True
        r_wet.location = (300, 100)
        nt.links.new(wet_val.outputs[0], r_wet.inputs[0])
        nt.links.new(r_dust.outputs[0], r_wet.inputs[2])
        r_wet.inputs[3].default_value = 0.05

        for lk in list(rough_sock.links):
            nt.links.remove(lk)
        nt.links.new(r_wet.outputs[0], rough_sock)

    return wet_val, dust_val


def apply_weather_dust_to_materials(wetness: float, dust_level: float) -> int:
    """
    Dynamically inject/update procedural monsoon wetness (albedo darkening up to 42%,
    roughness toward 0.05, clearcoat boost) AND Hyderabad Deccan floor dust overlay
    (`ShaderNodeTexNoise` mixing `#8d6044` & roughness 0.95) across all scene materials.

    Returns the number of modified materials.
    """
    if bpy is None:
        return 0

    w = max(0.0, min(1.0, float(wetness)))
    d = max(0.0, min(1.0, float(dust_level)))
    modified = 0

    for mat in bpy.data.materials:
        lname = mat.name.lower()
        if any(k in lname for k in _SKIP_WEATHER_KEYWORDS):
            continue

        nt = ensure_node_tree(mat)
        if nt is None:
            continue
        bsdf = _find_principled_bsdf(nt)
        if bsdf is None:
            continue

        floor_id = str(mat.get("deccan_floor_material", ""))
        if floor_id == "monsoon_puddle_water":
            # Keep monsoon puddles mirror-glossy; crisp up slightly when wet
            set_bsdf_input(bsdf, ["Roughness"], max(0.015, 0.03 - 0.015 * w))
            set_bsdf_input(bsdf, ["Coat Weight", "Clearcoat"], 1.0)
            continue

        is_floor_like = bool(floor_id) or any(k in lname for k in _FLOOR_WEATHER_KEYWORDS)

        if is_floor_like:
            wet_val, dust_val = _inject_floor_weather_nodes(mat, bsdf)
            wet_val.outputs[0].default_value = w
            # Interior polished lobby marble / vitrified tiles gather lighter dust than outdoor roads
            local_dust = d * (0.28 if floor_id in ("polished_lobby_marble", "vitrified_corridor_tile") else 1.0)
            dust_val.outputs[0].default_value = local_dust

            # Boost clearcoat layer for realistic wet specular sheen
            base_coat = 0.65 if floor_id in ("polished_lobby_marble", "vitrified_corridor_tile", "soapy_carwash_epoxy") else 0.0
            coat_w = max(base_coat, min(1.0, w * 0.92))
            set_bsdf_input(bsdf, ["Coat Weight", "Clearcoat"], coat_w)
            set_bsdf_input(bsdf, ["Coat Roughness", "Clearcoat Roughness"], max(0.02, 0.24 * (1.0 - w)))
            modified += 1
        else:
            # Vehicles, barricades, props get subtle rain sheen when wet (preserving base paint)
            if "dhv5_orig_coat" not in mat:
                c_sock = bsdf.inputs.get("Coat Weight") or bsdf.inputs.get("Clearcoat")
                mat["dhv5_orig_coat"] = float(c_sock.default_value) if c_sock is not None else 0.0
            orig_coat = float(mat["dhv5_orig_coat"])
            set_bsdf_input(bsdf, ["Coat Weight", "Clearcoat"], max(orig_coat, w * 0.78))
            set_bsdf_input(bsdf, ["Coat Roughness", "Clearcoat Roughness"], max(0.03, 0.28 * (1.0 - w)))
            modified += 1

    return modified


# =============================================================================
# 2. LIGHTWEIGHT CAMERA-ANCHORED 3D FALLING RAIN STREAK GENERATOR (<= 800 QUADS)
# =============================================================================
def _get_or_create_rain_material() -> Any:
    name = "DHV5_RainStreak_Mat"
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name=name)
    nt = ensure_node_tree(mat)
    if nt is not None:
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        set_bsdf_input(bsdf, ["Base Color"], (0.78, 0.88, 0.98, 1.0))
        set_bsdf_input(bsdf, ["Roughness"], 0.05)
        set_bsdf_input(bsdf, ["IOR"], 1.333)
        set_bsdf_input(bsdf, ["Alpha"], 0.34)
        set_bsdf_input(bsdf, ["Emission Color", "Emission"], (0.65, 0.78, 0.92, 1.0))
        set_bsdf_input(bsdf, ["Emission Strength"], 0.32)
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def set_rain_particles(
    scene: Any,
    camera: Any,
    rain_intensity: float,
    rng: random.Random | None = None,
) -> Any | None:
    """
    Spawn/update a lightweight camera-anchored 3D slanted translucent rain-streak mesh
    (<= 800 elongated thin quads) in front of the active robot camera when `rain_intensity > 0.1`.
    Sets `pass_index = 0` and disables shadow casting so semantics remain pixel-clean.
    """
    if bpy is None or camera is None:
        return None

    intensity = max(0.0, min(1.0, float(rain_intensity)))
    col = _get_or_create_collection("WeatherFX")
    obj = bpy.data.objects.get("DHV5_RainStreaks")

    if intensity <= 0.1:
        if obj is not None:
            obj.hide_viewport = True
            obj.hide_render = True
        return obj

    rgen = rng or random.Random(404)
    n_streaks = min(800, max(120, int(180 + 620 * intensity)))

    # Build streaks in camera-local space: camera looks along -Z, +X is right, +Y is up
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int, int]] = []

    wind_slant_x = rgen.uniform(-0.14, 0.14)
    for i in range(n_streaks):
        dist = rgen.uniform(1.0, 12.5)
        # Match 110 deg HFOV frustum spread with margin
        half_w = dist * 1.38
        half_h = dist * 0.85
        cx = rgen.uniform(-half_w, half_w)
        cy = rgen.uniform(-half_h, half_h)
        cz = -dist

        streak_len = rgen.uniform(0.18, 0.44) * (0.75 + 0.5 * intensity)
        half_thick = rgen.uniform(0.0028, 0.0052) * (1.0 + 0.04 * dist)
        dx_top = wind_slant_x * streak_len
        dy_top = streak_len * 0.5

        base_idx = i * 4
        verts.extend([
            (cx - half_thick - dx_top, cy - dy_top, cz),
            (cx + half_thick - dx_top, cy - dy_top, cz),
            (cx + half_thick + dx_top, cy + dy_top, cz),
            (cx - half_thick + dx_top, cy + dy_top, cz),
        ])
        faces.append((base_idx, base_idx + 1, base_idx + 2, base_idx + 3))

    mesh = bpy.data.meshes.get("DHV5_RainStreaks_Mesh")
    if mesh is None:
        mesh = bpy.data.meshes.new("DHV5_RainStreaks_Mesh")
    else:
        mesh.clear_geometry()

    mesh.from_pydata(verts, [], faces)
    mesh.update()

    rain_mat = _get_or_create_rain_material()
    if len(mesh.materials) == 0:
        mesh.materials.append(rain_mat)
    else:
        mesh.materials[0] = rain_mat

    if obj is None:
        obj = bpy.data.objects.new("DHV5_RainStreaks", mesh)
        col.objects.link(obj)
    else:
        obj.data = mesh

    # Anchor directly to active camera transform in world space
    obj.parent = None
    obj.matrix_world = camera.matrix_world.copy()
    obj.pass_index = 0
    obj["deccan_semantic_id"] = -1
    obj.hide_viewport = False
    obj.hide_render = False
    if hasattr(obj, "visible_shadow"):
        obj.visible_shadow = False
    if hasattr(obj, "visible_diffuse"):
        obj.visible_diffuse = False
    if hasattr(obj, "visible_glossy"):
        obj.visible_glossy = True

    return obj


# =============================================================================
# 3. ALL 8 EXTREME HYDERABAD LIGHTING REGIMES
# =============================================================================
def _configure_world_hdri_or_sky(
    scene: Any,
    hdri_stem: str,
    hdri_dir: Path | str,
    strength: float,
    sun_elev_deg: float,
    dust_density: float,
    air_density: float,
    rot_z: float,
) -> None:
    world = scene.world or bpy.data.worlds.new("DeccanWorld_v5")
    scene.world = world
    nt = ensure_node_tree(world)
    if nt is None:
        return
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (320, 0)
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.location = (100, 0)
    bg.inputs["Strength"].default_value = strength
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    hdr_path = resolve_hdri_path(hdri_dir, hdri_stem)
    if hdr_path is not None:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-560, 0)
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.location = (-360, 0)
        mp.inputs["Rotation"].default_value = (0.0, 0.0, rot_z)
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.location = (-140, 0)
        env.image = bpy.data.images.load(str(hdr_path), check_existing=True)
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    else:
        sky = nt.nodes.new("ShaderNodeTexSky")
        sky.location = (-140, 0)
        try:
            sky.sky_type = "NISHITA"
            sky.sun_elevation = math.radians(max(1.5, sun_elev_deg))
            sky.sun_rotation = rot_z
            sky.air_density = air_density
            sky.dust_density = dust_density
        except Exception:
            pass
        nt.links.new(sky.outputs["Color"], bg.inputs["Color"])


def _set_oncoming_highbeam_rig(scene: Any, camera: Any, enabled: bool) -> None:
    """Spawn/toggle an oncoming SUV blinding LED high-beam spot 10m ahead of camera when highbeam=True."""
    col = _get_or_create_collection("WeatherFX")
    lobj = bpy.data.objects.get("DHV5_OncomingHighbeam_Spot")

    if not enabled or camera is None:
        if lobj is not None:
            lobj.data.energy = 0.0
            lobj.hide_render = True
        return

    if lobj is None:
        ldata = bpy.data.lights.new("DHV5_OncomingHighbeam_Spot", type="SPOT")
        ldata.color = (0.94, 0.97, 1.0)
        ldata.spot_size = math.radians(44.0)
        ldata.spot_blend = 0.35
        lobj = bpy.data.objects.new("DHV5_OncomingHighbeam_Spot", ldata)
        col.objects.link(lobj)

    # Position 9.5m ahead along camera forward direction, at SUV headlight height (0.74m above floor)
    mw = camera.matrix_world
    cam_pos = mw.translation
    fwd = (mw.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    right = (mw.to_3x3() @ Vector((1.0, 0.0, 0.0))).normalized()

    spot_pos = cam_pos + fwd * 9.5 + right * 0.45
    spot_pos.z = cam_pos.z - 0.14  # SUV headlight level (~0.74m above floor)
    lobj.location = spot_pos

    # Aim directly back at the robot camera lens!
    aim_dir = (cam_pos - spot_pos).normalized()
    lobj.rotation_euler = aim_dir.to_track_quat("-Z", "Y").to_euler()
    lobj.data.energy = 1800.0
    lobj.data.color = (0.95, 0.98, 1.0)
    lobj.hide_render = False


def apply_lighting_regime(
    scene: Any,
    regime_name: str,
    catalog: dict[str, Any],
    hdri_dir: Path | str,
    rng: random.Random | None = None,
    zone_id: str = "",
) -> dict[str, Any]:
    """
    Apply any of the 8 Extreme West Hyderabad Lighting Regimes from `indian_society_v5_catalog.json`:
      - summer_45c_high_noon
      - sunset_blinding_glare
      - hdr_ramp_shock
      - monsoon_storm_overcast
      - basement_low_light_flicker
      - night_patrol_streetlamps
      - night_suv_highbeam_glare
      - dg_blackout_robot_led

    Automatically updates HDRI/sky, sun angle/energy, interior tube lights/flicker, streetlamps,
    SUV LED high-beams, HydBot dual LED spotlights, AgX exposure, material wetness/dust, and 3D rain.
    """
    if bpy is None:
        return {"regime": regime_name}

    rgen = rng or random.Random(2026)
    regimes = catalog.get("lighting_regimes", {})
    cfg = regimes.get(regime_name) or regimes.get("summer_45c_high_noon", {})

    lux = float(cfg.get("lux", 60000))
    sun_elev = float(cfg.get("sun_elev_deg", 65.0))
    hdri_stem = str(cfg.get("hdri", "hyderabad_noon"))
    exposure = float(cfg.get("exposure", 0.0))
    wetness = float(cfg.get("wetness", 0.0))
    rain = float(cfg.get("rain", 0.0))
    dust = float(cfg.get("dust", 0.25))
    glare = float(cfg.get("glare", 0.30))
    robot_led = bool(cfg.get("robot_led", False))
    highbeam = bool(cfg.get("highbeam", False))
    ambient_c = float(cfg.get("ambient_c", 32.0))

    # Determine whether active camera is inside an enclosed level (B1 cellar or F12 corridor)
    cam = scene.camera
    cam_z = float(cam.location.z) if cam is not None else 0.88
    is_enclosed_zone = (
        zone_id in ("zone_5_double_basement", "zone_6_tower_lift_f12")
        or cam_z < -0.5
        or cam_z > 10.0
    )

    # 1. Configure HDRI / Nishita Sky world background
    bg_strength_map = {
        "summer_45c_high_noon": 0.85,
        "sunset_blinding_glare": 0.72,
        "hdr_ramp_shock": 0.98,
        "monsoon_storm_overcast": 0.42,
        "basement_low_light_flicker": 0.06,
        "night_patrol_streetlamps": 0.12,
        "night_suv_highbeam_glare": 0.09,
        "dg_blackout_robot_led": 0.012,
    }
    bg_str = bg_strength_map.get(regime_name, 0.75)
    cam_yaw = float(cam.rotation_euler.z) + math.pi * 0.5 if cam is not None else 0.0
    rot_z = cam_yaw if regime_name == "sunset_blinding_glare" else rgen.uniform(0.0, math.tau)
    _configure_world_hdri_or_sky(
        scene,
        hdri_stem=hdri_stem,
        hdri_dir=hdri_dir,
        strength=bg_str,
        sun_elev_deg=sun_elev,
        dust_density=1.2 + 2.4 * dust,
        air_density=1.9 if regime_name == "monsoon_storm_overcast" else 1.3,
        rot_z=rot_z,
    )

    # 2. Configure AgX Color Management exposure (calibrated to prevent full-frame clipping)
    try:
        scene.view_settings.view_transform = "AgX"
    except Exception:
        pass
    exp_override = {
        "summer_45c_high_noon": 0.05,
        "sunset_blinding_glare": -0.05,
        "hdr_ramp_shock": 0.28,
    }
    target_exp = exp_override.get(regime_name, exposure)
    scene.view_settings.exposure = target_exp + rgen.uniform(-0.06, 0.06)

    # 3. Modulate all scene lights per extreme regime
    is_blackout = regime_name == "dg_blackout_robot_led"
    is_flicker = regime_name == "basement_low_light_flicker"
    is_night = regime_name in ("night_patrol_streetlamps", "night_suv_highbeam_glare", "dg_blackout_robot_led")

    for obj in bpy.data.objects:
        if obj.type != "LIGHT":
            continue
        lname = obj.name
        role = str(obj.get("deccan_light_role", ""))
        ldata = obj.data

        # A. HydBot-4W Dual Spotlights (sole light source in DG Blackout!)
        if lname.startswith("HydBot_LED_"):
            if is_blackout:
                ldata.energy = 210.0
                ldata.spot_size = math.radians(96.0)
                ldata.spot_blend = 0.72
            elif robot_led:
                ldata.energy = 78.0 if is_night else 42.0
                ldata.spot_size = math.radians(88.0)
                ldata.spot_blend = 0.78
            else:
                ldata.energy = 0.0
            obj.rotation_euler = Euler((math.radians(12.5), 0.0, 0.0), "XYZ")
            continue

        # B. Oncoming / Parked SUV High-Beam LED Spotlights
        if "_HL_" in lname:
            if highbeam:
                ldata.energy = 1550.0
                ldata.color = (0.95, 0.98, 1.0)
                ldata.spot_size = math.radians(46.0)
                ldata.spot_blend = 0.30
            elif is_blackout:
                ldata.energy = 0.0
            elif is_night or regime_name == "basement_low_light_flicker":
                ldata.energy = 420.0
            else:
                ldata.energy = 160.0
            continue

        # C. Primary Hyderabad Sun Light
        if ldata.type == "SUN" or role == "sun":
            if regime_name == "summer_45c_high_noon":
                ldata.energy = 5.8
                ldata.color = (1.0, 0.96, 0.89)
                if hasattr(ldata, "angle"):
                    ldata.angle = math.radians(0.4)  # Razor-sharp summer noon shadows!
                # Elevation 78 deg -> tilt 12 deg from vertical
                obj.rotation_euler = Euler((math.radians(12.0), math.radians(8.0), rgen.uniform(0.0, math.tau)), "XYZ")
            elif regime_name == "sunset_blinding_glare":
                ldata.energy = 4.6
                ldata.color = (1.0, 0.56, 0.24)
                if hasattr(ldata, "angle"):
                    ldata.angle = math.radians(1.2)
                # Low 10 deg sun shining right toward camera lens (tilt 80 deg from vertical!)
                obj.rotation_euler = Euler((math.radians(80.0), 0.0, cam_yaw + math.pi * 0.5), "XYZ")
            elif regime_name == "hdr_ramp_shock":
                ldata.energy = 5.4
                ldata.color = (1.0, 0.96, 0.89)
                if hasattr(ldata, "angle"):
                    ldata.angle = math.radians(0.6)
                obj.rotation_euler = Euler((math.radians(18.0), math.radians(10.0), math.radians(35.0)), "XYZ")
            elif regime_name == "monsoon_storm_overcast":
                ldata.energy = 0.75
                ldata.color = (0.74, 0.82, 0.94)
                if hasattr(ldata, "angle"):
                    ldata.angle = math.radians(12.0)  # Soft overcast storm shadows
                obj.rotation_euler = Euler((math.radians(45.0), 0.0, math.radians(60.0)), "XYZ")
            elif is_blackout:
                ldata.energy = 0.0
            else:
                ldata.energy = 0.06
                ldata.color = (0.50, 0.62, 0.92)
            continue

        # D. Ramp Portal Daylight Blast (HDR 100k -> 150 lux shock!)
        if lname == "ramp_daylight_blast" or role == "ramp_blast":
            if regime_name == "hdr_ramp_shock":
                ldata.energy = 5200.0
                ldata.color = (1.0, 0.97, 0.88)
            elif regime_name in ("summer_45c_high_noon", "sunset_blinding_glare"):
                ldata.energy = 3000.0
                ldata.color = (1.0, 0.82, 0.58) if regime_name == "sunset_blinding_glare" else (1.0, 0.96, 0.88)
            elif regime_name == "monsoon_storm_overcast":
                ldata.energy = 650.0
                ldata.color = (0.78, 0.85, 0.96)
            else:
                ldata.energy = 0.0
            continue

        # E. Outdoor Streetlamps
        if role == "streetlamp" or lname.startswith("streetlamp_"):
            if is_blackout:
                ldata.energy = 0.0
            elif regime_name == "night_patrol_streetlamps":
                ldata.energy = rgen.uniform(420.0, 540.0)
                ldata.color = (1.0, 0.72, 0.34)  # Warm sodium/LED amber streetlamps
            elif regime_name == "night_suv_highbeam_glare":
                ldata.energy = rgen.uniform(220.0, 320.0)
                ldata.color = (1.0, 0.74, 0.38)
            elif regime_name in ("monsoon_storm_overcast", "sunset_blinding_glare"):
                ldata.energy = 260.0
                ldata.color = (1.0, 0.82, 0.52)
            else:
                ldata.energy = 40.0
            continue

        # F. Interior Basement / Corridor / Clubhouse Area Tubes
        if is_blackout:
            # DG blackout: ALL area/tube lights OFF! Only HydBot LEDs illuminate!
            ldata.energy = 0.0
        elif is_flicker:
            # Randomized basement tube-light dimming & flicker
            roll = rgen.random()
            if roll < 0.28:
                ldata.energy = 0.0  # Dead / off tube
            elif roll < 0.65:
                ldata.energy = rgen.uniform(6.0, 22.0)  # Flickering dim ballast
                ldata.color = (0.82, 0.90, 1.0)
            else:
                ldata.energy = rgen.uniform(42.0, 68.0)
                ldata.color = (0.88, 0.95, 1.0)
        elif is_night:
            ldata.energy = float(obj.get("deccan_base_energy", 65.0)) * 0.85
        else:
            ldata.energy = float(obj.get("deccan_base_energy", 65.0))

    # 4. Toggle oncoming high-beam glare spot for night_suv_highbeam_glare
    _set_oncoming_highbeam_rig(scene, cam, enabled=highbeam)

    # 5. Apply procedural wetness & floor dust to scene materials
    # Keep enclosed dry areas moderately dusty & less soaked unless carwash/ramp
    effective_wet = wetness * (0.35 if is_enclosed_zone else 1.0)
    effective_dust = dust * (1.15 if zone_id == "zone_5_double_basement" else 1.0)
    apply_weather_dust_to_materials(effective_wet, min(1.0, effective_dust))

    # 6. Spawn/update camera-anchored 3D falling rain streaks (only outdoors!)
    effective_rain = 0.0 if is_enclosed_zone else rain
    set_rain_particles(scene, cam, effective_rain, rng=rgen)

    return {
        "lighting_regime": regime_name,
        "lux": lux,
        "wetness": round(effective_wet, 3),
        "rain": round(effective_rain, 3),
        "dust": round(min(1.0, effective_dust), 3),
        "glare": round(glare, 3),
        "exposure": round(float(scene.view_settings.exposure), 3),
        "robot_led": robot_led,
        "highbeam": highbeam,
        "ambient_c": ambient_c,
        "enclosed": is_enclosed_zone,
    }


# =============================================================================
# 4. PURE-NUMPY CAMERA LENS ARTIFACTS POST-PROCESSOR (RGB ONLY)
# =============================================================================
def _fast_box_blur_1d(arr: np.ndarray, radius: int, axis: int) -> np.ndarray:
    """Fast O(N) vectorized separable box blur along a given axis using cumsum."""
    if radius <= 0:
        return arr
    pad_spec = [(0, 0)] * arr.ndim
    pad_spec[axis] = (radius, radius)
    padded = np.pad(arr, pad_spec, mode="edge")
    cs = np.cumsum(padded, axis=axis, dtype=np.float32)
    win = 2 * radius + 1
    if axis == 0:
        out = cs[win - 1 :, ...] - np.concatenate([np.zeros((1,) + cs.shape[1:], dtype=np.float32), cs[:-win, ...]], axis=0)
    else:
        out = cs[:, win - 1 :, ...] - np.concatenate([np.zeros((cs.shape[0], 1) + cs.shape[2:], dtype=np.float32), cs[:, :-win, ...]], axis=1)
    return out / float(win)


def apply_camera_lens_artifacts_np(
    rgb_u8: np.ndarray,
    rain: float = 0.0,
    glare: float = 0.0,
    dust: float = 0.0,
    motion_blur: float = 0.0,
    low_light_noise: float = 0.0,
    rng: random.Random | None = None,
) -> np.ndarray:
    """
    Pure-NumPy automotive camera lens degradation post-processor applied cleanly to the
    rendered RGB frame `(H, W, 3) uint8` (keeps Depth & 45-Class Semantic masks exact!):
      1. Fine airborne Hyderabad summer dust haze when `dust > 0.4`
      2. Sun / SUV high-beam glare bloom & horizontal lens flare streak when `glare > 0.7`
      3. Subtle rough-paver / speed-breaker chassis vibration motion blur when `motion_blur > 0.05`
      4. Refracted circular raindrops on camera lens when `rain > 0.2`
      5. Low-light ISO CMOS sensor grain noise when `low_light_noise > 0.05`
    """
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got shape {rgb_u8.shape}")

    h, w, _ = rgb_u8.shape
    seed = rng.randrange(0, 2**31 - 1) if rng is not None else 2026
    np_rng = np.random.default_rng(seed)

    img = rgb_u8.astype(np.float32)

    # 1. Subtle Rough-Paver / Speed-Breaker Vibration Motion Blur
    mb = max(0.0, min(1.0, float(motion_blur)))
    if mb > 0.05:
        shift_px = max(1, int(round(1 + 3.5 * mb)))
        # Mix horizontal + vertical chassis jolt taps
        acc = img * 0.50
        acc += np.roll(img, shift_px, axis=0) * 0.16
        acc += np.roll(img, -shift_px, axis=0) * 0.14
        acc += np.roll(img, shift_px, axis=1) * 0.10
        acc += np.roll(img, -shift_px, axis=1) * 0.10
        img = img * (1.0 - 0.65 * mb) + acc * (0.65 * mb)

    # 2. Fine Airborne Hyderabad Summer Dust Haze (dust > 0.4)
    du = max(0.0, min(1.0, float(dust)))
    if du > 0.4:
        haze_str = min(0.32, (du - 0.4) * 0.52)
        # Stronger warm dust veil near upper/horizon band
        y_grad = np.linspace(1.0, 0.35, h, dtype=np.float32)[:, None, None]
        veil = DECCAN_DUST_SRGB_U8[None, None, :]
        alpha = haze_str * y_grad
        img = img * (1.0 - alpha) + veil * alpha

        # Sparse airborne backlit dust motes
        n_motes = int(45 * (du - 0.35))
        if n_motes > 0:
            my = np_rng.integers(0, h, size=n_motes)
            mx = np_rng.integers(0, w, size=n_motes)
            img[my, mx] = np.clip(img[my, mx] + np.array([28.0, 22.0, 14.0], dtype=np.float32), 0.0, 255.0)

    # 3. Sun / Headlight Glare Bloom & Anamorphic Lens Flare Streak (glare > 0.7)
    gl = max(0.0, min(1.0, float(glare)))
    if gl > 0.7:
        glare_gain = (gl - 0.7) / 0.3  # 0..1
        luma = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        thresh = 228.0 - 18.0 * glare_gain
        hot_mask = np.clip((luma - thresh) / max(1.0, 255.0 - thresh), 0.0, 1.0)[:, :, None]
        hot_frac = float(hot_mask.mean())
        # Prevent bright daytime floors from washing out entire frame with white bloom
        bloom_atten = 1.0 if hot_frac < 0.22 else max(0.18, 0.22 / max(0.22, hot_frac))
        hot = img * hot_mask

        # Isotropic radial bloom (two passes of fast separable box blur)
        r_iso = max(5, int(min(h, w) * 0.030))
        bloom = _fast_box_blur_1d(_fast_box_blur_1d(hot, r_iso, axis=1), r_iso, axis=0)
        bloom = _fast_box_blur_1d(_fast_box_blur_1d(bloom, r_iso, axis=1), r_iso, axis=0)

        # Wide horizontal lens-flare streak (iconic automotive windshield / LED headlight streak!)
        r_streak = max(14, int(w * 0.090))
        streak = _fast_box_blur_1d(_fast_box_blur_1d(hot, r_streak, axis=1), 2, axis=0)

        img = img + (bloom * (0.55 + 0.45 * glare_gain) + streak * (0.35 + 0.45 * glare_gain)) * bloom_atten

        # If image has very few saturated pixels (e.g. off-axis low sunset), add subtle upper veiling glare
        if float(hot_mask.mean()) < 0.008:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            gx = w * float(np_rng.uniform(0.28, 0.72))
            gy = h * float(np_rng.uniform(0.14, 0.34))
            dist2 = ((xx - gx) / (w * 0.36)) ** 2 + ((yy - gy) / (h * 0.32)) ** 2
            veil_glare = np.exp(-dist2 * 2.2)[:, :, None] * (52.0 * glare_gain)
            tint = np.array([1.0, 0.82, 0.62], dtype=np.float32)[None, None, :]
            img = img + veil_glare * tint

    # 4. Refracted Circular Raindrops on Camera Lens (rain > 0.2)
    rn = max(0.0, min(1.0, float(rain)))
    if rn > 0.2:
        src = img.copy()
        n_drops = int(14 + 34 * rn)
        for _ in range(n_drops):
            rad = int(np_rng.integers(max(4, min(h, w) // 70), max(9, min(h, w) // 22)))
            cy = int(np_rng.integers(rad + 1, max(rad + 2, h - rad - 1)))
            cx = int(np_rng.integers(rad + 1, max(rad + 2, w - rad - 1)))
            y0, y1 = max(0, cy - rad), min(h, cy + rad + 1)
            x0, x1 = max(0, cx - rad), min(w, cx + rad + 1)

            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            dy = (yy - cy) / float(rad)
            dx = (xx - cx) / float(rad)
            r2 = dx * dx + dy * dy
            mask = r2 <= 1.0
            if not np.any(mask):
                continue

            # Convex droplet refraction: radially displace sampling coords inside water bead
            r_norm = np.sqrt(np.clip(r2, 0.0, 1.0))
            refract_k = 0.58 * (1.0 - r_norm)
            sy = np.clip(np.rint(yy - dy * rad * refract_k).astype(np.int32), 0, h - 1)
            sx = np.clip(np.rint(xx - dx * rad * refract_k).astype(np.int32), 0, w - 1)

            patch = src[sy, sx]
            # Slight wet darkening around droplet meniscus + crisp specular crescent highlight
            rim = np.clip((r_norm - 0.72) / 0.28, 0.0, 1.0)
            spec = np.exp(-(((dx + 0.34) ** 2 + (dy + 0.34) ** 2) / 0.14)) * 68.0
            refract_rgb = patch * (1.0 - 0.18 * rim[:, :, None]) + spec[:, :, None]

            # Soft edge feathering
            alpha = np.clip((1.0 - r_norm) * 5.0, 0.0, 1.0) * 0.86
            alpha = np.where(mask, alpha, 0.0)[:, :, None]
            img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1.0 - alpha) + refract_rgb * alpha

    # 5. Low-Light ISO CMOS Sensor Grain Noise (lux < 150 / low_light_noise > 0.05)
    iso = max(0.0, min(1.0, float(low_light_noise)))
    if iso > 0.05:
        # Shot + read noise stronger in dark shadows
        luma_norm = (0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]) / 255.0
        shadow_boost = 1.0 + 0.85 * (1.0 - np.clip(luma_norm, 0.0, 1.0))[:, :, None]
        luma_noise = np_rng.normal(0.0, 11.5 * iso, size=(h, w, 1)).astype(np.float32)
        chroma_noise = np_rng.normal(0.0, 5.2 * iso, size=(h, w, 3)).astype(np.float32)
        img = img + (luma_noise + chroma_noise) * shadow_boost

    return np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8)
