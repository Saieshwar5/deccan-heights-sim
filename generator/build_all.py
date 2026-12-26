#!/usr/bin/env python3
"""
Procedural World & Robot Generator for DeccanHeights_Sim (West Hyderabad 20-Acre High-Rise Society).

Reads a single parametric specification + reusable 3-layer PBR/Semantic asset catalog + HydBot-4W spec,
and exports full-realism engine-neutral simulation assets referencing procedural 3D meshes & PBR textures:
  1. Gazebo Harmonic SDF 1.9 World  (exports/gazebo/deccan_heights_b1_podium.sdf)
  2. ROS 2 / Gazebo Robot URDF      (exports/robot/hydbot_4w.urdf)
  3. NVIDIA Isaac Sim OpenUSD ASCII (exports/isaac_usd/deccan_heights.usda)
  4. Open-RMF Multi-Floor Graph     (exports/rmf/deccan_heights_traffic_graph.json)
  5. Engineering Verification Report (exports/metrics_report.json)

Zero third-party dependencies — runs on standard Python 3.10+.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
EXPORTS_DIR = ROOT / "exports"


def hex_to_rgba(hex_str: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    h = hex_str.lstrip("#")
    r = int(h[0:2], 16) / 255.0
    g = int(h[2:4], 16) / 255.0
    b = int(h[4:6], 16) / 255.0
    return (round(r, 4), round(g, 4), round(b, 4), round(alpha, 4))


def rgba_str(rgba: tuple[float, float, float, float]) -> str:
    return f"{rgba[0]} {rgba[1]} {rgba[2]} {rgba[3]}"


def load_configs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    society = json.loads((CONFIG_DIR / "society_master_spec.json").read_text())
    assets = json.loads((CONFIG_DIR / "asset_catalog.json").read_text())
    robot = json.loads((CONFIG_DIR / "hydbot_4w_spec.json").read_text())
    return society, assets, robot


def generate_scene_instances(
    society: dict[str, Any], assets: dict[str, Any], seed: int = 42, monsoon: bool = False
) -> dict[str, list[dict[str, Any]]]:
    """Procedurally generate exact metric instances for B1 pillars, parked SUVs, scooters, puddles & clutter."""
    rng = random.Random(seed)
    b1 = society["basement_b1"]
    b1_z = society["site_m"]["basement_z"]

    pillars: list[dict[str, Any]] = []
    parked_suvs: list[dict[str, Any]] = []
    scooters: list[dict[str, Any]] = []
    puddles: list[dict[str, Any]] = []
    corridor_clutter: list[dict[str, Any]] = []

    # 1. Basement B1 structural pillar grid (with real Hyderabad alphanumeric IDs B1-A1...)
    row_letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    x_min, x_max = b1["x_range"]
    y_min, y_max = b1["y_range"]
    step_x = b1["column_spacing_x_m"]
    step_y = b1["column_spacing_y_m"]

    row_idx = 0
    y = y_min + 8.0
    while y <= y_max - 8.0:
        col_idx = 1
        x = x_min + 8.0
        while x <= x_max - 8.0:
            on_main_aisle = abs(x - 145.0) < 6.0 or abs(y - 140.0) < 6.0
            if not on_main_aisle:
                pid = f"B1-{row_letters[row_idx % len(row_letters)]}{col_idx}"
                pillars.append({"id": pid, "x": round(x, 2), "y": round(y, 2), "z": b1_z})
                if rng.random() < 0.62 and x + 4.0 < x_max - 8.0:
                    palette = assets["assets"]["indian_suv"]["pbr"]["palette_hex"]
                    yaw_deg = rng.uniform(-5.0, 5.0)
                    parked_suvs.append(
                        {
                            "id": f"suv_{pid}",
                            "x": round(x + 3.6, 2),
                            "y": round(y, 2),
                            "z": b1_z,
                            "yaw_deg": round(yaw_deg, 1),
                            "color": rng.choice(palette),
                            "boot_open": rng.random() < 0.08,
                        }
                    )
            x += step_x
            col_idx += 1
        y += step_y
        row_idx += 1

    # 2. Randomly parked scooters encroaching on perimeter driveway / gate hub
    scooter_palette = assets["assets"]["parked_scooter"]["pbr"]["palette_hex"]
    scooter_spots = [
        (184.0, 18.5, 12.0),
        (206.0, 22.0, -18.0),
        (269.5, 92.0, 88.0),
        (269.8, 165.0, 94.0),
        (19.5, 110.0, 85.0),
        (110.0, 260.5, 4.0),
        (178.0, 260.2, -7.0),
    ]
    for idx, (sx, sy, syaw) in enumerate(scooter_spots, start=1):
        scooters.append(
            {
                "id": f"scooter_{idx}",
                "x": round(sx + rng.uniform(-0.4, 0.4), 2),
                "y": round(sy + rng.uniform(-0.4, 0.4), 2),
                "z": 0.0,
                "yaw_deg": round(syaw + rng.uniform(-8, 8), 1),
                "color": rng.choice(scooter_palette),
            }
        )

    # 3. Reflective puddles (camera stereo-depth trap)
    puddle_spots = [
        (196.0, 24.0, 0.0, 1.2),
        (273.0, 86.0, b1_z, 1.4),
        (124.0, 102.0, 0.0, 1.0),
        (176.0, 188.0, 0.0, 1.3),
        (17.0, 192.0, b1_z, 1.1),
    ]
    for idx, (px, py, pz, scale) in enumerate(puddle_spots, start=1):
        if monsoon or idx <= 2:
            puddles.append({"id": f"puddle_{idx}", "x": px, "y": py, "z": pz, "scale": scale})

    # 4. Floor 12 residential corridor clutter (shoe racks + potted plants outside flats)
    f12 = society["representative_floor_12"]
    for flat in f12["flats"]:
        side_sign = 1.0 if flat["side"] == "north" else -1.0
        if rng.random() < 0.75:
            corridor_clutter.append(
                {
                    "id": f"shoe_rack_{flat['flat']}",
                    "asset": "corridor_shoe_rack",
                    "x": round(flat["x"] + 1.1, 2),
                    "y": round(side_sign * (f12["corridor_width_m"] / 2.0 - 0.19), 2),
                    "z": society["site_m"]["floor_12_z"],
                }
            )
        if rng.random() < 0.65:
            corridor_clutter.append(
                {
                    "id": f"plant_{flat['flat']}",
                    "asset": "potted_plant",
                    "x": round(flat["x"] - 1.0, 2),
                    "y": round(side_sign * (f12["corridor_width_m"] / 2.0 - 0.21), 2),
                    "z": society["site_m"]["floor_12_z"],
                }
            )

    return {
        "pillars": pillars,
        "parked_suvs": parked_suvs,
        "scooters": scooters,
        "puddles": puddles,
        "corridor_clutter": corridor_clutter,
    }


def _attach_sdf_pbr(
    vis: ET.Element,
    rgba: tuple[float, float, float, float],
    roughness: float,
    metallic: float,
    texture_prefix: str | None = None,
) -> None:
    mat = ET.SubElement(vis, "material")
    ET.SubElement(mat, "ambient").text = rgba_str(rgba)
    ET.SubElement(mat, "diffuse").text = rgba_str(rgba)
    pbr = ET.SubElement(mat, "pbr")
    metal = ET.SubElement(pbr, "metal")
    ET.SubElement(metal, "roughness").text = str(roughness)
    ET.SubElement(metal, "metalness").text = str(metallic)
    if texture_prefix:
        ET.SubElement(metal, "albedo_map").text = f"../assets/textures/{texture_prefix}_albedo.png"
        ET.SubElement(metal, "roughness_map").text = f"../assets/textures/{texture_prefix}_roughness.png"
        ET.SubElement(metal, "normal_map").text = f"../assets/textures/{texture_prefix}_normal.png"


def _add_sdf_box_model(
    parent: ET.Element,
    name: str,
    pose: tuple[float, float, float, float, float, float],
    size: tuple[float, float, float],
    rgba: tuple[float, float, float, float],
    roughness: float = 0.6,
    metallic: float = 0.0,
    friction: float = 0.8,
    static: bool = True,
    texture_prefix: str | None = None,
) -> None:
    model = ET.SubElement(parent, "model", name=name)
    ET.SubElement(model, "static").text = "true" if static else "false"
    ET.SubElement(model, "pose").text = " ".join(str(round(v, 4)) for v in pose)
    link = ET.SubElement(model, "link", name="link")

    # Layer 1: Fast Primitive Collision Shell
    col = ET.SubElement(link, "collision", name="collision")
    cgeom = ET.SubElement(col, "geometry")
    cbox = ET.SubElement(cgeom, "box")
    ET.SubElement(cbox, "size").text = f"{size[0]} {size[1]} {size[2]}"
    surf = ET.SubElement(col, "surface")
    fric = ET.SubElement(surf, "friction")
    ode = ET.SubElement(fric, "ode")
    ET.SubElement(ode, "mu").text = str(friction)
    ET.SubElement(ode, "mu2").text = str(friction)

    # Layer 2: PBR Visual Shell (with real procedural PNG maps when available)
    vis = ET.SubElement(link, "visual", name="visual")
    vgeom = ET.SubElement(vis, "geometry")
    vbox = ET.SubElement(vgeom, "box")
    ET.SubElement(vbox, "size").text = f"{size[0]} {size[1]} {size[2]}"
    _attach_sdf_pbr(vis, rgba, roughness, metallic, texture_prefix=texture_prefix)


def _add_sdf_mesh_model(
    parent: ET.Element,
    name: str,
    pose: tuple[float, float, float, float, float, float],
    col_size: tuple[float, float, float],
    mesh_file: str,
    rgba: tuple[float, float, float, float],
    roughness: float = 0.6,
    metallic: float = 0.0,
    friction: float = 0.8,
    static: bool = True,
    mesh_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    col_z_offset: float = 0.0,
    texture_prefix: str | None = None,
) -> None:
    """3-Layer Modular Asset: Fast Box Collision + Real .OBJ 3D Visual Mesh + PBR Material."""
    model = ET.SubElement(parent, "model", name=name)
    ET.SubElement(model, "static").text = "true" if static else "false"
    ET.SubElement(model, "pose").text = " ".join(str(round(v, 4)) for v in pose)
    link = ET.SubElement(model, "link", name="link")

    col = ET.SubElement(link, "collision", name="collision")
    if abs(col_z_offset) > 1e-4:
        ET.SubElement(col, "pose").text = f"0 0 {round(col_z_offset, 4)} 0 0 0"
    cgeom = ET.SubElement(col, "geometry")
    cbox = ET.SubElement(cgeom, "box")
    ET.SubElement(cbox, "size").text = f"{col_size[0]} {col_size[1]} {col_size[2]}"
    surf = ET.SubElement(col, "surface")
    fric = ET.SubElement(surf, "friction")
    ode = ET.SubElement(fric, "ode")
    ET.SubElement(ode, "mu").text = str(friction)
    ET.SubElement(ode, "mu2").text = str(friction)

    vis = ET.SubElement(link, "visual", name="visual")
    vgeom = ET.SubElement(vis, "geometry")
    vmesh = ET.SubElement(vgeom, "mesh")
    ET.SubElement(vmesh, "uri").text = f"../assets/meshes/{mesh_file}"
    ET.SubElement(vmesh, "scale").text = f"{mesh_scale[0]} {mesh_scale[1]} {mesh_scale[2]}"
    _attach_sdf_pbr(vis, rgba, roughness, metallic, texture_prefix=texture_prefix)


def build_gazebo_sdf(
    society: dict[str, Any],
    assets: dict[str, Any],
    instances: dict[str, list[dict[str, Any]]],
    lighting_key: str = "hyderabad_noon",
) -> Path:
    """Export valid Gazebo Harmonic SDF 1.9 world file with real .obj meshes, PBR maps & system plugins."""
    sdf = ET.Element("sdf", version="1.9")
    world = ET.SubElement(sdf, "world", name=society["world_name"])

    # Gazebo Harmonic core system plugins
    for filename, pname in [
        ("gz-sim-physics-system", "gz::sim::systems::Physics"),
        ("gz-sim-user-commands-system", "gz::sim::systems::UserCommands"),
        ("gz-sim-scene-broadcaster-system", "gz::sim::systems::SceneBroadcaster"),
        ("gz-sim-sensors-system", "gz::sim::systems::Sensors"),
        ("gz-sim-imu-system", "gz::sim::systems::Imu"),
    ]:
        pl = ET.SubElement(world, "plugin", filename=filename, name=pname)
        if "sensors" in filename:
            ET.SubElement(pl, "render_engine").text = "ogre2"

    # Physics tuned for 4-wheel mobile robotics
    physics = ET.SubElement(world, "physics", name="default_physics", type="ode")
    ET.SubElement(physics, "max_step_size").text = "0.004"
    ET.SubElement(physics, "real_time_factor").text = "1.0"

    # Lighting preset
    preset = society["lighting_presets"][lighting_key]
    sun = ET.SubElement(world, "light", type="directional", name="hyderabad_sun")
    ET.SubElement(sun, "cast_shadows").text = "true"
    elev_rad = math.radians(max(5.0, preset["sun_elevation_deg"]))
    ET.SubElement(sun, "direction").text = (
        f"{round(-math.cos(elev_rad), 3)} -0.25 {round(-math.sin(elev_rad), 3)}"
    )
    intensity = round(min(1.0, preset["sun_lux"] / 100000.0), 3)
    ET.SubElement(sun, "diffuse").text = f"{intensity} {round(intensity * 0.96, 3)} {round(intensity * 0.9, 3)} 1"

    site = society["site_m"]
    w, d = site["width_x"], site["depth_y"]
    b1_z = site["basement_z"]
    f12_z = site["floor_12_z"]

    # Ground / Podium interlocking paver deck (with PBR albedo/roughness/normal maps)
    paver = assets["surfaces"]["interlocking_paver"]
    _add_sdf_box_model(
        world,
        "podium_ground_slab",
        (w / 2.0, d / 2.0, -0.15, 0, 0, 0),
        (w, d, 0.30),
        hex_to_rgba(paver["albedo_hex"]),
        roughness=paver["roughness"],
        friction=paver["friction"],
        texture_prefix="interlocking_paver",
    )

    # Continuous Basement B1 epoxy slab
    epoxy = assets["surfaces"]["basement_epoxy"]
    _add_sdf_box_model(
        world,
        "basement_b1_slab",
        (w / 2.0, d / 2.0, b1_z - 0.15, 0, 0, 0),
        (260.0, 240.0, 0.30),
        hex_to_rgba(epoxy["albedo_hex"]),
        roughness=epoxy["roughness"],
        friction=epoxy["friction"],
        texture_prefix="basement_epoxy",
    )

    # 8 High-Rise Towers + Polished Granite Ground Lobbies + Real 3D Frameless Glass Doors
    granite = assets["surfaces"]["polished_granite_lobby"]
    glass = assets["assets"]["glass_lobby_door"]
    for t in society["towers"]:
        tower_h = t["floors"] * 3.1
        _add_sdf_box_model(
            world,
            f"tower_{t['id']}",
            (t["x"], t["y"], tower_h / 2.0, 0, 0, 0),
            (t["w"], t["d"], tower_h),
            hex_to_rgba("#d8d3c8"),
            roughness=0.72,
            texture_prefix="tower_facade",
        )
        lx, ly = t["lobby_xy"]
        _add_sdf_box_model(
            world,
            f"lobby_granite_{t['id']}",
            (lx, ly, 0.01, 0, 0, 0),
            (12.0, 6.0, 0.02),
            hex_to_rgba(granite["albedo_hex"]),
            roughness=granite["roughness"],
            friction=granite["friction"],
            texture_prefix="polished_granite",
        )
        _add_sdf_mesh_model(
            world,
            f"glass_door_{t['id']}",
            (lx, ly + (2.5 if t["y"] < 140 else -2.5), 0.0, 0, 0, 0),
            (glass["dimensions_m"]["width"], glass["dimensions_m"]["length"], glass["dimensions_m"]["height"]),
            "glass_lobby_door.obj",
            hex_to_rgba(glass["pbr"]["albedo_hex"], glass["pbr"]["opacity"]),
            roughness=glass["pbr"]["roughness"],
            metallic=glass["pbr"]["metallic"],
            static=False,
            col_z_offset=glass["dimensions_m"]["height"] / 2.0,
        )

    # Clubhouse, Central Park, Kids Zone & Service Gate Hub
    amen = society["podium_amenities"]
    ch = amen["clubhouse"]
    _add_sdf_box_model(
        world,
        "clubhouse",
        (ch["x"], ch["y"], ch["height"] / 2.0, 0, 0, 0),
        (ch["w"], ch["d"], ch["height"]),
        hex_to_rgba("#cbd5e1"),
        roughness=0.55,
        texture_prefix="tower_facade",
    )
    pool = amen["swimming_pool"]
    _add_sdf_box_model(
        world,
        "swimming_pool",
        (pool["x"], pool["y"], 0.02, 0, 0, 0),
        (pool["w"], pool["d"], 0.04),
        hex_to_rgba("#0ea5e9", 0.85),
        roughness=0.05,
    )
    park = amen["central_park"]
    _add_sdf_box_model(
        world,
        "central_park_lawn",
        (park["x"], park["y"], 0.03, 0, 0, 0),
        (park["w"], park["d"], 0.06),
        hex_to_rgba(assets["surfaces"]["landscaped_lawn"]["albedo_hex"]),
        roughness=0.95,
    )
    retail = society["gates_and_hubs"]["gate_retail_strip"]
    _add_sdf_box_model(
        world,
        "gate_retail_supermarket",
        (retail["x"], retail["y"], 2.5, 0, 0, 0),
        (retail["width"], retail["depth"], 5.0),
        hex_to_rgba("#f1f5f9"),
        roughness=0.5,
    )
    locker = society["gates_and_hubs"]["gate_smart_lockers"]
    l_spec = assets["assets"]["smart_locker_bank"]
    _add_sdf_mesh_model(
        world,
        "gate_smart_locker_bank",
        (locker["x"], locker["y"], 0.0, 0, 0, 0),
        (l_spec["dimensions_m"]["width"], l_spec["dimensions_m"]["length"], l_spec["dimensions_m"]["height"]),
        "smart_locker_bank.obj",
        hex_to_rgba(l_spec["pbr"]["albedo_hex"]),
        roughness=l_spec["pbr"]["roughness"],
        metallic=l_spec["pbr"]["metallic"],
        col_z_offset=l_spec["dimensions_m"]["height"] / 2.0,
    )

    # 1:10 Basement Ramps & Accessible Podium Ramp
    asphalt = assets["surfaces"]["asphalt_ramp"]
    for ramp in society["ramps"]:
        x1, y1, z1 = ramp["start_xyz"]
        x2, y2, z2 = ramp["end_xyz"]
        dx, dy, dz = x2 - x1, y2 - y1, z2 - z1
        horiz = math.hypot(dx, dy)
        length = math.hypot(horiz, dz)
        pitch = -math.atan2(dz, horiz)
        yaw = math.atan2(dy, dx)
        _add_sdf_box_model(
            world,
            ramp["id"],
            ((x1 + x2) / 2.0, (y1 + y2) / 2.0, (z1 + z2) / 2.0 - 0.1, 0.0, pitch, yaw),
            (length, ramp["width"], 0.2),
            hex_to_rgba(asphalt["albedo_hex"]),
            roughness=asphalt["roughness"],
            friction=asphalt["friction"],
        )

    # Speed Breakers (7.5 cm beveled 3D wedge mesh + yellow-black PBR map)
    sb_spec = assets["assets"]["speed_breaker"]
    for sb in society["speed_breakers"]:
        _add_sdf_mesh_model(
            world,
            sb["id"],
            (sb["x"], sb["y"], 0.0, 0, 0, math.radians(sb["yaw_deg"])),
            (sb_spec["dimensions_m"]["width"], sb_spec["dimensions_m"]["length"], sb["height_m"]),
            "speed_breaker_wedge.obj",
            hex_to_rgba(sb_spec["pbr"]["accent_band_hex"]),
            roughness=sb_spec["pbr"]["roughness"],
            friction=sb_spec["collision"]["friction"],
            col_z_offset=sb["height_m"] / 2.0,
            texture_prefix="speed_breaker",
        )

    # Basement B1 Structural Pillars (3D mesh with yellow-black safety band texture)
    p_spec = assets["assets"]["basement_pillar"]
    pd = p_spec["dimensions_m"]
    for p in instances["pillars"]:
        _add_sdf_mesh_model(
            world,
            f"pillar_{p['id']}",
            (p["x"], p["y"], p["z"], 0, 0, 0),
            (pd["width"], pd["length"], pd["height"]),
            "basement_pillar.obj",
            hex_to_rgba(p_spec["pbr"]["albedo_hex"]),
            roughness=p_spec["pbr"]["roughness"],
            col_z_offset=pd["height"] / 2.0,
            texture_prefix="basement_pillar",
        )

    # Parked Indian SUVs in Basement B1 (multi-part 3D SUV mesh!)
    suv_spec = assets["assets"]["indian_suv"]
    sd = suv_spec["dimensions_m"]
    for suv in instances["parked_suvs"]:
        _add_sdf_mesh_model(
            world,
            suv["id"],
            (suv["x"], suv["y"], suv["z"], 0, 0, math.radians(suv["yaw_deg"])),
            (sd["length"], sd["width"], sd["height"]),
            "indian_suv.obj",
            hex_to_rgba(suv["color"]),
            roughness=suv_spec["pbr"]["roughness"],
            metallic=suv_spec["pbr"]["metallic"],
            static=True,
            col_z_offset=sd["height"] / 2.0,
        )

    # Encroaching Scooters (3D scooter mesh!)
    sc_spec = assets["assets"]["parked_scooter"]
    scd = sc_spec["dimensions_m"]
    for sc in instances["scooters"]:
        _add_sdf_mesh_model(
            world,
            sc["id"],
            (sc["x"], sc["y"], sc["z"], 0, 0, math.radians(sc["yaw_deg"])),
            (scd["length"], scd["width"], scd["height"]),
            "parked_scooter.obj",
            hex_to_rgba(sc["color"]),
            roughness=sc_spec["pbr"]["roughness"],
            metallic=sc_spec["pbr"]["metallic"],
            static=True,
            col_z_offset=scd["height"] / 2.0,
        )

    # Reflective Water Puddles
    pud_spec = assets["assets"]["water_puddle"]
    pud_d = pud_spec["dimensions_m"]
    for pud in instances["puddles"]:
        _add_sdf_box_model(
            world,
            pud["id"],
            (pud["x"], pud["y"], pud["z"] + 0.008, 0, 0, 0),
            (pud_d["width"] * pud["scale"], pud_d["length"] * pud["scale"], 0.015),
            hex_to_rgba(pud_spec["pbr"]["albedo_hex"], pud_spec["pbr"]["opacity"]),
            roughness=pud_spec["pbr"]["roughness"],
            friction=pud_spec["collision"]["friction"],
        )

    # Representative Tower 1 Floor 12 Corridor (Z = 38.0 m) + Service Lift + Shoe Racks & Plants!
    f12 = society["representative_floor_12"]
    vitr = assets["surfaces"]["vitrified_corridor_tile"]
    _add_sdf_box_model(
        world,
        "f12_corridor_floor",
        (f12["corridor_length_m"] / 2.0, 0.0, f12_z - 0.1, 0, 0, 0),
        (f12["corridor_length_m"], f12["corridor_width_m"] + 0.4, 0.2),
        hex_to_rgba(vitr["albedo_hex"]),
        roughness=vitr["roughness"],
        friction=vitr["friction"],
        texture_prefix="vitrified_corridor",
    )
    _add_sdf_box_model(
        world,
        "f12_service_lift_cabin_floor",
        (14.0, -2.1, f12_z - 0.1, 0, 0, 0),
        (f12["service_lift_cabin_m"]["width"], f12["service_lift_cabin_m"]["depth"], 0.2),
        hex_to_rgba("#334155"),
        roughness=0.25,
        metallic=0.6,
    )
    for cl in instances["corridor_clutter"]:
        is_shoe = cl["asset"] == "corridor_shoe_rack"
        mesh_f = "corridor_shoe_rack.obj" if is_shoe else "potted_plant.obj"
        csize = (0.85, 0.36, 0.95) if is_shoe else (0.40, 0.40, 0.80)
        rgba = hex_to_rgba("#78350f") if is_shoe else hex_to_rgba("#15803d")
        _add_sdf_mesh_model(
            world,
            f"f12_{cl['id']}",
            (cl["x"], cl["y"], cl["z"], 0, 0, 0),
            csize,
            mesh_f,
            rgba,
            roughness=0.72,
            col_z_offset=csize[2] / 2.0,
        )

    out_path = EXPORTS_DIR / "gazebo" / "deccan_heights_b1_podium.sdf"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(sdf, space="  ")
    ET.ElementTree(sdf).write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def build_hydbot_urdf(robot: dict[str, Any]) -> Path:
    """Export ROS 2 / Gazebo URDF for HydBot-4W referencing 3D .obj meshes, 6 cameras, IMU & 8 ultrasonics."""
    urdf = ET.Element("robot", name="hydbot_4w")
    d = robot["dimensions_m"]
    m = robot["mass_distribution"]
    dt = robot["drivetrain"]

    ET.SubElement(urdf, "link", name="base_footprint")

    # Heavy low chassis link (battery + steel base in bottom 25 cm -> ultra-low CG)
    base_link = ET.SubElement(urdf, "link", name="base_link")
    inertial = ET.SubElement(base_link, "inertial")
    ET.SubElement(inertial, "origin", xyz=f"0 0 {m['center_of_gravity_height_m']}", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=str(m["empty_mass_kg"]))
    ixx = round((m["empty_mass_kg"] / 12.0) * (d["width"] ** 2 + d["height"] ** 2), 4)
    iyy = round((m["empty_mass_kg"] / 12.0) * (d["length"] ** 2 + d["height"] ** 2), 4)
    izz = round((m["empty_mass_kg"] / 12.0) * (d["length"] ** 2 + d["width"] ** 2), 4)
    ET.SubElement(inertial, "inertia", ixx=str(ixx), ixy="0", ixz="0", iyy=str(iyy), iyz="0", izz=str(izz))

    # Real 3D Chamfered HydBot-4W Body Shell Mesh
    vis_body = ET.SubElement(base_link, "visual", name="hydbot_4w_shell_mesh")
    ET.SubElement(vis_body, "origin", xyz="0 0 0", rpy="0 0 0")
    g_body = ET.SubElement(vis_body, "geometry")
    ET.SubElement(g_body, "mesh", filename="../assets/meshes/hydbot_4w_body.obj", scale="1 1 1")
    m_body = ET.SubElement(vis_body, "material", name="pearl_white_shell")
    ET.SubElement(m_body, "color", rgba="0.94 0.96 0.98 1.0")

    # Fast single collision box for the main body
    col = ET.SubElement(base_link, "collision", name="body_collision")
    ET.SubElement(
        col,
        "origin",
        xyz=f"0 0 {round(d['ground_clearance'] + (d['height'] - d['ground_clearance']) / 2.0, 3)}",
        rpy="0 0 0",
    )
    gc = ET.SubElement(col, "geometry")
    ET.SubElement(gc, "box", size=f"{d['length']} {d['width']} {round(d['height'] - d['ground_clearance'], 3)}")

    j_root = ET.SubElement(urdf, "joint", name="base_footprint_joint", type="fixed")
    ET.SubElement(j_root, "parent", link="base_footprint")
    ET.SubElement(j_root, "child", link="base_link")
    ET.SubElement(j_root, "origin", xyz="0 0 0", rpy="0 0 0")

    # 4 Independent 4WS Zero-Scrub Steering + Hub Drive Wheels (Non-Marking Grey TPR 3D Mesh)
    w_rad = round(dt["wheel_diameter_m"] / 2.0, 4)
    w_wid = dt["wheel_width_m"]
    hx = round(d["wheelbase"] / 2.0, 4)
    hy = round(d["track_width"] / 2.0, 4)
    wheel_coords = [
        ("fl", hx, hy),
        ("fr", hx, -hy),
        ("rl", -hx, hy),
        ("rr", -hx, -hy),
    ]
    for wname, wx, wy in wheel_coords:
        steer_link = ET.SubElement(urdf, "link", name=f"steer_{wname}_link")
        s_in = ET.SubElement(steer_link, "inertial")
        ET.SubElement(s_in, "mass", value="0.8")
        ET.SubElement(s_in, "inertia", ixx="0.002", ixy="0", ixz="0", iyy="0.002", iyz="0", izz="0.002")

        sj = ET.SubElement(urdf, "joint", name=f"steer_{wname}_joint", type="revolute")
        ET.SubElement(sj, "parent", link="base_link")
        ET.SubElement(sj, "child", link=f"steer_{wname}_link")
        ET.SubElement(sj, "origin", xyz=f"{wx} {wy} {w_rad}", rpy="0 0 0")
        ET.SubElement(sj, "axis", xyz="0 0 1")
        ET.SubElement(sj, "limit", lower="-1.5708", upper="1.5708", effort="25.0", velocity="3.0")

        w_link = ET.SubElement(urdf, "link", name=f"wheel_{wname}_link")
        w_in = ET.SubElement(w_link, "inertial")
        ET.SubElement(w_in, "mass", value="2.2")
        ET.SubElement(w_in, "inertia", ixx="0.01", ixy="0", ixz="0", iyy="0.016", iyz="0", izz="0.01")
        wv = ET.SubElement(w_link, "visual")
        ET.SubElement(wv, "origin", xyz="0 0 0", rpy="0 0 0")
        wvg = ET.SubElement(wv, "geometry")
        ET.SubElement(wvg, "mesh", filename="../assets/meshes/hydbot_4w_wheel.obj", scale="1 1 1")
        wvm = ET.SubElement(wv, "material", name="non_marking_grey_tpr")
        ET.SubElement(wvm, "color", rgba="0.48 0.52 0.56 1.0")
        wc = ET.SubElement(w_link, "collision")
        ET.SubElement(wc, "origin", xyz="0 0 0", rpy="1.5708 0 0")
        wcg = ET.SubElement(wc, "geometry")
        ET.SubElement(wcg, "cylinder", radius=str(w_rad), length=str(w_wid))

        wj = ET.SubElement(urdf, "joint", name=f"wheel_{wname}_joint", type="continuous")
        ET.SubElement(wj, "parent", link=f"steer_{wname}_link")
        ET.SubElement(wj, "child", link=f"wheel_{wname}_link")
        ET.SubElement(wj, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(wj, "axis", xyz="0 1 0")

    # 6 Global-Shutter Primary Cameras (Front Stereo, Rear Stereo, Left/Right Wide BEV)
    for cam in robot["sensors"]["primary_cameras"]:
        cid = cam["id"]
        clink = ET.SubElement(urdf, "link", name=f"{cid}_link")
        cvis = ET.SubElement(clink, "visual")
        cg = ET.SubElement(cvis, "geometry")
        ET.SubElement(cg, "box", size="0.03 0.04 0.03")
        cm = ET.SubElement(cvis, "material", name="camera_lens")
        ET.SubElement(cm, "color", rgba="0.06 0.09 0.14 1.0")

        cj = ET.SubElement(urdf, "joint", name=f"{cid}_joint", type="fixed")
        ET.SubElement(cj, "parent", link="base_link")
        ET.SubElement(cj, "child", link=f"{cid}_link")
        x, y, z = cam["xyz_m"]
        r, p, yaw = [round(math.radians(a), 4) for a in cam["rpy_deg"]]
        ET.SubElement(cj, "origin", xyz=f"{x} {y} {z}", rpy=f"{r} {p} {yaw}")

        gz = ET.SubElement(urdf, "gazebo", reference=f"{cid}_link")
        sens = ET.SubElement(gz, "sensor", name=cid, type="camera")
        ET.SubElement(sens, "update_rate").text = str(cam["fps"])
        ET.SubElement(sens, "topic").text = f"/hydbot/{cid}/image_raw"
        cam_el = ET.SubElement(sens, "camera")
        ET.SubElement(cam_el, "horizontal_fov").text = str(round(math.radians(cam["hfov_deg"]), 4))
        img = ET.SubElement(cam_el, "image")
        ET.SubElement(img, "width").text = str(cam["res"][0])
        ET.SubElement(img, "height").text = str(cam["res"][1])
        ET.SubElement(img, "format").text = "R8G8B8"
        clip = ET.SubElement(cam_el, "clip")
        ET.SubElement(clip, "near").text = "0.08"
        ET.SubElement(clip, "far").text = "60.0"

    # 8 Ultrasonic Bumper Sensors (Frameless Glass Lobby Door Hard-Stop Protection!)
    ultra_mounts = [
        (0, 0.33, 0.14, 0.0),
        (1, 0.33, -0.14, 0.0),
        (2, 0.22, 0.25, 0.7854),
        (3, 0.22, -0.25, -0.7854),
        (4, -0.22, 0.25, 2.3562),
        (5, -0.22, -0.25, -2.3562),
        (6, -0.33, 0.14, 3.1416),
        (7, -0.33, -0.14, 3.1416),
    ]
    for uid, ux, uy, uyaw in ultra_mounts:
        uname = f"ultrasonic_{uid}"
        ET.SubElement(urdf, "link", name=f"{uname}_link")
        uj = ET.SubElement(urdf, "joint", name=f"{uname}_joint", type="fixed")
        ET.SubElement(uj, "parent", link="base_link")
        ET.SubElement(uj, "child", link=f"{uname}_link")
        ET.SubElement(uj, "origin", xyz=f"{ux} {uy} 0.24", rpy=f"0 0 {uyaw}")

        ugz = ET.SubElement(urdf, "gazebo", reference=f"{uname}_link")
        usens = ET.SubElement(ugz, "sensor", name=uname, type="gpu_lidar")
        ET.SubElement(usens, "update_rate").text = "20"
        ET.SubElement(usens, "topic").text = f"/hydbot/{uname}/range"
        lidar = ET.SubElement(usens, "lidar")
        scan = ET.SubElement(lidar, "scan")
        horiz = ET.SubElement(scan, "horizontal")
        ET.SubElement(horiz, "samples").text = "5"
        ET.SubElement(horiz, "min_angle").text = "-0.22"
        ET.SubElement(horiz, "max_angle").text = "0.22"
        rng = ET.SubElement(lidar, "range")
        ET.SubElement(rng, "min").text = "0.05"
        ET.SubElement(rng, "max").text = "2.50"

    # 200 Hz IMU Sensor Link (Bridges 1.2s HDR exposure swing on 1:10 basement ramps!)
    ET.SubElement(urdf, "link", name="imu_link")
    ij = ET.SubElement(urdf, "joint", name="imu_joint", type="fixed")
    ET.SubElement(ij, "parent", link="base_link")
    ET.SubElement(ij, "child", link="imu_link")
    ET.SubElement(ij, "origin", xyz="0 0 0.28", rpy="0 0 0")
    igz = ET.SubElement(urdf, "gazebo", reference="imu_link")
    isens = ET.SubElement(igz, "sensor", name="imu_sensor", type="imu")
    ET.SubElement(isens, "always_on").text = "1"
    ET.SubElement(isens, "update_rate").text = "200"
    ET.SubElement(isens, "topic").text = "/hydbot/imu/data"

    # Gazebo Odometry & Joint State Publisher Plugin
    gz_ctrl = ET.SubElement(urdf, "gazebo")
    odom_pl = ET.SubElement(
        gz_ctrl,
        "plugin",
        filename="gz-sim-odometry-publisher-system",
        name="gz::sim::systems::OdometryPublisher",
    )
    ET.SubElement(odom_pl, "odom_frame").text = "odom"
    ET.SubElement(odom_pl, "robot_base_frame").text = "base_footprint"
    ET.SubElement(odom_pl, "odom_topic").text = "/hydbot/odom"

    out_path = EXPORTS_DIR / "robot" / "hydbot_4w.urdf"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(urdf, space="  ")
    ET.ElementTree(urdf).write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def build_isaac_usda(
    society: dict[str, Any], assets: dict[str, Any], instances: dict[str, list[dict[str, Any]]]
) -> Path:
    """Export valid OpenUSD ASCII (.usda) stage with UsdUVTexture PBR shaders, Floor 12 & AI semantic labels."""
    lines = [
        "#usda 1.0",
        "(",
        '    doc = "DeccanHeights_Sim — Camera-First 20-Acre West Hyderabad Gated Society (Isaac Sim Ready)"',
        "    metersPerUnit = 1.0",
        '    upAxis = "Z"',
        ")",
        "",
        'def Xform "World" {',
        '    def Scope "Looks" {',
    ]

    # PBR Material Definitions wired with real UsdUVTexture PNG maps where generated
    mat_defs = [
        ("PaverMat", assets["surfaces"]["interlocking_paver"]["albedo_hex"], 0.88, 0.0, 1.0, "interlocking_paver"),
        ("EpoxyMat", assets["surfaces"]["basement_epoxy"]["albedo_hex"], 0.38, 0.05, 1.0, "basement_epoxy"),
        ("GraniteLobbyMat", assets["surfaces"]["polished_granite_lobby"]["albedo_hex"], 0.08, 0.1, 1.0, "polished_granite"),
        ("VitrifiedTileMat", assets["surfaces"]["vitrified_corridor_tile"]["albedo_hex"], 0.14, 0.05, 1.0, "vitrified_corridor"),
        ("GlassDoorMat", assets["assets"]["glass_lobby_door"]["pbr"]["albedo_hex"], 0.04, 0.1, 0.18, None),
        ("PuddleMat", assets["assets"]["water_puddle"]["pbr"]["albedo_hex"], 0.02, 0.15, 0.65, None),
        ("SpeedBreakerMat", assets["assets"]["speed_breaker"]["pbr"]["accent_band_hex"], 0.75, 0.0, 1.0, "speed_breaker"),
        ("PillarMat", assets["assets"]["basement_pillar"]["pbr"]["albedo_hex"], 0.82, 0.05, 1.0, "basement_pillar"),
        ("TowerMat", "#d8d3c8", 0.72, 0.0, 1.0, "tower_facade"),
        ("ClutterWoodMat", "#78350f", 0.78, 0.0, 1.0, None),
        ("PlantFoliageMat", "#15803d", 0.85, 0.0, 1.0, None),
    ]
    for mname, hex_c, rough, metal, opac, tex_prefix in mat_defs:
        r, g, b, _ = hex_to_rgba(hex_c)
        lines.append(f'        def Material "{mname}" {{')
        lines.append(f"            token outputs:surface.connect = </World/Looks/{mname}/Shader.outputs:surface>")
        if tex_prefix:
            lines.extend(
                [
                    '            def Shader "STReader" {',
                    '                uniform token info:id = "UsdPrimvarReader_float2"',
                    '                token inputs:varname = "st"',
                    "                float2 outputs:result",
                    "            }",
                    '            def Shader "AlbedoTex" {',
                    '                uniform token info:id = "UsdUVTexture"',
                    f'                asset inputs:file = @../assets/textures/{tex_prefix}_albedo.png@',
                    f"                float2 inputs:st.connect = </World/Looks/{mname}/STReader.outputs:result>",
                    '                token inputs:wrapS = "repeat"',
                    '                token inputs:wrapT = "repeat"',
                    "                float3 outputs:rgb",
                    "            }",
                    '            def Shader "RoughnessTex" {',
                    '                uniform token info:id = "UsdUVTexture"',
                    f'                asset inputs:file = @../assets/textures/{tex_prefix}_roughness.png@',
                    f"                float2 inputs:st.connect = </World/Looks/{mname}/STReader.outputs:result>",
                    '                token inputs:wrapS = "repeat"',
                    '                token inputs:wrapT = "repeat"',
                    "                float outputs:r",
                    "            }",
                ]
            )
        lines.append('            def Shader "Shader" {')
        lines.append('                uniform token info:id = "UsdPreviewSurface"')
        if tex_prefix:
            lines.append(f"                color3f inputs:diffuseColor.connect = </World/Looks/{mname}/AlbedoTex.outputs:rgb>")
            lines.append(f"                float inputs:roughness.connect = </World/Looks/{mname}/RoughnessTex.outputs:r>")
        else:
            lines.append(f"                color3f inputs:diffuseColor = ({r}, {g}, {b})")
            lines.append(f"                float inputs:roughness = {rough}")
        lines.extend(
            [
                f"                float inputs:metallic = {metal}",
                f"                float inputs:opacity = {opac}",
                "                token outputs:surface",
                "            }",
                "        }",
            ]
        )
    lines.append("    }")

    # Ground + Basement slabs
    site = society["site_m"]
    lines.extend(
        [
            '    def Cube "PodiumGround" (',
            '        customData = { string semantic_class = "drivable_paver"; int semantic_id = 20 }',
            "    ) {",
            "        double size = 1.0",
            f"        double3 xformOp:translate = ({site['width_x']/2}, {site['depth_y']/2}, -0.15)",
            f"        float3 xformOp:scale = ({site['width_x']}, {site['depth_y']}, 0.3)",
            '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
            "        rel material:binding = </World/Looks/PaverMat>",
            "    }",
            '    def Cube "BasementB1" (',
            '        customData = { string semantic_class = "basement_epoxy"; int semantic_id = 21 }',
            "    ) {",
            "        double size = 1.0",
            f"        double3 xformOp:translate = ({site['width_x']/2}, {site['depth_y']/2}, {site['basement_z'] - 0.15})",
            "        float3 xformOp:scale = (260.0, 240.0, 0.3)",
            '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
            "        rel material:binding = </World/Looks/EpoxyMat>",
            "    }",
        ]
    )

    # Towers + Granite Lobbies + Frameless Glass Doors
    lines.append('    def Xform "Towers" {')
    for t in society["towers"]:
        th = t["floors"] * 3.1
        lx, ly = t["lobby_xy"]
        lines.extend(
            [
                f'        def Cube "{t["id"]}" (',
                '            customData = { string semantic_class = "building_tower"; int semantic_id = 30 }',
                "        ) {",
                "            double size = 1.0",
                f"            double3 xformOp:translate = ({t['x']}, {t['y']}, {round(th/2, 2)})",
                f"            float3 xformOp:scale = ({t['w']}, {t['d']}, {round(th, 2)})",
                '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
                "            rel material:binding = </World/Looks/TowerMat>",
                "        }",
                f'        def Cube "{t["id"]}_GraniteLobby" (',
                '            customData = { string semantic_class = "reflective_granite"; int semantic_id = 22 }',
                "        ) {",
                "            double size = 1.0",
                f"            double3 xformOp:translate = ({lx}, {ly}, 0.01)",
                "            float3 xformOp:scale = (12.0, 6.0, 0.02)",
                '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
                "            rel material:binding = </World/Looks/GraniteLobbyMat>",
                "        }",
                f'        def Cube "{t["id"]}_GlassDoor" (',
                '            customData = { string semantic_class = "glass_door"; int semantic_id = 6 }',
                "        ) {",
                "            double size = 1.0",
                f"            double3 xformOp:translate = ({lx}, {ly + (2.5 if t['y'] < 140 else -2.5)}, 1.2)",
                "            float3 xformOp:scale = (1.4, 0.04, 2.4)",
                '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
                "            rel material:binding = </World/Looks/GlassDoorMat>",
                "        }",
            ]
        )
    lines.append("    }")

    # Speed Breakers
    lines.append('    def Xform "SpeedBreakers" {')
    for sb in society["speed_breakers"]:
        lines.extend(
            [
                f'        def Cube "{sb["id"]}" (',
                '            customData = { string semantic_class = "speed_breaker"; int semantic_id = 4 }',
                "        ) {",
                "            double size = 1.0",
                f"            double3 xformOp:translate = ({sb['x']}, {sb['y']}, {sb['height_m']/2})",
                f"            float3 xformOp:rotateXYZ = (0, 0, {sb['yaw_deg']})",
                f"            float3 xformOp:scale = (6.0, 0.38, {sb['height_m']})",
                '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]',
                "            rel material:binding = </World/Looks/SpeedBreakerMat>",
                "        }",
            ]
        )
    lines.append("    }")

    # Basement Pillars
    lines.append('    def Xform "BasementPillars" {')
    for p in instances["pillars"]:
        safe_id = p["id"].replace("-", "_")
        lines.extend(
            [
                f'        def Cube "{safe_id}" (',
                f'            customData = {{ string semantic_class = "pillar"; int semantic_id = 1; string pillar_code = "{p["id"]}" }}',
                "        ) {",
                "            double size = 1.0",
                f"            double3 xformOp:translate = ({p['x']}, {p['y']}, {round(p['z'] + 1.7, 2)})",
                "            float3 xformOp:scale = (0.75, 0.75, 3.4)",
                '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
                "            rel material:binding = </World/Looks/PillarMat>",
                "        }",
            ]
        )
    lines.append("    }")

    # Puddles
    lines.append('    def Xform "WaterPuddles" {')
    for pud in instances["puddles"]:
        lines.extend(
            [
                f'        def Cube "{pud["id"]}" (',
                '            customData = { string semantic_class = "puddle"; int semantic_id = 7 }',
                "        ) {",
                "            double size = 1.0",
                f"            double3 xformOp:translate = ({pud['x']}, {pud['y']}, {round(pud['z'] + 0.008, 3)})",
                f"            float3 xformOp:scale = ({round(2.6 * pud['scale'], 2)}, {round(1.9 * pud['scale'], 2)}, 0.015)",
                '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
                "            rel material:binding = </World/Looks/PuddleMat>",
                "        }",
            ]
        )
    lines.append("    }")

    # Representative Floor 12 Corridor (Z = 38.0 m) + Clutter
    f12 = society["representative_floor_12"]
    f12_z = site["floor_12_z"]
    lines.extend(
        [
            '    def Xform "Floor12Corridor" {',
            '        def Cube "CorridorFloor" (',
            '            customData = { string semantic_class = "vitrified_corridor"; int semantic_id = 23 }',
            "        ) {",
            "            double size = 1.0",
            f"            double3 xformOp:translate = ({f12['corridor_length_m']/2}, 0.0, {f12_z - 0.1})",
            f"            float3 xformOp:scale = ({f12['corridor_length_m']}, {f12['corridor_width_m'] + 0.4}, 0.2)",
            '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
            "            rel material:binding = </World/Looks/VitrifiedTileMat>",
            "        }",
        ]
    )
    for cl in instances["corridor_clutter"]:
        is_shoe = cl["asset"] == "corridor_shoe_rack"
        mat_ref = "ClutterWoodMat" if is_shoe else "PlantFoliageMat"
        sx, sy, sz = (0.85, 0.36, 0.95) if is_shoe else (0.40, 0.40, 0.80)
        lines.extend(
            [
                f'        def Cube "{cl["id"]}" (',
                f'            customData = {{ string semantic_class = "corridor_clutter"; int semantic_id = 11; string asset_type = "{cl["asset"]}" }}',
                "        ) {",
                "            double size = 1.0",
                f"            double3 xformOp:translate = ({cl['x']}, {cl['y']}, {round(cl['z'] + sz/2, 2)})",
                f"            float3 xformOp:scale = ({sx}, {sy}, {sz})",
                '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
                f"            rel material:binding = </World/Looks/{mat_ref}>",
                "        }",
            ]
        )
    lines.append("    }")
    lines.append("}")

    out_path = EXPORTS_DIR / "isaac_usd" / "deccan_heights.usda"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def build_rmf_traffic_graph(society: dict[str, Any]) -> Path:
    """Export fully connected Open-RMF compatible multi-floor fleet navigation graph (B1, G, F12)."""
    b1_z = society["site_m"]["basement_z"]
    f12_z = society["site_m"]["floor_12_z"]
    nodes = [
        {"id": "service_gate_hub", "level": "G", "xyz": [198.0, 12.0, 0.0], "type": "loading_hub"},
        {"id": "charging_garage", "level": "G", "xyz": [214.0, 14.0, 0.0], "type": "charger", "bays": 6},
        {"id": "gate_supermarket", "level": "G", "xyz": [238.0, 20.0, 0.0], "type": "pickup_retail"},
        {"id": "ring_se", "level": "G", "xyz": [274.0, 18.0, 0.0], "type": "waypoint"},
        {"id": "ring_sw", "level": "G", "xyz": [16.0, 18.0, 0.0], "type": "waypoint"},
        {"id": "ring_ne", "level": "G", "xyz": [274.0, 264.0, 0.0], "type": "waypoint"},
        {"id": "ring_nw", "level": "G", "xyz": [16.0, 264.0, 0.0], "type": "waypoint"},
        {"id": "podium_south_mid", "level": "G", "xyz": [145.0, 88.0, 0.0], "type": "waypoint"},
        {"id": "podium_north_mid", "level": "G", "xyz": [145.0, 188.0, 0.0], "type": "waypoint"},
        {"id": "b1_ramp_east_bottom", "level": "B1", "xyz": [274.0, 84.0, b1_z], "type": "ramp_portal"},
        {"id": "b1_aisle_east", "level": "B1", "xyz": [274.0, 140.0, b1_z], "type": "waypoint"},
        {"id": "b1_ramp_west_bottom", "level": "B1", "xyz": [16.0, 196.0, b1_z], "type": "ramp_portal"},
        {"id": "b1_aisle_west", "level": "B1", "xyz": [16.0, 140.0, b1_z], "type": "waypoint"},
        {"id": "b1_center_hub", "level": "B1", "xyz": [145.0, 140.0, b1_z], "type": "waypoint"},
        {"id": "b1_aisle_south", "level": "B1", "xyz": [145.0, 58.0, b1_z], "type": "waypoint"},
        {"id": "b1_aisle_north", "level": "B1", "xyz": [145.0, 218.0, b1_z], "type": "waypoint"},
        {"id": "b1_owc_waste_bay", "level": "B1", "xyz": [266.0, 252.0, b1_z], "type": "waste_drop"},
    ]
    edges = [
        {"from": "service_gate_hub", "to": "charging_garage", "width_m": 4.0, "speed_cap_mps": 0.9},
        {"from": "service_gate_hub", "to": "gate_supermarket", "width_m": 4.0, "speed_cap_mps": 1.1},
        {"from": "service_gate_hub", "to": "ring_se", "width_m": 6.5, "speed_cap_mps": 1.35},
        {"from": "service_gate_hub", "to": "ring_sw", "width_m": 6.5, "speed_cap_mps": 1.35},
        # Accessible Podium Connectors linking Service Gate & Perimeter Ring to all 8 Tower Lobbies!
        {"from": "service_gate_hub", "to": "podium_south_mid", "width_m": 3.2, "speed_cap_mps": 1.15},
        {"from": "podium_south_mid", "to": "podium_north_mid", "width_m": 3.2, "speed_cap_mps": 1.15},
        {"from": "ring_sw", "to": "podium_south_mid", "width_m": 3.2, "speed_cap_mps": 1.15},
        {"from": "ring_se", "to": "podium_south_mid", "width_m": 3.2, "speed_cap_mps": 1.15},
        {"from": "ring_nw", "to": "podium_north_mid", "width_m": 3.2, "speed_cap_mps": 1.15},
        {"from": "ring_ne", "to": "podium_north_mid", "width_m": 3.2, "speed_cap_mps": 1.15},
        # Perimeter 6.5 m Fire-Tender Driveway Loop
        {"from": "ring_se", "to": "ring_ne", "width_m": 6.5, "speed_cap_mps": 1.35},
        {"from": "ring_sw", "to": "ring_nw", "width_m": 6.5, "speed_cap_mps": 1.35},
        {"from": "ring_ne", "to": "ring_nw", "width_m": 6.5, "speed_cap_mps": 1.35},
        # 1:10 Basement Car/Service Ramps & Orthogonal 6m Clear Cellar B1 Aisles
        {"from": "ring_se", "to": "b1_ramp_east_bottom", "width_m": 6.0, "speed_cap_mps": 0.90, "ramp_pct": 10.0},
        {"from": "b1_ramp_east_bottom", "to": "b1_aisle_east", "width_m": 6.0, "speed_cap_mps": 1.25},
        {"from": "b1_aisle_east", "to": "b1_center_hub", "width_m": 6.0, "speed_cap_mps": 1.25},
        {"from": "b1_center_hub", "to": "b1_aisle_west", "width_m": 6.0, "speed_cap_mps": 1.25},
        {"from": "b1_aisle_west", "to": "b1_ramp_west_bottom", "width_m": 6.0, "speed_cap_mps": 1.25},
        {"from": "b1_ramp_west_bottom", "to": "ring_nw", "width_m": 6.0, "speed_cap_mps": 0.90, "ramp_pct": 10.0},
        {"from": "b1_center_hub", "to": "b1_aisle_south", "width_m": 6.0, "speed_cap_mps": 1.25},
        {"from": "b1_center_hub", "to": "b1_aisle_north", "width_m": 6.0, "speed_cap_mps": 1.25},
        {"from": "b1_aisle_east", "to": "b1_owc_waste_bay", "width_m": 6.0, "speed_cap_mps": 1.15},
    ]

    for t in society["towers"]:
        lx, ly = t["lobby_xy"]
        nodes.append({"id": f"{t['id']}_lobby_g", "level": "G", "xyz": [lx, ly, 0.0], "type": "tower_lobby"})
        nodes.append(
            {
                "id": f"{t['id']}_lift_b1",
                "level": "B1",
                "xyz": [t["service_lift_xy"][0], t["service_lift_xy"][1], b1_z],
                "type": "service_lift",
            }
        )
        podium_anchor = "podium_south_mid" if ly < 140 else "podium_north_mid"
        b1_anchor = "b1_aisle_south" if t["service_lift_xy"][1] < 140 else "b1_aisle_north"
        edges.append({"from": podium_anchor, "to": f"{t['id']}_lobby_g", "width_m": 2.4, "speed_cap_mps": 1.05})
        edges.append({"from": b1_anchor, "to": f"{t['id']}_lift_b1", "width_m": 6.0, "speed_cap_mps": 1.25})
        if t["has_detailed_f12"]:
            nodes.append({"id": f"{t['id']}_f12_lift", "level": "F12", "xyz": [14.0, 0.0, f12_z], "type": "service_lift"})
            edges.append(
                {"from": f"{t['id']}_lift_b1", "to": f"{t['id']}_f12_lift", "type": "elevator_shaft", "door_width_m": 1.05}
            )
            for flat in society["representative_floor_12"]["flats"]:
                fid = f"{t['id']}_flat_{flat['flat']}"
                nodes.append({"id": fid, "level": "F12", "xyz": [flat["x"], 0.0, f12_z], "type": "apartment_door"})
                edges.append({"from": f"{t['id']}_f12_lift", "to": fid, "width_m": 1.25, "speed_cap_mps": 0.75})

    graph = {
        "world": society["world_name"],
        "levels": ["B1", "G", "F12"],
        "cellular_dead_zones": society["basement_b1"]["cellular_dead_zones"],
        "nodes": nodes,
        "edges": edges,
    }
    out_path = EXPORTS_DIR / "rmf" / "deccan_heights_traffic_graph.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(graph, indent=2), encoding="utf-8")
    return out_path


def compute_engineering_metrics(
    society: dict[str, Any], robot: dict[str, Any], instances: dict[str, list[dict[str, Any]]]
) -> Path:
    """Compute exact mechanical, clearance, tip-over, battery, and 8 PM fleet ROI metrics."""
    rd = robot["dimensions_m"]
    rm = robot["mass_distribution"]
    rp = robot["power"]
    f12 = society["representative_floor_12"]

    service_lift_clearance_m = round(f12["service_lift_door_width_m"] - rd["width"], 3)
    passenger_lift_clearance_m = round(f12["passenger_lift_door_width_m"] - rd["width"], 3)
    cluttered_corridor_usable_m = round(f12["corridor_width_m"] - 0.38, 3)
    human_pass_margin_m = round(cluttered_corridor_usable_m - rd["width"], 3)

    square_60_diag_m = round(math.hypot(0.60, 0.60), 3)
    hydbot_eff_diag_m = round(math.hypot(rd["length"] - rd["corner_radius"], rd["width"] - rd["corner_radius"]), 3)

    max_ramp_angle_deg = math.degrees(math.atan(0.125))
    static_tip_angle_deg = math.degrees(math.atan((rd["wheelbase"] / 2.0) / rm["center_of_gravity_loaded_height_m"]))
    tip_safety_factor = round(static_tip_angle_deg / max_ramp_angle_deg, 2)

    avg_roundtrip_m = 460.0
    avg_speed_mps = 1.1
    drive_time_hr = (avg_roundtrip_m / avg_speed_mps) / 3600.0
    ramp_time_hr = (72.0 / 0.85) / 3600.0
    lift_wait_hr = 150.0 / 3600.0
    total_trip_min = round((drive_time_hr + ramp_time_hr + lift_wait_hr) * 60.0, 1)
    wh_per_trip = round(
        drive_time_hr * (rp["drive_flat_w"] + rp["base_compute_and_cameras_w"])
        + ramp_time_hr * (rp["drive_ramp_10pct_w"] + rp["base_compute_and_cameras_w"])
        + lift_wait_hr * rp["base_compute_and_cameras_w"],
        2,
    )
    usable_wh = rp["capacity_wh"] * (1.0 - rp["auto_return_soc_pct"] / 100.0)
    trips_per_charge = int(usable_wh // wh_per_trip)
    orders_per_trip_batched = 2.2
    orders_per_hour_per_robot = round((60.0 / total_trip_min) * orders_per_trip_batched, 1)
    robots_for_80_orders_hr = math.ceil(80.0 / orders_per_hour_per_robot)

    report = {
        "world": society["world_name"],
        "robot": robot["name"],
        "generated_counts": {
            "towers": len(society["towers"]),
            "basement_pillars": len(instances["pillars"]),
            "parked_suvs": len(instances["parked_suvs"]),
            "encroaching_scooters": len(instances["scooters"]),
            "reflective_puddles": len(instances["puddles"]),
            "f12_corridor_clutter": len(instances["corridor_clutter"]),
        },
        "clearances_m": {
            "robot_width_m": rd["width"],
            "service_lift_door_margin_m": service_lift_clearance_m,
            "passenger_lift_door_margin_m": passenger_lift_clearance_m,
            "cluttered_corridor_human_pass_gap_m": human_pass_margin_m,
            "square_60cm_turning_circle_m": square_60_diag_m,
            "hydbot_rounded_turning_circle_m": hydbot_eff_diag_m,
            "bidirectional_no_lift_spin": robot["drivetrain"]["bidirectional"],
        },
        "physics_safety": {
            "steepest_ramp_deg": round(max_ramp_angle_deg, 2),
            "loaded_tip_angle_deg": round(static_tip_angle_deg, 2),
            "ramp_tip_safety_factor": tip_safety_factor,
            "ground_clearance_mm": int(rd["ground_clearance"] * 1000),
            "speed_breaker_height_mm": 75,
        },
        "fleet_and_battery_8pm_rush": {
            "avg_roundtrip_distance_m": avg_roundtrip_m,
            "avg_trip_duration_min": total_trip_min,
            "energy_per_trip_wh": wh_per_trip,
            "trips_per_charge": trips_per_charge,
            "batched_orders_per_hour_per_robot": orders_per_hour_per_robot,
            "robots_needed_for_80_orders_per_hour": robots_for_80_orders_hr,
            "estimated_india_bom_inr": robot["estimated_india_bom_inr"]["total_inr"],
        },
    }
    out_path = EXPORTS_DIR / "metrics_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DeccanHeights_Sim multi-engine virtual world exports.")
    parser.add_argument("--seed", type=int, default=42, help="Randomization seed for Indian clutter/cars.")
    parser.add_argument("--lighting", type=str, default="hyderabad_noon", help="Lighting preset key.")
    parser.add_argument("--monsoon", action="store_true", help="Enable full monsoon wet-puddle preset.")
    args = parser.parse_args()

    society, assets, robot = load_configs()
    instances = generate_scene_instances(society, assets, seed=args.seed, monsoon=args.monsoon)

    sdf_path = build_gazebo_sdf(society, assets, instances, lighting_key=args.lighting)
    urdf_path = build_hydbot_urdf(robot)
    usd_path = build_isaac_usda(society, assets, instances)
    rmf_path = build_rmf_traffic_graph(society)
    metrics_path = compute_engineering_metrics(society, robot, instances)

    print("Generated DeccanHeights_Sim exports successfully:")
    for p in (sdf_path, urdf_path, usd_path, rmf_path, metrics_path):
        print(f"  - {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
