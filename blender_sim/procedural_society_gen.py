#!/usr/bin/env python3
"""
Procedural Indian Society World Generator for DeccanHeights_Sim v6 (Pure Python Stdlib).

Generates deterministic, architecturally valid JSON world blueprints in `assets_library/worlds_v6/`
for all 4 new v6 Indian Society Archetypes PLUS infinite randomized societies from any integer seed:
  - World 2: `world_2_tight_midsize_layout.json`     (Older Tight Mid-Size Apartment, 1.45m corridor, 85cm lift, 2.4m stilt, 4m shared road)
  - World 3: `world_3_villa_community_layout.json`   (Curved Villa Avenue, compound gates, sprinklers, flood, open drain, cyclists, dogs)
  - World 4: `world_4_luxury_glass_tower_layout.json`(Grand Marble Lobby, 6-door lift bank, revolving glass door, carpet runner, B3 helix ramp)
  - World 5: `world_5_heavy_renovation_layout.json`  (Handover Renovation Society, plywood lift liner, dust curtain, slabs, scaffolding, mixer)
  - Random : `generate_random_society_layout(seed)`  (Procedurally mixes corridor widths 1.45-2.10m, lift types, floorings, clutter & lighting)

Every layout includes 12 curated robot-height camera waypoints (`z = floor_z + 0.88 m`),
14 Poly Haven 1K PBR floor mappings, enclosure geometry, light fixtures, and 96-asset catalog validation.

Usage:
  python blender_sim/procedural_society_gen.py
  python blender_sim/procedural_society_gen.py --random-seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
V2_CATALOG_PATH = ROOT / "config" / "indian_society_v2_catalog.json"
V5_CATALOG_PATH = ROOT / "config" / "indian_society_v5_catalog.json"
V6_CATALOG_PATH = ROOT / "config" / "indian_society_v6_catalog.json"
WORLDS_V6_DIR = ROOT / "assets_library" / "worlds_v6"

ALL_8_LIGHTING_REGIMES = [
    "summer_45c_high_noon",
    "sunset_blinding_glare",
    "hdr_ramp_shock",
    "monsoon_storm_overcast",
    "basement_low_light_flicker",
    "night_patrol_streetlamps",
    "night_suv_highbeam_glare",
    "dg_blackout_robot_led",
]

DEFAULT_CAMERA_SPEC: dict[str, Any] = {
    "name": "HydBot-4W-v6",
    "camera_height_m": 0.88,
    "camera_forward_offset_m": 0.32,
    "stereo_baseline_m": 0.14,
    "hfov_deg": 110.0,
    "pitch_down_deg": 8.0,
    "fisheye_side_hfov_deg": 140.0,
    "fisheye_k1": -0.26,
    "fisheye_k2": 0.06,
    "render_resolution": [640, 360],
    "footprint_m": [0.66, 0.50, 0.95],
}

SHARED_CONTRACT: dict[str, str] = {
    "v2_catalog": "config/indian_society_v2_catalog.json",
    "v5_catalog": "config/indian_society_v5_catalog.json",
    "v6_catalog": "config/indian_society_v6_catalog.json",
    "assets_root": "assets_library",
    "materials_pbr_root": "assets_library/materials_pbr_1k",
    "hdri_root": "assets_library/materials_pbr_1k/hdri",
    "hdri_root_fallback": "assets_library/materials_pbr_1k/hdris",
    "robot_urdf": "exports/robot/hydbot_4w.urdf",
    "robot_mesh_fallback": "exports/assets/meshes/hydbot_4w_body.obj",
}

COORD_CONVENTION: dict[str, str] = {
    "up_axis": "+Z",
    "forward_axis": "+X",
    "origin": "bottom_center_z0_facing_plus_x",
    "units": "meters",
    "angles": "radians",
}


# =============================================================================
# CATALOG LOADING & LAYOUT VALIDATION
# =============================================================================
def load_merged_v6_catalogs() -> tuple[dict[str, tuple[str, dict[str, Any]]], set[str], list[dict[str, Any]]]:
    """Load and merge all 96 Smart Assets, 14 PBR floorings, and 55 semantic classes."""
    with open(V2_CATALOG_PATH, "r", encoding="utf-8") as f:
        v2 = json.load(f)
    with open(V5_CATALOG_PATH, "r", encoding="utf-8") as f:
        v5 = json.load(f)
    with open(V6_CATALOG_PATH, "r", encoding="utf-8") as f:
        v6 = json.load(f)

    assets: dict[str, tuple[str, dict[str, Any]]] = {}
    for cat, items in v2.get("modular_assets", {}).items():
        for item in items:
            assets[item["id"]] = (cat, item)
    for cat, items in v5.get("v5_expansion_assets", {}).items():
        for item in items:
            assets[item["id"]] = (cat, item)
    for cat, items in v6.get("v6_expansion_assets", {}).items():
        for item in items:
            assets[item["id"]] = (cat, item)

    floorings = set(v5.get("flooring_materials", {}).keys())
    sem_classes = sorted(
        list(v5.get("semantic_classes", [])) + list(v6.get("v6_extra_semantic_classes", [])),
        key=lambda c: int(c["id"]),
    )
    return assets, floorings, sem_classes


def _inst(
    name: str,
    zone_id: str,
    asset_id: str,
    category: str,
    pos: list[float],
    yaw: float = 0.0,
    static: bool = True,
    scale: list[float] | None = None,
    paint_rgb: list[float] | None = None,
    headlights_on: bool | None = None,
    part_states: dict[str, Any] | None = None,
    randomize: dict[str, Any] | None = None,
    waypoints: list[list[float]] | None = None,
    speed_mps: float | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "name": name,
        "zone_id": zone_id,
        "asset_id": asset_id,
        "category": category,
        "pos": [round(float(v), 4) for v in pos],
        "yaw": round(float(yaw), 4),
        "static": bool(static),
    }
    if scale is not None:
        rec["scale"] = [round(float(v), 4) for v in scale]
    if paint_rgb is not None:
        rec["paint_rgb"] = [round(float(v), 4) for v in paint_rgb]
    if headlights_on is not None:
        rec["headlights_on"] = bool(headlights_on)
    if part_states:
        rec["part_states"] = part_states
    if randomize:
        rec["randomize"] = randomize
    if waypoints:
        rec["waypoints"] = [[round(float(c), 4) for c in pt] for pt in waypoints]
    if speed_mps is not None:
        rec["speed_mps"] = round(float(speed_mps), 3)
    if note:
        rec["note"] = note
    return rec


def validate_layout(
    layout: dict[str, Any],
    assets_map: dict[str, tuple[str, dict[str, Any]]],
    valid_floorings: set[str],
) -> list[str]:
    """Validate layout integrity against the 96-asset & 14-flooring catalogs."""
    errors: list[str] = []
    zone_floors = {z["id"]: float(z["floor_z"]) for z in layout.get("zones", [])}

    wps = layout.get("camera_waypoints", [])
    if len(wps) != 12:
        errors.append(f"{layout.get('world_id')}: expected 12 camera_waypoints, got {len(wps)}")
    for wp in wps:
        zid = wp.get("zone_id", "")
        if zid not in zone_floors:
            errors.append(f"Waypoint {wp.get('id')} references unknown zone {zid}")
        else:
            expected_z = zone_floors[zid] + 0.88
            actual_z = float(wp["pos"][2])
            if abs(actual_z - expected_z) > 0.06:
                errors.append(
                    f"Waypoint {wp.get('id')} z={actual_z:.3f} != floor_z+0.88 ({expected_z:.3f})"
                )

    seen_names: set[str] = set()
    for inst in layout.get("instances", []):
        nm = inst["name"]
        if nm in seen_names:
            errors.append(f"Duplicate instance name: {nm}")
        seen_names.add(nm)
        aid = inst["asset_id"]
        if aid not in assets_map:
            errors.append(f"Unknown asset_id '{aid}' on instance '{nm}'")
        else:
            expected_cat = assets_map[aid][0]
            if inst.get("category") != expected_cat:
                errors.append(
                    f"Instance '{nm}' asset '{aid}' has category '{inst.get('category')}', expected '{expected_cat}'"
                )

    for fz in layout.get("floor_zones", []):
        mat = fz.get("material", "")
        if mat not in valid_floorings:
            errors.append(f"Floor zone '{fz.get('id')}' uses unknown material '{mat}'")

    return errors


# =============================================================================
# WORLD 2: TIGHT MID-SIZE APARTMENT (Kondapur / Whitefield Style)
# =============================================================================
def build_world_2_tight_midsize() -> dict[str, Any]:
    """
    World 2 — Older Tight Mid-Size Apartment (Kondapur / Whitefield Style):
      - Zone 1 (z=0.0): Shared 4.0m vehicle+pedestrian driveway (broken_paver_rough + unpainted_concrete_speedbump)
      - Zone 2 (z=0.0): Low 2.40m tiled stilt parking bay with Pulsars/Hatchbacks/Activas/sleeping dog/open drain/mirror
      - Zone 3 (z=12.0): Narrow 85cm passenger lift -> ultra-tight 1.45m corridor with shoes, dustbins,
                         chatting neighbors, rangoli, and security guard stop gesture!
    """
    z_drv = "w2_shared_driveway"
    z_stl = "w2_stilt_parking"
    z_cor = "w2_tight_corridor_f3"
    f3_z = 12.0  # > 10.0m so weather_dust_lighting treats Floor 3 automatically as indoor enclosed!

    zones = [
        {
            "id": z_drv,
            "title": "Shared 4.0m Vehicle+Pedestrian Driveway & Entry Gate",
            "origin_xyz": [0.0, 0.0, 0.0],
            "size_xy": [28.0, 18.0],
            "floor_z": 0.0,
            "enclosed": False,
            "floorings": ["broken_paver_rough", "interlocking_pavers", "unpainted_concrete_bump", "monsoon_puddle_water"],
        },
        {
            "id": z_stl,
            "title": "Low 2.40m Stilt Parking Bay & Ground Lift Foyer",
            "origin_xyz": [26.0, 0.0, 0.0],
            "size_xy": [30.0, 20.0],
            "floor_z": 0.0,
            "enclosed": True,
            "floorings": ["vdf_basement_concrete", "kota_service_stone", "broken_paver_rough"],
        },
        {
            "id": z_cor,
            "title": "Narrow 85cm Passenger Lift & Tight 1.45m Floor-3 Corridor",
            "origin_xyz": [10.0, 30.0, f3_z],
            "size_xy": [32.0, 8.0],
            "floor_z": f3_z,
            "enclosed": True,
            "floorings": ["kota_service_stone", "vitrified_corridor_tile", "lift_chequered_steel"],
        },
    ]

    floor_zones = [
        # Shared 4.0m driveway (y=7..11) + rough shoulders
        {
            "id": "w2_floor_driveway_base",
            "zone_id": z_drv,
            "material": "interlocking_pavers",
            "center": [14.0, 9.0, 0.0],
            "size": [28.0, 18.0, 0.14],
            "uv_scale": [28.0, 18.0],
            "semantic_id": -1,
        },
        {
            "id": "w2_floor_shared_4m_broken_paver",
            "zone_id": z_drv,
            "material": "broken_paver_rough",
            "center": [14.5, 9.0, 0.010],
            "size": [24.0, 4.0, 0.04],
            "uv_scale": [12.0, 2.2],
            "semantic_id": -1,
        },
        {
            "id": "w2_floor_unpainted_bump_pad",
            "zone_id": z_drv,
            "material": "unpainted_concrete_bump",
            "center": [11.5, 9.0, 0.014],
            "size": [3.2, 4.0, 0.03],
            "uv_scale": [2.0, 2.5],
            "semantic_id": -1,
        },
        {
            "id": "w2_puddle_driveway",
            "zone_id": z_drv,
            "material": "monsoon_puddle_water",
            "center": [19.4, 8.5, 0.018],
            "size": [2.8, 1.8, 0.01],
            "is_puddle": True,
            "semantic_id": 7,
        },
        # Stilt parking floor
        {
            "id": "w2_floor_stilt_vdf",
            "zone_id": z_stl,
            "material": "vdf_basement_concrete",
            "center": [40.0, 10.0, 0.0],
            "size": [28.0, 20.0, 0.14],
            "uv_scale": [12.0, 9.0],
            "semantic_id": -1,
        },
        {
            "id": "w2_floor_stilt_lift_kota",
            "zone_id": z_stl,
            "material": "kota_service_stone",
            "center": [50.8, 10.0, 0.012],
            "size": [6.4, 6.0, 0.04],
            "uv_scale": [3.5, 3.5],
            "semantic_id": -1,
        },
        # Floor 3 Lift + 1.45m Tight Corridor
        {
            "id": "w2_floor_f3_lift_steel",
            "zone_id": z_cor,
            "material": "lift_chequered_steel",
            "center": [13.2, 34.0, f3_z + 0.008],
            "size": [1.65, 1.45, 0.04],
            "uv_scale": [1.5, 1.5],
            "semantic_id": -1,
        },
        {
            "id": "w2_floor_f3_lobby_kota",
            "zone_id": z_cor,
            "material": "kota_service_stone",
            "center": [15.5, 34.0, f3_z],
            "size": [3.2, 3.6, 0.10],
            "uv_scale": [2.2, 2.5],
            "semantic_id": -1,
        },
        {
            "id": "w2_floor_f3_corridor_kota",
            "zone_id": z_cor,
            "material": "vitrified_corridor_tile",
            "center": [27.5, 34.0, f3_z],
            "size": [21.2, 1.52, 0.10],
            "uv_scale": [12.0, 1.0],
            "semantic_id": -1,
        },
    ]

    enclosure_surfaces = [
        # Shared 4.0m driveway tight compound walls (building wall on North, boundary wall on South)
        {"id": "w2_compound_south", "zone_id": z_drv, "center": [14.0, 6.65, 1.3], "size": [28.0, 0.28, 2.6], "color": [0.78, 0.75, 0.70]},
        {"id": "w2_building_north", "zone_id": z_drv, "center": [14.0, 11.45, 3.2], "size": [28.0, 0.35, 6.4], "color": [0.85, 0.80, 0.72]},
        {"id": "w2_gate_west_s", "zone_id": z_drv, "center": [0.2, 3.2, 1.3], "size": [0.30, 6.4, 2.6], "color": [0.78, 0.75, 0.70]},
        {"id": "w2_gate_west_n", "zone_id": z_drv, "center": [0.2, 14.8, 1.3], "size": [0.30, 6.4, 2.6], "color": [0.78, 0.75, 0.70]},
        # Stilt low 2.45m ceiling & perimeter walls
        {"id": "w2_stilt_ceiling", "zone_id": z_stl, "center": [40.0, 10.0, 2.52], "size": [28.0, 20.0, 0.18], "color": [0.58, 0.60, 0.63], "ceiling": True},
        {"id": "w2_stilt_wall_south", "zone_id": z_stl, "center": [40.0, 0.2, 1.25], "size": [28.0, 0.28, 2.5], "color": [0.64, 0.65, 0.67]},
        {"id": "w2_stilt_wall_north", "zone_id": z_stl, "center": [40.0, 19.8, 1.25], "size": [28.0, 0.28, 2.5], "color": [0.64, 0.65, 0.67]},
        {"id": "w2_stilt_wall_east", "zone_id": z_stl, "center": [53.8, 10.0, 1.25], "size": [0.28, 20.0, 2.5], "color": [0.70, 0.70, 0.68]},
        # Floor 3 landing & corridor ceiling/end-walls
        {"id": "w2_f3_lobby_ceiling", "zone_id": z_cor, "center": [15.5, 34.0, f3_z + 2.78], "size": [3.4, 3.8, 0.14], "color": [0.88, 0.87, 0.84], "ceiling": True},
        {"id": "w2_f3_lobby_wall_n", "zone_id": z_cor, "center": [15.5, 35.82, f3_z + 1.38], "size": [3.4, 0.16, 2.76], "color": [0.84, 0.82, 0.77]},
        {"id": "w2_f3_lobby_wall_s", "zone_id": z_cor, "center": [15.5, 32.18, f3_z + 1.38], "size": [3.4, 0.16, 2.76], "color": [0.84, 0.82, 0.77]},
        {"id": "w2_f3_lobby_wall_w", "zone_id": z_cor, "center": [12.3, 34.0, f3_z + 1.38], "size": [0.16, 3.8, 2.76], "color": [0.82, 0.80, 0.76]},
        {"id": "w2_f3_lobby_jamb_n", "zone_id": z_cor, "center": [17.0, 35.28, f3_z + 1.38], "size": [0.16, 1.10, 2.76], "color": [0.84, 0.82, 0.77]},
        {"id": "w2_f3_lobby_jamb_s", "zone_id": z_cor, "center": [17.0, 32.72, f3_z + 1.38], "size": [0.16, 1.10, 2.76], "color": [0.84, 0.82, 0.77]},
        {"id": "w2_f3_corr_end_east", "zone_id": z_cor, "center": [38.05, 34.0, f3_z + 1.38], "size": [0.18, 1.65, 2.76], "color": [0.84, 0.82, 0.77]},
    ]

    lights = [
        {"id": "sun_hyderabad", "type": "SUN", "pos": [25.0, 12.0, 40.0], "energy_w": 7.5, "color": [1.0, 0.96, 0.89], "role": "sun"},
        {"id": "streetlamp_w2_gate", "type": "POINT", "pos": [6.5, 10.6, 4.2], "energy_w": 320.0, "color": [1.0, 0.78, 0.42], "role": "streetlamp"},
        {"id": "streetlamp_w2_mid", "type": "POINT", "pos": [18.5, 10.6, 4.2], "energy_w": 320.0, "color": [1.0, 0.78, 0.42], "role": "streetlamp"},
        # Low stilt fluorescent tubes
        {"id": "w2_stilt_tube_1", "type": "AREA", "pos": [31.0, 9.5, 2.34], "size": [1.4, 0.20], "energy_w": 54.0, "color": [0.88, 0.95, 1.0], "role": "basement_tube"},
        {"id": "w2_stilt_tube_2", "type": "AREA", "pos": [38.0, 9.5, 2.34], "size": [1.4, 0.20], "energy_w": 54.0, "color": [0.88, 0.95, 1.0], "role": "basement_tube"},
        {"id": "w2_stilt_tube_3", "type": "AREA", "pos": [45.0, 9.5, 2.34], "size": [1.4, 0.20], "energy_w": 54.0, "color": [0.88, 0.95, 1.0], "role": "basement_tube"},
        {"id": "w2_stilt_tube_4", "type": "AREA", "pos": [50.0, 10.0, 2.34], "size": [1.2, 0.20], "energy_w": 62.0, "color": [0.95, 0.97, 1.0], "role": "basement_tube"},
        # Floor 3 corridor ceiling tube lights
        {"id": "w2_f3_tube_lobby", "type": "AREA", "pos": [15.5, 34.0, f3_z + 2.62], "size": [1.2, 0.20], "energy_w": 68.0, "color": [0.95, 0.96, 1.0], "role": "corridor_tube"},
        {"id": "w2_f3_tube_1", "type": "AREA", "pos": [21.0, 34.0, f3_z + 2.62], "size": [1.2, 0.18], "energy_w": 56.0, "color": [0.92, 0.96, 1.0], "role": "corridor_tube"},
        {"id": "w2_f3_tube_2", "type": "AREA", "pos": [27.0, 34.0, f3_z + 2.62], "size": [1.2, 0.18], "energy_w": 56.0, "color": [0.92, 0.96, 1.0], "role": "corridor_tube"},
        {"id": "w2_f3_tube_3", "type": "AREA", "pos": [33.5, 34.0, f3_z + 2.62], "size": [1.2, 0.18], "energy_w": 56.0, "color": [0.92, 0.96, 1.0], "role": "corridor_tube"},
    ]

    instances: list[dict[str, Any]] = [
        # --- Zone 1: Shared 4.0m Vehicle+Pedestrian Driveway ---
        _inst("w2_gate_hub", z_drv, "gate_security_hub", "architecture", [4.0, 9.0, 0.0], 0.0, static=False,
              scale=[0.85, 0.85, 1.0], part_states={"boom_arm": {"lift_deg": 48.0}}, randomize={"boom_deg": [0.0, 82.0]}),
        _inst("w2_guard_stop_gate", z_drv, "security_guard_stop_gesture", "actors", [7.6, 8.2, 0.0], 2.95, static=False,
              part_states={"signal_arm": {"raise_deg": 82.0}}, randomize={"jitter_xy": 0.12, "jitter_yaw": 0.25}),
        _inst("w2_unpainted_bump_1", z_drv, "unpainted_concrete_speedbump", "props_society", [11.5, 9.0, 0.0], 0.0,
              scale=[1.0, 0.68, 1.0]),
        _inst("w2_auto_gate", z_drv, "indian_auto_rickshaw", "vehicles", [10.2, 10.32, 0.0], -0.15,
              randomize={"jitter_xy": 0.15, "jitter_yaw": 0.12}),
        _inst("w2_swiggy_driveway", z_drv, "delivery_scooter_swiggy", "vehicles", [13.8, 7.55, 0.0], 0.40,
              randomize={"jitter_xy": 0.15, "jitter_yaw": 0.25}),
        _inst("w2_hatch_oncoming_4m", z_drv, "indian_hatchback_swift", "vehicles", [17.8, 9.85, 0.0], math.pi,
              paint_rgb=[0.88, 0.90, 0.94], headlights_on=True, randomize={"paint": True, "headlights_prob": 0.9}),
        _inst("w2_pedestrian_4m", z_drv, "human_adult_casual", "actors", [15.4, 8.15, 0.0], 2.85, static=False,
              waypoints=[[15.4, 8.15, 0.0], [12.0, 8.05, 0.0], [15.4, 8.15, 0.0]], speed_mps=0.85),
        _inst("w2_open_drain_driveway", z_drv, "open_drain_missing_grate", "props_society", [21.6, 7.35, 0.0], 0.0),
        _inst("w2_sleeping_dog_entry", z_drv, "sleeping_stray_dog", "actors", [23.8, 8.70, 0.0], 0.35,
              randomize={"jitter_xy": 0.22, "jitter_yaw": 1.2}),
        _inst("w2_convex_mirror_entry", z_drv, "convex_blind_corner_mirror", "props_society", [26.2, 11.10, 0.0], -2.35),
        _inst("w2_waste_bin_entry", z_drv, "wheeled_waste_bin", "props_society", [22.4, 10.75, 0.0], -1.57),

        # --- Zone 2: Low 2.40m Stilt Parking Bay (tiled 6.0 x 5.5m bays) ---
        _inst("w2_stilt_bay_0_0", z_stl, "stilt_parking_low_240cm", "architecture", [30.0, 4.5, 0.0], 0.0),
        _inst("w2_stilt_bay_1_0", z_stl, "stilt_parking_low_240cm", "architecture", [36.0, 4.5, 0.0], 0.0),
        _inst("w2_stilt_bay_2_0", z_stl, "stilt_parking_low_240cm", "architecture", [42.0, 4.5, 0.0], 0.0),
        _inst("w2_stilt_bay_3_0", z_stl, "stilt_parking_low_240cm", "architecture", [48.0, 4.5, 0.0], 0.0),
        _inst("w2_stilt_bay_0_1", z_stl, "stilt_parking_low_240cm", "architecture", [30.0, 10.0, 0.0], 0.0),
        _inst("w2_stilt_bay_1_1", z_stl, "stilt_parking_low_240cm", "architecture", [36.0, 10.0, 0.0], 0.0),
        _inst("w2_stilt_bay_2_1", z_stl, "stilt_parking_low_240cm", "architecture", [42.0, 10.0, 0.0], 0.0),
        _inst("w2_stilt_bay_3_1", z_stl, "stilt_parking_low_240cm", "architecture", [48.0, 10.0, 0.0], 0.0),
        _inst("w2_stilt_bay_0_2", z_stl, "stilt_parking_low_240cm", "architecture", [30.0, 15.5, 0.0], 0.0),
        _inst("w2_stilt_bay_1_2", z_stl, "stilt_parking_low_240cm", "architecture", [36.0, 15.5, 0.0], 0.0),
        _inst("w2_stilt_bay_2_2", z_stl, "stilt_parking_low_240cm", "architecture", [42.0, 15.5, 0.0], 0.0),
        _inst("w2_stilt_bay_3_2", z_stl, "stilt_parking_low_240cm", "architecture", [48.0, 15.5, 0.0], 0.0),

        # Parked Pulsars, Hatchbacks, Activas, sleeping dog, open drain, convex mirror inside stilt!
        _inst("w2_pulsar_1", z_stl, "indian_motorcycle_pulsar", "vehicles", [31.4, 7.6, 0.0], 1.25,
              randomize={"jitter_xy": 0.14, "jitter_yaw": 0.25}),
        _inst("w2_pulsar_2", z_stl, "indian_motorcycle_pulsar", "vehicles", [32.9, 7.5, 0.0], 1.48,
              randomize={"jitter_xy": 0.14, "jitter_yaw": 0.25}),
        _inst("w2_pulsar_3", z_stl, "indian_motorcycle_pulsar", "vehicles", [43.6, 7.8, 0.0], 1.15,
              randomize={"jitter_xy": 0.14, "jitter_yaw": 0.25}),
        _inst("w2_activa_1", z_stl, "indian_scooter_activa", "vehicles", [35.0, 7.6, 0.0], 1.62,
              randomize={"jitter_xy": 0.14, "jitter_yaw": 0.25}),
        _inst("w2_activa_2", z_stl, "indian_scooter_activa", "vehicles", [36.2, 7.5, 0.0], 1.38,
              randomize={"jitter_xy": 0.14, "jitter_yaw": 0.25}),
        _inst("w2_activa_3", z_stl, "indian_scooter_activa", "vehicles", [45.0, 12.1, 0.0], -1.45,
              randomize={"jitter_xy": 0.14, "jitter_yaw": 0.25}),
        _inst("w2_hatch_stilt_1", z_stl, "indian_hatchback_swift", "vehicles", [34.0, 13.8, 0.0], -1.5708,
              paint_rgb=[0.74, 0.12, 0.15], part_states={"rear_boot_hatch": {"open_deg": 68.0}},
              randomize={"paint": True, "boot_open_prob": 0.80}),
        _inst("w2_hatch_stilt_2", z_stl, "indian_hatchback_swift", "vehicles", [40.2, 13.8, 0.0], -1.5708,
              paint_rgb=[0.30, 0.34, 0.39], headlights_on=True, randomize={"paint": True}),
        _inst("w2_suv_stilt_tight", z_stl, "indian_suv_creta", "vehicles", [39.6, 5.2, 0.0], 1.5708,
              paint_rgb=[0.92, 0.93, 0.95], randomize={"paint": True}),
        _inst("w2_sleeping_dog_stilt", z_stl, "sleeping_stray_dog", "actors", [37.4, 9.75, 0.0], -0.45,
              randomize={"jitter_xy": 0.28, "jitter_yaw": 1.4}),
        _inst("w2_open_drain_stilt", z_stl, "open_drain_missing_grate", "props_society", [41.2, 8.75, 0.0], 0.0),
        _inst("w2_convex_mirror_stilt", z_stl, "convex_blind_corner_mirror", "props_society", [45.8, 11.4, 0.0], -2.50),
        _inst("w2_bisleri_stilt", z_stl, "bisleri_water_can_stack", "props_corridor", [48.2, 8.2, 0.0], 0.25),
        _inst("w2_smart_locker_stilt", z_stl, "smart_locker_bank", "props_society", [52.6, 12.6, 0.0], math.pi),
        _inst("w2_narrow_lift_ground", z_stl, "narrow_passenger_lift_85cm", "architecture", [52.2, 9.8, 0.0], math.pi,
              static=False, part_states={"door_l": {"slide_y": -0.36}, "door_r": {"slide_y": 0.36}},
              randomize={"door_open_frac": [0.2, 1.0]}),

        # --- Zone 3: Floor 3 Narrow 85cm Passenger Lift & Tight 1.45m Corridor ---
        _inst("w2_narrow_lift_f3", z_cor, "narrow_passenger_lift_85cm", "architecture", [13.2, 34.0, f3_z], 0.0,
              static=False, part_states={"door_l": {"slide_y": -0.38}, "door_r": {"slide_y": 0.38}},
              randomize={"door_open_frac": [0.15, 1.0]}),
        _inst("w2_corr_145_0", z_cor, "tight_corridor_145cm", "architecture", [18.5, 34.0, f3_z], 0.0),
        _inst("w2_corr_145_1", z_cor, "tight_corridor_145cm", "architecture", [21.5, 34.0, f3_z], 0.0),
        _inst("w2_corr_145_2", z_cor, "tight_corridor_145cm", "architecture", [24.5, 34.0, f3_z], 0.0),
        _inst("w2_corr_145_3", z_cor, "tight_corridor_145cm", "architecture", [27.5, 34.0, f3_z], 0.0),
        _inst("w2_corr_145_4", z_cor, "tight_corridor_145cm", "architecture", [30.5, 34.0, f3_z], 0.0),
        _inst("w2_corr_145_5", z_cor, "tight_corridor_145cm", "architecture", [33.5, 34.0, f3_z], 0.0),
        _inst("w2_corr_145_6", z_cor, "tight_corridor_145cm", "architecture", [36.5, 34.0, f3_z], 0.0),

        # Flat doors along 1.45m corridor
        _inst("w2_f3_door_301", z_cor, "flat_door_with_grill", "architecture", [20.0, 34.72, f3_z], -1.5708,
              part_states={"grill_door_leaf": {"hinge_deg": 12.0}}, randomize={"grill_swing_deg": [0.0, 28.0]}),
        _inst("w2_f3_door_302", z_cor, "flat_door_with_grill", "architecture", [23.0, 33.28, f3_z], 1.5708,
              part_states={"grill_door_leaf": {"hinge_deg": 0.0}}, randomize={"grill_swing_deg": [0.0, 20.0]}),
        _inst("w2_f3_door_303", z_cor, "flat_door_with_grill", "architecture", [29.0, 34.72, f3_z], -1.5708,
              part_states={"grill_door_leaf": {"hinge_deg": 48.0}}, randomize={"grill_swing_deg": [25.0, 65.0]}),
        _inst("w2_f3_door_304", z_cor, "flat_door_with_grill", "architecture", [33.5, 33.28, f3_z], 1.5708,
              part_states={"grill_door_leaf": {"hinge_deg": 0.0}}, randomize={"grill_swing_deg": [0.0, 20.0]}),

        # Dense 1.45m Corridor Clutter & Social Traps
        _inst("w2_f3_shoe_rack", z_cor, "wooden_shoe_rack", "props_corridor", [18.8, 34.50, f3_z], 0.0,
              randomize={"jitter_xy": 0.04, "jitter_yaw": 0.08}),
        _inst("w2_f3_detailed_shoes_1", z_cor, "detailed_shoes_chappals_mix", "props_corridor", [20.6, 33.62, f3_z], 0.25,
              randomize={"jitter_xy": 0.07, "jitter_yaw": 0.50}),
        _inst("w2_f3_dustbins_1", z_cor, "flat_door_dustbins_pair", "props_corridor", [22.2, 34.48, f3_z], 0.0,
              randomize={"jitter_xy": 0.05, "jitter_yaw": 0.20}),
        _inst("w2_f3_rangoli_1", z_cor, "rangoli_kolam_decal", "props_corridor", [24.2, 33.82, f3_z + 0.005], 0.15,
              scale=[0.74, 0.74, 1.0]),
        _inst("w2_f3_tulsi_pot", z_cor, "potted_plant_tulsi", "props_corridor", [25.4, 34.48, f3_z], 0.0),
        _inst("w2_f3_chatting_neighbors", z_cor, "chatting_neighbors_group", "actors", [27.8, 34.04, f3_z], -2.85,
              static=False, scale=[0.88, 0.88, 1.0], randomize={"jitter_xy": 0.08, "jitter_yaw": 0.25}),
        _inst("w2_f3_detailed_shoes_2", z_cor, "detailed_shoes_chappals_mix", "props_corridor", [30.2, 33.62, f3_z], -0.35,
              randomize={"jitter_xy": 0.07, "jitter_yaw": 0.50}),
        _inst("w2_f3_dustbins_2", z_cor, "flat_door_dustbins_pair", "props_corridor", [31.5, 34.48, f3_z], 0.10,
              randomize={"jitter_xy": 0.05, "jitter_yaw": 0.20}),
        _inst("w2_f3_bisleri_cans", z_cor, "bisleri_water_can_stack", "props_corridor", [32.6, 33.58, f3_z], 0.12),
        _inst("w2_f3_guard_stop_corridor", z_cor, "security_guard_stop_gesture", "actors", [35.4, 34.02, f3_z], math.pi,
              static=False, part_states={"signal_arm": {"raise_deg": 86.0}},
              randomize={"jitter_xy": 0.06, "jitter_yaw": 0.20}),
        _inst("w2_f3_fire_hose", z_cor, "fire_hose_cabinet", "props_corridor", [15.5, 32.32, f3_z + 0.90], 1.5708),
    ]

    camera_waypoints = [
        # Shared 4.0m driveway (4 waypoints)
        {"id": "w2_wp01_gate_guard_stop", "zone_id": z_drv, "pos": [1.4, 8.9, 0.88], "yaw": -0.04, "pitch_deg": -6.0, "tag": "w2_gate_security_stop_gesture"},
        {"id": "w2_wp02_unpainted_bump_4m", "zone_id": z_drv, "pos": [8.2, 8.80, 0.88], "yaw": 0.04, "pitch_deg": -9.0, "tag": "w2_broken_paver_unpainted_speedbump"},
        {"id": "w2_wp03_oncoming_hatch_4m", "zone_id": z_drv, "pos": [13.2, 8.95, 0.88], "yaw": 0.12, "pitch_deg": -7.0, "tag": "w2_shared_4m_hatchback_scooter"},
        {"id": "w2_wp04_drain_dog_mirror", "zone_id": z_drv, "pos": [19.6, 8.85, 0.88], "yaw": -0.10, "pitch_deg": -10.0, "tag": "w2_open_drain_sleeping_dog_convex_mirror"},
        # Low 2.40m stilt parking (4 waypoints)
        {"id": "w2_wp05_stilt_pulsars_entry", "zone_id": z_stl, "pos": [28.2, 9.6, 0.88], "yaw": -0.25, "pitch_deg": -7.0, "tag": "w2_stilt_240cm_pulsars_activas"},
        {"id": "w2_wp06_stilt_dog_hatch", "zone_id": z_stl, "pos": [34.2, 9.8, 0.88], "yaw": 0.14, "pitch_deg": -8.0, "tag": "w2_stilt_sleeping_dog_open_boot_hatch"},
        {"id": "w2_wp07_stilt_drain_mirror", "zone_id": z_stl, "pos": [38.8, 9.8, 0.88], "yaw": -0.05, "pitch_deg": -8.0, "tag": "w2_stilt_open_drain_convex_mirror"},
        {"id": "w2_wp08_narrow_lift_ground", "zone_id": z_stl, "pos": [47.4, 9.9, 0.88], "yaw": -0.04, "pitch_deg": -5.0, "tag": "w2_narrow_passenger_lift_85cm_ground"},
        # Floor 3 Narrow 85cm lift & Tight 1.45m corridor (4 waypoints)
        {"id": "w2_wp09_f3_lift_85cm_exit", "zone_id": z_cor, "pos": [16.2, 34.0, f3_z + 0.88], "yaw": math.pi, "pitch_deg": -6.0, "tag": "w2_narrow_85cm_lift_doorway_f3"},
        {"id": "w2_wp10_f3_shoes_dustbins", "zone_id": z_cor, "pos": [17.8, 34.0, f3_z + 0.88], "yaw": 0.02, "pitch_deg": -10.0, "tag": "w2_tight_145cm_shoes_chappals_dustbins"},
        {"id": "w2_wp11_f3_rangoli_neighbors", "zone_id": z_cor, "pos": [22.8, 34.0, f3_z + 0.88], "yaw": 0.01, "pitch_deg": -8.0, "tag": "w2_rangoli_chatting_neighbors_145cm"},
        {"id": "w2_wp12_f3_guard_stop_corridor", "zone_id": z_cor, "pos": [29.4, 34.0, f3_z + 0.88], "yaw": 0.02, "pitch_deg": -7.0, "tag": "w2_tight_corridor_guard_stop_gesture"},
    ]

    return {
        "schema_version": "6.0.0",
        "project": "DeccanHeights_Sim_v6_MultiWorld",
        "world_id": "world_2_tight_midsize",
        "archetype": "world_2_tight_midsize",
        "title": "World 2 — Older Tight Mid-Size Apartment (Kondapur / Whitefield Style)",
        "description": "Shared 4.0m vehicle+pedestrian driveway with broken pavers and unpainted speedbump, low 2.40m stilt parking with motorcycles/hatchbacks/sleeping dog/open drain/convex mirror, 85cm narrow passenger lift, and 1.45m tight corridor cluttered with shoes, dustbins, rangoli, chatting neighbors, and security guard stop gesture.",
        "coordinate_convention": COORD_CONVENTION,
        "shared_contract": SHARED_CONTRACT,
        "bounds_m": {"x_min": 0.0, "x_max": 56.0, "y_min": 0.0, "y_max": 38.0, "z_min": 0.0, "z_max": 15.2},
        "robot_camera_spec": DEFAULT_CAMERA_SPEC,
        "robot_spawn": {"x": 1.4, "y": 8.9, "z": 0.0, "yaw": 0.0, "zone_id": z_drv},
        "zones": zones,
        "camera_waypoints": camera_waypoints,
        "floor_zones": floor_zones,
        "enclosure_surfaces": enclosure_surfaces,
        "lights": lights,
        "instances": instances,
        "randomization_profile": {
            "lighting_regimes": ALL_8_LIGHTING_REGIMES,
            "camera_pitch_jitter_deg": 3.0,
            "camera_roll_jitter_deg": 2.0,
            "camera_xy_jitter_m": 0.10,
        },
    }


# =============================================================================
# WORLD 3: GATED VILLA & ROW-HOUSE COMMUNITY (Kokapet / Tellapur Style)
# =============================================================================
def build_world_3_villa_community() -> dict[str, Any]:
    """
    World 3 — Gated Villa & Row-House Streets (Kokapet / Tellapur Style):
      - Winding `villa_curved_road_segment` avenue lined with `villa_compound_gate_wall`,
        `mud_pot_tree_gamla`, `hanging_tree_branch_low`, `lawn_sprinkler_water_spray`,
        `deep_flood_water_hazard`, `open_drain_missing_grate`, `adult_bicycle_mtb`,
        `kids_bicycle_basket`, `skateboard_waveboard`, `football_on_floor`,
        `kid_chasing_football`, `pet_dog_leash_pair`, `stray_dog_indian`,
        `society_golf_cart`, and `indian_suv_creta` exiting a villa gate!
    """
    z_ent = "w3_villa_entry_avenue"
    z_mid = "w3_curved_villa_hazards"
    z_end = "w3_villa_cul_de_sac"

    zones = [
        {
            "id": z_ent,
            "title": "Villa Community West Entry & First Villa Gates",
            "origin_xyz": [0.0, 0.0, 0.0],
            "size_xy": [28.0, 44.0],
            "floor_z": 0.0,
            "enclosed": False,
            "floorings": ["interlocking_pavers", "flamed_podium_granite", "gravel_mud_soil"],
        },
        {
            "id": z_mid,
            "title": "Curved Tree-Lined Villa Avenue (Flood, Drain, Sprinklers & Exiting SUV)",
            "origin_xyz": [28.0, 0.0, 0.0],
            "size_xy": [32.0, 48.0],
            "floor_z": 0.0,
            "enclosed": False,
            "floorings": ["interlocking_pavers", "flamed_podium_granite", "gravel_mud_soil", "monsoon_puddle_water"],
        },
        {
            "id": z_end,
            "title": "East Villa Row, Cyclists, Kids Football & Golf Cart",
            "origin_xyz": [60.0, 0.0, 0.0],
            "size_xy": [26.0, 48.0],
            "floor_z": 0.0,
            "enclosed": False,
            "floorings": ["interlocking_pavers", "flamed_podium_granite", "gravel_mud_soil", "monsoon_puddle_water"],
        },
    ]

    # Smooth S-curve centerline points for the winding villa road
    road_segments = [
        (8.0, 18.0, 0.05, z_ent),
        (16.0, 18.6, 0.18, z_ent),
        (24.0, 20.2, 0.28, z_ent),
        (32.0, 22.6, 0.24, z_mid),
        (40.0, 24.4, 0.10, z_mid),
        (48.0, 24.8, -0.08, z_mid),
        (56.0, 23.8, -0.18, z_mid),
        (64.0, 22.2, -0.10, z_end),
        (72.0, 21.6, 0.02, z_end),
    ]

    floor_zones = [
        # Continuous landscape soil/lawn base + paved avenue + granite sidewalks + monsoon water
        {
            "id": "w3_floor_lawn_soil_base",
            "zone_id": z_ent,
            "material": "gravel_mud_soil",
            "center": [43.0, 22.0, -0.02],
            "size": [86.0, 44.0, 0.14],
            "uv_scale": [24.0, 14.0],
            "semantic_id": -1,
        },
        {
            "id": "w3_floor_west_avenue_pavers",
            "zone_id": z_ent,
            "material": "interlocking_pavers",
            "center": [18.0, 19.2, 0.0],
            "size": [32.0, 9.2, 0.10],
            "uv_scale": [36.0, 12.0],
            "semantic_id": -1,
        },
        {
            "id": "w3_floor_mid_avenue_pavers",
            "zone_id": z_mid,
            "material": "interlocking_pavers",
            "center": [46.0, 23.8, 0.0],
            "size": [34.0, 10.6, 0.10],
            "uv_scale": [38.0, 12.0],
            "semantic_id": -1,
        },
        {
            "id": "w3_floor_east_avenue_pavers",
            "zone_id": z_end,
            "material": "interlocking_pavers",
            "center": [71.0, 22.0, 0.0],
            "size": [26.0, 9.6, 0.10],
            "uv_scale": [28.0, 11.0],
            "semantic_id": -1,
        },
        {
            "id": "w3_floor_villa_apron_granite_n",
            "zone_id": z_mid,
            "material": "flamed_podium_granite",
            "center": [35.0, 29.8, 0.008],
            "size": [14.0, 5.0, 0.04],
            "uv_scale": [8.0, 3.0],
            "semantic_id": -1,
        },
        {
            "id": "w3_floor_villa_apron_granite_s",
            "zone_id": z_mid,
            "material": "flamed_podium_granite",
            "center": [52.0, 17.6, 0.008],
            "size": [16.0, 4.6, 0.04],
            "uv_scale": [8.0, 3.0],
            "semantic_id": -1,
        },
        {
            "id": "w3_puddle_sprinkler_runoff",
            "zone_id": z_mid,
            "material": "monsoon_puddle_water",
            "center": [26.5, 18.6, 0.015],
            "size": [3.2, 2.0, 0.01],
            "is_puddle": True,
            "semantic_id": 7,
        },
        {
            "id": "w3_puddle_culdesac",
            "zone_id": z_end,
            "material": "monsoon_puddle_water",
            "center": [69.0, 23.2, 0.015],
            "size": [3.0, 2.2, 0.01],
            "is_puddle": True,
            "semantic_id": 7,
        },
    ]

    enclosure_surfaces = [
        # Villa architectural backdrops behind compound walls (give rich depth & clean sky framing)
        {"id": "w3_villa_1_facade", "zone_id": z_ent, "center": [15.0, 32.0, 3.2], "size": [10.0, 6.0, 6.4], "color": [0.91, 0.87, 0.80]},
        {"id": "w3_villa_2_facade", "zone_id": z_mid, "center": [36.0, 36.5, 3.4], "size": [11.0, 6.0, 6.8], "color": [0.87, 0.82, 0.76]},
        {"id": "w3_villa_3_facade", "zone_id": z_mid, "center": [55.0, 35.0, 3.2], "size": [10.0, 6.0, 6.4], "color": [0.90, 0.85, 0.78]},
        {"id": "w3_villa_4_facade", "zone_id": z_ent, "center": [18.0, 7.5, 3.2], "size": [10.0, 6.0, 6.4], "color": [0.89, 0.84, 0.78]},
        {"id": "w3_villa_5_facade", "zone_id": z_mid, "center": [44.0, 11.0, 3.4], "size": [11.0, 6.0, 6.8], "color": [0.85, 0.82, 0.76]},
        {"id": "w3_villa_6_facade", "zone_id": z_end, "center": [70.0, 10.5, 3.2], "size": [10.0, 6.0, 6.4], "color": [0.92, 0.88, 0.82]},
        {"id": "w3_perimeter_east", "zone_id": z_end, "center": [85.0, 22.0, 1.5], "size": [0.35, 44.0, 3.0], "color": [0.82, 0.79, 0.74]},
    ]

    lights = [
        {"id": "sun_hyderabad", "type": "SUN", "pos": [44.0, 22.0, 50.0], "energy_w": 8.2, "color": [1.0, 0.97, 0.90], "role": "sun"},
        {"id": "streetlamp_w3_1", "type": "POINT", "pos": [12.0, 22.5, 4.4], "energy_w": 360.0, "color": [1.0, 0.80, 0.44], "role": "streetlamp"},
        {"id": "streetlamp_w3_2", "type": "POINT", "pos": [26.0, 24.5, 4.4], "energy_w": 360.0, "color": [1.0, 0.80, 0.44], "role": "streetlamp"},
        {"id": "streetlamp_w3_3", "type": "POINT", "pos": [40.0, 28.2, 4.4], "energy_w": 360.0, "color": [1.0, 0.80, 0.44], "role": "streetlamp"},
        {"id": "streetlamp_w3_4", "type": "POINT", "pos": [54.0, 27.5, 4.4], "energy_w": 360.0, "color": [1.0, 0.80, 0.44], "role": "streetlamp"},
        {"id": "streetlamp_w3_5", "type": "POINT", "pos": [68.0, 25.5, 4.4], "energy_w": 360.0, "color": [1.0, 0.80, 0.44], "role": "streetlamp"},
    ]

    instances: list[dict[str, Any]] = []

    # Winding villa_curved_road_segment modules
    for idx, (rx, ry, ryaw, zid) in enumerate(road_segments):
        instances.append(
            _inst(f"w3_road_seg_{idx}", zid, "villa_curved_road_segment", "architecture", [rx, ry, 0.0], ryaw)
        )

    # Villa compound gates & walls lining both sides of the curved avenue
    villa_gates = [
        ("w3_villa_gate_n1", z_ent, [14.5, 23.6, 0.0], 0.16, 15.0),
        ("w3_villa_gate_s1", z_ent, [18.5, 14.2, 0.0], math.pi + 0.18, 0.0),
        ("w3_villa_gate_n2", z_mid, [34.5, 28.4, 0.0], 0.18, 78.0),  # Wide open for exiting Creta SUV!
        ("w3_villa_gate_s2", z_mid, [43.5, 19.6, 0.0], math.pi + 0.04, 18.0),
        ("w3_villa_gate_n3", z_mid, [54.5, 29.0, 0.0], -0.15, 25.0),
        ("w3_villa_gate_s3", z_end, [68.5, 17.0, 0.0], math.pi - 0.05, 10.0),
    ]
    for gname, zid, gpos, gyaw, gate_deg in villa_gates:
        instances.append(
            _inst(
                gname, zid, "villa_compound_gate_wall", "architecture", gpos, gyaw,
                static=False,
                part_states={"iron_gate_leaf": {"hinge_deg": gate_deg}},
                randomize={"gate_swing_deg": [max(0.0, gate_deg - 15.0), min(88.0, gate_deg + 15.0)]},
            )
        )

    # All required World 3 villa props, hazards, vehicles & actors
    instances.extend([
        # Entry security + blind corner mirror + speedbump
        _inst("w3_guard_stop_entry", z_ent, "security_guard_stop_gesture", "actors", [9.2, 16.8, 0.0], 2.75,
              static=False, part_states={"signal_arm": {"raise_deg": 78.0}}),
        _inst("w3_speedbump_entry", z_ent, "speed_breaker_rubber", "props_society", [12.5, 18.3, 0.0], 0.12,
              scale=[1.0, 0.82, 1.0]),
        _inst("w3_convex_mirror_curve", z_mid, "convex_blind_corner_mirror", "props_society", [30.2, 26.2, 0.0], -2.10),

        # Mud pot tree gamlas lining villa gates
        _inst("w3_gamla_1", z_ent, "mud_pot_tree_gamla", "props_society", [11.6, 22.0, 0.0], 0.40),
        _inst("w3_gamla_2", z_ent, "mud_pot_tree_gamla", "props_society", [17.8, 22.8, 0.0], 1.10),
        _inst("w3_gamla_3", z_mid, "mud_pot_tree_gamla", "props_society", [31.2, 26.8, 0.0], 0.75),
        _inst("w3_gamla_4", z_mid, "mud_pot_tree_gamla", "props_society", [47.2, 20.6, 0.0], 2.15),
        _inst("w3_gamla_5", z_end, "mud_pot_tree_gamla", "props_society", [64.8, 25.4, 0.0], 0.25),

        # Low-hanging tree branches (0.90m head-height overhang hazard!)
        _inst("w3_low_branch_1", z_ent, "hanging_tree_branch_low", "props_society", [16.8, 20.8, 0.0], -0.45),
        _inst("w3_low_branch_2", z_mid, "hanging_tree_branch_low", "props_society", [44.2, 26.5, 0.0], -0.85),
        _inst("w3_low_branch_3", z_end, "hanging_tree_branch_low", "props_society", [63.5, 24.4, 0.0], -0.55),

        # Lawn sprinklers spraying water onto the path
        _inst("w3_sprinkler_1", z_ent, "lawn_sprinkler_water_spray", "props_society", [21.8, 17.8, 0.0], 0.30),
        _inst("w3_sprinkler_2", z_mid, "lawn_sprinkler_water_spray", "props_society", [41.5, 21.8, 0.0], -0.40),
        _inst("w3_sprinkler_3", z_end, "lawn_sprinkler_water_spray", "props_society", [67.0, 20.0, 0.0], 0.50),

        # Deep 6cm flood water NO-GO hazards
        _inst("w3_deep_flood_1", z_mid, "deep_flood_water_hazard", "props_society", [39.0, 24.2, 0.006], 0.12),
        _inst("w3_deep_flood_2", z_end, "deep_flood_water_hazard", "props_society", [62.2, 22.4, 0.006], -0.15),

        # Open drain missing iron grate (wheel-trap cliff!)
        _inst("w3_open_drain_1", z_mid, "open_drain_missing_grate", "props_society", [28.4, 19.6, 0.0], 0.24),
        _inst("w3_open_drain_2", z_mid, "open_drain_missing_grate", "props_society", [48.6, 22.5, 0.0], -0.08),

        # Exiting Creta SUV nose-out from Villa Gate N2!
        _inst("w3_suv_exiting_villa", z_mid, "indian_suv_creta", "vehicles", [34.4, 26.6, 0.0], -1.35,
              static=False, paint_rgb=[0.93, 0.94, 0.96], headlights_on=True,
              waypoints=[[34.4, 28.0, 0.0], [34.4, 25.0, 0.0], [34.4, 28.0, 0.0]], speed_mps=0.75,
              randomize={"paint": True, "headlights_prob": 1.0}),
        _inst("w3_suv_parked_villa", z_end, "indian_suv_creta", "vehicles", [73.5, 19.2, 0.0], 2.85,
              paint_rgb=[0.12, 0.26, 0.52], randomize={"paint": True}),

        # Bicycles, skateboard, football + kid chasing football
        _inst("w3_adult_mtb_1", z_ent, "adult_bicycle_mtb", "vehicles", [23.5, 22.0, 0.0], -0.35,
              randomize={"jitter_xy": 0.22, "jitter_yaw": 0.35}),
        _inst("w3_adult_mtb_2", z_mid, "adult_bicycle_mtb", "vehicles", [50.2, 26.2, 0.0], -2.65,
              randomize={"jitter_xy": 0.22, "jitter_yaw": 0.35}),
        _inst("w3_kids_bike_1", z_mid, "kids_bicycle_basket", "vehicles", [46.5, 26.0, 0.0], -1.25,
              randomize={"jitter_xy": 0.20, "jitter_yaw": 0.45}),
        _inst("w3_kids_bike_2", z_end, "kids_bicycle_basket", "vehicles", [66.2, 24.4, 0.0], -0.75,
              randomize={"jitter_xy": 0.20, "jitter_yaw": 0.45}),
        _inst("w3_skateboard_1", z_mid, "skateboard_waveboard", "vehicles", [45.2, 24.1, 0.0], 0.42,
              randomize={"jitter_xy": 0.25, "jitter_yaw": 1.1}),
        _inst("w3_skateboard_2", z_end, "skateboard_waveboard", "vehicles", [60.8, 21.4, 0.0], -0.55,
              randomize={"jitter_xy": 0.25, "jitter_yaw": 1.1}),
        _inst("w3_football_1", z_mid, "football_on_floor", "props_society", [52.4, 24.0, 0.0], 0.0,
              randomize={"jitter_xy": 0.35, "jitter_yaw": 3.14}),
        _inst("w3_kid_chasing_ball", z_mid, "kid_chasing_football", "actors", [54.2, 25.4, 0.0], -2.35,
              static=False, waypoints=[[54.2, 25.4, 0.0], [52.0, 23.8, 0.0], [54.2, 25.4, 0.0]], speed_mps=1.85,
              randomize={"jitter_xy": 0.25, "jitter_yaw": 0.35}),

        # Pet dog on leash + Indian stray dogs + society golf cart
        _inst("w3_pet_leash_pair_1", z_ent, "pet_dog_leash_pair", "actors", [20.2, 20.6, 0.0], 2.70,
              static=False, waypoints=[[20.2, 20.6, 0.0], [16.5, 19.6, 0.0], [20.2, 20.6, 0.0]], speed_mps=0.75),
        _inst("w3_pet_leash_pair_2", z_end, "pet_dog_leash_pair", "actors", [68.2, 23.0, 0.0], -2.95,
              static=False, waypoints=[[68.2, 23.0, 0.0], [64.0, 22.8, 0.0], [68.2, 23.0, 0.0]], speed_mps=0.72),
        _inst("w3_stray_dog_1", z_mid, "stray_dog_indian", "actors", [36.8, 22.2, 0.0], 0.90,
              static=False, waypoints=[[36.8, 22.2, 0.0], [38.5, 24.5, 0.0], [36.8, 22.2, 0.0]], speed_mps=1.35,
              randomize={"jitter_xy": 0.30, "jitter_yaw": 0.80}),
        _inst("w3_stray_dog_2", z_end, "stray_dog_indian", "actors", [65.2, 21.0, 0.0], 2.25,
              randomize={"jitter_xy": 0.30, "jitter_yaw": 1.0}),
        _inst("w3_society_golf_cart", z_end, "society_golf_cart", "vehicles", [71.5, 22.1, 0.0], math.pi - 0.05,
              static=False, headlights_on=True,
              waypoints=[[73.0, 22.1, 0.0], [65.0, 22.4, 0.0], [73.0, 22.1, 0.0]], speed_mps=1.50),
        _inst("w3_garden_hose", z_mid, "garden_hose_and_leaves", "props_society", [42.6, 20.8, 0.0], 0.20),
        _inst("w3_pigeons", z_ent, "pigeon_flock_ground", "actors", [14.0, 18.8, 0.0], 0.55),
    ])

    camera_waypoints = [
        {"id": "w3_wp01_entry_guard_gamla", "zone_id": z_ent, "pos": [6.0, 18.0, 0.88], "yaw": 0.05, "pitch_deg": -7.0, "tag": "w3_villa_entry_guard_speedbump_gamla"},
        {"id": "w3_wp02_low_branch_pigeons", "zone_id": z_ent, "pos": [12.8, 18.5, 0.88], "yaw": 0.25, "pitch_deg": -4.0, "tag": "w3_hanging_tree_branch_low_villa_gate"},
        {"id": "w3_wp03_sprinkler_pet_leash", "zone_id": z_ent, "pos": [16.5, 19.2, 0.88], "yaw": 0.16, "pitch_deg": -8.0, "tag": "w3_lawn_sprinkler_pet_dog_leash_pair"},
        {"id": "w3_wp04_mtb_open_drain", "zone_id": z_ent, "pos": [22.2, 19.6, 0.88], "yaw": 0.22, "pitch_deg": -10.0, "tag": "w3_adult_mtb_open_drain_missing_grate"},
        {"id": "w3_wp05_villa_exiting_suv", "zone_id": z_mid, "pos": [29.2, 22.2, 0.88], "yaw": 0.55, "pitch_deg": -6.0, "tag": "w3_creta_suv_exiting_villa_compound_gate"},
        {"id": "w3_wp06_stray_dog_deep_flood", "zone_id": z_mid, "pos": [34.2, 23.0, 0.88], "yaw": 0.14, "pitch_deg": -11.0, "tag": "w3_stray_dog_deep_flood_water_hazard"},
        {"id": "w3_wp07_sprinkler_branch_2", "zone_id": z_mid, "pos": [38.5, 24.1, 0.88], "yaw": 0.05, "pitch_deg": -8.0, "tag": "w3_sprinkler_spray_low_hanging_branch"},
        {"id": "w3_wp08_skateboard_kids_bike", "zone_id": z_mid, "pos": [42.4, 24.4, 0.88], "yaw": 0.05, "pitch_deg": -10.0, "tag": "w3_skateboard_waveboard_kids_bicycle"},
        {"id": "w3_wp09_open_drain_football", "zone_id": z_mid, "pos": [47.2, 24.2, 0.88], "yaw": -0.08, "pitch_deg": -9.0, "tag": "w3_open_drain_football_kid_chasing"},
        {"id": "w3_wp10_kid_chasing_ball_close", "zone_id": z_mid, "pos": [50.4, 24.2, 0.88], "yaw": 0.10, "pitch_deg": -8.0, "tag": "w3_kid_chasing_football_mtb"},
        {"id": "w3_wp11_flood_branch_east", "zone_id": z_end, "pos": [58.0, 22.8, 0.88], "yaw": -0.10, "pitch_deg": -9.0, "tag": "w3_deep_flood_2_skateboard_stray_dog"},
        {"id": "w3_wp12_golf_cart_pet_leash", "zone_id": z_end, "pos": [64.2, 22.1, 0.88], "yaw": 0.04, "pitch_deg": -6.0, "tag": "w3_society_golf_cart_pet_leash_villa"},
    ]

    return {
        "schema_version": "6.0.0",
        "project": "DeccanHeights_Sim_v6_MultiWorld",
        "world_id": "world_3_villa_community",
        "archetype": "world_3_villa_community",
        "title": "World 3 — Gated Villa & Row-House Streets (Kokapet / Tellapur Style)",
        "description": "Winding curved villa avenue lined with compound gates, terracotta tree gamlas, head-height hanging branches, lawn sprinklers, deep 6cm flood hazards, missing-grate open drains, cyclists, skateboards, kids chasing footballs, pet dog leashes, stray dogs, society golf cart, and SUV exiting a villa gate.",
        "coordinate_convention": COORD_CONVENTION,
        "shared_contract": SHARED_CONTRACT,
        "bounds_m": {"x_min": 0.0, "x_max": 86.0, "y_min": 0.0, "y_max": 44.0, "z_min": 0.0, "z_max": 12.0},
        "robot_camera_spec": DEFAULT_CAMERA_SPEC,
        "robot_spawn": {"x": 6.0, "y": 18.0, "z": 0.0, "yaw": 0.05, "zone_id": z_ent},
        "zones": zones,
        "camera_waypoints": camera_waypoints,
        "floor_zones": floor_zones,
        "enclosure_surfaces": enclosure_surfaces,
        "lights": lights,
        "instances": instances,
        "randomization_profile": {
            "lighting_regimes": ALL_8_LIGHTING_REGIMES,
            "camera_pitch_jitter_deg": 3.5,
            "camera_roll_jitter_deg": 2.0,
            "camera_xy_jitter_m": 0.18,
        },
    }


# =============================================================================
# WORLD 4: ULTRA-LUXURY GLASS & MARBLE TOWER (Neopolis / Mumbai Style)
# =============================================================================
def build_world_4_luxury_glass_tower() -> dict[str, Any]:
    """
    World 4 — Ultra-Luxury Glass & Marble Tower (Neopolis / Mumbai Style):
      - Zone 1 (z=0.0): Drop-off portico + grand `polished_lobby_marble` hall with
        `revolving_glass_lobby_door`, `lobby_glass_entrance` side door, `plush_lobby_carpet_runner`,
        `multi_lift_bank_6door`, `lobby_sofa_and_reception`, `wet_floor_aframe`, `potted_plant_tulsi`,
        `resident_wheelchair`, `human_adult_saree`.
      - Zone 2 (z=-3.8): `b3_spiral_helix_ramp` descending to luxury SUV underground parking!
    """
    z_lob = "w4_grand_glass_lobby"
    z_b3 = "w4_b3_helix_suv_cellar"
    b3_z = -3.8  # < -0.5m so weather_dust_lighting treats B3 automatically as enclosed cellar!

    zones = [
        {
            "id": z_lob,
            "title": "Grand Mirror-Marble Lobby, Revolving Glass Door & 6-Door Multi-Lift Bank",
            "origin_xyz": [0.0, 0.0, 0.0],
            "size_xy": [42.0, 26.0],
            "floor_z": 0.0,
            "enclosed": False,
            "floorings": ["flamed_podium_granite", "polished_lobby_marble", "vitrified_corridor_tile", "lift_chequered_steel", "monsoon_puddle_water"],
        },
        {
            "id": z_b3,
            "title": "B3 Spiral Helix Ramp & Luxury SUV Underground Valet Cellar",
            "origin_xyz": [0.0, 32.0, b3_z],
            "size_xy": [46.0, 28.0],
            "floor_z": b3_z,
            "enclosed": True,
            "floorings": ["grooved_ramp_concrete", "vdf_basement_concrete", "soapy_carwash_epoxy"],
        },
    ]

    floor_zones = [
        # Drop-off portico (x=0..11) + Grand polished Italian marble hall (x=11..38)
        {
            "id": "w4_floor_portico_granite",
            "zone_id": z_lob,
            "material": "flamed_podium_granite",
            "center": [5.5, 13.0, 0.0],
            "size": [11.2, 24.0, 0.14],
            "uv_scale": [10.0, 20.0],
            "semantic_id": -1,
        },
        {
            "id": "w4_floor_grand_marble",
            "zone_id": z_lob,
            "material": "polished_lobby_marble",
            "center": [24.5, 13.0, 0.012],
            "size": [27.0, 22.0, 0.12],
            "uv_scale": [14.0, 11.0],
            "semantic_id": -1,
        },
        {
            "id": "w4_floor_lift_wing_vitrified",
            "zone_id": z_lob,
            "material": "vitrified_corridor_tile",
            "center": [35.5, 13.0, 0.018],
            "size": [5.5, 14.0, 0.04],
            "uv_scale": [3.5, 9.0],
            "semantic_id": -1,
        },
        {
            "id": "w4_floor_lift_sill_steel",
            "zone_id": z_lob,
            "material": "lift_chequered_steel",
            "center": [31.5, 13.0, 0.022],
            "size": [1.4, 9.6, 0.02],
            "uv_scale": [1.5, 8.0],
            "semantic_id": -1,
        },
        {
            "id": "w4_puddle_wet_marble",
            "zone_id": z_lob,
            "material": "monsoon_puddle_water",
            "center": [22.2, 16.4, 0.025],
            "size": [3.0, 2.0, 0.01],
            "is_puddle": True,
            "semantic_id": 7,
        },
        # B3 Spiral Helix Cellar Floor
        {
            "id": "w4_floor_b3_vdf_concrete",
            "zone_id": z_b3,
            "material": "vdf_basement_concrete",
            "center": [23.0, 46.0, b3_z],
            "size": [44.0, 26.0, 0.14],
            "uv_scale": [16.0, 10.0],
            "semantic_id": -1,
        },
        {
            "id": "w4_floor_b3_helix_grooved",
            "zone_id": z_b3,
            "material": "grooved_ramp_concrete",
            "center": [35.0, 46.0, b3_z + 0.012],
            "size": [14.0, 8.0, 0.04],
            "uv_scale": [6.0, 3.5],
            "semantic_id": -1,
        },
        {
            "id": "w4_floor_b3_valet_epoxy",
            "zone_id": z_b3,
            "material": "soapy_carwash_epoxy",
            "center": [12.0, 40.0, b3_z + 0.014],
            "size": [8.0, 5.5, 0.03],
            "uv_scale": [3.5, 2.5],
            "semantic_id": 7,
        },
    ]

    enclosure_surfaces = [
        # Grand double-height lobby canopy & warm stone walls (leaving west glass facade open for light/glass doors)
        {"id": "w4_lobby_ceiling", "zone_id": z_lob, "center": [24.5, 13.0, 4.35], "size": [27.4, 22.4, 0.24], "color": [0.92, 0.90, 0.87], "ceiling": True},
        {"id": "w4_lobby_wall_north", "zone_id": z_lob, "center": [24.5, 24.0, 2.15], "size": [27.4, 0.30, 4.30], "color": [0.89, 0.86, 0.81]},
        {"id": "w4_lobby_wall_south", "zone_id": z_lob, "center": [24.5, 2.0, 2.15], "size": [27.4, 0.30, 4.30], "color": [0.89, 0.86, 0.81]},
        {"id": "w4_lobby_wall_east", "zone_id": z_lob, "center": [38.0, 13.0, 2.15], "size": [0.30, 22.4, 4.30], "color": [0.86, 0.83, 0.78]},
        {"id": "w4_facade_pier_s", "zone_id": z_lob, "center": [11.0, 5.6, 2.15], "size": [0.35, 7.2, 4.30], "color": [0.82, 0.80, 0.77]},
        {"id": "w4_facade_pier_n", "zone_id": z_lob, "center": [11.0, 22.2, 2.15], "size": [0.35, 3.6, 4.30], "color": [0.82, 0.80, 0.77]},
        {"id": "w4_portico_canopy", "zone_id": z_lob, "center": [6.0, 13.0, 4.25], "size": [10.0, 14.0, 0.26], "color": [0.76, 0.75, 0.73], "ceiling": True},
        # B3 Helix Cellar Enclosure
        {"id": "w4_b3_ceiling", "zone_id": z_b3, "center": [23.0, 46.0, b3_z + 3.48], "size": [44.4, 26.4, 0.18], "color": [0.46, 0.49, 0.54], "ceiling": True},
        {"id": "w4_b3_wall_west", "zone_id": z_b3, "center": [1.0, 46.0, b3_z + 1.72], "size": [0.28, 26.4, 3.5], "color": [0.54, 0.57, 0.61]},
        {"id": "w4_b3_wall_east", "zone_id": z_b3, "center": [45.0, 46.0, b3_z + 1.72], "size": [0.28, 26.4, 3.5], "color": [0.54, 0.57, 0.61]},
        {"id": "w4_b3_wall_south", "zone_id": z_b3, "center": [23.0, 33.0, b3_z + 1.72], "size": [44.4, 0.28, 3.5], "color": [0.54, 0.57, 0.61]},
        {"id": "w4_b3_wall_north", "zone_id": z_b3, "center": [23.0, 59.0, b3_z + 1.72], "size": [44.4, 0.28, 3.5], "color": [0.54, 0.57, 0.61]},
    ]

    lights = [
        {"id": "sun_hyderabad", "type": "SUN", "pos": [10.0, 13.0, 48.0], "energy_w": 8.0, "color": [1.0, 0.97, 0.91], "role": "sun"},
        {"id": "streetlamp_w4_portico", "type": "POINT", "pos": [4.5, 13.0, 3.85], "energy_w": 360.0, "color": [1.0, 0.88, 0.68], "role": "streetlamp"},
        # Warm luxury marble lobby architectural ceiling panels
        {"id": "w4_lobby_chandelier_1", "type": "AREA", "pos": [16.5, 13.0, 4.10], "size": [2.8, 2.8], "energy_w": 240.0, "color": [1.0, 0.94, 0.82], "role": "interior"},
        {"id": "w4_lobby_chandelier_2", "type": "AREA", "pos": [24.5, 13.0, 4.10], "size": [2.8, 2.8], "energy_w": 240.0, "color": [1.0, 0.94, 0.82], "role": "interior"},
        {"id": "w4_lobby_lift_wash", "type": "AREA", "pos": [30.0, 13.0, 4.10], "size": [1.6, 8.0], "energy_w": 260.0, "color": [1.0, 0.96, 0.88], "role": "interior"},
        # B3 Helix Cellar tubes + ramp daylight blast
        {"id": "ramp_daylight_blast", "type": "AREA", "pos": [42.0, 46.0, b3_z + 2.8], "size": [3.2, 4.5], "energy_w": 2600.0, "color": [1.0, 0.96, 0.88], "role": "ramp_blast"},
        {"id": "w4_b3_tube_1", "type": "AREA", "pos": [10.0, 46.0, b3_z + 3.25], "size": [2.0, 0.24], "energy_w": 72.0, "color": [0.90, 0.95, 1.0], "role": "basement_tube"},
        {"id": "w4_b3_tube_2", "type": "AREA", "pos": [20.0, 46.0, b3_z + 3.25], "size": [2.0, 0.24], "energy_w": 72.0, "color": [0.90, 0.95, 1.0], "role": "basement_tube"},
        {"id": "w4_b3_tube_3", "type": "AREA", "pos": [30.0, 46.0, b3_z + 3.25], "size": [2.0, 0.24], "energy_w": 72.0, "color": [0.90, 0.95, 1.0], "role": "basement_tube"},
    ]

    instances: list[dict[str, Any]] = [
        # --- Zone 1: Grand Glass & Marble Lobby ---
        _inst("w4_revolving_glass_door", z_lob, "revolving_glass_lobby_door", "architecture", [11.0, 12.2, 0.015], 0.0,
              static=False, part_states={"glass_rotor": {"rot_z_deg": 24.0}}, randomize={"rot_z_deg": [0.0, 90.0]}),
        _inst("w4_side_glass_entrance", z_lob, "lobby_glass_entrance", "architecture", [11.0, 17.6, 0.015], 0.0,
              static=False, part_states={"glass_leaf_l": {"slide_y": -0.42}, "glass_leaf_r": {"slide_y": 0.42}},
              randomize={"door_open_frac": [0.0, 0.95]}),
        _inst("w4_multi_lift_bank_6door", z_lob, "multi_lift_bank_6door", "architecture", [33.0, 13.0, 0.018], -1.5708,
              static=False, part_states={"lift_a_door": {"slide_y": 0.45}, "lift_b_door": {"slide_y": -0.35}},
              randomize={"door_open_frac": [0.0, 1.0]}),
        _inst("w4_carpet_runner_1", z_lob, "plush_lobby_carpet_runner", "props_society", [16.8, 12.2, 0.018], 0.0),
        _inst("w4_carpet_runner_2", z_lob, "plush_lobby_carpet_runner", "props_society", [22.4, 12.2, 0.018], 0.0),
        _inst("w4_lobby_sofa_south", z_lob, "lobby_sofa_and_reception", "props_society", [18.5, 6.8, 0.015], 1.5708),
        _inst("w4_lobby_reception_north", z_lob, "lobby_sofa_and_reception", "props_society", [23.8, 20.6, 0.015], -1.5708),
        _inst("w4_wet_floor_aframe_1", z_lob, "wet_floor_aframe", "props_society", [20.4, 16.0, 0.015], 0.55,
              randomize={"jitter_xy": 0.14, "jitter_yaw": 0.40}),
        _inst("w4_wet_floor_aframe_2", z_lob, "wet_floor_aframe", "props_society", [26.8, 10.2, 0.015], -0.45),
        _inst("w4_mop_cart_lobby", z_lob, "housekeeping_mop_cart", "props_society", [24.2, 17.8, 0.015], -1.20),
        _inst("w4_smart_locker_concierge", z_lob, "smart_locker_bank", "props_society", [36.8, 20.4, 0.015], math.pi),
        _inst("w4_tulsi_planter_1", z_lob, "potted_plant_tulsi", "props_corridor", [13.4, 9.6, 0.015], 0.0),
        _inst("w4_tulsi_planter_2", z_lob, "potted_plant_tulsi", "props_corridor", [13.4, 15.0, 0.015], 0.8),
        _inst("w4_tulsi_planter_3", z_lob, "potted_plant_tulsi", "props_corridor", [28.6, 7.6, 0.015], 1.2),
        _inst("w4_tulsi_planter_4", z_lob, "potted_plant_tulsi", "props_corridor", [28.6, 18.4, 0.015], 2.0),

        # Luxury Lobby Actors
        _inst("w4_resident_wheelchair", z_lob, "resident_wheelchair", "actors", [15.8, 16.4, 0.015], -0.45,
              static=False, waypoints=[[15.8, 16.4, 0.015], [19.0, 14.5, 0.015], [15.8, 16.4, 0.015]], speed_mps=0.55,
              randomize={"jitter_xy": 0.16, "jitter_yaw": 0.25}),
        _inst("w4_human_saree_lobby", z_lob, "human_adult_saree", "actors", [25.6, 13.2, 0.015], -2.85,
              static=False, waypoints=[[25.6, 13.2, 0.015], [21.5, 13.0, 0.015], [25.6, 13.2, 0.015]], speed_mps=0.82,
              randomize={"jitter_xy": 0.18, "jitter_yaw": 0.30}),
        _inst("w4_chatting_group_lifts", z_lob, "chatting_neighbors_group", "actors", [29.4, 11.4, 0.015], 2.80,
              static=False, randomize={"jitter_xy": 0.16, "jitter_yaw": 0.30}),
        _inst("w4_concierge_guard_stop", z_lob, "security_guard_stop_gesture", "actors", [9.2, 14.6, 0.015], -2.65,
              static=False, part_states={"signal_arm": {"raise_deg": 78.0}}),
        _inst("w4_portico_suv_vip", z_lob, "indian_suv_creta", "vehicles", [4.2, 8.8, 0.0], 1.5708,
              paint_rgb=[0.08, 0.09, 0.12], headlights_on=True, randomize={"paint": True}),

        # --- Zone 2: B3 Spiral Helix Ramp & Luxury SUV Cellar ---
        _inst("w4_b3_bay_0_0", z_b3, "basement_bay_8x8", "architecture", [8.0, 42.0, b3_z], 0.0),
        _inst("w4_b3_bay_1_0", z_b3, "basement_bay_8x8", "architecture", [16.0, 42.0, b3_z], 0.0),
        _inst("w4_b3_bay_2_0", z_b3, "basement_bay_8x8", "architecture", [24.0, 42.0, b3_z], 0.0),
        _inst("w4_b3_bay_0_1", z_b3, "basement_bay_8x8", "architecture", [8.0, 50.0, b3_z], 0.0),
        _inst("w4_b3_bay_1_1", z_b3, "basement_bay_8x8", "architecture", [16.0, 50.0, b3_z], 0.0),
        _inst("w4_b3_bay_2_1", z_b3, "basement_bay_8x8", "architecture", [24.0, 50.0, b3_z], 0.0),
        _inst("w4_b3_spiral_helix_ramp", z_b3, "b3_spiral_helix_ramp", "architecture", [36.0, 46.0, b3_z], 0.0),
        _inst("w4_b3_convex_mirror", z_b3, "convex_blind_corner_mirror", "props_society", [30.0, 49.4, b3_z], -2.25),

        # Luxury SUV Parking Fleet + EV Wallboxes
        _inst("w4_b3_suv_1", z_b3, "indian_suv_creta", "vehicles", [12.0, 53.5, b3_z], -1.5708,
              paint_rgb=[0.93, 0.94, 0.96], part_states={"rear_boot_hatch": {"open_deg": 74.0}},
              randomize={"paint": True, "boot_open_prob": 0.85}),
        _inst("w4_b3_suv_2", z_b3, "indian_suv_creta", "vehicles", [19.5, 53.5, b3_z], -1.5708,
              paint_rgb=[0.09, 0.10, 0.12], headlights_on=True, randomize={"paint": True}),
        _inst("w4_b3_suv_3", z_b3, "indian_suv_creta", "vehicles", [12.0, 39.2, b3_z], 1.5708,
              paint_rgb=[0.32, 0.35, 0.40], randomize={"paint": True}),
        _inst("w4_b3_suv_4_ramp", z_b3, "indian_suv_creta", "vehicles", [27.5, 45.6, b3_z], math.pi,
              paint_rgb=[0.11, 0.25, 0.50], headlights_on=True, randomize={"paint": True, "headlights_prob": 1.0}),
        _inst("w4_b3_ev_charger_1", z_b3, "ev_wallbox_and_cable", "props_society", [15.5, 51.8, b3_z], 0.40),
        _inst("w4_b3_ev_charger_2", z_b3, "ev_wallbox_and_cable", "props_society", [15.5, 40.4, b3_z], -0.45),
        _inst("w4_b3_cone_1", z_b3, "traffic_cone_set", "props_society", [29.8, 43.2, b3_z], 0.0),
        _inst("w4_b3_barricade", z_b3, "society_barricade_steel", "props_society", [21.0, 41.2, b3_z], 0.35),
        _inst("w4_b3_guard", z_b3, "human_security_guard", "actors", [28.6, 48.2, b3_z], -2.20),
    ]

    camera_waypoints = [
        # Grand Marble & Glass Lobby (8 waypoints)
        {"id": "w4_wp01_portico_revolving", "zone_id": z_lob, "pos": [6.4, 12.2, 0.88], "yaw": 0.02, "pitch_deg": -5.0, "tag": "w4_revolving_glass_door_portico"},
        {"id": "w4_wp02_side_glass_bypass", "zone_id": z_lob, "pos": [6.8, 17.2, 0.88], "yaw": 0.08, "pitch_deg": -5.0, "tag": "w4_side_glass_entrance_guard_stop"},
        {"id": "w4_wp03_carpet_runner_marble", "zone_id": z_lob, "pos": [13.5, 12.2, 0.88], "yaw": 0.04, "pitch_deg": -9.0, "tag": "w4_plush_carpet_runner_mirror_marble"},
        {"id": "w4_wp04_wheelchair_wet_aframe", "zone_id": z_lob, "pos": [14.2, 17.4, 0.88], "yaw": -0.30, "pitch_deg": -8.0, "tag": "w4_resident_wheelchair_wet_floor_aframe"},
        {"id": "w4_wp05_sofa_tulsi_saree", "zone_id": z_lob, "pos": [18.8, 10.6, 0.88], "yaw": 0.26, "pitch_deg": -6.0, "tag": "w4_lobby_sofa_tulsi_human_saree"},
        {"id": "w4_wp06_marble_glare_wet", "zone_id": z_lob, "pos": [18.8, 15.4, 0.88], "yaw": 0.20, "pitch_deg": -9.0, "tag": "w4_wet_marble_puddle_mop_reception"},
        {"id": "w4_wp07_6door_lift_bank_center", "zone_id": z_lob, "pos": [23.8, 13.0, 0.88], "yaw": 0.00, "pitch_deg": -5.0, "tag": "w4_multi_lift_bank_6door_saree"},
        {"id": "w4_wp08_6door_lift_crowd", "zone_id": z_lob, "pos": [25.6, 15.4, 0.88], "yaw": -0.45, "pitch_deg": -6.0, "tag": "w4_multi_lift_bank_chatting_crowd"},
        # B3 Spiral Helix Ramp & Luxury SUV Cellar (4 waypoints)
        {"id": "w4_wp09_b3_suv_openboot_ev", "zone_id": z_b3, "pos": [9.0, 46.5, b3_z + 0.88], "yaw": 0.52, "pitch_deg": -7.0, "tag": "w4_b3_luxury_suv_openboot_ev_charger"},
        {"id": "w4_wp10_b3_suv_valet_aisle", "zone_id": z_b3, "pos": [16.8, 46.0, b3_z + 0.88], "yaw": -0.05, "pitch_deg": -7.0, "tag": "w4_b3_oncoming_suv_highbeam_pillars"},
        {"id": "w4_wp11_b3_helix_approach", "zone_id": z_b3, "pos": [22.8, 46.2, b3_z + 0.88], "yaw": 0.04, "pitch_deg": -5.0, "tag": "w4_b3_spiral_helix_ramp_mirror"},
        {"id": "w4_wp12_b3_helix_mouth", "zone_id": z_b3, "pos": [29.4, 46.0, b3_z + 0.88], "yaw": 0.00, "pitch_deg": -4.0, "tag": "w4_b3_spiral_helix_ramp_hdr"},
    ]

    return {
        "schema_version": "6.0.0",
        "project": "DeccanHeights_Sim_v6_MultiWorld",
        "world_id": "world_4_luxury_glass_tower",
        "archetype": "world_4_luxury_glass_tower",
        "title": "World 4 — Ultra-Luxury Glass & Marble Tower (Neopolis / Mumbai Style)",
        "description": "Grand mirror-polished Italian marble hall featuring 6-door multi-lift bank, revolving glass NO-GO door beside sliding glass bypass entrance, plush carpet runners, reception sofas, wet-floor signs, tulsi planters, wheelchair resident, saree pedestrian, and B3 spiral helix ramp to luxury SUV parking.",
        "coordinate_convention": COORD_CONVENTION,
        "shared_contract": SHARED_CONTRACT,
        "bounds_m": {"x_min": 0.0, "x_max": 46.0, "y_min": 0.0, "y_max": 60.0, "z_min": b3_z, "z_max": 5.0},
        "robot_camera_spec": DEFAULT_CAMERA_SPEC,
        "robot_spawn": {"x": 6.4, "y": 12.2, "z": 0.0, "yaw": 0.0, "zone_id": z_lob},
        "zones": zones,
        "camera_waypoints": camera_waypoints,
        "floor_zones": floor_zones,
        "enclosure_surfaces": enclosure_surfaces,
        "lights": lights,
        "instances": instances,
        "randomization_profile": {
            "lighting_regimes": ALL_8_LIGHTING_REGIMES,
            "camera_pitch_jitter_deg": 3.0,
            "camera_roll_jitter_deg": 1.8,
            "camera_xy_jitter_m": 0.16,
        },
    }


# =============================================================================
# WORLD 5: HEAVY RENOVATION / NEWLY HANDED-OVER HIGH-RISE SOCIETY
# =============================================================================
def build_world_5_heavy_renovation() -> dict[str, Any]:
    """
    World 5 — Newly Handed-Over Heavy Renovation Society:
      - Zone 1 (z=0.0): Dusty handover service yard with `tata_ace_mini_truck`, `concrete_mixer_drum`,
        `bamboo_scaffolding_barricade`, `stacked_granite_marble_slabs`, `bisleri_water_can_stack`,
        `lpg_cylinder_and_crates`, `overflowing_trash_bags`, `corridor_cement_tiles_stack`,
        `renovation_ladder_paint`, and `human_security_guard`!
      - Zone 2 (z=24.0): Dusty Floor 8 handover corridor with `renovation_plywood_lift_liner`,
        `hanging_plastic_dust_curtain`, `stacked_granite_marble_slabs`, `renovation_ladder_paint`,
        `corridor_cement_tiles_stack`, `bisleri_water_can_stack`, `lpg_cylinder_and_crates`,
        `overflowing_trash_bags`, and `human_security_guard`!
    """
    z_yrd = "w5_renovation_service_yard"
    z_f8 = "w5_handover_corridor_f8"
    f8_z = 24.0  # > 10.0m so weather_dust_lighting automatically treats F8 as indoor enclosed!

    zones = [
        {
            "id": z_yrd,
            "title": "Dusty Handover Construction Yard, Scaffolding, Mixer & Tata Ace",
            "origin_xyz": [0.0, 0.0, 0.0],
            "size_xy": [46.0, 26.0],
            "floor_z": 0.0,
            "enclosed": False,
            "floorings": ["vdf_basement_concrete", "broken_paver_rough", "gravel_mud_soil", "kota_service_stone", "monsoon_puddle_water"],
        },
        {
            "id": z_f8,
            "title": "Floor 8 Plywood-Lined Service Lift & Dust-Curtain Renovation Corridor",
            "origin_xyz": [10.0, 34.0, f8_z],
            "size_xy": [34.0, 10.0],
            "floor_z": f8_z,
            "enclosed": True,
            "floorings": ["kota_service_stone", "vdf_basement_concrete", "lift_chequered_steel"],
        },
    ]

    floor_zones = [
        {
            "id": "w5_floor_yard_broken_paver",
            "zone_id": z_yrd,
            "material": "broken_paver_rough",
            "center": [23.0, 13.0, 0.0],
            "size": [46.0, 26.0, 0.14],
            "uv_scale": [22.0, 13.0],
            "semantic_id": -1,
        },
        {
            "id": "w5_floor_yard_gravel_sand",
            "zone_id": z_yrd,
            "material": "gravel_mud_soil",
            "center": [19.0, 10.5, 0.012],
            "size": [14.0, 8.0, 0.04],
            "uv_scale": [6.0, 3.5],
            "semantic_id": -1,
        },
        {
            "id": "w5_floor_yard_vdf_apron",
            "zone_id": z_yrd,
            "material": "vdf_basement_concrete",
            "center": [35.0, 13.0, 0.010],
            "size": [14.0, 12.0, 0.04],
            "uv_scale": [6.0, 5.0],
            "semantic_id": -1,
        },
        {
            "id": "w5_floor_yard_kota_porch",
            "zone_id": z_yrd,
            "material": "kota_service_stone",
            "center": [42.0, 13.0, 0.016],
            "size": [6.0, 10.0, 0.04],
            "uv_scale": [3.0, 5.0],
            "semantic_id": -1,
        },
        {
            "id": "w5_puddle_cement_runoff",
            "zone_id": z_yrd,
            "material": "monsoon_puddle_water",
            "center": [23.5, 14.5, 0.018],
            "size": [3.4, 2.2, 0.01],
            "is_puddle": True,
            "semantic_id": 7,
        },
        # Floor 8 Dusty Raw Screed & Kota Corridor
        {
            "id": "w5_floor_f8_lift_steel",
            "zone_id": z_f8,
            "material": "lift_chequered_steel",
            "center": [12.8, 39.0, f8_z + 0.008],
            "size": [2.2, 1.8, 0.04],
            "uv_scale": [2.0, 2.0],
            "semantic_id": -1,
        },
        {
            "id": "w5_floor_f8_lobby_kota",
            "zone_id": z_f8,
            "material": "kota_service_stone",
            "center": [15.4, 39.0, f8_z],
            "size": [3.2, 5.4, 0.10],
            "uv_scale": [2.2, 3.5],
            "semantic_id": -1,
        },
        {
            "id": "w5_floor_f8_corridor_vdf",
            "zone_id": z_f8,
            "material": "vdf_basement_concrete",
            "center": [28.0, 39.0, f8_z],
            "size": [22.0, 1.90, 0.10],
            "uv_scale": [12.0, 1.2],
            "semantic_id": -1,
        },
    ]

    enclosure_surfaces = [
        # Raw grey plastered construction perimeter & tower podium facade
        {"id": "w5_wall_south", "zone_id": z_yrd, "center": [23.0, 0.3, 1.5], "size": [46.0, 0.30, 3.0], "color": [0.68, 0.67, 0.64]},
        {"id": "w5_wall_north", "zone_id": z_yrd, "center": [23.0, 25.7, 1.5], "size": [46.0, 0.30, 3.0], "color": [0.68, 0.67, 0.64]},
        {"id": "w5_tower_facade_east", "zone_id": z_yrd, "center": [45.6, 13.0, 6.0], "size": [0.40, 26.0, 12.0], "color": [0.74, 0.72, 0.68]},
        # Floor 8 enclosed dusty handover landing & corridor walls
        {"id": "w5_f8_lobby_ceiling", "zone_id": z_f8, "center": [15.4, 39.0, f8_z + 2.94], "size": [3.4, 5.6, 0.14], "color": [0.76, 0.75, 0.72], "ceiling": True},
        {"id": "w5_f8_lobby_wall_n", "zone_id": z_f8, "center": [15.4, 41.75, f8_z + 1.46], "size": [3.4, 0.18, 2.92], "color": [0.74, 0.73, 0.70]},
        {"id": "w5_f8_lobby_wall_s", "zone_id": z_f8, "center": [15.4, 36.25, f8_z + 1.46], "size": [3.4, 0.18, 2.92], "color": [0.74, 0.73, 0.70]},
        {"id": "w5_f8_lobby_jamb_n", "zone_id": z_f8, "center": [17.0, 40.82, f8_z + 1.46], "size": [0.18, 1.85, 2.92], "color": [0.74, 0.73, 0.70]},
        {"id": "w5_f8_lobby_jamb_s", "zone_id": z_f8, "center": [17.0, 37.18, f8_z + 1.46], "size": [0.18, 1.85, 2.92], "color": [0.74, 0.73, 0.70]},
        {"id": "w5_f8_corr_end_east", "zone_id": z_f8, "center": [39.05, 39.0, f8_z + 1.46], "size": [0.20, 2.0, 2.92], "color": [0.74, 0.73, 0.70]},
    ]

    lights = [
        {"id": "sun_hyderabad", "type": "SUN", "pos": [22.0, 13.0, 45.0], "energy_w": 7.8, "color": [1.0, 0.96, 0.88], "role": "sun"},
        {"id": "streetlamp_w5_1", "type": "POINT", "pos": [12.0, 18.0, 4.6], "energy_w": 340.0, "color": [1.0, 0.80, 0.44], "role": "streetlamp"},
        {"id": "streetlamp_w5_2", "type": "POINT", "pos": [30.0, 18.0, 4.6], "energy_w": 340.0, "color": [1.0, 0.80, 0.44], "role": "streetlamp"},
        # Harsh temporary handover corridor tube lights
        {"id": "w5_f8_tube_lobby", "type": "AREA", "pos": [15.4, 39.0, f8_z + 2.78], "size": [1.2, 0.20], "energy_w": 66.0, "color": [0.92, 0.96, 1.0], "role": "corridor_tube"},
        {"id": "w5_f8_tube_1", "type": "AREA", "pos": [20.5, 39.0, f8_z + 2.78], "size": [1.2, 0.18], "energy_w": 52.0, "color": [0.90, 0.94, 1.0], "role": "corridor_tube"},
        {"id": "w5_f8_tube_2", "type": "AREA", "pos": [26.5, 39.0, f8_z + 2.78], "size": [1.2, 0.18], "energy_w": 52.0, "color": [0.90, 0.94, 1.0], "role": "corridor_tube"},
        {"id": "w5_f8_tube_3", "type": "AREA", "pos": [33.5, 39.0, f8_z + 2.78], "size": [1.2, 0.18], "energy_w": 52.0, "color": [0.90, 0.94, 1.0], "role": "corridor_tube"},
    ]

    instances: list[dict[str, Any]] = [
        # --- Zone 1: Dusty Construction & Unloading Yard ---
        _inst("w5_guard_gate", z_yrd, "human_security_guard", "actors", [9.2, 11.4, 0.0], 2.65, static=False,
              part_states={"arm_r": {"raise_deg": 72.0}}),
        _inst("w5_guard_stop_yard", z_yrd, "security_guard_stop_gesture", "actors", [28.4, 15.2, 0.0], -2.55,
              static=False, part_states={"signal_arm": {"raise_deg": 84.0}}),
        _inst("w5_bamboo_scaffold_1", z_yrd, "bamboo_scaffolding_barricade", "props_society", [13.5, 16.4, 0.0], -0.18),
        _inst("w5_bamboo_scaffold_2", z_yrd, "bamboo_scaffolding_barricade", "props_society", [32.8, 17.6, 0.0], -0.35),
        _inst("w5_bamboo_scaffold_3", z_yrd, "bamboo_scaffolding_barricade", "props_society", [42.5, 18.8, 0.0], 1.5708),
        _inst("w5_concrete_mixer_1", z_yrd, "concrete_mixer_drum", "props_society", [19.4, 11.8, 0.0], 0.45,
              static=False, part_states={"mixer_drum": {"spin_deg": 28.0}}, randomize={"spin_deg": [0.0, 360.0]}),
        _inst("w5_concrete_mixer_2", z_yrd, "concrete_mixer_drum", "props_society", [34.2, 9.6, 0.0], 2.15,
              static=False, part_states={"mixer_drum": {"spin_deg": 110.0}}, randomize={"spin_deg": [0.0, 360.0]}),
        _inst("w5_granite_slabs_yard_1", z_yrd, "stacked_granite_marble_slabs", "props_corridor", [16.2, 14.8, 0.0], 0.25),
        _inst("w5_granite_slabs_yard_2", z_yrd, "stacked_granite_marble_slabs", "props_corridor", [30.2, 10.6, 0.0], -0.35),
        _inst("w5_tata_ace_1", z_yrd, "tata_ace_mini_truck", "vehicles", [26.8, 12.6, 0.0], 2.95,
              headlights_on=True, part_states={"rear_tailgate": {"open_deg": 75.0}},
              randomize={"jitter_xy": 0.16, "jitter_yaw": 0.08}),
        _inst("w5_tata_ace_2", z_yrd, "tata_ace_mini_truck", "vehicles", [39.2, 12.8, 0.0], math.pi,
              part_states={"rear_tailgate": {"open_deg": 85.0}}),
        _inst("w5_cement_tiles_yard_1", z_yrd, "corridor_cement_tiles_stack", "props_corridor", [21.8, 16.0, 0.0], 0.12),
        _inst("w5_cement_tiles_yard_2", z_yrd, "corridor_cement_tiles_stack", "props_corridor", [35.6, 15.2, 0.0], -0.22),
        _inst("w5_ladder_paint_yard", z_yrd, "renovation_ladder_paint", "props_corridor", [15.4, 10.6, 0.0], 0.55),
        _inst("w5_bisleri_yard", z_yrd, "bisleri_water_can_stack", "props_corridor", [31.6, 14.0, 0.0], 0.30),
        _inst("w5_lpg_crates_yard", z_yrd, "lpg_cylinder_and_crates", "props_society", [36.8, 11.4, 0.0], 0.45),
        _inst("w5_trash_bags_yard_1", z_yrd, "overflowing_trash_bags", "props_corridor", [23.6, 10.8, 0.0], 0.25),
        _inst("w5_trash_bags_yard_2", z_yrd, "overflowing_trash_bags", "props_corridor", [38.2, 15.8, 0.0], -0.45),
        _inst("w5_barricade_yard", z_yrd, "society_barricade_steel", "props_society", [11.2, 14.2, 0.0], 0.55),
        _inst("w5_cone_yard_1", z_yrd, "traffic_cone_set", "props_society", [17.8, 13.6, 0.0], 0.0),
        _inst("w5_cone_yard_2", z_yrd, "traffic_cone_set", "props_society", [24.2, 14.8, 0.0], 0.0),
        _inst("w5_water_hose_yard", z_yrd, "water_tanker_hose", "props_society", [22.0, 12.8, 0.0], 0.95),
        _inst("w5_plywood_liner_staging", z_yrd, "renovation_plywood_lift_liner", "props_corridor", [41.2, 9.5, 0.018], math.pi),

        # --- Zone 2: Floor 8 Handover Renovation Corridor ---
        _inst("w5_service_lift_f8", z_f8, "service_lift_module", "architecture", [12.8, 39.0, f8_z], 0.0,
              static=False,
              part_states={
                  "cabin_door_l": {"slide_y": -0.46}, "cabin_door_r": {"slide_y": 0.46},
                  "landing_door_l": {"slide_y": -0.46}, "landing_door_r": {"slide_y": 0.46},
              },
              randomize={"door_open_frac": [0.35, 1.0]}),
        _inst("w5_plywood_lift_liner_f8", z_f8, "renovation_plywood_lift_liner", "props_corridor", [12.9, 39.0, f8_z + 0.01], 0.0),

        _inst("w5_f8_corr_0", z_f8, "corridor_segment_f12", "architecture", [18.5, 39.0, f8_z], 0.0),
        _inst("w5_f8_corr_1", z_f8, "corridor_segment_f12", "architecture", [21.5, 39.0, f8_z], 0.0),
        _inst("w5_f8_corr_2", z_f8, "corridor_segment_f12", "architecture", [24.5, 39.0, f8_z], 0.0),
        _inst("w5_f8_corr_3", z_f8, "corridor_segment_f12", "architecture", [27.5, 39.0, f8_z], 0.0),
        _inst("w5_f8_corr_4", z_f8, "corridor_segment_f12", "architecture", [30.5, 39.0, f8_z], 0.0),
        _inst("w5_f8_corr_5", z_f8, "corridor_segment_f12", "architecture", [33.5, 39.0, f8_z], 0.0),
        _inst("w5_f8_corr_6", z_f8, "corridor_segment_f12", "architecture", [36.5, 39.0, f8_z], 0.0),

        # Raw flat entrances along Floor 8
        _inst("w5_f8_door_801", z_f8, "flat_door_with_grill", "architecture", [20.0, 39.90, f8_z], -1.5708),
        _inst("w5_f8_door_802", z_f8, "flat_door_with_grill", "architecture", [26.0, 38.10, f8_z], 1.5708),
        _inst("w5_f8_door_803", z_f8, "flat_door_with_grill", "architecture", [32.0, 39.90, f8_z], -1.5708,
              part_states={"grill_door_leaf": {"hinge_deg": 45.0}}, randomize={"grill_swing_deg": [20.0, 70.0]}),

        # Heavy Corridor Renovation Clutter & Plastic Dust Curtains!
        _inst("w5_f8_dust_curtain_1", z_f8, "hanging_plastic_dust_curtain", "props_corridor", [21.2, 39.0, f8_z], 0.0,
              static=False, part_states={"curtain_flap": {"swing_deg": 10.0}}, randomize={"swing_deg": [-12.0, 18.0]}),
        _inst("w5_f8_dust_curtain_2", z_f8, "hanging_plastic_dust_curtain", "props_corridor", [31.0, 39.0, f8_z], 0.0,
              static=False, part_states={"curtain_flap": {"swing_deg": -8.0}}, randomize={"swing_deg": [-15.0, 15.0]}),
        _inst("w5_f8_granite_slabs_1", z_f8, "stacked_granite_marble_slabs", "props_corridor", [18.8, 39.50, f8_z], 0.0,
              randomize={"jitter_xy": 0.05, "jitter_yaw": 0.08}),
        _inst("w5_f8_granite_slabs_2", z_f8, "stacked_granite_marble_slabs", "props_corridor", [27.4, 38.50, f8_z], 0.05),
        _inst("w5_f8_ladder_paint_1", z_f8, "renovation_ladder_paint", "props_corridor", [23.8, 39.46, f8_z], 0.12,
              randomize={"jitter_xy": 0.08, "jitter_yaw": 0.18}),
        _inst("w5_f8_cement_tiles_1", z_f8, "corridor_cement_tiles_stack", "props_corridor", [25.4, 38.52, f8_z], 0.0),
        _inst("w5_f8_bisleri_f8", z_f8, "bisleri_water_can_stack", "props_corridor", [29.0, 39.56, f8_z], 0.15),
        _inst("w5_f8_lpg_crates_f8", z_f8, "lpg_cylinder_and_crates", "props_society", [32.8, 38.54, f8_z], 0.10),
        _inst("w5_f8_trash_bags_f8", z_f8, "overflowing_trash_bags", "props_corridor", [34.4, 39.50, f8_z], -0.25),
        _inst("w5_f8_ladder_paint_2", z_f8, "renovation_ladder_paint", "props_corridor", [35.8, 38.56, f8_z], -0.15),
        _inst("w5_f8_guard_floor", z_f8, "human_security_guard", "actors", [16.0, 40.3, f8_z], -1.35, static=False),
        _inst("w5_f8_worker_corridor", z_f8, "human_adult_casual", "actors", [36.8, 39.15, f8_z], math.pi, static=False),
    ]

    camera_waypoints = [
        # Ground Dusty Renovation Yard (6 waypoints)
        {"id": "w5_wp01_yard_guard_scaffold", "zone_id": z_yrd, "pos": [5.5, 13.0, 0.88], "yaw": 0.06, "pitch_deg": -6.0, "tag": "w5_guard_barricade_bamboo_scaffolding"},
        {"id": "w5_wp02_slabs_mixer_ladder", "zone_id": z_yrd, "pos": [12.4, 12.6, 0.88], "yaw": 0.08, "pitch_deg": -8.0, "tag": "w5_granite_slabs_concrete_mixer_ladder"},
        {"id": "w5_wp03_mixer_tata_ace", "zone_id": z_yrd, "pos": [18.2, 13.8, 0.88], "yaw": -0.06, "pitch_deg": -7.0, "tag": "w5_concrete_mixer_tata_ace_mini_truck"},
        {"id": "w5_wp04_tata_ace_bisleri_guard", "zone_id": z_yrd, "pos": [23.8, 13.4, 0.88], "yaw": 0.10, "pitch_deg": -7.0, "tag": "w5_tata_ace_guard_stop_bisleri_slabs"},
        {"id": "w5_wp05_scaffold_lpg_mixer", "zone_id": z_yrd, "pos": [29.8, 13.6, 0.88], "yaw": -0.05, "pitch_deg": -7.0, "tag": "w5_scaffolding_lpg_mixer_cement_tiles"},
        {"id": "w5_wp06_plywood_liner_porch", "zone_id": z_yrd, "pos": [34.8, 12.2, 0.88], "yaw": -0.22, "pitch_deg": -6.0, "tag": "w5_tata_ace_2_plywood_liner_trash"},
        # Floor 8 Handover Renovation Corridor (6 waypoints)
        {"id": "w5_wp07_f8_plywood_lift_liner", "zone_id": z_f8, "pos": [16.4, 39.0, f8_z + 0.88], "yaw": math.pi, "pitch_deg": -6.0, "tag": "w5_renovation_plywood_lift_liner_guard"},
        {"id": "w5_wp08_f8_slabs_dust_curtain", "zone_id": z_f8, "pos": [16.6, 39.0, f8_z + 0.88], "yaw": 0.02, "pitch_deg": -8.0, "tag": "w5_granite_slabs_hanging_plastic_curtain"},
        {"id": "w5_wp09_f8_curtain_ladder_tiles", "zone_id": z_f8, "pos": [21.8, 39.0, f8_z + 0.88], "yaw": 0.02, "pitch_deg": -8.0, "tag": "w5_renovation_ladder_cement_tiles_f8"},
        {"id": "w5_wp10_f8_slabs_bisleri_curtain2", "zone_id": z_f8, "pos": [25.6, 39.0, f8_z + 0.88], "yaw": 0.01, "pitch_deg": -8.0, "tag": "w5_granite_slabs_bisleri_dust_curtain_2"},
        {"id": "w5_wp11_f8_lpg_trash_bags", "zone_id": z_f8, "pos": [31.5, 39.0, f8_z + 0.88], "yaw": 0.00, "pitch_deg": -8.0, "tag": "w5_lpg_cylinder_overflowing_trash_ladder"},
        {"id": "w5_wp12_f8_corridor_reverse", "zone_id": z_f8, "pos": [35.2, 39.0, f8_z + 0.88], "yaw": math.pi, "pitch_deg": -8.0, "tag": "w5_f8_renovation_gauntlet_reverse"},
    ]

    return {
        "schema_version": "6.0.0",
        "project": "DeccanHeights_Sim_v6_MultiWorld",
        "world_id": "world_5_heavy_renovation",
        "archetype": "world_5_heavy_renovation",
        "title": "World 5 — Newly Handed-Over Heavy Renovation Society",
        "description": "Newly handed-over dusty high-rise featuring raw plywood lift liner, hanging translucent plastic dust curtains, stacked granite/marble slabs, bamboo scaffolding barricades, concrete mixer drums, renovation ladders, cement/tile stacks, Tata Ace mini trucks, Bisleri water cans, LPG cylinders, overflowing trash bags, and security guards.",
        "coordinate_convention": COORD_CONVENTION,
        "shared_contract": SHARED_CONTRACT,
        "bounds_m": {"x_min": 0.0, "x_max": 46.0, "y_min": 0.0, "y_max": 44.0, "z_min": 0.0, "z_max": f8_z + 3.4},
        "robot_camera_spec": DEFAULT_CAMERA_SPEC,
        "robot_spawn": {"x": 5.5, "y": 13.0, "z": 0.0, "yaw": 0.0, "zone_id": z_yrd},
        "zones": zones,
        "camera_waypoints": camera_waypoints,
        "floor_zones": floor_zones,
        "enclosure_surfaces": enclosure_surfaces,
        "lights": lights,
        "instances": instances,
        "randomization_profile": {
            "lighting_regimes": ALL_8_LIGHTING_REGIMES,
            "camera_pitch_jitter_deg": 3.2,
            "camera_roll_jitter_deg": 2.0,
            "camera_xy_jitter_m": 0.12,
        },
    }


# =============================================================================
# INFINITE PROCEDURAL RANDOM SOCIETY GENERATOR (ANY INTEGER SEED)
# =============================================================================
def generate_random_society_layout(seed: int) -> dict[str, Any]:
    """
    Procedurally synthesize a completely valid, deterministic Indian Society layout JSON
    from ANY integer `seed`, mixing:
      - Corridor widths (`1.45 m`, `1.65 m`, `1.80 m`, `2.10 m`)
      - Lift architectures (`85cm` narrow passenger, `105cm` service +/- plywood liner, or `6-door` bank)
      - Outdoor archetype floorings & hazards across all 14 real Poly Haven 1K PBRs
      - Clutter density (`0.45..1.0`) across vehicles, social actors, corridor props, and v6 hazards
      - Lighting regime preferences & 12 curated robot-height (`floor_z + 0.88 m`) camera waypoints!
    """
    rng = random.Random(int(seed))

    corridor_width_m = rng.choice([1.45, 1.65, 1.80, 2.10])
    lift_type = rng.choice(["narrow_85cm", "service_105cm", "multi_6door"])
    renovation_mode = rng.random() < 0.45
    clutter_density = round(rng.uniform(0.50, 1.00), 2)

    ext_floor = rng.choice([
        "interlocking_pavers", "broken_paver_rough", "flamed_podium_granite", "gravel_mud_soil"
    ])
    lobby_floor = rng.choice([
        "polished_lobby_marble", "kota_service_stone", "vitrified_corridor_tile", "vdf_basement_concrete"
    ])
    corr_floor = rng.choice([
        "vitrified_corridor_tile", "kota_service_stone", "vdf_basement_concrete", "polished_lobby_marble"
    ])
    preferred_regimes = rng.sample(ALL_8_LIGHTING_REGIMES, k=len(ALL_8_LIGHTING_REGIMES))

    z_ext = f"rnd_{seed}_exterior"
    z_lob = f"rnd_{seed}_lobby_lifts"
    z_cor = f"rnd_{seed}_corridor_upper"
    up_z = 15.0  # > 10.0m -> automatically treated as enclosed indoor floor!

    zones = [
        {
            "id": z_ext,
            "title": f"Procedural Seed {seed} — Exterior Approach & Vehicle/Hazard Lane",
            "origin_xyz": [0.0, 0.0, 0.0],
            "size_xy": [42.0, 22.0],
            "floor_z": 0.0,
            "enclosed": False,
            "floorings": [ext_floor, "unpainted_concrete_bump", "monsoon_puddle_water"],
        },
        {
            "id": z_lob,
            "title": f"Procedural Seed {seed} — Tower Lobby ({lift_type})",
            "origin_xyz": [42.0, 0.0, 0.0],
            "size_xy": [20.0, 22.0],
            "floor_z": 0.0,
            "enclosed": True,
            "floorings": [lobby_floor, "lift_chequered_steel"],
        },
        {
            "id": z_cor,
            "title": f"Procedural Seed {seed} — Upper Corridor ({corridor_width_m:.2f}m wide)",
            "origin_xyz": [10.0, 30.0, up_z],
            "size_xy": [32.0, 10.0],
            "floor_z": up_z,
            "enclosed": True,
            "floorings": [corr_floor, "lift_chequered_steel"],
        },
    ]

    floor_zones = [
        {
            "id": f"rnd_{seed}_floor_ext",
            "zone_id": z_ext,
            "material": ext_floor,
            "center": [21.0, 11.0, 0.0],
            "size": [42.0, 22.0, 0.14],
            "uv_scale": [24.0, 12.0],
            "semantic_id": -1,
        },
        {
            "id": f"rnd_{seed}_floor_bump_strip",
            "zone_id": z_ext,
            "material": "unpainted_concrete_bump",
            "center": [14.0, 11.0, 0.010],
            "size": [4.0, 8.0, 0.03],
            "uv_scale": [2.0, 4.0],
            "semantic_id": -1,
        },
        {
            "id": f"rnd_{seed}_puddle_ext",
            "zone_id": z_ext,
            "material": "monsoon_puddle_water",
            "center": [rng.uniform(18.0, 26.0), rng.uniform(9.5, 12.5), 0.016],
            "size": [3.2, 2.2, 0.01],
            "is_puddle": True,
            "semantic_id": 7,
        },
        {
            "id": f"rnd_{seed}_floor_lobby",
            "zone_id": z_lob,
            "material": lobby_floor,
            "center": [52.0, 11.0, 0.012],
            "size": [20.0, 22.0, 0.12],
            "uv_scale": [10.0, 11.0],
            "semantic_id": -1,
        },
        {
            "id": f"rnd_{seed}_floor_corr_lift",
            "zone_id": z_cor,
            "material": "lift_chequered_steel",
            "center": [13.0, 35.0, up_z + 0.008],
            "size": [2.2, 1.8, 0.04],
            "uv_scale": [2.0, 2.0],
            "semantic_id": -1,
        },
        {
            "id": f"rnd_{seed}_floor_corr_main",
            "zone_id": z_cor,
            "material": corr_floor,
            "center": [26.0, 35.0, up_z],
            "size": [25.0, corridor_width_m + 0.20, 0.10],
            "uv_scale": [14.0, 1.2],
            "semantic_id": -1,
        },
    ]

    wall_tint = [round(rng.uniform(0.72, 0.90), 3) for _ in range(3)]
    half_cw = corridor_width_m * 0.5
    enclosure_surfaces = [
        {"id": f"rnd_{seed}_wall_s", "zone_id": z_ext, "center": [21.0, 0.3, 1.4], "size": [42.0, 0.30, 2.8], "color": wall_tint},
        {"id": f"rnd_{seed}_wall_n", "zone_id": z_ext, "center": [21.0, 21.7, 1.4], "size": [42.0, 0.30, 2.8], "color": wall_tint},
        {"id": f"rnd_{seed}_lobby_ceil", "zone_id": z_lob, "center": [52.0, 11.0, 3.85], "size": [20.2, 22.2, 0.22], "color": wall_tint, "ceiling": True},
        {"id": f"rnd_{seed}_lobby_wall_e", "zone_id": z_lob, "center": [62.0, 11.0, 1.9], "size": [0.30, 22.2, 3.8], "color": wall_tint},
        {"id": f"rnd_{seed}_lobby_wall_n", "zone_id": z_lob, "center": [52.0, 22.0, 1.9], "size": [20.2, 0.30, 3.8], "color": wall_tint},
        {"id": f"rnd_{seed}_lobby_wall_s", "zone_id": z_lob, "center": [52.0, 0.0, 1.9], "size": [20.2, 0.30, 3.8], "color": wall_tint},
        # Upper corridor enclosure matching exact sampled corridor_width_m
        {"id": f"rnd_{seed}_corr_ceil", "zone_id": z_cor, "center": [26.0, 35.0, up_z + 2.90], "size": [26.0, corridor_width_m + 0.4, 0.14], "color": wall_tint, "ceiling": True},
        {"id": f"rnd_{seed}_corr_wall_n", "zone_id": z_cor, "center": [26.0, 35.0 + half_cw + 0.12, up_z + 1.45], "size": [26.0, 0.18, 2.90], "color": wall_tint},
        {"id": f"rnd_{seed}_corr_wall_s", "zone_id": z_cor, "center": [26.0, 35.0 - half_cw - 0.12, up_z + 1.45], "size": [26.0, 0.18, 2.90], "color": wall_tint},
        {"id": f"rnd_{seed}_corr_wall_e", "zone_id": z_cor, "center": [38.9, 35.0, up_z + 1.45], "size": [0.18, corridor_width_m + 0.4, 2.90], "color": wall_tint},
    ]

    lamp_color = rng.choice([[1.0, 0.78, 0.42], [1.0, 0.86, 0.62], [0.95, 0.96, 1.0]])
    lights = [
        {"id": "sun_hyderabad", "type": "SUN", "pos": [24.0, 11.0, 48.0], "energy_w": round(rng.uniform(6.5, 8.8), 2), "color": [1.0, 0.96, 0.89], "role": "sun"},
        {"id": f"streetlamp_rnd_{seed}_1", "type": "POINT", "pos": [12.0, 15.5, 4.4], "energy_w": 340.0, "color": lamp_color, "role": "streetlamp"},
        {"id": f"streetlamp_rnd_{seed}_2", "type": "POINT", "pos": [28.0, 15.5, 4.4], "energy_w": 340.0, "color": lamp_color, "role": "streetlamp"},
        {"id": f"rnd_{seed}_lobby_area", "type": "AREA", "pos": [51.0, 11.0, 3.62], "size": [2.4, 3.2], "energy_w": round(rng.uniform(140.0, 240.0), 1), "color": [1.0, 0.95, 0.86], "role": "interior"},
        {"id": f"rnd_{seed}_corr_tube_1", "type": "AREA", "pos": [19.0, 35.0, up_z + 2.74], "size": [1.2, 0.18], "energy_w": 58.0, "color": [0.92, 0.96, 1.0], "role": "corridor_tube"},
        {"id": f"rnd_{seed}_corr_tube_2", "type": "AREA", "pos": [27.0, 35.0, up_z + 2.74], "size": [1.2, 0.18], "energy_w": 58.0, "color": [0.92, 0.96, 1.0], "role": "corridor_tube"},
        {"id": f"rnd_{seed}_corr_tube_3", "zone_id": z_cor, "type": "AREA", "pos": [34.5, 35.0, up_z + 2.74], "size": [1.2, 0.18], "energy_w": 58.0, "color": [0.92, 0.96, 1.0], "role": "corridor_tube"},
    ]

    instances: list[dict[str, Any]] = []

    # Procedural Exterior Vehicles + Hazards + Social Actors
    ext_vehicle_pool = [
        ("indian_suv_creta", "vehicles"),
        ("indian_hatchback_swift", "vehicles"),
        ("indian_motorcycle_pulsar", "vehicles"),
        ("indian_scooter_activa", "vehicles"),
        ("delivery_scooter_swiggy", "vehicles"),
        ("indian_auto_rickshaw", "vehicles"),
        ("society_golf_cart", "vehicles"),
        ("tata_ace_mini_truck", "vehicles"),
        ("adult_bicycle_mtb", "vehicles"),
    ]
    ext_hazard_pool = [
        ("deep_flood_water_hazard", "props_society"),
        ("open_drain_missing_grate", "props_society"),
        ("lawn_sprinkler_water_spray", "props_society"),
        ("hanging_tree_branch_low", "props_society"),
        ("bamboo_scaffolding_barricade", "props_society"),
        ("concrete_mixer_drum", "props_society"),
        ("convex_blind_corner_mirror", "props_society"),
        ("unpainted_concrete_speedbump", "props_society"),
        ("mud_pot_tree_gamla", "props_society"),
        ("society_barricade_steel", "props_society"),
    ]
    ext_actor_pool = [
        ("security_guard_stop_gesture", "actors"),
        ("sleeping_stray_dog", "actors"),
        ("stray_dog_indian", "actors"),
        ("pet_dog_leash_pair", "actors"),
        ("kid_chasing_football", "actors"),
        ("resident_wheelchair", "actors"),
        ("human_adult_saree", "actors"),
        ("chatting_neighbors_group", "actors"),
    ]

    instances.append(_inst(f"rnd_{seed}_gate", z_ext, "gate_security_hub", "architecture", [5.0, 11.0, 0.0], 0.0,
                           static=False, part_states={"boom_arm": {"lift_deg": round(rng.uniform(10.0, 75.0), 1)}}))

    n_ext_v = max(3, int(round(6 * clutter_density)))
    for k in range(n_ext_v):
        aid, cat = rng.choice(ext_vehicle_pool)
        px = 10.0 + k * (26.0 / max(1, n_ext_v)) + rng.uniform(-0.8, 0.8)
        py = rng.choice([7.6, 14.4]) + rng.uniform(-0.6, 0.6)
        instances.append(_inst(f"rnd_{seed}_veh_{k}", z_ext, aid, cat, [px, py, 0.0], rng.uniform(-math.pi, math.pi),
                               headlights_on=(rng.random() < 0.35), randomize={"paint": True}))

    n_ext_h = max(4, int(round(7 * clutter_density)))
    chosen_hazards = rng.sample(ext_hazard_pool, k=min(n_ext_h, len(ext_hazard_pool)))
    for k, (aid, cat) in enumerate(chosen_hazards):
        px = 11.5 + k * (26.0 / max(1, len(chosen_hazards)))
        py = 11.0 + rng.choice([-2.1, 0.0, 2.1])
        instances.append(_inst(f"rnd_{seed}_haz_{k}", z_ext, aid, cat, [px, py, 0.0], rng.uniform(-0.4, 0.4)))

    n_ext_a = max(3, int(round(5 * clutter_density)))
    chosen_actors = rng.sample(ext_actor_pool, k=min(n_ext_a, len(ext_actor_pool)))
    for k, (aid, cat) in enumerate(chosen_actors):
        px = 9.0 + k * (28.0 / max(1, len(chosen_actors)))
        py = 11.0 + rng.uniform(-2.6, 2.6)
        instances.append(_inst(f"rnd_{seed}_act_{k}", z_ext, aid, cat, [px, py, 0.0], rng.uniform(-math.pi, math.pi),
                               static=False))

    # Lobby entrance (revolving glass vs standard sliding glass) + sampled lift bank type
    if rng.random() < 0.5:
        instances.append(_inst(f"rnd_{seed}_revolving", z_lob, "revolving_glass_lobby_door", "architecture", [42.5, 11.0, 0.014], 0.0,
                               static=False, part_states={"glass_rotor": {"rot_z_deg": round(rng.uniform(0, 90), 1)}}))
        instances.append(_inst(f"rnd_{seed}_side_glass", z_lob, "lobby_glass_entrance", "architecture", [42.5, 16.0, 0.014], 0.0,
                               static=False, part_states={"glass_leaf_l": {"slide_y": -0.4}, "glass_leaf_r": {"slide_y": 0.4}}))
    else:
        instances.append(_inst(f"rnd_{seed}_glass_main", z_lob, "lobby_glass_entrance", "architecture", [42.5, 11.0, 0.014], 0.0,
                               static=False, part_states={"glass_leaf_l": {"slide_y": -0.4}, "glass_leaf_r": {"slide_y": 0.4}}))

    if lift_type == "multi_6door":
        instances.append(_inst(f"rnd_{seed}_lift_lobby", z_lob, "multi_lift_bank_6door", "architecture", [58.0, 11.0, 0.014], -1.5708, static=False))
        instances.append(_inst(f"rnd_{seed}_carpet", z_lob, "plush_lobby_carpet_runner", "props_society", [48.5, 11.0, 0.016], 0.0))
    elif lift_type == "narrow_85cm":
        instances.append(_inst(f"rnd_{seed}_lift_lobby", z_lob, "narrow_passenger_lift_85cm", "architecture", [58.5, 11.0, 0.014], math.pi,
                               static=False, part_states={"door_l": {"slide_y": -0.35}, "door_r": {"slide_y": 0.35}}))
    else:
        instances.append(_inst(f"rnd_{seed}_lift_lobby", z_lob, "service_lift_module", "architecture", [58.5, 11.0, 0.014], math.pi, static=False))
        if renovation_mode:
            instances.append(_inst(f"rnd_{seed}_plywood_lobby", z_lob, "renovation_plywood_lift_liner", "props_corridor", [58.4, 11.0, 0.02], math.pi))

    instances.append(_inst(f"rnd_{seed}_sofa", z_lob, "lobby_sofa_and_reception", "props_society", [49.5, 5.2, 0.014], 1.5708))
    instances.append(_inst(f"rnd_{seed}_wet_aframe", z_lob, "wet_floor_aframe", "props_society", [47.2, 13.8, 0.014], 0.4))
    instances.append(_inst(f"rnd_{seed}_locker", z_lob, "smart_locker_bank", "props_society", [56.0, 18.2, 0.014], -1.5708))

    # Upper Corridor built to exact sampled corridor_width_m
    if lift_type == "narrow_85cm":
        instances.append(_inst(f"rnd_{seed}_lift_up", z_cor, "narrow_passenger_lift_85cm", "architecture", [13.0, 35.0, up_z], 0.0,
                               static=False, part_states={"door_l": {"slide_y": -0.36}, "door_r": {"slide_y": 0.36}}))
    else:
        instances.append(_inst(f"rnd_{seed}_lift_up", z_cor, "service_lift_module", "architecture", [13.0, 35.0, up_z], 0.0, static=False))
        if renovation_mode:
            instances.append(_inst(f"rnd_{seed}_plywood_up", z_cor, "renovation_plywood_lift_liner", "props_corridor", [13.1, 35.0, up_z + 0.01], 0.0))

    corr_asset = "tight_corridor_145cm" if corridor_width_m <= 1.50 else "corridor_segment_f12"
    base_corr_w = 1.45 if corr_asset == "tight_corridor_145cm" else 1.80
    corr_scale_y = round(corridor_width_m / base_corr_w, 4)
    for seg_i in range(7):
        instances.append(
            _inst(f"rnd_{seed}_corr_seg_{seg_i}", z_cor, corr_asset, "architecture", [17.5 + seg_i * 3.0, 35.0, up_z], 0.0,
                  scale=[1.0, corr_scale_y, 1.0])
        )

    corr_prop_pool = [
        ("detailed_shoes_chappals_mix", "props_corridor"),
        ("flat_door_dustbins_pair", "props_corridor"),
        ("rangoli_kolam_decal", "props_corridor"),
        ("bisleri_water_can_stack", "props_corridor"),
        ("wooden_shoe_rack", "props_corridor"),
        ("potted_plant_tulsi", "props_corridor"),
        ("overflowing_trash_bags", "props_corridor"),
        ("cloth_drying_stand_rack", "props_corridor"),
        ("renovation_ladder_paint", "props_corridor"),
        ("corridor_cement_tiles_stack", "props_corridor"),
        ("stacked_granite_marble_slabs", "props_corridor"),
        ("hanging_plastic_dust_curtain", "props_corridor"),
        ("chatting_neighbors_group", "actors"),
        ("security_guard_stop_gesture", "actors"),
    ]
    n_corr_props = max(6, int(round(10 * clutter_density)))
    chosen_cprops = rng.sample(corr_prop_pool, k=min(n_corr_props, len(corr_prop_pool)))
    edge_off = max(0.32, half_cw - 0.30)
    for k, (aid, cat) in enumerate(chosen_cprops):
        px = 18.2 + k * (18.5 / max(1, len(chosen_cprops)))
        if aid in ("hanging_plastic_dust_curtain", "chatting_neighbors_group", "security_guard_stop_gesture"):
            py = 35.0
            sc = [0.85, 0.85, 1.0] if (corridor_width_m <= 1.50 and aid == "chatting_neighbors_group") else None
        elif aid == "rangoli_kolam_decal":
            py = 35.0 + rng.choice([-0.22, 0.22])
            sc = [0.72, 0.72, 1.0]
        else:
            py = 35.0 + (edge_off if k % 2 == 0 else -edge_off)
            sc = None
        pz = up_z + (0.005 if aid == "rangoli_kolam_decal" else 0.0)
        instances.append(_inst(f"rnd_{seed}_cprop_{k}", z_cor, aid, cat, [px, py, pz],
                               math.pi if aid == "security_guard_stop_gesture" else rng.uniform(-0.2, 0.2),
                               scale=sc, static=(cat != "actors")))

    camera_waypoints = [
        {"id": f"rnd_{seed}_wp01", "zone_id": z_ext, "pos": [6.5, 11.0, 0.88], "yaw": 0.04, "pitch_deg": -7.0, "tag": "rnd_ext_gate_entry"},
        {"id": f"rnd_{seed}_wp02", "zone_id": z_ext, "pos": [13.0, 11.0, 0.88], "yaw": -0.08, "pitch_deg": -8.0, "tag": "rnd_ext_mid_west"},
        {"id": f"rnd_{seed}_wp03", "zone_id": z_ext, "pos": [20.5, 11.0, 0.88], "yaw": 0.10, "pitch_deg": -9.0, "tag": "rnd_ext_hazards_center"},
        {"id": f"rnd_{seed}_wp04", "zone_id": z_ext, "pos": [28.0, 11.0, 0.88], "yaw": -0.06, "pitch_deg": -8.0, "tag": "rnd_ext_mid_east"},
        {"id": f"rnd_{seed}_wp05", "zone_id": z_ext, "pos": [35.5, 11.0, 0.88], "yaw": 0.02, "pitch_deg": -6.0, "tag": "rnd_ext_lobby_approach"},
        {"id": f"rnd_{seed}_wp06", "zone_id": z_lob, "pos": [45.0, 11.0, 0.88], "yaw": 0.05, "pitch_deg": -7.0, "tag": "rnd_lobby_interior"},
        {"id": f"rnd_{seed}_wp07", "zone_id": z_lob, "pos": [50.5, 12.2, 0.88], "yaw": -0.18, "pitch_deg": -6.0, "tag": "rnd_lobby_lift_bank"},
        {"id": f"rnd_{seed}_wp08", "zone_id": z_lob, "pos": [53.5, 8.8, 0.88], "yaw": 0.25, "pitch_deg": -7.0, "tag": "rnd_lobby_locker_sofa"},
        {"id": f"rnd_{seed}_wp09", "zone_id": z_cor, "pos": [16.5, 35.0, up_z + 0.88], "yaw": math.pi, "pitch_deg": -6.0, "tag": "rnd_upper_lift_door"},
        {"id": f"rnd_{seed}_wp10", "zone_id": z_cor, "pos": [17.0, 35.0, up_z + 0.88], "yaw": 0.01, "pitch_deg": -9.0, "tag": "rnd_upper_corr_west"},
        {"id": f"rnd_{seed}_wp11", "zone_id": z_cor, "pos": [24.0, 35.0, up_z + 0.88], "yaw": -0.01, "pitch_deg": -9.0, "tag": "rnd_upper_corr_mid"},
        {"id": f"rnd_{seed}_wp12", "zone_id": z_cor, "pos": [31.0, 35.0, up_z + 0.88], "yaw": 0.01, "pitch_deg": -8.0, "tag": "rnd_upper_corr_east"},
    ]

    return {
        "schema_version": "6.0.0",
        "project": "DeccanHeights_Sim_v6_MultiWorld",
        "world_id": f"random_society_seed_{seed}",
        "archetype": "procedural_random",
        "procedural_params": {
            "seed": int(seed),
            "corridor_width_m": corridor_width_m,
            "lift_type": lift_type,
            "renovation_mode": renovation_mode,
            "clutter_density": clutter_density,
            "exterior_floor": ext_floor,
            "lobby_floor": lobby_floor,
            "corridor_floor": corr_floor,
        },
        "title": f"Procedural Indian Society (Seed {seed} | {corridor_width_m:.2f}m corridor | {lift_type})",
        "description": f"Deterministically generated Indian gated society from seed={seed} mixing corridor width {corridor_width_m}m, lift type {lift_type}, floorings ({ext_floor}, {lobby_floor}, {corr_floor}), clutter density {clutter_density}, and renovation={renovation_mode}.",
        "coordinate_convention": COORD_CONVENTION,
        "shared_contract": SHARED_CONTRACT,
        "bounds_m": {"x_min": 0.0, "x_max": 62.0, "y_min": 0.0, "y_max": 40.0, "z_min": 0.0, "z_max": up_z + 3.4},
        "robot_camera_spec": DEFAULT_CAMERA_SPEC,
        "robot_spawn": {"x": 6.5, "y": 11.0, "z": 0.0, "yaw": 0.0, "zone_id": z_ext},
        "zones": zones,
        "camera_waypoints": camera_waypoints,
        "floor_zones": floor_zones,
        "enclosure_surfaces": enclosure_surfaces,
        "lights": lights,
        "instances": instances,
        "randomization_profile": {
            "lighting_regimes": preferred_regimes,
            "camera_pitch_jitter_deg": 3.2,
            "camera_roll_jitter_deg": 2.0,
            "camera_xy_jitter_m": 0.10,
        },
    }


# =============================================================================
# CLI ENTRYPOINT
# =============================================================================
WORLD_BUILDERS = {
    "world_2_tight_midsize": build_world_2_tight_midsize,
    "world_3_villa_community": build_world_3_villa_community,
    "world_4_luxury_glass_tower": build_world_4_luxury_glass_tower,
    "world_5_heavy_renovation": build_world_5_heavy_renovation,
}


def generate_all_v6_worlds(output_dir: Path = WORLDS_V6_DIR) -> dict[str, Path]:
    assets_map, valid_floorings, sem_classes = load_merged_v6_catalogs()
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    for wid, builder in WORLD_BUILDERS.items():
        layout = builder()
        errs = validate_layout(layout, assets_map, valid_floorings)
        if errs:
            raise ValueError(f"Validation failed for {wid}:\n  " + "\n  ".join(errs))
        out_path = output_dir / f"{wid}_layout.json"
        out_path.write_text(json.dumps(layout, indent=2), encoding="utf-8")
        written[wid] = out_path
        unique_assets = len({i["asset_id"] for i in layout["instances"]})
        print(
            f"[OK] {out_path.name:42s} | {len(layout['instances']):3d} instances | "
            f"{unique_assets:2d} unique assets | {len(layout['camera_waypoints']):2d} waypoints | "
            f"{len(layout['floor_zones']):2d} floors"
        )

    print(f"[Catalog] Verified against {len(assets_map)} Smart Assets, {len(valid_floorings)} PBR floorings, {len(sem_classes)} semantic classes.")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DeccanHeights_Sim v6 Multi-World JSON Layouts")
    parser.add_argument("--output-dir", default=str(WORLDS_V6_DIR))
    parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="Optional integer seed to also emit `random_society_seed_<N>_layout.json`",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    generate_all_v6_worlds(out_dir)

    assets_map, valid_floorings, _ = load_merged_v6_catalogs()
    # Always self-test procedural random society generator across diverse seeds
    test_seeds = [42, 1337] if args.random_seed is None else [args.random_seed]
    for sd in test_seeds:
        rlayout = generate_random_society_layout(sd)
        errs = validate_layout(rlayout, assets_map, valid_floorings)
        if errs:
            raise ValueError(f"Random society seed={sd} validation failed:\n  " + "\n  ".join(errs))
        p = rlayout["procedural_params"]
        print(
            f"[OK] random_society_seed_{sd:<5d}               | {len(rlayout['instances']):3d} instances | "
            f"corr={p['corridor_width_m']:.2f}m | lift={p['lift_type']:13s} | density={p['clutter_density']:.2f}"
        )
        if args.random_seed is not None:
            rpath = out_dir / f"random_society_seed_{sd}_layout.json"
            rpath.write_text(json.dumps(rlayout, indent=2), encoding="utf-8")
            print(f"     Saved -> {rpath}")


if __name__ == "__main__":
    main()
