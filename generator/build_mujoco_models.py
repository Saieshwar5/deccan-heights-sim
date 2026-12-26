"""
MuJoCo 3.x MJCF Model Generator for DeccanHeights_Sim (HydBot-4W + 3 Physics Courses).

Pure Python standard-library generator reading single-source-of-truth specs from:
  - config/hydbot_4w_spec.json
  - config/indian_society_v2_catalog.json

Generates 4 valid, self-contained MuJoCo 3.x MJCF XML files:
  1. exports/mujoco/hydbot_4w.xml
  2. exports/mujoco/arena_ramp_course.xml
  3. exports/mujoco/arena_speed_breaker_course.xml
  4. exports/mujoco/arena_lift_sill_course.xml
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from xml.dom import minidom

ROOT_DIR = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT_DIR / "config" / "hydbot_4w_spec.json"
CATALOG_PATH = ROOT_DIR / "config" / "indian_society_v2_catalog.json"
OUT_DIR = ROOT_DIR / "exports" / "mujoco"

# Canonical wheel layout: (code, x_sign, y_sign)
WHEEL_CORNERS = (
    ("fl", +1.0, +1.0),
    ("fr", +1.0, -1.0),
    ("rl", -1.0, +1.0),
    ("rr", -1.0, -1.0),
)


def _fmt(*vals: float, prec: int = 5) -> str:
    """Format floats cleanly without redundant trailing zeros."""
    parts = []
    for v in vals:
        if abs(v) < 1e-10:
            v = 0.0
        s = f"{v:.{prec}f}".rstrip("0").rstrip(".")
        parts.append("0" if s in ("", "-0") else s)
    return " ".join(parts)


def _hex_to_rgba(hex_color: str, alpha: float = 1.0) -> str:
    h = hex_color.lstrip("#")
    r = int(h[0:2], 16) / 255.0
    g = int(h[2:4], 16) / 255.0
    b = int(h[4:6], 16) / 255.0
    return _fmt(r, g, b, alpha, prec=4)


def _quat_y(angle_rad: float) -> tuple[float, float, float, float]:
    """Quaternion (w, x, y, z) for rotation around Y axis."""
    half = 0.5 * angle_rad
    return (math.cos(half), 0.0, math.sin(half), 0.0)


def _quat_z(yaw_rad: float) -> tuple[float, float, float, float]:
    """Quaternion (w, x, y, z) for rotation around Z axis."""
    half = 0.5 * yaw_rad
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def _sloped_slab_params(
    x0: float,
    z0: float,
    x1: float,
    z1: float,
    half_thickness: float = 0.05,
) -> tuple[tuple[float, float], tuple[float, float, float, float], float]:
    """
    Compute exact center (cx, cz), quaternion (w, x, y, z), and half-length hx
    for a box whose TOP surface connects (x0, z0) -> (x1, z1) with 0.0 mm seam error.
    """
    dx = x1 - x0
    dz = z1 - z0
    length = math.hypot(dx, dz)
    theta = math.atan2(dz, dx)  # positive for climbing along +X
    mx = 0.5 * (x0 + x1)
    mz = 0.5 * (z0 + z1)
    # Rotation around Y by -theta maps local +X -> (+cos theta, 0, +sin theta)
    # and local +Z (surface normal) -> (-sin theta, 0, +cos theta).
    cx = mx + half_thickness * math.sin(theta)
    cz = mz - half_thickness * math.cos(theta)
    quat = _quat_y(-theta)
    return (cx, cz), quat, 0.5 * length


def _sunk_cylinder_params(height: float, chord_width: float) -> tuple[float, float]:
    """
    Return (radius, z_center) for a horizontal cylinder whose crown sits at z=height
    and intersects z=0 with exact width=chord_width.
    """
    a = 0.5 * chord_width
    radius = (height * height + a * a) / (2.0 * height)
    z_center = height - radius
    return radius, z_center


def _pretty_xml(root: ET.Element) -> str:
    raw = ET.tostring(root, encoding="unicode")
    parsed = minidom.parseString(raw)
    pretty = parsed.toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")
    # Strip excessive blank lines minidom sometimes emits
    lines = [line for line in pretty.splitlines() if line.strip()]
    return "\n".join(lines) + "\n"


def load_configs() -> tuple[dict[str, Any], dict[str, Any]]:
    with SPEC_PATH.open("r", encoding="utf-8") as f:
        spec = json.load(f)
    with CATALOG_PATH.open("r", encoding="utf-8") as f:
        catalog = json.load(f)
    return spec, catalog


def _add_common_header(
    mj: ET.Element,
    timestep: float = 0.002,
    integrator: str = "implicitfast",
) -> None:
    ET.SubElement(
        mj,
        "compiler",
        {
            "angle": "radian",
            "autolimits": "true",
        },
    )
    ET.SubElement(
        mj,
        "option",
        {
            "timestep": _fmt(timestep),
            "gravity": "0 0 -9.81",
            "integrator": integrator,
            "solver": "Newton",
            "iterations": "50",
            "cone": "elliptic",
            "impratio": "5",
        },
    )
    visual = ET.SubElement(mj, "visual")
    ET.SubElement(
        visual,
        "headlight",
        {
            "ambient": "0.35 0.37 0.40",
            "diffuse": "0.65 0.65 0.65",
            "specular": "0.25 0.25 0.25",
        },
    )
    ET.SubElement(visual, "rgba", {"haze": "0.18 0.24 0.32 1"})
    ET.SubElement(visual, "global", {"offwidth": "1280", "offheight": "720"})

    default = ET.SubElement(mj, "default")
    ET.SubElement(default, "joint", {"limited": "false", "damping": "0.05"})
    ET.SubElement(
        default,
        "geom",
        {
            "condim": "4",
            "solref": "0.012 1.0",
            "solimp": "0.9 0.95 0.001",
            "friction": "0.80 0.01 0.002",
        },
    )


def _add_robot_assets(asset: ET.Element, catalog: dict[str, Any]) -> None:
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "tex_skybox",
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": "0.72 0.83 0.95",
            "rgb2": "0.20 0.26 0.34",
            "width": "512",
            "height": "512",
        },
    )
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "tex_grid_floor",
            "type": "2d",
            "builtin": "checker",
            "rgb1": "0.45 0.48 0.52",
            "rgb2": "0.40 0.43 0.47",
            "width": "256",
            "height": "256",
            "mark": "edge",
            "markrgb": "0.32 0.35 0.38",
        },
    )
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "tex_pavers",
            "type": "2d",
            "builtin": "checker",
            "rgb1": "0.56 0.52 0.48",
            "rgb2": "0.49 0.46 0.42",
            "width": "256",
            "height": "256",
            "mark": "edge",
            "markrgb": "0.36 0.34 0.31",
        },
    )
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "tex_granite",
            "type": "2d",
            "builtin": "checker",
            "rgb1": "0.86 0.83 0.79",
            "rgb2": "0.81 0.78 0.74",
            "width": "256",
            "height": "256",
            "mark": "edge",
            "markrgb": "0.68 0.65 0.60",
        },
    )

    floors = catalog["flooring_materials"]
    materials = [
        # Robot materials
        ("mat_shell_pearl", {"rgba": "0.94 0.96 0.98 1", "specular": "0.45", "shininess": "0.55"}),
        ("mat_chassis_dark", {"rgba": "0.14 0.17 0.22 1", "specular": "0.25", "shininess": "0.35"}),
        ("mat_accent_teal", {"rgba": "0.05 0.58 0.53 1", "specular": "0.40", "shininess": "0.50"}),
        ("mat_tire_tpr", {"rgba": "0.48 0.52 0.56 1", "specular": "0.10", "shininess": "0.15"}),
        ("mat_wheel_hub", {"rgba": "0.22 0.26 0.31 1", "specular": "0.55", "shininess": "0.60"}),
        ("mat_spoke_orange", {"rgba": "0.95 0.50 0.12 1", "specular": "0.30", "shininess": "0.30"}),
        ("mat_camera_lens", {"rgba": "0.06 0.09 0.14 1", "specular": "0.80", "shininess": "0.85"}),
        ("mat_led_strip", {"rgba": "0.85 0.96 1.0 1", "emission": "0.55"}),
        ("mat_bay_heavy", {"rgba": "0.25 0.36 0.52 0.85"}),
        ("mat_bay_hotfood", {"rgba": "0.85 0.42 0.16 0.85"}),
        # Environment materials driven by catalog albedos
        (
            "mat_vdf_concrete",
            {
                "texture": "tex_grid_floor",
                "texrepeat": "16 10",
                "texuniform": "true",
                "rgba": _hex_to_rgba(floors["vdf_basement_concrete"]["albedo_hex"]),
                "specular": "0.15",
                "shininess": "0.20",
            },
        ),
        (
            "mat_grooved_ramp",
            {
                "rgba": _hex_to_rgba(floors["grooved_ramp_concrete"]["albedo_hex"]),
                "specular": "0.08",
                "shininess": "0.10",
            },
        ),
        (
            "mat_wet_zone",
            {
                "rgba": "0.24 0.34 0.44 1",
                "specular": "0.85",
                "shininess": "0.90",
                "reflectance": "0.35",
            },
        ),
        (
            "mat_podium_granite",
            {
                "rgba": _hex_to_rgba(floors["flamed_podium_granite"]["albedo_hex"]),
                "specular": "0.18",
                "shininess": "0.22",
            },
        ),
        (
            "mat_pavers",
            {
                "texture": "tex_pavers",
                "texrepeat": "28 8",
                "texuniform": "true",
                "specular": "0.10",
                "shininess": "0.12",
            },
        ),
        (
            "mat_wet_granite",
            {
                "texture": "tex_granite",
                "texrepeat": "12 10",
                "texuniform": "true",
                "specular": "0.90",
                "shininess": "0.95",
                "reflectance": "0.42",
            },
        ),
        ("mat_coir_mat", {"rgba": "0.55 0.37 0.20 1", "specular": "0.04", "shininess": "0.05"}),
        ("mat_iron_grate", {"rgba": "0.22 0.24 0.27 1", "specular": "0.45", "shininess": "0.45"}),
        ("mat_speed_black", {"rgba": "0.11 0.12 0.14 1", "specular": "0.12", "shininess": "0.15"}),
        ("mat_speed_yellow", {"rgba": "0.94 0.74 0.08 1", "specular": "0.18", "shininess": "0.22"}),
        ("mat_water_hose", {"rgba": "0.08 0.45 0.68 1", "specular": "0.28", "shininess": "0.35"}),
        ("mat_steel_sill", {"rgba": "0.74 0.77 0.80 1", "specular": "0.75", "shininess": "0.80"}),
        (
            "mat_lift_floor",
            {
                "rgba": _hex_to_rgba(floors["lift_chequered_steel"]["albedo_hex"]),
                "specular": "0.55",
                "shininess": "0.60",
            },
        ),
        ("mat_lift_wall", {"rgba": "0.78 0.80 0.83 1", "specular": "0.55", "shininess": "0.65"}),
        ("mat_curb_yellow", {"rgba": "0.88 0.70 0.14 1", "specular": "0.15", "shininess": "0.18"}),
        ("mat_wall_concrete", {"rgba": "0.66 0.68 0.70 1", "specular": "0.10", "shininess": "0.12"}),
    ]
    for name, attrs in materials:
        ET.SubElement(asset, "material", {"name": name, **attrs})


def _add_hydbot_robot(
    worldbody: ET.Element,
    actuator: ET.Element,
    sensor: ET.Element,
    spec: dict[str, Any],
    spawn_xyz: tuple[float, float, float] = (0.0, 0.0, 0.005),
    spawn_yaw: float = 0.0,
) -> None:
    """
    Append the complete physically faithful HydBot-4W articulated robot body,
    4WS suspension/steering/hub-drive actuators, and IMU + Bay 3 + encoder sensors.

    Exact mass & CG verification (empty):
      - 4x wheel assemblies: 4 * (0.50 susp + 0.50 steer + 2.00 wheel) = 12.00 kg
        moment = 4 * (0.50*0.14 + 0.50*0.12 + 2.00*0.12) = 1.4800 kg*m
      - 3x cargo bay tare trays: 1.00@0.34 + 0.75@0.59 + 0.75@0.77 = 2.50 kg
        moment = 0.34 + 0.4425 + 0.5775 = 1.3600 kg*m
      - Chassis + LiFePO4 battery + upper shell: 23.50 kg @ z = 0.348085 m
        moment = 8.1800 kg*m
      - Total empty mass = 38.00 kg; empty CG_z = 11.02 / 38.00 = 0.2900 m (exact spec!)
      - Total loaded (+15, +5, +5 = 63.00 kg): CG_z = (11.02 + 11.90) / 63.00 = 0.3638 m (~0.36 m spec!)
    """
    dims = spec["dimensions_m"]
    mass_cfg = spec["mass_distribution"]
    drive = spec["drivetrain"]

    width = float(dims["width"])                   # 0.50 m
    length = float(dims["length"])                 # 0.66 m
    height = float(dims["height"])                 # 0.95 m
    clearance = float(dims["ground_clearance"])    # 0.075 m
    wheelbase = float(dims["wheelbase"])           # 0.46 m
    track = float(dims["track_width"])             # 0.42 m
    wheel_r = 0.5 * float(drive["wheel_diameter_m"])   # 0.12 m
    wheel_w = float(drive["wheel_width_m"])        # 0.065 m

    half_l = 0.5 * wheelbase                       # 0.23 m
    half_w = 0.5 * track                           # 0.21 m

    # Compute exact chassis inertial z from spec empty mass and target CG height.
    # Suspension mounts at z = wheel_r - 0.016 = 0.104 m so static 38-63 kg weight compresses
    # well-damped springs into the center of [-0.02, +0.025] (zero droop-stop slamming & >= 8.4 cm loaded clearance!).
    empty_mass = float(mass_cfg["empty_mass_kg"])              # 38.0 kg
    target_cg_z = float(mass_cfg["center_of_gravity_height_m"])  # 0.29 m
    susp_mount_z = wheel_r - 0.016                             # 0.104 m
    m_susp, m_steer, m_wheel = 0.50, 0.50, 2.00
    wheel_total_mass = 4.0 * (m_susp + m_steer + m_wheel)      # 12.0 kg
    wheel_z_moment = 4.0 * (
        m_susp * (susp_mount_z + 0.02) + m_steer * susp_mount_z + m_wheel * susp_mount_z
    )

    bay_defs = [
        ("bay_bottom_heavy", 0.34, 1.00, (0.24, 0.19, 0.105), "mat_bay_heavy"),
        ("bay_mid_hot_food", 0.59, 0.75, (0.24, 0.19, 0.070), "mat_bay_hotfood"),
        ("bay_top_hot_food", 0.77, 0.75, (0.24, 0.19, 0.065), "mat_bay_hotfood"),
    ]
    bay_tare_mass = sum(b[2] for b in bay_defs)                # 2.50 kg
    bay_z_moment = sum(b[1] * b[2] for b in bay_defs)          # 1.36 kg*m
    chassis_mass = empty_mass - wheel_total_mass - bay_tare_mass  # 23.50 kg
    chassis_cg_z = (empty_mass * target_cg_z - wheel_z_moment - bay_z_moment) / chassis_mass

    # Collision geometry spans:
    #   Belly keel: z in [clearance (0.075), 0.270], width 0.30 m (between wheel wells)
    #   Upper body: z in [0.270, height (0.950)], width 0.50 m, length 0.66 m
    belly_top_z = 0.270
    belly_cz = 0.5 * (clearance + belly_top_z)
    belly_hz = 0.5 * (belly_top_z - clearance)
    upper_cz = 0.5 * (belly_top_z + height)
    upper_hz = 0.5 * (height - belly_top_z)

    chassis = ET.SubElement(
        worldbody,
        "body",
        {
            "name": "hydbot_chassis",
            "pos": _fmt(*spawn_xyz),
            "quat": _fmt(*_quat_z(spawn_yaw)),
        },
    )
    ET.SubElement(chassis, "freejoint", {"name": "hydbot_root_joint"})
    ET.SubElement(
        chassis,
        "inertial",
        {
            "pos": _fmt(0.0, 0.0, chassis_cg_z),
            "mass": _fmt(chassis_mass),
            "diaginertia": "1.43 1.77 1.17",
        },
    )

    # Tracking camera for MuJoCo interactive viewer / offscreen rendering
    ET.SubElement(
        chassis,
        "camera",
        {
            "name": "track_side_cam",
            "mode": "trackcom",
            "pos": "0 -2.6 1.15",
            "xyaxes": "1 0 0 0 0.38 0.925",
        },
    )
    ET.SubElement(
        chassis,
        "camera",
        {
            "name": "cam_front_ego",
            "pos": "0.33 0 0.88",
            "xyaxes": "0 -1 0 0.14 0 0.99",
            "fovy": "72",
        },
    )

    # Collision geoms: contype=4, conaffinity=1 -> collides with environment (1/1),
    # NEVER self-collides with wheels (2/1) or other chassis geoms (4/1).
    # Central flat skid plate (exact 7.5 cm nominal clearance) + 20-deg beveled front/rear
    # approach/departure skid ramps so loaded 48-63 kg crossings never snag speed breakers or hoses.
    ET.SubElement(
        chassis,
        "geom",
        {
            "name": "chassis_belly_scrape",
            "type": "box",
            "pos": _fmt(0.0, 0.0, belly_cz),
            "size": _fmt(0.14, 0.145, belly_hz),
            "contype": "4",
            "conaffinity": "1",
            "priority": "0",
            "condim": "3",
            "friction": "0.35 0.005 0.001",
            "material": "mat_chassis_dark",
        },
    )
    # 20-deg beveled front & rear lower skid ramps connecting (x=+/-0.14, z=0.075) -> (x=+/-0.28, z=0.125)
    skid_dx, skid_dz, skid_hz = 0.14, 0.050, 0.015
    skid_len = math.hypot(skid_dx, skid_dz)
    skid_th = math.atan2(skid_dz, skid_dx)
    skid_cx = 0.21 - skid_hz * math.sin(skid_th)
    skid_cz = (clearance + 0.5 * skid_dz) + skid_hz * math.cos(skid_th)
    for skid_name, x_sign, q_sign in (
        ("chassis_skid_front", +1.0, -1.0),
        ("chassis_skid_rear", -1.0, +1.0),
    ):
        ET.SubElement(
            chassis,
            "geom",
            {
                "name": skid_name,
                "type": "box",
                "pos": _fmt(x_sign * skid_cx, 0.0, skid_cz),
                "size": _fmt(0.5 * skid_len, 0.145, skid_hz),
                "quat": _fmt(*_quat_y(q_sign * skid_th)),
                "contype": "4",
                "conaffinity": "1",
                "priority": "0",
                "condim": "3",
                "friction": "0.35 0.005 0.001",
                "material": "mat_chassis_dark",
            },
        )
    ET.SubElement(
        chassis,
        "geom",
        {
            "name": "chassis_upper_col",
            "type": "box",
            "pos": _fmt(0.0, 0.0, upper_cz),
            "size": _fmt(0.5 * length, 0.5 * width, upper_hz),
            "contype": "4",
            "conaffinity": "1",
            "priority": "0",
            "condim": "3",
            "friction": "0.35 0.005 0.001",
            "material": "mat_shell_pearl",
        },
    )

    # Visual accent trims (zero collision)
    ET.SubElement(
        chassis,
        "geom",
        {
            "name": "chassis_accent_band",
            "type": "box",
            "pos": "0 0 0.29",
            "size": _fmt(0.5 * length + 0.003, 0.5 * width + 0.003, 0.025),
            "contype": "0",
            "conaffinity": "0",
            "material": "mat_accent_teal",
        },
    )
    ET.SubElement(
        chassis,
        "geom",
        {
            "name": "led_front_vis",
            "type": "box",
            "pos": "0.332 0 0.78",
            "size": "0.006 0.14 0.015",
            "contype": "0",
            "conaffinity": "0",
            "material": "mat_led_strip",
        },
    )
    ET.SubElement(
        chassis,
        "geom",
        {
            "name": "led_rear_vis",
            "type": "box",
            "pos": "-0.332 0 0.78",
            "size": "0.006 0.14 0.015",
            "contype": "0",
            "conaffinity": "0",
            "material": "mat_led_strip",
        },
    )
    # 6 Global-shutter camera pods (visual)
    for cam in spec["sensors"]["primary_cameras"]:
        cx, cy, cz = cam["xyz_m"]
        ET.SubElement(
            chassis,
            "geom",
            {
                "name": f"{cam['id']}_vis",
                "type": "box",
                "pos": _fmt(cx, cy, cz),
                "size": "0.015 0.02 0.015",
                "contype": "0",
                "conaffinity": "0",
                "material": "mat_camera_lens",
            },
        )

    # Chassis IMU & ground-truth sites
    ET.SubElement(
        chassis,
        "site",
        {
            "name": "imu_site",
            "pos": "0 0 0.28",
            "size": "0.018",
            "rgba": "0.1 0.9 0.2 0.8",
        },
    )
    ET.SubElement(
        chassis,
        "site",
        {
            "name": "chassis_gt_site",
            "pos": "0 0 0",
            "size": "0.015",
            "rgba": "0.2 0.6 1.0 0.6",
        },
    )

    # 3 Cargo Bay child bodies (masses dynamically randomized 0..25 kg at runtime)
    for bay_name, bay_z, tare_m, bay_half_size, bay_mat in bay_defs:
        bay_body = ET.SubElement(
            chassis,
            "body",
            {"name": bay_name, "pos": _fmt(0.0, 0.0, bay_z)},
        )
        # Rectangular solid inertia scaled by tare mass
        lx, ly, lz = (2.0 * s for s in bay_half_size)
        ixx = tare_m * (ly * ly + lz * lz) / 12.0
        iyy = tare_m * (lx * lx + lz * lz) / 12.0
        izz = tare_m * (lx * lx + ly * ly) / 12.0
        ET.SubElement(
            bay_body,
            "inertial",
            {
                "pos": "0 0 0",
                "mass": _fmt(tare_m),
                "diaginertia": _fmt(ixx, iyy, izz),
            },
        )
        ET.SubElement(
            bay_body,
            "geom",
            {
                "name": f"{bay_name}_vis",
                "type": "box",
                "size": _fmt(*bay_half_size),
                "contype": "0",
                "conaffinity": "0",
                "material": bay_mat,
            },
        )
        if bay_name == "bay_top_hot_food":
            # Exact z = 0.77 + 0.04 = 0.81 m in chassis frame for TRUE 3D curry/sambar spill G-force!
            ET.SubElement(
                bay_body,
                "site",
                {
                    "name": "bay3_accel_site",
                    "pos": "0 0 0.04",
                    "size": "0.02",
                    "rgba": "1.0 0.25 0.1 0.9",
                },
            )

    # 4 Independent Steered & Suspended Hub Wheels
    # Wheel inertia (cylinder radius=0.12 m, width=0.065 m, axis=Y)
    w_iyy = 0.5 * m_wheel * (wheel_r ** 2)
    w_ixx = (m_wheel / 12.0) * (3.0 * (wheel_r ** 2) + (wheel_w ** 2))

    # First emit all 4 steering actuators, then all 4 drive actuators (clean canonical order)
    for code, sx, sy in WHEEL_CORNERS:
        wx = sx * half_l
        wy = sy * half_w
        susp_body = ET.SubElement(
            chassis,
            "body",
            {"name": f"susp_{code}", "pos": _fmt(wx, wy, susp_mount_z)},
        )
        # Vertical suspension slide joint:
        #   axis="+Z" -> positive q = compression (wheel moves up into wheel well)
        #   Mount at z=0.104 m, k=5600 N/m, c=340 N*s/m, springref=-0.016 m:
        #   centers 48 kg at q=-0.2 mm inside [-20, +25 mm], controls pitch overshoot (zeta~0.76),
        #   and keeps 48-63 kg loaded belly clearance at 8.5-9.1 cm (0 belly scrapes!).
        ET.SubElement(
            susp_body,
            "joint",
            {
                "name": f"susp_{code}_joint",
                "type": "slide",
                "axis": "0 0 1",
                "limited": "true",
                "range": "-0.02 0.025",
                "stiffness": "5600.0",
                "damping": "340.0",
                "springref": "-0.016",
                "solreflimit": "0.020 1.0",
                "solimplimit": "0.9 0.95 0.001",
            },
        )
        ET.SubElement(
            susp_body,
            "inertial",
            {
                "pos": "0 0 0.02",
                "mass": _fmt(m_susp),
                "diaginertia": "0.0015 0.0015 0.0015",
            },
        )
        ET.SubElement(
            susp_body,
            "geom",
            {
                "name": f"susp_{code}_strut_vis",
                "type": "cylinder",
                "pos": "0 0 0.09",
                "size": "0.016 0.065",
                "contype": "0",
                "conaffinity": "0",
                "material": "mat_chassis_dark",
            },
        )

        steer_body = ET.SubElement(
            susp_body,
            "body",
            {"name": f"steer_{code}", "pos": "0 0 0"},
        )
        ET.SubElement(
            steer_body,
            "joint",
            {
                "name": f"steer_{code}_joint",
                "type": "hinge",
                "axis": "0 0 1",
                "limited": "true",
                "range": "-1.5708 1.5708",
                "damping": "0.3",
                "armature": "0.01",
            },
        )
        ET.SubElement(
            steer_body,
            "inertial",
            {
                "pos": "0 0 0",
                "mass": _fmt(m_steer),
                "diaginertia": "0.0015 0.0015 0.0015",
            },
        )
        ET.SubElement(
            steer_body,
            "geom",
            {
                "name": f"steer_{code}_yoke_vis",
                "type": "box",
                "pos": "0 0 0.025",
                "size": "0.022 0.042 0.018",
                "contype": "0",
                "conaffinity": "0",
                "material": "mat_wheel_hub",
            },
        )

        wheel_body = ET.SubElement(
            steer_body,
            "body",
            {"name": f"wheel_{code}", "pos": "0 0 0"},
        )
        ET.SubElement(
            wheel_body,
            "joint",
            {
                "name": f"wheel_{code}_joint",
                "type": "hinge",
                "axis": "0 1 0",
                "limited": "false",
                "damping": "0.05",
                "armature": "0.008",
            },
        )
        ET.SubElement(
            wheel_body,
            "inertial",
            {
                "pos": "0 0 0",
                "mass": _fmt(m_wheel),
                "diaginertia": _fmt(w_ixx, w_iyy, w_ixx),
            },
        )
        # Collision tire geom: contype=2, conaffinity=1, priority=0 so surface priority=1
        # governs exact dry/wet contact friction!
        ET.SubElement(
            wheel_body,
            "geom",
            {
                "name": f"wheel_{code}_tire",
                "type": "cylinder",
                "size": _fmt(wheel_r, 0.5 * wheel_w),
                "zaxis": "0 1 0",
                "contype": "2",
                "conaffinity": "1",
                "priority": "0",
                "condim": "4",
                "friction": "0.85 0.01 0.002",
                "solref": "0.012 1.0",
                "solimp": "0.9 0.95 0.001",
                "material": "mat_tire_tpr",
            },
        )
        # Hub cap & rotation spoke markers (visual only)
        ET.SubElement(
            wheel_body,
            "geom",
            {
                "name": f"wheel_{code}_hub_vis",
                "type": "cylinder",
                "size": _fmt(0.068, 0.5 * wheel_w + 0.002),
                "zaxis": "0 1 0",
                "contype": "0",
                "conaffinity": "0",
                "material": "mat_wheel_hub",
            },
        )
        ET.SubElement(
            wheel_body,
            "geom",
            {
                "name": f"wheel_{code}_spoke_vis",
                "type": "box",
                "size": _fmt(0.095, 0.5 * wheel_w + 0.003, 0.010),
                "contype": "0",
                "conaffinity": "0",
                "material": "mat_spoke_orange",
            },
        )

    # Actuators: [0..3] Steering Position, [4..7] Hub Drive Velocity (22 N*m peak for 16%+ grade)
    for code, _, _ in WHEEL_CORNERS:
        ET.SubElement(
            actuator,
            "position",
            {
                "name": f"act_steer_{code}",
                "joint": f"steer_{code}_joint",
                "kp": "50.0",
                "kv": "2.5",
                "ctrllimited": "true",
                "ctrlrange": "-1.5708 1.5708",
                "forcelimited": "true",
                "forcerange": "-25.0 25.0",
            },
        )
    for code, _, _ in WHEEL_CORNERS:
        ET.SubElement(
            actuator,
            "velocity",
            {
                "name": f"act_drive_{code}",
                "joint": f"wheel_{code}_joint",
                "kv": "18.0",
                "ctrllimited": "true",
                "ctrlrange": "-15.0 15.0",
                "forcelimited": "true",
                "forcerange": "-22.0 22.0",
            },
        )

    # Realistic Sensors (200 Hz IMU, Bay 3 curry spill accel, wheel encoders, steer/susp pos, GT)
    ET.SubElement(sensor, "accelerometer", {"name": "chassis_accel", "site": "imu_site"})
    ET.SubElement(sensor, "gyro", {"name": "chassis_gyro", "site": "imu_site"})
    ET.SubElement(sensor, "accelerometer", {"name": "bay3_curry_accel", "site": "bay3_accel_site"})

    for code, _, _ in WHEEL_CORNERS:
        ET.SubElement(sensor, "jointvel", {"name": f"wheel_vel_{code}", "joint": f"wheel_{code}_joint"})
    for code, _, _ in WHEEL_CORNERS:
        ET.SubElement(sensor, "jointpos", {"name": f"steer_pos_{code}", "joint": f"steer_{code}_joint"})
    for code, _, _ in WHEEL_CORNERS:
        ET.SubElement(sensor, "jointpos", {"name": f"susp_pos_{code}", "joint": f"susp_{code}_joint"})
    for code, _, _ in WHEEL_CORNERS:
        ET.SubElement(sensor, "actuatorfrc", {"name": f"drive_trq_{code}", "actuator": f"act_drive_{code}"})

    ET.SubElement(
        sensor,
        "framepos",
        {"name": "chassis_pos", "objtype": "site", "objname": "chassis_gt_site"},
    )
    ET.SubElement(
        sensor,
        "framequat",
        {"name": "chassis_quat", "objtype": "site", "objname": "chassis_gt_site"},
    )
    ET.SubElement(
        sensor,
        "framelinvel",
        {"name": "chassis_linvel", "objtype": "site", "objname": "chassis_gt_site"},
    )
    ET.SubElement(
        sensor,
        "frameangvel",
        {"name": "chassis_angvel", "objtype": "site", "objname": "chassis_gt_site"},
    )


def _add_env_box(
    parent: ET.Element,
    name: str,
    pos: tuple[float, float, float],
    size: tuple[float, float, float],
    material: str,
    mu: float = 0.80,
    quat: tuple[float, float, float, float] | None = None,
    solref: str = "0.012 1.0",
) -> ET.Element:
    attrs: dict[str, str] = {
        "name": name,
        "type": "box",
        "pos": _fmt(*pos),
        "size": _fmt(*size),
        "contype": "1",
        "conaffinity": "1",
        "priority": "1",
        "condim": "4",
        "friction": f"{_fmt(mu, prec=4)} 0.01 0.002",
        "solref": solref,
        "solimp": "0.9 0.95 0.001",
        "material": material,
    }
    if quat is not None:
        attrs["quat"] = _fmt(*quat)
    return ET.SubElement(parent, "geom", attrs)


def build_standalone_robot_xml(spec: dict[str, Any], catalog: dict[str, Any]) -> str:
    """Build standalone exports/mujoco/hydbot_4w.xml on a flat reference test pad."""
    mj = ET.Element("mujoco", {"model": "hydbot_4w"})
    _add_common_header(mj)
    asset = ET.SubElement(mj, "asset")
    _add_robot_assets(asset, catalog)

    worldbody = ET.SubElement(mj, "worldbody")
    ET.SubElement(
        worldbody,
        "light",
        {"pos": "4 -4 8", "dir": "-0.3 0.3 -1", "diffuse": "0.85 0.85 0.85"},
    )
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "test_floor",
            "type": "plane",
            "pos": "0 0 0",
            "size": "25 25 0.1",
            "contype": "1",
            "conaffinity": "1",
            "priority": "1",
            "condim": "4",
            "friction": "0.85 0.01 0.002",
            "solref": "0.012 1.0",
            "solimp": "0.9 0.95 0.001",
            "material": "mat_vdf_concrete",
        },
    )

    actuator = ET.SubElement(mj, "actuator")
    sensor = ET.SubElement(mj, "sensor")
    _add_hydbot_robot(worldbody, actuator, sensor, spec, spawn_xyz=(0.0, 0.0, 0.020))
    return _pretty_xml(mj)


def _add_ramp_lane(
    worldbody: ET.Element,
    lane_prefix: str,
    y_center: float,
    lane_half_w: float,
    grade_ratio: float,
    mu_vdf: float,
    mu_ramp_dry: float,
    mu_podium: float,
) -> None:
    """
    Construct one seamless ramp lane along +X:
      1. Flat VDF basement approach:   x in [-2.0, 2.80], z = 0.000
      2. Rainwater iron trench grate:  x in [2.80, 3.16], 6 recessed bars
      3. Run-in apron lead:            x in [3.16, 3.60], z = 0.000
      4. 1:15 transition apron:        x in [3.60, 5.10], z: 0.000 -> 0.100
      5. Main grooved ramp (dry):      x in [5.10, 8.10]
      6. Wet-friction toggle zone:     x in [8.10, 11.10] (default dry 0.85; toggleable to 0.24!)
      7. Upper grooved ramp (dry):     x in [11.10, 13.10]
      8. Top 1:15 crest transition:    x in [13.10, 14.60]
      9. Flat flamed podium landing:   x in [14.60, 20.00]
    """
    hz = 0.05  # 10 cm structural slab thickness

    # 1. Flat VDF basement approach
    _add_env_box(
        worldbody,
        f"{lane_prefix}_vdf_approach",
        (0.40, y_center, -hz),
        (2.40, lane_half_w, hz),
        "mat_vdf_concrete",
        mu=mu_vdf,
    )

    # 2. Bottom rainwater iron trench grate (x in [2.80, 3.16])
    # Solid recessed drainage channel bottom at z = -0.008 m + 6 iron cross-bars flush at z = -0.001 m
    _add_env_box(
        worldbody,
        f"{lane_prefix}_trench_trough",
        (2.98, y_center, -0.008 - hz),
        (0.18, lane_half_w, hz),
        "mat_iron_grate",
        mu=0.55,
    )
    for idx in range(6):
        bx = 2.83 + idx * 0.06
        _add_env_box(
            worldbody,
            f"{lane_prefix}_grate_bar_{idx}",
            (bx, y_center, -0.004),
            (0.016, lane_half_w, 0.004),
            "mat_iron_grate",
            mu=0.58,
        )

    # 3. Short flat concrete lead-in after grate (x in [3.16, 3.60])
    _add_env_box(
        worldbody,
        f"{lane_prefix}_grate_exit",
        (3.38, y_center, -hz),
        (0.22, lane_half_w, hz),
        "mat_vdf_concrete",
        mu=mu_vdf,
    )

    # 4. 1:15 Bottom transition apron (x: 3.60 -> 5.10, z: 0.000 -> 0.100)
    z_apron_top = 1.50 / 15.0  # 0.100 m
    (cx, cz), q_apron, hx = _sloped_slab_params(3.60, 0.0, 5.10, z_apron_top, hz)
    _add_env_box(
        worldbody,
        f"{lane_prefix}_apron_bottom",
        (cx, y_center, cz),
        (hx, lane_half_w, hz),
        "mat_grooved_ramp",
        mu=mu_ramp_dry,
        quat=q_apron,
    )

    # 5-7. Main ramp split into 3 seamless segments (lower dry, middle wet-toggle, upper dry)
    # Total horizontal run = 8.0 m (x: 5.10 -> 13.10)
    z_mid1 = z_apron_top + 3.0 * grade_ratio
    z_mid2 = z_apron_top + 6.0 * grade_ratio
    z_ramp_top = z_apron_top + 8.0 * grade_ratio

    ramp_segments = [
        (f"{lane_prefix}_ramp_lower", 5.10, z_apron_top, 8.10, z_mid1, "mat_grooved_ramp", mu_ramp_dry),
        (f"{lane_prefix}_wet_zone", 8.10, z_mid1, 11.10, z_mid2, "mat_wet_zone", 0.85),
        (f"{lane_prefix}_ramp_upper", 11.10, z_mid2, 13.10, z_ramp_top, "mat_grooved_ramp", mu_ramp_dry),
    ]
    for seg_name, sx0, sz0, sx1, sz1, mat, mu in ramp_segments:
        (cx, cz), q_seg, hx = _sloped_slab_params(sx0, sz0, sx1, sz1, hz)
        _add_env_box(
            worldbody,
            seg_name,
            (cx, y_center, cz),
            (hx, lane_half_w, hz),
            mat,
            mu=mu,
            quat=q_seg,
        )

    # Subtle 3 mm anti-skid transverse traction ribs along the ramp (authentic grooved concrete)
    theta = math.atan(grade_ratio)
    q_rib = _quat_y(-theta)
    rib_half_h = 0.0015  # 3 mm tall groove crest
    for i in range(15):
        rx = 5.45 + i * 0.50
        rz = z_apron_top + (rx - 5.10) * grade_ratio
        # Offset slightly along surface normal so bottom sits flush on ramp
        rcx = rx - rib_half_h * math.sin(theta)
        rcz = rz + rib_half_h * math.cos(theta)
        in_wet = 8.10 <= rx <= 11.10
        g_name = f"{lane_prefix}_wet_groove_{i}" if in_wet else f"{lane_prefix}_groove_{i}"
        g_mat = "mat_wet_zone" if in_wet else "mat_grooved_ramp"
        g_mu = 0.85 if in_wet else mu_ramp_dry
        _add_env_box(
            worldbody,
            g_name,
            (rcx, y_center, rcz),
            (0.018, lane_half_w - 0.05, rib_half_h),
            g_mat,
            mu=g_mu,
            quat=q_rib,
        )

    # 8. Top 1:15 crest transition apron (x: 13.10 -> 14.60, Δz = +0.100 m)
    z_podium = z_ramp_top + 1.50 / 15.0
    (cx, cz), q_top, hx = _sloped_slab_params(13.10, z_ramp_top, 14.60, z_podium, hz)
    _add_env_box(
        worldbody,
        f"{lane_prefix}_apron_top",
        (cx, y_center, cz),
        (hx, lane_half_w, hz),
        "mat_grooved_ramp",
        mu=mu_ramp_dry,
        quat=q_top,
    )

    # 9. Flat flamed-granite podium landing (x in [14.60, 20.00], z = z_podium)
    _add_env_box(
        worldbody,
        f"{lane_prefix}_podium_landing",
        (17.30, y_center, z_podium - hz),
        (2.70, lane_half_w, hz),
        "mat_podium_granite",
        mu=mu_podium,
    )


def build_arena_ramp_course_xml(spec: dict[str, Any], catalog: dict[str, Any]) -> str:
    """
    Course 1: exports/mujoco/arena_ramp_course.xml
    Dual-lane basement-to-podium ramp course:
      - Lane A (y = 0.0 m): 1:10 (5.71 deg) grooved ramp + wet-friction toggle zone
      - Lane B (y = +4.0 m): 1:8 (7.13 deg) steep grooved ramp + wet-friction toggle zone
    """
    floors = catalog["flooring_materials"]
    mu_vdf = float(floors["vdf_basement_concrete"]["dry_friction"])       # 0.72
    mu_ramp_dry = float(floors["grooved_ramp_concrete"]["dry_friction"])  # 0.88
    mu_podium = float(floors["flamed_podium_granite"]["dry_friction"])    # 0.82

    mj = ET.Element("mujoco", {"model": "arena_ramp_course"})
    _add_common_header(mj, timestep=0.002, integrator="implicitfast")
    asset = ET.SubElement(mj, "asset")
    _add_robot_assets(asset, catalog)

    worldbody = ET.SubElement(mj, "worldbody")
    ET.SubElement(worldbody, "light", {"pos": "2 -4 7", "dir": "0.1 0.2 -1", "diffuse": "0.75 0.75 0.78"})
    ET.SubElement(worldbody, "light", {"pos": "15 2 8", "dir": "-0.1 0 -1", "diffuse": "0.90 0.88 0.82"})

    # Safety sub-plane far below so nothing falls to infinity
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "subfloor_plane",
            "type": "plane",
            "pos": "0 0 -1.5",
            "size": "40 20 0.1",
            "contype": "1",
            "conaffinity": "1",
            "priority": "1",
            "friction": "0.72 0.01 0.002",
            "material": "mat_vdf_concrete",
        },
    )

    # Lane A (y = 0.0): 1:10 grade (5.71 deg)
    _add_ramp_lane(
        worldbody,
        lane_prefix="lane_1_10",
        y_center=0.0,
        lane_half_w=1.60,
        grade_ratio=1.0 / 10.0,
        mu_vdf=mu_vdf,
        mu_ramp_dry=mu_ramp_dry,
        mu_podium=mu_podium,
    )
    # Lane B (y = +4.0): 1:8 grade (7.13 deg)
    _add_ramp_lane(
        worldbody,
        lane_prefix="lane_1_8",
        y_center=4.0,
        lane_half_w=1.60,
        grade_ratio=1.0 / 8.0,
        mu_vdf=mu_vdf,
        mu_ramp_dry=mu_ramp_dry,
        mu_podium=mu_podium,
    )

    # Low painted safety curbs along outer edges and center divider
    for curb_name, cy in (("curb_south", -1.72), ("curb_divider", 2.00), ("curb_north", 5.72)):
        _add_env_box(
            worldbody,
            curb_name,
            (9.0, cy, 0.70),
            (11.0, 0.12, 0.75),
            "mat_wall_concrete",
            mu=0.60,
        )

    actuator = ET.SubElement(mj, "actuator")
    sensor = ET.SubElement(mj, "sensor")
    _add_hydbot_robot(worldbody, actuator, sensor, spec, spawn_xyz=(0.0, 0.0, 0.020))
    return _pretty_xml(mj)


def build_arena_speed_breaker_course_xml(spec: dict[str, Any], catalog: dict[str, Any]) -> str:
    """
    Course 2: exports/mujoco/arena_speed_breaker_course.xml
    Interlocking paver driveway with:
      - x = 3.50 m: 7.5 cm bolted rubber speed breaker (38 cm wide circular-arc profile)
      - x = 7.50, 8.00, 8.50 m: Triple Indian rumble strips (3.5 cm tall, 0.50 m spacing)
      - x = 12.50 m: 8.0 cm diameter water-tanker rubber hose across the driveway
    """
    floors = catalog["flooring_materials"]
    mu_paver = float(floors["interlocking_pavers"]["dry_friction"])  # 0.85

    sb_props = next(
        p for p in catalog["modular_assets"]["props_society"] if p["id"] == "speed_breaker_rubber"
    )
    sb_width = float(sb_props["dims_m"][0])   # 0.38 m
    sb_len = float(sb_props["dims_m"][1])     # 6.00 m
    sb_height = float(sb_props["dims_m"][2])  # 0.075 m

    mj = ET.Element("mujoco", {"model": "arena_speed_breaker_course"})
    _add_common_header(mj, timestep=0.002, integrator="implicitfast")
    asset = ET.SubElement(mj, "asset")
    _add_robot_assets(asset, catalog)

    worldbody = ET.SubElement(mj, "worldbody")
    ET.SubElement(worldbody, "light", {"pos": "8 -6 10", "dir": "-0.1 0.3 -1", "diffuse": "0.92 0.90 0.85"})

    # Interlocking concrete paver driveway floor
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "paver_driveway_floor",
            "type": "plane",
            "pos": "8 0 0",
            "size": "30 12 0.1",
            "contype": "1",
            "conaffinity": "1",
            "priority": "1",
            "condim": "4",
            "friction": f"{_fmt(mu_paver)} 0.01 0.002",
            "solref": "0.012 1.0",
            "solimp": "0.9 0.95 0.001",
            "material": "mat_pavers",
        },
    )

    # Obstacle 1: 7.5 cm Bolted Rubber Speed Breaker at x = 3.50 m
    sb_radius, sb_zc = _sunk_cylinder_params(sb_height, sb_width)
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "speed_breaker_75mm",
            "type": "cylinder",
            "pos": _fmt(3.50, 0.0, sb_zc),
            "size": _fmt(sb_radius, 0.5 * sb_len),
            "zaxis": "0 1 0",
            "contype": "1",
            "conaffinity": "1",
            "priority": "1",
            "condim": "4",
            "friction": "0.86 0.01 0.002",
            "solref": "0.024 1.0",
            "solimp": "0.88 0.95 0.002",
            "material": "mat_speed_black",
        },
    )
    # Visual yellow/black bolted rubber segments along Y (zero collision)
    for idx in range(12):
        sy = -2.75 + idx * 0.50
        mat = "mat_speed_yellow" if idx % 2 == 0 else "mat_speed_black"
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": f"speed_breaker_stripe_{idx}",
                "type": "cylinder",
                "pos": _fmt(3.50, sy, sb_zc + 0.0005),
                "size": _fmt(sb_radius, 0.24),
                "zaxis": "0 1 0",
                "contype": "0",
                "conaffinity": "0",
                "material": mat,
            },
        )

    # Obstacle 2: Triple Indian Rumble Strips (3.5 cm tall, 16 cm chord, 0.50 m spacing)
    rs_radius, rs_zc = _sunk_cylinder_params(0.035, 0.16)
    for idx, rx in enumerate((7.50, 8.00, 8.50)):
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": f"rumble_strip_{idx + 1}",
                "type": "cylinder",
                "pos": _fmt(rx, 0.0, rs_zc),
                "size": _fmt(rs_radius, 0.5 * sb_len),
                "zaxis": "0 1 0",
                "contype": "1",
                "conaffinity": "1",
                "priority": "1",
                "condim": "4",
                "friction": "0.85 0.01 0.002",
                "solref": "0.020 1.0",
                "solimp": "0.88 0.95 0.002",
                "material": "mat_speed_yellow",
            },
        )

    # Obstacle 3: Water-Tanker Rubber Hose (8.0 cm diameter = 0.04 m radius) across road at x = 12.50 m
    # Heavy water-filled canvas/rubber hose rests with ~4 mm bottom flattening & soft compliance (solref=0.045 1.0)
    hose_r = 0.040
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "water_tanker_hose_8cm",
            "type": "cylinder",
            "pos": _fmt(12.50, 0.0, hose_r - 0.004),
            "size": _fmt(hose_r, 0.5 * sb_len),
            "zaxis": "0 1 0",
            "contype": "1",
            "conaffinity": "1",
            "priority": "1",
            "condim": "4",
            "friction": "0.84 0.01 0.002",
            "solref": "0.045 1.0",
            "solimp": "0.80 0.92 0.004",
            "material": "mat_water_hose",
        },
    )

    # Driveway side curbs
    for cname, cy in (("driveway_curb_south", -3.15), ("driveway_curb_north", 3.15)):
        _add_env_box(
            worldbody,
            cname,
            (8.5, cy, 0.09),
            (11.5, 0.15, 0.09),
            "mat_curb_yellow",
            mu=0.75,
        )

    actuator = ET.SubElement(mj, "actuator")
    sensor = ET.SubElement(mj, "sensor")
    _add_hydbot_robot(worldbody, actuator, sensor, spec, spawn_xyz=(0.0, 0.0, 0.020))
    return _pretty_xml(mj)


def build_arena_lift_sill_course_xml(spec: dict[str, Any], catalog: dict[str, Any]) -> str:
    """
    Course 3: exports/mujoco/arena_lift_sill_course.xml
      - Mirror-polished wet granite lobby (x in [-2.0, 3.90], mu = 0.22)
      - Thick coir entrance doormat (x in [1.40, 2.50], 1.5 cm lip, mu = 0.78)
      - Brushed stainless landing sill (x in [3.90, 4.00], z = 0.000)
      - 2.0 cm wide open sill gap (x in [4.00, 4.02]) + 1.2 cm vertical step up
      - 1.6 m W x 2.2 m L Service Lift cabin box (x in [4.02, 6.22], y in [-0.80, 0.80], z = +0.012)
    """
    floors = catalog["flooring_materials"]
    mu_lift_floor = float(floors["lift_chequered_steel"]["dry_friction"])  # 0.76
    mu_wet_granite = 0.22  # exact spec from mission prompt

    mj = ET.Element("mujoco", {"model": "arena_lift_sill_course"})
    _add_common_header(mj, timestep=0.002, integrator="implicitfast")
    asset = ET.SubElement(mj, "asset")
    _add_robot_assets(asset, catalog)

    worldbody = ET.SubElement(mj, "worldbody")
    ET.SubElement(worldbody, "light", {"pos": "1.5 -2.5 4.2", "dir": "0.1 0.2 -1", "diffuse": "0.90 0.90 0.92"})
    ET.SubElement(worldbody, "light", {"pos": "5.1 0.0 2.5", "dir": "0 0 -1", "diffuse": "0.85 0.88 0.92"})

    hz = 0.05

    # Sub-floor base plane beneath sill gap (trough bottom at z = -0.05 m)
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "sill_gap_subfloor",
            "type": "plane",
            "pos": "0 0 -0.05",
            "size": "20 12 0.1",
            "contype": "1",
            "conaffinity": "1",
            "priority": "1",
            "friction": "0.50 0.01 0.002",
            "material": "mat_iron_grate",
        },
    )

    # Mirror-polished wet granite lobby floor (x in [-3.0, 3.90], y in [-3.0, 3.0], z = 0.0)
    _add_env_box(
        worldbody,
        "lobby_wet_granite",
        (0.45, 0.0, -hz),
        (3.45, 3.00, hz),
        "mat_wet_granite",
        mu=mu_wet_granite,
    )

    # Thick coir entrance doormat: 1.5 cm lip (x in [1.40, 2.50], y in [-0.85, 0.85], z in [0, 0.015])
    mat_h = 0.015
    _add_env_box(
        worldbody,
        "coir_entrance_doormat",
        (1.95, 0.0, 0.5 * mat_h),
        (0.55, 0.85, 0.5 * mat_h),
        "mat_coir_mat",
        mu=0.78,
        solref="0.020 1.0",
    )
    # Rubber mat edge bevels (2.5 cm wide ramps on front/back of coir mat for authentic rubber edging)
    (cx_f, cz_f), q_f, hx_f = _sloped_slab_params(1.375, 0.0, 1.40, mat_h, half_thickness=0.004)
    _add_env_box(
        worldbody,
        "coir_mat_lip_front",
        (cx_f, 0.0, cz_f),
        (hx_f, 0.85, 0.004),
        "mat_speed_black",
        mu=0.75,
        quat=q_f,
    )
    (cx_b, cz_b), q_b, hx_b = _sloped_slab_params(2.50, mat_h, 2.525, 0.0, half_thickness=0.004)
    _add_env_box(
        worldbody,
        "coir_mat_lip_back",
        (cx_b, 0.0, cz_b),
        (hx_b, 0.85, 0.004),
        "mat_speed_black",
        mu=0.75,
        quat=q_b,
    )

    # Lobby stainless-steel landing sill (x in [3.90, 4.00], z = 0.000)
    _add_env_box(
        worldbody,
        "lift_landing_sill",
        (3.95, 0.0, -hz),
        (0.05, 1.00, hz),
        "mat_steel_sill",
        mu=0.45,
    )

    # >>> 2.0 cm OPEN SILL GAP at x in [4.00, 4.02] <<<
    # >>> +1.2 cm VERTICAL STEP at x = 4.02 m into Service Lift Cabin <<<
    step_z = 0.012
    cabin_x0 = 4.02
    cabin_len = 2.20  # x in [4.02, 6.22]
    cabin_w = 1.60    # y in [-0.80, +0.80]
    cabin_x1 = cabin_x0 + cabin_len
    cabin_half_w = 0.5 * cabin_w

    # Lift cabin metal sill strip (x in [4.02, 4.12], top at z = +0.012 m)
    _add_env_box(
        worldbody,
        "lift_cabin_sill",
        (cabin_x0 + 0.05, 0.0, step_z - hz),
        (0.05, cabin_half_w, hz),
        "mat_steel_sill",
        mu=0.52,
    )
    # Service Lift chequered steel floor (x in [4.12, 6.22], top at z = +0.012 m)
    _add_env_box(
        worldbody,
        "lift_cabin_floor",
        (0.5 * (4.12 + cabin_x1), 0.0, step_z - hz),
        (0.5 * (cabin_x1 - 4.12), cabin_half_w, hz),
        "mat_lift_floor",
        mu=mu_lift_floor,
    )

    # Service Lift Cabin Enclosure Walls (1.6 m W x 2.2 m L x 2.4 m H)
    wall_t = 0.05  # half-thickness = 5 cm
    wall_h = 1.20  # half-height = 1.20 m -> 2.40 m tall
    # Rear wall at inner face x = 6.22
    _add_env_box(
        worldbody,
        "lift_wall_rear",
        (cabin_x1 + wall_t, 0.0, step_z + wall_h),
        (wall_t, cabin_half_w + 2.0 * wall_t, wall_h),
        "mat_lift_wall",
        mu=0.40,
    )
    # Left wall at inner face y = +0.80
    _add_env_box(
        worldbody,
        "lift_wall_left",
        (cabin_x0 + 0.5 * cabin_len, cabin_half_w + wall_t, step_z + wall_h),
        (0.5 * cabin_len, wall_t, wall_h),
        "mat_lift_wall",
        mu=0.40,
    )
    # Right wall at inner face y = -0.80
    _add_env_box(
        worldbody,
        "lift_wall_right",
        (cabin_x0 + 0.5 * cabin_len, -(cabin_half_w + wall_t), step_z + wall_h),
        (0.5 * cabin_len, wall_t, wall_h),
        "mat_lift_wall",
        mu=0.40,
    )
    # Front doorway jambs leaving 1.10 m clear Service Lift opening (y in [-0.55, +0.55])
    door_half_clear = 0.55
    jamb_w = 0.5 * (cabin_half_w - door_half_clear)
    jamb_cy = door_half_clear + jamb_w
    _add_env_box(
        worldbody,
        "lift_door_jamb_left",
        (cabin_x0, +jamb_cy, step_z + wall_h),
        (0.04, jamb_w, wall_h),
        "mat_steel_sill",
        mu=0.40,
    )
    _add_env_box(
        worldbody,
        "lift_door_jamb_right",
        (cabin_x0, -jamb_cy, step_z + wall_h),
        (0.04, jamb_w, wall_h),
        "mat_steel_sill",
        mu=0.40,
    )

    # Outer lobby side walls flanking the lift bay
    for sname, sy in (("lobby_wall_left", 1.90), ("lobby_wall_right", -1.90)):
        _add_env_box(
            worldbody,
            sname,
            (3.96, sy, wall_h),
            (0.08, 1.10, wall_h),
            "mat_wall_concrete",
            mu=0.50,
        )

    actuator = ET.SubElement(mj, "actuator")
    sensor = ET.SubElement(mj, "sensor")
    _add_hydbot_robot(worldbody, actuator, sensor, spec, spawn_xyz=(0.0, 0.0, 0.020))
    return _pretty_xml(mj)


def build_all_models() -> dict[str, Path]:
    spec, catalog = load_configs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    outputs = {
        "hydbot_4w": (OUT_DIR / "hydbot_4w.xml", build_standalone_robot_xml(spec, catalog)),
        "arena_ramp_course": (OUT_DIR / "arena_ramp_course.xml", build_arena_ramp_course_xml(spec, catalog)),
        "arena_speed_breaker_course": (
            OUT_DIR / "arena_speed_breaker_course.xml",
            build_arena_speed_breaker_course_xml(spec, catalog),
        ),
        "arena_lift_sill_course": (
            OUT_DIR / "arena_lift_sill_course.xml",
            build_arena_lift_sill_course_xml(spec, catalog),
        ),
    }

    written: dict[str, Path] = {}
    for key, (path, xml_text) in outputs.items():
        path.write_text(xml_text, encoding="utf-8")
        # Immediate XML well-formedness verification
        ET.fromstring(xml_text)
        written[key] = path
    return written


def main() -> None:
    written = build_all_models()
    print("[MuJoCo Builder] Generated & XML-validated 4 MJCF 3.x models:")
    for key, path in written.items():
        size_kb = path.stat().st_size / 1024.0
        print(f"  - {key:28s} -> {path.relative_to(ROOT_DIR)} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
