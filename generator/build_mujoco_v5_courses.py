"""
MuJoCo 4.2.0 / 3.x MJCF v5 Obstacle Course Generator for DeccanHeights_Sim.

Cleanly imports & reuses the proven HydBot-4W articulated 4WS robot builder and
geometry helpers from `generator/build_mujoco_models.py` (without modifying any v4
files!), adds 4 downward-angled bumper-edge cliff rangefinder sensors
(`cliff_fl`, `cliff_fr`, `cliff_rl`, `cliff_rr`), and generates 2 physically
authentic Indian v5 MuJoCo obstacle courses:

  1. exports/mujoco/arena_rough_paver_sand_course.xml
       - Zone A (x: 0..6 m):  Rough & broken sunken interlocking pavers (+/-8..15 mm 3D relief)
       - Zone B (x: 6..11 m): Loose red Hyderabad gravel & spilled pot soil (mu=0.34 + 1.5 cm ridges)
       - Zone C (x: 11..16 m): Unpainted 8.0 cm asymmetric concrete speed bump + offset 11 cm skateboard & 5 cm loose chappal
       - Zone D (x: 16..22 m): Ultra-slick soapy car-wash epoxy patch (mu=0.16)
  2. exports/mujoco/arena_stair_cliff_course.xml
       - Elevated Clubhouse/Podium granite walkway (z = +1.25 m, dry mu=0.62 & wet patch mu=0.22)
       - Open 5-step downward concrete staircase (5 x 0.30 m tread x 0.25 m drop, z: 1.25 -> 0.0 m)
       - Unfenced 15 cm lateral podium curb drop-off along y = +2.20 m (z: 1.25 -> 1.10 m)
"""

from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from generator.build_mujoco_models import (
    OUT_DIR,
    SPEC_PATH,
    WHEEL_CORNERS,
    _add_common_header,
    _add_env_box,
    _add_hydbot_robot,
    _add_robot_assets,
    _fmt,
    _hex_to_rgba,
    _pretty_xml,
    _quat_y,
    _quat_z,
    _sloped_slab_params,
    _sunk_cylinder_params,
)

V5_CATALOG_PATH = ROOT_DIR / "config" / "indian_society_v5_catalog.json"

# Cliff rangefinder hardware geometry on HydBot-4W bumper edges:
#   - Mounted just ahead/behind steered wheel sweep (x=+/-0.358, y=+/-0.215, z=0.076 m in chassis frame)
#   - Angled 35.0 deg downward from horizontal and splayed 20.0 deg outboard in Y so front/rear corners
#     protect against BOTH straight open staircases AND lateral unfenced podium curbs.
#   - At 48 kg settled (chassis z = +0.016 m), height h = 0.092 m -> nominal flat reading = 0.092 / sin(35 deg) = 0.160 m.
#   - Over a >= 15 cm curb drop-off: (0.086 + 0.150) / sin(35 deg) = 0.411 m (> 0.32 m instant STM32 halt!).
#   - Over a 25 cm open stair drop-off: >= 0.586 m (> 0.32 m instant STM32 halt with ~24 cm wheel lookahead!).
CLIFF_DEPRESSION_DEG = 35.0
CLIFF_OUTBOARD_SPLAY_DEG = 20.0
CLIFF_MOUNT_X = 0.358
CLIFF_MOUNT_Y = 0.215
CLIFF_MOUNT_Z = 0.076
CLIFF_CUTOFF_M = 2.50


def load_v5_configs() -> tuple[dict[str, Any], dict[str, Any]]:
    with SPEC_PATH.open("r", encoding="utf-8") as f:
        spec = json.load(f)
    with V5_CATALOG_PATH.open("r", encoding="utf-8") as f:
        v5_catalog = json.load(f)
    return spec, v5_catalog


def _quat_mul(
    q1: tuple[float, float, float, float],
    q2: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _quat_x(angle_rad: float) -> tuple[float, float, float, float]:
    half = 0.5 * angle_rad
    return (math.cos(half), math.sin(half), 0.0, 0.0)


def _add_v5_assets(asset: ET.Element, v5_catalog: dict[str, Any]) -> None:
    """Register base robot/society assets plus v5 rough, gravel, soapy & cliff materials."""
    _add_robot_assets(asset, v5_catalog)
    floors = v5_catalog["flooring_materials"]

    ET.SubElement(
        asset,
        "texture",
        {
            "name": "tex_red_soil",
            "type": "2d",
            "builtin": "checker",
            "rgb1": "0.56 0.36 0.24",
            "rgb2": "0.49 0.31 0.20",
            "width": "256",
            "height": "256",
            "mark": "random",
            "markrgb": "0.42 0.26 0.16",
            "random": "0.08",
        },
    )
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "tex_soapy_epoxy",
            "type": "2d",
            "builtin": "checker",
            "rgb1": "0.35 0.48 0.56",
            "rgb2": "0.31 0.44 0.52",
            "width": "256",
            "height": "256",
            "mark": "edge",
            "markrgb": "0.55 0.68 0.76",
        },
    )

    v5_materials = [
        ("mat_cliff_sensor_pod", {"rgba": "0.08 0.10 0.14 1", "specular": "0.55", "shininess": "0.60"}),
        (
            "mat_broken_paver_high",
            {
                "rgba": _hex_to_rgba(floors["broken_paver_rough"]["albedo_hex"]),
                "specular": "0.07",
                "shininess": "0.09",
            },
        ),
        (
            "mat_broken_paver_mid",
            {"rgba": "0.44 0.40 0.36 1", "specular": "0.06", "shininess": "0.08"},
        ),
        (
            "mat_broken_paver_sunken",
            {"rgba": "0.37 0.34 0.31 1", "specular": "0.05", "shininess": "0.07"},
        ),
        (
            "mat_red_gravel_soil",
            {
                "texture": "tex_red_soil",
                "texrepeat": "14 8",
                "texuniform": "true",
                "rgba": _hex_to_rgba(floors["gravel_mud_soil"]["albedo_hex"]),
                "specular": "0.04",
                "shininess": "0.05",
            },
        ),
        (
            "mat_gravel_stone_ridge",
            {"rgba": "0.42 0.31 0.24 1", "specular": "0.05", "shininess": "0.06"},
        ),
        (
            "mat_unpainted_concrete",
            {
                "rgba": _hex_to_rgba(floors["unpainted_concrete_bump"]["albedo_hex"]),
                "specular": "0.08",
                "shininess": "0.10",
            },
        ),
        (
            "mat_soapy_epoxy",
            {
                "texture": "tex_soapy_epoxy",
                "texrepeat": "12 6",
                "texuniform": "true",
                "rgba": _hex_to_rgba(floors["soapy_carwash_epoxy"]["albedo_hex"]),
                "specular": "0.95",
                "shininess": "0.98",
                "reflectance": "0.48",
            },
        ),
        (
            "mat_soap_foam",
            {"rgba": "0.92 0.96 0.99 0.78", "specular": "0.40", "shininess": "0.35"},
        ),
        ("mat_skateboard_deck", {"rgba": "0.52 0.80 0.09 1", "specular": "0.25", "shininess": "0.30"}),
        ("mat_skateboard_wheel", {"rgba": "0.95 0.35 0.10 1", "specular": "0.20", "shininess": "0.25"}),
        ("mat_chappal_sole", {"rgba": "0.15 0.52 0.82 1", "specular": "0.10", "shininess": "0.12"}),
        ("mat_chappal_strap", {"rgba": "0.92 0.94 0.96 1", "specular": "0.10", "shininess": "0.12"}),
        ("mat_stair_concrete", {"rgba": "0.62 0.64 0.67 1", "specular": "0.12", "shininess": "0.15"}),
        ("mat_stair_nosing", {"rgba": "0.95 0.72 0.10 1", "specular": "0.20", "shininess": "0.25"}),
        ("mat_terrace_planter", {"rgba": "0.50 0.44 0.38 1", "specular": "0.08", "shininess": "0.10"}),
        ("mat_cliff_warning", {"rgba": "0.92 0.14 0.28 1", "specular": "0.20", "shininess": "0.25"}),
    ]
    for name, attrs in v5_materials:
        ET.SubElement(asset, "material", {"name": name, **attrs})


def _add_cliff_rangefinders(chassis: ET.Element, sensor: ET.Element) -> None:
    """
    Attach 4 downward-angled bumper-edge cliff rangefinder sites + `<rangefinder>` sensors
    (`cliff_fl`, `cliff_fr`, `cliff_rl`, `cliff_rr`) to `hydbot_chassis`.

    MuJoCo `<rangefinder>` casts a ray along the site's local +Z axis (`zaxis`), ignoring
    geoms attached to `hydbot_chassis` itself. Positioning at `x = +/-0.358, y = +/-0.215`
    clears all 4 steered tires (`sweep_r = 0.1243 m` around `(+/-0.23, +/-0.21)`).
    """
    dep_rad = math.radians(CLIFF_DEPRESSION_DEG)
    splay_rad = math.radians(CLIFF_OUTBOARD_SPLAY_DEG)
    horiz = math.cos(dep_rad)
    dz = -math.sin(dep_rad)

    for code, sx, sy in WHEEL_CORNERS:
        dx = sx * horiz * math.cos(splay_rad)
        dy = sy * horiz * math.sin(splay_rad)
        site_name = f"cliff_{code}_site"
        px = sx * CLIFF_MOUNT_X
        py = sy * CLIFF_MOUNT_Y
        pz = CLIFF_MOUNT_Z

        # Visual optical sensor pod tucked behind emitter origin (zero collision)
        ET.SubElement(
            chassis,
            "geom",
            {
                "name": f"cliff_{code}_pod_vis",
                "type": "box",
                "pos": _fmt(px - sx * 0.014, py, pz + 0.010),
                "size": "0.012 0.014 0.010",
                "contype": "0",
                "conaffinity": "0",
                "material": "mat_cliff_sensor_pod",
            },
        )
        ET.SubElement(
            chassis,
            "site",
            {
                "name": site_name,
                "pos": _fmt(px, py, pz),
                "zaxis": _fmt(dx, dy, dz, prec=6),
                "size": "0.008",
                "rgba": "1.0 0.15 0.45 0.9",
            },
        )
        ET.SubElement(
            sensor,
            "rangefinder",
            {
                "name": f"cliff_{code}",
                "site": site_name,
                "cutoff": _fmt(CLIFF_CUTOFF_M, prec=2),
            },
        )


def _add_hydbot_v5_robot(
    worldbody: ET.Element,
    actuator: ET.Element,
    sensor: ET.Element,
    spec: dict[str, Any],
    spawn_xyz: tuple[float, float, float] = (0.0, 0.0, 0.020),
    spawn_yaw: float = 0.0,
) -> None:
    """Reuse exact v4 HydBot-4W robot builder and mount the 4 v5 cliff rangefinders."""
    _add_hydbot_robot(worldbody, actuator, sensor, spec, spawn_xyz=spawn_xyz, spawn_yaw=spawn_yaw)
    chassis = worldbody.find("./body[@name='hydbot_chassis']")
    if chassis is None:
        raise RuntimeError("Expected `hydbot_chassis` body from `_add_hydbot_robot`.")
    _add_cliff_rangefinders(chassis, sensor)


def _add_zone_a_broken_pavers(
    worldbody: ET.Element,
    mu_paver: float,
) -> None:
    """
    Zone A (x: 0.55..6.00 m): Real 3D rough & sunken interlocking paver blocks with
    +/-8..15 mm staggered vertical relief and subtle 1.2..2.5 deg tilts across both
    wheel tracks (y in [-1.50, +1.50]).
    """
    hz = 0.05
    # Flat spawn/approach pad (x in [-2.00, 0.55], z = 0.0) for calm initial settling
    _add_env_box(
        worldbody,
        "zone_a_spawn_approach",
        (-0.725, 0.0, -hz),
        (1.275, 2.20, hz),
        "mat_pavers",
        mu=mu_paver,
    )

    # Solid concrete sub-base beneath broken pavers at z = -0.022 m
    _add_env_box(
        worldbody,
        "zone_a_paver_subbase",
        (3.275, 0.0, -0.022 - hz),
        (2.725, 2.20, hz),
        "mat_vdf_concrete",
        mu=mu_paver,
    )
    # Flat outer verges flanking the rough wheel-track pavers
    for vname, vy in (("zone_a_verge_south", -1.85), ("zone_a_verge_north", +1.85)):
        _add_env_box(
            worldbody,
            vname,
            (3.275, vy, -hz),
            (2.725, 0.35, hz),
            "mat_pavers",
            mu=mu_paver,
        )

    # Staggered 3D broken/sunken paver slabs across x in [0.55, 6.00], y in [-1.50, +1.50]
    n_rows = 14
    x_start = 0.55
    x_end = 6.00
    row_len = (x_end - x_start) / n_rows  # ~0.389 m
    slab_hz = 0.025  # 5 cm thick paver block sitting solidly on sub-base

    # Deterministic relief pattern in meters (+/-8 mm to +/-14 mm, adjacent deltas up to 15 mm)
    # Designed so left (y=+0.21) and right (y=-0.21) wheels hit out-of-phase sunken/heaved blocks!
    for r in range(n_rows):
        rx = x_start + (r + 0.5) * row_len
        # Stagger alternating rows by half a block width
        y_edges = (
            [-1.50, -1.08, -0.66, -0.24, 0.18, 0.60, 1.02, 1.50]
            if r % 2 == 0
            else [-1.50, -1.26, -0.84, -0.42, 0.00, 0.42, 0.84, 1.26, 1.50]
        )
        for c in range(len(y_edges) - 1):
            y0, y1 = y_edges[c], y_edges[c + 1]
            cy = 0.5 * (y0 + y1)
            hy = 0.5 * (y1 - y0) - 0.004  # 8 mm real joint seam between blocks

            # Deterministic pseudo-random wave combining row & column index
            phase = (r * 1.73 + c * 2.41)
            raw = math.sin(phase) + 0.55 * math.cos(r * 2.95 - c * 1.37)
            # Normalize into roughly [-1, +1] and shape into +/-8..14 mm relief
            norm = max(-1.0, min(1.0, raw / 1.45))
            # Enforce crisp +/-8..14 mm physical step amplitude (no overly flat blocks)
            mag_mm = 8.0 + 6.0 * abs(norm)
            sign = 1.0 if ((r + c) % 2 == 0 and norm >= -0.15) or norm > 0.25 else -1.0
            # Taper first & last row slightly for clean entry/exit transition
            taper = 0.55 if (r == 0 or r == n_rows - 1) else 1.0
            z_top = (sign * mag_mm * 0.001) * taper

            # Subtle real-world cracked-paver tilt (+/-1.3..2.3 deg pitch & roll)
            pitch_rad = math.radians(1.6 * math.sin(r * 2.1 + c * 1.7)) * taper
            roll_rad = math.radians(1.9 * math.cos(r * 1.4 - c * 2.6)) * taper
            quat = _quat_mul(_quat_y(pitch_rad), _quat_x(roll_rad))

            if z_top >= 0.005:
                mat = "mat_broken_paver_high"
            elif z_top <= -0.005:
                mat = "mat_broken_paver_sunken"
            else:
                mat = "mat_broken_paver_mid"

            _add_env_box(
                worldbody,
                f"zone_a_paver_r{r:02d}_c{c:02d}",
                (rx, cy, z_top - slab_hz),
                (0.5 * row_len - 0.004, hy, slab_hz),
                mat,
                mu=mu_paver,
                quat=quat,
            )


def _add_zone_b_gravel_soil(worldbody: ET.Element, mu_gravel: float = 0.34) -> None:
    """
    Zone B (x: 6.00..11.00 m): Loose Red Hyderabad Gravel & Spilled Pot Soil
    (mu = 0.34, soft-compliant contact) with 1.5 cm loose-stone ridges.
    """
    hz = 0.05
    _add_env_box(
        worldbody,
        "zone_b_gravel_soil_bed",
        (8.50, 0.0, -hz),
        (2.50, 2.20, hz),
        "mat_red_gravel_soil",
        mu=mu_gravel,
        solref="0.026 1.0",
    )

    # 6 loose-stone gravel ridges (1.5 cm tall, 0.20 m chord) spanning the lane
    ridge_r, ridge_zc = _sunk_cylinder_params(height=0.015, chord_width=0.20)
    ridge_xs = (6.60, 7.35, 8.10, 8.85, 9.60, 10.35)
    for idx, rx in enumerate(ridge_xs):
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": f"zone_b_gravel_ridge_{idx + 1}",
                "type": "cylinder",
                "pos": _fmt(rx, 0.0, ridge_zc),
                "size": _fmt(ridge_r, 2.10),
                "zaxis": "0 1 0",
                "contype": "1",
                "conaffinity": "1",
                "priority": "1",
                "condim": "4",
                "friction": f"{_fmt(mu_gravel, prec=4)} 0.01 0.002",
                "solref": "0.032 1.0",
                "solimp": "0.85 0.94 0.002",
                "material": "mat_gravel_stone_ridge",
            },
        )

    # Scattered asymmetric loose stone clumps (1.3 cm tall) across wheel tracks
    stone_r, stone_zc = _sunk_cylinder_params(height=0.013, chord_width=0.14)
    clumps = (
        (6.95, +0.26),
        (7.70, -0.24),
        (8.48, +0.22),
        (9.22, -0.28),
        (10.00, +0.25),
    )
    for idx, (cx, cy) in enumerate(clumps):
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": f"zone_b_stone_clump_{idx + 1}",
                "type": "cylinder",
                "pos": _fmt(cx, cy, stone_zc),
                "size": _fmt(stone_r, 0.22),
                "zaxis": "0 1 0",
                "contype": "1",
                "conaffinity": "1",
                "priority": "1",
                "condim": "4",
                "friction": f"{_fmt(mu_gravel, prec=4)} 0.01 0.002",
                "solref": "0.030 1.0",
                "solimp": "0.85 0.94 0.002",
                "material": "mat_gravel_stone_ridge",
            },
        )


def _add_zone_c_concrete_bump_and_low_obstacles(
    worldbody: ET.Element,
    mu_concrete: float = 0.84,
) -> None:
    """
    Zone C (x: 11.00..16.00 m):
      - Dry unpainted concrete apron (mu = 0.84)
      - Unpainted Concrete Speed Bump (8.0 cm tall, asymmetric rough slope) at x = 12.60 m
      - Offset 11 cm Skateboard Deck at (x = 14.20, y = +0.62)
      - Offset 5 cm Loose Chappal pair at (x = 15.05, y = -0.58)
    """
    hz = 0.05
    _add_env_box(
        worldbody,
        "zone_c_concrete_apron",
        (13.50, 0.0, -hz),
        (2.50, 2.20, hz),
        "mat_unpainted_concrete",
        mu=mu_concrete,
    )

    # Asymmetric 8.0 cm Unpainted Concrete Speed Bump centered at x = 12.60 m:
    #   - Steeper approach face: x: 12.33 -> 12.54, z: 0.000 -> 0.074 m (19.4 deg)
    #   - Smooth rounded concrete crown: x: 12.54 -> 12.66, exact peak z = 0.0800 m
    #   - Longer asymmetric departure face: x: 12.66 -> 12.96, z: 0.074 -> 0.000 m (13.9 deg)
    bump_half_w = 2.15
    slab_ht = 0.025
    (cx_up, cz_up), q_up, hx_up = _sloped_slab_params(12.33, 0.0, 12.54, 0.074, half_thickness=slab_ht)
    _add_env_box(
        worldbody,
        "zone_c_concrete_bump_approach",
        (cx_up, 0.0, cz_up),
        (hx_up, bump_half_w, slab_ht),
        "mat_unpainted_concrete",
        mu=mu_concrete,
        quat=q_up,
    )
    (cx_dn, cz_dn), q_dn, hx_dn = _sloped_slab_params(12.66, 0.074, 12.96, 0.0, half_thickness=slab_ht)
    _add_env_box(
        worldbody,
        "zone_c_concrete_bump_departure",
        (cx_dn, 0.0, cz_dn),
        (hx_dn, bump_half_w, slab_ht),
        "mat_unpainted_concrete",
        mu=mu_concrete,
        quat=q_dn,
    )
    # Exact tangent crown cylinder peaking at z = 0.0800 m, meeting z = 0.074 m at x = 12.54 & 12.66
    crown_h = 0.006
    crown_r, crown_zc_rel = _sunk_cylinder_params(height=crown_h, chord_width=0.12)
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "zone_c_concrete_bump_crown_80mm",
            "type": "cylinder",
            "pos": _fmt(12.60, 0.0, 0.074 + crown_zc_rel),
            "size": _fmt(crown_r, bump_half_w),
            "zaxis": "0 1 0",
            "contype": "1",
            "conaffinity": "1",
            "priority": "1",
            "condim": "4",
            "friction": f"{_fmt(mu_concrete, prec=4)} 0.01 0.002",
            "solref": "0.015 1.0",
            "solimp": "0.9 0.95 0.001",
            "material": "mat_unpainted_concrete",
        },
    )

    # Low Obstacle 1: 11 cm Skateboard Deck offset at (x = 14.20, y = +0.62)
    # Dimensions match catalog `skateboard_waveboard`: 0.80 m L x 0.23 m W x 0.11 m H
    sb_x, sb_y = 14.20, 0.62
    # Main rigid collision hull for deck (0.64 m flat deck at z = 0.064..0.084 m)
    _add_env_box(
        worldbody,
        "zone_c_skateboard_deck_11cm",
        (sb_x, sb_y, 0.055),
        (0.32, 0.115, 0.055),
        "mat_skateboard_deck",
        mu=0.65,
    )
    # Upturned front/rear skateboard kicktails reaching exact z = 0.110 m
    for kname, kx, kq in (
        ("zone_c_skateboard_tail_f", sb_x + 0.35, -0.22),
        ("zone_c_skateboard_tail_r", sb_x - 0.35, +0.22),
    ):
        _add_env_box(
            worldbody,
            kname,
            (kx, sb_y, 0.095),
            (0.06, 0.110, 0.012),
            "mat_skateboard_deck",
            mu=0.65,
            quat=_quat_y(kq),
        )
    # 4 visual urethane wheels beneath deck
    for w_idx, (wx, wy) in enumerate(((-0.22, -0.08), (-0.22, +0.08), (+0.22, -0.08), (+0.22, +0.08))):
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": f"zone_c_skateboard_wheel_{w_idx}",
                "type": "cylinder",
                "pos": _fmt(sb_x + wx, sb_y + wy, 0.028),
                "size": "0.028 0.018",
                "zaxis": "0 1 0",
                "contype": "0",
                "conaffinity": "0",
                "material": "mat_skateboard_wheel",
            },
        )

    # Low Obstacle 2: 5 cm Loose Indian Hawaii Chappal Pair offset at (x = 15.05, y = -0.58)
    # Placed crooked on the lane: 0.27 m L x 0.11 m W x 0.050 m H
    chappals = (
        ("zone_c_loose_chappal_5cm_a", 15.02, -0.54, 0.25),
        ("zone_c_loose_chappal_5cm_b", 15.16, -0.68, -0.40),
    )
    for cname, cx, cy, cyaw in chappals:
        _add_env_box(
            worldbody,
            cname,
            (cx, cy, 0.025),
            (0.135, 0.055, 0.025),
            "mat_chappal_sole",
            mu=0.72,
            quat=_quat_z(cyaw),
            solref="0.028 1.0",
        )
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": f"{cname}_strap_vis",
                "type": "box",
                "pos": _fmt(cx, cy, 0.046),
                "size": "0.055 0.048 0.005",
                "quat": _fmt(*_quat_z(cyaw)),
                "contype": "0",
                "conaffinity": "0",
                "material": "mat_chappal_strap",
            },
        )


def _add_zone_d_soapy_epoxy(worldbody: ET.Element, mu_soapy: float = 0.16) -> None:
    """
    Zone D (x: 16.00..22.50 m): Ultra-slick Soapy Car-Wash Epoxy Patch (mu = 0.16)
    with visual wet white soap foam suds + dry recovery apron after x = 22.50 m.
    """
    hz = 0.05
    _add_env_box(
        worldbody,
        "zone_d_soapy_carwash_epoxy_mu016",
        (19.25, 0.0, -hz),
        (3.25, 2.20, hz),
        "mat_soapy_epoxy",
        mu=mu_soapy,
    )

    # Visual soap foam streaks & suds patches (zero collision)
    foam_patches = (
        (16.9, -0.55, 0.65, 0.35),
        (17.8, +0.40, 0.85, 0.42),
        (18.9, -0.15, 0.90, 0.55),
        (20.1, +0.55, 0.75, 0.38),
        (21.2, -0.35, 0.80, 0.48),
    )
    for idx, (fx, fy, rx, ry) in enumerate(foam_patches):
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": f"zone_d_soap_foam_vis_{idx + 1}",
                "type": "box",
                "pos": _fmt(fx, fy, 0.0006),
                "size": _fmt(rx, ry, 0.0005),
                "contype": "0",
                "conaffinity": "0",
                "material": "mat_soap_foam",
            },
        )

    # Recovery dry apron beyond Zone D
    _add_env_box(
        worldbody,
        "zone_d_exit_apron",
        (23.75, 0.0, -hz),
        (1.25, 2.20, hz),
        "mat_vdf_concrete",
        mu=0.80,
    )


def build_arena_rough_paver_sand_course_xml(
    spec: dict[str, Any],
    v5_catalog: dict[str, Any],
) -> str:
    """Build exports/mujoco/arena_rough_paver_sand_course.xml (Zones A-D)."""
    floors = v5_catalog["flooring_materials"]
    mu_paver = float(floors["broken_paver_rough"]["dry_friction"])       # 0.80
    mu_concrete = float(floors["unpainted_concrete_bump"]["dry_friction"])  # 0.84
    mu_soapy = float(floors["soapy_carwash_epoxy"]["wet_friction"])      # 0.16
    mu_gravel = 0.34  # loose Hyderabad red gravel & spilled pot soil spec

    mj = ET.Element("mujoco", {"model": "arena_rough_paver_sand_course"})
    _add_common_header(mj, timestep=0.002, integrator="implicitfast")
    asset = ET.SubElement(mj, "asset")
    _add_v5_assets(asset, v5_catalog)

    worldbody = ET.SubElement(mj, "worldbody")
    ET.SubElement(worldbody, "light", {"pos": "6 -6 10", "dir": "0 0.3 -1", "diffuse": "0.90 0.88 0.84"})
    ET.SubElement(worldbody, "light", {"pos": "18 4 9", "dir": "-0.1 -0.2 -1", "diffuse": "0.85 0.88 0.92"})

    # Safety subfloor far below
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "rough_course_subfloor",
            "type": "plane",
            "pos": "12 0 -0.5",
            "size": "40 16 0.1",
            "contype": "1",
            "conaffinity": "1",
            "priority": "1",
            "friction": "0.75 0.01 0.002",
            "material": "mat_vdf_concrete",
        },
    )

    _add_zone_a_broken_pavers(worldbody, mu_paver=mu_paver)
    _add_zone_b_gravel_soil(worldbody, mu_gravel=mu_gravel)
    _add_zone_c_concrete_bump_and_low_obstacles(worldbody, mu_concrete=mu_concrete)
    _add_zone_d_soapy_epoxy(worldbody, mu_soapy=mu_soapy)

    # Low painted concrete curbs bounding the entire 27 m test track
    for cname, cy in (("track_curb_south", -2.35), ("track_curb_north", +2.35)):
        _add_env_box(
            worldbody,
            cname,
            (11.50, cy, 0.10),
            (13.50, 0.15, 0.10),
            "mat_curb_yellow",
            mu=0.75,
        )

    actuator = ET.SubElement(mj, "actuator")
    sensor = ET.SubElement(mj, "sensor")
    _add_hydbot_v5_robot(worldbody, actuator, sensor, spec, spawn_xyz=(0.0, 0.0, 0.020))
    return _pretty_xml(mj)


def build_arena_stair_cliff_course_xml(
    spec: dict[str, Any],
    v5_catalog: dict[str, Any],
) -> str:
    """
    Build exports/mujoco/arena_stair_cliff_course.xml:
      - Elevated Clubhouse/Podium granite walkway at z = +1.25 m (x: -2.5..6.0, y: -2.2..+2.2)
          * Dry granite section (x: -2.5..2.5, mu = 0.62)
          * Wet granite patch approaching stairs (x: 2.5..6.0, mu = 0.22; toggleable to 0.62)
      - Open 5-step downward concrete staircase at x = 6.00 m:
          * 5 steps, each 0.30 m tread x 0.25 m drop, descending z = 1.25 m -> 0.00 m
      - Unfenced 15 cm lateral podium curb drop-off along y = +2.20 m:
          * Lowered lateral terrace deck at z = +1.10 m (y: +2.20..+5.50)
    """
    podium_z = 1.25
    curb_drop = 0.15
    terrace_z = podium_z - curb_drop  # 1.10 m

    mj = ET.Element("mujoco", {"model": "arena_stair_cliff_course"})
    _add_common_header(mj, timestep=0.002, integrator="implicitfast")
    asset = ET.SubElement(mj, "asset")
    _add_v5_assets(asset, v5_catalog)

    worldbody = ET.SubElement(mj, "worldbody")
    ET.SubElement(worldbody, "light", {"pos": "2 -5 9", "dir": "0.1 0.3 -1", "diffuse": "0.90 0.88 0.84"})
    ET.SubElement(worldbody, "light", {"pos": "8 2 8", "dir": "-0.2 -0.1 -1", "diffuse": "0.85 0.87 0.90"})

    # Ground plaza floor at z = 0.00 m
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "ground_plaza_floor",
            "type": "plane",
            "pos": "4 0 0",
            "size": "30 20 0.1",
            "contype": "1",
            "conaffinity": "1",
            "priority": "1",
            "condim": "4",
            "friction": "0.80 0.01 0.002",
            "solref": "0.012 1.0",
            "solimp": "0.9 0.95 0.001",
            "material": "mat_pavers",
        },
    )

    # Elevated Clubhouse / Podium granite walkway (solid blocks down to z=0, top at z = +1.25 m)
    # Segment 1: Dry granite (x in [-2.50, 2.50], mu = 0.62)
    _add_env_box(
        worldbody,
        "podium_granite_dry",
        (0.0, 0.0, 0.5 * podium_z),
        (2.50, 2.20, 0.5 * podium_z),
        "mat_podium_granite",
        mu=0.62,
    )
    # Segment 2: Wet granite approach patch (x in [2.50, 6.00], mu = 0.22; toggleable in tests!)
    _add_env_box(
        worldbody,
        "podium_granite_wet_patch",
        (4.25, 0.0, 0.5 * podium_z),
        (1.75, 2.20, 0.5 * podium_z),
        "mat_wet_granite",
        mu=0.22,
    )

    # Visual cliff-edge warning strips flush on top of podium (zero collision)
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "stair_edge_warning_vis",
            "type": "box",
            "pos": _fmt(5.96, 0.0, podium_z + 0.0006),
            "size": "0.04 2.18 0.0005",
            "contype": "0",
            "conaffinity": "0",
            "material": "mat_stair_nosing",
        },
    )
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "curb_edge_warning_vis",
            "type": "box",
            "pos": _fmt(1.75, 2.16, podium_z + 0.0006),
            "size": "4.20 0.04 0.0005",
            "contype": "0",
            "conaffinity": "0",
            "material": "mat_cliff_warning",
        },
    )

    # Open 5-step downward concrete staircase starting at x = 6.00 m:
    #   5 drops of 0.25 m each (1.25 -> 1.00 -> 0.75 -> 0.50 -> 0.25 -> 0.00), tread = 0.30 m
    tread = 0.30
    drop = 0.25
    stair_half_w = 2.20
    for step_idx in range(1, 5):
        x0 = 6.00 + (step_idx - 1) * tread
        x_center = x0 + 0.5 * tread
        step_top_z = podium_z - step_idx * drop  # 1.00, 0.75, 0.50, 0.25 m
        _add_env_box(
            worldbody,
            f"stair_step_{step_idx}",
            (x_center, 0.0, 0.5 * step_top_z),
            (0.5 * tread, stair_half_w, 0.5 * step_top_z),
            "mat_stair_concrete",
            mu=0.72,
        )
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": f"stair_step_{step_idx}_nosing_vis",
                "type": "box",
                "pos": _fmt(x0 + tread - 0.025, 0.0, step_top_z + 0.0006),
                "size": "0.025 2.18 0.0005",
                "contype": "0",
                "conaffinity": "0",
                "material": "mat_stair_nosing",
            },
        )
    # 5th step landing pad at z = 0.00 m (x in [7.20, 7.50], visual apron flush with ground plaza)
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "stair_step_5_landing_vis",
            "type": "box",
            "pos": _fmt(7.35, 0.0, 0.0006),
            "size": _fmt(0.5 * tread, stair_half_w, 0.0005),
            "contype": "0",
            "conaffinity": "0",
            "material": "mat_stair_nosing",
        },
    )

    # Unfenced 15 cm Lateral Podium Curb Drop-Off along y = +2.20 m:
    # Lowered terrace deck sits at exact z = +1.10 m (15.0 cm below podium z = +1.25 m)
    _add_env_box(
        worldbody,
        "podium_lateral_terrace_curb_drop_15cm",
        (1.75, 3.85, 0.5 * terrace_z),
        (4.25, 1.65, 0.5 * terrace_z),
        "mat_terrace_planter",
        mu=0.74,
    )

    # South Clubhouse building parapet wall (y = -2.35 m) on the non-cliff side
    _add_env_box(
        worldbody,
        "clubhouse_south_wall",
        (1.75, -2.35, 1.50),
        (4.25, 0.15, 1.50),
        "mat_wall_concrete",
        mu=0.55,
    )

    actuator = ET.SubElement(mj, "actuator")
    sensor = ET.SubElement(mj, "sensor")
    _add_hydbot_v5_robot(
        worldbody,
        actuator,
        sensor,
        spec,
        spawn_xyz=(0.0, 0.0, podium_z + 0.020),
    )
    return _pretty_xml(mj)


def build_v5_courses() -> dict[str, Path]:
    spec, v5_catalog = load_v5_configs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    outputs = {
        "arena_rough_paver_sand_course": (
            OUT_DIR / "arena_rough_paver_sand_course.xml",
            build_arena_rough_paver_sand_course_xml(spec, v5_catalog),
        ),
        "arena_stair_cliff_course": (
            OUT_DIR / "arena_stair_cliff_course.xml",
            build_arena_stair_cliff_course_xml(spec, v5_catalog),
        ),
    }

    written: dict[str, Path] = {}
    for key, (path, xml_text) in outputs.items():
        path.write_text(xml_text, encoding="utf-8")
        # Immediate XML well-formedness check
        ET.fromstring(xml_text)
        written[key] = path
    return written


def main() -> None:
    written = build_v5_courses()
    print("[MuJoCo v5 Builder] Generated & XML-validated 2 v5 MJCF obstacle courses:")
    for key, path in written.items():
        size_kb = path.stat().st_size / 1024.0
        print(f"  - {key:32s} -> {path.relative_to(ROOT_DIR)} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
