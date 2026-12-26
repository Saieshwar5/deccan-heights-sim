#!/usr/bin/env python3
"""
Pure-Python Stdlib Gazebo Harmonic SDF 1.9 World Exporter for DeccanHeights_Sim v5.

Generates:
  exports/gazebo/deccan_heights_v5_stitched.sdf

Features:
  - Continuous 6-Zone Stitched West Hyderabad High-Rise Society (120m x 98m + Cellar B1/B2 z=-3.6m + Floor 12 z=38.0m)
  - All 14 Indian flooring surfaces with real ODE friction coefficients (`mu = 0.16 .. 0.90`)
    and 1K PBR texture maps (`albedo_map`, `roughness_map`, `normal_map`)
  - `<include>` of articulated multi-floor `service_lift_T1.sdf` (B1=-3.6m / G=0.0m / F12=38.0m)
  - Articulated Main Security Gate boom barrier & Frameless Glass Lobby sliding doors (Open-RMF `libdoor.so`)
  - Dynamic looping `<actor>` trajectories (kid chasing rolling football, stray dogs, pet-leash pairs,
    society cat, silent podium golf cart, reversing B1 SUV, wheelchair, baby pram, toddlers, residents, guards)
  - All 75 modular Smart Assets linked via `../../assets_library/<cat>/<id>/{visual.obj, collision.obj}`

Zero external dependencies — runs with standard Python 3 (no Blender required).

Usage:
  python blender_sim/export_gazebo_v5_world.py
  python blender_sim/export_gazebo_v5_world.py --wet-mode
"""

from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_V2_CATALOG = ROOT / "config" / "indian_society_v2_catalog.json"
DEFAULT_V5_CATALOG = ROOT / "config" / "indian_society_v5_catalog.json"
DEFAULT_LAYOUT = ROOT / "assets_library" / "arenas" / "stitched_society_v5_layout.json"
DEFAULT_OUTPUT = ROOT / "exports" / "gazebo" / "deccan_heights_v5_stitched.sdf"


# =============================================================================
# XML / SDF 1.9 HELPER UTILITIES
# =============================================================================
def sub(parent: ET.Element, tag: str, text: str | None = None, attrib: dict[str, str] | None = None) -> ET.Element:
    el = ET.SubElement(parent, tag, attrib or {})
    if text is not None:
        el.text = str(text)
    return el


def hex_to_rgba_str(hex_str: str, alpha: float = 1.0) -> str:
    h = hex_str.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    return f"{r:.4f} {g:.4f} {b:.4f} {alpha:.3f}"


def write_sdf(root_el: ET.Element, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root_el, space="  ")
    xml_bytes = ET.tostring(root_el, encoding="utf-8", xml_declaration=True)
    out_path.write_bytes(xml_bytes + b"\n")


def add_box_inertial(link: ET.Element, mass: float, sx: float, sy: float, sz: float) -> None:
    inertial = sub(link, "inertial")
    sub(inertial, "mass", f"{mass:.3f}")
    inertia = sub(inertial, "inertia")
    ixx = mass * (sy * sy + sz * sz) / 12.0
    iyy = mass * (sx * sx + sz * sz) / 12.0
    izz = mass * (sx * sx + sy * sy) / 12.0
    sub(inertia, "ixx", f"{max(1e-4, ixx):.5f}")
    sub(inertia, "iyy", f"{max(1e-4, iyy):.5f}")
    sub(inertia, "izz", f"{max(1e-4, izz):.5f}")
    sub(inertia, "ixy", "0")
    sub(inertia, "ixz", "0")
    sub(inertia, "iyz", "0")


def add_pbr_material(
    visual: ET.Element,
    rgba_str: str,
    roughness: float,
    metalness: float = 0.0,
    pbr_mat_id: str | None = None,
    emissive_str: str | None = None,
) -> None:
    mat = sub(visual, "material")
    sub(mat, "ambient", rgba_str)
    sub(mat, "diffuse", rgba_str)
    if emissive_str:
        sub(mat, "emissive", emissive_str)
    pbr = sub(mat, "pbr")
    metal = sub(pbr, "metal")
    sub(metal, "roughness", f"{roughness:.3f}")
    sub(metal, "metalness", f"{metalness:.3f}")
    if pbr_mat_id and pbr_mat_id != "monsoon_puddle_water":
        base_rel = f"../../assets_library/materials_pbr_1k/{pbr_mat_id}"
        sub(metal, "albedo_map", f"{base_rel}/albedo.png")
        sub(metal, "roughness_map", f"{base_rel}/roughness.png")
        sub(metal, "normal_map", f"{base_rel}/normal.png")


def add_friction(collision: ET.Element, mu: float, mu2: float | None = None) -> None:
    surf = sub(collision, "surface")
    fric = sub(surf, "friction")
    ode = sub(fric, "ode")
    sub(ode, "mu", f"{mu:.3f}")
    sub(ode, "mu2", f"{(mu if mu2 is None else mu2):.3f}")


# =============================================================================
# WORLD SYSTEMS, LIGHTING, 14 FLOORINGS & ENCLOSURES
# =============================================================================
def _add_world_systems(world: ET.Element, wet_mode: bool) -> None:
    for fname, pname in [
        ("gz-sim-physics-system", "gz::sim::systems::Physics"),
        ("gz-sim-user-commands-system", "gz::sim::systems::UserCommands"),
        ("gz-sim-scene-broadcaster-system", "gz::sim::systems::SceneBroadcaster"),
        ("gz-sim-imu-system", "gz::sim::systems::Imu"),
        ("gz-sim-contact-system", "gz::sim::systems::Contact"),
    ]:
        sub(world, "plugin", attrib={"filename": fname, "name": pname})

    sens = sub(
        world,
        "plugin",
        attrib={"filename": "gz-sim-sensors-system", "name": "gz::sim::systems::Sensors"},
    )
    sub(sens, "render_engine", "ogre2")

    phys = sub(world, "physics", attrib={"name": "default_physics", "type": "ode"})
    sub(phys, "max_step_size", "0.004")
    sub(phys, "real_time_factor", "1.0")
    sub(phys, "real_time_update_rate", "250")

    scene_el = sub(world, "scene")
    if wet_mode:
        sub(scene_el, "ambient", "0.34 0.38 0.44 1.0")
        sub(scene_el, "background", "0.28 0.34 0.42 1.0")
    else:
        sub(scene_el, "ambient", "0.58 0.60 0.64 1.0")
        sub(scene_el, "background", "0.52 0.72 0.92 1.0")
    sub(scene_el, "shadows", "true")


def _add_world_lights(world: ET.Element, layout: dict[str, Any], wet_mode: bool) -> None:
    sun = sub(world, "light", attrib={"type": "directional", "name": "hyderabad_sun"})
    sub(sun, "cast_shadows", "true")
    sub(sun, "pose", "60 48 55 0 0 0")
    if wet_mode:
        sub(sun, "diffuse", "0.55 0.62 0.72 1")
        sub(sun, "specular", "0.25 0.28 0.34 1")
    else:
        sub(sun, "diffuse", "1.0 0.97 0.90 1")
        sub(sun, "specular", "0.50 0.46 0.40 1")
    sub(sun, "direction", "-0.22 -0.18 -0.96")

    for lt in layout.get("lights", []):
        if lt.get("type") == "SUN":
            continue
        gz_type = "spot" if lt["id"] == "ramp_daylight_blast" else "point"
        l_el = sub(world, "light", attrib={"type": gz_type, "name": lt["id"]})
        pos = lt["pos"]
        c = lt.get("color", [1.0, 0.96, 0.90])
        energy = float(lt.get("energy_w", 60.0))
        scale = min(1.5, max(0.35, energy / 90.0))
        if gz_type == "spot":
            sub(l_el, "pose", f"{pos[0]:.2f} {pos[1]:.2f} {pos[2]:.2f} 0 -1.35 0")
            sub(l_el, "cast_shadows", "true")
            sub(l_el, "diffuse", "1.0 0.96 0.88 1.0")
            sub(l_el, "specular", "0.65 0.60 0.55 1.0")
            spot = sub(l_el, "spot")
            sub(spot, "inner_angle", "0.6")
            sub(spot, "outer_angle", "1.2")
            sub(spot, "falloff", "0.8")
        else:
            sub(l_el, "pose", f"{pos[0]:.2f} {pos[1]:.2f} {pos[2]:.2f} 0 0 0")
            sub(l_el, "cast_shadows", "false")
            sub(l_el, "diffuse", f"{c[0] * scale:.3f} {c[1] * scale:.3f} {c[2] * scale:.3f} 1.0")
            sub(l_el, "specular", "0.28 0.28 0.28 1.0")
        att = sub(l_el, "attenuation")
        sub(att, "range", "24.0" if gz_type == "spot" else "14.0")
        sub(att, "linear", "0.07")
        sub(att, "constant", "0.35")
        sub(att, "quadratic", "0.02")


def _add_floors_and_enclosures(
    world: ET.Element,
    layout: dict[str, Any],
    v5_catalog: dict[str, Any],
    wet_mode: bool,
) -> tuple[float, float]:
    floor_mats = v5_catalog["flooring_materials"]
    mu_min, mu_max = 99.0, 0.0

    for fz in layout.get("floor_zones", []):
        cx, cy, cz = fz["center"]
        sx, sy, sz = fz["size"]
        pitch = float(fz.get("pitch_rad", 0.0))
        mat_id = fz["material"]
        mspec = floor_mats.get(mat_id, {})

        # Soapy carwash bay & monsoon puddles always carry ultra-low wet friction (mu=0.16..0.18)!
        use_wet = wet_mode or mat_id in ("soapy_carwash_epoxy", "monsoon_puddle_water")
        mu = float(mspec.get("wet_friction" if use_wet else "dry_friction", 0.72))
        mu_min = min(mu_min, mu)
        mu_max = max(mu_max, mu)

        rough = float(mspec.get("roughness", 0.5))
        if use_wet:
            rough = min(rough, 0.10)
        metal = 0.80 if mat_id == "lift_chequered_steel" else 0.0
        alpha = 0.78 if mat_id == "monsoon_puddle_water" else 1.0
        if "color_override" in fz:
            co = fz["color_override"]
            rgba = f"{co[0]:.4f} {co[1]:.4f} {co[2]:.4f} {alpha:.3f}"
        else:
            rgba = hex_to_rgba_str(mspec.get("albedo_hex", "#808080"), alpha=alpha)

        m = sub(world, "model", attrib={"name": fz["id"]})
        sub(m, "static", "true")
        sub(m, "pose", f"{cx:.3f} {cy:.3f} {cz - sz * 0.5:.4f} 0 {pitch:.5f} 0")
        lk = sub(m, "link", attrib={"name": "link"})
        col = sub(lk, "collision", attrib={"name": "collision"})
        sub(sub(sub(col, "geometry"), "box"), "size", f"{sx:.3f} {sy:.3f} {sz:.4f}")
        add_friction(col, mu, mu)

        vis = sub(lk, "visual", attrib={"name": "visual"})
        sub(sub(sub(vis, "geometry"), "box"), "size", f"{sx:.3f} {sy:.3f} {sz:.4f}")
        add_pbr_material(vis, rgba, roughness=rough, metalness=metal, pbr_mat_id=None if "color_override" in fz else mat_id)

    for surf in layout.get("enclosure_surfaces", []):
        cx, cy, cz = surf["center"]
        sx, sy, sz = surf["size"]
        c = surf.get("color", [0.82, 0.80, 0.76])
        rgba = f"{c[0]:.3f} {c[1]:.3f} {c[2]:.3f} 1.0"

        m = sub(world, "model", attrib={"name": surf["id"]})
        sub(m, "static", "true")
        sub(m, "pose", f"{cx:.3f} {cy:.3f} {cz:.3f} 0 0 0")
        lk = sub(m, "link", attrib={"name": "link"})
        col = sub(lk, "collision", attrib={"name": "collision"})
        sub(sub(sub(col, "geometry"), "box"), "size", f"{sx:.3f} {sy:.3f} {sz:.3f}")
        vis = sub(lk, "visual", attrib={"name": "visual"})
        sub(sub(sub(vis, "geometry"), "box"), "size", f"{sx:.3f} {sy:.3f} {sz:.3f}")
        add_pbr_material(vis, rgba, roughness=0.75, metalness=0.0)

    return mu_min, mu_max


# =============================================================================
# ARTICULATED INFRASTRUCTURE, ANIMATED ACTORS & MODULAR INSTANCES
# =============================================================================
def _add_articulated_gate_boom(world: ET.Element, inst: dict[str, Any]) -> None:
    pos = inst["pos"]
    yaw = float(inst.get("yaw", 0.0))
    m = sub(world, "model", attrib={"name": inst["name"]})
    sub(m, "static", "false")
    sub(m, "pose", f"{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f} 0 0 {yaw:.4f}")

    base = sub(m, "link", attrib={"name": "hub_base"})
    add_box_inertial(base, 400.0, 6.5, 4.2, 3.0)
    bcol = sub(base, "collision", attrib={"name": "hub_col"})
    sub(sub(sub(bcol, "geometry"), "mesh"), "uri", "../../assets_library/architecture/gate_security_hub/collision.obj")
    bvis = sub(base, "visual", attrib={"name": "hub_vis"})
    sub(sub(sub(bvis, "geometry"), "mesh"), "uri", "../../assets_library/architecture/gate_security_hub/visual.obj")
    add_pbr_material(bvis, "0.78 0.80 0.84 1.0", roughness=0.45)

    jfix = sub(m, "joint", attrib={"name": "hub_world_fix", "type": "fixed"})
    sub(jfix, "parent", "world")
    sub(jfix, "child", "hub_base")

    boom = sub(m, "link", attrib={"name": "boom_arm"})
    sub(boom, "pose", "0.0 -2.10 0.95 0 0 0")
    add_box_inertial(boom, 14.0, 0.10, 4.20, 0.10)
    ac = sub(boom, "collision", attrib={"name": "boom_col"})
    sub(ac, "pose", "0 2.10 0 0 0 0")
    sub(sub(sub(ac, "geometry"), "box"), "size", "0.08 4.20 0.10")
    av = sub(boom, "visual", attrib={"name": "boom_vis"})
    sub(av, "pose", "0 2.10 0 0 0 0")
    sub(sub(sub(av, "geometry"), "box"), "size", "0.08 4.20 0.10")
    add_pbr_material(av, "0.94 0.72 0.08 1.0", roughness=0.35)

    jboom = sub(m, "joint", attrib={"name": "boom_arm_joint", "type": "revolute"})
    sub(jboom, "parent", "hub_base")
    sub(jboom, "child", "boom_arm")
    bax = sub(jboom, "axis")
    sub(bax, "xyz", "1 0 0")
    blim = sub(bax, "limit")
    sub(blim, "lower", "0.0")
    sub(blim, "upper", "1.48")
    sub(blim, "effort", "250.0")
    sub(blim, "velocity", "0.90")

    jpc = sub(
        m,
        "plugin",
        attrib={
            "filename": "gz-sim-joint-position-controller-system",
            "name": "gz::sim::systems::JointPositionController",
        },
    )
    sub(jpc, "joint_name", "boom_arm_joint")
    sub(jpc, "topic", "/main_gate/boom_cmd_rad")
    sub(jpc, "p_gain", "180.0")
    sub(jpc, "d_gain", "25.0")
    lift_deg = inst.get("part_states", {}).get("boom_arm", {}).get("lift_deg", 28.0)
    sub(jpc, "initial_position", f"{math.radians(float(lift_deg)):.3f}")


def _add_articulated_glass_lobby(world: ET.Element, inst: dict[str, Any]) -> None:
    pos = inst["pos"]
    yaw = float(inst.get("yaw", 0.0))
    m = sub(world, "model", attrib={"name": inst["name"]})
    sub(m, "static", "false")
    sub(m, "pose", f"{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f} 0 0 {yaw:.4f}")

    frame = sub(m, "link", attrib={"name": "lobby_frame"})
    add_box_inertial(frame, 600.0, 4.5, 4.0, 3.6)
    fc = sub(frame, "collision", attrib={"name": "frame_col"})
    sub(sub(sub(fc, "geometry"), "mesh"), "uri", "../../assets_library/architecture/lobby_glass_entrance/collision.obj")
    fv = sub(frame, "visual", attrib={"name": "frame_vis"})
    sub(sub(sub(fv, "geometry"), "mesh"), "uri", "../../assets_library/architecture/lobby_glass_entrance/visual.obj")
    add_pbr_material(fv, "0.84 0.93 0.98 0.30", roughness=0.04, metalness=0.05)

    jfix = sub(m, "joint", attrib={"name": "lobby_world_fix", "type": "fixed"})
    sub(jfix, "parent", "world")
    sub(jfix, "child", "lobby_frame")

    for lname, y0, axis_xyz in [
        ("glass_leaf_l", -0.52, "0 -1 0"),
        ("glass_leaf_r", 0.52, "0 1 0"),
    ]:
        gl = sub(m, "link", attrib={"name": lname})
        sub(gl, "pose", f"-2.15 {y0:.2f} 1.22 0 0 0")
        add_box_inertial(gl, 28.0, 0.025, 1.02, 2.40)
        gc = sub(gl, "collision", attrib={"name": f"{lname}_col"})
        sub(sub(sub(gc, "geometry"), "box"), "size", "0.025 1.02 2.40")
        gv = sub(gl, "visual", attrib={"name": f"{lname}_vis"})
        sub(sub(sub(gv, "geometry"), "box"), "size", "0.025 1.02 2.40")
        add_pbr_material(gv, "0.78 0.92 0.98 0.25", roughness=0.03, metalness=0.10)

        gj = sub(m, "joint", attrib={"name": f"{lname}_joint", "type": "prismatic"})
        sub(gj, "parent", "lobby_frame")
        sub(gj, "child", lname)
        gax = sub(gj, "axis")
        sub(gax, "xyz", axis_xyz)
        glim = sub(gax, "limit")
        sub(glim, "lower", "0.0")
        sub(glim, "upper", "0.95")
        sub(glim, "effort", "250.0")
        sub(glim, "velocity", "0.55")

    rmf_door = sub(m, "plugin", attrib={"filename": "libdoor.so", "name": "rmf_building_sim::DoorPlugin"})
    sub(rmf_door, "v_max_door", "0.50")
    sub(rmf_door, "a_max_door", "0.60")
    sub(rmf_door, "a_nom_door", "0.40")
    sub(rmf_door, "dx_min_door", "0.005")
    sub(rmf_door, "f_max_door", "250.0")
    sub(
        rmf_door,
        "door",
        attrib={
            "name": f"{inst['name']}_door",
            "type": "DoubleSlidingDoor",
            "left_joint_name": "glass_leaf_l_joint",
            "right_joint_name": "glass_leaf_r_joint",
        },
    )


def _add_animated_actor(world: ET.Element, inst: dict[str, Any], asset_spec: dict[str, Any], sem_rgb: list[int]) -> None:
    wps = inst.get("waypoints", [])
    speed = max(0.2, float(inst.get("speed_mps", 0.9)))
    cat = inst["category"]
    aid = inst["asset_id"]
    dims = asset_spec.get("dims_m", [0.5, 0.4, 1.65])
    mesh_uri = f"../../assets_library/{cat}/{aid}/visual.obj"

    actor = sub(world, "actor", attrib={"name": inst["name"]})
    p0 = wps[0] if wps else inst["pos"]
    yaw0 = float(inst.get("yaw", 0.0))
    sub(actor, "pose", f"{p0[0]:.3f} {p0[1]:.3f} {p0[2]:.3f} 0 0 {yaw0:.4f}")

    lk = sub(actor, "link", attrib={"name": "actor_body"})
    vis = sub(lk, "visual", attrib={"name": "actor_visual"})
    sub(sub(sub(vis, "geometry"), "mesh"), "uri", mesh_uri)
    if "paint_rgb" in inst:
        pr = inst["paint_rgb"]
        rgba = f"{pr[0]:.3f} {pr[1]:.3f} {pr[2]:.3f} 1.0"
    else:
        rgba = f"{sem_rgb[0] / 255.0:.3f} {sem_rgb[1] / 255.0:.3f} {sem_rgb[2] / 255.0:.3f} 1.0"
    add_pbr_material(vis, rgba, roughness=0.52)

    col = sub(lk, "collision", attrib={"name": "actor_collision"})
    sub(col, "pose", f"0 0 {dims[2] * 0.5:.3f} 0 0 0")
    sub(sub(sub(col, "geometry"), "box"), "size", f"{dims[0]:.3f} {dims[1]:.3f} {dims[2]:.3f}")

    script = sub(actor, "script")
    sub(script, "loop", "true")
    sub(script, "auto_start", "true")
    traj = sub(script, "trajectory", attrib={"id": "0", "type": "walk"})

    t_acc = 0.0
    for idx, wp in enumerate(wps):
        if idx > 0:
            prev = wps[idx - 1]
            dist = math.hypot(wp[0] - prev[0], wp[1] - prev[1])
            t_acc += max(1.0, dist / speed)
        nxt = wps[(idx + 1) % len(wps)]
        seg_dx, seg_dy = nxt[0] - wp[0], nxt[1] - wp[1]
        wyaw = math.atan2(seg_dy, seg_dx) if math.hypot(seg_dx, seg_dy) > 1e-3 else yaw0
        w_el = sub(traj, "waypoint")
        sub(w_el, "time", f"{t_acc:.2f}")
        sub(w_el, "pose", f"{wp[0]:.3f} {wp[1]:.3f} {wp[2]:.3f} 0 0 {wyaw:.4f}")


def _add_modular_instance_model(
    world: ET.Element,
    inst: dict[str, Any],
    asset_spec: dict[str, Any],
    sem_rgb: list[int],
) -> None:
    cat = inst["category"]
    aid = inst["asset_id"]
    pos = inst["pos"]
    yaw = float(inst.get("yaw", 0.0))
    scale = inst.get("scale", [1.0, 1.0, 1.0])
    vis_uri = f"../../assets_library/{cat}/{aid}/visual.obj"
    col_uri = f"../../assets_library/{cat}/{aid}/collision.obj"

    m = sub(world, "model", attrib={"name": inst["name"]})
    sub(m, "static", "true")
    sub(m, "pose", f"{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f} 0 0 {yaw:.4f}")
    lk = sub(m, "link", attrib={"name": "link"})

    if aid not in ("rangoli_kolam_decal", "pigeon_flock_ground"):
        col = sub(lk, "collision", attrib={"name": "collision"})
        cmesh = sub(sub(col, "geometry"), "mesh")
        sub(cmesh, "uri", col_uri)
        if scale != [1.0, 1.0, 1.0]:
            sub(cmesh, "scale", f"{scale[0]:.3f} {scale[1]:.3f} {scale[2]:.3f}")
        mu = 0.85 if aid in ("speed_breaker_rubber", "unpainted_concrete_speedbump") else 0.72
        add_friction(col, mu, mu)

    vis = sub(lk, "visual", attrib={"name": "visual"})
    vmesh = sub(sub(vis, "geometry"), "mesh")
    sub(vmesh, "uri", vis_uri)
    if scale != [1.0, 1.0, 1.0]:
        sub(vmesh, "scale", f"{scale[0]:.3f} {scale[1]:.3f} {scale[2]:.3f}")

    if "paint_rgb" in inst:
        pr = inst["paint_rgb"]
        add_pbr_material(vis, f"{pr[0]:.3f} {pr[1]:.3f} {pr[2]:.3f} 1.0", roughness=0.22, metalness=0.40)
    else:
        add_pbr_material(
            vis,
            f"{sem_rgb[0] / 255.0:.3f} {sem_rgb[1] / 255.0:.3f} {sem_rgb[2] / 255.0:.3f} 1.0",
            roughness=0.55,
            metalness=0.10,
        )

    pstates = inst.get("part_states", {})
    if aid == "flat_door_with_grill" and pstates.get("grill_door_leaf", {}).get("hinge_deg", 0.0) > 5.0:
        ang = math.radians(float(pstates["grill_door_leaf"]["hinge_deg"]))
        leaf_len = 0.96
        lx = 0.10 + 0.5 * leaf_len * math.sin(ang)
        ly = -0.48 + 0.5 * leaf_len * math.cos(ang)
        gcol = sub(lk, "collision", attrib={"name": "grill_leaf_swung_col"})
        sub(gcol, "pose", f"{lx:.3f} {ly:.3f} 1.06 0 0 {ang:.4f}")
        sub(sub(sub(gcol, "geometry"), "box"), "size", f"0.04 {leaf_len:.2f} 2.08")
        gvis = sub(lk, "visual", attrib={"name": "grill_leaf_swung_vis"})
        sub(gvis, "pose", f"{lx:.3f} {ly:.3f} 1.06 0 0 {ang:.4f}")
        sub(sub(sub(gvis, "geometry"), "box"), "size", f"0.04 {leaf_len:.2f} 2.08")
        add_pbr_material(gvis, "0.18 0.20 0.24 1.0", roughness=0.38, metalness=0.75)

    if "rear_boot_hatch" in pstates and pstates["rear_boot_hatch"].get("open_deg", 0.0) > 10.0:
        dims = asset_spec.get("dims_m", [4.35, 1.82, 1.66])
        bcol = sub(lk, "collision", attrib={"name": "open_rear_boot_col"})
        sub(bcol, "pose", f"{-dims[0] * 0.5 - 0.36:.3f} 0.0 1.48 0 -1.25 0")
        sub(sub(sub(bcol, "geometry"), "box"), "size", f"0.82 {dims[1] * 0.78:.2f} 0.08")
        bvis = sub(lk, "visual", attrib={"name": "open_rear_boot_vis"})
        sub(bvis, "pose", f"{-dims[0] * 0.5 - 0.36:.3f} 0.0 1.48 0 -1.25 0")
        sub(sub(sub(bvis, "geometry"), "box"), "size", f"0.82 {dims[1] * 0.78:.2f} 0.08")
        pr = inst.get("paint_rgb", [0.4, 0.42, 0.45])
        add_pbr_material(bvis, f"{pr[0]:.3f} {pr[1]:.3f} {pr[2]:.3f} 1.0", roughness=0.22, metalness=0.40)

    if inst.get("headlights_on"):
        dims = asset_spec.get("dims_m", [4.35, 1.82, 1.66])
        hl = sub(lk, "light", attrib={"name": f"{inst['name']}_headlight", "type": "spot"})
        sub(hl, "pose", f"{dims[0] * 0.49:.2f} 0.0 0.70 0 1.48 0")
        sub(hl, "diffuse", "1.0 0.98 0.92 1.0")
        sub(hl, "specular", "0.85 0.85 0.80 1.0")
        att = sub(hl, "attenuation")
        sub(att, "range", "16.0")
        sub(att, "linear", "0.08")
        spot = sub(hl, "spot")
        sub(spot, "inner_angle", "0.42")
        sub(spot, "outer_angle", "0.92")
        sub(spot, "falloff", "0.8")


# =============================================================================
# MAIN WORLD BUILDER
# =============================================================================
def build_stitched_v5_sdf(
    v2_catalog: dict[str, Any],
    v5_catalog: dict[str, Any],
    layout: dict[str, Any],
    wet_mode: bool = False,
) -> tuple[ET.Element, dict[str, Any]]:
    sdf = ET.Element("sdf", {"version": "1.9"})
    world_name = layout.get("world_id", "deccan_heights_v5_stitched")
    world = sub(sdf, "world", attrib={"name": world_name})

    asset_lookup: dict[str, dict[str, Any]] = {}
    for _cat, items in v2_catalog.get("modular_assets", {}).items():
        for it in items:
            asset_lookup[it["id"]] = it
    for _cat, items in v5_catalog.get("v5_expansion_assets", {}).items():
        for it in items:
            asset_lookup[it["id"]] = it
    sem_rgb_lookup = {int(c["id"]): c["rgb"] for c in v5_catalog["semantic_classes"]}

    _add_world_systems(world, wet_mode=wet_mode)
    _add_world_lights(world, layout, wet_mode=wet_mode)
    mu_min, mu_max = _add_floors_and_enclosures(world, layout, v5_catalog, wet_mode=wet_mode)

    n_actors = 0
    n_includes = 0
    n_models = 0

    for inst in layout.get("instances", []):
        aid = inst["asset_id"]
        aspec = asset_lookup.get(aid, {"dims_m": [1.0, 1.0, 1.0], "semantic_id": -1})
        sem_rgb = sem_rgb_lookup.get(int(aspec.get("semantic_id", -1)), [168, 174, 182])

        if inst.get("use_articulated_sdf"):
            inc = sub(world, "include")
            sub(inc, "uri", inst["use_articulated_sdf"])
            sub(inc, "name", inst["name"])
            pos = inst["pos"]
            sub(inc, "pose", f"{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f} 0 0 {float(inst.get('yaw', 0.0)):.4f}")
            n_includes += 1
            continue

        if aid == "gate_security_hub":
            _add_articulated_gate_boom(world, inst)
            n_models += 1
            continue

        if aid == "lobby_glass_entrance":
            _add_articulated_glass_lobby(world, inst)
            n_models += 1
            continue

        if inst.get("waypoints"):
            _add_animated_actor(world, inst, aspec, sem_rgb)
            n_actors += 1
            continue

        _add_modular_instance_model(world, inst, aspec, sem_rgb)
        n_models += 1

    stats = {
        "world_name": world_name,
        "zones": len(layout.get("zones", [])),
        "floor_zones": len(layout.get("floor_zones", [])),
        "mu_range": (mu_min, mu_max),
        "includes": n_includes,
        "animated_actors": n_actors,
        "static_and_articulated_models": n_models,
    }
    return sdf, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Export DeccanHeights_Sim v5 Stitched Gazebo Harmonic SDF 1.9 World")
    parser.add_argument("--v2-catalog", default=str(DEFAULT_V2_CATALOG))
    parser.add_argument("--v5-catalog", default=str(DEFAULT_V5_CATALOG))
    parser.add_argument("--layout", default=str(DEFAULT_LAYOUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--wet-mode", action="store_true", help="Apply monsoon wet_friction across all outdoor floors")
    args = parser.parse_args()

    with open(args.v2_catalog, "r", encoding="utf-8") as f:
        v2_catalog = json.load(f)
    with open(args.v5_catalog, "r", encoding="utf-8") as f:
        v5_catalog = json.load(f)
    with open(args.layout, "r", encoding="utf-8") as f:
        layout = json.load(f)

    sdf_el, stats = build_stitched_v5_sdf(v2_catalog, v5_catalog, layout, wet_mode=args.wet_mode)
    out_path = Path(args.output)
    write_sdf(sdf_el, out_path)
    print(
        f"[Gazebo v5] Wrote {out_path} | {stats['zones']} zones | {stats['floor_zones']} floor slabs "
        f"(mu={stats['mu_range'][0]:.2f}..{stats['mu_range'][1]:.2f}) | {stats['includes']} articulated include(s) | "
        f"{stats['animated_actors']} animated actors | {stats['static_and_articulated_models']} modular models"
    )


if __name__ == "__main__":
    main()
