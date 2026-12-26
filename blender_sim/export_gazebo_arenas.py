#!/usr/bin/env python3
"""
Pure-Python Gazebo Harmonic SDF 1.9 & ROS 2 Launch Exporter for DeccanHeights_Sim v4 Modular.

Generates:
  1. exports/gazebo/service_lift_T1.sdf
     (Articulated multi-floor Service Lift B1:-3.6m / G:0.0m / F12:38.0m with prismatic
      cabin + 4 sliding door joints + Open-RMF liblift.so & libdoor.so plugins)
  2. exports/gazebo/arena_1_lift_f12.sdf
  3. exports/gazebo/arena_2_basement_ramp.sdf
  4. exports/gazebo/arena_3_gate_podium_lobby.sdf
  5. exports/ros2_ws/src/hydbot_sim/launch/arena_sim.launch.py

Runs with standard Python 3 (zero external packages, no Blender required).
"""

from __future__ import annotations

import argparse
import json
import math
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG = ROOT / "config" / "indian_society_v2_catalog.json"
DEFAULT_LAYOUTS = ROOT / "assets_library" / "arenas" / "arena_layouts.json"
GAZEBO_DIR = ROOT / "exports" / "gazebo"
ROS2_LAUNCH_PATH = ROOT / "exports" / "ros2_ws" / "src" / "hydbot_sim" / "launch" / "arena_sim.launch.py"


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
# 1. ARTICULATED MULTI-FLOOR SERVICE LIFT T1 SDF (OPEN-RMF + GAZEBO HARMONIC)
# =============================================================================
def build_service_lift_sdf(catalog: dict[str, Any]) -> ET.Element:
    """
    Build exports/gazebo/service_lift_T1.sdf:
      - Serves B1 (-3.6m), G (0.0m), F12 (38.0m)
      - Prismatic cabin_joint + 4 sliding door joints (cabin_door_l/r, landing_door_l/r)
      - Open-RMF liblift.so (rmf_building_sim::LiftPlugin) & libdoor.so (rmf_building_sim::DoorPlugin)
      - Gazebo Harmonic joint position controllers for direct ROS 2 / gz topic control
    """
    sdf = ET.Element("sdf", {"version": "1.9"})
    model = sub(sdf, "model", attrib={"name": "service_lift_T1"})
    sub(model, "static", "false")

    lift_mesh_vis = "../../assets_library/architecture/service_lift_module/visual.obj"
    lift_mesh_col = "../../assets_library/architecture/service_lift_module/collision.obj"
    steel_mat = catalog["flooring_materials"]["lift_chequered_steel"]
    steel_mu = float(steel_mat["dry_friction"])

    # --- Fixed Shaft Base Link ---
    shaft = sub(model, "link", attrib={"name": "shaft_base"})
    sub(shaft, "pose", "0 0 0 0 0 0")
    add_box_inertial(shaft, 5000.0, 2.4, 2.0, 44.0)

    # Shaft surround frame (left/right/rear concrete shaft guides)
    for cname, pose, size in [
        ("shaft_rear", "-1.18 0 1.35 0 0 0", "0.14 2.05 2.70"),
        ("shaft_left", "0 0.98 1.35 0 0 0", "2.40 0.14 2.70"),
        ("shaft_right", "0 -0.98 1.35 0 0 0", "2.40 0.14 2.70"),
        ("shaft_header", "1.08 0 2.42 0 0 0", "0.18 2.05 0.56"),
    ]:
        col = sub(shaft, "collision", attrib={"name": f"{cname}_col"})
        sub(col, "pose", pose)
        sub(sub(sub(col, "geometry"), "box"), "size", size)
        vis = sub(shaft, "visual", attrib={"name": f"{cname}_vis"})
        sub(vis, "pose", pose)
        sub(sub(sub(vis, "geometry"), "box"), "size", size)
        add_pbr_material(vis, "0.62 0.65 0.69 1.0", roughness=0.55, metalness=0.15)

    # Anchor shaft_base rigidly to world so cabin & doors slide smoothly
    j_fix = sub(model, "joint", attrib={"name": "shaft_world_fix", "type": "fixed"})
    sub(j_fix, "parent", "world")
    sub(j_fix, "child", "shaft_base")

    # --- Moving Lift Cabin Link (2.20m deep x 1.80m wide x 2.55m high, bidirectional 0-deg entry) ---
    cabin = sub(model, "link", attrib={"name": "cabin"})
    sub(cabin, "pose", "0 0 0 0 0 0")
    add_box_inertial(cabin, 850.0, 2.20, 1.80, 2.55)

    # Cabin floor collision (chequered steel friction, flush with F12 sill for smooth HydBot-4W entry)
    c_floor = sub(cabin, "collision", attrib={"name": "cabin_floor_col"})
    sub(c_floor, "pose", "0 0 -0.04 0 0 0")
    sub(sub(sub(c_floor, "geometry"), "box"), "size", "2.20 1.76 0.08")
    add_friction(c_floor, steel_mu, steel_mu)

    # Cabin side/rear walls & roof collisions
    for wname, wpose, wsize in [
        ("cabin_back_wall", "-1.08 0 1.28 0 0 0", "0.06 1.76 2.55"),
        ("cabin_left_wall", "0 0.87 1.28 0 0 0", "2.18 0.06 2.55"),
        ("cabin_right_wall", "0 -0.87 1.28 0 0 0", "2.18 0.06 2.55"),
        ("cabin_ceiling", "0 0 2.52 0 0 0", "2.20 1.76 0.06"),
    ]:
        wc = sub(cabin, "collision", attrib={"name": f"{wname}_col"})
        sub(wc, "pose", wpose)
        sub(sub(sub(wc, "geometry"), "box"), "size", wsize)

    # Primary modular OBJ visual mesh for the service lift cabin
    v_mesh = sub(cabin, "visual", attrib={"name": "cabin_modular_mesh"})
    sub(v_mesh, "pose", "0 0 0 0 0 0")
    mesh_el = sub(sub(v_mesh, "geometry"), "mesh")
    sub(mesh_el, "uri", lift_mesh_vis)
    add_pbr_material(v_mesh, "0.60 0.64 0.68 1.0", roughness=0.28, metalness=0.80, pbr_mat_id="lift_chequered_steel")

    # Also keep an explicit collision mesh tag reference (commented/secondary) via cabin_sill_col
    c_sill = sub(cabin, "collision", attrib={"name": "cabin_sill_mesh_ref"})
    sub(c_sill, "pose", "1.09 0 -0.02 0 0 0")
    sub(sub(sub(c_sill, "geometry"), "box"), "size", "0.04 1.15 0.04")
    add_friction(c_sill, steel_mu, steel_mu)

    # Cabin prismatic vertical travel joint (B1: -3.6m, G: 0.0m, F12: 38.0m)
    j_cab = sub(model, "joint", attrib={"name": "cabin_joint", "type": "prismatic"})
    sub(j_cab, "parent", "shaft_base")
    sub(j_cab, "child", "cabin")
    ax_cab = sub(j_cab, "axis")
    sub(ax_cab, "xyz", "0 0 1")
    lim_cab = sub(ax_cab, "limit")
    sub(lim_cab, "lower", "-3.6")
    sub(lim_cab, "upper", "38.0")
    sub(lim_cab, "effort", "25000.0")
    sub(lim_cab, "velocity", "1.75")
    dyn_cab = sub(ax_cab, "dynamics")
    sub(dyn_cab, "damping", "120.0")
    sub(dyn_cab, "friction", "15.0")

    # --- 4 Sliding Door Links & Prismatic Joints (2 Cabin Doors + 2 Landing Doors) ---
    door_specs = [
        ("cabin_door_l", "cabin", "1.02 -0.28 1.08 0 0 0", "0 -1 0", "0.52 0.56 0.62 1.0"),
        ("cabin_door_r", "cabin", "1.02 0.28 1.08 0 0 0", "0 1 0", "0.52 0.56 0.62 1.0"),
        ("landing_door_l", "shaft_base", "1.10 -0.28 1.08 0 0 0", "0 -1 0", "0.58 0.62 0.68 1.0"),
        ("landing_door_r", "shaft_base", "1.10 0.28 1.08 0 0 0", "0 1 0", "0.58 0.62 0.68 1.0"),
    ]
    for dname, parent_link, dpose, axis_xyz, rgba in door_specs:
        dlink = sub(model, "link", attrib={"name": dname})
        sub(dlink, "pose", dpose)
        add_box_inertial(dlink, 32.0, 0.04, 0.54, 2.12)
        dcol = sub(dlink, "collision", attrib={"name": f"{dname}_col"})
        sub(sub(sub(dcol, "geometry"), "box"), "size", "0.04 0.54 2.12")
        dvis = sub(dlink, "visual", attrib={"name": f"{dname}_vis"})
        sub(sub(sub(dvis, "geometry"), "box"), "size", "0.04 0.54 2.12")
        add_pbr_material(dvis, rgba, roughness=0.26, metalness=0.82)

        dj = sub(model, "joint", attrib={"name": f"{dname}_joint", "type": "prismatic"})
        sub(dj, "parent", parent_link)
        sub(dj, "child", dname)
        dax = sub(dj, "axis")
        sub(dax, "xyz", axis_xyz)
        dlim = sub(dax, "limit")
        sub(dlim, "lower", "0.0")
        sub(dlim, "upper", "0.55")
        sub(dlim, "effort", "400.0")
        sub(dlim, "velocity", "0.50")
        ddyn = sub(dax, "dynamics")
        sub(ddyn, "damping", "12.0")

    # --- Open-RMF LiftPlugin (liblift.so) for Multi-Floor B1 / G / F12 Dispatch ---
    rmf_lift = sub(model, "plugin", attrib={"filename": "liblift.so", "name": "rmf_building_sim::LiftPlugin"})
    sub(rmf_lift, "lift_name", "T1_service_lift")
    for fname, felev, sdoor in [
        ("B1", "-3.6", "T1_b1_door"),
        ("G", "0.0", "T1_g_door"),
        ("F12", "38.0", "T1_f12_door"),
    ]:
        fl = sub(rmf_lift, "floor", attrib={"name": fname, "elevation": felev})
        sub(fl, "door_pair", attrib={"cabin_door": "T1_cabin_door", "shaft_door": sdoor})
    sub(rmf_lift, "initial_floor", "F12")
    sub(rmf_lift, "v_max_cabin", "1.75")
    sub(rmf_lift, "a_max_cabin", "0.80")
    sub(rmf_lift, "a_nom_cabin", "0.60")
    sub(rmf_lift, "dx_min_cabin", "0.005")
    sub(rmf_lift, "f_max_cabin", "25000.0")
    sub(rmf_lift, "cabin_joint_name", "cabin_joint")
    sub(rmf_lift, "collision_mesh_uri", lift_mesh_col)

    # --- Open-RMF DoorPlugin (libdoor.so) for Cabin & Landing Sliding Doors ---
    for door_plugin_name, l_joint, r_joint in [
        ("T1_cabin_door", "cabin_door_l_joint", "cabin_door_r_joint"),
        ("T1_f12_door", "landing_door_l_joint", "landing_door_r_joint"),
    ]:
        rmf_door = sub(model, "plugin", attrib={"filename": "libdoor.so", "name": "rmf_building_sim::DoorPlugin"})
        sub(rmf_door, "v_max_door", "0.45")
        sub(rmf_door, "a_max_door", "0.60")
        sub(rmf_door, "a_nom_door", "0.40")
        sub(rmf_door, "dx_min_door", "0.005")
        sub(rmf_door, "f_max_door", "400.0")
        sub(
            rmf_door,
            "door",
            attrib={
                "name": door_plugin_name,
                "type": "DoubleSlidingDoor",
                "left_joint_name": l_joint,
                "right_joint_name": r_joint,
            },
        )

    # --- Native Gazebo Harmonic Joint Position Controllers (works standalone without RMF too) ---
    for jname, p_gain, i_gain, d_gain, init_pos, topic in [
        ("cabin_joint", "15000.0", "10.0", "2500.0", "0.0", "/service_lift_T1/cabin_cmd_z"),
        ("cabin_door_l_joint", "250.0", "0.5", "40.0", "0.48", "/service_lift_T1/cabin_door_l_cmd"),
        ("cabin_door_r_joint", "250.0", "0.5", "40.0", "0.48", "/service_lift_T1/cabin_door_r_cmd"),
        ("landing_door_l_joint", "250.0", "0.5", "40.0", "0.48", "/service_lift_T1/landing_door_l_cmd"),
        ("landing_door_r_joint", "250.0", "0.5", "40.0", "0.48", "/service_lift_T1/landing_door_r_cmd"),
    ]:
        jpc = sub(
            model,
            "plugin",
            attrib={
                "filename": "gz-sim-joint-position-controller-system",
                "name": "gz::sim::systems::JointPositionController",
            },
        )
        sub(jpc, "joint_name", jname)
        sub(jpc, "topic", topic)
        sub(jpc, "p_gain", p_gain)
        sub(jpc, "i_gain", i_gain)
        sub(jpc, "d_gain", d_gain)
        sub(jpc, "initial_position", init_pos)

    return sdf


# =============================================================================
# 2. COMPLETE GAZEBO HARMONIC SDF 1.9 ARENA WORLDS
# =============================================================================
def _add_world_systems(world: ET.Element, arena_cfg: dict[str, Any]) -> None:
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
    if arena_cfg.get("interior_enclosed"):
        sub(scene_el, "ambient", "0.38 0.40 0.44 1.0")
        sub(scene_el, "background", "0.10 0.12 0.16 1.0")
    else:
        sub(scene_el, "ambient", "0.62 0.64 0.68 1.0")
        sub(scene_el, "background", "0.52 0.72 0.92 1.0")
    sub(scene_el, "shadows", "true")


def _add_world_lights(world: ET.Element, arena_cfg: dict[str, Any]) -> None:
    # Base directional sun (dimmed for enclosed interiors, full strength outdoors)
    sun = sub(world, "light", attrib={"type": "directional", "name": "hyderabad_sun"})
    sub(sun, "cast_shadows", "true")
    sub(sun, "pose", "0 0 30 0 0 0")
    if arena_cfg.get("interior_enclosed"):
        sub(sun, "diffuse", "0.35 0.36 0.40 1")
        sub(sun, "specular", "0.15 0.15 0.18 1")
        sub(sun, "direction", "-0.25 -0.20 -0.95")
    else:
        sub(sun, "diffuse", "1.0 0.96 0.90 1")
        sub(sun, "specular", "0.45 0.42 0.38 1")
        sub(sun, "direction", "-0.28 -0.22 -0.93")

    for lt in arena_cfg.get("lights", []):
        ltype = lt.get("type", "POINT")
        if ltype == "SUN":
            continue
        gz_type = "spot" if lt["id"] == "ramp_daylight_blast" else "point"
        l_el = sub(world, "light", attrib={"type": gz_type, "name": lt["id"]})
        pos = lt["pos"]
        c = lt.get("color", [1.0, 0.97, 0.92])
        energy = float(lt.get("energy_w", 60.0))
        scale = min(1.5, max(0.35, energy / 80.0))
        if gz_type == "spot":
            sub(l_el, "pose", f"{pos[0]:.2f} {pos[1]:.2f} {pos[2]:.2f} 0 -1.35 0")
            sub(l_el, "cast_shadows", "true")
            sub(l_el, "diffuse", "1.0 0.96 0.88 1.0")
            sub(l_el, "specular", "0.6 0.58 0.52 1.0")
            spot = sub(l_el, "spot")
            sub(spot, "inner_angle", "0.6")
            sub(spot, "outer_angle", "1.2")
            sub(spot, "falloff", "0.8")
        else:
            sub(l_el, "pose", f"{pos[0]:.2f} {pos[1]:.2f} {pos[2]:.2f} 0 0 0")
            sub(l_el, "cast_shadows", "false")
            sub(l_el, "diffuse", f"{c[0] * scale:.3f} {c[1] * scale:.3f} {c[2] * scale:.3f} 1.0")
            sub(l_el, "specular", "0.25 0.25 0.25 1.0")
        att = sub(l_el, "attenuation")
        sub(att, "range", "22.0" if gz_type == "spot" else "12.0")
        sub(att, "linear", "0.08")
        sub(att, "constant", "0.35")
        sub(att, "quadratic", "0.02")


def _add_floor_and_enclosures(world: ET.Element, arena_cfg: dict[str, Any], catalog: dict[str, Any]) -> None:
    floor_mats = catalog["flooring_materials"]

    for fz in arena_cfg.get("floor_zones", []):
        cx, cy, cz = fz["center"]
        sx, sy, sz = fz["size"]
        pitch = float(fz.get("pitch_rad", 0.0))
        mat_id = fz["material"]
        mspec = floor_mats.get(mat_id, {})
        mu = float(mspec.get("dry_friction", 0.75))
        rough = float(mspec.get("roughness", 0.5))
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

    for surf in arena_cfg.get("enclosure_surfaces", []):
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


def _add_articulated_gate_boom(world: ET.Element, inst: dict[str, Any]) -> None:
    """Articulated Security Gate Hub with revolute boom_arm joint."""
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
    sub(jpc, "initial_position", f"{math.radians(inst.get('part_states', {}).get('boom_arm', {}).get('lift_deg', 28.0)):.3f}")


def _add_articulated_glass_lobby(world: ET.Element, inst: dict[str, Any]) -> None:
    """Articulated Frameless Glass Lobby Entrance with Open-RMF libdoor.so sliding leaves."""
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
            "name": "T1_lobby_glass_door",
            "type": "DoubleSlidingDoor",
            "left_joint_name": "glass_leaf_l_joint",
            "right_joint_name": "glass_leaf_r_joint",
        },
    )


def _add_animated_actor(world: ET.Element, inst: dict[str, Any], asset_spec: dict[str, Any], sem_rgb: list[int]) -> None:
    """Add a looping Gazebo Harmonic <actor> following realistic Indian society waypoints."""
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

    # Visual mesh link inside actor (works cleanly without external Collada .dae skin dependency)
    lk = sub(actor, "link", attrib={"name": "actor_body"})
    vis = sub(lk, "visual", attrib={"name": "actor_visual"})
    sub(sub(sub(vis, "geometry"), "mesh"), "uri", mesh_uri)
    rgba = f"{sem_rgb[0] / 255.0:.3f} {sem_rgb[1] / 255.0:.3f} {sem_rgb[2] / 255.0:.3f} 1.0"
    if "paint_rgb" in inst:
        pr = inst["paint_rgb"]
        rgba = f"{pr[0]:.3f} {pr[1]:.3f} {pr[2]:.3f} 1.0"
    add_pbr_material(vis, rgba, roughness=0.55)

    # Collision proxy box so sensors/ultrasonics detect moving actors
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
    """Add a modular asset instance referencing assets_library/<cat>/<id>/visual.obj & collision.obj."""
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

    # Collision mesh (skip collision for flat rangoli decal so robot doesn't snag on 4mm decal)
    if aid != "rangoli_kolam_decal":
        col = sub(lk, "collision", attrib={"name": "collision"})
        cmesh = sub(sub(col, "geometry"), "mesh")
        sub(cmesh, "uri", col_uri)
        if scale != [1.0, 1.0, 1.0]:
            sub(cmesh, "scale", f"{scale[0]:.3f} {scale[1]:.3f} {scale[2]:.3f}")
        mu = 0.85 if aid == "speed_breaker_rubber" else 0.72
        add_friction(col, mu, mu)

    vis = sub(lk, "visual", attrib={"name": "visual"})
    vmesh = sub(sub(vis, "geometry"), "mesh")
    sub(vmesh, "uri", vis_uri)
    if scale != [1.0, 1.0, 1.0]:
        sub(vmesh, "scale", f"{scale[0]:.3f} {scale[1]:.3f} {scale[2]:.3f}")

    if "paint_rgb" in inst:
        pr = inst["paint_rgb"]
        rgba = f"{pr[0]:.3f} {pr[1]:.3f} {pr[2]:.3f} 1.0"
        add_pbr_material(vis, rgba, roughness=0.22, metalness=0.40)
    else:
        rgba = f"{sem_rgb[0] / 255.0:.3f} {sem_rgb[1] / 255.0:.3f} {sem_rgb[2] / 255.0:.3f} 1.0"
        add_pbr_material(vis, rgba, roughness=0.55, metalness=0.10)

    # Add physical outward-protruding grill leaf box if flat_door_with_grill is swung open!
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

    # Add physical overhanging open SUV/hatchback rear boot collision box!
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

    # Add headlight spotlight if headlights_on == True
    if inst.get("headlights_on"):
        dims = asset_spec.get("dims_m", [4.35, 1.82, 1.66])
        hl = sub(lk, "light", attrib={"name": f"{inst['name']}_headlight", "type": "spot"})
        sub(hl, "pose", f"{dims[0] * 0.49:.2f} 0.0 0.70 0 1.48 0")
        sub(hl, "diffuse", "1.0 0.98 0.92 1.0")
        sub(hl, "specular", "0.8 0.8 0.75 1.0")
        att = sub(hl, "attenuation")
        sub(att, "range", "14.0")
        sub(att, "linear", "0.10")
        spot = sub(hl, "spot")
        sub(spot, "inner_angle", "0.45")
        sub(spot, "outer_angle", "0.95")
        sub(spot, "falloff", "0.8")


def build_arena_world_sdf(arena_name: str, arena_cfg: dict[str, Any], catalog: dict[str, Any]) -> ET.Element:
    sdf = ET.Element("sdf", {"version": "1.9"})
    world = sub(sdf, "world", attrib={"name": arena_name})

    asset_lookup: dict[str, dict[str, Any]] = {}
    for _cat, items in catalog["modular_assets"].items():
        for it in items:
            asset_lookup[it["id"]] = it
    sem_rgb_lookup = {c["id"]: c["rgb"] for c in catalog["semantic_classes"]}

    _add_world_systems(world, arena_cfg)
    _add_world_lights(world, arena_cfg)
    _add_floor_and_enclosures(world, arena_cfg, catalog)

    for inst in arena_cfg.get("instances", []):
        aid = inst["asset_id"]
        aspec = asset_lookup.get(aid, {"dims_m": [1.0, 1.0, 1.0], "semantic_id": -1})
        sem_rgb = sem_rgb_lookup.get(aspec.get("semantic_id", -1), [168, 174, 182])

        # Articulated Service Lift T1 include in Arena 1
        if inst.get("use_articulated_sdf"):
            inc = sub(world, "include")
            sub(inc, "uri", inst["use_articulated_sdf"])
            sub(inc, "name", inst["name"])
            pos = inst["pos"]
            sub(inc, "pose", f"{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f} 0 0 {float(inst.get('yaw', 0.0)):.4f}")
            continue

        # Articulated Security Boom Gate in Arena 3
        if aid == "gate_security_hub":
            _add_articulated_gate_boom(world, inst)
            continue

        # Articulated Frameless Glass Lobby in Arena 3
        if aid == "lobby_glass_entrance":
            _add_articulated_glass_lobby(world, inst)
            continue

        # Animated living actors (and reversing SUV in Arena 2)
        if inst.get("waypoints"):
            _add_animated_actor(world, inst, aspec, sem_rgb)
            continue

        _add_modular_instance_model(world, inst, aspec, sem_rgb)

    return sdf


# =============================================================================
# 3. ROS 2 LAUNCH FILE GENERATOR (arena_sim.launch.py)
# =============================================================================
def generate_ros2_arena_launch(layouts: dict[str, Any], out_path: Path) -> None:
    spawn_table: dict[str, dict[str, float]] = {}
    for aid, acfg in layouts["arenas"].items():
        sp = acfg["robot_spawn"]
        spawn_table[aid] = {
            "x": float(sp["x"]),
            "y": float(sp["y"]),
            "z": float(sp["z"]) + 0.08,
            "yaw": float(sp["yaw"]),
        }

    spawn_json_literal = textwrap.indent(json.dumps(spawn_table, indent=4), "        ").lstrip()

    code = textwrap.dedent(f'''\
        """
        Launch any of the 3 DeccanHeights_Sim v4 Training Arenas in Gazebo Harmonic + HydBot-4W +
        Open-RMF Lift/Door bridges + 6 Cameras + 8 Ultrasonics + IMU + /cmd_vel.

        Usage:
          ros2 launch hydbot_sim arena_sim.launch.py arena:=arena_1_lift_f12
          ros2 launch hydbot_sim arena_sim.launch.py arena:=arena_2_basement_ramp
          ros2 launch hydbot_sim arena_sim.launch.py arena:=arena_3_gate_podium_lobby
        """

        import os
        from pathlib import Path

        from launch import LaunchDescription
        from launch.actions import (
            DeclareLaunchArgument,
            ExecuteProcess,
            OpaqueFunction,
            SetEnvironmentVariable,
        )
        from launch.substitutions import LaunchConfiguration
        from launch_ros.actions import Node

        ARENA_SPAWNS = {spawn_json_literal}


        def _launch_arena_nodes(context, *args, **kwargs):
            arena = LaunchConfiguration("arena").perform(context)
            use_sim_time = LaunchConfiguration("use_sim_time").perform(context).lower() == "true"
            headless = LaunchConfiguration("headless").perform(context).lower() == "true"
            enable_nav2 = LaunchConfiguration("enable_nav2").perform(context).lower() == "true"

            if arena not in ARENA_SPAWNS:
                raise ValueError(
                    f"Unknown arena '{{arena}}'. Choose one of: {{list(ARENA_SPAWNS.keys())}}"
                )

            exports_root = Path(__file__).resolve().parents[4]
            repo_root = exports_root.parent
            pkg_config = Path(__file__).resolve().parents[1] / "config"

            world_sdf = str(exports_root / "gazebo" / f"{{arena}}.sdf")
            robot_urdf = str(exports_root / "robot" / "hydbot_4w.urdf")
            nav2_yaml = str(pkg_config / "nav2_params.yaml")
            vslam_yaml = str(pkg_config / "vslam_rtabmap.yaml")

            with open(robot_urdf, "r", encoding="utf-8") as f:
                robot_desc = f.read()

            # Ensure Gazebo Harmonic resolves service_lift_T1.sdf and assets_library/ cleanly
            gz_paths = [
                str(exports_root / "gazebo"),
                str(repo_root / "assets_library"),
                str(exports_root / "assets"),
                os.environ.get("GZ_SIM_RESOURCE_PATH", ""),
            ]
            set_gz_resource = SetEnvironmentVariable(
                name="GZ_SIM_RESOURCE_PATH",
                value=os.pathsep.join(p for p in gz_paths if p),
            )

            gz_cmd = ["gz", "sim", "-r"]
            if headless:
                gz_cmd.append("-s")
            gz_cmd.append(world_sdf)

            gz_sim = ExecuteProcess(cmd=gz_cmd, output="screen")

            sp = ARENA_SPAWNS[arena]
            spawn_hydbot = Node(
                package="ros_gz_sim",
                executable="create",
                arguments=[
                    "-name", "hydbot_4w",
                    "-file", robot_urdf,
                    "-x", f"{{sp['x']:.3f}}",
                    "-y", f"{{sp['y']:.3f}}",
                    "-z", f"{{sp['z']:.3f}}",
                    "-Y", f"{{sp['yaw']:.4f}}",
                ],
                output="screen",
            )

            rsp = Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                parameters=[{{"use_sim_time": use_sim_time, "robot_description": robot_desc}}],
                output="screen",
            )

            # Bridge Open-RMF /lift_requests & /lift_states, 6 global-shutter cameras,
            # 8 ultrasonics, IMU, odometry, clock, and /cmd_vel
            bridge_topics = [
                "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
                "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
                "/hydbot/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
                "/hydbot/imu/data@sensor_msgs/msg/Imu[gz.msgs.IMU",
                # 6 Global-Shutter Cameras (Front Stereo, Rear Stereo, Side Wide BEV)
                "/hydbot/front_stereo_left/image_raw@sensor_msgs/msg/Image[gz.msgs.Image",
                "/hydbot/front_stereo_left/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
                "/hydbot/front_stereo_right/image_raw@sensor_msgs/msg/Image[gz.msgs.Image",
                "/hydbot/front_stereo_right/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
                "/hydbot/rear_stereo_left/image_raw@sensor_msgs/msg/Image[gz.msgs.Image",
                "/hydbot/rear_stereo_left/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
                "/hydbot/rear_stereo_right/image_raw@sensor_msgs/msg/Image[gz.msgs.Image",
                "/hydbot/rear_stereo_right/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
                "/hydbot/left_wide_bev/image_raw@sensor_msgs/msg/Image[gz.msgs.Image",
                "/hydbot/right_wide_bev/image_raw@sensor_msgs/msg/Image[gz.msgs.Image",
                # Open-RMF Service Lift & Door State / Request Bridges
                "/lift_requests@std_msgs/msg/String]gz.msgs.StringMsg",
                "/lift_states@std_msgs/msg/String[gz.msgs.StringMsg",
                "/door_requests@std_msgs/msg/String]gz.msgs.StringMsg",
                "/door_states@std_msgs/msg/String[gz.msgs.StringMsg",
                # Direct Gazebo Harmonic Joint Controllers (Service Lift T1 & Gate Boom)
                "/service_lift_T1/cabin_cmd_z@std_msgs/msg/Float64]gz.msgs.Double",
                "/service_lift_T1/cabin_door_l_cmd@std_msgs/msg/Float64]gz.msgs.Double",
                "/service_lift_T1/cabin_door_r_cmd@std_msgs/msg/Float64]gz.msgs.Double",
                "/service_lift_T1/landing_door_l_cmd@std_msgs/msg/Float64]gz.msgs.Double",
                "/service_lift_T1/landing_door_r_cmd@std_msgs/msg/Float64]gz.msgs.Double",
                "/main_gate/boom_cmd_rad@std_msgs/msg/Float64]gz.msgs.Double",
            ] + [
                f"/hydbot/ultrasonic_{{i}}/range@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan"
                for i in range(8)
            ]

            gz_bridge = Node(
                package="ros_gz_bridge",
                executable="parameter_bridge",
                name="hydbot_arena_gz_bridge",
                arguments=bridge_topics,
                parameters=[{{"use_sim_time": use_sim_time}}],
                output="screen",
            )

            actions = [set_gz_resource, gz_sim, rsp, spawn_hydbot, gz_bridge]

            if enable_nav2:
                actions.append(
                    Node(
                        package="rtabmap_odom",
                        executable="stereo_odometry",
                        name="hydbot_stereo_vio",
                        parameters=[vslam_yaml, {{"use_sim_time": use_sim_time}}],
                        remappings=[
                            ("left/image_rect", "/hydbot/front_stereo_left/image_raw"),
                            ("right/image_rect", "/hydbot/front_stereo_right/image_raw"),
                            ("imu", "/hydbot/imu/data"),
                        ],
                        output="screen",
                    )
                )
                actions.append(
                    Node(
                        package="nav2_controller",
                        executable="controller_server",
                        parameters=[nav2_yaml, {{"use_sim_time": use_sim_time}}],
                        output="screen",
                    )
                )

            return actions


        def generate_launch_description():
            return LaunchDescription([
                DeclareLaunchArgument(
                    "arena",
                    default_value="arena_1_lift_f12",
                    description="Target arena: arena_1_lift_f12 | arena_2_basement_ramp | arena_3_gate_podium_lobby",
                ),
                DeclareLaunchArgument("use_sim_time", default_value="true"),
                DeclareLaunchArgument("headless", default_value="false"),
                DeclareLaunchArgument("enable_nav2", default_value="false"),
                OpaqueFunction(function=_launch_arena_nodes),
            ])
    ''')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(code, encoding="utf-8")


# =============================================================================
# MAIN ENTRYPOINT
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Export Gazebo Harmonic SDF 1.9 worlds & ROS 2 arena launch")
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG))
    parser.add_argument("--layouts", default=str(DEFAULT_LAYOUTS))
    parser.add_argument("--gazebo-dir", default=str(GAZEBO_DIR))
    parser.add_argument("--launch-path", default=str(ROS2_LAUNCH_PATH))
    args = parser.parse_args()

    with open(args.catalog, "r", encoding="utf-8") as f:
        catalog = json.load(f)
    with open(args.layouts, "r", encoding="utf-8") as f:
        layouts = json.load(f)

    gz_dir = Path(args.gazebo_dir)

    # 1. Articulated Service Lift T1 SDF
    lift_sdf = build_service_lift_sdf(catalog)
    lift_path = gz_dir / "service_lift_T1.sdf"
    write_sdf(lift_sdf, lift_path)
    print(f"[Gazebo] Wrote articulated Service Lift SDF: {lift_path.relative_to(ROOT)}")

    # 2. All 3 Arena Worlds
    for arena_name, arena_cfg in layouts["arenas"].items():
        world_sdf = build_arena_world_sdf(arena_name, arena_cfg, catalog)
        wpath = gz_dir / f"{arena_name}.sdf"
        write_sdf(world_sdf, wpath)
        n_inst = len(arena_cfg.get("instances", []))
        n_flr = len(arena_cfg.get("floor_zones", []))
        print(f"[Gazebo] Wrote {wpath.relative_to(ROOT)} ({n_inst} modular instances, {n_flr} floor zones)")

    # 3. ROS 2 Arena Launch File
    launch_path = Path(args.launch_path)
    generate_ros2_arena_launch(layouts, launch_path)
    print(f"[ROS 2]  Wrote arena launch file: {launch_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
