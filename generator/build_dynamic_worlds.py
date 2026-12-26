#!/usr/bin/env python3
"""
Multi-Robot Fleet URDF, Living Dynamic Gazebo Harmonic Actor World, and
NVIDIA Isaac Sim Replicator Domain Randomization Script Generator
for DeccanHeights_Sim (West Hyderabad 20-Acre High-Rise Society).

Generates:
  1. 3 New Multi-Robot Fleet URDFs in exports/robot/:
       - exports/robot/cleanbot_4w.urdf   (4WS Autonomous Floor Scrubber)
       - exports/robot/wastebot_hd.urdf   (Heavy-Duty B1 240L Bin Hauler, Diff-Drive + Hydraulic Clamp)
       - exports/robot/guardbot_cam.urdf  (4WS Tall 1.25m Security Patrol + 360 PTZ Dome + Dual Floodlights)
  2. Living Dynamic Gazebo Harmonic SDF 1.9 World:
       - exports/gazebo/deccan_heights_living_actors.sdf
         (Full 20-acre Ground/B1/F12 + 512px HD PBR textures + 24 scripted looping <actor> entities + dynamic chaos props)
  3. NVIDIA Isaac Sim Replicator Domain Randomization Script:
       - exports/isaac_usd/deccan_heights_replicator.py
         (20-100k lux Hyderabad lighting, 0.03-0.85 wet granite roughness, random SUV/scooter/tent/tanker placement, 10,000+ RTX RGB/Depth/Semantic frames)

Zero third-party dependencies — Python 3.12 standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import textwrap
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
    society = json.loads((CONFIG_DIR / "society_master_spec.json").read_text(encoding="utf-8"))
    assets = json.loads((CONFIG_DIR / "asset_catalog.json").read_text(encoding="utf-8"))
    hydbot = json.loads((CONFIG_DIR / "hydbot_4w_spec.json").read_text(encoding="utf-8"))
    return society, assets, hydbot


# =============================================================================
# 1. MULTI-ROBOT URDF BUILDERS (CLEANBOT-4W, WASTEBOT-HD, GUARDBOT-CAM)
# =============================================================================
def _add_inertial(link: ET.Element, mass: float, sx: float, sy: float, sz: float, cg_z: float = 0.0) -> None:
    iner = ET.SubElement(link, "inertial")
    ET.SubElement(iner, "origin", xyz=f"0 0 {round(cg_z, 4)}", rpy="0 0 0")
    ET.SubElement(iner, "mass", value=str(round(mass, 3)))
    ixx = round((mass / 12.0) * (sy * sy + sz * sz), 5)
    iyy = round((mass / 12.0) * (sx * sx + sz * sz), 5)
    izz = round((mass / 12.0) * (sx * sx + sy * sy), 5)
    ET.SubElement(iner, "inertia", ixx=str(ixx), ixy="0", ixz="0", iyy=str(iyy), iyz="0", izz=str(izz))


def _add_urdf_camera(
    urdf: ET.Element,
    robot_ns: str,
    parent_link: str,
    cam_id: str,
    xyz: tuple[float, float, float],
    rpy_deg: tuple[float, float, float],
    hfov_deg: float = 110.0,
    res: tuple[int, int] = (1280, 720),
    fps: int = 30,
    far_m: float = 65.0,
) -> None:
    clink = ET.SubElement(urdf, "link", name=f"{cam_id}_link")
    cvis = ET.SubElement(clink, "visual")
    cg = ET.SubElement(cvis, "geometry")
    ET.SubElement(cg, "box", size="0.03 0.04 0.03")
    cm = ET.SubElement(cvis, "material", name="camera_lens")
    ET.SubElement(cm, "color", rgba="0.06 0.09 0.14 1.0")

    cj = ET.SubElement(urdf, "joint", name=f"{cam_id}_joint", type="fixed")
    ET.SubElement(cj, "parent", link=parent_link)
    ET.SubElement(cj, "child", link=f"{cam_id}_link")
    r, p, y = [round(math.radians(a), 4) for a in rpy_deg]
    ET.SubElement(cj, "origin", xyz=f"{xyz[0]} {xyz[1]} {xyz[2]}", rpy=f"{r} {p} {y}")

    gz = ET.SubElement(urdf, "gazebo", reference=f"{cam_id}_link")
    sens = ET.SubElement(gz, "sensor", name=cam_id, type="camera")
    ET.SubElement(sens, "always_on").text = "1"
    ET.SubElement(sens, "update_rate").text = str(fps)
    ET.SubElement(sens, "topic").text = f"/{robot_ns}/{cam_id}/image_raw"
    cam_el = ET.SubElement(sens, "camera")
    ET.SubElement(cam_el, "horizontal_fov").text = str(round(math.radians(hfov_deg), 4))
    img = ET.SubElement(cam_el, "image")
    ET.SubElement(img, "width").text = str(res[0])
    ET.SubElement(img, "height").text = str(res[1])
    ET.SubElement(img, "format").text = "R8G8B8"
    clip = ET.SubElement(cam_el, "clip")
    ET.SubElement(clip, "near").text = "0.06"
    ET.SubElement(clip, "far").text = str(far_m)


def _add_urdf_ultrasonics(
    urdf: ET.Element,
    robot_ns: str,
    mounts: list[tuple[int, float, float, float, float]],
    range_min: float = 0.05,
    range_max: float = 2.50,
) -> None:
    for uid, ux, uy, uz, uyaw in mounts:
        uname = f"ultrasonic_{uid}"
        ET.SubElement(urdf, "link", name=f"{uname}_link")
        uj = ET.SubElement(urdf, "joint", name=f"{uname}_joint", type="fixed")
        ET.SubElement(uj, "parent", link="base_link")
        ET.SubElement(uj, "child", link=f"{uname}_link")
        ET.SubElement(uj, "origin", xyz=f"{ux} {uy} {uz}", rpy=f"0 0 {round(uyaw, 4)}")

        ugz = ET.SubElement(urdf, "gazebo", reference=f"{uname}_link")
        usens = ET.SubElement(ugz, "sensor", name=uname, type="gpu_lidar")
        ET.SubElement(usens, "always_on").text = "1"
        ET.SubElement(usens, "update_rate").text = "20"
        ET.SubElement(usens, "topic").text = f"/{robot_ns}/{uname}/range"
        lidar = ET.SubElement(usens, "lidar")
        scan = ET.SubElement(lidar, "scan")
        horiz = ET.SubElement(scan, "horizontal")
        ET.SubElement(horiz, "samples").text = "5"
        ET.SubElement(horiz, "min_angle").text = "-0.22"
        ET.SubElement(horiz, "max_angle").text = "0.22"
        rng = ET.SubElement(lidar, "range")
        ET.SubElement(rng, "min").text = f"{range_min:.2f}"
        ET.SubElement(rng, "max").text = f"{range_max:.2f}"


def _add_urdf_imu(urdf: ET.Element, robot_ns: str, z_height: float, rate_hz: int = 200) -> None:
    ET.SubElement(urdf, "link", name="imu_link")
    ij = ET.SubElement(urdf, "joint", name="imu_joint", type="fixed")
    ET.SubElement(ij, "parent", link="base_link")
    ET.SubElement(ij, "child", link="imu_link")
    ET.SubElement(ij, "origin", xyz=f"0 0 {z_height}", rpy="0 0 0")

    igz = ET.SubElement(urdf, "gazebo", reference="imu_link")
    isens = ET.SubElement(igz, "sensor", name="imu_sensor", type="imu")
    ET.SubElement(isens, "always_on").text = "1"
    ET.SubElement(isens, "update_rate").text = str(rate_hz)
    ET.SubElement(isens, "topic").text = f"/{robot_ns}/imu/data"


def _add_4ws_wheels(
    urdf: ET.Element,
    hx: float,
    hy: float,
    w_rad: float,
    w_wid: float,
    wheel_mass: float = 2.4,
    tire_rgba: str = "0.42 0.46 0.50 1.0",
) -> None:
    """Attach 4 independent zero-scrub steering + continuous drive wheels referencing hydbot_4w_wheel.obj."""
    # Base hydbot_4w_wheel.obj has radius=0.12m, width(Y)=0.065m
    sx_z = round(w_rad / 0.12, 4)
    sy = round(w_wid / 0.065, 4)
    scale_str = f"{sx_z} {sy} {sx_z}"

    for wname, wx, wy in [("fl", hx, hy), ("fr", hx, -hy), ("rl", -hx, hy), ("rr", -hx, -hy)]:
        steer_link = ET.SubElement(urdf, "link", name=f"steer_{wname}_link")
        _add_inertial(steer_link, 0.9, 0.08, 0.08, 0.10)

        sj = ET.SubElement(urdf, "joint", name=f"steer_{wname}_joint", type="revolute")
        ET.SubElement(sj, "parent", link="base_link")
        ET.SubElement(sj, "child", link=f"steer_{wname}_link")
        ET.SubElement(sj, "origin", xyz=f"{wx} {wy} {w_rad}", rpy="0 0 0")
        ET.SubElement(sj, "axis", xyz="0 0 1")
        ET.SubElement(sj, "limit", lower="-1.5708", upper="1.5708", effort="35.0", velocity="3.2")

        w_link = ET.SubElement(urdf, "link", name=f"wheel_{wname}_link")
        _add_inertial(w_link, wheel_mass, w_rad * 2, w_wid, w_rad * 2)
        wv = ET.SubElement(w_link, "visual")
        ET.SubElement(wv, "origin", xyz="0 0 0", rpy="0 0 0")
        wvg = ET.SubElement(wv, "geometry")
        ET.SubElement(wvg, "mesh", filename="../assets/meshes/hydbot_4w_wheel.obj", scale=scale_str)
        wvm = ET.SubElement(wv, "material", name="non_marking_tpr")
        ET.SubElement(wvm, "color", rgba=tire_rgba)
        wc = ET.SubElement(w_link, "collision")
        ET.SubElement(wc, "origin", xyz="0 0 0", rpy="1.5708 0 0")
        wcg = ET.SubElement(wc, "geometry")
        ET.SubElement(wcg, "cylinder", radius=str(w_rad), length=str(w_wid))

        wj = ET.SubElement(urdf, "joint", name=f"wheel_{wname}_joint", type="continuous")
        ET.SubElement(wj, "parent", link=f"steer_{wname}_link")
        ET.SubElement(wj, "child", link=f"wheel_{wname}_link")
        ET.SubElement(wj, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(wj, "axis", xyz="0 1 0")


def _write_urdf(urdf: ET.Element, filename: str) -> Path:
    out_path = EXPORTS_DIR / "robot" / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(urdf, space="  ")
    ET.ElementTree(urdf).write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def build_cleanbot_4w_urdf() -> Path:
    """Export ROS 2 / Gazebo Harmonic URDF for CleanBot-4W Autonomous Floor Scrubber."""
    urdf = ET.Element("robot", name="cleanbot_4w")
    ET.SubElement(urdf, "link", name="base_footprint")

    base_link = ET.SubElement(urdf, "link", name="base_link")
    _add_inertial(base_link, mass=52.0, sx=0.78, sy=0.64, sz=0.68, cg_z=0.22)

    vis = ET.SubElement(base_link, "visual", name="cleanbot_4w_body_mesh")
    ET.SubElement(vis, "origin", xyz="0 0 0", rpy="0 0 0")
    vg = ET.SubElement(vis, "geometry")
    ET.SubElement(vg, "mesh", filename="../assets/meshes/cleanbot_4w.obj", scale="1 1 1")
    vm = ET.SubElement(vis, "material", name="cleanbot_aqua_white")
    ET.SubElement(vm, "color", rgba="0.93 0.96 0.98 1.0")

    col = ET.SubElement(base_link, "collision", name="body_collision")
    ET.SubElement(col, "origin", xyz="0 0 0.39", rpy="0 0 0")
    cg = ET.SubElement(col, "geometry")
    ET.SubElement(cg, "box", size="0.80 0.66 0.64")

    j_root = ET.SubElement(urdf, "joint", name="base_footprint_joint", type="fixed")
    ET.SubElement(j_root, "parent", link="base_footprint")
    ET.SubElement(j_root, "child", link="base_link")
    ET.SubElement(j_root, "origin", xyz="0 0 0", rpy="0 0 0")

    # 4WS Zero-Scrub Steering & Hub Drive Wheels (prevents streaking on polished lobby granite!)
    _add_4ws_wheels(urdf, hx=0.25, hy=0.26, w_rad=0.10, w_wid=0.06, wheel_mass=2.0)

    # Articulated Twin Rotating Scrub Brushes (continuous Z) + Prismatic Squeegee Lift
    for side, by in [("left", 0.17), ("right", -0.17)]:
        bl = ET.SubElement(urdf, "link", name=f"brush_{side}_link")
        _add_inertial(bl, 1.6, 0.33, 0.33, 0.06)
        bcol = ET.SubElement(bl, "collision")
        ET.SubElement(ET.SubElement(bcol, "geometry"), "cylinder", radius="0.165", length="0.05")
        bj = ET.SubElement(urdf, "joint", name=f"brush_{side}_joint", type="continuous")
        ET.SubElement(bj, "parent", link="base_link")
        ET.SubElement(bj, "child", link=f"brush_{side}_link")
        ET.SubElement(bj, "origin", xyz=f"0.23 {by} 0.045", rpy="0 0 0")
        ET.SubElement(bj, "axis", xyz="0 0 1")

    sq_link = ET.SubElement(urdf, "link", name="squeegee_link")
    _add_inertial(sq_link, 1.8, 0.12, 0.68, 0.07)
    sq_j = ET.SubElement(urdf, "joint", name="squeegee_lift_joint", type="prismatic")
    ET.SubElement(sq_j, "parent", link="base_link")
    ET.SubElement(sq_j, "child", link="squeegee_link")
    ET.SubElement(sq_j, "origin", xyz="-0.47 0 0.04", rpy="0 0 0")
    ET.SubElement(sq_j, "axis", xyz="0 0 1")
    ET.SubElement(sq_j, "limit", lower="-0.02", upper="0.05", effort="40.0", velocity="0.2")

    # Global-Shutter Stereo Front Cameras + Rear Squeegee Check + Floor Stain Inspection Cam
    _add_urdf_camera(urdf, "cleanbot_4w", "base_link", "cam_front_left", (0.39, 0.095, 0.50), (0, 12, 0), 110.0)
    _add_urdf_camera(urdf, "cleanbot_4w", "base_link", "cam_front_right", (0.39, -0.095, 0.50), (0, 12, 0), 110.0)
    _add_urdf_camera(urdf, "cleanbot_4w", "base_link", "cam_rear", (-0.37, 0.0, 0.52), (0, 18, 180), 120.0)
    _add_urdf_camera(urdf, "cleanbot_4w", "base_link", "cam_floor_inspect", (0.36, 0.0, 0.36), (0, 48, 0), 95.0, (640, 480))

    # 8 Perimeter Ultrasonic Sensors (Frameless Glass Lobby Doors + Wet Floor Cones)
    _add_urdf_ultrasonics(
        urdf,
        "cleanbot_4w",
        [
            (0, 0.40, 0.18, 0.18, 0.0),
            (1, 0.40, -0.18, 0.18, 0.0),
            (2, 0.24, 0.32, 0.18, 0.7854),
            (3, 0.24, -0.32, 0.18, -0.7854),
            (4, -0.24, 0.32, 0.18, 2.3562),
            (5, -0.24, -0.32, 0.18, -2.3562),
            (6, -0.40, 0.16, 0.22, 3.1416),
            (7, -0.40, -0.16, 0.22, 3.1416),
        ],
        range_min=0.04,
        range_max=2.50,
    )
    _add_urdf_imu(urdf, "cleanbot_4w", z_height=0.26, rate_hz=200)

    gz = ET.SubElement(urdf, "gazebo")
    odom = ET.SubElement(gz, "plugin", filename="gz-sim-odometry-publisher-system", name="gz::sim::systems::OdometryPublisher")
    ET.SubElement(odom, "odom_frame").text = "odom"
    ET.SubElement(odom, "robot_base_frame").text = "base_footprint"
    ET.SubElement(odom, "odom_topic").text = "/cleanbot_4w/odom"
    ET.SubElement(gz, "plugin", filename="gz-sim-joint-state-publisher-system", name="gz::sim::systems::JointStatePublisher")

    return _write_urdf(urdf, "cleanbot_4w.urdf")


def build_wastebot_hd_urdf() -> Path:
    """Export ROS 2 / Gazebo Harmonic URDF for WasteBot-HD Heavy-Duty B1 240L Bin Hauler."""
    urdf = ET.Element("robot", name="wastebot_hd")
    ET.SubElement(urdf, "link", name="base_footprint")

    base_link = ET.SubElement(urdf, "link", name="base_link")
    _add_inertial(base_link, mass=88.0, sx=1.12, sy=0.76, sz=0.78, cg_z=0.28)

    vis = ET.SubElement(base_link, "visual", name="wastebot_hd_body_mesh")
    ET.SubElement(vis, "origin", xyz="0 0 0", rpy="0 0 0")
    vg = ET.SubElement(vis, "geometry")
    ET.SubElement(vg, "mesh", filename="../assets/meshes/wastebot_hd.obj", scale="1 1 1")
    vm = ET.SubElement(vis, "material", name="wastebot_slate_amber")
    ET.SubElement(vm, "color", rgba="0.94 0.64 0.06 1.0")

    col = ET.SubElement(base_link, "collision", name="body_collision")
    ET.SubElement(col, "origin", xyz="-0.08 0 0.48", rpy="0 0 0")
    cg = ET.SubElement(col, "geometry")
    ET.SubElement(cg, "box", size="1.18 0.78 0.78")

    j_root = ET.SubElement(urdf, "joint", name="base_footprint_joint", type="fixed")
    ET.SubElement(j_root, "parent", link="base_footprint")
    ET.SubElement(j_root, "child", link="base_link")
    ET.SubElement(j_root, "origin", xyz="0 0 0", rpy="0 0 0")

    # Heavy-Duty 4-Wheel Skid/Diff-Drive Drivetrain (R=0.16m industrial solid tires)
    w_rad, w_wid = 0.16, 0.09
    hx, hy = 0.33, 0.34
    scale_str = f"{round(w_rad / 0.12, 4)} {round(w_wid / 0.065, 4)} {round(w_rad / 0.12, 4)}"
    for wname, wx, wy in [("fl", hx, hy), ("fr", hx, -hy), ("rl", -hx, hy), ("rr", -hx, -hy)]:
        w_link = ET.SubElement(urdf, "link", name=f"wheel_{wname}_link")
        _add_inertial(w_link, 4.8, w_rad * 2, w_wid, w_rad * 2)
        wv = ET.SubElement(w_link, "visual")
        ET.SubElement(wv, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(ET.SubElement(wv, "geometry"), "mesh", filename="../assets/meshes/hydbot_4w_wheel.obj", scale=scale_str)
        ET.SubElement(ET.SubElement(wv, "material", name="heavy_industrial_rubber"), "color", rgba="0.16 0.17 0.19 1.0")
        wc = ET.SubElement(w_link, "collision")
        ET.SubElement(wc, "origin", xyz="0 0 0", rpy="1.5708 0 0")
        ET.SubElement(ET.SubElement(wc, "geometry"), "cylinder", radius=str(w_rad), length=str(w_wid))

        wj = ET.SubElement(urdf, "joint", name=f"wheel_{wname}_joint", type="continuous")
        ET.SubElement(wj, "parent", link="base_link")
        ET.SubElement(wj, "child", link=f"wheel_{wname}_link")
        ET.SubElement(wj, "origin", xyz=f"{wx} {wy} {w_rad}", rpy="0 0 0")
        ET.SubElement(wj, "axis", xyz="0 1 0")

    # Rear Hydraulic 240L Garbage Bin Lift & Dual Clamp Actuator Joints
    lift_link = ET.SubElement(urdf, "link", name="bin_lift_carriage_link")
    _add_inertial(lift_link, 12.0, 0.14, 0.62, 0.22)
    lj = ET.SubElement(urdf, "joint", name="bin_lift_joint", type="prismatic")
    ET.SubElement(lj, "parent", link="base_link")
    ET.SubElement(lj, "child", link="bin_lift_carriage_link")
    ET.SubElement(lj, "origin", xyz="-0.36 0 0.48", rpy="0 0 0")
    ET.SubElement(lj, "axis", xyz="0 0 1")
    ET.SubElement(lj, "limit", lower="0.0", upper="0.35", effort="650.0", velocity="0.25")

    for side, cy, axis_y in [("left", 0.28, -1), ("right", -0.28, 1)]:
        cl = ET.SubElement(urdf, "link", name=f"bin_clamp_{side}_link")
        _add_inertial(cl, 3.8, 0.38, 0.08, 0.12)
        ccol = ET.SubElement(cl, "collision")
        ET.SubElement(ET.SubElement(ccol, "geometry"), "box", size="0.36 0.07 0.11")
        cj = ET.SubElement(urdf, "joint", name=f"bin_clamp_{side}_joint", type="prismatic")
        ET.SubElement(cj, "parent", link="bin_lift_carriage_link")
        ET.SubElement(cj, "child", link=f"bin_clamp_{side}_link")
        ET.SubElement(cj, "origin", xyz=f"-0.20 {cy} 0", rpy="0 0 0")
        ET.SubElement(cj, "axis", xyz=f"0 {axis_y} 0")
        ET.SubElement(cj, "limit", lower="0.0", upper="0.16", effort="400.0", velocity="0.30")

    # Global-Shutter Stereo Front + Rear Bin-Docking + Wide B1 Side Clearance Cameras
    _add_urdf_camera(urdf, "wastebot_hd", "base_link", "cam_front_left", (0.49, 0.085, 0.58), (0, 8, 0), 110.0)
    _add_urdf_camera(urdf, "wastebot_hd", "base_link", "cam_front_right", (0.49, -0.085, 0.58), (0, 8, 0), 110.0)
    _add_urdf_camera(urdf, "wastebot_hd", "base_link", "cam_rear_dock", (-0.37, 0.0, 0.84), (0, 24, 180), 125.0)
    _add_urdf_camera(urdf, "wastebot_hd", "base_link", "cam_left_wide", (0.12, 0.34, 0.60), (0, 14, 90), 140.0)
    _add_urdf_camera(urdf, "wastebot_hd", "base_link", "cam_right_wide", (0.12, -0.34, 0.60), (0, 14, -90), 140.0)

    # 8 Heavy-Duty Ultrasonic Range Sensors (B1 Pillars, Parked SUVs & Bin Dock)
    _add_urdf_ultrasonics(
        urdf,
        "wastebot_hd",
        [
            (0, 0.56, 0.22, 0.24, 0.0),
            (1, 0.56, -0.22, 0.24, 0.0),
            (2, 0.34, 0.39, 0.24, 0.7854),
            (3, 0.34, -0.39, 0.24, -0.7854),
            (4, -0.32, 0.39, 0.24, 2.3562),
            (5, -0.32, -0.39, 0.24, -2.3562),
            (6, -0.42, 0.22, 0.28, 3.1416),
            (7, -0.42, -0.22, 0.28, 3.1416),
        ],
        range_min=0.05,
        range_max=3.00,
    )
    _add_urdf_imu(urdf, "wastebot_hd", z_height=0.34, rate_hz=200)

    # Gazebo Harmonic Diff-Drive + Odometry + Joint State Plugins
    gz = ET.SubElement(urdf, "gazebo")
    dd = ET.SubElement(gz, "plugin", filename="gz-sim-diff-drive-system", name="gz::sim::systems::DiffDrive")
    ET.SubElement(dd, "left_joint").text = "wheel_fl_joint"
    ET.SubElement(dd, "left_joint").text = "wheel_rl_joint"
    ET.SubElement(dd, "right_joint").text = "wheel_fr_joint"
    ET.SubElement(dd, "right_joint").text = "wheel_rr_joint"
    ET.SubElement(dd, "wheel_separation").text = str(round(hy * 2.0, 3))
    ET.SubElement(dd, "wheel_radius").text = str(w_rad)
    ET.SubElement(dd, "max_linear_acceleration").text = "1.2"
    ET.SubElement(dd, "topic").text = "/wastebot_hd/cmd_vel"
    ET.SubElement(dd, "odom_topic").text = "/wastebot_hd/diff_odom"

    odom = ET.SubElement(gz, "plugin", filename="gz-sim-odometry-publisher-system", name="gz::sim::systems::OdometryPublisher")
    ET.SubElement(odom, "odom_frame").text = "odom"
    ET.SubElement(odom, "robot_base_frame").text = "base_footprint"
    ET.SubElement(odom, "odom_topic").text = "/wastebot_hd/odom"
    ET.SubElement(gz, "plugin", filename="gz-sim-joint-state-publisher-system", name="gz::sim::systems::JointStatePublisher")

    return _write_urdf(urdf, "wastebot_hd.urdf")


def build_guardbot_cam_urdf() -> Path:
    """Export ROS 2 / Gazebo Harmonic URDF for GuardBot-Cam 1.25m Tall Security Patrol Robot."""
    urdf = ET.Element("robot", name="guardbot_cam")
    ET.SubElement(urdf, "link", name="base_footprint")

    base_link = ET.SubElement(urdf, "link", name="base_link")
    _add_inertial(base_link, mass=46.0, sx=0.68, sy=0.56, sz=1.17, cg_z=0.34)

    vis = ET.SubElement(base_link, "visual", name="guardbot_cam_body_mesh")
    ET.SubElement(vis, "origin", xyz="0 0 0", rpy="0 0 0")
    vg = ET.SubElement(vis, "geometry")
    ET.SubElement(vg, "mesh", filename="../assets/meshes/guardbot_cam.obj", scale="1 1 1")
    vm = ET.SubElement(vis, "material", name="guardbot_armor_navy")
    ET.SubElement(vm, "color", rgba="0.10 0.16 0.26 1.0")

    col = ET.SubElement(base_link, "collision", name="body_collision")
    ET.SubElement(col, "origin", xyz="0 0 0.665", rpy="0 0 0")
    cg = ET.SubElement(col, "geometry")
    ET.SubElement(cg, "box", size="0.68 0.56 1.17")

    j_root = ET.SubElement(urdf, "joint", name="base_footprint_joint", type="fixed")
    ET.SubElement(j_root, "parent", link="base_footprint")
    ET.SubElement(j_root, "child", link="base_link")
    ET.SubElement(j_root, "origin", xyz="0 0 0", rpy="0 0 0")

    # 4WS All-Terrain Security Patrol Drivetrain (R=0.14m outdoor paver/speed-breaker tires)
    _add_4ws_wheels(urdf, hx=0.24, hy=0.23, w_rad=0.14, w_wid=0.075, wheel_mass=2.8, tire_rgba="0.18 0.20 0.22 1.0")

    # Motorized 360° PTZ Camera Turret (Continuous Pan Z + Revolute Tilt Y at z=1.14m)
    pan_link = ET.SubElement(urdf, "link", name="ptz_pan_link")
    _add_inertial(pan_link, 1.4, 0.24, 0.24, 0.08)
    pj = ET.SubElement(urdf, "joint", name="ptz_pan_joint", type="continuous")
    ET.SubElement(pj, "parent", link="base_link")
    ET.SubElement(pj, "child", link="ptz_pan_link")
    ET.SubElement(pj, "origin", xyz="0 0 1.12", rpy="0 0 0")
    ET.SubElement(pj, "axis", xyz="0 0 1")

    tilt_link = ET.SubElement(urdf, "link", name="ptz_tilt_link")
    _add_inertial(tilt_link, 0.9, 0.16, 0.16, 0.12)
    tj = ET.SubElement(urdf, "joint", name="ptz_tilt_joint", type="revolute")
    ET.SubElement(tj, "parent", link="ptz_pan_link")
    ET.SubElement(tj, "child", link="ptz_tilt_link")
    ET.SubElement(tj, "origin", xyz="0 0 0.06", rpy="0 0 0")
    ET.SubElement(tj, "axis", xyz="0 1 0")
    ET.SubElement(tj, "limit", lower="-0.5236", upper="1.0472", effort="10.0", velocity="2.5")

    # Top 360° PTZ Global-Shutter Telephoto + Night IR Cameras on PTZ Turret
    _add_urdf_camera(urdf, "guardbot_cam", "ptz_tilt_link", "cam_ptz_360", (0.08, 0.0, 0.0), (0, 0, 0), 65.0, (1920, 1080), 30, 120.0)
    _add_urdf_camera(urdf, "guardbot_cam", "ptz_tilt_link", "cam_ptz_night_ir", (0.08, 0.03, -0.02), (0, 0, 0), 90.0, (1280, 720), 30, 80.0)

    # 4 Fixed 360° Perimeter Global-Shutter Navigation Cameras on Mast Collar
    _add_urdf_camera(urdf, "guardbot_cam", "base_link", "cam_front", (0.17, 0.0, 0.96), (0, 10, 0), 120.0)
    _add_urdf_camera(urdf, "guardbot_cam", "base_link", "cam_rear", (-0.17, 0.0, 0.96), (0, 10, 180), 120.0)
    _add_urdf_camera(urdf, "guardbot_cam", "base_link", "cam_left", (0.0, 0.17, 0.96), (0, 12, 90), 120.0)
    _add_urdf_camera(urdf, "guardbot_cam", "base_link", "cam_right", (0.0, -0.17, 0.96), (0, 12, -90), 120.0)

    # Dual High-Lumen LED Floodlight Links on Mast Shoulders
    for side, ly in [("left", 0.21), ("right", -0.21)]:
        fl_link = f"led_floodlight_{side}_link"
        ET.SubElement(urdf, "link", name=fl_link)
        flj = ET.SubElement(urdf, "joint", name=f"led_floodlight_{side}_joint", type="fixed")
        ET.SubElement(flj, "parent", link="base_link")
        ET.SubElement(flj, "child", link=fl_link)
        ET.SubElement(flj, "origin", xyz=f"0.11 {ly} 0.92", rpy="0 0.12 0")

    # 8 Perimeter Ultrasonic Safety Sensors (Night Obstacles, Glass Doors, Stray Dogs)
    _add_urdf_ultrasonics(
        urdf,
        "guardbot_cam",
        [
            (0, 0.35, 0.16, 0.22, 0.0),
            (1, 0.35, -0.16, 0.22, 0.0),
            (2, 0.22, 0.29, 0.22, 0.7854),
            (3, 0.22, -0.29, 0.22, -0.7854),
            (4, -0.22, 0.29, 0.22, 2.3562),
            (5, -0.22, -0.29, 0.22, -2.3562),
            (6, -0.35, 0.16, 0.22, 3.1416),
            (7, -0.35, -0.16, 0.22, 3.1416),
        ],
        range_min=0.05,
        range_max=3.50,
    )
    _add_urdf_imu(urdf, "guardbot_cam", z_height=0.38, rate_hz=200)

    gz = ET.SubElement(urdf, "gazebo")
    odom = ET.SubElement(gz, "plugin", filename="gz-sim-odometry-publisher-system", name="gz::sim::systems::OdometryPublisher")
    ET.SubElement(odom, "odom_frame").text = "odom"
    ET.SubElement(odom, "robot_base_frame").text = "base_footprint"
    ET.SubElement(odom, "odom_topic").text = "/guardbot_cam/odom"
    ET.SubElement(gz, "plugin", filename="gz-sim-joint-state-publisher-system", name="gz::sim::systems::JointStatePublisher")

    return _write_urdf(urdf, "guardbot_cam.urdf")


# =============================================================================
# 2. LIVING DYNAMIC GAZEBO HARMONIC SDF 1.9 WORLD (24 LOOPING ACTORS + HD PBR)
# =============================================================================
def _attach_sdf_pbr(
    vis: ET.Element,
    rgba: tuple[float, float, float, float],
    roughness: float,
    metallic: float,
    texture_prefix: str | None = None,
    use_hd_dir: bool = True,
) -> None:
    mat = ET.SubElement(vis, "material")
    ET.SubElement(mat, "ambient").text = rgba_str(rgba)
    ET.SubElement(mat, "diffuse").text = rgba_str(rgba)
    pbr = ET.SubElement(mat, "pbr")
    metal = ET.SubElement(pbr, "metal")
    ET.SubElement(metal, "roughness").text = str(roughness)
    ET.SubElement(metal, "metalness").text = str(metallic)
    if texture_prefix:
        tex_folder = "textures_hd" if use_hd_dir else "textures"
        ET.SubElement(metal, "albedo_map").text = f"../assets/{tex_folder}/{texture_prefix}_albedo.png"
        ET.SubElement(metal, "roughness_map").text = f"../assets/{tex_folder}/{texture_prefix}_roughness.png"
        ET.SubElement(metal, "normal_map").text = f"../assets/{tex_folder}/{texture_prefix}_normal.png"


def _add_sdf_box(
    world: ET.Element,
    name: str,
    pose: tuple[float, float, float, float, float, float],
    size: tuple[float, float, float],
    rgba: tuple[float, float, float, float],
    roughness: float = 0.6,
    metallic: float = 0.0,
    friction: float = 0.8,
    static: bool = True,
    texture_prefix: str | None = None,
    use_hd_dir: bool = True,
) -> None:
    model = ET.SubElement(world, "model", name=name)
    ET.SubElement(model, "static").text = "true" if static else "false"
    ET.SubElement(model, "pose").text = " ".join(str(round(v, 4)) for v in pose)
    link = ET.SubElement(model, "link", name="link")

    col = ET.SubElement(link, "collision", name="collision")
    ET.SubElement(ET.SubElement(ET.SubElement(col, "geometry"), "box"), "size").text = f"{size[0]} {size[1]} {size[2]}"
    ode = ET.SubElement(ET.SubElement(ET.SubElement(col, "surface"), "friction"), "ode")
    ET.SubElement(ode, "mu").text = str(friction)
    ET.SubElement(ode, "mu2").text = str(friction)

    vis = ET.SubElement(link, "visual", name="visual")
    ET.SubElement(ET.SubElement(ET.SubElement(vis, "geometry"), "box"), "size").text = f"{size[0]} {size[1]} {size[2]}"
    _attach_sdf_pbr(vis, rgba, roughness, metallic, texture_prefix=texture_prefix, use_hd_dir=use_hd_dir)


def _add_sdf_mesh(
    world: ET.Element,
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
    use_hd_dir: bool = True,
) -> None:
    model = ET.SubElement(world, "model", name=name)
    ET.SubElement(model, "static").text = "true" if static else "false"
    ET.SubElement(model, "pose").text = " ".join(str(round(v, 4)) for v in pose)
    link = ET.SubElement(model, "link", name="link")

    col = ET.SubElement(link, "collision", name="collision")
    if abs(col_z_offset) > 1e-4:
        ET.SubElement(col, "pose").text = f"0 0 {round(col_z_offset, 4)} 0 0 0"
    ET.SubElement(ET.SubElement(ET.SubElement(col, "geometry"), "box"), "size").text = f"{col_size[0]} {col_size[1]} {col_size[2]}"
    ode = ET.SubElement(ET.SubElement(ET.SubElement(col, "surface"), "friction"), "ode")
    ET.SubElement(ode, "mu").text = str(friction)
    ET.SubElement(ode, "mu2").text = str(friction)

    vis = ET.SubElement(link, "visual", name="visual")
    vmesh = ET.SubElement(ET.SubElement(vis, "geometry"), "mesh")
    ET.SubElement(vmesh, "uri").text = f"../assets/meshes/{mesh_file}"
    ET.SubElement(vmesh, "scale").text = f"{mesh_scale[0]} {mesh_scale[1]} {mesh_scale[2]}"
    _attach_sdf_pbr(vis, rgba, roughness, metallic, texture_prefix=texture_prefix, use_hd_dir=use_hd_dir)


def _add_sdf_actor(
    world: ET.Element,
    name: str,
    mesh_file: str,
    waypoints_xyz: list[tuple[float, float, float]],
    speed_mps: float,
    rgba: tuple[float, float, float, float],
    traj_type: str = "walk",
    delay_start: float = 0.0,
    roughness: float = 0.78,
    metallic: float = 0.0,
) -> None:
    """Create a valid SDF 1.9 looping scripted <actor> with smooth heading-aligned multi-waypoint trajectory."""
    assert len(waypoints_xyz) >= 3, f"Actor {name} needs >=3 waypoints for looping trajectory"
    # Close loop cleanly back to starting waypoint
    loop_pts = list(waypoints_xyz)
    if loop_pts[0] != loop_pts[-1]:
        loop_pts.append(loop_pts[0])

    # Precompute heading yaw & cumulative timestamps
    timed_poses: list[tuple[float, float, float, float, float]] = []
    t_cum = 0.0
    for i, (x, y, z) in enumerate(loop_pts):
        if i < len(loop_pts) - 1:
            nx, ny, _ = loop_pts[i + 1]
            yaw = math.atan2(ny - y, nx - x)
        else:
            # Match initial heading at loop wrap
            nx, ny, _ = loop_pts[1]
            yaw = math.atan2(ny - y, nx - x)
        if i > 0:
            px, py, pz = loop_pts[i - 1]
            dist = math.sqrt((x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2)
            t_cum += max(0.5, dist / max(0.25, speed_mps))
        timed_poses.append((round(t_cum, 2), round(x, 3), round(y, 3), round(z, 3), round(yaw, 4)))

    actor = ET.SubElement(world, "actor", name=name)
    _, x0, y0, z0, yaw0 = timed_poses[0]
    ET.SubElement(actor, "pose").text = f"{x0} {y0} {z0} 0 0 {yaw0}"

    link = ET.SubElement(actor, "link", name="actor_link")
    vis = ET.SubElement(link, "visual", name="visual")
    vmesh = ET.SubElement(ET.SubElement(vis, "geometry"), "mesh")
    ET.SubElement(vmesh, "uri").text = f"../assets/meshes/{mesh_file}"
    ET.SubElement(vmesh, "scale").text = "1 1 1"
    _attach_sdf_pbr(vis, rgba, roughness, metallic, texture_prefix=None)

    script = ET.SubElement(actor, "script")
    ET.SubElement(script, "loop").text = "true"
    ET.SubElement(script, "delay_start").text = str(round(delay_start, 2))
    ET.SubElement(script, "auto_start").text = "true"
    traj = ET.SubElement(script, "trajectory", id="0", type=traj_type)
    for t_val, x, y, z, yaw in timed_poses:
        wp = ET.SubElement(traj, "waypoint")
        ET.SubElement(wp, "time").text = str(t_val)
        ET.SubElement(wp, "pose").text = f"{x} {y} {z} 0 0 {yaw}"


def _build_24_living_actors(world: ET.Element, b1_z: float) -> dict[str, int]:
    """Populate exactly 24 scripted Gazebo <actor> entities across DeccanHeights_Sim."""
    counts = {
        "walking_residents": 0,
        "playing_kids": 0,
        "moving_suvs": 0,
        "swiggy_scooters": 0,
        "stray_dogs": 0,
    }

    # A. 12 Walking Residents on Podium Walkways, Lobbies, Central Park & Retail Plaza
    resident_routes: list[tuple[str, list[tuple[float, float, float]], float, str, float]] = [
        ("actor_resident_01", [(58, 76, 0), (88, 86, 0), (116, 76, 0), (116, 94, 0), (58, 94, 0)], 1.25, "#2563eb", 0.0),
        ("actor_resident_02", [(116, 76, 0), (145, 86, 0), (174, 76, 0), (174, 92, 0), (132, 92, 0)], 1.15, "#0f766e", 0.8),
        ("actor_resident_03", [(174, 76, 0), (206, 86, 0), (232, 76, 0), (232, 92, 0), (190, 92, 0)], 1.30, "#7c3aed", 1.5),
        ("actor_resident_04", [(58, 198, 0), (88, 186, 0), (116, 198, 0), (116, 182, 0), (58, 182, 0)], 1.10, "#b45309", 0.4),
        ("actor_resident_05", [(116, 198, 0), (145, 186, 0), (174, 198, 0), (174, 180, 0), (128, 180, 0)], 1.20, "#be123c", 2.0),
        ("actor_resident_06", [(174, 198, 0), (206, 186, 0), (232, 198, 0), (232, 180, 0), (188, 180, 0)], 1.35, "#1e293b", 1.1),
        # Morning/evening walkers circling Central Park loop
        ("actor_resident_07", [(112, 104, 0), (192, 104, 0), (192, 174, 0), (112, 174, 0)], 1.40, "#0284c7", 0.0),
        ("actor_resident_08", [(192, 174, 0), (112, 174, 0), (112, 104, 0), (192, 104, 0)], 1.35, "#15803d", 2.5),
        # Clubhouse & Swimming Pool promenade
        ("actor_resident_09", [(78, 114, 0), (108, 114, 0), (108, 164, 0), (78, 164, 0)], 1.15, "#9333ea", 0.6),
        # Service Gate lockers & Retail Supermarket shoppers
        ("actor_resident_10", [(186, 16, 0), (210, 26, 0), (236, 28, 0), (222, 12, 0)], 1.22, "#c2410c", 1.0),
        ("actor_resident_11", [(248, 32, 0), (232, 74, 0), (202, 42, 0), (224, 30, 0)], 1.18, "#334155", 1.8),
        # North-South Central Podium Spine commuter
        ("actor_resident_12", [(145, 76, 0), (145, 104, 0), (108, 138, 0), (145, 176, 0), (145, 196, 0), (196, 138, 0)], 1.28, "#0369a1", 0.3),
    ]
    for name, wps, spd, col_hex, delay in resident_routes:
        _add_sdf_actor(world, name, "resident_pedestrian.obj", wps, spd, hex_to_rgba(col_hex), "walk", delay)
        counts["walking_residents"] += 1

    # B. 4 Playing Kids darting near Kids Play Zone (220, 118) & Central Park (152, 138)
    kid_routes: list[tuple[str, list[tuple[float, float, float]], float, str, float]] = [
        ("actor_child_01", [(210, 110, 0), (228, 112, 0), (224, 126, 0), (212, 122, 0), (218, 116, 0)], 1.85, "#f97316", 0.0),
        ("actor_child_02", [(230, 125, 0), (214, 128, 0), (208, 116, 0), (226, 108, 0), (232, 118, 0)], 2.05, "#ec4899", 0.5),
        ("actor_child_03", [(184, 124, 0), (202, 118, 0), (198, 138, 0), (186, 146, 0), (178, 132, 0)], 1.75, "#22c55e", 1.2),
        ("actor_child_04", [(160, 114, 0), (176, 110, 0), (182, 128, 0), (166, 134, 0), (154, 124, 0)], 1.90, "#eab308", 0.9),
    ]
    for name, wps, spd, col_hex, delay in kid_routes:
        _add_sdf_actor(world, name, "playing_child.obj", wps, spd, hex_to_rgba(col_hex), "run", delay)
        counts["playing_kids"] += 1

    # C. 4 Moving Indian SUVs (2 on 6.5m Perimeter Ring Driveway + 2 in Basement B1 Orthogonal Aisles)
    suv_routes: list[tuple[str, list[tuple[float, float, float]], float, str, float]] = [
        # Perimeter Ring Clockwise & Counter-Clockwise
        (
            "actor_suv_perimeter_01",
            [(92, 14, 0), (274, 18, 0), (274, 138, 0), (274, 264, 0), (145, 264, 0), (16, 264, 0), (16, 138, 0), (16, 18, 0)],
            4.8,
            "#f8fafc",
            0.0,
        ),
        (
            "actor_suv_perimeter_02",
            [(274, 264, 0), (274, 138, 0), (274, 18, 0), (145, 16, 0), (16, 18, 0), (16, 138, 0), (16, 264, 0), (145, 264, 0)],
            4.4,
            "#1e293b",
            4.0,
        ),
        # Basement B1 Orthogonal Drive Aisles (Z = -3.6m, navigating central cross aisles & lift bays!)
        (
            "actor_suv_b1_01",
            [(268, 86, b1_z), (268, 140, b1_z), (145, 140, b1_z), (145, 58, b1_z), (145, 140, b1_z), (22, 140, b1_z), (22, 196, b1_z), (22, 140, b1_z), (145, 140, b1_z), (268, 140, b1_z)],
            3.6,
            "#991b1b",
            1.0,
        ),
        (
            "actor_suv_b1_02",
            [(145, 218, b1_z), (145, 140, b1_z), (22, 140, b1_z), (22, 60, b1_z), (145, 60, b1_z), (145, 140, b1_z), (266, 140, b1_z), (266, 218, b1_z)],
            3.4,
            "#64748b",
            3.0,
        ),
    ]
    for name, wps, spd, col_hex, delay in suv_routes:
        _add_sdf_actor(world, name, "indian_suv.obj", wps, spd, hex_to_rgba(col_hex), "drive", delay, roughness=0.22, metallic=0.72)
        counts["moving_suvs"] += 1

    # D. 2 Swiggy Delivery Scooters zipping around Service Gate, Smart Lockers & Retail Hub
    swiggy_routes: list[tuple[str, list[tuple[float, float, float]], float, str, float]] = [
        (
            "actor_swiggy_scooter_01",
            [(198, 5, 0), (198, 16, 0), (188, 17, 0), (206, 20, 0), (236, 16, 0), (218, 10, 0)],
            4.5,
            "#fc8019",
            0.0,
        ),
        (
            "actor_swiggy_scooter_02",
            [(195, 6, 0), (195, 22, 0), (176, 22, 0), (186, 16, 0), (202, 14, 0), (202, 6, 0)],
            4.2,
            "#fb923c",
            2.2,
        ),
    ]
    for name, wps, spd, col_hex, delay in swiggy_routes:
        _add_sdf_actor(world, name, "parked_scooter.obj", wps, spd, hex_to_rgba(col_hex), "ride", delay, roughness=0.30, metallic=0.50)
        counts["swiggy_scooters"] += 1

    # E. 2 Stray Dogs roaming near Service Gate / Central Park & West Basement Ramp
    dog_routes: list[tuple[str, list[tuple[float, float, float]], float, str, float]] = [
        ("actor_stray_dog_01", [(184, 24, 0), (196, 32, 0), (208, 28, 0), (198, 42, 0), (180, 36, 0)], 1.45, "#b47d48", 0.5),
        ("actor_stray_dog_02", [(26, 186, 0), (38, 176, 0), (34, 198, 0), (20, 206, 0), (22, 194, 0)], 1.35, "#8c6239", 1.8),
    ]
    for name, wps, spd, col_hex, delay in dog_routes:
        _add_sdf_actor(world, name, "stray_dog.obj", wps, spd, hex_to_rgba(col_hex), "roam", delay, roughness=0.90)
        counts["stray_dogs"] += 1

    return counts


def build_living_actors_sdf(
    society: dict[str, Any], assets: dict[str, Any], seed: int = 42
) -> tuple[Path, dict[str, int]]:
    """Export Living Dynamic Gazebo Harmonic SDF 1.9 World with HD textures, 24 scripted actors & chaos props."""
    rng = random.Random(seed)
    sdf = ET.Element("sdf", version="1.9")
    world = ET.SubElement(sdf, "world", name="DeccanHeights_LivingActors_Sim")

    # Gazebo Harmonic core system plugins
    for filename, pname in [
        ("gz-sim-physics-system", "gz::sim::systems::Physics"),
        ("gz-sim-user-commands-system", "gz::sim::systems::UserCommands"),
        ("gz-sim-scene-broadcaster-system", "gz::sim::systems::SceneBroadcaster"),
        ("gz-sim-sensors-system", "gz::sim::systems::Sensors"),
        ("gz-sim-imu-system", "gz::sim::systems::Imu"),
        ("gz-sim-contact-system", "gz::sim::systems::Contact"),
    ]:
        pl = ET.SubElement(world, "plugin", filename=filename, name=pname)
        if "sensors" in filename:
            ET.SubElement(pl, "render_engine").text = "ogre2"

    # Physics tuned for 4-wheel multi-robot fleet simulation
    physics = ET.SubElement(world, "physics", name="default_physics", type="ode")
    ET.SubElement(physics, "max_step_size").text = "0.004"
    ET.SubElement(physics, "real_time_factor").text = "1.0"

    # Hyderabad midday sun + soft sky ambient fill
    preset = society["lighting_presets"]["hyderabad_noon"]
    sun = ET.SubElement(world, "light", type="directional", name="hyderabad_sun")
    ET.SubElement(sun, "cast_shadows").text = "true"
    elev_rad = math.radians(preset["sun_elevation_deg"])
    ET.SubElement(sun, "direction").text = f"{round(-math.cos(elev_rad), 3)} -0.25 {round(-math.sin(elev_rad), 3)}"
    ET.SubElement(sun, "diffuse").text = "1.0 0.96 0.90 1"
    ET.SubElement(sun, "specular").text = "0.6 0.58 0.54 1"

    site = society["site_m"]
    w, d = site["width_x"], site["depth_y"]
    b1_z = site["basement_z"]
    f12_z = site["floor_12_z"]

    # 1. Ground / Podium Interlocking Paver Deck (512px HD PBR maps)
    paver = assets["surfaces"]["interlocking_paver"]
    _add_sdf_box(
        world,
        "podium_ground_slab",
        (w / 2.0, d / 2.0, -0.15, 0, 0, 0),
        (w, d, 0.30),
        hex_to_rgba(paver["albedo_hex"]),
        roughness=paver["roughness"],
        friction=paver["friction"],
        texture_prefix="interlocking_paver_hd",
        use_hd_dir=True,
    )

    # 2. Continuous Basement B1 Green-Grey Epoxy Slab (512px HD PBR maps)
    epoxy = assets["surfaces"]["basement_epoxy"]
    _add_sdf_box(
        world,
        "basement_b1_slab",
        (w / 2.0, d / 2.0, b1_z - 0.15, 0, 0, 0),
        (260.0, 240.0, 0.30),
        hex_to_rgba(epoxy["albedo_hex"]),
        roughness=epoxy["roughness"],
        friction=epoxy["friction"],
        texture_prefix="basement_epoxy_hd",
        use_hd_dir=True,
    )

    # 3. 8 Modular 30-Floor Towers (new tower_30f_modular.obj + tower_facade_hd) + Monsoon Wet Granite Lobbies + Glass Doors
    granite = assets["surfaces"]["polished_granite_lobby"]
    glass = assets["assets"]["glass_lobby_door"]
    for t in society["towers"]:
        tower_h = t["floors"] * 3.1
        yaw_portico = 0.0 if t["y"] < 140 else math.pi  # Face portico toward central podium!
        _add_sdf_mesh(
            world,
            f"tower_{t['id']}",
            (t["x"], t["y"], 0.0, 0, 0, yaw_portico),
            (t["w"], t["d"], tower_h),
            "tower_30f_modular.obj",
            hex_to_rgba("#d8d3c8"),
            roughness=0.72,
            col_z_offset=tower_h / 2.0,
            texture_prefix="tower_facade_hd",
            use_hd_dir=True,
        )
        lx, ly = t["lobby_xy"]
        _add_sdf_box(
            world,
            f"lobby_granite_{t['id']}",
            (lx, ly, 0.01, 0, 0, 0),
            (12.0, 6.0, 0.02),
            hex_to_rgba(granite["albedo_hex"]),
            roughness=granite["roughness"],
            friction=granite["wet_friction"],
            texture_prefix="monsoon_wet_granite_hd",
            use_hd_dir=True,
        )
        _add_sdf_mesh(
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

    # 4. Clubhouse, Swimming Pool, Central Park, Kids Play Zone, Retail Strip & Smart Lockers
    amen = society["podium_amenities"]
    ch = amen["clubhouse"]
    _add_sdf_box(
        world,
        "clubhouse",
        (ch["x"], ch["y"], ch["height"] / 2.0, 0, 0, 0),
        (ch["w"], ch["d"], ch["height"]),
        hex_to_rgba("#cbd5e1"),
        roughness=0.55,
        texture_prefix="tower_facade_hd",
        use_hd_dir=True,
    )
    pool = amen["swimming_pool"]
    _add_sdf_box(world, "swimming_pool", (pool["x"], pool["y"], 0.02, 0, 0, 0), (pool["w"], pool["d"], 0.04), hex_to_rgba("#0ea5e9", 0.85), roughness=0.05)
    park = amen["central_park"]
    _add_sdf_box(world, "central_park_lawn", (park["x"], park["y"], 0.03, 0, 0, 0), (park["w"], park["d"], 0.06), hex_to_rgba(assets["surfaces"]["landscaped_lawn"]["albedo_hex"]), roughness=0.95)
    kids_z = amen["kids_play_zone"]
    _add_sdf_box(world, "kids_play_zone_mat", (kids_z["x"], kids_z["y"], 0.02, 0, 0, 0), (kids_z["w"], kids_z["d"], 0.04), hex_to_rgba("#d97706"), roughness=0.88)

    retail = society["gates_and_hubs"]["gate_retail_strip"]
    _add_sdf_box(world, "gate_retail_supermarket", (retail["x"], retail["y"], 2.5, 0, 0, 0), (retail["width"], retail["depth"], 5.0), hex_to_rgba("#f1f5f9"), roughness=0.50)
    locker = society["gates_and_hubs"]["gate_smart_lockers"]
    l_spec = assets["assets"]["smart_locker_bank"]
    _add_sdf_mesh(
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

    # 5. Ramps & Speed Breakers
    asphalt = assets["surfaces"]["asphalt_ramp"]
    for ramp in society["ramps"]:
        x1, y1, z1 = ramp["start_xyz"]
        x2, y2, z2 = ramp["end_xyz"]
        dx, dy, dz = x2 - x1, y2 - y1, z2 - z1
        horiz = math.hypot(dx, dy)
        length = math.hypot(horiz, dz)
        pitch = -math.atan2(dz, horiz)
        yaw = math.atan2(dy, dx)
        _add_sdf_box(world, ramp["id"], ((x1 + x2) / 2.0, (y1 + y2) / 2.0, (z1 + z2) / 2.0 - 0.1, 0.0, pitch, yaw), (length, ramp["width"], 0.2), hex_to_rgba(asphalt["albedo_hex"]), roughness=asphalt["roughness"], friction=asphalt["friction"])

    sb_spec = assets["assets"]["speed_breaker"]
    for sb in society["speed_breakers"]:
        _add_sdf_mesh(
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
            use_hd_dir=False,
        )

    # 6. Basement B1 Structural Pillars (HD chevron + stencil texture) & Static Parked B1 SUVs
    b1 = society["basement_b1"]
    p_spec = assets["assets"]["basement_pillar"]
    pd = p_spec["dimensions_m"]
    suv_spec = assets["assets"]["indian_suv"]
    sd = suv_spec["dimensions_m"]
    row_letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    x_min, x_max = b1["x_range"]
    y_min, y_max = b1["y_range"]
    step_x, step_y = b1["column_spacing_x_m"], b1["column_spacing_y_m"]
    row_idx = 0
    y = y_min + 8.0
    while y <= y_max - 8.0:
        col_idx = 1
        x = x_min + 8.0
        while x <= x_max - 8.0:
            if not (abs(x - 145.0) < 6.0 or abs(y - 140.0) < 6.0):
                pid = f"B1-{row_letters[row_idx % len(row_letters)]}{col_idx}"
                _add_sdf_mesh(
                    world,
                    f"pillar_{pid}",
                    (round(x, 2), round(y, 2), b1_z, 0, 0, 0),
                    (pd["width"], pd["length"], pd["height"]),
                    "basement_pillar.obj",
                    hex_to_rgba(p_spec["pbr"]["albedo_hex"]),
                    roughness=p_spec["pbr"]["roughness"],
                    col_z_offset=pd["height"] / 2.0,
                    texture_prefix="basement_pillar_hd",
                    use_hd_dir=True,
                )
                if rng.random() < 0.45 and x + 4.0 < x_max - 8.0:
                    col_hex = rng.choice(suv_spec["pbr"]["palette_hex"])
                    _add_sdf_mesh(
                        world,
                        f"parked_suv_{pid}",
                        (round(x + 3.6, 2), round(y, 2), b1_z, 0, 0, math.radians(rng.uniform(-4.5, 4.5))),
                        (sd["length"], sd["width"], sd["height"]),
                        "indian_suv.obj",
                        hex_to_rgba(col_hex),
                        roughness=suv_spec["pbr"]["roughness"],
                        metallic=suv_spec["pbr"]["metallic"],
                        col_z_offset=sd["height"] / 2.0,
                    )
            x += step_x
            col_idx += 1
        y += step_y
        row_idx += 1

    # 7. Floor 12 Representative Residential Corridor (Z = 38.0m, 512px HD Vitrified Tile) + Clutter
    f12 = society["representative_floor_12"]
    vitr = assets["surfaces"]["vitrified_corridor_tile"]
    _add_sdf_box(
        world,
        "f12_corridor_floor",
        (f12["corridor_length_m"] / 2.0, 0.0, f12_z - 0.1, 0, 0, 0),
        (f12["corridor_length_m"], f12["corridor_width_m"] + 0.4, 0.2),
        hex_to_rgba(vitr["albedo_hex"]),
        roughness=vitr["roughness"],
        friction=vitr["friction"],
        texture_prefix="vitrified_corridor_hd",
        use_hd_dir=True,
    )
    _add_sdf_box(
        world,
        "f12_service_lift_cabin_floor",
        (14.0, -2.1, f12_z - 0.1, 0, 0, 0),
        (f12["service_lift_cabin_m"]["width"], f12["service_lift_cabin_m"]["depth"], 0.2),
        hex_to_rgba("#334155"),
        roughness=0.25,
        metallic=0.6,
    )
    for flat in f12["flats"]:
        side_sign = 1.0 if flat["side"] == "north" else -1.0
        _add_sdf_mesh(
            world,
            f"f12_shoe_rack_{flat['flat']}",
            (round(flat["x"] + 1.1, 2), round(side_sign * (f12["corridor_width_m"] / 2.0 - 0.19), 2), f12_z, 0, 0, 0),
            (0.85, 0.36, 0.95),
            "corridor_shoe_rack.obj",
            hex_to_rgba("#78350f"),
            roughness=0.72,
            col_z_offset=0.475,
        )
        if int(flat["flat"]) % 2 == 0:
            _add_sdf_mesh(
                world,
                f"f12_plant_{flat['flat']}",
                (round(flat["x"] - 1.0, 2), round(side_sign * (f12["corridor_width_m"] / 2.0 - 0.21), 2), f12_z, 0, 0, 0),
                (0.40, 0.40, 0.80),
                "potted_plant.obj",
                hex_to_rgba("#15803d"),
                roughness=0.78,
                col_z_offset=0.40,
            )

    # 8. Dynamic Hyderabad Chaos Models (Water Tankers, Festival Pandals, Boom Gates, Palms, Housekeeping Trolleys!)
    chaos_counts = {
        "water_tanker_truck": 0,
        "festival_tent_pandal": 0,
        "security_boom_gate": 0,
        "palm_tree": 0,
        "housekeeping_trolley": 0,
    }

    # 2x 12,000L Water Tanker Trucks (partial perimeter blockage + service gate delivery fill)
    for idx, (tx, ty, tyaw) in enumerate([(272.5, 118.0, 90.0), (210.0, 24.0, 12.0)], start=1):
        _add_sdf_mesh(
            world,
            f"water_tanker_{idx}",
            (tx, ty, 0.0, 0, 0, math.radians(tyaw)),
            (7.6, 2.45, 2.95),
            "water_tanker_truck.obj",
            hex_to_rgba("#94a3b8"),
            roughness=0.42,
            metallic=0.55,
            col_z_offset=1.475,
        )
        chaos_counts["water_tanker_truck"] += 1

    # 2x Festival/Wedding Pandal Shamiyana Tents (podium blockage chaos!)
    for idx, (fx, fy, fyaw) in enumerate([(92.0, 94.0, 0.0), (174.0, 90.0, 15.0)], start=1):
        _add_sdf_mesh(
            world,
            f"festival_pandal_{idx}",
            (fx, fy, 0.0, 0, 0, math.radians(fyaw)),
            (6.0, 4.0, 3.35),
            "festival_tent_pandal.obj",
            hex_to_rgba("#ea580c"),
            roughness=0.85,
            col_z_offset=1.675,
        )
        chaos_counts["festival_tent_pandal"] += 1

    # 2x Motorized Security Boom Gates (Main Gate & Service Delivery Gate)
    for name, gx, gy, gyaw in [("boom_gate_main", 89.0, 6.0, 0.0), ("boom_gate_service", 195.0, 6.0, 0.0)]:
        _add_sdf_mesh(
            world,
            name,
            (gx, gy, 0.0, 0, 0, math.radians(gyaw)),
            (1.9, 6.0, 2.35),
            "security_boom_gate.obj",
            hex_to_rgba("#e11d48"),
            roughness=0.45,
            metallic=0.35,
            col_z_offset=1.175,
        )
        chaos_counts["security_boom_gate"] += 1

    # 16x Ornamental Palm Trees lining Gate Boulevards, Swimming Pool, Central Park & Tower Plazas
    palm_spots = [
        (82, 14), (102, 14), (186, 8), (210, 8),
        (114, 108), (114, 138), (114, 168), (190, 108), (190, 138), (190, 168),
        (86, 112), (86, 164), (145, 80), (145, 196), (242, 92), (242, 184),
    ]
    for idx, (px, py) in enumerate(palm_spots, start=1):
        _add_sdf_mesh(
            world,
            f"palm_tree_{idx:02d}",
            (float(px), float(py), 0.0, 0, 0, math.radians((idx * 47) % 360)),
            (1.4, 1.4, 7.5),
            "palm_tree.obj",
            hex_to_rgba("#15803d"),
            roughness=0.82,
            col_z_offset=3.75,
        )
        chaos_counts["palm_tree"] += 1

    # 4x Housekeeping/Garbage Trolleys obstructing Tower Lobbies, B1 Lift Corridor & Floor 12
    trolley_spots = [
        ("trolley_t1_lobby", 62.5, 73.2, 0.0, 18.0),
        ("trolley_t5_lobby", 54.0, 202.8, 0.0, -25.0),
        ("trolley_b1_service_lift", 53.0, 58.5, b1_z, 90.0),
        ("trolley_f12_corridor", 16.4, 0.52, f12_z, 0.0),
    ]
    for name, hx, hy, hz, hyaw in trolley_spots:
        _add_sdf_mesh(
            world,
            name,
            (hx, hy, hz, 0, 0, math.radians(hyaw)),
            (1.25, 0.58, 1.02),
            "housekeeping_trolley.obj",
            hex_to_rgba("#16a34a"),
            roughness=0.55,
            metallic=0.25,
            static=False,
            col_z_offset=0.51,
        )
        chaos_counts["housekeeping_trolley"] += 1

    # 9. Populate ALL 24 Scripted Gazebo <actor> Animated Entities!
    actor_counts = _build_24_living_actors(world, b1_z=b1_z)

    out_path = EXPORTS_DIR / "gazebo" / "deccan_heights_living_actors.sdf"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(sdf, space="  ")
    ET.ElementTree(sdf).write(out_path, encoding="utf-8", xml_declaration=True)

    summary = {**actor_counts, **chaos_counts}
    summary["total_actors"] = sum(actor_counts.values())
    summary["total_models"] = len(world.findall("model"))
    summary["total_plugins"] = len(world.findall("plugin"))
    return out_path, summary


# =============================================================================
# 3. NVIDIA ISAAC SIM REPLICATOR DOMAIN RANDOMIZATION SCRIPT GENERATOR
# =============================================================================
def build_isaac_replicator_script() -> Path:
    """Write a production-ready NVIDIA Isaac Sim Replicator (omni.replicator.core) DR pipeline script."""
    script_code = textwrap.dedent(
        '''\
        #!/usr/bin/env python3
        """
        NVIDIA Isaac Sim Replicator — Domain Randomization & Synthetic Dataset Pipeline
        for DeccanHeights_Sim (20-Acre West Hyderabad Gated Community).

        Generates 10,000+ RTX-rendered RGB, Metric Depth, Semantic Segmentation, Instance Segmentation,
        and 2D/3D Bounding Box training frames for camera-first Indian residential robotics
        (HydBot-4W, CleanBot-4W, WasteBot-HD, GuardBot-Cam).

        Domain Randomization Axes:
          1. Hyderabad Solar & Night Patrol Lighting: 20 lux (night) to 100,000 lux (Deccan midday sun),
             low-angle sunset glare (8-18 deg), monsoon overcast, B1 fluorescent flicker, & SUV headlight glare.
          2. Monsoon Wet Granite & Surface PBR Roughness: continuous 0.03 (mirror reflection trap) to 0.85 (dusty dry),
             with dynamic swapping of 512px HD wet granite, paver, epoxy, and vitrified tile textures.
          3. Unstructured Indian Chaos Placement: randomized Indian SUVs, Swiggy/resident scooters,
             festival wedding pandals, 12,000L water tankers, pedestrians, playing kids, stray dogs & trolleys.

        Usage (inside NVIDIA Isaac Sim Python environment):
            ./python.sh exports/isaac_usd/deccan_heights_replicator.py --num-frames 10000 --headless
        """

        from __future__ import annotations

        import argparse
        import json
        import math
        from pathlib import Path
        from typing import Any


        # -------------------------------------------------------------------------
        # Scene & Asset Paths (Resolved Relative to exports/isaac_usd/)
        # -------------------------------------------------------------------------
        SCRIPT_DIR = Path(__file__).resolve().parent
        EXPORTS_DIR = SCRIPT_DIR.parent
        DEFAULT_STAGE_USDA = SCRIPT_DIR / "deccan_heights.usda"
        MESH_DIR = EXPORTS_DIR / "assets" / "meshes"
        TEX_HD_DIR = EXPORTS_DIR / "assets" / "textures_hd"
        DEFAULT_OUT_DIR = EXPORTS_DIR / "synthetic_dataset_rtx_10k"

        # Semantic Taxonomy aligned with config/asset_catalog.json
        SEMANTIC_CLASSES: dict[str, int] = {
            "pillar": 1,
            "car": 2,
            "scooter": 3,
            "speed_breaker": 4,
            "drivable_marking": 5,
            "glass_door": 6,
            "puddle": 7,
            "smart_locker": 8,
            "human_adult": 9,
            "human_child": 10,
            "corridor_clutter": 11,
            "plant": 12,
            "fire_door": 13,
            "caution_cone": 14,
            "water_tanker": 15,
            "festival_pandal": 16,
            "boom_gate": 17,
            "stray_dog": 18,
            "housekeeping_trolley": 19,
            "drivable_paver": 20,
            "basement_epoxy": 21,
            "reflective_granite": 22,
            "vitrified_corridor": 23,
        }

        # Robot Camera Rig Presets (height_m, hfov_deg, pitch_deg, res_wh)
        ROBOT_CAMERA_PRESETS: dict[str, dict[str, Any]] = {
            "hydbot_4w": {"cam_z": 0.88, "focal_length_mm": 12.6, "pitch_deg": -8.0, "res": (1280, 720)},
            "cleanbot_4w": {"cam_z": 0.50, "focal_length_mm": 12.6, "pitch_deg": -12.0, "res": (1280, 720)},
            "wastebot_hd": {"cam_z": 0.58, "focal_length_mm": 12.6, "pitch_deg": -8.0, "res": (1280, 720)},
            "guardbot_cam": {"cam_z": 1.18, "focal_length_mm": 18.0, "pitch_deg": -5.0, "res": (1920, 1080)},
        }

        # Representative West Hyderabad Camera Sampling Zones (min_xyz, max_xyz)
        CAMERA_ZONES: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]] = [
            ("podium_walkways", (42.0, 74.0, 0.0), (246.0, 202.0, 0.0)),
            ("service_gate_hub", (176.0, 8.0, 0.0), (248.0, 34.0, 0.0)),
            ("perimeter_driveway_east", (268.0, 22.0, 0.0), (278.0, 258.0, 0.0)),
            ("basement_b1_aisles", (24.0, 32.0, -3.6), (266.0, 246.0, -3.6)),
            ("hdr_ramp_east_transition", (271.0, 48.0, -3.5), (277.0, 84.0, 0.0)),
            ("floor_12_corridor", (2.0, -0.5, 38.0), (26.0, 0.5, 38.0)),
        ]


        def parse_args() -> argparse.Namespace:
            parser = argparse.ArgumentParser(
                description="Run Isaac Sim Replicator Domain Randomization for DeccanHeights_Sim."
            )
            parser.add_argument("--usd-path", type=Path, default=DEFAULT_STAGE_USDA, help="Path to deccan_heights.usda")
            parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for RTX dataset")
            parser.add_argument("--num-frames", type=int, default=10000, help="Number of randomized frames to render (default: 10000)")
            parser.add_argument("--seed", type=int, default=2026, help="Global Replicator RNG seed")
            parser.add_argument("--robot-preset", choices=list(ROBOT_CAMERA_PRESETS.keys()), default="hydbot_4w")
            parser.add_argument("--width", type=int, default=1280, help="Render width in pixels")
            parser.add_argument("--height", type=int, default=720, help="Render height in pixels")
            parser.add_argument("--rt-subframes", type=int, default=8, help="RTX path-tracing subframes per capture")
            parser.add_argument("--headless", action="store_true", help="Run Isaac Sim in headless cloud/GPU mode")
            return parser.parse_args()


        def _launch_simulation_app(headless: bool) -> Any:
            """Boot NVIDIA Isaac Sim SimulationApp (supports both Isaac Sim 4.5+ and legacy omni.isaac.kit)."""
            config = {
                "headless": headless,
                "renderer": "RayTracedLighting",
                "anti_aliasing": 3,
                "samples_per_pixel_per_frame": 16,
                "denoiser": True,
            }
            try:
                from isaacsim.simulation_app import SimulationApp  # type: ignore[import-not-found]
            except ImportError:
                from omni.isaac.kit import SimulationApp  # type: ignore[import-not-found]
            return SimulationApp(config)


        def _write_dataset_manifest(args: argparse.Namespace) -> Path:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            manifest = {
                "world": "DeccanHeights_Sim",
                "stage_usd": str(args.usd_path),
                "robot_preset": args.robot_preset,
                "num_frames": args.num_frames,
                "resolution": [args.width, args.height],
                "seed": args.seed,
                "domain_randomization": {
                    "lighting_lux_range": [20.0, 100000.0],
                    "sun_elevation_deg_range": [-15.0, 82.0],
                    "color_temp_kelvin_range": [2700, 6800],
                    "wet_granite_roughness_range": [0.03, 0.85],
                    "paver_roughness_range": [0.18, 0.92],
                    "b1_epoxy_roughness_range": [0.12, 0.58],
                    "dynamic_chaos_assets": [
                        "indian_suv.obj",
                        "parked_scooter.obj",
                        "festival_tent_pandal.obj",
                        "water_tanker_truck.obj",
                        "resident_pedestrian.obj",
                        "playing_child.obj",
                        "stray_dog.obj",
                        "housekeeping_trolley.obj",
                    ],
                },
                "outputs": [
                    "rgb",
                    "distance_to_image_plane",
                    "semantic_segmentation",
                    "instance_segmentation",
                    "bounding_box_2d_tight",
                    "bounding_box_3d",
                    "normals",
                ],
                "semantic_classes": SEMANTIC_CLASSES,
            }
            manifest_path = args.output_dir / "replicator_manifest.json"
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            return manifest_path


        def build_replicator_graph(args: argparse.Namespace) -> None:
            """Construct and execute the full omni.replicator.core DR graph."""
            import omni.replicator.core as rep  # type: ignore[import-not-found]
            import omni.usd  # type: ignore[import-not-found]

            rep.set_global_seed(args.seed)

            # 1. Open DeccanHeights_Sim OpenUSD stage
            usd_ctx = omni.usd.get_context()
            if args.usd_path.exists():
                usd_ctx.open_stage(str(args.usd_path))

            with rep.new_layer(name="DeccanHeights_DR_Layer"):
                # -----------------------------------------------------------------
                # 2. Lighting Rig: Hyderabad 20 lux (Night) -> 100,000 lux (Noon)
                # -----------------------------------------------------------------
                hyderabad_sun = rep.create.light(
                    light_type="Distant",
                    intensity=65000.0,
                    temperature=5600.0,
                    angle=1.2,
                    rotation=(-68.0, 15.0, 25.0),
                    name="HyderabadSunDR",
                )
                sky_dome = rep.create.light(
                    light_type="Dome",
                    intensity=1200.0,
                    temperature=6200.0,
                    name="HyderabadSkyDomeDR",
                )
                b1_tube_lights = rep.create.light(
                    light_type="Rect",
                    intensity=160.0,
                    temperature=4200.0,
                    scale=(2.4, 0.35, 1.0),
                    position=rep.distribution.uniform((30.0, 35.0, -0.35), (260.0, 245.0, -0.35)),
                    rotation=(90.0, 0.0, 0.0),
                    count=18,
                    name="BasementTubeLightsDR",
                )
                robot_led_headlight = rep.create.light(
                    light_type="Sphere",
                    intensity=2500.0,
                    temperature=5800.0,
                    scale=0.12,
                    name="RobotHeadlightDR",
                )

                # -----------------------------------------------------------------
                # 3. Dynamic Chaos Asset Pools (SUVs, Scooters, Tents, Water Tankers, Pedestrians)
                # -----------------------------------------------------------------
                def _asset_uri(filename: str) -> str:
                    return str((MESH_DIR / filename).resolve())

                suv_pool = rep.create.from_usd(
                    _asset_uri("indian_suv.obj"),
                    semantics=[("class", "car")],
                    count=8,
                )
                scooter_pool = rep.create.from_usd(
                    _asset_uri("parked_scooter.obj"),
                    semantics=[("class", "scooter")],
                    count=6,
                )
                pandal_pool = rep.create.from_usd(
                    _asset_uri("festival_tent_pandal.obj"),
                    semantics=[("class", "festival_pandal")],
                    count=2,
                )
                tanker_pool = rep.create.from_usd(
                    _asset_uri("water_tanker_truck.obj"),
                    semantics=[("class", "water_tanker")],
                    count=2,
                )
                resident_pool = rep.create.from_usd(
                    _asset_uri("resident_pedestrian.obj"),
                    semantics=[("class", "human_adult")],
                    count=12,
                )
                child_pool = rep.create.from_usd(
                    _asset_uri("playing_child.obj"),
                    semantics=[("class", "human_child")],
                    count=4,
                )
                dog_pool = rep.create.from_usd(
                    _asset_uri("stray_dog.obj"),
                    semantics=[("class", "stray_dog")],
                    count=3,
                )
                trolley_pool = rep.create.from_usd(
                    _asset_uri("housekeeping_trolley.obj"),
                    semantics=[("class", "housekeeping_trolley")],
                    count=4,
                )

                # -----------------------------------------------------------------
                # 4. Randomizer Registrations
                # -----------------------------------------------------------------
                @rep.randomizer.register
                def randomize_hyderabad_lighting() -> Any:
                    # Continuous log-like envelope across 20 lux (night patrol) .. 100,000 lux (harsh Deccan noon)
                    with hyderabad_sun:
                        rep.modify.attribute(
                            "inputs:intensity",
                            rep.distribution.choice(
                                [
                                    rep.distribution.uniform(20.0, 350.0),        # Night patrol
                                    rep.distribution.uniform(6000.0, 22000.0),    # Monsoon overcast
                                    rep.distribution.uniform(18000.0, 38000.0),   # Low-angle sunset glare
                                    rep.distribution.uniform(65000.0, 100000.0),  # Harsh Hyderabad noon
                                ],
                                weights=[0.20, 0.25, 0.25, 0.30],
                            ),
                        )
                        rep.modify.attribute("inputs:colorTemperature", rep.distribution.uniform(2700.0, 6800.0))
                        rep.modify.attribute("inputs:angle", rep.distribution.uniform(0.4, 6.5))
                        rep.modify.pose(
                            rotation=rep.distribution.uniform((-82.0, -35.0, 0.0), (-8.0, 35.0, 360.0))
                        )
                    with sky_dome:
                        rep.modify.attribute("inputs:intensity", rep.distribution.uniform(25.0, 3200.0))
                        rep.modify.attribute("inputs:colorTemperature", rep.distribution.uniform(3200.0, 7200.0))
                    with b1_tube_lights:
                        rep.modify.attribute("inputs:intensity", rep.distribution.uniform(80.0, 240.0))
                    with robot_led_headlight:
                        rep.modify.attribute("inputs:intensity", rep.distribution.choice([0.0, 1800.0, 3600.0]))
                    return hyderabad_sun.node

                @rep.randomizer.register
                def randomize_wet_granite_and_surfaces() -> Any:
                    # Wet granite roughness sweep: 0.03 (mirror monsoon reflection trap) -> 0.85 (dry dusty stone)
                    granite_shaders = rep.get.prims(path_pattern="/World/Looks/GraniteLobbyMat/Shader")
                    with granite_shaders:
                        rep.modify.attribute("inputs:roughness", rep.distribution.uniform(0.03, 0.85))
                        rep.modify.attribute("inputs:metallic", rep.distribution.uniform(0.02, 0.22))

                    granite_tex = rep.get.prims(path_pattern="/World/Looks/GraniteLobbyMat/AlbedoTex")
                    with granite_tex:
                        rep.modify.attribute(
                            "inputs:file",
                            rep.distribution.choice(
                                [
                                    str((TEX_HD_DIR / "monsoon_wet_granite_hd_albedo.png").resolve()),
                                    str((EXPORTS_DIR / "assets" / "textures" / "polished_granite_albedo.png").resolve()),
                                ]
                            ),
                        )

                    paver_shaders = rep.get.prims(path_pattern="/World/Looks/PaverMat/Shader")
                    with paver_shaders:
                        rep.modify.attribute("inputs:roughness", rep.distribution.uniform(0.18, 0.92))

                    epoxy_shaders = rep.get.prims(path_pattern="/World/Looks/EpoxyMat/Shader")
                    with epoxy_shaders:
                        rep.modify.attribute("inputs:roughness", rep.distribution.uniform(0.12, 0.58))

                    vitrified_shaders = rep.get.prims(path_pattern="/World/Looks/VitrifiedTileMat/Shader")
                    with vitrified_shaders:
                        rep.modify.attribute("inputs:roughness", rep.distribution.uniform(0.05, 0.35))

                    puddles = rep.get.prims(path_pattern="/World/WaterPuddles/.*")
                    with puddles:
                        rep.modify.visibility(rep.distribution.choice([True, False], weights=[0.65, 0.35]))
                        rep.modify.pose(
                            scale=rep.distribution.uniform((1.4, 1.0, 0.015), (4.8, 3.6, 0.015))
                        )
                    return granite_shaders.node

                @rep.randomizer.register
                def randomize_dynamic_chaos() -> Any:
                    # SUVs on perimeter driveway & Basement B1 drive aisles
                    with suv_pool:
                        rep.modify.pose(
                            position=rep.distribution.choice(
                                [
                                    rep.distribution.uniform((14.0, 14.0, 0.0), (276.0, 24.0, 0.0)),
                                    rep.distribution.uniform((270.0, 26.0, 0.0), (278.0, 260.0, 0.0)),
                                    rep.distribution.uniform((24.0, 32.0, -3.6), (264.0, 246.0, -3.6)),
                                ]
                            ),
                            rotation=rep.distribution.uniform((0.0, 0.0, 0.0), (0.0, 0.0, 360.0)),
                        )
                        rep.randomizer.color(
                            colors=rep.distribution.choice(
                                [
                                    (0.95, 0.97, 0.99),
                                    (0.12, 0.16, 0.23),
                                    (0.39, 0.45, 0.55),
                                    (0.60, 0.11, 0.11),
                                    (0.11, 0.30, 0.84),
                                ]
                            )
                        )

                    # Swiggy / resident two-wheeler scooters encroaching at Service Gate & curbs
                    with scooter_pool:
                        rep.modify.pose(
                            position=rep.distribution.uniform((178.0, 10.0, 0.0), (242.0, 28.0, 0.0)),
                            rotation=rep.distribution.uniform((0.0, 0.0, 0.0), (0.0, 0.0, 360.0)),
                        )

                    # Festival / wedding shamiyana pandals blocking podium plazas
                    with pandal_pool:
                        rep.modify.visibility(rep.distribution.choice([True, False], weights=[0.55, 0.45]))
                        rep.modify.pose(
                            position=rep.distribution.uniform((80.0, 82.0, 0.0), (204.0, 192.0, 0.0)),
                            rotation=rep.distribution.uniform((0.0, 0.0, -25.0), (0.0, 0.0, 25.0)),
                        )

                    # 12,000L Hyderabad Private Water Tankers partially blocking perimeter / service gate
                    with tanker_pool:
                        rep.modify.visibility(rep.distribution.choice([True, False], weights=[0.70, 0.30]))
                        rep.modify.pose(
                            position=rep.distribution.choice(
                                [
                                    rep.distribution.uniform((268.0, 85.0, 0.0), (276.0, 185.0, 0.0)),
                                    rep.distribution.uniform((190.0, 14.0, 0.0), (228.0, 26.0, 0.0)),
                                ]
                            ),
                            rotation=rep.distribution.choice([(0.0, 0.0, 0.0), (0.0, 0.0, 90.0), (0.0, 0.0, 180.0)]),
                        )

                    # Walking Residents, Playing Kids, Stray Dogs & Housekeeping Trolleys
                    with resident_pool:
                        rep.modify.pose(
                            position=rep.distribution.uniform((48.0, 74.0, 0.0), (240.0, 204.0, 0.0)),
                            rotation=rep.distribution.uniform((0.0, 0.0, 0.0), (0.0, 0.0, 360.0)),
                        )
                    with child_pool:
                        rep.modify.pose(
                            position=rep.distribution.uniform((150.0, 104.0, 0.0), (234.0, 148.0, 0.0)),
                            rotation=rep.distribution.uniform((0.0, 0.0, 0.0), (0.0, 0.0, 360.0)),
                        )
                    with dog_pool:
                        rep.modify.pose(
                            position=rep.distribution.uniform((16.0, 14.0, 0.0), (268.0, 248.0, 0.0)),
                            rotation=rep.distribution.uniform((0.0, 0.0, 0.0), (0.0, 0.0, 360.0)),
                        )
                    with trolley_pool:
                        rep.modify.pose(
                            position=rep.distribution.choice(
                                [
                                    rep.distribution.uniform((52.0, 72.0, 0.0), (236.0, 204.0, 0.0)),
                                    rep.distribution.uniform((44.0, 52.0, -3.6), (230.0, 224.0, -3.6)),
                                    rep.distribution.uniform((4.0, -0.55, 38.0), (24.0, 0.55, 38.0)),
                                ]
                            ),
                            rotation=rep.distribution.uniform((0.0, 0.0, 0.0), (0.0, 0.0, 360.0)),
                        )
                    return suv_pool.node

                # -----------------------------------------------------------------
                # 5. Robot Stereo / Patrol Camera Rig & RTX Render Product
                # -----------------------------------------------------------------
                rig = ROBOT_CAMERA_PRESETS[args.robot_preset]
                cam_z = rig["cam_z"]
                pitch = rig["pitch_deg"]

                cam_left = rep.create.camera(
                    focal_length=rig["focal_length_mm"],
                    clipping_range=(0.08, 120.0),
                    name=f"{args.robot_preset}_cam_left",
                )
                cam_right = rep.create.camera(
                    focal_length=rig["focal_length_mm"],
                    clipping_range=(0.08, 120.0),
                    name=f"{args.robot_preset}_cam_right",
                )

                @rep.randomizer.register
                def randomize_robot_viewpoint() -> Any:
                    zone_choices = [
                        rep.distribution.uniform((lo[0], lo[1], lo[2] + cam_z), (hi[0], hi[1], hi[2] + cam_z))
                        for _, lo, hi in CAMERA_ZONES
                    ]
                    pos_dist = rep.distribution.choice(zone_choices)
                    rot_dist = rep.distribution.uniform((pitch - 3.0, -2.0, 0.0), (pitch + 3.0, 2.0, 360.0))
                    with cam_left:
                        rep.modify.pose(position=pos_dist, rotation=rot_dist)
                    with cam_right:
                        rep.modify.pose(position=pos_dist, rotation=rot_dist)
                    with robot_led_headlight:
                        rep.modify.pose(position=pos_dist)
                    return cam_left.node

                rp_left = rep.create.render_product(cam_left, (args.width, args.height))
                rp_right = rep.create.render_product(cam_right, (args.width, args.height))

                # -----------------------------------------------------------------
                # 6. BasicWriter: Export 10,000+ Synchronized RTX RGB/Depth/Semantic Frames
                # -----------------------------------------------------------------
                writer = rep.WriterRegistry.get("BasicWriter")
                writer.initialize(
                    output_dir=str(args.output_dir),
                    rgb=True,
                    distance_to_image_plane=True,
                    semantic_segmentation=True,
                    colorize_semantic_segmentation=True,
                    instance_segmentation=True,
                    bounding_box_2d_tight=True,
                    bounding_box_3d=True,
                    normals=True,
                )
                writer.attach([rp_left, rp_right])

                # -----------------------------------------------------------------
                # 7. Frame Trigger Loop (10,000+ Randomized Frames)
                # -----------------------------------------------------------------
                with rep.trigger.on_frame(num_frames=args.num_frames, rt_subframes=args.rt_subframes):
                    rep.randomizer.randomize_hyderabad_lighting()
                    rep.randomizer.randomize_wet_granite_and_surfaces()
                    rep.randomizer.randomize_dynamic_chaos()
                    rep.randomizer.randomize_robot_viewpoint()

            rep.orchestrator.run()
            rep.orchestrator.wait_until_complete()


        def main() -> None:
            args = parse_args()
            manifest_path = _write_dataset_manifest(args)
            print(f"[DeccanHeights Replicator] Manifest written to: {manifest_path}")
            print(
                f"[DeccanHeights Replicator] Launching Isaac Sim for {args.num_frames:,} randomized RTX frames "
                f"({args.width}x{args.height}, robot={args.robot_preset})..."
            )
            sim_app = _launch_simulation_app(headless=args.headless)
            try:
                build_replicator_graph(args)
                print(f"[DeccanHeights Replicator] Completed {args.num_frames:,} frames -> {args.output_dir}")
            finally:
                sim_app.close()


        if __name__ == "__main__":
            main()
        '''
    )

    out_path = EXPORTS_DIR / "isaac_usd" / "deccan_heights_replicator.py"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(script_code, encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Multi-Robot URDFs, Living Actor SDF & Isaac Sim Replicator script.")
    parser.add_argument("--seed", type=int, default=42, help="Procedural layout seed.")
    args = parser.parse_args()

    society, assets, _ = load_configs()

    urdf_paths = [
        build_cleanbot_4w_urdf(),
        build_wastebot_hd_urdf(),
        build_guardbot_cam_urdf(),
    ]
    sdf_path, sdf_summary = build_living_actors_sdf(society, assets, seed=args.seed)
    rep_path = build_isaac_replicator_script()

    print("Generated Multi-Robot URDFs:")
    for p in urdf_paths:
        print(f"  - {p} ({p.stat().st_size:,} bytes)")

    print(f"\nGenerated Living Dynamic Gazebo Harmonic SDF 1.9 World:")
    print(f"  - {sdf_path} ({sdf_path.stat().st_size:,} bytes)")
    print(f"    Summary: {json.dumps(sdf_summary)}")

    print(f"\nGenerated NVIDIA Isaac Sim Replicator DR Script:")
    print(f"  - {rep_path} ({rep_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
