#!/usr/bin/env python3
"""
ROS 2 (Humble / Jazzy) + Nav2 + RTAB-Map Stereo VSLAM + Open-RMF Package Generator
for DeccanHeights_Sim + HydBot-4W.

Writes a complete, colcon-buildable package to exports/ros2_ws/src/hydbot_sim/.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = ROOT / "exports" / "ros2_ws" / "src" / "hydbot_sim"


def build_package() -> list[Path]:
    society = json.loads((ROOT / "config" / "society_master_spec.json").read_text())
    robot = json.loads((ROOT / "config" / "hydbot_4w_spec.json").read_text())

    for sub in ("launch", "config"):
        (PKG_DIR / sub).mkdir(parents=True, exist_ok=True)

    written: list[Path] = []

    # 1. package.xml
    pkg_xml = """<?xml version="1.0"?>
<?xml-model href="http://download.ros.org/schema/package_format3.xsd" schematypens="http://www.w3.org/2001/XMLSchema"?>
<package format="3">
  <name>hydbot_sim</name>
  <version>1.0.0</version>
  <description>DeccanHeights_Sim (20-Acre West Hyderabad Gated Community) + HydBot-4W Camera-First 4WS ROS 2 Simulation Stack</description>
  <maintainer email="robotics@deccanheights-sim.local">HydBot Robotics</maintainer>
  <license>Apache-2.0</license>

  <buildtool_depend>ament_cmake</buildtool_depend>

  <exec_depend>robot_state_publisher</exec_depend>
  <exec_depend>ros_gz_sim</exec_depend>
  <exec_depend>ros_gz_bridge</exec_depend>
  <exec_depend>nav2_bringup</exec_depend>
  <exec_depend>rtabmap_odom</exec_depend>
  <exec_depend>rtabmap_slam</exec_depend>
  <exec_depend>rmf_fleet_adapter</exec_depend>

  <export>
    <build_type>ament_cmake</build_type>
  </export>
</package>
"""
    p = PKG_DIR / "package.xml"
    p.write_text(pkg_xml, encoding="utf-8")
    written.append(p)

    # 2. CMakeLists.txt
    cmake = """cmake_minimum_required(VERSION 3.8)
project(hydbot_sim)

find_package(ament_cmake REQUIRED)

install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
"""
    p = PKG_DIR / "CMakeLists.txt"
    p.write_text(cmake, encoding="utf-8")
    written.append(p)

    # 3. launch/deccan_heights_sim.launch.py
    launch_py = '''"""Launch DeccanHeights_Sim in Gazebo Harmonic + HydBot-4W + ros_gz_bridge + Stereo VSLAM + Nav2."""

import os
from pathlib import Path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_root = Path(__file__).resolve().parents[4]
    world_sdf = str(pkg_root / "gazebo" / "deccan_heights_b1_podium.sdf")
    robot_urdf = str(pkg_root / "robot" / "hydbot_4w.urdf")
    nav2_yaml = str(Path(__file__).resolve().parents[1] / "config" / "nav2_params.yaml")
    vslam_yaml = str(Path(__file__).resolve().parents[1] / "config" / "vslam_rtabmap.yaml")

    use_sim_time = LaunchConfiguration("use_sim_time", default="true")
    with open(robot_urdf, "r", encoding="utf-8") as f:
        robot_desc = f.read()

    gz_sim = ExecuteProcess(
        cmd=["gz", "sim", "-r", world_sdf],
        output="screen",
    )

    spawn_hydbot = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-name", "hydbot_4w_1",
            "-file", robot_urdf,
            "-x", "198.0", "-y", "12.0", "-z", "0.10",
        ],
        output="screen",
    )

    rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"use_sim_time": use_sim_time, "robot_description": robot_desc}],
        output="screen",
    )

    bridge_topics = [
        "/hydbot/front_stereo_left/image_raw@sensor_msgs/msg/Image@gz.msgs.Image",
        "/hydbot/front_stereo_right/image_raw@sensor_msgs/msg/Image@gz.msgs.Image",
        "/hydbot/rear_stereo_left/image_raw@sensor_msgs/msg/Image@gz.msgs.Image",
        "/hydbot/rear_stereo_right/image_raw@sensor_msgs/msg/Image@gz.msgs.Image",
        "/hydbot/left_wide_bev/image_raw@sensor_msgs/msg/Image@gz.msgs.Image",
        "/hydbot/right_wide_bev/image_raw@sensor_msgs/msg/Image@gz.msgs.Image",
        "/hydbot/imu/data@sensor_msgs/msg/Imu@gz.msgs.IMU",
        "/hydbot/odom@nav_msgs/msg/Odometry@gz.msgs.Odometry",
        "/cmd_vel@geometry_msgs/msg/Twist@gz.msgs.Twist",
    ] + [
        f"/hydbot/ultrasonic_{i}/range@sensor_msgs/msg/LaserScan@gz.msgs.LaserScan"
        for i in range(8)
    ]

    gz_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=bridge_topics,
        output="screen",
    )

    stereo_vio = Node(
        package="rtabmap_odom",
        executable="stereo_odometry",
        name="hydbot_stereo_vio",
        parameters=[vslam_yaml, {"use_sim_time": use_sim_time}],
        remappings=[
            ("left/image_rect", "/hydbot/front_stereo_left/image_raw"),
            ("right/image_rect", "/hydbot/front_stereo_right/image_raw"),
            ("imu", "/hydbot/imu/data"),
        ],
        output="screen",
    )

    nav2_controller = Node(
        package="nav2_controller",
        executable="controller_server",
        parameters=[nav2_yaml, {"use_sim_time": use_sim_time}],
        output="screen",
    )

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        gz_sim,
        rsp,
        spawn_hydbot,
        gz_bridge,
        stereo_vio,
        nav2_controller,
    ])
'''
    p = PKG_DIR / "launch" / "deccan_heights_sim.launch.py"
    p.write_text(launch_py, encoding="utf-8")
    written.append(p)

    # 4. config/nav2_params.yaml (Bidirectional 50x66cm 4WS + Ultrasonic Glass Layer + Low-Jerk Curry Mode)
    half_l = round(robot["dimensions_m"]["length"] / 2.0, 3)
    half_w = round(robot["dimensions_m"]["width"] / 2.0, 3)
    nav2_yaml = f"""# Nav2 Configuration tuned for HydBot-4W (50x66x95cm Bidirectional 4WS Camera-First Robot)
controller_server:
  ros__parameters:
    use_sim_time: true
    controller_frequency: 20.0
    controller_plugins: ["FollowPath"]
    FollowPath:
      plugin: "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController"
      desired_linear_vel: 1.15
      max_linear_accel: 0.90          # Jerk-limited so Indian hot food / sambar never spills
      max_linear_decel: 2.20          # Emergency ultrasonic glass/child hard stop
      allow_reversing: true           # CRITICAL: Bidirectional lift exit — zero 180° spin inside service lifts!
      min_approach_linear_velocity: 0.12
      regulated_linear_scaling_min_speed: 0.35
      use_collision_detection: true

local_costmap:
  local_costmap:
    ros__parameters:
      update_frequency: 10.0
      publish_frequency: 5.0
      global_frame: odom
      robot_base_frame: base_footprint
      rolling_window: true
      width: 10
      height: 10
      resolution: 0.05
      # Exact 50cm x 66cm slim rectangular footprint
      footprint: "[[{half_l}, {half_w}], [{half_l}, -{half_w}], [-{half_l}, -{half_w}], [-{half_l}, {half_w}]]"
      plugins: ["stereo_voxel_layer", "ultrasonic_glass_layer", "inflation_layer"]
      stereo_voxel_layer:
        plugin: "nav2_costmap_2d::VoxelLayer"
        enabled: true
        observation_sources: front_stereo rear_stereo
      ultrasonic_glass_layer:
        plugin: "nav2_costmap_2d::RangeSensorLayer"
        enabled: true
        # Catches frameless Hyderabad granite lobby glass doors invisible to stereo cameras!
        topics: ["/hydbot/ultrasonic_0/range", "/hydbot/ultrasonic_1/range", "/hydbot/ultrasonic_6/range", "/hydbot/ultrasonic_7/range"]
        clear_on_max_reading: true
      inflation_layer:
        plugin: "nav2_costmap_2d::InflationLayer"
        inflation_radius: 0.32        # Fits effortlessly through 105cm service lift doors & 1.8m cluttered corridors
        cost_scaling_factor: 4.5
"""
    p = PKG_DIR / "config" / "nav2_params.yaml"
    p.write_text(nav2_yaml, encoding="utf-8")
    written.append(p)

    # 5. config/vslam_rtabmap.yaml (Stereo VIO + 200Hz IMU Bridge for 1:10 Ramp HDR Exposure Lag)
    vslam_yaml = """# RTAB-Map Stereo Visual-Inertial Odometry (VIO) tuned for Hyderabad 100k lux <-> 150 lux Basement Ramps
hydbot_stereo_vio:
  ros__parameters:
    frame_id: "base_footprint"
    odom_frame_id: "odom"
    approx_sync: false                # Hardware-triggered global-shutter stereo pair!
    wait_imu_to_init: true
    Odom/Strategy: "0"                # Frame-to-Map visual odometry
    Odom/ResetCountdown: "1"
    Odom/GuessMotion: "true"          # Bridges 1.2s ramp HDR auto-exposure transition via 200Hz IMU + 4x wheel encoders!
    Vis/FeatureType: "8"              # ORB-FAST robust to interlocking paver & B1-A4 pillar stencil textures
    Vis/MaxFeatures: "1200"
    Vis/MinInliers: "14"
    Stereo/MaxDisparity: "128"
    Optimizer/GravitySigma: "0.25"    # Tight gravity alignment on 1:10 (10%) and 1:8 (12.5%) basement ramps
"""
    p = PKG_DIR / "config" / "vslam_rtabmap.yaml"
    p.write_text(vslam_yaml, encoding="utf-8")
    written.append(p)

    # 6. config/open_rmf_building.yaml (Multi-Floor B1/G/F12 Fleet & Service Lift IoT Config)
    towers_yaml = "\n".join(
        f"  {t['id']}_service_lift:\n"
        f"    doors: [{t['id']}_b1_door, {t['id']}_f12_door]\n"
        f"    cabin_width_m: 1.60\n"
        f"    cabin_depth_m: 2.20\n"
        f"    door_width_m: 1.05\n"
        f"    levels: [B1, G, F12]\n"
        f"    bidirectional_exit_required: true"
        for t in society["towers"]
        if t["has_detailed_f12"]
    )
    rmf_yaml = f"""# Open-RMF Multi-Floor Building & Lift Configuration for {society['world_name']}
name: {society['world_name']}
reference_city: "{society['city_reference']}"
levels:
  B1:
    elevation_m: {society['site_m']['basement_z']}
    gps_denied: true
    offline_navigation_required: true
  G:
    elevation_m: {society['site_m']['podium_z']}
    vehicle_free_podium: true
    perimeter_fire_lane_width_m: {society['site_m']['perimeter_driveway_width']}
  F12:
    elevation_m: {society['site_m']['floor_12_z']}
    corridor_width_m: {society['representative_floor_12']['corridor_width_m']}
    speed_cap_mps: 0.72

lifts:
{towers_yaml}

fleet_config:
  fleet_name: "hydbot_4w_fleet"
  max_robots_peak_8pm: 7
  compartments_per_robot: 3
  auto_charge_soc_pct: 22.0
  charging_hub: "charging_garage"
  traffic_graph_json: "../../rmf/deccan_heights_traffic_graph.json"
"""
    p = PKG_DIR / "config" / "open_rmf_building.yaml"
    p.write_text(rmf_yaml, encoding="utf-8")
    written.append(p)

    return written


def main() -> None:
    files = build_package()
    print(f"Generated ROS 2 package hydbot_sim ({len(files)} files):")
    for f in files:
        print(f"  - {f.relative_to(ROOT)} ({f.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
