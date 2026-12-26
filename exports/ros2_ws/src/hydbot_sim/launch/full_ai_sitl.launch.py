"""
Full End-to-End AI Software-in-the-Loop (SITL) Launch File for HydBot-4W / DeccanHeights_Sim.

Launches:
  1. Gazebo Harmonic (`deccan_heights_v5_stitched.sdf` by default, or any arena SDF)
  2. `robot_state_publisher` + HydBot-4W URDF spawn (`ros_gz_sim create`)
  3. `ros_gz_bridge` (`parameter_bridge` for 6 cameras, 8 ultrasonics, IMU, odom, `/cmd_vel`,
     Open-RMF `/lift_requests`, `/lift_states`, `/door_requests`, `/door_states`, lift joints)
  4. `rtabmap_odom` Stereo Visual-Inertial Odometry (`vslam_rtabmap.yaml`)
  5. `vision_depth_node.py` (55-class YOLO + StereoSGBM + 60x60 safety costmap)
  6. `nav_policy_node.py` (224-dim 4-frame `v6_multiworld_nav_policy`)
  7. `safety_bridge_node.py` (50 Hz STM32 watchdog + zero-scrub 4WS + binary `0xAA55` UART)
  8. Open-RMF Service Lift Dry-Contact IoT Bridge (`lift_iot_and_otp_service.py --ros2-bridge`)

Usage (WSL2 Ubuntu 24.04 + ROS 2 Jazzy + Gazebo Harmonic):
  ros2 launch hydbot_sim full_ai_sitl.launch.py
  ros2 launch hydbot_sim full_ai_sitl.launch.py world:=arena_1_lift_f12 headless:=true
  ros2 launch hydbot_sim full_ai_sitl.launch.py world:=arena_3_gate_podium_lobby vision_backend:=pytorch
"""

import os
import sys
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


WORLD_SPAWNS = {
    "deccan_heights_v5_stitched": {"x": -17.2, "y": 0.0, "z": 0.10, "yaw": 0.0},
    "deccan_heights_b1_podium": {"x": 198.0, "y": 12.0, "z": 0.10, "yaw": 0.0},
    "deccan_heights_living_actors": {"x": 198.0, "y": 12.0, "z": 0.10, "yaw": 0.0},
    "arena_1_lift_f12": {"x": -2.85, "y": 0.0, "z": 0.08, "yaw": 0.0},
    "arena_2_basement_ramp": {"x": 3.5, "y": 0.0, "z": 0.08, "yaw": 0.0},
    "arena_3_gate_podium_lobby": {"x": -17.2, "y": 0.0, "z": 0.08, "yaw": 0.0},
}


def _resolve_repo_paths() -> tuple[Path, Path, Path]:
    """Locate (repo_root, exports_root, pkg_root) reliably from source or symlink-installed launch."""
    pkg_root = Path(__file__).resolve().parents[1]
    for parent in Path(__file__).resolve().parents:
        if (parent / "exports" / "gazebo").is_dir() and (parent / "jetson_deploy").is_dir():
            return parent, parent / "exports", pkg_root
    exports_root = Path(__file__).resolve().parents[4]
    return exports_root.parent, exports_root, pkg_root


def _launch_full_ai_sitl(context, *args, **kwargs):
    world = LaunchConfiguration("world").perform(context)
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context).lower() == "true"
    headless = LaunchConfiguration("headless").perform(context).lower() == "true"
    vision_backend = LaunchConfiguration("vision_backend").perform(context)
    policy_backend = LaunchConfiguration("policy_backend").perform(context)
    device = LaunchConfiguration("device").perform(context)
    enable_rtabmap = LaunchConfiguration("enable_rtabmap").perform(context).lower() == "true"
    enable_rmf_lift_bridge = LaunchConfiguration("enable_rmf_lift_bridge").perform(context).lower() == "true"
    enable_teleop_bridge = LaunchConfiguration("enable_teleop_bridge").perform(context).lower() == "true"
    lift_vendor = LaunchConfiguration("lift_vendor").perform(context)
    serial_port = LaunchConfiguration("serial_port").perform(context)

    repo_root, exports_root, pkg_root = _resolve_repo_paths()
    world_sdf = str(exports_root / "gazebo" / (world if world.endswith(".sdf") else f"{world}.sdf"))
    robot_urdf = str(exports_root / "robot" / "hydbot_4w.urdf")
    vslam_yaml = str(pkg_root / "config" / "vslam_rtabmap.yaml")

    nodes_dir = pkg_root / "hydbot_sim"
    if not nodes_dir.is_dir():
        nodes_dir = repo_root / "exports" / "ros2_ws" / "src" / "hydbot_sim" / "hydbot_sim"

    with open(robot_urdf, "r", encoding="utf-8") as f:
        robot_desc = f.read()

    # Configure Gazebo Harmonic resource resolution & repo PYTHONPATH for AI nodes
    gz_paths = [
        str(exports_root / "gazebo"),
        str(repo_root / "assets_library"),
        str(exports_root / "assets"),
        os.environ.get("GZ_SIM_RESOURCE_PATH", ""),
    ]
    py_paths = [str(repo_root), os.environ.get("PYTHONPATH", "")]

    set_gz_resource = SetEnvironmentVariable(
        name="GZ_SIM_RESOURCE_PATH",
        value=os.pathsep.join(p for p in gz_paths if p),
    )
    set_pythonpath = SetEnvironmentVariable(
        name="PYTHONPATH",
        value=os.pathsep.join(p for p in py_paths if p),
    )

    # 1. Gazebo Harmonic Simulation
    gz_cmd = ["gz", "sim", "-r"]
    if headless:
        gz_cmd.append("-s")
    gz_cmd.append(world_sdf)
    gz_sim = ExecuteProcess(cmd=gz_cmd, output="screen")

    # 2. HydBot-4W Spawn + Robot State Publisher
    world_key = world[:-4] if world.endswith(".sdf") else world
    sp = WORLD_SPAWNS.get(world_key, {"x": 0.0, "y": 0.0, "z": 0.10, "yaw": 0.0})
    spawn_hydbot = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-name", "hydbot_4w",
            "-file", robot_urdf,
            "-x", f"{sp['x']:.3f}",
            "-y", f"{sp['y']:.3f}",
            "-z", f"{sp['z']:.3f}",
            "-Y", f"{sp['yaw']:.4f}",
        ],
        output="screen",
    )
    rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"use_sim_time": use_sim_time, "robot_description": robot_desc}],
        output="screen",
    )

    # 3. Full ros_gz_bridge (6 cameras, 8 ultrasonics, IMU, odom, /cmd_vel, Open-RMF lifts/doors)
    bridge_topics = [
        "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
        "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
        "/hydbot/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
        "/hydbot/imu/data@sensor_msgs/msg/Imu[gz.msgs.IMU",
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
        "/lift_requests@std_msgs/msg/String]gz.msgs.StringMsg",
        "/lift_states@std_msgs/msg/String[gz.msgs.StringMsg",
        "/door_requests@std_msgs/msg/String]gz.msgs.StringMsg",
        "/door_states@std_msgs/msg/String[gz.msgs.StringMsg",
        "/service_lift_T1/cabin_cmd_z@std_msgs/msg/Float64]gz.msgs.Double",
        "/service_lift_T1/cabin_door_l_cmd@std_msgs/msg/Float64]gz.msgs.Double",
        "/service_lift_T1/cabin_door_r_cmd@std_msgs/msg/Float64]gz.msgs.Double",
        "/service_lift_T1/landing_door_l_cmd@std_msgs/msg/Float64]gz.msgs.Double",
        "/service_lift_T1/landing_door_r_cmd@std_msgs/msg/Float64]gz.msgs.Double",
        "/main_gate/boom_cmd_rad@std_msgs/msg/Float64]gz.msgs.Double",
    ] + [
        f"/hydbot/ultrasonic_{i}/range@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan"
        for i in range(8)
    ]

    gz_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="hydbot_full_sitl_gz_bridge",
        arguments=bridge_topics,
        parameters=[{"use_sim_time": use_sim_time}],
        output="screen",
    )

    # 5-7. HydBot-4W AI Autonomy Stack Nodes (Vision+Stereo -> v6 Policy -> STM32 Safety Bridge)
    py_exec = sys.executable or "python3"
    vision_depth_proc = ExecuteProcess(
        cmd=[
            py_exec,
            str(nodes_dir / "vision_depth_node.py"),
            "--vision-backend", vision_backend,
            "--device", device,
            "--ros-args", "-p", f"use_sim_time:={'true' if use_sim_time else 'false'}",
        ],
        output="screen",
    )
    nav_policy_proc = ExecuteProcess(
        cmd=[
            py_exec,
            str(nodes_dir / "nav_policy_node.py"),
            "--policy-backend", policy_backend,
            "--device", device,
            "--ros-args", "-p", f"use_sim_time:={'true' if use_sim_time else 'false'}",
        ],
        output="screen",
    )
    safety_bridge_proc = ExecuteProcess(
        cmd=[
            py_exec,
            str(nodes_dir / "safety_bridge_node.py"),
            "--serial-port", serial_port,
            "--ros-args", "-p", f"use_sim_time:={'true' if use_sim_time else 'false'}",
        ],
        output="screen",
    )

    actions = [
        set_gz_resource,
        set_pythonpath,
        gz_sim,
        rsp,
        spawn_hydbot,
        gz_bridge,
        vision_depth_proc,
        nav_policy_proc,
        safety_bridge_proc,
    ]

    # 4. RTAB-Map Stereo Visual-Inertial Odometry
    if enable_rtabmap:
        actions.append(
            Node(
                package="rtabmap_odom",
                executable="stereo_odometry",
                name="hydbot_stereo_vio",
                parameters=[vslam_yaml, {"use_sim_time": use_sim_time}],
                remappings=[
                    ("left/image_rect", "/hydbot/front_stereo_left/image_raw"),
                    ("right/image_rect", "/hydbot/front_stereo_right/image_raw"),
                    ("left/camera_info", "/hydbot/front_stereo_left/camera_info"),
                    ("right/camera_info", "/hydbot/front_stereo_right/camera_info"),
                    ("imu", "/hydbot/imu/data"),
                ],
                output="screen",
            )
        )

    # 8. Open-RMF Service Lift Dry-Contact IoT Bridge
    if enable_rmf_lift_bridge:
        actions.append(
            ExecuteProcess(
                cmd=[
                    py_exec,
                    str(repo_root / "jetson_deploy" / "lift_iot_and_otp_service.py"),
                    "--ros2-bridge",
                    "--lift-name", "T1_service_lift",
                    "--vendor", lift_vendor,
                ],
                output="screen",
            )
        )

    # Optional Live WebRTC/HTTP Teleop & DAgger Console Bridge
    if enable_teleop_bridge:
        actions.append(
            ExecuteProcess(
                cmd=[
                    py_exec,
                    str(repo_root / "jetson_deploy" / "webrtc_teleop_server.py"),
                    "--host", "0.0.0.0",
                    "--port", "8095",
                ],
                output="screen",
            )
        )

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "world",
            default_value="deccan_heights_v5_stitched",
            description="Target world SDF in exports/gazebo/: deccan_heights_v5_stitched | arena_1_lift_f12 | arena_2_basement_ramp | arena_3_gate_podium_lobby",
        ),
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("headless", default_value="false"),
        DeclareLaunchArgument("vision_backend", default_value="auto", description="auto | tensorrt | onnx | pytorch"),
        DeclareLaunchArgument("policy_backend", default_value="auto", description="auto | tensorrt | onnx | pytorch"),
        DeclareLaunchArgument("device", default_value="auto", description="auto | cuda:0 | cpu"),
        DeclareLaunchArgument("enable_rtabmap", default_value="true"),
        DeclareLaunchArgument("enable_rmf_lift_bridge", default_value="true"),
        DeclareLaunchArgument("enable_teleop_bridge", default_value="false"),
        DeclareLaunchArgument("lift_vendor", default_value="KONE", description="KONE | OTIS | SCHINDLER"),
        DeclareLaunchArgument("serial_port", default_value="", description="STM32 UART device e.g. /dev/ttyTHS1 (blank = SITL loopback)"),
        OpaqueFunction(function=_launch_full_ai_sitl),
    ])
