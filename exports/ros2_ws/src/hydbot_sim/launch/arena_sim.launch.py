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

ARENA_SPAWNS = {
    "arena_1_lift_f12": {
        "x": -2.85,
        "y": 0.0,
        "z": 0.08,
        "yaw": 0.0
    },
    "arena_2_basement_ramp": {
        "x": 3.5,
        "y": 0.0,
        "z": 0.08,
        "yaw": 0.0
    },
    "arena_3_gate_podium_lobby": {
        "x": -17.2,
        "y": 0.0,
        "z": 0.08,
        "yaw": 0.0
    }
}


def _launch_arena_nodes(context, *args, **kwargs):
    arena = LaunchConfiguration("arena").perform(context)
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context).lower() == "true"
    headless = LaunchConfiguration("headless").perform(context).lower() == "true"
    enable_nav2 = LaunchConfiguration("enable_nav2").perform(context).lower() == "true"

    if arena not in ARENA_SPAWNS:
        raise ValueError(
            f"Unknown arena '{arena}'. Choose one of: {list(ARENA_SPAWNS.keys())}"
        )

    exports_root = Path(__file__).resolve().parents[4]
    repo_root = exports_root.parent
    pkg_config = Path(__file__).resolve().parents[1] / "config"

    world_sdf = str(exports_root / "gazebo" / f"{arena}.sdf")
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
        f"/hydbot/ultrasonic_{i}/range@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan"
        for i in range(8)
    ]

    gz_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="hydbot_arena_gz_bridge",
        arguments=bridge_topics,
        parameters=[{"use_sim_time": use_sim_time}],
        output="screen",
    )

    actions = [set_gz_resource, gz_sim, rsp, spawn_hydbot, gz_bridge]

    if enable_nav2:
        actions.append(
            Node(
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
        )
        actions.append(
            Node(
                package="nav2_controller",
                executable="controller_server",
                parameters=[nav2_yaml, {"use_sim_time": use_sim_time}],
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
