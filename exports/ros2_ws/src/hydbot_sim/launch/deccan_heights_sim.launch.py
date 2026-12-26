"""Launch DeccanHeights_Sim in Gazebo Harmonic + HydBot-4W + ros_gz_bridge + Stereo VSLAM + Nav2."""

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
