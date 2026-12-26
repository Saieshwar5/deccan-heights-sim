#!/usr/bin/env python3
"""
ROS 2 Perception Node (`vision_depth_node.py`) for HydBot-4W / DeccanHeights_Sim.

Bridges Gazebo Harmonic / Jetson Stereo Camera topics into real-time 55-class YOLO11n +
OpenCV StereoSGBM + Multi-Sensor Safety Overrides + 60x60 Local Costmap + 56-dim Policy Feature:

Subscriptions:
  - /hydbot/front_stereo_left/image_raw   (sensor_msgs/Image)
  - /hydbot/front_stereo_right/image_raw  (sensor_msgs/Image)
  - /hydbot/ultrasonic_0..7/range         (sensor_msgs/LaserScan)
  - /hydbot/cliff_ranges                  (std_msgs/Float32MultiArray)
  - /hydbot/odom                          (nav_msgs/Odometry)
  - /hydbot/goal_pose                     (geometry_msgs/PoseStamped)

Publications:
  - /hydbot/local_costmap                 (nav_msgs/OccupancyGrid, 60x60 @ 0.10m/cell)
  - /hydbot/perception_features           (std_msgs/Float32MultiArray, 56-dim frame vector)
  - /hydbot/safety_overrides              (std_msgs/String JSON diagnostics & overrides)

Note: `rclpy` and ROS 2 message imports are guarded so pure-Python unit tests and `ast.parse`
pass cleanly on Windows development hosts without ROS 2 installed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

# Ensure repository root is importable when launched from colcon install or source tree
_HERE = Path(__file__).resolve()
for _parent in _HERE.parents:
    if (_parent / "sim_core").is_dir() and (_parent / "jetson_deploy").is_dir():
        if str(_parent) not in sys.path:
            sys.path.insert(0, str(_parent))
        break

from jetson_deploy.hydbot_runtime import (
    Vision55ClsDetector,
    build_56d_obs_frame,
)
from sim_core.stereo_depth_fusion import (
    CELL_CLIFF_NOGO,
    CELL_FLOOD_NOGO,
    CELL_FREE,
    CELL_OBSTACLE,
    CELL_SLOW,
    Costmap2DResult,
    FusionResult,
    build_local_costmap_2d,
    compute_focal_length_px,
    compute_stereo_depth_m,
    fuse_depth_semantics_ultrasonic,
    load_camera_rig_config,
)

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import OccupancyGrid, Odometry
    from sensor_msgs.msg import Image as RosImage
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import Float32MultiArray, String

    HAS_ROS2 = True
except ImportError:  # pragma: no cover - Windows / non-ROS environment
    rclpy = None  # type: ignore[assignment]
    Node = object  # type: ignore[misc, assignment]
    qos_profile_sensor_data = None
    PoseStamped = Any
    OccupancyGrid = Any
    Odometry = Any
    RosImage = Any
    LaserScan = Any
    Float32MultiArray = Any
    String = Any
    HAS_ROS2 = False


# OccupancyGrid int8 cost mapping for Nav2 / RViz2 visualization
_CELL_TO_OCCGRID = np.array([0, 45, 95, 100, 100], dtype=np.int8)


def ros_image_to_rgb_np(msg: Any) -> np.ndarray:
    """Decode `sensor_msgs/Image` into contiguous RGB uint8 `(H, W, 3)` without cv_bridge ABI issues."""
    h, w = int(msg.height), int(msg.width)
    enc = str(msg.encoding).lower()
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if enc == "rgb8":
        return buf.reshape((h, w, 3)).copy()
    if enc == "bgr8":
        return buf.reshape((h, w, 3))[:, :, ::-1].copy()
    if enc == "rgba8":
        return buf.reshape((h, w, 4))[:, :, :3].copy()
    if enc == "bgra8":
        return buf.reshape((h, w, 4))[:, :, 2::-1].copy()
    if enc == "mono8":
        g = buf.reshape((h, w))
        return np.stack([g, g, g], axis=-1)
    raise ValueError(f"Unsupported ROS Image encoding: '{msg.encoding}'")


class VisionDepthCore:
    """Pure-Python testable core for StereoSGBM + 55-class YOLO + Safety Fusion + 56-dim features."""

    def __init__(
        self,
        vision_backend: str = "auto",
        device: str = "auto",
        imgsz: int = 640,
        dead_ultra_idx: int = -1,
    ) -> None:
        self.rig_cfg = load_camera_rig_config()
        self.detector = Vision55ClsDetector(backend=vision_backend, device=device, imgsz=imgsz)
        self.dead_ultra_idx = int(dead_ultra_idx)
        self._prev_sector_min: tuple[float, float, float] | None = None
        self._last_ts = time.perf_counter()

    def process_stereo_pair(
        self,
        left_rgb: np.ndarray,
        right_rgb: np.ndarray,
        ultrasonic_ranges_m: Sequence[float],
        cliff_ranges_m: Sequence[float],
        *,
        v_mps: float = 0.0,
        omega_rps: float = 0.0,
        goal_dist_m: float = 8.0,
        goal_angle_rad: float = 0.0,
        last_chime: float = -1.0,
    ) -> dict[str, Any]:
        now = time.perf_counter()
        dt = max(1e-3, min(0.25, now - self._last_ts))
        self._last_ts = now

        h, w = left_rgb.shape[:2]
        fx = compute_focal_length_px(w, self.rig_cfg.front_hfov_deg)

        detections, vision_ms = self.detector.infer(left_rgb)

        t0 = time.perf_counter()
        if w > 360:
            sw, sh = w // 2, h // 2
            l_st = cv2.resize(left_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
            r_st = cv2.resize(right_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
            fx_st = fx * (sw / float(w))
            n_disp = 48
            p_stride = 1
        else:
            l_st, r_st = left_rgb, right_rgb
            fx_st = fx
            n_disp = 48
            p_stride = 1

        norm_boxes = [
            {"class_id": d["class_id"], "cx": d["cx"], "cy": d["cy"], "w": d["w"], "h": d["h"]}
            for d in detections
        ]

        raw_depth_m = compute_stereo_depth_m(
            l_st,
            r_st,
            fx=fx_st,
            baseline_m=self.rig_cfg.baseline_m,
            num_disparities=n_disp,
            block_size=5,
            apply_wls_or_median=True,
        )
        fusion: FusionResult = fuse_depth_semantics_ultrasonic(
            raw_depth_m,
            yolo_boxes=norm_boxes,
            ultrasonic_ranges_m=ultrasonic_ranges_m,
            cliff_ranges_m=cliff_ranges_m,
            fx=fx_st,
            camera_height_m=self.rig_cfg.front_xyz_m[2],
            camera_pitch_deg=self.rig_cfg.front_pitch_deg,
            hfov_deg=self.rig_cfg.front_hfov_deg,
            dead_ultra_idx=self.dead_ultra_idx,
        )
        costmap: Costmap2DResult = build_local_costmap_2d(
            fusion.fused_depth_m,
            semantic_mask=fusion.semantic_mask,
            override_mask=fusion.override_mask,
            ultrasonic_ranges_m=ultrasonic_ranges_m,
            cliff_ranges_m=cliff_ranges_m,
            fx=fx_st,
            camera_xyz_m=self.rig_cfg.front_xyz_m,
            camera_pitch_deg=self.rig_cfg.front_pitch_deg,
            hfov_deg=self.rig_cfg.front_hfov_deg,
            pixel_stride=p_stride,
            dead_ultra_idx=self.dead_ultra_idx,
        )
        stereo_ms = (time.perf_counter() - t0) * 1000.0

        frame_56, sector_mins = build_56d_obs_frame(
            costmap,
            fusion,
            detections,
            ultrasonic_ranges_m,
            cliff_ranges_m,
            v_mps=v_mps,
            omega_rps=omega_rps,
            goal_dist_m=goal_dist_m,
            goal_angle_rad=goal_angle_rad,
            last_chime=last_chime,
            prev_sector_min_m=self._prev_sector_min,
            dt=dt,
        )
        self._prev_sector_min = sector_mins

        occ_data = _CELL_TO_OCCGRID[np.clip(costmap.grid, CELL_FREE, CELL_CLIFF_NOGO)]
        override_payload = {
            "timestamp_s": round(time.time(), 3),
            "vision_ms": round(vision_ms, 2),
            "stereo_fusion_ms": round(stereo_ms, 2),
            "detections_count": len(detections),
            "detected_classes": sorted({d["class_name"] for d in detections}),
            "glass_hard_stop": fusion.glass_hard_stop,
            "puddle_slow_detour": fusion.puddle_slow_detour,
            "flood_nogo_abort": fusion.flood_nogo_abort,
            "cliff_nogo_stop": fusion.cliff_nogo_stop,
            "recommended_max_speed_mps": fusion.recommended_max_speed_mps,
            "nearest_obstacle_m": costmap.nearest_obstacle_m,
            "front_corridor_blocked": costmap.front_corridor_blocked,
            "overrides_triggered": fusion.diagnostics.get("overrides_triggered", []),
        }
        return {
            "frame_56": frame_56,
            "costmap": costmap,
            "occ_grid_i8": occ_data,
            "override_payload": override_payload,
        }


class VisionDepthNode(Node):  # type: ignore[misc]
    """ROS 2 Node bridging Stereo L+R + Ultrasonics -> Costmap + 56-dim Perception Features."""

    def __init__(self, vision_backend: str = "auto", device: str = "auto") -> None:
        super().__init__("hydbot_vision_depth_node")
        self.declare_parameter("vision_backend", vision_backend)
        self.declare_parameter("device", device)
        self.declare_parameter("publish_hz", 30.0)

        vb = str(self.get_parameter("vision_backend").value)
        dev = str(self.get_parameter("device").value)
        hz = float(self.get_parameter("publish_hz").value)

        self.core = VisionDepthCore(vision_backend=vb, device=dev)
        self._left_rgb: np.ndarray | None = None
        self._right_rgb: np.ndarray | None = None
        self._ultra = [2.5] * 8
        self._cliffs = [0.16, 0.16, 0.16, 0.16]
        self._pose = (0.0, 0.0, 0.0)
        self._twist = (0.0, 0.0)
        self._goal_xy = (15.0, 0.0)

        # Subscriptions
        self.create_subscription(RosImage, "/hydbot/front_stereo_left/image_raw", self._on_left, qos_profile_sensor_data)
        self.create_subscription(RosImage, "/hydbot/front_stereo_right/image_raw", self._on_right, qos_profile_sensor_data)
        for i in range(8):
            self.create_subscription(
                LaserScan,
                f"/hydbot/ultrasonic_{i}/range",
                lambda msg, idx=i: self._on_ultra(idx, msg),
                qos_profile_sensor_data,
            )
        self.create_subscription(Float32MultiArray, "/hydbot/cliff_ranges", self._on_cliffs, 10)
        self.create_subscription(Odometry, "/hydbot/odom", self._on_odom, 10)
        self.create_subscription(PoseStamped, "/hydbot/goal_pose", self._on_goal, 10)

        # Publications
        self.pub_costmap = self.create_publisher(OccupancyGrid, "/hydbot/local_costmap", 10)
        self.pub_features = self.create_publisher(Float32MultiArray, "/hydbot/perception_features", 10)
        self.pub_overrides = self.create_publisher(String, "/hydbot/safety_overrides", 10)

        self.create_timer(1.0 / max(1.0, hz), self._on_tick)
        self.get_logger().info(f"HydBot VisionDepthNode online (backend={self.core.detector.active_backend}, {hz:.0f} Hz)")

    def _on_left(self, msg: Any) -> None:
        self._left_rgb = ros_image_to_rgb_np(msg)

    def _on_right(self, msg: Any) -> None:
        self._right_rgb = ros_image_to_rgb_np(msg)

    def _on_ultra(self, idx: int, msg: Any) -> None:
        valid = [float(r) for r in msg.ranges if math.isfinite(float(r)) and float(r) > 0.02]
        self._ultra[idx] = min(valid) if valid else 2.5

    def _on_cliffs(self, msg: Any) -> None:
        vals = list(msg.data)
        for i in range(min(4, len(vals))):
            self._cliffs[i] = float(vals[i])

    def _on_odom(self, msg: Any) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        yaw = math.atan2(siny, cosy)
        self._pose = (float(p.x), float(p.y), yaw)
        self._twist = (float(msg.twist.twist.linear.x), float(msg.twist.twist.angular.z))

    def _on_goal(self, msg: Any) -> None:
        self._goal_xy = (float(msg.pose.position.x), float(msg.pose.position.y))

    def _on_tick(self) -> None:
        if self._left_rgb is None or self._right_rgb is None:
            return
        dx = self._goal_xy[0] - self._pose[0]
        dy = self._goal_xy[1] - self._pose[1]
        g_dist = math.hypot(dx, dy)
        g_ang = (math.atan2(dy, dx) - self._pose[2] + math.pi) % (2.0 * math.pi) - math.pi

        out = self.core.process_stereo_pair(
            self._left_rgb,
            self._right_rgb,
            self._ultra,
            self._cliffs,
            v_mps=self._twist[0],
            omega_rps=self._twist[1],
            goal_dist_m=g_dist,
            goal_angle_rad=g_ang,
        )

        # Publish 56-dim perception vector
        f_msg = Float32MultiArray()
        f_msg.data = out["frame_56"].astype(float).tolist()
        self.pub_features.publish(f_msg)

        # Publish safety override JSON
        s_msg = String()
        s_msg.data = json.dumps(out["override_payload"])
        self.pub_overrides.publish(s_msg)

        # Publish 60x60 egocentric OccupancyGrid
        cm: Costmap2DResult = out["costmap"]
        og = OccupancyGrid()
        og.header.stamp = self.get_clock().now().to_msg()
        og.header.frame_id = "base_footprint"
        og.info.resolution = float(cm.resolution_m)
        og.info.width = int(cm.size_cells)
        og.info.height = int(cm.size_cells)
        og.info.origin.position.x = float(cm.x_min_m)
        og.info.origin.position.y = float(cm.y_min_m)
        og.info.origin.orientation.w = 1.0
        # ROS OccupancyGrid is row-major along Y then X -> transpose (ix, iy) to (iy, ix)
        og.data = out["occ_grid_i8"].T.ravel().tolist()
        self.pub_costmap.publish(og)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="HydBot-4W ROS 2 Vision + StereoSGBM Costmap Node")
    parser.add_argument("--vision-backend", default="auto", choices=["auto", "tensorrt", "onnx", "pytorch"])
    parser.add_argument("--device", default="auto")
    args, ros_args = parser.parse_known_args(argv)

    if not HAS_ROS2:
        print("[vision_depth_node] rclpy not installed; running in pure-Python syntax/import validation mode.")
        return

    rclpy.init(args=ros_args)
    node = VisionDepthNode(vision_backend=args.vision_backend, device=args.device)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
