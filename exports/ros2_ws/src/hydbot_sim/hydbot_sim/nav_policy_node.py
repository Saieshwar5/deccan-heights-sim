#!/usr/bin/env python3
"""
ROS 2 v6 Multi-World Temporal Driving Policy Node (`nav_policy_node.py`) for HydBot-4W.

Maintains a 4-frame temporal stack (`56 x 4 = 224-dim`) from `/hydbot/perception_features`,
runs our trained `v6_multiworld_nav_policy` (`PyTorch CUDA` / `ONNX` / `TensorRT`), and
outputs sambar-safe velocity & polite Indian society voice chime commands at 30 Hz.

Subscriptions:
  - /hydbot/perception_features (std_msgs/Float32MultiArray, 56-dim frame)
  - /hydbot/teleop_cmd_vel      (geometry_msgs/Twist, optional human WebRTC override)

Publications:
  - /hydbot/raw_cmd_vel         (geometry_msgs/Twist -> consumed by safety_bridge_node)
  - /hydbot/voice_chime         (std_msgs/String JSON: active, raw, phrase)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_HERE = Path(__file__).resolve()
for _parent in _HERE.parents:
    if (_parent / "sim_core").is_dir() and (_parent / "jetson_deploy").is_dir():
        if str(_parent) not in sys.path:
            sys.path.insert(0, str(_parent))
        break

from jetson_deploy.hydbot_runtime import (
    FRAME_DIM,
    NavPolicyV6Runner,
)

try:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist
    from std_msgs.msg import Float32MultiArray, String

    HAS_ROS2 = True
except ImportError:  # pragma: no cover
    rclpy = None  # type: ignore[assignment]
    Node = object  # type: ignore[misc, assignment]
    Twist = Any
    Float32MultiArray = Any
    String = Any
    HAS_ROS2 = False


class NavPolicyCore:
    """Pure-Python testable core for 224-dim 4-frame v6 multi-world driving brain."""

    def __init__(
        self,
        policy_backend: str = "auto",
        device: str = "auto",
        teleop_timeout_s: float = 0.50,
    ) -> None:
        self.runner = NavPolicyV6Runner(backend=policy_backend, device=device)
        self.teleop_timeout_s = float(teleop_timeout_s)
        self._teleop_v = 0.0
        self._teleop_w = 0.0
        self._teleop_last_ts = -999.0

    def update_teleop(self, v_mps: float, omega_rps: float, now_s: float | None = None) -> None:
        self._teleop_v = float(v_mps)
        self._teleop_w = float(omega_rps)
        self._teleop_last_ts = time.monotonic() if now_s is None else float(now_s)

    def step_features(self, frame_56: Sequence[float], now_s: float | None = None) -> dict[str, Any]:
        t_now = time.monotonic() if now_s is None else float(now_s)
        arr = np.asarray(frame_56, dtype=np.float32)
        if arr.size < FRAME_DIM:
            padded = np.zeros(FRAME_DIM, dtype=np.float32)
            padded[: arr.size] = arr.ravel()
            arr = padded
        else:
            arr = arr.ravel()[:FRAME_DIM]

        obs_224 = self.runner.push_frame(arr)
        pol_out, infer_ms = self.runner.infer_stacked(obs_224, smooth_slew=True)

        teleop_active = (t_now - self._teleop_last_ts) <= self.teleop_timeout_s
        v_cmd = self._teleop_v if teleop_active else float(pol_out["v_cmd_mps"])
        w_cmd = self._teleop_w if teleop_active else float(pol_out["omega_cmd_rps"])

        return {
            "v_cmd_mps": round(v_cmd, 4),
            "omega_cmd_rps": round(w_cmd, 4),
            "voice_chime": bool(pol_out["voice_chime"]),
            "voice_chime_raw": float(pol_out["voice_chime_raw"]),
            "chime_phrase": str(pol_out["chime_phrase"]),
            "teleop_override_active": teleop_active,
            "policy_infer_ms": round(infer_ms, 3),
        }


class NavPolicyNode(Node):  # type: ignore[misc]
    """ROS 2 Node executing 4-frame temporal `v6_multiworld_nav_policy` at 30 Hz."""

    def __init__(self, policy_backend: str = "auto", device: str = "auto") -> None:
        super().__init__("hydbot_nav_policy_node")
        self.declare_parameter("policy_backend", policy_backend)
        self.declare_parameter("device", device)
        self.declare_parameter("control_hz", 30.0)

        pb = str(self.get_parameter("policy_backend").value)
        dev = str(self.get_parameter("device").value)
        hz = float(self.get_parameter("control_hz").value)

        self.core = NavPolicyCore(policy_backend=pb, device=dev)
        self._latest_frame: list[float] | None = None

        self.create_subscription(Float32MultiArray, "/hydbot/perception_features", self._on_features, 10)
        self.create_subscription(Twist, "/hydbot/teleop_cmd_vel", self._on_teleop, 10)

        self.pub_cmd = self.create_publisher(Twist, "/hydbot/raw_cmd_vel", 10)
        self.pub_chime = self.create_publisher(String, "/hydbot/voice_chime", 10)

        self.create_timer(1.0 / max(1.0, hz), self._on_tick)
        self.get_logger().info(f"HydBot NavPolicyNode online (backend={self.core.runner.active_backend}, {hz:.0f} Hz)")

    def _on_features(self, msg: Any) -> None:
        self._latest_frame = list(msg.data)

    def _on_teleop(self, msg: Any) -> None:
        self.core.update_teleop(float(msg.linear.x), float(msg.angular.z))

    def _on_tick(self) -> None:
        if self._latest_frame is None:
            return
        res = self.core.step_features(self._latest_frame)

        tw = Twist()
        tw.linear.x = float(res["v_cmd_mps"])
        tw.angular.z = float(res["omega_cmd_rps"])
        self.pub_cmd.publish(tw)

        chime_msg = String()
        chime_msg.data = json.dumps({
            "active": res["voice_chime"],
            "raw": res["voice_chime_raw"],
            "phrase": res["chime_phrase"],
            "teleop_override": res["teleop_override_active"],
            "infer_ms": res["policy_infer_ms"],
        })
        self.pub_chime.publish(chime_msg)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="HydBot-4W ROS 2 v6 Multi-World Navigation Policy Node")
    parser.add_argument("--policy-backend", default="auto", choices=["auto", "tensorrt", "onnx", "pytorch"])
    parser.add_argument("--device", default="auto")
    args, ros_args = parser.parse_known_args(argv)

    if not HAS_ROS2:
        print("[nav_policy_node] rclpy not installed; running in pure-Python syntax/import validation mode.")
        return

    rclpy.init(args=ros_args)
    node = NavPolicyNode(policy_backend=args.policy_backend, device=args.device)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
