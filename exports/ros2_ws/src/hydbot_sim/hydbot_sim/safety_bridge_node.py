#!/usr/bin/env python3
"""
ROS 2 Deterministic Safety Shield, 4WS Kinematics & STM32 UART Bridge Node
(`safety_bridge_node.py`) for HydBot-4W.

Runs at 50 Hz (20 ms watchdog period) as the final deterministic gate before Gazebo `/cmd_vel`
and physical STM32 motor hardware (`/dev/ttyTHS1` binary `0xAA55` CRC16-CCITT UART protocol):

Subscriptions:
  - /hydbot/raw_cmd_vel         (geometry_msgs/Twist)
  - /hydbot/voice_chime         (std_msgs/String JSON)
  - /hydbot/safety_overrides    (std_msgs/String JSON from vision_depth_node)
  - /hydbot/ultrasonic_0..7/range (sensor_msgs/LaserScan)
  - /hydbot/cliff_ranges        (std_msgs/Float32MultiArray)
  - /hydbot/estop               (std_msgs/Bool)

Publications:
  - /cmd_vel                    (geometry_msgs/Twist — safe gated velocity to Gazebo / controller)
  - /hydbot/stm32_status        (std_msgs/String JSON — 4WS wheel angles/RPMs, shield status, UART CRC)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_HERE = Path(__file__).resolve()
for _parent in _HERE.parents:
    if (_parent / "sim_core").is_dir() and (_parent / "jetson_deploy").is_dir():
        if str(_parent) not in sys.path:
            sys.path.insert(0, str(_parent))
        break

from jetson_deploy.hydbot_runtime import (
    MAX_V_MPS,
    STM32UartProtocol,
    apply_stm32_safety_shield,
)
from sim_core.mujoco_env import WHEEL_NAMES, compute_4ws_wheel_commands

try:
    import serial as pyserial

    HAS_SERIAL = True
except ImportError:  # pragma: no cover
    pyserial = None  # type: ignore[assignment]
    HAS_SERIAL = False

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import Bool, Float32MultiArray, String

    HAS_ROS2 = True
except ImportError:  # pragma: no cover
    rclpy = None  # type: ignore[assignment]
    Node = object  # type: ignore[misc, assignment]
    qos_profile_sensor_data = None
    Twist = Any
    LaserScan = Any
    Bool = Any
    Float32MultiArray = Any
    String = Any
    HAS_ROS2 = False


class SafetyBridgeCore:
    """
    Pure-Python testable STM32 watchdog + safety shield + 4WS kinematics + binary UART framer.
    """

    def __init__(
        self,
        *,
        serial_port: str = "",
        baudrate: int = 460800,
        watchdog_timeout_s: float = 0.25,
        dead_ultra_idx: int = -1,
    ) -> None:
        self.watchdog_timeout_s = float(watchdog_timeout_s)
        self.dead_ultra_idx = int(dead_ultra_idx)
        self.stm32 = STM32UartProtocol()
        self._current_steer_rad = {w: 0.0 for w in WHEEL_NAMES}
        self._serial_handle: Any = None
        self.serial_port = serial_port

        if serial_port and HAS_SERIAL:
            try:
                self._serial_handle = pyserial.Serial(port=serial_port, baudrate=baudrate, timeout=0.01)
            except Exception:
                self._serial_handle = None

        self._raw_v = 0.0
        self._raw_w = 0.0
        self._last_cmd_ts = -999.0
        self._chime_active = False
        self._estop = False
        self._overrides: dict[str, Any] = {}
        self._ultra = [2.5] * 8
        self._cliffs = [0.16, 0.16, 0.16, 0.16]

    def set_raw_cmd(self, v_mps: float, omega_rps: float, now_s: float | None = None) -> None:
        self._raw_v = float(v_mps)
        self._raw_w = float(omega_rps)
        self._last_cmd_ts = time.monotonic() if now_s is None else float(now_s)

    def set_ultrasonic(self, idx: int, range_m: float) -> None:
        if 0 <= idx < 8:
            self._ultra[idx] = float(range_m)

    def set_cliffs(self, cliff_ranges_m: Sequence[float]) -> None:
        for i in range(min(4, len(cliff_ranges_m))):
            self._cliffs[i] = float(cliff_ranges_m[i])

    def set_overrides(self, payload: dict[str, Any]) -> None:
        self._overrides = dict(payload)

    def set_estop(self, active: bool) -> None:
        self._estop = bool(active)

    def set_chime(self, active: bool) -> None:
        self._chime_active = bool(active)

    def step_watchdog(self, now_s: float | None = None) -> dict[str, Any]:
        """Run 50 Hz safety watchdog, compute zero-scrub 4WS targets, emit 0xAA55 UART frame."""
        t_now = time.monotonic() if now_s is None else float(now_s)
        cmd_age_s = t_now - self._last_cmd_ts
        watchdog_tripped = cmd_age_s > self.watchdog_timeout_s

        v_in = 0.0 if watchdog_tripped else self._raw_v
        w_in = 0.0 if watchdog_tripped else self._raw_w

        glass_stop = bool(self._overrides.get("glass_hard_stop", False))
        flood_abort = bool(self._overrides.get("flood_nogo_abort", False))
        cliff_stop = bool(self._overrides.get("cliff_nogo_stop", False))
        max_spd = float(self._overrides.get("recommended_max_speed_mps", MAX_V_MPS))

        safe_v, safe_w, shield = apply_stm32_safety_shield(
            v_in,
            w_in,
            self._ultra,
            self._cliffs,
            dead_ultra_idx=self.dead_ultra_idx,
            glass_hard_stop=glass_stop,
            flood_nogo_abort=flood_abort,
            cliff_nogo_stop=cliff_stop,
            recommended_max_speed_mps=max_spd,
            estop=self._estop,
        )

        cmd_4ws = compute_4ws_wheel_commands(safe_v, safe_w, current_steer_rad=self._current_steer_rad)
        self._current_steer_rad = dict(cmd_4ws.steer_rad)

        pkt = self.stm32.encode_4ws_command(
            cmd_4ws,
            estop=self._estop or watchdog_tripped,
            voice_chime=self._chime_active,
            glass_stop=glass_stop,
            flood_abort=flood_abort,
            cliff_stop=cliff_stop,
            shield_intervened=bool(shield["intervened"] or watchdog_tripped),
        )
        if self._serial_handle is not None:
            try:
                self._serial_handle.write(pkt.raw_bytes)
            except Exception:
                pass

        return {
            "safe_v_mps": round(safe_v, 4),
            "safe_omega_rps": round(safe_w, 4),
            "watchdog_tripped": watchdog_tripped,
            "cmd_age_ms": round(min(cmd_age_s, 99.0) * 1000.0, 1),
            "estop": self._estop,
            "shield": shield,
            "four_ws_mode": cmd_4ws.mode,
            "steer_deg": {w: round(math.degrees(cmd_4ws.steer_rad[w]), 2) for w in WHEEL_NAMES},
            "wheel_rpm": {w: round(cmd_4ws.wheel_omega_rad_s[w] * 60.0 / (2.0 * math.pi), 2) for w in WHEEL_NAMES},
            "stm32_seq": pkt.seq,
            "stm32_crc16": f"0x{pkt.crc16:04X}",
            "stm32_packet_hex": pkt.hex_str,
            "uart_connected": self._serial_handle is not None,
        }

    def close(self) -> None:
        if self._serial_handle is not None:
            try:
                self._serial_handle.close()
            except Exception:
                pass


class SafetyBridgeNode(Node):  # type: ignore[misc]
    """ROS 2 50 Hz Safety Watchdog & STM32 4WS Bridge Node."""

    def __init__(self, serial_port: str = "", watchdog_timeout_s: float = 0.25) -> None:
        super().__init__("hydbot_safety_bridge_node")
        self.declare_parameter("serial_port", serial_port)
        self.declare_parameter("watchdog_timeout_s", watchdog_timeout_s)
        self.declare_parameter("bridge_hz", 50.0)

        sp = str(self.get_parameter("serial_port").value)
        wt = float(self.get_parameter("watchdog_timeout_s").value)
        hz = float(self.get_parameter("bridge_hz").value)

        self.core = SafetyBridgeCore(serial_port=sp, watchdog_timeout_s=wt)

        self.create_subscription(Twist, "/hydbot/raw_cmd_vel", self._on_raw_cmd, 10)
        self.create_subscription(String, "/hydbot/voice_chime", self._on_chime, 10)
        self.create_subscription(String, "/hydbot/safety_overrides", self._on_overrides, 10)
        self.create_subscription(Float32MultiArray, "/hydbot/cliff_ranges", self._on_cliffs, 10)
        self.create_subscription(Bool, "/hydbot/estop", self._on_estop, 10)
        for i in range(8):
            self.create_subscription(
                LaserScan,
                f"/hydbot/ultrasonic_{i}/range",
                lambda msg, idx=i: self._on_ultra(idx, msg),
                qos_profile_sensor_data,
            )

        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pub_status = self.create_publisher(String, "/hydbot/stm32_status", 10)

        self.create_timer(1.0 / max(1.0, hz), self._on_tick)
        self.get_logger().info(f"HydBot SafetyBridgeNode online ({hz:.0f} Hz, serial='{sp or 'SITL-loopback'}')")

    def _on_raw_cmd(self, msg: Any) -> None:
        self.core.set_raw_cmd(float(msg.linear.x), float(msg.angular.z))

    def _on_chime(self, msg: Any) -> None:
        try:
            d = json.loads(msg.data)
            self.core.set_chime(bool(d.get("active", False)))
        except Exception:
            self.core.set_chime(False)

    def _on_overrides(self, msg: Any) -> None:
        try:
            self.core.set_overrides(json.loads(msg.data))
        except Exception:
            pass

    def _on_cliffs(self, msg: Any) -> None:
        self.core.set_cliffs(list(msg.data))

    def _on_estop(self, msg: Any) -> None:
        self.core.set_estop(bool(msg.data))

    def _on_ultra(self, idx: int, msg: Any) -> None:
        valid = [float(r) for r in msg.ranges if math.isfinite(float(r)) and float(r) > 0.02]
        self.core.set_ultrasonic(idx, min(valid) if valid else 2.5)

    def _on_tick(self) -> None:
        st = self.core.step_watchdog()
        tw = Twist()
        tw.linear.x = float(st["safe_v_mps"])
        tw.angular.z = float(st["safe_omega_rps"])
        self.pub_cmd.publish(tw)

        out = String()
        out.data = json.dumps(st)
        self.pub_status.publish(out)

    def destroy_node(self) -> bool:
        self.core.close()
        return super().destroy_node()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="HydBot-4W ROS 2 STM32 Safety Bridge & 4WS Watchdog Node")
    parser.add_argument("--serial-port", default="", help="Optional STM32 UART path e.g. /dev/ttyTHS1")
    parser.add_argument("--watchdog-timeout-s", type=float, default=0.25)
    args, ros_args = parser.parse_known_args(argv)

    if not HAS_ROS2:
        print("[safety_bridge_node] rclpy not installed; running in pure-Python syntax/import validation mode.")
        return

    rclpy.init(args=ros_args)
    node = SafetyBridgeNode(serial_port=args.serial_port, watchdog_timeout_s=args.watchdog_timeout_s)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
