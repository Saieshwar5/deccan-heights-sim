#!/usr/bin/env python3
"""
HydBot-4W Live Local WebRTC/HTTP Telemetry, Camera Stream & Remote DAgger Teleop Bridge
(`jetson_deploy/webrtc_teleop_server.py`).

Zero extra third-party web framework dependencies — built cleanly on Python stdlib
`http.server.ThreadingHTTPServer` + `threading` + `Pillow` + `NumPy`.

Endpoints:
  GET  /                           -> Serves `docs/deccan_heights_teleop_console.html` directly
  GET  /api/fleet/status           -> Live 6-robot multi-world fleet JSON (battery, FSM, faults, alerts, costmap summary)
  GET  /api/robot/<id>/camera.jpg  -> Live JPEG camera frame with HUD telemetry overlay (real Cycles frames!)
  GET  /api/robot/<id>/mjpeg       -> Multipart live MJPEG camera stream
  POST /api/robot/<id>/teleop      -> < 200 ms WASD/joystick (v, omega), voice_chime, smart_locker, abort_flood, recall_lift, estop
  POST /api/robot/<id>/dagger_save -> Persists operator rescue trajectories cleanly into
                                      `training/demos/dagger_rescues/rescue_<timestamp>.npz` + JSON manifest!

Verification Self-Test (Windows sandbox localhost-safe — runs in a single process):
  .venv_gpu\\Scripts\\python.exe jetson_deploy/webrtc_teleop_server.py --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from PIL import Image, ImageDraw

from jetson_deploy.hydbot_runtime import (
    ACT_DIM,
    OBS_DIM,
    STM32UartProtocol,
    collect_v6_stereo_pairs,
)
from sim_core.mujoco_env import compute_4ws_wheel_commands
from sim_core.social_ops_engine import (
    HardwareFaultInjector,
    MissionOpsFSM,
    MissionState,
    POLITE_CHIME_PHRASE,
)


TELEOP_CONSOLE_HTML = REPO_ROOT / "docs" / "deccan_heights_teleop_console.html"
DEFAULT_DAGGER_DIR = REPO_ROOT / "training" / "demos" / "dagger_rescues"
DEFAULT_V6_DATASET_DIR = REPO_ROOT / "exports" / "blender_dataset_v6"


# =============================================================================
# LIVE 6-ROBOT MULTI-WORLD FLEET STATE & TELEOP CONTROLLER
# =============================================================================
@dataclass
class FleetRobotUnit:
    robot_id: str
    world_id: str
    world_label: str
    fault_profile: str
    battery_soc_pct: float
    x_m: float
    y_m: float
    yaw_rad: float
    v_mps: float = 0.0
    omega_rps: float = 0.0
    fsm: MissionOpsFSM = field(init=False)
    fault_injector: HardwareFaultInjector = field(init=False)
    stm32: STM32UartProtocol = field(init=False)
    alert_active: bool = True
    alert_text: str = ""
    cellular_online: bool = True
    offline_queue_len: int = 0
    teleop_engaged: bool = False
    last_chime_ts: float = 0.0
    last_four_ws_mode: str = "idle"
    last_stm32_hex: str = ""
    costmap_summary: dict[str, Any] = field(default_factory=dict)
    dagger_buffer: list[dict[str, Any]] = field(default_factory=list)
    ops_events: list[dict[str, Any]] = field(default_factory=list)
    camera_frames: list[np.ndarray] = field(default_factory=list)
    camera_idx: int = 0

    def __post_init__(self) -> None:
        self.fsm = MissionOpsFSM(
            robot_id=self.robot_id,
            world_id=self.world_id,
            mission_id=f"MSN-{self.robot_id[-2:]}-LIVE",
            active_fault=self.fault_profile,
        )
        self.fault_injector = HardwareFaultInjector(profile_name=self.fault_profile)
        self.stm32 = STM32UartProtocol()
        # Move FSM into active delivery navigation state
        self.fsm.step(0.1, cargo_loaded=True, cellular_online=self.cellular_online)
        self.fsm.step(0.1, route_assigned=True, cellular_online=self.cellular_online)


class FleetTeleopBridgeState:
    """Thread-safe state store for all 6 HydBot-4W units + DAgger trajectory persistence."""

    def __init__(
        self,
        dagger_dir: Path = DEFAULT_DAGGER_DIR,
        dataset_dir: Path = DEFAULT_V6_DATASET_DIR,
    ) -> None:
        self.lock = threading.RLock()
        self.dagger_dir = Path(dagger_dir)
        self.started_at = time.monotonic()
        self.saved_rescues: list[dict[str, Any]] = []
        self._world_images = self._preload_world_camera_frames(dataset_dir)
        self.robots: dict[str, FleetRobotUnit] = self._init_fleet()

    def _preload_world_camera_frames(self, dataset_dir: Path) -> dict[str, list[np.ndarray]]:
        world_imgs: dict[str, list[np.ndarray]] = {}
        pairs = collect_v6_stereo_pairs(dataset_dir)
        for rec in pairs:
            wname = rec["world"]
            if len(world_imgs.get(wname, [])) >= 3:
                continue
            try:
                arr = np.asarray(Image.open(rec["left"]).convert("RGB"), dtype=np.uint8)
                world_imgs.setdefault(wname, []).append(arr)
            except Exception:
                continue
        return world_imgs

    def _make_synthetic_cam_frame(self, robot_id: str, world_id: str) -> np.ndarray:
        h, w = 360, 640
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:150, :] = (20, 32, 54)
        img[150:, :] = (56, 62, 74)
        pil = Image.fromarray(img)
        dr = ImageDraw.Draw(pil)
        dr.line([(160, 360), (285, 150)], fill=(180, 195, 215), width=2)
        dr.line([(480, 360), (355, 150)], fill=(180, 195, 215), width=2)
        dr.rectangle([(240, 165), (400, 255)], outline=(56, 189, 248), width=2)
        dr.text((20, 14), f"{robot_id} | {world_id} | SYNTHETIC FALLBACK CAM", fill=(240, 248, 255))
        return np.asarray(pil, dtype=np.uint8)

    def _init_fleet(self) -> dict[str, FleetRobotUnit]:
        specs = [
            (
                "HydBot-01",
                "world_1_deccan_highrise",
                "World 1 — Mega High-Rise (F12 Hallway)",
                "nominal",
                79.2,
                3.1,
                0.0,
                "CHATTING CROWD BLOCKING F12 HALLWAY",
                True,
                {"nearest_obstacle_m": 1.32, "front_corridor_blocked": True, "flood_abort_cells": 0, "cliff_nogo_cells": 0, "slow_cells": 4},
            ),
            (
                "HydBot-02",
                "world_2_tight_midsize",
                "World 2 — Tight Mid-Size 85cm Lift",
                "flat_tire_pull",
                64.8,
                3.6,
                0.05,
                "FULL LIFT RETRY (Occ 86% > 72%) · FLAT TIRE PULL",
                True,
                {"nearest_obstacle_m": 0.92, "front_corridor_blocked": True, "flood_abort_cells": 0, "cliff_nogo_cells": 0, "slow_cells": 14},
            ),
            (
                "HydBot-03",
                "world_3_villa_community",
                "World 3 — Gated Villa Streets (Monsoon)",
                "dead_ultrasonic",
                52.4,
                3.0,
                0.0,
                "DEEP MONSOON FLOOD (6.8cm > 5cm) · OPEN DRAIN CLIFF",
                True,
                {"nearest_obstacle_m": 1.18, "front_corridor_blocked": True, "flood_abort_cells": 42, "cliff_nogo_cells": 18, "slow_cells": 28},
            ),
            (
                "HydBot-04",
                "world_4_luxury_glass_tower",
                "World 4 — Ultra-Luxury Glass & 6-Lift Bank",
                "summer_45c_derate",
                44.6,
                4.1,
                0.2,
                "RESIDENT NO-SHOW (OTP 240s) · REVOLVING GLASS",
                True,
                {"nearest_obstacle_m": 0.88, "front_corridor_blocked": True, "flood_abort_cells": 0, "cliff_nogo_cells": 0, "slow_cells": 19},
            ),
            (
                "HydBot-05",
                "world_5_heavy_renovation",
                "World 5 — Heavy Renovation Handover Tower",
                "shifting_25kg_load",
                58.1,
                3.2,
                0.0,
                "GUARD STOP PALM + SCAFFOLDING STUCK > 8s",
                True,
                {"nearest_obstacle_m": 1.05, "front_corridor_blocked": True, "flood_abort_cells": 0, "cliff_nogo_cells": 0, "slow_cells": 11},
            ),
            (
                "HydBot-06",
                "world_1_deccan_highrise",
                "World 1 — Cellar B2 Ramp & 4G Dead Zone",
                "low_battery_sag",
                14.5,
                2.4,
                -0.15,
                "LOW BATTERY SAG (14.5% < 18%) · B2 CELLAR 4G DEAD ZONE",
                False,
                {"nearest_obstacle_m": 1.65, "front_corridor_blocked": False, "flood_abort_cells": 0, "cliff_nogo_cells": 0, "slow_cells": 6},
            ),
        ]
        all_fallback = [img for imgs in self._world_images.values() for img in imgs]
        fleet: dict[str, FleetRobotUnit] = {}
        for rid, wid, wlbl, fault, soc, x0, y0, alert, online, cm in specs:
            unit = FleetRobotUnit(
                robot_id=rid,
                world_id=wid,
                world_label=wlbl,
                fault_profile=fault,
                battery_soc_pct=soc,
                x_m=x0,
                y_m=y0,
                yaw_rad=0.0,
                alert_active=True,
                alert_text=alert,
                cellular_online=online,
                offline_queue_len=0 if online else 3,
                costmap_summary=cm,
            )
            frames = self._world_images.get(wid) or all_fallback[:2]
            unit.camera_frames = list(frames) if frames else [self._make_synthetic_cam_frame(rid, wid)]
            fleet[rid] = unit
        return fleet

    def get_fleet_status(self) -> dict[str, Any]:
        with self.lock:
            robots_out = []
            active_alerts = 0
            for rid, u in self.robots.items():
                if u.alert_active:
                    active_alerts += 1
                robots_out.append({
                    "robot_id": u.robot_id,
                    "world_id": u.world_id,
                    "world_label": u.world_label,
                    "battery_soc_pct": round(u.battery_soc_pct, 1),
                    "fsm_state": u.fsm.state.value,
                    "hardware_fault": u.fault_profile,
                    "alert_active": u.alert_active,
                    "alert_text": u.alert_text,
                    "teleop_engaged": u.teleop_engaged,
                    "cellular_online": u.cellular_online,
                    "offline_queue_len": len(u.fsm.telemetry.offline_queue) + u.offline_queue_len,
                    "pose": {
                        "x_m": round(u.x_m, 3),
                        "y_m": round(u.y_m, 3),
                        "yaw_rad": round(u.yaw_rad, 4),
                    },
                    "velocity": {
                        "v_mps": round(u.v_mps, 3),
                        "omega_rps": round(u.omega_rps, 3),
                        "four_ws_mode": u.last_four_ws_mode,
                    },
                    "costmap_summary": dict(u.costmap_summary),
                    "dagger_buffered_frames": len(u.dagger_buffer),
                    "camera_url": f"/api/robot/{rid}/camera.jpg",
                })
            return {
                "schema_version": "6.1.0",
                "service": "hydbot_webrtc_teleop_bridge",
                "server_uptime_s": round(time.monotonic() - self.started_at, 2),
                "fleet_size": len(robots_out),
                "active_alerts": active_alerts,
                "saved_dagger_rescues": len(self.saved_rescues),
                "fleet": robots_out,
            }

    def render_camera_jpeg(self, robot_id: str, quality: int = 82) -> bytes | None:
        with self.lock:
            u = self.robots.get(robot_id)
            if u is None:
                return None
            base = u.camera_frames[u.camera_idx % len(u.camera_frames)]
            u.camera_idx = (u.camera_idx + 1) % len(u.camera_frames)
            pil = Image.fromarray(base.copy())
            dr = ImageDraw.Draw(pil)
            w, h = pil.size
            # Top semi-opaque telemetry bar
            dr.rectangle([(0, 0), (w, 28)], fill=(10, 18, 34))
            dr.text(
                (10, 8),
                f"{u.robot_id} | {u.fsm.state.value} | SOC {u.battery_soc_pct:.1f}% | v={u.v_mps:+.2f}m/s w={u.omega_rps:+.2f}r/s | {u.last_four_ws_mode}",
                fill=(226, 232, 240),
            )
            # Bottom status / alert banner
            banner_col = (153, 27, 27) if u.alert_active else (6, 95, 70)
            dr.rectangle([(0, h - 24), (w, h)], fill=banner_col)
            banner_txt = f"ALERT: {u.alert_text}" if u.alert_active else f"NOMINAL | {u.world_label}"
            dr.text((10, h - 18), banner_txt[:95], fill=(255, 255, 255))
            if time.monotonic() - u.last_chime_ts < 2.5:
                dr.rectangle([(w - 170, 32), (w - 8, 54)], fill=(5, 150, 105))
                dr.text((w - 162, 38), "VOICE CHIME ACTIVE", fill=(255, 255, 255))

            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=quality)
            return buf.getvalue()

    def apply_teleop_command(self, robot_id: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        t0 = time.perf_counter()
        with self.lock:
            u = self.robots.get(robot_id)
            if u is None:
                return None

            u.teleop_engaged = True
            now_s = round(time.monotonic() - self.started_at, 3)

            # Parse velocity from direct (v, omega), WASD dict, or joystick dict
            v_cmd = float(payload.get("v", u.v_mps))
            w_cmd = float(payload.get("omega", u.omega_rps))
            if "wasd" in payload and isinstance(payload["wasd"], dict):
                kd = payload["wasd"]
                v_cmd = (0.75 if kd.get("w") else 0.0) - (0.55 if kd.get("s") else 0.0)
                w_cmd = (0.85 if kd.get("a") else 0.0) - (0.85 if kd.get("d") else 0.0)
            if "joystick" in payload and isinstance(payload["joystick"], dict):
                jd = payload["joystick"]
                v_cmd = float(jd.get("vx", 0.0)) * 1.15
                w_cmd = -float(jd.get("vy", 0.0)) * 1.05

            estop = bool(payload.get("estop", False))
            if estop:
                v_cmd, w_cmd = 0.0, 0.0
                u.ops_events.append({"t": now_s, "action": "HARD_ESTOP"})

            v_cmd = max(-1.35, min(1.35, v_cmd))
            w_cmd = max(-1.20, min(1.20, w_cmd))

            # Ops intervention flags
            chime = bool(payload.get("voice_chime", False))
            actions_applied: list[str] = []
            if chime:
                u.last_chime_ts = time.monotonic()
                u.ops_events.append({"t": now_s, "action": "PLAY_POLITE_VOICE_CHIME", "phrase": POLITE_CHIME_PHRASE})
                actions_applied.append("voice_chime")

            if bool(payload.get("smart_locker", False)):
                u.fsm._transition(MissionState.SMART_LOCKER_FALLBACK, "teleop_operator_smart_locker_override")
                u.fsm._log_sms("resident", "SMART_LOCKER_OTP_SMS", "Parcel routed to Tower Smart Locker #B4.")
                u.alert_active = False
                u.alert_text = "ROUTING TO SMART LOCKER · OTP SMS SENT"
                u.ops_events.append({"t": now_s, "action": "SMART_LOCKER_FALLBACK"})
                actions_applied.append("smart_locker")

            if bool(payload.get("abort_flood", False)):
                u.fsm.step(0.1, flood_water_depth_cm=7.2, progress_mps=0.2, cellular_online=u.cellular_online)
                v_cmd = min(0.0, v_cmd)
                u.alert_active = False
                u.alert_text = "DEEP FLOOD ABORTED · DRY REROUTE ACTIVE"
                u.ops_events.append({"t": now_s, "action": "FLOOD_ABORT_REROUTE"})
                actions_applied.append("abort_flood")

            if bool(payload.get("recall_lift", False)):
                u.fsm._transition(MissionState.LIFT_CALL, "teleop_recalled_next_clear_lift")
                u.alert_active = False
                u.alert_text = "RECALLED NEXT CLEAR LIFT CABIN"
                u.ops_events.append({"t": now_s, "action": "RECALL_NEXT_LIFT"})
                actions_applied.append("recall_lift")

            if bool(payload.get("release_teleop", False)):
                u.teleop_engaged = False
                u.fsm.resolve_teleop(MissionState.NAVIGATE, "teleop_released_to_autonomy")
                actions_applied.append("release_teleop")

            # Kinematic integration + fault model + zero-scrub 4WS + STM32 binary frame
            dt = float(payload.get("dt", 0.1))
            dt = max(0.01, min(0.5, dt))
            f_ctrl = u.fault_injector.apply_to_control(v_cmd, w_cmd, dt=dt)
            u.v_mps = float(f_ctrl["v_actual_mps"])
            u.omega_rps = float(f_ctrl["omega_actual_rps"])
            u.yaw_rad = (u.yaw_rad + u.omega_rps * dt + math.pi) % (2.0 * math.pi) - math.pi
            u.x_m += u.v_mps * math.cos(u.yaw_rad) * dt
            u.y_m += u.v_mps * math.sin(u.yaw_rad) * dt
            u.battery_soc_pct = max(5.0, u.battery_soc_pct - abs(u.v_mps) * 0.004)

            cmd_4ws = compute_4ws_wheel_commands(v_cmd, w_cmd)
            u.last_four_ws_mode = cmd_4ws.mode
            pkt = u.stm32.encode_4ws_command(
                cmd_4ws,
                estop=estop,
                voice_chime=chime,
                flood_abort=bool(payload.get("abort_flood", False)),
                teleop_override=u.teleop_engaged,
            )
            u.last_stm32_hex = pkt.hex_str

            # Synthesize 224-dim observation snapshot + 3D action for DAgger retraining
            obs_vec = self._encode_teleop_obs_224(u, chime)
            act_vec = [
                max(-1.0, min(1.0, v_cmd / 1.35)),
                max(-1.0, min(1.0, w_cmd / 1.20)),
                1.0 if chime else -1.0,
            ]
            u.dagger_buffer.append({
                "t": now_s,
                "obs": obs_vec,
                "action": act_vec,
                "pose": [round(u.x_m, 4), round(u.y_m, 4), round(u.yaw_rad, 4)],
                "fsm_state": u.fsm.state.value,
            })

            ack_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "ok": True,
                "robot_id": u.robot_id,
                "ack_latency_ms": round(ack_ms, 3),
                "within_200ms_sla": ack_ms < 200.0,
                "cmd_applied": {"v_mps": round(v_cmd, 4), "omega_rps": round(w_cmd, 4), "voice_chime": chime, "estop": estop},
                "actual_motion": {"v_mps": round(u.v_mps, 4), "omega_rps": round(u.omega_rps, 4)},
                "four_ws_mode": cmd_4ws.mode,
                "stm32_packet_hex": pkt.hex_str,
                "fsm_state": u.fsm.state.value,
                "actions_applied": actions_applied,
                "dagger_buffered_frames": len(u.dagger_buffer),
            }

    @staticmethod
    def _encode_teleop_obs_224(u: FleetRobotUnit, chime: bool) -> list[float]:
        """Build a 224-dim normalized observation vector (56x4) compatible with v6 policy retraining."""
        f = np.zeros(56, dtype=np.float32)
        nearest = float(u.costmap_summary.get("nearest_obstacle_m", 3.0))
        f[0:16] = np.clip(2.0 * (nearest / 10.0) - 1.0, -1.0, 1.0)
        f[22:30] = np.clip(2.0 * (min(2.5, nearest) / 2.5) - 1.0, -1.0, 1.0)
        f[30:34] = -0.84  # nominal 0.16 m downward floor distance
        f[34] = float(np.clip(u.v_mps / 1.35, -1.0, 1.0))
        f[35] = float(np.clip(u.omega_rps / 1.20, -1.0, 1.0))
        f[45] = 1.0 if u.costmap_summary.get("flood_abort_cells", 0) > 0 else -1.0
        f[54] = 1.0 if chime else -1.0
        return np.tile(f, 4).astype(np.float32).tolist()

    def save_dagger_rescue(self, robot_id: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        with self.lock:
            u = self.robots.get(robot_id)
            if u is None:
                return None

            # Use live accumulated buffer OR explicitly posted trajectory frames
            records = list(u.dagger_buffer)
            if not records and isinstance(payload.get("trajectory"), list) and payload["trajectory"]:
                for idx, item in enumerate(payload["trajectory"]):
                    obs_v = item.get("obs") or self._encode_teleop_obs_224(u, False)
                    act_v = item.get("action") or [
                        float(item.get("v_cmd", 0.0)) / 1.35,
                        float(item.get("omega_cmd", 0.0)) / 1.20,
                        1.0 if item.get("voice_chime") else -1.0,
                    ]
                    records.append({
                        "t": float(item.get("t", idx * 0.1)),
                        "obs": obs_v,
                        "action": act_v,
                        "pose": [float(item.get("x", u.x_m)), float(item.get("y", u.y_m)), float(item.get("yaw", u.yaw_rad))],
                        "fsm_state": str(item.get("fsm", u.fsm.state.value)),
                    })

            if not records:
                # Guarantee at least a snapshot frame if operator clicks Save immediately
                records.append({
                    "t": round(time.monotonic() - self.started_at, 3),
                    "obs": self._encode_teleop_obs_224(u, False),
                    "action": [0.0, 0.0, -1.0],
                    "pose": [round(u.x_m, 4), round(u.y_m, 4), round(u.yaw_rad, 4)],
                    "fsm_state": u.fsm.state.value,
                })

            obs_arr = np.asarray([r["obs"] for r in records], dtype=np.float32).reshape(-1, OBS_DIM)
            act_arr = np.asarray([r["action"] for r in records], dtype=np.float32).reshape(-1, ACT_DIM)
            ts_arr = np.asarray([r["t"] for r in records], dtype=np.float32)
            pose_arr = np.asarray([r["pose"] for r in records], dtype=np.float32).reshape(-1, 3)
            ep_ids = np.zeros(len(records), dtype=np.int32)

            self.dagger_dir.mkdir(parents=True, exist_ok=True)
            ts_tag = time.strftime("%Y%m%d_%H%M%S", time.gmtime()) + f"_{int((time.time() % 1.0) * 1000):03d}"
            npz_path = self.dagger_dir / f"rescue_{ts_tag}.npz"
            json_path = self.dagger_dir / f"rescue_{ts_tag}.json"

            np.savez_compressed(
                npz_path,
                obs=obs_arr,
                actions=act_arr,
                timestamps=ts_arr,
                poses=pose_arr,
                episode_ids=ep_ids,
            )
            npz_bytes = npz_path.stat().st_size
            sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()

            manifest = {
                "schema_version": "6.1.0",
                "rescue_id": f"rescue_{ts_tag}",
                "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "robot_id": u.robot_id,
                "world_id": u.world_id,
                "hardware_fault": u.fault_profile,
                "fsm_state": u.fsm.state.value,
                "operator_note": str(payload.get("operator_note", "remote_webrtc_dagger_rescue")),
                "frame_count": int(len(records)),
                "obs_shape": list(obs_arr.shape),
                "actions_shape": list(act_arr.shape),
                "ops_events": list(u.ops_events),
                "npz_file": str(npz_path),
                "npz_bytes": int(npz_bytes),
                "npz_sha256": sha,
            }
            json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            # Reset live recording buffer after clean persistence
            u.dagger_buffer.clear()
            u.ops_events.clear()
            self.saved_rescues.append(manifest)
            return {
                "ok": True,
                "manifest_file": str(json_path),
                **manifest,
            }


# =============================================================================
# HTTP REQUEST HANDLER (STDLIB ONLY)
# =============================================================================
_RE_CAMERA_JPG = re.compile(r"^/api/robot/([^/]+)/camera\.jpg$")
_RE_CAMERA_MJPEG = re.compile(r"^/api/robot/([^/]+)/mjpeg$")
_RE_TELEOP = re.compile(r"^/api/robot/([^/]+)/teleop$")
_RE_DAGGER_SAVE = re.compile(r"^/api/robot/([^/]+)/dagger_save$")


def make_teleop_handler(state: FleetTeleopBridgeState, console_html_path: Path = TELEOP_CONSOLE_HTML):
    class TeleopRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep stdout clean during self-test & production polling
            return

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, data: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self._send_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8")) if raw else {}

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = urlparse(self.path).path

            if path in ("/", "/index.html"):
                if not console_html_path.exists():
                    self._send_json({"error": f"Console HTML missing: {console_html_path}"}, HTTPStatus.NOT_FOUND)
                    return
                html_bytes = console_html_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self._send_cors()
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if path == "/api/fleet/status":
                self._send_json(state.get_fleet_status())
                return

            m_jpg = _RE_CAMERA_JPG.match(path)
            if m_jpg:
                rid = m_jpg.group(1)
                jpg = state.render_camera_jpeg(rid)
                if jpg is None:
                    self._send_json({"error": f"Unknown robot_id '{rid}'"}, HTTPStatus.NOT_FOUND)
                    return
                self.send_response(HTTPStatus.OK)
                self._send_cors()
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return

            m_mjpeg = _RE_CAMERA_MJPEG.match(path)
            if m_mjpeg:
                rid = m_mjpeg.group(1)
                if rid not in state.robots:
                    self._send_json({"error": f"Unknown robot_id '{rid}'"}, HTTPStatus.NOT_FOUND)
                    return
                boundary = "hydbotframe"
                self.send_response(HTTPStatus.OK)
                self._send_cors()
                self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary}")
                self.end_headers()
                try:
                    for _ in range(300):
                        frame = state.render_camera_jpeg(rid, quality=75)
                        if frame is None:
                            break
                        part = (
                            f"--{boundary}\r\n"
                            f"Content-Type: image/jpeg\r\n"
                            f"Content-Length: {len(frame)}\r\n\r\n"
                        ).encode("ascii") + frame + b"\r\n"
                        self.wfile.write(part)
                        self.wfile.flush()
                        time.sleep(0.10)
                except (BrokenPipeError, ConnectionResetError):
                    return
                return

            self._send_json({"error": f"Endpoint not found: {path}"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                payload = self._read_json_body()
            except Exception as exc:
                self._send_json({"error": f"Invalid JSON payload: {exc}"}, HTTPStatus.BAD_REQUEST)
                return

            m_tel = _RE_TELEOP.match(path)
            if m_tel:
                rid = m_tel.group(1)
                res = state.apply_teleop_command(rid, payload)
                if res is None:
                    self._send_json({"error": f"Unknown robot_id '{rid}'"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(res)
                return

            m_dag = _RE_DAGGER_SAVE.match(path)
            if m_dag:
                rid = m_dag.group(1)
                res = state.save_dagger_rescue(rid, payload)
                if res is None:
                    self._send_json({"error": f"Unknown robot_id '{rid}'"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(res)
                return

            self._send_json({"error": f"Endpoint not found: {path}"}, HTTPStatus.NOT_FOUND)

    return TeleopRequestHandler


def create_teleop_server(
    host: str = "127.0.0.1",
    port: int = 8095,
    dagger_dir: Path = DEFAULT_DAGGER_DIR,
) -> tuple[ThreadingHTTPServer, FleetTeleopBridgeState]:
    state = FleetTeleopBridgeState(dagger_dir=dagger_dir)
    handler_cls = make_teleop_handler(state)
    server = ThreadingHTTPServer((host, port), handler_cls)
    return server, state


# =============================================================================
# SELF-TEST (SINGLE-PROCESS EPHEMERAL LOCALHOST SERVER PROBE)
# =============================================================================
def _http_call(url: str, method: str = "GET", json_body: dict[str, Any] | None = None) -> tuple[int, dict[str, str], bytes, float]:
    data = json.dumps(json_body).encode("utf-8") if json_body is not None else None
    headers = {"Connection": "close"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.perf_counter()
    with opener.open(req, timeout=5.0) as resp:
        body = resp.read()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return int(resp.status), dict(resp.headers), body, elapsed_ms


def run_self_test(dagger_dir: Path = DEFAULT_DAGGER_DIR) -> dict[str, Any]:
    server, _state = create_teleop_server(host="127.0.0.1", port=0, dagger_dir=dagger_dir)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    checks: dict[str, Any] = {}
    try:
        # 1. GET / -> Teleop HTML Console
        st_html, hdr_html, body_html, ms_html = _http_call(f"{base}/")
        checks["get_root_console_html"] = {
            "passed": bool(st_html == 200 and b"DeccanHeights_Sim v6" in body_html and len(body_html) > 10000),
            "status": st_html,
            "bytes": len(body_html),
            "rtt_ms": round(ms_html, 2),
        }

        # 2. GET /api/fleet/status -> 6-robot multi-world fleet JSON
        st_fl, _, body_fl, ms_fl = _http_call(f"{base}/api/fleet/status")
        fl_json = json.loads(body_fl.decode("utf-8"))
        checks["get_fleet_status"] = {
            "passed": bool(st_fl == 200 and fl_json.get("fleet_size") == 6 and len(fl_json.get("fleet", [])) == 6),
            "status": st_fl,
            "fleet_size": fl_json.get("fleet_size"),
            "active_alerts": fl_json.get("active_alerts"),
            "rtt_ms": round(ms_fl, 2),
        }

        # 3. GET /api/robot/HydBot-01/camera.jpg -> real live JPEG stream frame
        st_cam, hdr_cam, body_cam, ms_cam = _http_call(f"{base}/api/robot/HydBot-01/camera.jpg")
        cam_im = Image.open(io.BytesIO(body_cam))
        cam_size = cam_im.size
        checks["get_robot_camera_jpg"] = {
            "passed": bool(st_cam == 200 and body_cam[:2] == b"\xff\xd8" and cam_size[0] >= 320 and len(body_cam) > 2000),
            "status": st_cam,
            "content_type": hdr_cam.get("Content-Type"),
            "resolution": list(cam_size),
            "jpeg_bytes": len(body_cam),
            "rtt_ms": round(ms_cam, 2),
        }

        # 4. POST /api/robot/HydBot-01/teleop -> (v, omega), voice_chime, smart_locker, abort_flood, recall_lift
        teleop_cmds = [
            {"v": 0.65, "omega": 0.25, "voice_chime": True},
            {"v": 0.55, "omega": -0.15, "recall_lift": True},
            {"v": 0.0, "omega": 0.0, "abort_flood": True},
            {"v": 0.40, "omega": 0.0, "smart_locker": True},
        ]
        teleop_rtts: list[float] = []
        last_tel_json: dict[str, Any] = {}
        all_tel_ok = True
        for cmd in teleop_cmds:
            st_t, _, body_t, ms_t = _http_call(f"{base}/api/robot/HydBot-01/teleop", method="POST", json_body=cmd)
            tj = json.loads(body_t.decode("utf-8"))
            teleop_rtts.append(ms_t)
            last_tel_json = tj
            if not (st_t == 200 and tj.get("ok") and ms_t < 200.0):
                all_tel_ok = False
        checks["post_robot_teleop"] = {
            "passed": bool(all_tel_ok and last_tel_json.get("dagger_buffered_frames") == len(teleop_cmds)),
            "commands_sent": len(teleop_cmds),
            "max_rtt_ms": round(max(teleop_rtts), 2),
            "mean_rtt_ms": round(sum(teleop_rtts) / len(teleop_rtts), 2),
            "within_200ms_sla": max(teleop_rtts) < 200.0,
            "final_fsm_state": last_tel_json.get("fsm_state"),
            "buffered_frames": last_tel_json.get("dagger_buffered_frames"),
        }

        # 5. POST /api/robot/HydBot-01/dagger_save -> verifies saved .npz + JSON manifest
        st_dg, _, body_dg, ms_dg = _http_call(
            f"{base}/api/robot/HydBot-01/dagger_save",
            method="POST",
            json_body={"operator_note": "self_test_crowd_chime_and_locker_rescue"},
        )
        dg_json = json.loads(body_dg.decode("utf-8"))
        npz_file = Path(dg_json["npz_file"])
        manifest_file = Path(dg_json["manifest_file"])
        npz_valid = False
        obs_shape: list[int] = []
        act_shape: list[int] = []
        if npz_file.exists() and manifest_file.exists():
            with np.load(npz_file) as data:
                obs_shape = list(data["obs"].shape)
                act_shape = list(data["actions"].shape)
                npz_valid = bool(obs_shape == [len(teleop_cmds), OBS_DIM] and act_shape == [len(teleop_cmds), ACT_DIM])

        checks["post_robot_dagger_save"] = {
            "passed": bool(st_dg == 200 and dg_json.get("ok") and npz_valid),
            "status": st_dg,
            "rtt_ms": round(ms_dg, 2),
            "frame_count": dg_json.get("frame_count"),
            "obs_shape": obs_shape,
            "actions_shape": act_shape,
            "npz_file": str(npz_file),
            "manifest_file": str(manifest_file),
            "npz_bytes": dg_json.get("npz_bytes"),
        }
    finally:
        server.shutdown()
        server.server_close()

    overall = all(c["passed"] for c in checks.values())
    return {
        "overall_pass": overall,
        "port_used": port,
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="HydBot-4W Local WebRTC/HTTP Telemetry & Remote DAgger Teleop Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8095, help="Bind port (default: 8095)")
    parser.add_argument("--dagger-dir", default=str(DEFAULT_DAGGER_DIR), help="Directory for DAgger rescue .npz clips")
    parser.add_argument("--self-test", action="store_true", help="Run full in-process HTTP endpoint self-test & exit")
    args = parser.parse_args()

    if args.self_test:
        res = run_self_test(dagger_dir=Path(args.dagger_dir))
        print("=" * 80)
        print("  HydBot-4W WebRTC/HTTP Teleop & DAgger Bridge — Self-Test")
        print("=" * 80)
        for name, detail in res["checks"].items():
            tag = "PASS" if detail["passed"] else "FAIL"
            print(f"  [{tag}] {name:24s} | {json.dumps(detail)}")
        print("-" * 80)
        print(f"  OVERALL STATUS: {'PASS' if res['overall_pass'] else 'FAIL'}")
        print("=" * 80)
        if not res["overall_pass"]:
            raise SystemExit(1)
        return

    server, _ = create_teleop_server(host=args.host, port=args.port, dagger_dir=Path(args.dagger_dir))
    print(f"[HydBot-Teleop] Serving Teleop Console + Fleet API at http://{args.host}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[HydBot-Teleop] Shutting down server...")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
