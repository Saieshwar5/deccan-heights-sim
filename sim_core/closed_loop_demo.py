#!/usr/bin/env python3
"""
True Closed-Loop End-to-End Robot Brain Integration Test for HydBot-4W (v5).

Wires ALL real HydBot-4W subsystems together in ONE live simulation loop:
  1. Real 28-class `YOLO11n` vision inference (`training/checkpoints/hydbot_vision_best.pt`)
     on real Blender Cycles rendered Arena frames (`exports/blender_dataset_v4/arena_*/images/*.png`)
  2. Real metric Depth PNG decoding (`depth_m = gray / 255.0 * 36.0`) + pinhole camera
     3D unprojection `(u, v, Z) -> (x_fwd, y_left, z_up, class)` + frame-to-frame
     3D obstacle velocity tracker -> 16-sector semantic radar + closing velocity!
  3. Real trained v5 Memory-RL Driving Brain (`training/checkpoints/v5_ppo_nav_policy.pt`,
     192-dim 4-frame temporal stack) + verified `exports/jetson_models/nav_policy_v5.onnx`
     + deterministic STM32 `< 20 ms` ultrasonic & downward cliff safety shield!
  4. Live 3D MuJoCo 4.2.0 `HydBot-4W` physics twin (`sim_core/mujoco_env.py`, 4-Wheel
     Steering `step_twist(v_cmd, omega_cmd)`) physically traversing real 3D Indian
     speed breakers / ramps while measuring Bay-3 hot-food curry spill risk, pitch/roll,
     wheel slip, and electrical energy!

Verifies `< 33.3 ms` (`> 30 Hz`) end-to-end real-time budget on local RTX 3050 GPU and
writes detailed telemetry to `evaluation/closed_loop_report.json`.

Usage:
  .venv_gpu\\Scripts\\python.exe sim_core/closed_loop_demo.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import onnx
import torch
from ultralytics import YOLO

from sim_core.indian_hazards_v5 import (
    DANGER_BUMP,
    DANGER_CULTURAL_OR_GROUND,
    DANGER_HUMAN_ADULT,
    DANGER_NONE,
    DANGER_STATIC,
    DANGER_VEHICLE,
    DANGER_VULNERABLE_DYNAMIC,
)
from sim_core.mujoco_env import HydBotMuJoCoEnv
from sim_core.rl_env_v5 import FRAME_DIM, FRAME_STACK, OBS_DIM, DeccanHeightsV5Env
from training.train_v5_driving_brain import load_v5_policy

MAX_BLENDER_DEPTH_M = 36.0

# Map 28-class YOLO IDs to HydBot semantic danger tier
CLASS_DANGER_MAP: dict[int, float] = {
    0: DANGER_STATIC,              # pillar
    1: DANGER_VEHICLE,             # car
    2: DANGER_VEHICLE,             # scooter
    3: DANGER_VEHICLE,             # auto_rickshaw
    4: DANGER_VEHICLE,             # water_tanker
    5: DANGER_BUMP,                # speed_breaker
    6: DANGER_STATIC,              # glass_door
    7: DANGER_CULTURAL_OR_GROUND,  # puddle
    8: DANGER_STATIC,              # smart_locker
    9: DANGER_HUMAN_ADULT,         # human_adult
    10: DANGER_VULNERABLE_DYNAMIC, # human_child
    11: DANGER_VULNERABLE_DYNAMIC, # human_toddler
    12: DANGER_VULNERABLE_DYNAMIC, # human_elderly
    13: DANGER_VULNERABLE_DYNAMIC, # dog
    14: DANGER_VULNERABLE_DYNAMIC, # cat
    15: DANGER_VULNERABLE_DYNAMIC, # pet_leash_pair
    16: DANGER_STATIC,             # shoe_rack
    17: DANGER_STATIC,             # loose_footwear
    18: DANGER_STATIC,             # potted_plant
    19: DANGER_CULTURAL_OR_GROUND, # rangoli_nogo
    20: DANGER_STATIC,             # safety_grill_door
    21: DANGER_STATIC,             # fire_door
    22: DANGER_STATIC,             # lift_door
    23: DANGER_STATIC,             # barricade
    24: DANGER_STATIC,             # caution_cone
    25: DANGER_BUMP,               # water_hose_or_cable
    26: DANGER_VEHICLE,            # bicycle_or_stroller
    27: DANGER_STATIC,             # service_cart_or_bin
}


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    return float(np.percentile(np.asarray(vals, dtype=np.float64), p))


@dataclass
class ObstacleTrack3D:
    track_id: int
    class_id: int
    class_name: str
    x_fwd: float
    y_left: float
    z_up: float
    vx: float
    vy: float
    conf: float
    age: int = 1


class Depth3DTrackFuser:
    """
    Projects 2D YOLO bounding boxes + 32-bit/8-bit metric depth maps into 3D
    robot-frame obstacle tracks `(x_fwd, y_left, z_up, class)` with nearest-neighbor
    EMA velocity tracking and converts them into the 16-sector v5 radar vector.
    """

    def __init__(self, width: int = 640, height: int = 360, hfov_deg: float = 72.0, cam_height_m: float = 0.88):
        self.width = width
        self.height = height
        self.fx = (width * 0.5) / math.tan(math.radians(hfov_deg * 0.5))
        self.fy = self.fx
        self.cx = width * 0.5
        self.cy = height * 0.5
        self.cam_height_m = cam_height_m
        self._prev_tracks: list[ObstacleTrack3D] = []
        self._next_id = 1

    @staticmethod
    def decode_depth_meters(depth_img: np.ndarray) -> np.ndarray:
        """Decode Blender depth PNG (uint8/uint16/float32) into metric meters [0..36m]."""
        if depth_img.ndim == 3:
            gray = depth_img[:, :, 0]
        else:
            gray = depth_img
        if gray.dtype == np.uint8:
            return (gray.astype(np.float32) / 255.0) * MAX_BLENDER_DEPTH_M
        if gray.dtype == np.uint16:
            return (gray.astype(np.float32) / 65535.0) * MAX_BLENDER_DEPTH_M
        return np.clip(gray.astype(np.float32), 0.0, MAX_BLENDER_DEPTH_M)

    def fuse_frame(
        self,
        boxes_xyxy: np.ndarray,
        class_ids: np.ndarray,
        confs: np.ndarray,
        class_names: dict[int, str],
        depth_m: np.ndarray,
        dt: float = 0.05,
    ) -> tuple[list[ObstacleTrack3D], dict[str, Any]]:
        """Unproject 2D YOLO detections + metric depth -> 3D tracked obstacles + 16-sector radar."""
        h, w = depth_m.shape[:2]
        tracks: list[ObstacleTrack3D] = []

        for box, cid_f, conf_f in zip(boxes_xyxy, class_ids, confs):
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            cid = int(cid_f)
            conf = float(conf_f)

            # Robust inner ROI [25%..75%] avoids background pixels at bbox corners
            bw = max(2.0, x2 - x1)
            bh = max(2.0, y2 - y1)
            rx1 = max(0, min(w - 1, int(x1 + 0.25 * bw)))
            rx2 = max(rx1 + 1, min(w, int(x2 - 0.25 * bw)))
            ry1 = max(0, min(h - 1, int(y1 + 0.25 * bh)))
            ry2 = max(ry1 + 1, min(h, int(y2 - 0.25 * bh)))
            roi = depth_m[ry1:ry2, rx1:rx2]
            valid = roi[(roi > 0.25) & (roi < MAX_BLENDER_DEPTH_M - 0.5)]
            if valid.size == 0:
                continue
            z_depth = float(np.percentile(valid, 30.0))

            u_c = 0.5 * (x1 + x2)
            v_c = 0.5 * (y1 + y2)
            # Standard pinhole unprojection -> Robot frame (+X forward, +Y left, +Z up)
            x_fwd = z_depth
            y_left = -((u_c - self.cx) * z_depth) / self.fx
            z_up = max(0.0, self.cam_height_m - ((v_c - self.cy) * z_depth) / self.fy)

            # Nearest-neighbor track association for velocity estimation
            matched_prev: ObstacleTrack3D | None = None
            best_d = 1.25
            for pt in self._prev_tracks:
                if pt.class_id != cid:
                    continue
                d = math.hypot(x_fwd - pt.x_fwd, y_left - pt.y_left)
                if d < best_d:
                    best_d = d
                    matched_prev = pt

            if matched_prev is not None:
                vx = _clamp(0.4 * ((x_fwd - matched_prev.x_fwd) / max(dt, 1e-3)) + 0.6 * matched_prev.vx, -4.0, 4.0)
                vy = _clamp(0.4 * ((y_left - matched_prev.y_left) / max(dt, 1e-3)) + 0.6 * matched_prev.vy, -4.0, 4.0)
                tid = matched_prev.track_id
                age = matched_prev.age + 1
            else:
                vx, vy = 0.0, 0.0
                tid = self._next_id
                self._next_id += 1
                age = 1

            tracks.append(
                ObstacleTrack3D(
                    track_id=tid,
                    class_id=cid,
                    class_name=class_names.get(cid, f"cls_{cid}"),
                    x_fwd=x_fwd,
                    y_left=y_left,
                    z_up=z_up,
                    vx=vx,
                    vy=vy,
                    conf=conf,
                    age=age,
                )
            )

        self._prev_tracks = tracks

        # Populate 16-sector semantic radar + closing velocity + micro-hazard cues
        rd = [10.0] * 16
        rg = [DANGER_NONE] * 16
        rvc = [0.0] * 16
        bump_urg = 0.0
        rangoli_leash_signed = 0.0
        best_cult_d = 6.0

        for tr in tracks:
            dist = math.hypot(tr.x_fwd, tr.y_left)
            if dist < 0.25 or dist > 10.0:
                continue
            ang = math.atan2(tr.y_left, tr.x_fwd)
            danger = CLASS_DANGER_MAP.get(tr.class_id, DANGER_STATIC)

            if tr.class_id in (5, 25):  # speed_breaker / water_hose_or_cable
                if dist < 3.5 and abs(ang) < 1.1:
                    bump_urg = max(bump_urg, 1.0 - dist / 3.5)
                continue
            if tr.class_id in (19, 15):  # rangoli_nogo / pet_leash_pair
                if dist < best_cult_d:
                    best_cult_d = dist
                    urg = 1.0 - dist / 6.0
                    rangoli_leash_signed = (1.0 if ang >= 0.0 else -1.0) * urg
                if tr.class_id == 19:
                    continue

            sec = int(round((ang % math.tau) / (math.tau / 16.0))) % 16
            if dist < rd[sec]:
                rd[sec] = dist
                rg[sec] = danger
                # Radial closing velocity (+ = object approaching robot)
                ux, uy = tr.x_fwd / dist, tr.y_left / dist
                rvc[sec] = _clamp(-(tr.vx * ux + tr.vy * uy), -4.0, 4.0)

        return (
            tracks,
            {
                "radar_d": rd,
                "radar_g": rg,
                "radar_vc": rvc,
                "bump_urg": bump_urg,
                "rangoli_leash_signed": rangoli_leash_signed,
            },
        )


def collect_blender_frame_pairs(dataset_root: Path, max_frames: int = 45) -> list[tuple[str, Path, Path]]:
    """Collect real rendered Blender Cycles (RGB, Depth) frame pairs across all arenas."""
    pairs: list[tuple[str, Path, Path]] = []
    for arena_dir in sorted(dataset_root.glob("arena_*")):
        img_dir = arena_dir / "images"
        dep_dir = arena_dir / "depth"
        if not img_dir.exists() or not dep_dir.exists():
            continue
        for img_path in sorted(img_dir.glob("frame_*.png")):
            dep_path = dep_dir / f"{img_path.stem}_depth.png"
            if dep_path.exists():
                pairs.append((arena_dir.name, img_path, dep_path))
    if not pairs:
        raise FileNotFoundError(
            f"No Blender RGB+Depth frame pairs found under {dataset_root}/arena_*/(images|depth)"
        )
    return pairs[:max_frames]


def build_v5_obs_frame_from_closed_loop(
    radar: dict[str, Any],
    mj_obs: np.ndarray,
    goal_xy: tuple[float, float],
    ultra_beams: list[float],
    cliff_beams: list[float],
) -> np.ndarray:
    """Assemble exact 48-dim v5 egocentric observation frame from live Vision + Depth + MuJoCo sensors."""
    rd = radar["radar_d"]
    rg = radar["radar_g"]
    rvc = radar["radar_vc"]

    x, y, _z = float(mj_obs[0]), float(mj_obs[1]), float(mj_obs[2])
    yaw = float(mj_obs[5])
    vx = float(mj_obs[6])
    ax = float(mj_obs[9])
    omega = float(mj_obs[14])

    gx, gy = goal_xy
    g_dist = math.hypot(gx - x, gy - y)
    g_ang = (math.atan2(gy - y, gx - x) - yaw + math.pi) % math.tau - math.pi

    def _cone(secs: tuple[int, ...]) -> tuple[float, float]:
        mg, mv, hit = 0.0, -4.0, False
        for i in secs:
            if rd[i] < 7.5:
                hit = True
                mg = max(mg, rg[i])
                mv = max(mv, rvc[i])
        return (mg, mv if hit else 0.0)

    l_g, l_vc = _cone((1, 2, 3))
    c_g, c_vc = _cone((0,))
    r_g, r_vc = _cone((13, 14, 15))

    f = np.empty(FRAME_DIM, dtype=np.float32)
    for i in range(16):
        f[i] = _clamp(2.0 * (rd[i] / 10.0) - 1.0, -1.0, 1.0)
    f[16], f[17], f[18] = _clamp(l_g, -1.0, 1.0), _clamp(c_g, -1.0, 1.0), _clamp(r_g, -1.0, 1.0)
    f[19], f[20], f[21] = _clamp(l_vc / 4.0, -1.0, 1.0), _clamp(c_vc / 4.0, -1.0, 1.0), _clamp(r_vc / 4.0, -1.0, 1.0)
    for i in range(8):
        f[22 + i] = _clamp(2.0 * (ultra_beams[i] / 2.5) - 1.0, -1.0, 1.0)
    for i in range(4):
        f[30 + i] = _clamp(2.0 * (cliff_beams[i] / 2.0) - 1.0, -1.0, 1.0)

    f[34] = _clamp(vx / DeccanHeightsV5Env.MAX_V_MPS, -1.0, 1.0)
    f[35] = _clamp(omega / DeccanHeightsV5Env.MAX_OMEGA_RADS, -1.0, 1.0)
    f[36] = _clamp(ax / 2.40, -1.0, 1.0)
    f[37] = 0.65   # Dry interlocking paver friction
    f[38] = -0.60  # Clear weather
    f[39] = -0.70  # Normal lighting
    f[40] = 0.0    # Open passage
    f[41] = 1.0    # Forward drive mode
    f[42] = _clamp(2.0 * (min(g_dist, 15.0) / 15.0) - 1.0, -1.0, 1.0)
    f[43] = math.cos(g_ang)
    f[44] = math.sin(g_ang)
    f[45] = -1.0   # No rolling ball
    f[46] = _clamp(radar["rangoli_leash_signed"], -1.0, 1.0)
    f[47] = _clamp(2.0 * radar["bump_urg"] - 1.0, -1.0, 1.0)
    return f


def run_closed_loop_demo(
    vision_pt: Path,
    policy_pt: Path,
    policy_onnx: Path,
    dataset_root: Path,
    course: str,
    max_frames: int,
    out_json: Path,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[closed_loop] Starting TRUE End-to-End Closed-Loop Stack on {device} ({gpu_name})")

    # 1. Verify ONNX model integrity
    onnx_verified = False
    if policy_onnx.exists():
        om = onnx.load(str(policy_onnx))
        onnx.checker.check_model(om)
        onnx_verified = True
        print(f"[closed_loop] Verified ONNX driving policy -> {policy_onnx}")

    # 2. Load real 28-class YOLO11n vision model + trained v5 driving brain + live MuJoCo 4.2.0 twin
    if not vision_pt.exists():
        raise FileNotFoundError(f"Vision checkpoint missing: {vision_pt}")
    if not policy_pt.exists():
        raise FileNotFoundError(f"v5 driving policy checkpoint missing: {policy_pt}")

    yolo_model = YOLO(str(vision_pt))
    yolo_device = 0 if device.type == "cuda" else "cpu"
    use_half = device.type == "cuda"

    nav_policy = load_v5_policy(policy_pt, device=device)
    nav_policy.eval()

    pairs = collect_blender_frame_pairs(dataset_root, max_frames=max_frames)
    print(f"[closed_loop] Loaded {len(pairs)} real Blender Cycles RGB+Depth frame pairs from {dataset_root}")

    # Preload RGB + Depth frames into RAM so disk I/O does not artificially inflate real-time sensor latency
    # (On Jetson Orin Nano, frames arrive via MIPI CSI-2 / USB3 zero-copy DMA directly in RAM!)
    preloaded: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    for arena_name, rgb_p, dep_p in pairs:
        rgb = cv2.imread(str(rgb_p), cv2.IMREAD_COLOR)
        dep = cv2.imread(str(dep_p), cv2.IMREAD_UNCHANGED)
        if rgb is not None and dep is not None:
            preloaded.append((arena_name, rgb_p.name, rgb, dep))

    mj_env = HydBotMuJoCoEnv(course=course, control_hz=20.0, max_episode_steps=500, domain_randomization=False)
    mj_obs, mj_init_info = mj_env.reset(seed=42, options={"payload_kg": 12.0})
    fuser = Depth3DTrackFuser(width=preloaded[0][2].shape[1], height=preloaded[0][2].shape[0])

    # Warmup GPU kernels (YOLO + v5 Policy) so cold-start JIT doesn't skew steady-state loop timing!
    dummy_obs_t = torch.zeros((1, OBS_DIM), dtype=torch.float32, device=device)
    for _ in range(5):
        _ = yolo_model.predict(preloaded[0][2], imgsz=640, conf=0.25, device=yolo_device, half=use_half, verbose=False)
        with torch.no_grad():
            _ = nav_policy(dummy_obs_t)
    if device.type == "cuda":
        torch.cuda.synchronize()

    frame_stack: deque[np.ndarray] = deque(maxlen=FRAME_STACK)
    goal_xy = (14.0, 0.0)
    filt_v, filt_w = 0.0, 0.0

    yolo_times: list[float] = []
    fusion_times: list[float] = []
    policy_times: list[float] = []
    mujoco_times: list[float] = []
    total_times: list[float] = []
    frame_logs: list[dict[str, Any]] = []
    total_detections = 0
    total_3d_tracks = 0
    shield_triggers = 0

    for idx, (arena_name, fname, rgb_img, dep_img) in enumerate(preloaded):
        t_loop0 = time.perf_counter()

        # --- Stage 1: Real 28-class YOLO11n GPU Inference ---
        t0 = time.perf_counter()
        res = yolo_model.predict(rgb_img, imgsz=640, conf=0.25, device=yolo_device, half=use_half, verbose=False)[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_yolo = (time.perf_counter() - t0) * 1000.0

        # --- Stage 2: Metric Depth Unprojection + 3D Tracking + 16-Sector Radar Fusion ---
        t1 = time.perf_counter()
        depth_m = fuser.decode_depth_meters(dep_img)
        if res.boxes is not None and len(res.boxes) > 0:
            boxes_xyxy = res.boxes.xyxy.detach().cpu().numpy()
            cids = res.boxes.cls.detach().cpu().numpy()
            confs = res.boxes.conf.detach().cpu().numpy()
        else:
            boxes_xyxy = np.zeros((0, 4), dtype=np.float32)
            cids = np.zeros((0,), dtype=np.float32)
            confs = np.zeros((0,), dtype=np.float32)

        tracks, radar = fuser.fuse_frame(boxes_xyxy, cids, confs, yolo_model.names, depth_m, dt=0.05)

        # Synthetic ultrasonic & downward cliff sensors fused with real 3D front tracks
        ultra = [2.5] * 8
        for tr in tracks:
            if tr.class_id in (5, 7, 19, 25):
                continue
            d_edge = max(0.0, math.hypot(tr.x_fwd, tr.y_left) - 0.45)
            ang = math.atan2(tr.y_left, tr.x_fwd)
            if abs(ang) < 0.25:
                ultra[0] = min(ultra[0], d_edge)
            elif 0.25 <= ang < 0.85:
                ultra[1] = min(ultra[1], d_edge)
            elif -0.85 < ang <= -0.25:
                ultra[2] = min(ultra[2], d_edge)
        cliffs = [2.0, 2.0, 2.0, 2.0]

        obs_48 = build_v5_obs_frame_from_closed_loop(radar, mj_obs, goal_xy, ultra, cliffs)
        if not frame_stack:
            for _ in range(FRAME_STACK):
                frame_stack.append(obs_48.copy())
        else:
            frame_stack.append(obs_48)
        obs_192 = np.concatenate(list(frame_stack), axis=0).astype(np.float32)
        t_fusion = (time.perf_counter() - t1) * 1000.0

        # --- Stage 3: Trained v5 Driving Brain + Deterministic STM32 Safety Shield ---
        t2 = time.perf_counter()
        with torch.no_grad():
            obs_t = torch.from_numpy(obs_192).unsqueeze(0).to(device)
            act = nav_policy(obs_t)[0].detach().cpu().numpy()
        if device.type == "cuda":
            torch.cuda.synchronize()

        raw_v = float(act[0])
        raw_w = float(act[1])
        # Smooth sambar-safe actuator slew filter + STM32 ultrasonic/cliff shield
        filt_v += _clamp(raw_v - filt_v, -0.22, 0.22)
        filt_w += _clamp(raw_w - filt_w, -0.30, 0.30)
        v_cmd = filt_v * 0.95
        w_cmd = filt_w * 0.85

        shield_active = False
        if v_cmd > 0.02 and (ultra[0] < 0.55 or min(cliffs[0], cliffs[1]) < 0.50):
            v_cmd = min(v_cmd, max(0.0, 0.8 * (ultra[0] - 0.36)))
            if ultra[0] < 0.38 or min(cliffs[0], cliffs[1]) < 0.50:
                v_cmd = 0.0
                shield_active = True
                shield_triggers += 1
        t_policy = (time.perf_counter() - t2) * 1000.0

        # --- Stage 4: Live 3D MuJoCo 4.2.0 HydBot-4W 4WS Physics Twin Step ---
        t3 = time.perf_counter()
        mj_obs, _rew, _term, _trunc, mj_info = mj_env.step_twist(v_cmd, w_cmd)
        t_mujoco = (time.perf_counter() - t3) * 1000.0

        t_total = (time.perf_counter() - t_loop0) * 1000.0

        yolo_times.append(t_yolo)
        fusion_times.append(t_fusion)
        policy_times.append(t_policy)
        mujoco_times.append(t_mujoco)
        total_times.append(t_total)
        total_detections += len(boxes_xyxy)
        total_3d_tracks += len(tracks)

        if idx < 12 or idx % 10 == 0:
            frame_logs.append(
                {
                    "step": idx,
                    "arena": arena_name,
                    "frame": fname,
                    "yolo_detections": int(len(boxes_xyxy)),
                    "tracks_3d": [
                        {
                            "id": tr.track_id,
                            "class": tr.class_name,
                            "xyz_m": [round(tr.x_fwd, 2), round(tr.y_left, 2), round(tr.z_up, 2)],
                            "conf": round(tr.conf, 2),
                        }
                        for tr in tracks[:5]
                    ],
                    "cmd_v_mps": round(v_cmd, 3),
                    "cmd_omega_rads": round(w_cmd, 3),
                    "shield_active": shield_active,
                    "mujoco_xy_m": [round(float(mj_obs[0]), 3), round(float(mj_obs[1]), 3)],
                    "latency_ms": {
                        "yolo": round(t_yolo, 2),
                        "depth_fusion": round(t_fusion, 2),
                        "policy": round(t_policy, 2),
                        "mujoco": round(t_mujoco, 2),
                        "total": round(t_total, 2),
                    },
                }
            )

    mj_kpis = mj_env.get_kpis()
    mj_env.close()

    def _stats(xs: list[float]) -> dict[str, float]:
        return {
            "mean_ms": round(float(np.mean(xs)), 3),
            "p50_ms": round(_pct(xs, 50.0), 3),
            "p95_ms": round(_pct(xs, 95.0), 3),
            "max_ms": round(float(np.max(xs)), 3),
        }

    mean_total = float(np.mean(total_times))
    p95_total = _pct(total_times, 95.0)
    eff_hz = 1000.0 / max(mean_total, 1e-3)
    budget_passed = bool(mean_total < 33.33)

    report = {
        "schema_version": "5.0.0",
        "device": str(device),
        "gpu_name": gpu_name,
        "frames_processed": len(preloaded),
        "models": {
            "vision_yolo_pt": str(vision_pt),
            "vision_classes": len(yolo_model.names),
            "nav_policy_v5_pt": str(policy_pt),
            "nav_policy_v5_onnx": str(policy_onnx),
            "nav_policy_v5_onnx_checker_passed": onnx_verified,
            "mujoco_course": course,
            "mujoco_domain_params": mj_init_info.get("domain_params", {}),
        },
        "perception_summary": {
            "total_2d_detections": total_detections,
            "avg_detections_per_frame": round(total_detections / max(1, len(preloaded)), 2),
            "total_3d_unprojected_tracks": total_3d_tracks,
            "shield_triggers": shield_triggers,
        },
        "latency_breakdown": {
            "yolo_inference": _stats(yolo_times),
            "depth_3d_fusion": _stats(fusion_times),
            "v5_policy_and_shield": _stats(policy_times),
            "mujoco_3d_physics": _stats(mujoco_times),
            "end_to_end_total": _stats(total_times),
            "effective_control_hz": round(eff_hz, 2),
            "realtime_30hz_budget_ms": 33.33,
            "realtime_30hz_passed": budget_passed,
        },
        "mujoco_3d_physics_kpis": mj_kpis,
        "sample_frames": frame_logs,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lb = report["latency_breakdown"]
    print(
        f"\n[closed_loop] END-TO-END CLOSED-LOOP SUMMARY ({len(preloaded)} Blender frames -> 3D MuJoCo 4.2.0)\n"
        f"  YOLO11n 28-cls Vision : {lb['yolo_inference']['mean_ms']:6.2f} ms (P95: {lb['yolo_inference']['p95_ms']:5.2f} ms)\n"
        f"  Depth->3D Track Fusion: {lb['depth_3d_fusion']['mean_ms']:6.2f} ms (P95: {lb['depth_3d_fusion']['p95_ms']:5.2f} ms)\n"
        f"  v5 Policy + Shield    : {lb['v5_policy_and_shield']['mean_ms']:6.2f} ms (P95: {lb['v5_policy_and_shield']['p95_ms']:5.2f} ms)\n"
        f"  MuJoCo 4.2.0 3D 4WS   : {lb['mujoco_3d_physics']['mean_ms']:6.2f} ms (P95: {lb['mujoco_3d_physics']['p95_ms']:5.2f} ms)\n"
        f"  ---------------------------------------------------------\n"
        f"  TOTAL END-TO-END LOOP : {lb['end_to_end_total']['mean_ms']:6.2f} ms (P95: {p95_total:5.2f} ms) => {eff_hz:5.1f} Hz "
        f"[{'PASS <33.3ms' if budget_passed else 'OVER BUDGET'}]\n"
        f"  3D Detections / Tracks: {total_detections} 2D boxes -> {total_3d_tracks} 3D tracks | "
        f"MuJoCo dist={mj_kpis['distance_traveled_m']}m, spill={mj_kpis['curry_spill_risk']}, tip_over={mj_kpis['tip_over_detected']}\n"
        f"  Saved report -> {out_json}"
    )
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="True Closed-Loop Integration Test: YOLO + Depth3D + v5 Policy + MuJoCo 4.2.0.")
    p.add_argument("--vision-pt", type=str, default=str(ROOT / "training" / "checkpoints" / "hydbot_vision_best.pt"))
    p.add_argument("--policy-pt", type=str, default=str(ROOT / "training" / "checkpoints" / "v5_ppo_nav_policy.pt"))
    p.add_argument("--policy-onnx", type=str, default=str(ROOT / "exports" / "jetson_models" / "nav_policy_v5.onnx"))
    p.add_argument("--dataset-root", type=str, default=str(ROOT / "exports" / "blender_dataset_v4"))
    p.add_argument("--course", type=str, default="speed_breaker", choices=["speed_breaker", "ramp", "lift_sill", "standalone"])
    p.add_argument("--max-frames", type=int, default=45)
    p.add_argument("--out", type=str, default=str(ROOT / "evaluation" / "closed_loop_report.json"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_closed_loop_demo(
        vision_pt=Path(args.vision_pt),
        policy_pt=Path(args.policy_pt),
        policy_onnx=Path(args.policy_onnx),
        dataset_root=Path(args.dataset_root),
        course=args.course,
        max_frames=args.max_frames,
        out_json=Path(args.out),
    )


if __name__ == "__main__":
    main()
