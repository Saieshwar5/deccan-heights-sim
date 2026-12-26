"""
Camera-First Multi-Sensor Perception, VIO Bridge, Ultrasonic Glass-Door Safety,
and Synthetic AI Dataset Exporter (RGB + Metric Depth + Semantic Mask + JSON BBoxes).
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from PIL import Image, ImageDraw

from sim_core.physics import RobotPhysicsState


@dataclass
class WorldObject:
    obj_id: str
    label: str
    semantic_id: int
    level: str
    x: float
    y: float
    width: float
    height: float
    rgb: tuple[int, int, int]
    traversable: bool = False
    is_glass: bool = False
    is_puddle: bool = False
    has_headlight_glare: bool = False
    is_speed_breaker: bool = False


@dataclass
class PerceptionFrame:
    ambient_lux: float
    hdr_blind_active: bool
    vio_drift_m: float
    in_cellular_dead_zone: bool
    ultrasonic_min_m: float
    ultrasonic_glass_alert: bool
    nearest_obstacle_m: float
    nearest_obstacle_label: str
    speed_breaker_ahead_m: float | None
    puddle_override_active: bool
    detected_objects: list[dict[str, Any]] = field(default_factory=list)


SEMANTIC_PALETTE: dict[int, tuple[int, int, int]] = {
    1: (168, 85, 247),   # pillar
    2: (239, 68, 68),    # car / suv
    3: (220, 38, 38),    # scooter
    4: (250, 204, 21),   # speed_breaker
    6: (56, 189, 248),   # glass_door
    7: (14, 165, 233),   # puddle
    9: (249, 115, 22),   # human_adult
    10: (251, 146, 60),  # human_child
    11: (147, 51, 234),  # corridor_clutter
    20: (100, 116, 139), # drivable_paver / floor
}


class CameraFirstPerception:
    """Simulates HydBot-4W's 6 global-shutter cameras, HDR auto-exposure lag, VIO EKF, and 8 ultrasonics."""

    def __init__(self, seed: int = 101):
        self.rng = random.Random(seed)
        self._last_lux: dict[str, float] = {}
        self._hdr_timer: dict[str, float] = {}
        self._vio_drift: dict[str, float] = {}

    def sense(
        self,
        st: RobotPhysicsState,
        world_objects: list[WorldObject],
        lighting_preset: dict[str, Any],
        dead_zones: list[dict[str, Any]],
        dt: float,
        drive_sign: int = 1,
    ) -> PerceptionFrame:
        """Produce realistic camera-first + ultrasonic + VIO sensor telemetry for one tick."""
        rid = st.robot_id
        active_yaw = st.yaw if drive_sign >= 0 else ((st.yaw + math.pi + math.pi) % (2 * math.pi) - math.pi)

        # 1. Ambient Lux & Real HDR Auto-Exposure Lag (e.g., 100k lux Noon <-> 150 lux Basement B1!)
        if st.level == "B1":
            lux = 150.0
        elif st.level == "F12":
            lux = 420.0
        else:
            lux = float(lighting_preset["sun_lux"])

        prev_lux = self._last_lux.get(rid, lux)
        self._last_lux[rid] = lux
        if prev_lux > 0 and (lux / prev_lux > 8.0 or prev_lux / max(lux, 1.0) > 8.0):
            # Trigger realistic 1.2s camera auto-exposure swing!
            self._hdr_timer[rid] = 1.2
        rem_hdr = max(0.0, self._hdr_timer.get(rid, 0.0) - dt)
        self._hdr_timer[rid] = rem_hdr
        hdr_blind = rem_hdr > 0.0

        # 2. Cellular Dead Zone & VIO Drift (IMU + 4x Wheel Encoders bridge HDR & zero-GPS B1!)
        in_dead = False
        if st.level == "B1":
            for dz in dead_zones:
                if math.hypot(st.x - dz["x"], st.y - dz["y"]) <= dz["radius_m"]:
                    in_dead = True
                    break

        drift = self._vio_drift.get(rid, 0.02)
        if hdr_blind:
            # Pure IMU + Encoder dead-reckoning during 1.2s HDR swing (~3 cm/s drift)
            drift = min(0.18, drift + abs(st.v) * 0.025 * dt + 0.008 * dt)
        else:
            # Visual SLAM relocalizes cleanly on interlocking pavers / B1 pillar stencils
            drift = max(0.015, drift - 0.08 * dt + self.rng.uniform(-0.002, 0.003))
        self._vio_drift[rid] = drift

        # 3. Scan 6-Camera FOV + 8-Ray Ultrasonic Safety Bumper
        ultra_min = 2.5
        glass_alert = False
        nearest_obs = 99.0
        nearest_lbl = "none"
        sb_ahead: float | None = None
        puddle_override = False
        detections: list[dict[str, Any]] = []

        half_front_fov = math.radians(55.0)  # 110° front/rear stereo active direction
        for obj in world_objects:
            if obj.level != st.level:
                continue
            dx = obj.x - st.x
            dy = obj.y - st.y
            dist = math.hypot(dx, dy)
            if dist > 28.0:
                continue

            # Forward/lateral in active drive direction
            fwd = dx * math.cos(active_yaw) + dy * math.sin(active_yaw)
            lat = -dx * math.sin(active_yaw) + dy * math.cos(active_yaw)
            ang = math.atan2(lat, fwd)

            # Edge distance accounting for robot radius (0.33m) + object radius
            edge_dist = max(0.05, dist - 0.33 - obj.width * 0.45)

            # Front/Rear bumper ultrasonics catch solid obstacles IN the active drive path (INCLUDING frameless glass!)
            if (
                not obj.traversable
                and not obj.is_puddle
                and fwd > 0.05
                and abs(ang) < math.radians(45)
                and abs(lat) < (obj.width * 0.5 + 0.32)
                and edge_dist < ultra_min
            ):
                ultra_min = edge_dist
                if obj.is_glass and edge_dist < 1.35:
                    glass_alert = True

            # Camera perception (blinded in stereo during severe HDR swing or close frameless glass)
            if fwd > 0.25 and abs(ang) <= half_front_fov:
                if obj.is_glass and edge_dist < 1.6:
                    # Frameless glass camera transparency trap -> relies on ultrasonic backup!
                    continue

                # Realistic stereo depth noise increases with distance^2 and dim/glare conditions
                noise_scale = 0.012 * (dist ** 1.4) * (1.8 if (lux < 300 or obj.has_headlight_glare) else 1.0)
                est_dist = max(0.1, edge_dist + self.rng.gauss(0.0, noise_scale))

                if obj.is_speed_breaker and abs(lat) < 2.2:
                    if sb_ahead is None or est_dist < sb_ahead:
                        sb_ahead = round(est_dist, 2)
                if obj.is_puddle and abs(lat) < 1.6 and est_dist < 6.0:
                    puddle_override = True

                if not obj.traversable and abs(lat) < (obj.width * 0.5 + 0.42):
                    if est_dist < nearest_obs:
                        nearest_obs = est_dist
                        nearest_lbl = obj.label

                if not hdr_blind:
                    detections.append(
                        {
                            "id": obj.obj_id,
                            "label": obj.label,
                            "semantic_id": obj.semantic_id,
                            "forward_m": round(fwd, 2),
                            "lateral_m": round(lat, 2),
                            "est_dist_m": round(est_dist, 2),
                            "angle_deg": round(math.degrees(ang), 1),
                        }
                    )

        # Combine ultrasonic hard safety into nearest obstacle
        if ultra_min < nearest_obs:
            nearest_obs = ultra_min
            if glass_alert:
                nearest_lbl = "glass_door (ultrasonic)"

        return PerceptionFrame(
            ambient_lux=lux,
            hdr_blind_active=hdr_blind,
            vio_drift_m=round(drift, 3),
            in_cellular_dead_zone=in_dead,
            ultrasonic_min_m=round(ultra_min, 2),
            ultrasonic_glass_alert=glass_alert,
            nearest_obstacle_m=round(nearest_obs, 2),
            nearest_obstacle_label=nearest_lbl,
            speed_breaker_ahead_m=sb_ahead,
            puddle_override_active=puddle_override,
            detected_objects=detections,
        )

    def export_synthetic_frame(
        self,
        out_dir: Path,
        frame_name: str,
        st: RobotPhysicsState,
        world_objects: list[WorldObject],
        lighting_name: str,
        drive_sign: int = 1,
    ) -> dict[str, Any]:
        """Render synchronized RGB + Metric Depth + Semantic Segmentation PNGs + JSON BBoxes."""
        out_dir.mkdir(parents=True, exist_ok=True)
        W, H = 320, 180
        horizon = int(H * 0.46)
        fov_rad = math.radians(110.0)
        half_fov = fov_rad / 2.0
        active_yaw = st.yaw if drive_sign >= 0 else ((st.yaw + math.pi + math.pi) % (2 * math.pi) - math.pi)

        # 1. Initialize canvases
        sky_col = (20, 26, 38) if (st.level == "B1" or lighting_name == "night_patrol") else (
            (238, 145, 72) if lighting_name == "sunset_glare" else (130, 198, 240)
        )
        floor_col = (56, 66, 80) if st.level == "B1" else ((220, 217, 212) if st.level == "F12" else (142, 134, 126))
        rgb_img = Image.new("RGB", (W, H), sky_col)
        dep_img = Image.new("L", (W, H), 255)
        sem_img = Image.new("RGB", (W, H), (15, 23, 42))

        dr_rgb = ImageDraw.Draw(rgb_img)
        dr_dep = ImageDraw.Draw(dep_img)
        dr_sem = ImageDraw.Draw(sem_img)

        dr_rgb.rectangle([0, horizon, W, H], fill=floor_col)
        dr_sem.rectangle([0, horizon, W, H], fill=SEMANTIC_PALETTE[20])
        for py in range(horizon, H):
            frac = (py - horizon) / max(1, H - horizon)
            d_gray = max(15, min(250, int((1.0 - frac * 0.85) * 230)))
            dr_dep.line([(0, py), (W, py)], fill=d_gray)

        # Perspective paver/tile texture lines in RGB
        for i in range(-4, 5):
            dr_rgb.line([(W // 2 + i * 14, horizon), (W // 2 + i * 72, H)], fill=(95, 90, 84), width=1)

        # Project objects far-to-near
        vis: list[tuple[float, float, WorldObject]] = []
        for obj in world_objects:
            if obj.level != st.level:
                continue
            dx, dy = obj.x - st.x, obj.y - st.y
            fwd = dx * math.cos(active_yaw) + dy * math.sin(active_yaw)
            lat = -dx * math.sin(active_yaw) + dy * math.cos(active_yaw)
            if fwd < 0.45 or fwd > 38.0:
                continue
            ang = math.atan2(lat, fwd)
            if abs(ang) > half_fov + 0.2:
                continue
            vis.append((fwd, ang, obj))
        vis.sort(key=lambda t: t[0], reverse=True)

        bboxes: list[dict[str, Any]] = []
        for fwd, ang, obj in vis:
            sx = int(W * 0.5 + (ang / half_fov) * (W * 0.5))
            focal = W * 0.48
            pw = max(4, int((obj.width / fwd) * focal))
            ph = max(4, int((obj.height / fwd) * focal))
            by = min(H + 6, int(horizon + (0.9 / fwd) * (H * 0.56)))
            x0, y0, x1, y1 = max(0, sx - pw // 2), max(0, by - ph), min(W - 1, sx + pw // 2), min(H - 1, by)
            if x1 <= x0 or y1 <= y0:
                continue

            dr_rgb.rectangle([x0, y0, x1, y1], fill=obj.rgb, outline=(30, 41, 59))
            if obj.label == "pillar":
                hy0 = y0 + int((y1 - y0) * 0.65)
                hy1 = y0 + int((y1 - y0) * 0.85)
                dr_rgb.rectangle([x0, hy0, x1, hy1], fill=(234, 179, 8))
            d_val = max(8, min(250, int((fwd / 35.0) * 250)))
            dr_dep.rectangle([x0, y0, x1, y1], fill=d_val)
            dr_sem.rectangle([x0, y0, x1, y1], fill=SEMANTIC_PALETTE.get(obj.semantic_id, (200, 200, 200)))

            bboxes.append(
                {
                    "id": obj.obj_id,
                    "class": obj.label,
                    "semantic_id": obj.semantic_id,
                    "distance_m": round(fwd, 2),
                    "bbox_xyxy": [x0, y0, x1, y1],
                }
            )

        p_rgb = out_dir / f"{frame_name}_rgb.png"
        p_dep = out_dir / f"{frame_name}_depth.png"
        p_sem = out_dir / f"{frame_name}_semantic.png"
        p_ann = out_dir / f"{frame_name}_annotations.json"
        rgb_img.save(p_rgb)
        dep_img.save(p_dep)
        sem_img.save(p_sem)

        meta = {
            "frame": frame_name,
            "lighting": lighting_name,
            "level": st.level,
            "robot_pose": {"x": round(st.x, 2), "y": round(st.y, 2), "z": round(st.z, 2), "yaw_rad": round(st.yaw, 3)},
            "camera": {"model": "global_shutter_stereo_left", "width": W, "height": H, "hfov_deg": 110},
            "files": {"rgb": p_rgb.name, "depth": p_dep.name, "semantic": p_sem.name},
            "objects": bboxes,
        }
        p_ann.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta
