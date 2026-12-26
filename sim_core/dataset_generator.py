#!/usr/bin/env python3
"""
High-Realism 640x360 Procedural Synthetic Vision Dataset & YOLOv8/COCO Exporter
for DeccanHeights_Sim (Camera-First Indian Gated-Community Robotics).

Standalone zero-dependency-on-sim-world generator (Python 3.12 stdlib + Pillow only).
Renders synchronized per-frame training triplets + ground-truth labels:
  - exports/synthetic_dataset_v2/frame_XXXX_rgb.png       (640x360 photorealistic procedural RGB)
  - exports/synthetic_dataset_v2/frame_XXXX_depth.png     (640x360 metric depth uint8, 0..36m)
  - exports/synthetic_dataset_v2/frame_XXXX_semantic.png  (640x360 class semantic segmentation)
  - exports/synthetic_dataset_v2/labels/frame_XXXX.txt    (YOLOv8 normalized bbox labels)
  - exports/synthetic_dataset_v2/classes.txt              (16-class YOLOv8 class manifest)
  - exports/synthetic_dataset_v2/coco_annotations.json    (COCO 1.0 object detection annotations)
  - exports/synthetic_dataset_v2/dataset_gallery.png      (4x3 RGB + Depth + Semantic contact sheet)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Camera Intrinsics (HydBot-4W Global-Shutter Front Stereo Left)
# ---------------------------------------------------------------------------

IMG_W = 640
IMG_H = 360
HFOV_DEG = 110.0
FX = (IMG_W / 2.0) / math.tan(math.radians(HFOV_DEG / 2.0))  # ~224.07 px
FY = FX
CAM_HEIGHT_M = 0.82
MAX_DEPTH_M = 36.0

# ---------------------------------------------------------------------------
# Unified YOLO / COCO / Semantic Class Taxonomy (aligned with asset_catalog.json)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassSpec:
    yolo_id: int
    coco_id: int
    semantic_id: int
    name: str
    semantic_rgb: tuple[int, int, int]
    supercategory: str


CLASS_SPECS: list[ClassSpec] = [
    ClassSpec(0, 1, 1, "pillar", (168, 85, 247), "structure"),
    ClassSpec(1, 2, 2, "car", (239, 68, 68), "vehicle"),
    ClassSpec(2, 3, 3, "scooter", (244, 63, 94), "vehicle"),
    ClassSpec(3, 4, 4, "speed_breaker", (250, 204, 21), "road_feature"),
    ClassSpec(4, 5, 6, "glass_door", (56, 189, 248), "building_interface"),
    ClassSpec(5, 6, 7, "puddle", (14, 165, 233), "weather_hazard"),
    ClassSpec(6, 7, 8, "smart_locker", (37, 99, 235), "delivery_infra"),
    ClassSpec(7, 8, 9, "human_adult", (249, 115, 22), "dynamic_agent"),
    ClassSpec(8, 9, 10, "human_child", (251, 146, 60), "dynamic_agent"),
    ClassSpec(9, 10, 11, "corridor_clutter", (147, 51, 234), "corridor_clutter"),
    ClassSpec(10, 11, 12, "plant", (34, 197, 94), "corridor_clutter"),
    ClassSpec(11, 12, 13, "fire_door", (220, 38, 38), "building_interface"),
    ClassSpec(12, 13, 14, "caution_cone", (234, 179, 8), "dynamic_hazard"),
    ClassSpec(13, 14, 15, "water_tanker", (6, 182, 212), "vehicle"),
    ClassSpec(14, 15, 16, "festival_tent", (236, 72, 153), "chaos_structure"),
    ClassSpec(15, 16, 17, "stray_dog", (180, 83, 9), "dynamic_agent"),
]

CLASS_BY_NAME: dict[str, ClassSpec] = {c.name: c for c in CLASS_SPECS}

# Background semantic colors (non-detected scene classes)
BG_SEM_SKY = (15, 23, 42)
BG_SEM_WALL = (51, 65, 85)
BG_SEM_FLOOR = (100, 116, 139)
BG_SEM_LAWN = (22, 101, 52)


@dataclass
class SceneObject:
    kind: str
    z_m: float
    x_m: float
    width_m: float
    height_m: float
    color_rgb: tuple[int, int, int] = (200, 200, 200)
    accent_rgb: tuple[int, int, int] = (250, 204, 21)
    yaw_hint: str = "front"  # front, rear, side
    reversing: bool = False
    headlights_on: bool = False
    open_boot: bool = False
    stencil_id: str = ""
    delivery_brand: str = ""
    ground_feature: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class CameraParams:
    cx: float
    cy: float
    fx: float = FX
    fy: float = FY
    cam_h: float = CAM_HEIGHT_M

    def project(self, x_m: float, y_m: float, z_m: float) -> tuple[float, float]:
        """Project 3D camera-frame point (x right, y up from ground, z forward) to pixel (u, v)."""
        z = max(0.35, z_m)
        u = self.cx + self.fx * (x_m / z)
        v = self.cy + self.fy * ((self.cam_h - y_m) / z)
        return u, v


# ---------------------------------------------------------------------------
# Color, Depth, and Font Utilities
# ---------------------------------------------------------------------------

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _get_font(size: int, mono: bool = False, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    key = (f"{'m' if mono else 's'}{'b' if bold else 'r'}", size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
        if mono
        else (
            [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            ]
            if bold
            else [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            ]
        )
    )
    for path in candidates:
        if Path(path).exists():
            try:
                fnt = ImageFont.truetype(path, size=size)
                _FONT_CACHE[key] = fnt
                return fnt
            except OSError:
                pass
    fnt = ImageFont.load_default()
    _FONT_CACHE[key] = fnt
    return fnt


def _draw_fitted_text(
    dr: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    text: str,
    fill: tuple[int, int, int],
    *,
    mono: bool = False,
    bold: bool = True,
    max_size: int = 18,
    min_size: int = 7,
) -> None:
    """Draw text centered and auto-scaled so it never overflows the target rectangle."""
    x0, y0, x1, y1 = box
    bw = max(1.0, (x1 - x0) - 4.0)
    bh = max(1.0, (y1 - y0) - 2.0)
    if bw < 10.0 or bh < 6.0:
        return
    chosen_font = None
    tw = th = 0.0
    for sz in range(min(max_size, max(min_size, int(bh))), min_size - 1, -1):
        fnt = _get_font(sz, mono=mono, bold=bold)
        bbox = dr.textbbox((0, 0), text, font=fnt)
        tw = float(bbox[2] - bbox[0])
        th = float(bbox[3] - bbox[1])
        if tw <= bw and th <= bh + 1.0:
            chosen_font = fnt
            break
    if chosen_font is None:
        return
    tx = x0 + ((x1 - x0) - tw) * 0.5
    ty = y0 + ((y1 - y0) - th) * 0.5 - 1.0
    dr.text((tx, ty), text, fill=fill, font=chosen_font)


def _clamp_u8(val: float) -> int:
    return max(0, min(255, int(round(val))))


def _lerp_rgb(c0: tuple[int, int, int], c1: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        _clamp_u8(c0[0] + (c1[0] - c0[0]) * t),
        _clamp_u8(c0[1] + (c1[1] - c0[1]) * t),
        _clamp_u8(c0[2] + (c1[2] - c0[2]) * t),
    )


def _shade(rgb: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return (
        _clamp_u8(rgb[0] * factor),
        _clamp_u8(rgb[1] * factor),
        _clamp_u8(rgb[2] * factor),
    )


def _lit_color(rgb: tuple[int, int, int], lighting: str, z_m: float) -> tuple[int, int, int]:
    """Apply lighting temperature, exposure, and atmospheric perspective haze by distance."""
    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    if lighting == "noon":
        r, g, b = r * 1.04, g * 1.03, b * 0.99
        haze_col, haze_k = (195, 222, 245), 0.22
    elif lighting == "sunset_glare":
        r, g, b = r * 1.12, g * 0.92, b * 0.74
        haze_col, haze_k = (242, 165, 96), 0.34
    elif lighting == "monsoon_overcast":
        r, g, b = r * 0.80, g * 0.85, b * 0.92
        haze_col, haze_k = (122, 138, 154), 0.38
    elif lighting == "night_patrol":
        # Robot LED illuminates near range (<9m) warmly; far objects fade into blue night
        led_boost = 0.92 if z_m < 6.0 else max(0.28, 0.92 - (z_m - 6.0) * 0.055)
        r, g, b = r * led_boost * 0.95, g * led_boost * 0.98, b * min(1.0, led_boost * 1.15)
        haze_col, haze_k = (16, 24, 44), 0.45
    else:  # b1_blackout_led
        # Intense narrow falloff from HydBot dual LEDs during DG power blackout
        led_boost = 0.95 if z_m < 4.5 else max(0.10, 0.95 - (z_m - 4.5) * 0.095)
        r, g, b = r * led_boost * 1.02, g * led_boost * 1.00, b * led_boost * 0.92
        haze_col, haze_k = (6, 8, 14), 0.55

    haze_t = max(0.0, min(haze_k, (z_m / 38.0) * haze_k))
    base = (_clamp_u8(r), _clamp_u8(g), _clamp_u8(b))
    return _lerp_rgb(base, haze_col, haze_t)


def _z_to_depth_u8(z_m: float) -> int:
    """Encode metric forward distance [0..36m] into uint8 grayscale (near=dark, far=bright)."""
    return max(5, min(252, int(round((z_m / MAX_DEPTH_M) * 250.0))))


# ---------------------------------------------------------------------------
# Architectural Background Renderers (Level G, B1, F12)
# ---------------------------------------------------------------------------


def _render_bg_ground_podium(
    dr_rgb: ImageDraw.ImageDraw,
    dr_glow: ImageDraw.ImageDraw,
    dr_dep: ImageDraw.ImageDraw,
    dr_sem: ImageDraw.ImageDraw,
    cam: CameraParams,
    lighting: str,
    rng: random.Random,
) -> None:
    """Render Level G Hyderabad gated-society skyline, towers, greenery, pavers, and curbs."""
    horizon = int(cam.cy)

    # 1. Vertical gradient sky
    sky_stops: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
        "noon": ((48, 134, 218), (186, 224, 248)),
        "sunset_glare": ((44, 48, 102), (248, 146, 66)),
        "monsoon_overcast": ((64, 78, 96), (148, 162, 176)),
        "night_patrol": ((8, 14, 30), (26, 38, 68)),
        "b1_blackout_led": ((8, 10, 18), (18, 22, 34)),
    }
    top_c, bot_c = sky_stops.get(lighting, sky_stops["noon"])
    for py in range(0, horizon + 1):
        t = py / max(1, horizon)
        col = _lerp_rgb(top_c, bot_c, t ** 0.85)
        dr_rgb.line([(0, py), (IMG_W, py)], fill=col)

    # Clouds or stars
    if lighting == "night_patrol":
        for _ in range(42):
            sx = rng.randint(4, IMG_W - 4)
            sy = rng.randint(4, max(8, horizon - 38))
            br = rng.randint(155, 235)
            dr_rgb.point((sx, sy), fill=(br, br, min(255, br + 15)))
    elif lighting in ("noon", "sunset_glare", "monsoon_overcast"):
        n_clouds = 9 if lighting == "monsoon_overcast" else 5
        for _ in range(n_clouds):
            cx_c = rng.randint(-40, IMG_W + 40)
            cy_c = rng.randint(14, max(24, horizon - 35))
            cw = rng.randint(70, 170)
            ch = rng.randint(14, 34)
            if lighting == "monsoon_overcast":
                ccol = _lerp_rgb((78, 90, 106), (118, 130, 144), rng.random())
            elif lighting == "sunset_glare":
                ccol = _lerp_rgb((228, 120, 74), (252, 186, 112), rng.random())
            else:
                ccol = _lerp_rgb((225, 238, 250), (252, 254, 255), rng.random())
            dr_rgb.ellipse([cx_c - cw // 2, cy_c - ch // 2, cx_c + cw // 2, cy_c + ch // 2], fill=ccol)
            dr_rgb.ellipse([cx_c - cw // 3, cy_c - ch, cx_c + cw // 3, cy_c + ch // 3], fill=_shade(ccol, 1.05))

    # Sunset sun disk in sky (glow added later in post)
    if lighting == "sunset_glare":
        sun_x = int(cam.cx + rng.uniform(-90, 90))
        sun_y = max(24, horizon - rng.randint(24, 48))
        dr_rgb.ellipse([sun_x - 16, sun_y - 16, sun_x + 16, sun_y + 16], fill=(255, 245, 210))
        dr_glow.ellipse([sun_x - 58, sun_y - 58, sun_x + 58, sun_y + 58], fill=(255, 195, 95, 150))
        dr_glow.ellipse([sun_x - 125, sun_y - 80, sun_x + 125, sun_y + 80], fill=(255, 140, 55, 70))

    # 2. Deccan Heights 30-storey background residential towers
    tower_configs = [
        (rng.randint(12, 48), rng.randint(78, 108), rng.randint(96, 130), (194, 186, 176)),
        (rng.randint(135, 175), rng.randint(86, 116), rng.randint(112, 145), (206, 198, 186)),
        (rng.randint(275, 325), rng.randint(76, 102), rng.randint(86, 122), (186, 182, 178)),
        (rng.randint(410, 455), rng.randint(92, 120), rng.randint(108, 142), (200, 192, 182)),
        (rng.randint(545, 585), rng.randint(74, 100), rng.randint(95, 128), (190, 184, 176)),
    ]
    for tx, tw, th, base_col in tower_configs:
        ty0 = max(6, horizon - th)
        ty1 = horizon + 2
        lit_wall = _lit_color(base_col, lighting, 34.0)
        side_wall = _shade(lit_wall, 0.78)
        side_w = max(8, tw // 5)
        dr_rgb.rectangle([tx, ty0, tx + tw, ty1], fill=lit_wall, outline=_shade(lit_wall, 0.72))
        dr_rgb.rectangle([tx + tw, ty0 + 4, tx + tw + side_w, ty1], fill=side_wall)
        # Parapet crown & water tank silhouette
        dr_rgb.rectangle([tx + 6, ty0 - 6, tx + tw - 6, ty0], fill=_shade(lit_wall, 0.85))
        dr_sem.rectangle([tx, ty0, tx + tw + side_w, ty1], fill=BG_SEM_WALL)
        dr_dep.rectangle([tx, ty0, tx + tw + side_w, ty1], fill=_z_to_depth_u8(33.5))

        # Architectural balcony stripes & apartment windows
        win_cols = max(3, tw // 14)
        win_rows = max(4, (ty1 - ty0 - 10) // 11)
        for r_i in range(win_rows):
            wy = ty0 + 6 + r_i * 11
            if wy + 6 >= ty1:
                break
            # Horizontal balcony slab shadow
            dr_rgb.line([(tx + 2, wy + 7), (tx + tw - 2, wy + 7)], fill=_shade(lit_wall, 0.75), width=1)
            for c_i in range(win_cols):
                wx = tx + 6 + c_i * ((tw - 12) // max(1, win_cols))
                if lighting == "night_patrol" and rng.random() < 0.36:
                    wcol = rng.choice([(255, 224, 142), (255, 244, 210), (245, 198, 118)])
                    dr_rgb.rectangle([wx, wy, wx + 6, wy + 5], fill=wcol)
                    dr_glow.rectangle([wx - 2, wy - 2, wx + 8, wy + 7], fill=(255, 215, 120, 75))
                elif lighting == "sunset_glare" and rng.random() < 0.25:
                    dr_rgb.rectangle([wx, wy, wx + 6, wy + 5], fill=(248, 188, 116))
                else:
                    dr_rgb.rectangle([wx, wy, wx + 6, wy + 5], fill=_shade(lit_wall, 0.45))

    # 3. Midground Hyderabad greenery, hedges, compound wall, and streetlights
    hedge_y = horizon - 14
    for hx in range(-10, IMG_W + 20, 26):
        rad = rng.randint(12, 22)
        tree_c = _lit_color((38, 108, 56), lighting, 26.0)
        tree_hi = _lit_color((64, 138, 72), lighting, 26.0)
        dr_rgb.ellipse([hx - rad, hedge_y - rad // 2, hx + rad, horizon + 6], fill=tree_c)
        dr_rgb.ellipse([hx - rad // 2, hedge_y - rad // 2, hx + rad // 2, horizon], fill=tree_hi)
        dr_sem.ellipse([hx - rad, hedge_y - rad // 2, hx + rad, horizon + 2], fill=BG_SEM_LAWN)
        dr_dep.ellipse([hx - rad, hedge_y - rad // 2, hx + rad, horizon + 2], fill=_z_to_depth_u8(26.0))

    # Streetlight poles along roadside
    for z_pole in (24.0, 15.0, 9.5):
        for side in (-1.0, 1.0):
            px_bot, py_bot = cam.project(side * 4.4, 0.0, z_pole)
            px_top, py_top = cam.project(side * 4.4, 4.4, z_pole)
            if -20 <= px_bot <= IMG_W + 20:
                pcol = _lit_color((90, 100, 112), lighting, z_pole)
                dr_rgb.line([(px_bot, py_bot), (px_top, py_top)], fill=pcol, width=max(1, int(18 / z_pole)))
                arm_x = px_top - side * max(4, int(36 / z_pole))
                dr_rgb.line([(px_top, py_top), (arm_x, py_top)], fill=pcol, width=max(1, int(14 / z_pole)))
                if lighting in ("night_patrol", "sunset_glare"):
                    lamp_r = max(3, int(38 / z_pole))
                    dr_rgb.ellipse([arm_x - 2, py_top - 1, arm_x + 2, py_top + 3], fill=(255, 245, 200))
                    dr_glow.ellipse(
                        [arm_x - lamp_r * 3, py_top - lamp_r * 2, arm_x + lamp_r * 3, py_top + lamp_r * 3],
                        fill=(255, 224, 150, 120 if lighting == "night_patrol" else 65),
                    )

    # 4. Ground plane: interlocking pavers / driveway + landscaped verges
    wet = lighting == "monsoon_overcast"
    paver_base = (82, 86, 94) if wet else (142, 134, 124)
    lawn_base = (44, 104, 54)

    # Fill ground base + exact pinhole ground metric depth
    for py in range(horizon, IMG_H):
        z_g = (cam.fy * cam.cam_h) / max(1.0, py - cam.cy)
        z_clamped = min(MAX_DEPTH_M, z_g)
        col = _lit_color(paver_base, lighting, z_clamped)
        if wet:
            # Wet sheen reflection of overcast sky on glossy pavers
            col = _lerp_rgb(col, (132, 148, 164), 0.22 * (1.0 - (py - horizon) / max(1, IMG_H - horizon)))
        dr_rgb.line([(0, py), (IMG_W, py)], fill=col)
        dr_dep.line([(0, py), (IMG_W, py)], fill=_z_to_depth_u8(z_clamped))
        dr_sem.line([(0, py), (IMG_W, py)], fill=BG_SEM_FLOOR)

    # Left & Right landscaped podium lawn strips outside the 6.5m driveway
    z_bot = max(0.6, (cam.fy * cam.cam_h) / max(1.0, (IMG_H - cam.cy)))
    for side in (-1.0, 1.0):
        u_far, v_far = cam.project(side * 3.5, 0.0, 35.0)
        u_near, v_near = cam.project(side * 3.5, 0.0, z_bot)
        edge_x = -20.0 if side < 0 else float(IMG_W + 20)
        poly = [(edge_x, float(horizon)), (u_far, v_far), (u_near, v_near), (edge_x, float(IMG_H + 4))]
        dr_rgb.polygon(poly, fill=_lit_color(lawn_base, lighting, 8.0))
        dr_sem.polygon(poly, fill=BG_SEM_LAWN)
        # Concrete curbstone along driveway edge
        u_c_far, v_c_far = cam.project(side * 3.25, 0.0, 35.0)
        u_c_near, v_c_near = cam.project(side * 3.25, 0.0, z_bot)
        dr_rgb.polygon(
            [(u_c_far, v_c_far), (u_far, v_far), (u_near, v_near), (u_c_near, v_c_near)],
            fill=_lit_color((195, 192, 184), lighting, 6.0),
        )

    # Perspective interlocking paver grid lines + dashed lane markers
    grid_col = _lit_color((96, 90, 84) if not wet else (56, 62, 70), lighting, 6.0)
    for x_line in (-2.4, -1.6, -0.8, 0.0, 0.8, 1.6, 2.4):
        u0, v0 = cam.project(x_line, 0.0, 34.0)
        u1, v1 = cam.project(x_line, 0.0, 0.85)
        dr_rgb.line([(u0, v0), (u1, v1)], fill=grid_col, width=1)
    for z_step in (1.4, 2.0, 2.8, 3.8, 5.0, 6.5, 8.5, 11.0, 14.5, 19.0, 25.0):
        ul, vl = cam.project(-3.2, 0.0, z_step)
        ur, vr = cam.project(3.2, 0.0, z_step)
        dr_rgb.line([(ul, vl), (ur, vr)], fill=grid_col, width=1)

    # Dashed white centerline road marking
    dash_col = _lit_color((226, 224, 214), lighting, 5.0)
    for z_d in (2.2, 5.5, 10.0, 16.5, 24.0):
        u0l, v0 = cam.project(-0.08, 0.0, z_d + 1.5)
        u0r, _ = cam.project(0.08, 0.0, z_d + 1.5)
        u1l, v1 = cam.project(-0.10, 0.0, z_d)
        u1r, _ = cam.project(0.10, 0.0, z_d)
        dr_rgb.polygon([(u0l, v0), (u0r, v0), (u1r, v1), (u1l, v1)], fill=dash_col)


def _render_bg_basement_b1(
    dr_rgb: ImageDraw.ImageDraw,
    dr_glow: ImageDraw.ImageDraw,
    dr_dep: ImageDraw.ImageDraw,
    dr_sem: ImageDraw.ImageDraw,
    cam: CameraParams,
    lighting: str,
    rng: random.Random,
    hdr_ramp_portal: bool = False,
) -> None:
    """Render Level B1 underground parking deck with epoxy floor, waffle beams, bay lines, and tubes."""
    blackout = lighting == "b1_blackout_led"
    ceil_h = 3.4
    half_w = 5.6
    far_z = 32.0

    # Far wall coordinates
    fl_u, f_top = cam.project(-half_w, ceil_h, far_z)
    fr_u, f_bot = cam.project(half_w, 0.0, far_z)

    # 1. Ceiling gradient & exact depth
    ceil_col_near = (12, 15, 22) if blackout else (74, 80, 90)
    ceil_col_far = (6, 8, 12) if blackout else (42, 48, 58)
    for py in range(0, int(f_top) + 1):
        z_c = (cam.fy * (ceil_h - cam.cam_h)) / max(1.0, cam.cy - py)
        z_cl = min(far_z, z_c)
        t = min(1.0, z_cl / far_z)
        dr_rgb.line([(0, py), (IMG_W, py)], fill=_lerp_rgb(ceil_col_near, ceil_col_far, t))
        dr_dep.line([(0, py), (IMG_W, py)], fill=_z_to_depth_u8(z_cl))
        dr_sem.line([(0, py), (IMG_W, py)], fill=BG_SEM_SKY)

    # 2. Far back wall
    back_col = (10, 12, 18) if blackout else (54, 62, 74)
    dr_rgb.rectangle([0, int(f_top), IMG_W, int(f_bot) + 1], fill=back_col)
    dr_dep.rectangle([0, int(f_top), IMG_W, int(f_bot) + 1], fill=_z_to_depth_u8(far_z))
    dr_sem.rectangle([0, int(f_top), IMG_W, int(f_bot) + 1], fill=BG_SEM_WALL)

    # 3. Left & Right concrete perimeter walls with red fire pipe stripe (exact 3D pinhole corners)
    wall_col = (14, 18, 26) if blackout else (84, 92, 104)
    for side in (-1.0, 1.0):
        u_tf, v_tf = cam.project(side * half_w, ceil_h, far_z)
        u_bf, v_bf = cam.project(side * half_w, 0.0, far_z)
        u_tn, v_tn = cam.project(side * half_w, ceil_h, 0.45)
        u_bn, v_bn = cam.project(side * half_w, 0.0, 0.45)
        dr_rgb.polygon([(u_tn, v_tn), (u_tf, v_tf), (u_bf, v_bf), (u_bn, v_bn)], fill=wall_col)
        dr_sem.polygon([(u_tn, v_tn), (u_tf, v_tf), (u_bf, v_bf), (u_bn, v_bn)], fill=BG_SEM_WALL)
        # Red fire-sprinkler horizontal pipe
        u_pf, v_pf = cam.project(side * half_w, 2.55, far_z)
        u_pn, v_pn = cam.project(side * half_w, 2.55, 1.2)
        pipe_col = (85, 22, 24) if blackout else (182, 42, 42)
        dr_rgb.line([(u_pf, v_pf), (u_pn, v_pn)], fill=pipe_col, width=3)

    # 4. Epoxy basement floor + exact metric ground depth
    epoxy_base = (22, 26, 34) if blackout else (94, 104, 118)
    for py in range(int(f_bot), IMG_H):
        z_g = (cam.fy * cam.cam_h) / max(1.0, py - cam.cy)
        z_cl = min(far_z, z_g)
        c = _lit_color(epoxy_base, "b1_blackout_led" if blackout else "monsoon_overcast", z_cl)
        if not blackout:
            c = _shade(c, 1.12)
        dr_rgb.line([(0, py), (IMG_W, py)], fill=c)
        dr_dep.line([(0, py), (IMG_W, py)], fill=_z_to_depth_u8(z_cl))
        dr_sem.line([(0, py), (IMG_W, py)], fill=BG_SEM_FLOOR)

    # 5. Overhead concrete cross-beams & LED tube lights
    beam_col = (18, 22, 30) if blackout else (64, 70, 80)
    for z_b in (26.0, 19.0, 13.5, 9.0, 5.5, 3.0):
        ul, vt = cam.project(-half_w, ceil_h, z_b)
        ur, _ = cam.project(half_w, ceil_h, z_b)
        _, vb = cam.project(0.0, ceil_h - 0.35, z_b)
        dr_rgb.rectangle([max(0, ul), max(0, vt), min(IMG_W, ur), max(0, vb)], fill=beam_col)
        if not blackout:
            # Dual fluorescent LED tubes mounted under beams
            for x_tube in (-2.2, 2.2):
                tu0, tv = cam.project(x_tube - 0.55, ceil_h - 0.36, z_b)
                tu1, _ = cam.project(x_tube + 0.55, ceil_h - 0.36, z_b)
                th = max(2, int(14 / z_b))
                dr_rgb.rectangle([tu0, tv, tu1, tv + th], fill=(244, 250, 255))
                pad = max(6, int(55 / z_b))
                dr_glow.ellipse([tu0 - pad, tv - pad // 2, tu1 + pad, tv + pad], fill=(215, 236, 255, 95))

    # Emergency red EXIT sign in blackout (or HDR daylight exit ramp portal!)
    if blackout:
        ex_u, ex_v = cam.project(0.6, 2.7, 18.0)
        dr_rgb.rectangle([ex_u - 22, ex_v - 8, ex_u + 22, ex_v + 8], fill=(220, 32, 32))
        dr_rgb.text((ex_u - 16, ex_v - 6), "EXIT", fill=(255, 230, 230), font=_get_font(11, bold=True))
        dr_glow.ellipse([ex_u - 56, ex_v - 34, ex_u + 56, ex_v + 34], fill=(255, 42, 42, 135))
    elif hdr_ramp_portal:
        # Iconic 100k lux HDR exit ramp opening blowing out far B1 wall
        pu0, pv0 = cam.project(-2.3, 2.9, 29.0)
        pu1, pv1 = cam.project(2.3, 0.1, 29.0)
        dr_rgb.rectangle([pu0, pv0, pu1, pv1], fill=(248, 252, 255))
        dr_glow.rectangle([pu0 - 34, pv0 - 24, pu1 + 34, pv1 + 26], fill=(220, 240, 255, 175))
        dr_glow.rectangle([pu0 - 75, pv0 - 45, pu1 + 75, pv1 + 45], fill=(180, 218, 255, 75))

    # 6. Painted yellow central driving lane + white bay dividers on epoxy floor
    lane_col = (120, 96, 18) if blackout else (228, 184, 34)
    bay_col = (72, 78, 88) if blackout else (206, 214, 224)
    for x_lane in (-0.06, 0.06):
        u0, v0 = cam.project(x_lane, 0.0, 28.0)
        u1, v1 = cam.project(x_lane, 0.0, 0.9)
        dr_rgb.line([(u0, v0), (u1, v1)], fill=lane_col, width=2)
    for x_edge in (-2.5, 2.5):
        u0, v0 = cam.project(x_edge, 0.0, 28.0)
        u1, v1 = cam.project(x_edge, 0.0, 0.9)
        dr_rgb.line([(u0, v0), (u1, v1)], fill=bay_col, width=2)
    for z_bay in (2.5, 5.2, 8.2, 11.8, 16.0, 21.0):
        for side in (-1.0, 1.0):
            u0, v0 = cam.project(side * 2.5, 0.0, z_bay)
            u1, v1 = cam.project(side * 5.4, 0.0, z_bay)
            dr_rgb.line([(u0, v0), (u1, v1)], fill=bay_col, width=1)


def _render_bg_floor12_corridor(
    dr_rgb: ImageDraw.ImageDraw,
    dr_glow: ImageDraw.ImageDraw,
    dr_dep: ImageDraw.ImageDraw,
    dr_sem: ImageDraw.ImageDraw,
    cam: CameraParams,
    lighting: str,
    rng: random.Random,
) -> None:
    """Render Floor 12 1.80m narrow residential corridor with vitrified tiles, flat doors, and LED downlights."""
    dim = lighting == "night_patrol"
    half_w = 1.05  # ~2.1m wall-to-wall architectural shell (1.80m clear)
    ceil_h = 2.85
    far_z = 22.0

    ul_f, vt_f = cam.project(-half_w, ceil_h, far_z)
    ur_f, vb_f = cam.project(half_w, 0.0, far_z)

    # 1. Ceiling
    c_near = (182, 178, 170) if dim else (238, 235, 228)
    c_far = (128, 124, 118) if dim else (196, 192, 186)
    for py in range(0, int(vt_f) + 1):
        z_c = (cam.fy * (ceil_h - cam.cam_h)) / max(1.0, cam.cy - py)
        z_cl = min(far_z, z_c)
        dr_rgb.line([(0, py), (IMG_W, py)], fill=_lerp_rgb(c_near, c_far, z_cl / far_z))
        dr_dep.line([(0, py), (IMG_W, py)], fill=_z_to_depth_u8(z_cl))
        dr_sem.line([(0, py), (IMG_W, py)], fill=BG_SEM_SKY)

    # 2. Far corridor end wall
    end_col = (146, 140, 132) if dim else (210, 204, 196)
    dr_rgb.rectangle([int(ul_f), int(vt_f), int(ur_f), int(vb_f) + 1], fill=end_col)
    dr_dep.rectangle([int(ul_f), int(vt_f), int(ur_f), int(vb_f) + 1], fill=_z_to_depth_u8(far_z))
    dr_sem.rectangle([int(ul_f), int(vt_f), int(ur_f), int(vb_f) + 1], fill=BG_SEM_WALL)

    # 3. Left & Right cream walls (exact 3D pinhole corners so 2.15m flat doors sit well below 2.85m ceiling!)
    w_col_l = (168, 162, 152) if dim else (228, 222, 212)
    w_col_r = (158, 152, 142) if dim else (218, 212, 202)
    u_tl, v_tl = cam.project(-half_w, ceil_h, 0.45)
    u_bl, v_bl = cam.project(-half_w, 0.0, 0.45)
    u_tr, v_tr = cam.project(half_w, ceil_h, 0.45)
    u_br, v_br = cam.project(half_w, 0.0, 0.45)
    dr_rgb.polygon([(u_tl, v_tl), (ul_f, vt_f), (ul_f, vb_f), (u_bl, v_bl)], fill=w_col_l, outline=_shade(w_col_l, 0.86))
    dr_rgb.polygon([(u_tr, v_tr), (ur_f, vt_f), (ur_f, vb_f), (u_br, v_br)], fill=w_col_r, outline=_shade(w_col_r, 0.86))
    dr_sem.polygon([(u_tl, v_tl), (ul_f, vt_f), (ul_f, vb_f), (u_bl, v_bl)], fill=BG_SEM_WALL)
    dr_sem.polygon([(u_tr, v_tr), (ur_f, vt_f), (ur_f, vb_f), (u_br, v_br)], fill=BG_SEM_WALL)

    # Perspective wall depth fill (horizontal bands approximating x=±half_w)
    for px in range(0, int(ul_f)):
        z_w = (cam.fx * half_w) / max(1.0, cam.cx - px)
        z_cl = min(far_z, z_w)
        v_top_w = max(0, int(cam.cy + cam.fy * ((cam.cam_h - ceil_h) / z_cl)))
        v_bot_w = min(IMG_H, int(cam.cy + cam.fy * (cam.cam_h / z_cl)))
        dr_dep.line([(px, v_top_w), (px, v_bot_w)], fill=_z_to_depth_u8(z_cl))
    for px in range(int(ur_f), IMG_W):
        z_w = (cam.fx * half_w) / max(1.0, px - cam.cx)
        z_cl = min(far_z, z_w)
        v_top_w = max(0, int(cam.cy + cam.fy * ((cam.cam_h - ceil_h) / z_cl)))
        v_bot_w = min(IMG_H, int(cam.cy + cam.fy * (cam.cam_h / z_cl)))
        dr_dep.line([(px, v_top_w), (px, v_bot_w)], fill=_z_to_depth_u8(z_cl))

    # Dark granite wall skirting baseboard
    skirt_c = (62, 58, 56) if dim else (84, 78, 74)
    for side in (-1.0, 1.0):
        u0, v0 = cam.project(side * half_w, 0.14, far_z)
        u1, v1 = cam.project(side * half_w, 0.14, 0.45)
        u2, v2 = cam.project(side * half_w, 0.0, 0.45)
        u3, v3 = cam.project(side * half_w, 0.0, far_z)
        dr_rgb.polygon([(u0, v0), (u1, v1), (u2, v2), (u3, v3)], fill=skirt_c)

    # Recessed teakwood flat doors (1201..1208) along corridor walls
    flat_nums = [1201, 1202, 1203, 1204, 1205, 1206]
    door_c = (94, 52, 28) if dim else (132, 74, 38)
    frame_c = (56, 32, 18) if dim else (78, 44, 24)
    for idx, z_door in enumerate((3.6, 8.2, 13.8)):
        for side_idx, side in enumerate((-1.0, 1.0)):
            u_n, vt_n = cam.project(side * half_w, 2.10, z_door)
            u_f, vt_f_d = cam.project(side * half_w, 2.10, z_door + 1.05)
            _, vb_n = cam.project(side * half_w, 0.0, z_door)
            _, vb_f_d = cam.project(side * half_w, 0.0, z_door + 1.05)
            poly = [(u_n, vt_n), (u_f, vt_f_d), (u_f, vb_f_d), (u_n, vb_n)]
            dr_rgb.polygon(poly, fill=door_c, outline=frame_c)
            # Brass flat number plaque
            pl_u, pl_v = cam.project(side * half_w, 1.62, z_door + 0.52)
            if 12 < pl_u < IMG_W - 12 and z_door < 10.0:
                dr_rgb.rectangle([pl_u - 11, pl_v - 5, pl_u + 11, pl_v + 5], fill=(224, 188, 92), outline=frame_c)
                fnum = str(flat_nums[(idx * 2 + side_idx) % len(flat_nums)])
                _draw_fitted_text(dr_rgb, (pl_u - 11, pl_v - 5, pl_u + 11, pl_v + 5), fnum, (32, 24, 16), mono=True, max_size=9)

    # 4. Glossy vitrified corridor tile floor + perspective grout lines
    tile_near = (170, 166, 160) if dim else (228, 224, 218)
    tile_far = (122, 118, 112) if dim else (186, 182, 176)
    for py in range(int(vb_f), IMG_H):
        z_g = (cam.fy * cam.cam_h) / max(1.0, py - cam.cy)
        z_cl = min(far_z, z_g)
        ul_g, _ = cam.project(-half_w, 0.0, z_cl)
        ur_g, _ = cam.project(half_w, 0.0, z_cl)
        col = _lerp_rgb(tile_near, tile_far, z_cl / far_z)
        dr_rgb.line([(max(0, ul_g), py), (min(IMG_W, ur_g), py)], fill=col)
        dr_dep.line([(max(0, ul_g), py), (min(IMG_W, ur_g), py)], fill=_z_to_depth_u8(z_cl))
        dr_sem.line([(max(0, ul_g), py), (min(IMG_W, ur_g), py)], fill=BG_SEM_FLOOR)

    grout_c = (132, 128, 122) if dim else (182, 178, 170)
    for x_t in (-0.6, 0.0, 0.6):
        u0, v0 = cam.project(x_t, 0.0, far_z)
        u1, v1 = cam.project(x_t, 0.0, 0.75)
        dr_rgb.line([(u0, v0), (u1, v1)], fill=grout_c, width=1)
    for z_t in (1.2, 1.8, 2.5, 3.3, 4.3, 5.5, 7.0, 9.0, 11.5, 14.5, 18.0):
        ul, vl = cam.project(-half_w, 0.0, z_t)
        ur, vr = cam.project(half_w, 0.0, z_t)
        dr_rgb.line([(ul, vl), (ur, vr)], fill=grout_c, width=1)

    # 5. Recessed warm LED ceiling downlights + specular reflection blobs on glossy tiles
    for z_l in (2.4, 5.8, 9.8, 14.5, 19.0):
        lu, lv = cam.project(0.0, ceil_h, z_l)
        lr = max(3, int(26 / z_l))
        dr_rgb.ellipse([lu - lr, lv - lr // 2, lu + lr, lv + lr // 2], fill=(255, 250, 232))
        dr_glow.ellipse([lu - lr * 3, lv - lr * 2, lu + lr * 3, lv + lr * 2], fill=(255, 240, 200, 110))
        # Floor glossy tile specular reflection
        fu, fv = cam.project(0.0, 0.0, z_l)
        dr_glow.ellipse([fu - lr * 2, fv - lr // 2, fu + lr * 2, fv + lr // 2], fill=(255, 248, 224, 55))


# ---------------------------------------------------------------------------
# Multi-Part Object Renderers (Synchronized RGB + Glow + Depth + Semantic + Instance)
# ---------------------------------------------------------------------------


def _draw_ground_shadow(
    dr_rgb: ImageDraw.ImageDraw,
    x0: float,
    x1: float,
    by: float,
    lighting: str,
) -> None:
    """Paint soft perspective cast ground shadow anchored under standing objects."""
    w = max(6.0, x1 - x0)
    sh_h = max(3.0, min(18.0, w * 0.14))
    if lighting == "noon":
        sx0, sx1 = x0 + w * 0.06, x1 - w * 0.06
        col = (44, 46, 52)
    elif lighting == "sunset_glare":
        sx0, sx1 = x0 - w * 0.12, x1 + w * 0.52
        col = (54, 44, 42)
    elif lighting == "monsoon_overcast":
        sx0, sx1 = x0 + w * 0.04, x1 - w * 0.04
        col = (52, 58, 66)
    elif lighting == "b1_blackout_led":
        sx0, sx1 = x0 - w * 0.05, x1 + w * 0.05
        col = (8, 10, 14)
    else:
        sx0, sx1 = x0, x1
        col = (18, 24, 34)
    dr_rgb.ellipse([sx0, by - sh_h * 0.45, sx1, by + sh_h * 0.65], fill=col)


def _paint_mask_poly(
    dr_dep: ImageDraw.ImageDraw,
    dr_sem: ImageDraw.ImageDraw,
    dr_inst: ImageDraw.ImageDraw,
    coords: list[tuple[float, float]],
    depth_val: int,
    sem_rgb: tuple[int, int, int],
    inst_id: int,
) -> None:
    dr_dep.polygon(coords, fill=depth_val)
    dr_sem.polygon(coords, fill=sem_rgb)
    dr_inst.polygon(coords, fill=inst_id)


def _paint_mask_rect(
    dr_dep: ImageDraw.ImageDraw,
    dr_sem: ImageDraw.ImageDraw,
    dr_inst: ImageDraw.ImageDraw,
    box: list[float],
    depth_val: int,
    sem_rgb: tuple[int, int, int],
    inst_id: int,
) -> None:
    dr_dep.rectangle(box, fill=depth_val)
    dr_sem.rectangle(box, fill=sem_rgb)
    dr_inst.rectangle(box, fill=inst_id)


def _paint_mask_ellipse(
    dr_dep: ImageDraw.ImageDraw,
    dr_sem: ImageDraw.ImageDraw,
    dr_inst: ImageDraw.ImageDraw,
    box: list[float],
    depth_val: int,
    sem_rgb: tuple[int, int, int],
    inst_id: int,
) -> None:
    dr_dep.ellipse(box, fill=depth_val)
    dr_sem.ellipse(box, fill=sem_rgb)
    dr_inst.ellipse(box, fill=inst_id)


def _render_object(
    obj: SceneObject,
    inst_id: int,
    cam: CameraParams,
    lighting: str,
    level: str,
    rgb_img: Image.Image,
    dr_rgb: ImageDraw.ImageDraw,
    dr_glow: ImageDraw.ImageDraw,
    dr_dep: ImageDraw.ImageDraw,
    dr_sem: ImageDraw.ImageDraw,
    dr_inst: ImageDraw.ImageDraw,
    rng: random.Random,
) -> tuple[int, int, int, int] | None:
    """
    Render one multi-part 3D-projected object simultaneously across RGB, Glow,
    Metric Depth, Semantic Segmentation, and Instance ID masks.
    Returns raw projected bounding box (rx0, ry0, rx1, ry1) clipped to image bounds.
    """
    spec = CLASS_BY_NAME[obj.kind]
    depth_val = _z_to_depth_u8(obj.z_m)
    sem_rgb = spec.semantic_rgb

    # Compute perspective ground-contact center and projected dimensions
    u_c, v_bot = cam.project(obj.x_m, 0.0, obj.z_m)
    _, v_top = cam.project(obj.x_m, obj.height_m, obj.z_m)
    px_w = cam.fx * (obj.width_m / max(0.45, obj.z_m))
    px_h = max(3.0, v_bot - v_top)

    x0 = u_c - px_w * 0.5
    x1 = u_c + px_w * 0.5
    y0 = v_top
    y1 = v_bot

    # Quick frustum cull
    if x1 < 0 or x0 >= IMG_W or y1 < 0 or y0 >= IMG_H:
        return None

    # ---- GROUND-PLANE FEATURES ----
    if obj.kind == "puddle":
        # Perspective ground-plane ellipse with organic lobes + level-aware reflection + shimmer
        u_fl, v_f = cam.project(obj.x_m - obj.width_m * 0.5, 0.0, obj.z_m + 1.1)
        u_fr, _ = cam.project(obj.x_m + obj.width_m * 0.5, 0.0, obj.z_m + 1.1)
        u_nl, v_n = cam.project(obj.x_m - obj.width_m * 0.52, 0.0, max(0.7, obj.z_m - 0.9))
        u_nr, _ = cam.project(obj.x_m + obj.width_m * 0.52, 0.0, max(0.7, obj.z_m - 0.9))
        px0, px1 = min(u_fl, u_nl), max(u_fr, u_nr)
        py0, py1 = v_f, v_n
        pw_p = max(12.0, px1 - px0)
        ph_p = max(6.0, py1 - py0)

        # Dark wet rim
        wet_rim = (12, 16, 22) if lighting == "b1_blackout_led" else _lit_color((42, 50, 62), lighting, obj.z_m)
        dr_rgb.ellipse([px0 - 3, py0 - 2, px1 + 3, py1 + 2], fill=wet_rim)

        # Environment-mirroring water body (sky outdoors, ceiling/LED tubes/emergency glow in B1!)
        if lighting == "b1_blackout_led":
            refl_col = (24, 30, 42)
            inner_col = (44, 52, 66)
            shim_col = (186, 178, 164)
        elif level == "B1":
            refl_col = (68, 78, 94)
            inner_col = (108, 122, 140)
            shim_col = (212, 224, 240)
        else:
            refl_col = (
                (175, 206, 232) if lighting == "noon"
                else (232, 162, 102) if lighting == "sunset_glare"
                else (136, 158, 178) if lighting == "monsoon_overcast"
                else (34, 54, 88)
            )
            inner_col = _lerp_rgb(refl_col, (215, 232, 248), 0.35)
            shim_col = (242, 248, 255) if lighting != "sunset_glare" else (255, 224, 168)

        dr_rgb.ellipse([px0, py0, px1, py1], fill=refl_col)
        dr_rgb.ellipse(
            [px0 + pw_p * 0.14, py0 + ph_p * 0.16, px1 - pw_p * 0.08, py1 - ph_p * 0.12],
            fill=inner_col,
        )
        dr_rgb.ellipse(
            [px0 + pw_p * 0.55, py0 + ph_p * 0.25, px1 + pw_p * 0.12, py1 - ph_p * 0.05],
            fill=refl_col,
        )
        # Crisp specular shimmer ripples
        for s_i in range(4):
            sy = py0 + ph_p * (0.25 + s_i * 0.17)
            sw = pw_p * rng.uniform(0.18, 0.38)
            sx = px0 + pw_p * rng.uniform(0.15, 0.55)
            dr_rgb.line([(sx, sy), (sx + sw, sy)], fill=shim_col, width=1)
        if level == "G":
            dr_glow.ellipse([px0 + pw_p * 0.2, py0 + ph_p * 0.2, px1 - pw_p * 0.2, py1 - ph_p * 0.2], fill=(210, 235, 255, 32))

        # Depth remains true ground plane (already painted); mark semantic + instance!
        dr_sem.ellipse([px0, py0, px1, py1], fill=sem_rgb)
        dr_inst.ellipse([px0, py0, px1, py1], fill=inst_id)
        return (max(0, int(px0)), max(0, int(py0)), min(IMG_W, int(px1 + 1)), min(IMG_H, int(py1 + 1)))

    if obj.kind == "speed_breaker":
        # Raised alternating yellow-black rubber blocks across roadway
        u_fl, v_f = cam.project(obj.x_m - obj.width_m * 0.5, 0.0, obj.z_m + 0.38)
        u_fr, _ = cam.project(obj.x_m + obj.width_m * 0.5, 0.0, obj.z_m + 0.38)
        u_nl, v_n = cam.project(obj.x_m - obj.width_m * 0.5, 0.0, max(0.65, obj.z_m - 0.18))
        u_nr, _ = cam.project(obj.x_m + obj.width_m * 0.5, 0.0, max(0.65, obj.z_m - 0.18))
        _, v_crest = cam.project(obj.x_m, 0.085, obj.z_m + 0.1)
        v_top_sb = min(v_f, v_crest)

        # Shadow behind speed breaker
        dr_rgb.polygon([(u_fl, v_f), (u_fr, v_f), (u_fr, v_f - 2), (u_fl, v_f - 2)], fill=(25, 28, 34))

        num_blocks = 10
        yel = _lit_color((248, 202, 22), lighting, obj.z_m)
        blk = _lit_color((28, 30, 36), lighting, obj.z_m)
        for bi in range(num_blocks):
            t0, t1 = bi / num_blocks, (bi + 1) / num_blocks
            bx0_f = u_fl + (u_fr - u_fl) * t0
            bx1_f = u_fl + (u_fr - u_fl) * t1
            bx0_n = u_nl + (u_nr - u_nl) * t0
            bx1_n = u_nl + (u_nr - u_nl) * t1
            col = yel if bi % 2 == 0 else blk
            dr_rgb.polygon([(bx0_f, v_top_sb), (bx1_f, v_top_sb), (bx1_n, v_n), (bx0_n, v_n)], fill=col)
            # Highlight strip along top ridge
            dr_rgb.line([(bx0_f, v_top_sb + 1), (bx1_f, v_top_sb + 1)], fill=_shade(col, 1.18), width=1)

        poly = [(u_fl, v_top_sb), (u_fr, v_top_sb), (u_nr, v_n), (u_nl, v_n)]
        _paint_mask_poly(dr_dep, dr_sem, dr_inst, poly, depth_val, sem_rgb, inst_id)
        return (
            max(0, int(min(u_fl, u_nl))),
            max(0, int(v_top_sb)),
            min(IMG_W, int(max(u_fr, u_nr) + 1)),
            min(IMG_H, int(v_n + 1)),
        )

    # ---- STANDING OBJECTS: Ground cast shadow first ----
    if obj.kind not in ("glass_door", "fire_door"):
        _draw_ground_shadow(dr_rgb, x0, x1, y1, lighting)

    body_c = _lit_color(obj.color_rgb, lighting, obj.z_m)
    dark_c = _shade(body_c, 0.65)
    light_c = _shade(body_c, 1.18)

    if obj.kind == "pillar":
        # 3D concrete column with side bevel, dirt scuff, crisp yellow-black chevrons, and auto-fitted B1-A4 stencil!
        side_w = max(3.0, px_w * 0.22)
        side_sign = -1.0 if u_c > cam.cx else 1.0
        if side_sign > 0:
            side_box = [x1, y0, x1 + side_w, y1]
            full_x0, full_x1 = x0, x1 + side_w
        else:
            side_box = [x0 - side_w, y0, x0, y1]
            full_x0, full_x1 = x0 - side_w, x1

        dr_rgb.rectangle([x0, y0, x1, y1], fill=body_c, outline=dark_c)
        dr_rgb.rectangle(side_box, fill=dark_c)

        # Base dirt scuffing
        dr_rgb.rectangle([x0, y1 - px_h * 0.08, x1, y1], fill=_shade(body_c, 0.58))

        # High-vis crisp alternating yellow-black safety chevron band (0.45m..1.15m height)
        cy0 = y1 - px_h * 0.38
        cy1 = y1 - px_h * 0.14
        yel = _lit_color((248, 202, 24), lighting, obj.z_m)
        blk = _lit_color((22, 24, 30), lighting, obj.z_m)
        dr_rgb.rectangle([x0 + 1, cy0, x1 - 1, cy1], fill=yel)
        dr_rgb.rectangle([side_box[0], cy0, side_box[2], cy1], fill=_shade(yel, 0.72))
        n_stripes = 4
        band_h = max(4.0, cy1 - cy0)
        step = band_h / n_stripes
        slant = min(step * 0.42, (x1 - x0) * 0.22)
        for si in range(n_stripes):
            sy_a = cy0 + si * step
            sy_b = min(cy1, sy_a + step * 0.44)
            dr_rgb.polygon(
                [
                    (x0 + 1, sy_a),
                    (x1 - 1, min(cy1, sy_a + slant)),
                    (x1 - 1, min(cy1, sy_b + slant)),
                    (x0 + 1, sy_b),
                ],
                fill=blk,
            )

        # Auto-fitted stenciled grid ID sign plate (e.g., B1-A4)
        stencil = obj.stencil_id or "B1-A4"
        if px_w >= 18:
            py_s0 = y1 - px_h * 0.60
            py_s1 = y1 - px_h * 0.44
            dr_rgb.rectangle([x0 + 2, py_s0, x1 - 2, py_s1], fill=_lit_color((248, 246, 236), lighting, obj.z_m), outline=blk)
            _draw_fitted_text(dr_rgb, (x0 + 2, py_s0, x1 - 2, py_s1), stencil, (20, 24, 32), mono=True, max_size=16)

        _paint_mask_rect(dr_dep, dr_sem, dr_inst, [full_x0, y0, full_x1, y1], depth_val, sem_rgb, inst_id)
        return (max(0, int(full_x0)), max(0, int(y0)), min(IMG_W, int(full_x1 + 1)), min(IMG_H, int(y1 + 1)))

    if obj.kind == "car":
        # Multi-part Indian SUV (chassis, wheels, greenhouse, windshield, roof rails, headlights/taillights, optional open boot!)
        wheel_h = px_h * 0.22
        wheel_w = px_w * 0.18
        chassis_y0 = y0 + px_h * 0.40
        chassis_y1 = y1 - wheel_h * 0.45

        # Wheels + alloy hubs
        tire_c = _lit_color((24, 26, 30), lighting, obj.z_m)
        hub_c = _lit_color((165, 174, 186), lighting, obj.z_m)
        for wx0 in (x0 + px_w * 0.05, x1 - px_w * 0.05 - wheel_w):
            dr_rgb.rounded_rectangle([wx0, y1 - wheel_h, wx0 + wheel_w, y1], radius=max(2, int(wheel_w * 0.25)), fill=tire_c)
            dr_rgb.ellipse([wx0 + wheel_w * 0.25, y1 - wheel_h * 0.72, wx0 + wheel_w * 0.75, y1 - wheel_h * 0.25], fill=hub_c)

        # Lower SUV body + metallic bumper
        dr_rgb.rounded_rectangle([x0, chassis_y0, x1, chassis_y1], radius=max(3, int(px_w * 0.06)), fill=body_c, outline=dark_c)
        dr_rgb.rectangle([x0 + px_w * 0.02, chassis_y1 - px_h * 0.11, x1 - px_w * 0.02, chassis_y1], fill=_shade(dark_c, 0.7))

        # Upper cabin greenhouse (tapered trapezoid)
        cab_inset = px_w * 0.12
        cab_poly = [
            (x0 + cab_inset, y0 + px_h * 0.05),
            (x1 - cab_inset, y0 + px_h * 0.05),
            (x1 - px_w * 0.04, chassis_y0 + 2),
            (x0 + px_w * 0.04, chassis_y0 + 2),
        ]
        dr_rgb.polygon(cab_poly, fill=light_c, outline=dark_c)

        # Roof rails
        dr_rgb.line([(x0 + cab_inset + 2, y0 + px_h * 0.03), (x1 - cab_inset - 2, y0 + px_h * 0.03)], fill=(55, 62, 72), width=2)

        # Dark reflective windshield / rear glass + diagonal sky highlight
        win_poly = [
            (x0 + cab_inset + px_w * 0.05, y0 + px_h * 0.11),
            (x1 - cab_inset - px_w * 0.05, y0 + px_h * 0.11),
            (x1 - px_w * 0.10, chassis_y0 - 2),
            (x0 + px_w * 0.10, chassis_y0 - 2),
        ]
        glass_c = _lit_color((32, 46, 66), lighting, obj.z_m)
        dr_rgb.polygon(win_poly, fill=glass_c)
        dr_rgb.line(
            [(x0 + cab_inset + px_w * 0.12, y0 + px_h * 0.13), (x0 + cab_inset + px_w * 0.24, chassis_y0 - 4)],
            fill=_lerp_rgb(glass_c, (210, 232, 250), 0.45),
            width=max(1, int(px_w * 0.03)),
        )

        # Side mirrors
        mr_w = max(3.0, px_w * 0.07)
        mr_h = max(3.0, px_h * 0.07)
        dr_rgb.rectangle([x0 - mr_w * 0.7, chassis_y0 - mr_h, x0 + 2, chassis_y0], fill=dark_c)
        dr_rgb.rectangle([x1 - 2, chassis_y0 - mr_h, x1 + mr_w * 0.7, chassis_y0], fill=dark_c)

        # Raised open SUV boot overhang (camera overhang trap!)
        boot_y0 = y0
        if obj.open_boot:
            boot_y0 = y0 - px_h * 0.24
            boot_poly = [
                (x0 + px_w * 0.12, boot_y0),
                (x1 - px_w * 0.12, boot_y0),
                (x1 - cab_inset, y0 + px_h * 0.08),
                (x0 + cab_inset, y0 + px_h * 0.08),
            ]
            dr_rgb.polygon(boot_poly, fill=dark_c, outline=(25, 30, 38))
            # Dark interior boot cavity
            dr_rgb.rectangle([x0 + px_w * 0.14, y0 + px_h * 0.12, x1 - px_w * 0.14, chassis_y0 + px_h * 0.08], fill=(16, 18, 24))

        # Grille / Telangana license plate (TS 07)
        pl_w = px_w * 0.24
        pl_h = max(4.0, px_h * 0.09)
        pl_y = chassis_y0 + px_h * 0.22
        dr_rgb.rectangle([u_c - pl_w * 0.5, pl_y, u_c + pl_w * 0.5, pl_y + pl_h], fill=(242, 244, 248), outline=(40, 45, 52))
        _draw_fitted_text(dr_rgb, (u_c - pl_w * 0.5, pl_y, u_c + pl_w * 0.5, pl_y + pl_h), "TS07", (20, 24, 30), mono=True, max_size=12)

        # Headlights OR Reversing brake + white reverse lamps with real glow bloom!
        lt_w = max(5.0, px_w * 0.16)
        lt_h = max(4.0, px_h * 0.09)
        lt_y = chassis_y0 + px_h * 0.10
        if obj.reversing or obj.yaw_hint == "rear":
            for lx0 in (x0 + px_w * 0.05, x1 - px_w * 0.05 - lt_w):
                dr_rgb.rectangle([lx0, lt_y, lx0 + lt_w, lt_y + lt_h], fill=(245, 36, 36))
                if obj.reversing:
                    # Bright white reverse backup lamp inset + strong red/white bloom!
                    dr_rgb.rectangle([lx0 + lt_w * 0.35, lt_y + lt_h * 0.2, lx0 + lt_w * 0.72, lt_y + lt_h * 0.85], fill=(255, 255, 245))
                    rad = max(14, int(px_w * 0.28))
                    dr_glow.ellipse([lx0 - rad, lt_y - rad, lx0 + lt_w + rad, lt_y + lt_h + rad], fill=(255, 48, 42, 165))
                    dr_glow.ellipse([lx0 - rad * 0.5, lt_y - rad * 0.5, lx0 + lt_w + rad * 0.5, lt_y + lt_h + rad * 0.5], fill=(255, 248, 225, 185))
        else:
            # Front grille + headlights
            dr_rgb.rectangle([x0 + px_w * 0.25, lt_y, x1 - px_w * 0.25, lt_y + lt_h * 1.1], fill=(26, 30, 38))
            hl_col = (255, 252, 232) if obj.headlights_on else _lit_color((225, 234, 242), lighting, obj.z_m)
            for lx0 in (x0 + px_w * 0.05, x1 - px_w * 0.05 - lt_w):
                dr_rgb.rectangle([lx0, lt_y, lx0 + lt_w, lt_y + lt_h], fill=hl_col)
                if obj.headlights_on:
                    rad = max(18, int(px_w * 0.36))
                    dr_glow.ellipse([lx0 - rad, lt_y - rad, lx0 + lt_w + rad, lt_y + lt_h + rad], fill=(255, 248, 212, 185))
                    dr_glow.ellipse([lx0 - rad * 1.8, lt_y - rad * 1.1, lx0 + lt_w + rad * 1.8, lt_y + lt_h + rad * 1.4], fill=(225, 238, 255, 85))

        # Tight composite silhouette onto Depth, Semantic, Instance
        _paint_mask_rect(dr_dep, dr_sem, dr_inst, [x0, chassis_y0, x1, y1], depth_val, sem_rgb, inst_id)
        _paint_mask_poly(dr_dep, dr_sem, dr_inst, cab_poly, depth_val, sem_rgb, inst_id)
        if obj.open_boot:
            _paint_mask_rect(dr_dep, dr_sem, dr_inst, [x0 + px_w * 0.12, boot_y0, x1 - px_w * 0.12, chassis_y0], depth_val, sem_rgb, inst_id)
        return (max(0, int(x0 - mr_w)), max(0, int(boot_y0)), min(IMG_W, int(x1 + mr_w + 1)), min(IMG_H, int(y1 + 1)))

    if obj.kind == "water_tanker":
        # Authentic Indian HMWSSB / Private Municipal Water Tanker Truck!
        wheel_h = px_h * 0.22
        tank_y0 = y0 + px_h * 0.08
        tank_y1 = y1 - wheel_h * 1.1
        # Heavy undercarriage + dual rear tires
        dr_rgb.rectangle([x0 + px_w * 0.06, tank_y1 - 4, x1 - px_w * 0.06, y1 - wheel_h * 0.45], fill=_lit_color((36, 40, 46), lighting, obj.z_m))
        for wx0 in (x0 + px_w * 0.08, x0 + px_w * 0.20, x1 - px_w * 0.28, x1 - px_w * 0.16):
            tw = px_w * 0.10
            dr_rgb.rounded_rectangle([wx0, y1 - wheel_h, wx0 + tw, y1], radius=2, fill=_lit_color((22, 24, 28), lighting, obj.z_m))

        # Cylindrical water tank with multi-band vertical cylindrical shading
        tank_blue = _lit_color(obj.color_rgb, lighting, obj.z_m)
        tank_orange = _lit_color((234, 114, 24), lighting, obj.z_m)
        tank_h = max(8.0, tank_y1 - tank_y0)
        dr_rgb.rounded_rectangle([x0, tank_y0, x1, tank_y1], radius=max(6, int(tank_h * 0.35)), fill=tank_blue, outline=_shade(tank_blue, 0.55))
        # Specular cylindrical highlight along upper third
        dr_rgb.rectangle([x0 + px_w * 0.06, tank_y0 + tank_h * 0.12, x1 - px_w * 0.06, tank_y0 + tank_h * 0.26], fill=_lerp_rgb(tank_blue, (245, 250, 255), 0.42))
        # Mid orange/white municipal stripe
        stripe_y0 = tank_y0 + tank_h * 0.44
        stripe_y1 = tank_y0 + tank_h * 0.66
        dr_rgb.rectangle([x0 + 2, stripe_y0, x1 - 2, stripe_y1], fill=tank_orange)
        # Underside cylindrical shadow
        dr_rgb.rectangle([x0 + px_w * 0.04, tank_y0 + tank_h * 0.78, x1 - px_w * 0.04, tank_y1 - 2], fill=_shade(tank_blue, 0.58))

        # Top hatch dome + rear ladder rungs
        dr_rgb.rectangle([u_c - px_w * 0.12, y0, u_c + px_w * 0.12, tank_y0 + 3], fill=_shade(tank_blue, 0.75))

        # Auto-fitted stenciled "WATER" / "HMWSSB WATER" lettering strictly inside tank stripe!
        tank_lbl = "HMWSSB WATER" if px_w >= 86 else "WATER"
        _draw_fitted_text(dr_rgb, (x0 + 3, stripe_y0, x1 - 3, stripe_y1), tank_lbl, (252, 252, 248), bold=True, max_size=14)

        # Rear red-white striped hazard bumper
        bm_y0 = tank_y1 + 1
        bm_y1 = min(y1 - wheel_h * 0.4, bm_y0 + max(5.0, px_h * 0.07))
        for si in range(8):
            bx0 = x0 + (si / 8.0) * px_w
            bx1 = x0 + ((si + 1) / 8.0) * px_w
            dr_rgb.rectangle([bx0, bm_y0, bx1, bm_y1], fill=(228, 36, 36) if si % 2 == 0 else (242, 242, 242))

        _paint_mask_rect(dr_dep, dr_sem, dr_inst, [x0, tank_y0, x1, y1], depth_val, sem_rgb, inst_id)
        return (max(0, int(x0)), max(0, int(y0)), min(IMG_W, int(x1 + 1)), min(IMG_H, int(y1 + 1)))

    if obj.kind == "festival_tent":
        # Authentic Indian Shamiana Pandal Canopy (saffron/magenta stripes, draped curtains, marigold toran!)
        pole_w = max(3.0, px_w * 0.035)
        roof_y1 = y0 + px_h * 0.34
        saffron = _lit_color((242, 118, 22), lighting, obj.z_m)
        magenta = _lit_color((196, 32, 96), lighting, obj.z_m)
        gold = _lit_color((250, 204, 21), lighting, obj.z_m)
        green = _lit_color((28, 138, 56), lighting, obj.z_m)
        cream = _lit_color((248, 236, 210), lighting, obj.z_m)

        # Draped side curtains & steel poles
        dr_rgb.rectangle([x0, roof_y1, x0 + px_w * 0.13, y1], fill=saffron, outline=_shade(saffron, 0.7))
        dr_rgb.rectangle([x1 - px_w * 0.13, roof_y1, x1, y1], fill=saffron, outline=_shade(saffron, 0.7))
        dr_rgb.rectangle([x0 + px_w * 0.05, roof_y1, x0 + px_w * 0.05 + pole_w, y1], fill=_lit_color((185, 192, 200), lighting, obj.z_m))
        dr_rgb.rectangle([x1 - px_w * 0.05 - pole_w, roof_y1, x1 - px_w * 0.05, y1], fill=_lit_color((185, 192, 200), lighting, obj.z_m))

        # Interior warm back backdrop drape (partially blocking road)
        dr_rgb.rectangle([x0 + px_w * 0.13, roof_y1, x1 - px_w * 0.13, y1 - px_h * 0.04], fill=_shade(cream, 0.78))

        # Pitched striped shamiana roof canopy
        roof_poly = [(u_c, y0), (x1 + px_w * 0.04, roof_y1), (x0 - px_w * 0.04, roof_y1)]
        dr_rgb.polygon(roof_poly, fill=magenta, outline=_shade(magenta, 0.65))
        n_stripes = 7
        for si in range(n_stripes):
            t0 = si / n_stripes
            t1 = (si + 1) / n_stripes
            rx0 = (x0 - px_w * 0.04) + (px_w * 1.08) * t0
            rx1 = (x0 - px_w * 0.04) + (px_w * 1.08) * t1
            col = saffron if si % 2 == 0 else magenta
            dr_rgb.polygon([(u_c, y0), (rx1, roof_y1), (rx0, roof_y1)], fill=col)

        # Scalloped valance + marigold & mango-leaf toran garland!
        val_h = max(4.0, px_h * 0.07)
        dr_rgb.rectangle([x0 - 2, roof_y1, x1 + 2, roof_y1 + val_h], fill=magenta)
        n_swags = max(4, min(10, int(px_w / 18)))
        for gi in range(n_swags):
            gx0 = x0 + (gi / n_swags) * px_w
            gx1 = x0 + ((gi + 1) / n_swags) * px_w
            gmid = (gx0 + gx1) * 0.5
            dr_rgb.arc([gx0, roof_y1, gx1, roof_y1 + val_h * 2.2], start=0, end=180, fill=gold, width=max(2, int(px_w * 0.015)))
            dr_rgb.ellipse([gmid - 3, roof_y1 + val_h * 0.9, gmid + 3, roof_y1 + val_h * 1.5], fill=green)

        _paint_mask_poly(dr_dep, dr_sem, dr_inst, roof_poly, depth_val, sem_rgb, inst_id)
        _paint_mask_rect(dr_dep, dr_sem, dr_inst, [x0, roof_y1, x1, y1], depth_val, sem_rgb, inst_id)
        return (max(0, int(x0 - px_w * 0.04)), max(0, int(y0)), min(IMG_W, int(x1 + px_w * 0.04 + 1)), min(IMG_H, int(y1 + 1)))

    if obj.kind == "scooter":
        # Swiggy / Zomato / Resident Indian Scooter (apron, wheels, handlebar, delivery top-box, glowing headlight!)
        wheel_h = px_h * 0.30
        wheel_w = max(4.0, px_w * 0.30)
        # Front wheel + mudguard
        dr_rgb.rounded_rectangle([u_c - wheel_w * 0.5, y1 - wheel_h, u_c + wheel_w * 0.5, y1], radius=3, fill=_lit_color((24, 26, 32), lighting, obj.z_m))
        # Delivery top-box behind seat (Swiggy orange / Zomato red!)
        if obj.delivery_brand:
            box_c = _lit_color((248, 118, 20) if obj.delivery_brand == "Swiggy" else (220, 38, 48), lighting, obj.z_m)
            bx0, bx1 = x0 + px_w * 0.06, x1 - px_w * 0.06
            by0, by1 = y0 + px_h * 0.02, y0 + px_h * 0.44
            dr_rgb.rounded_rectangle([bx0, by0, bx1, by1], radius=3, fill=box_c, outline=_shade(box_c, 0.65))
            _draw_fitted_text(dr_rgb, (bx0 + 2, by0 + 2, bx1 - 2, by1 - 2), obj.delivery_brand.upper(), (255, 255, 255), bold=True, max_size=11)

        # Front apron / leg shield
        apron_poly = [
            (u_c - px_w * 0.38, y0 + px_h * 0.30),
            (u_c + px_w * 0.38, y0 + px_h * 0.30),
            (u_c + px_w * 0.44, y1 - wheel_h * 0.55),
            (u_c - px_w * 0.44, y1 - wheel_h * 0.55),
        ]
        dr_rgb.polygon(apron_poly, fill=body_c, outline=dark_c)

        # Handlebar & twin mirrors
        hb_y = y0 + px_h * 0.24
        dr_rgb.line([(x0, hb_y), (x1, hb_y)], fill=(38, 42, 50), width=max(2, int(px_h * 0.045)))
        dr_rgb.ellipse([x0 - 2, hb_y - px_h * 0.10, x0 + px_w * 0.14, hb_y], fill=(48, 54, 64))
        dr_rgb.ellipse([x1 - px_w * 0.14, hb_y - px_h * 0.10, x1 + 2, hb_y], fill=(48, 54, 64))

        # Headlight cowl + glowing beam
        hl_r = max(3.0, px_w * 0.14)
        hl_y = y0 + px_h * 0.30
        hl_col = (255, 252, 224) if obj.headlights_on else _lit_color((226, 236, 246), lighting, obj.z_m)
        dr_rgb.ellipse([u_c - hl_r, hl_y - hl_r * 0.7, u_c + hl_r, hl_y + hl_r * 0.7], fill=hl_col, outline=dark_c)
        if obj.headlights_on:
            gr = max(12, int(px_w * 0.55))
            dr_glow.ellipse([u_c - gr, hl_y - gr, u_c + gr, hl_y + gr], fill=(255, 246, 200, 165))

        _paint_mask_rect(dr_dep, dr_sem, dr_inst, [x0 + px_w * 0.06, y0 + px_h * 0.04, x1 - px_w * 0.06, y1], depth_val, sem_rgb, inst_id)
        return (max(0, int(x0)), max(0, int(y0)), min(IMG_W, int(x1 + 1)), min(IMG_H, int(y1 + 1)))

    if obj.kind in ("human_adult", "human_child"):
        # Articulated Indian pedestrian / darting kid (head, hair, torso kurta/tee, arms, striding legs!)
        is_child = obj.kind == "human_child"
        head_r = max(3.0, px_h * (0.115 if is_child else 0.085))
        head_cy = y0 + head_r
        neck_y = head_cy + head_r
        hip_y = y0 + px_h * (0.58 if is_child else 0.54)
        sh_w = px_w * 0.44
        skin_c = _lit_color(rng.choice([(198, 146, 108), (176, 122, 86), (154, 102, 72)]), lighting, obj.z_m)
        hair_c = _lit_color((24, 22, 26), lighting, obj.z_m)
        pants_c = _lit_color(obj.accent_rgb, lighting, obj.z_m)

        # Striding legs
        leg_w = max(2.0, px_w * 0.17)
        stride = px_w * (0.20 if is_child else 0.12)
        dr_rgb.line([(u_c - sh_w * 0.32, hip_y), (u_c - stride - sh_w * 0.15, y1)], fill=pants_c, width=max(2, int(leg_w)))
        dr_rgb.line([(u_c + sh_w * 0.32, hip_y), (u_c + stride + sh_w * 0.15, y1)], fill=_shade(pants_c, 0.85), width=max(2, int(leg_w)))

        # Torso (kurta / casual tee / uniform)
        torso_poly = [
            (u_c - sh_w, neck_y + 1),
            (u_c + sh_w, neck_y + 1),
            (u_c + sh_w * 0.86, hip_y + 2),
            (u_c - sh_w * 0.86, hip_y + 2),
        ]
        dr_rgb.polygon(torso_poly, fill=body_c, outline=dark_c)

        # Swinging arms
        arm_w = max(2, int(px_w * 0.13))
        if is_child:
            # Energetic running arm swing
            dr_rgb.line([(u_c - sh_w, neck_y + 3), (u_c - sh_w * 1.45, neck_y + px_h * 0.22)], fill=body_c, width=arm_w)
            dr_rgb.line([(u_c + sh_w, neck_y + 3), (u_c + sh_w * 1.40, neck_y + px_h * 0.14)], fill=skin_c, width=arm_w)
        else:
            dr_rgb.line([(u_c - sh_w, neck_y + 3), (u_c - sh_w * 1.15, hip_y)], fill=body_c, width=arm_w)
            dr_rgb.line([(u_c + sh_w, neck_y + 3), (u_c + sh_w * 1.15, hip_y - px_h * 0.03)], fill=body_c, width=arm_w)

        # Head + dark hair cap
        dr_rgb.ellipse([u_c - head_r, head_cy - head_r, u_c + head_r, head_cy + head_r], fill=skin_c)
        dr_rgb.pieslice([u_c - head_r, head_cy - head_r, u_c + head_r, head_cy + head_r * 0.5], start=180, end=360, fill=hair_c)

        # Paint tight body parts onto Depth, Semantic, Instance
        _paint_mask_ellipse(dr_dep, dr_sem, dr_inst, [u_c - head_r, head_cy - head_r, u_c + head_r, head_cy + head_r], depth_val, sem_rgb, inst_id)
        _paint_mask_poly(dr_dep, dr_sem, dr_inst, torso_poly, depth_val, sem_rgb, inst_id)
        _paint_mask_rect(dr_dep, dr_sem, dr_inst, [u_c - stride - sh_w * 0.45, hip_y, u_c + stride + sh_w * 0.45, y1], depth_val, sem_rgb, inst_id)
        return (max(0, int(x0 - sh_w * 0.5)), max(0, int(y0)), min(IMG_W, int(x1 + sh_w * 0.5 + 1)), min(IMG_H, int(y1 + 1)))

    if obj.kind == "stray_dog":
        # Authentic Indian stray/pariah dog trotting laterally across driveway
        dir_s = 1.0 if obj.yaw_hint != "left" else -1.0
        b_y0 = y0 + px_h * 0.30
        b_y1 = y0 + px_h * 0.68
        body_box = [x0 + px_w * 0.16, b_y0, x1 - px_w * 0.16, b_y1]
        dr_rgb.rounded_rectangle(body_box, radius=max(3, int(px_h * 0.16)), fill=body_c, outline=dark_c)

        # 4 trotting legs
        lw = max(2, int(px_w * 0.09))
        for lx in (x0 + px_w * 0.24, x0 + px_w * 0.38, x1 - px_w * 0.38, x1 - px_w * 0.24):
            dr_rgb.line([(lx, b_y1 - 2), (lx + dir_s * px_w * 0.05, y1)], fill=dark_c, width=lw)

        # Head, snout, pointed ears
        hx = x1 - px_w * 0.14 if dir_s > 0 else x0 + px_w * 0.14
        hy = y0 + px_h * 0.26
        hr = max(3.0, px_h * 0.18)
        dr_rgb.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=body_c, outline=dark_c)
        dr_rgb.ellipse([hx + dir_s * hr * 0.6 - hr * 0.5, hy - hr * 0.2, hx + dir_s * hr * 0.6 + hr * 0.5, hy + hr * 0.6], fill=_shade(body_c, 0.72))
        # Pointed ears
        dr_rgb.polygon([(hx - hr * 0.5, hy - hr * 0.6), (hx - hr * 0.1, hy - hr * 1.5), (hx + hr * 0.3, hy - hr * 0.6)], fill=dark_c)

        # Curled tail
        tx = x0 + px_w * 0.18 if dir_s > 0 else x1 - px_w * 0.18
        dr_rgb.line([(tx, b_y0 + 3), (tx - dir_s * px_w * 0.16, y0 + px_h * 0.08)], fill=body_c, width=max(2, lw - 1))

        _paint_mask_rect(dr_dep, dr_sem, dr_inst, [x0 + px_w * 0.08, y0 + px_h * 0.06, x1 - px_w * 0.08, y1], depth_val, sem_rgb, inst_id)
        return (max(0, int(x0)), max(0, int(y0)), min(IMG_W, int(x1 + 1)), min(IMG_H, int(y1 + 1)))

    if obj.kind == "glass_door":
        # Frameless tempered glass lobby door with semi-transparent tint, frosted mid-band, & stainless steel handles!
        overlay = Image.new("RGBA", (IMG_W, IMG_H), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        glass_alpha = 72 if lighting != "night_patrol" else 92
        od.rectangle([x0, y0, x1, y1], fill=(165, 220, 248, glass_alpha), outline=(210, 224, 236, 220), width=2)
        # Diagonal glass reflection streaks
        od.polygon(
            [(x0 + px_w * 0.12, y0 + 2), (x0 + px_w * 0.34, y0 + 2), (x0 + px_w * 0.16, y1 - 2), (x0 + 2, y1 - 2)],
            fill=(245, 252, 255, 78),
        )
        # Frosted safety mid-strip (0.9m..1.25m)
        fy0 = y1 - px_h * 0.52
        fy1 = y1 - px_h * 0.38
        od.rectangle([x0 + 2, fy0, x1 - 2, fy1], fill=(232, 242, 250, 155))
        # Center leaf seam & twin stainless pull handles
        od.line([(u_c, y0), (u_c, y1)], fill=(180, 198, 212, 200), width=2)
        hw = max(2.0, px_w * 0.03)
        od.rectangle([u_c - px_w * 0.08 - hw, fy0 - 8, u_c - px_w * 0.08, fy1 + 10], fill=(224, 232, 240, 240))
        od.rectangle([u_c + px_w * 0.08, fy0 - 8, u_c + px_w * 0.08 + hw, fy1 + 10], fill=(224, 232, 240, 240))
        rgb_img.paste(Image.alpha_composite(rgb_img.convert("RGBA"), overlay).convert("RGB"))

        _paint_mask_rect(dr_dep, dr_sem, dr_inst, [x0, y0, x1, y1], depth_val, sem_rgb, inst_id)
        return (max(0, int(x0)), max(0, int(y0)), min(IMG_W, int(x1 + 1)), min(IMG_H, int(y1 + 1)))

    if obj.kind == "smart_locker":
        # MyGate steel parcel locker bank with compartment grid + glowing cyan touchscreen!
        dr_rgb.rectangle([x0, y0, x1, y1], fill=body_c, outline=dark_c, width=2)
        # Top header bar
        hdr_h = px_h * 0.12
        dr_rgb.rectangle([x0 + 2, y0 + 2, x1 - 2, y0 + hdr_h], fill=_lit_color((24, 82, 168), lighting, obj.z_m))
        _draw_fitted_text(dr_rgb, (x0 + 3, y0 + 2, x1 - 3, y0 + hdr_h), "SMART LOCKER", (230, 246, 255), bold=True, max_size=11)
        # Parcel locker doors grid
        cols, rows = 4, 5
        gx0, gy0 = x0 + 4, y0 + hdr_h + 3
        cw = (px_w - 8) / cols
        ch = (px_h - hdr_h - 8) / rows
        for r_i in range(rows):
            for c_i in range(cols):
                bx0 = gx0 + c_i * cw + 1
                by0 = gy0 + r_i * ch + 1
                bx1 = bx0 + cw - 2
                by1 = by0 + ch - 2
                if c_i == 1 and r_i in (1, 2):
                    # Glowing QR touchscreen kiosk
                    dr_rgb.rectangle([bx0, by0, bx1, by1], fill=(56, 212, 252), outline=(220, 248, 255))
                    dr_glow.rectangle([bx0 - 4, by0 - 4, bx1 + 4, by1 + 4], fill=(56, 212, 252, 120))
                else:
                    dr_rgb.rectangle([bx0, by0, bx1, by1], fill=_shade(body_c, 1.10), outline=dark_c)

        _paint_mask_rect(dr_dep, dr_sem, dr_inst, [x0, y0, x1, y1], depth_val, sem_rgb, inst_id)
        return (max(0, int(x0)), max(0, int(y0)), min(IMG_W, int(x1 + 1)), min(IMG_H, int(y1 + 1)))

    if obj.kind == "corridor_clutter":
        # Wooden corridor shoe rack cabinet protruding into Floor 12 walkway
        top_h = max(4.0, px_h * 0.12)
        side_w = max(4.0, px_w * 0.28)
        in_dir = 1.0 if u_c < cam.cx else -1.0
        dr_rgb.rectangle([x0, y0 + top_h, x1, y1], fill=body_c, outline=dark_c)
        # Perspective top shelf
        top_poly = [(x0, y0 + top_h), (x1, y0 + top_h), (x1 + in_dir * side_w * 0.4, y0), (x0 + in_dir * side_w * 0.4, y0)]
        dr_rgb.polygon(top_poly, fill=light_c, outline=dark_c)
        # Louvered shoe cabinet horizontal slats & handles
        for sl in range(1, 5):
            sy = y0 + top_h + (y1 - y0 - top_h) * (sl / 5.0)
            dr_rgb.line([(x0 + 3, sy), (x1 - 3, sy)], fill=dark_c, width=1)
        dr_rgb.line([(u_c, y0 + top_h + 2), (u_c, y1 - 4)], fill=dark_c, width=2)

        _paint_mask_rect(dr_dep, dr_sem, dr_inst, [x0, y0, x1, y1], depth_val, sem_rgb, inst_id)
        return (max(0, int(min(x0, x0 + in_dir * side_w * 0.4))), max(0, int(y0)), min(IMG_W, int(max(x1, x1 + in_dir * side_w * 0.4) + 1)), min(IMG_H, int(y1 + 1)))

    if obj.kind == "plant":
        # Terracotta pot + organic lush multi-leaf green foliage overhang!
        pot_y0 = y0 + px_h * 0.56
        pot_c = _lit_color((184, 92, 42), lighting, obj.z_m)
        pot_poly = [(x0 + px_w * 0.16, pot_y0), (x1 - px_w * 0.16, pot_y0), (x1 - px_w * 0.26, y1), (x0 + px_w * 0.26, y1)]
        dr_rgb.polygon(pot_poly, fill=pot_c, outline=_shade(pot_c, 0.65))
        dr_rgb.rectangle([x0 + px_w * 0.12, pot_y0 - max(2, px_h * 0.05), x1 - px_w * 0.12, pot_y0 + 2], fill=_shade(pot_c, 1.15))

        leaf_dark = _lit_color((22, 108, 46), lighting, obj.z_m)
        leaf_mid = _lit_color((38, 148, 62), lighting, obj.z_m)
        leaf_hi = _lit_color((74, 182, 82), lighting, obj.z_m)
        leaf_blobs = [
            (u_c - px_w * 0.48, y0 + px_h * 0.18, u_c + px_w * 0.05, pot_y0 + 3, leaf_dark),
            (u_c - px_w * 0.05, y0 + px_h * 0.14, u_c + px_w * 0.48, pot_y0 + 3, leaf_dark),
            (u_c - px_w * 0.36, y0, u_c + px_w * 0.36, pot_y0, leaf_mid),
            (u_c - px_w * 0.22, y0 + px_h * 0.08, u_c + px_w * 0.24, y0 + px_h * 0.44, leaf_hi),
        ]
        for bx0, by0, bx1, by1, lc in leaf_blobs:
            dr_rgb.ellipse([bx0, by0, bx1, by1], fill=lc)
            _paint_mask_ellipse(dr_dep, dr_sem, dr_inst, [bx0, by0, bx1, by1], depth_val, sem_rgb, inst_id)

        _paint_mask_poly(dr_dep, dr_sem, dr_inst, pot_poly, depth_val, sem_rgb, inst_id)
        return (max(0, int(x0 - px_w * 0.05)), max(0, int(y0)), min(IMG_W, int(x1 + px_w * 0.05 + 1)), min(IMG_H, int(y1 + 1)))

    if obj.kind == "caution_cone":
        # Yellow A-Frame "WET FLOOR" caution sign
        yel = _lit_color((250, 204, 21), lighting, obj.z_m)
        blk = _lit_color((24, 26, 32), lighting, obj.z_m)
        a_poly = [(u_c - px_w * 0.28, y0), (u_c + px_w * 0.28, y0), (x1, y1), (x0, y1)]
        dr_rgb.polygon(a_poly, fill=yel, outline=blk)
        # Warning triangle emblem
        tri = [(u_c, y0 + px_h * 0.16), (u_c + px_w * 0.28, y0 + px_h * 0.56), (u_c - px_w * 0.28, y0 + px_h * 0.56)]
        dr_rgb.polygon(tri, fill=(224, 38, 38), outline=blk)
        dr_rgb.line([(u_c, y0 + px_h * 0.28), (u_c, y0 + px_h * 0.45)], fill=(255, 255, 255), width=max(1, int(px_w * 0.06)))
        _draw_fitted_text(dr_rgb, (x0 + px_w * 0.12, y0 + px_h * 0.60, x1 - px_w * 0.12, y1 - px_h * 0.08), "WET", blk, bold=True, max_size=12)

        _paint_mask_poly(dr_dep, dr_sem, dr_inst, a_poly, depth_val, sem_rgb, inst_id)
        return (max(0, int(x0)), max(0, int(y0)), min(IMG_W, int(x1 + 1)), min(IMG_H, int(y1 + 1)))

    if obj.kind == "fire_door":
        # Red steel fire-rated corridor door with horizontal panic pushbar & green EXIT sign!
        red = _lit_color((206, 36, 36), lighting, obj.z_m)
        dr_rgb.rectangle([x0 - 3, y0 - 3, x1 + 3, y1], fill=_shade(red, 0.55))
        dr_rgb.rectangle([x0, y0, x1, y1], fill=red, outline=_shade(red, 0.65))
        # Narrow glazed fire vision panel
        dr_rgb.rectangle([x0 + px_w * 0.62, y0 + px_h * 0.12, x0 + px_w * 0.82, y0 + px_h * 0.44], fill=(44, 58, 76), outline=(220, 224, 230))
        # Horizontal silver panic pushbar
        pb_y = y0 + px_h * 0.54
        dr_rgb.rectangle([x0 + px_w * 0.10, pb_y, x1 - px_w * 0.10, pb_y + max(3, px_h * 0.04)], fill=(226, 232, 240), outline=(80, 88, 98))
        # Illuminated green EXIT sign above transom
        ex_y0 = max(2, y0 - max(10, px_h * 0.12))
        dr_rgb.rectangle([u_c - px_w * 0.24, ex_y0, u_c + px_w * 0.24, y0 - 2], fill=(22, 185, 84))
        dr_glow.ellipse([u_c - px_w * 0.35, ex_y0 - 6, u_c + px_w * 0.35, y0 + 6], fill=(34, 220, 108, 100))

        _paint_mask_rect(dr_dep, dr_sem, dr_inst, [x0, y0, x1, y1], depth_val, sem_rgb, inst_id)
        return (max(0, int(x0)), max(0, int(y0)), min(IMG_W, int(x1 + 1)), min(IMG_H, int(y1 + 1)))

    # Generic fallback (should not occur for registered classes)
    dr_rgb.rectangle([x0, y0, x1, y1], fill=body_c, outline=dark_c)
    _paint_mask_rect(dr_dep, dr_sem, dr_inst, [x0, y0, x1, y1], depth_val, sem_rgb, inst_id)
    return (max(0, int(x0)), max(0, int(y0)), min(IMG_W, int(x1 + 1)), min(IMG_H, int(y1 + 1)))


# ---------------------------------------------------------------------------
# Post-Processing FX (Bloom/Glow, Robot LED Cone, Sunset Lens Flare, Monsoon Rain)
# ---------------------------------------------------------------------------


def _additive_blur_layer(rgba_layer: Image.Image, radius: float) -> Image.Image:
    """Premultiply an RGBA light layer onto black and Gaussian-blur for artifact-free additive bloom."""
    black_bg = Image.new("RGBA", rgba_layer.size, (0, 0, 0, 255))
    rgb_light = Image.alpha_composite(black_bg, rgba_layer).convert("RGB")
    return rgb_light.filter(ImageFilter.GaussianBlur(radius=radius))


def _apply_post_fx(
    rgb_img: Image.Image,
    glow_img: Image.Image,
    lighting: str,
    level: str,
    cam: CameraParams,
    rng: random.Random,
) -> Image.Image:
    """Composite realistic lighting FX (additive HDR bloom, LED headlight cone, lens flare, monsoon rain streaks)."""
    out_rgb = ImageChops.add(rgb_img, _additive_blur_layer(glow_img, radius=9.0))

    # 2. Robot dual-LED headlight illumination pool + subtle edge vignette in night / blackout
    if lighting in ("night_patrol", "b1_blackout_led") and level != "F12":
        beam = Image.new("RGBA", (IMG_W, IMG_H), (0, 0, 0, 0))
        bd = ImageDraw.Draw(beam)
        beam_alpha = 86 if lighting == "b1_blackout_led" else 56
        bd.polygon(
            [(IMG_W * 0.34, IMG_H), (IMG_W * 0.66, IMG_H), (cam.cx + 175, cam.cy + 16), (cam.cx - 175, cam.cy + 16)],
            fill=(255, 244, 212, beam_alpha),
        )
        out_rgb = ImageChops.add(out_rgb, _additive_blur_layer(beam, radius=20.0))

        # Subtle dark corner vignette
        dark_v = Image.new("RGBA", (IMG_W, IMG_H), (0, 0, 0, 0))
        dvd = ImageDraw.Draw(dark_v)
        edge_a = 128 if lighting == "b1_blackout_led" else 74
        dvd.rectangle([0, 0, 34, IMG_H], fill=(4, 6, 12, edge_a))
        dvd.rectangle([IMG_W - 34, 0, IMG_W, IMG_H], fill=(4, 6, 12, edge_a))
        dvd.rectangle([0, 0, IMG_W, 22], fill=(4, 6, 12, edge_a))
        dark_v = dark_v.filter(ImageFilter.GaussianBlur(radius=22))
        out_rgb = Image.alpha_composite(out_rgb.convert("RGBA"), dark_v).convert("RGB")

    # 3. Sunset horizontal anamorphic flare & ghost bokeh rings (pure additive optics!)
    if lighting == "sunset_glare" and level == "G":
        flare = Image.new("RGBA", (IMG_W, IMG_H), (0, 0, 0, 0))
        fd = ImageDraw.Draw(flare)
        sy = max(24, int(cam.cy) - 34)
        fd.line([(20, sy), (IMG_W - 20, sy)], fill=(255, 205, 115, 88), width=4)
        for frac, rad, alpha in ((0.35, 15, 48), (0.62, 22, 36), (0.78, 10, 52)):
            fx_p = int(cam.cx * (1.2 - frac) + IMG_W * 0.42 * frac)
            fy_p = int(sy + (IMG_H - sy) * frac * 0.65)
            fd.ellipse(
                [fx_p - rad, fy_p - rad, fx_p + rad, fy_p + rad],
                outline=(255, 220, 148, alpha + 30),
                fill=(255, 185, 96, alpha),
            )
        out_rgb = ImageChops.add(out_rgb, _additive_blur_layer(flare, radius=4.0))

    # 4. Monsoon rain streaks (multi-depth diagonal silver streaks)
    if lighting == "monsoon_overcast" and level == "G":
        rain = Image.new("RGBA", (IMG_W, IMG_H), (0, 0, 0, 0))
        rd = ImageDraw.Draw(rain)
        for _ in range(185):
            rx = rng.randint(-20, IMG_W + 20)
            ry = rng.randint(-20, IMG_H)
            rlen = rng.randint(14, 34)
            dx = -int(rlen * 0.22)
            alpha = rng.randint(52, 132)
            rd.line([(rx, ry), (rx + dx, ry + rlen)], fill=(220, 234, 248, alpha), width=1)
        out_rgb = ImageChops.add(out_rgb, _additive_blur_layer(rain, radius=0.5))

    return out_rgb


# ---------------------------------------------------------------------------
# Occlusion-Aware Exact Bounding Box Extractor (Instance Mask -> YOLO + COCO)
# ---------------------------------------------------------------------------


def _extract_visible_bbox(
    inst_img: Image.Image,
    inst_id: int,
    raw_box: tuple[int, int, int, int],
) -> tuple[tuple[int, int, int, int], int] | None:
    """
    Scan the clipped projected raw_box inside the 32-bit instance mask `inst_img`
    to compute the exact visible tight bounding box [x0, y0, x1, y1] and visible pixel area.
    """
    rx0, ry0, rx1, ry1 = raw_box
    if rx1 <= rx0 or ry1 <= ry0:
        return None
    crop = inst_img.crop((rx0, ry0, rx1, ry1))
    cw, ch = crop.size
    data = list(crop.get_flattened_data() if hasattr(crop, "get_flattened_data") else crop.getdata())

    min_x, min_y = cw, ch
    max_x, max_y = -1, -1
    vis_px = 0

    for idx, val in enumerate(data):
        if val == inst_id:
            vis_px += 1
            lx = idx % cw
            ly = idx // cw
            if lx < min_x:
                min_x = lx
            if lx > max_x:
                max_x = lx
            if ly < min_y:
                min_y = ly
            if ly > max_y:
                max_y = ly

    if vis_px < 24 or max_x < min_x or max_y < min_y:
        return None

    vx0 = rx0 + min_x
    vy0 = ry0 + min_y
    vx1 = rx0 + max_x + 1
    vy1 = ry0 + max_y + 1
    if (vx1 - vx0) < 6 or (vy1 - vy0) < 6:
        return None
    return (vx0, vy0, vx1, vy1), vis_px


# ---------------------------------------------------------------------------
# Procedural Domain-Randomized Scene Composer (12 Featured Archetypes + Random Mix)
# ---------------------------------------------------------------------------

SUV_PALETTE = [
    (232, 236, 242),  # pearl white
    (52, 64, 82),     # dark graphite
    (158, 34, 38),    # hyderabad maroon
    (42, 92, 168),    # metallic blue
    (168, 176, 188),  # silver
    (46, 52, 60),     # obsidian
]

ADULT_PALETTE = [
    (37, 99, 235),
    (15, 118, 110),
    (124, 58, 237),
    (180, 83, 9),
    (190, 18, 60),
    (51, 65, 85),
]

KID_PALETTE = [
    (249, 115, 22),
    (236, 72, 153),
    (34, 197, 94),
    (234, 179, 8),
    (14, 165, 233),
]

DOG_PALETTE = [
    (176, 126, 76),
    (138, 92, 54),
    (96, 72, 52),
    (196, 156, 108),
]


def _make_suv(rng: random.Random, z_m: float, x_m: float, *, reversing: bool = False, headlights: bool = False, open_boot: bool = False) -> SceneObject:
    return SceneObject(
        kind="car",
        z_m=z_m,
        x_m=x_m,
        width_m=rng.uniform(1.78, 1.96),
        height_m=rng.uniform(1.62, 1.82),
        color_rgb=rng.choice(SUV_PALETTE),
        yaw_hint="rear" if (reversing or open_boot) else "front",
        reversing=reversing,
        headlights_on=headlights,
        open_boot=open_boot,
    )


def _make_scooter(rng: random.Random, z_m: float, x_m: float, *, headlights: bool = False, delivery: bool = True) -> SceneObject:
    brand = rng.choice(["Swiggy", "Zomato"]) if delivery else ""
    col = (242, 112, 22) if brand == "Swiggy" else ((218, 38, 46) if brand == "Zomato" else rng.choice([(46, 62, 86), (220, 226, 234), (36, 94, 188)]))
    return SceneObject(
        kind="scooter",
        z_m=z_m,
        x_m=x_m,
        width_m=rng.uniform(0.68, 0.78),
        height_m=rng.uniform(1.10, 1.24),
        color_rgb=col,
        headlights_on=headlights,
        delivery_brand=brand,
    )


def _make_adult(rng: random.Random, z_m: float, x_m: float) -> SceneObject:
    return SceneObject(
        kind="human_adult",
        z_m=z_m,
        x_m=x_m,
        width_m=rng.uniform(0.48, 0.58),
        height_m=rng.uniform(1.62, 1.78),
        color_rgb=rng.choice(ADULT_PALETTE),
        accent_rgb=rng.choice([(36, 44, 58), (58, 66, 80), (42, 54, 78)]),
    )


def _make_child(rng: random.Random, z_m: float, x_m: float) -> SceneObject:
    return SceneObject(
        kind="human_child",
        z_m=z_m,
        x_m=x_m,
        width_m=rng.uniform(0.36, 0.44),
        height_m=rng.uniform(0.96, 1.15),
        color_rgb=rng.choice(KID_PALETTE),
        accent_rgb=rng.choice([(38, 56, 92), (56, 62, 74), (108, 48, 36)]),
    )


def _make_dog(rng: random.Random, z_m: float, x_m: float) -> SceneObject:
    return SceneObject(
        kind="stray_dog",
        z_m=z_m,
        x_m=x_m,
        width_m=rng.uniform(0.68, 0.84),
        height_m=rng.uniform(0.52, 0.64),
        color_rgb=rng.choice(DOG_PALETTE),
        yaw_hint=rng.choice(["left", "right"]),
    )


def _make_pillar(rng: random.Random, z_m: float, x_m: float, stencil: str | None = None) -> SceneObject:
    row_lbl = rng.choice(["A", "B", "C", "D"])
    num_lbl = rng.randint(1, 8)
    return SceneObject(
        kind="pillar",
        z_m=z_m,
        x_m=x_m,
        width_m=0.76,
        height_m=3.4,
        color_rgb=(156, 162, 172),
        stencil_id=stencil or f"B1-{row_lbl}{num_lbl}",
    )


def _compose_scene(frame_idx: int, rng: random.Random) -> dict[str, Any]:
    """
    Build one rich, domain-randomized scene specification.
    First 12 frames guarantee complete showcase coverage across all 5 lighting modes,
    all 3 architectural levels, and all signature Indian gated-community chaos traps.
    Frames 12+ randomize broadly across all combinations for robust ML generalization.
    """
    hdr_ramp = False
    objs: list[SceneObject] = []

    archetypes = [
        ("G", "noon", "water_tanker_fire_lane"),
        ("G", "noon", "festival_tent_podium"),
        ("G", "sunset_glare", "sunset_speed_breaker_kids"),
        ("G", "monsoon_overcast", "monsoon_puddles_stray_dogs"),
        ("G", "night_patrol", "night_swiggy_gate_lockers"),
        ("B1", "b1_blackout_led", "b1_dg_blackout_reversing"),
        ("B1", "noon", "b1_hdr_ramp_open_boot"),
        ("F12", "noon", "f12_corridor_clutter_mop"),
        ("G", "monsoon_overcast", "monsoon_water_tanker_rain"),
        ("G", "sunset_glare", "sunset_festival_curious_kids"),
        ("B1", "night_patrol", "b1_reversing_suv_glare"),
        ("F12", "night_patrol", "f12_evening_child_clutter"),
    ]

    if frame_idx < len(archetypes):
        level, lighting, tag = archetypes[frame_idx]
    else:
        level, lighting, tag = rng.choice(
            [
                ("G", "noon", "podium_mixed_rush"),
                ("G", "sunset_glare", "sunset_podium_chaos"),
                ("G", "monsoon_overcast", "monsoon_driveway_chaos"),
                ("G", "night_patrol", "night_driveway_patrol"),
                ("B1", "noon", "b1_parking_aisle"),
                ("B1", "night_patrol", "b1_reversing_glare"),
                ("B1", "b1_blackout_led", "b1_blackout_emergency"),
                ("F12", "noon", "f12_day_delivery_clutter"),
                ("F12", "night_patrol", "f12_night_corridor"),
            ]
        )

    chaos_tags: list[str] = []

    if level == "G":
        # Ground-plane speed breakers & puddles
        if "speed_breaker" in tag or rng.random() < 0.45:
            objs.append(SceneObject(kind="speed_breaker", z_m=rng.uniform(3.2, 7.2), x_m=0.0, width_m=6.0, height_m=0.08, ground_feature=True))
        if lighting == "monsoon_overcast" or "puddle" in tag:
            chaos_tags.append("MONSOON_PUDDLES")
            objs.append(SceneObject(kind="puddle", z_m=rng.uniform(2.8, 5.2), x_m=rng.uniform(-1.3, 1.3), width_m=rng.uniform(2.0, 3.0), height_m=0.02, ground_feature=True))
            if rng.random() < 0.7:
                objs.append(SceneObject(kind="puddle", z_m=rng.uniform(6.5, 11.5), x_m=rng.uniform(-1.8, 1.8), width_m=rng.uniform(2.2, 3.2), height_m=0.02, ground_feature=True))

        # Signature Level G chaos setups
        if "water_tanker" in tag or (frame_idx >= 12 and rng.random() < 0.28):
            chaos_tags.append("WATER_TANKER_FIRE_LANE")
            objs.append(SceneObject(
                kind="water_tanker",
                z_m=rng.uniform(7.2, 11.5),
                x_m=rng.uniform(-0.8, 1.1),
                width_m=2.55,
                height_m=2.95,
                color_rgb=rng.choice([(36, 112, 188), (28, 134, 152), (56, 108, 168)]),
            ))
        if "festival_tent" in tag or "festival" in tag or (frame_idx >= 12 and rng.random() < 0.26):
            chaos_tags.append("FESTIVAL_TENT_BLOCKAGE")
            objs.append(SceneObject(
                kind="festival_tent",
                z_m=rng.uniform(8.0, 12.8),
                x_m=rng.uniform(-1.1, 1.1),
                width_m=4.2,
                height_m=3.15,
            ))
        if "gate_lockers" in tag or (frame_idx >= 12 and rng.random() < 0.28):
            objs.append(SceneObject(
                kind="smart_locker",
                z_m=rng.uniform(6.8, 10.2),
                x_m=rng.uniform(-2.6, -1.7),
                width_m=2.2,
                height_m=1.95,
                color_rgb=(30, 58, 95),
            ))
            objs.append(SceneObject(
                kind="glass_door",
                z_m=rng.uniform(7.5, 11.0),
                x_m=rng.uniform(1.6, 2.5),
                width_m=2.0,
                height_m=2.35,
            ))
        if "stray_dogs" in tag or (frame_idx >= 12 and rng.random() < 0.35):
            chaos_tags.append("STRAY_DOG_PACK_DART")
            n_dogs = 2 if "stray_dogs" in tag else rng.randint(1, 2)
            for di in range(n_dogs):
                objs.append(_make_dog(rng, z_m=rng.uniform(2.6, 6.8), x_m=rng.uniform(-1.8, 1.8) + di * 0.7))

        # Scooters (Swiggy/Zomato gate jams + parked two-wheelers)
        n_scooters = 2 if "swiggy" in tag else rng.randint(1, 2)
        if n_scooters >= 2:
            chaos_tags.append("SWIGGY_SCOOTER_JAM_GATE")
        for si in range(n_scooters):
            sx = (-1.6 if si % 2 == 0 else 1.7) + rng.uniform(-0.5, 0.5)
            objs.append(_make_scooter(
                rng,
                z_m=rng.uniform(3.4, 9.2),
                x_m=sx,
                headlights=(lighting == "night_patrol" or rng.random() < 0.35),
                delivery=(si == 0 or "swiggy" in tag or rng.random() < 0.65),
            ))

        # SUVs on perimeter driveway
        if "water_tanker" not in tag and ("festival" not in tag or rng.random() < 0.5):
            rev = lighting == "night_patrol" and rng.random() < 0.5
            objs.append(_make_suv(
                rng,
                z_m=rng.uniform(6.5, 13.5),
                x_m=rng.uniform(-2.2, 2.2),
                reversing=rev,
                headlights=(lighting in ("night_patrol", "sunset_glare") and not rev),
            ))

        # Curious kids & strolling residents
        n_kids = 2 if "kids" in tag else (1 if rng.random() < 0.55 else 0)
        if n_kids > 0:
            chaos_tags.append("CURIOUS_KIDS_SURROUND")
        for ki in range(n_kids):
            objs.append(_make_child(rng, z_m=rng.uniform(2.5, 6.2), x_m=rng.uniform(-1.7, 1.7)))

        n_adults = rng.randint(1, 3)
        for _ in range(n_adults):
            objs.append(_make_adult(rng, z_m=rng.uniform(4.0, 12.5), x_m=rng.uniform(-2.6, 2.6)))

        # Occasional wet floor / construction caution cone & potted plants
        if lighting == "monsoon_overcast" or rng.random() < 0.35:
            objs.append(SceneObject(kind="caution_cone", z_m=rng.uniform(2.8, 5.5), x_m=rng.uniform(-1.9, 1.9), width_m=0.36, height_m=0.64))
        if rng.random() < 0.45:
            objs.append(SceneObject(kind="plant", z_m=rng.uniform(3.5, 8.0), x_m=rng.choice([-2.7, 2.7]), width_m=0.55, height_m=0.95))

    elif level == "B1":
        # Basement B1 stenciled structural pillars along left & right aisles
        hdr_ramp = ("hdr_ramp" in tag) or (lighting == "noon" and rng.random() < 0.55)
        if lighting == "b1_blackout_led":
            chaos_tags.append("DG_POWER_CUT_B1_BLACKOUT")
        stencils = ["B1-A4", "B1-B2", "B1-C6", "B1-D3", "B1-A6", "B1-C2"]
        rng.shuffle(stencils)
        objs.append(_make_pillar(rng, z_m=rng.uniform(4.2, 5.8), x_m=-2.55, stencil="B1-A4" if frame_idx == 5 else stencils[0]))
        objs.append(_make_pillar(rng, z_m=rng.uniform(7.5, 10.5), x_m=2.55, stencil=stencils[1]))
        objs.append(_make_pillar(rng, z_m=rng.uniform(13.5, 17.5), x_m=-2.55, stencil=stencils[2]))

        # Blind reversing SUVs with headlight/taillight glare + open boot protrusions!
        is_rev = ("reversing" in tag) or rng.random() < 0.65
        is_boot = ("open_boot" in tag) or (not is_rev and rng.random() < 0.45)
        if is_rev:
            chaos_tags.append("BLIND_REVERSING_SUV_WAVE")
        if is_boot:
            chaos_tags.append("OPEN_SUV_BOOT_PROTRUSION")

        objs.append(_make_suv(
            rng,
            z_m=rng.uniform(4.8, 7.6),
            x_m=rng.uniform(-0.8, 1.2),
            reversing=is_rev,
            headlights=(not is_rev),
            open_boot=is_boot,
        ))
        objs.append(_make_suv(
            rng,
            z_m=rng.uniform(9.5, 14.5),
            x_m=rng.uniform(-2.2, -0.9),
            reversing=(rng.random() < 0.4),
            headlights=True,
        ))

        # Optional B1 puddle near ramp, scooter, resident, caution cone
        if rng.random() < 0.45:
            objs.append(SceneObject(kind="puddle", z_m=rng.uniform(2.8, 4.8), x_m=rng.uniform(-1.0, 1.0), width_m=2.1, height_m=0.02, ground_feature=True))
        if rng.random() < 0.55:
            objs.append(_make_adult(rng, z_m=rng.uniform(5.2, 11.0), x_m=rng.uniform(-1.6, 1.9)))
        if rng.random() < 0.45:
            objs.append(_make_scooter(rng, z_m=rng.uniform(6.2, 11.5), x_m=rng.uniform(1.6, 2.4), headlights=(lighting == "b1_blackout_led"), delivery=False))
        if rng.random() < 0.35:
            objs.append(SceneObject(kind="caution_cone", z_m=rng.uniform(3.2, 5.4), x_m=rng.uniform(-1.4, 1.4), width_m=0.36, height_m=0.64))

    else:  # level == "F12"
        chaos_tags.append("F12_CORRIDOR_CLUTTER")
        # Far red fire-rated door at corridor end
        objs.append(SceneObject(kind="fire_door", z_m=rng.uniform(11.5, 16.0), x_m=rng.uniform(-0.15, 0.15), width_m=1.25, height_m=2.25))

        # Wooden shoe racks protruding from left/right corridor walls (0.36m protrusion!)
        objs.append(SceneObject(
            kind="corridor_clutter",
            z_m=rng.uniform(2.4, 3.9),
            x_m=-0.72,
            width_m=0.44,
            height_m=0.95,
            color_rgb=rng.choice([(138, 76, 36), (112, 58, 28), (156, 94, 48)]),
        ))
        objs.append(SceneObject(
            kind="corridor_clutter",
            z_m=rng.uniform(6.2, 9.2),
            x_m=0.72,
            width_m=0.44,
            height_m=0.95,
            color_rgb=rng.choice([(126, 68, 32), (104, 52, 24)]),
        ))

        # Potted plants with overhanging foliage
        objs.append(SceneObject(kind="plant", z_m=rng.uniform(3.8, 5.6), x_m=0.74, width_m=0.46, height_m=0.84))
        objs.append(SceneObject(kind="plant", z_m=rng.uniform(7.5, 10.5), x_m=-0.74, width_m=0.44, height_m=0.82))

        # Yellow "WET FLOOR" mop sign in corridor
        if "mop" in tag or rng.random() < 0.70:
            chaos_tags.append("WET_LOBBY_MOP_SIGN")
            objs.append(SceneObject(kind="caution_cone", z_m=rng.uniform(2.1, 4.4), x_m=rng.uniform(-0.22, 0.28), width_m=0.34, height_m=0.62))

        # Corridor child or adult resident stepping out of flat
        if "child" in tag or rng.random() < 0.45:
            objs.append(_make_child(rng, z_m=rng.uniform(3.2, 6.2), x_m=rng.uniform(-0.28, 0.28)))
        elif rng.random() < 0.55:
            objs.append(_make_adult(rng, z_m=rng.uniform(4.8, 8.8), x_m=rng.uniform(-0.25, 0.25)))

    return {
        "frame_idx": frame_idx,
        "level": level,
        "lighting": lighting,
        "scenario_tag": tag,
        "chaos_tags": sorted(set(chaos_tags)),
        "hdr_ramp_portal": hdr_ramp,
        "objects": objs,
    }


# ---------------------------------------------------------------------------
# Full Frame Renderer (RGB + Metric Depth + Semantic + YOLO + COCO Records)
# ---------------------------------------------------------------------------


def render_synthetic_frame(
    scene: dict[str, Any],
    out_dir: Path,
    seed: int,
) -> dict[str, Any]:
    """Render one 640x360 synthetic frame triplet and export YOLOv8 label file."""
    rng = random.Random(seed)
    idx = int(scene["frame_idx"])
    level = str(scene["level"])
    lighting = str(scene["lighting"])
    frame_stem = f"frame_{idx:04d}"

    cam = CameraParams(
        cx=IMG_W * 0.5 + rng.uniform(-10.0, 10.0),
        cy=IMG_H * 0.44 + rng.uniform(-6.0, 6.0),
    )

    rgb_img = Image.new("RGB", (IMG_W, IMG_H), (15, 23, 42))
    glow_img = Image.new("RGBA", (IMG_W, IMG_H), (0, 0, 0, 0))
    dep_img = Image.new("L", (IMG_W, IMG_H), 255)
    sem_img = Image.new("RGB", (IMG_W, IMG_H), BG_SEM_SKY)
    inst_img = Image.new("I", (IMG_W, IMG_H), 0)

    dr_rgb = ImageDraw.Draw(rgb_img)
    dr_glow = ImageDraw.Draw(glow_img)
    dr_dep = ImageDraw.Draw(dep_img)
    dr_sem = ImageDraw.Draw(sem_img)
    dr_inst = ImageDraw.Draw(inst_img)

    # 1. Architectural level background
    if level == "G":
        _render_bg_ground_podium(dr_rgb, dr_glow, dr_dep, dr_sem, cam, lighting, rng)
    elif level == "B1":
        _render_bg_basement_b1(
            dr_rgb, dr_glow, dr_dep, dr_sem, cam, lighting, rng,
            hdr_ramp_portal=bool(scene.get("hdr_ramp_portal", False)),
        )
    else:
        _render_bg_floor12_corridor(dr_rgb, dr_glow, dr_dep, dr_sem, cam, lighting, rng)

    # 2. Painter's algorithm: ground features first (far-to-near), then standing objects (far-to-near)
    all_objs: list[SceneObject] = list(scene["objects"])
    ground_objs = sorted([o for o in all_objs if o.ground_feature], key=lambda o: o.z_m, reverse=True)
    stand_objs = sorted([o for o in all_objs if not o.ground_feature], key=lambda o: o.z_m, reverse=True)
    ordered_objs = ground_objs + stand_objs

    rendered_records: list[tuple[int, SceneObject, tuple[int, int, int, int]]] = []
    for inst_id, obj in enumerate(ordered_objs, start=1):
        raw_box = _render_object(
            obj, inst_id, cam, lighting, level, rgb_img, dr_rgb, dr_glow, dr_dep, dr_sem, dr_inst, rng
        )
        if raw_box is not None:
            rendered_records.append((inst_id, obj, raw_box))

    # 3. Post-processing FX on RGB only (GT depth & semantic remain razor-sharp!)
    rgb_final = _apply_post_fx(rgb_img, glow_img, lighting, level, cam, rng)

    # 4. Extract occlusion-aware exact visible bboxes for YOLOv8 & COCO
    yolo_lines: list[str] = []
    detections: list[dict[str, Any]] = []
    for inst_id, obj, raw_box in rendered_records:
        extracted = _extract_visible_bbox(inst_img, inst_id, raw_box)
        if extracted is None:
            continue
        (vx0, vy0, vx1, vy1), vis_px = extracted
        bw = vx1 - vx0
        bh = vy1 - vy0
        spec = CLASS_BY_NAME[obj.kind]

        xc_n = max(0.0, min(1.0, (vx0 + vx1) * 0.5 / IMG_W))
        yc_n = max(0.0, min(1.0, (vy0 + vy1) * 0.5 / IMG_H))
        bw_n = max(0.001, min(1.0, bw / IMG_W))
        bh_n = max(0.001, min(1.0, bh / IMG_H))
        yolo_lines.append(f"{spec.yolo_id} {xc_n:.6f} {yc_n:.6f} {bw_n:.6f} {bh_n:.6f}")

        detections.append(
            {
                "yolo_class_id": spec.yolo_id,
                "coco_category_id": spec.coco_id,
                "semantic_id": spec.semantic_id,
                "label": spec.name,
                "bbox_xywh": [int(vx0), int(vy0), int(bw), int(bh)],
                "bbox_xyxy": [int(vx0), int(vy0), int(vx1), int(vy1)],
                "area_px": int(vis_px),
                "distance_m": round(obj.z_m, 2),
                "attributes": {
                    "reversing": obj.reversing,
                    "headlights_on": obj.headlights_on,
                    "open_boot": obj.open_boot,
                    "stencil_id": obj.stencil_id or None,
                    "delivery_brand": obj.delivery_brand or None,
                },
            }
        )

    # 5. Save synchronized files
    p_rgb = out_dir / f"{frame_stem}_rgb.png"
    p_dep = out_dir / f"{frame_stem}_depth.png"
    p_sem = out_dir / f"{frame_stem}_semantic.png"
    p_lbl = out_dir / "labels" / f"{frame_stem}.txt"

    rgb_final.save(p_rgb, optimize=True)
    dep_img.save(p_dep, optimize=True)
    sem_img.save(p_sem, optimize=True)
    p_lbl.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

    return {
        "frame_idx": idx,
        "frame_stem": frame_stem,
        "seed": seed,
        "level": level,
        "lighting": lighting,
        "scenario_tag": scene["scenario_tag"],
        "chaos_tags": scene["chaos_tags"],
        "width": IMG_W,
        "height": IMG_H,
        "files": {
            "rgb": p_rgb.name,
            "depth": p_dep.name,
            "semantic": p_sem.name,
            "yolo_label": f"labels/{p_lbl.name}",
        },
        "detections": detections,
    }


# ---------------------------------------------------------------------------
# False-Color Depth Visualizer & 4x3 Contact Sheet Gallery Builder
# ---------------------------------------------------------------------------


def _colorize_depth_for_gallery(dep_img: Image.Image) -> Image.Image:
    """Apply a crisp high-contrast near-warm / far-cool depth colormap for visual inspection."""
    # Invert so near objects glow vivid amber/gold and far background fades into deep indigo
    lut_r: list[int] = []
    lut_g: list[int] = []
    lut_b: list[int] = []
    stops = [
        (0.00, (255, 232, 102)),  # 0m very near -> bright warm gold
        (0.22, (248, 128, 38)),   # ~8m -> vivid orange
        (0.48, (186, 48, 118)),   # ~17m -> magenta
        (0.75, (64, 38, 134)),    # ~27m -> deep purple
        (1.00, (14, 18, 42)),     # 36m+ sky -> midnight navy
    ]
    for i in range(256):
        t = i / 255.0
        col = stops[-1][1]
        for s_idx in range(len(stops) - 1):
            t0, c0 = stops[s_idx]
            t1, c1 = stops[s_idx + 1]
            if t0 <= t <= t1:
                col = _lerp_rgb(c0, c1, (t - t0) / max(1e-6, t1 - t0))
                break
        lut_r.append(col[0])
        lut_g.append(col[1])
        lut_b.append(col[2])

    r_ch = dep_img.point(lut_r)
    g_ch = dep_img.point(lut_g)
    b_ch = dep_img.point(lut_b)
    return Image.merge("RGB", (r_ch, g_ch, b_ch))


def build_contact_sheet_gallery(
    frames_meta: list[dict[str, Any]],
    out_dir: Path,
    gallery_path: Path,
) -> None:
    """
    Build a high-impact 4x3 Contact Sheet Gallery showcasing 12 diverse
    RGB + Depth + Semantic frames side-by-side with crisp badges and semantic class legend.
    """
    selected = frames_meta[:12]
    cols, rows = 3, 4  # 4 rows x 3 columns = 12 featured frames
    panel_w, panel_h = 208, 117  # Exact 16:9 ratio
    sub_gap = 3
    header_h = 26
    cell_w = panel_w * 3 + sub_gap * 2 + 12
    cell_h = header_h + panel_h + 10

    gutter_x, gutter_y = 14, 14
    margin_x = 20
    banner_h = 68
    legend_h = 58

    canvas_w = margin_x * 2 + cols * cell_w + (cols - 1) * gutter_x
    canvas_h = banner_h + rows * cell_h + (rows - 1) * gutter_y + legend_h + 24

    canvas = Image.new("RGB", (canvas_w, canvas_h), (11, 16, 28))
    dr = ImageDraw.Draw(canvas)

    # Top title banner
    dr.rectangle([0, 0, canvas_w, banner_h], fill=(18, 27, 46))
    dr.line([(0, banner_h), (canvas_w, banner_h)], fill=(56, 189, 248), width=2)
    dr.text(
        (margin_x, 12),
        "DECCAN HEIGHTS SIM — HIGH-REALISM 640×360 SYNTHETIC VISION DATASET v2",
        fill=(244, 248, 255),
        font=_get_font(22, bold=True),
    )
    dr.text(
        (margin_x, 42),
        f"4×3 Showcase Gallery (12 of {len(frames_meta)} Domain-Randomized Frames)  •  Synchronized RGB  |  Metric Depth (0–36m)  |  16-Class Semantic Mask  •  YOLOv8 + COCO Export",
        fill=(148, 176, 210),
        font=_get_font(12, bold=False),
    )

    f_cell_title = _get_font(11, bold=True)
    f_tag = _get_font(9, mono=True)

    for idx, meta in enumerate(selected):
        r = idx // cols
        c = idx % cols
        cx0 = margin_x + c * (cell_w + gutter_x)
        cy0 = banner_h + 12 + r * (cell_h + gutter_y)

        # Cell card container
        dr.rounded_rectangle(
            [cx0, cy0, cx0 + cell_w, cy0 + cell_h],
            radius=6,
            fill=(20, 30, 48),
            outline=(48, 66, 94),
            width=1,
        )

        # Header metadata badge
        tag_nice = str(meta["scenario_tag"]).replace("_", " ").upper()
        n_det = len(meta["detections"])
        hdr_text = f"#{meta['frame_idx']:04d} | {meta['level']} | {meta['lighting'].upper()} | {tag_nice} ({n_det} objs)"
        if len(hdr_text) > 74:
            hdr_text = hdr_text[:71] + "..."
        dr.text((cx0 + 8, cy0 + 6), hdr_text, fill=(226, 238, 252), font=f_cell_title)

        # Load & resize RGB, Depth (false-color), Semantic side-by-side
        p_rgb = out_dir / meta["files"]["rgb"]
        p_dep = out_dir / meta["files"]["depth"]
        p_sem = out_dir / meta["files"]["semantic"]

        im_rgb = Image.open(p_rgb).resize((panel_w, panel_h), Image.Resampling.LANCZOS)
        im_dep_raw = Image.open(p_dep).resize((panel_w, panel_h), Image.Resampling.BILINEAR)
        im_dep = _colorize_depth_for_gallery(im_dep_raw)
        im_sem = Image.open(p_sem).resize((panel_w, panel_h), Image.Resampling.NEAREST)

        py0 = cy0 + header_h
        for p_idx, (im_panel, badge_txt) in enumerate([(im_rgb, "RGB"), (im_dep, "DEPTH"), (im_sem, "SEMANTIC")]):
            px0 = cx0 + 6 + p_idx * (panel_w + sub_gap)
            canvas.paste(im_panel, (px0, py0))
            # Mini corner pill label
            pill_w = len(badge_txt) * 6 + 10
            dr.rectangle([px0 + 3, py0 + 3, px0 + 3 + pill_w, py0 + 16], fill=(10, 15, 26))
            dr.text((px0 + 7, py0 + 4), badge_txt, fill=(226, 240, 255), font=f_tag)

    # Bottom Semantic Class Color Legend
    leg_y = canvas_h - legend_h
    dr.rectangle([0, leg_y, canvas_w, canvas_h], fill=(16, 24, 40))
    dr.line([(0, leg_y), (canvas_w, leg_y)], fill=(45, 62, 88), width=1)
    dr.text((margin_x, leg_y + 7), "SEMANTIC & YOLOv8 CLASS LEGEND (16 CLASSES):", fill=(148, 176, 210), font=_get_font(10, bold=True))

    f_leg = _get_font(10, mono=True)
    items_per_row = 8
    col_step = (canvas_w - margin_x * 2) // items_per_row
    for ci, spec in enumerate(CLASS_SPECS):
        lr = ci // items_per_row
        lc = ci % items_per_row
        lx = margin_x + lc * col_step
        ly = leg_y + 23 + lr * 16
        dr.rectangle([lx, ly + 1, lx + 11, ly + 11], fill=spec.semantic_rgb, outline=(220, 228, 240))
        dr.text((lx + 15, ly), f"{spec.yolo_id:02d}:{spec.name}", fill=(220, 232, 246), font=f_leg)

    canvas.save(gallery_path, optimize=True)


# ---------------------------------------------------------------------------
# Full Dataset Generation Pipeline (Frames + YOLO + COCO + Gallery)
# ---------------------------------------------------------------------------


def generate_synthetic_dataset(
    num_frames: int = 40,
    seed: int = 2026,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Generate `num_frames` synchronized 640x360 synthetic vision training triplets,
    YOLOv8 labels, classes.txt, COCO 1.0 annotations, and 4x3 dataset_gallery.png.
    """
    t0 = time.perf_counter()
    target_dir = out_dir if out_dir is not None else (ROOT / "exports" / "synthetic_dataset_v2")
    labels_dir = target_dir / "labels"
    target_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    master_rng = random.Random(seed)
    frames_meta: list[dict[str, Any]] = []

    for frame_idx in range(num_frames):
        frame_seed = seed * 100 + frame_idx
        scene = _compose_scene(frame_idx, random.Random(frame_seed))
        meta = render_synthetic_frame(scene, target_dir, seed=frame_seed)
        frames_meta.append(meta)

    # 1. Export YOLOv8 classes.txt
    classes_path = target_dir / "classes.txt"
    classes_path.write_text("\n".join(c.name for c in CLASS_SPECS) + "\n", encoding="utf-8")

    # 2. Export COCO 1.0 coco_annotations.json
    coco_images: list[dict[str, Any]] = []
    coco_annotations: list[dict[str, Any]] = []
    ann_id = 1
    class_counts: dict[str, int] = {c.name: 0 for c in CLASS_SPECS}
    lighting_counts: dict[str, int] = {}
    level_counts: dict[str, int] = {}

    for meta in frames_meta:
        img_id = int(meta["frame_idx"]) + 1
        lighting_counts[meta["lighting"]] = lighting_counts.get(meta["lighting"], 0) + 1
        level_counts[meta["level"]] = level_counts.get(meta["level"], 0) + 1
        coco_images.append(
            {
                "id": img_id,
                "file_name": meta["files"]["rgb"],
                "depth_file": meta["files"]["depth"],
                "semantic_file": meta["files"]["semantic"],
                "yolo_label_file": meta["files"]["yolo_label"],
                "width": IMG_W,
                "height": IMG_H,
                "level": meta["level"],
                "lighting": meta["lighting"],
                "scenario_tag": meta["scenario_tag"],
                "chaos_tags": meta["chaos_tags"],
                "camera_hfov_deg": HFOV_DEG,
                "seed": meta["seed"],
            }
        )
        for det in meta["detections"]:
            x, y, w, h = det["bbox_xywh"]
            x1, y1 = x + w, y + h
            class_counts[det["label"]] = class_counts.get(det["label"], 0) + 1
            coco_annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": det["coco_category_id"],
                    "yolo_class_id": det["yolo_class_id"],
                    "semantic_id": det["semantic_id"],
                    "bbox": [x, y, w, h],
                    "area": float(det["area_px"]),
                    "segmentation": [[x, y, x1, y, x1, y1, x, y1]],
                    "iscrowd": 0,
                    "distance_m": det["distance_m"],
                    "attributes": det["attributes"],
                }
            )
            ann_id += 1

    coco_payload = {
        "info": {
            "description": "DeccanHeights_Sim Procedural Synthetic Vision Dataset v2 (Indian Gated-Community Camera-First Robotics)",
            "version": "2.0.0",
            "year": 2026,
            "contributor": "DeccanHeights_Sim Procedural Engine",
            "resolution": f"{IMG_W}x{IMG_H}",
            "camera_model": "HydBot-4W Global-Shutter Stereo Left (110 deg HFOV)",
            "num_frames": len(frames_meta),
            "total_annotations": len(coco_annotations),
        },
        "licenses": [{"id": 1, "name": "Synthetic Simulation Dataset License", "url": ""}],
        "categories": [
            {
                "id": c.coco_id,
                "yolo_id": c.yolo_id,
                "semantic_id": c.semantic_id,
                "name": c.name,
                "supercategory": c.supercategory,
                "semantic_rgb": list(c.semantic_rgb),
            }
            for c in CLASS_SPECS
        ],
        "images": coco_images,
        "annotations": coco_annotations,
    }
    coco_path = target_dir / "coco_annotations.json"
    coco_path.write_text(json.dumps(coco_payload, indent=2), encoding="utf-8")

    # 3. Build 4x3 Contact Sheet Gallery
    gallery_path = target_dir / "dataset_gallery.png"
    build_contact_sheet_gallery(frames_meta, target_dir, gallery_path)

    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "out_dir": str(target_dir),
        "num_frames": len(frames_meta),
        "resolution": f"{IMG_W}x{IMG_H}",
        "num_classes": len(CLASS_SPECS),
        "total_annotations": len(coco_annotations),
        "lighting_counts": lighting_counts,
        "level_counts": level_counts,
        "class_counts": class_counts,
        "gallery_path": str(gallery_path),
        "coco_path": str(coco_path),
        "classes_path": str(classes_path),
        "elapsed_s": elapsed_s,
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 640x360 Procedural Synthetic Vision Dataset (RGB+Depth+Semantic+YOLOv8+COCO+Gallery)."
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=40,
        help="Number of synchronized 640x360 frames to generate (default: 40).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Deterministic master RNG seed (default: 2026).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT / "exports" / "synthetic_dataset_v2"),
        help="Output directory for dataset frames, YOLO labels, COCO JSON, and gallery.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    summary = generate_synthetic_dataset(
        num_frames=args.frames,
        seed=args.seed,
        out_dir=Path(args.out_dir),
    )
    print(
        f"Generated {summary['num_frames']} synchronized {summary['resolution']} frames "
        f"({summary['total_annotations']} total bbox annotations across {summary['num_classes']} classes) "
        f"in {summary['elapsed_s']}s -> {summary['out_dir']}"
    )
    print(f"Levels   : {summary['level_counts']}")
    print(f"Lighting : {summary['lighting_counts']}")
    print(f"Classes  : {summary['class_counts']}")
    print(f"Gallery  : {summary['gallery_path']}")
    print(f"COCO     : {summary['coco_path']}")
    print(f"YOLO cls : {summary['classes_path']}")


if __name__ == "__main__":
    main()
