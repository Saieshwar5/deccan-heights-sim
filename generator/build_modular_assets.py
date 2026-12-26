#!/usr/bin/env python3
"""
Modular 3D Asset Factory & 1K PBR Material Pipeline for DeccanHeights_Sim v4.

Single Source of Truth: config/indian_society_v2_catalog.json
Generates:
  1. 10 crisp 1024x1024 seamless procedural PBR material sets (albedo, roughness, normal)
     in assets_library/materials_pbr_1k/<mat_id>/
  2. All modular Smart Assets across 5 categories (architecture, vehicles, actors,
     props_corridor, props_society) in assets_library/<cat>/<id>/:
       - visual.obj & visual.mtl (with real vt UVs, vn normals, multi-material usemtl,
         and named OBJ groups `g <part_name>` for all movable subparts)
       - collision.obj (clean low-poly navigable/tight collision mesh)
       - model.sdf (Gazebo Harmonic SDF 1.9 with inertial, friction, and articulated joints)
       - asset.json (full semantic, geometric, and physics metadata)

Zero external dependencies beyond Python 3 standard library + Pillow (PIL).
"""

from __future__ import annotations

import json
import math
import random
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator
from xml.sax.saxutils import escape as xml_escape

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageMath

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "config" / "indian_society_v2_catalog.json"
ASSETS_LIB = ROOT / "assets_library"
MAT_PBR_DIR = ASSETS_LIB / "materials_pbr_1k"
TEX_SIZE = 1024

Vec3 = tuple[float, float, float]
Vec2 = tuple[float, float]


# =============================================================================
# 1. FAST 1024x1024 PROCEDURAL PBR MATERIAL ENGINE (PURE PYTHON + PILLOW)
# =============================================================================
def _clamp_u8(val: float | int) -> int:
    if val < 0:
        return 0
    if val > 255:
        return 255
    return int(val)


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for fname in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(fname, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _seamless_value_noise(size: int, grid: int, rng: random.Random) -> Image.Image:
    """Fast tileable smooth noise via 3x3 tiled bicubic upsampling in C."""
    raw = bytearray(grid * grid)
    for i in range(grid * grid):
        raw[i] = rng.randint(0, 255)
    base = Image.frombytes("L", (grid, grid), bytes(raw))
    tiled = Image.new("L", (grid * 3, grid * 3))
    for ty in range(3):
        for tx in range(3):
            tiled.paste(base, (tx * grid, ty * grid))
    up = tiled.resize((size * 3, size * 3), Image.Resampling.BICUBIC)
    return up.crop((size, size, size * 2, size * 2))


def _seamless_fbm(size: int, octaves: list[tuple[int, float]], rng: random.Random) -> Image.Image:
    """Tileable multi-octave fractal noise (0..255 grayscale) running at C speed."""
    acc = Image.new("F", (size, size), 0.0)
    total_w = 0.0
    for grid, weight in octaves:
        layer = _seamless_value_noise(size, grid, rng).convert("F")
        acc = ImageMath.lambda_eval(lambda a, w=weight: a["acc"] + a["l"] * w, acc=acc, l=layer)
        total_w += weight
    if total_w > 0:
        acc = ImageMath.lambda_eval(lambda a, inv=1.0 / total_w: a["acc"] * inv, acc=acc)
    return acc.convert("L")


def _height_to_normal_fast(height_img: Image.Image, strength: float = 3.0) -> Image.Image:
    """Seamless 3x3 Sobel tangent-space normal map computed in C via PIL ImageMath."""
    h = height_img.convert("F")
    tl = ImageChops.offset(h, 1, 1)
    tc = ImageChops.offset(h, 0, 1)
    tr = ImageChops.offset(h, -1, 1)
    ml = ImageChops.offset(h, 1, 0)
    mr = ImageChops.offset(h, -1, 0)
    bl = ImageChops.offset(h, 1, -1)
    bc = ImageChops.offset(h, 0, -1)
    br = ImageChops.offset(h, -1, -1)

    scale = strength / (4.0 * 255.0)
    dx = ImageMath.lambda_eval(
        lambda a, s=scale: ((a["tr"] + 2.0 * a["mr"] + a["br"]) - (a["tl"] + 2.0 * a["ml"] + a["bl"])) * s,
        tl=tl, tr=tr, ml=ml, mr=mr, bl=bl, br=br,
    )
    dy = ImageMath.lambda_eval(
        lambda a, s=scale: ((a["bl"] + 2.0 * a["bc"] + a["br"]) - (a["tl"] + 2.0 * a["tc"] + a["tr"])) * s,
        tl=tl, tc=tc, tr=tr, bl=bl, bc=bc, br=br,
    )
    inv_len = ImageMath.lambda_eval(
        lambda a: 1.0 / ((a["dx"] * a["dx"] + a["dy"] * a["dy"] + 1.0) ** 0.5),
        dx=dx, dy=dy,
    )
    r = ImageMath.lambda_eval(lambda a: (-a["dx"] * a["inv"] * 0.5 + 0.5) * 255.0, dx=dx, inv=inv_len).convert("L")
    g = ImageMath.lambda_eval(lambda a: (-a["dy"] * a["inv"] * 0.5 + 0.5) * 255.0, dy=dy, inv=inv_len).convert("L")
    b = ImageMath.lambda_eval(lambda a: (a["inv"] * 0.5 + 0.5) * 255.0, inv=inv_len).convert("L")
    return Image.merge("RGB", (r, g, b))


def _tint_from_gray(gray: Image.Image, dark_rgb: tuple[int, int, int], light_rgb: tuple[int, int, int]) -> Image.Image:
    """Map grayscale 0..255 linearly between dark_rgb and light_rgb in C via LUT."""
    lut_r = [_clamp_u8(dark_rgb[0] + (light_rgb[0] - dark_rgb[0]) * i / 255.0) for i in range(256)]
    lut_g = [_clamp_u8(dark_rgb[1] + (light_rgb[1] - dark_rgb[1]) * i / 255.0) for i in range(256)]
    lut_b = [_clamp_u8(dark_rgb[2] + (light_rgb[2] - dark_rgb[2]) * i / 255.0) for i in range(256)]
    g = gray.convert("L")
    return Image.merge("RGB", (g.point(lut_r), g.point(lut_g), g.point(lut_b)))


def _remap_l(img: Image.Image, lo: int, hi: int) -> Image.Image:
    lut = [_clamp_u8(lo + (hi - lo) * i / 255.0) for i in range(256)]
    return img.convert("L").point(lut)


def _save_material_pbr(
    mat_id: str,
    albedo: Image.Image,
    height_map: Image.Image,
    roughness_map: Image.Image,
    normal_strength: float = 3.0,
    out_dir: Path | None = None,
) -> dict[str, Path]:
    dest = (out_dir or (MAT_PBR_DIR / mat_id))
    dest.mkdir(parents=True, exist_ok=True)
    p_alb = dest / "albedo.png"
    p_rgh = dest / "roughness.png"
    p_nrm = dest / "normal.png"

    nrm = _height_to_normal_fast(height_map, strength=normal_strength)
    albedo.convert("RGB").save(p_alb, optimize=True)
    roughness_map.convert("L").save(p_rgh, optimize=True)
    nrm.convert("RGB").save(p_nrm, optimize=True)
    return {"albedo": p_alb, "roughness": p_rgh, "normal": p_nrm}


def generate_single_pbr_material(mat_id: str, spec: dict, out_dir: Path | None = None) -> dict[str, Path]:
    """Generate a single 1024x1024 seamless procedural PBR material set."""
    S = TEX_SIZE
    rng = random.Random(hash(mat_id) & 0xFFFFFFFF)
    base_rgb = _hex_to_rgb(spec.get("albedo_hex", "#808080"))
    base_rgh = _clamp_u8(float(spec.get("roughness", 0.5)) * 255.0)
    bump_mm = float(spec.get("bump_mm", 1.0))

    if mat_id == "vdf_basement_concrete":
        fbm = _seamless_fbm(S, [(8, 0.40), (24, 0.30), (64, 0.20), (192, 0.10)], rng)
        grain = Image.effect_noise((S, S), 18)
        comb = Image.blend(fbm, grain, 0.24)
        alb = _tint_from_gray(comb, (78, 84, 92), (138, 144, 152))
        hm = _remap_l(comb, 120, 210)
        rgh = _remap_l(ImageChops.invert(fbm), max(75, base_rgh - 35), min(215, base_rgh + 45))

        da, dh, dr = ImageDraw.Draw(alb), ImageDraw.Draw(hm), ImageDraw.Draw(rgh)
        # VDF expansion saw-cut joints (2x2 slab grid)
        for pos in (0, S // 2):
            da.line([(pos, 0), (pos, S)], fill=(52, 56, 62), width=4)
            da.line([(0, pos), (S, pos)], fill=(52, 56, 62), width=4)
            dh.line([(pos, 0), (pos, S)], fill=45, width=4)
            dh.line([(0, pos), (S, pos)], fill=45, width=4)
            dr.line([(pos, 0), (pos, S)], fill=235, width=4)
            dr.line([(0, pos), (S, pos)], fill=235, width=4)
        # Subtle faint rubber drive-lane tire scuff streaks (realistic cellar parking wear)
        overlay = Image.new("RGB", (S, S), (0, 0, 0))
        dov = ImageDraw.Draw(overlay)
        for ty in (190, 310, 710, 830):
            pts = [(x, int(ty + 10 * math.sin(2.0 * math.pi * x / S))) for x in range(0, S + 32, 32)]
            dov.line(pts, fill=(14, 14, 16), width=52)
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=14))
        alb = ImageChops.subtract(alb, overlay)
        # Slight oil sheen lowers roughness locally
        oil = _seamless_fbm(S, [(6, 0.7), (18, 0.3)], rng)
        oil_mask = oil.point(lambda v: 255 if v > 175 else 0)
        rgh_oil = rgh.point(lambda v: _clamp_u8(v * 0.65))
        rgh = Image.composite(rgh_oil, rgh, oil_mask)
        hm = hm.filter(ImageFilter.GaussianBlur(radius=0.6))
        return _save_material_pbr(mat_id, alb, hm, rgh, normal_strength=2.6, out_dir=out_dir)

    if mat_id == "grooved_ramp_concrete":
        fbm = _seamless_fbm(S, [(12, 0.45), (48, 0.35), (160, 0.20)], rng)
        alb = _tint_from_gray(fbm, (68, 74, 82), (114, 121, 130))
        hm = _remap_l(fbm, 165, 225)
        rgh = _remap_l(fbm, 188, 242)

        da, dh, dr = ImageDraw.Draw(alb), ImageDraw.Draw(hm), ImageDraw.Draw(rgh)
        # Deep seamless chevron anti-skid grooves (period 32px -> exact 32 repeats across 1024px)
        pitch = 32
        half = S // 2
        for y in range(-S, S * 2, pitch):
            # Left chevron leg -> V apex at center -> right chevron leg
            pts_groove = [(0, y), (half, y + 128), (S, y)]
            da.line(pts_groove, fill=(44, 49, 55), width=9)
            dh.line(pts_groove, fill=24, width=10)
            dr.line(pts_groove, fill=248, width=10)
            # Raised ridge highlight beside groove
            pts_ridge = [(0, y + 8), (half, y + 136), (S, y + 8)]
            da.line(pts_ridge, fill=(118, 124, 132), width=3)
            dh.line(pts_ridge, fill=246, width=4)
        # Subtle worn tire track sheen along x=260 and x=764
        for tx in (256, 768):
            dr.rectangle([tx - 72, 0, tx + 72, S], fill=168)
        hm = hm.filter(ImageFilter.GaussianBlur(radius=1.0))
        rgh = rgh.filter(ImageFilter.GaussianBlur(radius=8.0))
        return _save_material_pbr(mat_id, alb, hm, rgh, normal_strength=5.8, out_dir=out_dir)

    if mat_id == "interlocking_pavers":
        alb = Image.new("RGB", (S, S), (78, 73, 67))
        hm = Image.new("L", (S, S), 38)
        rgh = Image.new("L", (S, S), 244)
        da, dh, dr = ImageDraw.Draw(alb), ImageDraw.Draw(hm), ImageDraw.Draw(rgh)

        bw, bh = 128, 64  # Exact 8 x 16 tiling across 1024px
        notch = 14
        gap = 4

        def zigzag_poly(x0: int, y0: int, inset: int = 0) -> list[tuple[int, int]]:
            g = gap + inset
            return [
                (x0 + g, y0 + g),
                (x0 + bw // 2 - notch, y0 + g),
                (x0 + bw // 2, y0 + g + 10),
                (x0 + bw - g, y0 + g + 10),
                (x0 + bw - g - 6, y0 + bh // 2),
                (x0 + bw - g, y0 + bh - g + 10),
                (x0 + bw // 2, y0 + bh - g + 10),
                (x0 + bw // 2 - notch, y0 + bh - g),
                (x0 + g, y0 + bh - g),
                (x0 + g + 6, y0 + bh // 2),
            ]

        palette = [
            (152, 92, 78),   # Indian terracotta paver
            (142, 86, 74),   # Deep red oxide
            (134, 130, 124), # Cement grey
            (146, 141, 134), # Warm ash grey
            (154, 138, 118), # Sandstone tan
        ]
        for row in range(-1, S // bh + 2):
            for col in range(-1, S // bw + 2):
                x0 = col * bw + (bw // 2 if row % 2 else 0)
                y0 = row * bh
                # Periodic hash so left/right & top/bottom wrap seamlessly!
                pr = random.Random(((row % (S // bh)) * 31 + (col % (S // bw)) * 97 + 42))
                c = palette[pr.randint(0, len(palette) - 1)]
                dv = pr.randint(-10, 10)
                col_bevel = (_clamp_u8(c[0] + dv - 16), _clamp_u8(c[1] + dv - 16), _clamp_u8(c[2] + dv - 16))
                col_face = (_clamp_u8(c[0] + dv), _clamp_u8(c[1] + dv), _clamp_u8(c[2] + dv))
                da.polygon(zigzag_poly(x0, y0, 0), fill=col_bevel)
                da.polygon(zigzag_poly(x0, y0, 5), fill=col_face)
                dh.polygon(zigzag_poly(x0, y0, 0), fill=165)
                dh.polygon(zigzag_poly(x0, y0, 5), fill=pr.randint(205, 232))
                dr.polygon(zigzag_poly(x0, y0, 2), fill=pr.randint(196, 224))

        grain = _seamless_fbm(S, [(32, 0.5), (128, 0.5)], rng)
        grain_rgb = Image.merge("RGB", (grain, grain, grain))
        alb = Image.blend(alb, grain_rgb, 0.14)
        hm = Image.blend(hm, grain, 0.15).filter(ImageFilter.GaussianBlur(radius=0.8))
        return _save_material_pbr(mat_id, alb, hm, rgh, normal_strength=4.8, out_dir=out_dir)

    if mat_id == "flamed_podium_granite":
        fbm = _seamless_fbm(S, [(16, 0.30), (64, 0.35), (256, 0.35)], rng)
        speck = Image.effect_noise((S, S), 48)
        mix = Image.blend(fbm, speck, 0.45)
        alb = _tint_from_gray(mix, (112, 108, 104), (206, 200, 194))
        hm = _remap_l(mix, 130, 235)
        rgh = _remap_l(ImageChops.invert(speck), 140, 198)

        da, dh, dr = ImageDraw.Draw(alb), ImageDraw.Draw(hm), ImageDraw.Draw(rgh)
        # 2x2 large flamed granite slab joints
        for p in (0, S // 2):
            da.line([(p, 0), (p, S)], fill=(76, 73, 70), width=5)
            da.line([(0, p), (S, p)], fill=(76, 73, 70), width=5)
            dh.line([(p, 0), (p, S)], fill=55, width=5)
            dh.line([(0, p), (S, p)], fill=55, width=5)
            dr.line([(p, 0), (p, S)], fill=232, width=5)
            dr.line([(0, p), (S, p)], fill=232, width=5)
        hm = hm.filter(ImageFilter.GaussianBlur(radius=0.5))
        return _save_material_pbr(mat_id, alb, hm, rgh, normal_strength=3.4, out_dir=out_dir)

    if mat_id == "epdm_kids_rubber":
        base_n = _seamless_fbm(S, [(24, 0.4), (96, 0.6)], rng)
        alb = _tint_from_gray(base_n, (168, 72, 48), (212, 102, 72))
        hm = Image.effect_noise((S, S), 42)
        rgh = _remap_l(hm, 212, 248)
        da, dh = ImageDraw.Draw(alb), ImageDraw.Draw(hm)
        # Thousands of colorful EPDM rubber granules (wrapped across edges for seamlessness!)
        granule_colors = [
            (236, 224, 196), (235, 178, 52), (146, 52, 36),
            (62, 58, 56), (218, 96, 62), (96, 152, 108),
        ]
        for _ in range(14000):
            x = rng.randint(0, S - 1)
            y = rng.randint(0, S - 1)
            rad = rng.randint(1, 3)
            col = granule_colors[rng.randint(0, len(granule_colors) - 1)]
            hv = rng.randint(155, 245)
            for ox in (-S, 0, S):
                if -5 <= x + ox <= S + 5:
                    for oy in (-S, 0, S):
                        if -5 <= y + oy <= S + 5:
                            da.ellipse([x + ox - rad, y + oy - rad, x + ox + rad, y + oy + rad], fill=col)
                            dh.ellipse([x + ox - rad, y + oy - rad, x + ox + rad, y + oy + rad], fill=hv)
        hm = hm.filter(ImageFilter.GaussianBlur(radius=0.6))
        return _save_material_pbr(mat_id, alb, hm, rgh, normal_strength=3.8, out_dir=out_dir)

    if mat_id == "polished_lobby_marble":
        # Flowing luxury Italian Statuario/Crema Marfil marble veins using seamless distorted sine field
        w1 = _seamless_fbm(S, [(4, 0.55), (12, 0.30), (32, 0.15)], rng).convert("F")
        w2 = _seamless_fbm(S, [(6, 0.50), (20, 0.35), (64, 0.15)], rng).convert("F")
        # Construct diagonal periodic ramp in pure Python rows (only 1024 values, instant!)
        ramp_x = Image.new("L", (S, S))
        rx_b = bytes([int((x * 255) // S) for x in range(S)] * S)
        ramp_x.frombytes(rx_b)
        ramp_y = ramp_x.transpose(Image.Transpose.TRANSPOSE)
        # Combine phase with noise distortion for organic gold/taupe marble veins
        phase = ImageMath.lambda_eval(
            lambda a: a["int"](a["x"] * 2.0 + a["y"] * 1.0 + a["w1"] * 1.8 + a["w2"] * 0.7) % 256,
            x=ramp_x.convert("F"), y=ramp_y.convert("F"), w1=w1, w2=w2,
        ).convert("L")
        # Sharp vein profile LUT
        vein_lut = [
            _clamp_u8(255.0 * (abs(math.sin(i / 255.0 * math.pi * 2.0)) ** 0.35))
            for i in range(256)
        ]
        vein_mask = phase.point(vein_lut)
        alb = _tint_from_gray(vein_mask, (166, 152, 134), (236, 230, 220))
        # Subtle warm clouding
        cloud = _tint_from_gray(w1.convert("L"), (208, 198, 184), (242, 238, 231))
        alb = Image.blend(alb, cloud, 0.32)
        hm = Image.new("L", (S, S), 228)
        rgh = _remap_l(ImageChops.invert(vein_mask), 10, 28)  # Mirror polished! (~0.06)

        da, dh, dr = ImageDraw.Draw(alb), ImageDraw.Draw(hm), ImageDraw.Draw(rgh)
        for p in (0, S // 2):
            da.line([(p, 0), (p, S)], fill=(150, 142, 132), width=2)
            da.line([(0, p), (S, p)], fill=(150, 142, 132), width=2)
            dh.line([(p, 0), (p, S)], fill=150, width=2)
            dh.line([(0, p), (S, p)], fill=150, width=2)
            dr.line([(p, 0), (p, S)], fill=175, width=2)
            dr.line([(0, p), (S, p)], fill=175, width=2)
        return _save_material_pbr(mat_id, alb, hm, rgh, normal_strength=0.9, out_dir=out_dir)

    if mat_id == "kota_service_stone":
        fbm = _seamless_fbm(S, [(6, 0.45), (20, 0.30), (64, 0.15), (192, 0.10)], rng)
        alb = _tint_from_gray(fbm, (72, 86, 82), (124, 138, 132))
        hm = _remap_l(fbm, 168, 224)
        rgh = _remap_l(ImageChops.invert(fbm), 84, 132)  # Satin honed Kota (~0.42)
        da, dh, dr = ImageDraw.Draw(alb), ImageDraw.Draw(hm), ImageDraw.Draw(rgh)
        # 2x2 Kota slabs with subtle per-slab tone variation & cement joints
        tile = S // 2
        for ty in range(2):
            for tx in range(2):
                x0, y0 = tx * tile, ty * tile
                shift = rng.randint(-10, 10)
                if shift != 0:
                    patch = alb.crop((x0, y0, x0 + tile, y0 + tile))
                    delta = Image.new("RGB", (tile, tile), (abs(shift), abs(shift), abs(shift)))
                    patch = ImageChops.add(patch, delta) if shift > 0 else ImageChops.subtract(patch, delta)
                    alb.paste(patch, (x0, y0))
        for p in (0, S // 2):
            da.line([(p, 0), (p, S)], fill=(48, 54, 52), width=4)
            da.line([(0, p), (S, p)], fill=(48, 54, 52), width=4)
            dh.line([(p, 0), (p, S)], fill=72, width=4)
            dh.line([(0, p), (S, p)], fill=72, width=4)
            dr.line([(p, 0), (p, S)], fill=220, width=4)
            dr.line([(0, p), (S, p)], fill=220, width=4)
        hm = hm.filter(ImageFilter.GaussianBlur(radius=0.5))
        return _save_material_pbr(mat_id, alb, hm, rgh, normal_strength=2.2, out_dir=out_dir)

    if mat_id == "vitrified_corridor_tile":
        fbm = _seamless_fbm(S, [(8, 0.50), (24, 0.30), (96, 0.20)], rng)
        alb = _tint_from_gray(fbm, (218, 211, 198), (245, 241, 232))
        hm = Image.new("L", (S, S), 232)
        rgh = _remap_l(fbm, 30, 52)  # Glossy glazed double-charge tile (~0.16)
        tile = S // 4  # 4x4 grid of 600x600mm tiles
        da, dh, dr = ImageDraw.Draw(alb), ImageDraw.Draw(hm), ImageDraw.Draw(rgh)
        for ty in range(4):
            for tx in range(4):
                x0, y0 = tx * tile, ty * tile
                # Subtle micro-bevel border
                dh.rectangle([x0 + 2, y0 + 2, x0 + tile - 3, y0 + tile - 3], outline=196, width=3)
        for i in range(4):
            p = i * tile
            da.line([(p, 0), (p, S)], fill=(124, 117, 108), width=4)
            da.line([(0, p), (S, p)], fill=(124, 117, 108), width=4)
            dh.line([(p, 0), (p, S)], fill=78, width=4)
            dh.line([(0, p), (S, p)], fill=78, width=4)
            dr.line([(p, 0), (p, S)], fill=216, width=4)
            dr.line([(0, p), (S, p)], fill=216, width=4)
        hm = hm.filter(ImageFilter.GaussianBlur(radius=0.5))
        return _save_material_pbr(mat_id, alb, hm, rgh, normal_strength=2.0, out_dir=out_dir)

    if mat_id == "lift_chequered_steel":
        # Brushed stainless steel base with horizontal anisotropic streaks + 5-bar diamond tread lugs
        streaks = _seamless_value_noise(S, 16, rng).resize((S, S // 8)).resize((S, S), Image.Resampling.BILINEAR)
        alb = _tint_from_gray(streaks, (132, 140, 150), (178, 186, 196))
        hm = _remap_l(streaks, 110, 128)
        rgh = _remap_l(streaks, 68, 96)
        da, dh, dr = ImageDraw.Draw(alb), ImageDraw.Draw(hm), ImageDraw.Draw(rgh)

        cell = 64  # 16x16 alternating 90-degree diamond-lug cells across 1024px
        for gy in range(S // cell):
            for gx in range(S // cell):
                cx = gx * cell + cell // 2
                cy = gy * cell + cell // 2
                horiz = (gx + gy) % 2 == 0
                for offset in (-14, 0, 14):
                    if horiz:
                        pts = [
                            (cx - 22, cy + offset),
                            (cx, cy + offset - 5),
                            (cx + 22, cy + offset),
                            (cx, cy + offset + 5),
                        ]
                    else:
                        pts = [
                            (cx + offset, cy - 22),
                            (cx + offset + 5, cy),
                            (cx + offset, cy + 22),
                            (cx + offset - 5, cy),
                        ]
                    da.polygon(pts, fill=(192, 200, 210))
                    dh.polygon(pts, fill=242)
                    dr.polygon(pts, fill=48)  # Polished raised steel lugs
        hm = hm.filter(ImageFilter.GaussianBlur(radius=1.0))
        return _save_material_pbr(mat_id, alb, hm, rgh, normal_strength=4.5, out_dir=out_dir)

    # Default / monsoon_puddle_water
    ripples = _seamless_fbm(S, [(8, 0.45), (20, 0.35), (48, 0.20)], rng)
    alb = _tint_from_gray(ripples, (36, 74, 98), (78, 134, 164))
    hm = _remap_l(ripples, 118, 140)
    dh = ImageDraw.Draw(hm)
    # Concentric raindrop ripple rings
    for _ in range(14):
        cx, cy = rng.randint(80, S - 80), rng.randint(80, S - 80)
        for rad, val in ((14, 168), (24, 108), (34, 152), (44, 120)):
            dh.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=val, width=3)
    hm = hm.filter(ImageFilter.GaussianBlur(radius=1.8))
    rgh = Image.new("L", (S, S), max(4, min(14, base_rgh)))  # Mirror smooth water!
    return _save_material_pbr(mat_id, alb, hm, rgh, normal_strength=1.2, out_dir=out_dir)


def generate_all_pbr_materials(catalog: dict) -> dict[str, dict[str, Path]]:
    results: dict[str, dict[str, Path]] = {}
    for mat_id, spec in catalog["flooring_materials"].items():
        results[mat_id] = generate_single_pbr_material(mat_id, spec)
    return results


# =============================================================================
# 2. PROCEDURAL ASSET-SPECIFIC HIGH-CONTRAST DECAL / SIGNAGE PNG GENERATORS
# =============================================================================
def _gen_rangoli_texture(path: Path) -> Path:
    """1024x1024 vibrant Indian festival lotus/star Rangoli & white Kolam filigree."""
    S = 1024
    cx, cy = S // 2, S // 2
    img = Image.new("RGB", (S, S), (235, 229, 218))  # Vitrified corridor floor blend edge
    draw = ImageDraw.Draw(img)

    # Subtle radial white Kolam chalk base ring
    draw.ellipse([36, 36, S - 36, S - 36], fill=(244, 238, 228), outline=(255, 255, 255), width=10)
    draw.ellipse([64, 64, S - 64, S - 64], fill=(162, 24, 68), outline=(252, 204, 24), width=14)

    # Outer 16-petal peacock teal & lime lotus ring
    for i in range(16):
        ang = i * (2.0 * math.pi / 16.0)
        ang_l = ang - 0.14
        ang_r = ang + 0.14
        r_in, r_mid, r_out = 260, 380, 442
        poly = [
            (cx + r_in * math.cos(ang_l), cy + r_in * math.sin(ang_l)),
            (cx + r_mid * math.cos(ang_l), cy + r_mid * math.sin(ang_l)),
            (cx + r_out * math.cos(ang), cy + r_out * math.sin(ang)),
            (cx + r_mid * math.cos(ang_r), cy + r_mid * math.sin(ang_r)),
            (cx + r_in * math.cos(ang_r), cy + r_in * math.sin(ang_r)),
        ]
        col = (14, 148, 136) if i % 2 == 0 else (238, 114, 24)
        draw.polygon(poly, fill=col, outline=(255, 252, 240))
        # White kolam dots at petal tips
        dx = cx + (r_out + 18) * math.cos(ang)
        dy = cy + (r_out + 18) * math.sin(ang)
        draw.ellipse([dx - 9, dy - 9, dx + 9, dy + 9], fill=(255, 255, 255))

    # Mid 8-point saffron/magenta star mandala
    star_pts = []
    for i in range(16):
        ang = i * (math.pi / 8.0)
        r = 325 if i % 2 == 0 else 195
        star_pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    draw.polygon(star_pts, fill=(236, 48, 118), outline=(255, 218, 42))

    # Inner 8-petal marigold lotus
    for i in range(8):
        ang = i * (math.pi / 4.0) + math.pi / 8.0
        px = cx + 175 * math.cos(ang)
        py = cy + 175 * math.sin(ang)
        draw.ellipse([px - 68, py - 68, px + 68, py + 68], fill=(250, 168, 22), outline=(255, 255, 255), width=6)

    # Center crimson & gold lotus heart + concentric dot rings
    draw.ellipse([cx - 125, cy - 125, cx + 125, cy + 125], fill=(204, 24, 54), outline=(255, 232, 82), width=10)
    draw.ellipse([cx - 72, cy - 72, cx + 72, cy + 72], fill=(250, 204, 21), outline=(255, 255, 255), width=8)
    draw.ellipse([cx - 30, cy - 30, cx + 30, cy + 30], fill=(16, 164, 96), outline=(255, 255, 255), width=5)

    for ring_r, count, dot_r in ((98, 12, 7), (242, 24, 6), (476, 32, 7)):
        for i in range(count):
            a = i * (2.0 * math.pi / count)
            x = cx + ring_r * math.cos(a)
            y = cy + ring_r * math.sin(a)
            draw.ellipse([x - dot_r, y - dot_r, x + dot_r, y + dot_r], fill=(255, 255, 255))

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return path


def _gen_pillar_sign_texture(path: Path) -> Path:
    img = Image.new("RGB", (512, 512), (24, 52, 92))
    d = ImageDraw.Draw(img)
    d.rectangle([12, 12, 500, 500], outline=(246, 248, 252), width=10)
    d.rectangle([22, 22, 490, 118], fill=(242, 188, 18))
    # Bottom hazard chevrons
    d.rectangle([22, 392, 490, 490], fill=(242, 188, 18))
    for sx in range(-120, 620, 64):
        d.polygon([(sx, 490), (sx + 32, 490), (sx + 130, 392), (sx + 98, 392)], fill=(20, 24, 30))

    def center_txt(y: int, text: str, sz: int, col: tuple[int, int, int]) -> None:
        f = _load_font(sz)
        bx0, _, bx1, _ = d.textbbox((0, 0), text, font=f)
        d.text(((512 - (bx1 - bx0)) // 2, y), text, fill=col, font=f)

    center_txt(46, "TOWER 1  |  CELLAR B1", 34, (18, 26, 38))
    center_txt(148, "B1 - A4", 118, (255, 255, 255))
    center_txt(305, "SERVICE LIFT  >>>", 36, (147, 197, 253))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return path


def _gen_lift_panel_texture(path: Path) -> Path:
    img = Image.new("RGB", (512, 512), (176, 184, 192))
    d = ImageDraw.Draw(img)
    d.rectangle([16, 16, 496, 496], fill=(156, 164, 174), outline=(72, 78, 86), width=8)
    # LED floor indicator display box
    d.rectangle([64, 36, 448, 168], fill=(16, 18, 24), outline=(64, 70, 78), width=6)
    f_big = _load_font(78)
    d.text((135, 58), "12  ^", fill=(255, 62, 42), font=f_big)
    # 3x5 illuminated lift buttons
    labels = ["12", "11", "10", "9", "8", "7", "6", "5", "4", "3", "2", "1", "G", "B1", "<>"]
    f_btn = _load_font(26)
    for idx, lab in enumerate(labels):
        r, c = divmod(idx, 3)
        cx = 128 + c * 128
        cy = 218 + r * 54
        ring_col = (248, 113, 113) if lab == "12" else (218, 224, 232)
        d.ellipse([cx - 22, cy - 22, cx + 22, cy + 22], fill=(42, 46, 54), outline=ring_col, width=4)
        bx0, by0, bx1, by1 = d.textbbox((0, 0), lab, font=f_btn)
        d.text((cx - (bx1 - bx0) // 2, cy - (by1 - by0) // 2 - 2), lab, fill=(248, 250, 252), font=f_btn)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return path


def _gen_caution_wet_floor_texture(path: Path) -> Path:
    img = Image.new("RGB", (512, 512), (246, 198, 18))
    d = ImageDraw.Draw(img)
    d.rectangle([16, 16, 496, 496], outline=(24, 24, 26), width=12)
    # Warning triangle
    d.polygon([(256, 70), (416, 330), (96, 330)], fill=(252, 214, 42), outline=(20, 20, 22))
    d.line([(256, 70), (416, 330), (96, 330), (256, 70)], fill=(20, 20, 22), width=14)
    # Slipping stick-figure silhouette inside triangle
    d.ellipse([238, 152, 274, 188], fill=(20, 20, 22))
    d.line([(256, 188), (230, 252), (186, 294)], fill=(20, 20, 22), width=14)
    d.line([(230, 252), (294, 286)], fill=(20, 20, 22), width=14)
    d.line([(245, 208), (305, 225)], fill=(20, 20, 22), width=12)
    d.line([(245, 208), (195, 232)], fill=(20, 20, 22), width=12)
    # Text
    for y, txt, sz in ((355, "CAUTION", 52), (420, "WET FLOOR", 46)):
        f = _load_font(sz)
        bx0, _, bx1, _ = d.textbbox((0, 0), txt, font=f)
        d.text(((512 - (bx1 - bx0)) // 2, y), txt, fill=(18, 18, 20), font=f)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return path


def _gen_barricade_sign_texture(path: Path) -> Path:
    img = Image.new("RGB", (512, 256), (242, 244, 248))
    d = ImageDraw.Draw(img)
    # Top & bottom red-white reflective stripes
    for y0, y1 in ((0, 44), (212, 256)):
        d.rectangle([0, y0, 512, y1], fill=(216, 32, 32))
        for sx in range(-64, 576, 64):
            d.polygon([(sx, y1), (sx + 32, y1), (sx + 56, y0), (sx + 24, y0)], fill=(248, 248, 250))
    d.rectangle([6, 46, 506, 210], fill=(22, 48, 92), outline=(248, 250, 252), width=4)
    for y, txt, sz, col in (
        (60, "DECCAN HEIGHTS SECURITY", 28, (250, 204, 21)),
        (104, "SLOW  |  NO ENTRY", 44, (255, 255, 255)),
        (164, "HYDERABAD GATED COMMUNITY", 22, (186, 230, 253)),
    ):
        f = _load_font(sz)
        bx0, _, bx1, _ = d.textbbox((0, 0), txt, font=f)
        d.text(((512 - (bx1 - bx0)) // 2, y), txt, fill=col, font=f)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return path


def _gen_kiosk_screen_texture(path: Path, title: str, subtitle: str, accent: tuple[int, int, int]) -> Path:
    img = Image.new("RGB", (512, 512), (18, 26, 40))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 512, 110], fill=accent)
    for y, txt, sz, col in ((22, title, 40, (255, 255, 255)), (70, subtitle, 22, (230, 242, 255))):
        f = _load_font(sz)
        bx0, _, bx1, _ = d.textbbox((0, 0), txt, font=f)
        d.text(((512 - (bx1 - bx0)) // 2, y), txt, fill=col, font=f)
    # Simulated QR code matrix + keypad
    d.rectangle([48, 146, 228, 326], fill=(248, 250, 252))
    rng = random.Random(hash(title) & 0xFFFF)
    for gy in range(9):
        for gx in range(9):
            if rng.random() < 0.52 or (gx < 3 and gy < 3) or (gx > 5 and gy < 3) or (gx < 3 and gy > 5):
                d.rectangle([58 + gx * 18, 156 + gy * 18, 74 + gx * 18, 172 + gy * 18], fill=(18, 24, 34))
    # OTP keypad buttons
    for idx in range(9):
        r, c = divmod(idx, 3)
        x0, y0 = 266 + c * 68, 152 + r * 62
        d.rounded_rectangle([x0, y0, x0 + 54, y0 + 48], radius=8, fill=(44, 62, 88), outline=(148, 163, 184), width=2)
    d.rounded_rectangle([48, 376, 464, 462], radius=14, fill=(34, 197, 94))
    f_ok = _load_font(34)
    txt = "SCAN QR / ENTER OTP"
    bx0, _, bx1, _ = d.textbbox((0, 0), txt, font=f_ok)
    d.text(((512 - (bx1 - bx0)) // 2, 400), txt, fill=(255, 255, 255), font=f_ok)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return path


# =============================================================================
# 3. MULTI-MATERIAL, MULTI-GROUP 3D MESH ENGINE (WAVEFRONT .OBJ + .MTL + SDF)
# =============================================================================
def _vsub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vadd(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vmul(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _vdot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vcross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vlen(v: Vec3) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _vnorm(v: Vec3) -> Vec3:
    m = _vlen(v)
    if m < 1e-9:
        return (0.0, 0.0, 1.0)
    return (v[0] / m, v[1] / m, v[2] / m)


def _rot_xyz(p: Vec3, rx: float, ry: float, rz: float) -> Vec3:
    x, y, z = p
    if rx != 0.0:
        c, s = math.cos(rx), math.sin(rx)
        y, z = y * c - z * s, y * s + z * c
    if ry != 0.0:
        c, s = math.cos(ry), math.sin(ry)
        x, z = x * c + z * s, -x * s + z * c
    if rz != 0.0:
        c, s = math.cos(rz), math.sin(rz)
        x, y = x * c - y * s, x * s + y * c
    return (x, y, z)


def _poly_area_2d(pts: list[Vec2]) -> float:
    a = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        a += x1 * y2 - x2 * y1
    return 0.5 * a


def _point_in_tri_2d(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool:
    def sgn(p1: Vec2, p2: Vec2, p3: Vec2) -> float:
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1 = sgn(p, a, b)
    d2 = sgn(p, b, c)
    d3 = sgn(p, c, a)
    has_neg = (d1 < -1e-9) or (d2 < -1e-9) or (d3 < -1e-9)
    has_pos = (d1 > 1e-9) or (d2 > 1e-9) or (d3 > 1e-9)
    return not (has_neg and has_pos)


def _triangulate_2d(pts: list[Vec2]) -> list[tuple[int, int, int]]:
    """Ear-clipping triangulation for arbitrary simple CCW 2D polygons."""
    n = len(pts)
    if n < 3:
        return []
    if n == 3:
        return [(0, 1, 2)]
    indices = list(range(n))
    tris: list[tuple[int, int, int]] = []
    guard = 0
    while len(indices) > 3 and guard < n * n:
        guard += 1
        ear_found = False
        m = len(indices)
        for i in range(m):
            i0 = indices[(i - 1) % m]
            i1 = indices[i]
            i2 = indices[(i + 1) % m]
            a, b, c = pts[i0], pts[i1], pts[i2]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-10:
                continue
            inside = False
            for j in indices:
                if j in (i0, i1, i2):
                    continue
                if _point_in_tri_2d(pts[j], a, b, c):
                    inside = True
                    break
            if not inside:
                tris.append((i0, i1, i2))
                indices.pop(i)
                ear_found = True
                break
        if not ear_found:
            # Fallback fan for nearly-collinear edge cases
            for i in range(1, len(indices) - 1):
                tris.append((indices[0], indices[i], indices[i + 1]))
            return tris
    if len(indices) == 3:
        tris.append((indices[0], indices[1], indices[2]))
    return tris


@dataclass
class MaterialDef:
    name: str
    kd: tuple[float, float, float]
    ks: tuple[float, float, float] = (0.25, 0.25, 0.25)
    ns: float = 48.0
    d: float = 1.0
    ke: tuple[float, float, float] = (0.0, 0.0, 0.0)
    map_kd: str | None = None


# Rich curated PBR-aligned Wavefront MTL material library for Indian residential society assets
BASE_MATERIALS: dict[str, MaterialDef] = {
    # Architectural finishes
    "vitrified_floor":   MaterialDef("vitrified_floor",   (0.91, 0.89, 0.84), (0.65, 0.65, 0.65), 140.0),
    "corridor_wall":     MaterialDef("corridor_wall",     (0.93, 0.91, 0.86), (0.12, 0.12, 0.12), 20.0),
    "skirting_granite":  MaterialDef("skirting_granite",  (0.32, 0.30, 0.29), (0.45, 0.45, 0.45), 96.0),
    "ceiling_white":     MaterialDef("ceiling_white",     (0.96, 0.96, 0.95), (0.08, 0.08, 0.08), 16.0),
    "vdf_concrete":      MaterialDef("vdf_concrete",      (0.43, 0.45, 0.49), (0.24, 0.24, 0.24), 40.0),
    "ramp_concrete":     MaterialDef("ramp_concrete",     (0.35, 0.38, 0.42), (0.14, 0.14, 0.14), 18.0),
    "concrete_raw":      MaterialDef("concrete_raw",      (0.56, 0.58, 0.60), (0.12, 0.12, 0.12), 18.0),
    "marble_polished":   MaterialDef("marble_polished",   (0.88, 0.85, 0.80), (0.85, 0.85, 0.85), 240.0),
    "granite_dark":      MaterialDef("granite_dark",      (0.22, 0.23, 0.26), (0.70, 0.70, 0.70), 180.0),
    "coir_mat":          MaterialDef("coir_mat",          (0.56, 0.40, 0.24), (0.05, 0.05, 0.05), 8.0),
    "teak_wood":         MaterialDef("teak_wood",         (0.42, 0.24, 0.12), (0.25, 0.20, 0.16), 44.0),
    "wood_dark":         MaterialDef("wood_dark",         (0.28, 0.16, 0.09), (0.22, 0.18, 0.14), 38.0),
    "plywood":           MaterialDef("plywood",           (0.70, 0.56, 0.38), (0.10, 0.10, 0.10), 16.0),
    # Metals & glass
    "steel_brushed":     MaterialDef("steel_brushed",     (0.68, 0.71, 0.75), (0.78, 0.78, 0.82), 140.0),
    "steel_chequered":   MaterialDef("steel_chequered",   (0.58, 0.62, 0.66), (0.72, 0.72, 0.76), 120.0),
    "chrome":            MaterialDef("chrome",            (0.84, 0.86, 0.90), (0.95, 0.95, 0.98), 320.0),
    "metal_dark":        MaterialDef("metal_dark",        (0.18, 0.19, 0.21), (0.45, 0.45, 0.48), 80.0),
    "black_iron":        MaterialDef("black_iron",        (0.11, 0.12, 0.13), (0.38, 0.38, 0.40), 72.0),
    "brass":             MaterialDef("brass",             (0.82, 0.66, 0.26), (0.85, 0.75, 0.42), 180.0),
    "aluminum":          MaterialDef("aluminum",          (0.76, 0.78, 0.81), (0.75, 0.75, 0.78), 130.0),
    "gi_duct":           MaterialDef("gi_duct",           (0.62, 0.66, 0.70), (0.55, 0.55, 0.60), 96.0),
    "pipe_fire_red":     MaterialDef("pipe_fire_red",     (0.78, 0.11, 0.11), (0.45, 0.45, 0.45), 90.0),
    "pipe_pvc_grey":     MaterialDef("pipe_pvc_grey",     (0.45, 0.48, 0.52), (0.30, 0.30, 0.30), 60.0),
    "glass_clear":       MaterialDef("glass_clear",       (0.72, 0.86, 0.94), (0.92, 0.95, 0.98), 260.0, d=0.28),
    "glass_frosted":     MaterialDef("glass_frosted",     (0.86, 0.91, 0.94), (0.45, 0.48, 0.50), 64.0,  d=0.68),
    "glass_tinted":      MaterialDef("glass_tinted",      (0.14, 0.18, 0.22), (0.88, 0.90, 0.94), 240.0, d=0.82),
    "mirror_glass":      MaterialDef("mirror_glass",      (0.82, 0.88, 0.92), (0.98, 0.98, 1.00), 400.0),
    # Lights & safety
    "led_warm":          MaterialDef("led_warm",          (1.00, 0.96, 0.86), (0.5, 0.5, 0.5), 100.0, ke=(0.85, 0.80, 0.68)),
    "led_cool":          MaterialDef("led_cool",          (0.92, 0.97, 1.00), (0.5, 0.5, 0.5), 100.0, ke=(0.82, 0.90, 0.98)),
    "headlight_led":     MaterialDef("headlight_led",     (0.98, 0.99, 1.00), (0.9, 0.9, 0.9), 220.0, ke=(0.95, 0.95, 0.90)),
    "taillight_red":     MaterialDef("taillight_red",     (0.88, 0.08, 0.08), (0.7, 0.3, 0.3), 160.0, ke=(0.65, 0.05, 0.05)),
    "amber_signal":      MaterialDef("amber_signal",      (0.96, 0.58, 0.06), (0.6, 0.4, 0.1), 140.0, ke=(0.55, 0.30, 0.02)),
    "led_green":         MaterialDef("led_green",         (0.14, 0.86, 0.34), (0.4, 0.6, 0.4), 120.0, ke=(0.15, 0.78, 0.28)),
    "hazard_yellow":     MaterialDef("hazard_yellow",     (0.95, 0.76, 0.08), (0.35, 0.35, 0.30), 64.0),
    "safety_red":        MaterialDef("safety_red",        (0.84, 0.12, 0.12), (0.40, 0.40, 0.40), 72.0),
    "safety_orange":     MaterialDef("safety_orange",     (0.98, 0.36, 0.06), (0.40, 0.35, 0.30), 70.0),
    "white_paint":       MaterialDef("white_paint",       (0.94, 0.95, 0.96), (0.35, 0.35, 0.35), 76.0),
    "rubber_black":      MaterialDef("rubber_black",      (0.10, 0.10, 0.11), (0.08, 0.08, 0.08), 14.0),
    "plastic_dark":      MaterialDef("plastic_dark",      (0.16, 0.17, 0.19), (0.22, 0.22, 0.24), 36.0),
    "plastic_grey":      MaterialDef("plastic_grey",      (0.46, 0.49, 0.53), (0.24, 0.24, 0.26), 40.0),
    # Vehicle paints
    "car_white":         MaterialDef("car_white",         (0.92, 0.93, 0.94), (0.85, 0.85, 0.88), 200.0),
    "car_red":           MaterialDef("car_red",           (0.76, 0.11, 0.14), (0.82, 0.76, 0.76), 190.0),
    "scooter_silver":    MaterialDef("scooter_silver",    (0.78, 0.81, 0.85), (0.78, 0.78, 0.82), 160.0),
    "swiggy_orange":     MaterialDef("swiggy_orange",     (0.98, 0.44, 0.05), (0.45, 0.40, 0.36), 88.0),
    "auto_green":        MaterialDef("auto_green",        (0.08, 0.44, 0.22), (0.55, 0.55, 0.55), 110.0),
    "auto_yellow":       MaterialDef("auto_yellow",       (0.96, 0.78, 0.08), (0.55, 0.55, 0.50), 110.0),
    "canvas_black":      MaterialDef("canvas_black",      (0.12, 0.13, 0.14), (0.06, 0.06, 0.06), 10.0),
    "tanker_blue":       MaterialDef("tanker_blue",       (0.12, 0.42, 0.72), (0.60, 0.62, 0.66), 120.0),
    "tanker_saffron":    MaterialDef("tanker_saffron",    (0.88, 0.40, 0.10), (0.50, 0.48, 0.44), 100.0),
    # Actors (skin, hair, garments, fur)
    "skin_indian_1":     MaterialDef("skin_indian_1",     (0.68, 0.47, 0.34), (0.14, 0.12, 0.10), 22.0),
    "skin_indian_2":     MaterialDef("skin_indian_2",     (0.58, 0.38, 0.27), (0.14, 0.12, 0.10), 22.0),
    "skin_indian_3":     MaterialDef("skin_indian_3",     (0.74, 0.53, 0.39), (0.14, 0.12, 0.10), 22.0),
    "hair_black":        MaterialDef("hair_black",        (0.08, 0.07, 0.07), (0.18, 0.18, 0.18), 32.0),
    "hair_grey":         MaterialDef("hair_grey",         (0.74, 0.75, 0.77), (0.16, 0.16, 0.16), 24.0),
    "saree_crimson":     MaterialDef("saree_crimson",     (0.76, 0.10, 0.26), (0.22, 0.18, 0.20), 28.0),
    "saree_gold":        MaterialDef("saree_gold",        (0.88, 0.70, 0.22), (0.65, 0.58, 0.30), 96.0),
    "cloth_navy":        MaterialDef("cloth_navy",        (0.12, 0.20, 0.36), (0.08, 0.08, 0.10), 14.0),
    "cloth_sky":         MaterialDef("cloth_sky",         (0.24, 0.56, 0.84), (0.08, 0.08, 0.10), 14.0),
    "cloth_kurta":       MaterialDef("cloth_kurta",       (0.86, 0.81, 0.70), (0.08, 0.08, 0.08), 12.0),
    "cloth_teal":        MaterialDef("cloth_teal",        (0.10, 0.48, 0.48), (0.08, 0.08, 0.08), 14.0),
    "cloth_yellow":      MaterialDef("cloth_yellow",      (0.94, 0.78, 0.20), (0.08, 0.08, 0.08), 14.0),
    "denim_blue":        MaterialDef("denim_blue",        (0.18, 0.28, 0.44), (0.06, 0.06, 0.08), 12.0),
    "trouser_khaki":     MaterialDef("trouser_khaki",     (0.56, 0.50, 0.40), (0.06, 0.06, 0.06), 12.0),
    "fur_indie_tan":     MaterialDef("fur_indie_tan",     (0.72, 0.50, 0.28), (0.08, 0.08, 0.06), 14.0),
    "fur_brown_dark":    MaterialDef("fur_brown_dark",    (0.32, 0.21, 0.12), (0.08, 0.08, 0.06), 14.0),
    "fur_cat_ginger":    MaterialDef("fur_cat_ginger",    (0.84, 0.50, 0.20), (0.10, 0.08, 0.06), 16.0),
    "fur_cream":         MaterialDef("fur_cream",         (0.90, 0.84, 0.72), (0.08, 0.08, 0.06), 14.0),
    # Props
    "terracotta":        MaterialDef("terracotta",        (0.72, 0.34, 0.20), (0.12, 0.10, 0.08), 18.0),
    "soil_dark":         MaterialDef("soil_dark",         (0.22, 0.16, 0.11), (0.04, 0.04, 0.04), 8.0),
    "leaf_green":        MaterialDef("leaf_green",        (0.16, 0.50, 0.20), (0.18, 0.22, 0.16), 28.0),
    "leaf_tulsi_dark":   MaterialDef("leaf_tulsi_dark",   (0.12, 0.38, 0.16), (0.16, 0.20, 0.14), 26.0),
    "cardboard":         MaterialDef("cardboard",         (0.68, 0.52, 0.34), (0.08, 0.08, 0.06), 12.0),
    "milk_blue":         MaterialDef("milk_blue",         (0.16, 0.52, 0.88), (0.40, 0.42, 0.48), 80.0),
    "bin_green":         MaterialDef("bin_green",         (0.10, 0.48, 0.24), (0.32, 0.34, 0.32), 56.0),
    "hose_blue":         MaterialDef("hose_blue",         (0.18, 0.44, 0.66), (0.20, 0.22, 0.26), 34.0),
    "locker_navy":       MaterialDef("locker_navy",       (0.14, 0.24, 0.42), (0.42, 0.44, 0.48), 84.0),
    "locker_grey":       MaterialDef("locker_grey",       (0.76, 0.79, 0.83), (0.42, 0.44, 0.48), 84.0),
    "cart_blue":         MaterialDef("cart_blue",         (0.14, 0.38, 0.68), (0.30, 0.32, 0.36), 52.0),
    "flame_gold":        MaterialDef("flame_gold",        (1.00, 0.72, 0.12), (0.5, 0.5, 0.5), 100.0, ke=(0.95, 0.55, 0.05)),
}


@dataclass
class JointSpec:
    name: str
    joint_type: str  # "revolute" | "prismatic" | "continuous"
    parent_link: str
    child_group: str
    pivot: Vec3
    axis: Vec3
    lower: float
    upper: float
    effort: float = 80.0
    velocity: float = 2.0


class MeshBuilder:
    """Clean procedural Wavefront OBJ/MTL builder with named groups, UVs, normals, and collision support."""

    def __init__(self, asset_id: str):
        self.asset_id = asset_id
        self.verts: list[Vec3] = []
        self.uvs: list[Vec2] = []
        self.norms: list[Vec3] = []
        # group_name -> list of (material_name, (v0,t0,n0), (v1,t1,n1), (v2,t2,n2))
        self.groups: dict[str, list[tuple[str, tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]]] = {}
        self.custom_materials: dict[str, MaterialDef] = {}
        self._current_group: str = "base_body"
        self.joints: list[JointSpec] = []

    def register_material(self, mat: MaterialDef) -> str:
        self.custom_materials[mat.name] = mat
        return mat.name

    @contextmanager
    def group(self, name: str) -> Iterator[None]:
        prev = self._current_group
        self._current_group = name
        if name not in self.groups:
            self.groups[name] = []
        try:
            yield
        finally:
            self._current_group = prev

    def add_joint(self, spec: JointSpec) -> None:
        self.joints.append(spec)

    def _add_v(self, p: Vec3) -> int:
        self.verts.append(p)
        return len(self.verts)

    def _add_vt(self, uv: Vec2) -> int:
        self.uvs.append(uv)
        return len(self.uvs)

    def _add_vn(self, n: Vec3) -> int:
        self.norms.append(_vnorm(n))
        return len(self.norms)

    def add_tri(
        self,
        mat: str,
        v0: tuple[int, int, int],
        v1: tuple[int, int, int],
        v2: tuple[int, int, int],
    ) -> None:
        self.groups.setdefault(self._current_group, []).append((mat, v0, v1, v2))

    def add_quad(
        self,
        mat: str,
        p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3,
        uv0: Vec2 = (0.0, 0.0), uv1: Vec2 = (1.0, 0.0), uv2: Vec2 = (1.0, 1.0), uv3: Vec2 = (0.0, 1.0),
        n0: Vec3 | None = None, n1: Vec3 | None = None, n2: Vec3 | None = None, n3: Vec3 | None = None,
    ) -> None:
        if n0 is None:
            fn = _vnorm(_vcross(_vsub(p1, p0), _vsub(p2, p0)))
            ni = self._add_vn(fn)
            n_idx = (ni, ni, ni, ni)
        else:
            n_idx = (
                self._add_vn(n0),
                self._add_vn(n1 or n0),
                self._add_vn(n2 or n0),
                self._add_vn(n3 or n0),
            )
        vi = (self._add_v(p0), self._add_v(p1), self._add_v(p2), self._add_v(p3))
        ti = (self._add_vt(uv0), self._add_vt(uv1), self._add_vt(uv2), self._add_vt(uv3))
        self.add_tri(mat, (vi[0], ti[0], n_idx[0]), (vi[1], ti[1], n_idx[1]), (vi[2], ti[2], n_idx[2]))
        self.add_tri(mat, (vi[0], ti[0], n_idx[0]), (vi[2], ti[2], n_idx[2]), (vi[3], ti[3], n_idx[3]))

    def add_box(
        self,
        cx: float, cy: float, cz: float,
        sx: float, sy: float, sz: float,
        mat: str,
        rx: float = 0.0, ry: float = 0.0, rz: float = 0.0,
        uv_scale: float = 1.0,
        uv_fit: bool = False,
        face_mats: dict[str, str] | None = None,
    ) -> None:
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5

        def xform(x: float, y: float, z: float) -> Vec3:
            p = _rot_xyz((x, y, z), rx, ry, rz)
            return (p[0] + cx, p[1] + cy, p[2] + cz)

        faces = [
            ("+x", (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz), sy, sz),
            ("-x", (-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), sy, sz),
            ("+y", (hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz), sx, sz),
            ("-y", (-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz), sx, sz),
            ("+z", (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz), sx, sy),
            ("-z", (-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz), sx, sy),
        ]
        for fname, a, b, c, d, uw, uh in faces:
            fm = face_mats.get(fname, mat) if face_mats else mat
            u = 1.0 if uv_fit else uw * uv_scale
            v = 1.0 if uv_fit else uh * uv_scale
            self.add_quad(
                fm, xform(*a), xform(*b), xform(*c), xform(*d),
                (0.0, 0.0), (u, 0.0), (u, v), (0.0, v),
            )

    def add_quad_decal(
        self,
        cx: float, cy: float, cz: float,
        w: float, h: float,
        mat: str,
        facing: str = "+x",
        rx: float = 0.0, ry: float = 0.0, rz: float = 0.0,
    ) -> None:
        """Single oriented UV-mapped quad [0..1]x[0..1] (e.g. sign, screen, Rangoli)."""
        hw, hh = w * 0.5, h * 0.5
        if facing == "+z":
            local = [(-hw, -hh, 0.0), (hw, -hh, 0.0), (hw, hh, 0.0), (-hw, hh, 0.0)]
        elif facing == "+x":
            local = [(0.0, -hw, -hh), (0.0, hw, -hh), (0.0, hw, hh), (0.0, -hw, hh)]
        elif facing == "-x":
            local = [(0.0, hw, -hh), (0.0, -hw, -hh), (0.0, -hw, hh), (0.0, hw, hh)]
        elif facing == "+y":
            local = [(hw, 0.0, -hh), (-hw, 0.0, -hh), (-hw, 0.0, hh), (hw, 0.0, hh)]
        else:  # -y
            local = [(-hw, 0.0, -hh), (hw, 0.0, -hh), (hw, 0.0, hh), (-hw, 0.0, hh)]
        pts = [_vadd(_rot_xyz(p, rx, ry, rz), (cx, cy, cz)) for p in local]
        self.add_quad(mat, pts[0], pts[1], pts[2], pts[3], (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))

    def add_prism(
        self,
        poly_2d: list[Vec2],
        d0: float,
        d1: float,
        mat: str,
        axis: str = "z",
        offset: Vec3 = (0.0, 0.0, 0.0),
        rot: Vec3 = (0.0, 0.0, 0.0),
        uv_scale: float = 1.0,
    ) -> None:
        """Extrude arbitrary simple 2D polygon along axis ('z', 'y', or 'x') with ear-clipped caps."""
        pts = list(poly_2d)
        if _poly_area_2d(pts) < 0:
            pts.reverse()
        if d1 < d0:
            d0, d1 = d1, d0

        def to3d(u: float, v: float, w: float) -> Vec3:
            if axis == "z":
                p = (u, v, w)
            elif axis == "y":
                # (u, v) = (x, z), extruded along y; note (x, z) CCW -> y increases inward unless mapped carefully
                p = (u, w, v)
            else:  # axis == "x"
                p = (w, u, v)
            p = _rot_xyz(p, rot[0], rot[1], rot[2])
            return _vadd(p, offset)

        # Check handedness of (u, v, w) basis
        e_u = _vsub(to3d(1, 0, 0), to3d(0, 0, 0))
        e_v = _vsub(to3d(0, 1, 0), to3d(0, 0, 0))
        e_w = _vsub(to3d(0, 0, 1), to3d(0, 0, 0))
        rh = _vdot(_vcross(e_u, e_v), e_w) > 0

        n = len(pts)
        # Side walls
        perim = 0.0
        for i in range(n):
            u0, v0 = pts[i]
            u1, v1 = pts[(i + 1) % n]
            seg = math.hypot(u1 - u0, v1 - v0)
            a0 = to3d(u0, v0, d0)
            a1 = to3d(u1, v1, d0)
            b1 = to3d(u1, v1, d1)
            b0 = to3d(u0, v0, d1)
            if rh:
                self.add_quad(
                    mat, a0, a1, b1, b0,
                    (perim * uv_scale, 0.0), ((perim + seg) * uv_scale, 0.0),
                    ((perim + seg) * uv_scale, (d1 - d0) * uv_scale), (perim * uv_scale, (d1 - d0) * uv_scale),
                )
            else:
                self.add_quad(
                    mat, a1, a0, b0, b1,
                    (perim * uv_scale, 0.0), ((perim + seg) * uv_scale, 0.0),
                    ((perim + seg) * uv_scale, (d1 - d0) * uv_scale), (perim * uv_scale, (d1 - d0) * uv_scale),
                )
            perim += seg

        # End caps via ear-clipping
        tris = _triangulate_2d(pts)
        for cap_w, is_top in ((d1, True), (d0, False)):
            n_dir = e_w if is_top else _vmul(e_w, -1.0)
            ni = self._add_vn(n_dir)
            v_map = [self._add_v(to3d(u, v, cap_w)) for (u, v) in pts]
            t_map = [self._add_vt((u * uv_scale, v * uv_scale)) for (u, v) in pts]
            flip = (not rh) ^ (not is_top)
            for i0, i1, i2 in tris:
                if flip:
                    i1, i2 = i2, i1
                self.add_tri(mat, (v_map[i0], t_map[i0], ni), (v_map[i1], t_map[i1], ni), (v_map[i2], t_map[i2], ni))

    def add_loft(
        self,
        rings: list[list[Vec3]],
        mat: str,
        cap_start: bool = True,
        cap_end: bool = True,
        smooth: bool = True,
    ) -> None:
        """Loft between a sequence of 3D closed rings of equal vertex count with guaranteed outward normals."""
        if len(rings) < 2:
            return
        n_rings = len(rings)
        n_seg = len(rings[0])
        centers = [
            (
                sum(p[0] for p in r) / n_seg,
                sum(p[1] for p in r) / n_seg,
                sum(p[2] for p in r) / n_seg,
            )
            for r in rings
        ]

        # Ensure consistent outward winding by checking first non-degenerate quad
        flip_wind = False
        for ri in range(n_rings - 1):
            p0 = rings[ri][0]
            p1 = rings[ri][1 % n_seg]
            q0 = rings[ri + 1][0]
            fn = _vcross(_vsub(p1, p0), _vsub(q0, p0))
            if _vlen(fn) > 1e-10:
                mid = _vmul(_vadd(p0, q0), 0.5)
                cmid = _vmul(_vadd(centers[ri], centers[ri + 1]), 0.5)
                if _vdot(fn, _vsub(mid, cmid)) < 0:
                    flip_wind = True
                break

        # Compute per-vertex smooth normals
        ring_v_idx: list[list[int]] = []
        ring_t_idx: list[list[int]] = []
        ring_n_idx: list[list[int]] = []

        for ri in range(n_rings):
            v_coord = ri / max(1, n_rings - 1)
            v_row, t_row, n_row = [], [], []
            for si in range(n_seg):
                p = rings[ri][si]
                v_row.append(self._add_v(p))
                t_row.append(self._add_vt((si / n_seg, v_coord)))
                if smooth:
                    # Estimate smooth normal from ring tangent and longitudinal tangent
                    p_prev = rings[ri][(si - 1) % n_seg]
                    p_next = rings[ri][(si + 1) % n_seg]
                    t_u = _vsub(p_next, p_prev)
                    r_lo = rings[max(0, ri - 1)][si]
                    r_hi = rings[min(n_rings - 1, ri + 1)][si]
                    t_v = _vsub(r_hi, r_lo)
                    n = _vcross(t_u, t_v)
                    if flip_wind:
                        n = _vmul(n, -1.0)
                    if _vlen(n) < 1e-9:
                        n = _vsub(p, centers[ri])
                    n_row.append(self._add_vn(n))
            ring_v_idx.append(v_row)
            ring_t_idx.append(t_row)
            ring_n_idx.append(n_row)

        for ri in range(n_rings - 1):
            for si in range(n_seg):
                sn = (si + 1) % n_seg
                p00 = rings[ri][si]
                p01 = rings[ri][sn]
                p11 = rings[ri + 1][sn]
                p10 = rings[ri + 1][si]
                if smooth:
                    a = (ring_v_idx[ri][si], ring_t_idx[ri][si], ring_n_idx[ri][si])
                    b = (ring_v_idx[ri][sn], ring_t_idx[ri][sn], ring_n_idx[ri][sn])
                    c = (ring_v_idx[ri + 1][sn], ring_t_idx[ri + 1][sn], ring_n_idx[ri + 1][sn])
                    d = (ring_v_idx[ri + 1][si], ring_t_idx[ri + 1][si], ring_n_idx[ri + 1][si])
                    if flip_wind:
                        self.add_tri(mat, a, c, b)
                        self.add_tri(mat, a, d, c)
                    else:
                        self.add_tri(mat, a, b, c)
                        self.add_tri(mat, a, c, d)
                else:
                    if flip_wind:
                        self.add_quad(mat, p01, p00, p10, p11)
                    else:
                        self.add_quad(mat, p00, p01, p11, p10)

        def add_cap(ring_i: int, out_dir_sign: float) -> None:
            ring = rings[ring_i]
            ctr = centers[ring_i]
            axis_v = _vsub(centers[min(n_rings - 1, ring_i + 1)], centers[max(0, ring_i - 1)])
            n_out = _vnorm(_vmul(axis_v, out_dir_sign))
            ci = self._add_v(ctr)
            ct = self._add_vt((0.5, 0.5))
            cn = self._add_vn(n_out)
            v_ring = [self._add_v(p) for p in ring]
            t_ring = [self._add_vt((0.5 + 0.5 * math.cos(2 * math.pi * i / n_seg), 0.5 + 0.5 * math.sin(2 * math.pi * i / n_seg))) for i in range(n_seg)]
            # Check winding of first cap triangle against n_out
            tri_n = _vcross(_vsub(ring[0], ctr), _vsub(ring[1 % n_seg], ctr))
            rev = _vdot(tri_n, n_out) < 0
            for si in range(n_seg):
                sn = (si + 1) % n_seg
                v0 = (ci, ct, cn)
                v1 = (v_ring[si], t_ring[si], cn)
                v2 = (v_ring[sn], t_ring[sn], cn)
                if rev:
                    self.add_tri(mat, v0, v2, v1)
                else:
                    self.add_tri(mat, v0, v1, v2)

        if cap_start:
            add_cap(0, -1.0)
        if cap_end:
            add_cap(n_rings - 1, +1.0)

    def add_cylinder(
        self,
        cx: float, cy: float, cz: float,
        r_bot: float, r_top: float, height: float,
        segs: int, mat: str,
        axis: str = "z",
        rx: float = 0.0, ry: float = 0.0, rz: float = 0.0,
        caps: bool = True,
    ) -> None:
        hh = height * 0.5
        rings: list[list[Vec3]] = []
        for z_local, rad in ((-hh, max(1e-4, r_bot)), (hh, max(1e-4, r_top))):
            ring = []
            for i in range(segs):
                a = 2.0 * math.pi * i / segs
                ca, sa = math.cos(a) * rad, math.sin(a) * rad
                if axis == "z":
                    p = (ca, sa, z_local)
                elif axis == "y":
                    p = (ca, z_local, sa)
                else:
                    p = (z_local, ca, sa)
                p = _vadd(_rot_xyz(p, rx, ry, rz), (cx, cy, cz))
                ring.append(p)
            rings.append(ring)
        self.add_loft(rings, mat, cap_start=caps and r_bot > 1e-4, cap_end=caps and r_top > 1e-4, smooth=True)

    def add_sphere(
        self,
        cx: float, cy: float, cz: float,
        rx_s: float, ry_s: float, rz_s: float,
        mat: str,
        u_segs: int = 12, v_segs: int = 8,
        rot: Vec3 = (0.0, 0.0, 0.0),
    ) -> None:
        rings: list[list[Vec3]] = []
        for vi in range(v_segs + 1):
            phi = -math.pi * 0.5 + math.pi * (vi / v_segs)
            # Slightly clamp poles to avoid degenerate zero-radius rings
            cphi = max(1e-4, math.cos(phi))
            sphi = math.sin(phi)
            ring = []
            for ui in range(u_segs):
                th = 2.0 * math.pi * ui / u_segs
                p = (rx_s * cphi * math.cos(th), ry_s * cphi * math.sin(th), rz_s * sphi)
                p = _vadd(_rot_xyz(p, rot[0], rot[1], rot[2]), (cx, cy, cz))
                ring.append(p)
            rings.append(ring)
        self.add_loft(rings, mat, cap_start=False, cap_end=False, smooth=True)

    def add_torus(
        self,
        cx: float, cy: float, cz: float,
        major_r: float, minor_r: float,
        segs_u: int, segs_v: int,
        mat: str,
        axis: str = "y",
        rot: Vec3 = (0.0, 0.0, 0.0),
    ) -> None:
        v_grid: list[list[int]] = []
        t_grid: list[list[int]] = []
        n_grid: list[list[int]] = []
        for ui in range(segs_u):
            u = 2.0 * math.pi * ui / segs_u
            cu, su = math.cos(u), math.sin(u)
            v_row, t_row, n_row = [], [], []
            for vi in range(segs_v):
                v = 2.0 * math.pi * vi / segs_v
                cv, sv = math.cos(v), math.sin(v)
                rr = major_r + minor_r * cv
                # Base torus lies in XY plane (axis='z')
                px, py, pz = rr * cu, rr * su, minor_r * sv
                nx, ny, nz = cv * cu, cv * su, sv
                if axis == "y":
                    px, py, pz = px, pz, py
                    nx, ny, nz = nx, nz, ny
                elif axis == "x":
                    px, py, pz = pz, py, px
                    nx, ny, nz = nz, ny, nx
                p = _vadd(_rot_xyz((px, py, pz), rot[0], rot[1], rot[2]), (cx, cy, cz))
                n = _rot_xyz((nx, ny, nz), rot[0], rot[1], rot[2])
                v_row.append(self._add_v(p))
                t_row.append(self._add_vt((ui / segs_u, vi / segs_v)))
                n_row.append(self._add_vn(n))
            v_grid.append(v_row)
            t_grid.append(t_row)
            n_grid.append(n_row)

        # Check winding orientation for axis swap
        flip = axis in ("x", "y")
        for ui in range(segs_u):
            un = (ui + 1) % segs_u
            for vi in range(segs_v):
                vn = (vi + 1) % segs_v
                a = (v_grid[ui][vi], t_grid[ui][vi], n_grid[ui][vi])
                b = (v_grid[un][vi], t_grid[un][vi], n_grid[un][vi])
                c = (v_grid[un][vn], t_grid[un][vn], n_grid[un][vn])
                d = (v_grid[ui][vn], t_grid[ui][vn], n_grid[ui][vn])
                if flip:
                    self.add_tri(mat, a, c, b)
                    self.add_tri(mat, a, d, c)
                else:
                    self.add_tri(mat, a, b, c)
                    self.add_tri(mat, a, c, d)

    def add_tube(
        self,
        pts: list[Vec3],
        radius: float | list[float],
        segs: int,
        mat: str,
        cap_start: bool = True,
        cap_end: bool = True,
    ) -> None:
        """Sweep a circular cross-section along a 3D polyline using twist-free parallel transport."""
        if len(pts) < 2:
            return
        radii = [radius] * len(pts) if isinstance(radius, (int, float)) else radius

        tangents: list[Vec3] = []
        for i in range(len(pts)):
            if i == 0:
                t = _vnorm(_vsub(pts[1], pts[0]))
            elif i == len(pts) - 1:
                t = _vnorm(_vsub(pts[-1], pts[-2]))
            else:
                t = _vnorm(_vadd(_vnorm(_vsub(pts[i], pts[i - 1])), _vnorm(_vsub(pts[i + 1], pts[i]))))
            tangents.append(t)

        # Initial frame
        t0 = tangents[0]
        ref = (0.0, 0.0, 1.0) if abs(t0[2]) < 0.9 else (1.0, 0.0, 0.0)
        n_vec = _vnorm(_vcross(t0, ref))
        b_vec = _vnorm(_vcross(t0, n_vec))

        rings: list[list[Vec3]] = []
        for i, p in enumerate(pts):
            if i > 0:
                t_prev = tangents[i - 1]
                t_curr = tangents[i]
                # Project previous normal onto plane perpendicular to t_curr
                proj = _vsub(n_vec, _vmul(t_curr, _vdot(n_vec, t_curr)))
                if _vlen(proj) > 1e-6:
                    n_vec = _vnorm(proj)
                else:
                    ref = (0.0, 0.0, 1.0) if abs(t_curr[2]) < 0.9 else (1.0, 0.0, 0.0)
                    n_vec = _vnorm(_vcross(t_curr, ref))
                b_vec = _vnorm(_vcross(t_curr, n_vec))
            r = max(1e-4, radii[i])
            ring = []
            for s in range(segs):
                a = 2.0 * math.pi * s / segs
                ca, sa = math.cos(a) * r, math.sin(a) * r
                q = (
                    p[0] + n_vec[0] * ca + b_vec[0] * sa,
                    p[1] + n_vec[1] * ca + b_vec[1] * sa,
                    p[2] + n_vec[2] * ca + b_vec[2] * sa,
                )
                ring.append(q)
            rings.append(ring)
        self.add_loft(rings, mat, cap_start=cap_start, cap_end=cap_end, smooth=True)

    def add_wheel(
        self,
        cx: float, cy: float, cz: float,
        radius: float, width: float,
        mat_tire: str = "rubber_black",
        mat_rim: str = "aluminum",
        mat_hub: str = "metal_dark",
        spokes: int = 5,
    ) -> None:
        """Detailed multi-spoke wheel assembly oriented around the Y axle."""
        rim_r = radius * 0.64
        minor_r = (radius - rim_r) * 0.55
        # Tire carcass (torus + inner cylinder tread wall)
        self.add_torus(cx, cy, cz, radius - minor_r, minor_r, 16, 8, mat_tire, axis="y")
        self.add_cylinder(cx, cy, cz, radius * 0.96, radius * 0.96, width * 0.62, 16, mat_tire, axis="y", caps=False)
        # Alloy rim barrel + central brake disc/hub
        self.add_cylinder(cx, cy, cz, rim_r, rim_r, width * 0.78, 14, mat_rim, axis="y", caps=False)
        self.add_cylinder(cx, cy, cz, rim_r * 0.88, rim_r * 0.88, width * 0.30, 12, mat_hub, axis="y", caps=True)
        self.add_cylinder(cx, cy, cz, rim_r * 0.28, rim_r * 0.28, width * 0.86, 10, mat_rim, axis="y", caps=True)
        # Spokes on both faces
        spoke_len = rim_r * 0.82
        spoke_w = max(0.014, radius * 0.09)
        for side in (-1.0, 1.0):
            sy = cy + side * width * 0.34
            for k in range(spokes):
                ang = k * (2.0 * math.pi / spokes)
                sx = cx + math.cos(ang) * (spoke_len * 0.5)
                sz = cz + math.sin(ang) * (spoke_len * 0.5)
                self.add_box(sx, sy, sz, spoke_len, width * 0.14, spoke_w, mat_rim, ry=-ang)

    def bounds(self) -> tuple[Vec3, Vec3]:
        if not self.verts:
            return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        xs = [v[0] for v in self.verts]
        ys = [v[1] for v in self.verts]
        zs = [v[2] for v in self.verts]
        return ((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs)))

    def translate(self, dx: float, dy: float, dz: float) -> None:
        self.verts = [(x + dx, y + dy, z + dz) for (x, y, z) in self.verts]
        for j in self.joints:
            j.pivot = (j.pivot[0] + dx, j.pivot[1] + dy, j.pivot[2] + dz)

    def scale_nonuniform(self, sx: float, sy: float, sz: float) -> None:
        self.verts = [(x * sx, y * sy, z * sz) for (x, y, z) in self.verts]
        for j in self.joints:
            j.pivot = (j.pivot[0] * sx, j.pivot[1] * sy, j.pivot[2] * sz)

    def triangle_count(self) -> int:
        return sum(len(tris) for tris in self.groups.values())

    def export_obj_mtl(self, obj_path: Path, mtl_path: Path | None = None) -> None:
        obj_path.parent.mkdir(parents=True, exist_ok=True)
        used_mats: set[str] = set()
        lines: list[str] = [f"# DeccanHeights_Sim v4 Modular Asset: {self.asset_id}"]
        if mtl_path is not None:
            lines.append(f"mtllib {mtl_path.name}")
        lines.append(f"o {self.asset_id}")
        for x, y, z in self.verts:
            lines.append(f"v {x:.5f} {y:.5f} {z:.5f}")
        for u, v in self.uvs:
            lines.append(f"vt {u:.5f} {v:.5f}")
        for nx, ny, nz in self.norms:
            lines.append(f"vn {nx:.5f} {ny:.5f} {nz:.5f}")

        for gname, tris in self.groups.items():
            if not tris:
                continue
            lines.append(f"g {gname}")
            # Group by material inside each OBJ group for clean state changes
            by_mat: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]]] = {}
            for mat, a, b, c in tris:
                used_mats.add(mat)
                by_mat.setdefault(mat, []).append((a, b, c))
            for mat, mtris in by_mat.items():
                if mtl_path is not None:
                    lines.append(f"usemtl {mat}")
                for (v0, t0, n0), (v1, t1, n1), (v2, t2, n2) in mtris:
                    lines.append(f"f {v0}/{t0}/{n0} {v1}/{t1}/{n1} {v2}/{t2}/{n2}")

        obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        if mtl_path is not None:
            mlines: list[str] = [f"# Material library for {self.asset_id}"]
            for mname in sorted(used_mats):
                mdef = self.custom_materials.get(mname) or BASE_MATERIALS.get(mname) or BASE_MATERIALS["plastic_grey"]
                mlines.append(f"\nnewmtl {mname}")
                mlines.append(f"Ka {mdef.kd[0]*0.25:.4f} {mdef.kd[1]*0.25:.4f} {mdef.kd[2]*0.25:.4f}")
                mlines.append(f"Kd {mdef.kd[0]:.4f} {mdef.kd[1]:.4f} {mdef.kd[2]:.4f}")
                mlines.append(f"Ks {mdef.ks[0]:.4f} {mdef.ks[1]:.4f} {mdef.ks[2]:.4f}")
                mlines.append(f"Ns {mdef.ns:.2f}")
                mlines.append(f"d {mdef.d:.4f}")
                if any(v > 0 for v in mdef.ke):
                    mlines.append(f"Ke {mdef.ke[0]:.4f} {mdef.ke[1]:.4f} {mdef.ke[2]:.4f}")
                mlines.append("illum 2")
                if mdef.map_kd:
                    mlines.append(f"map_Kd {mdef.map_kd}")
            mtl_path.write_text("\n".join(mlines) + "\n", encoding="utf-8")


def _box_inertia(mass: float, dx: float, dy: float, dz: float) -> tuple[float, float, float]:
    m = max(0.1, mass)
    ixx = max(1e-4, m * (dy * dy + dz * dz) / 12.0)
    iyy = max(1e-4, m * (dx * dx + dz * dz) / 12.0)
    izz = max(1e-4, m * (dx * dx + dy * dy) / 12.0)
    return (ixx, iyy, izz)


def write_model_sdf(
    sdf_path: Path,
    asset_id: str,
    dims: tuple[float, float, float],
    mass_kg: float,
    friction: float,
    movable_parts: list[str],
    joints: list[JointSpec],
) -> None:
    """Write valid Gazebo Harmonic SDF 1.9 model file with inertial, friction, and articulated joints."""
    dx, dy, dz = dims
    has_joints = len(movable_parts) > 0
    is_static = (mass_kg <= 0.0) and not has_joints
    base_mass = max(1.0, mass_kg) if mass_kg > 0 else 50.0
    ixx, iyy, izz = _box_inertia(base_mass, dx, dy, dz)

    lines: list[str] = [
        '<?xml version="1.0" ?>',
        '<sdf version="1.9">',
        f'  <model name="{xml_escape(asset_id)}">',
        f'    <static>{"true" if is_static else "false"}</static>',
        '    <link name="base_link">',
    ]
    if mass_kg <= 0.0 and has_joints:
        lines.append("      <kinematic>true</kinematic>")
    lines.extend([
        "      <inertial>",
        f"        <pose>0 0 {dz*0.5:.4f} 0 0 0</pose>",
        f"        <mass>{base_mass:.3f}</mass>",
        "        <inertia>",
        f"          <ixx>{ixx:.5f}</ixx><ixy>0</ixy><ixz>0</ixz>",
        f"          <iyy>{iyy:.5f}</iyy><iyz>0</iyz>",
        f"          <izz>{izz:.5f}</izz>",
        "        </inertia>",
        "      </inertial>",
        '      <visual name="base_visual">',
        "        <geometry>",
        "          <mesh>",
        "            <uri>visual.obj</uri>",
    ])
    if has_joints:
        lines.extend([
            "            <submesh>",
            "              <name>base_body</name>",
            "              <center>false</center>",
            "            </submesh>",
        ])
    lines.extend([
        "          </mesh>",
        "        </geometry>",
        "      </visual>",
        '      <collision name="base_collision">',
        "        <geometry>",
        "          <mesh>",
        "            <uri>collision.obj</uri>",
        "          </mesh>",
        "        </geometry>",
        "        <surface>",
        "          <friction>",
        "            <ode>",
        f"              <mu>{friction:.3f}</mu>",
        f"              <mu2>{friction:.3f}</mu2>",
        "            </ode>",
        "          </friction>",
        "        </surface>",
        "      </collision>",
        "    </link>",
    ])

    joint_by_part = {j.child_group: j for j in joints}
    for part in movable_parts:
        j = joint_by_part.get(part)
        if j is None:
            j = JointSpec(
                name=f"{part}_joint",
                joint_type="revolute",
                parent_link="base_link",
                child_group=part,
                pivot=(0.0, 0.0, dz * 0.5),
                axis=(0.0, 0.0, 1.0),
                lower=-1.57,
                upper=1.57,
            )
        part_mass = max(1.0, base_mass * 0.06)
        pixx, piyy, pizz = _box_inertia(part_mass, max(0.15, dx * 0.25), max(0.15, dy * 0.25), max(0.15, dz * 0.25))
        link_name = f"{part}_link"
        lines.extend([
            f'    <link name="{xml_escape(link_name)}">',
            "      <inertial>",
            f"        <pose>{j.pivot[0]:.4f} {j.pivot[1]:.4f} {j.pivot[2]:.4f} 0 0 0</pose>",
            f"        <mass>{part_mass:.3f}</mass>",
            "        <inertia>",
            f"          <ixx>{pixx:.5f}</ixx><ixy>0</ixy><ixz>0</ixz>",
            f"          <iyy>{piyy:.5f}</iyy><iyz>0</iyz>",
            f"          <izz>{pizz:.5f}</izz>",
            "        </inertia>",
            "      </inertial>",
            f'      <visual name="{xml_escape(part)}_visual">',
            "        <geometry>",
            "          <mesh>",
            "            <uri>visual.obj</uri>",
            "            <submesh>",
            f"              <name>{xml_escape(part)}</name>",
            "              <center>false</center>",
            "            </submesh>",
            "          </mesh>",
            "        </geometry>",
            "      </visual>",
            "    </link>",
            f'    <joint name="{xml_escape(j.name)}" type="{j.joint_type}">',
            f'      <pose relative_to="base_link">{j.pivot[0]:.4f} {j.pivot[1]:.4f} {j.pivot[2]:.4f} 0 0 0</pose>',
            f"      <parent>{xml_escape(j.parent_link)}</parent>",
            f"      <child>{xml_escape(link_name)}</child>",
            "      <axis>",
            f"        <xyz>{j.axis[0]:.4f} {j.axis[1]:.4f} {j.axis[2]:.4f}</xyz>",
            "        <limit>",
            f"          <lower>{j.lower:.4f}</lower>",
            f"          <upper>{j.upper:.4f}</upper>",
            f"          <effort>{j.effort:.1f}</effort>",
            f"          <velocity>{j.velocity:.2f}</velocity>",
            "        </limit>",
            "      </axis>",
            "    </joint>",
        ])

    lines.extend([
        "  </model>",
        "</sdf>",
    ])
    sdf_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# 4. CATEGORY 1: ARCHITECTURE BUILDERS (7 ASSETS)
# =============================================================================
def build_corridor_segment_f12(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Enclosed 1.8m clear-width Indian Floor 12 residential hallway with vitrified floor & LED downlights."""
    L, clear_w, H = 3.00, 1.80, 2.90
    wall_t = 0.05  # Total outer width = 1.90m (within 5.6% of 1.80m dims_m while keeping 1.80m clear interior!)
    floor_h = 0.04
    ceil_h = 0.14
    y_in = clear_w * 0.5

    # Vitrified floor slab + visual grout tile grooves
    mb.add_box(0.0, 0.0, floor_h * 0.5, L, clear_w + 2 * wall_t, floor_h, "vitrified_floor", uv_scale=1.6)
    cb.add_box(0.0, 0.0, floor_h * 0.5, L, clear_w + 2 * wall_t, floor_h, "vitrified_floor")
    for gx in (-1.2, -0.6, 0.0, 0.6, 1.2):
        mb.add_box(gx, 0.0, floor_h + 0.001, 0.006, clear_w, 0.002, "concrete_raw")
    for gy in (-0.6, 0.0, 0.6):
        mb.add_box(0.0, gy, floor_h + 0.001, L, 0.006, 0.002, "concrete_raw")

    # Left and right hallway walls + dark granite skirting + decorative dado rail
    for s in (-1.0, 1.0):
        yw = s * (y_in + wall_t * 0.5)
        mb.add_box(0.0, yw, H * 0.5, L, wall_t, H, "corridor_wall", uv_scale=0.5)
        cb.add_box(0.0, yw, H * 0.5, L, wall_t, H, "corridor_wall")
        # Skirting board
        mb.add_box(0.0, s * (y_in - 0.008), floor_h + 0.055, L, 0.016, 0.11, "skirting_granite")
        # Subtle wooden/ivory dado molding strip at waist height
        mb.add_box(0.0, s * (y_in - 0.006), 1.05, L, 0.012, 0.035, "teak_wood")

    # Recessed gypsum false ceiling with perimeter LED cove & 3 circular LED downlights
    mb.add_box(0.0, 0.0, H - 0.03, L, clear_w + 2 * wall_t, 0.06, "ceiling_white")
    cb.add_box(0.0, 0.0, H - 0.06, L, clear_w + 2 * wall_t, 0.12, "ceiling_white")
    for s in (-1.0, 1.0):
        mb.add_box(0.0, s * (y_in - 0.14), H - ceil_h * 0.5, L, 0.28, ceil_h, "ceiling_white")
        mb.add_box(0.0, s * (y_in - 0.285), H - 0.08, L, 0.012, 0.018, "led_warm")

    for lx in (-0.95, 0.0, 0.95):
        mb.add_cylinder(lx, 0.0, H - 0.065, 0.075, 0.075, 0.014, 12, "aluminum", axis="z")
        mb.add_cylinder(lx, 0.0, H - 0.072, 0.058, 0.058, 0.008, 12, "led_cool", axis="z")
    # Small brass fire sprinkler drop in ceiling center
    mb.add_cylinder(0.48, 0.0, H - 0.08, 0.016, 0.012, 0.035, 8, "brass", axis="z")


def build_flat_door_with_grill(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Teak paneled apartment door + separate outward-swinging black MS steel safety grill."""
    D, W, H = 0.18, 1.05, 2.15
    frame_w = 0.065
    # Static frame + inner teak door leaf
    mb.add_box(0.0, 0.0, 0.012, D, W, 0.024, "granite_dark")  # Marble threshold sill
    mb.add_box(0.0, -W * 0.5 + frame_w * 0.5, H * 0.5, D, frame_w, H, "wood_dark")
    mb.add_box(0.0, +W * 0.5 - frame_w * 0.5, H * 0.5, D, frame_w, H, "wood_dark")
    mb.add_box(0.0, 0.0, H - frame_w * 0.5, D, W, frame_w, "wood_dark")

    # Main teak wood door leaf recessed at x=-0.04
    leaf_w = W - 2 * frame_w
    leaf_h = H - frame_w - 0.024
    mb.add_box(-0.045, 0.0, 0.024 + leaf_h * 0.5, 0.042, leaf_w, leaf_h, "teak_wood")
    # 3 raised decorative carved wood panels
    for pz, ph in ((0.42, 0.48), (1.08, 0.52), (1.72, 0.44)):
        mb.add_box(-0.020, 0.0, pz, 0.012, leaf_w - 0.18, ph, "wood_dark")
        mb.add_box(-0.015, 0.0, pz, 0.008, leaf_w - 0.24, ph - 0.06, "teak_wood")
    # Brass lever handle, lock escutcheon, peephole & flat nameplate
    mb.add_box(-0.018, -0.34, 1.00, 0.012, 0.045, 0.18, "brass")
    mb.add_box(+0.006, -0.31, 1.02, 0.040, 0.12, 0.022, "brass")
    mb.add_cylinder(-0.020, 0.0, 1.54, 0.014, 0.014, 0.016, 10, "brass", axis="x")
    mb.add_box(-0.018, 0.0, 1.72, 0.010, 0.22, 0.08, "brass")

    # Hinged outward-swinging black powder-coated MS safety grill (front face x = +0.065)
    gx = 0.068
    gw = leaf_w - 0.01
    gh = leaf_h - 0.02
    z0, z1 = 0.032, 0.032 + gh
    bar = 0.024
    with mb.group("grill_door_leaf"):
        # Outer square tube frame
        mb.add_box(gx, -gw * 0.5 + bar * 0.5, (z0 + z1) * 0.5, bar, bar, gh, "black_iron")
        mb.add_box(gx, +gw * 0.5 - bar * 0.5, (z0 + z1) * 0.5, bar, bar, gh, "black_iron")
        mb.add_box(gx, 0.0, z0 + bar * 0.5, bar, gw, bar, "black_iron")
        mb.add_box(gx, 0.0, z1 - bar * 0.5, bar, gw, bar, "black_iron")
        # 5 vertical square steel grill rods
        for i in range(5):
            yy = -gw * 0.36 + i * (gw * 0.72 / 4.0)
            mb.add_box(gx, yy, (z0 + z1) * 0.5, 0.014, 0.014, gh - bar, "black_iron")
        # 5 horizontal crossbars
        for hz in (0.38, 0.74, 1.10, 1.46, 1.80):
            mb.add_box(gx, 0.0, hz, 0.016, gw - bar, 0.016, "black_iron")
        # Decorative diagonal diamond center mesh bars
        for dz_c in (0.92, 1.28):
            mb.add_box(gx, 0.0, dz_c, 0.012, 0.30, 0.012, "black_iron", rx=0.785)
            mb.add_box(gx, 0.0, dz_c, 0.012, 0.30, 0.012, "black_iron", rx=-0.785)
        # Stainless steel vertical pull handle + latch lock box + 3 hinge knuckles
        mb.add_box(gx + 0.018, -gw * 0.42, 1.02, 0.024, 0.020, 0.22, "steel_brushed")
        mb.add_box(gx, -gw * 0.42, 0.96, 0.028, 0.08, 0.14, "black_iron")
        for h_z in (0.28, 1.06, 1.85):
            mb.add_cylinder(gx + 0.010, +gw * 0.5, h_z, 0.012, 0.012, 0.07, 8, "steel_brushed", axis="z")

    mb.add_joint(JointSpec(
        name="grill_door_leaf_joint",
        joint_type="revolute",
        parent_link="base_link",
        child_group="grill_door_leaf",
        pivot=(gx + 0.01, +gw * 0.5, H * 0.5),
        axis=(0.0, 0.0, 1.0),
        lower=0.0,
        upper=1.92,
    ))
    cb.add_box(0.0, 0.0, H * 0.5, D, W, H, "black_iron")


def build_service_lift_module(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Working Service Lift with shaft frame, mirror cabin, chequered floor, 2cm sill & clean sliding doors."""
    L, W, H = 2.20, 1.80, 2.55
    panel_tex = _gen_lift_panel_texture(asset_dir / "lift_panel.png")
    cop_mat = mb.register_material(MaterialDef("lift_cop_mat", (0.95, 0.95, 0.95), (0.4, 0.4, 0.4), 90.0, map_kd=panel_tex.name))

    # --- Static shaft surround & landing architrave at front (+X = +1.10) — zero coplanar overlap! ---
    # Left & right brushed steel jambs (z = 0.00..2.13, y = ±0.58..±0.90)
    mb.add_box(+1.02, -0.74, 1.065, 0.16, 0.32, 2.13, "steel_brushed")
    mb.add_box(+1.02, +0.74, 1.065, 0.16, 0.32, 2.13, "steel_brushed")
    # Landing header lintel sitting cleanly above jambs (z = 2.13..2.49, y = -0.90..+0.90)
    mb.add_box(+1.02, 0.0, 2.31, 0.16, W, 0.36, "steel_brushed")
    # Recessed black doorway reveal frame trim around the 1.16m x 2.11m opening
    mb.add_box(+1.095, -0.575, 1.065, 0.014, 0.014, 2.11, "metal_dark")
    mb.add_box(+1.095, +0.575, 1.065, 0.014, 0.014, 2.11, "metal_dark")
    mb.add_box(+1.095, 0.0, 2.125, 0.014, 1.16, 0.016, "metal_dark")

    # 2cm grooved stainless metal sill threshold strip (`metal_sill_gap_2cm`, z = 0.00..0.020)
    mb.add_box(+1.02, 0.0, 0.010, 0.16, 1.16, 0.020, "steel_chequered")
    mb.add_box(+0.96, 0.0, 0.008, 0.018, 1.14, 0.016, "metal_dark")

    # Digital LED floor indicator above landing door + hall call button box on right jamb
    mb.add_box(+1.104, 0.0, 2.31, 0.018, 0.34, 0.16, "metal_dark")
    mb.add_quad_decal(+1.114, 0.0, 2.31, 0.30, 0.13, cop_mat, facing="+x")
    mb.add_box(+1.104, -0.74, 1.12, 0.018, 0.12, 0.24, "steel_brushed")
    mb.add_cylinder(+1.115, -0.74, 1.16, 0.018, 0.018, 0.010, 10, "led_warm", axis="x")
    mb.add_cylinder(+1.115, -0.74, 1.08, 0.018, 0.018, 0.010, 10, "led_cool", axis="x")

    # Outer shaft rear corner columns, steel guide rails, and top structural frame (clean modular segments)
    for s in (-1.0, 1.0):
        mb.add_box(-1.05, s * 0.85, 1.245, 0.10, 0.10, 2.49, "concrete_raw")
        mb.add_box(-0.04, s * 0.87, 1.245, 0.06, 0.06, 2.49, "metal_dark")
        # Side shaft horizontal tie beams (top & bottom, leaving cabin cleanly visible & unobstructed)
        mb.add_box(-0.04, s * 0.86, 0.03, 1.92, 0.08, 0.06, "metal_dark")
        mb.add_box(-0.04, s * 0.86, 2.46, 1.92, 0.08, 0.06, "metal_dark")
    # Subdivided rear shaft concrete wall (3 vertical x 2 horizontal panels, z = 0.00..2.49)
    for ry in (-0.56, 0.0, +0.56):
        for rz in (0.62, 1.86):
            mb.add_box(-1.07, ry, rz, 0.056, 0.54, 1.22, "concrete_raw")
    # Subdivided top concrete shaft roof slab (z = 2.49..2.55)
    for rx in (-0.55, +0.55):
        for ry in (-0.45, +0.45):
            mb.add_box(rx, ry, 2.52, 1.09, 0.89, 0.06, "concrete_raw")

    # --- Landing sliding doors (center-parting at x = +1.02, strictly inside opening y = -0.57..+0.57, z = 0.022..2.118) ---
    door_w, door_h = 0.564, 2.094
    for gname, sy in (("landing_door_l", +0.285), ("landing_door_r", -0.285)):
        with mb.group(gname):
            # Split into upper & lower brushed stainless panels for crisp reflections & zero depth-sort issues
            mb.add_box(+1.02, sy, 0.545, 0.038, door_w, 1.04, "steel_brushed")
            mb.add_box(+1.02, sy, 1.592, 0.038, door_w, 1.04, "steel_brushed")
            # Vertical rubber safety edge bumper meeting cleanly at center seam y = ±0.003
            edge_y = sy + (-door_w * 0.5 + 0.008 if sy > 0 else door_w * 0.5 - 0.008)
            mb.add_box(+1.02, edge_y, 1.069, 0.044, 0.014, door_h, "rubber_black")
            # Narrow vertical tinted vision glass window + brushed frame
            mb.add_box(+1.02, sy, 1.48, 0.044, 0.10, 0.48, "metal_dark")
            mb.add_box(+1.02, sy, 1.48, 0.048, 0.08, 0.44, "glass_tinted")

    # --- Movable cabin group (interior car: x = -1.00..+0.88, y = -0.80..+0.80, z = 0.00..2.44) ---
    with mb.group("cabin"):
        # Chequered stainless steel floor plate (subdivided 2x2)
        for fx in (-0.52, +0.40):
            for fy in (-0.40, +0.40):
                mb.add_box(fx, fy, 0.015, 0.91, 0.79, 0.030, "steel_chequered", uv_scale=1.5)
        # Side brushed steel walls (3 vertical Otis/Kone modular panels per side) + plywood bumper guard + handrail
        for s in (-1.0, 1.0):
            for px in (-0.66, -0.06, +0.54):
                mb.add_box(px, s * 0.79, 1.22, 0.59, 0.036, 2.38, "steel_brushed")
            mb.add_box(-0.06, s * 0.764, 0.50, 1.76, 0.014, 0.86, "plywood")
            mb.add_cylinder(-0.06, s * 0.71, 0.96, 0.018, 0.018, 1.62, 10, "chrome", axis="x")
        # Rear cabin wall (3 vertical panels) + full-width reflective mirror panel (`mirror_reflection` trap!)
        for py in (-0.52, 0.0, +0.52):
            mb.add_box(-0.98, py, 1.22, 0.036, 0.51, 2.38, "steel_brushed")
        mb.add_box(-0.955, 0.0, 1.56, 0.012, 1.42, 1.16, "mirror_glass")
        mb.add_cylinder(-0.89, 0.0, 0.96, 0.018, 0.018, 1.42, 10, "chrome", axis="y")
        # Front cabin return jambs (z = 0.03..2.13) + cabin front transom (z = 2.13..2.41) — zero overlap!
        mb.add_box(+0.86, -0.69, 1.08, 0.036, 0.24, 2.10, "steel_brushed")
        mb.add_box(+0.86, +0.69, 1.08, 0.036, 0.24, 2.10, "steel_brushed")
        mb.add_box(+0.86, 0.0, 2.27, 0.036, 1.60, 0.28, "steel_brushed")
        # Cabin ceiling (2x2 subdivided) + bright LED ceiling diffuser panels
        for cx in (-0.52, +0.40):
            for cy in (-0.40, +0.40):
                mb.add_box(cx, cy, 2.425, 0.91, 0.79, 0.04, "steel_brushed")
        for gx in (-0.48, +0.32):
            mb.add_box(gx, 0.0, 2.398, 0.60, 1.16, 0.014, "led_cool")
        # Interior Car Operating Panel (COP) on right inner wall
        mb.add_box(+0.54, -0.76, 1.24, 0.24, 0.022, 0.64, "steel_brushed")
        mb.add_quad_decal(+0.54, -0.747, 1.24, 0.20, 0.56, cop_mat, facing="+y")

    # --- Inner cabin sliding doors (at x = +0.92, strictly separated from landing doors & cabin jambs!) ---
    for gname, sy in (("cabin_door_l", +0.285), ("cabin_door_r", -0.285)):
        with mb.group(gname):
            mb.add_box(+0.92, sy, 0.550, 0.032, door_w, 1.03, "steel_brushed")
            mb.add_box(+0.92, sy, 1.592, 0.032, door_w, 1.03, "steel_brushed")
            edge_y = sy + (-door_w * 0.5 + 0.008 if sy > 0 else door_w * 0.5 - 0.008)
            mb.add_box(+0.92, edge_y, 1.071, 0.036, 0.012, door_h - 0.01, "rubber_black")

    # Articulated prismatic joints
    mb.add_joint(JointSpec("cabin_joint", "prismatic", "base_link", "cabin", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, 36.0, 8000.0, 1.6))
    mb.add_joint(JointSpec("cabin_door_l_joint", "prismatic", "cabin_link", "cabin_door_l", (+0.92, +0.285, 1.07), (0.0, 1.0, 0.0), 0.0, 0.52, 120.0, 0.5))
    mb.add_joint(JointSpec("cabin_door_r_joint", "prismatic", "cabin_link", "cabin_door_r", (+0.92, -0.285, 1.07), (0.0, -1.0, 0.0), 0.0, 0.52, 120.0, 0.5))
    mb.add_joint(JointSpec("landing_door_l_joint", "prismatic", "base_link", "landing_door_l", (+1.02, +0.285, 1.07), (0.0, 1.0, 0.0), 0.0, 0.52, 120.0, 0.5))
    mb.add_joint(JointSpec("landing_door_r_joint", "prismatic", "base_link", "landing_door_r", (+1.02, -0.285, 1.07), (0.0, -1.0, 0.0), 0.0, 0.52, 120.0, 0.5))

    # Navigable hollow collision (floor, rear wall, side walls, top — front open so robot enters lift!)
    cb.add_box(-0.04, 0.0, 0.015, 2.12, 1.76, 0.03, "steel_chequered")
    cb.add_box(-1.05, 0.0, H * 0.5, 0.10, W, H, "concrete_raw")
    cb.add_box(-0.04, -0.86, H * 0.5, 2.12, 0.08, H, "steel_brushed")
    cb.add_box(-0.04, +0.86, H * 0.5, 2.12, 0.08, H, "steel_brushed")
    cb.add_box(0.0, 0.0, H - 0.06, L, W, 0.12, "concrete_raw")


def build_basement_bay_8x8(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Enclosed 8x8m Cellar B1 parking bay with pipes, GI ducts, twin LEDs, and striped RCC pillar."""
    L, W, H = 8.0, 8.0, 3.40
    sign_tex = _gen_pillar_sign_texture(asset_dir / "pillar_sign.png")
    sign_mat = mb.register_material(MaterialDef("pillar_sign_mat", (0.95, 0.95, 0.95), (0.3, 0.3, 0.3), 64.0, map_kd=sign_tex.name))

    # VDF concrete floor slab
    mb.add_box(0.0, 0.0, 0.02, L, W, 0.04, "vdf_concrete", uv_scale=0.5)
    cb.add_box(0.0, 0.0, 0.02, L, W, 0.04, "vdf_concrete")

    # Painted parking bay stripes (2 bays on y = -3.8..+1.4, drive aisle on y = +1.4..+4.0)
    for bx in (-3.2, -0.2, 2.8):
        mb.add_box(bx, -1.25, 0.042, 0.10, 5.0, 0.004, "white_paint")
    mb.add_box(-0.2, -3.70, 0.042, 6.1, 0.10, 0.004, "white_paint")
    mb.add_box(0.0, +1.55, 0.042, 7.6, 0.10, 0.004, "hazard_yellow")

    # Rubber yellow-black wheel stoppers in both bays
    for bay_x in (-1.7, 1.3):
        for seg in range(5):
            sx = bay_x - 0.72 + seg * 0.36
            mat = "hazard_yellow" if seg % 2 == 0 else "rubber_black"
            mb.add_box(sx, -3.05, 0.09, 0.35, 0.16, 0.10, mat)
        cb.add_box(bay_x, -3.05, 0.09, 1.80, 0.16, 0.10, "rubber_black")

    # Concrete ceiling slab + perimeter drop beams
    mb.add_box(0.0, 0.0, H - 0.07, L, W, 0.14, "concrete_raw", uv_scale=0.3)
    cb.add_box(0.0, 0.0, H - 0.07, L, W, 0.14, "concrete_raw")
    for sy in (-3.80, 3.80):
        mb.add_box(0.0, sy, H - 0.28, L, 0.40, 0.30, "concrete_raw")
    for sx in (-3.80, 3.80):
        mb.add_box(sx, 0.0, H - 0.28, 0.40, W - 0.8, 0.30, "concrete_raw")

    # Overhead fire-sprinkler red pipes (main + 2 branch runs + sprinkler drops)
    mb.add_cylinder(0.0, +2.40, 2.92, 0.055, 0.055, L, 10, "pipe_fire_red", axis="x")
    for bx in (-2.0, +2.0):
        mb.add_cylinder(bx, 0.0, 2.86, 0.030, 0.030, 6.8, 8, "pipe_fire_red", axis="y")
        for sy in (-2.0, 0.0, +2.0):
            mb.add_cylinder(bx, sy, 2.78, 0.015, 0.015, 0.12, 8, "brass", axis="z")

    # Overhead grey PVC sewage pipe with mounting collars
    mb.add_cylinder(0.0, -2.55, 2.88, 0.085, 0.085, L, 10, "pipe_pvc_grey", axis="x")
    for cx in (-3.0, -1.0, 1.0, 3.0):
        mb.add_cylinder(cx, -2.55, 2.88, 0.105, 0.105, 0.08, 10, "metal_dark", axis="x")
        mb.add_cylinder(cx, -2.55, 3.12, 0.012, 0.012, 0.40, 6, "metal_dark", axis="z")

    # Rectangular GI HVAC ventilation duct with flanged joints
    mb.add_box(0.0, +0.40, 2.88, L, 0.56, 0.32, "gi_duct", uv_scale=0.5)
    for fx in (-2.6, 0.0, +2.6):
        mb.add_box(fx, +0.40, 2.88, 0.04, 0.62, 0.38, "aluminum")

    # 2 hanging twin LED tube-light fixtures (dim 150-lux cellar lighting!)
    for lx, ly in ((-1.6, +2.65), (+1.8, -0.85)):
        mb.add_box(lx, ly, 2.72, 1.24, 0.16, 0.04, "white_paint")
        mb.add_cylinder(lx, ly - 0.04, 2.685, 0.016, 0.016, 1.20, 8, "led_cool", axis="x")
        mb.add_cylinder(lx, ly + 0.04, 2.685, 0.016, 0.016, 1.20, 8, "led_cool", axis="x")
        for rx in (-0.48, +0.48):
            mb.add_cylinder(lx + rx, ly, 3.00, 0.008, 0.008, 0.56, 6, "metal_dark", axis="z")

    # Corner structural RCC pillar with yellow-black rubber corner guards & B1-A4 signage plaque
    px, py, pw = -3.45, -3.45, 0.62
    mb.add_box(px, py, 1.68, pw, pw, 3.28, "concrete_raw")
    cb.add_box(px, py, 1.68, pw + 0.04, pw + 0.04, 3.28, "concrete_raw")
    # Yellow-black rubber corner guards on all 4 vertical corners
    for cx_s in (-1.0, 1.0):
        for cy_s in (-1.0, 1.0):
            for k in range(6):
                gz = 0.22 + k * 0.18
                gmat = "hazard_yellow" if k % 2 == 0 else "rubber_black"
                mb.add_box(px + cx_s * (pw * 0.5 + 0.005), py + cy_s * (pw * 0.5 + 0.005), gz, 0.08, 0.08, 0.175, gmat)
    # High-contrast B1-A4 signage plaques on visible +X and +Y pillar faces
    mb.add_quad_decal(px + pw * 0.5 + 0.008, py, 1.72, 0.52, 0.52, sign_mat, facing="+x")
    mb.add_quad_decal(px, py + pw * 0.5 + 0.008, 1.72, 0.52, 0.52, sign_mat, facing="+y")


def build_ramp_tunnel_1_to_10(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """1:10 sloped grooved concrete basement ramp (18x6x3.8m) with portal roof, drain grate, clearance bar & mirror."""
    L, W, H = 18.0, 6.0, 3.80
    road_w = 5.40
    wall_t = 0.30
    # 1:10 rise over 18.0m = 1.80m (z_low=0.05 at x=-9.0, z_high=1.85 at x=+9.0)
    z_lo, z_hi = 0.05, 1.85

    # Sloped ramp slab (extruded trapezoidal side profile along Y!)
    ramp_poly = [(-9.0, 0.0), (9.0, 0.0), (9.0, z_hi), (-9.0, z_lo)]
    mb.add_prism(ramp_poly, -road_w * 0.5, road_w * 0.5, "ramp_concrete", axis="y", uv_scale=0.5)
    cb.add_prism(ramp_poly, -road_w * 0.5, road_w * 0.5, "ramp_concrete", axis="y")

    # Anti-skid raised concrete chevron grooves + yellow centerline dashes along slope
    slope_ang = math.atan2(z_hi - z_lo, L)  # ~0.0997 rad (1:10)
    for i in range(28):
        rx = -7.8 + i * 0.58
        rz = z_lo + (rx + 9.0) * 0.10 + 0.012
        # Left & right V-groove concrete ribs
        mb.add_box(rx, -1.25, rz, 0.06, 2.35, 0.018, "concrete_raw", ry=-slope_ang, rz=0.14)
        mb.add_box(rx, +1.25, rz, 0.06, 2.35, 0.018, "concrete_raw", ry=-slope_ang, rz=-0.14)
    for i in range(10):
        dx = -7.2 + i * 1.65
        dz = z_lo + (dx + 9.0) * 0.10 + 0.008
        mb.add_box(dx, 0.0, dz, 0.90, 0.12, 0.008, "hazard_yellow", ry=-slope_ang)

    # Bottom metal rainwater drainage trench grate at x=-8.55 (`rainwater_grate` trap!)
    mb.add_box(-8.55, 0.0, 0.075, 0.52, road_w, 0.05, "metal_dark")
    for k in range(16):
        gx = -8.78 + k * 0.030
        mb.add_box(gx, 0.0, 0.105, 0.014, road_w - 0.06, 0.018, "steel_brushed")

    # Side retaining walls rising cleanly to 3.80m on lower tunnel half & 2.95m on upper open ramp
    wall_poly = [(-9.0, 0.0), (9.0, 0.0), (9.0, 2.95), (0.0, 3.80), (-9.0, 3.80)]
    for s in (-1.0, 1.0):
        y0 = s * (road_w * 0.5)
        y1 = s * (W * 0.5)
        mb.add_prism(wall_poly, min(y0, y1), max(y0, y1), "concrete_raw", axis="y", uv_scale=0.35)
        cb.add_prism(wall_poly, min(y0, y1), max(y0, y1), "concrete_raw", axis="y")
        # Yellow safety curb bumper strip along inside lower wall
        curb_poly = [(-9.0, z_lo), (9.0, z_hi), (9.0, z_hi + 0.24), (-9.0, z_lo + 0.24)]
        cy0 = s * (road_w * 0.5 - 0.04)
        mb.add_prism(curb_poly, min(y0, cy0), max(y0, cy0), "hazard_yellow", axis="y")

    # Overhead concrete tunnel portal roof covering lower half (x = -9.0..0.0, z = 3.52..3.80)
    mb.add_box(-4.5, 0.0, 3.66, 9.0, W, 0.28, "concrete_raw", uv_scale=0.25)
    cb.add_box(-4.5, 0.0, 3.66, 9.0, W, 0.28, "concrete_raw")
    # Portal header yellow/black warning beam + 3 dim tunnel LED strips underneath
    for k in range(10):
        by = -2.43 + k * 0.54
        mb.add_box(0.02, by, 3.56, 0.06, 0.52, 0.20, "hazard_yellow" if k % 2 == 0 else "rubber_black")
    for lx in (-7.2, -4.5, -1.8):
        mb.add_box(lx, 0.0, 3.49, 1.40, 0.14, 0.04, "led_cool")

    # Hanging 2.4m height-clearance warning bar at portal mouth (road at x=0 is z=0.95 -> bar bottom at z=3.35!)
    bar_z = 3.38
    for k in range(10):
        by = -2.25 + k * 0.50
        mb.add_box(0.08, by, bar_z, 0.08, 0.48, 0.09, "hazard_yellow" if k % 2 == 0 else "rubber_black")
    for cy in (-2.0, +2.0):
        mb.add_cylinder(0.08, cy, 3.46, 0.010, 0.010, 0.18, 6, "metal_dark", axis="z")

    # Convex blind-spot traffic mirror on steel pole at portal exit corner
    mx, my = +0.45, +2.55
    base_z = z_lo + (mx + 9.0) * 0.10
    mb.add_cylinder(mx, my, base_z + 1.15, 0.032, 0.032, 2.30, 8, "steel_brushed", axis="z")
    mb.add_cylinder(mx - 0.12, my - 0.12, base_z + 2.25, 0.34, 0.34, 0.06, 16, "safety_orange", axis="x", rz=-0.65)
    mb.add_sphere(mx - 0.15, my - 0.15, base_z + 2.25, 0.08, 0.30, 0.30, "mirror_glass", u_segs=14, v_segs=10, rot=(0.0, 0.0, -0.65))


def build_lobby_glass_entrance(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Luxury tower lobby entrance with polished granite, coir mat lip & double frameless glass doors."""
    L, W, H = 4.50, 4.00, 3.60

    # Mirror-polished granite plinth slab with dark granite trim border
    mb.add_box(0.0, 0.0, 0.025, L, W, 0.05, "marble_polished", uv_scale=0.6)
    cb.add_box(0.0, 0.0, 0.025, L, W, 0.05, "marble_polished")
    for s in (-1.0, 1.0):
        mb.add_box(0.0, s * (W * 0.5 - 0.12), 0.052, L, 0.24, 0.006, "granite_dark")

    # Recessed coir/rubber entrance doormat right outside doorway (`coir_mat_lip` trap!)
    mb.add_box(+1.15, 0.0, 0.058, 1.15, 1.85, 0.016, "rubber_black")
    mb.add_box(+1.15, 0.0, 0.062, 1.05, 1.75, 0.014, "coir_mat")

    # Brushed stainless architectural portal columns & overhead canopy fascia (z=3.15..3.60)
    for s in (-1.0, 1.0):
        mb.add_box(0.0, s * 1.92, H * 0.5, 0.26, 0.16, H, "steel_brushed")
        cb.add_box(0.0, s * 1.92, H * 0.5, 0.26, 0.16, H, "steel_brushed")
        # Fixed sidelight tempered glass panels (y = ±1.04..±1.84)
        mb.add_box(0.0, s * 1.44, 1.60, 0.018, 0.80, 3.10, "glass_clear")
        mb.add_box(0.0, s * 1.44, 1.08, 0.022, 0.80, 0.22, "glass_frosted")
        cb.add_box(0.0, s * 1.44, 1.60, 0.04, 0.80, 3.10, "glass_clear")
    # Fixed glass transom above doors (z=2.44..3.15)
    mb.add_box(0.0, 0.0, 2.80, 0.018, 2.04, 0.72, "glass_clear")
    mb.add_box(0.0, 0.0, 2.43, 0.06, 3.84, 0.05, "steel_brushed")
    # Overhead architectural canopy beam + recessed warm spotlights
    mb.add_box(+0.55, 0.0, 3.38, 2.20, W, 0.44, "granite_dark")
    cb.add_box(+0.55, 0.0, 3.38, 2.20, W, 0.44, "granite_dark")
    for sy in (-1.2, 0.0, +1.2):
        mb.add_cylinder(+1.10, sy, 3.155, 0.07, 0.07, 0.012, 10, "led_warm", axis="z")

    # Double articulated frameless tempered glass doors (opening width 2.00m: -1.00..+1.00)
    leaf_w, leaf_h = 0.98, 2.34
    for gname, sy, h_sign in (("glass_leaf_l", +0.50, -1.0), ("glass_leaf_r", -0.50, +1.0)):
        with mb.group(gname):
            mb.add_box(0.0, sy, 0.06 + leaf_h * 0.5, 0.016, leaf_w, leaf_h, "glass_clear")
            # Frosted waist-height safety manifestation strip
            mb.add_box(0.0, sy, 1.08, 0.020, leaf_w, 0.22, "glass_frosted")
            # Stainless top/bottom patch fittings
            mb.add_box(0.0, sy + (-0.40 if sy > 0 else +0.40), 0.10, 0.036, 0.16, 0.07, "steel_brushed")
            mb.add_box(0.0, sy + (-0.40 if sy > 0 else +0.40), 2.36, 0.036, 0.16, 0.07, "steel_brushed")
            # Brushed stainless tubular vertical pull handles on BOTH faces
            hy = sy + h_sign * 0.38
            for fx in (-0.065, +0.065):
                mb.add_cylinder(fx, hy, 1.08, 0.016, 0.016, 0.62, 10, "chrome", axis="z")
                mb.add_cylinder(fx * 0.5, hy, 1.32, 0.012, 0.012, 0.065, 8, "chrome", axis="x")
                mb.add_cylinder(fx * 0.5, hy, 0.84, 0.012, 0.012, 0.065, 8, "chrome", axis="x")

    mb.add_joint(JointSpec("glass_leaf_l_joint", "revolute", "base_link", "glass_leaf_l", (0.0, +0.99, 1.22), (0.0, 0.0, 1.0), -1.57, 1.57))
    mb.add_joint(JointSpec("glass_leaf_r_joint", "revolute", "base_link", "glass_leaf_r", (0.0, -0.99, 1.22), (0.0, 0.0, 1.0), -1.57, 1.57))


def build_gate_security_hub(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Main society gate hub: guard cabin, MyGate tripod kiosk, motorized boom arm & tyre-killer spikes."""
    L, W, H = 6.50, 4.20, 3.00
    kiosk_tex = _gen_kiosk_screen_texture(asset_dir / "mygate_kiosk.png", "MYGATE ENTRY", "VISITOR / DELIVERY PASS", (22, 78, 168))
    kiosk_mat = mb.register_material(MaterialDef("mygate_kiosk_mat", (0.95, 0.95, 0.95), (0.5, 0.5, 0.5), 110.0, map_kd=kiosk_tex.name))

    # Guard island concrete plinth on +Y side (leaving wide vehicle driveway on y = -2.1..+0.55)
    mb.add_box(-0.90, +1.28, 0.08, 3.80, 1.64, 0.16, "concrete_raw")
    cb.add_box(-0.90, +1.28, 0.08, 3.80, 1.64, 0.16, "concrete_raw")
    # Black-yellow curb striping along island face
    for k in range(10):
        kx = -2.61 + k * 0.38
        mb.add_box(kx, +0.46, 0.08, 0.37, 0.04, 0.16, "hazard_yellow" if k % 2 == 0 else "rubber_black")

    # Security Guard Cabin (-2.40..-0.40, +0.58..+2.02, z=0.16..2.98)
    cx, cy = -1.40, +1.30
    mb.add_box(cx, cy, 0.66, 1.95, 1.38, 1.00, "corridor_wall")
    cb.add_box(cx, cy, 1.48, 1.95, 1.38, 2.64, "corridor_wall")
    # Corner mullions & 360-degree tinted sliding windows
    for sx in (-0.92, +0.92):
        for sy in (-0.64, +0.64):
            mb.add_box(cx + sx, cy + sy, 1.80, 0.10, 0.10, 1.32, "locker_navy")
    mb.add_box(cx, cy - 0.65, 1.78, 1.78, 0.03, 1.15, "glass_clear")
    mb.add_box(cx + 0.94, cy, 1.78, 0.03, 1.22, 1.15, "glass_clear")
    mb.add_box(cx - 0.94, cy, 1.78, 0.03, 1.22, 1.15, "glass_clear")
    mb.add_box(cx, cy + 0.65, 1.78, 1.78, 0.03, 1.15, "corridor_wall")
    # Guard cabin interior desk + sloped ACP canopy roof overhang + amber roof beacon
    mb.add_box(cx, cy - 0.36, 1.04, 1.70, 0.42, 0.06, "teak_wood")
    mb.add_box(cx + 0.10, cy - 0.10, 2.68, 2.65, 1.95, 0.22, "locker_navy", ry=-0.06)
    mb.add_box(cx + 0.10, cy - 0.10, 2.82, 2.75, 2.04, 0.08, "steel_brushed", ry=-0.06)
    mb.add_cylinder(cx + 0.85, cy - 0.60, 2.94, 0.065, 0.055, 0.12, 12, "amber_signal", axis="z")

    # MyGate security tablet kiosk on pedestal at front of island (+0.65, +0.95)
    kx, ky = +0.62, +0.95
    mb.add_cylinder(kx, ky, 0.66, 0.14, 0.045, 1.00, 12, "metal_dark", axis="z")
    mb.add_box(kx, ky, 1.24, 0.14, 0.38, 0.44, "locker_navy", ry=-0.35)
    mb.add_quad_decal(kx + 0.072, ky, 1.26, 0.32, 0.36, kiosk_mat, facing="+x", ry=-0.35)
    cb.add_box(kx, ky, 0.80, 0.34, 0.42, 1.32, "metal_dark")

    # Boom barrier motorized pedestal at (+0.35, +0.58)
    bx, by = +0.32, +0.56
    mb.add_box(bx, by, 0.62, 0.36, 0.36, 1.06, "safety_orange")
    mb.add_box(bx, by, 1.18, 0.40, 0.40, 0.08, "metal_dark")
    mb.add_cylinder(bx, by, 1.24, 0.05, 0.05, 0.06, 10, "led_green", axis="z")
    cb.add_box(bx, by, 0.62, 0.38, 0.38, 1.12, "safety_orange")

    # Separate articulated motorized boom_arm extending across vehicle lane (y = +0.56 down to -2.08)
    arm_len = 2.66
    pivot = (bx + 0.22, by - 0.04, 0.96)
    with mb.group("boom_arm"):
        mb.add_cylinder(pivot[0], pivot[1], pivot[2], 0.075, 0.075, 0.10, 12, "metal_dark", axis="x")
        n_segs = 10
        seg_l = arm_len / n_segs
        for i in range(n_segs):
            sy = pivot[1] - (i + 0.5) * seg_l
            mat = "safety_red" if i % 2 == 0 else "white_paint"
            mb.add_box(pivot[0], sy, pivot[2], 0.048, seg_l - 0.004, 0.095, mat)
            # Red rubber bottom cushion skirt
            mb.add_box(pivot[0], sy, pivot[2] - 0.058, 0.032, seg_l, 0.022, "rubber_black")

    mb.add_joint(JointSpec(
        name="boom_arm_joint",
        joint_type="revolute",
        parent_link="base_link",
        child_group="boom_arm",
        pivot=pivot,
        axis=(1.0, 0.0, 0.0),
        lower=-1.48,
        upper=0.0,
        effort=120.0,
        velocity=1.2,
    ))

    # Yellow heavy-duty tyre-killer spike strip across driveway at x = +2.85 (`tyre_killer` trap!)
    tx = +2.85
    mb.add_box(tx, -0.82, 0.024, 0.42, 2.52, 0.048, "rubber_black")
    cb.add_box(tx, -0.82, 0.035, 0.42, 2.52, 0.07, "rubber_black")
    for k in range(14):
        sy = -1.98 + k * 0.178
        mb.add_box(tx, sy, 0.078, 0.14, 0.045, 0.09, "hazard_yellow", ry=0.48)
    # Opposite boom receiver rest post at (-2.05)
    mb.add_cylinder(pivot[0], -2.04, 0.46, 0.038, 0.038, 0.92, 10, "safety_red", axis="z")
    cb.add_cylinder(pivot[0], -2.04, 0.46, 0.05, 0.05, 0.92, 8, "safety_red", axis="z")


# =============================================================================
# 5. CATEGORY 2: VEHICLES BUILDERS (6 ASSETS)
# =============================================================================
def _car_section_ring(x: float, half_w: float, z_bot: float, z_top: float, bevel: float = 0.09) -> list[Vec3]:
    """8-point contoured automotive cross-section ring at longitudinal station x (CCW viewed from +X)."""
    b = min(bevel, half_w * 0.45, (z_top - z_bot) * 0.42)
    return [
        (x, -half_w + b, z_bot),
        (x, +half_w - b, z_bot),
        (x, +half_w, z_bot + b),
        (x, +half_w * 0.96, z_top - b),
        (x, +half_w - b * 1.4, z_top),
        (x, -half_w + b * 1.4, z_top),
        (x, -half_w * 0.96, z_top - b),
        (x, -half_w, z_bot + b),
    ]


def build_indian_suv_creta(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Hyundai Creta compact Indian SUV (4.35x1.82x1.66m) with spoked wheels & hinged rear_boot_hatch."""
    # Wheel stations (x_front=+1.32, x_rear=-1.30, wheel r=0.34, width=0.22, track=1.56)
    wr, ww = 0.34, 0.22
    w_specs = [
        ("wheel_fl", +1.32, +0.76, wr),
        ("wheel_fr", +1.32, -0.76, wr),
        ("wheel_rl", -1.30, +0.76, wr),
        ("wheel_rr", -1.30, -0.76, wr),
    ]
    for gname, wx, wy, wz in w_specs:
        with mb.group(gname):
            mb.add_wheel(wx, wy, wz, wr, ww, "rubber_black", "aluminum", "metal_dark", spokes=5)
        mb.add_joint(JointSpec(
            name=f"{gname}_joint",
            joint_type="continuous",
            parent_link="base_link",
            child_group=gname,
            pivot=(wx, wy, wz),
            axis=(0.0, 1.0, 0.0),
            lower=-1e6,
            upper=1e6,
            effort=400.0,
            velocity=25.0,
        ))

    # Sculpted lower body hull via multi-station loft (-2.12..+2.17m) with raised clearance over wheel arches
    lower_stations = [
        (-2.12, 0.72, 0.38, 0.92, 0.08),   # Rear bumper lip
        (-1.92, 0.85, 0.36, 1.04, 0.09),   # Rear quarter
        (-1.30, 0.84, 0.56, 1.06, 0.08),   # Rear wheel arch clearance
        (-0.78, 0.86, 0.28, 1.05, 0.08),   # Rear door waist
        (+0.58, 0.86, 0.28, 1.04, 0.08),   # Front door / A-pillar base
        (+1.32, 0.84, 0.56, 1.03, 0.09),   # Front wheel arch clearance
        (+1.88, 0.84, 0.34, 0.96, 0.10),   # Hood nose
        (+2.14, 0.74, 0.34, 0.82, 0.11),   # Front grille fascia
        (+2.17, 0.62, 0.36, 0.66, 0.08),   # Front bumper apex
    ]
    mb.add_loft([_car_section_ring(*st) for st in lower_stations], "car_white", cap_start=True, cap_end=True)

    # Dark lower protective SUV rocker cladding (strictly between axles so wheels stand clear!) + silver skid plates
    mb.add_box(0.01, 0.0, 0.26, 1.72, 1.66, 0.12, "plastic_dark")
    mb.add_box(0.0, 0.0, 0.34, 3.60, 1.18, 0.14, "metal_dark")  # Central chassis underbody pan
    mb.add_box(+2.06, 0.0, 0.30, 0.24, 1.24, 0.12, "aluminum", ry=-0.22)
    mb.add_box(-2.06, 0.0, 0.32, 0.22, 1.24, 0.13, "aluminum", ry=0.22)

    # Sculpted flared black SUV wheel arches around all 4 wheel wells
    for _, wx, wy, wz in w_specs:
        s = 1.0 if wy > 0 else -1.0
        for k in range(7):
            ang = math.pi * 0.10 + math.pi * 0.80 * (k / 6.0)
            ax = wx + math.cos(ang) * (wr + 0.07)
            az = wz + math.sin(ang) * (wr + 0.06)
            mb.add_box(ax, s * 0.875, az, 0.12, 0.06, 0.06, "plastic_dark", ry=-(ang - math.pi * 0.5))

    # Sculpted cabin greenhouse (windshield -> roof -> C-pillar, stopping at rear hatch hinge x=-1.64)
    cabin_stations = [
        (-1.66, 0.74, 1.03, 1.56, 0.08),   # C-pillar / hatch top frame
        (-1.10, 0.76, 1.04, 1.62, 0.08),   # Rear roof
        (+0.10, 0.76, 1.03, 1.61, 0.08),   # Mid roof
        (+0.68, 0.74, 1.02, 1.54, 0.08),   # Windshield header
        (+1.18, 0.78, 1.01, 1.07, 0.06),   # Windshield cowl base
    ]
    mb.add_loft([_car_section_ring(*st) for st in cabin_stations], "glass_tinted", cap_start=True, cap_end=True)
    # White painted roof panel & A/B/C pillars + metallic roof rails + shark-fin antenna
    mb.add_box(-0.52, 0.0, 1.615, 2.32, 1.32, 0.05, "car_white")
    for s in (-1.0, 1.0):
        # A-pillar, B-pillar, C-pillar
        mb.add_box(+0.92, s * 0.72, 1.30, 0.09, 0.06, 0.62, "car_white", ry=0.68)
        mb.add_box(-0.18, s * 0.74, 1.33, 0.11, 0.06, 0.54, "plastic_dark")
        mb.add_box(-1.52, s * 0.72, 1.32, 0.24, 0.08, 0.56, "car_white", ry=-0.28)
        # Silver SUV roof rails (reaching z=1.66!)
        mb.add_box(-0.56, s * 0.56, 1.645, 2.02, 0.045, 0.032, "aluminum")
        # Side wing mirrors (extending to y = ±0.91 -> exact 1.82m width!)
        mb.add_box(+0.78, s * 0.85, 1.07, 0.12, 0.12, 0.09, "car_white")
        mb.add_box(+0.74, s * 0.86, 1.07, 0.02, 0.10, 0.08, "mirror_glass")
        # Chrome door handles
        mb.add_box(+0.18, s * 0.88, 0.86, 0.14, 0.03, 0.03, "chrome")
        mb.add_box(-0.72, s * 0.88, 0.86, 0.14, 0.03, 0.03, "chrome")
    mb.add_box(-1.28, 0.0, 1.64, 0.14, 0.04, 0.055, "plastic_dark")  # Shark-fin antenna

    # Bold Creta front parametric grille, split LED headlights & DRLs, license plate
    mb.add_box(+2.14, 0.0, 0.62, 0.06, 1.06, 0.34, "metal_dark")
    for gy in (-0.36, -0.18, 0.0, +0.18, +0.36):
        mb.add_box(+2.165, gy, 0.62, 0.02, 0.03, 0.30, "chrome")
    for s in (-1.0, 1.0):
        mb.add_box(+2.12, s * 0.66, 0.78, 0.08, 0.26, 0.08, "headlight_led")  # Upper LED DRL
        mb.add_box(+2.13, s * 0.64, 0.62, 0.08, 0.22, 0.14, "headlight_led")  # Projector lamp
        mb.add_box(-2.09, s * 0.66, 0.90, 0.08, 0.28, 0.14, "taillight_red")  # Rear corner lamps
    mb.add_box(+2.16, 0.0, 0.39, 0.03, 0.48, 0.11, "white_paint")  # Front Indian plate

    # Hinged movable `rear_boot_hatch` group (top-hinged at x=-1.68, z=1.55 -> swings up for open_boot_overhang!)
    hinge = (-1.68, 0.0, 1.56)
    with mb.group("rear_boot_hatch"):
        # Upper roof spoiler lip + rear tinted glass hatch
        mb.add_box(-1.74, 0.0, 1.57, 0.22, 1.32, 0.05, "car_white")
        mb.add_box(-1.84, 0.0, 1.29, 0.08, 1.30, 0.52, "glass_tinted", ry=-0.38)
        # Rear wiper blade
        mb.add_box(-1.90, +0.08, 1.12, 0.02, 0.32, 0.02, "rubber_black")
        # Lower painted steel tailgate panel + connected red LED light bar + rear plate
        mb.add_box(-2.04, 0.0, 0.78, 0.14, 1.38, 0.54, "car_white", ry=-0.12)
        mb.add_box(-2.11, 0.0, 0.92, 0.04, 1.32, 0.08, "taillight_red")
        mb.add_box(-2.12, 0.0, 0.66, 0.03, 0.48, 0.11, "white_paint")

    mb.add_joint(JointSpec(
        name="rear_boot_hatch_joint",
        joint_type="revolute",
        parent_link="base_link",
        child_group="rear_boot_hatch",
        pivot=hinge,
        axis=(0.0, 1.0, 0.0),
        lower=-1.55,
        upper=0.0,
        effort=100.0,
        velocity=1.2,
    ))

    # Clean low-poly collision hull
    cb.add_box(0.0, 0.0, 0.66, 4.30, 1.76, 0.82, "car_white")
    cb.add_box(-0.42, 0.0, 1.32, 2.50, 1.50, 0.64, "car_white")


def build_indian_hatchback_swift(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Maruti Suzuki Swift compact Indian hatchback (3.86x1.74x1.52m) with hinged rear_boot_hatch."""
    wr, ww = 0.30, 0.19
    for wx, wy in ((+1.20, +0.74), (+1.20, -0.74), (-1.20, +0.74), (-1.20, -0.74)):
        mb.add_wheel(wx, wy, wr, wr, ww, "rubber_black", "aluminum", "metal_dark", spokes=5)

    # Sporty sculpted red lower hatchback hull (-1.88..+1.93m) with clean wheel arch clearances
    lower_stations = [
        (-1.88, 0.68, 0.34, 0.86, 0.08),
        (-1.68, 0.82, 0.32, 0.96, 0.09),
        (-1.20, 0.81, 0.50, 0.97, 0.09),
        (-0.72, 0.83, 0.24, 0.96, 0.08),
        (+0.62, 0.83, 0.24, 0.95, 0.08),
        (+1.20, 0.81, 0.50, 0.94, 0.09),
        (+1.66, 0.78, 0.30, 0.84, 0.10),
        (+1.90, 0.68, 0.28, 0.70, 0.10),
        (+1.93, 0.56, 0.30, 0.56, 0.08),
    ]
    mb.add_loft([_car_section_ring(*st) for st in lower_stations], "car_red", cap_start=True, cap_end=True)

    # Rounded Swift greenhouse with signature blacked-out floating pillars
    cabin_stations = [
        (-1.42, 0.68, 0.94, 1.44, 0.08),
        (-0.85, 0.72, 0.95, 1.50, 0.09),
        (+0.18, 0.72, 0.94, 1.48, 0.09),
        (+0.65, 0.70, 0.93, 1.41, 0.08),
        (+1.12, 0.74, 0.92, 0.98, 0.06),
    ]
    mb.add_loft([_car_section_ring(*st) for st in cabin_stations], "glass_tinted", cap_start=True, cap_end=True)
    mb.add_box(-0.38, 0.0, 1.495, 2.02, 1.24, 0.05, "car_red")
    mb.add_box(0.0, 0.0, 0.22, 1.58, 1.58, 0.09, "plastic_dark")
    mb.add_box(0.0, 0.0, 0.30, 3.20, 1.12, 0.12, "metal_dark")

    for s in (-1.0, 1.0):
        # Blacked-out A & B pillars + painted C-pillar
        mb.add_box(+0.86, s * 0.68, 1.20, 0.08, 0.05, 0.54, "plastic_dark", ry=0.68)
        mb.add_box(-0.15, s * 0.70, 1.23, 0.09, 0.05, 0.48, "plastic_dark")
        mb.add_box(-1.32, s * 0.68, 1.22, 0.20, 0.07, 0.50, "car_red", ry=-0.34)
        # Side mirrors reaching y = ±0.87 (exact 1.74m width!)
        mb.add_box(+0.70, s * 0.81, 0.98, 0.11, 0.12, 0.08, "car_red")
        mb.add_box(+0.66, s * 0.82, 0.98, 0.02, 0.10, 0.07, "mirror_glass")
        mb.add_box(+0.16, s * 0.84, 0.78, 0.13, 0.025, 0.025, "car_red")
        # Swept headlamps & taillights
        mb.add_box(+1.84, s * 0.58, 0.68, 0.14, 0.26, 0.14, "headlight_led", ry=0.25)
        mb.add_box(-1.82, s * 0.64, 0.78, 0.10, 0.24, 0.18, "taillight_red")

    # Honeycomb hexagonal front grille + front/rear plates
    mb.add_box(+1.90, 0.0, 0.52, 0.06, 0.86, 0.28, "metal_dark")
    mb.add_box(+1.92, 0.0, 0.34, 0.03, 0.44, 0.10, "white_paint")

    # Separate hinged `rear_boot_hatch` group
    hinge = (-1.45, 0.0, 1.44)
    with mb.group("rear_boot_hatch"):
        mb.add_box(-1.52, 0.0, 1.45, 0.20, 1.22, 0.05, "car_red")
        mb.add_box(-1.66, 0.0, 1.18, 0.08, 1.18, 0.48, "glass_tinted", ry=-0.46)
        mb.add_box(-1.73, +0.06, 1.02, 0.02, 0.28, 0.02, "rubber_black")
        mb.add_box(-1.84, 0.0, 0.70, 0.14, 1.26, 0.46, "car_red", ry=-0.14)
        mb.add_box(-1.91, 0.0, 0.58, 0.03, 0.44, 0.10, "white_paint")

    mb.add_joint(JointSpec(
        name="rear_boot_hatch_joint",
        joint_type="revolute",
        parent_link="base_link",
        child_group="rear_boot_hatch",
        pivot=hinge,
        axis=(0.0, 1.0, 0.0),
        lower=-1.55,
        upper=0.0,
        effort=80.0,
        velocity=1.2,
    ))

    cb.add_box(0.0, 0.0, 0.60, 3.82, 1.66, 0.74, "car_red")
    cb.add_box(-0.34, 0.0, 1.22, 2.20, 1.42, 0.58, "car_red")


def _build_scooter_chassis(
    mb: MeshBuilder, cb: MeshBuilder, body_mat: str, trim_mat: str, with_delivery_box: bool
) -> None:
    """Detailed Indian Honda Activa gearless scooter (+ optional Swiggy orange delivery cargo box)."""
    # Wheels (front x=+0.66 r=0.22, rear x=-0.62 r=0.20)
    mb.add_wheel(+0.66, 0.0, 0.22, 0.22, 0.09, "rubber_black", "aluminum", "metal_dark", spokes=5)
    mb.add_wheel(-0.62, 0.0, 0.20, 0.20, 0.10, "rubber_black", "aluminum", "metal_dark", spokes=5)

    # Front mudguard + telescopic forks
    mb.add_box(+0.68, 0.0, 0.46, 0.34, 0.13, 0.06, body_mat, ry=-0.22)
    for s in (-1.0, 1.0):
        mb.add_cylinder(+0.58, s * 0.075, 0.48, 0.018, 0.018, 0.54, 8, "steel_brushed", axis="z", ry=-0.24)

    # Sculpted curved front apron / leg-shield (lofted along Z from floorboard up to neck!)
    apron_rings = []
    for z, x_c, hw, hd in (
        (0.26, +0.44, 0.19, 0.10),
        (0.46, +0.48, 0.22, 0.12),
        (0.68, +0.45, 0.21, 0.12),
        (0.88, +0.40, 0.15, 0.10),
    ):
        apron_rings.append([
            (x_c + hd, -hw * 0.7, z), (x_c + hd, +hw * 0.7, z),
            (x_c, +hw, z), (x_c - hd, +hw * 0.85, z),
            (x_c - hd, -hw * 0.85, z), (x_c, -hw, z),
        ])
    mb.add_loft(apron_rings, body_mat, cap_start=True, cap_end=True)
    # Front chrome nose V-trim + turn indicators
    mb.add_box(+0.59, 0.0, 0.66, 0.03, 0.16, 0.22, "chrome", ry=-0.16)
    for s in (-1.0, 1.0):
        mb.add_box(+0.58, s * 0.15, 0.72, 0.04, 0.06, 0.10, "amber_signal", ry=-0.16)

    # Flat dark-grey textured step-through floorboard + under-chassis pan
    mb.add_box(+0.08, 0.0, 0.24, 0.56, 0.38, 0.07, "plastic_dark")
    mb.add_box(+0.08, 0.0, 0.20, 0.62, 0.32, 0.05, body_mat)

    # Sculpted flared rear Activa metal body panels (lofted along X from mid to tail!)
    rear_rings = [
        _car_section_ring(-0.18, 0.22, 0.28, 0.68, 0.06),
        _car_section_ring(-0.45, 0.25, 0.34, 0.72, 0.07),
        _car_section_ring(-0.76, 0.22, 0.42, 0.70, 0.06),
        _car_section_ring(-0.91, 0.14, 0.50, 0.66, 0.05),
    ]
    mb.add_loft(rear_rings, body_mat, cap_start=True, cap_end=True)

    # Stepped contoured black vinyl saddle seat + silver pillion grab rail
    mb.add_box(-0.32, 0.0, 0.74, 0.56, 0.30, 0.11, "rubber_black", ry=0.05)
    mb.add_box(-0.62, 0.0, 0.78, 0.30, 0.32, 0.10, "rubber_black")
    mb.add_tube([(-0.62, +0.16, 0.76), (-0.84, +0.14, 0.79), (-0.88, 0.0, 0.80), (-0.84, -0.14, 0.79), (-0.62, -0.16, 0.76)], 0.016, 8, "aluminum")

    # Headlight cowling, speedometer pod, handlebar (0.71m wide!), rubber grips & 2 stalk mirrors
    mb.add_box(+0.42, 0.0, 0.96, 0.22, 0.26, 0.16, body_mat, ry=-0.12)
    mb.add_box(+0.53, 0.0, 0.96, 0.04, 0.18, 0.10, "headlight_led")
    mb.add_box(+0.38, 0.0, 1.03, 0.10, 0.16, 0.04, "metal_dark", ry=0.35)  # Speedometer cluster
    mb.add_cylinder(+0.38, 0.0, 0.96, 0.016, 0.016, 0.68, 8, "steel_brushed", axis="y")
    for s in (-1.0, 1.0):
        mb.add_cylinder(+0.38, s * 0.29, 0.96, 0.022, 0.022, 0.13, 8, "rubber_black", axis="y")
        # Rear-view mirror stalks reaching z=1.14m!
        mb.add_tube([(+0.40, s * 0.16, 1.01), (+0.41, s * 0.24, 1.11), (+0.40, s * 0.29, 1.12)], 0.008, 6, "metal_dark")
        mb.add_box(+0.40, s * 0.30, 1.12, 0.04, 0.11, 0.065, "plastic_dark")

    # Exhaust muffler (right side), kickstand (left side), rear mudguard & taillight
    mb.add_cylinder(-0.56, -0.17, 0.28, 0.052, 0.042, 0.52, 10, "metal_dark", axis="x", ry=-0.18)
    mb.add_cylinder(-0.16, +0.20, 0.12, 0.010, 0.010, 0.28, 6, "metal_dark", axis="z", rx=0.36, ry=0.22)
    mb.add_box(-0.92, 0.0, 0.62, 0.04, 0.18, 0.09, "taillight_red")
    mb.add_box(-0.88, 0.0, 0.44, 0.03, 0.18, 0.10, "white_paint")

    if with_delivery_box:
        # Heavy-duty steel rear carrier rack + bright Swiggy-orange insulated cube cargo box (up to z=1.38m!)
        mb.add_box(-0.74, 0.0, 0.85, 0.50, 0.42, 0.03, "metal_dark")
        for s in (-1.0, 1.0):
            mb.add_cylinder(-0.78, s * 0.17, 0.64, 0.012, 0.012, 0.44, 6, "metal_dark", axis="z", ry=0.20)
        bx, bz = -0.75, 1.12
        mb.add_box(bx, 0.0, bz, 0.48, 0.46, 0.51, "swiggy_orange")
        # Reflective white stripes & zippered top flap & black cargo straps
        mb.add_box(bx, 0.0, bz + 0.18, 0.49, 0.47, 0.055, "white_paint")
        mb.add_box(bx, 0.0, bz + 0.25, 0.50, 0.48, 0.03, trim_mat)
        for s in (-1.0, 1.0):
            mb.add_box(bx, s * 0.16, bz, 0.50, 0.03, 0.52, "rubber_black")

    total_l = 1.92 if with_delivery_box else 1.84
    total_h = 1.38 if with_delivery_box else 1.15
    cb.add_box(0.0, 0.0, total_h * 0.46, total_l * 0.96, 0.68, total_h * 0.92, body_mat)


def build_indian_scooter_activa(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    _build_scooter_chassis(mb, cb, "scooter_silver", "plastic_dark", with_delivery_box=False)


def build_delivery_scooter_swiggy(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    _build_scooter_chassis(mb, cb, "plastic_dark", "swiggy_orange", with_delivery_box=True)


def build_indian_auto_rickshaw(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Iconic 3-wheeler green-and-yellow Hyderabad Bajaj RE Auto-Rickshaw (2.65x1.32x1.72m)."""
    wr = 0.21
    # 1 front wheel + 2 rear wheels
    mb.add_wheel(+1.04, 0.0, wr, wr, 0.11, "rubber_black", "aluminum", "metal_dark", spokes=4)
    mb.add_wheel(-0.88, +0.52, wr, wr, 0.11, "rubber_black", "aluminum", "metal_dark", spokes=4)
    mb.add_wheel(-0.88, -0.52, wr, wr, 0.11, "rubber_black", "aluminum", "metal_dark", spokes=4)

    # Front mudguard + steering fork
    mb.add_box(+1.06, 0.0, 0.45, 0.36, 0.16, 0.07, "auto_yellow", ry=-0.18)
    mb.add_cylinder(+0.98, 0.0, 0.52, 0.028, 0.028, 0.52, 8, "metal_dark", axis="z", ry=-0.20)

    # Flat steel floorpan + chassis
    mb.add_box(-0.08, 0.0, 0.31, 2.04, 1.24, 0.07, "metal_dark")

    # Iconic rounded yellow front nose cowl (lofted along X!)
    nose_rings = [
        _car_section_ring(+0.62, 0.60, 0.32, 0.96, 0.10),
        _car_section_ring(+0.96, 0.56, 0.34, 0.94, 0.12),
        _car_section_ring(+1.20, 0.42, 0.40, 0.88, 0.12),
        _car_section_ring(+1.32, 0.26, 0.48, 0.78, 0.08),
    ]
    mb.add_loft(nose_rings, "auto_yellow", cap_start=True, cap_end=True)
    # Central round chrome headlamp + amber indicators + front chrome guard bumper
    mb.add_cylinder(+1.32, 0.0, 0.64, 0.095, 0.095, 0.05, 12, "chrome", axis="x")
    mb.add_cylinder(+1.34, 0.0, 0.64, 0.078, 0.078, 0.02, 12, "headlight_led", axis="x")
    for s in (-1.0, 1.0):
        mb.add_box(+1.22, s * 0.36, 0.64, 0.05, 0.08, 0.07, "amber_signal")
    mb.add_tube([(+1.10, -0.58, 0.38), (+1.32, -0.44, 0.38), (+1.32, +0.44, 0.38), (+1.10, +0.58, 0.38)], 0.020, 8, "chrome")

    # Windshield frame + clear glass + side mirrors
    mb.add_box(+0.86, 0.0, 1.24, 0.06, 1.10, 0.56, "auto_yellow", ry=-0.18)
    mb.add_box(+0.87, 0.0, 1.24, 0.07, 0.96, 0.44, "glass_clear", ry=-0.18)
    mb.add_box(+0.92, 0.0, 1.12, 0.02, 0.36, 0.02, "rubber_black", rx=0.22)  # Wiper
    for s in (-1.0, 1.0):
        mb.add_box(+0.82, s * 0.63, 1.18, 0.05, 0.09, 0.13, "plastic_dark")

    # Lower green rear passenger tub + yellow trim band + rear engine bay
    mb.add_box(-0.74, 0.0, 0.64, 1.10, 1.26, 0.62, "auto_green")
    mb.add_box(-0.74, 0.0, 0.94, 1.12, 1.28, 0.10, "auto_yellow")
    # Open side step sills connecting front cowl to rear tub
    for s in (-1.0, 1.0):
        mb.add_box(+0.22, s * 0.61, 0.40, 0.88, 0.06, 0.18, "auto_green")
        mb.add_box(-1.29, s * 0.46, 0.68, 0.04, 0.16, 0.10, "taillight_red")
    mb.add_box(-1.31, 0.0, 0.36, 0.08, 1.18, 0.08, "metal_dark")  # Rear bumper bar

    # Interior driver seat + handlebar + padded rear passenger bench
    mb.add_box(+0.32, 0.0, 0.68, 0.34, 0.36, 0.10, "rubber_black")
    mb.add_box(+0.18, 0.0, 0.88, 0.08, 0.34, 0.34, "rubber_black")
    mb.add_cylinder(+0.62, 0.0, 0.92, 0.016, 0.016, 0.58, 8, "metal_dark", axis="y")
    mb.add_box(-0.70, 0.0, 0.72, 0.48, 1.12, 0.12, "rubber_black")
    mb.add_box(-0.96, 0.0, 1.02, 0.12, 1.12, 0.50, "rubber_black", ry=0.12)

    # Tubular steel canopy support hoops + iconic arched black waterproof canvas roof (up to z=1.72m!)
    for hx in (+0.78, -0.05, -0.95):
        mb.add_tube([(hx, -0.58, 0.94), (hx, -0.58, 1.56), (hx, 0.0, 1.69), (hx, +0.58, 1.56), (hx, +0.58, 0.94)], 0.016, 8, "metal_dark")
    # Lofted arched canvas canopy roof
    canopy_rings = []
    for x in (-1.24, -0.60, +0.10, +0.84):
        z_arch = 1.72 if x > -1.0 else 1.64
        canopy_rings.append([
            (x, -0.62, 1.48), (x, -0.58, 1.62), (x, -0.28, z_arch),
            (x, +0.28, z_arch), (x, +0.58, 1.62), (x, +0.62, 1.48),
            (x, +0.56, 1.46), (x, -0.56, 1.46),
        ])
    mb.add_loft(canopy_rings, "canvas_black", cap_start=True, cap_end=True)
    # Rear canvas back curtain with small plastic rear window
    mb.add_box(-1.24, 0.0, 1.24, 0.05, 1.18, 0.54, "canvas_black", ry=-0.10)
    mb.add_box(-1.26, 0.0, 1.28, 0.04, 0.56, 0.24, "glass_clear", ry=-0.10)

    cb.add_box(0.0, 0.0, 0.86, 2.62, 1.30, 1.70, "auto_green")


def build_indian_water_tanker(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """12KL Indian residential water tanker truck (7.20x2.38x2.95m) with cab, 6 wheels, ribbed tank & ladder."""
    wr = 0.50
    # 6 heavy truck wheels (2 front steer + 4 dual rear wheels!)
    mb.add_wheel(+2.18, +1.00, wr, wr, 0.28, "rubber_black", "steel_brushed", "metal_dark", spokes=6)
    mb.add_wheel(+2.18, -1.00, wr, wr, 0.28, "rubber_black", "steel_brushed", "metal_dark", spokes=6)
    for sy in (-1.02, -0.70, +0.70, +1.02):
        mb.add_wheel(-1.72, sy, wr, wr, 0.26, "rubber_black", "steel_brushed", "metal_dark", spokes=6)

    # Heavy steel ladder chassis rails + under-run side guard bars + fuel tank
    for s in (-1.0, 1.0):
        mb.add_box(0.0, s * 0.48, 0.78, 6.95, 0.14, 0.24, "metal_dark")
        mb.add_box(+0.30, s * 1.06, 0.56, 2.25, 0.06, 0.14, "hazard_yellow")
    mb.add_cylinder(+0.45, -0.82, 0.62, 0.24, 0.24, 1.10, 10, "metal_dark", axis="x")

    # Forward-control Indian Tata truck cab (+1.72..+3.55, z=0.88..2.74)
    mb.add_box(+2.52, 0.0, 1.80, 1.62, 2.16, 1.78, "tanker_saffron")
    # Sloped hood nose + chrome radiator grille + steel front bumper
    mb.add_box(+3.40, 0.0, 1.30, 0.34, 2.12, 0.80, "tanker_saffron", ry=0.10)
    mb.add_box(+3.56, 0.0, 1.30, 0.06, 1.38, 0.52, "metal_dark")
    for gz in (1.14, 1.24, 1.34, 1.44):
        mb.add_box(+3.59, 0.0, gz, 0.02, 1.30, 0.03, "chrome")
    mb.add_box(+3.54, 0.0, 0.72, 0.18, 2.24, 0.26, "white_paint")
    # Twin round headlamps + amber turn lights + cab roof visor + side truck mirrors (y=±1.19 -> 2.38m width!)
    for s in (-1.0, 1.0):
        mb.add_cylinder(+3.57, s * 0.84, 1.16, 0.11, 0.11, 0.06, 10, "headlight_led", axis="x")
        mb.add_box(+3.56, s * 0.96, 1.34, 0.06, 0.10, 0.08, "amber_signal")
        mb.add_box(+3.22, s * 1.15, 2.02, 0.08, 0.10, 0.36, "metal_dark")
        mb.add_box(+3.22, s * 1.12, 2.02, 0.04, 0.08, 0.32, "mirror_glass")
        mb.add_box(+2.62, s * 1.09, 1.98, 0.82, 0.04, 0.64, "glass_tinted")  # Cab side windows
    mb.add_box(+3.34, 0.0, 2.12, 0.06, 1.96, 0.68, "glass_tinted", ry=-0.10)  # Front windshield
    mb.add_box(+3.36, 0.0, 2.66, 0.38, 2.18, 0.10, "tanker_blue", ry=0.16)   # Sun visor
    mb.add_box(+2.52, 0.0, 2.74, 1.50, 2.04, 0.10, "white_paint")            # Cab roof carrier

    # Large horizontal blue-and-white elliptical/cylindrical water tank (-3.22..+1.52, length 4.74m)
    tank_rings = []
    segs = 20
    for tx, scale_r in ((-3.24, 0.84), (-3.10, 0.98), (-1.60, 1.0), (+0.10, 1.0), (+1.42, 0.98), (+1.56, 0.84)):
        ring = []
        for i in range(segs):
            a = 2.0 * math.pi * i / segs
            y = math.cos(a) * 1.08 * scale_r
            z = 1.88 + math.sin(a) * 0.84 * scale_r
            ring.append((tx, y, z))
        tank_rings.append(ring)
    mb.add_loft(tank_rings, "tanker_blue", cap_start=True, cap_end=True)

    # 3 elliptical circumferential white reinforcing steel ribs hugging the tank cleanly + 3 saddle cradles
    for rx in (-2.55, -0.85, +0.85):
        rib_rings = []
        for dx_r in (-0.05, +0.05):
            rib_rings.append([(rx + dx_r, math.cos(2 * math.pi * i / segs) * 1.10, 1.88 + math.sin(2 * math.pi * i / segs) * 0.86) for i in range(segs)])
        mb.add_loft(rib_rings, "white_paint", cap_start=True, cap_end=True)
        mb.add_box(rx, 0.0, 0.98, 0.24, 1.56, 0.30, "metal_dark")
    # 2 top circular manhole domes + bolted lids (reaching z=2.95m!) + top catwalk rails
    for mx in (-1.95, +0.25):
        mb.add_cylinder(mx, 0.0, 2.80, 0.26, 0.26, 0.22, 14, "white_paint", axis="z")
        mb.add_cylinder(mx, 0.0, 2.92, 0.29, 0.29, 0.05, 14, "metal_dark", axis="z")
    for s in (-1.0, 1.0):
        mb.add_cylinder(-0.85, s * 0.42, 2.86, 0.020, 0.020, 4.10, 8, "aluminum", axis="x")

    # Rear vertical climb ladder + brass/steel water discharge manifold pipe & red shutoff valve wheel!
    for sy in (-0.22, +0.22):
        mb.add_cylinder(-3.36, sy, 1.82, 0.018, 0.018, 2.05, 6, "metal_dark", axis="z")
    for rz in (0.95, 1.25, 1.55, 1.85, 2.15, 2.45, 2.72):
        mb.add_cylinder(-3.36, 0.0, rz, 0.014, 0.014, 0.44, 6, "metal_dark", axis="y")
    mb.add_cylinder(-3.34, +0.42, 0.98, 0.065, 0.065, 0.46, 10, "steel_brushed", axis="x")
    mb.add_torus(-3.55, +0.42, 0.98, 0.11, 0.020, 12, 6, "safety_red", axis="x")
    mb.add_box(-3.44, 0.0, 0.68, 0.14, 2.18, 0.18, "hazard_yellow")  # Rear bumper bar
    for s in (-1.0, 1.0):
        mb.add_box(-3.51, s * 0.84, 0.72, 0.04, 0.26, 0.10, "taillight_red")

    cb.add_box(+2.58, 0.0, 1.50, 1.96, 2.24, 2.45, "tanker_saffron")
    cb.add_box(-0.92, 0.0, 1.64, 5.10, 2.24, 2.55, "tanker_blue")


# =============================================================================
# 6. CATEGORY 3: ACTORS BUILDERS (10 ASSETS)
# =============================================================================
def _build_human_actor(
    mb: MeshBuilder,
    cb: MeshBuilder,
    height: float,
    shoulder_w: float,
    skin_mat: str,
    hair_mat: str,
    top_mat: str,
    bottom_mat: str,
    shoe_mat: str,
    movable_parts: list[str],
    offset_x: float = 0.0,
    stride: float = 0.16,
    arm_swing: float = 0.20,
    head_ratio: float = 0.125,
    saree: bool = False,
    phone_hand: bool = False,
    walker: bool = False,
    delivery_rider: bool = False,
    security_guard: bool = False,
    child_backpack: bool = False,
    leash_hand: bool = False,
) -> Vec3 | None:
    """
    Anatomical articulated multi-part human builder facing +X, standing cleanly on Z=0.
    Returns right-hand world coordinate (used for attaching dog leash!).
    """
    H = height
    head_h = H * head_ratio
    head_r = head_h * 0.46
    neck_h = H * 0.032
    z_foot = H * 0.045
    z_knee = H * 0.275
    z_hip = H * 0.505
    z_waist = H * 0.585
    z_chest = H * 0.765
    z_shldr = H * 0.825
    z_neck = z_shldr + neck_h * 0.5
    z_head = H - head_r * 1.04

    hip_y = shoulder_w * 0.26
    shldr_y = shoulder_w * 0.43
    torso_rx = shoulder_w * 0.28
    torso_ry = shoulder_w * 0.42

    # --- Sculpted lofted anatomical torso (pelvis -> waist -> chest -> collar) ---
    def ellip_ring(z: float, rx: float, ry: float, cx: float = offset_x, segs: int = 12) -> list[Vec3]:
        return [(cx + math.cos(2 * math.pi * i / segs) * rx, math.sin(2 * math.pi * i / segs) * ry, z) for i in range(segs)]

    stoop_x = 0.045 if walker else 0.0
    torso_rings = [
        ellip_ring(z_hip - 0.02, torso_rx * 0.96, torso_ry * 0.92, offset_x),
        ellip_ring(z_waist, torso_rx * 0.84, torso_ry * 0.80, offset_x + stoop_x * 0.3),
        ellip_ring(z_chest, torso_rx * 1.06, torso_ry * 1.02, offset_x + stoop_x * 0.7),
        ellip_ring(z_shldr, torso_rx * 0.88, torso_ry * 0.94, offset_x + stoop_x),
        ellip_ring(z_shldr + 0.02, torso_rx * 0.42, torso_ry * 0.42, offset_x + stoop_x),
    ]
    mb.add_loft(torso_rings, top_mat, cap_start=True, cap_end=True)

    # Neck + sculpted rounded head + subtle nose & ears so +X facing is immediately clear!
    hx = offset_x + stoop_x
    mb.add_cylinder(hx, 0.0, z_neck, head_r * 0.42, head_r * 0.38, neck_h + 0.03, 10, skin_mat, axis="z")
    mb.add_sphere(hx, 0.0, z_head, head_r * 0.98, head_r * 0.84, head_r * 1.08, skin_mat, u_segs=12, v_segs=8)
    # Nose bridge pointing +X + side ears
    mb.add_sphere(hx + head_r * 0.95, 0.0, z_head - head_r * 0.08, head_r * 0.22, head_r * 0.14, head_r * 0.18, skin_mat, u_segs=6, v_segs=4)
    for s in (-1.0, 1.0):
        mb.add_sphere(hx, s * head_r * 0.84, z_head - head_r * 0.04, head_r * 0.16, head_r * 0.10, head_r * 0.24, skin_mat, u_segs=6, v_segs=4)

    # Headgear / hairstyle
    if delivery_rider:
        # Full-face glossy motorcycle helmet with dark visor
        mb.add_sphere(hx - 0.005, 0.0, z_head + 0.01, head_r * 1.24, head_r * 1.12, head_r * 1.22, "metal_dark", u_segs=14, v_segs=10)
        mb.add_box(hx + head_r * 0.86, 0.0, z_head + 0.01, head_r * 0.72, head_r * 1.48, head_r * 0.72, "glass_tinted")
        mb.add_box(hx, 0.0, z_head + head_r * 1.08, head_r * 1.4, head_r * 0.32, 0.025, "swiggy_orange")
    elif security_guard:
        # Peaked navy security cap with shiny black brim & brass emblem
        mb.add_cylinder(hx, 0.0, z_head + head_r * 0.68, head_r * 0.95, head_r * 1.06, head_r * 0.62, 12, "cloth_navy", axis="z")
        mb.add_box(hx + head_r * 0.95, 0.0, z_head + head_r * 0.42, head_r * 0.82, head_r * 1.56, 0.022, "rubber_black", ry=0.14)
        mb.add_sphere(hx + head_r * 0.96, 0.0, z_head + head_r * 0.66, 0.018, 0.024, 0.024, "brass", u_segs=6, v_segs=4)
    else:
        # Hair cap covering crown & back of head
        mb.add_sphere(hx - head_r * 0.14, 0.0, z_head + head_r * 0.24, head_r * 1.02, head_r * 0.90, head_r * 0.96, hair_mat, u_segs=12, v_segs=8)
        if saree:
            # Traditional Indian low hair bun (juda) at nape
            mb.add_sphere(hx - head_r * 1.08, 0.0, z_head - head_r * 0.22, head_r * 0.44, head_r * 0.46, head_r * 0.44, hair_mat, u_segs=10, v_segs=6)

    # Saree pleated flowing skirt drape + gold zari border + diagonal pallu sash
    if saree:
        segs = 20
        skirt_rings = []
        for z_f, r_x, r_y, pleat_amp in (
            (z_waist, torso_rx * 0.92, torso_ry * 0.90, 0.004),
            (z_hip - 0.04, torso_rx * 1.24, torso_ry * 1.18, 0.010),
            (z_knee, torso_rx * 1.38, torso_ry * 1.24, 0.016),
            (0.08, torso_rx * 1.52, torso_ry * 1.28, 0.020),
        ):
            ring = []
            for i in range(segs):
                a = 2.0 * math.pi * i / segs
                pl = 1.0 + pleat_amp * math.sin(a * 7.0)
                ring.append((offset_x + math.cos(a) * r_x * pl, math.sin(a) * r_y * pl, z_f))
            skirt_rings.append(ring)
        mb.add_loft(skirt_rings, bottom_mat, cap_start=True, cap_end=False)
        # Gold zari hem band around lower saree edge
        zari_rings = []
        for z_f in (0.14, 0.06):
            zari_rings.append([(offset_x + math.cos(2 * math.pi * i / segs) * torso_rx * 1.56, math.sin(2 * math.pi * i / segs) * torso_ry * 1.32, z_f) for i in range(segs)])
        mb.add_loft(zari_rings, "saree_gold", cap_start=False, cap_end=False)
        # Draped diagonal pallu sash across chest over left shoulder & cascading down back
        mb.add_tube(
            [
                (offset_x + torso_rx * 0.85, -torso_ry * 0.72, z_waist + 0.02),
                (offset_x + torso_rx * 1.08, 0.0, z_chest - 0.02),
                (offset_x + torso_rx * 0.75, +shldr_y * 0.86, z_shldr + 0.02),
                (offset_x - torso_rx * 0.92, +shldr_y * 0.82, z_chest - 0.08),
                (offset_x - torso_rx * 1.05, +shldr_y * 0.65, z_hip - 0.14),
            ],
            [0.048, 0.058, 0.052, 0.056, 0.062],
            8,
            bottom_mat,
        )

    # --- Articulated Legs (leg_l, leg_r) ---
    r_thigh = shoulder_w * 0.175
    r_calf = shoulder_w * 0.115
    shoe_l = H * 0.145
    shoe_w = shoulder_w * 0.24
    shoe_h = z_foot

    for gname, side_y, stride_s in (("leg_l", +hip_y, +1.0), ("leg_r", -hip_y, -1.0)):
        sx_step = stride * stride_s
        hip_pt = (offset_x, side_y, z_hip)
        knee_pt = (offset_x + sx_step * 0.55, side_y, z_knee)
        ankle_pt = (offset_x + sx_step, side_y, z_foot + 0.01)

        def _emit_leg() -> None:
            mb.add_sphere(*hip_pt, r_thigh, r_thigh, r_thigh, bottom_mat, u_segs=8, v_segs=6)
            mb.add_tube([hip_pt, knee_pt, ankle_pt], [r_thigh, r_thigh * 0.76, r_calf], 10, bottom_mat)
            mb.add_sphere(*knee_pt, r_thigh * 0.76, r_thigh * 0.74, r_thigh * 0.76, bottom_mat, u_segs=8, v_segs=6)
            # Sculpted shoe/sandal resting flat on Z=0
            mb.add_box(ankle_pt[0] + shoe_l * 0.20, side_y, shoe_h * 0.5, shoe_l, shoe_w, shoe_h, shoe_mat)
            mb.add_sphere(ankle_pt[0] + shoe_l * 0.60, side_y, shoe_h * 0.46, shoe_l * 0.22, shoe_w * 0.48, shoe_h * 0.46, shoe_mat, u_segs=8, v_segs=5)

        if gname in movable_parts:
            with mb.group(gname):
                _emit_leg()
            mb.add_joint(JointSpec(
                name=f"{gname}_joint",
                joint_type="revolute",
                parent_link="base_link",
                child_group=gname,
                pivot=hip_pt,
                axis=(0.0, 1.0, 0.0),
                lower=-0.75,
                upper=0.75,
                effort=60.0,
                velocity=3.0,
            ))
        else:
            _emit_leg()

    # --- Articulated Arms (arm_l, arm_r) ---
    r_uarm = shoulder_w * 0.115
    r_wrist = shoulder_w * 0.082
    arm_len = H * 0.36
    right_hand_pt: Vec3 | None = None

    for gname, side_y, swing_s in (("arm_l", +shldr_y, -1.0), ("arm_r", -shldr_y, +1.0)):
        sh_pt = (hx, side_y, z_shldr - 0.02)
        if walker:
            el_pt = (hx + 0.10, side_y * 1.04, z_shldr - arm_len * 0.46)
            hd_pt = (hx + 0.24, side_y * 0.96, z_hip + 0.06)
        elif phone_hand and gname == "arm_r":
            el_pt = (hx + 0.08, side_y * 1.02, z_chest - 0.14)
            hd_pt = (hx + 0.24, side_y * 0.28, z_chest - 0.05)
        elif leash_hand and gname == "arm_r":
            el_pt = (hx + 0.12, side_y * 1.02, z_waist + 0.12)
            hd_pt = (hx + 0.30, side_y * 0.82, z_waist - 0.04)
        elif security_guard and gname == "arm_r":
            # Authoritative raised palm stop-gesture arm!
            el_pt = (hx + 0.12, side_y * 1.05, z_shldr - 0.08)
            hd_pt = (hx + 0.24, side_y * 0.98, z_shldr + 0.12)
        else:
            el_pt = (hx + arm_swing * swing_s * 0.45, side_y * 1.06, z_shldr - arm_len * 0.48)
            hd_pt = (hx + arm_swing * swing_s, side_y * 1.04, z_shldr - arm_len * 0.96)

        if gname == "arm_r":
            right_hand_pt = hd_pt

        sleeve_mat = top_mat
        forearm_mat = skin_mat if (saree or head_ratio > 0.14) else top_mat

        def _emit_arm() -> None:
            mb.add_sphere(*sh_pt, r_uarm * 1.1, r_uarm * 1.1, r_uarm * 1.1, sleeve_mat, u_segs=8, v_segs=6)
            mb.add_tube([sh_pt, el_pt], [r_uarm, r_uarm * 0.86], 8, sleeve_mat)
            mb.add_tube([el_pt, hd_pt], [r_uarm * 0.84, r_wrist], 8, forearm_mat)
            mb.add_sphere(*hd_pt, r_wrist * 1.18, r_wrist * 0.92, r_wrist * 1.18, skin_mat, u_segs=8, v_segs=6)
            if saree:
                # Gold wrist bangles
                mb.add_cylinder(hd_pt[0], hd_pt[1], hd_pt[2] + 0.03, r_wrist * 1.12, r_wrist * 1.12, 0.025, 8, "saree_gold", axis="z")
            if phone_hand and gname == "arm_r":
                # Glowing smartphone held in hand
                mb.add_box(hd_pt[0] + 0.04, hd_pt[1], hd_pt[2] + 0.04, 0.015, 0.075, 0.145, "metal_dark", ry=-0.45)
                mb.add_box(hd_pt[0] + 0.032, hd_pt[1], hd_pt[2] + 0.042, 0.008, 0.064, 0.128, "led_cool", ry=-0.45)

        if gname in movable_parts:
            with mb.group(gname):
                _emit_arm()
            mb.add_joint(JointSpec(
                name=f"{gname}_joint",
                joint_type="revolute",
                parent_link="base_link",
                child_group=gname,
                pivot=sh_pt,
                axis=(0.0, 1.0, 0.0),
                lower=-1.60,
                upper=1.20,
                effort=40.0,
                velocity=3.0,
            ))
        else:
            _emit_arm()

    # Role-specific accessories
    if child_backpack:
        mb.add_box(offset_x - torso_rx - 0.055, 0.0, z_chest - 0.06, 0.10, shoulder_w * 0.60, H * 0.24, "safety_red")
    if delivery_rider:
        # Bulky insulated Swiggy/Zomato square delivery backpack (`bulky_insulated_backpack`)
        mb.add_box(offset_x - torso_rx - 0.13, 0.0, z_chest - 0.04, 0.26, 0.40, 0.48, "swiggy_orange")
        mb.add_box(offset_x - torso_rx - 0.264, 0.0, z_chest + 0.06, 0.010, 0.38, 0.06, "white_paint")
        for s in (-1.0, 1.0):
            mb.add_box(offset_x + 0.02, s * torso_ry * 0.62, z_chest, 0.22, 0.04, 0.36, "rubber_black")
    if security_guard:
        # Waist belt + brass buckle + security baton/lathi at left hip + silver epaulettes
        mb.add_cylinder(offset_x, 0.0, z_waist, torso_rx * 0.90, torso_rx * 0.90, 0.05, 12, "rubber_black", axis="z")
        mb.add_box(offset_x + torso_rx * 0.92, 0.0, z_waist, 0.02, 0.06, 0.05, "brass")
        mb.add_cylinder(offset_x + 0.04, +shldr_y * 0.95, z_hip - 0.10, 0.016, 0.016, 0.48, 8, "wood_dark", axis="z", ry=0.20)
        for s in (-1.0, 1.0):
            mb.add_box(hx, s * shldr_y * 0.80, z_shldr + 0.02, 0.05, 0.09, 0.016, "aluminum")
    if walker:
        # 4-legged tubular aluminum elderly walking frame (`human_elderly_walker`)
        wx_b, wx_f = offset_x + 0.16, offset_x + 0.40
        wy = 0.23
        wz = z_hip + 0.05
        mb.add_tube([(wx_b, +wy, 0.02), (wx_b, +wy, wz), (wx_f, +wy, wz), (wx_f, +wy, 0.02)], 0.014, 8, "aluminum")
        mb.add_tube([(wx_b, -wy, 0.02), (wx_b, -wy, wz), (wx_f, -wy, wz), (wx_f, -wy, 0.02)], 0.014, 8, "aluminum")
        mb.add_cylinder(wx_f, 0.0, wz - 0.04, 0.014, 0.014, wy * 2.0, 8, "aluminum", axis="y")
        mb.add_cylinder(wx_f, 0.0, wz * 0.48, 0.012, 0.012, wy * 2.0, 8, "aluminum", axis="y")
        for s in (-1.0, 1.0):
            mb.add_cylinder((wx_b + wx_f) * 0.5, s * wy, wz, 0.020, 0.020, 0.14, 8, "rubber_black", axis="x")
            for lx in (wx_b, wx_f):
                mb.add_cylinder(lx, s * wy, 0.018, 0.022, 0.018, 0.036, 8, "rubber_black", axis="z")

    cb.add_cylinder(offset_x, 0.0, H * 0.5, shoulder_w * 0.46, shoulder_w * 0.44, H, 10, top_mat, axis="z")
    return right_hand_pt


def build_human_toddler_2yr(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    _build_human_actor(
        mb, cb, height=0.85, shoulder_w=0.28, skin_mat="skin_indian_3", hair_mat="hair_black",
        top_mat="cloth_yellow", bottom_mat="cloth_sky", shoe_mat="safety_red",
        movable_parts=["leg_l", "leg_r"], stride=0.10, arm_swing=0.12, head_ratio=0.21,
    )


def build_human_child_7yr(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    _build_human_actor(
        mb, cb, height=1.20, shoulder_w=0.31, skin_mat="skin_indian_1", hair_mat="hair_black",
        top_mat="cloth_sky", bottom_mat="denim_blue", shoe_mat="white_paint",
        movable_parts=["leg_l", "leg_r", "arm_l", "arm_r"], stride=0.10, arm_swing=0.11, head_ratio=0.16,
        child_backpack=True,
    )


def build_human_adult_saree(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    _build_human_actor(
        mb, cb, height=1.60, shoulder_w=0.41, skin_mat="skin_indian_1", hair_mat="hair_black",
        top_mat="saree_gold", bottom_mat="saree_crimson", shoe_mat="wood_dark",
        movable_parts=["leg_l", "leg_r", "arm_l", "arm_r"], stride=0.10, arm_swing=0.12,
        saree=True,
    )


def build_human_adult_casual(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    _build_human_actor(
        mb, cb, height=1.76, shoulder_w=0.37, skin_mat="skin_indian_2", hair_mat="hair_black",
        top_mat="cloth_teal", bottom_mat="denim_blue", shoe_mat="white_paint",
        movable_parts=["leg_l", "leg_r", "arm_l", "arm_r"], stride=0.12, arm_swing=0.13,
        phone_hand=True,
    )


def build_human_elderly_walker(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    _build_human_actor(
        mb, cb, height=1.64, shoulder_w=0.43, skin_mat="skin_indian_1", hair_mat="hair_grey",
        top_mat="cloth_kurta", bottom_mat="trouser_khaki", shoe_mat="wood_dark",
        movable_parts=["leg_l", "leg_r"], stride=0.08, arm_swing=0.06,
        walker=True,
    )


def build_human_delivery_rider(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    _build_human_actor(
        mb, cb, height=1.74, shoulder_w=0.42, skin_mat="skin_indian_2", hair_mat="hair_black",
        top_mat="swiggy_orange", bottom_mat="plastic_dark", shoe_mat="rubber_black",
        movable_parts=["leg_l", "leg_r"], stride=0.10, arm_swing=0.11,
        delivery_rider=True,
    )


def build_human_security_guard(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    _build_human_actor(
        mb, cb, height=1.75, shoulder_w=0.40, skin_mat="skin_indian_2", hair_mat="hair_black",
        top_mat="cloth_navy", bottom_mat="plastic_dark", shoe_mat="rubber_black",
        movable_parts=["arm_r"], stride=0.11, arm_swing=0.10,
        security_guard=True,
    )


def _build_quadruped(
    mb: MeshBuilder,
    cb: MeshBuilder,
    length: float,
    width: float,
    height: float,
    coat_mat: str,
    accent_mat: str,
    movable_parts: list[str],
    offset_x: float = 0.0,
    is_cat: bool = False,
    collar_mat: str | None = None,
) -> Vec3:
    """Detailed anatomical 4-legged dog or cat facing +X, standing on Z=0. Returns collar coordinate."""
    L, W, H = length, width, height
    z_belly = H * (0.44 if not is_cat else 0.38)
    z_back = H * (0.76 if not is_cat else 0.72)
    z_mid = (z_belly + z_back) * 0.5
    body_l = L * 0.56
    r_y = W * 0.44

    # Lofted sculpted quadruped torso (rump -> tucked waist -> deep ribcage -> chest)
    segs = 12
    stations = [
        (offset_x - body_l * 0.52, r_y * 0.62, (z_back - z_belly) * 0.36, z_mid + 0.01),
        (offset_x - body_l * 0.36, r_y * 0.90, (z_back - z_belly) * 0.48, z_mid + 0.01),
        (offset_x - body_l * 0.04, r_y * 0.78, (z_back - z_belly) * 0.42, z_mid + 0.02),
        (offset_x + body_l * 0.28, r_y * 0.98, (z_back - z_belly) * 0.54, z_mid),
        (offset_x + body_l * 0.50, r_y * 0.66, (z_back - z_belly) * 0.40, z_mid + 0.02),
    ]
    rings = []
    for sx, ry, rz, cz in stations:
        rings.append([(sx, math.cos(2 * math.pi * i / segs) * ry, cz + math.sin(2 * math.pi * i / segs) * rz) for i in range(segs)])
    mb.add_loft(rings, coat_mat, cap_start=True, cap_end=True)

    # Neck + collar (if pet dog) + sculpted head + tapered snout + black nose + ears
    neck_base = (offset_x + body_l * 0.36, 0.0, z_back - 0.02)
    head_c = (offset_x + body_l * 0.54, 0.0, H * (0.84 if not is_cat else 0.78))
    collar_pt = ((neck_base[0] + head_c[0]) * 0.5, 0.0, (neck_base[2] + head_c[2]) * 0.5)
    mb.add_tube([neck_base, head_c], [r_y * 0.72, r_y * 0.56], 10, coat_mat)
    if collar_mat:
        mb.add_torus(collar_pt[0], 0.0, collar_pt[2], r_y * 0.68, 0.012, 12, 6, collar_mat, axis="z", rot=(0.0, 0.55, 0.0))

    hr = W * (0.34 if not is_cat else 0.38)
    mb.add_sphere(*head_c, hr * 1.15, hr * 0.94, hr * 0.96, coat_mat, u_segs=10, v_segs=8)
    snout_l = hr * (1.25 if not is_cat else 0.65)
    mb.add_cylinder(head_c[0] + hr * 0.85, 0.0, head_c[2] - hr * 0.14, hr * 0.52, hr * 0.34, snout_l, 10, accent_mat, axis="x", ry=0.14)
    mb.add_sphere(head_c[0] + hr * 0.85 + snout_l * 0.52, 0.0, head_c[2] - hr * 0.18, hr * 0.18, hr * 0.22, hr * 0.16, "rubber_black", u_segs=6, v_segs=4)
    # Eyes + upright/semi-pointed ears
    for s in (-1.0, 1.0):
        mb.add_sphere(head_c[0] + hr * 0.72, s * hr * 0.48, head_c[2] + hr * 0.20, hr * 0.14, hr * 0.14, hr * 0.14, "rubber_black", u_segs=6, v_segs=4)
        mb.add_cylinder(
            head_c[0] - hr * 0.12, s * hr * 0.62, head_c[2] + hr * 0.95,
            hr * 0.34, hr * 0.05, hr * (0.95 if not is_cat else 0.85), 6, accent_mat, axis="z", rx=s * 0.22,
        )

    # 4 Articulated legs + paws resting on Z=0
    leg_r = W * 0.15
    paw_h = max(0.018, H * 0.065)
    leg_defs = [
        ("leg_fl", offset_x + body_l * 0.32, +r_y * 0.72, +0.02),
        ("leg_fr", offset_x + body_l * 0.32, -r_y * 0.72, -0.02),
        ("leg_rl", offset_x - body_l * 0.36, +r_y * 0.72, -0.03),
        ("leg_rr", offset_x - body_l * 0.36, -r_y * 0.72, +0.02),
    ]
    for gname, lx, ly, step in leg_defs:
        top_pt = (lx, ly, z_mid - 0.02)
        mid_pt = (lx + step * 0.4, ly, z_belly * 0.55)
        bot_pt = (lx + step, ly, paw_h)

        def _emit_leg() -> None:
            mb.add_tube([top_pt, mid_pt, bot_pt], [leg_r * 1.15, leg_r * 0.85, leg_r * 0.74], 8, coat_mat)
            mb.add_sphere(bot_pt[0] + leg_r * 0.4, ly, paw_h * 0.5, leg_r * 1.35, leg_r * 0.95, paw_h * 0.5, accent_mat, u_segs=6, v_segs=4)

        if gname in movable_parts:
            with mb.group(gname):
                _emit_leg()
            mb.add_joint(JointSpec(f"{gname}_joint", "revolute", "base_link", gname, top_pt, (0.0, 1.0, 0.0), -0.65, 0.65, 25.0, 4.0))
        else:
            _emit_leg()

    # Curved tail (sickle tail for Indie dog, upright S-tail for cat!)
    t_root = (offset_x - body_l * 0.48, 0.0, z_back - 0.03)
    if is_cat:
        tail_pts = [
            t_root,
            (t_root[0] - L * 0.14, 0.0, z_back + 0.02),
            (t_root[0] - L * 0.22, 0.0, H * 0.96),
            (t_root[0] - L * 0.26, 0.0, H * 0.98),
        ]
    else:
        tail_pts = [
            t_root,
            (t_root[0] - L * 0.14, 0.0, z_back - 0.05),
            (t_root[0] - L * 0.22, 0.0, z_back + 0.04),
            (t_root[0] - L * 0.19, 0.0, z_back + 0.12),
        ]
    if "tail" in movable_parts:
        with mb.group("tail"):
            mb.add_tube(tail_pts, [leg_r * 0.75, leg_r * 0.65, leg_r * 0.55, leg_r * 0.40], 8, accent_mat)
        mb.add_joint(JointSpec("tail_joint", "revolute", "base_link", "tail", t_root, (0.0, 0.0, 1.0), -0.8, 0.8, 5.0, 4.0))
    else:
        mb.add_tube(tail_pts, [leg_r * 0.75, leg_r * 0.65, leg_r * 0.55, leg_r * 0.40], 8, accent_mat)

    cb.add_box(offset_x, 0.0, H * 0.48, L * 0.92, W * 0.90, H * 0.90, coat_mat)
    return collar_pt


def build_stray_dog_indian(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    _build_quadruped(
        mb, cb, length=0.88, width=0.30, height=0.54,
        coat_mat="fur_indie_tan", accent_mat="fur_brown_dark",
        movable_parts=["leg_fl", "leg_fr", "leg_rl", "leg_rr"],
    )


def build_society_cat(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    _build_quadruped(
        mb, cb, length=0.52, width=0.18, height=0.28,
        coat_mat="fur_cat_ginger", accent_mat="fur_cream",
        movable_parts=["tail"], is_cat=True,
    )


def build_pet_dog_leash_pair(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Full adult resident + pet dog ~1.8m ahead connected by a taut visible leash cord (2.40x0.50x1.70m)."""
    # Owner walking at x = -0.94
    hand_pt = _build_human_actor(
        mb, cb, height=1.70, shoulder_w=0.46, skin_mat="skin_indian_1", hair_mat="hair_black",
        top_mat="cloth_sky", bottom_mat="trouser_khaki", shoe_mat="white_paint",
        movable_parts=[], offset_x=-0.94, stride=0.15, arm_swing=0.16, leash_hand=True,
    )
    assert hand_pt is not None
    # Retractable plastic leash handle gripped in owner's right hand
    mb.add_box(hand_pt[0] + 0.05, hand_pt[1], hand_pt[2], 0.12, 0.04, 0.08, "safety_red")
    # Pet golden dog walking ~1.78m ahead at x = +0.80
    collar_pt = _build_quadruped(
        mb, cb, length=0.82, width=0.28, height=0.54,
        coat_mat="fur_cream", accent_mat="fur_indie_tan",
        movable_parts=[], offset_x=+0.80, collar_mat="safety_red",
    )
    # Taut slightly sagging visible leash cord connecting hand to dog collar (`invisible_retractable_leash_barrier`)
    leash_pts: list[Vec3] = []
    start = (hand_pt[0] + 0.10, hand_pt[1], hand_pt[2])
    for i in range(13):
        t = i / 12.0
        sag = -0.09 * 4.0 * t * (1.0 - t)
        leash_pts.append((
            start[0] + (collar_pt[0] - start[0]) * t,
            start[1] + (collar_pt[1] - start[1]) * t,
            start[2] + (collar_pt[2] - start[2]) * t + sag,
        ))
    mb.add_tube(leash_pts, 0.006, 6, "safety_red")
    # Include thin collision bar along the leash span so physics models the leash barrier!
    mid = leash_pts[len(leash_pts) // 2]
    cb.add_box(mid[0], mid[1], mid[2], 1.45, 0.04, 0.06, "safety_red", ry=0.28)


# =============================================================================
# 7. CATEGORY 4: CORRIDOR PROPS BUILDERS (7 ASSETS)
# =============================================================================
def build_wooden_shoe_rack(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Sheesham/teak wood corridor shoe rack (0.85x0.36x0.92m) with 3 shelves stocked with shoes."""
    L, W, H = 0.85, 0.36, 0.92
    # 4 corner legs + side panels + back slatted panel + top shelf with lip
    for sx in (-L * 0.5 + 0.025, L * 0.5 - 0.025):
        mb.add_box(sx, 0.0, 0.49, 0.028, W - 0.02, 0.82, "teak_wood")
        for sy in (-W * 0.5 + 0.025, W * 0.5 - 0.025):
            mb.add_box(sx, sy, 0.04, 0.038, 0.038, 0.08, "wood_dark")
    # Back slats (at y = -W/2)
    for sz in (0.20, 0.40, 0.60, 0.78):
        mb.add_box(0.0, -W * 0.5 + 0.015, sz, L - 0.04, 0.014, 0.09, "wood_dark")
    # Top board + raised back-lip trim reaching H=0.92
    mb.add_box(0.0, 0.0, 0.89, L, W, 0.028, "teak_wood")
    mb.add_box(0.0, -W * 0.5 + 0.012, 0.912, L, 0.020, 0.018, "wood_dark")
    # 3 interior shoe shelves
    shelf_zs = (0.12, 0.38, 0.64)
    for sz in shelf_zs:
        mb.add_box(0.0, 0.0, sz, L - 0.04, W - 0.04, 0.022, "teak_wood")

    # 6 pairs of sculpted shoes/sneakers sitting naturally on the shelves!
    shoe_styles = [
        (0.12, -0.26, "white_paint", "rubber_black"),
        (0.12, +0.02, "cloth_navy", "white_paint"),
        (0.12, +0.26, "wood_dark", "rubber_black"),
        (0.38, -0.24, "safety_red", "white_paint"),
        (0.38, +0.10, "plastic_dark", "plastic_grey"),
        (0.64, -0.18, "cloth_teal", "white_paint"),
        (0.64, +0.18, "terracotta", "rubber_black"),
    ]
    for sz, sx, upper_m, sole_m in shoe_styles:
        for pair_dx in (-0.048, +0.048):
            px = sx + pair_dx
            mb.add_box(px, +0.02, sz + 0.024, 0.082, 0.24, 0.024, sole_m)
            mb.add_box(px, +0.01, sz + 0.056, 0.076, 0.18, 0.044, upper_m)
            mb.add_sphere(px, +0.11, sz + 0.046, 0.036, 0.042, 0.024, upper_m, u_segs=6, v_segs=4)

    cb.add_box(0.0, 0.0, H * 0.5, L, W, H, "teak_wood")


def build_loose_chappals_cluster(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Cluster of 3 pairs (6 individual Indian chappals/flip-flops) scattered at angles (0.60x0.45x0.08m)."""
    def add_chappal(cx: float, cy: float, yaw: float, sole_m: str, strap_m: str, is_flipflop: bool) -> None:
        # Contoured ergonomic foot-bed sole (2D oval polygon extruded Z=0..0.020)
        sole_poly = [
            (-0.125, -0.034), (-0.04, -0.044), (+0.07, -0.048), (+0.125, -0.024),
            (+0.130, +0.016), (+0.08, +0.048), (-0.04, +0.042), (-0.125, +0.030),
        ]
        mb.add_prism(sole_poly, 0.0, 0.018, sole_m, axis="z", offset=(cx, cy, 0.0), rot=(0.0, 0.0, yaw))
        if is_flipflop:
            # Classic Indian Hawaii Y-shaped rubber toe strap!
            for s in (-1.0, 1.0):
                p0 = _vadd(_rot_xyz((+0.078, 0.0, 0.018), 0.0, 0.0, yaw), (cx, cy, 0.0))
                p1 = _vadd(_rot_xyz((+0.055, s * 0.018, 0.068), 0.0, 0.0, yaw), (cx, cy, 0.0))
                p2 = _vadd(_rot_xyz((-0.020, s * 0.044, 0.018), 0.0, 0.0, yaw), (cx, cy, 0.0))
                mb.add_tube([p0, p1, p2], 0.0085, 6, strap_m)
        else:
            # Broad arched Kolhapuri / slide vamp strap
            p0 = _vadd(_rot_xyz((+0.035, -0.045, 0.016), 0.0, 0.0, yaw), (cx, cy, 0.0))
            p1 = _vadd(_rot_xyz((+0.035, -0.025, 0.074), 0.0, 0.0, yaw), (cx, cy, 0.0))
            p2 = _vadd(_rot_xyz((+0.035, +0.025, 0.074), 0.0, 0.0, yaw), (cx, cy, 0.0))
            p3 = _vadd(_rot_xyz((+0.035, +0.045, 0.016), 0.0, 0.0, yaw), (cx, cy, 0.0))
            mb.add_tube([p0, p1, p2, p3], 0.016, 6, strap_m)

    # 3 realistic pairs scattered naturally across 0.60 x 0.45m doorway zone
    add_chappal(-0.17, +0.13, +0.28, "white_paint", "cloth_sky", True)     # Blue-white Hawaii left
    add_chappal(-0.15, +0.01, +0.12, "white_paint", "cloth_sky", True)     # Blue-white Hawaii right
    add_chappal(+0.16, +0.14, -0.42, "teak_wood", "wood_dark", False)      # Leather chappal left
    add_chappal(+0.18, +0.02, -0.22, "teak_wood", "wood_dark", False)      # Leather chappal right
    add_chappal(-0.02, -0.15, +0.85, "rubber_black", "safety_red", False)  # Sport slide left
    add_chappal(+0.14, -0.16, +0.52, "rubber_black", "safety_red", False)  # Sport slide right
    cb.add_box(0.0, 0.0, 0.04, 0.58, 0.44, 0.08, "rubber_black")


def build_potted_plant_tulsi(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Terracotta pot with drainage saucer, dark soil, branching Tulsi stems & leafy green foliage (0.42x0.42x0.82m)."""
    # Drainage saucer + lofted flared Indian terracotta clay pot with rolled lip (z=0..0.34m)
    mb.add_cylinder(0.0, 0.0, 0.015, 0.13, 0.155, 0.030, 14, "terracotta", axis="z")
    segs = 16
    pot_profile = [
        (0.025, 0.115), (0.14, 0.140), (0.28, 0.175),
        (0.30, 0.192), (0.335, 0.194), (0.340, 0.176), (0.30, 0.168),
    ]
    pot_rings = [
        [(math.cos(2 * math.pi * i / segs) * r, math.sin(2 * math.pi * i / segs) * r, z) for i in range(segs)]
        for z, r in pot_profile
    ]
    mb.add_loft(pot_rings, "terracotta", cap_start=True, cap_end=False)
    # Dark potting soil bed inside pot
    mb.add_cylinder(0.0, 0.0, 0.295, 0.165, 0.168, 0.04, 14, "soil_dark", axis="z")

    # Branching woody Tulsi stems + lush multi-angled overlapping leaves + manjari spikes up to z=0.82m
    rng = random.Random(108)
    branches = [
        [(0.0, 0.0, 0.30), (0.01, 0.01, 0.50), (0.02, -0.02, 0.72), (0.01, -0.01, 0.80)],
        [(0.0, 0.0, 0.34), (+0.08, +0.06, 0.48), (+0.15, +0.11, 0.64)],
        [(0.0, 0.0, 0.35), (-0.09, +0.05, 0.49), (-0.16, +0.10, 0.62)],
        [(0.0, 0.0, 0.34), (+0.07, -0.09, 0.46), (+0.14, -0.15, 0.60)],
        [(0.0, 0.0, 0.36), (-0.08, -0.08, 0.50), (-0.15, -0.14, 0.65)],
        [(0.0, 0.0, 0.40), (+0.11, 0.0, 0.56), (+0.18, +0.02, 0.70)],
        [(0.0, 0.0, 0.42), (-0.10, +0.01, 0.58), (-0.16, -0.02, 0.72)],
        [(0.0, 0.0, 0.38), (0.0, +0.12, 0.54), (+0.02, +0.18, 0.67)],
        [(0.0, 0.0, 0.38), (-0.01, -0.11, 0.53), (-0.02, -0.18, 0.66)],
    ]
    for br in branches:
        mb.add_tube(br, [0.012 - 0.0025 * i for i in range(len(br))], 6, "wood_dark")
        # Crisp folded botanical diamond Tulsi leaves (double-sided 4-tri blades -> rich canopy under 1,200 tris!)
        for node in br[1:]:
            for _ in range(5):
                ang = rng.uniform(0, 2 * math.pi)
                pitch = rng.uniform(-0.45, 0.55)
                roll = rng.uniform(-0.35, 0.35)
                ox = node[0] + math.cos(ang) * rng.uniform(0.012, 0.036)
                oy = node[1] + math.sin(ang) * rng.uniform(0.012, 0.036)
                oz = min(0.79, node[2] + rng.uniform(-0.025, 0.030))
                lmat = "leaf_green" if rng.random() < 0.62 else "leaf_tulsi_dark"
                ll, lw, arch = 0.072, 0.026, 0.009
                p_base = _vadd(_rot_xyz((0.0, 0.0, 0.0), roll, pitch, ang), (ox, oy, oz))
                p_l = _vadd(_rot_xyz((ll * 0.45, +lw, arch), roll, pitch, ang), (ox, oy, oz))
                p_tip = _vadd(_rot_xyz((ll, 0.0, -arch * 0.4), roll, pitch, ang), (ox, oy, oz))
                p_r = _vadd(_rot_xyz((ll * 0.45, -lw, arch), roll, pitch, ang), (ox, oy, oz))
                # Upper and lower leaf surfaces for clean double-sided shading
                mb.add_quad(lmat, p_base, p_r, p_tip, p_l)
                mb.add_quad(lmat, p_base, p_l, p_tip, p_r)
        # Upright Tulsi manjari floral spike at tip
        tip = br[-1]
        mb.add_cylinder(tip[0], tip[1], min(0.79, tip[2] + 0.03), 0.007, 0.003, 0.06, 6, "leaf_tulsi_dark", axis="z")

    cb.add_cylinder(0.0, 0.0, 0.17, 0.14, 0.19, 0.34, 10, "terracotta", axis="z")
    cb.add_cylinder(0.0, 0.0, 0.58, 0.19, 0.16, 0.48, 10, "leaf_green", axis="z")


def build_rangoli_kolam_decal(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Crisp multi-color lotus/star Rangoli & Kolam PNG decal + 4 sculpted low-relief corner clay diyas (1.10x1.10x0.004m)."""
    tex = _gen_rangoli_texture(asset_dir / "rangoli_albedo.png")
    rmat = mb.register_material(MaterialDef("rangoli_mat", (1.0, 1.0, 1.0), (0.08, 0.08, 0.08), 16.0, map_kd=tex.name))
    # Ultra-thin base backing + mapped top quad (z=0.0..0.0018m)
    mb.add_box(0.0, 0.0, 0.0008, 1.10, 1.10, 0.0016, "vitrified_floor")
    mb.add_quad_decal(0.0, 0.0, 0.0018, 1.08, 1.08, rmat, facing="+z")
    # 4 corner low-relief terracotta clay diyas with glowing warm flame tips (strictly within z=0.004m!)
    for sx in (-0.44, +0.44):
        for sy in (-0.44, +0.44):
            mb.add_cylinder(sx, sy, 0.0020, 0.032, 0.044, 0.0036, 10, "terracotta", axis="z")
            mb.add_cylinder(sx, sy, 0.0034, 0.022, 0.012, 0.0012, 8, "flame_gold", axis="z")
    cb.add_box(0.0, 0.0, 0.002, 1.10, 1.10, 0.004, "terracotta")


def build_delivery_boxes_milkbag(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Doorstep Amazon/Flipkart cardboard parcels + blue-white morning milk pouch bag (0.55x0.42x0.46m)."""
    # Main large corrugated cardboard parcel (-0.08, -0.02, z=0..0.28)
    mb.add_box(-0.07, -0.02, 0.14, 0.38, 0.34, 0.28, "cardboard")
    mb.add_box(-0.07, -0.02, 0.282, 0.38, 0.055, 0.004, "plywood")        # Center packing tape
    mb.add_box(-0.04, +0.08, 0.283, 0.11, 0.08, 0.004, "white_paint")     # Shipping barcode label
    # Smaller angled parcel stacked on top (z=0.28..0.46m!)
    mb.add_box(-0.08, -0.03, 0.37, 0.26, 0.22, 0.18, "cardboard", rz=0.24)
    mb.add_box(-0.08, -0.03, 0.461, 0.26, 0.042, 0.003, "plywood", rz=0.24)
    # Soft blue-and-white morning milk bag + 2 pillow-shaped milk pouches beside the box!
    mb.add_box(+0.20, +0.06, 0.13, 0.14, 0.24, 0.26, "milk_blue", rz=-0.12)
    mb.add_tube([(+0.20, -0.02, 0.25), (+0.20, +0.06, 0.33), (+0.20, +0.14, 0.25)], 0.008, 6, "white_paint")
    mb.add_sphere(+0.18, -0.14, 0.055, 0.09, 0.065, 0.052, "white_paint", u_segs=8, v_segs=6, rot=(0.0, 0.0, 0.3))
    mb.add_box(+0.18, -0.14, 0.095, 0.08, 0.05, 0.012, "milk_blue", rz=0.3)

    cb.add_box(0.0, 0.0, 0.23, 0.54, 0.41, 0.46, "cardboard")


def build_kids_tricycle_stroller(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Bright red/yellow kids' tricycle with thin tubular steel frame, spoked wheels & push handle (0.82x0.52x0.72m)."""
    # Front wheel (r=0.14 at x=+0.26) + 2 spoked rear wheels (r=0.12 at x=-0.26, y=±0.22)
    mb.add_wheel(+0.26, 0.0, 0.14, 0.14, 0.048, "rubber_black", "hazard_yellow", "metal_dark", spokes=6)
    mb.add_wheel(-0.26, +0.22, 0.12, 0.12, 0.044, "rubber_black", "hazard_yellow", "metal_dark", spokes=6)
    mb.add_wheel(-0.26, -0.22, 0.12, 0.12, 0.044, "rubber_black", "hazard_yellow", "metal_dark", spokes=6)
    # Front pedals + cranks
    for s in (-1.0, 1.0):
        mb.add_box(+0.26 + s * 0.05, s * 0.075, 0.14 + s * 0.03, 0.05, 0.05, 0.016, "plastic_dark")

    # Tubular red steel frame: front steering fork, main down-tube, rear axle bar, handlebar!
    mb.add_tube([(+0.26, 0.0, 0.14), (+0.18, 0.0, 0.52)], 0.016, 8, "safety_red")
    mb.add_tube([(+0.20, 0.0, 0.40), (-0.02, 0.0, 0.24), (-0.26, 0.0, 0.16)], 0.018, 8, "safety_red")
    mb.add_cylinder(-0.26, 0.0, 0.12, 0.012, 0.012, 0.46, 8, "steel_brushed", axis="y")
    mb.add_tube([(+0.18, -0.22, 0.54), (+0.18, 0.0, 0.52), (+0.18, +0.22, 0.54)], 0.013, 8, "chrome")
    for s in (-1.0, 1.0):
        mb.add_cylinder(+0.18, s * 0.21, 0.54, 0.018, 0.018, 0.08, 8, "hazard_yellow", axis="y")
    mb.add_sphere(+0.18, +0.10, 0.555, 0.024, 0.024, 0.018, "chrome", u_segs=8, v_segs=5)  # Bell

    # Contoured blue kids' bucket seat + backrest + rear plastic toy basket
    mb.add_box(-0.04, 0.0, 0.30, 0.22, 0.22, 0.045, "cloth_sky")
    mb.add_box(-0.15, 0.0, 0.42, 0.04, 0.22, 0.22, "cloth_sky", ry=-0.18)
    mb.add_box(-0.28, 0.0, 0.23, 0.16, 0.28, 0.12, "hazard_yellow")
    # Upright rear parent push-handle reaching z=0.72m!
    mb.add_tube([(-0.26, 0.0, 0.16), (-0.36, 0.0, 0.48), (-0.40, 0.0, 0.70)], 0.013, 8, "steel_brushed")
    mb.add_cylinder(-0.40, 0.0, 0.705, 0.016, 0.016, 0.24, 8, "rubber_black", axis="y")

    cb.add_box(0.0, 0.0, 0.36, 0.80, 0.50, 0.70, "safety_red")


def build_fire_hose_cabinet(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Signal-red corridor fire hose cabinet (0.28x0.75x0.90m) with glass doors & coiled hose reel inside."""
    D, W, H = 0.28, 0.75, 0.90
    # Outer powder-coated signal-red steel cabinet box (open front recess facing +X!)
    mb.add_box(-0.12, 0.0, H * 0.5, 0.03, W, H, "safety_red")
    mb.add_box(0.0, -W * 0.5 + 0.02, H * 0.5, D, 0.04, H, "safety_red")
    mb.add_box(0.0, +W * 0.5 - 0.02, H * 0.5, D, 0.04, H, "safety_red")
    mb.add_box(0.0, 0.0, 0.02, D, W, 0.04, "safety_red")
    mb.add_box(0.0, 0.0, H - 0.02, D, W, 0.04, "safety_red")
    # White header banner strip across top front
    mb.add_box(+0.132, 0.0, H - 0.08, 0.016, W - 0.08, 0.09, "white_paint")

    # Visible coiled red fire hose reel & brass jet nozzle inside the cabinet!
    mb.add_torus(-0.02, -0.14, 0.46, 0.16, 0.055, 16, 8, "pipe_fire_red", axis="x")
    mb.add_cylinder(-0.02, -0.14, 0.46, 0.06, 0.06, 0.12, 10, "metal_dark", axis="x")
    mb.add_cylinder(-0.02, +0.20, 0.36, 0.028, 0.014, 0.32, 8, "brass", axis="z")
    mb.add_cylinder(-0.02, +0.20, 0.18, 0.042, 0.042, 0.09, 10, "brass", axis="x")  # Landing valve

    # Front framed double glass doors (+X face at x=+0.128) + chrome handle latch
    mb.add_box(+0.128, 0.0, 0.42, 0.016, 0.035, 0.74, "safety_red")
    for s in (-1.0, 1.0):
        mb.add_box(+0.128, s * 0.18, 0.42, 0.012, 0.28, 0.62, "glass_clear")
    mb.add_box(+0.140, +0.02, 0.44, 0.014, 0.025, 0.11, "chrome")
    cb.add_box(0.0, 0.0, H * 0.5, D, W, H, "safety_red")


# =============================================================================
# 8. CATEGORY 5: SOCIETY PROPS BUILDERS (9 ASSETS)
# =============================================================================
def build_society_barricade_steel(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Welded Indian gated society steel barricade (1.80x0.65x1.15m) with A-frame legs & reflective board."""
    L, W, H = 1.80, 0.65, 1.15
    sign_tex = _gen_barricade_sign_texture(asset_dir / "barricade_sign.png")
    smat = mb.register_material(MaterialDef("barricade_sign_mat", (0.96, 0.96, 0.96), (0.4, 0.4, 0.4), 80.0, map_kd=sign_tex.name))

    # Twin A-frame steel legs at x = ±0.84 with rubber feet/wheels
    for sx in (-0.86, +0.86):
        mb.add_tube([(sx, -0.31, 0.04), (sx, -0.14, 0.56), (sx, 0.0, 1.12), (sx, +0.14, 0.56), (sx, +0.31, 0.04)], 0.022, 8, "locker_navy")
        mb.add_cylinder(sx, 0.0, 0.18, 0.018, 0.018, 0.52, 8, "locker_navy", axis="y")
        for sy in (-0.30, +0.30):
            mb.add_cylinder(sx, sy, 0.032, 0.032, 0.032, 0.036, 10, "rubber_black", axis="x")

    # Top arched safety rail + lower horizontal crossbar
    mb.add_cylinder(0.0, 0.0, 1.12, 0.022, 0.022, L - 0.04, 10, "locker_navy", axis="x")
    mb.add_cylinder(0.0, 0.0, 0.28, 0.018, 0.018, L - 0.04, 10, "safety_red", axis="x")
    # Center painted metal signboard with front & back retroreflective signage!
    mb.add_box(0.0, 0.0, 0.72, 1.66, 0.032, 0.56, "locker_navy")
    mb.add_quad_decal(0.0, +0.020, 0.72, 1.60, 0.52, smat, facing="+y")
    mb.add_quad_decal(0.0, -0.020, 0.72, 1.60, 0.52, smat, facing="-y")
    # Lower reflective red-white striped crossbar
    for k in range(8):
        bx = -0.735 + k * 0.21
        mb.add_box(bx, 0.0, 0.36, 0.20, 0.028, 0.09, "safety_red" if k % 2 == 0 else "white_paint")

    cb.add_box(0.0, 0.0, H * 0.5, L, W, H, "locker_navy")


def build_traffic_cone_set(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """High-vis orange PVC traffic safety cone (0.36x0.36x0.72m) with rubber base & 2 white reflective sleeves."""
    # Weighted square black rubber base with beveled lip
    mb.add_box(0.0, 0.0, 0.022, 0.36, 0.36, 0.044, "rubber_black")
    mb.add_box(0.0, 0.0, 0.052, 0.30, 0.30, 0.018, "safety_orange")
    # Tapered orange PVC cone body + 2 bright white retroreflective collar bands
    mb.add_cylinder(0.0, 0.0, 0.175, 0.132, 0.104, 0.23, 16, "safety_orange", axis="z")
    mb.add_cylinder(0.0, 0.0, 0.340, 0.105, 0.091, 0.10, 16, "white_paint", axis="z")
    mb.add_cylinder(0.0, 0.0, 0.435, 0.090, 0.078, 0.09, 16, "safety_orange", axis="z")
    mb.add_cylinder(0.0, 0.0, 0.530, 0.079, 0.065, 0.10, 16, "white_paint", axis="z")
    mb.add_cylinder(0.0, 0.0, 0.650, 0.064, 0.044, 0.14, 16, "safety_orange", axis="z")
    cb.add_cylinder(0.0, 0.0, 0.36, 0.18, 0.05, 0.72, 10, "safety_orange", axis="z")


def build_wet_floor_aframe(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Folding yellow A-frame CAUTION WET FLOOR board (0.32x0.34x0.64m) with printed caution icons."""
    tex = _gen_caution_wet_floor_texture(asset_dir / "caution_sign.png")
    cmat = mb.register_material(MaterialDef("wet_floor_mat", (0.98, 0.98, 0.98), (0.35, 0.35, 0.35), 72.0, map_kd=tex.name))
    tilt = 0.22  # ~12.6 deg A-frame splay (0.64 * sin(0.22) * 2 = ~0.28m + thickness -> ~0.32m!)
    # Front and back angled yellow boards
    for s in (-1.0, 1.0):
        mb.add_box(s * 0.082, 0.0, 0.315, 0.018, 0.33, 0.63, "hazard_yellow", ry=-s * tilt)
        mb.add_quad_decal(s * 0.094, 0.0, 0.315, 0.29, 0.48, cmat, facing="+x" if s > 0 else "-x", ry=-s * tilt)
    # Top hinge cap & carry handle cutout bar
    mb.add_box(0.0, 0.0, 0.632, 0.052, 0.34, 0.022, "hazard_yellow")
    # Center foldable hinge brace
    mb.add_box(0.0, 0.0, 0.24, 0.18, 0.26, 0.014, "plastic_dark")
    cb.add_box(0.0, 0.0, 0.32, 0.32, 0.34, 0.64, "hazard_yellow")


def build_speed_breaker_rubber(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """6.0m modular alternating black-and-yellow Indian driveway rubber speed hump (0.38x6.00x0.075m)."""
    D, W, H = 0.38, 6.00, 0.075
    # Smooth parabolic/trapezoidal rubber hump profile extruded across 12 alternating segments!
    profile = [
        (-D * 0.50, 0.0),
        (+D * 0.50, 0.0),
        (+D * 0.42, H * 0.45),
        (+D * 0.24, H * 0.90),
        (+D * 0.08, H),
        (-D * 0.08, H),
        (-D * 0.24, H * 0.90),
        (-D * 0.42, H * 0.45),
    ]
    n_segs = 12
    seg_w = (W - 0.24) / n_segs
    for i in range(n_segs):
        y0 = -W * 0.5 + 0.12 + i * seg_w
        y1 = y0 + seg_w - 0.004
        mat = "hazard_yellow" if i % 2 == 0 else "rubber_black"
        mb.add_prism(profile, y0, y1, mat, axis="y")
        # Recessed cat's-eye glass reflectors on yellow segments
        if i % 2 == 0:
            ym = (y0 + y1) * 0.5
            mb.add_box(+D * 0.30, ym, H * 0.72, 0.026, 0.065, 0.014, "headlight_led", ry=0.45)
            mb.add_box(-D * 0.30, ym, H * 0.72, 0.026, 0.065, 0.014, "headlight_led", ry=-0.45)
    # Tapered rounded yellow rubber end caps (strictly staying within H = 0.075m!)
    cap_profile = [
        (-D * 0.44, 0.0), (+D * 0.44, 0.0), (+D * 0.34, H * 0.45),
        (+D * 0.16, H * 0.85), (-D * 0.16, H * 0.85), (-D * 0.34, H * 0.45),
    ]
    mb.add_prism(cap_profile, -W * 0.50, -W * 0.50 + 0.12, "hazard_yellow", axis="y")
    mb.add_prism(cap_profile, +W * 0.50 - 0.12, +W * 0.50, "hazard_yellow", axis="y")
    cb.add_prism(profile, -W * 0.5, W * 0.5, "rubber_black", axis="y")


def build_water_tanker_hose(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """4.20m snaking corrugated blue-grey rubber water tanker delivery hose with brass couplings (4.20x0.14x0.10m)."""
    L = 4.20
    r = 0.046
    pts: list[Vec3] = []
    n_pts = 28
    for i in range(n_pts):
        t = i / (n_pts - 1)
        x = -L * 0.488 + t * (L * 0.976)
        y = 0.022 * math.sin(t * math.pi * 2.5)
        pts.append((x, y, r))
    mb.add_tube(pts, r, 10, "hose_blue")
    # Corrugated reinforcing hose collar rings along length
    for i in range(2, n_pts - 2, 3):
        p = pts[i]
        mb.add_cylinder(p[0], p[1], p[2], r + 0.003, r + 0.003, 0.024, 10, "metal_dark", axis="x")
    # Heavy brass camlock couplings at both ends
    for p in (pts[0], pts[-1]):
        mb.add_cylinder(p[0], p[1], p[2], r + 0.004, r + 0.004, 0.09, 10, "brass", axis="x")
    cb.add_box(0.0, 0.0, r, L, 0.14, r * 2.0, "hose_blue")


def build_ev_wallbox_and_cable(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """7.4kW basement EV wallbox charger pedestal + draped black floor charging cable & gun (1.60x0.50x1.40m)."""
    # Sleek charcoal/white EV charging pedestal/wallbox standing at x = -0.66 (z = 0..1.40m!)
    wx = -0.66
    mb.add_box(wx, 0.0, 0.02, 0.28, 0.34, 0.04, "metal_dark")            # Anchored floor flange
    mb.add_box(wx, 0.0, 0.66, 0.14, 0.20, 1.24, "metal_dark")            # Pedestal column
    mb.add_box(wx + 0.05, 0.0, 1.15, 0.16, 0.34, 0.50, "white_paint")    # Wallbox charger housing (top=1.40m)
    mb.add_box(wx + 0.128, 0.0, 1.18, 0.016, 0.26, 0.28, "plastic_dark") # Glossy front face
    mb.add_box(wx + 0.138, 0.0, 1.28, 0.010, 0.20, 0.032, "led_green")   # Glowing green EV status LED bar
    mb.add_box(wx + 0.138, 0.0, 1.15, 0.010, 0.16, 0.12, "led_cool")     # LCD charging status screen
    mb.add_cylinder(wx + 0.135, 0.0, 0.96, 0.038, 0.038, 0.05, 10, "metal_dark", axis="x")  # Socket outlet

    # Thick black EV Type-2 charging cable draping smoothly onto floor and snaking out to x=+0.76 (`floor_cable_hazard`!)
    cable_pts = [
        (wx + 0.14, 0.0, 0.96),
        (wx + 0.22, +0.08, 0.72),
        (wx + 0.24, +0.16, 0.36),
        (wx + 0.34, +0.22, 0.045),
        (wx + 0.56, +0.23, 0.022),
        (wx + 0.84, +0.02, 0.022),
        (wx + 1.10, -0.22, 0.022),
        (wx + 1.28, -0.06, 0.032),
        (wx + 1.32, -0.02, 0.048),
    ]
    mb.add_tube(cable_pts, 0.018, 8, "rubber_black")
    # Sculpted Type-2 EV charging pistol connector resting on basement floor at end of cable!
    end = cable_pts[-1]
    mb.add_box(end[0] + 0.05, end[1], 0.058, 0.14, 0.065, 0.085, "plastic_dark")
    mb.add_cylinder(end[0] + 0.12, end[1], 0.062, 0.034, 0.032, 0.08, 10, "metal_dark", axis="x")
    mb.add_box(end[0] + 0.02, end[1], 0.082, 0.09, 0.03, 0.03, "led_green")

    cb.add_box(wx + 0.03, 0.0, 0.70, 0.34, 0.36, 1.40, "metal_dark")
    cb.add_box(+0.16, 0.0, 0.04, 1.25, 0.48, 0.08, "rubber_black")


def build_housekeeping_mop_cart(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Commercial housekeeping janitor trolley (1.10x0.56x0.98m) with mop bucket, handle, shelves & trash bag."""
    # Molded blue/grey deck platform + 4 swivel castor wheels
    mb.add_box(0.0, 0.0, 0.14, 1.06, 0.54, 0.07, "cart_blue")
    for sx in (-0.42, +0.42):
        for sy in (-0.22, +0.22):
            mb.add_wheel(sx, sy, 0.055, 0.055, 0.035, "rubber_black", "plastic_grey", "metal_dark", spokes=4)

    # Front platform: bright yellow mop wringer bucket + upright mop stick & cotton mop head!
    mb.add_box(+0.30, 0.0, 0.34, 0.36, 0.34, 0.34, "hazard_yellow")
    mb.add_box(+0.30, 0.0, 0.56, 0.22, 0.24, 0.16, "hazard_yellow")  # Side-press wringer hopper
    mb.add_cylinder(+0.38, +0.12, 0.64, 0.012, 0.012, 0.24, 6, "metal_dark", axis="z", ry=0.35)
    # Tall mop stick resting inside bucket up to z=0.98m
    mb.add_cylinder(+0.26, -0.06, 0.60, 0.013, 0.013, 0.76, 8, "aluminum", axis="z", ry=-0.12)
    mb.add_sphere(+0.30, -0.06, 0.24, 0.08, 0.09, 0.07, "white_paint", u_segs=8, v_segs=5)

    # Mid 3-tier housekeeping supply shelves with cleaning bottles
    for sx in (-0.34, +0.04):
        for sy in (-0.22, +0.22):
            mb.add_cylinder(sx, sy, 0.52, 0.015, 0.015, 0.72, 8, "aluminum", axis="z")
    for sz in (0.46, 0.84):
        mb.add_box(-0.15, 0.0, sz, 0.44, 0.48, 0.04, "cart_blue")
    # Colorful cleaning spray bottles on shelves
    for bx, by, mat in ((-0.24, -0.10, "milk_blue"), (-0.12, +0.08, "safety_red"), (-0.04, -0.08, "bin_green")):
        mb.add_cylinder(bx, by, 0.58, 0.036, 0.028, 0.19, 8, mat, axis="z")
        mb.add_cylinder(bx, by, 0.69, 0.012, 0.012, 0.04, 6, "white_paint", axis="z")

    # Rear push handle + hanging yellow vinyl housekeeping trash bag
    mb.add_tube([(-0.36, -0.22, 0.86), (-0.53, -0.22, 0.88), (-0.53, +0.22, 0.88), (-0.36, +0.22, 0.86)], 0.016, 8, "cart_blue")
    mb.add_box(-0.43, 0.0, 0.52, 0.22, 0.36, 0.62, "hazard_yellow")

    cb.add_box(0.0, 0.0, 0.49, 1.08, 0.54, 0.96, "cart_blue")


def build_wheeled_waste_bin(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """240L Indian municipal/society forest-green HDPE wheeled dustbin (0.72x0.62x1.08m)."""
    # Tapered ribbed green HDPE bin body (lofted Z=0.10..0.96m)
    segs = 8
    def rect_ring(z: float, hx: float, hy: float) -> list[Vec3]:
        b = 0.04
        return [
            (-hx + b, -hy, z), (+hx - b, -hy, z), (+hx, -hy + b, z), (+hx, +hy - b, z),
            (+hx - b, +hy, z), (-hx + b, +hy, z), (-hx, +hy - b, z), (-hx, -hy + b, z),
        ]
    mb.add_loft(
        [rect_ring(0.09, 0.24, 0.22), rect_ring(0.55, 0.28, 0.26), rect_ring(0.95, 0.32, 0.29), rect_ring(0.98, 0.34, 0.31)],
        "bin_green", cap_start=True, cap_end=True, smooth=False,
    )
    # Slightly domed hinged lid + front lip + rear tubular handle bar (reaching z=1.08m!)
    mb.add_box(+0.01, 0.0, 1.015, 0.68, 0.61, 0.055, "bin_green")
    mb.add_box(+0.01, 0.0, 1.058, 0.56, 0.52, 0.042, "bin_green")
    mb.add_cylinder(-0.34, 0.0, 0.99, 0.018, 0.018, 0.54, 8, "metal_dark", axis="y")
    # Front recycling badge patch
    mb.add_box(+0.305, 0.0, 0.62, 0.012, 0.22, 0.22, "white_paint", ry=-0.08)
    # Steel rear axle + 2 solid black rubber wheels (r=0.10m) resting on Z=0
    mb.add_cylinder(-0.24, 0.0, 0.10, 0.014, 0.014, 0.60, 8, "steel_brushed", axis="y")
    for sy in (-0.28, +0.28):
        mb.add_wheel(-0.24, sy, 0.10, 0.10, 0.055, "rubber_black", "plastic_grey", "metal_dark", spokes=5)
    # Front foot rests on Z=0
    for sy in (-0.18, +0.18):
        mb.add_box(+0.20, sy, 0.045, 0.06, 0.05, 0.09, "bin_green")

    cb.add_box(0.0, 0.0, 0.54, 0.70, 0.60, 1.06, "bin_green")


def build_smart_locker_bank(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Modern Indian lobby smart parcel locker bank (0.68x2.40x1.98m) with kiosk touchscreen & parcel bays."""
    D, W, H = 0.68, 2.40, 1.98
    screen_tex = _gen_kiosk_screen_texture(asset_dir / "locker_screen.png", "SMART LOCKER", "AMAZON / MYGATE PARCEL HUB", (37, 99, 235))
    smat = mb.register_material(MaterialDef("locker_screen_mat", (0.96, 0.96, 0.96), (0.5, 0.5, 0.5), 110.0, map_kd=screen_tex.name))

    # Recessed dark steel plinth base + main powder-coated navy steel cabinet shell + LED canopy header
    mb.add_box(-0.02, 0.0, 0.05, D - 0.06, W - 0.04, 0.10, "metal_dark")
    mb.add_box(-0.02, 0.0, 1.00, D - 0.04, W, 1.80, "locker_navy")
    mb.add_box(+0.01, 0.0, 1.94, D, W, 0.08, "locker_navy")
    mb.add_box(+0.335, 0.0, 1.94, 0.014, W - 0.10, 0.032, "led_cool")

    # 4 vertical columns of modular parcel doors on +X face (`y = -0.88, -0.29, +0.29, +0.88`)
    col_w = 0.55
    for ci, cy in enumerate((-0.885, -0.295, +0.295, +0.885)):
        if ci == 1:
            # Central Kiosk Touchscreen column!
            # Top & bottom medium lockers + middle recessed interactive kiosk panel
            for z0, z1 in ((0.12, 0.56), (0.58, 0.96), (1.58, 1.86)):
                mb.add_box(+0.325, cy, (z0 + z1) * 0.5, 0.024, col_w, (z1 - z0) - 0.012, "locker_grey")
            mb.add_box(+0.320, cy, 1.27, 0.020, col_w, 0.58, "metal_dark")
            mb.add_quad_decal(+0.334, cy, 1.34, 0.38, 0.38, smat, facing="+x")
            # QR scanner hood & keypad recess below screen
            mb.add_box(+0.334, cy, 1.06, 0.03, 0.18, 0.09, "plastic_dark")
            mb.add_box(+0.348, cy, 1.06, 0.008, 0.08, 0.02, "led_green")
        else:
            # Varied small, medium, and large parcel compartment doors
            row_specs = [(0.12, 0.56), (0.58, 0.98), (1.00, 1.26), (1.28, 1.54), (1.56, 1.86)]
            for z0, z1 in row_specs:
                mb.add_box(+0.325, cy, (z0 + z1) * 0.5, 0.024, col_w, (z1 - z0) - 0.012, "locker_grey")
                # Subtle magnetic pull indentation & status LED dot
                mb.add_box(+0.338, cy - 0.21, (z0 + z1) * 0.5, 0.006, 0.022, 0.07, "metal_dark")

    cb.add_box(0.0, 0.0, H * 0.5, D, W, H, "locker_navy")


# =============================================================================
# 9. REGISTRY, PRECISION BOUNDS NORMALIZER & ASSET FACTORY ORCHESTRATOR
# =============================================================================
ASSET_BUILDERS = {
    # Architecture (7)
    "corridor_segment_f12": build_corridor_segment_f12,
    "flat_door_with_grill": build_flat_door_with_grill,
    "service_lift_module": build_service_lift_module,
    "basement_bay_8x8": build_basement_bay_8x8,
    "ramp_tunnel_1_to_10": build_ramp_tunnel_1_to_10,
    "lobby_glass_entrance": build_lobby_glass_entrance,
    "gate_security_hub": build_gate_security_hub,
    # Vehicles (6)
    "indian_suv_creta": build_indian_suv_creta,
    "indian_hatchback_swift": build_indian_hatchback_swift,
    "indian_scooter_activa": build_indian_scooter_activa,
    "delivery_scooter_swiggy": build_delivery_scooter_swiggy,
    "indian_auto_rickshaw": build_indian_auto_rickshaw,
    "indian_water_tanker": build_indian_water_tanker,
    # Actors (10)
    "human_toddler_2yr": build_human_toddler_2yr,
    "human_child_7yr": build_human_child_7yr,
    "human_adult_saree": build_human_adult_saree,
    "human_adult_casual": build_human_adult_casual,
    "human_elderly_walker": build_human_elderly_walker,
    "human_delivery_rider": build_human_delivery_rider,
    "human_security_guard": build_human_security_guard,
    "stray_dog_indian": build_stray_dog_indian,
    "society_cat": build_society_cat,
    "pet_dog_leash_pair": build_pet_dog_leash_pair,
    # Props Corridor (7)
    "wooden_shoe_rack": build_wooden_shoe_rack,
    "loose_chappals_cluster": build_loose_chappals_cluster,
    "potted_plant_tulsi": build_potted_plant_tulsi,
    "rangoli_kolam_decal": build_rangoli_kolam_decal,
    "delivery_boxes_milkbag": build_delivery_boxes_milkbag,
    "kids_tricycle_stroller": build_kids_tricycle_stroller,
    "fire_hose_cabinet": build_fire_hose_cabinet,
    # Props Society (9)
    "society_barricade_steel": build_society_barricade_steel,
    "traffic_cone_set": build_traffic_cone_set,
    "wet_floor_aframe": build_wet_floor_aframe,
    "speed_breaker_rubber": build_speed_breaker_rubber,
    "water_tanker_hose": build_water_tanker_hose,
    "ev_wallbox_and_cable": build_ev_wallbox_and_cable,
    "housekeeping_mop_cart": build_housekeeping_mop_cart,
    "wheeled_waste_bin": build_wheeled_waste_bin,
    "smart_locker_bank": build_smart_locker_bank,
}

DEFAULT_FRICTION_BY_CATEGORY = {
    "architecture": 0.72,
    "vehicles": 0.85,
    "actors": 0.65,
    "props_corridor": 0.68,
    "props_society": 0.78,
}


def _recenter_and_verify_bounds(
    mb: MeshBuilder, cb: MeshBuilder, target_dims: list[float]
) -> tuple[list[float], list[float]]:
    """Center X/Y at 0.0, ground Z_min strictly at 0.0, and gently calibrate any axis >6% from dims_m."""
    bmin, bmax = mb.bounds()
    dx = max(1e-6, bmax[0] - bmin[0])
    dy = max(1e-6, bmax[1] - bmin[1])
    dz = max(1e-6, bmax[2] - bmin[2])

    # First center X/Y at 0 and ground Z_min at 0
    tx = -0.5 * (bmin[0] + bmax[0])
    ty = -0.5 * (bmin[1] + bmax[1])
    tz = -bmin[2]
    mb.translate(tx, ty, tz)
    cb.translate(tx, ty, tz)

    raw_dims = [dx, dy, dz]
    # Gentle precision calibration only if an axis exceeds ±5% of target catalog dims_m
    scales = [1.0, 1.0, 1.0]
    need_scale = False
    for i in range(3):
        ratio = target_dims[i] / raw_dims[i]
        if abs(1.0 - ratio) > 0.05:
            scales[i] = ratio
            need_scale = True
    if need_scale:
        mb.scale_nonuniform(scales[0], scales[1], scales[2])
        cb.scale_nonuniform(scales[0], scales[1], scales[2])
        # Re-ground precisely after scaling
        bmin2, bmax2 = mb.bounds()
        tx2 = -0.5 * (bmin2[0] + bmax2[0])
        ty2 = -0.5 * (bmin2[1] + bmax2[1])
        tz2 = -bmin2[2]
        mb.translate(tx2, ty2, tz2)
        cb.translate(tx2, ty2, tz2)

    fmin, fmax = mb.bounds()
    final_dims = [round(fmax[i] - fmin[i], 5) for i in range(3)]
    return raw_dims, final_dims


def build_all_modular_assets(catalog: dict, skip_pbr: bool = False) -> dict:
    """Build all 10 1K PBR materials and every modular asset in config/indian_society_v2_catalog.json."""
    semantic_lookup = {c["id"]: c["name"] for c in catalog["semantic_classes"]}
    semantic_lookup[-1] = "structural_background"

    if not skip_pbr:
        print(f"[1/2] Generating {len(catalog['flooring_materials'])} x 1024x1024 PBR flooring material sets...")
        pbr_out = generate_all_pbr_materials(catalog)
        print(f"      -> Generated {len(pbr_out) * 3} PNG maps in {MAT_PBR_DIR}")

    total_assets = sum(len(items) for items in catalog["modular_assets"].values())
    print(f"[2/2] Building {total_assets} modular 3D Smart Assets across {len(catalog['modular_assets'])} categories...")

    summary: dict[str, list[dict]] = {}
    for cat, items in catalog["modular_assets"].items():
        summary[cat] = []
        for entry in items:
            aid = entry["id"]
            if aid not in ASSET_BUILDERS:
                raise KeyError(f"Missing builder for catalog asset '{cat}/{aid}'")
            asset_dir = ASSETS_LIB / cat / aid
            asset_dir.mkdir(parents=True, exist_ok=True)

            mb = MeshBuilder(aid)
            cb = MeshBuilder(f"{aid}_collision")
            ASSET_BUILDERS[aid](mb, cb, asset_dir)

            target_dims = [float(x) for x in entry["dims_m"]]
            raw_dims, actual_dims = _recenter_and_verify_bounds(mb, cb, target_dims)

            # Export visual.obj + visual.mtl and collision.obj
            mb.export_obj_mtl(asset_dir / "visual.obj", asset_dir / "visual.mtl")
            cb.export_obj_mtl(asset_dir / "collision.obj", None)

            # Friction per asset
            friction = DEFAULT_FRICTION_BY_CATEGORY.get(cat, 0.72)
            if aid == "speed_breaker_rubber":
                friction = 0.88
            elif aid == "lobby_glass_entrance":
                friction = 0.58
            elif aid == "ramp_tunnel_1_to_10":
                friction = 0.86

            movable = list(entry.get("movable_parts", []))
            write_model_sdf(
                asset_dir / "model.sdf",
                asset_id=aid,
                dims=(actual_dims[0], actual_dims[1], actual_dims[2]),
                mass_kg=float(entry.get("mass_kg", 0.0)),
                friction=friction,
                movable_parts=movable,
                joints=mb.joints,
            )

            sem_id = int(entry["semantic_id"])
            meta = {
                "id": aid,
                "category": cat,
                "dims_m": target_dims,
                "actual_bbox_m": actual_dims,
                "semantic_id": sem_id,
                "semantic_name": semantic_lookup.get(sem_id, "unknown"),
                "triangle_count": mb.triangle_count(),
                "collision_triangle_count": cb.triangle_count(),
                "vertex_count": len(mb.verts),
                "movable_parts": movable,
                "traps": list(entry.get("traps", [])),
                "friction": friction,
                "mass_kg": float(entry.get("mass_kg", 0.0)),
                "origin": "bottom_center_z0_facing_plus_x",
            }
            (asset_dir / "asset.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            summary[cat].append(meta)
            max_dev = max(abs(raw_dims[i] - target_dims[i]) / max(target_dims[i], 1e-6) for i in range(3)) * 100.0
            print(
                f"      [OK] {cat:15s}/{aid:26s} | tris={meta['triangle_count']:5d} "
                f"| coll={meta['collision_triangle_count']:4d} | bbox={actual_dims} (raw_dev={max_dev:4.1f}%)"
            )
    return summary


def main() -> int:
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    skip_pbr = "--skip-pbr" in sys.argv
    build_all_modular_assets(catalog, skip_pbr=skip_pbr)
    print("\nModular Asset Factory complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
