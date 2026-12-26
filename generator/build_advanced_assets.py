#!/usr/bin/env python3
"""
Advanced Procedural 3D Asset Pipeline & 512x512 HD PBR Texture Generator
for DeccanHeights_Sim (West Hyderabad 20-Acre High-Rise Society).

Produces:
  1. 6 crisp 512x512 HD PBR texture sets (18 PNGs: albedo, roughness, normal) in
     exports/assets/textures_hd/
  2. 12 detailed multi-part reusable 3D meshes (.obj + .mtl) in
     exports/assets/meshes/

Zero external dependencies beyond Python 3.12 standard library + Pillow (PIL).
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "exports" / "assets"
TEX_HD_DIR = ASSETS_DIR / "textures_hd"
MESH_DIR = ASSETS_DIR / "meshes"

HD_SIZE = 512


# =============================================================================
# 1. 512x512 HD PROCEDURAL PBR TEXTURE PIPELINE (ALBEDO + ROUGHNESS + NORMAL)
# =============================================================================
def _clamp(val: int | float, lo: int = 0, hi: int = 255) -> int:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return int(val)


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _height_to_normal_map(height_img: Image.Image, strength: float = 3.0) -> Image.Image:
    """Compute tileable Sobel tangent-space normal map from a grayscale height map."""
    hm = height_img.convert("L")
    w, h = hm.size
    data = hm.tobytes()
    out = bytearray(w * h * 3)
    scale = strength / 255.0

    for y in range(h):
        ym1 = ((y - 1) % h) * w
        y0 = y * w
        yp1 = ((y + 1) % h) * w
        row_out = y * w * 3
        for x in range(w):
            xm1 = (x - 1) % w
            xp1 = (x + 1) % w

            tl = data[ym1 + xm1]
            tc = data[ym1 + x]
            tr = data[ym1 + xp1]
            ml = data[y0 + xm1]
            mr = data[y0 + xp1]
            bl = data[yp1 + xm1]
            bc = data[yp1 + x]
            br = data[yp1 + xp1]

            # 3x3 Sobel gradients (divided by 4 for balanced derivative)
            dx = ((tr + 2 * mr + br) - (tl + 2 * ml + bl)) * 0.25 * scale
            dy = ((bl + 2 * bc + br) - (tl + 2 * tc + tr)) * 0.25 * scale
            nx = -dx
            ny = -dy
            nz = 1.0
            inv = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz)

            idx = row_out + x * 3
            out[idx] = _clamp((nx * inv * 0.5 + 0.5) * 255.0)
            out[idx + 1] = _clamp((ny * inv * 0.5 + 0.5) * 255.0)
            out[idx + 2] = _clamp((nz * inv * 0.5 + 0.5) * 255.0)

    return Image.frombytes("RGB", (w, h), bytes(out))


def _derive_roughness_from_height(height_img: Image.Image, base_rough: int, cavity_boost: float = 0.38) -> Image.Image:
    hm = height_img.convert("L")
    w, h = hm.size
    data = hm.tobytes()
    out = bytearray(w * h)
    for i, hv in enumerate(data):
        out[i] = _clamp(base_rough + (160 - hv) * cavity_boost, 10, 250)
    return Image.frombytes("L", (w, h), bytes(out))


def _save_pbr_hd(
    name: str,
    albedo: Image.Image,
    height_map: Image.Image,
    roughness_map: Image.Image | None = None,
    base_rough: int = 160,
    normal_strength: float = 3.2,
) -> dict[str, Path]:
    assert albedo.size == (HD_SIZE, HD_SIZE), f"Expected {HD_SIZE}x{HD_SIZE}, got {albedo.size}"
    TEX_HD_DIR.mkdir(parents=True, exist_ok=True)
    p_alb = TEX_HD_DIR / f"{name}_albedo.png"
    p_rgh = TEX_HD_DIR / f"{name}_roughness.png"
    p_nrm = TEX_HD_DIR / f"{name}_normal.png"

    nrm = _height_to_normal_map(height_map, strength=normal_strength)
    rgh = roughness_map.convert("L") if roughness_map is not None else _derive_roughness_from_height(height_map, base_rough)

    albedo.convert("RGB").save(p_alb, optimize=True)
    rgh.save(p_rgh, optimize=True)
    nrm.save(p_nrm, optimize=True)
    return {"albedo": p_alb, "roughness": p_rgh, "normal": p_nrm}


def _gen_interlocking_paver_hd(rng: random.Random) -> dict[str, Path]:
    """Realistic Indian zigzag/herringbone red-grey concrete pavers with mortar seams & tire/dust wear."""
    S = HD_SIZE
    alb = Image.new("RGB", (S, S), (72, 67, 62))   # Sandy mortar seam base
    hm = Image.new("L", (S, S), 42)                # Recessed mortar seams
    rgh = Image.new("L", (S, S), 242)              # Rough mortar sand

    da = ImageDraw.Draw(alb)
    dh = ImageDraw.Draw(hm)
    dr = ImageDraw.Draw(rgh)

    # Classic Indian zigzag interlocking "Unipaver" block (64px wide x 32px tall -> exact 8x16 tiling!)
    bw, bh = 64, 32
    notch = 7
    gap = 2

    def zigzag_poly(x0: int, y0: int, inset: int = 0) -> list[tuple[int, int]]:
        g = gap + inset
        # Zigzag I-block polygon with interlocking mid-step
        return [
            (x0 + g, y0 + g),
            (x0 + bw // 2 - notch, y0 + g),
            (x0 + bw // 2, y0 + g + 5),
            (x0 + bw - g, y0 + g + 5),
            (x0 + bw - g - 3, y0 + bh // 2),
            (x0 + bw - g, y0 + bh - g + 5),
            (x0 + bw // 2, y0 + bh - g + 5),
            (x0 + bw // 2 - notch, y0 + bh - g),
            (x0 + g, y0 + bh - g),
            (x0 + g - 3, y0 + bh // 2),
        ]

    for row in range(-1, S // bh + 2):
        offset = (bw // 2) if (row % 2 == 1) else 0
        for col in range(-1, S // bw + 2):
            x0 = col * bw + offset
            y0 = row * bh
            # Deterministic per-tile wrapped color so 512px boundaries stay seamless
            t_rng = random.Random((row % (S // bh)) * 97 + (col % (S // bw)) * 31 + 101)
            is_red = ((row + col) % 2 == 0) if (row % 3 != 0) else ((row * 2 + col) % 3 == 0)
            v = t_rng.randint(-12, 12)
            if is_red:
                base_col = (_clamp(162 + v), _clamp(86 + v // 2), _clamp(70 + v // 2))
                bevel_col = (_clamp(138 + v), _clamp(72 + v // 2), _clamp(58 + v // 2))
            else:
                base_col = (_clamp(142 + v), _clamp(138 + v), _clamp(133 + v))
                bevel_col = (_clamp(118 + v), _clamp(114 + v), _clamp(110 + v))

            outer = zigzag_poly(x0, y0, inset=0)
            inner = zigzag_poly(x0, y0, inset=3)
            da.polygon(outer, fill=bevel_col, outline=(66, 61, 56))
            da.polygon(inner, fill=base_col)

            dh.polygon(outer, fill=168, outline=55)
            dh.polygon(inner, fill=_clamp(224 + t_rng.randint(-8, 8)))

            block_rough = _clamp(206 + t_rng.randint(-12, 12))
            dr.polygon(outer, fill=226)
            dr.polygon(inner, fill=block_rough)

    # Add fine concrete aggregate grain + subtle tire/dust wear tracks
    alb_bytes = bytearray(alb.tobytes())
    hm_bytes = bytearray(hm.tobytes())
    rgh_bytes = bytearray(rgh.tobytes())

    for y in range(S):
        ty = 2.0 * math.pi * y / S
        dust_wave = 0.5 + 0.5 * math.sin(ty * 2.0 + 0.8)
        for x in range(S):
            idx = y * S + x
            # Two subtle tire-wear bands around x=150 and x=362
            d1 = math.exp(-((x - 148) / 42.0) ** 2)
            d2 = math.exp(-((x - 364) / 42.0) ** 2)
            tire = (d1 + d2) * (0.65 + 0.35 * dust_wave)
            grain = rng.randint(-9, 9)

            p = idx * 3
            r0, g0, b0 = alb_bytes[p], alb_bytes[p + 1], alb_bytes[p + 2]
            # Blend subtle Hyderabad red-ochre dust in seams + slight rubber darkening on crowns
            if hm_bytes[idx] < 95:
                dust = 0.25
                r0 = int(r0 * (1 - dust) + 148 * dust)
                g0 = int(g0 * (1 - dust) + 122 * dust)
                b0 = int(b0 * (1 - dust) + 98 * dust)
            else:
                # Subtle tire darkening + dust sheen
                t_fac = tire * 0.16
                r0 = int(r0 * (1 - t_fac) + 92 * t_fac)
                g0 = int(g0 * (1 - t_fac) + 88 * t_fac)
                b0 = int(b0 * (1 - t_fac) + 84 * t_fac)
                rgh_bytes[idx] = _clamp(rgh_bytes[idx] - int(tire * 26))

            alb_bytes[p] = _clamp(r0 + grain)
            alb_bytes[p + 1] = _clamp(g0 + grain)
            alb_bytes[p + 2] = _clamp(b0 + grain)
            hm_bytes[idx] = _clamp(hm_bytes[idx] + grain // 2)

    alb = Image.frombytes("RGB", (S, S), bytes(alb_bytes))
    hm = Image.frombytes("L", (S, S), bytes(hm_bytes)).filter(ImageFilter.GaussianBlur(radius=0.6))
    rgh = Image.frombytes("L", (S, S), bytes(rgh_bytes))
    return _save_pbr_hd("interlocking_paver_hd", alb, hm, rgh, normal_strength=3.6)


def _gen_tower_facade_hd(rng: random.Random) -> dict[str, Path]:
    """Multi-floor concrete slabs, recessed glass windows, balcony railings, and AC outdoor units."""
    S = HD_SIZE
    alb = Image.new("RGB", (S, S), (224, 217, 204))  # Warm Hyderabad sandstone exterior plaster
    hm = Image.new("L", (S, S), 192)
    rgh = Image.new("L", (S, S), 196)

    da = ImageDraw.Draw(alb)
    dh = ImageDraw.Draw(hm)
    dr = ImageDraw.Draw(rgh)

    floors = 4
    bays = 4
    fh = S // floors  # 128px per floor
    bw = S // bays    # 128px per apartment bay

    for f in range(floors):
        fy = f * fh
        # Protruding horizontal RCC slab band + soffit drop shadow
        da.rectangle([0, fy, S, fy + 14], fill=(182, 176, 166))
        da.rectangle([0, fy + 14, S, fy + 18], fill=(134, 129, 122))
        dh.rectangle([0, fy, S, fy + 14], fill=246)
        dh.rectangle([0, fy + 14, S, fy + 18], fill=138)
        dr.rectangle([0, fy, S, fy + 14], fill=215)

        # Horizontal decorative terracotta accent groove mid-slab
        da.line([(0, fy + 6), (S, fy + 6)], fill=(154, 114, 96), width=2)
        dh.line([(0, fy + 6), (S, fy + 6)], fill=175, width=2)

        for b in range(bays):
            bx = b * bw
            # Vertical architectural concrete shear pier between bays
            da.rectangle([bx, fy + 18, bx + 14, fy + fh], fill=(208, 201, 190))
            dh.rectangle([bx, fy + 18, bx + 14, fy + fh], fill=226)

            is_balcony_bay = (b + f) % 2 == 0
            if is_balcony_bay:
                # Recessed balcony alcove + sliding glass doors
                wx0, wy0, wx1, wy1 = bx + 20, fy + 24, bx + bw - 26, fy + fh - 6
                da.rectangle([wx0, wy0, wx1, wy1], fill=(56, 78, 98), outline=(74, 80, 88), width=2)
                dh.rectangle([wx0, wy0, wx1, wy1], fill=72)
                dr.rectangle([wx0, wy0, wx1, wy1], fill=26)  # Low roughness specular glass!

                # Diagonal sky reflection sheen clamped cleanly inside glass bounds
                for k in range(3):
                    gx = wx0 + 18 + k * 22
                    poly = [
                        (max(wx0 + 2, min(wx1 - 2, gx)), wy0 + 3),
                        (max(wx0 + 2, min(wx1 - 2, gx + 10)), wy0 + 3),
                        (max(wx0 + 2, min(wx1 - 2, gx - 10)), wy0 + 52),
                        (max(wx0 + 2, min(wx1 - 2, gx - 20)), wy0 + 52),
                    ]
                    da.polygon(poly, fill=(78, 108, 134))

                # Aluminum sliding door vertical mullions
                mid_x = (wx0 + wx1) // 2
                da.line([(mid_x, wy0), (mid_x, wy1)], fill=(48, 52, 58), width=3)
                dh.line([(mid_x, wy0), (mid_x, wy1)], fill=115, width=3)
                dr.line([(mid_x, wy0), (mid_x, wy1)], fill=90, width=3)

                # Balcony railing (bottom concrete curb + translucent/metal balustrade + handrail)
                ry0, ry1 = fy + fh - 44, fy + fh - 2
                da.rectangle([wx0 - 4, ry1 - 12, wx1 + 4, ry1], fill=(192, 186, 176))
                dh.rectangle([wx0 - 4, ry1 - 12, wx1 + 4, ry1], fill=236)
                dr.rectangle([wx0 - 4, ry1 - 12, wx1 + 4, ry1], fill=190)
                # Horizontal steel top & mid rails
                da.rectangle([wx0 - 4, ry0, wx1 + 4, ry0 + 4], fill=(42, 48, 56))
                dh.rectangle([wx0 - 4, ry0, wx1 + 4, ry0 + 4], fill=242)
                dr.rectangle([wx0 - 4, ry0, wx1 + 4, ry0 + 4], fill=78)
                # Vertical steel balusters
                for rx in range(wx0, wx1 + 1, 9):
                    da.line([(rx, ry0 + 4), (rx, ry1 - 12)], fill=(54, 60, 68), width=2)
                    dh.line([(rx, ry0 + 4), (rx, ry1 - 12)], fill=232, width=2)
                    dr.line([(rx, ry0 + 4), (rx, ry1 - 12)], fill=85, width=2)

                # Wall-mounted split-AC outdoor condenser unit tucked on right utility niche!
                ax0, ay0, ax1, ay1 = bx + bw - 24, fy + 48, bx + bw - 2, fy + 68
                da.rectangle([ax0, ay0, ax1, ay1], fill=(238, 236, 230), outline=(145, 148, 152), width=1)
                da.ellipse([ax0 + 3, ay0 + 3, ax0 + 16, ay0 + 16], fill=(56, 62, 68), outline=(118, 122, 128), width=1)
                # Fan grille slats
                for gy in range(ay0 + 5, ay0 + 16, 3):
                    da.line([(ax0 + 4, gy), (ax0 + 15, gy)], fill=(96, 102, 108), width=1)
                # Insulated copper refrigerant pipe
                da.line([(ax1 - 2, ay1), (ax1 - 2, ay1 + 12), (ax1 - 7, ay1 + 12)], fill=(60, 58, 56), width=2)
                dh.rectangle([ax0, ay0, ax1, ay1], fill=238)
                dr.rectangle([ax0, ay0, ax1, ay1], fill=120)
            else:
                # Bedroom double-glazed recessed window with sun-shade chajja + sill
                wx0, wy0, wx1, wy1 = bx + 24, fy + 34, bx + bw - 18, fy + 94
                # Concrete sun-shade lintel (chajja)
                da.rectangle([wx0 - 4, wy0 - 7, wx1 + 4, wy0], fill=(176, 170, 160))
                dh.rectangle([wx0 - 4, wy0 - 7, wx1 + 4, wy0], fill=244)
                # Window frame + dark reflective glass
                da.rectangle([wx0, wy0, wx1, wy1], fill=(42, 68, 92), outline=(232, 232, 230), width=3)
                dh.rectangle([wx0, wy0, wx1, wy1], fill=82)
                dr.rectangle([wx0 + 3, wy0 + 3, wx1 - 3, wy1 - 3], fill=24)
                # Subtle reflection highlight + vertical mullions (3-pane UPVC Indian window)
                da.polygon([(wx0 + 8, wy0 + 4), (wx0 + 26, wy0 + 4), (wx0 + 12, wy1 - 4), (wx0 + 4, wy1 - 4)], fill=(66, 98, 126))
                for frac in (1 / 3, 2 / 3):
                    mx = int(wx0 + (wx1 - wx0) * frac)
                    da.line([(mx, wy0), (mx, wy1)], fill=(224, 224, 222), width=3)
                    dh.line([(mx, wy0), (mx, wy1)], fill=140, width=3)
                    dr.line([(mx, wy0), (mx, wy1)], fill=115, width=3)
                # Window sill + faint monsoon weathering streak beneath corners
                da.rectangle([wx0 - 3, wy1, wx1 + 3, wy1 + 5], fill=(170, 164, 155))
                dh.rectangle([wx0 - 3, wy1, wx1 + 3, wy1 + 5], fill=234)
                da.line([(wx0, wy1 + 5), (wx0, wy1 + 22)], fill=(196, 188, 176), width=3)
                da.line([(wx1, wy1 + 5), (wx1, wy1 + 22)], fill=(196, 188, 176), width=3)

    # Subtle stucco grain on concrete/plaster regions (skip smooth glass)
    alb_b = bytearray(alb.tobytes())
    rgh_b = rgh.tobytes()
    for i in range(S * S):
        if rgh_b[i] > 140:
            n = rng.randint(-6, 6)
            p = i * 3
            alb_b[p] = _clamp(alb_b[p] + n)
            alb_b[p + 1] = _clamp(alb_b[p + 1] + n)
            alb_b[p + 2] = _clamp(alb_b[p + 2] + n)
    alb = Image.frombytes("RGB", (S, S), bytes(alb_b))
    hm = hm.filter(ImageFilter.GaussianBlur(radius=0.5))
    return _save_pbr_hd("tower_facade_hd", alb, hm, rgh, normal_strength=3.4)


def _gen_basement_epoxy_hd(rng: random.Random) -> dict[str, Path]:
    """Green-grey cellar epoxy with painted yellow parking bay markings & drive-aisle arrows."""
    S = HD_SIZE
    alb = Image.new("RGB", (S, S), (84, 106, 102))  # Classic Indian green-grey industrial epoxy
    hm = Image.new("L", (S, S), 184)
    rgh = Image.new("L", (S, S), 96)

    # Fine epoxy aggregate micro-speckle + subtle roller sheen variation
    alb_b = bytearray(alb.tobytes())
    hm_b = bytearray(hm.tobytes())
    rgh_b = bytearray(rgh.tobytes())
    for y in range(S):
        ty = 2.0 * math.pi * y / S
        for x in range(S):
            tx = 2.0 * math.pi * x / S
            idx = y * S + x
            sheen = math.sin(tx * 2.0 + ty) * 6.0 + math.cos(ty * 3.0 - tx) * 4.0
            n = rng.randint(-5, 5)
            p = idx * 3
            alb_b[p] = _clamp(84 + n + int(sheen * 0.4))
            alb_b[p + 1] = _clamp(106 + n + int(sheen * 0.5))
            alb_b[p + 2] = _clamp(102 + n + int(sheen * 0.4))
            rgh_b[idx] = _clamp(96 + int(sheen * 1.6) + rng.randint(-5, 5), 60, 145)
            hm_b[idx] = _clamp(184 + rng.randint(-3, 3))

    alb = Image.frombytes("RGB", (S, S), bytes(alb_b))
    hm = Image.frombytes("L", (S, S), bytes(hm_b))
    rgh = Image.frombytes("L", (S, S), bytes(rgh_b))

    da = ImageDraw.Draw(alb)
    dh = ImageDraw.Draw(hm)
    dr = ImageDraw.Draw(rgh)

    # Concrete slab expansion joints
    for pos in (256,):
        da.line([(0, pos), (S, pos)], fill=(54, 68, 66), width=3)
        da.line([(pos, 0), (pos, S)], fill=(54, 68, 66), width=3)
        dh.line([(0, pos), (S, pos)], fill=72, width=3)
        dh.line([(pos, 0), (pos, S)], fill=72, width=3)
        dr.line([(0, pos), (S, pos)], fill=208, width=3)
        dr.line([(pos, 0), (pos, S)], fill=208, width=3)

    # Painted bright yellow parking bay markings (top & bottom bay borders + vertical dividers)
    yellow = (238, 184, 18)
    da.rectangle([0, 22, S, 36], fill=yellow)         # Bay curb line
    da.rectangle([0, S - 36, S, S - 22], fill=yellow) # Opposite aisle line
    for bx in (18, 256, S - 22):
        da.rectangle([bx - 5, 0, bx + 5, 132], fill=yellow)
        dr.rectangle([bx - 5, 0, bx + 5, 132], fill=72)
    dr.rectangle([0, 22, S, 36], fill=72)
    dr.rectangle([0, S - 36, S, S - 22], fill=72)
    dh.rectangle([0, 22, S, 36], fill=196)
    dh.rectangle([0, S - 36, S, S - 22], fill=196)

    # Subtle curved rubber tire scuff arcs across the epoxy lane
    for cx, cy, rad in [(210, 460, 180), (228, 472, 180), (390, 200, 140)]:
        bbox = [cx - rad, cy - rad, cx + rad, cy + rad]
        da.arc(bbox, start=205, end=275, fill=(70, 86, 84), width=8)
        dr.arc(bbox, start=205, end=275, fill=142, width=8)

    # Painted drive-aisle directional chevron arrow (centered in lower drive lane y=260..420)
    arrow_pts = [
        (110, 326),
        (312, 326),
        (312, 290),
        (414, 346),
        (312, 402),
        (312, 366),
        (110, 366),
    ]
    da.polygon(arrow_pts, fill=(236, 232, 210))
    dh.polygon(arrow_pts, fill=198)
    dr.polygon(arrow_pts, fill=82)

    hm = hm.filter(ImageFilter.GaussianBlur(radius=0.6))
    return _save_pbr_hd("basement_epoxy_hd", alb, hm, rgh, normal_strength=2.4)


def _gen_basement_pillar_hd(rng: random.Random) -> dict[str, Path]:
    """RCC concrete column with crisp yellow-black diagonal hazard chevron band & stencil plaque."""
    S = HD_SIZE
    alb = Image.new("RGB", (S, S), (168, 173, 180))
    hm = Image.new("L", (S, S), 190)
    rgh = Image.new("L", (S, S), 214)

    # Concrete texture + subtle formwork grain + bottom splash grime
    alb_b = bytearray(alb.tobytes())
    hm_b = bytearray(hm.tobytes())
    rgh_b = bytearray(rgh.tobytes())
    for y in range(S):
        grime = max(0.0, (y - 470) / 42.0)
        for x in range(S):
            idx = y * S + x
            n = rng.randint(-8, 8)
            p = idx * 3
            alb_b[p] = _clamp(168 + n - int(grime * 46))
            alb_b[p + 1] = _clamp(173 + n - int(grime * 44))
            alb_b[p + 2] = _clamp(180 + n - int(grime * 48))
            hm_b[idx] = _clamp(190 + n)
            rgh_b[idx] = _clamp(214 + rng.randint(-10, 10))
    alb = Image.frombytes("RGB", (S, S), bytes(alb_b))
    hm = Image.frombytes("L", (S, S), bytes(hm_b))
    rgh = Image.frombytes("L", (S, S), bytes(rgh_b))

    da = ImageDraw.Draw(alb)
    dh = ImageDraw.Draw(hm)
    dr = ImageDraw.Draw(rgh)

    # Formwork horizontal panel seams + tie-rod dimples
    for sy in (92, 296):
        da.line([(0, sy), (S, sy)], fill=(134, 139, 146), width=2)
        dh.line([(0, sy), (S, sy)], fill=122, width=2)
    for tx in (64, 448):
        for ty in (48, 276):
            da.ellipse([tx - 5, ty - 5, tx + 5, ty + 5], fill=(120, 125, 132))
            dh.ellipse([tx - 5, ty - 5, tx + 5, ty + 5], fill=95)

    # Crisp yellow-black diagonal hazard chevron band (y=328..476)
    y_top, y_bot = 328, 476
    band_h = y_bot - y_top
    da.rectangle([0, y_top, S, y_bot], fill=(242, 192, 16))
    dr.rectangle([0, y_top, S, y_bot], fill=84)   # Glossy reflective safety paint
    dh.rectangle([0, y_top, S, y_bot], fill=202)

    # 64px pitch divides 512 cleanly (512 / 64 = 8 exact repeats -> seamless wrap!)
    pitch = 64
    stripe_w = 32
    for sx in range(-S, S * 2, pitch):
        poly = [
            (sx, y_bot),
            (sx + stripe_w, y_bot),
            (sx + stripe_w + band_h, y_top),
            (sx + band_h, y_top),
        ]
        da.polygon(poly, fill=(20, 24, 30))
        dr.polygon(poly, fill=104)
    # Clip cleanly above/below hazard band borders
    da.rectangle([0, y_top - 6, S, y_top], fill=(32, 36, 42))
    da.rectangle([0, y_bot, S, y_bot + 6], fill=(32, 36, 42))
    dh.rectangle([0, y_top - 6, S, y_top], fill=210)
    dh.rectangle([0, y_bot, S, y_bot + 6], fill=210)

    # High-contrast navy & white stencil plaque (Visual SLAM anti-aliasing landmark!)
    px0, py0, px1, py1 = 76, 108, 436, 260
    da.rectangle([px0, py0, px1, py1], fill=(24, 52, 92), outline=(244, 248, 252), width=6)
    da.rectangle([px0 + 6, py0 + 6, px1 - 6, py0 + 42], fill=(238, 184, 18))
    dh.rectangle([px0, py0, px1, py1], fill=224, outline=242, width=4)
    dr.rectangle([px0, py0, px1, py1], fill=68)

    f_hdr = _load_font(22)
    f_big = _load_font(66)
    f_sub = _load_font(20)

    def _draw_centered(y_pos: int, txt: str, font: ImageFont.ImageFont | ImageFont.FreeTypeFont, color: tuple[int, int, int]) -> None:
        bx0, _, bx1, _ = da.textbbox((0, 0), txt, font=font)
        tw = bx1 - bx0
        da.text(((px0 + px1 - tw) // 2, y_pos), txt, fill=color, font=font)

    _draw_centered(py0 + 11, "TOWER 1  |  CELLAR B1", f_hdr, (18, 28, 42))
    _draw_centered(py0 + 50, "B1 - A4", f_big, (255, 255, 255))
    _draw_centered(py0 + 123, "SERVICE LIFT  >>>", f_sub, (147, 197, 253))

    hm = hm.filter(ImageFilter.GaussianBlur(radius=0.5))
    return _save_pbr_hd("basement_pillar_hd", alb, hm, rgh, normal_strength=2.8)


def _gen_monsoon_wet_granite_hd(rng: random.Random) -> dict[str, Path]:
    """Dark reflective Indian granite tiles with low-roughness specular wet monsoon streaks."""
    S = HD_SIZE
    alb_b = bytearray(S * S * 3)
    hm_b = bytearray(S * S)
    rgh_b = bytearray(S * S)

    tile = 128  # 4x4 granite slabs
    tau = 2.0 * math.pi / S

    for y in range(S):
        ty = y * tau
        gy = y % tile
        in_grout_y = gy < 2 or gy >= tile - 1
        in_bevel_y = gy < 5 or gy >= tile - 4
        for x in range(S):
            tx = x * tau
            gx = x % tile
            idx = y * S + x
            p = idx * 3

            in_grout = in_grout_y or gx < 2 or gx >= tile - 1
            in_bevel = in_bevel_y or gx < 5 or gx >= tile - 4

            # Seamless periodic organic monsoon puddle + diagonal runoff streaks
            puddle = (
                0.38 * math.sin(tx * 2.0 + ty * 1.0 + 0.6)
                + 0.28 * math.cos(tx * 3.0 - ty * 2.0 + 1.4)
                + 0.20 * math.sin(tx * 5.0 + ty * 4.0)
                + 0.14 * math.cos(tx * 1.0 + ty * 5.0 - 0.9)
            )
            # Diagonal monsoon water streaks across slabs
            streak = math.sin(tx * 4.0 + ty * 4.0 + 1.2 * math.sin(tx * 2.0 - ty))
            wet_val = 0.52 + 0.36 * puddle + 0.22 * streak
            wet = max(0.0, min(1.0, (wet_val - 0.38) / 0.45))

            if in_grout:
                alb_b[p] = 28
                alb_b[p + 1] = 30
                alb_b[p + 2] = 34
                hm_b[idx] = 74
                rgh_b[idx] = _clamp(200 - int(wet * 135), 40, 220)
                continue

            # Dark Indian Black Galaxy / Steel Charcoal granite crystal speckles
            speck = rng.random()
            if speck < 0.045:
                base = (108, 114, 122)  # Quartz/mica glint
            elif speck < 0.14:
                base = (72, 76, 84)
            elif speck < 0.30:
                base = (36, 40, 46)
            else:
                v = rng.randint(-5, 5)
                base = (52 + v, 56 + v, 62 + v)

            # Wet granite darkens via internal reflection + gains subtle cool sky specular tint
            dark_fac = 1.0 - 0.38 * wet
            alb_b[p] = _clamp(base[0] * dark_fac + 8.0 * wet)
            alb_b[p + 1] = _clamp(base[1] * dark_fac + 13.0 * wet)
            alb_b[p + 2] = _clamp(base[2] * dark_fac + 20.0 * wet)

            # Mirror-low roughness (10..22) inside wet streaks, damp-polished (72..108) on dry patches!
            r_dry = 84 + rng.randint(-12, 16)
            r_wet = 10 + rng.randint(0, 10)
            rgh_b[idx] = _clamp(r_dry * (1.0 - wet) + r_wet * wet, 8, 160)

            # Crisp bevel near tile edge; smooth water meniscus dampens micro-roughness in wet pools
            h_tile = 186 if in_bevel else 224
            micro = int(rng.randint(-6, 6) * (1.0 - 0.85 * wet))
            ripple = int(math.sin(tx * 8.0 + ty * 6.0) * 3.0 * wet)
            hm_b[idx] = _clamp(h_tile + micro + ripple)

    alb = Image.frombytes("RGB", (S, S), bytes(alb_b))
    hm = Image.frombytes("L", (S, S), bytes(hm_b)).filter(ImageFilter.GaussianBlur(radius=0.5))
    rgh = Image.frombytes("L", (S, S), bytes(rgh_b)).filter(ImageFilter.GaussianBlur(radius=0.6))
    return _save_pbr_hd("monsoon_wet_granite_hd", alb, hm, rgh, normal_strength=2.6)


def _gen_vitrified_corridor_hd(rng: random.Random) -> dict[str, Path]:
    """Glossy beige 600x600mm Indian residential corridor tiles with dark grout lines."""
    S = HD_SIZE
    alb_b = bytearray(S * S * 3)
    hm_b = bytearray(S * S)
    rgh_b = bytearray(S * S)

    tile = 128  # 4x4 grid of 600x600mm double-charged beige vitrified tiles
    # Pre-generate per-tile deterministic tonal & vein phase shifts
    tile_params: dict[tuple[int, int], tuple[int, float, float]] = {}
    for ty_i in range(4):
        for tx_i in range(4):
            tr = random.Random(ty_i * 17 + tx_i * 37 + 909)
            tile_params[(tx_i, ty_i)] = (tr.randint(-4, 4), tr.uniform(0.0, 6.28), tr.uniform(0.0, 6.28))

    for y in range(S):
        ty_i = y // tile
        gy = y % tile
        in_grout_y = gy < 2 or gy >= tile - 1
        in_bevel_y = gy < 4 or gy >= tile - 3
        for x in range(S):
            tx_i = x // tile
            gx = x % tile
            idx = y * S + x
            p = idx * 3

            if in_grout_y or gx < 2 or gx >= tile - 1:
                # Crisp dark cementitious grout line
                g_noise = rng.randint(-5, 5)
                alb_b[p] = _clamp(112 + g_noise)
                alb_b[p + 1] = _clamp(104 + g_noise)
                alb_b[p + 2] = _clamp(95 + g_noise)
                hm_b[idx] = 76
                rgh_b[idx] = _clamp(218 + rng.randint(-8, 8))
                continue

            tone, ph1, ph2 = tile_params[(tx_i, ty_i)]
            # Soft warm travertine/ivory marble veining
            u = gx / tile * 6.28318
            v = gy / tile * 6.28318
            vein = math.sin(u * 1.4 + v * 1.1 + ph1 + 0.6 * math.sin(u * 2.0 - v + ph2))
            cloud = math.cos(u * 0.9 - v * 1.3 + ph2)
            vein_shift = int(vein * 7.5 + cloud * 4.5)
            n = rng.randint(-2, 2)

            alb_b[p] = _clamp(234 + tone + vein_shift + n)
            alb_b[p + 1] = _clamp(224 + tone + vein_shift + n)
            alb_b[p + 2] = _clamp(206 + tone + int(vein_shift * 0.85) + n)

            in_bevel = in_bevel_y or gx < 4 or gx >= tile - 3
            hm_b[idx] = 202 if in_bevel else _clamp(232 + n)
            # Glossy vitrified glaze (low roughness 34..48)
            rgh_b[idx] = _clamp(40 + int(abs(vein) * 7) + rng.randint(-3, 3), 28, 65)

    alb = Image.frombytes("RGB", (S, S), bytes(alb_b))
    hm = Image.frombytes("L", (S, S), bytes(hm_b)).filter(ImageFilter.GaussianBlur(radius=0.4))
    rgh = Image.frombytes("L", (S, S), bytes(rgh_b))
    return _save_pbr_hd("vitrified_corridor_hd", alb, hm, rgh, normal_strength=2.5)


def generate_hd_textures() -> dict[str, dict[str, Path]]:
    rng = random.Random(202612)
    return {
        "interlocking_paver_hd": _gen_interlocking_paver_hd(rng),
        "tower_facade_hd": _gen_tower_facade_hd(rng),
        "basement_epoxy_hd": _gen_basement_epoxy_hd(rng),
        "basement_pillar_hd": _gen_basement_pillar_hd(rng),
        "monsoon_wet_granite_hd": _gen_monsoon_wet_granite_hd(rng),
        "vitrified_corridor_hd": _gen_vitrified_corridor_hd(rng),
    }


# =============================================================================
# 2. MULTI-MATERIAL PROCEDURAL 3D MESH ENGINE (WAVEFRONT .OBJ + .MTL)
# =============================================================================
def _vec_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vec_cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vec_norm(v: tuple[float, float, float]) -> tuple[float, float, float]:
    mag = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if mag < 1e-9:
        return (0.0, 0.0, 1.0)
    return (v[0] / mag, v[1] / mag, v[2] / mag)


def _rotate_xyz(
    pt: tuple[float, float, float], rx: float, ry: float, rz: float
) -> tuple[float, float, float]:
    x, y, z = pt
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


def rounded_rect_pts(length: float, width: float, radius: float, segs_per_corner: int = 4) -> list[tuple[float, float]]:
    hl, hw = length / 2.0 - radius, width / 2.0 - radius
    centers = [(hl, hw, 0.0), (-hl, hw, math.pi / 2), (-hl, -hw, math.pi), (hl, -hw, 1.5 * math.pi)]
    pts: list[tuple[float, float]] = []
    for cx, cy, start_a in centers:
        for i in range(segs_per_corner + 1):
            a = start_a + (math.pi / 2.0) * (i / segs_per_corner)
            pts.append((cx + math.cos(a) * radius, cy + math.sin(a) * radius))
    return pts


class AdvancedObjBuilder:
    """Multi-material procedural Wavefront OBJ/MTL builder with outward face normals & UVs."""

    def __init__(self, name: str):
        self.name = name
        self.materials: dict[str, dict[str, object]] = {}
        self.verts: list[tuple[float, float, float]] = []
        self.uvs: list[tuple[float, float]] = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        self.normals: list[tuple[float, float, float]] = []
        # Map material_name -> list of faces, each face is tuple[(vi, ti, ni), ...]
        self.faces_by_mat: dict[str, list[tuple[tuple[int, int, int], ...]]] = {}

    def add_material(
        self,
        mat_name: str,
        kd: tuple[float, float, float],
        ks: tuple[float, float, float] = (0.25, 0.25, 0.25),
        ns: float = 64.0,
        opacity: float = 1.0,
        map_kd: str | None = None,
    ) -> None:
        self.materials[mat_name] = {
            "kd": kd,
            "ks": ks,
            "ns": ns,
            "d": opacity,
            "map_kd": map_kd,
        }
        self.faces_by_mat.setdefault(mat_name, [])

    def _ensure_mat(self, mat: str) -> None:
        if mat not in self.materials:
            self.add_material(mat, (0.78, 0.78, 0.78))

    def _push_face(self, mat: str, v_indices: tuple[int, ...], uv_indices: tuple[int, ...] | None = None) -> None:
        self._ensure_mat(mat)
        p0 = self.verts[v_indices[0] - 1]
        p1 = self.verts[v_indices[1] - 1]
        p2 = self.verts[v_indices[2] - 1]
        n = _vec_norm(_vec_cross(_vec_sub(p1, p0), _vec_sub(p2, p0)))
        self.normals.append(n)
        ni = len(self.normals)
        if uv_indices is None:
            uv_indices = tuple((i % 4) + 1 for i in range(len(v_indices)))
        face = tuple((vi, ti, ni) for vi, ti in zip(v_indices, uv_indices))
        self.faces_by_mat[mat].append(face)

    def add_quad(
        self,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        p2: tuple[float, float, float],
        p3: tuple[float, float, float],
        mat: str,
        double_sided: bool = False,
    ) -> None:
        base_v = len(self.verts) + 1
        self.verts.extend([p0, p1, p2, p3])
        self._push_face(mat, (base_v, base_v + 1, base_v + 2, base_v + 3), (1, 2, 3, 4))
        if double_sided:
            self._push_face(mat, (base_v + 3, base_v + 2, base_v + 1, base_v), (4, 3, 2, 1))

    def add_tri(
        self,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        p2: tuple[float, float, float],
        mat: str,
        double_sided: bool = False,
    ) -> None:
        base_v = len(self.verts) + 1
        self.verts.extend([p0, p1, p2])
        self._push_face(mat, (base_v, base_v + 1, base_v + 2), (1, 2, 3))
        if double_sided:
            self._push_face(mat, (base_v + 2, base_v + 1, base_v), (3, 2, 1))

    def add_box(
        self,
        cx: float,
        cy: float,
        cz: float,
        sx: float,
        sy: float,
        sz: float,
        mat: str,
        rot_x: float = 0.0,
        rot_y: float = 0.0,
        rot_z: float = 0.0,
        uv_scale: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
        local = [
            (-hx, -hy, -hz),
            (hx, -hy, -hz),
            (hx, hy, -hz),
            (-hx, hy, -hz),
            (-hx, -hy, hz),
            (hx, -hy, hz),
            (hx, hy, hz),
            (-hx, hy, hz),
        ]
        base_v = len(self.verts) + 1
        for pt in local:
            rx, ry, rz = _rotate_xyz(pt, rot_x, rot_y, rot_z)
            self.verts.append((cx + rx, cy + ry, cz + rz))

        su, sv = uv_scale
        base_uv = len(self.uvs) + 1
        self.uvs.extend([(0.0, 0.0), (su, 0.0), (su, sv), (0.0, sv)])
        uv_q = (base_uv, base_uv + 1, base_uv + 2, base_uv + 3)

        quads = [
            (0, 3, 2, 1),  # bottom
            (4, 5, 6, 7),  # top
            (0, 1, 5, 4),  # front (-y)
            (2, 3, 7, 6),  # back (+y)
            (1, 2, 6, 5),  # right (+x)
            (3, 0, 4, 7),  # left (-x)
        ]
        for q in quads:
            self._push_face(mat, tuple(base_v + vi for vi in q), uv_q)

    def add_extruded_polygon(
        self, pts_xy: list[tuple[float, float]], z0: float, z1: float, mat: str
    ) -> None:
        n = len(pts_xy)
        base_v = len(self.verts) + 1
        for x, y in pts_xy:
            self.verts.append((x, y, z0))
        for x, y in pts_xy:
            self.verts.append((x, y, z1))

        for i in range(n):
            j = (i + 1) % n
            self._push_face(mat, (base_v + i, base_v + j, base_v + n + j, base_v + n + i), (1, 2, 3, 4))
        for i in range(1, n - 1):
            self._push_face(mat, (base_v + n, base_v + n + i, base_v + n + i + 1), (1, 2, 3))
            self._push_face(mat, (base_v, base_v + i + 1, base_v + i), (1, 2, 3))

    def add_cylinder(
        self,
        cx: float,
        cy: float,
        cz: float,
        radius: float,
        height: float,
        mat: str,
        segs: int = 16,
        axis: str = "z",
        radius_top: float | None = None,
        rot_x: float = 0.0,
        rot_y: float = 0.0,
        rot_z: float = 0.0,
    ) -> None:
        r0 = radius
        r1 = radius if radius_top is None else radius_top
        hh = height / 2.0
        base_v = len(self.verts) + 1

        def local_pt(rad: float, ang: float, h_val: float) -> tuple[float, float, float]:
            ca, sa = math.cos(ang) * rad, math.sin(ang) * rad
            if axis == "z":
                p = (ca, sa, h_val)
            elif axis == "y":
                p = (ca, h_val, sa)
            else:  # axis == "x"
                p = (h_val, ca, sa)
            rx, ry, rz = _rotate_xyz(p, rot_x, rot_y, rot_z)
            return (cx + rx, cy + ry, cz + rz)

        for i in range(segs):
            ang = 2.0 * math.pi * i / segs
            self.verts.append(local_pt(r0, ang, -hh))
        for i in range(segs):
            ang = 2.0 * math.pi * i / segs
            self.verts.append(local_pt(r1, ang, hh))

        for i in range(segs):
            j = (i + 1) % segs
            if axis == "y":
                self._push_face(mat, (base_v + i, base_v + segs + i, base_v + segs + j, base_v + j), (1, 2, 3, 4))
            else:
                self._push_face(mat, (base_v + i, base_v + j, base_v + segs + j, base_v + segs + i), (1, 2, 3, 4))

        # Cap bottom & top
        if r0 > 1e-4:
            for i in range(1, segs - 1):
                if axis == "y":
                    self._push_face(mat, (base_v, base_v + i, base_v + i + 1), (1, 2, 3))
                else:
                    self._push_face(mat, (base_v, base_v + i + 1, base_v + i), (1, 2, 3))
        if r1 > 1e-4:
            for i in range(1, segs - 1):
                if axis == "y":
                    self._push_face(mat, (base_v + segs, base_v + segs + i + 1, base_v + segs + i), (1, 2, 3))
                else:
                    self._push_face(mat, (base_v + segs, base_v + segs + i, base_v + segs + i + 1), (1, 2, 3))

    def add_sphere(
        self,
        cx: float,
        cy: float,
        cz: float,
        rx: float,
        ry: float,
        rz: float,
        mat: str,
        rings: int = 8,
        segs: int = 14,
        hemi_top: bool = False,
    ) -> None:
        phi_min = 0.0 if hemi_top else -math.pi / 2.0
        phi_max = math.pi / 2.0
        ring_indices: list[list[int]] = []

        for r in range(rings + 1):
            phi = phi_min + (phi_max - phi_min) * (r / rings)
            cp, sp = math.cos(phi), math.sin(phi)
            row: list[int] = []
            for s in range(segs):
                theta = 2.0 * math.pi * s / segs
                vx = cx + rx * cp * math.cos(theta)
                vy = cy + ry * cp * math.sin(theta)
                vz = cz + rz * sp
                self.verts.append((vx, vy, vz))
                row.append(len(self.verts))
            ring_indices.append(row)

        for r in range(rings):
            for s in range(segs):
                s2 = (s + 1) % segs
                v00 = ring_indices[r][s]
                v01 = ring_indices[r][s2]
                v11 = ring_indices[r + 1][s2]
                v10 = ring_indices[r + 1][s]
                if r == rings - 1:
                    self._push_face(mat, (v00, v01, v10), (1, 2, 3))
                elif not hemi_top and r == 0:
                    self._push_face(mat, (v00, v11, v10), (1, 2, 3))
                else:
                    self._push_face(mat, (v00, v01, v11, v10), (1, 2, 3, 4))

    def add_curved_tube(
        self,
        spine: list[tuple[float, float, float]],
        radii: list[float],
        mat: str,
        segs: int = 10,
        cap_ends: bool = True,
    ) -> None:
        rings: list[list[int]] = []
        n_pts = len(spine)
        for i in range(n_pts):
            p = spine[i]
            if i == 0:
                t = _vec_norm(_vec_sub(spine[1], spine[0]))
            elif i == n_pts - 1:
                t = _vec_norm(_vec_sub(spine[-1], spine[-2]))
            else:
                t = _vec_norm(_vec_sub(spine[i + 1], spine[i - 1]))

            ref = (1.0, 0.0, 0.0) if abs(t[0]) < 0.85 else (0.0, 1.0, 0.0)
            u = _vec_norm(_vec_cross(t, ref))
            v = _vec_norm(_vec_cross(t, u))
            rad = radii[i]
            ring: list[int] = []
            for s in range(segs):
                ang = 2.0 * math.pi * s / segs
                ca, sa = math.cos(ang) * rad, math.sin(ang) * rad
                vx = p[0] + u[0] * ca + v[0] * sa
                vy = p[1] + u[1] * ca + v[1] * sa
                vz = p[2] + u[2] * ca + v[2] * sa
                self.verts.append((vx, vy, vz))
                ring.append(len(self.verts))
            rings.append(ring)

        for i in range(n_pts - 1):
            for s in range(segs):
                s2 = (s + 1) % segs
                self._push_face(mat, (rings[i][s], rings[i][s2], rings[i + 1][s2], rings[i + 1][s]), (1, 2, 3, 4))

        if cap_ends and segs >= 3:
            for s in range(1, segs - 1):
                self._push_face(mat, (rings[0][0], rings[0][s + 1], rings[0][s]), (1, 2, 3))
                self._push_face(mat, (rings[-1][0], rings[-1][s], rings[-1][s + 1]), (1, 2, 3))

    def write(self, obj_path: Path) -> Path:
        obj_path.parent.mkdir(parents=True, exist_ok=True)
        mtl_path = obj_path.with_suffix(".mtl")

        mtl_lines = [f"# Material library for {self.name}"]
        for mname, props in self.materials.items():
            kd = props["kd"]
            ks = props["ks"]
            ns = props["ns"]
            opac = props["d"]
            map_kd = props["map_kd"]
            mtl_lines.extend(
                [
                    f"newmtl {mname}",
                    f"Kd {kd[0]:.3f} {kd[1]:.3f} {kd[2]:.3f}",
                    f"Ks {ks[0]:.3f} {ks[1]:.3f} {ks[2]:.3f}",
                    f"Ns {ns:.1f}",
                    f"d {opac:.3f}",
                    "illum 2",
                ]
            )
            if map_kd:
                mtl_lines.append(f"map_Kd {map_kd}")
            mtl_lines.append("")
        mtl_path.write_text("\n".join(mtl_lines), encoding="utf-8")

        lines = [
            f"# Procedural Multi-Part 3D Asset: {self.name}",
            f"mtllib {mtl_path.name}",
            f"o {self.name}",
        ]
        for x, y, z in self.verts:
            lines.append(f"v {x:.5f} {y:.5f} {z:.5f}")
        for u, v in self.uvs:
            lines.append(f"vt {u:.4f} {v:.4f}")
        for nx, ny, nz in self.normals:
            lines.append(f"vn {nx:.4f} {ny:.4f} {nz:.4f}")

        for mname, faces in self.faces_by_mat.items():
            if not faces:
                continue
            lines.append(f"g {self.name}_{mname}")
            lines.append(f"usemtl {mname}")
            for f in faces:
                toks = " ".join(f"{vi}/{ti}/{ni}" for vi, ti, ni in f)
                lines.append(f"f {toks}")

        obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return obj_path


# =============================================================================
# 3. 12 DETAILED MULTI-PART REUSABLE 3D MESHES (.OBJ + .MTL)
# =============================================================================
def _build_tower_30f_modular() -> Path:
    """1. Detailed 30-floor high-rise residential tower shell with lobby portico, balcony ledges & parapet."""
    b = AdvancedObjBuilder("tower_30f_modular")
    b.add_material("facade_concrete", (0.88, 0.85, 0.80), (0.12, 0.12, 0.12), 24.0, 1.0, "../textures_hd/tower_facade_hd_albedo.png")
    b.add_material("slab_ledge", (0.76, 0.74, 0.70), (0.15, 0.15, 0.15), 20.0)
    b.add_material("balcony_glass", (0.20, 0.34, 0.46), (0.70, 0.78, 0.85), 140.0, 0.82)
    b.add_material("portico_stone", (0.34, 0.36, 0.40), (0.35, 0.35, 0.38), 64.0)
    b.add_material("rooftop_metal", (0.52, 0.56, 0.60), (0.60, 0.60, 0.64), 96.0)
    b.add_material("aviation_red", (0.92, 0.14, 0.12), (0.50, 0.50, 0.50), 90.0)

    w, d = 30.0, 24.0
    floors = 30
    fl_h = 3.1
    total_h = floors * fl_h  # 93.0m

    # Ground podium plinth & recessed double-height grand lobby glass core (z=0..6.2m)
    b.add_box(0.0, 0.0, 0.25, w + 1.2, d + 1.2, 0.50, "portico_stone")
    b.add_box(0.0, 0.0, 3.35, w - 1.6, d - 1.6, 5.70, "balcony_glass")

    # Grand Lobby Entrance Portico on +Y (lobby side) with 4 columns & cantilevered canopy
    b.add_box(0.0, d / 2.0 + 2.1, 4.45, 11.6, 4.2, 0.55, "portico_stone")
    b.add_box(0.0, d / 2.0 + 2.1, 4.82, 11.9, 4.5, 0.20, "slab_ledge")
    for cx in (-4.8, -1.8, 1.8, 4.8):
        b.add_cylinder(cx, d / 2.0 + 3.6, 2.25, 0.32, 4.2, "portico_stone", segs=12, axis="z")

    # Main 28-story upper residential tower shell (z=6.2..93.0m)
    b.add_box(0.0, 0.0, 6.2 + (total_h - 6.2) / 2.0, w - 0.6, d - 0.6, total_h - 6.2, "facade_concrete", uv_scale=(4.0, 8.0))

    # 4 vertical corner shear pilasters + mid-facade vertical fins
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.add_box(sx * (w / 2.0 - 0.35), sy * (d / 2.0 - 0.35), total_h / 2.0, 1.3, 1.3, total_h, "slab_ledge")
    for fx in (-5.5, 5.5):
        b.add_box(fx, d / 2.0 - 0.1, total_h / 2.0, 0.9, 0.9, total_h, "slab_ledge")
        b.add_box(fx, -d / 2.0 + 0.1, total_h / 2.0, 0.9, 0.9, total_h, "slab_ledge")

    # Repeating modular balcony ledges & staggered architectural balcony boxes across all 30 floors
    for fl in range(2, floors + 1):
        z_slab = fl * fl_h
        # Continuous perimeter floor slab cornice every floor
        b.add_box(0.0, 0.0, z_slab, w + 0.35, d + 0.35, 0.28, "slab_ledge")
        # Staggered protruding balconies + glass railings on North/South facades
        bay_xs = (-10.2, 0.0, 10.2) if fl % 2 == 0 else (-10.2, 10.2)
        for bx in bay_xs:
            for side in (-1.0, 1.0):
                by = side * (d / 2.0 + 0.55)
                b.add_box(bx, by, z_slab + 0.06, 5.4, 1.35, 0.22, "slab_ledge")
                b.add_box(bx, side * (d / 2.0 + 1.15), z_slab + 0.68, 5.4, 0.12, 1.05, "balcony_glass")

    # Rooftop parapet wall (z=93.0..94.4m)
    par_h = 1.4
    b.add_box(0.0, d / 2.0 - 0.2, total_h + par_h / 2.0, w + 0.3, 0.45, par_h, "slab_ledge")
    b.add_box(0.0, -d / 2.0 + 0.2, total_h + par_h / 2.0, w + 0.3, 0.45, par_h, "slab_ledge")
    b.add_box(w / 2.0 - 0.2, 0.0, total_h + par_h / 2.0, 0.45, d + 0.3, par_h, "slab_ledge")
    b.add_box(-w / 2.0 + 0.2, 0.0, total_h + par_h / 2.0, 0.45, d + 0.3, par_h, "slab_ledge")

    # Rooftop elevator machine room penthouse + overhead water tank (OHWT) + aviation warning mast
    b.add_box(-4.5, 0.0, total_h + 2.2, 9.0, 8.5, 4.4, "slab_ledge")
    b.add_box(7.5, -2.5, total_h + 1.8, 7.2, 6.0, 3.6, "rooftop_metal")
    b.add_cylinder(-4.5, 0.0, total_h + 6.4, 0.12, 4.0, "rooftop_metal", segs=8, axis="z")
    b.add_sphere(-4.5, 0.0, total_h + 8.55, 0.24, 0.24, 0.24, "aviation_red", rings=6, segs=10)

    return b.write(MESH_DIR / "tower_30f_modular.obj")


def _build_water_tanker_truck() -> Path:
    """2. Classic Hyderabad 12,000L private water tanker: cab + cylindrical steel tank + chassis + 6 wheels."""
    b = AdvancedObjBuilder("water_tanker_truck")
    b.add_material("cab_blue", (0.12, 0.34, 0.62), (0.45, 0.45, 0.48), 80.0)
    b.add_material("cab_trim_orange", (0.92, 0.44, 0.10), (0.35, 0.35, 0.35), 60.0)
    b.add_material("steel_tank", (0.74, 0.78, 0.82), (0.65, 0.68, 0.72), 110.0)
    b.add_material("tank_stripe_cyan", (0.10, 0.56, 0.78), (0.40, 0.40, 0.45), 75.0)
    b.add_material("chassis_dark", (0.14, 0.16, 0.18), (0.20, 0.20, 0.22), 36.0)
    b.add_material("tire_rubber", (0.10, 0.10, 0.11), (0.08, 0.08, 0.08), 16.0)
    b.add_material("rim_steel", (0.68, 0.70, 0.72), (0.60, 0.60, 0.62), 96.0)
    b.add_material("windshield_glass", (0.16, 0.26, 0.34), (0.85, 0.88, 0.92), 160.0, 0.88)
    b.add_material("headlight", (0.98, 0.95, 0.82), (0.90, 0.90, 0.85), 180.0)

    # Heavy C-channel ladder chassis rails (7.4m long) + crossmembers + bumpers
    for sy in (-0.48, 0.48):
        b.add_box(0.0, sy, 0.78, 7.30, 0.14, 0.24, "chassis_dark")
    for cx in (-3.2, -1.6, 0.0, 1.5, 3.1):
        b.add_box(cx, 0.0, 0.78, 0.16, 1.12, 0.20, "chassis_dark")
    b.add_box(3.68, 0.0, 0.74, 0.24, 2.38, 0.28, "cab_trim_orange")  # Front Indian painted bumper
    b.add_box(-3.68, 0.0, 0.76, 0.20, 2.34, 0.24, "chassis_dark")    # Rear underrun bar

    # Boxy Indian truck cab (Ashok Leyland / Tata style)
    b.add_box(2.58, 0.0, 1.78, 1.92, 2.26, 1.66, "cab_blue")
    b.add_box(3.52, 0.0, 1.32, 0.16, 1.94, 0.56, "chassis_dark")     # Front radiator grille
    b.add_box(3.55, 0.0, 2.02, 0.08, 2.04, 0.64, "windshield_glass") # Front windshield
    for sy in (-1.08, 1.08):
        b.add_box(2.72, sy, 2.02, 0.96, 0.14, 0.58, "windshield_glass")  # Side cab windows
        b.add_box(3.32, sy * 1.12, 2.00, 0.06, 0.16, 0.34, "chassis_dark")  # Side mirrors
        b.add_box(2.50, sy * 0.98, 0.64, 0.62, 0.22, 0.10, "chassis_dark")  # Entry steps
    # Twin round headlights + roof luggage visor
    for hy in (-0.82, 0.82):
        b.add_cylinder(3.60, hy, 1.16, 0.13, 0.08, "headlight", segs=12, axis="x")
    b.add_box(2.72, 0.0, 2.74, 1.80, 2.22, 0.18, "cab_trim_orange")

    # Cylindrical 12,000L horizontal steel water tank (L=4.65m, R=1.02m) + domed ends + 3 saddles
    tank_x = -1.05
    tank_z = 1.98
    b.add_cylinder(tank_x, 0.0, tank_z, 1.02, 4.65, "steel_tank", segs=20, axis="x")
    b.add_cylinder(tank_x, 0.0, tank_z, 1.035, 0.55, "tank_stripe_cyan", segs=20, axis="x")
    # Domed front & rear tank bulkheads
    b.add_sphere(tank_x + 2.32, 0.0, tank_z, 0.26, 1.01, 1.01, "steel_tank", rings=6, segs=16)
    b.add_sphere(tank_x - 2.32, 0.0, tank_z, 0.26, 1.01, 1.01, "steel_tank", rings=6, segs=16)
    # 3 heavy tank support saddles + 2 top manhole hatches
    for sx in (-2.65, -1.05, 0.55):
        b.add_box(sx, 0.0, 1.12, 0.28, 1.65, 0.48, "chassis_dark")
    for hx in (-1.95, -0.15):
        b.add_cylinder(hx, 0.0, tank_z + 1.05, 0.26, 0.18, "chassis_dark", segs=12, axis="z")
    # Rear gravity discharge manifold pipe & hose reel + inspection ladder
    b.add_cylinder(-3.55, 0.0, 1.18, 0.09, 0.45, "tank_stripe_cyan", segs=10, axis="x")
    b.add_cylinder(-3.50, 0.55, 1.50, 0.24, 0.16, "cab_trim_orange", segs=12, axis="x")
    for ly in (-0.28, 0.28):
        b.add_cylinder(-3.56, ly, 1.98, 0.025, 1.95, "chassis_dark", segs=8, axis="z")
    for lz in (1.20, 1.55, 1.90, 2.25, 2.60):
        b.add_cylinder(-3.56, 0.0, lz, 0.02, 0.56, "chassis_dark", segs=8, axis="y")

    # 6 heavy truck wheels (2 front steer + 4 rear tandem/heavy-load wheels, R=0.50m grounded at z=0)
    wheel_positions = [
        (2.45, -1.06),
        (2.45, 1.06),
        (-1.15, -1.06),
        (-1.15, 1.06),
        (-2.45, -1.06),
        (-2.45, 1.06),
    ]
    for wx, wy in wheel_positions:
        b.add_cylinder(wx, wy, 0.50, 0.50, 0.30, "tire_rubber", segs=16, axis="y")
        b.add_cylinder(wx, wy, 0.50, 0.27, 0.32, "rim_steel", segs=12, axis="y")
        # Wheel arch mudguard
        b.add_box(wx, wy, 1.08, 1.10, 0.36, 0.06, "chassis_dark")

    return b.write(MESH_DIR / "water_tanker_truck.obj")


def _build_festival_tent_pandal() -> Path:
    """3. Indian festival/wedding pandal shamiyana: cloth canopy + 6 vertical poles + decorative side drapes."""
    b = AdvancedObjBuilder("festival_tent_pandal")
    b.add_material("canopy_saffron", (0.94, 0.42, 0.10), (0.10, 0.10, 0.10), 16.0)
    b.add_material("canopy_crimson", (0.76, 0.12, 0.16), (0.12, 0.12, 0.12), 18.0)
    b.add_material("drape_cream", (0.96, 0.91, 0.78), (0.08, 0.08, 0.08), 14.0)
    b.add_material("marigold_gold", (0.98, 0.72, 0.06), (0.15, 0.15, 0.10), 22.0)
    b.add_material("pole_metal", (0.64, 0.66, 0.70), (0.50, 0.50, 0.55), 80.0)

    L, W = 6.0, 4.0
    eave_z = 2.65
    ridge_z = 3.35

    # 6 vertical support poles (3 per side) wrapped in festive crimson cloth + steel footplates
    pole_xs = (-L / 2.0, 0.0, L / 2.0)
    pole_ys = (-W / 2.0, W / 2.0)
    for px in pole_xs:
        for py in pole_ys:
            b.add_box(px, py, 0.03, 0.24, 0.24, 0.06, "pole_metal")
            b.add_cylinder(px, py, eave_z / 2.0, 0.055, eave_z, "canopy_crimson", segs=10, axis="z")
            # Decorative pleated cloth wrap bulge near mid-height
            b.add_cylinder(px, py, 1.35, 0.095, 0.30, "marigold_gold", segs=10, axis="z")

    # Perimeter metal truss eave bars
    b.add_box(0.0, -W / 2.0, eave_z, L + 0.1, 0.08, 0.08, "pole_metal")
    b.add_box(0.0, W / 2.0, eave_z, L + 0.1, 0.08, 0.08, "pole_metal")
    b.add_box(-L / 2.0, 0.0, eave_z, 0.08, W + 0.1, 0.08, "pole_metal")
    b.add_box(L / 2.0, 0.0, eave_z, 0.08, W + 0.1, 0.08, "pole_metal")

    # Pitched multi-panel festive striped cloth canopy (alternating saffron & cream stripes)
    stripes = 6
    dx = L / stripes
    for i in range(stripes):
        x0 = -L / 2.0 + i * dx
        x1 = x0 + dx
        mat = "canopy_saffron" if i % 2 == 0 else "drape_cream"
        # South roof slope (-Y to ridge)
        b.add_quad((x0, -W / 2.0 - 0.12, eave_z - 0.04), (x1, -W / 2.0 - 0.12, eave_z - 0.04), (x1, 0.0, ridge_z), (x0, 0.0, ridge_z), mat, double_sided=True)
        # North roof slope (+Y to ridge)
        b.add_quad((x1, W / 2.0 + 0.12, eave_z - 0.04), (x0, W / 2.0 + 0.12, eave_z - 0.04), (x0, 0.0, ridge_z), (x1, 0.0, ridge_z), mat, double_sided=True)

    # Gable end triangles
    b.add_tri((-L / 2.0, -W / 2.0, eave_z), (-L / 2.0, W / 2.0, eave_z), (-L / 2.0, 0.0, ridge_z), "canopy_crimson", double_sided=True)
    b.add_tri((L / 2.0, W / 2.0, eave_z), (L / 2.0, -W / 2.0, eave_z), (L / 2.0, 0.0, ridge_z), "canopy_crimson", double_sided=True)

    # Decorative scalloped side drapes/valances around all 4 eaves + corner swags
    for side in (-1.0, 1.0):
        sy = side * (W / 2.0 + 0.08)
        for i in range(8):
            x0 = -L / 2.0 + i * (L / 8.0)
            x1 = x0 + (L / 8.0)
            xm = (x0 + x1) / 2.0
            drop = 0.56 if i % 2 == 0 else 0.42
            mat = "canopy_crimson" if i % 2 == 0 else "marigold_gold"
            b.add_quad((x0, sy, eave_z), (x1, sy, eave_z), (x1, sy, eave_z - drop * 0.72), (x0, sy, eave_z - drop * 0.72), mat, double_sided=True)
            b.add_tri((x0, sy, eave_z - drop * 0.72), (x1, sy, eave_z - drop * 0.72), (xm, sy, eave_z - drop), mat, double_sided=True)
    for end_x in (-L / 2.0 - 0.06, L / 2.0 + 0.06):
        for j in range(5):
            y0 = -W / 2.0 + j * (W / 5.0)
            y1 = y0 + (W / 5.0)
            mat = "drape_cream" if j % 2 == 0 else "canopy_saffron"
            b.add_quad((end_x, y0, eave_z), (end_x, y1, eave_z), (end_x, y1, eave_z - 0.48), (end_x, y0, eave_z - 0.48), mat, double_sided=True)

    # Full-height pleated decorative backdrop curtains on the two rear corners
    for cx in (-L / 2.0 + 0.25, L / 2.0 - 0.25):
        b.add_box(cx, W / 2.0 - 0.04, 1.32, 0.55, 0.08, 2.55, "drape_cream")
        b.add_box(cx, -W / 2.0 + 0.04, 1.32, 0.55, 0.08, 2.55, "drape_cream")

    return b.write(MESH_DIR / "festival_tent_pandal.obj")


def _build_security_boom_gate() -> Path:
    """4. Guard booth + motorized red-white striped barrier arm + far-end rest fork."""
    b = AdvancedObjBuilder("security_boom_gate")
    b.add_material("booth_wall", (0.90, 0.93, 0.96), (0.20, 0.20, 0.22), 36.0)
    b.add_material("booth_navy", (0.10, 0.22, 0.40), (0.30, 0.30, 0.35), 64.0)
    b.add_material("booth_glass", (0.22, 0.42, 0.56), (0.85, 0.88, 0.92), 160.0, 0.72)
    b.add_material("pedestal_yellow", (0.95, 0.74, 0.08), (0.45, 0.45, 0.40), 80.0)
    b.add_material("boom_red", (0.88, 0.14, 0.14), (0.40, 0.40, 0.40), 80.0)
    b.add_material("boom_white", (0.96, 0.97, 0.98), (0.40, 0.40, 0.40), 80.0)
    b.add_material("metal_dark", (0.18, 0.20, 0.24), (0.50, 0.50, 0.55), 90.0)

    # Guard Booth positioned at y = -1.55m
    by = -1.55
    b.add_box(0.0, by, 0.06, 1.66, 1.66, 0.12, "metal_dark")        # Plinth base
    b.add_box(0.0, by, 0.62, 1.50, 1.50, 1.00, "booth_navy")        # Lower insulated panels
    b.add_box(0.0, by, 1.52, 1.44, 1.44, 0.80, "booth_glass")       # 360° observation glazing
    # 4 corner booth mullions
    for sx in (-0.70, 0.70):
        for sy in (-0.70, 0.70):
            b.add_box(sx, by + sy, 1.52, 0.12, 0.12, 0.84, "booth_wall")
    # Overhanging canopy roof + "SECURITY" fascia band
    b.add_box(0.0, by, 2.04, 1.88, 1.88, 0.24, "booth_navy")
    b.add_box(0.0, by, 2.22, 1.96, 1.96, 0.12, "booth_wall")

    # Motorized boom barrier pedestal at origin (0, 0)
    b.add_box(0.0, 0.0, 0.04, 0.48, 0.48, 0.08, "metal_dark")
    b.add_box(0.0, 0.0, 0.58, 0.36, 0.36, 1.00, "pedestal_yellow")
    b.add_box(0.0, 0.0, 1.12, 0.40, 0.40, 0.10, "metal_dark")
    # Top amber flasher dome + RFID / MyGate QR reader post
    b.add_cylinder(0.0, 0.0, 1.24, 0.075, 0.14, "boom_red", segs=12, axis="z")
    b.add_box(0.24, -0.18, 0.90, 0.12, 0.16, 0.22, "metal_dark")

    # Motorized red-white striped barrier arm extending 4.2m along +Y at z=0.92m
    b.add_cylinder(0.0, 0.22, 0.92, 0.09, 0.16, "metal_dark", segs=12, axis="x")
    arm_len = 4.20
    n_segs = 8
    seg_l = arm_len / n_segs
    for i in range(n_segs):
        cy = 0.22 + (i + 0.5) * seg_l
        mat = "boom_red" if i % 2 == 0 else "boom_white"
        b.add_box(0.0, cy, 0.92, 0.055, seg_l, 0.095, mat)
        # Hanging visibility fringe strips under boom
        if i % 2 == 0:
            b.add_box(0.0, cy, 0.72, 0.02, 0.03, 0.30, "boom_white")

    # Far-end steel rest fork at y = 4.18m
    b.add_box(0.0, 4.18, 0.03, 0.26, 0.26, 0.06, "metal_dark")
    b.add_cylinder(0.0, 4.18, 0.45, 0.035, 0.84, "pedestal_yellow", segs=10, axis="z")
    b.add_box(-0.06, 4.18, 0.92, 0.025, 0.08, 0.16, "metal_dark")
    b.add_box(0.06, 4.18, 0.92, 0.025, 0.08, 0.16, "metal_dark")

    return b.write(MESH_DIR / "security_boom_gate.obj")


def _build_resident_pedestrian() -> Path:
    """5. Articulated standing adult silhouette (1.72m tall): legs, torso, arms, head."""
    b = AdvancedObjBuilder("resident_pedestrian")
    b.add_material("skin_tone", (0.64, 0.44, 0.32), (0.12, 0.10, 0.08), 24.0)
    b.add_material("hair_dark", (0.10, 0.09, 0.09), (0.15, 0.15, 0.15), 32.0)
    b.add_material("kurta_shirt", (0.18, 0.44, 0.68), (0.10, 0.10, 0.12), 16.0)
    b.add_material("trousers", (0.20, 0.24, 0.30), (0.08, 0.08, 0.10), 14.0)
    b.add_material("shoes", (0.14, 0.12, 0.12), (0.20, 0.20, 0.20), 30.0)

    # Shoes & articulated walking-stance legs (z=0..0.86m)
    b.add_box(0.08, -0.10, 0.04, 0.24, 0.10, 0.08, "shoes")
    b.add_box(-0.06, 0.10, 0.04, 0.24, 0.10, 0.08, "shoes")
    # Calves & thighs
    b.add_cylinder(0.04, -0.10, 0.26, 0.058, 0.40, "trousers", segs=10, axis="z", radius_top=0.068, rot_y=0.08)
    b.add_cylinder(-0.04, 0.10, 0.26, 0.058, 0.40, "trousers", segs=10, axis="z", radius_top=0.068, rot_y=-0.08)
    b.add_cylinder(0.02, -0.10, 0.64, 0.070, 0.42, "trousers", segs=10, axis="z", radius_top=0.082, rot_y=-0.05)
    b.add_cylinder(-0.02, 0.10, 0.64, 0.070, 0.42, "trousers", segs=10, axis="z", radius_top=0.082, rot_y=0.05)

    # Pelvis + sculpted torso/kurta (z=0.82..1.42m)
    b.add_box(0.0, 0.0, 0.88, 0.22, 0.34, 0.16, "trousers")
    b.add_box(0.0, 0.0, 1.18, 0.24, 0.38, 0.48, "kurta_shirt")
    # Shoulders
    for sy in (-0.22, 0.22):
        b.add_sphere(0.0, sy, 1.37, 0.075, 0.075, 0.075, "kurta_shirt", rings=6, segs=10)

    # Left & right arms (slight natural swing) + hands
    b.add_cylinder(-0.03, -0.24, 1.22, 0.048, 0.30, "kurta_shirt", segs=10, axis="z", rot_y=-0.16)
    b.add_cylinder(0.03, 0.24, 1.22, 0.048, 0.30, "kurta_shirt", segs=10, axis="z", rot_y=0.16)
    b.add_cylinder(-0.02, -0.24, 0.96, 0.040, 0.26, "skin_tone", segs=10, axis="z", rot_y=0.12)
    b.add_cylinder(0.04, 0.24, 0.96, 0.040, 0.26, "skin_tone", segs=10, axis="z", rot_y=-0.10)
    b.add_sphere(0.01, -0.24, 0.82, 0.042, 0.038, 0.052, "skin_tone", rings=5, segs=8)
    b.add_sphere(0.03, 0.24, 0.82, 0.042, 0.038, 0.052, "skin_tone", rings=5, segs=8)

    # Neck + Head + Hair (top at 1.72m)
    b.add_cylinder(0.0, 0.0, 1.46, 0.052, 0.10, "skin_tone", segs=10, axis="z")
    b.add_sphere(0.01, 0.0, 1.59, 0.105, 0.095, 0.122, "skin_tone", rings=8, segs=12)
    b.add_sphere(-0.01, 0.0, 1.63, 0.108, 0.098, 0.090, "hair_dark", rings=6, segs=12, hemi_top=True)

    return b.write(MESH_DIR / "resident_pedestrian.obj")


def _build_playing_child() -> Path:
    """6. Smaller playing child silhouette (exact 1.05m tall) in lively stepping posture."""
    b = AdvancedObjBuilder("playing_child")
    b.add_material("skin_tone", (0.66, 0.46, 0.34), (0.12, 0.10, 0.08), 24.0)
    b.add_material("hair_dark", (0.10, 0.09, 0.09), (0.15, 0.15, 0.15), 28.0)
    b.add_material("tshirt_orange", (0.96, 0.45, 0.09), (0.12, 0.12, 0.12), 18.0)
    b.add_material("shorts_blue", (0.16, 0.38, 0.72), (0.10, 0.10, 0.10), 16.0)
    b.add_material("sneakers_white", (0.92, 0.94, 0.96), (0.20, 0.20, 0.20), 28.0)
    b.add_material("backpack_green", (0.16, 0.66, 0.34), (0.12, 0.12, 0.12), 20.0)

    # Sneakers & running-stride legs (z=0..0.48m)
    b.add_box(0.07, -0.07, 0.03, 0.16, 0.075, 0.06, "sneakers_white")
    b.add_box(-0.07, 0.07, 0.03, 0.16, 0.075, 0.06, "sneakers_white")
    b.add_cylinder(0.04, -0.07, 0.17, 0.038, 0.24, "skin_tone", segs=10, axis="z", rot_y=0.18)
    b.add_cylinder(-0.04, 0.07, 0.17, 0.038, 0.24, "skin_tone", segs=10, axis="z", rot_y=-0.18)
    b.add_cylinder(0.02, -0.07, 0.38, 0.048, 0.22, "shorts_blue", segs=10, axis="z", rot_y=-0.10)
    b.add_cylinder(-0.02, 0.07, 0.38, 0.048, 0.22, "shorts_blue", segs=10, axis="z", rot_y=0.10)

    # Shorts waist + t-shirt torso + playful mini backpack (z=0.46..0.82m)
    b.add_box(0.0, 0.0, 0.50, 0.17, 0.24, 0.12, "shorts_blue")
    b.add_box(0.0, 0.0, 0.69, 0.18, 0.26, 0.28, "tshirt_orange")
    b.add_box(-0.13, 0.0, 0.68, 0.10, 0.20, 0.22, "backpack_green")

    # Animated swinging arms
    b.add_cylinder(0.05, -0.17, 0.72, 0.034, 0.22, "tshirt_orange", segs=8, axis="z", rot_y=-0.42)
    b.add_cylinder(-0.05, 0.17, 0.72, 0.034, 0.22, "tshirt_orange", segs=8, axis="z", rot_y=0.42)
    b.add_sphere(0.11, -0.17, 0.62, 0.032, 0.030, 0.035, "skin_tone", rings=5, segs=8)
    b.add_sphere(-0.11, 0.17, 0.62, 0.032, 0.030, 0.035, "skin_tone", rings=5, segs=8)

    # Neck + proportionally larger child head reaching exact z=1.05m
    b.add_cylinder(0.0, 0.0, 0.84, 0.038, 0.06, "skin_tone", segs=8, axis="z")
    b.add_sphere(0.01, 0.0, 0.945, 0.092, 0.086, 0.100, "skin_tone", rings=8, segs=12)
    b.add_sphere(-0.005, 0.0, 0.968, 0.095, 0.090, 0.082, "hair_dark", rings=6, segs=12, hemi_top=True)

    return b.write(MESH_DIR / "playing_child.obj")


def _build_stray_dog() -> Path:
    """7. Indian Pariah / Indie stray dog: quadruped body + 4 legs + head + snout + ears + curled tail."""
    b = AdvancedObjBuilder("stray_dog")
    b.add_material("fur_fawn", (0.72, 0.50, 0.28), (0.10, 0.09, 0.08), 18.0)
    b.add_material("fur_chest", (0.86, 0.78, 0.66), (0.08, 0.08, 0.08), 14.0)
    b.add_material("nose_dark", (0.10, 0.09, 0.09), (0.35, 0.35, 0.35), 48.0)

    # Ribcage chest + slightly slimmer abdomen/hindquarters (centered around z=0.35m)
    b.add_sphere(0.10, 0.0, 0.35, 0.20, 0.125, 0.13, "fur_fawn", rings=7, segs=12)
    b.add_cylinder(-0.04, 0.0, 0.35, 0.115, 0.38, "fur_fawn", segs=12, axis="x", radius_top=0.125)
    b.add_sphere(-0.22, 0.0, 0.35, 0.14, 0.11, 0.115, "fur_fawn", rings=6, segs=10)
    b.add_sphere(0.14, 0.0, 0.32, 0.16, 0.095, 0.10, "fur_chest", rings=6, segs=10)

    # 4 quadruped legs + paws grounded at z=0
    legs = [
        (0.18, -0.08, 0.06),   # front-right
        (0.18, 0.08, -0.06),   # front-left
        (-0.22, -0.08, -0.08), # rear-right
        (-0.22, 0.08, 0.08),   # rear-left
    ]
    for lx, ly, tilt in legs:
        b.add_cylinder(lx, ly, 0.24, 0.036, 0.22, "fur_fawn", segs=8, axis="z", radius_top=0.046, rot_y=tilt)
        b.add_cylinder(lx + tilt * 0.10, ly, 0.09, 0.026, 0.16, "fur_chest", segs=8, axis="z", radius_top=0.032)
        b.add_sphere(lx + tilt * 0.10 + 0.02, ly, 0.025, 0.042, 0.030, 0.025, "fur_chest", rings=4, segs=8)

    # Neck + Head + Snout + Nose + Pointed Alert Ears
    b.add_cylinder(0.28, 0.0, 0.45, 0.068, 0.18, "fur_fawn", segs=10, axis="z", radius_top=0.058, rot_y=0.45)
    b.add_sphere(0.36, 0.0, 0.52, 0.095, 0.078, 0.082, "fur_fawn", rings=7, segs=10)
    b.add_cylinder(0.47, 0.0, 0.50, 0.042, 0.12, "fur_fawn", segs=8, axis="x", radius_top=0.030)
    b.add_sphere(0.535, 0.0, 0.505, 0.024, 0.026, 0.022, "nose_dark", rings=4, segs=8)
    for ey in (-0.055, 0.055):
        b.add_cylinder(0.34, ey, 0.60, 0.026, 0.09, "fur_fawn", segs=6, axis="z", radius_top=0.006, rot_x=ey * 2.4)

    # Classic Indian Pariah upward-curling tail
    tail_spine = [
        (-0.33, 0.0, 0.38),
        (-0.42, 0.0, 0.44),
        (-0.46, 0.0, 0.54),
        (-0.42, 0.0, 0.62),
        (-0.36, 0.0, 0.64),
    ]
    b.add_curved_tube(tail_spine, [0.026, 0.023, 0.020, 0.016, 0.010], "fur_fawn", segs=8)

    return b.write(MESH_DIR / "stray_dog.obj")


def _build_housekeeping_trolley() -> Path:
    """8. Pushed society housekeeping/garbage trolley with wheels, dual waste bins, mop bucket & handle."""
    b = AdvancedObjBuilder("housekeeping_trolley")
    b.add_material("frame_steel", (0.28, 0.32, 0.38), (0.55, 0.55, 0.60), 96.0)
    b.add_material("bin_green", (0.12, 0.56, 0.26), (0.25, 0.25, 0.25), 48.0)
    b.add_material("bin_blue", (0.14, 0.38, 0.74), (0.25, 0.25, 0.25), 48.0)
    b.add_material("mop_yellow", (0.96, 0.78, 0.08), (0.30, 0.30, 0.25), 55.0)
    b.add_material("wheel_dark", (0.14, 0.14, 0.16), (0.15, 0.15, 0.15), 24.0)
    b.add_material("shelf_grey", (0.58, 0.62, 0.66), (0.25, 0.25, 0.25), 40.0)

    # 4 caster/fixed wheels grounded at z=0
    b.add_cylinder(-0.46, -0.24, 0.085, 0.085, 0.04, "wheel_dark", segs=12, axis="y")
    b.add_cylinder(-0.46, 0.24, 0.085, 0.085, 0.04, "wheel_dark", segs=12, axis="y")
    b.add_cylinder(0.46, -0.22, 0.065, 0.065, 0.035, "wheel_dark", segs=10, axis="y")
    b.add_cylinder(0.46, 0.22, 0.065, 0.065, 0.035, "wheel_dark", segs=10, axis="y")

    # Lower deck platform + vertical tubular uprights + supply shelves
    b.add_box(0.0, 0.0, 0.16, 1.18, 0.56, 0.05, "frame_steel")
    for ux in (-0.54, 0.06):
        for uy in (-0.25, 0.25):
            b.add_cylinder(ux, uy, 0.58, 0.018, 0.84, "frame_steel", segs=8, axis="z")
    b.add_box(-0.24, 0.0, 0.52, 0.58, 0.50, 0.04, "shelf_grey")
    b.add_box(-0.24, 0.0, 0.86, 0.58, 0.50, 0.04, "shelf_grey")

    # Dual segregated society waste bins (Green Wet + Blue Dry) sitting on forward deck
    b.add_box(0.32, -0.14, 0.48, 0.38, 0.24, 0.58, "bin_green")
    b.add_box(0.32, -0.14, 0.79, 0.40, 0.26, 0.05, "bin_green")
    b.add_box(0.32, 0.14, 0.48, 0.38, 0.24, 0.58, "bin_blue")
    b.add_box(0.32, 0.14, 0.79, 0.40, 0.26, 0.05, "bin_blue")

    # Yellow mop wringer bucket + angled mop handle on middle deck
    b.add_box(-0.24, 0.0, 0.34, 0.34, 0.30, 0.32, "mop_yellow")
    b.add_cylinder(-0.18, 0.18, 0.76, 0.014, 1.18, "shelf_grey", segs=8, axis="z", rot_y=0.14)

    # Rear ergonomic tubular push handlebar
    b.add_cylinder(-0.62, 0.0, 0.96, 0.018, 0.52, "frame_steel", segs=8, axis="y")
    for uy in (-0.25, 0.25):
        b.add_cylinder(-0.58, uy, 0.96, 0.016, 0.10, "frame_steel", segs=8, axis="x")

    return b.write(MESH_DIR / "housekeeping_trolley.obj")


def _build_palm_tree() -> Path:
    """9. Ornamental Hyderabad palm tree: planter + curved ringed trunk + layered arched frond canopy."""
    b = AdvancedObjBuilder("palm_tree")
    b.add_material("planter_stone", (0.62, 0.44, 0.32), (0.12, 0.12, 0.12), 18.0)
    b.add_material("soil_dark", (0.26, 0.20, 0.15), (0.05, 0.05, 0.05), 10.0)
    b.add_material("trunk_bark", (0.50, 0.44, 0.38), (0.10, 0.10, 0.10), 14.0)
    b.add_material("crownshaft", (0.24, 0.50, 0.20), (0.18, 0.20, 0.15), 28.0)
    b.add_material("frond_green", (0.14, 0.46, 0.16), (0.16, 0.22, 0.14), 30.0)
    b.add_material("frond_bright", (0.22, 0.58, 0.20), (0.18, 0.24, 0.16), 32.0)
    b.add_material("coconut_brown", (0.36, 0.24, 0.12), (0.14, 0.12, 0.10), 22.0)

    # Decorative octagonal masonry planter base (z=0..0.48m)
    b.add_cylinder(0.0, 0.0, 0.24, 0.62, 0.48, "planter_stone", segs=8, axis="z", radius_top=0.68)
    b.add_cylinder(0.0, 0.0, 0.44, 0.54, 0.08, "soil_dark", segs=8, axis="z")

    # Gently curved tapered trunk spine (z=0.40..5.45m)
    spine: list[tuple[float, float, float]] = []
    radii: list[float] = []
    steps = 11
    for i in range(steps + 1):
        t = i / steps
        z = 0.40 + t * 5.05
        x = 0.42 * math.sin(t * math.pi * 0.72)
        y = 0.16 * math.sin(t * math.pi * 0.95)
        r = 0.25 * (1.0 - t) + 0.135 * t + (0.012 if i % 2 == 0 else -0.006)
        spine.append((x, y, z))
        radii.append(r)
    b.add_curved_tube(spine, radii, "trunk_bark", segs=10)

    # Smooth green crownshaft extending above trunk
    cx, cy, cz = spine[-1]
    crown_spine = [(cx, cy, cz), (cx + 0.02, cy, cz + 0.45), (cx + 0.03, cy, cz + 0.88)]
    b.add_curved_tube(crown_spine, [0.14, 0.155, 0.12], "crownshaft", segs=10)
    top_x, top_y, top_z = crown_spine[-1]

    # Small cluster of coconuts tucked beneath the crown
    for k in range(5):
        ang = 2.0 * math.pi * k / 5.0
        b.add_sphere(top_x + math.cos(ang) * 0.20, top_y + math.sin(ang) * 0.20, top_z - 0.18, 0.09, 0.09, 0.11, "coconut_brown", rings=5, segs=8)

    # Layered arched frond canopy (3 vertical tiers, 15 lush arched fronds)
    tiers = [
        (6, 0.15, 2.55, 0.45, -0.55, "frond_green"),   # Lower drooping ring
        (6, 0.55, 2.35, 0.85, -0.15, "frond_bright"),  # Mid spreading ring
        (3, 1.10, 1.65, 1.15, 0.35, "frond_bright"),   # Upper crown plumes
    ]
    for count, phase, length, rise, tip_drop, mat in tiers:
        for i in range(count):
            az = phase + 2.0 * math.pi * i / count
            ca, sa = math.cos(az), math.sin(az)
            # Side perpendicular vector for angled V-blade leaflets
            px, py = -sa, ca
            f_segs = 5
            prev_c = (top_x, top_y, top_z)
            prev_l = prev_c
            prev_r = prev_c
            for s in range(1, f_segs + 1):
                u = s / f_segs
                dist = length * u
                dz = rise * math.sin(u * math.pi * 0.82) + tip_drop * (u * u)
                width = 0.44 * math.sin(u * math.pi) + 0.04
                droop = 0.14 * math.sin(u * math.pi)
                cur_c = (top_x + ca * dist, top_y + sa * dist, top_z + dz)
                cur_l = (cur_c[0] + px * width, cur_c[1] + py * width, cur_c[2] - droop)
                cur_r = (cur_c[0] - px * width, cur_c[1] - py * width, cur_c[2] - droop)
                if s == 1:
                    b.add_tri(prev_c, cur_c, cur_l, mat, double_sided=True)
                    b.add_tri(prev_c, cur_r, cur_c, mat, double_sided=True)
                else:
                    b.add_quad(prev_c, cur_c, cur_l, prev_l, mat, double_sided=True)
                    b.add_quad(prev_c, prev_r, cur_r, cur_c, mat, double_sided=True)
                prev_c, prev_l, prev_r = cur_c, cur_l, cur_r

    return b.write(MESH_DIR / "palm_tree.obj")


def _build_cleanbot_4w() -> Path:
    """10. Wide low-profile autonomous floor scrubber with rotating brush deck + squeegee + twin cameras."""
    b = AdvancedObjBuilder("cleanbot_4w")
    b.add_material("shell_white", (0.93, 0.96, 0.98), (0.45, 0.48, 0.50), 96.0)
    b.add_material("accent_aqua", (0.06, 0.68, 0.78), (0.50, 0.55, 0.60), 110.0)
    b.add_material("chassis_slate", (0.18, 0.22, 0.28), (0.30, 0.32, 0.36), 60.0)
    b.add_material("brush_bristle", (0.14, 0.36, 0.62), (0.12, 0.14, 0.16), 24.0)
    b.add_material("rubber_squeegee", (0.12, 0.13, 0.14), (0.15, 0.15, 0.15), 22.0)
    b.add_material("camera_visor", (0.05, 0.08, 0.12), (0.85, 0.90, 0.95), 180.0)
    b.add_material("led_cyan", (0.22, 0.86, 0.98), (0.90, 0.95, 1.00), 160.0)

    # Low-profile wide rounded industrial scrubber chassis (0.78m L x 0.62m W x 0.72m H)
    lower_pts = rounded_rect_pts(0.76, 0.58, 0.11, segs_per_corner=4)
    b.add_extruded_polygon(lower_pts, 0.08, 0.24, "chassis_slate")
    mid_pts = rounded_rect_pts(0.74, 0.60, 0.12, segs_per_corner=4)
    b.add_extruded_polygon(mid_pts, 0.24, 0.56, "shell_white")
    # Cyan status lightbar collar
    ring_pts = rounded_rect_pts(0.68, 0.54, 0.10, segs_per_corner=4)
    b.add_extruded_polygon(ring_pts, 0.56, 0.60, "led_cyan")
    # Clean-water & dirty-recovery tank upper domes + lids
    top_pts = rounded_rect_pts(0.64, 0.50, 0.09, segs_per_corner=4)
    b.add_extruded_polygon(top_pts, 0.60, 0.68, "accent_aqua")
    b.add_cylinder(0.14, 0.0, 0.70, 0.11, 0.04, "chassis_slate", segs=12, axis="z")
    b.add_cylinder(-0.16, 0.0, 0.70, 0.11, 0.04, "chassis_slate", segs=12, axis="z")

    # Front-underneath wide dual rotating disc scrub brush deck (protrudes slightly for wall-edge scrubbing)
    b.add_box(0.22, 0.0, 0.09, 0.36, 0.68, 0.07, "accent_aqua")  # Brush deck shroud
    for by in (-0.17, 0.17):
        b.add_cylinder(0.23, by, 0.045, 0.165, 0.055, "brush_bristle", segs=16, axis="z")
        b.add_cylinder(0.23, by, 0.075, 0.06, 0.04, "chassis_slate", segs=10, axis="z")

    # Rear curved parabolic squeegee bar + vacuum recovery arch hose
    squeegee_spine = [
        (-0.43, -0.34, 0.035),
        (-0.48, -0.18, 0.035),
        (-0.50, 0.0, 0.035),
        (-0.48, 0.18, 0.035),
        (-0.43, 0.34, 0.035),
    ]
    b.add_curved_tube(squeegee_spine, [0.028, 0.030, 0.032, 0.030, 0.028], "rubber_squeegee", segs=8)
    b.add_box(-0.44, 0.0, 0.08, 0.12, 0.18, 0.06, "chassis_slate")
    hose_spine = [(-0.48, 0.0, 0.06), (-0.52, 0.0, 0.22), (-0.42, 0.0, 0.36), (-0.34, 0.0, 0.42)]
    b.add_curved_tube(hose_spine, [0.024, 0.024, 0.024, 0.024], "rubber_squeegee", segs=8)

    # Front recessed twin global-shutter stereo vision camera brow
    b.add_box(0.36, 0.0, 0.50, 0.06, 0.34, 0.09, "camera_visor")
    for cy in (-0.095, 0.095):
        b.add_cylinder(0.395, cy, 0.50, 0.026, 0.03, "led_cyan", segs=12, axis="x")
        b.add_cylinder(0.405, cy, 0.50, 0.016, 0.02, "camera_visor", segs=10, axis="x")

    return b.write(MESH_DIR / "cleanbot_4w.obj")


def _build_wastebot_hd() -> Path:
    """11. Heavy-duty B1 garbage bin hauler with rear hydraulic bin clamp + yellow beacon."""
    b = AdvancedObjBuilder("wastebot_hd")
    b.add_material("steel_slate", (0.20, 0.23, 0.27), (0.40, 0.42, 0.46), 72.0)
    b.add_material("safety_amber", (0.94, 0.64, 0.06), (0.45, 0.45, 0.38), 88.0)
    b.add_material("bumper_rubber", (0.10, 0.10, 0.11), (0.10, 0.10, 0.10), 18.0)
    b.add_material("hydraulic_chrome", (0.82, 0.85, 0.88), (0.85, 0.88, 0.90), 160.0)
    b.add_material("beacon_yellow", (1.00, 0.84, 0.05), (0.95, 0.90, 0.30), 170.0)
    b.add_material("sensor_glass", (0.06, 0.08, 0.12), (0.85, 0.88, 0.92), 180.0)

    # Rugged heavy-duty chassis (1.12m L x 0.74m W, ground clearance 0.10m)
    base_pts = rounded_rect_pts(0.92, 0.72, 0.07, segs_per_corner=3)
    b.add_extruded_polygon(base_pts, 0.10, 0.34, "steel_slate")
    # Heavy front rubber crash bumper + side rub rails
    b.add_box(0.50, 0.0, 0.21, 0.10, 0.76, 0.16, "bumper_rubber")
    for sy in (-0.37, 0.37):
        b.add_box(0.0, sy, 0.22, 0.86, 0.04, 0.10, "bumper_rubber")

    # Forward LiFePO4 battery & compute housing with amber hazard cowling
    b.add_box(0.14, 0.0, 0.50, 0.62, 0.64, 0.32, "safety_amber")
    b.add_box(0.14, 0.0, 0.68, 0.56, 0.58, 0.05, "steel_slate")
    # Front stereo vision sensor pod
    b.add_box(0.45, 0.0, 0.58, 0.08, 0.30, 0.09, "sensor_glass")
    for cy in (-0.085, 0.085):
        b.add_cylinder(0.495, cy, 0.58, 0.022, 0.025, "hydraulic_chrome", segs=10, axis="x")

    # Top yellow rotating warning beacon on protective mast (z=0.70..0.90m)
    b.add_cylinder(0.28, 0.0, 0.76, 0.032, 0.12, "steel_slate", segs=10, axis="z")
    b.add_cylinder(0.28, 0.0, 0.86, 0.068, 0.11, "beacon_yellow", segs=14, axis="z")
    b.add_sphere(0.28, 0.0, 0.915, 0.068, 0.068, 0.045, "beacon_yellow", rings=5, segs=12, hemi_top=True)

    # Rear Hydraulic 240L Garbage Bin Clamp Mechanism (x = -0.24 .. -0.78m)
    # Twin vertical steel lift mast channels + hydraulic cylinders
    for my in (-0.26, 0.26):
        b.add_box(-0.28, my, 0.54, 0.09, 0.08, 0.74, "steel_slate")
        b.add_cylinder(-0.20, my, 0.44, 0.032, 0.42, "safety_amber", segs=10, axis="z")
        b.add_cylinder(-0.20, my, 0.72, 0.018, 0.28, "hydraulic_chrome", segs=10, axis="z")
    # Sliding lift carriage crossbar
    b.add_box(-0.36, 0.0, 0.48, 0.08, 0.62, 0.16, "safety_amber")
    # Rear articulated pincer clamp arms + rubber bin grip pads extending rearward
    for sy in (-0.28, 0.28):
        b.add_box(-0.56, sy, 0.48, 0.38, 0.06, 0.10, "steel_slate")
        b.add_box(-0.62, sy * 0.84, 0.48, 0.26, 0.04, 0.12, "bumper_rubber")
        # Lower support fork tines under the 240L bin base
        b.add_box(-0.54, sy * 0.78, 0.18, 0.34, 0.07, 0.05, "steel_slate")
    # Rear bin-docking alignment camera pod
    b.add_box(-0.33, 0.0, 0.84, 0.08, 0.22, 0.08, "sensor_glass")

    return b.write(MESH_DIR / "wastebot_hd.obj")


def _build_guardbot_cam() -> Path:
    """12. Tall 1.25m security patrol robot with 360° PTZ camera dome + dual LED floodlights."""
    b = AdvancedObjBuilder("guardbot_cam")
    b.add_material("armor_navy", (0.10, 0.16, 0.26), (0.45, 0.48, 0.55), 96.0)
    b.add_material("trim_silver", (0.76, 0.80, 0.84), (0.65, 0.68, 0.72), 120.0)
    b.add_material("patrol_blue_led", (0.14, 0.58, 1.00), (0.90, 0.95, 1.00), 170.0)
    b.add_material("ptz_dome_smoke", (0.04, 0.06, 0.10), (0.92, 0.95, 0.98), 200.0, 0.86)
    b.add_material("floodlight_emit", (0.98, 0.99, 1.00), (1.00, 1.00, 1.00), 200.0)
    b.add_material("bumper_matte", (0.12, 0.13, 0.15), (0.12, 0.12, 0.12), 20.0)

    # Armored octagonal/rounded drive deck base (0.68m L x 0.56m W, z=0.08..0.44m)
    base_pts = rounded_rect_pts(0.68, 0.56, 0.12, segs_per_corner=4)
    b.add_extruded_polygon(base_pts, 0.08, 0.18, "bumper_matte")
    deck_pts = rounded_rect_pts(0.64, 0.52, 0.11, segs_per_corner=4)
    b.add_extruded_polygon(deck_pts, 0.18, 0.42, "armor_navy")
    # Illuminated security perimeter accent strip
    led_pts = rounded_rect_pts(0.65, 0.53, 0.11, segs_per_corner=4)
    b.add_extruded_polygon(led_pts, 0.36, 0.39, "patrol_blue_led")

    # Tapered vertical security patrol sensor tower / mast (z=0.42..1.04m)
    b.add_cylinder(0.0, 0.0, 0.73, 0.21, 0.62, "armor_navy", segs=8, axis="z", radius_top=0.14)
    # Metallic vertical trim ribs + SOS intercom panel on front chest
    b.add_box(0.17, 0.0, 0.72, 0.04, 0.16, 0.24, "trim_silver")
    b.add_box(0.195, 0.0, 0.76, 0.015, 0.10, 0.08, "patrol_blue_led")  # Intercom screen
    # 4-way perimeter navigation camera ports on upper mast collar
    for ang_deg in (0, 90, 180, 270):
        rad = math.radians(ang_deg)
        b.add_cylinder(math.cos(rad) * 0.155, math.sin(rad) * 0.155, 0.96, 0.022, 0.03, "ptz_dome_smoke", segs=10, axis="x", rot_z=rad)

    # Dual high-lumen LED floodlights mounted on left/right mast shoulders (z=0.92m, facing +X)
    for sy in (-0.21, 0.21):
        # Shoulder mounting bracket arm
        b.add_box(0.02, sy * 0.72, 0.92, 0.05, 0.14, 0.05, "trim_silver")
        # Floodlight die-cast housing
        b.add_box(0.05, sy, 0.92, 0.10, 0.11, 0.085, "armor_navy")
        # Bright LED emitter lens face
        b.add_box(0.102, sy, 0.92, 0.015, 0.088, 0.064, "floodlight_emit")

    # Top 360° PTZ Camera Turret Collar + Smoked Glass Hemisphere Dome (exact top z = 1.25m!)
    b.add_cylinder(0.0, 0.0, 1.075, 0.145, 0.07, "trim_silver", segs=16, axis="z")
    b.add_cylinder(0.0, 0.0, 1.12, 0.138, 0.025, "patrol_blue_led", segs=16, axis="z")
    b.add_sphere(0.0, 0.0, 1.13, 0.128, 0.128, 0.120, "ptz_dome_smoke", rings=8, segs=16, hemi_top=True)

    return b.write(MESH_DIR / "guardbot_cam.obj")


def generate_advanced_meshes() -> dict[str, Path]:
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    builders = {
        "tower_30f_modular": _build_tower_30f_modular,
        "water_tanker_truck": _build_water_tanker_truck,
        "festival_tent_pandal": _build_festival_tent_pandal,
        "security_boom_gate": _build_security_boom_gate,
        "resident_pedestrian": _build_resident_pedestrian,
        "playing_child": _build_playing_child,
        "stray_dog": _build_stray_dog,
        "housekeeping_trolley": _build_housekeeping_trolley,
        "palm_tree": _build_palm_tree,
        "cleanbot_4w": _build_cleanbot_4w,
        "wastebot_hd": _build_wastebot_hd,
        "guardbot_cam": _build_guardbot_cam,
    }
    return {name: fn() for name, fn in builders.items()}


def main() -> None:
    tex_sets = generate_hd_textures()
    meshes = generate_advanced_meshes()

    total_pngs = sum(len(v) for v in tex_sets.values())
    print(f"Generated {len(tex_sets)} HD 512x512 PBR texture sets ({total_pngs} PNGs) in {TEX_HD_DIR}")
    for name, paths in tex_sets.items():
        sizes = ", ".join(f"{k}={p.stat().st_size:,}B" for k, p in paths.items())
        print(f"  [TEX] {name}: {sizes}")

    print(f"\nGenerated {len(meshes)} multi-part reusable 3D meshes (.obj + .mtl) in {MESH_DIR}")
    for name, obj_p in meshes.items():
        mtl_p = obj_p.with_suffix(".mtl")
        lines = obj_p.read_text(encoding="utf-8").splitlines()
        v_cnt = sum(1 for ln in lines if ln.startswith("v "))
        f_cnt = sum(1 for ln in lines if ln.startswith("f "))
        print(f"  [OBJ] {name}.obj: {v_cnt} verts, {f_cnt} faces ({obj_p.stat().st_size:,}B obj, {mtl_p.stat().st_size:,}B mtl)")


if __name__ == "__main__":
    main()
