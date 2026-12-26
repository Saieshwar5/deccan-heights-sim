#!/usr/bin/env python3
"""
v5 Expansion 3D Asset Factory & 1K PBR Material Pipeline for DeccanHeights_Sim v5.

Single Source of Truth: config/indian_society_v5_catalog.json
Reuses `MeshBuilder`, `MaterialDef`, `JointSpec`, `write_model_sdf`, PBR helpers,
and anatomical actor helpers from `generator/build_modular_assets.py` (without modifying it).

Generates:
  1. 4 new crisp 1024x1024 seamless procedural Indian flooring PBR material sets:
       - soapy_carwash_epoxy
       - broken_paver_rough
       - gravel_mud_soil
       - unpainted_concrete_bump
     in assets_library/materials_pbr_1k/<mat_id>/{albedo.png, roughness.png, normal.png}
  2. All 36 brand-new modular Smart Assets defined in `v5_expansion_assets` across
     5 categories (architecture: 6, vehicles: 6, actors: 7, props_corridor: 8, props_society: 9)
     in assets_library/<cat>/<id>/:
       - visual.obj & visual.mtl (vt UVs, vn normals, multi-material usemtl, named `g <part>`)
       - collision.obj (clean low-poly collision mesh)
       - model.sdf (Gazebo Harmonic SDF 1.9 with inertial, friction, articulated joints)
       - asset.json (full semantic, geometric, and physics metadata)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

# Ensure local generator/ directory is importable regardless of CWD
_GEN_DIR = Path(__file__).resolve().parent
if str(_GEN_DIR) not in sys.path:
    sys.path.insert(0, str(_GEN_DIR))

from build_modular_assets import (  # noqa: E402
    ASSETS_LIB,
    BASE_MATERIALS,
    DEFAULT_FRICTION_BY_CATEGORY,
    MAT_PBR_DIR,
    ROOT,
    TEX_SIZE,
    JointSpec,
    MaterialDef,
    MeshBuilder,
    Vec2,
    Vec3,
    _build_human_actor,
    _car_section_ring,
    _clamp_u8,
    _hex_to_rgb,
    _load_font,
    _recenter_and_verify_bounds,
    _remap_l,
    _rot_xyz,
    _save_material_pbr,
    _seamless_fbm,
    _seamless_value_noise,
    _tint_from_gray,
    _vadd,
    _vcross,
    _vdot,
    _vlen,
    _vmul,
    _vnorm,
    _vsub,
    generate_single_pbr_material,
    write_model_sdf,
)

V5_CATALOG_PATH = ROOT / "config" / "indian_society_v5_catalog.json"

V5_NEW_PBR_IDS = (
    "soapy_carwash_epoxy",
    "broken_paver_rough",
    "gravel_mud_soil",
    "unpainted_concrete_bump",
)


# =============================================================================
# 1. 4 NEW 1024x1024 SEAMLESS INDIAN FLOORING PBR MATERIAL SETS
# =============================================================================
def generate_v5_pbr_material(mat_id: str, spec: dict, out_dir: Path | None = None) -> dict[str, Path]:
    """Generate a 1024x1024 seamless procedural PBR set for any v5 (or v4) flooring material."""
    if mat_id not in V5_NEW_PBR_IDS:
        return generate_single_pbr_material(mat_id, spec, out_dir=out_dir)

    S = TEX_SIZE
    rng = random.Random((hash(mat_id) ^ 0x5A5A5A5A) & 0xFFFFFFFF)

    if mat_id == "soapy_carwash_epoxy":
        # Glossy blue-slate basement epoxy coated with slick water film + swirling white soap foam!
        base_n = _seamless_fbm(S, [(8, 0.45), (24, 0.35), (96, 0.20)], rng)
        alb = _tint_from_gray(base_n, (64, 92, 108), (112, 144, 162))
        hm = _remap_l(base_n, 118, 134)
        rgh = _remap_l(base_n, 6, 20)  # Mirror-slick soapy epoxy water (~0.04)

        # Subtle painted epoxy expansion seam grid
        da, dh, dr = ImageDraw.Draw(alb), ImageDraw.Draw(hm), ImageDraw.Draw(rgh)
        for p in (0, S // 2):
            da.line([(p, 0), (p, S)], fill=(48, 66, 78), width=3)
            da.line([(0, p), (S, p)], fill=(48, 66, 78), width=3)
            dh.line([(p, 0), (p, S)], fill=82, width=3)
            dh.line([(0, p), (S, p)], fill=82, width=3)
            dr.line([(p, 0), (p, S)], fill=120, width=3)
            dr.line([(0, p), (S, p)], fill=120, width=3)

        # Organic frothy white detergent foam islands & suds bubbles (wrapped seamlessly!)
        foam_noise = _seamless_fbm(S, [(6, 0.50), (18, 0.30), (64, 0.20)], rng)
        foam_mask = foam_noise.point(lambda v: _clamp_u8((v - 148) * 3.4) if v > 148 else 0)
        foam_mask = foam_mask.filter(ImageFilter.GaussianBlur(radius=3.0))
        foam_col = Image.new("RGB", (S, S), (236, 245, 250))
        alb = Image.composite(foam_col, alb, foam_mask)
        hm_foam = _remap_l(foam_mask, 132, 224)
        hm = ImageChops.lighter(hm, hm_foam)
        rgh_foam = _remap_l(foam_mask, 14, 118)
        rgh = ImageChops.lighter(rgh, rgh_foam)

        # Tiny specular soap bubbles scattered across foam borders
        da, dh = ImageDraw.Draw(alb), ImageDraw.Draw(hm)
        for _ in range(900):
            bx, by = rng.randint(0, S - 1), rng.randint(0, S - 1)
            if foam_mask.getpixel((bx, by)) > 30:
                rad = rng.randint(2, 6)
                for ox in (-S, 0, S):
                    if -8 <= bx + ox <= S + 8:
                        for oy in (-S, 0, S):
                            if -8 <= by + oy <= S + 8:
                                da.ellipse([bx + ox - rad, by + oy - rad, bx + ox + rad, by + oy + rad],
                                           outline=(250, 252, 255), width=1)
                                dh.ellipse([bx + ox - rad, by + oy - rad, bx + ox + rad, by + oy + rad],
                                           fill=238, outline=165)
        hm = hm.filter(ImageFilter.GaussianBlur(radius=0.8))
        return _save_material_pbr(mat_id, alb, hm, rgh, normal_strength=2.2, out_dir=out_dir)

    if mat_id == "broken_paver_rough":
        # Sunken, cracked, broken concrete interlocking pavers (15mm deep relief!)
        soil_n = _seamless_fbm(S, [(12, 0.45), (48, 0.35), (160, 0.20)], rng)
        alb = _tint_from_gray(soil_n, (76, 52, 38), (118, 86, 64))  # Exposed red-brown bedding sand/mud
        hm = _remap_l(soil_n, 16, 62)
        rgh = _remap_l(soil_n, 225, 252)
        da, dh, dr = ImageDraw.Draw(alb), ImageDraw.Draw(hm), ImageDraw.Draw(rgh)

        bw, bh = 128, 64  # Exact 8 x 16 seamless tiling
        palette = [
            (142, 86, 72), (126, 78, 66), (124, 118, 112),
            (136, 129, 120), (112, 108, 102), (144, 122, 102),
        ]
        rows = S // bh
        cols = S // bw
        for row in range(-1, rows + 2):
            for col in range(-1, cols + 2):
                pr = random.Random(((row % rows) * 53 + (col % cols) * 131 + 77))
                x0 = col * bw + (bw // 2 if row % 2 else 0)
                y0 = row * bh
                # ~10% of pavers are missing/deeply sunken exposing mud & rubble!
                state = pr.random()
                if state < 0.09:
                    # Sunken broken fragments in dirt pocket
                    for _ in range(3):
                        fx = x0 + pr.randint(14, bw - 22)
                        fy = y0 + pr.randint(10, bh - 16)
                        fr = pr.randint(10, 22)
                        c = palette[pr.randint(0, len(palette) - 1)]
                        da.polygon([(fx, fy), (fx + fr, fy + 4), (fx + fr - 6, fy + fr), (fx - 4, fy + fr - 4)], fill=c)
                        dh.polygon([(fx, fy), (fx + fr, fy + 4), (fx + fr - 6, fy + fr), (fx - 4, fy + fr - 4)], fill=pr.randint(95, 138))
                    continue

                gap = pr.randint(5, 9)
                jx = pr.randint(-3, 3)
                jy = pr.randint(-2, 2)
                c = palette[pr.randint(0, len(palette) - 1)]
                dv = pr.randint(-14, 14)
                col_face = (_clamp_u8(c[0] + dv), _clamp_u8(c[1] + dv), _clamp_u8(c[2] + dv))
                col_edge = (_clamp_u8(c[0] + dv - 24), _clamp_u8(c[1] + dv - 24), _clamp_u8(c[2] + dv - 24))
                # Uneven settled height per paver (dramatic 15mm bump relief!)
                h_blk = pr.randint(145, 244) if state > 0.25 else pr.randint(105, 155)
                poly = [
                    (x0 + gap + jx, y0 + gap + jy),
                    (x0 + bw - gap + jx, y0 + gap + jy),
                    (x0 + bw - gap + jx, y0 + bh - gap + jy),
                    (x0 + gap + jx, y0 + bh - gap + jy),
                ]
                # Chipped corner on ~35% of pavers
                if pr.random() < 0.35:
                    ci = pr.randint(0, 3)
                    px, py = poly[ci]
                    poly[ci] = (px + (16 if ci in (0, 3) else -16), py + (12 if ci in (0, 1) else -12))
                da.polygon(poly, fill=col_edge)
                inset = [(int(px * 0.90 + (x0 + bw * 0.5) * 0.10), int(py * 0.86 + (y0 + bh * 0.5) * 0.14)) for px, py in poly]
                da.polygon(inset, fill=col_face)
                dh.polygon(poly, fill=max(80, h_blk - 45))
                dh.polygon(inset, fill=h_blk)
                dr.polygon(poly, fill=pr.randint(215, 245))
                # Deep diagonal fracture crack across ~40% of blocks
                if pr.random() < 0.40:
                    cx0 = x0 + pr.randint(16, bw // 2)
                    cy0 = y0 + gap
                    cx1 = x0 + pr.randint(bw // 2, bw - 16)
                    cy1 = y0 + bh - gap
                    mid = ((cx0 + cx1) // 2 + pr.randint(-12, 12), (cy0 + cy1) // 2 + pr.randint(-8, 8))
                    da.line([(cx0, cy0), mid, (cx1, cy1)], fill=(48, 40, 36), width=3)
                    dh.line([(cx0, cy0), mid, (cx1, cy1)], fill=32, width=4)
                    dr.line([(cx0, cy0), mid, (cx1, cy1)], fill=250, width=4)

        grit = Image.effect_noise((S, S), 36)
        grit_rgb = Image.merge("RGB", (grit, grit, grit))
        alb = Image.blend(alb, grit_rgb, 0.18)
        hm = Image.blend(hm, grit, 0.18).filter(ImageFilter.GaussianBlur(radius=0.8))
        return _save_material_pbr(mat_id, alb, hm, rgh, normal_strength=7.2, out_dir=out_dir)

    if mat_id == "gravel_mud_soil":
        # Loose Hyderabad red laterite dirt, dark potting soil clumps, pebbles & dry fallen leaves!
        fbm = _seamless_fbm(S, [(6, 0.35), (20, 0.30), (64, 0.20), (192, 0.15)], rng)
        grain = Image.effect_noise((S, S), 48)
        comb = Image.blend(fbm, grain, 0.36)
        alb = _tint_from_gray(comb, (96, 56, 36), (172, 114, 78))
        hm = _remap_l(comb, 70, 175)
        rgh = _remap_l(comb, 234, 254)  # Ultra-rough dry soil/gravel (~0.96)
        da, dh, dr = ImageDraw.Draw(alb), ImageDraw.Draw(hm), ImageDraw.Draw(rgh)

        # Thousands of small stone pebbles & red-brown dirt clods (wrapped across tile edges)
        pebble_cols = [
            (132, 126, 118), (154, 146, 134), (108, 66, 44),
            (86, 54, 36), (174, 152, 122), (96, 92, 88),
        ]
        for _ in range(3800):
            px, py = rng.randint(0, S - 1), rng.randint(0, S - 1)
            rx = rng.randint(2, 8)
            ry = rng.randint(2, 7)
            col = pebble_cols[rng.randint(0, len(pebble_cols) - 1)]
            hv = rng.randint(175, 248)
            for ox in (-S, 0, S):
                if -12 <= px + ox <= S + 12:
                    for oy in (-S, 0, S):
                        if -12 <= py + oy <= S + 12:
                            da.ellipse([px + ox - rx, py + oy - ry, px + ox + rx, py + oy + ry], fill=col)
                            dh.ellipse([px + ox - rx, py + oy - ry, px + ox + rx, py + oy + ry], fill=hv)

        # Scattered dry fallen brown/gold leaves embedded on soil surface
        leaf_cols = [(146, 92, 42), (178, 128, 52), (118, 72, 34), (114, 118, 54)]
        for _ in range(110):
            lx, ly = rng.randint(0, S - 1), rng.randint(0, S - 1)
            ang = rng.uniform(0, 2 * math.pi)
            ll = rng.randint(16, 30)
            lw = rng.randint(6, 12)
            col = leaf_cols[rng.randint(0, len(leaf_cols) - 1)]
            ca, sa = math.cos(ang), math.sin(ang)
            pts_rel = [(-ll * 0.5, 0), (0, -lw * 0.5), (ll * 0.5, 0), (0, lw * 0.5)]
            for ox in (-S, 0, S):
                if -36 <= lx + ox <= S + 36:
                    for oy in (-S, 0, S):
                        if -36 <= ly + oy <= S + 36:
                            poly = [(lx + ox + u * ca - v * sa, ly + oy + u * sa + v * ca) for u, v in pts_rel]
                            da.polygon(poly, fill=col, outline=(74, 46, 24))
                            dh.polygon(poly, fill=210)
                            dr.polygon(poly, fill=216)
        hm = hm.filter(ImageFilter.GaussianBlur(radius=1.0))
        return _save_material_pbr(mat_id, alb, hm, rgh, normal_strength=6.5, out_dir=out_dir)

    # unpainted_concrete_bump: Raw weathered unpainted cast concrete with broom texture, aggregate & hairline cracks
    fbm = _seamless_fbm(S, [(8, 0.35), (28, 0.30), (96, 0.20), (256, 0.15)], rng)
    grain = Image.effect_noise((S, S), 40)
    # Subtle horizontal troweled concrete broom ridges
    broom = _seamless_value_noise(S, 32, rng).resize((S // 4, S)).resize((S, S), Image.Resampling.BILINEAR)
    mix = Image.blend(Image.blend(fbm, grain, 0.35), broom, 0.22)
    alb = _tint_from_gray(mix, (102, 106, 112), (160, 164, 169))
    hm = _remap_l(mix, 96, 224)
    rgh = _remap_l(ImageChops.invert(mix), 205, 246)
    da, dh, dr = ImageDraw.Draw(alb), ImageDraw.Draw(hm), ImageDraw.Draw(rgh)
    # Chipped aggregate pockmarks + hairline concrete shrinkage cracks
    for _ in range(1400):
        px, py = rng.randint(0, S - 1), rng.randint(0, S - 1)
        rad = rng.randint(1, 3)
        shade = rng.randint(68, 94)
        da.ellipse([px - rad, py - rad, px + rad, py + rad], fill=(shade, shade + 2, shade + 4))
        dh.ellipse([px - rad, py - rad, px + rad, py + rad], fill=54)
    for _ in range(8):
        cx, cy = rng.randint(0, S - 1), rng.randint(0, S - 1)
        pts = [(cx, cy)]
        for _ in range(10):
            cx += rng.randint(-28, 28)
            cy += rng.randint(-28, 28)
            pts.append((cx, cy))
        da.line(pts, fill=(64, 67, 71), width=2)
        dh.line(pts, fill=36, width=2)
        dr.line(pts, fill=248, width=2)
    hm = hm.filter(ImageFilter.GaussianBlur(radius=0.6))
    return _save_material_pbr(mat_id, alb, hm, rgh, normal_strength=4.8, out_dir=out_dir)


def generate_all_v5_new_pbr_materials(catalog: dict) -> dict[str, dict[str, Path]]:
    results: dict[str, dict[str, Path]] = {}
    for mat_id in V5_NEW_PBR_IDS:
        spec = catalog["flooring_materials"][mat_id]
        results[mat_id] = generate_v5_pbr_material(mat_id, spec)
    return results


# =============================================================================
# 2. v5 EXPANSION CURATED PBR-ALIGNED MATERIAL PALETTE & DECAL GENERATORS
# =============================================================================
V5_EXTRA_MATERIALS: dict[str, MaterialDef] = {
    "pulsar_black":         MaterialDef("pulsar_black",         (0.09, 0.10, 0.12), (0.85, 0.85, 0.90), 240.0),
    "pulsar_crimson":       MaterialDef("pulsar_crimson",       (0.82, 0.10, 0.14), (0.78, 0.68, 0.68), 200.0),
    "bike_teal":            MaterialDef("bike_teal",            (0.08, 0.54, 0.56), (0.72, 0.78, 0.78), 160.0),
    "kids_pink":            MaterialDef("kids_pink",            (0.94, 0.34, 0.54), (0.45, 0.40, 0.42), 90.0),
    "kids_lime":            MaterialDef("kids_lime",            (0.42, 0.80, 0.18), (0.42, 0.45, 0.36), 90.0),
    "maple_wood":           MaterialDef("maple_wood",           (0.80, 0.64, 0.42), (0.20, 0.18, 0.14), 40.0),
    "grip_tape":            MaterialDef("grip_tape",            (0.11, 0.11, 0.12), (0.04, 0.04, 0.04), 8.0),
    "urethane_orange":      MaterialDef("urethane_orange",      (0.98, 0.48, 0.10), (0.55, 0.45, 0.38), 110.0),
    "golf_green":           MaterialDef("golf_green",           (0.10, 0.46, 0.24), (0.68, 0.72, 0.68), 160.0),
    "golf_cream":           MaterialDef("golf_cream",           (0.94, 0.93, 0.88), (0.65, 0.65, 0.62), 140.0),
    "tata_white":           MaterialDef("tata_white",           (0.92, 0.93, 0.94), (0.70, 0.70, 0.74), 160.0),
    "tata_bed_blue":        MaterialDef("tata_bed_blue",        (0.14, 0.34, 0.62), (0.45, 0.48, 0.52), 90.0),
    "pool_water_blue":      MaterialDef("pool_water_blue",      (0.14, 0.68, 0.86), (0.94, 0.96, 0.98), 320.0, d=0.72),
    "pool_tile_mosaic":     MaterialDef("pool_tile_mosaic",     (0.10, 0.52, 0.78), (0.62, 0.68, 0.74), 140.0),
    "granite_wet":          MaterialDef("granite_wet",          (0.36, 0.37, 0.39), (0.82, 0.82, 0.84), 220.0),
    "foam_white":           MaterialDef("foam_white",           (0.92, 0.96, 0.99), (0.65, 0.68, 0.72), 180.0),
    "water_epoxy_wet":      MaterialDef("water_epoxy_wet",      (0.26, 0.44, 0.56), (0.92, 0.94, 0.96), 300.0),
    "bisleri_blue":         MaterialDef("bisleri_blue",         (0.20, 0.66, 0.92), (0.86, 0.90, 0.96), 240.0, d=0.58),
    "bisleri_cap":          MaterialDef("bisleri_cap",          (0.06, 0.32, 0.78), (0.45, 0.48, 0.54), 100.0),
    "trash_black_gloss":    MaterialDef("trash_black_gloss",    (0.08, 0.08, 0.09), (0.65, 0.65, 0.68), 190.0),
    "crocs_lime":           MaterialDef("crocs_lime",           (0.48, 0.82, 0.22), (0.28, 0.32, 0.24), 48.0),
    "hawaii_blue":          MaterialDef("hawaii_blue",          (0.18, 0.58, 0.92), (0.18, 0.20, 0.24), 28.0),
    "leather_brown":        MaterialDef("leather_brown",        (0.48, 0.28, 0.14), (0.28, 0.22, 0.18), 44.0),
    "cement_sack":          MaterialDef("cement_sack",          (0.62, 0.60, 0.56), (0.06, 0.06, 0.06), 10.0),
    "tile_box_blue":        MaterialDef("tile_box_blue",        (0.20, 0.42, 0.68), (0.24, 0.26, 0.30), 36.0),
    "bougainvillea_pink":   MaterialDef("bougainvillea_pink",   (0.86, 0.14, 0.48), (0.18, 0.14, 0.16), 24.0),
    "palm_frond":           MaterialDef("palm_frond",           (0.18, 0.56, 0.22), (0.22, 0.26, 0.18), 32.0),
    "mud_spilled":          MaterialDef("mud_spilled",          (0.38, 0.22, 0.13), (0.04, 0.04, 0.04), 8.0),
    "dry_leaf_brown":       MaterialDef("dry_leaf_brown",       (0.58, 0.36, 0.16), (0.08, 0.07, 0.05), 12.0),
    "dry_leaf_gold":        MaterialDef("dry_leaf_gold",        (0.76, 0.56, 0.20), (0.10, 0.09, 0.06), 14.0),
    "lpg_red":              MaterialDef("lpg_red",              (0.78, 0.10, 0.10), (0.60, 0.54, 0.54), 130.0),
    "crate_blue":           MaterialDef("crate_blue",           (0.10, 0.40, 0.78), (0.32, 0.34, 0.38), 56.0),
    "sofa_beige":           MaterialDef("sofa_beige",           (0.72, 0.66, 0.58), (0.08, 0.08, 0.08), 14.0),
    "sofa_cushion":         MaterialDef("sofa_cushion",         (0.22, 0.42, 0.48), (0.08, 0.08, 0.09), 14.0),
    "pigeon_grey":          MaterialDef("pigeon_grey",          (0.52, 0.55, 0.59), (0.12, 0.12, 0.14), 20.0),
    "pigeon_neck":          MaterialDef("pigeon_neck",          (0.20, 0.38, 0.34), (0.42, 0.52, 0.48), 64.0),
    "pigeon_white":         MaterialDef("pigeon_white",         (0.86, 0.87, 0.88), (0.12, 0.12, 0.12), 18.0),
    "beak_orange":          MaterialDef("beak_orange",          (0.82, 0.38, 0.24), (0.16, 0.14, 0.12), 24.0),
    "willow_wood":          MaterialDef("willow_wood",          (0.86, 0.75, 0.54), (0.24, 0.22, 0.18), 42.0),
    "tennis_green":         MaterialDef("tennis_green",         (0.72, 0.94, 0.16), (0.08, 0.09, 0.06), 14.0),
    "hose_green":           MaterialDef("hose_green",           (0.14, 0.62, 0.26), (0.48, 0.52, 0.48), 90.0),
    "awning_green":         MaterialDef("awning_green",         (0.08, 0.48, 0.28), (0.12, 0.14, 0.12), 20.0),
    "fruit_orange":         MaterialDef("fruit_orange",         (0.96, 0.52, 0.08), (0.30, 0.24, 0.18), 45.0),
    "veg_green":            MaterialDef("veg_green",            (0.18, 0.62, 0.22), (0.20, 0.24, 0.18), 32.0),
    "fruit_red":            MaterialDef("fruit_red",            (0.86, 0.14, 0.14), (0.36, 0.28, 0.28), 55.0),
    "pram_navy":            MaterialDef("pram_navy",            (0.14, 0.24, 0.42), (0.12, 0.14, 0.18), 18.0),
    "wheelchair_blue":      MaterialDef("wheelchair_blue",      (0.16, 0.36, 0.64), (0.14, 0.16, 0.20), 22.0),
    "umbrella_navy":        MaterialDef("umbrella_navy",        (0.10, 0.20, 0.44), (0.72, 0.76, 0.84), 180.0),
    "umbrella_stripe":      MaterialDef("umbrella_stripe",      (0.24, 0.56, 0.86), (0.68, 0.72, 0.80), 160.0),
    "towel_coral":          MaterialDef("towel_coral",          (0.92, 0.36, 0.28), (0.06, 0.06, 0.06), 10.0),
    "shirt_mint":           MaterialDef("shirt_mint",           (0.48, 0.82, 0.72), (0.08, 0.08, 0.08), 12.0),
    "paint_white_bucket":   MaterialDef("paint_white_bucket",   (0.95, 0.95, 0.96), (0.50, 0.50, 0.52), 100.0),
    "paint_label_blue":     MaterialDef("paint_label_blue",     (0.14, 0.36, 0.78), (0.40, 0.42, 0.46), 80.0),
    "convex_mirror_orange": MaterialDef("convex_mirror_orange", (0.96, 0.34, 0.04), (0.48, 0.40, 0.32), 90.0),
}


def _register_v5_materials(mb: MeshBuilder) -> None:
    for mdef in V5_EXTRA_MATERIALS.values():
        mb.register_material(mdef)


def _gen_banner_texture(
    path: Path,
    w: int,
    h: int,
    bg_rgb: tuple[int, int, int],
    border_rgb: tuple[int, int, int],
    line1: str,
    line2: str,
    line1_col: tuple[int, int, int] = (255, 255, 255),
    line2_col: tuple[int, int, int] = (250, 204, 21),
    hazard_stripes: bool = False,
) -> Path:
    img = Image.new("RGB", (w, h), bg_rgb)
    d = ImageDraw.Draw(img)
    if hazard_stripes:
        d.rectangle([0, 0, w, 36], fill=(242, 194, 18))
        d.rectangle([0, h - 36, w, h], fill=(242, 194, 18))
        for sx in range(-64, w + 64, 52):
            d.polygon([(sx, 36), (sx + 26, 36), (sx + 46, 0), (sx + 20, 0)], fill=(20, 22, 26))
            d.polygon([(sx, h), (sx + 26, h), (sx + 46, h - 36), (sx + 20, h - 36)], fill=(20, 22, 26))
    d.rectangle([8, 8, w - 8, h - 8], outline=border_rgb, width=6)

    def draw_centered(y: int, text: str, sz: int, col: tuple[int, int, int]) -> None:
        f = _load_font(sz)
        bx0, _, bx1, _ = d.textbbox((0, 0), text, font=f)
        d.text(((w - (bx1 - bx0)) // 2, y), text, fill=col, font=f)

    draw_centered(int(h * 0.24), line1, max(24, int(h * 0.26)), line1_col)
    draw_centered(int(h * 0.58), line2, max(18, int(h * 0.16)), line2_col)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return path


def _gen_skate_deck_texture(path: Path) -> Path:
    w, h = 512, 256
    img = Image.new("RGB", (w, h), (22, 24, 30))
    d = ImageDraw.Draw(img)
    # Vibrant diagonal sunset street-art stripes across skateboard deck!
    stripes = [
        (246, 72, 92), (252, 148, 36), (250, 212, 42),
        (28, 196, 178), (56, 130, 246), (168, 64, 242),
    ]
    for i, col in enumerate(stripes):
        x0 = 40 + i * 72
        d.polygon([(x0, 0), (x0 + 58, 0), (x0 - 22, h), (x0 - 80, h)], fill=col)
    d.rounded_rectangle([14, 14, w - 14, h - 14], radius=48, outline=(252, 252, 252), width=6)
    f = _load_font(44)
    txt = "DECCAN SKATE"
    bx0, _, bx1, _ = d.textbbox((0, 0), txt, font=f)
    d.text(((w - (bx1 - bx0)) // 2, 102), txt, fill=(255, 255, 255), font=f)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return path


# =============================================================================
# 3. SHARED GEOMETRY HELPERS (SPOKED BIKE WHEEL, EXACT TELSTAR SOCCER BALL, LEAVES)
# =============================================================================
def _add_spoked_bike_wheel(
    mb: MeshBuilder,
    cx: float, cy: float, cz: float,
    radius: float,
    tire_r: float = 0.024,
    spokes: int = 12,
    mat_tire: str = "rubber_black",
    mat_rim: str = "aluminum",
    mat_spoke: str = "chrome",
    rot: Vec3 = (0.0, 0.0, 0.0),
) -> None:
    """Thin-spoked realistic bicycle/wheelchair/motorcycle wheel with authentic depth holes."""
    major_r = radius - tire_r
    rim_r = major_r - tire_r * 0.72
    mb.add_torus(cx, cy, cz, major_r, tire_r, 18, 8, mat_tire, axis="y", rot=rot)
    mb.add_torus(cx, cy, cz, rim_r, tire_r * 0.45, 16, 6, mat_rim, axis="y", rot=rot)
    # Hub barrel
    mb.add_cylinder(cx, cy, cz, tire_r * 0.85, tire_r * 0.85, tire_r * 2.8, 10, mat_rim, axis="y", rx=rot[0], ry=rot[1], rz=rot[2])
    # Crisp radial thin wire spokes
    for k in range(spokes):
        a = k * (2.0 * math.pi / spokes)
        side_off = (0.018 if k % 2 == 0 else -0.018) * (radius / 0.34)
        p0_l = _rot_xyz((0.0, side_off, 0.0), rot[0], rot[1], rot[2])
        p1_l = _rot_xyz((math.cos(a) * rim_r, 0.0, math.sin(a) * rim_r), rot[0], rot[1], rot[2])
        mb.add_tube([_vadd(p0_l, (cx, cy, cz)), _vadd(p1_l, (cx, cy, cz))], max(0.0022, tire_r * 0.11), 4, mat_spoke, cap_start=False, cap_end=False)


def _add_soccer_ball(mb: MeshBuilder, cx: float, cy: float, cz: float, radius: float) -> None:
    """Exact mathematically true 32-panel truncated icosahedron (Telstar) black-and-white football!"""
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    raw_ico = [
        (-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
        (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
        (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1),
    ]
    ico_v = [_vnorm((float(x), float(y), float(z))) for (x, y, z) in raw_ico]
    ico_f = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]

    def lerp_sph(u: Vec3, v: Vec3, t: float) -> Vec3:
        return _vnorm((u[0] * (1.0 - t) + v[0] * t, u[1] * (1.0 - t) + v[1] * t, u[2] * (1.0 - t) + v[2] * t))

    def emit_panel(center_dir: Vec3, ring_dirs: list[Vec3], mat: str) -> None:
        # Order ring vertices CCW around center_dir
        ref = (0.0, 0.0, 1.0) if abs(center_dir[2]) < 0.9 else (1.0, 0.0, 0.0)
        ex = _vnorm(_vcross(ref, center_dir))
        ey = _vnorm(_vcross(center_dir, ex))
        ordered = sorted(ring_dirs, key=lambda d: math.atan2(_vdot(d, ey), _vdot(d, ex)))
        # Slight seam tuck (0.985 at edges, 1.000 at panel center) gives authentic 3D stitched panel puff!
        c_pos = (cx + center_dir[0] * radius, cy + center_dir[1] * radius, cz + center_dir[2] * radius)
        ci = mb._add_v(c_pos)
        ct = mb._add_vt((0.5, 0.5))
        cn = mb._add_vn(center_dir)
        n_ring = len(ordered)
        r_idx = []
        for idx, d in enumerate(ordered):
            pos = (cx + d[0] * radius * 0.985, cy + d[1] * radius * 0.985, cz + d[2] * radius * 0.985)
            vi = mb._add_v(pos)
            ang = 2.0 * math.pi * idx / n_ring
            ti = mb._add_vt((0.5 + 0.45 * math.cos(ang), 0.5 + 0.45 * math.sin(ang)))
            ni = mb._add_vn(d)
            r_idx.append((vi, ti, ni))
        for i in range(n_ring):
            a = r_idx[i]
            b = r_idx[(i + 1) % n_ring]
            mb.add_tri(mat, (ci, ct, cn), a, b)

    # 12 Black Pentagons centered at each icosahedron vertex
    adj: dict[int, set[int]] = {i: set() for i in range(12)}
    for a, b, c in ico_f:
        adj[a].update((b, c))
        adj[b].update((a, c))
        adj[c].update((a, b))
    for vi in range(12):
        ring = [lerp_sph(ico_v[vi], ico_v[nb], 1.0 / 3.0) for nb in adj[vi]]
        emit_panel(ico_v[vi], ring, "rubber_black")

    # 20 White Hexagons centered at each icosahedron face
    for a, b, c in ico_f:
        fc = _vnorm((
            ico_v[a][0] + ico_v[b][0] + ico_v[c][0],
            ico_v[a][1] + ico_v[b][1] + ico_v[c][1],
            ico_v[a][2] + ico_v[b][2] + ico_v[c][2],
        ))
        ring = [
            lerp_sph(ico_v[a], ico_v[b], 1.0 / 3.0),
            lerp_sph(ico_v[a], ico_v[b], 2.0 / 3.0),
            lerp_sph(ico_v[b], ico_v[c], 1.0 / 3.0),
            lerp_sph(ico_v[b], ico_v[c], 2.0 / 3.0),
            lerp_sph(ico_v[c], ico_v[a], 1.0 / 3.0),
            lerp_sph(ico_v[c], ico_v[a], 2.0 / 3.0),
        ]
        emit_panel(fc, ring, "white_paint")


def _add_diamond_leaf(
    mb: MeshBuilder,
    origin: Vec3,
    length: float,
    width: float,
    arch: float,
    roll: float,
    pitch: float,
    yaw: float,
    mat: str,
) -> None:
    p0 = _vadd(_rot_xyz((0.0, 0.0, 0.0), roll, pitch, yaw), origin)
    pl = _vadd(_rot_xyz((length * 0.45, +width * 0.5, arch), roll, pitch, yaw), origin)
    pt = _vadd(_rot_xyz((length, 0.0, -arch * 0.35), roll, pitch, yaw), origin)
    pr = _vadd(_rot_xyz((length * 0.45, -width * 0.5, arch), roll, pitch, yaw), origin)
    mb.add_quad(mat, p0, pr, pt, pl)
    mb.add_quad(mat, p0, pl, pt, pr)


# =============================================================================
# 4. CATEGORY 1: ARCHITECTURE v5 BUILDERS (6 ASSETS)
# =============================================================================
def build_staircase_cliff_module(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """5 concrete/granite outdoor steps descending from top landing down to z=0.0m with yellow nosing & steel railings (2.80x2.40x1.25m)."""
    L, W, H = 2.80, 2.40, 1.25
    # 5 outdoor steps descending along +X from top landing z=1.00m (step rise = 0.20m each -> 1.00, 0.80, 0.60, 0.40, 0.20 -> 0.00m)
    # Plus sloped stainless-steel side handrails along y = ±1.14m peaking cleanly at z=1.25m!
    step_rise = 0.20
    tread_d = 0.34
    landing_d = 0.90  # x = -1.40 .. -0.50

    # Solid concrete stair base carcass under top landing + 5 stepped risers
    mb.add_box(-L * 0.5 + landing_d * 0.5, 0.0, 0.48, landing_d, W - 0.14, 0.96, "concrete_raw")
    # Flamed granite top landing slab (z = 0.96 .. 1.00m) + bright yellow tactile cliff warning strip along landing edge!
    mb.add_box(-L * 0.5 + landing_d * 0.5, 0.0, 0.98, landing_d, W - 0.12, 0.04, "skirting_granite")
    mb.add_box(-L * 0.5 + landing_d - 0.045, 0.0, 1.003, 0.08, W - 0.14, 0.008, "hazard_yellow")
    cb.add_box(-L * 0.5 + landing_d * 0.5, 0.0, 0.50, landing_d, W - 0.12, 1.00, "concrete_raw")

    for i in range(5):
        # Step 0 top at z=0.80, Step 1 z=0.60, Step 2 z=0.40, Step 3 z=0.20, Step 4 bottom apron z=0.04
        x0 = -L * 0.5 + landing_d + i * tread_d
        step_top = (4 - i) * step_rise if i < 4 else 0.04
        actual_d = tread_d if i < 4 else (L - landing_d - 4 * tread_d)
        xc = x0 + actual_d * 0.5
        if i < 4:
            # Concrete step block + overhanging flamed granite tread + yellow anti-slip warning nosing strip!
            mb.add_box(xc, 0.0, (step_top - 0.035) * 0.5, actual_d, W - 0.14, step_top - 0.035, "concrete_raw")
            mb.add_box(xc + 0.01, 0.0, step_top - 0.0175, actual_d + 0.02, W - 0.12, 0.035, "skirting_granite")
            mb.add_box(x0 + actual_d - 0.025, 0.0, step_top + 0.003, 0.06, W - 0.14, 0.008, "hazard_yellow")
            cb.add_box(xc, 0.0, step_top * 0.5, actual_d, W - 0.12, step_top, "concrete_raw")
        else:
            # Ground-level bottom landing granite apron at +X (z = 0..0.03m)
            mb.add_box(xc, 0.0, 0.015, actual_d, W, 0.03, "skirting_granite")
            cb.add_box(xc, 0.0, 0.015, actual_d, W, 0.03, "skirting_granite")

    # Side concrete stair stringer cheek walls + brushed stainless-steel twin-rail safety balustrades (reaching z=1.25m!)
    for s in (-1.0, 1.0):
        sy = s * (W * 0.5 - 0.05)
        cheek_poly = [
            (-L * 0.5, 0.0), (+L * 0.5, 0.0), (+L * 0.5, 0.10),
            (-L * 0.5 + landing_d + 4 * tread_d, 0.24),
            (-L * 0.5 + landing_d, 1.04),
            (-L * 0.5, 1.04),
        ]
        mb.add_prism(cheek_poly, sy - 0.05, sy + 0.05, "vdf_concrete", axis="y")
        # Vertical steel balustrade stanchions + sloped twin brushed stainless-steel handrails!
        post_pts = [
            (-L * 0.5 + 0.08, 1.02, 1.24),
            (-L * 0.5 + landing_d - 0.04, 1.02, 1.24),
            (-L * 0.5 + landing_d + 2 * tread_d, 0.62, 0.94),
            (-L * 0.5 + landing_d + 4 * tread_d, 0.22, 0.62),
        ]
        for px, zb, zt in post_pts:
            mb.add_cylinder(px, sy, (zb + zt) * 0.5, 0.020, 0.020, zt - zb, 8, "steel_brushed", axis="z")
        top_rail = [(px, sy, zt) for px, _, zt in post_pts]
        mid_rail = [(px, sy, (zb + zt) * 0.52) for px, zb, zt in post_pts]
        mb.add_tube(top_rail, 0.022, 8, "chrome")
        mb.add_tube(mid_rail, 0.014, 8, "steel_brushed")
        cb.add_box(0.0, sy, 0.62, L, 0.10, 1.24, "steel_brushed")


def build_kids_park_play_set(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Colorful metal swing A-frame (`g swing_seat`) + yellow plastic slide + safety fence (4.20x3.60x2.60m)."""
    L, W, H = 4.20, 3.60, 2.60
    # Soft reddish-terracotta EPDM play mat base (z = 0..0.04m)
    mb.add_box(0.0, 0.0, 0.02, L, W, 0.04, "terracotta")
    cb.add_box(0.0, 0.0, 0.02, L, W, 0.04, "terracotta")

    # Colorful perimeter safety fence along rear (-X) and side edges (-Y, +Y)
    fence_cols = ["safety_red", "hazard_yellow", "milk_blue", "kids_lime"]
    for i in range(9):
        fy = -W * 0.46 + i * (W * 0.92 / 8.0)
        mb.add_box(-L * 0.48, fy, 0.42, 0.05, 0.08, 0.78, fence_cols[i % 4])
    mb.add_box(-L * 0.48, 0.0, 0.70, 0.04, W * 0.94, 0.05, "white_paint")
    mb.add_box(-L * 0.48, 0.0, 0.28, 0.04, W * 0.94, 0.05, "white_paint")
    for s in (-1.0, 1.0):
        for i in range(5):
            fx = -L * 0.48 + i * 0.46
            mb.add_box(fx, s * (W * 0.48), 0.42, 0.08, 0.05, 0.78, fence_cols[(i + 1) % 4])
        mb.add_box(-L * 0.25, s * (W * 0.48), 0.70, 1.90, 0.04, 0.05, "white_paint")
        mb.add_box(-L * 0.25, s * (W * 0.48), 0.28, 1.90, 0.04, 0.05, "white_paint")

    # --- LEFT SIDE (y = -1.60 .. +0.20): Heavy tubular red/blue metal A-frame Swing Set ---
    sw_x = -0.15
    top_z = 2.52
    for sy in (-1.52, +0.18):
        # Splayed A-frame steel legs anchored at x = sw_x ± 1.05
        mb.add_tube([(sw_x - 1.05, sy, 0.04), (sw_x, sy, top_z), (sw_x + 1.05, sy, 0.04)], 0.036, 10, "safety_red")
        # Horizontal A-frame crossbar stiffener
        mb.add_cylinder(sw_x, sy, 1.08, 0.022, 0.022, 1.24, 8, "milk_blue", axis="x")
    # Overhead top horizontal swing beam (z = 2.52m, diameter 0.08 -> top = 2.56m) + decorative apex caps (2.60m!)
    mb.add_cylinder(sw_x, -0.67, top_z, 0.042, 0.042, 1.88, 12, "milk_blue", axis="y")
    for sy in (-1.52, +0.18):
        mb.add_sphere(sw_x, sy, top_z + 0.04, 0.055, 0.055, 0.042, "hazard_yellow", u_segs=8, v_segs=5)

    # Articulated `swing_seat` group (twin chains + bright blue/yellow molded seat hanging from top crossbar!)
    pivot = (sw_x, -0.67, top_z)
    with mb.group("swing_seat"):
        for seat_y, seat_mat in ((-1.05, "hazard_yellow"), (-0.29, "kids_lime")):
            for dy in (-0.21, +0.21):
                mb.add_tube([(sw_x, seat_y + dy, top_z - 0.02), (sw_x, seat_y + dy, 0.62)], 0.010, 6, "chrome")
            # Molded bucket/plank seat with rubber grip sides
            mb.add_box(sw_x, seat_y, 0.60, 0.24, 0.46, 0.045, seat_mat)
            mb.add_box(sw_x - 0.11, seat_y, 0.72, 0.035, 0.44, 0.22, seat_mat)
    mb.add_joint(JointSpec(
        name="swing_seat_joint",
        joint_type="revolute",
        parent_link="base_link",
        child_group="swing_seat",
        pivot=pivot,
        axis=(0.0, 1.0, 0.0),
        lower=-0.85,
        upper=0.85,
        effort=50.0,
        velocity=3.0,
    ))

    # --- RIGHT SIDE (y = +0.58 .. +1.56): Tower Ladder + Yellow Molded Plastic Slide ---
    sl_y = +1.08
    # Tower platform (x = -1.25 .. -0.35, z = 1.44m) on 4 blue steel posts + playful red canopy roof (z = 2.48m)
    for px in (-1.22, -0.40):
        for py in (sl_y - 0.42, sl_y + 0.42):
            mb.add_cylinder(px, py, 1.14, 0.030, 0.030, 2.20, 8, "milk_blue", axis="z")
    mb.add_box(-0.81, sl_y, 1.44, 0.88, 0.88, 0.06, "kids_lime")
    # Platform guardrails
    mb.add_box(-0.81, sl_y + 0.42, 1.82, 0.86, 0.04, 0.05, "safety_red")
    mb.add_box(-0.81, sl_y - 0.42, 1.82, 0.86, 0.04, 0.05, "safety_red")
    # Pitched triangular playhouse canopy roof
    roof_poly = [(-1.32, 2.22), (-0.30, 2.22), (-0.81, 2.58)]
    mb.add_prism(roof_poly, sl_y - 0.48, sl_y + 0.48, "safety_red", axis="y")

    # Rear climbing ladder (-1.75 -> -1.22) with 6 rungs
    for dy in (-0.28, +0.28):
        mb.add_tube([(-1.72, sl_y + dy, 0.04), (-1.22, sl_y + dy, 1.56)], 0.020, 8, "chrome")
    for k in range(6):
        t = (k + 0.5) / 6.0
        mb.add_cylinder(-1.72 + t * 0.50, sl_y, 0.06 + t * 1.40, 0.014, 0.014, 0.56, 8, "hazard_yellow", axis="y")

    # Wavy curved bright yellow plastic slide chute descending toward +X (x = -0.38 .. +1.98)!
    slide_pts = [
        (-0.38, 1.42), (+0.10, 1.24), (+0.62, 0.90),
        (+1.15, 0.62), (+1.62, 0.34), (+1.98, 0.24),
    ]
    for i in range(len(slide_pts) - 1):
        x0, z0 = slide_pts[i]
        x1, z1 = slide_pts[i + 1]
        dx_s, dz_s = x1 - x0, z1 - z0
        seg_l = math.hypot(dx_s, dz_s)
        ang = -math.atan2(dz_s, dx_s)
        mx, mz = (x0 + x1) * 0.5, (z0 + z1) * 0.5
        mb.add_box(mx, sl_y, mz, seg_l + 0.04, 0.58, 0.05, "hazard_yellow", ry=ang)
        for dy in (-0.28, +0.28):
            mb.add_box(mx, sl_y + dy, mz + 0.08, seg_l + 0.04, 0.05, 0.18, "hazard_yellow", ry=ang)
    # Slide end support leg
    mb.add_cylinder(+1.86, sl_y, 0.13, 0.025, 0.025, 0.22, 8, "milk_blue", axis="z")

    cb.add_box(sw_x, -0.67, 1.28, 2.20, 1.85, 2.52, "safety_red")
    cb.add_box(+0.15, sl_y, 1.25, 3.70, 0.96, 2.48, "hazard_yellow")


def build_clubhouse_pool_deck(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Raised wet flamed-granite poolside deck with recessed blue tiled swimming pool edge & steel ladder (8.00x6.00x0.45m)."""
    L, W, H = 8.00, 6.00, 0.45
    deck_h = 0.22
    # Pool basin recessed cutout: x = -2.20 .. +3.40 (5.60m), y = -0.90 .. +2.30 (3.20m)
    px0, px1 = -2.20, +3.40
    py0, py1 = -0.90, +2.30

    # Pool tiled floor & walls (z = 0..0.22m)
    mb.add_box((px0 + px1) * 0.5, (py0 + py1) * 0.5, 0.02, px1 - px0, py1 - py0, 0.04, "pool_tile_mosaic")
    # Shimmering recessed translucent turquoise pool water surface at z = 0.14m (8cm drop cliff below deck!)
    mb.add_box((px0 + px1) * 0.5, (py0 + py1) * 0.5, 0.12, px1 - px0 - 0.04, py1 - py0 - 0.04, 0.04, "pool_water_blue")
    # Blue mosaic inner vertical pool walls
    mb.add_box(px0 + 0.02, (py0 + py1) * 0.5, 0.11, 0.04, py1 - py0, 0.22, "pool_tile_mosaic")
    mb.add_box(px1 - 0.02, (py0 + py1) * 0.5, 0.11, 0.04, py1 - py0, 0.22, "pool_tile_mosaic")
    mb.add_box((px0 + px1) * 0.5, py0 + 0.02, 0.11, px1 - px0, 0.04, 0.22, "pool_tile_mosaic")
    mb.add_box((px0 + px1) * 0.5, py1 - 0.02, 0.11, px1 - px0, 0.04, 0.22, "pool_tile_mosaic")

    # Surrounding raised flamed-granite poolside deck walkways (4 perimeter slabs framing the pool cleanly!)
    # Front/South walkway (y = -3.00 .. -0.90) — primary robot walkway!
    mb.add_box(0.0, (-W * 0.5 + py0) * 0.5, deck_h * 0.5, L, py0 - (-W * 0.5), deck_h, "skirting_granite")
    # North rim walkway (y = +2.30 .. +3.00)
    mb.add_box(0.0, (py1 + W * 0.5) * 0.5, deck_h * 0.5, L, W * 0.5 - py1, deck_h, "skirting_granite")
    # West deck plaza (x = -4.00 .. -2.20, y = py0..py1)
    mb.add_box((-L * 0.5 + px0) * 0.5, (py0 + py1) * 0.5, deck_h * 0.5, px0 - (-L * 0.5), py1 - py0, deck_h, "skirting_granite")
    # East edge deck (x = +3.40 .. +4.00, y = py0..py1)
    mb.add_box((px1 + L * 0.5) * 0.5, (py0 + py1) * 0.5, deck_h * 0.5, L * 0.5 - px1, py1 - py0, deck_h, "skirting_granite")

    # Bullnose light granite pool coping stones around all 4 edges + recessed overflow slot drain grate!
    for cx, cy, sx, sy in (
        ((px0 + px1) * 0.5, py0 - 0.12, px1 - px0 + 0.48, 0.24),
        ((px0 + px1) * 0.5, py1 + 0.12, px1 - px0 + 0.48, 0.24),
        (px0 - 0.12, (py0 + py1) * 0.5, 0.24, py1 - py0),
        (px1 + 0.12, (py0 + py1) * 0.5, 0.24, py1 - py0),
    ):
        mb.add_box(cx, cy, deck_h + 0.012, sx, sy, 0.024, "marble_polished")
    # White slotted overflow drain channel along walkway
    mb.add_box((px0 + px1) * 0.5, py0 - 0.34, deck_h + 0.004, px1 - px0 + 0.60, 0.14, 0.008, "white_paint")
    # Glossy wet splash/footprint slick patches on the granite walkway (`wet_footprints_slip`)
    for wx, wy, sx, sy in ((-1.4, -1.65, 1.35, 0.85), (+0.95, -1.52, 1.60, 0.95), (-3.1, +0.40, 1.10, 1.60)):
        mb.add_box(wx, wy, deck_h + 0.004, sx, sy, 0.006, "granite_wet")

    # Iconic curved stainless-steel swimming pool ladder mounted on the South pool edge (rising to z=0.45m!)
    lx = -1.25
    for dx in (-0.24, +0.24):
        ladder_pts = [
            (lx + dx, py0 - 0.48, deck_h),
            (lx + dx, py0 - 0.48, 0.43),
            (lx + dx, py0 - 0.22, 0.44),
            (lx + dx, py0 + 0.06, 0.38),
            (lx + dx, py0 + 0.06, 0.03),
        ]
        mb.add_tube(ladder_pts, 0.018, 8, "chrome")
        mb.add_cylinder(lx + dx, py0 - 0.48, deck_h + 0.015, 0.045, 0.045, 0.03, 10, "steel_brushed", axis="z")
    for rz in (0.09, 0.18):
        mb.add_box(lx, py0 + 0.06, rz, 0.48, 0.06, 0.022, "steel_brushed")

    # Poolside yellow life-ring buoy mounted on low granite pool-marker plinth at west deck (z = 0.44m)
    mb.add_box(-3.35, -2.35, 0.31, 0.38, 0.38, 0.18, "concrete_raw")
    mb.add_torus(-3.35, -2.35, 0.41, 0.18, 0.04, 14, 8, "safety_orange", axis="z")

    # Collision geometry accurately preserves the recessed pool cliff drop!
    cb.add_box(0.0, (-W * 0.5 + py0) * 0.5, deck_h * 0.5, L, py0 - (-W * 0.5), deck_h, "skirting_granite")
    cb.add_box(0.0, (py1 + W * 0.5) * 0.5, deck_h * 0.5, L, W * 0.5 - py1, deck_h, "skirting_granite")
    cb.add_box((-L * 0.5 + px0) * 0.5, (py0 + py1) * 0.5, deck_h * 0.5, px0 - (-L * 0.5), py1 - py0, deck_h, "skirting_granite")
    cb.add_box((px1 + L * 0.5) * 0.5, (py0 + py1) * 0.5, deck_h * 0.5, L * 0.5 - px1, py1 - py0, deck_h, "skirting_granite")
    cb.add_box((px0 + px1) * 0.5, (py0 + py1) * 0.5, 0.02, px1 - px0, py1 - py0, 0.04, "pool_tile_mosaic")


def build_supermarket_forecourt(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Society retail storefront awning, glass display window, fruit/veg display rack & checkout entrance (7.50x3.80x3.40m)."""
    L, W, H = 7.50, 3.80, 3.40
    sign_tex = _gen_banner_texture(
        asset_dir / "supermarket_sign.png", 1024, 256,
        bg_rgb=(14, 86, 52), border_rgb=(250, 204, 21),
        line1="FRESH MART  |  SOCIETY SUPERMARKET",
        line2="GROCERIES  •  FRUITS & VEG  •  DAIRY  •  20L WATER",
    )
    smat = mb.register_material(MaterialDef("supermarket_sign_mat", (0.98, 0.98, 0.98), (0.35, 0.35, 0.35), 80.0, map_kd=sign_tex.name))

    # Tiled forecourt plinth (7.50 x 3.80 x 0.08m)
    mb.add_box(0.0, 0.0, 0.04, L, W, 0.08, "vitrified_floor")

    # Retail building facade back shell (y = -1.90 .. -0.95, z = 0.08 .. 3.40m)
    facade_y = -1.00
    mb.add_box(0.0, -1.84, H * 0.5, L, 0.12, H, "corridor_wall")
    for sx in (-L * 0.5 + 0.14, +L * 0.5 - 0.14):
        mb.add_box(sx, -1.42, H * 0.5, 0.28, 0.92, H, "corridor_wall")
    # Upper fascia wall & lit parapet header (z = 2.68 .. 3.40m)
    mb.add_box(0.0, -1.38, 3.04, L, 0.96, 0.72, "awning_green")
    mb.add_quad_decal(0.0, -0.89, 3.04, 6.80, 0.56, smat, facing="+y")

    # Aluminum-framed glass display windows (left & right) + central double glass checkout entrance doors!
    for mx in (-3.45, -1.15, +1.15, +3.45):
        mb.add_box(mx, facade_y, 1.38, 0.09, 0.09, 2.60, "aluminum")
    mb.add_box(0.0, facade_y, 2.62, L - 0.28, 0.10, 0.10, "aluminum")
    # Left & right clear glass storefront windows + interior glowing product shelves visible inside!
    for wx in (-2.30, +2.30):
        mb.add_box(wx, facade_y, 0.34, 2.22, 0.12, 0.52, "skirting_granite")
        mb.add_box(wx, facade_y, 1.58, 2.20, 0.03, 1.96, "glass_clear")
        # Visible stocked grocery shelves inside the glass window
        for sz in (0.75, 1.25, 1.75):
            mb.add_box(wx, -1.52, sz, 1.85, 0.36, 0.04, "white_paint")
            for k, pmat in enumerate(("safety_red", "hazard_yellow", "milk_blue", "swiggy_orange", "bin_green")):
                mb.add_box(wx - 0.72 + k * 0.36, -1.48, sz + 0.14, 0.22, 0.18, 0.24, pmat)
    # Central double glass entrance doors (x = -1.10 .. +1.10) + push bars + coir welcome mat
    for s in (-1.0, 1.0):
        mb.add_box(s * 0.54, facade_y, 1.34, 1.04, 0.04, 2.46, "glass_clear")
        mb.add_box(s * 0.10, facade_y + 0.05, 1.14, 0.03, 0.05, 0.62, "chrome")
    mb.add_box(0.0, -0.32, 0.092, 1.90, 0.90, 0.024, "coir_mat")

    # Striped cantilevered green-and-white storefront awning (y = -0.95 .. +0.75, z = 2.25 .. 2.66m)
    n_stripes = 12
    sw = (L - 0.20) / n_stripes
    for i in range(n_stripes):
        sx = -(L - 0.20) * 0.5 + (i + 0.5) * sw
        mat = "awning_green" if i % 2 == 0 else "white_paint"
        mb.add_box(sx, -0.10, 2.48, sw - 0.005, 1.72, 0.045, mat, rx=0.22)
        mb.add_box(sx, +0.74, 2.18, sw - 0.005, 0.035, 0.22, mat)
    for px in (-3.45, +3.45):
        mb.add_cylinder(px, +0.68, 1.14, 0.040, 0.040, 2.16, 10, "metal_dark", axis="z")

    # Outdoor slanted 2-tier Fruit & Vegetable display rack (left forecourt x = -2.35, y = +0.22)
    rx = -2.35
    mb.add_box(rx, +0.16, 0.44, 1.92, 0.78, 0.80, "wood_dark")
    mb.add_box(rx, +0.20, 0.88, 1.98, 0.84, 0.05, "teak_wood", rx=0.22)
    crate_specs = [
        (rx - 0.62, "fruit_orange"),
        (rx, "veg_green"),
        (rx + 0.62, "fruit_red"),
    ]
    for cx, fmat in crate_specs:
        mb.add_box(cx, +0.22, 0.98, 0.54, 0.62, 0.14, "crate_blue", rx=0.22)
        for dx in (-0.14, 0.0, +0.14):
            for dy in (-0.14, +0.10):
                mb.add_sphere(cx + dx, +0.22 + dy, 1.07 - dy * 0.22, 0.068, 0.068, 0.062, fmat, u_segs=7, v_segs=5)

    # Right forecourt: checkout entrance basket stack + promotional standee board + bollard
    mb.add_box(+2.15, +0.35, 0.32, 0.46, 0.34, 0.48, "safety_red")
    mb.add_box(+2.15, +0.35, 0.60, 0.44, 0.32, 0.08, "hazard_yellow")
    mb.add_box(+3.02, +0.55, 0.64, 0.52, 0.06, 1.12, "white_paint", rx=-0.12)
    mb.add_box(+3.02, +0.58, 0.72, 0.44, 0.03, 0.76, "awning_green", rx=-0.12)
    # Two stainless steel storefront safety bollards near forecourt front edge (y = +1.72)
    for bx in (-1.45, +1.45):
        mb.add_cylinder(bx, +1.72, 0.46, 0.055, 0.055, 0.78, 10, "steel_brushed", axis="z")
        mb.add_cylinder(bx, +1.72, 0.74, 0.057, 0.057, 0.09, 10, "hazard_yellow", axis="z")

    cb.add_box(0.0, 0.0, 0.04, L, W, 0.08, "vitrified_floor")
    cb.add_box(0.0, -1.42, H * 0.5, L, 0.96, H, "corridor_wall")
    cb.add_box(rx, +0.20, 0.56, 1.98, 0.86, 1.08, "wood_dark")


def build_b2_blind_spiral_ramp(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Steep 1:8 basement concrete ramp walls + convex orange blind-spot mirror + overhead clearance bar (14.0x7.20x3.60m)."""
    L, W, H = 14.0, 7.20, 3.60
    ramp_h = 1.75  # 1.75m / 14.0m = exact 1:8 slope!
    clear_tex = _gen_banner_texture(
        asset_dir / "clearance_sign.png", 1024, 192,
        bg_rgb=(242, 192, 18), border_rgb=(20, 22, 26),
        line1="BLIND TURN B2  |  MAX HEIGHT 2.2M",
        line2="STEEEP 1:8 RAMP  •  SOUND HORN  •  SLOW 5 KM/H",
        line1_col=(18, 20, 24), line2_col=(185, 22, 22),
        hazard_stripes=True,
    )
    cmat = mb.register_material(MaterialDef("clearance_sign_mat", (0.98, 0.98, 0.98), (0.35, 0.35, 0.35), 60.0, map_kd=clear_tex.name))

    # Sloped 1:8 grooved ramp deck descending from x=-7.0 (z=1.75) to x=+7.0 (z=0.0)
    ramp_poly = [
        (-L * 0.5, 0.0), (+L * 0.5, 0.0), (+L * 0.5, 0.10),
        (-L * 0.5 + 1.2, ramp_h), (-L * 0.5, ramp_h),
    ]
    mb.add_prism(ramp_poly, -W * 0.5 + 0.32, +W * 0.5 - 0.32, "ramp_concrete", axis="y")
    cb.add_prism(ramp_poly, -W * 0.5 + 0.32, +W * 0.5 - 0.32, "ramp_concrete", axis="y")

    # Raised transverse chevron concrete grip ribs across the ramp slope
    for k in range(14):
        t = (k + 0.5) / 14.0
        rx = -L * 0.5 + 1.4 + t * (L - 1.8)
        rz = ramp_h * (1.0 - t) + 0.06
        mb.add_box(rx, 0.0, rz, 0.14, W - 0.90, 0.025, "vdf_concrete", ry=0.135)

    # Thick concrete retaining side walls (y = ±3.44) + iconic Indian black/yellow chevron safety bands!
    for s in (-1.0, 1.0):
        wy = s * (W * 0.5 - 0.16)
        mb.add_box(0.0, wy, H * 0.5, L, 0.32, H, "concrete_raw")
        cb.add_box(0.0, wy, H * 0.5, L, 0.32, H, "concrete_raw")
        # Alternating yellow-black hazard stripe segments running down the ramp wall!
        for k in range(14):
            sx = -L * 0.5 + 0.5 + k * 1.0
            t = (k + 0.5) / 14.0
            sz = ramp_h * (1.0 - t) + 0.52
            mat = "hazard_yellow" if k % 2 == 0 else "rubber_black"
            mb.add_box(sx, wy - s * 0.17, sz, 0.96, 0.02, 0.42, mat, ry=0.135)
        # Concrete wheel curb rail along ramp base
        mb.add_box(0.0, wy - s * 0.24, ramp_h * 0.5 + 0.14, L - 0.2, 0.20, 0.22, "hazard_yellow", ry=0.135)

    # Curved/angled blind-turn concrete baffle corner at the bottom exit (+X, +Y side) creating a true 90-deg blind corner!
    mb.add_box(+5.35, +1.85, 1.80, 3.20, 0.42, 3.60, "concrete_raw", rz=-0.62)
    mb.add_box(+5.35, +1.62, 0.72, 2.90, 0.04, 0.44, "hazard_yellow", rz=-0.62)
    cb.add_box(+5.35, +1.85, 1.80, 3.20, 0.42, 3.60, "concrete_raw", rz=-0.62)

    # Overhead concrete portal lintel beams & ceiling ribs (z = 3.20 .. 3.60m) + red fire pipe + LED batten!
    for bx in (-6.2, -1.8, +2.6, +6.4):
        mb.add_box(bx, 0.0, 3.42, 0.52, W, 0.36, "vdf_concrete")
    mb.add_cylinder(0.0, -2.65, 3.12, 0.06, 0.06, L - 0.4, 10, "pipe_fire_red", axis="x")
    for lx in (-4.0, +0.4, +4.4):
        mb.add_box(lx, 0.0, 3.20, 1.35, 0.14, 0.07, "led_cool")

    # Prominent Overhead Hanging Yellow-Black Clearance Bar suspended on chains at x = +4.80 (z = 2.25m!)
    bar_x = +4.80
    mb.add_box(bar_x, -0.35, 2.30, 0.12, 5.20, 0.36, "hazard_yellow")
    mb.add_quad_decal(bar_x + 0.066, -0.35, 2.30, 5.00, 0.32, cmat, facing="+x")
    mb.add_quad_decal(bar_x - 0.066, -0.35, 2.30, 5.00, 0.32, cmat, facing="-x")
    for cy in (-2.40, +1.70):
        mb.add_cylinder(bar_x, cy, 2.86, 0.012, 0.012, 0.78, 6, "chrome", axis="z")

    # Iconic Convex Orange-Rimmed Blind-Spot Safety Mirror at the blind exit corner (+6.05, -2.92, z=2.38)!
    mx, my, mz = +5.95, -2.92, 2.35
    mb.add_cylinder(mx, -3.22, mz, 0.028, 0.028, 0.48, 8, "metal_dark", axis="y")
    mb.add_cylinder(mx, my, mz, 0.46, 0.46, 0.12, 18, "convex_mirror_orange", axis="x", rz=0.52, ry=0.18)
    # Domed shiny convex mirror lens facing diagonally up the ramp & into the blind turn!
    mb.add_sphere(mx - 0.05, my + 0.03, mz, 0.16, 0.41, 0.41, "mirror_glass", u_segs=14, v_segs=10, rot=(0.0, 0.18, 0.52))
    # Orange weather hood visor over top half of convex mirror
    mb.add_box(mx - 0.08, my + 0.04, mz + 0.38, 0.24, 0.68, 0.06, "convex_mirror_orange", rz=0.52, ry=0.18)


def build_carwash_bay_module(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Overhead steel wash-bay gantry frame, glossy wet foam floor patch, pressure-washer cart + hanging spray hose (6.00x4.20x2.80m)."""
    L, W, H = 6.00, 4.20, 2.80
    sign_tex = _gen_banner_texture(
        asset_dir / "carwash_sign.png", 1024, 224,
        bg_rgb=(16, 68, 124), border_rgb=(250, 204, 21),
        line1="CELLAR B2  |  CAR WASH BAY",
        line2="CAUTION: SOAPY FOAM FLOOR  •  LOW TRACTION",
    )
    smat = mb.register_material(MaterialDef("carwash_sign_mat", (0.98, 0.98, 0.98), (0.45, 0.45, 0.45), 90.0, map_kd=sign_tex.name))

    # Concrete wash bay floor slab + central steel drain trench grate
    mb.add_box(0.0, 0.0, 0.018, L, W, 0.036, "vdf_concrete")
    mb.add_box(0.0, 0.0, 0.038, 4.60, 0.34, 0.008, "metal_dark")
    for gx in range(-11, 12):
        mb.add_box(gx * 0.20, 0.0, 0.042, 0.03, 0.32, 0.006, "steel_brushed")

    # Large glossy wet soapy epoxy floor puddle + irregular white detergent foam islands!
    mb.add_cylinder(0.15, 0.05, 0.039, 2.15, 2.15, 0.006, 20, "water_epoxy_wet", axis="z")
    foam_blobs = [
        (-1.15, +0.62, 0.58, 0.42), (+0.85, -0.52, 0.72, 0.48),
        (+1.42, +0.44, 0.46, 0.36), (-0.42, -0.95, 0.64, 0.38),
        (+0.18, +0.88, 0.52, 0.34), (-1.55, -0.35, 0.42, 0.32),
    ]
    for fx, fy, rx, ry in foam_blobs:
        mb.add_sphere(fx, fy, 0.044, rx, ry, 0.016, "foam_white", u_segs=10, v_segs=5)

    # Overhead painted blue & hazard-yellow steel wash-bay gantry frame (4 corner columns + upper trusses to z=2.80m!)
    col_xs = (-2.65, +2.65)
    col_ys = (-1.96, +1.96)
    for cx in col_xs:
        for cy in col_ys:
            mb.add_box(cx, cy, 0.06, 0.24, 0.24, 0.08, "metal_dark")
            mb.add_box(cx, cy, 1.40, 0.14, 0.14, 2.66, "milk_blue")
            # Yellow lower column crash bumper guards
            mb.add_box(cx, cy, 0.46, 0.17, 0.17, 0.76, "hazard_yellow")
    # Longitudinal & transverse overhead gantry beams
    for cy in col_ys:
        mb.add_box(0.0, cy, 2.68, 5.46, 0.14, 0.16, "milk_blue")
    for cx in col_xs:
        mb.add_box(cx, 0.0, 2.68, 0.14, 4.06, 0.16, "milk_blue")
    # Front/rear overhead signage fascia header reaching z = 2.80m!
    mb.add_box(+2.65, 0.0, 2.58, 0.18, 3.60, 0.44, "milk_blue")
    mb.add_quad_decal(+2.75, 0.0, 2.58, 3.45, 0.38, smat, facing="+x")
    mb.add_quad_decal(+2.55, 0.0, 2.58, 3.45, 0.38, smat, facing="-x")
    # Overhead swiveling stainless steel ceiling wash-boom arm
    mb.add_cylinder(0.0, 0.0, 2.56, 0.08, 0.08, 0.20, 10, "metal_dark", axis="z")
    mb.add_tube([(0.0, 0.0, 2.50), (+0.15, -1.45, 2.48)], 0.025, 8, "chrome")
    # Waterproof LED overhead strip lights
    for sy in (-1.15, +1.15):
        mb.add_box(0.0, sy, 2.56, 3.20, 0.12, 0.06, "led_cool")

    # Yellow-and-black commercial high-pressure washer cart parked at (-1.85, -1.45) + soap bucket!
    px, py = -1.85, -1.42
    mb.add_box(px, py, 0.34, 0.62, 0.44, 0.44, "hazard_yellow")
    mb.add_box(px, py, 0.58, 0.46, 0.38, 0.14, "plastic_dark")
    mb.add_tube([(px - 0.28, py - 0.18, 0.54), (px - 0.38, py - 0.18, 0.94), (px - 0.38, py + 0.18, 0.94), (px - 0.28, py + 0.18, 0.54)], 0.016, 8, "metal_dark")
    for sy in (-0.24, +0.24):
        mb.add_wheel(px - 0.20, py + sy, 0.12, 0.12, 0.05, "rubber_black", "hazard_yellow", "metal_dark", spokes=4)
    # Blue detergent soap bucket beside cart
    mb.add_cylinder(px + 0.62, py - 0.08, 0.22, 0.14, 0.17, 0.36, 12, "milk_blue", axis="z")
    mb.add_cylinder(px + 0.62, py - 0.08, 0.38, 0.16, 0.16, 0.04, 12, "foam_white", axis="z")

    # Hanging high-pressure blue spray hose from overhead boom looping down to spray lance + floor coil!
    hose_pts = [
        (+0.15, -1.45, 2.46), (+0.20, -1.55, 1.90), (+0.18, -1.58, 1.35),
        (+0.05, -1.52, 0.98), (-0.42, -1.48, 0.55), (-0.85, -1.35, 0.06),
        (-1.25, -1.42, 0.06), (px + 0.30, py, 0.36),
    ]
    mb.add_tube(hose_pts, 0.018, 8, "hose_blue")
    # High-pressure spray wand gun hooked on gantry leg
    mb.add_tube([(+0.08, -1.52, 1.02), (+0.08, -1.52, 0.58)], 0.014, 8, "chrome")
    mb.add_box(+0.08, -1.52, 1.04, 0.14, 0.05, 0.16, "plastic_dark")

    cb.add_box(0.0, 0.0, 0.02, L, W, 0.04, "vdf_concrete")
    for cx in col_xs:
        for cy in col_ys:
            cb.add_box(cx, cy, 1.40, 0.22, 0.22, 2.80, "milk_blue")
    cb.add_box(px, py, 0.48, 0.72, 0.52, 0.94, "hazard_yellow")


# =============================================================================
# 5. CATEGORY 2: VEHICLES v5 BUILDERS (6 ASSETS)
# =============================================================================
def build_indian_motorcycle_pulsar(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Bajaj Pulsar Indian street motorcycle leaning 15 deg on side kickstand, spoked/alloy 2 wheels, fuel tank, stepped seat, exhaust, engine, headlight fairing & `g front_fork` (2.06x0.78x1.12m)."""
    # Build motorcycle upright in local bike frame, then lean entire bike 15° left (+Y) around (y=0, z=0),
    # and add deployed left kickstand touching Z=0 cleanly!
    lean_rad = -math.radians(14.5)  # Negative rx tilts +Z toward +Y (left kickstand side)

    # Helper to build directly into a temporary local MeshBuilder and transfer with exact 14.5-deg lean!
    local_mb = MeshBuilder("pulsar_local")

    # Rear alloy spoked wheel (r = 0.30m at x = -0.66)
    _add_spoked_bike_wheel(local_mb, -0.66, 0.0, 0.30, 0.30, tire_r=0.055, spokes=6, mat_tire="rubber_black", mat_rim="metal_dark", mat_spoke="aluminum")
    # Rear disc brake rotor + chain sprocket + tubular swingarm
    local_mb.add_cylinder(-0.66, -0.075, 0.30, 0.11, 0.11, 0.012, 12, "steel_brushed", axis="y")
    for s in (-1.0, 1.0):
        local_mb.add_box(-0.42, s * 0.10, 0.31, 0.52, 0.036, 0.055, "metal_dark", ry=-0.06)
        # Twin rear gas-charged Nitrox coil shocks!
        local_mb.add_cylinder(-0.48, s * 0.125, 0.50, 0.022, 0.022, 0.34, 8, "pulsar_crimson", axis="z", ry=-0.26)
        local_mb.add_cylinder(-0.46, s * 0.125, 0.62, 0.018, 0.018, 0.10, 8, "brass", axis="z", ry=-0.26)

    # Finned dark-metal air-cooled engine block + crankcase + cylinder fins + perimeter frame tubes
    local_mb.add_box(-0.02, 0.0, 0.38, 0.38, 0.24, 0.32, "metal_dark")
    local_mb.add_cylinder(-0.04, 0.0, 0.32, 0.11, 0.11, 0.28, 12, "aluminum", axis="y")
    for fz in (0.44, 0.47, 0.50, 0.53, 0.56):
        local_mb.add_box(+0.06, 0.0, fz, 0.20, 0.22, 0.014, "plastic_grey", ry=0.22)
    # Tubular perimeter frame cradle
    for s in (-1.0, 1.0):
        local_mb.add_tube([(+0.36, s * 0.04, 0.78), (+0.16, s * 0.10, 0.58), (-0.18, s * 0.10, 0.36)], 0.018, 6, "black_iron")
        local_mb.add_tube([(+0.36, s * 0.04, 0.74), (+0.26, s * 0.08, 0.34), (-0.16, s * 0.09, 0.28)], 0.016, 6, "black_iron")
        # Rider footpegs
        local_mb.add_cylinder(-0.14, s * 0.19, 0.30, 0.014, 0.014, 0.12, 6, "rubber_black", axis="y")

    # Muscular sculpted Bajaj Pulsar fuel tank (lofted teardrop!) + crimson tank shrouds + alloy filler cap
    tank_rings = [
        _car_section_ring(-0.18, 0.11, 0.64, 0.78, 0.04),
        _car_section_ring(+0.02, 0.18, 0.64, 0.89, 0.06),
        _car_section_ring(+0.22, 0.19, 0.65, 0.90, 0.06),
        _car_section_ring(+0.38, 0.12, 0.68, 0.82, 0.04),
    ]
    local_mb.add_loft(tank_rings, "pulsar_black", cap_start=True, cap_end=True)
    local_mb.add_cylinder(+0.14, 0.0, 0.905, 0.045, 0.045, 0.018, 10, "aluminum", axis="z")
    for s in (-1.0, 1.0):
        local_mb.add_box(+0.22, s * 0.185, 0.73, 0.30, 0.035, 0.14, "pulsar_crimson", ry=0.22)
        local_mb.add_box(-0.28, s * 0.135, 0.63, 0.34, 0.028, 0.15, "pulsar_black", ry=-0.12)

    # Stepped split black vinyl seat + sporty rear tail cowl + split silver grab rails + rear fender/taillight
    local_mb.add_box(-0.28, 0.0, 0.72, 0.40, 0.26, 0.09, "rubber_black", ry=0.06)
    local_mb.add_box(-0.62, 0.0, 0.80, 0.34, 0.24, 0.08, "rubber_black", ry=-0.10)
    local_mb.add_box(-0.68, 0.0, 0.73, 0.46, 0.23, 0.12, "pulsar_black", ry=-0.14)
    for s in (-1.0, 1.0):
        local_mb.add_box(-0.64, s * 0.12, 0.74, 0.34, 0.025, 0.04, "pulsar_crimson", ry=-0.14)
        local_mb.add_tube([(-0.56, s * 0.12, 0.82), (-0.82, s * 0.10, 0.86)], 0.014, 6, "aluminum")
    local_mb.add_box(-0.92, 0.0, 0.76, 0.05, 0.14, 0.07, "taillight_red")
    local_mb.add_box(-0.96, 0.0, 0.58, 0.18, 0.15, 0.22, "plastic_dark", ry=0.45)
    local_mb.add_box(-1.00, 0.0, 0.56, 0.02, 0.16, 0.09, "white_paint", ry=0.45)

    # Upswept matte-black exhaust header & muffler with chrome heat shield on right (-Y) side!
    local_mb.add_tube([(+0.18, -0.07, 0.44), (+0.22, -0.14, 0.24), (-0.22, -0.16, 0.24), (-0.74, -0.18, 0.40)], [0.022, 0.022, 0.026, 0.056], 10, "black_iron")
    local_mb.add_cylinder(-0.56, -0.195, 0.36, 0.036, 0.048, 0.38, 10, "chrome", axis="x", ry=-0.28)

    # --- Articulated `front_fork` group (steers at head tube!) ---
    neck_local = (+0.42, 0.0, 0.82)
    with local_mb.group("front_fork"):
        # Front wheel (r = 0.30m at x = +0.68)
        _add_spoked_bike_wheel(local_mb, +0.68, 0.0, 0.30, 0.30, tire_r=0.048, spokes=6, mat_tire="rubber_black", mat_rim="metal_dark", mat_spoke="aluminum")
        local_mb.add_cylinder(+0.68, +0.065, 0.30, 0.12, 0.12, 0.012, 12, "steel_brushed", axis="y")
        # Front curved mudguard
        local_mb.add_box(+0.66, 0.0, 0.62, 0.42, 0.14, 0.06, "pulsar_black", ry=-0.20)
        # Twin telescopic front forks + triple clamp
        for s in (-1.0, 1.0):
            local_mb.add_tube([(+0.68, s * 0.09, 0.30), (+0.42, s * 0.09, 0.88)], [0.022, 0.020], 8, "steel_brushed")
        local_mb.add_box(+0.44, 0.0, 0.84, 0.09, 0.22, 0.04, "metal_dark")
        # Iconic Bajaj Pulsar wolf-eye headlight fairing + dark smoked visor windscreen + LED headlamp!
        local_mb.add_box(+0.57, 0.0, 0.84, 0.26, 0.26, 0.26, "pulsar_black", ry=-0.18)
        local_mb.add_box(+0.69, 0.0, 0.82, 0.05, 0.19, 0.14, "headlight_led", ry=-0.18)
        local_mb.add_box(+0.56, 0.0, 1.00, 0.16, 0.20, 0.18, "glass_tinted", ry=-0.46)
        local_mb.add_box(+0.48, 0.0, 0.94, 0.10, 0.14, 0.05, "metal_dark", ry=0.35)  # Digital speedo pod
        for s in (-1.0, 1.0):
            local_mb.add_box(+0.64, s * 0.15, 0.88, 0.05, 0.06, 0.04, "amber_signal")
        # Clip-on handlebars + grips + twin stalk mirrors!
        local_mb.add_cylinder(+0.40, 0.0, 0.92, 0.014, 0.014, 0.66, 8, "metal_dark", axis="y")
        for s in (-1.0, 1.0):
            local_mb.add_cylinder(+0.40, s * 0.28, 0.92, 0.020, 0.020, 0.13, 8, "rubber_black", axis="y")
            local_mb.add_tube([(+0.42, s * 0.18, 0.95), (+0.44, s * 0.26, 1.08), (+0.43, s * 0.32, 1.10)], 0.007, 6, "metal_dark")
            local_mb.add_box(+0.43, s * 0.33, 1.10, 0.04, 0.11, 0.065, "plastic_dark")

    # Apply 14.5° left kickstand lean transform to all local vertices/normals and copy into `mb`!
    v_off = len(mb.verts)
    t_off = len(mb.uvs)
    n_off = len(mb.norms)
    for v in local_mb.verts:
        mb.verts.append(_rot_xyz(v, lean_rad, 0.0, 0.0))
    for uv in local_mb.uvs:
        mb.uvs.append(uv)
    for n in local_mb.norms:
        mb.norms.append(_rot_xyz(n, lean_rad, 0.0, 0.0))
    for gname, tris in local_mb.groups.items():
        mb.groups.setdefault(gname, [])
        for mat, a, b, c in tris:
            mb.groups[gname].append((
                mat,
                (a[0] + v_off, a[1] + t_off, a[2] + n_off),
                (b[0] + v_off, b[1] + t_off, b[2] + n_off),
                (c[0] + v_off, c[1] + t_off, c[2] + n_off),
            ))

    # Deployed left-side steel kickstand planted firmly at Z=0 on the +Y lean side!
    ks_top = _rot_xyz((-0.14, +0.12, 0.28), lean_rad, 0.0, 0.0)
    ks_foot = (-0.22, +0.34, 0.015)
    mb.add_tube([ks_top, ks_foot], 0.012, 6, "metal_dark")
    mb.add_box(ks_foot[0], ks_foot[1], 0.010, 0.06, 0.05, 0.016, "metal_dark")

    # Steering joint for `front_fork`
    neck_leaned = _rot_xyz(neck_local, lean_rad, 0.0, 0.0)
    steer_axis = _vnorm(_rot_xyz((-0.38, 0.0, 0.92), lean_rad, 0.0, 0.0))
    mb.add_joint(JointSpec(
        name="front_fork_joint",
        joint_type="revolute",
        parent_link="base_link",
        child_group="front_fork",
        pivot=neck_leaned,
        axis=steer_axis,
        lower=-0.65,
        upper=0.65,
        effort=80.0,
        velocity=3.0,
    ))

    cb.add_box(0.0, 0.06, 0.56, 2.02, 0.72, 1.08, "pulsar_black")


def build_adult_bicycle_mtb(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Diamond tubular-frame adult MTB bicycle with 2 thin spoked wheels (`g front_wheel`), saddle, handlebars, pedals & kickstand (1.76x0.62x1.04m)."""
    wr = 0.34
    rx_w, fx_w = -0.54, +0.54

    # Rear thin spoked wheel
    _add_spoked_bike_wheel(mb, rx_w, 0.0, wr, wr, tire_r=0.028, spokes=12, mat_tire="rubber_black", mat_rim="metal_dark", mat_spoke="chrome")

    # Front thin spoked wheel inside movable group `front_wheel`!
    with mb.group("front_wheel"):
        _add_spoked_bike_wheel(mb, fx_w, 0.0, wr, wr, tire_r=0.028, spokes=12, mat_tire="rubber_black", mat_rim="metal_dark", mat_spoke="chrome")
    mb.add_joint(JointSpec(
        name="front_wheel_joint",
        joint_type="continuous",
        parent_link="base_link",
        child_group="front_wheel",
        pivot=(fx_w, 0.0, wr),
        axis=(0.0, 1.0, 0.0),
        lower=-1e6,
        upper=1e6,
        effort=40.0,
        velocity=20.0,
    ))

    # Classic MTB diamond tubular frame coordinates
    bb = (-0.06, 0.0, 0.30)       # Bottom bracket
    seat_j = (-0.20, 0.0, 0.76)   # Seat tube cluster
    head_top = (+0.34, 0.0, 0.84) # Head tube top
    head_bot = (+0.38, 0.0, 0.68) # Head tube bottom

    mb.add_tube([bb, seat_j], 0.018, 8, "bike_teal")             # Seat tube
    mb.add_tube([seat_j, head_top], 0.017, 8, "bike_teal")       # Top tube
    mb.add_tube([bb, head_bot], 0.022, 8, "bike_teal")           # Down tube
    mb.add_tube([head_bot, head_top], 0.022, 8, "bike_teal")     # Head tube
    # Rear twin chainstays & seatstays
    for s in (-1.0, 1.0):
        mb.add_tube([bb, (-0.30, s * 0.055, 0.32), (rx_w, s * 0.055, wr)], 0.011, 6, "bike_teal")
        mb.add_tube([seat_j, (-0.38, s * 0.050, 0.56), (rx_w, s * 0.055, wr)], 0.010, 6, "bike_teal")
        # Front telescopic suspension fork legs
        mb.add_tube([(head_bot[0], s * 0.055, head_bot[2]), (fx_w, s * 0.055, wr)], [0.018, 0.014], 8, "metal_dark")
    # Fork crown arch
    mb.add_box(head_bot[0], 0.0, head_bot[2], 0.04, 0.14, 0.03, "metal_dark")

    # Seatpost + ergonomic black MTB saddle
    mb.add_tube([seat_j, (-0.24, 0.0, 0.90)], 0.013, 8, "metal_dark")
    mb.add_box(-0.26, 0.0, 0.93, 0.27, 0.14, 0.045, "rubber_black", ry=0.05)

    # Stem + wide MTB straight riser handlebars (0.62m wide, z = 1.02m!) + rubber grips & brake levers
    mb.add_tube([head_top, (+0.32, 0.0, 0.98), (+0.37, 0.0, 1.00)], 0.014, 8, "metal_dark")
    mb.add_tube([(+0.36, -0.31, 1.03), (+0.37, -0.10, 1.00), (+0.37, +0.10, 1.00), (+0.36, +0.31, 1.03)], 0.012, 8, "metal_dark")
    for s in (-1.0, 1.0):
        mb.add_cylinder(+0.36, s * 0.25, 1.025, 0.017, 0.017, 0.12, 8, "hazard_yellow", axis="y")
        mb.add_box(+0.41, s * 0.18, 1.01, 0.06, 0.08, 0.014, "aluminum")  # Brake levers

    # Chainring, crank arms, pedals & rear chainstay kickstand touching Z=0!
    mb.add_cylinder(bb[0], -0.055, bb[2], 0.095, 0.095, 0.014, 14, "metal_dark", axis="y")
    mb.add_cylinder(bb[0], 0.0, bb[2], 0.025, 0.025, 0.13, 8, "metal_dark", axis="y")
    # Right crank down, left crank up
    mb.add_box(bb[0], -0.075, bb[2] - 0.08, 0.024, 0.016, 0.17, "aluminum")
    mb.add_box(bb[0], -0.125, bb[2] - 0.16, 0.09, 0.085, 0.022, "rubber_black")
    mb.add_box(bb[0], +0.075, bb[2] + 0.08, 0.024, 0.016, 0.17, "aluminum")
    mb.add_box(bb[0], +0.125, bb[2] + 0.16, 0.09, 0.085, 0.022, "rubber_black")
    # Kickstand on left chainstay touching Z=0
    mb.add_tube([(-0.42, +0.06, 0.30), (-0.46, +0.20, 0.01)], 0.009, 6, "metal_dark")
    # Water bottle cage on down tube
    mb.add_cylinder(+0.16, 0.0, 0.54, 0.036, 0.034, 0.18, 10, "milk_blue", axis="z", ry=0.68)

    cb.add_box(0.0, 0.0, 0.52, 1.74, 0.56, 1.02, "bike_teal")


def build_kids_bicycle_basket(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Bright colorful kids' mini-bike with front basket + 2 tiny training wheels (1.16x0.50x0.74m)."""
    wr = 0.18
    rx_w, fx_w = -0.36, +0.36
    for wx in (rx_w, fx_w):
        _add_spoked_bike_wheel(mb, wx, 0.0, wr, wr, tire_r=0.024, spokes=8, mat_tire="rubber_black", mat_rim="hazard_yellow", mat_spoke="chrome")

    # 2 tiny training wheels on steel L-brackets at rear (y = ±0.22m -> 0.50m total width!)
    for s in (-1.0, 1.0):
        mb.add_tube([(rx_w, s * 0.05, wr), (rx_w - 0.03, s * 0.21, 0.075)], 0.009, 6, "chrome")
        mb.add_wheel(rx_w - 0.03, s * 0.22, 0.062, 0.062, 0.028, "rubber_black", "kids_lime", "white_paint", spokes=4)

    # Colorful step-through kids' curved pink/lime frame
    bb = (-0.04, 0.0, 0.18)
    seat_j = (-0.14, 0.0, 0.44)
    head_t = (+0.22, 0.0, 0.52)
    head_b = (+0.26, 0.0, 0.38)
    mb.add_tube([bb, seat_j], 0.015, 8, "kids_pink")
    mb.add_tube([bb, (+0.08, 0.0, 0.28), head_b, head_t], 0.017, 8, "kids_pink")
    for s in (-1.0, 1.0):
        mb.add_tube([bb, (rx_w, s * 0.045, wr)], 0.010, 6, "kids_pink")
        mb.add_tube([seat_j, (rx_w, s * 0.045, wr)], 0.010, 6, "kids_pink")
        mb.add_tube([(head_b[0], s * 0.045, head_b[2]), (fx_w, s * 0.045, wr)], 0.012, 6, "kids_lime")
    # Colorful full chain guard + pedals
    mb.add_box(-0.20, -0.055, 0.18, 0.36, 0.028, 0.11, "kids_lime")
    for s in (-1.0, 1.0):
        mb.add_box(bb[0], s * 0.09, bb[2] + s * 0.06, 0.06, 0.06, 0.018, "hazard_yellow")

    # Padded saddle + high BMX handlebars reaching z=0.74m!
    mb.add_tube([seat_j, (-0.17, 0.0, 0.53)], 0.011, 8, "chrome")
    mb.add_box(-0.18, 0.0, 0.55, 0.19, 0.13, 0.045, "white_paint")
    mb.add_tube([head_t, (+0.20, 0.0, 0.68)], 0.012, 8, "chrome")
    mb.add_tube([(+0.20, -0.23, 0.72), (+0.20, -0.14, 0.66), (+0.20, +0.14, 0.66), (+0.20, +0.23, 0.72)], 0.011, 8, "chrome")
    for s in (-1.0, 1.0):
        mb.add_cylinder(+0.20, s * 0.21, 0.72, 0.016, 0.016, 0.08, 8, "kids_pink", axis="y")

    # Bright iconic Front Slatted Plastic Basket mounted ahead of the handlebars!
    bx, bz = +0.36, 0.57
    mb.add_box(bx, 0.0, bz - 0.08, 0.20, 0.24, 0.022, "hazard_yellow")
    mb.add_box(bx, 0.0, bz + 0.08, 0.24, 0.28, 0.026, "hazard_yellow")
    for sx in (-0.10, +0.10):
        mb.add_box(bx + sx, 0.0, bz, 0.018, 0.25, 0.16, "hazard_yellow", ry=0.10 if sx > 0 else -0.10)
    for sy in (-0.125, +0.125):
        mb.add_box(bx, sy, bz, 0.21, 0.018, 0.16, "hazard_yellow", rx=-0.10 if sy > 0 else 0.10)
    # Rear mini doll-carrier rack
    mb.add_box(-0.42, 0.0, 0.39, 0.24, 0.14, 0.025, "white_paint")

    cb.add_box(0.0, 0.0, 0.37, 1.14, 0.48, 0.72, "kids_pink")


def build_skateboard_waveboard(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Curved double-kicktail maple skateboard deck (0.80x0.23x0.11m), metallic trucks, 4 urethane wheels & colorful deck decal."""
    tex = _gen_skate_deck_texture(asset_dir / "deck_decal.png")
    dmat = mb.register_material(MaterialDef("skate_decal_mat", (0.98, 0.98, 0.98), (0.50, 0.50, 0.50), 100.0, map_kd=tex.name))

    # 7-ply maple curved kicktail deck lofted along X (-0.40 .. +0.40, width 0.23m, height up to 0.11m!)
    stations = [
        (-0.40, 0.055, 0.100, 0.110),
        (-0.34, 0.102, 0.088, 0.100),
        (-0.25, 0.115, 0.072, 0.084),
        (0.00,  0.115, 0.072, 0.084),
        (+0.25, 0.115, 0.072, 0.084),
        (+0.34, 0.102, 0.088, 0.100),
        (+0.40, 0.055, 0.100, 0.110),
    ]
    rings = []
    for x, hw, z0, z1 in stations:
        rings.append([
            (x, -hw, z0), (x, +hw, z0),
            (x, +hw, z1), (x, 0.0, z1 - 0.003), (x, -hw, z1),
        ])
    mb.add_loft(rings, "maple_wood", cap_start=True, cap_end=True, smooth=False)
    # Dark abrasive top grip tape + vivid graphic deck decal panel (cleanly separated in Z to prevent any z-fighting!)
    mb.add_box(0.0, 0.0, 0.0865, 0.50, 0.215, 0.005, "grip_tape")
    mb.add_quad_decal(0.0, 0.0, 0.0905, 0.44, 0.17, dmat, facing="+z")
    mb.add_quad_decal(0.0, 0.0, 0.0685, 0.46, 0.19, dmat, facing="+z", rx=math.pi)

    # Twin metallic die-cast aluminum trucks + kingpins + 4 bright orange urethane wheels (r=0.028m resting on Z=0!)
    wr = 0.028
    for tx in (-0.21, +0.21):
        mb.add_box(tx, 0.0, 0.068, 0.072, 0.056, 0.010, "aluminum")          # Baseplate
        mb.add_cylinder(tx, 0.0, 0.048, 0.015, 0.012, 0.036, 8, "metal_dark", axis="z")  # Kingpin & bushing
        mb.add_cylinder(tx, 0.0, wr, 0.010, 0.010, 0.19, 8, "chrome", axis="y")          # Hanger axle
        for sy in (-0.082, +0.082):
            mb.add_cylinder(tx, sy, wr, wr, wr, 0.034, 14, "urethane_orange", axis="y")
            mb.add_cylinder(tx, sy, wr, 0.010, 0.010, 0.037, 8, "steel_brushed", axis="y")

    cb.add_box(0.0, 0.0, 0.055, 0.80, 0.23, 0.11, "maple_wood")


def build_society_golf_cart(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Electric 4-seater open canopy society golf cart buggy with roof posts, bench seats, steering wheel & 4 wheels (`g wheel_fl`, `g wheel_fr`) (2.88x1.26x1.84m)."""
    wr, ww = 0.23, 0.17
    # Rear wheels in base_body
    for wy in (-0.52, +0.52):
        mb.add_wheel(-0.92, wy, wr, wr, ww, "rubber_black", "golf_cream", "metal_dark", spokes=5)

    # Articulated front wheels `wheel_fl` (+Y) and `wheel_fr` (-Y)
    for gname, wy in (("wheel_fl", +0.52), ("wheel_fr", -0.52)):
        with mb.group(gname):
            mb.add_wheel(+0.92, wy, wr, wr, ww, "rubber_black", "golf_cream", "metal_dark", spokes=5)
        mb.add_joint(JointSpec(
            name=f"{gname}_joint",
            joint_type="continuous",
            parent_link="base_link",
            child_group=gname,
            pivot=(+0.92, wy, wr),
            axis=(0.0, 1.0, 0.0),
            lower=-1e6,
            upper=1e6,
            effort=200.0,
            velocity=20.0,
        ))

    # Flat rubberized step-through chassis floorboard + steel perimeter bumper bars
    mb.add_box(0.0, 0.0, 0.30, 2.52, 1.18, 0.09, "plastic_dark")
    mb.add_box(+1.39, 0.0, 0.34, 0.10, 1.18, 0.10, "metal_dark")
    mb.add_box(-1.39, 0.0, 0.34, 0.10, 1.18, 0.10, "metal_dark")

    # Sculpted racing-green & cream front nose cowl + hood + LED headlights + side mirrors
    nose_rings = [
        _car_section_ring(+0.58, 0.60, 0.32, 0.94, 0.08),
        _car_section_ring(+1.05, 0.59, 0.34, 0.88, 0.09),
        _car_section_ring(+1.36, 0.54, 0.36, 0.74, 0.09),
        _car_section_ring(+1.43, 0.44, 0.42, 0.64, 0.07),
    ]
    mb.add_loft(nose_rings, "golf_green", cap_start=True, cap_end=True)
    mb.add_box(+1.00, 0.0, 0.88, 0.64, 0.82, 0.05, "golf_cream", ry=0.14)
    for s in (-1.0, 1.0):
        mb.add_cylinder(+1.42, s * 0.40, 0.62, 0.075, 0.075, 0.04, 12, "headlight_led", axis="x")
        mb.add_box(+1.38, s * 0.48, 0.50, 0.04, 0.08, 0.05, "amber_signal")
        # Front wheel arches
        mb.add_box(+0.92, s * 0.58, 0.54, 0.54, 0.10, 0.05, "plastic_dark")

    # Dashboard + angled steering column + round steering wheel (right-hand drive Indian society style!)
    mb.add_box(+0.62, 0.0, 0.88, 0.24, 1.14, 0.16, "plastic_dark")
    mb.add_tube([(+0.58, -0.28, 0.72), (+0.34, -0.28, 0.98)], 0.022, 8, "metal_dark")
    mb.add_torus(+0.32, -0.28, 1.00, 0.15, 0.018, 14, 6, "rubber_black", axis="x", rot=(0.0, -0.58, 0.0))

    # Rear painted racing-green motor deck body + 2 plush cream bench seats (4-seater!)
    mb.add_box(-0.78, 0.0, 0.52, 1.18, 1.20, 0.38, "golf_green")
    # Front row bench seat (facing +X)
    mb.add_box(-0.08, 0.0, 0.64, 0.50, 1.10, 0.12, "golf_cream")
    mb.add_box(-0.32, 0.0, 0.96, 0.11, 1.08, 0.44, "golf_cream", ry=0.12)
    # Second row bench seat (facing +X)
    mb.add_box(-0.92, 0.0, 0.76, 0.48, 1.10, 0.12, "golf_cream")
    mb.add_box(-1.18, 0.0, 1.08, 0.11, 1.08, 0.44, "golf_cream", ry=0.12)
    # Tubular black armrests & side hip grab rails
    for s in (-1.0, 1.0):
        mb.add_tube([(+0.12, s * 0.56, 0.62), (+0.12, s * 0.56, 0.82), (-0.30, s * 0.56, 0.82)], 0.016, 6, "black_iron")
        mb.add_tube([(-0.72, s * 0.56, 0.74), (-0.72, s * 0.56, 0.94), (-1.16, s * 0.56, 0.94)], 0.016, 6, "black_iron")
        mb.add_box(-1.38, s * 0.48, 0.62, 0.04, 0.14, 0.08, "taillight_red")

    # 4 slim black-iron canopy roof posts + tinted/clear folding windshield + contoured cream sun-canopy roof (z=1.84m!)
    for s in (-1.0, 1.0):
        mb.add_tube([(+0.64, s * 0.56, 0.90), (+0.48, s * 0.54, 1.78)], 0.020, 8, "black_iron")
        mb.add_tube([(-1.26, s * 0.56, 0.72), (-1.26, s * 0.54, 1.78)], 0.020, 8, "black_iron")
        # Side mirrors reaching y = ±0.63 -> exact 1.26m width!
        mb.add_box(+0.58, s * 0.60, 1.22, 0.05, 0.06, 0.14, "plastic_dark")
    # Clear acrylic half-windshield
    mb.add_box(+0.56, 0.0, 1.32, 0.025, 1.06, 0.72, "glass_clear", ry=-0.18)
    # Contoured cream canopy roof (z = 1.78 .. 1.84m)
    mb.add_box(-0.36, 0.0, 1.80, 1.98, 1.18, 0.05, "golf_cream")
    mb.add_box(-0.36, 0.0, 1.825, 1.84, 1.06, 0.03, "golf_green")

    cb.add_box(0.0, 0.0, 0.92, 2.84, 1.24, 1.82, "golf_green")


def build_tata_ace_mini_truck(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Compact Indian Tata Ace ('Chota Hathi') cab-over mini-truck with flatbed rails, spare tire, headlights & hinged `g rear_tailgate` (3.80x1.54x1.92m)."""
    wr, ww = 0.28, 0.17
    for wx, wy in ((+1.16, +0.64), (+1.16, -0.64), (-1.02, +0.64), (-1.02, -0.64)):
        mb.add_wheel(wx, wy, wr, wr, ww, "rubber_black", "steel_brushed", "metal_dark", spokes=5)

    # Heavy steel ladder chassis frame rails + visibly mounted spare tire slung under rear chassis!
    for s in (-1.0, 1.0):
        mb.add_box(0.0, s * 0.36, 0.48, 3.66, 0.09, 0.14, "metal_dark")
    # Mounted spare tire visible under left rear flatbed chassis
    mb.add_cylinder(-0.10, +0.50, 0.44, 0.24, 0.24, 0.15, 14, "rubber_black", axis="z")
    mb.add_cylinder(-0.10, +0.50, 0.44, 0.13, 0.13, 0.16, 10, "steel_brushed", axis="z")

    # Compact white cab-over Tata Ace forward cab (x = +0.56 .. +1.88, z = 0.42 .. 1.92m)
    cab_rings = [
        _car_section_ring(+0.56, 0.72, 0.48, 1.88, 0.06),
        _car_section_ring(+1.42, 0.72, 0.48, 1.90, 0.07),
        _car_section_ring(+1.68, 0.71, 0.48, 1.62, 0.07),
        _car_section_ring(+1.86, 0.69, 0.44, 1.18, 0.07),
        _car_section_ring(+1.89, 0.64, 0.44, 0.96, 0.06),
    ]
    mb.add_loft(cab_rings, "tata_white", cap_start=True, cap_end=True)
    # Black front bumper, matte grille, twin rectangular headlights, amber indicators, yellow commercial plate!
    mb.add_box(+1.84, 0.0, 0.44, 0.14, 1.44, 0.16, "plastic_dark")
    mb.add_box(+1.88, 0.0, 0.80, 0.04, 0.74, 0.24, "metal_dark")
    mb.add_box(+1.90, 0.0, 0.46, 0.03, 0.38, 0.09, "hazard_yellow")  # Yellow commercial plate!
    for s in (-1.0, 1.0):
        mb.add_box(+1.86, s * 0.50, 0.80, 0.06, 0.24, 0.14, "headlight_led")
        mb.add_box(+1.84, s * 0.62, 0.92, 0.05, 0.08, 0.08, "amber_signal")
        # Cab side doors windows & black wing mirrors reaching y = ±0.77 -> exact 1.54m width!
        mb.add_box(+1.18, s * 0.725, 1.44, 0.76, 0.03, 0.56, "glass_tinted")
        mb.add_box(+1.56, s * 0.745, 1.44, 0.06, 0.05, 0.22, "plastic_dark")
        mb.add_box(+1.54, s * 0.735, 1.44, 0.03, 0.04, 0.19, "mirror_glass")
    # Sloped front windshield + wipers + roof ridge
    mb.add_box(+1.66, 0.0, 1.48, 0.05, 1.32, 0.62, "glass_tinted", ry=-0.30)
    mb.add_box(+1.02, 0.0, 1.91, 0.90, 1.32, 0.03, "tata_white")

    # Rear commercial flatbed cargo deck (x = -1.86 .. +0.50, width = 1.48m, bed floor at z = 0.70m)
    mb.add_box(-0.68, 0.0, 0.66, 2.38, 1.48, 0.09, "tata_bed_blue")
    # Corrugated drop-side cargo rails on left (+Y), right (-Y) & front bulkhead + tall tubular headache rack!
    for s in (-1.0, 1.0):
        mb.add_box(-0.68, s * 0.715, 0.96, 2.36, 0.05, 0.52, "tata_bed_blue")
        # Side safety rail tube along top of flatbed wall
        mb.add_cylinder(-0.68, s * 0.715, 1.34, 0.018, 0.018, 2.34, 8, "white_paint", axis="x")
        for px in (-1.80, -0.68, +0.44):
            mb.add_cylinder(px, s * 0.715, 1.28, 0.016, 0.016, 0.18, 6, "white_paint", axis="z")
        # Rear corner taillight & mudflap
        mb.add_box(-1.87, s * 0.56, 0.54, 0.05, 0.22, 0.09, "taillight_red")
        mb.add_box(-1.40, s * 0.64, 0.26, 0.02, 0.22, 0.28, "rubber_black")
    # Front cargo bulkhead + protective tubular steel headache rack behind cab (up to z = 1.88m)
    mb.add_box(+0.48, 0.0, 1.00, 0.06, 1.46, 0.60, "tata_bed_blue")
    for sy in (-0.68, -0.22, +0.22, +0.68):
        mb.add_cylinder(+0.48, sy, 1.56, 0.018, 0.018, 0.62, 6, "metal_dark", axis="z")
    mb.add_cylinder(+0.48, 0.0, 1.86, 0.020, 0.020, 1.40, 8, "metal_dark", axis="y")
    mb.add_box(-1.86, 0.0, 0.44, 0.08, 1.36, 0.10, "hazard_yellow")  # Rear underrun bumper

    # Hinged `rear_tailgate` movable group (pivots around bottom hinge x=-1.86, z=0.70!)
    hinge = (-1.86, 0.0, 0.70)
    with mb.group("rear_tailgate"):
        mb.add_box(-1.86, 0.0, 0.96, 0.055, 1.44, 0.52, "tata_bed_blue")
        # Crisp reflective red-white tailgate tape + hinge latches
        mb.add_box(-1.895, 0.0, 0.96, 0.012, 1.32, 0.07, "hazard_yellow")
        for sy in (-0.54, +0.54):
            mb.add_box(-1.89, sy, 0.72, 0.04, 0.05, 0.08, "metal_dark")
    mb.add_joint(JointSpec(
        name="rear_tailgate_joint",
        joint_type="revolute",
        parent_link="base_link",
        child_group="rear_tailgate",
        pivot=hinge,
        axis=(0.0, 1.0, 0.0),
        lower=0.0,
        upper=1.80,
        effort=120.0,
        velocity=1.5,
    ))

    cb.add_box(+1.20, 0.0, 1.08, 1.34, 1.48, 1.66, "tata_white")
    cb.add_box(-0.68, 0.0, 0.88, 2.38, 1.48, 1.02, "tata_bed_blue")


# =============================================================================
# 6. CATEGORY 3: ACTORS v5 BUILDERS (7 ASSETS)
# =============================================================================
def build_sleeping_stray_dog(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Curled-up flat sleeping Indian stray dog resting directly on asphalt (0.76x0.48x0.25m)."""
    # C-shaped curled resting spine lying flat on Z=0..0.24m (classic mid-road Indian Indie sleeper!)
    spine_pts = [
        (-0.26, -0.06, 0.105),   # Rear rump
        (-0.14, -0.13, 0.132),   # Mid-back peak (top = 0.132 + 0.115 = 0.247m!)
        (+0.06, -0.10, 0.128),   # Ribcage
        (+0.22, +0.02, 0.110),   # Shoulders curling inward
    ]
    mb.add_tube(spine_pts, [0.095, 0.116, 0.114, 0.096], 12, "fur_indie_tan")
    # Dark brown back saddle patch
    mb.add_sphere(-0.04, -0.11, 0.165, 0.18, 0.095, 0.075, "fur_brown_dark", u_segs=10, v_segs=6, rot=(0.0, 0.0, 0.2))
    # Folded haunch & tucked hind leg resting on Z=0
    mb.add_sphere(-0.22, +0.04, 0.075, 0.13, 0.10, 0.075, "fur_indie_tan", u_segs=10, v_segs=6)
    mb.add_tube([(-0.18, +0.10, 0.055), (-0.02, +0.16, 0.032), (+0.08, +0.15, 0.024)], [0.045, 0.032, 0.024], 8, "fur_indie_tan")
    # Front tucked paws stretched beneath chin
    for py, px_e in ((+0.02, +0.34), (+0.14, +0.30)):
        mb.add_tube([(+0.18, py * 0.6, 0.055), (px_e, py, 0.026)], [0.034, 0.024], 8, "fur_indie_tan")
        mb.add_sphere(px_e + 0.02, py, 0.022, 0.032, 0.024, 0.018, "fur_brown_dark", u_segs=6, v_segs=4)

    # Tucked sleeping head resting peacefully on front paws facing +X/+Y
    head_c = (+0.24, +0.11, 0.092)
    mb.add_sphere(*head_c, 0.082, 0.070, 0.068, "fur_indie_tan", u_segs=10, v_segs=8)
    mb.add_cylinder(head_c[0] + 0.065, head_c[1] + 0.025, 0.065, 0.042, 0.026, 0.095, 8, "fur_brown_dark", axis="x", rz=0.35, ry=0.16)
    mb.add_sphere(head_c[0] + 0.112, head_c[1] + 0.042, 0.058, 0.018, 0.020, 0.015, "rubber_black", u_segs=6, v_segs=4)
    # Floppy resting ears draped on cheeks
    for s in (-1.0, 1.0):
        mb.add_box(head_c[0] - 0.01, head_c[1] + s * 0.065, head_c[2] + 0.01, 0.055, 0.016, 0.065, "fur_brown_dark", rx=s * 0.45, rz=0.30)

    # Curled bushy tail wrapping snugly around the dog's body!
    tail_pts = [
        (-0.30, -0.02, 0.068),
        (-0.36, +0.08, 0.042),
        (-0.28, +0.19, 0.034),
        (-0.10, +0.22, 0.030),
        (+0.06, +0.21, 0.026),
    ]
    mb.add_tube(tail_pts, [0.032, 0.030, 0.026, 0.022, 0.015], 8, "fur_brown_dark")

    cb.add_cylinder(0.0, 0.0, 0.12, 0.36, 0.24, 0.24, 10, "fur_indie_tan", axis="z")


def build_tiny_pet_dog_leash(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Resident walking a tiny 22cm Pomeranian/Pug dog connected by a taut visible leash cord (2.10x0.46x1.65m)."""
    # Adult resident walking at x = -0.82 (height 1.65m)
    hand_pt = _build_human_actor(
        mb, cb, height=1.65, shoulder_w=0.42, skin_mat="skin_indian_3", hair_mat="hair_black",
        top_mat="cloth_kurta", bottom_mat="denim_blue", shoe_mat="white_paint",
        movable_parts=[], offset_x=-0.82, stride=0.13, arm_swing=0.14, leash_hand=True,
    )
    assert hand_pt is not None
    # Retractable leash plastic casing held in right hand
    mb.add_box(hand_pt[0] + 0.04, hand_pt[1], hand_pt[2], 0.11, 0.038, 0.075, "milk_blue")

    # Tiny 22cm fluffy Pomeranian/Pug pet dog walking ahead at x = +0.86 (z = 0..0.22m!)
    dx = +0.86
    # Fluffy plump oval puff body (z = 0.07 .. 0.18m)
    mb.add_sphere(dx, 0.0, 0.120, 0.115, 0.072, 0.062, "fur_cream", u_segs=10, v_segs=8)
    # Fluffy ruff mane + cute round Pomeranian head (top at z = 0.22m!)
    mb.add_sphere(dx + 0.09, 0.0, 0.148, 0.062, 0.060, 0.056, "fur_cream", u_segs=10, v_segs=8)
    head_c = (dx + 0.115, 0.0, 0.175)
    mb.add_sphere(*head_c, 0.048, 0.044, 0.044, "fur_cream", u_segs=10, v_segs=8)
    # Tiny dark snout, button nose, glossy eyes, perky little triangular ears
    mb.add_sphere(head_c[0] + 0.044, 0.0, head_c[2] - 0.010, 0.020, 0.018, 0.015, "fur_indie_tan", u_segs=6, v_segs=4)
    mb.add_sphere(head_c[0] + 0.062, 0.0, head_c[2] - 0.008, 0.009, 0.010, 0.008, "rubber_black", u_segs=6, v_segs=4)
    for s in (-1.0, 1.0):
        mb.add_sphere(head_c[0] + 0.032, s * 0.022, head_c[2] + 0.010, 0.007, 0.007, 0.007, "rubber_black", u_segs=6, v_segs=4)
        mb.add_cylinder(head_c[0] - 0.005, s * 0.028, head_c[2] + 0.042, 0.015, 0.003, 0.030, 6, "fur_indie_tan", axis="z", rx=s * 0.18)
    # 4 tiny short legs resting on Z=0
    for lx, ly in ((dx + 0.06, +0.038), (dx + 0.06, -0.038), (dx - 0.06, +0.038), (dx - 0.06, -0.038)):
        mb.add_cylinder(lx, ly, 0.042, 0.014, 0.017, 0.084, 8, "fur_cream", axis="z")
        mb.add_sphere(lx + 0.006, ly, 0.010, 0.017, 0.014, 0.010, "fur_indie_tan", u_segs=6, v_segs=4)
    # Fluffy curled Pomeranian plume tail over back
    mb.add_tube([(dx - 0.095, 0.0, 0.14), (dx - 0.115, 0.0, 0.20), (dx - 0.06, 0.0, 0.215)], [0.022, 0.026, 0.020], 8, "fur_cream")
    # Bright red pet collar/harness around tiny dog's neck
    collar_pt = (dx + 0.075, 0.0, 0.155)
    mb.add_torus(collar_pt[0], 0.0, collar_pt[2], 0.056, 0.009, 12, 6, "safety_red", axis="z", rot=(0.0, 0.50, 0.0))

    # Taut slightly sagging visible leash cord connecting resident hand to tiny 22cm dog collar!
    start = (hand_pt[0] + 0.09, hand_pt[1], hand_pt[2])
    leash_pts: list[Vec3] = []
    for i in range(13):
        t = i / 12.0
        sag = -0.06 * 4.0 * t * (1.0 - t)
        leash_pts.append((
            start[0] + (collar_pt[0] - start[0]) * t,
            start[1] + (collar_pt[1] - start[1]) * t,
            start[2] + (collar_pt[2] - start[2]) * t + sag,
        ))
    mb.add_tube(leash_pts, 0.0055, 6, "safety_red")

    cb.add_box(dx, 0.0, 0.11, 0.30, 0.16, 0.22, "fur_cream")
    mid = leash_pts[len(leash_pts) // 2]
    cb.add_box(mid[0], mid[1], mid[2], 1.25, 0.04, 0.05, "safety_red", ry=0.45)


def build_cat_on_car_bonnet(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Crouched/poised society cat with arched back, pointed ears & raised `g tail` (0.46x0.22x0.30m)."""
    # Crouched/arched feline torso lofted along X (low coiled shoulders, arched high lumbar spine, tucked haunches)
    segs = 12
    stations = [
        (-0.14, 0.062, 0.058, 0.125),  # Tucked rear rump
        (-0.06, 0.078, 0.066, 0.162),  # Arched poised mid-back!
        (+0.03, 0.068, 0.056, 0.142),  # Narrow rib waist
        (+0.11, 0.066, 0.054, 0.105),  # Lowered ready-to-pounce chest
        (+0.16, 0.044, 0.042, 0.112),  # Neck base
    ]
    rings = [
        [(sx, math.cos(2 * math.pi * i / segs) * ry, cz + math.sin(2 * math.pi * i / segs) * rz) for i in range(segs)]
        for sx, ry, rz, cz in stations
    ]
    mb.add_loft(rings, "fur_cat_ginger", cap_start=True, cap_end=True)
    # Cream chest bib
    mb.add_sphere(+0.13, 0.0, 0.092, 0.045, 0.048, 0.042, "fur_cream", u_segs=8, v_segs=6)

    # Alert poised feline head looking forward/down + sharp pointed triangular ears + bright eyes!
    head_c = (+0.185, 0.0, 0.155)
    mb.add_sphere(*head_c, 0.054, 0.052, 0.048, "fur_cat_ginger", u_segs=10, v_segs=8)
    mb.add_sphere(head_c[0] + 0.045, 0.0, head_c[2] - 0.012, 0.024, 0.026, 0.018, "fur_cream", u_segs=8, v_segs=5)
    mb.add_sphere(head_c[0] + 0.065, 0.0, head_c[2] - 0.008, 0.008, 0.010, 0.007, "rubber_black", u_segs=6, v_segs=4)
    for s in (-1.0, 1.0):
        mb.add_sphere(head_c[0] + 0.040, s * 0.024, head_c[2] + 0.010, 0.009, 0.009, 0.009, "hazard_yellow", u_segs=6, v_segs=4)
        mb.add_sphere(head_c[0] + 0.047, s * 0.024, head_c[2] + 0.010, 0.004, 0.004, 0.006, "rubber_black", u_segs=6, v_segs=4)
        # Sharp upright pointed feline ears!
        mb.add_cylinder(head_c[0] - 0.005, s * 0.032, head_c[2] + 0.052, 0.020, 0.003, 0.046, 6, "fur_cat_ginger", axis="z", rx=s * 0.16)

    # Folded/crouched front & rear paws planted firmly at Z=0
    for s in (-1.0, 1.0):
        # Crouched front legs ready to spring
        mb.add_tube([(+0.10, s * 0.052, 0.105), (+0.07, s * 0.056, 0.052), (+0.14, s * 0.052, 0.016)], [0.022, 0.018, 0.015], 8, "fur_cat_ginger")
        mb.add_sphere(+0.155, s * 0.052, 0.014, 0.025, 0.018, 0.014, "fur_cream", u_segs=6, v_segs=4)
        # Coiled muscular rear haunches & hocks
        mb.add_sphere(-0.09, s * 0.064, 0.090, 0.058, 0.038, 0.054, "fur_cat_ginger", u_segs=8, v_segs=6)
        mb.add_tube([(-0.11, s * 0.062, 0.065), (-0.15, s * 0.062, 0.024), (-0.07, s * 0.058, 0.016)], [0.022, 0.016, 0.014], 8, "fur_cat_ginger")
        mb.add_sphere(-0.055, s * 0.058, 0.014, 0.024, 0.018, 0.014, "fur_cream", u_segs=6, v_segs=4)

    # Raised poised S-curved movable `tail` group reaching z = 0.30m!
    t_root = (-0.14, 0.0, 0.145)
    tail_pts = [
        t_root,
        (-0.20, 0.0, 0.195),
        (-0.21, 0.0, 0.262),
        (-0.18, 0.0, 0.292),
    ]
    with mb.group("tail"):
        mb.add_tube(tail_pts, [0.018, 0.016, 0.014, 0.011], 8, "fur_cat_ginger")
        mb.add_sphere(-0.175, 0.0, 0.295, 0.012, 0.012, 0.012, "fur_cream", u_segs=6, v_segs=4)
    mb.add_joint(JointSpec(
        name="tail_joint",
        joint_type="revolute",
        parent_link="base_link",
        child_group="tail",
        pivot=t_root,
        axis=(0.0, 0.0, 1.0),
        lower=-0.90,
        upper=0.90,
        effort=5.0,
        velocity=4.0,
    ))

    cb.add_box(0.0, 0.0, 0.14, 0.44, 0.20, 0.28, "fur_cat_ginger")


def build_pigeon_flock_ground(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Cluster of 6 realistic grey-white rock pigeons pecking grains on the ground (1.40x1.20x0.24m)."""
    def add_pigeon(px: float, py: float, yaw: float, pecking: bool, pied: bool) -> None:
        pitch = 0.58 if pecking else -0.10
        body_z = 0.105 if pecking else 0.125

        def xfm(pt: Vec3) -> Vec3:
            p = _rot_xyz(pt, 0.0, pitch, yaw)
            return (p[0] + px, p[1] + py, p[2] + body_z)

        # Plump teardrop rock-pigeon torso + folded wings with iconic double black/white wing bars
        bmat = "pigeon_white" if pied else "pigeon_grey"
        mb.add_sphere(*xfm((0.0, 0.0, 0.0)), 0.092, 0.054, 0.056, bmat, u_segs=10, v_segs=6, rot=(0.0, pitch, yaw))
        for s in (-1.0, 1.0):
            mb.add_sphere(*xfm((-0.01, s * 0.042, 0.008)), 0.082, 0.022, 0.044, "pigeon_grey", u_segs=8, v_segs=5, rot=(0.0, pitch, yaw))
            mb.add_box(*xfm((-0.015, s * 0.056, 0.006)), 0.055, 0.008, 0.022, "metal_dark", ry=pitch, rz=yaw)
        # Fan-shaped tail feathers
        mb.add_box(*xfm((-0.115, 0.0, -0.008)), 0.10, 0.058, 0.014, "metal_dark", ry=pitch + 0.14, rz=yaw)
        # Iridescent green-slate neck + small round head + beak
        neck_top = xfm((+0.085, 0.0, +0.055))
        mb.add_tube([xfm((+0.052, 0.0, +0.020)), neck_top], [0.036, 0.026], 8, "pigeon_neck")
        head_c = xfm((+0.100, 0.0, +0.080))
        mb.add_sphere(*head_c, 0.030, 0.026, 0.028, "pigeon_grey", u_segs=8, v_segs=6)
        beak_c = xfm((+0.132, 0.0, +0.074))
        mb.add_cylinder(*beak_c, 0.008, 0.002, 0.026, 6, "beak_orange", axis="x", ry=pitch + 0.20, rz=yaw)
        # Thin coral-orange pigeon legs & toes resting cleanly on Z=0
        for s in (-1.0, 1.0):
            hip = _vadd(_rot_xyz((-0.01, s * 0.024, 0.0), 0.0, 0.0, yaw), (px, py, body_z - 0.03))
            foot = _vadd(_rot_xyz((0.0, s * 0.024, 0.0), 0.0, 0.0, yaw), (px, py, 0.005))
            mb.add_tube([hip, foot], 0.0045, 5, "beak_orange")
            mb.add_box(foot[0], foot[1], 0.005, 0.036, 0.022, 0.008, "beak_orange", rz=yaw)

    # 6 pigeons naturally grouped across 1.40 x 1.20m pecking grains!
    flock = [
        (-0.56, +0.46, -0.52, True,  False),
        (-0.22, -0.48, +0.85, False, True),
        (+0.05, +0.12, +2.65, True,  False),
        (+0.36, -0.22, -2.10, True,  False),
        (+0.56, +0.34, +3.05, False, False),
        (-0.42, -0.05, +0.25, True,  True),
    ]
    for px, py, yaw, pecking, pied in flock:
        add_pigeon(px, py, yaw, pecking, pied)

    # Tiny golden millet/rice grain clusters scattered on floor
    rng = random.Random(505)
    for _ in range(18):
        gx = rng.uniform(-0.45, +0.45)
        gy = rng.uniform(-0.35, +0.35)
        mb.add_sphere(gx, gy, 0.006, 0.012, 0.009, 0.006, "dry_leaf_gold", u_segs=5, v_segs=3)

    cb.add_box(0.0, 0.0, 0.12, 1.38, 1.18, 0.24, "pigeon_grey")


def build_kid_chasing_football(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Mid-stride running child (`g leg_l`, `g leg_r`) leaning forward chasing a black-and-white football 0.9m ahead (1.55x0.46x1.18m)."""
    # Build energetic running child at x = -0.48 (height ~1.18m) with wide running stride & named `leg_l`/`leg_r`!
    _build_human_actor(
        mb, cb, height=1.18, shoulder_w=0.38, skin_mat="skin_indian_1", hair_mat="hair_black",
        top_mat="safety_orange", bottom_mat="cloth_navy", shoe_mat="white_paint",
        movable_parts=["leg_l", "leg_r"], offset_x=-0.48, stride=0.20, arm_swing=0.22,
        head_ratio=0.16,
    )
    # Classic 3D black-and-white paneled Telstar football 0.92m ahead at x = +0.58 (z = 0.0..0.22m!)
    ball_r = 0.112
    _add_soccer_ball(mb, +0.58, 0.02, ball_r, ball_r)
    cb.add_sphere(+0.58, 0.02, ball_r, ball_r, ball_r, ball_r, "white_paint", u_segs=8, v_segs=6)


def build_resident_wheelchair(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Seated resident + tubular steel wheelchair with large spoked rear wheels, small front casters & protruding footrests (1.08x0.68x1.32m)."""
    # 2 large spoked rear drive wheels (r = 0.30m) + outer chrome hand push-rim rings (y = ±0.32m -> width 0.68m!)
    for s in (-1.0, 1.0):
        wy = s * 0.305
        _add_spoked_bike_wheel(mb, -0.18, wy, 0.30, 0.30, tire_r=0.022, spokes=10, mat_tire="rubber_black", mat_rim="chrome", mat_spoke="steel_brushed")
        mb.add_torus(-0.18, wy + s * 0.024, 0.30, 0.255, 0.010, 16, 6, "chrome", axis="y")
        # Small swivel front caster wheels (r = 0.09m) at x = +0.26, y = ±0.24
        mb.add_wheel(+0.26, s * 0.24, 0.09, 0.09, 0.032, "rubber_black", "plastic_grey", "metal_dark", spokes=4)
        mb.add_cylinder(+0.26, s * 0.24, 0.22, 0.016, 0.016, 0.24, 8, "chrome", axis="z")

    # Tubular chrome wheelchair frame, X-brace under seat, armrests & rear push handles
    for s in (-1.0, 1.0):
        sy = s * 0.245
        # Main side frame loop
        mb.add_tube([
            (-0.34, sy, 0.94), (-0.28, sy, 0.94), (-0.28, sy, 0.48),
            (+0.26, sy, 0.48), (+0.26, sy, 0.22), (-0.22, sy, 0.22), (-0.22, sy, 0.48),
        ], 0.014, 8, "chrome")
        # Rear push-handle rubber grip
        mb.add_cylinder(-0.37, sy, 0.94, 0.018, 0.018, 0.11, 8, "rubber_black", axis="x")
        # Padded side armrests + side clothing guard panel
        mb.add_box(-0.02, sy, 0.72, 0.42, 0.055, 0.04, "rubber_black")
        mb.add_tube([(-0.24, sy, 0.71), (-0.24, sy, 0.48)], 0.012, 6, "chrome")
        mb.add_tube([(+0.18, sy, 0.71), (+0.18, sy, 0.48)], 0.012, 6, "chrome")
        # Protruding front tubular footrest hanger bars + angled black footplates sticking forward to x = +0.54m!
        mb.add_tube([(+0.26, sy, 0.48), (+0.38, sy, 0.14)], 0.012, 6, "chrome")
        mb.add_box(+0.45, s * 0.14, 0.115, 0.18, 0.17, 0.022, "plastic_dark", ry=0.14)

    # Under-seat steel X-crossbrace
    mb.add_tube([(-0.14, -0.23, 0.22), (-0.14, +0.23, 0.46)], 0.012, 6, "metal_dark")
    mb.add_tube([(-0.14, +0.23, 0.22), (-0.14, -0.23, 0.46)], 0.012, 6, "metal_dark")
    # Padded blue sling seat & backrest
    mb.add_box(-0.02, 0.0, 0.49, 0.46, 0.46, 0.06, "wheelchair_blue")
    mb.add_box(-0.26, 0.0, 0.74, 0.06, 0.46, 0.48, "wheelchair_blue", ry=0.08)

    # --- Seated Adult Resident sitting naturally in wheelchair (head top at z = 1.32m!) ---
    # Pelvis & torso leaning comfortably against backrest
    mb.add_sphere(-0.10, 0.0, 0.58, 0.13, 0.18, 0.09, "trouser_khaki", u_segs=10, v_segs=6)
    torso_rings = [
        [(-0.12 + math.cos(2 * math.pi * i / 12) * 0.11, math.sin(2 * math.pi * i / 12) * 0.16, 0.58) for i in range(12)],
        [(-0.14 + math.cos(2 * math.pi * i / 12) * 0.12, math.sin(2 * math.pi * i / 12) * 0.18, 0.84) for i in range(12)],
        [(-0.16 + math.cos(2 * math.pi * i / 12) * 0.11, math.sin(2 * math.pi * i / 12) * 0.19, 1.03) for i in range(12)],
    ]
    mb.add_loft(torso_rings, "cloth_kurta", cap_start=True, cap_end=True)
    # Neck, sculpted head (z = 1.21 -> top = 1.32m!), grey hair, nose facing +X
    mb.add_cylinder(-0.15, 0.0, 1.08, 0.045, 0.042, 0.08, 8, "skin_indian_1", axis="z")
    mb.add_sphere(-0.14, 0.0, 1.21, 0.102, 0.088, 0.108, "skin_indian_1", u_segs=12, v_segs=8)
    mb.add_sphere(-0.16, 0.0, 1.24, 0.104, 0.092, 0.092, "hair_grey", u_segs=10, v_segs=8)
    mb.add_sphere(-0.04, 0.0, 1.20, 0.022, 0.014, 0.018, "skin_indian_1", u_segs=6, v_segs=4)
    # Seated thighs -> bent knees -> calves -> shoes resting directly on the protruding footplates!
    for s in (-1.0, 1.0):
        hip = (-0.08, s * 0.11, 0.58)
        knee = (+0.26, s * 0.12, 0.55)
        ankle = (+0.38, s * 0.13, 0.18)
        mb.add_tube([hip, knee, ankle], [0.072, 0.058, 0.044], 8, "trouser_khaki")
        mb.add_box(+0.44, s * 0.13, 0.155, 0.19, 0.085, 0.06, "wood_dark", ry=0.14)
        # Arms resting on armrests with hands near push-rims
        sh = (-0.15, s * 0.21, 1.00)
        el = (-0.10, s * 0.24, 0.76)
        hd = (+0.12, s * 0.25, 0.74)
        mb.add_tube([sh, el, hd], [0.046, 0.040, 0.032], 8, "cloth_kurta")
        mb.add_sphere(*hd, 0.036, 0.030, 0.032, "skin_indian_1", u_segs=8, v_segs=6)

    cb.add_box(0.0, 0.0, 0.66, 1.06, 0.68, 1.32, "wheelchair_blue")


def build_parent_baby_pram(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Walking parent pushing a 4-wheeled hooded baby stroller sticking forward (1.35x0.58x1.66m)."""
    # Walking parent at x = -0.44 (height 1.66m) with single clean pair of arms gripping stroller handle!
    px = -0.44
    H = 1.66
    def er(z: float, rx: float, ry: float, cx: float = px, segs: int = 12) -> list[Vec3]:
        return [(cx + math.cos(2 * math.pi * i / segs) * rx, math.sin(2 * math.pi * i / segs) * ry, z) for i in range(segs)]
    mb.add_loft([
        er(0.82, 0.11, 0.16, px),
        er(0.98, 0.095, 0.14, px + 0.01),
        er(1.26, 0.12, 0.18, px + 0.02),
        er(1.37, 0.10, 0.16, px + 0.03),
        er(1.40, 0.05, 0.05, px + 0.03),
    ], "cloth_teal", cap_start=True, cap_end=True)
    # Neck, sculpted head (top = 1.66m!), hair bun, nose pointing +X
    hx = px + 0.03
    mb.add_cylinder(hx, 0.0, 1.43, 0.042, 0.038, 0.08, 10, "skin_indian_1", axis="z")
    mb.add_sphere(hx, 0.0, 1.555, 0.096, 0.084, 0.105, "skin_indian_1", u_segs=12, v_segs=8)
    mb.add_sphere(hx - 0.015, 0.0, 1.58, 0.098, 0.088, 0.094, "hair_black", u_segs=10, v_segs=8)
    mb.add_sphere(hx - 0.10, 0.0, 1.54, 0.044, 0.046, 0.044, "hair_black", u_segs=8, v_segs=6)
    mb.add_sphere(hx + 0.092, 0.0, 1.545, 0.020, 0.014, 0.016, "skin_indian_1", u_segs=6, v_segs=4)
    # Mid-stride walking legs & shoes resting cleanly on Z=0
    for side_y, step in ((+0.10, +0.12), (-0.10, -0.12)):
        mb.add_tube([(px, side_y, 0.84), (px + step * 0.55, side_y, 0.45), (px + step, side_y, 0.08)], [0.068, 0.054, 0.042], 10, "denim_blue")
        mb.add_box(px + step + 0.04, side_y, 0.038, 0.22, 0.092, 0.076, "white_paint")
    # Single clean pair of pushing arms extending smoothly from shoulders to stroller push handlebar!
    for s in (-1.0, 1.0):
        sh = (hx, s * 0.18, 1.34)
        el = (hx + 0.14, s * 0.20, 1.09)
        hd = (-0.10, s * 0.21, 0.99)
        mb.add_sphere(*sh, 0.050, 0.050, 0.050, "cloth_teal", u_segs=8, v_segs=6)
        mb.add_tube([sh, el], [0.046, 0.038], 8, "cloth_teal")
        mb.add_tube([el, hd], [0.036, 0.028], 8, "skin_indian_1")
        mb.add_sphere(*hd, 0.034, 0.030, 0.032, "skin_indian_1", u_segs=8, v_segs=6)
    cb.add_cylinder(px, 0.0, H * 0.5, 0.20, 0.19, H, 10, "cloth_teal", axis="z")

    # --- 4-Wheeled Hooded Baby Stroller / Pram ahead of parent (x = -0.12 .. +0.68, width = 0.56m!) ---
    for wx in (+0.02, +0.58):
        for sy in (-0.25, +0.25):
            mb.add_wheel(wx, sy, 0.085, 0.085, 0.036, "rubber_black", "white_paint", "metal_dark", spokes=4)
            mb.add_cylinder(wx, sy, 0.16, 0.012, 0.012, 0.14, 6, "aluminum", axis="z")

    # Lightweight aluminum scissor chassis frame & foam-wrapped push handlebar!
    for s in (-1.0, 1.0):
        sy = s * 0.25
        mb.add_tube([(+0.02, sy, 0.16), (+0.58, sy, 0.16)], 0.013, 6, "aluminum")
        mb.add_tube([(+0.58, sy, 0.16), (+0.26, sy, 0.62), (-0.10, sy, 0.99)], 0.015, 8, "aluminum")
        mb.add_tube([(+0.02, sy, 0.16), (+0.34, sy, 0.60)], 0.013, 6, "aluminum")
    mb.add_cylinder(-0.10, 0.0, 0.99, 0.019, 0.019, 0.52, 8, "rubber_black", axis="y")

    # Under-seat mesh shopping basket
    mb.add_box(+0.30, 0.0, 0.25, 0.44, 0.40, 0.14, "plastic_dark")

    # Padded navy baby seat/bassinet tub + safety bumper bar + sleeping baby peek!
    mb.add_box(+0.32, 0.0, 0.56, 0.58, 0.44, 0.22, "pram_navy")
    mb.add_box(+0.06, 0.0, 0.72, 0.10, 0.44, 0.34, "pram_navy", ry=-0.22)
    mb.add_box(+0.56, 0.0, 0.52, 0.16, 0.42, 0.08, "pram_navy", ry=0.35)  # Footrest
    mb.add_tube([(+0.46, -0.22, 0.66), (+0.52, -0.20, 0.74), (+0.52, +0.20, 0.74), (+0.46, +0.22, 0.66)], 0.014, 6, "rubber_black")
    # Cute baby wrapped in pastel yellow blanket inside stroller
    mb.add_sphere(+0.28, 0.0, 0.66, 0.16, 0.12, 0.09, "cloth_yellow", u_segs=8, v_segs=6)
    mb.add_sphere(+0.18, 0.0, 0.74, 0.072, 0.068, 0.072, "skin_indian_3", u_segs=8, v_segs=6)

    # Iconic Arched Multi-Rib Retractable Sun Canopy Hood (reaching z = 1.08m!)
    hood_rings = []
    for ang_deg in (0, 30, 62, 95):
        a = math.radians(ang_deg)
        r_h = 0.34
        cx_h, cz_h = +0.22, 0.66
        hx = cx_h + math.cos(a) * r_h * 0.85
        hz = cz_h + math.sin(a) * r_h
        hood_rings.append([
            (hx, -0.23, cz_h), (hx, -0.22, hz * 0.96), (hx, 0.0, hz + 0.04),
            (hx, +0.22, hz * 0.96), (hx, +0.23, cz_h),
        ])
    mb.add_loft(hood_rings, "pram_navy", cap_start=False, cap_end=False)
    mb.add_box(+0.48, 0.0, 0.96, 0.12, 0.44, 0.03, "cloth_sky", ry=0.40)  # Sun visor lip

    cb.add_box(+0.28, 0.0, 0.54, 0.82, 0.56, 1.08, "pram_navy")


# =============================================================================
# 7. CATEGORY 4: PROPS CORRIDOR v5 BUILDERS (8 ASSETS)
# =============================================================================
def build_detailed_shoes_chappals_mix(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Distinct pairs of blue rubber Hawaii chappals, lime Crocs clogs, brown leather sandals & white sports sneakers scattered realistically (0.78x0.52x0.13m)."""
    def sole_poly(scale_l: float = 1.0, scale_w: float = 1.0) -> list[Vec2]:
        return [
            (-0.125 * scale_l, -0.034 * scale_w), (-0.04 * scale_l, -0.044 * scale_w),
            (+0.07 * scale_l, -0.048 * scale_w), (+0.125 * scale_l, -0.024 * scale_w),
            (+0.130 * scale_l, +0.016 * scale_w), (+0.08 * scale_l, +0.048 * scale_w),
            (-0.04 * scale_l, +0.042 * scale_w), (-0.125 * scale_l, +0.030 * scale_w),
        ]

    # 1. Pair of iconic Blue & White Rubber Hawaii Chappals (left front)
    for cx, cy, yaw in ((-0.26, +0.16, +0.24), (-0.24, +0.04, +0.08)):
        mb.add_prism(sole_poly(), 0.0, 0.008, "hawaii_blue", axis="z", offset=(cx, cy, 0.0), rot=(0.0, 0.0, yaw))
        mb.add_prism(sole_poly(), 0.008, 0.018, "white_paint", axis="z", offset=(cx, cy, 0.0), rot=(0.0, 0.0, yaw))
        for s in (-1.0, 1.0):
            p0 = _vadd(_rot_xyz((+0.078, 0.0, 0.018), 0.0, 0.0, yaw), (cx, cy, 0.0))
            p1 = _vadd(_rot_xyz((+0.052, s * 0.018, 0.068), 0.0, 0.0, yaw), (cx, cy, 0.0))
            p2 = _vadd(_rot_xyz((-0.022, s * 0.044, 0.018), 0.0, 0.0, yaw), (cx, cy, 0.0))
            mb.add_tube([p0, p1, p2], 0.008, 6, "hawaii_blue")

    # 2. Pair of Chunky Lime Crocs Clogs with raised heel strap (front right)
    for cx, cy, yaw in ((+0.22, +0.17, -0.35), (+0.26, +0.04, -0.18)):
        mb.add_prism(sole_poly(0.96, 1.12), 0.0, 0.026, "crocs_lime", axis="z", offset=(cx, cy, 0.0), rot=(0.0, 0.0, yaw))
        # Chunky rounded Crocs toe dome + ventilation dots
        dome_c = _vadd(_rot_xyz((+0.042, 0.0, 0.044), 0.0, 0.0, yaw), (cx, cy, 0.0))
        mb.add_sphere(*dome_c, 0.082, 0.052, 0.036, "crocs_lime", u_segs=8, v_segs=5, rot=(0.0, 0.0, yaw))
        # Raised Crocs heel sport strap
        s0 = _vadd(_rot_xyz((-0.015, -0.052, 0.040), 0.0, 0.0, yaw), (cx, cy, 0.0))
        s1 = _vadd(_rot_xyz((-0.115, -0.036, 0.064), 0.0, 0.0, yaw), (cx, cy, 0.0))
        s2 = _vadd(_rot_xyz((-0.115, +0.036, 0.064), 0.0, 0.0, yaw), (cx, cy, 0.0))
        s3 = _vadd(_rot_xyz((-0.015, +0.052, 0.040), 0.0, 0.0, yaw), (cx, cy, 0.0))
        mb.add_tube([s0, s1, s2, s3], 0.009, 6, "crocs_lime")

    # 3. Pair of Brown Indian Leather Sandals with criss-cross straps (rear left)
    for cx, cy, yaw in ((-0.22, -0.17, +0.62), (-0.06, -0.18, +0.42)):
        mb.add_prism(sole_poly(1.02, 0.98), 0.0, 0.018, "wood_dark", axis="z", offset=(cx, cy, 0.0), rot=(0.0, 0.0, yaw))
        for x_off in (+0.055, -0.005):
            q0 = _vadd(_rot_xyz((x_off, -0.045, 0.016), 0.0, 0.0, yaw), (cx, cy, 0.0))
            q1 = _vadd(_rot_xyz((x_off + 0.01, -0.020, 0.065), 0.0, 0.0, yaw), (cx, cy, 0.0))
            q2 = _vadd(_rot_xyz((x_off + 0.01, +0.020, 0.065), 0.0, 0.0, yaw), (cx, cy, 0.0))
            q3 = _vadd(_rot_xyz((x_off, +0.045, 0.016), 0.0, 0.0, yaw), (cx, cy, 0.0))
            mb.add_tube([q0, q1, q2, q3], 0.012, 6, "leather_brown")

    # 4. Pair of Sculpted White Sports Sneakers with navy stripe & tall ankle collar reaching z=0.13m (rear right)
    for cx, cy, yaw in ((+0.14, -0.14, -0.58), (+0.28, -0.16, -0.78)):
        mb.add_prism(sole_poly(1.06, 1.06), 0.0, 0.028, "white_paint", axis="z", offset=(cx, cy, 0.0), rot=(0.0, 0.0, yaw))
        # Heel counter & ankle collar (reaches z = 0.128m!)
        mb.add_box(*_vadd(_rot_xyz((-0.055, 0.0, 0.075), 0.0, 0.0, yaw), (cx, cy, 0.0)), 0.14, 0.092, 0.096, "white_paint", rz=yaw)
        # Sculpted toe box + navy athletic accent stripe + tongue
        mb.add_sphere(*_vadd(_rot_xyz((+0.052, 0.0, 0.048), 0.0, 0.0, yaw), (cx, cy, 0.0)), 0.082, 0.048, 0.036, "white_paint", u_segs=8, v_segs=5, rot=(0.0, 0.0, yaw))
        mb.add_box(*_vadd(_rot_xyz((+0.015, 0.0, 0.096), 0.0, 0.0, yaw), (cx, cy, 0.0)), 0.06, 0.062, 0.056, "cloth_navy", rz=yaw)
        for s in (-1.0, 1.0):
            mb.add_box(*_vadd(_rot_xyz((-0.01, s * 0.048, 0.064), 0.0, 0.0, yaw), (cx, cy, 0.0)), 0.11, 0.006, 0.022, "cloth_navy", rz=yaw)

    cb.add_box(0.0, 0.0, 0.065, 0.78, 0.52, 0.13, "white_paint")


def build_bisleri_water_can_stack(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """3 iconic translucent blue 20L Bisleri drinking water cans (2 on floor + 1 stacked, blue caps & neck ribs) (0.62x0.34x0.98m)."""
    def add_20l_can(cx: float, cy: float, z0: float) -> None:
        # Authentic lathe-lofted 20L polycarbonate water jar (height = 0.49m, diameter = 0.285m)
        profile = [
            (0.000, 0.134), (0.020, 0.144),
            (0.085, 0.144), (0.098, 0.134), (0.112, 0.144),  # Lower structural waist rib
            (0.185, 0.144), (0.198, 0.134), (0.212, 0.144),  # Mid waist rib
            (0.285, 0.144), (0.298, 0.134), (0.312, 0.144),  # Upper waist rib
            (0.355, 0.136), (0.395, 0.098), (0.425, 0.046),  # Tapered shoulder
            (0.460, 0.036),                                  # Bottle neck
        ]
        segs = 16
        rings = [
            [(cx + math.cos(2 * math.pi * i / segs) * r, cy + math.sin(2 * math.pi * i / segs) * r, z0 + dz) for i in range(segs)]
            for dz, r in profile
        ]
        mb.add_loft(rings, "bisleri_blue", cap_start=True, cap_end=True)
        # Iconic deep-blue tamper-evident screw cap + neck collar ring (reaching z0 + 0.49m!)
        mb.add_cylinder(cx, cy, z0 + 0.474, 0.040, 0.038, 0.032, 14, "bisleri_cap", axis="z")
        mb.add_cylinder(cx, cy, z0 + 0.452, 0.044, 0.044, 0.012, 14, "white_paint", axis="z")
        # Wraparound crisp Bisleri green-white brand label strip around middle cylinder
        mb.add_cylinder(cx, cy, z0 + 0.248, 0.146, 0.146, 0.056, 16, "white_paint", axis="z", caps=False)
        mb.add_cylinder(cx, cy, z0 + 0.248, 0.1475, 0.1475, 0.022, 16, "bin_green", axis="z", caps=False)
        # Molded side carry handle arch
        mb.add_tube([(cx + 0.142, cy, z0 + 0.22), (cx + 0.168, cy, z0 + 0.25), (cx + 0.168, cy, z0 + 0.31), (cx + 0.142, cy, z0 + 0.34)], 0.012, 6, "bisleri_blue")

    # 2 cans side-by-side on corridor floor + 1 can stacked neatly on top (height = 0.98m exact!)
    add_20l_can(-0.155, -0.01, 0.0)
    add_20l_can(+0.155, +0.01, 0.0)
    add_20l_can(-0.02, 0.0, 0.49)

    cb.add_box(0.0, 0.0, 0.245, 0.62, 0.32, 0.49, "bisleri_blue")
    cb.add_cylinder(-0.02, 0.0, 0.735, 0.15, 0.15, 0.49, 10, "bisleri_blue", axis="z")


def build_flat_door_dustbins_pair(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Green wet-waste & blue dry-waste plastic flat-door dustbins pair with hinged `g bin_lid` (0.62x0.32x0.42m)."""
    def bin_body(cx: float, mat: str, badge_col: str) -> None:
        # Tapered rounded rectangular HDPE household pedal dustbin (z = 0..0.36m)
        def rring(z: float, hx: float, hy: float) -> list[Vec3]:
            b = 0.025
            return [
                (cx - hx + b, -hy, z), (cx + hx - b, -hy, z), (cx + hx, -hy + b, z), (cx + hx, +hy - b, z),
                (cx + hx - b, +hy, z), (cx - hx + b, +hy, z), (cx - hx, +hy - b, z), (cx - hx, -hy + b, z),
            ]
        mb.add_loft([rring(0.0, 0.115, 0.115), rring(0.34, 0.138, 0.140), rring(0.36, 0.146, 0.148)], mat, cap_start=True, cap_end=True, smooth=False)
        # Front foot pedal at +Y
        mb.add_box(cx, +0.145, 0.022, 0.085, 0.045, 0.024, "plastic_dark")
        # Front waste-segregation emblem square
        mb.add_box(cx, +0.135, 0.20, 0.10, 0.010, 0.10, badge_col, rx=-0.06)

    # Left: Green Wet-Waste Bin with closed domed lid (z = 0.36 .. 0.42m)
    bin_body(-0.158, "bin_green", "white_paint")
    mb.add_box(-0.158, 0.0, 0.376, 0.30, 0.30, 0.028, "bin_green")
    mb.add_box(-0.158, 0.0, 0.405, 0.25, 0.25, 0.030, "bin_green")

    # Right: Blue Dry-Waste Bin with hinged movable `bin_lid`!
    bin_body(+0.158, "milk_blue", "white_paint")
    hinge = (+0.158, -0.145, 0.365)
    with mb.group("bin_lid"):
        mb.add_box(+0.158, 0.0, 0.376, 0.30, 0.30, 0.028, "milk_blue")
        mb.add_box(+0.158, 0.0, 0.405, 0.25, 0.25, 0.030, "milk_blue")
        mb.add_box(+0.158, +0.138, 0.382, 0.09, 0.025, 0.018, "plastic_dark")  # Lid lift tab
    mb.add_joint(JointSpec(
        name="bin_lid_joint",
        joint_type="revolute",
        parent_link="base_link",
        child_group="bin_lid",
        pivot=hinge,
        axis=(1.0, 0.0, 0.0),
        lower=0.0,
        upper=1.45,
        effort=10.0,
        velocity=3.0,
    ))

    cb.add_box(0.0, 0.0, 0.21, 0.62, 0.32, 0.42, "bin_green")


def build_overflowing_trash_bags(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """3 glossy black tied LDPE garbage sacks leaning together organically (0.68x0.54x0.52m)."""
    def add_trash_sack(cx: float, cy: float, rx_b: float, ry_b: float, h: float, seed: int, tilt_x: float, tilt_y: float) -> None:
        segs = 14
        levels = [
            (0.00, 0.68), (0.08, 0.96), (0.24, 1.04), (0.48, 0.98),
            (0.72, 0.78), (0.86, 0.24), (0.94, 0.36), (1.00, 0.16),
        ]
        rings = []
        for li, (tz, r_fac) in enumerate(levels):
            ring = []
            for si in range(segs):
                a = 2.0 * math.pi * si / segs
                # Lumpy organic creases & bulges simulating stuffed household trash!
                lump = 1.0 + 0.12 * math.sin(3 * a + seed * 1.3 + li * 0.7) + 0.07 * math.cos(5 * a - seed)
                if li >= 5:
                    lump = 1.0 + 0.24 * math.cos(2 * a + seed)  # Pinched knot / rabbit-ear flaps!
                px = math.cos(a) * rx_b * r_fac * lump
                py = math.sin(a) * ry_b * r_fac * lump
                pz = tz * h
                p = _rot_xyz((px, py, pz), tilt_x, tilt_y, 0.0)
                ring.append((cx + p[0], cy + p[1], max(0.0, p[2])))
            rings.append(ring)
        mb.add_loft(rings, "trash_black_gloss", cap_start=True, cap_end=True)
        # Tied plastic ribbon collar around cinched neck
        neck_p = _rot_xyz((0.0, 0.0, h * 0.85), tilt_x, tilt_y, 0.0)
        mb.add_torus(cx + neck_p[0], cy + neck_p[1], neck_p[2], rx_b * 0.26, 0.012, 10, 5, "safety_red", axis="z")

    # 3 plump leaning garbage sacks clustered tightly
    add_trash_sack(-0.15, -0.06, 0.19, 0.18, 0.52, 1, +0.06, +0.08)
    add_trash_sack(+0.16, -0.08, 0.18, 0.17, 0.45, 2, -0.08, -0.10)
    add_trash_sack(+0.02, +0.13, 0.17, 0.15, 0.41, 3, +0.10, -0.04)
    # Small crumpled milk carton/cardboard corner peeking out beside sacks for corridor realism
    mb.add_box(+0.24, +0.14, 0.045, 0.16, 0.12, 0.08, "cardboard", rz=0.45, ry=0.18)

    cb.add_box(0.0, 0.0, 0.25, 0.66, 0.52, 0.50, "trash_black_gloss")


def build_cloth_drying_stand_rack(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Foldable stainless-steel X-frame clothes drying rack with colorful draped towel & shirt (1.32x0.58x1.06m)."""
    L, W, H = 1.32, 0.58, 1.06
    hy = W * 0.5 - 0.025  # ±0.265m

    # Twin X-frame stainless steel scissor legs at y = ±hy + bottom stabilizer crossbars & plastic feet
    for s in (-1.0, 1.0):
        sy = s * hy
        mb.add_tube([(-0.34, sy, 0.02), (+0.34, sy, 0.86)], 0.011, 6, "chrome")
        mb.add_tube([(+0.34, sy, 0.02), (-0.34, sy, 0.86)], 0.011, 6, "chrome")
        # Plastic end caps touching Z=0
        for lx in (-0.34, +0.34):
            mb.add_cylinder(lx, sy, 0.014, 0.018, 0.018, 0.028, 8, "plastic_dark", axis="z")
        # Center main horizontal drying frame rail (x = -0.36 .. +0.36, z = 0.86m)
        mb.add_tube([(-0.36, sy, 0.86), (+0.36, sy, 0.86)], 0.011, 6, "chrome")
        # Raised hinged left & right foldable wings reaching x = ±0.66m, z = 1.05m!
        mb.add_tube([(-0.36, sy, 0.86), (-0.66, sy, 1.04)], 0.010, 6, "chrome")
        mb.add_tube([(+0.36, sy, 0.86), (+0.66, sy, 1.04)], 0.010, 6, "chrome")
        # Wing support struts
        mb.add_tube([(-0.18, sy, 0.64), (-0.50, sy, 0.94)], 0.008, 5, "steel_brushed")
        mb.add_tube([(+0.18, sy, 0.64), (+0.50, sy, 0.94)], 0.008, 5, "steel_brushed")

    # Bottom cross-bars connecting left & right X-frames
    for lx in (-0.34, +0.34):
        mb.add_cylinder(lx, 0.0, 0.04, 0.011, 0.011, hy * 2.0, 6, "chrome", axis="y")
    mb.add_cylinder(0.0, 0.0, 0.44, 0.010, 0.010, hy * 2.0, 6, "plastic_dark", axis="y")  # Center X-pivot axle

    # 10 parallel thin stainless-steel drying rods across center & both wings (`thin_steel_rods`)
    rod_coords = [
        (-0.65, 1.04), (-0.52, 0.96), (-0.39, 0.88),
        (-0.24, 0.86), (-0.08, 0.86), (+0.08, 0.86), (+0.24, 0.86),
        (+0.39, 0.88), (+0.52, 0.96), (+0.65, 1.04),
    ]
    for rx, rz in rod_coords:
        mb.add_cylinder(rx, 0.0, rz, 0.005, 0.005, hy * 2.0, 6, "chrome", axis="y")

    # Colorful draped fabrics hanging naturally over rods!
    # 1. Coral-orange bath towel draped over center-left rods (hanging down to z = 0.34m)
    towel_poly = [(-0.26, 0.34), (-0.23, 0.34), (-0.23, 0.865), (-0.07, 0.865), (-0.07, 0.38), (-0.04, 0.38), (-0.04, 0.89), (-0.26, 0.89)]
    mb.add_prism(towel_poly, -0.22, +0.20, "towel_coral", axis="y")
    # 2. Mint cotton shirt/kurta draped over right wing (hanging down to z = 0.44m)
    shirt_poly = [(+0.36, 0.44), (+0.39, 0.44), (+0.39, 0.90), (+0.54, 0.98), (+0.54, 0.50), (+0.57, 0.50), (+0.57, 1.00), (+0.36, 0.92)]
    mb.add_prism(shirt_poly, -0.20, +0.22, "shirt_mint", axis="y")
    # 3. Yellow hand towel draped on left wing tip
    ytowel_poly = [(-0.62, 0.62), (-0.59, 0.62), (-0.59, 0.99), (-0.49, 0.95), (-0.49, 0.66), (-0.46, 0.66), (-0.46, 0.97), (-0.62, 1.02)]
    mb.add_prism(ytowel_poly, -0.14, +0.16, "cloth_yellow", axis="y")

    cb.add_box(0.0, 0.0, 0.52, L, W, 1.04, "steel_brushed")


def build_wet_open_umbrella(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Open 8-rib domed navy/patterned monsoon umbrella resting sideways on corridor tiles (0.96x0.96x0.62m)."""
    # Build umbrella dome centered along local Z axis, then tilt ~58 deg so canopy rim & crook handle rest on Z=0!
    local_mb = MeshBuilder("umbrella_local")
    R = 0.48
    n_ribs = 8
    # 8 scalloped alternating navy & sky-blue canopy gores (4 elevation rings from ferrule tip down to rim)
    profile = [(0.00, 0.34), (0.16, 0.31), (0.34, 0.22), (0.48, 0.04)]
    for gi in range(n_ribs):
        a0 = gi * (2.0 * math.pi / n_ribs)
        a1 = (gi + 1) * (2.0 * math.pi / n_ribs)
        mat = "umbrella_navy" if gi % 2 == 0 else "umbrella_stripe"
        for ri in range(len(profile) - 1):
            r0, z0 = profile[ri]
            r1, z1 = profile[ri + 1]
            p00 = (math.cos(a0) * r0, math.sin(a0) * r0, z0)
            p01 = (math.cos(a1) * r0, math.sin(a1) * r0, z0)
            p11 = (math.cos(a1) * r1, math.sin(a1) * r1, z1)
            p10 = (math.cos(a0) * r1, math.sin(a0) * r1, z1)
            # Outer & inner glossy wet canopy surfaces
            local_mb.add_quad(mat, p00, p01, p11, p10)
            local_mb.add_quad(mat, p01, p00, p10, p11)
        # Exposed steel rib & inner stretcher wireframe
        rib_pts = [(math.cos(a0) * r, math.sin(a0) * r, z - 0.008) for r, z in profile]
        local_mb.add_tube(rib_pts, 0.005, 4, "chrome")
        local_mb.add_tube([(0.0, 0.0, 0.08), (math.cos(a0) * 0.26, math.sin(a0) * 0.26, 0.24)], 0.004, 4, "chrome")

    # Center metal shaft + metallic ferrule tip + classic curved wooden J-crook handle!
    local_mb.add_cylinder(0.0, 0.0, 0.02, 0.009, 0.009, 0.72, 8, "chrome", axis="z")
    local_mb.add_cylinder(0.0, 0.0, 0.39, 0.012, 0.004, 0.09, 8, "metal_dark", axis="z")  # Top ferrule spike
    # J-shaped crook wooden handle
    crook_pts = [
        (0.0, 0.0, -0.34), (0.0, 0.0, -0.42),
        (0.035, 0.0, -0.465), (0.085, 0.0, -0.465), (0.11, 0.0, -0.42),
    ]
    local_mb.add_tube(crook_pts, 0.015, 8, "wood_dark")

    # Tilt umbrella sideways (~31 deg pitch) so open canopy rim & handle rest on corridor floor cleanly (~0.96x0.96x0.62m)!
    tilt_y = 0.54
    v_off = len(mb.verts)
    t_off = len(mb.uvs)
    n_off = len(mb.norms)
    for v in local_mb.verts:
        mb.verts.append(_rot_xyz(v, 0.0, tilt_y, 0.0))
    for uv in local_mb.uvs:
        mb.uvs.append(uv)
    for n in local_mb.norms:
        mb.norms.append(_rot_xyz(n, 0.0, tilt_y, 0.0))
    for gname, tris in local_mb.groups.items():
        mb.groups.setdefault(gname, [])
        for mat, a, b, c in tris:
            mb.groups[gname].append((
                mat,
                (a[0] + v_off, a[1] + t_off, a[2] + n_off),
                (b[0] + v_off, b[1] + t_off, b[2] + n_off),
                (c[0] + v_off, c[1] + t_off, c[2] + n_off),
            ))

    bmin, bmax = mb.bounds()
    cb.add_box(
        0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]), 0.5 * (bmin[2] + bmax[2]),
        bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2], "umbrella_navy",
    )


def build_renovation_ladder_paint(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Open aluminium A-frame painter's ladder + 2 white paint buckets + roller tray (1.15x0.68x1.85m)."""
    # Open aluminium A-frame ladder positioned on left half (x = -0.56 .. +0.20, height = 1.85m!)
    lx_c = -0.18
    for s in (-1.0, 1.0):
        # Tapered A-frame width: wider at base (±0.30m) narrowing to ±0.21m at top tool cap!
        y_bot = s * 0.30
        y_top = s * 0.20
        # Front climbing rails (+X side of ladder) & rear brace legs (-X side of ladder)
        mb.add_tube([(lx_c + 0.36, y_bot, 0.01), (lx_c + 0.04, y_top, 1.82)], 0.022, 6, "aluminum")
        mb.add_tube([(lx_c - 0.36, y_bot, 0.01), (lx_c - 0.04, y_top, 1.82)], 0.018, 6, "aluminum")
        # Rubber non-slip ladder feet
        mb.add_box(lx_c + 0.36, y_bot, 0.02, 0.055, 0.055, 0.04, "rubber_black")
        mb.add_box(lx_c - 0.36, y_bot, 0.02, 0.055, 0.055, 0.04, "rubber_black")
        # Hinged metal spreader arms at mid-height
        mb.add_box(lx_c, s * 0.25, 0.88, 0.42, 0.014, 0.024, "metal_dark")
    # 6 ribbed flat aluminium climb rungs + 3 rear brace crossbars
    for i in range(6):
        t = (i + 0.5) / 6.2
        rz = 0.26 + i * 0.265
        rx = (lx_c + 0.36) * (1.0 - t) + (lx_c + 0.04) * t
        rw = (0.30 * (1.0 - t) + 0.20 * t) * 2.0
        mb.add_box(rx, 0.0, rz, 0.075, rw, 0.024, "steel_brushed")
    for i in range(3):
        t = (i + 0.6) / 3.4
        rz = 0.36 + i * 0.46
        rx = (lx_c - 0.36) * (1.0 - t) + (lx_c - 0.04) * t
        rw = (0.30 * (1.0 - t) + 0.20 * t) * 2.0
        mb.add_cylinder(rx, 0.0, rz, 0.011, 0.011, rw, 6, "aluminum", axis="y")
    # Orange molded plastic ladder top paint-can tray cap reaching z = 1.85m!
    mb.add_box(lx_c, 0.0, 1.835, 0.16, 0.44, 0.032, "safety_orange")

    # 2 Asian Paints white 20L plastic paint buckets beside ladder (x = +0.34, y = ±0.16)
    for bx, by, is_open in ((+0.36, -0.15, True), (+0.38, +0.18, False)):
        mb.add_cylinder(bx, by, 0.18, 0.135, 0.155, 0.36, 14, "paint_white_bucket", axis="z")
        mb.add_cylinder(bx, by, 0.18, 0.150, 0.155, 0.14, 14, "paint_label_blue", axis="z", caps=False)
        if is_open:
            mb.add_cylinder(bx, by, 0.33, 0.142, 0.142, 0.02, 12, "corridor_wall", axis="z")  # Cream paint inside!
        else:
            mb.add_cylinder(bx, by, 0.37, 0.160, 0.160, 0.025, 14, "safety_orange", axis="z")  # Sealed lid
        # Curved wire bail handle
        mb.add_tube([(bx, by - 0.155, 0.33), (bx + 0.12, by, 0.26), (bx, by + 0.155, 0.33)], 0.005, 5, "chrome")

    # Black plastic paint roller tray + yellow foam roller & handle resting across it!
    mb.add_box(+0.18, +0.18, 0.03, 0.32, 0.24, 0.055, "plastic_dark")
    mb.add_box(+0.22, +0.18, 0.045, 0.18, 0.20, 0.012, "corridor_wall")
    mb.add_cylinder(+0.16, +0.18, 0.075, 0.028, 0.028, 0.18, 10, "hazard_yellow", axis="y")
    mb.add_tube([(+0.16, +0.08, 0.075), (+0.04, +0.18, 0.10), (-0.06, +0.20, 0.14)], 0.008, 6, "safety_red")

    cb.add_box(lx_c, 0.0, 0.92, 0.78, 0.64, 1.85, "aluminum")
    cb.add_box(+0.36, 0.0, 0.20, 0.36, 0.66, 0.40, "paint_white_bucket")


def build_corridor_cement_tiles_stack(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Stacked dusty grey 50kg cement bags + boxed vitrified tile cartons + dust mound (0.95x0.72x0.64m)."""
    # Left: 3 stacked plump pillow-shaped 50kg grey cement sacks (x = -0.22, z = 0..0.42m)
    for bi, (bx, by, bz, yaw) in enumerate((
        (-0.22, +0.02, 0.065, +0.06),
        (-0.21, -0.01, 0.195, -0.08),
        (-0.23, +0.03, 0.325, +0.12),
    )):
        mb.add_sphere(bx, by, bz, 0.24, 0.32, 0.072, "cement_sack", u_segs=10, v_segs=6, rot=(0.0, 0.0, yaw))
        # Brand print stripe across sack top
        mb.add_box(bx, by, bz + 0.064, 0.14, 0.34, 0.014, "safety_red" if bi % 2 == 0 else "hazard_yellow", rz=yaw)

    # Right: 4 stacked boxed vitrified floor-tile cardboard cartons (x = +0.24, z = 0..0.52m) + leaning tile slab (z = 0.64m!)
    for ti in range(4):
        tz = 0.062 + ti * 0.122
        yaw = 0.03 * (1 if ti % 2 else -1)
        mb.add_box(+0.24, -0.02, tz, 0.42, 0.42, 0.116, "tile_box_blue" if ti % 2 == 0 else "cardboard", rz=yaw)
        # White plastic strapping bands around each carton
        mb.add_box(+0.24, -0.02, tz, 0.426, 0.022, 0.120, "white_paint", rz=yaw)
        mb.add_box(+0.24, -0.02, tz, 0.022, 0.426, 0.120, "white_paint", rz=yaw)
    # Spare glossy vitrified tile slab leaning against carton stack reaching z = 0.64m!
    mb.add_box(+0.02, -0.22, 0.31, 0.024, 0.42, 0.63, "vitrified_floor", ry=0.14, rz=0.06)

    # Spilled grey cement dust / sand mound scattered around the bottom base (within y = ±0.355 -> 0.72m!)
    for dx, dy, rx, ry, rz in (
        (-0.08, +0.23, 0.22, 0.12, 0.032),
        (-0.32, -0.24, 0.16, 0.11, 0.026),
        (+0.18, +0.22, 0.15, 0.10, 0.022),
    ):
        mb.add_sphere(dx, dy, rz * 0.5, rx, ry, rz, "cement_sack", u_segs=8, v_segs=4)

    cb.add_box(0.0, 0.0, 0.32, 0.94, 0.70, 0.64, "cement_sack")


# =============================================================================
# 8. CATEGORY 5: PROPS SOCIETY v5 BUILDERS (9 ASSETS)
# =============================================================================
def build_mud_pot_tree_gamla(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Large round terracotta mud pot (gamla) with soil, SPILLED LOOSE BROWN MUD & FALLEN LEAVES around base, and branching Ashoka/Areca palm fronds (0.68x0.68x1.65m)."""
    # Large iconic red-brown Indian terracotta mud pot (`gamla`, z = 0..0.44m, rim r = 0.24m)
    segs = 18
    pot_profile = [
        (0.00, 0.155), (0.04, 0.168), (0.18, 0.205), (0.35, 0.235),
        (0.38, 0.252), (0.435, 0.254), (0.440, 0.232), (0.39, 0.222),
    ]
    rings = [
        [(math.cos(2 * math.pi * i / segs) * r, math.sin(2 * math.pi * i / segs) * r, z) for i in range(segs)]
        for z, r in pot_profile
    ]
    mb.add_loft(rings, "terracotta", cap_start=True, cap_end=False)
    # Rich dark soil mound inside pot
    mb.add_cylinder(0.0, 0.0, 0.39, 0.220, 0.224, 0.05, 14, "soil_dark", axis="z")
    mb.add_sphere(0.0, 0.0, 0.41, 0.19, 0.19, 0.04, "soil_dark", u_segs=10, v_segs=5)

    # SPILLED LOOSE BROWN MUD & DIRT CLUMPS + FALLEN DRY LEAVES around pot base (cleanly within 0.68x0.68m!)
    rng = random.Random(707)
    mud_patches = [
        (+0.21, +0.12, 0.12, 0.10, 0.032), (-0.20, +0.15, 0.11, 0.09, 0.028),
        (+0.16, -0.19, 0.13, 0.10, 0.030), (-0.18, -0.16, 0.11, 0.10, 0.025),
        (+0.02, +0.23, 0.11, 0.09, 0.022), (-0.23, +0.01, 0.10, 0.11, 0.024),
    ]
    for mx, my, rx, ry, rz in mud_patches:
        mb.add_sphere(mx, my, rz * 0.45, rx, ry, rz, "mud_spilled", u_segs=8, v_segs=4)
    # 16 scattered fallen dry brown & golden leaves on ground around base
    for i in range(16):
        ang = i * (2.0 * math.pi / 16.0) + rng.uniform(-0.18, 0.18)
        dist = rng.uniform(0.18, 0.27)
        lx, ly = math.cos(ang) * dist, math.sin(ang) * dist
        lmat = "dry_leaf_brown" if i % 2 == 0 else "dry_leaf_gold"
        _add_diamond_leaf(mb, (lx, ly, 0.012), 0.075, 0.030, 0.008, rng.uniform(-0.15, 0.15), rng.uniform(-0.1, 0.1), rng.uniform(0, 2 * math.pi), lmat)

    # Multi-stem branching Areca Palm canes rising to z = 1.65m with 10 upright arching pinnate palm fronds!
    canes = [
        [(0.00, 0.00, 0.40), (+0.01, +0.01, 0.88), (+0.02, +0.02, 1.34)],
        [(-0.03, +0.02, 0.40), (-0.05, +0.04, 0.80), (-0.06, +0.05, 1.20)],
        [(+0.03, -0.03, 0.40), (+0.05, -0.04, 0.78), (+0.06, -0.05, 1.18)],
        [(-0.02, -0.03, 0.40), (-0.04, -0.05, 0.72), (-0.05, -0.06, 1.06)],
    ]
    for cane in canes:
        mb.add_tube(cane, [0.024, 0.018, 0.012], 6, "leaf_tulsi_dark")

    # 10 graceful upright-arching pinnate palm fronds staying cleanly within 0.68x0.68m diameter & reaching z = 1.65m!
    frond_specs = [
        (canes[0][-1], 0.00, 0.25, 0.34),
        (canes[0][-1], 2.10, 0.25, 0.33),
        (canes[0][-1], 4.20, 0.25, 0.32),
        (canes[1][-1], 1.15, 0.24, 0.28),
        (canes[1][-1], 2.85, 0.23, 0.26),
        (canes[2][-1], -0.75, 0.24, 0.28),
        (canes[2][-1], -2.25, 0.23, 0.24),
        (canes[3][-1], 3.70, 0.22, 0.26),
        (canes[0][1],  0.65, 0.26, 0.22),
        (canes[0][1],  4.95, 0.26, 0.22),
    ]
    for origin, yaw, reach, rise in frond_specs:
        # Arching rachis spine
        ca, sa = math.cos(yaw), math.sin(yaw)
        fpts = []
        for k in range(5):
            t = k / 4.0
            dist = reach * t
            z = origin[2] + rise * (1.25 * t - 0.38 * t * t)
            fpts.append((origin[0] + ca * dist, origin[1] + sa * dist, z))
        mb.add_tube(fpts, [0.008, 0.007, 0.006, 0.004, 0.002], 4, "leaf_green")
        # Paired pinnate palm leaflets along each frond
        for k in range(1, 5):
            node = fpts[k]
            ll = 0.095 if k < 4 else 0.070
            for side in (-1.0, 1.0):
                la = yaw + side * 0.90
                lmat = "palm_frond" if (k + (1 if side > 0 else 0)) % 2 == 0 else "leaf_green"
                _add_diamond_leaf(mb, node, ll, 0.028, 0.010, side * 0.22, 0.32 + 0.12 * k, la, lmat)

    cb.add_cylinder(0.0, 0.0, 0.22, 0.28, 0.26, 0.44, 10, "terracotta", axis="z")
    cb.add_cylinder(0.0, 0.0, 1.04, 0.32, 0.26, 1.20, 10, "palm_frond", axis="z")


def build_concrete_planter_box_soil(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Long textured concrete planter trough with soil & overhanging green shrubs/bougainvillea (1.60x0.55x1.10m)."""
    L, W, H = 1.60, 0.55, 1.10
    box_h = 0.46
    # Precast concrete planter trough with recessed shadow plinth + beveled coping rim
    mb.add_box(0.0, 0.0, 0.03, L - 0.08, W - 0.08, 0.06, "vdf_concrete")
    mb.add_box(0.0, 0.0, 0.24, L - 0.04, W - 0.04, 0.36, "concrete_raw")
    mb.add_box(0.0, 0.0, 0.44, L, W, 0.05, "skirting_granite")
    # Dark soil bed inside trough
    mb.add_box(0.0, 0.0, 0.43, L - 0.12, W - 0.12, 0.05, "soil_dark")

    # Dense overhanging woody shrubs + lush green hedge canopy + vibrant Indian magenta bougainvillea clusters!
    rng = random.Random(808)
    for sx in (-0.56, -0.18, +0.20, +0.56):
        # Woody shrub stems
        mb.add_tube([(sx, 0.0, 0.44), (sx + 0.03, +0.02, 0.72), (sx - 0.02, -0.02, 0.94)], [0.022, 0.015, 0.010], 6, "wood_dark")
        # Layered organic hedge foliage cushions
        mb.add_sphere(sx, 0.0, 0.74, 0.24, 0.24, 0.22, "leaf_tulsi_dark", u_segs=9, v_segs=6)
        mb.add_sphere(sx + 0.08, +0.08, 0.86, 0.19, 0.20, 0.18, "leaf_green", u_segs=8, v_segs=5)
        mb.add_sphere(sx - 0.08, -0.08, 0.82, 0.18, 0.19, 0.17, "palm_frond", u_segs=8, v_segs=5)
        # Overhanging leafy sprigs & vibrant pink bougainvillea blooms spilling slightly over edges!
        for _ in range(7):
            lx = sx + rng.uniform(-0.18, 0.18)
            ly = rng.uniform(-0.18, 0.18)
            lz = rng.uniform(0.56, 1.02)
            _add_diamond_leaf(mb, (lx, ly, lz), 0.095, 0.048, 0.010, rng.uniform(-0.3, 0.3), rng.uniform(-0.4, 0.5), rng.uniform(0, 2 * math.pi), "leaf_green")
        for _ in range(4):
            bx = sx + rng.uniform(-0.16, 0.16)
            by = rng.uniform(-0.18, 0.18)
            bz = rng.uniform(0.76, 1.05)
            mb.add_sphere(bx, by, bz, 0.052, 0.048, 0.044, "bougainvillea_pink", u_segs=7, v_segs=5)

    cb.add_box(0.0, 0.0, box_h * 0.5, L, W, box_h, "concrete_raw")
    cb.add_box(0.0, 0.0, 0.78, L - 0.06, W - 0.02, 0.62, "leaf_green")


def build_football_on_floor(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Classic black-and-white 32-panel 23 cm Telstar soccer ball resting on Z=0 (0.23x0.23x0.23m)."""
    r = 0.115
    _add_soccer_ball(mb, 0.0, 0.0, r, r)
    cb.add_sphere(0.0, 0.0, r, r, r, r, "white_paint", u_segs=10, v_segs=6)


def build_cricket_bat_stumps_ball(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """3 yellow wooden cricket stumps + bails + leaning willow cricket bat + green tennis ball (0.75x0.52x0.74m)."""
    # Weighted black rubber/wooden cricket stump base block (indian podium society cricket!)
    sx_s = -0.30
    mb.add_box(sx_s, 0.02, 0.018, 0.11, 0.30, 0.036, "rubber_black")
    # 3 bright yellow wooden cricket stumps (diameter 2.8cm, height 0.71m!)
    for sy in (-0.09, 0.02, +0.13):
        mb.add_cylinder(sx_s, sy, 0.37, 0.014, 0.014, 0.68, 10, "hazard_yellow", axis="z")
        mb.add_sphere(sx_s, sy, 0.71, 0.014, 0.014, 0.014, "hazard_yellow", u_segs=8, v_segs=5)
    # 2 cylindrical wooden cricket bails balanced across stump tops (z = 0.728m -> top = 0.74m!)
    for by in (-0.035, +0.075):
        mb.add_cylinder(sx_s, by, 0.728, 0.008, 0.008, 0.105, 8, "teak_wood", axis="y")

    # Leaning Kashmir-willow cricket bat resting cleanly against the stumps!
    bx, by, bz = +0.02, +0.10, 0.245
    bat_tilt = -0.42  # Leans back toward the stumps at x = -0.30
    bat_yaw = 0.18
    def bat_pt(lx: float, ly: float, lz: float) -> Vec3:
        return _vadd(_rot_xyz((lx, ly, lz), 0.0, bat_tilt, bat_yaw), (bx, by, bz))
    # Flat willow blade + pitched rear spine ridge + splice shoulder + seamlessly aligned rubber-gripped handle!
    mb.add_box(bx, by, bz, 0.036, 0.108, 0.50, "willow_wood", ry=bat_tilt, rz=bat_yaw)
    mb.add_box(*bat_pt(+0.015, 0.0, -0.01), 0.024, 0.048, 0.44, "willow_wood", ry=bat_tilt, rz=bat_yaw)
    mb.add_box(*bat_pt(-0.016, 0.0, +0.03), 0.008, 0.095, 0.14, "safety_red", ry=bat_tilt, rz=bat_yaw)
    # Round rubber-gripped handle emerging directly from the exact center of the willow bat shoulder!
    h_bot = bat_pt(0.0, 0.0, +0.24)
    h_top = bat_pt(0.0, 0.0, +0.50)
    mb.add_tube([h_bot, h_top], 0.0155, 8, "rubber_black")
    mb.add_sphere(*h_top, 0.017, 0.017, 0.017, "hazard_yellow", u_segs=8, v_segs=6)

    # Bright fluorescent green Indian gully-cricket tennis ball with white seam resting in front of crease!
    ball_r = 0.035
    mb.add_sphere(+0.36, -0.22, ball_r, ball_r, ball_r, ball_r, "tennis_green", u_segs=10, v_segs=8)
    mb.add_torus(+0.36, -0.22, ball_r, ball_r * 0.96, 0.003, 14, 5, "white_paint", axis="z", rot=(0.45, 0.30, 0.0))

    cb.add_box(0.0, 0.0, 0.37, 0.72, 0.50, 0.74, "hazard_yellow")


def build_kids_rideon_toy_car(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Cute bright red/yellow plastic kids' push ride-on car with steering wheel & 4 plastic wheels (0.84x0.48x0.46m)."""
    wr, ww = 0.095, 0.068
    for wx, wy in ((+0.25, +0.20), (+0.25, -0.20), (-0.24, +0.20), (-0.24, -0.20)):
        mb.add_wheel(wx, wy, wr, wr, ww, "rubber_black", "hazard_yellow", "safety_red", spokes=4)

    # Chunky rounded bright red molded plastic body hull (lofted along X)
    body_rings = [
        _car_section_ring(-0.40, 0.19, 0.10, 0.28, 0.04),
        _car_section_ring(-0.22, 0.22, 0.09, 0.30, 0.05),
        _car_section_ring(+0.06, 0.22, 0.09, 0.29, 0.05),
        _car_section_ring(+0.28, 0.21, 0.10, 0.30, 0.05),
        _car_section_ring(+0.41, 0.17, 0.11, 0.24, 0.04),
    ]
    mb.add_loft(body_rings, "safety_red", cap_start=True, cap_end=True)

    # Bright yellow front smiley bumper, sporty racing stripe & playful cartoon headlight eyes!
    mb.add_box(+0.41, 0.0, 0.14, 0.06, 0.36, 0.07, "hazard_yellow")
    mb.add_box(+0.22, 0.0, 0.295, 0.30, 0.10, 0.015, "hazard_yellow")
    for s in (-1.0, 1.0):
        mb.add_sphere(+0.39, s * 0.12, 0.23, 0.036, 0.044, 0.044, "white_paint", u_segs=8, v_segs=6)
        mb.add_sphere(+0.415, s * 0.12, 0.23, 0.016, 0.020, 0.020, "rubber_black", u_segs=6, v_segs=4)

    # Molded blue toddler saddle seat + tall yellow rear push-bar backrest spoiler reaching z = 0.46m!
    mb.add_box(-0.08, 0.0, 0.305, 0.28, 0.24, 0.04, "milk_blue")
    mb.add_box(-0.34, 0.0, 0.38, 0.055, 0.32, 0.16, "hazard_yellow", ry=0.14)
    mb.add_cylinder(-0.36, 0.0, 0.445, 0.016, 0.016, 0.34, 8, "hazard_yellow", axis="y")

    # Steering column + chunky yellow steering wheel with red center horn button!
    mb.add_tube([(+0.22, 0.0, 0.28), (+0.14, 0.0, 0.39)], 0.022, 8, "milk_blue")
    mb.add_torus(+0.13, 0.0, 0.405, 0.085, 0.016, 14, 6, "hazard_yellow", axis="x", rot=(0.0, -0.58, 0.0))
    mb.add_sphere(+0.13, 0.0, 0.405, 0.026, 0.026, 0.020, "safety_red", u_segs=8, v_segs=5)

    cb.add_box(0.0, 0.0, 0.23, 0.84, 0.48, 0.46, "safety_red")


def build_lpg_cylinder_and_crates(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """2 iconic Indian red 14.2 kg domestic LPG gas cylinders + stacked blue plastic milk/veg crates (0.88x0.52x0.64m)."""
    def add_lpg_cylinder(cx: float, cy: float) -> None:
        # Authentic Indian 14.2 kg Indane/HP domestic LPG cylinder (r = 0.155m, height = 0.64m exact!)
        segs = 16
        profile = [
            (0.000, 0.118), (0.045, 0.118),  # Circular foot-ring skirt
            (0.050, 0.145), (0.090, 0.156),  # Rounded bottom dished end
            (0.415, 0.156),                  # Cylindrical steel tank barrel
            (0.475, 0.140), (0.515, 0.095), (0.535, 0.036),  # Domed shoulder & valve boss
        ]
        rings = [
            [(cx + math.cos(2 * math.pi * i / segs) * r, cy + math.sin(2 * math.pi * i / segs) * r, z) for i in range(segs)]
            for z, r in profile
        ]
        mb.add_loft(rings, "lpg_red", cap_start=True, cap_end=True)
        # Welded equatorial middle seam ring
        mb.add_torus(cx, cy, 0.255, 0.156, 0.005, 16, 5, "lpg_red", axis="z")
        # Brass pressure valve + yellow safety cap
        mb.add_cylinder(cx, cy, 0.562, 0.018, 0.016, 0.055, 10, "brass", axis="z")
        mb.add_cylinder(cx, cy, 0.594, 0.020, 0.018, 0.018, 10, "white_paint", axis="z")
        # Iconic 3-stay circular steel protective valve shroud ring at top (z = 0.60..0.64m!)
        mb.add_cylinder(cx, cy, 0.618, 0.098, 0.098, 0.044, 16, "lpg_red", axis="z", caps=False)
        for k in range(3):
            ang = k * (2.0 * math.pi / 3.0)
            sx = cx + math.cos(ang) * 0.094
            sy = cy + math.sin(ang) * 0.094
            mb.add_box(sx, sy, 0.545, 0.014, 0.034, 0.12, "lpg_red", rz=ang)
        # White stenciled tare-weight shoulder stripe
        mb.add_cylinder(cx, cy, 0.435, 0.157, 0.153, 0.024, 16, "white_paint", axis="z", caps=False)

    # 2 iconic red 14.2 kg LPG cylinders standing on left side
    add_lpg_cylinder(-0.27, -0.09)
    add_lpg_cylinder(-0.16, +0.10)

    # 2 stacked ventilated blue HDPE dairy/veg crates on right side (x = +0.22, z = 0..0.56m!)
    def add_milk_crate(cx: float, cy: float, z0: float, yaw: float) -> None:
        cw, cd, ch = 0.40, 0.34, 0.275
        # Solid bottom base tray & top reinforced rim collar
        mb.add_box(cx, cy, z0 + 0.016, cw, cd, 0.032, "crate_blue", rz=yaw)
        mb.add_box(cx, cy, z0 + ch - 0.018, cw, cd, 0.036, "crate_blue", rz=yaw)
        # 4 corner structural posts + horizontal mid-rib rails (ventilated slatted walls!)
        for sx in (-cw * 0.45, +cw * 0.45):
            for sy in (-cd * 0.45, +cd * 0.45):
                p = _vadd(_rot_xyz((sx, sy, z0 + ch * 0.5), 0.0, 0.0, yaw), (cx, cy, 0.0))
                mb.add_box(p[0], p[1], p[2], 0.038, 0.038, ch - 0.04, "crate_blue", rz=yaw)
        for rz in (z0 + 0.095, z0 + 0.175):
            for sy in (-cd * 0.47, +cd * 0.47):
                p = _vadd(_rot_xyz((0.0, sy, rz), 0.0, 0.0, yaw), (cx, cy, 0.0))
                mb.add_box(p[0], p[1], p[2], cw - 0.04, 0.018, 0.028, "crate_blue", rz=yaw)
            for sx in (-cw * 0.47, +cw * 0.47):
                p = _vadd(_rot_xyz((sx, 0.0, rz), 0.0, 0.0, yaw), (cx, cy, 0.0))
                mb.add_box(p[0], p[1], p[2], 0.018, cd - 0.04, 0.028, "crate_blue", rz=yaw)

    add_milk_crate(+0.22, 0.0, 0.0, 0.04)
    add_milk_crate(+0.23, 0.01, 0.275, -0.08)
    # White milk pouches resting inside the top crate
    for dy in (-0.08, +0.08):
        mb.add_sphere(+0.23, dy, 0.34, 0.11, 0.065, 0.045, "white_paint", u_segs=7, v_segs=5)

    cb.add_box(0.0, 0.0, 0.32, 0.88, 0.52, 0.64, "lpg_red")


def build_lobby_sofa_and_reception(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Modern Indian high-rise lobby sofa + glass coffee table + wood/marble reception desk (2.20x0.90x0.95m)."""
    # --- LEFT (x = -1.10 .. +0.05): Plush 2-seater Lobby Sofa + Glass Coffee Table ---
    sx_c = -0.52
    # 4 tapered dark teak/metal sofa legs
    for lx in (sx_c - 0.48, sx_c + 0.48):
        for ly in (-0.38, -0.02):
            mb.add_cylinder(lx, ly, 0.06, 0.018, 0.024, 0.12, 8, "wood_dark", axis="z")
    # Upholstered beige seat platform, 2 plush seat cushions, backrest & wide armrests
    mb.add_box(sx_c, -0.20, 0.20, 1.12, 0.52, 0.16, "sofa_beige")
    for cx in (sx_c - 0.24, sx_c + 0.24):
        mb.add_box(cx, -0.18, 0.34, 0.46, 0.46, 0.14, "sofa_beige")
        mb.add_box(cx, -0.37, 0.60, 0.46, 0.14, 0.38, "sofa_beige", rx=-0.10)
    mb.add_box(sx_c, -0.40, 0.48, 1.12, 0.10, 0.56, "sofa_beige")
    for side in (-1.0, 1.0):
        mb.add_box(sx_c + side * 0.51, -0.20, 0.42, 0.12, 0.52, 0.36, "sofa_beige")
        # Accent teal throw cushions tucked in corners
        mb.add_box(sx_c + side * 0.38, -0.26, 0.50, 0.18, 0.10, 0.22, "sofa_cushion", rz=-side * 0.40)

    # Modern low glass-top lobby coffee table in front of sofa (y = +0.24)
    mb.add_box(sx_c, +0.28, 0.32, 0.72, 0.34, 0.018, "glass_clear")
    for lx in (sx_c - 0.33, sx_c + 0.33):
        mb.add_box(lx, +0.28, 0.16, 0.024, 0.32, 0.32, "black_iron")
    mb.add_box(sx_c, +0.28, 0.08, 0.68, 0.28, 0.02, "teak_wood")

    # --- RIGHT (x = +0.22 .. +1.10): Contemporary Wood & Marble Lobby Reception Desk (height = 0.95m!) ---
    dx_c = +0.66
    mb.add_box(dx_c, 0.0, 0.04, 0.86, 0.54, 0.08, "black_iron")            # Recessed kick plinth
    mb.add_box(dx_c, 0.0, 0.48, 0.88, 0.56, 0.80, "teak_wood")             # Warm wood desk body
    # Fluted vertical walnut slats on front (+Y) facade
    for k in range(9):
        fx = dx_c - 0.38 + k * 0.095
        mb.add_box(fx, +0.29, 0.48, 0.036, 0.024, 0.76, "wood_dark")
    # Gleaming white Italian marble reception counter top + raised privacy sign-in ledge (z = 0.95m!)
    mb.add_box(dx_c, 0.0, 0.89, 0.90, 0.60, 0.04, "marble_polished")
    mb.add_box(dx_c, +0.18, 0.93, 0.88, 0.26, 0.04, "marble_polished")
    # Concierge monitor & visitor register ledger on reception counter
    mb.add_box(dx_c - 0.12, -0.06, 0.93, 0.26, 0.20, 0.02, "locker_navy")
    mb.add_box(dx_c + 0.20, -0.10, 0.93, 0.24, 0.04, 0.04, "metal_dark")

    cb.add_box(sx_c, 0.0, 0.40, 1.12, 0.90, 0.80, "sofa_beige")
    cb.add_box(dx_c, 0.0, 0.475, 0.90, 0.62, 0.95, "teak_wood")


def build_unpainted_concrete_speedbump(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Raw rough unpainted grey cast-concrete speed breaker wedge — blends into road for pure 3D geometry testing (0.45x5.80x0.08m)."""
    D, W, H = 0.45, 5.80, 0.08
    # Smoothly feathered cast-concrete parabolic hump profile (NO yellow paint!)
    profile = [
        (-D * 0.50, 0.000),
        (+D * 0.50, 0.000),
        (+D * 0.44, H * 0.28),
        (+D * 0.30, H * 0.68),
        (+D * 0.14, H * 0.94),
        (0.00,      H),
        (-D * 0.14, H * 0.94),
        (-D * 0.30, H * 0.68),
        (-D * 0.44, H * 0.28),
    ]
    # 8 slightly varied cast concrete pour sections across 5.80m width with realistic expansion seams
    n_segs = 8
    inner_w = W - 0.30
    seg_w = inner_w / n_segs
    for i in range(n_segs):
        y0 = -inner_w * 0.5 + i * seg_w
        y1 = y0 + seg_w - 0.006
        mat = "concrete_raw" if i % 2 == 0 else "vdf_concrete"
        mb.add_prism(profile, y0, y1, mat, axis="y")
    # Feathered concrete end shoulders tapering smoothly into the road gutter
    end_profile = [
        (-D * 0.42, 0.0), (+D * 0.42, 0.0), (+D * 0.26, H * 0.55),
        (0.0, H * 0.72), (-D * 0.26, H * 0.55),
    ]
    mb.add_prism(end_profile, -W * 0.5, -inner_w * 0.5, "concrete_raw", axis="y")
    mb.add_prism(end_profile, +inner_w * 0.5, +W * 0.5, "concrete_raw", axis="y")

    cb.add_prism(profile, -W * 0.5, +W * 0.5, "concrete_raw", axis="y")


def build_garden_hose_and_leaves(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Coiled glossy green rubber garden watering hose + scattered brown/gold dry fallen leaves (3.20x1.40x0.06m)."""
    r = 0.015
    # 1. Overlapping coiled green garden hose loops on left (-1.05, 0.0) snaking gracefully out to +1.55!
    pts: list[Vec3] = []
    # Spiral coil (2.2 turns around (-1.05, -0.05), rising slightly at crossover to z = 0.045 -> top = 0.06m!)
    n_coil = 28
    for i in range(n_coil):
        t = i / (n_coil - 1)
        ang = t * 4.2 * math.pi
        rad = 0.22 + 0.24 * t
        z = r + (0.030 * (math.sin(ang * 0.5) ** 2) if t > 0.45 else 0.0)
        pts.append((-1.05 + math.cos(ang) * rad, -0.05 + math.sin(ang) * rad, z))
    # Trailing serpentine hose extending right across the walkway to x = +1.55m!
    tail_pts = [
        (-0.56, +0.22, r), (-0.20, +0.46, r), (+0.22, +0.34, r),
        (+0.62, -0.18, r), (+1.02, -0.44, r), (+1.36, -0.18, r), (+1.55, -0.08, r + 0.008),
    ]
    pts.extend(tail_pts)
    mb.add_tube(pts, r, 7, "hose_green")
    # Brass & yellow plastic trigger spray nozzle at hose tip (+1.55, -0.08)
    tip = pts[-1]
    mb.add_cylinder(tip[0] + 0.03, tip[1] + 0.01, tip[2] + 0.005, 0.018, 0.012, 0.08, 8, "brass", axis="x", rz=0.35)
    mb.add_box(tip[0] + 0.04, tip[1] + 0.01, tip[2] + 0.018, 0.06, 0.024, 0.04, "hazard_yellow", rz=0.35)

    # 2. ~30 realistic scattered dry fallen brown & golden leaves across 3.20 x 1.40m as visual distractors!
    rng = random.Random(909)
    for i in range(30):
        lx = rng.uniform(-1.54, +1.52)
        ly = rng.uniform(-0.66, +0.66)
        lmat = "dry_leaf_brown" if i % 2 == 0 else "dry_leaf_gold"
        _add_diamond_leaf(
            mb, (lx, ly, 0.008 + rng.uniform(0.0, 0.006)),
            rng.uniform(0.065, 0.115), rng.uniform(0.030, 0.052),
            0.008, rng.uniform(-0.18, 0.18), rng.uniform(-0.12, 0.12), rng.uniform(0, 2 * math.pi), lmat,
        )

    cb.add_box(0.0, 0.0, 0.03, 3.16, 1.36, 0.06, "hose_green")


# =============================================================================
# 9. v5 BUILDER REGISTRY & ASSET FACTORY ORCHESTRATOR
# =============================================================================
V5_ASSET_BUILDERS = {
    # Architecture (6)
    "staircase_cliff_module": build_staircase_cliff_module,
    "kids_park_play_set": build_kids_park_play_set,
    "clubhouse_pool_deck": build_clubhouse_pool_deck,
    "supermarket_forecourt": build_supermarket_forecourt,
    "b2_blind_spiral_ramp": build_b2_blind_spiral_ramp,
    "carwash_bay_module": build_carwash_bay_module,
    # Vehicles (6)
    "indian_motorcycle_pulsar": build_indian_motorcycle_pulsar,
    "adult_bicycle_mtb": build_adult_bicycle_mtb,
    "kids_bicycle_basket": build_kids_bicycle_basket,
    "skateboard_waveboard": build_skateboard_waveboard,
    "society_golf_cart": build_society_golf_cart,
    "tata_ace_mini_truck": build_tata_ace_mini_truck,
    # Actors (7)
    "sleeping_stray_dog": build_sleeping_stray_dog,
    "tiny_pet_dog_leash": build_tiny_pet_dog_leash,
    "cat_on_car_bonnet": build_cat_on_car_bonnet,
    "pigeon_flock_ground": build_pigeon_flock_ground,
    "kid_chasing_football": build_kid_chasing_football,
    "resident_wheelchair": build_resident_wheelchair,
    "parent_baby_pram": build_parent_baby_pram,
    # Props Corridor (8)
    "detailed_shoes_chappals_mix": build_detailed_shoes_chappals_mix,
    "bisleri_water_can_stack": build_bisleri_water_can_stack,
    "flat_door_dustbins_pair": build_flat_door_dustbins_pair,
    "overflowing_trash_bags": build_overflowing_trash_bags,
    "cloth_drying_stand_rack": build_cloth_drying_stand_rack,
    "wet_open_umbrella": build_wet_open_umbrella,
    "renovation_ladder_paint": build_renovation_ladder_paint,
    "corridor_cement_tiles_stack": build_corridor_cement_tiles_stack,
    # Props Society (9)
    "mud_pot_tree_gamla": build_mud_pot_tree_gamla,
    "concrete_planter_box_soil": build_concrete_planter_box_soil,
    "football_on_floor": build_football_on_floor,
    "cricket_bat_stumps_ball": build_cricket_bat_stumps_ball,
    "kids_rideon_toy_car": build_kids_rideon_toy_car,
    "lpg_cylinder_and_crates": build_lpg_cylinder_and_crates,
    "lobby_sofa_and_reception": build_lobby_sofa_and_reception,
    "unpainted_concrete_speedbump": build_unpainted_concrete_speedbump,
    "garden_hose_and_leaves": build_garden_hose_and_leaves,
}

V5_FRICTION_OVERRIDES = {
    "carwash_bay_module": 0.16,
    "clubhouse_pool_deck": 0.42,
    "b2_blind_spiral_ramp": 0.88,
    "unpainted_concrete_speedbump": 0.84,
    "skateboard_waveboard": 0.35,
}


def build_all_v5_expansion_assets(
    catalog: dict,
    skip_pbr: bool = False,
    only_ids: set[str] | None = None,
) -> dict:
    """Build the 4 new 1024x1024 Indian flooring PBR sets and all 36 v5 modular Smart Assets."""
    semantic_lookup = {c["id"]: c["name"] for c in catalog["semantic_classes"]}
    semantic_lookup[-1] = "structural_background"

    if not skip_pbr and not only_ids:
        print(f"[1/2] Generating {len(V5_NEW_PBR_IDS)} new 1024x1024 Indian flooring PBR material sets...")
        pbr_out = generate_all_v5_new_pbr_materials(catalog)
        for mat_id in V5_NEW_PBR_IDS:
            print(f"      [PBR] {mat_id:26s} -> albedo/roughness/normal.png (1024x1024)")
        print(f"      -> Generated {len(pbr_out) * 3} PNG maps in {MAT_PBR_DIR}")

    v5_assets = catalog["v5_expansion_assets"]
    total_assets = sum(len(items) for items in v5_assets.values())
    print(f"[2/2] Building {total_assets} v5 expansion Smart Assets across {len(v5_assets)} categories...")

    summary: dict[str, list[dict]] = {}
    for cat, items in v5_assets.items():
        summary[cat] = []
        for entry in items:
            aid = entry["id"]
            if only_ids and aid not in only_ids:
                continue
            if aid not in V5_ASSET_BUILDERS:
                raise KeyError(f"Missing v5 builder for catalog asset '{cat}/{aid}'")
            asset_dir = ASSETS_LIB / cat / aid
            asset_dir.mkdir(parents=True, exist_ok=True)

            mb = MeshBuilder(aid)
            _register_v5_materials(mb)
            cb = MeshBuilder(f"{aid}_collision")
            _register_v5_materials(cb)

            V5_ASSET_BUILDERS[aid](mb, cb, asset_dir)

            target_dims = [float(x) for x in entry["dims_m"]]
            raw_dims, actual_dims = _recenter_and_verify_bounds(mb, cb, target_dims)

            mb.export_obj_mtl(asset_dir / "visual.obj", asset_dir / "visual.mtl")
            cb.export_obj_mtl(asset_dir / "collision.obj", None)

            friction = V5_FRICTION_OVERRIDES.get(aid, DEFAULT_FRICTION_BY_CATEGORY.get(cat, 0.72))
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
                "catalog_version": "5.0.0",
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
                f"      [OK] {cat:15s}/{aid:28s} | tris={meta['triangle_count']:5d} "
                f"| coll={meta['collision_triangle_count']:4d} | bbox={actual_dims} (raw_dev={max_dev:4.1f}%)"
            )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 36 v5 expansion modular Smart Assets + 4 new 1K Indian flooring PBR sets.")
    parser.add_argument("--catalog", default=str(V5_CATALOG_PATH), help="Path to v5 catalog JSON")
    parser.add_argument("--skip-pbr", action="store_true", help="Skip generating the 4 new 1K PBR sets")
    parser.add_argument("--only", nargs="*", help="Build only specific asset IDs")
    args = parser.parse_args()

    catalog = json.loads(Path(args.catalog).read_text(encoding="utf-8"))
    only_ids = set(args.only) if args.only else None
    build_all_v5_expansion_assets(catalog, skip_pbr=args.skip_pbr, only_ids=only_ids)
    print("\nv5 Expansion Asset Factory complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
