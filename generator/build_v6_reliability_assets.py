#!/usr/bin/env python3
"""
v6 Multi-World & Reliability 3D Asset Factory for DeccanHeights_Sim v6.

Single Source of Truth:
  - config/indian_society_v6_catalog.json (21 new v6_expansion_assets + 10 new semantic classes 45..54)
  - config/indian_society_v5_catalog.json (base 45 semantic classes 0..44)

Reuses `MeshBuilder`, `MaterialDef`, `JointSpec`, `write_model_sdf`, `_recenter_and_verify_bounds`,
and anatomical/geometric helpers from `generator/build_modular_assets.py` and
`generator/build_v5_expansion_assets.py` WITHOUT modifying either file.

Generates all 21 brand-new modular Smart Assets across 4 categories:
  - architecture (8): narrow_passenger_lift_85cm, tight_corridor_145cm, stilt_parking_low_240cm,
                      villa_curved_road_segment, villa_compound_gate_wall, multi_lift_bank_6door,
                      revolving_glass_lobby_door, b3_spiral_helix_ramp
  - props_society (8): convex_blind_corner_mirror, lawn_sprinkler_water_spray, deep_flood_water_hazard,
                       open_drain_missing_grate, hanging_tree_branch_low, plush_lobby_carpet_runner,
                       bamboo_scaffolding_barricade, concrete_mixer_drum
  - props_corridor (3): renovation_plywood_lift_liner, hanging_plastic_dust_curtain,
                        stacked_granite_marble_slabs
  - actors (2): chatting_neighbors_group, security_guard_stop_gesture

Each asset in `assets_library/<cat>/<id>/` includes:
  - visual.obj & visual.mtl (vt UVs, vn normals, multi-material usemtl, named `g <part>` groups)
  - collision.obj (clean low-poly navigable/accurate collision mesh)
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

from PIL import Image, ImageDraw, ImageFilter

# Ensure local generator/ directory is importable regardless of CWD
_GEN_DIR = Path(__file__).resolve().parent
if str(_GEN_DIR) not in sys.path:
    sys.path.insert(0, str(_GEN_DIR))

from build_modular_assets import (  # noqa: E402
    ASSETS_LIB,
    DEFAULT_FRICTION_BY_CATEGORY,
    ROOT,
    JointSpec,
    MaterialDef,
    MeshBuilder,
    Vec2,
    Vec3,
    _build_human_actor,
    _clamp_u8,
    _load_font,
    _recenter_and_verify_bounds,
    _rot_xyz,
    _vadd,
    _vcross,
    _vdot,
    _vlen,
    _vmul,
    _vnorm,
    _vsub,
    write_model_sdf,
)
from build_v5_expansion_assets import (  # noqa: E402
    V5_EXTRA_MATERIALS,
    _add_diamond_leaf,
    _gen_banner_texture,
)

V5_CATALOG_PATH = ROOT / "config" / "indian_society_v5_catalog.json"
V6_CATALOG_PATH = ROOT / "config" / "indian_society_v6_catalog.json"


# =============================================================================
# 1. v6 CURATED PBR-ALIGNED MATERIAL PALETTE & PROCEDURAL DECAL GENERATORS
# =============================================================================
V6_EXTRA_MATERIALS: dict[str, MaterialDef] = {
    # Older-society & architectural materials
    "cream_distemper":       MaterialDef("cream_distemper",       (0.92, 0.88, 0.78), (0.08, 0.08, 0.08), 14.0),
    "dado_ochre":            MaterialDef("dado_ochre",            (0.79, 0.72, 0.58), (0.14, 0.14, 0.12), 26.0),
    "kota_mosaic_green":     MaterialDef("kota_mosaic_green",     (0.39, 0.45, 0.42), (0.42, 0.44, 0.42), 84.0),
    "champagne_metal":       MaterialDef("champagne_metal",       (0.80, 0.74, 0.62), (0.76, 0.72, 0.62), 140.0),
    "lift_wood_laminate":    MaterialDef("lift_wood_laminate",    (0.62, 0.44, 0.26), (0.32, 0.26, 0.20), 68.0),
    "lift_beige_panel":      MaterialDef("lift_beige_panel",      (0.88, 0.83, 0.72), (0.28, 0.26, 0.24), 56.0),
    "asphalt_road":          MaterialDef("asphalt_road",          (0.24, 0.25, 0.27), (0.14, 0.14, 0.15), 18.0),
    "grass_verge":           MaterialDef("grass_verge",           (0.22, 0.48, 0.18), (0.08, 0.10, 0.06), 12.0),
    "sandstone_cladding":    MaterialDef("sandstone_cladding",    (0.74, 0.62, 0.48), (0.12, 0.10, 0.08), 20.0),
    "slate_stone_dark":      MaterialDef("slate_stone_dark",      (0.34, 0.32, 0.30), (0.18, 0.18, 0.18), 32.0),
    "bougainvillea_purple":  MaterialDef("bougainvillea_purple",  (0.68, 0.12, 0.58), (0.18, 0.12, 0.18), 24.0),
    "lamp_green_iron":       MaterialDef("lamp_green_iron",       (0.11, 0.20, 0.16), (0.44, 0.48, 0.45), 92.0),
    "emperador_marble":      MaterialDef("emperador_marble",      (0.36, 0.26, 0.19), (0.82, 0.78, 0.74), 220.0),
    "luxury_gold_trim":      MaterialDef("luxury_gold_trim",      (0.86, 0.70, 0.30), (0.90, 0.80, 0.48), 220.0),
    "led_red_display":       MaterialDef("led_red_display",       (0.96, 0.16, 0.12), (0.50, 0.20, 0.20), 120.0, ke=(0.90, 0.12, 0.08)),
    # Outdoor & weather hazards
    "water_spray_mist":      MaterialDef("water_spray_mist",      (0.76, 0.93, 0.99), (0.96, 0.98, 1.00), 340.0, d=0.40),
    "sprinkler_lime":        MaterialDef("sprinkler_lime",        (0.24, 0.66, 0.20), (0.36, 0.42, 0.34), 76.0),
    "flood_murky_water":     MaterialDef("flood_murky_water",     (0.24, 0.29, 0.28), (0.92, 0.94, 0.95), 310.0, d=0.86),
    "flood_mud_rim":         MaterialDef("flood_mud_rim",         (0.32, 0.24, 0.17), (0.36, 0.34, 0.32), 70.0),
    "flood_foam_scum":       MaterialDef("flood_foam_scum",       (0.74, 0.70, 0.62), (0.24, 0.24, 0.22), 36.0),
    "drain_pit_dark":        MaterialDef("drain_pit_dark",        (0.08, 0.09, 0.09), (0.14, 0.14, 0.14), 24.0),
    "drain_sump_water":      MaterialDef("drain_sump_water",      (0.10, 0.14, 0.13), (0.78, 0.80, 0.80), 220.0),
    "rusted_iron":           MaterialDef("rusted_iron",           (0.34, 0.20, 0.13), (0.26, 0.20, 0.16), 38.0),
    "bark_brown":            MaterialDef("bark_brown",            (0.30, 0.21, 0.14), (0.06, 0.06, 0.05), 10.0),
    "bark_dark":             MaterialDef("bark_dark",             (0.22, 0.15, 0.10), (0.06, 0.05, 0.05), 10.0),
    "carpet_crimson":        MaterialDef("carpet_crimson",        (0.56, 0.07, 0.12), (0.08, 0.06, 0.06), 12.0),
    "carpet_gold_border":    MaterialDef("carpet_gold_border",    (0.84, 0.66, 0.22), (0.18, 0.16, 0.10), 24.0),
    # Renovation & construction materials
    "bamboo_tan":            MaterialDef("bamboo_tan",            (0.68, 0.56, 0.32), (0.22, 0.20, 0.14), 40.0),
    "bamboo_olive":          MaterialDef("bamboo_olive",          (0.54, 0.50, 0.26), (0.22, 0.20, 0.14), 40.0),
    "coir_rope":             MaterialDef("coir_rope",             (0.48, 0.34, 0.18), (0.05, 0.05, 0.04), 8.0),
    "safety_mesh_green":     MaterialDef("safety_mesh_green",     (0.08, 0.54, 0.24), (0.16, 0.22, 0.16), 24.0, d=0.80),
    "mixer_orange_yellow":   MaterialDef("mixer_orange_yellow",   (0.95, 0.54, 0.06), (0.58, 0.46, 0.34), 120.0),
    "wet_mortar_grey":       MaterialDef("wet_mortar_grey",       (0.42, 0.44, 0.45), (0.35, 0.36, 0.36), 64.0),
    "sand_mound":            MaterialDef("sand_mound",            (0.72, 0.62, 0.46), (0.06, 0.06, 0.05), 8.0),
    "plywood_raw":           MaterialDef("plywood_raw",           (0.72, 0.55, 0.35), (0.09, 0.08, 0.07), 16.0),
    "masking_tape_beige":    MaterialDef("masking_tape_beige",    (0.89, 0.84, 0.68), (0.18, 0.18, 0.15), 28.0),
    "packing_tape_brown":    MaterialDef("packing_tape_brown",    (0.58, 0.40, 0.22), (0.48, 0.44, 0.38), 96.0),
    "plastic_dust_sheet":    MaterialDef("plastic_dust_sheet",    (0.84, 0.88, 0.91), (0.72, 0.74, 0.78), 160.0, d=0.46),
    "slab_black_granite":    MaterialDef("slab_black_granite",    (0.11, 0.12, 0.14), (0.90, 0.90, 0.94), 280.0),
    "slab_beige_marble":     MaterialDef("slab_beige_marble",     (0.86, 0.80, 0.70), (0.86, 0.84, 0.80), 240.0),
    "strap_orange":          MaterialDef("strap_orange",          (0.96, 0.40, 0.06), (0.20, 0.18, 0.14), 28.0),
    "rack_steel_blue":       MaterialDef("rack_steel_blue",       (0.14, 0.32, 0.56), (0.48, 0.50, 0.54), 96.0),
    # Actors extras
    "hivis_neon_yellow":     MaterialDef("hivis_neon_yellow",     (0.88, 0.98, 0.10), (0.35, 0.38, 0.18), 52.0, ke=(0.18, 0.22, 0.02)),
    "guard_khaki_shirt":     MaterialDef("guard_khaki_shirt",     (0.68, 0.61, 0.46), (0.08, 0.08, 0.08), 14.0),
    "kurta_mustard":         MaterialDef("kurta_mustard",         (0.86, 0.62, 0.14), (0.08, 0.08, 0.06), 14.0),
    "kurta_maroon":          MaterialDef("kurta_maroon",          (0.56, 0.12, 0.18), (0.10, 0.08, 0.08), 16.0),
    "saree_royal_teal":      MaterialDef("saree_royal_teal",      (0.08, 0.46, 0.50), (0.24, 0.26, 0.26), 34.0),
}


def _register_v6_materials(mb: MeshBuilder) -> None:
    for mdef in V5_EXTRA_MATERIALS.values():
        mb.register_material(mdef)
    for mdef in V6_EXTRA_MATERIALS.values():
        mb.register_material(mdef)


def _merge_transformed_mesh(
    dst: MeshBuilder,
    src: MeshBuilder,
    offset: Vec3 = (0.0, 0.0, 0.0),
    rot: Vec3 = (0.0, 0.0, 0.0),
    force_group: str | None = None,
) -> None:
    """Copy geometry from a temporary local MeshBuilder into `dst` with exact 3D rotation & translation."""
    v_off = len(dst.verts)
    t_off = len(dst.uvs)
    n_off = len(dst.norms)
    for v in src.verts:
        dst.verts.append(_vadd(_rot_xyz(v, rot[0], rot[1], rot[2]), offset))
    for uv in src.uvs:
        dst.uvs.append(uv)
    for n in src.norms:
        dst.norms.append(_vnorm(_rot_xyz(n, rot[0], rot[1], rot[2])))
    for gname, tris in src.groups.items():
        tgt_g = force_group if force_group is not None else gname
        dst.groups.setdefault(tgt_g, [])
        for mat, a, b, c in tris:
            dst.groups[tgt_g].append((
                mat,
                (a[0] + v_off, a[1] + t_off, a[2] + n_off),
                (b[0] + v_off, b[1] + t_off, b[2] + n_off),
                (c[0] + v_off, c[1] + t_off, c[2] + n_off),
            ))


# =============================================================================
# 2. PROCEDURAL TEXTURE & DECAL GENERATORS (PIL)
# =============================================================================
def _gen_led_floor_display_tex(path: Path, floor_txt: str = "04 ^", accent: tuple[int, int, int] = (255, 58, 38)) -> Path:
    img = Image.new("RGB", (512, 192), (16, 18, 22))
    d = ImageDraw.Draw(img)
    d.rectangle([8, 8, 504, 184], fill=(10, 12, 16), outline=(176, 152, 92), width=8)
    f = _load_font(104)
    bx0, by0, bx1, by1 = d.textbbox((0, 0), floor_txt, font=f)
    d.text(((512 - (bx1 - bx0)) // 2, (192 - (by1 - by0)) // 2 - 12), floor_txt, fill=accent, font=f)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return path


def _gen_chevron_panel_tex(path: Path) -> Path:
    w, h = 512, 256
    img = Image.new("RGB", (w, h), (246, 196, 16))
    d = ImageDraw.Draw(img)
    # Bold reflective black-on-yellow directional chevrons (>>>)
    for cx in range(-128, w + 128, 128):
        poly = [
            (cx, 12), (cx + 58, 12), (cx + 122, h // 2),
            (cx + 58, h - 12), (cx, h - 12), (cx + 64, h // 2),
        ]
        d.polygon(poly, fill=(18, 20, 24))
    d.rectangle([4, 4, w - 4, h - 4], outline=(24, 24, 28), width=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return path


def _gen_crimson_carpet_tex(path: Path) -> Path:
    w, h = 1024, 512
    img = Image.new("RGB", (w, h), (138, 18, 32))
    d = ImageDraw.Draw(img)
    # Outer dark burgundy binding + ornate golden Greek-key double borders
    d.rectangle([0, 0, w - 1, h - 1], outline=(84, 10, 20), width=16)
    d.rectangle([20, 20, w - 21, h - 21], outline=(224, 178, 66), width=12)
    d.rectangle([42, 42, w - 43, h - 43], outline=(240, 204, 96), width=5)
    d.rectangle([58, 58, w - 59, h - 59], fill=(122, 14, 28), outline=(218, 168, 56), width=6)

    # Repeating Greek-key gold accents along top & bottom runner edges
    for x in range(36, w - 48, 32):
        for y in (26, h - 38):
            d.rectangle([x, y, x + 16, y + 12], fill=(238, 198, 86))

    # 3 ornate royal gold damask medallions running along the carpet runner center!
    for mx in (224, 512, 800):
        my = h // 2
        d.polygon([(mx, my - 122), (mx + 122, my), (mx, my + 122), (mx - 122, my)],
                  fill=(152, 22, 38), outline=(228, 182, 68))
        d.ellipse([mx - 76, my - 76, mx + 76, my + 76], fill=(108, 12, 24), outline=(244, 208, 102), width=6)
        # 8-petal gold rosette inside medallion
        for k in range(8):
            a = k * (math.pi / 4.0)
            px = mx + int(42 * math.cos(a))
            py = my + int(42 * math.sin(a))
            d.ellipse([px - 16, py - 16, px + 16, py + 16], fill=(224, 176, 62))
        d.ellipse([mx - 24, my - 24, mx + 24, my + 24], fill=(146, 20, 34), outline=(246, 214, 112), width=4)

    # Subtle woven carpet pile grain
    noise = Image.effect_noise((w, h), 14).convert("RGB")
    img = Image.blend(img, noise, 0.08)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return path


def _gen_plywood_liner_tex(path: Path) -> Path:
    w, h = 512, 512
    img = Image.new("RGB", (w, h), (186, 144, 94))
    d = ImageDraw.Draw(img)
    rng = random.Random(617)
    # Natural horizontal/vertical commercial plywood veneer wood-grain streaks
    for x in range(0, w, 4):
        dv = rng.randint(-16, 16)
        col = (_clamp_u8(184 + dv), _clamp_u8(142 + int(dv * 0.85)), _clamp_u8(92 + int(dv * 0.7)))
        d.line([(x, 0), (x, h)], fill=col, width=4)
    for _ in range(28):
        kx, ky = rng.randint(24, w - 24), rng.randint(24, h - 24)
        d.ellipse([kx - 8, ky - 22, kx + 8, ky + 22], outline=(134, 96, 58), width=2)
    # Authentic Indian BWP plywood stencil stamp + white plaster dust smudges!
    f = _load_font(28)
    d.text((88, 160), "COMMERCIAL PLY 12MM", fill=(142, 48, 42), font=f)
    d.text((120, 202), "LIFT PROTECTION", fill=(118, 44, 38), font=_load_font(22))
    # Beige masking tape strips along edges & diagonal repair patch
    d.rectangle([0, 0, w, 24], fill=(228, 214, 172))
    d.rectangle([0, h - 24, w, h], fill=(228, 214, 172))
    d.rectangle([0, 0, 22, h], fill=(228, 214, 172))
    d.rectangle([w - 22, 0, w, h], fill=(228, 214, 172))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return path


def _gen_flood_water_tex(path: Path) -> Path:
    w, h = 512, 512
    img = Image.new("RGB", (w, h), (58, 72, 70))
    d = ImageDraw.Draw(img)
    rng = random.Random(611)
    # Swirling murky monsoon silt clouds (muddy brown-blue stormwater!)
    for _ in range(90):
        cx, cy = rng.randint(0, w), rng.randint(0, h)
        rx, ry = rng.randint(28, 110), rng.randint(20, 88)
        col = rng.choice([(78, 66, 52), (48, 74, 86), (66, 62, 54), (42, 64, 78), (92, 74, 54)])
        d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=col)
    img = img.filter(ImageFilter.GaussianBlur(radius=16))
    d = ImageDraw.Draw(img)
    # Concentric raindrop ripples across surface
    for _ in range(18):
        rx, ry = rng.randint(48, w - 48), rng.randint(48, h - 48)
        for rad in (12, 24, 38):
            d.ellipse([rx - rad, ry - rad, rx + rad, ry + rad], outline=(112, 136, 146), width=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return path


def _gen_safety_mesh_tex(path: Path) -> Path:
    w, h = 256, 256
    img = Image.new("RGB", (w, h), (22, 132, 60))
    d = ImageDraw.Draw(img)
    for i in range(0, w, 8):
        d.line([(i, 0), (i, h)], fill=(12, 92, 40), width=2)
        d.line([(0, i), (w, i)], fill=(38, 168, 82), width=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return path


def _gen_stone_slab_tex(path: Path, dark: bool = True) -> Path:
    w, h = 512, 512
    rng = random.Random(619 if dark else 620)
    if dark:
        # Indian Black Galaxy Granite (deep jet black with shimmering bronze/gold quartz flecks!)
        img = Image.new("RGB", (w, h), (24, 26, 30))
        d = ImageDraw.Draw(img)
        for _ in range(2800):
            x, y = rng.randint(0, w - 1), rng.randint(0, h - 1)
            r = rng.randint(1, 2)
            col = rng.choice([(198, 174, 118), (124, 128, 136), (62, 66, 74), (226, 206, 148)])
            d.ellipse([x - r, y - r, x + r, y + r], fill=col)
    else:
        # Beige Crema / Italian Marble slab with delicate warm gold-taupe veins
        img = Image.new("RGB", (w, h), (224, 210, 186))
        d = ImageDraw.Draw(img)
        for _ in range(18):
            x, y = rng.randint(0, w), rng.randint(0, h)
            pts = [(x, y)]
            for _ in range(10):
                x += rng.randint(-42, 56)
                y += rng.randint(-36, 48)
                pts.append((x, y))
            d.line(pts, fill=rng.choice([(178, 158, 128), (196, 178, 150), (154, 136, 110)]), width=rng.randint(2, 5))
        img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return path


# =============================================================================
# 3. CATEGORY 1: ARCHITECTURE v6 BUILDERS (8 ASSETS, <= 15,000 TRIS EACH)
# =============================================================================
def build_narrow_passenger_lift_85cm(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Compact older-society passenger lift with tight 85cm door opening, wood/beige interior,
    brass handrail, rear mirror, LED floor display & sliding `g door_l`, `g door_r`, `g cabin` (1.55x1.38x2.40m)."""
    L, W, H = 1.55, 1.38, 2.40
    led_tex = _gen_led_floor_display_tex(asset_dir / "lift_led_display.png", "03  ^")
    led_mat = mb.register_material(MaterialDef("lift_led_mat", (0.98, 0.98, 0.98), (0.35, 0.35, 0.35), 90.0, map_kd=led_tex.name))
    cop_tex = _gen_banner_texture(
        asset_dir / "lift_cop_85.png", 256, 512,
        bg_rgb=(172, 146, 86), border_rgb=(64, 52, 28),
        line1="G 1 2 3", line2="4 5 <> ALARM",
        line1_col=(24, 20, 14), line2_col=(186, 26, 22),
    )
    cop_mat = mb.register_material(MaterialDef("lift_cop_85_mat", (0.96, 0.96, 0.96), (0.50, 0.45, 0.35), 110.0, map_kd=cop_tex.name))

    # --- Static shaft front architrave & enclosure (`base_body`, x = -0.775..+0.775, y = -0.69..+0.69) ---
    # Exact 85cm clear opening: y = -0.425 .. +0.425, z = 0.02 .. 2.04!
    front_x = +0.715
    jamb_w = (W - 0.85) * 0.5  # 0.265m each side
    for s in (-1.0, 1.0):
        mb.add_box(front_x, s * (0.425 + jamb_w * 0.5), 1.02, 0.12, jamb_w, 2.04, "champagne_metal")
        # Dark recessed doorway reveal trim
        mb.add_box(front_x + 0.056, s * 0.428, 1.02, 0.012, 0.012, 2.02, "metal_dark")
    # Header lintel above 2.04m opening (z = 2.04 .. 2.40)
    mb.add_box(front_x, 0.0, 2.22, 0.12, W, 0.36, "champagne_metal")
    mb.add_box(front_x + 0.056, 0.0, 2.036, 0.012, 0.86, 0.014, "metal_dark")

    # Grooved metal landing sill threshold (z = 0.00..0.020)
    mb.add_box(front_x, 0.0, 0.010, 0.12, 0.86, 0.020, "steel_chequered")
    mb.add_box(front_x - 0.048, 0.0, 0.008, 0.016, 0.84, 0.016, "metal_dark")

    # Glowing red floor LED indicator display above doorway + brass hall call button panel on right jamb!
    mb.add_box(front_x + 0.064, 0.0, 2.21, 0.018, 0.34, 0.14, "metal_dark")
    mb.add_quad_decal(front_x + 0.074, 0.0, 2.21, 0.30, 0.115, led_mat, facing="+x")
    mb.add_box(front_x + 0.064, -0.56, 1.12, 0.016, 0.10, 0.22, "brass")
    mb.add_cylinder(front_x + 0.074, -0.56, 1.16, 0.016, 0.016, 0.008, 10, "led_warm", axis="x")
    mb.add_cylinder(front_x + 0.074, -0.56, 1.08, 0.016, 0.016, 0.008, 10, "led_red_display", axis="x")

    # Outer shaft rear corner columns, steel guide rails & top shaft roof slab (z = 2.34..2.40)
    for s in (-1.0, 1.0):
        mb.add_box(-0.735, s * 0.65, 1.17, 0.08, 0.08, 2.34, "concrete_raw")
        mb.add_box(-0.02, s * 0.665, 1.17, 0.045, 0.045, 2.34, "metal_dark")
        mb.add_box(-0.02, s * 0.66, 0.025, 1.38, 0.06, 0.05, "metal_dark")
        mb.add_box(-0.02, s * 0.66, 2.32, 1.38, 0.06, 0.05, "metal_dark")
    mb.add_box(-0.755, 0.0, 1.17, 0.04, W - 0.12, 2.34, "concrete_raw")
    mb.add_box(0.0, 0.0, 2.37, L, W, 0.06, "concrete_raw")

    # --- Articulated `g cabin` (wood & beige older-society passenger interior, x = -0.70..+0.62, y = -0.60..+0.60) ---
    with mb.group("cabin"):
        # Checked Kota/beige vinyl cabin floor (z = 0.00..0.024)
        mb.add_box(-0.04, 0.0, 0.012, 1.32, 1.20, 0.024, "kota_mosaic_green")
        mb.add_box(-0.04, 0.0, 0.025, 1.24, 1.12, 0.004, "lift_beige_panel")
        # Side interior panels: rich wood-laminate wainscot lower half + cream/beige upper half + brass trim strip!
        for s in (-1.0, 1.0):
            mb.add_box(-0.04, s * 0.59, 0.48, 1.30, 0.028, 0.92, "lift_wood_laminate")
            mb.add_box(-0.04, s * 0.59, 1.62, 1.30, 0.028, 1.34, "lift_beige_panel")
            mb.add_box(-0.04, s * 0.573, 0.94, 1.28, 0.012, 0.028, "brass")
            # Polished tubular brass side handrails (z = 0.88) + 2 mounting brackets
            mb.add_cylinder(-0.04, s * 0.52, 0.88, 0.016, 0.016, 1.10, 10, "brass", axis="x")
            for bx in (-0.46, +0.38):
                mb.add_cylinder(bx, s * 0.555, 0.88, 0.010, 0.010, 0.06, 6, "brass", axis="y")
        # Rear cabin wall (wood lower + beige upper) + framed half-height reflective glass mirror + brass handrail!
        mb.add_box(-0.69, 0.0, 0.48, 0.028, 1.18, 0.92, "lift_wood_laminate")
        mb.add_box(-0.69, 0.0, 1.62, 0.028, 1.18, 1.34, "lift_beige_panel")
        mb.add_box(-0.672, 0.0, 1.54, 0.012, 0.94, 0.98, "wood_dark")
        mb.add_box(-0.665, 0.0, 1.54, 0.010, 0.88, 0.92, "mirror_glass")
        mb.add_cylinder(-0.62, 0.0, 0.88, 0.016, 0.016, 0.98, 10, "brass", axis="y")
        for by in (-0.38, +0.38):
            mb.add_cylinder(-0.655, by, 0.88, 0.010, 0.010, 0.06, 6, "brass", axis="x")
        # Front cabin return jambs (leaving exact 0.85m interior doorway) + transom
        for s in (-1.0, 1.0):
            mb.add_box(+0.61, s * 0.515, 1.03, 0.028, 0.17, 2.02, "lift_wood_laminate")
        mb.add_box(+0.61, 0.0, 2.16, 0.028, 1.20, 0.26, "lift_wood_laminate")
        # Warm cabin false ceiling (z = 2.29) with central glowing diffuser light & exhaust fan louver
        mb.add_box(-0.04, 0.0, 2.30, 1.32, 1.20, 0.036, "lift_beige_panel")
        mb.add_box(-0.04, 0.0, 2.275, 0.72, 0.52, 0.014, "led_warm")
        mb.add_cylinder(-0.48, 0.0, 2.278, 0.10, 0.10, 0.010, 12, "metal_dark", axis="z")
        # Interior brass Car Operating Panel (COP) on front-right inner wall
        mb.add_box(+0.38, -0.57, 1.20, 0.18, 0.018, 0.54, "brass")
        mb.add_quad_decal(+0.38, -0.558, 1.20, 0.15, 0.48, cop_mat, facing="+y")

    # --- Sliding center-parting 85cm doors (`g door_l`, `g door_r`) at x = +0.665 ---
    door_w, door_h = 0.420, 2.01
    for gname, sy in (("door_l", +0.212), ("door_r", -0.212)):
        with mb.group(gname):
            mb.add_box(+0.675, sy, 0.525, 0.034, door_w, 1.00, "champagne_metal")
            mb.add_box(+0.675, sy, 1.530, 0.034, door_w, 1.00, "champagne_metal")
            # Vertical black rubber safety edge bumper meeting cleanly at y = 0
            edge_y = sy + (-door_w * 0.5 + 0.008 if sy > 0 else door_w * 0.5 - 0.008)
            mb.add_box(+0.675, edge_y, 1.028, 0.040, 0.014, door_h, "rubber_black")
            # Classic older-lift narrow vertical vision window with brass frame
            mb.add_box(+0.675, sy, 1.48, 0.040, 0.085, 0.44, "brass")
            mb.add_box(+0.675, sy, 1.48, 0.044, 0.065, 0.40, "glass_tinted")

    # Articulated prismatic joints
    mb.add_joint(JointSpec("cabin_joint", "prismatic", "base_link", "cabin", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, 24.0, 5000.0, 1.2))
    mb.add_joint(JointSpec("door_l_joint", "prismatic", "base_link", "door_l", (+0.675, +0.212, 1.03), (0.0, 1.0, 0.0), 0.0, 0.42, 100.0, 0.45))
    mb.add_joint(JointSpec("door_r_joint", "prismatic", "base_link", "door_r", (+0.675, -0.212, 1.03), (0.0, -1.0, 0.0), 0.0, 0.42, 100.0, 0.45))

    # Navigable hollow collision (open +X doorway!)
    cb.add_box(-0.04, 0.0, 0.012, 1.44, 1.32, 0.024, "kota_mosaic_green")
    cb.add_box(-0.74, 0.0, H * 0.5, 0.07, W, H, "concrete_raw")
    cb.add_box(-0.04, -0.65, H * 0.5, 1.44, 0.08, H, "champagne_metal")
    cb.add_box(-0.04, +0.65, H * 0.5, 1.44, 0.08, H, "champagne_metal")
    cb.add_box(0.0, 0.0, H - 0.04, L, W, 0.08, "concrete_raw")


def build_tight_corridor_145cm(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Narrow 1.45m older Indian apartment hallway: cream distemper walls, Kota/mosaic floor,
    fluorescent ceiling bar & surface-mounted electrical switchboard (3.00x1.45x2.75m)."""
    L, outer_w, H = 3.00, 1.48, 2.75
    wall_t = 0.045
    clear_w = outer_w - 2 * wall_t  # 1.39m tight older-society hallway clearance!
    y_in = clear_w * 0.5
    floor_h = 0.04

    sign_tex = _gen_banner_texture(
        asset_dir / "floor_sign_old.png", 512, 192,
        bg_rgb=(242, 236, 218), border_rgb=(42, 68, 108),
        line1="2ND FLOOR  •  BLOCK B", line2="FLATS 201 - 204  |  LIFT >>>",
        line1_col=(24, 48, 86), line2_col=(168, 38, 28),
    )
    smat = mb.register_material(MaterialDef("old_floor_sign_mat", (0.96, 0.96, 0.96), (0.20, 0.20, 0.20), 40.0, map_kd=sign_tex.name))

    # Kota / mosaic terrazzo corridor floor slab + dark brass/cement divider strips
    mb.add_box(0.0, 0.0, floor_h * 0.5, L, outer_w, floor_h, "kota_mosaic_green", uv_scale=1.5)
    cb.add_box(0.0, 0.0, floor_h * 0.5, L, outer_w, floor_h, "kota_mosaic_green")
    for gx in (-1.2, -0.6, 0.0, 0.6, 1.2):
        mb.add_box(gx, 0.0, floor_h + 0.001, 0.008, clear_w, 0.002, "concrete_raw")
    for gy in (-0.35, +0.35):
        mb.add_box(0.0, gy, floor_h + 0.001, L, 0.008, 0.002, "concrete_raw")

    # Left & right narrow corridor walls: Kota skirting + oil-paint ochre lower dado + cream distemper upper wall!
    for s in (-1.0, 1.0):
        yw = s * (y_in + wall_t * 0.5)
        mb.add_box(0.0, yw, 0.58, L, wall_t, 1.08, "dado_ochre", uv_scale=0.5)
        mb.add_box(0.0, yw, 1.92, L, wall_t, 1.60, "cream_distemper", uv_scale=0.5)
        cb.add_box(0.0, yw, H * 0.5, L, wall_t, H, "cream_distemper")
        # Dark Kota stone skirting + painted brown dado divider molding strip
        mb.add_box(0.0, s * (y_in - 0.008), floor_h + 0.05, L, 0.016, 0.10, "skirting_granite")
        mb.add_box(0.0, s * (y_in - 0.006), 1.12, L, 0.012, 0.025, "wood_dark")

    # Plain whitewashed concrete ceiling slab + exposed mid-corridor RCC cross-beam!
    mb.add_box(0.0, 0.0, H - 0.035, L, outer_w, 0.07, "ceiling_white")
    mb.add_box(0.0, 0.0, H - 0.14, 0.24, clear_w, 0.14, "cream_distemper")
    cb.add_box(0.0, 0.0, H - 0.04, L, outer_w, 0.08, "ceiling_white")

    # Iconic Indian 4-foot ceiling fluorescent tube-light bar (choke batten + glowing glass tube + end caps)
    for lx in (-0.82, +0.82):
        mb.add_box(lx, 0.0, H - 0.095, 1.24, 0.065, 0.045, "white_paint")
        mb.add_cylinder(lx, 0.0, H - 0.132, 0.016, 0.016, 1.18, 8, "led_cool", axis="x")
        for ex in (-0.60, +0.60):
            mb.add_box(lx + ex, 0.0, H - 0.125, 0.024, 0.045, 0.055, "plastic_grey")

    # Authentic older-apartment electrical MCB distribution & switchboard box on +Y wall + PVC conduit!
    sbx, sby = -0.68, y_in - 0.028
    mb.add_box(sbx, sby, 1.44, 0.36, 0.056, 0.44, "locker_grey")
    mb.add_box(sbx, sby - 0.030, 1.44, 0.32, 0.012, 0.38, "white_paint")
    # Row of 6 black MCB toggle breakers + red/green indicator LEDs + hazard lightning sticker
    for k in range(6):
        mb.add_box(sbx - 0.10 + k * 0.04, sby - 0.038, 1.47, 0.022, 0.018, 0.045, "metal_dark")
    mb.add_box(sbx - 0.09, sby - 0.038, 1.34, 0.04, 0.012, 0.04, "hazard_yellow")
    mb.add_cylinder(sbx + 0.08, sby - 0.036, 1.35, 0.010, 0.010, 0.010, 8, "led_red_display", axis="y")
    mb.add_cylinder(sbx + 0.12, sby - 0.036, 1.35, 0.010, 0.010, 0.010, 8, "led_green", axis="y")
    # Surface-mounted white PVC wiring conduit pipe running up from switchboard to ceiling!
    mb.add_cylinder(sbx, y_in - 0.014, 2.16, 0.012, 0.012, 1.06, 8, "white_paint", axis="z")
    mb.add_cylinder(sbx + 0.06, y_in - 0.014, 2.16, 0.012, 0.012, 1.06, 8, "white_paint", axis="z")

    # Floor directional plaque on opposite (-Y) wall + wall-mounted doorbell junction box
    mb.add_box(+0.78, -(y_in - 0.012), 1.66, 0.56, 0.018, 0.22, "locker_navy")
    mb.add_quad_decal(+0.78, -(y_in - 0.023), 1.66, 0.52, 0.19, smat, facing="+y")
    mb.add_box(-0.78, -(y_in - 0.022), 2.18, 0.14, 0.044, 0.09, "white_paint")


def build_stilt_parking_low_240cm(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Low 2.45m ceiling open-side concrete Indian stilt parking bay with tight columns,
    exposed ceiling beams & bright yellow height-clearance warning strip (6.00x5.50x2.45m)."""
    L, W, H = 6.00, 5.50, 2.45
    clear_tex = _gen_banner_texture(
        asset_dir / "stilt_height_strip.png", 1024, 160,
        bg_rgb=(246, 196, 18), border_rgb=(22, 22, 24),
        line1="LOW CEILING 2.40M  |  STILT PARKING",
        line2="NO HEAVY VEHICLES  •  CAUTION HEADROOM",
        line1_col=(18, 20, 24), line2_col=(188, 24, 20),
        hazard_stripes=True,
    )
    cmat = mb.register_material(MaterialDef("stilt_height_mat", (0.98, 0.98, 0.98), (0.30, 0.30, 0.30), 60.0, map_kd=clear_tex.name))

    # Concrete stilt floor slab + painted white parking lines + 2 concrete wheel-stopper kerbs
    mb.add_box(0.0, 0.0, 0.02, L, W, 0.04, "vdf_concrete", uv_scale=0.5)
    cb.add_box(0.0, 0.0, 0.02, L, W, 0.04, "vdf_concrete")
    for by in (-2.25, 0.0, +2.25):
        mb.add_box(-0.20, by, 0.042, 4.80, 0.09, 0.004, "white_paint")
    mb.add_box(+2.25, 0.0, 0.042, 0.09, 4.60, 0.004, "hazard_yellow")
    for wy in (-1.12, +1.12):
        mb.add_box(-2.25, wy, 0.085, 0.16, 1.56, 0.09, "concrete_raw")
        mb.add_box(-2.25, wy, 0.132, 0.16, 1.56, 0.008, "hazard_yellow")
        cb.add_box(-2.25, wy, 0.085, 0.16, 1.56, 0.09, "concrete_raw")

    # 4 tight heavy square RCC structural stilt columns at corners with iconic yellow-black safety bands!
    col_w = 0.42
    col_xs = (-2.74, +2.74)
    col_ys = (-2.48, +2.48)
    for cx in col_xs:
        for cy in col_ys:
            mb.add_box(cx, cy, 1.18, col_w, col_w, 2.28, "concrete_raw")
            cb.add_box(cx, cy, 1.18, col_w + 0.02, col_w + 0.02, 2.28, "concrete_raw")
            # Yellow & black painted hazard bands wrapping lower column (z = 0.18..1.08)
            for k in range(5):
                gz = 0.24 + k * 0.18
                gmat = "hazard_yellow" if k % 2 == 0 else "rubber_black"
                mb.add_box(cx, cy, gz, col_w + 0.012, col_w + 0.012, 0.17, gmat)

    # Low open-side concrete wheel-guard curb along outer -Y boundary edge (leaves stilt airy & open!)
    mb.add_box(0.0, -W * 0.5 + 0.09, 0.14, L - 0.85, 0.18, 0.20, "concrete_raw")
    for k in range(10):
        kx = -2.25 + k * 0.50
        mb.add_box(kx, -W * 0.5 + 0.09, 0.245, 0.48, 0.185, 0.012, "hazard_yellow" if k % 2 == 0 else "rubber_black")

    # Low exposed concrete ceiling slab (z = 2.33..2.45) + deep exposed longitudinal & transverse RCC drop beams (z = 2.08..2.33)!
    mb.add_box(0.0, 0.0, H - 0.06, L, W, 0.12, "concrete_raw", uv_scale=0.35)
    cb.add_box(0.0, 0.0, H - 0.06, L, W, 0.12, "concrete_raw")
    # Longitudinal perimeter & center drop beams
    for by in (-2.48, 0.0, +2.48):
        mb.add_box(0.0, by, 2.205, L, 0.34, 0.25, "vdf_concrete")
    # Transverse drop beams at front, mid & back (front beam carries bright yellow height strip!)
    for bx in (-2.74, 0.0, +2.74):
        mb.add_box(bx, 0.0, 2.205, 0.36, W, 0.25, "vdf_concrete")

    # Prominent yellow height-clearance warning banner along front (+X) drop beam!
    mb.add_box(+2.93, 0.0, 2.21, 0.025, 4.48, 0.24, "hazard_yellow")
    mb.add_quad_decal(+2.946, 0.0, 2.21, 4.40, 0.22, cmat, facing="+x")
    # Suspended rubber/steel height-clearance rattle strip hanging just below front beam (z = 2.03m)
    for k in range(8):
        sy = -1.96 + k * 0.56
        mb.add_box(+2.93, sy, 2.04, 0.04, 0.54, 0.06, "hazard_yellow" if k % 2 == 0 else "rubber_black")

    # Exposed stilt ceiling grey PVC rainwater drain pipe + twin caged fluorescent tube lights!
    mb.add_cylinder(0.0, -1.72, 2.24, 0.068, 0.068, L - 0.10, 10, "pipe_pvc_grey", axis="x")
    for cx in (-2.0, 0.0, +2.0):
        mb.add_cylinder(cx, -1.72, 2.24, 0.082, 0.082, 0.06, 8, "metal_dark", axis="x")
    for lx, ly in ((-1.35, +1.15), (+1.35, -1.15)):
        mb.add_box(lx, ly, 2.30, 1.24, 0.12, 0.04, "white_paint")
        mb.add_cylinder(lx, ly, 2.265, 0.016, 0.016, 1.18, 8, "led_cool", axis="x")


def build_villa_curved_road_segment(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Curved/angled tree-lined outdoor villa road segment with sidewalk curb,
    sloped villa driveway entry apron & warm garden streetlamp (8.00x5.20x3.60m)."""
    L, W, H = 8.00, 5.20, 3.60

    # Parametric gentle S/arc curve across x = -4.0..+4.0:
    # Centerline y_c(x) arcs gently by 0.62m so the road clearly curves inside the 8.0x5.2m tile!
    n_seg = 10
    xs = [-L * 0.5 + L * (i / n_seg) for i in range(n_seg + 1)]

    def yc_at(x: float) -> float:
        u = x / (L * 0.5)  # -1..+1
        return -0.22 + 0.52 * (1.0 - u * u) - 0.18 * u

    road_hw = 1.68  # 3.36m curved villa lane
    for i in range(n_seg):
        x0, x1 = xs[i], xs[i + 1]
        y0, y1 = yc_at(x0), yc_at(x1)
        xm, ym = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        seg_l = math.hypot(x1 - x0, y1 - y0)
        yaw = math.atan2(y1 - y0, x1 - x0)

        # Curved dark asphalt villa carriageway (z = 0.00..0.04)
        mb.add_box(xm, ym, 0.02, seg_l + 0.04, road_hw * 2.0, 0.04, "asphalt_road", rz=yaw)
        cb.add_box(xm, ym, 0.02, seg_l + 0.04, road_hw * 2.0, 0.04, "asphalt_road", rz=yaw)

        # Dashed yellow road center stripe + crisp white lane borders
        if i % 2 == 0:
            mb.add_box(xm, ym, 0.042, seg_l * 0.65, 0.10, 0.004, "hazard_yellow", rz=yaw)
        nx_v, ny_v = -math.sin(yaw), math.cos(yaw)
        for s in (-1.0, 1.0):
            ex = xm + nx_v * s * (road_hw - 0.10)
            ey = ym + ny_v * s * (road_hw - 0.10)
            mb.add_box(ex, ey, 0.042, seg_l + 0.02, 0.07, 0.004, "white_paint", rz=yaw)

        # +Y Sidewalk curb (alternating black-and-white Indian curb paint!) & paved villa footpath!
        # Gap for sloped driveway apron at segments i in (6, 7)!
        is_apron = i in (6, 7)
        c_mat = "white_paint" if i % 2 == 0 else "rubber_black"
        cy_pos = ym + ny_v * (road_hw + 0.08)
        cx_pos = xm + nx_v * (road_hw + 0.08)
        if not is_apron:
            mb.add_box(cx_pos, cy_pos, 0.075, seg_l + 0.04, 0.16, 0.15, c_mat, rz=yaw)
            # Paved cream/paver sidewalk slab behind curb up to y = +2.60
            fw_y = min(+W * 0.5 - 0.05, cy_pos + 0.56)
            fw_w = max(0.35, (+W * 0.5 - (cy_pos + 0.08)))
            mb.add_box(xm, (cy_pos + 0.08 + W * 0.5) * 0.5, 0.070, (x1 - x0) + 0.03, fw_w, 0.14, "vitrified_floor")
            cb.add_box(xm, (cy_pos + 0.08 + W * 0.5) * 0.5, 0.070, (x1 - x0) + 0.03, fw_w, 0.14, "vitrified_floor")
        else:
            # Sloped terracotta-paver villa driveway apron descending smoothly from footpath (z=0.14) to road (z=0.04)!
            ap_y0 = cy_pos - 0.04
            ap_y1 = +W * 0.5
            ap_mid_y = (ap_y0 + ap_y1) * 0.5
            ap_w = ap_y1 - ap_y0
            ap_ang = -math.atan2(0.10, ap_w)
            mb.add_box(xm, ap_mid_y, 0.068, (x1 - x0) + 0.03, ap_w, 0.06, "terracotta", rx=ap_ang)
            cb.add_box(xm, ap_mid_y, 0.068, (x1 - x0) + 0.03, ap_w, 0.06, "terracotta", rx=ap_ang)

        # -Y Side curb + lush green villa grass verge down to y = -2.60!
        cy_neg = ym - ny_v * (road_hw + 0.08)
        cx_neg = xm - nx_v * (road_hw + 0.08)
        mb.add_box(cx_neg, cy_neg, 0.075, seg_l + 0.04, 0.16, 0.15, c_mat, rz=yaw)
        gw = max(0.30, (cy_neg - 0.08) - (-W * 0.5))
        mb.add_box(xm, (-W * 0.5 + (cy_neg - 0.08)) * 0.5, 0.060, (x1 - x0) + 0.03, gw, 0.12, "grass_verge")
        cb.add_box(xm, (-W * 0.5 + (cy_neg - 0.08)) * 0.5, 0.060, (x1 - x0) + 0.03, gw, 0.12, "grass_verge")

    # --- Warm Ornamental Indian Villa Garden Streetlamp on +Y footpath (reaching exact z = 3.60m!) ---
    lx, ly = -2.05, +2.22
    mb.add_cylinder(lx, ly, 0.24, 0.16, 0.11, 0.24, 10, "lamp_green_iron", axis="z")
    mb.add_cylinder(lx, ly, 0.44, 0.10, 0.065, 0.20, 10, "lamp_green_iron", axis="z")
    mb.add_cylinder(lx, ly, 1.92, 0.052, 0.036, 2.80, 10, "lamp_green_iron", axis="z")
    # Decorative finial & swan-neck lamp arm overhanging toward the road (-Y)
    mb.add_sphere(lx, ly, 3.48, 0.065, 0.065, 0.12, "brass", u_segs=8, v_segs=6)
    mb.add_tube([(lx, ly, 3.24), (lx, ly - 0.26, 3.42), (lx, ly - 0.58, 3.36)], 0.022, 8, "lamp_green_iron")
    # Warm glowing hexagonal villa lantern head
    mb.add_cylinder(lx, ly - 0.58, 3.32, 0.18, 0.05, 0.12, 6, "lamp_green_iron", axis="z")
    mb.add_cylinder(lx, ly - 0.58, 3.16, 0.11, 0.15, 0.22, 6, "led_warm", axis="z")
    mb.add_cylinder(lx, ly - 0.58, 3.04, 0.06, 0.11, 0.05, 6, "lamp_green_iron", axis="z")
    cb.add_cylinder(lx, ly, 1.78, 0.12, 0.08, 3.30, 8, "lamp_green_iron", axis="z")

    # --- 2 Lush Roadside Villa Ornamental Trees along the -Y grass verge (strictly inside X=[-4,4], Y=[-2.6,2.6]) ---
    for tx, ty, th in ((-2.35, -2.06, 3.10), (+2.10, -2.06, 3.22)):
        mb.add_cylinder(tx, ty, 0.12 + th * 0.30, 0.12, 0.075, th * 0.60, 10, "bark_brown", axis="z")
        for dy, dx in ((-0.22, +0.20), (+0.22, -0.20), (0.0, +0.24)):
            mb.add_tube([(tx, ty, th * 0.54), (tx + dx, ty + dy, th * 0.78)], [0.052, 0.026], 6, "bark_brown")
        mb.add_sphere(tx, ty, th * 0.80, 0.58, 0.42, 0.44, "leaf_tulsi_dark", u_segs=10, v_segs=6)
        mb.add_sphere(tx + 0.24, ty + 0.12, th * 0.86, 0.44, 0.34, 0.36, "leaf_green", u_segs=9, v_segs=6)
        mb.add_sphere(tx - 0.24, ty - 0.08, th * 0.76, 0.40, 0.32, 0.34, "palm_frond", u_segs=8, v_segs=5)
        cb.add_cylinder(tx, ty, th * 0.35, 0.14, 0.12, th * 0.65, 8, "bark_brown", axis="z")

    # Low manicured flowering garden hedge bushes along the -Y grass verge
    for hx in (-0.30, +0.45):
        mb.add_sphere(hx, -2.22, 0.44, 0.42, 0.28, 0.32, "leaf_green", u_segs=8, v_segs=5)
        mb.add_sphere(hx + 0.12, -2.16, 0.58, 0.10, 0.10, 0.08, "bougainvillea_pink", u_segs=6, v_segs=4)


def build_villa_compound_gate_wall(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Decorative Indian villa stone-clad compound wall, pillar lamps, hinged black wrought-iron
    `g iron_gate_leaf` & overhanging purple bougainvillea foliage (5.50x0.55x2.20m)."""
    L, W, H = 5.50, 0.55, 2.20
    plaque_tex = _gen_banner_texture(
        asset_dir / "villa_plaque.png", 512, 256,
        bg_rgb=(36, 32, 30), border_rgb=(218, 178, 72),
        line1="VILLA  14", line2="DECCAN PALMS ESTATES",
        line1_col=(246, 212, 98), line2_col=(236, 232, 224),
    )
    pmat = mb.register_material(MaterialDef("villa_plaque_mat", (0.96, 0.96, 0.96), (0.55, 0.50, 0.36), 120.0, map_kd=plaque_tex.name))

    # --- Left & Right Stone-Clad Compound Wall Sections (opening x = -0.82 .. +0.82 = 1.64m gate!) ---
    wall_h = 1.66
    # Left wall: x = -2.75 .. -1.04 (len 1.71m); Right wall: x = +1.04 .. +2.75 (len 1.71m)
    for sx in (-1.895, +1.895):
        # Concrete plinth base + warm sandstone-clad wall core + dark granite coping cap!
        mb.add_box(sx, 0.0, 0.14, 1.71, 0.32, 0.28, "slate_stone_dark")
        mb.add_box(sx, 0.0, 0.92, 1.71, 0.26, 1.28, "cream_distemper")
        # Decorative stacked sandstone cladding relief panels on front (+Y) & back (-Y) faces (cleanly proud of wall core!)
        for k in range(3):
            px = sx - 0.52 + k * 0.52
            mb.add_box(px, +0.145, 0.92, 0.44, 0.028, 1.06, "sandstone_cladding")
            mb.add_box(px, -0.145, 0.92, 0.44, 0.028, 1.06, "sandstone_cladding")
        mb.add_box(sx, 0.0, wall_h - 0.04, 1.74, 0.34, 0.08, "slate_stone_dark")
        cb.add_box(sx, 0.0, wall_h * 0.5, 1.72, 0.34, wall_h, "sandstone_cladding")

    # Villa brass nameplate mounted on right compound wall (+Y street side)
    mb.add_box(+1.86, +0.16, 1.28, 0.46, 0.025, 0.24, "brass")
    mb.add_quad_decal(+1.86, +0.175, 1.28, 0.42, 0.20, pmat, facing="+y")

    # --- Two Stately Stone Gate Pillars with Warm Glowing Glass Pillar Lamps (reaching z = 2.18m!) ---
    for px in (-0.94, +0.94):
        mb.add_box(px, 0.0, 0.16, 0.44, 0.44, 0.32, "slate_stone_dark")
        mb.add_box(px, 0.0, 1.08, 0.38, 0.38, 1.52, "sandstone_cladding")
        mb.add_box(px, 0.0, 1.86, 0.46, 0.46, 0.08, "slate_stone_dark")
        # Pillar lamp pedestal + glowing warm glass globe/lantern + brass cap!
        mb.add_box(px, 0.0, 1.94, 0.18, 0.18, 0.08, "black_iron")
        mb.add_box(px, 0.0, 2.06, 0.16, 0.16, 0.18, "led_warm")
        for cx_l in (-0.08, +0.08):
            for cy_l in (-0.08, +0.08):
                mb.add_box(px + cx_l, cy_l, 2.06, 0.016, 0.016, 0.19, "black_iron")
        mb.add_cylinder(px, 0.0, 2.17, 0.13, 0.02, 0.06, 4, "black_iron", axis="z", rz=0.785)
        cb.add_box(px, 0.0, 1.05, 0.44, 0.44, 2.10, "sandstone_cladding")

    # --- Articulated Hinged Black Wrought-Iron Gate (`g iron_gate_leaf`) ---
    # Spans x = -0.74 .. +0.74 (width = 1.48m), hinged at right pillar (+0.74, 0.0)!
    hinge = (+0.74, 0.0, 0.82)
    with mb.group("iron_gate_leaf"):
        gw = 1.46
        gh = 1.54
        z0 = 0.06
        # Heavy square wrought-iron outer frame
        mb.add_box(-0.73, 0.0, z0 + gh * 0.5, 0.04, 0.04, gh, "black_iron")
        mb.add_box(+0.73, 0.0, z0 + gh * 0.5, 0.04, 0.04, gh, "black_iron")
        mb.add_box(0.0, 0.0, z0 + 0.02, gw, 0.04, 0.04, "black_iron")
        mb.add_box(0.0, 0.0, z0 + gh - 0.02, gw, 0.04, 0.04, "black_iron")
        mb.add_box(0.0, 0.0, 0.62, gw, 0.036, 0.036, "black_iron")
        mb.add_box(0.0, 0.0, 1.38, gw, 0.030, 0.030, "black_iron")
        # Lower matte-black privacy sheet panel + decorative brass diamond medallions!
        mb.add_box(0.0, 0.0, 0.34, gw - 0.06, 0.018, 0.54, "metal_dark")
        for dx_m in (-0.44, 0.0, +0.44):
            mb.add_box(dx_m, 0.0, 0.34, 0.16, 0.028, 0.16, "brass", ry=0.785)
        # 11 vertical wrought-iron pickets with spear finials along top!
        for k in range(11):
            px = -0.60 + k * 0.12
            arch_h = 0.16 * (1.0 - (px / 0.72) ** 2)
            p_top = z0 + gh + arch_h
            mb.add_cylinder(px, 0.0, (0.62 + p_top) * 0.5, 0.009, 0.009, p_top - 0.62, 6, "black_iron", axis="z")
            mb.add_cylinder(px, 0.0, p_top + 0.035, 0.018, 0.002, 0.07, 4, "brass", axis="z")
        # Arched graceful top decorative scroll rail + brass handle & hinge barrels
        arch_pts = [(-0.73 + 1.46 * (i / 10.0), 0.0, z0 + gh + 0.16 * (1.0 - ((-0.73 + 1.46 * (i / 10.0)) / 0.73) ** 2)) for i in range(11)]
        mb.add_tube(arch_pts, 0.016, 6, "black_iron")
        mb.add_box(-0.62, 0.0, 0.96, 0.08, 0.09, 0.14, "brass")
        for hz in (0.30, 1.32):
            mb.add_cylinder(+0.75, 0.0, hz, 0.016, 0.016, 0.08, 8, "steel_brushed", axis="z")

    mb.add_joint(JointSpec(
        name="iron_gate_leaf_joint",
        joint_type="revolute",
        parent_link="base_link",
        child_group="iron_gate_leaf",
        pivot=hinge,
        axis=(0.0, 0.0, 1.0),
        lower=-1.65,
        upper=1.65,
        effort=120.0,
        velocity=1.4,
    ))

    # --- Lush Overhanging Purple & Magenta Bougainvillea Foliage draping over Left Wall! ---
    rng = random.Random(605)
    # Woody twisting climber vine stems climbing & draping over wall coping
    mb.add_tube([(-2.55, -0.16, 0.08), (-2.42, -0.18, 1.05), (-2.28, -0.05, 1.72), (-1.75, +0.10, 1.78), (-1.22, +0.14, 1.66)], [0.032, 0.026, 0.022, 0.018, 0.012], 6, "bark_brown")
    mb.add_tube([(-2.05, -0.14, 1.68), (-1.92, +0.18, 1.56), (-1.82, +0.22, 1.24)], [0.020, 0.014, 0.008], 5, "bark_brown")
    # Dense foliage cushions + vibrant purple & magenta bougainvillea flower clusters (y reaches ±0.275 -> exact 0.55m W!)
    for cx, cy, cz, rx, ry, rz in (
        (-2.40, +0.06, 1.88, 0.34, 0.20, 0.24),
        (-1.95, +0.10, 1.94, 0.38, 0.18, 0.25),
        (-1.50, +0.08, 1.86, 0.34, 0.19, 0.24),
        (-2.12, +0.18, 1.54, 0.26, 0.10, 0.24),
        (-1.62, +0.18, 1.52, 0.24, 0.10, 0.22),
    ):
        mb.add_sphere(cx, cy, cz, rx, ry, rz, "leaf_tulsi_dark", u_segs=8, v_segs=5)
        for _ in range(5):
            bx = cx + rng.uniform(-rx * 0.85, rx * 0.85)
            by = cy + rng.uniform(-ry * 0.65, ry * 0.85)
            bz = cz + rng.uniform(-rz * 0.70, rz * 0.85)
            bmat = "bougainvillea_purple" if rng.random() < 0.65 else "bougainvillea_pink"
            mb.add_sphere(bx, by, bz, 0.068, 0.058, 0.058, bmat, u_segs=7, v_segs=5)
    for _ in range(18):
        lx = rng.uniform(-2.65, -1.18)
        ly = rng.uniform(+0.10, +0.24)
        lz = rng.uniform(1.36, 2.08)
        _add_diamond_leaf(mb, (lx, ly, lz), 0.11, 0.052, 0.012, rng.uniform(-0.3, 0.3), rng.uniform(0.2, 0.9), rng.uniform(-0.8, 0.8), "leaf_green")


def build_multi_lift_bank_6door(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Grand luxury marble 6-door elevator hall with glowing floor-arrival indicator triangles
    above all 6 doors & sliding `g lift_a_door`, `g lift_b_door` (9.60x2.60x3.20m)."""
    L, W, H = 9.60, 2.60, 3.20
    # 6 luxury elevator bays side-by-side along X: bay spacing = 1.56m -> 6 * 1.56 = 9.36m + 0.12m end pilasters = 9.60m!
    # Lift facade wall sits along y = -0.92 (shaft pockets back to y = -1.30); grand mirror-marble waiting hall spans y = -0.92..+1.30!
    wall_y = -0.88
    bay_centers = [-3.90, -2.34, -0.78, +0.78, +2.34, +3.90]
    door_open_w = 1.04
    door_h = 2.22

    kiosk_tex = _gen_banner_texture(
        asset_dir / "dispatch_kiosk.png", 256, 384,
        bg_rgb=(16, 22, 34), border_rgb=(218, 178, 76),
        line1="SELECT FLOOR", line2="A • B • C • D • E • F",
        line1_col=(246, 212, 98), line2_col=(148, 226, 255),
    )
    kmat = mb.register_material(MaterialDef("dispatch_kiosk_mat", (0.98, 0.98, 0.98), (0.60, 0.60, 0.65), 140.0, map_kd=kiosk_tex.name))

    # Grand mirror-polished Italian marble waiting hall floor + dark Emperador marble inlay borders!
    mb.add_box(0.0, 0.0, 0.02, L, W, 0.04, "marble_polished", uv_scale=0.5)
    cb.add_box(0.0, 0.0, 0.02, L, W, 0.04, "marble_polished")
    mb.add_box(0.0, +1.14, 0.042, L - 0.12, 0.22, 0.004, "emperador_marble")
    mb.add_box(0.0, -0.68, 0.042, L - 0.12, 0.18, 0.004, "emperador_marble")

    # Grand marble piers between the 6 lift openings + upper continuous marble fascia (z = 2.22..3.20)!
    pier_xs = [-4.68, -3.12, -1.56, 0.0, +1.56, +3.12, +4.68]
    for idx, px in enumerate(pier_xs):
        pw = 0.24 if idx in (0, 6) else 0.52
        mb.add_box(px, wall_y, 1.13, pw, 0.26, 2.22, "marble_polished")
        # Decorative golden vertical inlay trim strip on interior piers
        if 0 < idx < 6:
            mb.add_box(px, wall_y + 0.135, 1.13, 0.035, 0.010, 2.16, "luxury_gold_trim")
            # Destination-dispatch touch screen kiosk on piers 1, 3, 5!
            if idx in (1, 3, 5):
                mb.add_box(px, wall_y + 0.145, 1.24, 0.22, 0.024, 0.34, "metal_dark")
                mb.add_quad_decal(px, wall_y + 0.159, 1.24, 0.18, 0.28, kmat, facing="+y")

    # Upper luxury marble fascia frieze above all 6 doors (z = 2.22..3.04) + Emperador header band
    mb.add_box(0.0, wall_y, 2.63, L, 0.26, 0.82, "marble_polished")
    mb.add_box(0.0, wall_y + 0.135, 2.24, L, 0.025, 0.06, "luxury_gold_trim")
    # Rear lift-shaft enclosure backing wall (y = -1.26) so open lifts show backlit cabin interior!
    mb.add_box(0.0, -1.26, H * 0.5, L, 0.08, H, "emperador_marble")
    cb.add_box(0.0, -1.06, H * 0.5, L, 0.44, H, "marble_polished")

    # Luxury coffered gypsum ceiling (z = 3.04..3.20) with recessed golden LED cove & 6 bay downlights!
    mb.add_box(0.0, 0.0, H - 0.08, L, W, 0.16, "ceiling_white")
    cb.add_box(0.0, 0.0, H - 0.08, L, W, 0.16, "ceiling_white")
    mb.add_box(0.0, +1.08, 3.00, L, 0.44, 0.08, "ceiling_white")
    mb.add_box(0.0, +0.85, 3.03, L, 0.02, 0.025, "led_warm")

    # Build all 6 elevator bays: beveled marble surround, grooved sill, glowing arrival indicator triangles & doors!
    # Bay index 1 -> `g lift_a_door`, Bay index 4 -> `g lift_b_door`, others static closed brushed-champagne doors!
    for idx, bx in enumerate(bay_centers):
        # Grooved brushed-steel sill + dark recessed reveal frame
        mb.add_box(bx, wall_y + 0.02, 0.044, door_open_w, 0.18, 0.012, "steel_chequered")
        for s in (-1.0, 1.0):
            mb.add_box(bx + s * (door_open_w * 0.5 + 0.02), wall_y + 0.11, 1.13, 0.04, 0.06, door_h, "emperador_marble")
        mb.add_box(bx, wall_y + 0.11, door_h + 0.02, door_open_w + 0.08, 0.06, 0.04, "emperador_marble")

        # Glowing ceiling downlight centered in front of each lift door
        mb.add_cylinder(bx, +0.20, 3.035, 0.085, 0.085, 0.015, 10, "luxury_gold_trim", axis="z")
        mb.add_cylinder(bx, +0.20, 3.028, 0.068, 0.068, 0.010, 10, "led_warm", axis="z")

        # --- Glowing Hall-Lantern Arrival Indicator Triangles above EVERY lift door (z = 2.54)! ---
        mb.add_box(bx, wall_y + 0.148, 2.54, 0.54, 0.028, 0.24, "metal_dark")
        # Bold glowing UP/DOWN 3D luminous arrival triangles + glowing gold trim frame
        up_lit = idx in (1, 3, 4)
        dn_lit = idx in (0, 2, 5)
        up_tri = [(bx - 0.20, 2.46), (bx - 0.04, 2.46), (bx - 0.12, 2.62)]
        dn_tri = [(bx + 0.04, 2.62), (bx + 0.20, 2.62), (bx + 0.12, 2.46)]
        mb.add_prism(up_tri, wall_y + 0.162, wall_y + 0.180, "led_green" if up_lit else "plastic_grey", axis="y")
        mb.add_prism(dn_tri, wall_y + 0.162, wall_y + 0.180, "amber_signal" if dn_lit else "plastic_grey", axis="y")

        # Lift doors (double center-parting leaves)
        def _emit_bay_doors(cx: float) -> None:
            for side_s in (-1.0, 1.0):
                dx_leaf = cx + side_s * 0.258
                mb.add_box(dx_leaf, wall_y - 0.02, 1.13, 0.510, 0.038, door_h - 0.02, "champagne_metal")
                # Vertical mirror-polished luxury accent strip on door panel
                mb.add_box(dx_leaf, wall_y + 0.002, 1.13, 0.14, 0.008, door_h - 0.12, "mirror_glass")
                edge_x = dx_leaf - side_s * 0.250
                mb.add_box(edge_x, wall_y - 0.02, 1.13, 0.012, 0.044, door_h - 0.02, "rubber_black")

        if idx == 1:
            # Backlit luxury cabin visible inside when `lift_a_door` slides open!
            mb.add_box(bx, -1.16, 1.15, 0.96, 0.02, 2.15, "mirror_glass")
            mb.add_box(bx, -1.08, 2.18, 0.96, 0.24, 0.03, "led_warm")
            with mb.group("lift_a_door"):
                _emit_bay_doors(bx)
            mb.add_joint(JointSpec("lift_a_door_joint", "prismatic", "base_link", "lift_a_door", (bx, wall_y - 0.02, 1.13), (1.0, 0.0, 0.0), 0.0, 0.56, 140.0, 0.6))
        elif idx == 4:
            mb.add_box(bx, -1.16, 1.15, 0.96, 0.02, 2.15, "mirror_glass")
            mb.add_box(bx, -1.08, 2.18, 0.96, 0.24, 0.03, "led_warm")
            with mb.group("lift_b_door"):
                _emit_bay_doors(bx)
            mb.add_joint(JointSpec("lift_b_door_joint", "prismatic", "base_link", "lift_b_door", (bx, wall_y - 0.02, 1.13), (1.0, 0.0, 0.0), 0.0, 0.56, 140.0, 0.6))
        else:
            _emit_bay_doors(bx)


def build_revolving_glass_lobby_door(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Luxury 4-wing curved transparent glass revolving door (`g glass_rotor`) inside a brass/steel
    circular drum + adjacent accessible flat side pass-door frame (2.80x2.80x2.60m)."""
    L, W, H = 2.80, 2.80, 2.60
    sign_tex = _gen_banner_texture(
        asset_dir / "side_door_sign.png", 512, 192,
        bg_rgb=(18, 72, 148), border_rgb=(255, 255, 255),
        line1="ACCESSIBLE SIDE DOOR", line2="WHEELCHAIRS • PRAMS • ROBOTS",
        line1_col=(255, 255, 255), line2_col=(250, 224, 72),
    )
    smat = mb.register_material(MaterialDef("side_door_sign_mat", (0.98, 0.98, 0.98), (0.35, 0.35, 0.35), 80.0, map_kd=sign_tex.name))

    # Marble lobby floor plinth spanning exact 2.80 x 2.80m + dark coir welcome strips at ±X approaches!
    mb.add_box(0.0, 0.0, 0.015, L, W, 0.03, "marble_polished", uv_scale=0.6)
    cb.add_box(0.0, 0.0, 0.015, L, W, 0.03, "marble_polished")
    for sx in (-1.22, +1.22):
        mb.add_box(sx, -0.45, 0.032, 0.32, 1.24, 0.006, "coir_mat")

    # Circular drum centered at (cx=0.0, cy=-0.46), outer radius R=0.92m -> spans y = -1.38 .. +0.46!
    dcx, dcy = 0.0, -0.46
    R_drum = 0.92
    z_canopy_lo = 2.22
    z_canopy_hi = 2.60

    # Circular brushed-brass floor guide ring under drum
    mb.add_torus(dcx, dcy, 0.032, R_drum, 0.016, 24, 6, "luxury_gold_trim", axis="z")

    # Two curved 104° transparent glass cylinder-arc drum side walls (on +Y and -Y sides, open along ±X!)
    for arc_center_deg in (90.0, 270.0):
        n_arc = 10
        a0 = math.radians(arc_center_deg - 52.0)
        a1 = math.radians(arc_center_deg + 52.0)
        for i in range(n_arc):
            th0 = a0 + (a1 - a0) * (i / n_arc)
            th1 = a0 + (a1 - a0) * ((i + 1) / n_arc)
            thm = 0.5 * (th0 + th1)
            seg_w = 2.0 * R_drum * math.sin(0.5 * (th1 - th0)) + 0.008
            mx = dcx + R_drum * math.cos(thm)
            my = dcy + R_drum * math.sin(thm)
            rz = thm
            # Lower brass kick plinth arc (z = 0.03..0.14)
            mb.add_box(mx, my, 0.085, 0.042, seg_w, 0.11, "luxury_gold_trim", rz=rz)
            # Curved transparent tempered glass arc wall (z = 0.14..2.22)
            mb.add_box(mx, my, 1.18, 0.018, seg_w, 2.08, "glass_clear", rz=rz)
            # Frosted mid-height safety manifestation band (z = 1.00..1.18)
            mb.add_box(mx, my, 1.09, 0.022, seg_w, 0.18, "glass_frosted", rz=rz)
            if i in (0, n_arc // 2, n_arc - 1):
                cb.add_box(mx, my, 1.12, 0.06, seg_w * 2.2, 2.20, "glass_clear", rz=rz)
        # Heavy vertical brushed-brass edge mullions framing the curved drum throat openings!
        for th_e in (a0, a1):
            ex = dcx + R_drum * math.cos(th_e)
            ey = dcy + R_drum * math.sin(th_e)
            mb.add_cylinder(ex, ey, 1.12, 0.034, 0.034, 2.20, 10, "luxury_gold_trim", axis="z")

    # Grand circular overhead brass-and-steel mechanical drum canopy (z = 2.22..2.60m!)
    mb.add_cylinder(dcx, dcy, (z_canopy_lo + z_canopy_hi) * 0.5, R_drum + 0.05, R_drum + 0.05, z_canopy_hi - z_canopy_lo, 24, "steel_brushed", axis="z")
    mb.add_torus(dcx, dcy, z_canopy_lo + 0.02, R_drum + 0.05, 0.022, 24, 6, "luxury_gold_trim", axis="z")
    mb.add_torus(dcx, dcy, z_canopy_hi - 0.02, R_drum + 0.05, 0.022, 24, 6, "luxury_gold_trim", axis="z")
    # 4 recessed warm ceiling spotlights inside drum canopy soffit
    for k in range(4):
        ang = k * (math.pi * 0.5) + math.pi * 0.25
        mb.add_cylinder(dcx + math.cos(ang) * 0.48, dcy + math.sin(ang) * 0.48, z_canopy_lo - 0.005, 0.06, 0.06, 0.012, 10, "led_warm", axis="z")
    cb.add_cylinder(dcx, dcy, (z_canopy_lo + z_canopy_hi) * 0.5, R_drum + 0.05, R_drum + 0.05, z_canopy_hi - z_canopy_lo, 12, "steel_brushed", axis="z")

    # --- Adjacent Accessible Flat Side Pass-Door Frame on +Y side (y = +0.46 .. +1.40 = 0.94m wide!) ---
    side_y0, side_y1 = +0.46, +1.38
    side_yc = (side_y0 + side_y1) * 0.5
    side_w = side_y1 - side_y0  # 0.92m
    # Brushed steel & brass architectural pass-door jambs + overhead header transom connected seamlessly to drum!
    mb.add_box(0.0, side_y0 + 0.03, H * 0.5, 0.14, 0.06, H, "steel_brushed")
    mb.add_box(0.0, side_y1 - 0.03, H * 0.5, 0.14, 0.06, H, "steel_brushed")
    mb.add_box(0.0, side_yc, 2.41, 0.16, side_w, 0.38, "steel_brushed")
    mb.add_box(0.0, side_yc, 2.22, 0.17, side_w, 0.03, "luxury_gold_trim")
    # Blue "ACCESSIBLE SIDE DOOR" signboard on header transom (facing +X & -X)
    mb.add_quad_decal(+0.085, side_yc, 2.41, 0.78, 0.24, smat, facing="+x")
    mb.add_quad_decal(-0.085, side_yc, 2.41, 0.78, 0.24, smat, facing="-x")
    # Flat hinged accessible glass side door leaf (slightly ajar 15° or framed cleanly with push bar!)
    mb.add_box(0.0, side_yc, 1.12, 0.016, side_w - 0.14, 2.14, "glass_clear")
    mb.add_box(0.0, side_yc, 1.08, 0.020, side_w - 0.14, 0.16, "glass_frosted")
    mb.add_box(0.0, side_yc, 0.07, 0.030, side_w - 0.14, 0.08, "luxury_gold_trim")
    mb.add_box(0.0, side_yc, 2.16, 0.030, side_w - 0.14, 0.07, "luxury_gold_trim")
    for fx in (-0.055, +0.055):
        mb.add_cylinder(fx, side_y0 + 0.16, 1.06, 0.015, 0.015, 0.56, 8, "luxury_gold_trim", axis="z")
    cb.add_box(0.0, side_y1 - 0.03, H * 0.5, 0.16, 0.08, H, "steel_brushed")
    cb.add_box(0.0, side_yc, 2.41, 0.16, side_w, 0.38, "steel_brushed")

    # --- Articulated 4-Wing Rotating Glass Door Core (`g glass_rotor`) ---
    with mb.group("glass_rotor"):
        # Central polished brass & stainless steel vertical drive column
        mb.add_cylinder(dcx, dcy, 1.125, 0.072, 0.072, 2.19, 14, "luxury_gold_trim", axis="z")
        # 4 orthogonal framed glass wings (angled at 35° for dramatic silhouette)
        wing_len = R_drum - 0.11  # 0.81m
        for k in range(4):
            ang = math.radians(35.0 + k * 90.0)
            ca, sa = math.cos(ang), math.sin(ang)
            wx = dcx + ca * (0.07 + wing_len * 0.5)
            wy = dcy + sa * (0.07 + wing_len * 0.5)
            # Clear tempered glass wing + frosted waist strip
            mb.add_box(wx, wy, 1.125, wing_len, 0.016, 2.12, "glass_clear", rz=ang)
            mb.add_box(wx, wy, 1.08, wing_len, 0.020, 0.16, "glass_frosted", rz=ang)
            # Top & bottom brass channel rails + black outer vertical weather brush seal!
            mb.add_box(wx, wy, 0.075, wing_len, 0.030, 0.08, "luxury_gold_trim", rz=ang)
            mb.add_box(wx, wy, 2.175, wing_len, 0.030, 0.07, "luxury_gold_trim", rz=ang)
            tip_x = dcx + ca * (0.07 + wing_len)
            tip_y = dcy + sa * (0.07 + wing_len)
            mb.add_box(tip_x, tip_y, 1.125, 0.028, 0.028, 2.14, "rubber_black", rz=ang)
            # Horizontal brass push-bars on both faces of every wing
            for s in (-1.0, 1.0):
                px = wx - sa * s * 0.048
                py = wy + ca * s * 0.048
                mb.add_cylinder(px, py, 1.06, 0.014, 0.014, wing_len * 0.72, 8, "luxury_gold_trim", axis="x", rz=ang)

    mb.add_joint(JointSpec(
        name="glass_rotor_joint",
        joint_type="continuous",
        parent_link="base_link",
        child_group="glass_rotor",
        pivot=(dcx, dcy, 1.125),
        axis=(0.0, 0.0, 1.0),
        lower=-6.283,
        upper=6.283,
        effort=90.0,
        velocity=0.8,
    ))


def build_b3_spiral_helix_ramp(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Curved/angled steep 1:8 underground B3 spiral helix ramp retaining walls with yellow-black
    reflective chevron hazard panels & steel W-beam guard rails (10.0x6.20x3.40m)."""
    L, W, H = 10.0, 6.20, 3.40
    chev_tex = _gen_chevron_panel_tex(asset_dir / "helix_chevron.png")
    chev_mat = mb.register_material(MaterialDef("helix_chevron_mat", (0.98, 0.98, 0.98), (0.50, 0.50, 0.45), 110.0, map_kd=chev_tex.name))

    # Sweeping circular/helical arc tuned to exact 10.0m x 6.20m footprint (<3% raw_dev!):
    # R_in = 5.45m, R_out = 9.35m (road_w = 3.90m, wall_t = 0.26m -> R_outer_wall = 9.61m)
    # arc_span = 62° -> X = 2 * 9.61 * sin(31°) = 9.90m! Y = 9.61 - 5.19 * cos(31°) = 5.16m (+ curved overhang ~ 6.1m!)
    n_seg = 12
    road_w = 4.05
    wall_t = 0.26
    R_mid = 7.42
    R_in = R_mid - road_w * 0.5   # 5.395m
    R_out = R_mid + road_w * 0.5  # 9.445m
    arc_span = math.radians(63.0)
    ang0 = math.pi * 0.5 + arc_span * 0.5
    ang1 = math.pi * 0.5 - arc_span * 0.5
    cy_arc = -7.00
    z_lo, z_hi = 0.06, 1.38  # Steep 1:8 underground helix ramp rise!

    def pt_arc(r: float, th: float, z: float) -> Vec3:
        return (r * math.cos(th), cy_arc + r * math.sin(th), z)

    for i in range(n_seg):
        t0 = i / n_seg
        t1 = (i + 1) / n_seg
        tm = 0.5 * (t0 + t1)
        th0 = ang0 + (ang1 - ang0) * t0
        th1 = ang0 + (ang1 - ang0) * t1
        thm = 0.5 * (th0 + th1)
        z0 = z_lo + (z_hi - z_lo) * t0
        z1 = z_lo + (z_hi - z_lo) * t1
        zm = 0.5 * (z0 + z1)

        # Curved sloped ramp deck quad-prism (top surface + solid under-slab down to z=0 for clean stability)
        p_in0 = pt_arc(R_in, th0, z0)
        p_out0 = pt_arc(R_out, th0, z0)
        p_out1 = pt_arc(R_out, th1, z1)
        p_in1 = pt_arc(R_in, th1, z1)
        b_in0 = pt_arc(R_in, th0, 0.0)
        b_out0 = pt_arc(R_out, th0, 0.0)
        b_out1 = pt_arc(R_out, th1, 0.0)
        b_in1 = pt_arc(R_in, th1, 0.0)

        # Ramp top wearing course + sloped side faces + bottom
        mb.add_quad("ramp_concrete", p_in0, p_in1, p_out1, p_out0, (0.0, t0 * 4), (0.0, t1 * 4), (2.0, t1 * 4), (2.0, t0 * 4))
        mb.add_quad("vdf_concrete", b_in0, b_out0, b_out1, b_in1)
        cb.add_quad("ramp_concrete", p_in0, p_in1, p_out1, p_out0)
        if i == 0:
            mb.add_quad("vdf_concrete", b_in0, p_in0, p_out0, b_out0)
        if i == n_seg - 1:
            mb.add_quad("vdf_concrete", b_out1, p_out1, p_in1, b_in1)

        # Transverse anti-skid concrete grip rib + dashed yellow centerline following the helix slope!
        seg_len = R_mid * abs(th1 - th0)
        tang_yaw = thm - math.pi * 0.5
        slope_ry = -math.atan2(z1 - z0, seg_len)
        cm = pt_arc(R_mid, thm, zm + 0.012)
        mb.add_box(cm[0], cm[1], cm[2], 0.08, road_w - 0.50, 0.018, "vdf_concrete", ry=slope_ry, rz=tang_yaw)
        if i % 2 == 0:
            mb.add_box(cm[0], cm[1], cm[2] + 0.004, seg_len * 0.62, 0.12, 0.008, "hazard_yellow", ry=slope_ry, rz=tang_yaw)

        # Curved Outer & Inner Retaining Walls rising cleanly to z = 3.40m (tunnel soffit height!)
        w_top = H
        for r_w0, r_w1, is_outer in ((R_out, R_out + wall_t, True), (R_in - wall_t, R_in, False)):
            w_a0, w_a1 = pt_arc(r_w0, th0, 0.0), pt_arc(r_w0, th1, 0.0)
            w_b0, w_b1 = pt_arc(r_w1, th0, 0.0), pt_arc(r_w1, th1, 0.0)
            t_a0, t_a1 = pt_arc(r_w0, th0, w_top), pt_arc(r_w0, th1, w_top)
            t_b0, t_b1 = pt_arc(r_w1, th0, w_top), pt_arc(r_w1, th1, w_top)
            # Inner & outer wall faces + top coping
            mb.add_quad("concrete_raw", w_a0, w_a1, t_a1, t_a0)
            mb.add_quad("concrete_raw", w_b1, w_b0, t_b0, t_b1)
            mb.add_quad("concrete_raw", t_a0, t_a1, t_b1, t_b0)
            if i == 0:
                mb.add_quad("concrete_raw", w_b0, w_a0, t_a0, t_b0)
            if i == n_seg - 1:
                mb.add_quad("concrete_raw", w_a1, w_b1, t_b1, t_a1)
            cb.add_quad("concrete_raw", w_a0, w_a1, t_a1, t_a0)

            # Concrete safety wheel curb along wall base + heavy galvanized W-beam steel guard rail!
            r_curb = R_out - 0.12 if is_outer else R_in + 0.12
            kc = pt_arc(r_curb, thm, zm + 0.11)
            mb.add_box(kc[0], kc[1], kc[2], seg_len + 0.08, 0.22, 0.22, "hazard_yellow" if i % 2 == 0 else "rubber_black", ry=slope_ry, rz=tang_yaw)

            r_rail = R_out - 0.14 if is_outer else R_in + 0.14
            rc = pt_arc(r_rail, thm, zm + 0.62)
            mb.add_box(rc[0], rc[1], rc[2], seg_len + 0.08, 0.06, 0.22, "steel_brushed", ry=slope_ry, rz=tang_yaw)
            # Galvanized steel vertical guard-rail stanchion posts
            p_post = pt_arc(r_rail, th0, z0 + 0.38)
            mb.add_box(p_post[0], p_post[1], p_post[2], 0.08, 0.08, 0.72, "metal_dark", rz=tang_yaw)

        # Prominent Reflective Yellow-Black Chevron Hazard Panels mounted along blind OUTER helix curve!
        # Bold 3D alternating yellow & black hazard strips + crisp chevron PNG decal so they pop in every renderer!
        if i % 2 == 1:
            ch_pos = pt_arc(R_out - 0.045, thm, zm + 1.24)
            mb.add_box(ch_pos[0], ch_pos[1], ch_pos[2], 1.18, 0.036, 0.52, "hazard_yellow", ry=slope_ry, rz=tang_yaw)
            # Bold 3D diagonal black chevron stripes on the visible inward face
            for s_off in (-0.36, 0.0, +0.36):
                tx_v, ty_v = math.cos(tang_yaw), math.sin(tang_yaw)
                nx_in, ny_in = -math.cos(thm), -math.sin(thm)
                sx_c = ch_pos[0] + tx_v * s_off + nx_in * 0.022
                sy_c = ch_pos[1] + ty_v * s_off + ny_in * 0.022
                mb.add_box(sx_c, sy_c, ch_pos[2] + 0.09, 0.14, 0.014, 0.28, "rubber_black", ry=slope_ry + 0.48, rz=tang_yaw)
                mb.add_box(sx_c, sy_c, ch_pos[2] - 0.09, 0.14, 0.014, 0.28, "rubber_black", ry=slope_ry - 0.48, rz=tang_yaw)
            mb.add_quad_decal(
                ch_pos[0] - math.cos(thm) * 0.020,
                ch_pos[1] - math.sin(thm) * 0.020,
                ch_pos[2],
                1.14, 0.48, chev_mat, facing="-y", ry=slope_ry, rz=tang_yaw,
            )

        # Overhead concrete tunnel cross-ribs & cellar LED strip lights every 4 segments!
        if i in (2, 6, 10):
            rib_c = pt_arc(R_mid, thm, H - 0.18)
            mb.add_box(rib_c[0], rib_c[1], rib_c[2], 0.42, road_w + 2 * wall_t, 0.34, "vdf_concrete", rz=tang_yaw)
            mb.add_box(rib_c[0], rib_c[1], rib_c[2] - 0.20, 0.14, 1.35, 0.05, "led_cool", rz=tang_yaw)

    # Curved red fire-sprinkler pipe hugging the upper outer wall
    pipe_pts = [pt_arc(R_out - 0.16, ang0 + (ang1 - ang0) * (k / 10.0), H - 0.42) for k in range(11)]
    mb.add_tube(pipe_pts, 0.055, 8, "pipe_fire_red")


# =============================================================================
# 4. CATEGORY 2: PROPS SOCIETY v6 BUILDERS (8 ASSETS, <= 4,000 TRIS EACH)
# =============================================================================
def build_convex_blind_corner_mirror(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Galvanized steel pole + iconic bright-orange hooded circular reflective convex traffic mirror (0.55x0.72x2.35m)."""
    # Heavy square bolted steel base plate & 4 hex anchor bolts at Z=0
    px = -0.10
    mb.add_box(px, 0.0, 0.014, 0.26, 0.26, 0.028, "steel_brushed")
    for bx in (-0.09, +0.09):
        for by in (-0.09, +0.09):
            mb.add_cylinder(px + bx, by, 0.036, 0.012, 0.012, 0.022, 6, "metal_dark", axis="z")
    mb.add_cylinder(px, 0.0, 0.075, 0.075, 0.055, 0.10, 10, "steel_brushed", axis="z")

    # Tall galvanized steel pole (z = 0.03..2.06m) with alternating yellow-black reflective safety collar bands!
    mb.add_cylinder(px, 0.0, 1.045, 0.038, 0.036, 2.03, 12, "steel_brushed", axis="z")
    mb.add_sphere(px, 0.0, 2.065, 0.042, 0.042, 0.032, "rubber_black", u_segs=8, v_segs=5)
    for k in range(4):
        bz = 0.84 + k * 0.14
        mb.add_cylinder(px, 0.0, bz, 0.040, 0.040, 0.13, 12, "hazard_yellow" if k % 2 == 0 else "rubber_black", axis="z", caps=False)

    # Rear galvanized mounting clamp collar & angled swivel bracket holding mirror tilted 8° downward facing +X!
    mz = 1.98
    tilt = 0.14  # Tilted gently down toward approaching robot on +X!
    mb.add_cylinder(px, 0.0, mz, 0.052, 0.052, 0.12, 10, "metal_dark", axis="z")
    mb.add_tube([(px, 0.0, mz), (px + 0.16, 0.0, mz + 0.01)], 0.022, 8, "metal_dark")
    mb.add_tube([(px, 0.0, mz - 0.22), (px + 0.14, 0.0, mz - 0.04)], 0.014, 6, "metal_dark")

    # Iconic bright-orange circular polycarbonate mirror housing (diameter = 0.72m -> y = -0.36..+0.36, top = 2.35m!)
    mx = px + 0.18
    mb.add_cylinder(mx, 0.0, mz, 0.355, 0.335, 0.09, 20, "convex_mirror_orange", axis="x", ry=tilt)
    # Prominent curved protruding bright-orange weather/glare visor hood over upper 180° arc (exact 0.55m X depth!)
    n_hood = 10
    for i in range(n_hood):
        a0 = -0.05 + (math.pi + 0.10) * (i / n_hood)
        a1 = -0.05 + (math.pi + 0.10) * ((i + 1) / n_hood)
        am = 0.5 * (a0 + a1)
        seg_len = 2.0 * 0.350 * math.sin(0.5 * (a1 - a0)) + 0.010
        ly = 0.344 * math.cos(am)
        lz = 0.344 * math.sin(am)
        p_loc = _rot_xyz((+0.10, ly, lz), 0.0, tilt, 0.0)
        mb.add_box(mx + p_loc[0], p_loc[1], mz + p_loc[2], 0.19, seg_len, 0.026, "convex_mirror_orange", rx=am - math.pi * 0.5, ry=tilt)

    # Dark rubber lens gasket ring + gleaming domed spherical-cap convex mirror lens facing +X!
    g_pos = _vadd(_rot_xyz((+0.042, 0.0, 0.0), 0.0, tilt, 0.0), (mx, 0.0, mz))
    mb.add_torus(g_pos[0], g_pos[1], g_pos[2], 0.315, 0.018, 20, 6, "rubber_black", axis="x", rot=(0.0, tilt, 0.0))
    mb.add_sphere(g_pos[0] + 0.01, g_pos[1], g_pos[2], 0.13, 0.31, 0.31, "mirror_glass", u_segs=16, v_segs=10, rot=(0.0, tilt, 0.0))

    cb.add_cylinder(px, 0.0, 1.04, 0.06, 0.06, 2.08, 8, "steel_brushed", axis="z")
    cb.add_box(mx + 0.05, 0.0, mz, 0.34, 0.72, 0.72, "convex_mirror_orange")


def build_lawn_sprinkler_water_spray(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Ground brass/green oscillating lawn sprinkler + glistening translucent fan of water spray droplets (1.80x1.80x0.55m)."""
    # --- Central Oscillating Lawn Sprinkler Body sitting on Z=0 ---
    # Twin curved dark-green tubular metal sled base runners
    for s in (-1.0, 1.0):
        mb.add_tube([(-0.18, s * 0.14, 0.016), (-0.12, s * 0.14, 0.012), (+0.12, s * 0.14, 0.012), (+0.18, s * 0.14, 0.016)], 0.011, 6, "sprinkler_lime")
    mb.add_cylinder(-0.14, 0.0, 0.016, 0.010, 0.010, 0.28, 6, "sprinkler_lime", axis="y")
    mb.add_cylinder(+0.14, 0.0, 0.016, 0.010, 0.010, 0.28, 6, "sprinkler_lime", axis="y")
    # Lime-green motor gearbox dome on -X side & swivel support tower on +X side
    mb.add_box(-0.14, 0.0, 0.052, 0.10, 0.11, 0.072, "sprinkler_lime")
    mb.add_cylinder(-0.14, 0.0, 0.078, 0.036, 0.032, 0.032, 10, "plastic_dark", axis="z")
    mb.add_box(+0.14, 0.0, 0.048, 0.045, 0.06, 0.064, "sprinkler_lime")
    # Brass quick-connect garden hose coupling + short green hose tail feeding into sprinkler!
    mb.add_cylinder(-0.22, 0.0, 0.042, 0.022, 0.020, 0.06, 8, "brass", axis="x")
    mb.add_tube([(-0.25, 0.0, 0.040), (-0.42, -0.06, 0.022), (-0.64, -0.14, 0.016)], 0.014, 6, "hose_green")
    # Oscillating curved aluminum/brass perforated spray bar spanning x = -0.11..+0.12
    bar_pts = [(-0.11, 0.0, 0.078), (-0.05, 0.0, 0.102), (0.0, 0.0, 0.110), (+0.05, 0.0, 0.102), (+0.11, 0.0, 0.078)]
    mb.add_tube(bar_pts, 0.011, 8, "brass")

    # --- Glistening Translucent Fan of 9 Parabolic Water Spray Jets + Airborne Droplets (~3100 tris, ample budget margin!) ---
    n_jets = 9
    for j in range(n_jets):
        u = (j / (n_jets - 1)) * 2.0 - 1.0  # -1..+1
        x_start = u * 0.095
        z_start = 0.110 - 0.026 * (u * u)
        for side_y in (-1.0, 1.0):
            x_end = u * 0.88
            y_end = side_y * (0.88 - 0.18 * (u * u))
            z_peak = 0.54 - 0.07 * abs(u)
            jet_pts: list[Vec3] = []
            radii: list[float] = []
            for k in range(6):
                t = k / 5.0
                px = x_start + (x_end - x_start) * t
                py = y_end * t
                pz = z_start * (1.0 - t) + 0.012 * t + 4.0 * t * (1.0 - t) * (z_peak - 0.06)
                jet_pts.append((px, py, max(0.008, pz)))
                radii.append(0.004 + 0.014 * t)
            mb.add_tube(jet_pts, radii, 5, "water_spray_mist", cap_start=True, cap_end=False)
            mb.add_sphere(x_end * 0.86, y_end * 0.86, 0.14, 0.026, 0.026, 0.028, "water_spray_mist", u_segs=6, v_segs=4)
            mb.add_sphere(x_end, y_end, 0.016, 0.032, 0.032, 0.014, "water_spray_mist", u_segs=6, v_segs=4)

    # Subtle glistening wet mist ring on ground (diameter 1.80m, z = 0.003m)
    mb.add_cylinder(0.0, 0.0, 0.003, 0.90, 0.90, 0.004, 20, "water_spray_mist", axis="z")

    cb.add_box(0.0, 0.0, 0.055, 0.40, 0.30, 0.11, "sprinkler_lime")


def build_deep_flood_water_hazard(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """3.6x2.8m deep (8cm) murky brown-blue monsoon flood pool with ripple surface & floating leaf debris (3.60x2.80x0.08m)."""
    L, W, H = 3.60, 2.80, 0.08
    flood_tex = _gen_flood_water_tex(asset_dir / "flood_water.png")
    fmat = mb.register_material(MaterialDef("flood_water_tex_mat", (0.82, 0.86, 0.86), (0.94, 0.96, 0.98), 320.0, d=0.88, map_kd=flood_tex.name))

    # Organic irregular 24-vertex monsoon puddle shoreline polygon (natural contour, not a harsh box!)
    n_ring = 24
    rx_base, ry_base = L * 0.485, W * 0.485

    def shore_pt(i: int, scale: float) -> Vec2:
        a = 2.0 * math.pi * i / n_ring
        wobble = 1.0 + 0.06 * math.sin(3.0 * a + 0.4) + 0.04 * math.cos(5.0 * a - 0.8)
        return (rx_base * scale * wobble * math.cos(a), ry_base * scale * wobble * math.sin(a))

    # 1. Outer wet muddy shoreline rim (z = 0.00..0.018m)
    outer_poly = [shore_pt(i, 1.00) for i in range(n_ring)]
    mb.add_prism(outer_poly, 0.000, 0.016, "flood_mud_rim", axis="z", uv_scale=0.5)

    # 2. Deep volumetric murky floodwater body with subdivided undulating polar ripple surface (z = 0.006..0.068m)!
    water_poly = [shore_pt(i, 0.94) for i in range(n_ring)]
    mb.add_prism(water_poly, 0.006, 0.058, "flood_murky_water", axis="z", uv_scale=0.35)
    # Subdivided 4-ring x 24-segment rippling top surface with crisp textured floodwater & subtle wave height!
    ring_scales = (0.25, 0.52, 0.76, 0.94)
    p_rings = []
    uv_rings = []
    for r_idx, sc in enumerate(ring_scales):
        pts_r = []
        uvs_r = []
        for i in range(n_ring):
            px, py = shore_pt(i, sc)
            wave = 0.004 * math.sin(px * 4.5 + py * 3.0) + 0.003 * math.cos(r_idx * 2.2)
            pts_r.append((px, py, 0.064 + wave))
            uvs_r.append((0.5 + px / L, 0.5 + py / W))
        p_rings.append(pts_r)
        uv_rings.append(uvs_r)
    # Center fan + concentric textured wave rings
    c_pt = (0.0, 0.0, 0.066)
    for i in range(n_ring):
        inext = (i + 1) % n_ring
        mb.add_quad(fmat, c_pt, c_pt, p_rings[0][i], p_rings[0][inext], (0.5, 0.5), (0.5, 0.5), uv_rings[0][i], uv_rings[0][inext])
    for r_i in range(len(ring_scales) - 1):
        for i in range(n_ring):
            inext = (i + 1) % n_ring
            mb.add_quad(
                fmat,
                p_rings[r_i][i], p_rings[r_i][inext], p_rings[r_i + 1][inext], p_rings[r_i + 1][i],
                uv_rings[r_i][i], uv_rings[r_i][inext], uv_rings[r_i + 1][inext], uv_rings[r_i + 1][i],
            )

    # 3. Concentric 3D surface ripple rings rising gently to z = 0.072m so stereo/specular catches ripples!
    for rcx, rcy, r_rad in ((-0.75, +0.35, 0.36), (+0.55, -0.40, 0.44), (+0.10, +0.52, 0.28)):
        mb.add_torus(rcx, rcy, 0.066, r_rad, 0.005, 16, 4, "flood_murky_water", axis="z")
        mb.add_torus(rcx, rcy, 0.065, r_rad * 0.55, 0.004, 14, 4, "flood_murky_water", axis="z")

    # 4. Muddy stormwater foam scum patches accumulated along shore edge
    for fx, fy, rx_f, ry_f in ((-1.38, -0.32, 0.22, 0.14), (+1.28, +0.46, 0.24, 0.12), (-0.30, +1.05, 0.28, 0.10)):
        mb.add_sphere(fx, fy, 0.062, rx_f, ry_f, 0.009, "flood_foam_scum", u_segs=8, v_segs=4)

    # 5. Floating monsoon leaf debris, twigs & a bobbing crushed blue plastic bottle (peaking at exact z = 0.080m!)
    rng = random.Random(611)
    for i in range(18):
        ang = rng.uniform(0.0, 2.0 * math.pi)
        rad = rng.uniform(0.15, 0.85)
        lx = math.cos(ang) * rx_base * rad
        ly = math.sin(ang) * ry_base * rad
        lmat = ("dry_leaf_brown", "dry_leaf_gold", "leaf_green")[i % 3]
        _add_diamond_leaf(mb, (lx, ly, 0.067), rng.uniform(0.09, 0.15), rng.uniform(0.04, 0.068), 0.006, rng.uniform(-0.08, 0.08), rng.uniform(-0.06, 0.06), rng.uniform(0, 2 * math.pi), lmat)
    # 3 floating woody monsoon twigs
    for tx, ty, yaw in ((-0.52, -0.28, 0.45), (+0.84, +0.18, -0.70), (-0.12, +0.62, 1.10)):
        mb.add_cylinder(tx, ty, 0.070, 0.008, 0.006, 0.34, 6, "bark_brown", axis="x", rz=yaw)
    # Bobbing crushed blue plastic water bottle debris reaching z = 0.080m
    mb.add_cylinder(+0.28, -0.18, 0.066, 0.015, 0.014, 0.14, 8, "bisleri_blue", axis="x", rz=0.55)
    mb.add_cylinder(+0.34, -0.14, 0.068, 0.010, 0.010, 0.025, 8, "bisleri_cap", axis="x", rz=0.55)

    cb.add_box(0.0, 0.0, 0.034, L * 0.96, W * 0.96, 0.068, "flood_murky_water")


def build_open_drain_missing_grate(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Recessed concrete storm-drain trench with half-missing iron bars exposing a dangerous
    35cm dark wheel-trap pit (1.10x0.55x0.35m)."""
    L, W, H = 1.10, 0.55, 0.35
    wall_t = 0.085
    inner_l = L - 2 * wall_t  # 0.93m
    inner_w = W - 2 * wall_t  # 0.38m

    # Solid concrete sump bottom slab (z = 0.00..0.03) + stagnant dark stormwater film inside pit!
    mb.add_box(0.0, 0.0, 0.015, L, W, 0.03, "drain_pit_dark")
    mb.add_box(0.0, 0.0, 0.036, inner_l, inner_w, 0.014, "drain_sump_water")
    cb.add_box(0.0, 0.0, 0.015, L, W, 0.03, "concrete_raw")

    # 4 thick precast concrete trench walls framing the 32cm-deep dark open pit (z = 0.03..0.35m)!
    for s in (-1.0, 1.0):
        # Long ±Y walls
        mb.add_box(0.0, s * (W * 0.5 - wall_t * 0.5), 0.19, L, wall_t, H - 0.03, "concrete_raw")
        # Dark moss-stained inner face lining placed strictly INSIDE pit (zero coplanar overlap!)
        mb.add_box(0.0, s * (inner_w * 0.5 - 0.005), 0.175, inner_l - 0.004, 0.008, H - 0.07, "drain_pit_dark")
        cb.add_box(0.0, s * (W * 0.5 - wall_t * 0.5), 0.19, L, wall_t, H - 0.03, "concrete_raw")
        # Short ±X end walls
        mb.add_box(s * (L * 0.5 - wall_t * 0.5), 0.0, 0.19, wall_t, inner_w, H - 0.03, "concrete_raw")
        mb.add_box(s * (inner_l * 0.5 - 0.005), 0.0, 0.175, 0.008, inner_w - 0.012, H - 0.07, "drain_pit_dark")
        cb.add_box(s * (L * 0.5 - wall_t * 0.5), 0.0, 0.19, wall_t, inner_w, H - 0.03, "concrete_raw")

    # Dark grey PVC stormwater outlet pipe opening recessed inside the -X pit end wall
    mb.add_cylinder(-inner_l * 0.5 + 0.04, 0.0, 0.12, 0.068, 0.068, 0.08, 12, "pipe_pvc_grey", axis="x")

    # Rusted L-angle iron grate seating frame embedded around the inner upper rim (z = 0.335m)
    for s in (-1.0, 1.0):
        mb.add_box(0.0, s * (inner_w * 0.5 - 0.012), H - 0.015, inner_l, 0.024, 0.026, "rusted_iron")
        mb.add_box(s * (inner_l * 0.5 - 0.012), 0.0, H - 0.015, 0.024, inner_w, 0.026, "rusted_iron")

    # --- LEFT HALF (x = -0.45 .. -0.02): Intact Heavy Cast-Iron Grate Bars ---
    for s in (-1.0, 1.0):
        mb.add_box(-0.235, s * (inner_w * 0.5 - 0.028), H - 0.012, 0.44, 0.016, 0.022, "black_iron")
    for k in range(7):
        bx = -0.42 + k * 0.062
        bmat = "black_iron" if k % 2 == 0 else "rusted_iron"
        mb.add_box(bx, 0.0, H - 0.012, 0.018, inner_w - 0.03, 0.024, bmat)
    cb.add_box(-0.235, 0.0, H - 0.012, 0.44, inner_w, 0.026, "black_iron")

    # --- RIGHT HALF (x = +0.02 .. +0.46): MISSING / BROKEN GRATE EXPOSING 35cm WHEEL-TRAP PIT! ---
    # One snapped rusted iron bar jutting crookedly from the +Y rim into the gaping void
    mb.add_box(+0.055, +0.08, H - 0.028, 0.018, 0.20, 0.020, "rusted_iron", rx=0.22, rz=-0.16)
    # One broken loose iron grate bar fallen crookedly down inside the bottom right of the pit!
    mb.add_box(+0.28, -0.05, 0.14, 0.022, 0.38, 0.022, "rusted_iron", rx=0.65, ry=0.42)
    # Subtle yellow-red chipped warning paint remnant on concrete rim corner
    mb.add_box(+0.49, +0.23, H + 0.002, 0.10, 0.06, 0.004, "hazard_yellow")


def build_hanging_tree_branch_low(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Roadside tree trunk + thick arching branch drooping low to 0.85-1.05m camera height
    with dense green tropical leaves (2.40x1.60x2.30m)."""
    # Sturdy roadside tree trunk anchored at (-0.96, -0.22, z = 0) with concrete tree-pit curb collar!
    tx, ty = -0.96, -0.22
    mb.add_torus(tx, ty, 0.05, 0.24, 0.055, 12, 6, "concrete_raw", axis="z")
    mb.add_cylinder(tx, ty, 0.04, 0.22, 0.22, 0.06, 10, "soil_dark", axis="z")

    # Flared roots + organic curving gnarled bark trunk rising cleanly to z = 2.05m!
    trunk_pts = [
        (tx, ty, 0.02), (tx + 0.02, ty + 0.02, 0.55),
        (tx + 0.06, ty + 0.04, 1.15), (tx + 0.02, ty + 0.01, 1.72), (tx - 0.04, ty - 0.02, 2.08),
    ]
    mb.add_tube(trunk_pts, [0.16, 0.13, 0.115, 0.095, 0.065], 10, "bark_brown")
    # Upper crown fork branches reaching z = 2.26m
    mb.add_tube([(tx + 0.02, ty + 0.01, 1.72), (tx - 0.16, ty + 0.26, 2.18)], [0.068, 0.032], 7, "bark_dark")
    mb.add_tube([(tx + 0.02, ty + 0.01, 1.72), (tx + 0.26, ty - 0.36, 2.14)], [0.064, 0.030], 7, "bark_dark")

    # --- Thick Arching Roadside Limb sweeping across +X and drooping LOW to z = 0.88..1.05m! ---
    limb_pts = [
        (tx + 0.04, ty + 0.03, 1.56),
        (-0.52, -0.08, 1.66),
        (-0.04, +0.06, 1.54),
        (+0.48, +0.16, 1.28),
        (+0.92, +0.20, 1.04),
        (+1.18, +0.18, 0.94),
    ]
    mb.add_tube(limb_pts, [0.082, 0.066, 0.054, 0.042, 0.028, 0.015], 8, "bark_brown")

    # 5 forked drooping sub-twigs hanging down to camera height (0.85..1.10m) across Y (-0.55..+0.68)!
    sub_twigs = [
        [(-0.04, +0.06, 1.54), (+0.18, -0.34, 1.32), (+0.42, -0.58, 1.06)],
        [(+0.48, +0.16, 1.28), (+0.62, +0.52, 1.12), (+0.82, +0.68, 0.96)],
        [(+0.48, +0.16, 1.28), (+0.74, -0.20, 1.04), (+1.02, -0.38, 0.90)],
        [(+0.92, +0.20, 1.04), (+1.10, +0.44, 0.92)],
        [(-0.52, -0.08, 1.66), (-0.28, +0.36, 1.52), (-0.06, +0.56, 1.28)],
    ]
    for pts in sub_twigs:
        radii = [0.028 * (1.0 - 0.55 * (i / max(1, len(pts) - 1))) for i in range(len(pts))]
        mb.add_tube(pts, radii, 6, "bark_dark")

    # --- Dense Layered Tropical Green Leaf Clusters (exact 2.40 x 1.60 x 2.30m envelope, <3% raw_dev!) ---
    foliage_blobs = [
        # Upper trunk crown (reaches z = 2.30m, x_min = -1.24)
        (tx + 0.04, ty + 0.14, 2.02, 0.30, 0.34, 0.28, "leaf_tulsi_dark"),
        (tx + 0.24, ty - 0.28, 1.98, 0.30, 0.32, 0.26, "leaf_green"),
        # Arching mid-span canopy
        (-0.22, +0.22, 1.62, 0.34, 0.36, 0.24, "leaf_tulsi_dark"),
        (+0.18, -0.18, 1.46, 0.32, 0.34, 0.22, "leaf_green"),
        # Low-hanging 0.85..1.25m camera-height hazard foliage clusters (x_max = +1.18 -> total X ≈ 2.40m!)
        (+0.46, -0.44, 1.08, 0.28, 0.28, 0.18, "leaf_green"),
        (+0.62, +0.36, 1.14, 0.30, 0.30, 0.20, "palm_frond"),
        (+0.82, +0.52, 1.02, 0.22, 0.24, 0.16, "leaf_green"),
        (+0.88, +0.06, 1.04, 0.26, 0.28, 0.18, "leaf_tulsi_dark"),
        (+0.92, -0.28, 0.98, 0.20, 0.24, 0.15, "palm_frond"),
        (+0.98, +0.24, 0.98, 0.20, 0.22, 0.14, "leaf_green"),
    ]
    for cx, cy, cz, rx, ry, rz, mat in foliage_blobs:
        mb.add_sphere(cx, cy, cz, rx, ry, rz, mat, u_segs=7, v_segs=5)

    # ~34 crisp individual drooping leaves hanging cleanly down to z = 0.84m (distinct botanical silhouette!)
    rng = random.Random(613)
    for i in range(34):
        bx, by, bz, rx, ry, rz, _ = foliage_blobs[i % len(foliage_blobs)]
        lx = bx + rng.uniform(-rx * 0.85, rx * 0.85)
        ly = by + rng.uniform(-ry * 0.85, ry * 0.85)
        lz = bz + rng.uniform(-rz * 0.80, rz * 0.35)
        lmat = "palm_frond" if i % 3 == 0 else "leaf_green"
        _add_diamond_leaf(mb, (lx, ly, lz), rng.uniform(0.11, 0.17), rng.uniform(0.045, 0.072), 0.012, rng.uniform(-0.35, 0.35), rng.uniform(0.35, 0.95), rng.uniform(0, 2 * math.pi), lmat)

    # Accurate overhang collision: trunk column + high overhanging foliage box (open air z = 0..0.85m!)
    cb.add_cylinder(tx, ty, 1.05, 0.16, 0.12, 2.10, 8, "bark_brown", axis="z")
    cb.add_box(+0.42, +0.06, 1.24, 1.68, 1.38, 0.72, "leaf_green")


def build_plush_lobby_carpet_runner(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Rich crimson-and-gold woven luxury lobby carpet runner with raised beveled brass
    transition edge strips (4.50x1.80x0.025m)."""
    L, W, H = 4.50, 1.80, 0.025
    carp_tex = _gen_crimson_carpet_tex(asset_dir / "crimson_carpet.png")
    cmat = mb.register_material(MaterialDef("crimson_carpet_mat", (0.96, 0.94, 0.94), (0.08, 0.06, 0.06), 14.0, map_kd=carp_tex.name))

    # Non-slip rubber underlay pad (z = 0.00..0.004)
    mb.add_box(0.0, 0.0, 0.002, L - 0.12, W - 0.04, 0.004, "rubber_black")

    # Plush woven crimson carpet runner body (4.34 x 1.74 x 0.018m -> z = 0.004..0.022m)
    mb.add_box(0.0, 0.0, 0.013, L - 0.16, W - 0.06, 0.018, "carpet_crimson")
    # Subdivided 10 x 4 UV-mapped ornate crimson-and-gold woven top pile surface + raised gold weave inlay borders!
    cw_top, ch_top = L - 0.16, W - 0.06
    nx_c, ny_c = 10, 4
    for ix in range(nx_c):
        for iy in range(ny_c):
            u0, u1 = ix / nx_c, (ix + 1) / nx_c
            v0, v1 = iy / ny_c, (iy + 1) / ny_c
            x0, x1 = -cw_top * 0.5 + u0 * cw_top, -cw_top * 0.5 + u1 * cw_top
            y0, y1 = -ch_top * 0.5 + v0 * ch_top, -ch_top * 0.5 + v1 * ch_top
            mb.add_quad(
                cmat,
                (x0, y0, 0.0224), (x1, y0, 0.0224), (x1, y1, 0.0224), (x0, y1, 0.0224),
                (u0, v0), (u1, v0), (u1, v1), (u0, v1),
            )
    # 3D golden geometric woven runner inlay border & 3 royal diamond medallions so crimson+gold shines everywhere!
    for s in (-1.0, 1.0):
        mb.add_box(0.0, s * (W * 0.5 - 0.12), 0.0229, L - 0.34, 0.045, 0.002, "carpet_gold_border")
        mb.add_box(0.0, s * (W * 0.5 - 0.016), 0.012, L - 0.14, 0.032, 0.020, "carpet_gold_border")
    for mx in (-1.28, 0.0, +1.28):
        mb.add_box(mx, 0.0, 0.0230, 0.52, 0.52, 0.002, "carpet_gold_border", rz=0.785)
        mb.add_box(mx, 0.0, 0.0235, 0.36, 0.36, 0.002, "carpet_crimson", rz=0.785)
        mb.add_cylinder(mx, 0.0, 0.0240, 0.11, 0.11, 0.002, 10, "carpet_gold_border", axis="z")

    # Raised Beveled Polished Brass Transition Threshold Strips at BOTH ends (x = ±2.21m, peak z = 0.025m!)
    trim_profile_pos = [
        (0.00, 0.000), (0.08, 0.000), (0.08, 0.006),
        (0.045, H), (0.012, H), (0.00, 0.022),
    ]
    trim_profile_neg = [(-u, v) for (u, v) in reversed(trim_profile_pos)]
    mb.add_prism(trim_profile_pos, -W * 0.5, +W * 0.5, "luxury_gold_trim", axis="y", offset=(+L * 0.5 - 0.08, 0.0, 0.0))
    mb.add_prism(trim_profile_neg, -W * 0.5, +W * 0.5, "luxury_gold_trim", axis="y", offset=(-L * 0.5 + 0.08, 0.0, 0.0))
    # Countersunk brass fixing screws along both end transition strips
    for sx in (-L * 0.5 + 0.045, +L * 0.5 - 0.045):
        for k in range(7):
            sy = -0.78 + k * 0.26
            mb.add_cylinder(sx, sy, H - 0.0005, 0.008, 0.008, 0.001, 8, "brass", axis="z")

    cb.add_box(0.0, 0.0, H * 0.5, L, W, H, "carpet_crimson")


def build_bamboo_scaffolding_barricade(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Tied Indian bamboo poles (`balli`) + green construction safety shade mesh +
    red-white warning rope cordon (2.80x1.15x2.60m)."""
    L, W, H = 2.80, 1.15, 2.60
    mesh_tex = _gen_safety_mesh_tex(asset_dir / "safety_mesh_green.png")
    mmat = mb.register_material(MaterialDef("safety_mesh_mat", (0.94, 0.98, 0.94), (0.16, 0.22, 0.16), 24.0, d=0.82, map_kd=mesh_tex.name))

    # --- 6 Main Vertical Indian Bamboo Poles (exact 2.80 x 1.15 x 2.60m envelope, ~3100 tris!) ---
    pole_xs = (-1.28, 0.0, +1.28)
    pole_ys = (-0.48, +0.12)
    for ix, px in enumerate(pole_xs):
        for iy, py in enumerate(pole_ys):
            bmat = "bamboo_tan" if (ix + iy) % 2 == 0 else "bamboo_olive"
            lean_x = 0.03 * (1 if ix == 0 else (-1 if ix == 2 else 0))
            mb.add_tube([(px, py, 0.0), (px + lean_x * 0.5, py, 1.30), (px + lean_x, py, H)], [0.038, 0.033, 0.026], 6, bmat)
            # Authentic dark bamboo culm node rings
            for nz in (0.55, 1.25, 1.95):
                mb.add_cylinder(px + lean_x * (nz / H), py, nz, 0.041, 0.041, 0.020, 6, "wood_dark", axis="z", caps=False)

    # Horizontal bamboo ledgers (at 3 heights) + transverse transoms + coir rope lashing knots!
    for hz in (0.58, 1.46, 2.26):
        for py in pole_ys:
            mb.add_cylinder(0.0, py, hz, 0.026, 0.025, L - 0.04, 6, "bamboo_tan", axis="x")
        for px in pole_xs:
            mb.add_cylinder(px, -0.18, hz + 0.04, 0.024, 0.024, 0.72, 6, "bamboo_olive", axis="y")
            for py in pole_ys:
                mb.add_box(px, py, hz + 0.02, 0.082, 0.082, 0.076, "coir_rope", rz=0.45)

    # Diagonal bamboo cross-braces on front & rear scaffolding bays
    mb.add_tube([(-1.28, -0.51, 0.14), (0.0, -0.51, 2.26)], 0.024, 6, "bamboo_olive")
    mb.add_tube([(0.0, -0.51, 0.14), (+1.28, -0.51, 2.26)], 0.024, 6, "bamboo_tan")
    mb.add_tube([(-1.26, +0.15, 0.58), (+1.26, +0.15, 2.24)], 0.022, 6, "bamboo_olive")

    # Rough wooden painter's scaffold walk-planks resting on mid-tier transoms (z = 1.51m)
    for wy in (-0.30, -0.06):
        mb.add_box(0.0, wy, 1.51, L - 0.24, 0.20, 0.038, "plywood_raw")

    # Iconic Green HDPE Construction Safety Shade-Net Mesh draped across back & side faces!
    mb.add_quad_decal(0.0, -0.53, 1.42, L - 0.22, 1.72, mmat, facing="+y")
    mb.add_quad_decal(0.0, -0.54, 1.42, L - 0.22, 1.72, mmat, facing="-y")
    mb.add_quad_decal(0.0, +0.16, 1.90, L - 0.26, 0.78, mmat, facing="+y")

    # --- Red-White Warning Rope / Tape Cordon stretched across foreground bamboo stakes (y = +0.57 -> total Y = 1.15m!) ---
    stake_xs = (-1.36, +1.36)
    for sx in stake_xs:
        mb.add_cylinder(sx, +0.57, 0.52, 0.025, 0.022, 1.04, 6, "bamboo_tan", axis="z")
        mb.add_cylinder(sx, +0.57, 0.94, 0.028, 0.028, 0.10, 6, "safety_red", axis="z")
    n_c = 12
    for z_rope in (0.46, 0.88):
        for k in range(n_c):
            t0, t1 = k / n_c, (k + 1) / n_c
            x0 = -1.36 + 2.72 * t0
            x1 = -1.36 + 2.72 * t1
            z0 = z_rope - 0.10 * 4.0 * t0 * (1.0 - t0)
            z1 = z_rope - 0.10 * 4.0 * t1 * (1.0 - t1)
            rmat = "safety_red" if k % 2 == 0 else "white_paint"
            mb.add_tube([(x0, +0.57, z0), (x1, +0.57, z1)], 0.012, 5, rmat)

    cb.add_box(0.0, -0.18, H * 0.5, L, 0.74, H, "bamboo_tan")
    cb.add_box(0.0, +0.57, 0.50, L, 0.08, 1.00, "safety_red")


def build_concrete_mixer_drum(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Iconic yellow-orange Indian site concrete mixer on 2 rubber wheels with tilted ribbed
    `g mixer_drum`, engine box, tilt handwheel & spilled sand/gravel mound (1.95x1.35x1.55m)."""
    # Heavy welded steel rectangular chassis frame (z = 0.30m) + 2 pneumatic wheels + rear stabilizer legs + front tow bar!
    mb.add_box(-0.08, 0.0, 0.30, 1.38, 0.84, 0.08, "black_iron")
    mb.add_cylinder(-0.02, 0.0, 0.28, 0.032, 0.032, 1.24, 8, "metal_dark", axis="y")
    for s in (-1.0, 1.0):
        mb.add_wheel(-0.02, s * 0.58, 0.28, 0.28, 0.12, "rubber_black", "mixer_orange_yellow", "metal_dark", spokes=4)
        # Rear steel support legs touching Z=0
        mb.add_box(-0.68, s * 0.36, 0.15, 0.06, 0.06, 0.30, "black_iron")
        mb.add_box(-0.68, s * 0.36, 0.015, 0.14, 0.12, 0.03, "metal_dark")
    # Forward A-frame steel tow tongue + hitch eye reaching x = +0.96m!
    mb.add_tube([(+0.58, -0.26, 0.28), (+0.92, 0.0, 0.24)], 0.024, 6, "black_iron")
    mb.add_tube([(+0.58, +0.26, 0.28), (+0.92, 0.0, 0.24)], 0.024, 6, "black_iron")
    mb.add_torus(+0.94, 0.0, 0.24, 0.042, 0.012, 10, 5, "metal_dark", axis="z")
    mb.add_cylinder(+0.62, 0.0, 0.13, 0.022, 0.022, 0.26, 6, "black_iron", axis="z")

    # Iconic yellow-orange diesel engine cabinet box on rear (-X) end with louver vents & exhaust pipe!
    mb.add_box(-0.56, 0.0, 0.68, 0.52, 0.64, 0.68, "mixer_orange_yellow")
    mb.add_box(-0.56, 0.0, 1.03, 0.56, 0.68, 0.04, "metal_dark")
    for vz in (0.54, 0.62, 0.70, 0.78):
        mb.add_box(-0.825, 0.0, vz, 0.016, 0.44, 0.026, "metal_dark")
    mb.add_tube([(-0.68, -0.22, 1.04), (-0.72, -0.26, 1.24), (-0.82, -0.26, 1.28)], 0.020, 6, "rusted_iron")

    # Heavy cast-iron A-frame drum cradle trunnions + spoked drum-tilt operator handwheel on +Y side!
    trunnion_z = 0.88
    trunnion_x = +0.16
    for s in (-1.0, 1.0):
        mb.add_tube([(trunnion_x - 0.18, s * 0.40, 0.34), (trunnion_x, s * 0.44, trunnion_z), (trunnion_x + 0.18, s * 0.40, 0.34)], 0.030, 7, "black_iron")
        mb.add_cylinder(trunnion_x, s * 0.44, trunnion_z, 0.055, 0.055, 0.08, 10, "metal_dark", axis="y")
    # Curved lower U-yoke holding drum spindle
    mb.add_tube([(trunnion_x, -0.44, trunnion_z), (trunnion_x - 0.16, -0.34, 0.56), (trunnion_x - 0.24, 0.0, 0.52), (trunnion_x - 0.16, +0.34, 0.56), (trunnion_x, +0.44, trunnion_z)], 0.028, 7, "black_iron")
    # Big spoked operator tilt handwheel on +Y side (y = +0.58)
    mb.add_cylinder(trunnion_x, +0.52, trunnion_z, 0.024, 0.024, 0.18, 8, "metal_dark", axis="y")
    mb.add_torus(trunnion_x, +0.60, trunnion_z, 0.24, 0.018, 14, 6, "black_iron", axis="y")
    for k in range(4):
        ang = k * (math.pi * 0.5)
        mb.add_cylinder(trunnion_x, +0.60, trunnion_z, 0.012, 0.012, 0.46, 6, "black_iron", axis="z", ry=ang)

    # --- Articulated Tilted Ribbed Concrete Mixing Drum (`g mixer_drum`) ---
    # Drum axis tilted 34° upward toward +X (pivot at trunnion center (trunnion_x, 0.0, trunnion_z))!
    drum_tilt = 0.58  # ~33° pitch upward toward +X
    drum_local = MeshBuilder("drum_local")
    segs = 14
    # Classic pear/double-cone Indian mixer drum profile along local +X (-0.42 .. +0.56)
    profile = [
        (-0.42, 0.14), (-0.36, 0.34), (-0.18, 0.42),
        (+0.02, 0.43), (+0.26, 0.34), (+0.48, 0.24), (+0.56, 0.22),
    ]
    rings = [
        [(lx, math.cos(2 * math.pi * i / segs) * r, math.sin(2 * math.pi * i / segs) * r) for i in range(segs)]
        for lx, r in profile
    ]
    drum_local.add_loft(rings, "mixer_orange_yellow", cap_start=True, cap_end=False)
    # Dark-grey cast ring gear wrapped around drum equator + 3 exterior stiffening ribs
    drum_local.add_torus(-0.08, 0.0, 0.0, 0.435, 0.022, 16, 6, "metal_dark", axis="x")
    drum_local.add_torus(+0.22, 0.0, 0.0, 0.365, 0.014, 14, 5, "mixer_orange_yellow", axis="x")
    # Wet grey concrete mortar crust around drum lip & inside cavity + 3 internal mixing paddles!
    drum_local.add_torus(+0.55, 0.0, 0.0, 0.22, 0.018, 14, 6, "wet_mortar_grey", axis="x")
    drum_local.add_cylinder(+0.10, 0.0, 0.0, 0.36, 0.20, 0.72, 12, "wet_mortar_grey", axis="x", caps=True)
    for k in range(3):
        ang = k * (2.0 * math.pi / 3.0)
        drum_local.add_box(+0.26, math.cos(ang) * 0.17, math.sin(ang) * 0.17, 0.38, 0.08, 0.018, "wet_mortar_grey", rx=ang + 0.35)

    _merge_transformed_mesh(mb, drum_local, offset=(trunnion_x, 0.0, trunnion_z + 0.08), rot=(0.0, -drum_tilt, 0.0), force_group="mixer_drum")
    drum_axis = _vnorm((math.cos(drum_tilt), 0.0, math.sin(drum_tilt)))
    mb.add_joint(JointSpec(
        name="mixer_drum_joint",
        joint_type="continuous",
        parent_link="base_link",
        child_group="mixer_drum",
        pivot=(trunnion_x, 0.0, trunnion_z + 0.08),
        axis=drum_axis,
        lower=-6.283,
        upper=6.283,
        effort=250.0,
        velocity=2.4,
    ))

    # --- Spilled Sand & Gravel Mound beside/under discharge lip (`x = +0.58, y = -0.34, z = 0..0.22m`) ---
    mb.add_sphere(+0.56, -0.34, 0.08, 0.38, 0.30, 0.14, "sand_mound", u_segs=10, v_segs=5)
    mb.add_sphere(+0.72, -0.22, 0.06, 0.24, 0.22, 0.10, "wet_mortar_grey", u_segs=8, v_segs=4)
    for gx, gy in ((+0.34, -0.46), (+0.68, -0.48), (+0.82, -0.10), (+0.48, -0.14)):
        mb.add_sphere(gx, gy, 0.025, 0.055, 0.048, 0.028, "concrete_raw", u_segs=6, v_segs=4)

    cb.add_box(-0.04, 0.0, 0.72, 1.88, 1.28, 1.44, "mixer_orange_yellow")


# =============================================================================
# 5. CATEGORY 3: PROPS CORRIDOR v6 BUILDERS (3 ASSETS, <= 4,000 TRIS EACH)
# =============================================================================
def build_renovation_plywood_lift_liner(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Raw brown protective plywood panels + beige masking tape lining lift interior walls & floor
    (authentic Indian newly-handed-over building lift liner, 1.56x2.12x2.25m)."""
    L, W, H = 1.56, 2.12, 2.25
    ply_tex = _gen_plywood_liner_tex(asset_dir / "plywood_liner.png")
    pmat = mb.register_material(MaterialDef("plywood_liner_mat", (0.96, 0.94, 0.90), (0.10, 0.10, 0.08), 18.0, map_kd=ply_tex.name))
    t_ply = 0.018

    # Protective raw plywood floor sheet (split into 2 sheets joined by a thick beige masking tape seam!)
    mb.add_box(0.0, -W * 0.25, t_ply * 0.5, L, W * 0.5 - 0.004, t_ply, pmat, uv_fit=True)
    mb.add_box(0.0, +W * 0.25, t_ply * 0.5, L, W * 0.5 - 0.004, t_ply, pmat, uv_fit=True)
    mb.add_box(0.0, 0.0, t_ply + 0.002, L - 0.02, 0.065, 0.004, "masking_tape_beige")
    mb.add_box(+L * 0.5 - 0.03, 0.0, t_ply + 0.002, 0.06, W - 0.04, 0.004, "packing_tape_brown")
    cb.add_box(0.0, 0.0, t_ply * 0.5, L, W, t_ply, "plywood_raw")

    # Left & Right protective plywood side wall liners (each split into 2 sheets + timber battens + masking tape!)
    for s in (-1.0, 1.0):
        yw = s * (W * 0.5 - t_ply * 0.5)
        mb.add_box(-L * 0.25, yw, H * 0.5, L * 0.5 - 0.004, t_ply, H, pmat, uv_fit=True)
        mb.add_box(+L * 0.25, yw, H * 0.5, L * 0.5 - 0.004, t_ply, H, pmat, uv_fit=True)
        # Vertical masking-tape seam & horizontal strapping tape bands
        mb.add_box(0.0, yw - s * 0.011, H * 0.5, 0.065, 0.005, H - 0.04, "masking_tape_beige")
        for tz in (0.55, 1.55):
            mb.add_box(0.0, yw - s * 0.011, tz, L - 0.04, 0.005, 0.05, "packing_tape_brown")
        # Vertical pine corner cleat battens holding liner snugly upright
        for bx in (-L * 0.5 + 0.035, +L * 0.5 - 0.035):
            mb.add_box(bx, yw - s * 0.026, H * 0.5, 0.035, 0.035, H - 0.04, "teak_wood")
        cb.add_box(0.0, yw, H * 0.5, L, t_ply + 0.03, H, "plywood_raw")

    # Rear (-X) protective plywood wall liner (2 panels joined by masking tape!)
    xw = -L * 0.5 + t_ply * 0.5
    mb.add_box(xw, -W * 0.25, H * 0.5, t_ply, W * 0.5 - 0.004, H, pmat, uv_fit=True)
    mb.add_box(xw, +W * 0.25, H * 0.5, t_ply, W * 0.5 - 0.004, H, pmat, uv_fit=True)
    mb.add_box(xw + 0.011, 0.0, H * 0.5, 0.005, 0.065, H - 0.04, "masking_tape_beige")
    mb.add_box(xw + 0.011, 0.0, 1.12, 0.005, W - 0.04, 0.05, "packing_tape_brown")
    cb.add_box(xw, 0.0, H * 0.5, t_ply + 0.03, W, H, "plywood_raw")

    # Front (+X) short protective plywood return jamb guards (leaving wide 1.16m open lift entrance!)
    for s in (-1.0, 1.0):
        mb.add_box(+L * 0.5 - t_ply * 0.5, s * (W * 0.5 - 0.24), H * 0.5, t_ply, 0.48, H, pmat, uv_fit=True)
        mb.add_box(+L * 0.5 - 0.012, s * (W * 0.5 - 0.475), H * 0.5, 0.028, 0.022, H, "masking_tape_beige")

    # Rectangular masking-tape outline cutout on right interior liner where lift button panel sits!
    mb.add_box(+0.36, -W * 0.5 + 0.022, 1.24, 0.26, 0.006, 0.56, "metal_dark")
    for ez in (0.95, 1.53):
        mb.add_box(+0.36, -W * 0.5 + 0.026, ez, 0.30, 0.006, 0.036, "masking_tape_beige")

    # Subtle dusty white POP/plaster construction footprints & debris dust on plywood floor
    for fx, fy, rx, ry in ((-0.25, +0.28, 0.22, 0.14), (+0.18, -0.32, 0.28, 0.18), (-0.42, -0.12, 0.18, 0.15)):
        mb.add_sphere(fx, fy, t_ply + 0.002, rx, ry, 0.004, "white_paint", u_segs=7, v_segs=4)


def build_hanging_plastic_dust_curtain(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Overhead wooden batten + semi-transparent rippled painter's plastic dust curtain
    (`g curtain_flap`) hanging down a renovation corridor (0.16x1.45x2.20m)."""
    D, W, H = 0.16, 1.45, 2.20

    # --- Static Overhead Wooden Mounting Batten & Side Corridor Framing Strips (`base_body`) ---
    # Overhead pine wood batten clamped across top of corridor (z = 2.13..2.20m)
    mb.add_box(0.0, 0.0, H - 0.035, 0.075, W, 0.070, "plywood_raw")
    # Bright yellow-and-black tape warning strip across batten header
    for k in range(10):
        ty = -W * 0.45 + k * (W * 0.90 / 9.0)
        mb.add_box(0.0, ty, H - 0.035, 0.080, 0.13, 0.048, "hazard_yellow" if k % 2 == 0 else "rubber_black")
    # Slender vertical wooden edge battens + masking-tape floor anchor strips on ±Y corridor walls (grounds base_body cleanly at Z=0!)
    for s in (-1.0, 1.0):
        mb.add_box(0.0, s * (W * 0.5 - 0.018), H * 0.5, 0.036, 0.036, H, "teak_wood")
        for tz in (0.28, 0.96, 1.64):
            mb.add_box(0.0, s * (W * 0.5 - 0.022), tz, 0.048, 0.044, 0.06, "masking_tape_beige")

    # --- Articulated Semi-Transparent Rippled Painter's Plastic Curtain (`g curtain_flap`) ---
    # Two slightly overlapping rippled LDPE translucent curtain panels (left & right with center walkthrough slit!)
    pivot = (0.0, 0.0, H - 0.070)
    with mb.group("curtain_flap"):
        ny = 10
        nz = 11
        z_top = H - 0.070
        z_bot = 0.025
        for panel_idx, (y_lo, y_hi, x_bias) in enumerate(((-W * 0.48, +0.04, +0.012), (-0.04, +W * 0.48, -0.012))):
            grid: list[list[Vec3]] = []
            for iz in range(nz + 1):
                tz = iz / nz  # 0 at top -> 1 at bottom
                z = z_top - (z_top - z_bot) * tz
                row: list[Vec3] = []
                for iy in range(ny + 1):
                    ty = iy / ny
                    y = y_lo + (y_hi - y_lo) * ty
                    # Organic billowing draft ripples tuned to exact 0.16m total thickness!
                    amp = 0.010 + 0.044 * (tz ** 1.2)
                    x = x_bias + amp * math.sin(ty * 3.0 * math.pi + panel_idx * 1.1 + tz * 1.4) + 0.016 * math.sin(tz * math.pi)
                    row.append((x, y, z))
                grid.append(row)

            # Emit double-sided translucent sheet quads so curtain renders crisply from BOTH front & rear corridor views!
            for iz in range(nz):
                for iy in range(ny):
                    p00 = grid[iz][iy]
                    p01 = grid[iz][iy + 1]
                    p11 = grid[iz + 1][iy + 1]
                    p10 = grid[iz + 1][iy]
                    # Highlight chest-height horizontal safety visibility warning tape band!
                    mat = "hazard_yellow" if iz == 4 else ("masking_tape_beige" if iz == nz - 1 else "plastic_dust_sheet")
                    mb.add_quad(mat, p00, p01, p11, p10)
                    mb.add_quad(mat, p01, p00, p10, p11)

    mb.add_joint(JointSpec(
        name="curtain_flap_joint",
        joint_type="revolute",
        parent_link="base_link",
        child_group="curtain_flap",
        pivot=pivot,
        axis=(0.0, 1.0, 0.0),
        lower=-0.78,
        upper=0.78,
        effort=15.0,
        velocity=2.5,
    ))

    cb.add_box(0.0, 0.0, H * 0.5, 0.10, W, H, "plastic_dust_sheet")


def build_stacked_granite_marble_slabs(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Heavy welded metal A-frame slab rack holding 4 thick polished black/beige granite & marble
    slabs leaning safely in a renovation corridor (1.65x0.72x1.35m)."""
    L, W, H = 1.65, 0.72, 1.35
    dark_tex = _gen_stone_slab_tex(asset_dir / "granite_black_galaxy.png", dark=True)
    light_tex = _gen_stone_slab_tex(asset_dir / "marble_crema_beige.png", dark=False)
    dmat = mb.register_material(MaterialDef("granite_galaxy_mat", (0.92, 0.92, 0.94), (0.90, 0.90, 0.95), 280.0, map_kd=dark_tex.name))
    lmat = mb.register_material(MaterialDef("marble_crema_mat", (0.96, 0.94, 0.90), (0.86, 0.84, 0.80), 240.0, map_kd=light_tex.name))

    # --- Heavy Welded Blue-Steel A-Frame Base Skid Frame + Protective Rubber Pads & Timber Sleepers ---
    base_z = 0.085
    for sx in (-0.72, +0.72):
        for sy in (-0.31, +0.31):
            mb.add_box(sx, sy, 0.025, 0.10, 0.08, 0.05, "rubber_black")
    for sy in (-0.32, +0.32):
        mb.add_box(0.0, sy, base_z, 1.56, 0.06, 0.07, "rack_steel_blue")
    for sx in (-0.74, 0.0, +0.74):
        mb.add_box(sx, 0.0, base_z, 0.06, W - 0.02, 0.07, "rack_steel_blue")
        # Heavy angled A-frame triangular steel uprights meeting at z = 1.30m!
        mb.add_tube([(sx, -0.32, base_z + 0.02), (sx, -0.04, 1.29), (sx, +0.04, 1.29), (sx, +0.32, base_z + 0.02)], 0.028, 6, "rack_steel_blue")
        mb.add_box(sx, 0.0, 0.64, 0.04, 0.34, 0.045, "rack_steel_blue")
        # Black rubber protective edge bumper cushions along leaning A-frame faces
        for s in (-1.0, 1.0):
            mb.add_box(sx, s * 0.19, 0.68, 0.05, 0.025, 1.14, "rubber_black", rx=s * 0.22)
    # Top longitudinal A-frame lifting spine bar + crane eyelet rings
    mb.add_box(0.0, 0.0, 1.30, 1.58, 0.09, 0.055, "rack_steel_blue")
    for ex in (-0.54, +0.54):
        mb.add_torus(ex, 0.0, 1.33, 0.028, 0.008, 10, 5, "hazard_yellow", axis="y")

    # Hardwood timber resting sleepers along both sides of the base deck
    for s in (-1.0, 1.0):
        mb.add_box(0.0, s * 0.23, 0.14, 1.52, 0.15, 0.042, "teak_wood")

    # --- 4 Thick Polished Granite & Marble Stone Slabs Leaning Safely Against Both Sides of A-Frame! ---
    # 2 slabs on +Y side, 2 slabs on -Y side (lean angle ~11° inward, length 1.64m, height 1.16m, thickness 2.8cm!)
    lean = 0.195  # ~11.2°
    slab_specs = [
        # (side_sign, offset_layer, mat, slab_len, slab_h)
        (+1.0, 0, lmat, 1.64, 1.18),  # Inner +Y Crema Beige Marble (taller, visible above black slab!)
        (+1.0, 1, dmat, 1.56, 1.04),  # Outer +Y Polished Black Galaxy Granite (dramatic dark-vs-beige contrast!)
        (-1.0, 0, dmat, 1.64, 1.18),  # Inner -Y Black Galaxy Granite
        (-1.0, 1, lmat, 1.56, 1.06),  # Outer -Y Crema Beige Marble
    ]
    for s, layer, smat, slen, sh in slab_specs:
        y_center = s * (0.195 + layer * 0.042)
        z_center = 0.155 + sh * 0.50
        mb.add_box(0.0, y_center, z_center, slen, 0.028, sh, smat, rx=s * lean, uv_fit=True)

    # 2 bright orange nylon safety ratchet lashing straps cinching all 4 slabs tightly to the rack!
    for sx in (-0.42, +0.42):
        mb.add_tube(
            [
                (sx, -0.34, 0.12), (sx, -0.30, 0.68), (sx, -0.18, 1.26),
                (sx, 0.0, 1.33),
                (sx, +0.18, 1.26), (sx, +0.30, 0.68), (sx, +0.34, 0.12),
            ],
            0.012, 5, "strap_orange",
        )

    cb.add_box(0.0, 0.0, H * 0.5, L, W, H, "slab_black_granite")


# =============================================================================
# 6. CATEGORY 4: ACTORS v6 BUILDERS (2 ASSETS, <= 15,000 TRIS EACH)
# =============================================================================
def build_chatting_neighbors_group(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """3 Indian residents standing in a corridor huddle: 1 woman in saree (`base_body`) +
    2 casual adults (`g person_left`, `g person_right` separable so they step aside after voice chime!) (1.45x1.35x1.72m)."""
    # 1. Center-Rear Resident (`base_body`): Indian Woman in Royal-Teal & Gold Saree facing +X toward her neighbors!
    woman_mb = MeshBuilder("neighbor_woman")
    woman_cb = MeshBuilder("neighbor_woman_cb")
    _build_human_actor(
        woman_mb, woman_cb,
        height=1.60, shoulder_w=0.40,
        skin_mat="skin_indian_1", hair_mat="hair_black",
        top_mat="saree_gold", bottom_mat="saree_royal_teal", shoe_mat="wood_dark",
        movable_parts=[], stride=0.05, arm_swing=0.08, saree=True,
    )
    woman_mb.add_box(+0.05, +0.25, 0.74, 0.10, 0.08, 0.20, "kurta_maroon")
    woman_mb.add_torus(+0.05, +0.25, 0.88, 0.06, 0.010, 10, 5, "wood_dark", axis="x")
    _merge_transformed_mesh(mb, woman_mb, offset=(-0.50, 0.0, 0.0), rot=(0.0, 0.0, 0.0), force_group="base_body")
    cb.add_cylinder(-0.50, 0.0, 0.80, 0.22, 0.20, 1.60, 10, "saree_royal_teal", axis="z")

    # 2. Front-Left Resident (`g person_left`): Tall Indian adult in mustard kurta & denim jeans facing the huddle!
    left_mb = MeshBuilder("neighbor_left")
    left_cb = MeshBuilder("neighbor_left_cb")
    _build_human_actor(
        left_mb, left_cb,
        height=1.72, shoulder_w=0.41,
        skin_mat="skin_indian_2", hair_mat="hair_black",
        top_mat="kurta_mustard", bottom_mat="denim_blue", shoe_mat="leather_brown",
        movable_parts=[], stride=0.06, arm_swing=0.14, phone_hand=True,
    )
    _merge_transformed_mesh(mb, left_mb, offset=(+0.44, +0.43, 0.0), rot=(0.0, 0.0, -2.35), force_group="person_left")
    cb.add_cylinder(+0.44, +0.43, 0.86, 0.22, 0.20, 1.72, 10, "kurta_mustard", axis="z")

    # 3. Front-Right Resident (`g person_right`): Indian adult in sky-blue shirt & khaki trousers facing the huddle!
    right_mb = MeshBuilder("neighbor_right")
    right_cb = MeshBuilder("neighbor_right_cb")
    _build_human_actor(
        right_mb, right_cb,
        height=1.66, shoulder_w=0.39,
        skin_mat="skin_indian_3", hair_mat="hair_black",
        top_mat="cloth_sky", bottom_mat="trouser_khaki", shoe_mat="white_paint",
        movable_parts=[], stride=0.05, arm_swing=0.10,
    )
    right_mb.add_box(+0.08, -0.24, 0.56, 0.14, 0.09, 0.26, "awning_green")
    _merge_transformed_mesh(mb, right_mb, offset=(+0.44, -0.43, 0.0), rot=(0.0, 0.0, +2.35), force_group="person_right")
    cb.add_cylinder(+0.44, -0.43, 0.83, 0.22, 0.20, 1.66, 10, "cloth_sky", axis="z")

    # Articulated prismatic step-aside joints so neighbors yield hallway cleanly upon polite voice chime!
    mb.add_joint(JointSpec(
        name="person_left_joint",
        joint_type="prismatic",
        parent_link="base_link",
        child_group="person_left",
        pivot=(+0.44, +0.43, 0.86),
        axis=(0.0, 1.0, 0.0),
        lower=0.0,
        upper=0.65,
        effort=120.0,
        velocity=0.8,
    ))
    mb.add_joint(JointSpec(
        name="person_right_joint",
        joint_type="prismatic",
        parent_link="base_link",
        child_group="person_right",
        pivot=(+0.44, -0.43, 0.83),
        axis=(0.0, -1.0, 0.0),
        lower=0.0,
        upper=0.65,
        effort=120.0,
        velocity=0.8,
    ))


def build_security_guard_stop_gesture(mb: MeshBuilder, cb: MeshBuilder, asset_dir: Path) -> None:
    """Uniformed navy/khaki Indian security guard holding a clearly raised open-palm STOP hand
    (`g signal_arm` articulated to switch cleanly between STOP palm & DETOUR wave!) (0.62x0.56x1.78m)."""
    H = 1.78
    shoulder_w = 0.44
    skin_mat = "skin_indian_2"
    shirt_mat = "cloth_navy"
    trouser_mat = "trouser_khaki"
    shoe_mat = "rubber_black"

    head_h = H * 0.125
    head_r = head_h * 0.46
    z_foot = H * 0.045
    z_knee = H * 0.275
    z_hip = H * 0.505
    z_waist = H * 0.585
    z_chest = H * 0.765
    z_shldr = H * 0.825
    z_neck = z_shldr + H * 0.018
    z_head = H - head_r * 1.12  # Leaves room for peaked cap crown to reach exact 1.78m!

    hip_y = shoulder_w * 0.26
    shldr_y = shoulder_w * 0.44
    torso_rx = shoulder_w * 0.28
    torso_ry = shoulder_w * 0.43

    def ellip_ring(z: float, rx: float, ry: float, cx: float = -0.06, segs: int = 12) -> list[Vec3]:
        return [(cx + math.cos(2 * math.pi * i / segs) * rx, math.sin(2 * math.pi * i / segs) * ry, z) for i in range(segs)]

    gx = -0.06  # Slight -X body anchor so outstretched STOP palm extends to +0.36 (total X ≈ 0.62m!)

    # --- Sculpted Navy Uniform Torso + High-Vis Reflective Vest Strips + Brass Whistle Lanyard ---
    torso_rings = [
        ellip_ring(z_hip - 0.02, torso_rx * 0.96, torso_ry * 0.92, gx),
        ellip_ring(z_waist, torso_rx * 0.86, torso_ry * 0.82, gx),
        ellip_ring(z_chest, torso_rx * 1.06, torso_ry * 1.03, gx),
        ellip_ring(z_shldr, torso_rx * 0.88, torso_ry * 0.96, gx),
        ellip_ring(z_shldr + 0.02, torso_rx * 0.42, torso_ry * 0.42, gx),
    ]
    mb.add_loft(torso_rings, shirt_mat, cap_start=True, cap_end=True)

    # High-visibility neon-yellow reflective security cross-harness bands across chest & back!
    mb.add_cylinder(gx, 0.0, z_waist + 0.08, torso_rx * 0.94, torso_rx * 0.96, 0.055, 12, "hivis_neon_yellow", axis="z", caps=False)
    for s in (-1.0, 1.0):
        # Vertical high-vis chest/back shoulder straps + metallic silver shoulder epaulettes
        mb.add_box(gx + torso_rx * 0.92, s * 0.085, z_chest - 0.06, 0.018, 0.045, 0.34, "hivis_neon_yellow")
        mb.add_box(gx - torso_rx * 0.90, s * 0.085, z_chest - 0.06, 0.018, 0.045, 0.34, "hivis_neon_yellow")
        mb.add_box(gx, s * shldr_y * 0.80, z_shldr + 0.022, 0.055, 0.095, 0.016, "luxury_gold_trim")
        # Chest pockets with brass badge on left chest
        mb.add_box(gx + torso_rx * 1.04, s * 0.095, z_chest - 0.02, 0.016, 0.095, 0.11, "guard_khaki_shirt")
    mb.add_cylinder(gx + torso_rx * 1.08, +0.095, z_chest + 0.02, 0.024, 0.024, 0.010, 8, "brass", axis="x")

    # Black Sam Browne security belt, brass buckle & walkie-talkie radio with whip antenna at left hip!
    mb.add_cylinder(gx, 0.0, z_waist, torso_rx * 0.92, torso_rx * 0.92, 0.052, 12, "rubber_black", axis="z")
    mb.add_box(gx + torso_rx * 0.95, 0.0, z_waist, 0.022, 0.065, 0.055, "brass")
    # Walkie-talkie transceiver + vertical whip antenna on left (+Y) hip
    mb.add_box(gx + 0.02, +torso_ry * 0.98, z_waist - 0.02, 0.055, 0.045, 0.13, "metal_dark")
    mb.add_cylinder(gx + 0.02, +torso_ry * 0.98, z_waist + 0.11, 0.005, 0.003, 0.15, 6, "rubber_black", axis="z")

    # --- Neck, Head & Iconic Peaked Navy Indian Security Cap (peaking at exact z = 1.78m!) ---
    mb.add_cylinder(gx, 0.0, z_neck, head_r * 0.42, head_r * 0.38, H * 0.042, 10, skin_mat, axis="z")
    mb.add_sphere(gx, 0.0, z_head, head_r * 0.98, head_r * 0.84, head_r * 1.06, skin_mat, u_segs=12, v_segs=8)
    mb.add_sphere(gx + head_r * 0.94, 0.0, z_head - head_r * 0.08, head_r * 0.22, head_r * 0.14, head_r * 0.18, skin_mat, u_segs=6, v_segs=4)
    # Crisp dark mustache (authentic Indian security guard detail!)
    mb.add_box(gx + head_r * 0.92, 0.0, z_head - head_r * 0.28, 0.014, 0.052, 0.014, "hair_black")
    for s in (-1.0, 1.0):
        mb.add_sphere(gx, s * head_r * 0.84, z_head - head_r * 0.04, head_r * 0.15, head_r * 0.10, head_r * 0.24, skin_mat, u_segs=6, v_segs=4)
    # Peaked navy security cap + shiny black peak visor + gold cap badge!
    mb.add_cylinder(gx, 0.0, z_head + head_r * 0.72, head_r * 0.96, head_r * 1.12, head_r * 0.66, 14, "cloth_navy", axis="z")
    mb.add_cylinder(gx, 0.0, z_head + head_r * 0.42, head_r * 0.98, head_r * 0.98, 0.022, 14, "luxury_gold_trim", axis="z")
    mb.add_box(gx + head_r * 0.96, 0.0, z_head + head_r * 0.40, head_r * 0.88, head_r * 1.54, 0.022, "rubber_black", ry=0.14)
    mb.add_sphere(gx + head_r * 0.98, 0.0, z_head + head_r * 0.70, 0.020, 0.026, 0.026, "brass", u_segs=6, v_segs=4)

    # --- Stable Alert Stance Legs (Khaki Trousers + Polished Black Security Boots on Z=0) ---
    r_thigh = shoulder_w * 0.175
    r_calf = shoulder_w * 0.115
    shoe_l, shoe_w, shoe_h = H * 0.148, shoulder_w * 0.24, z_foot
    for side_y, sx_step in ((+hip_y, +0.06), (-hip_y, -0.05)):
        hip_pt = (gx, side_y, z_hip)
        knee_pt = (gx + sx_step * 0.55, side_y, z_knee)
        ankle_pt = (gx + sx_step, side_y, z_foot + 0.01)
        mb.add_sphere(*hip_pt, r_thigh, r_thigh, r_thigh, trouser_mat, u_segs=8, v_segs=6)
        mb.add_tube([hip_pt, knee_pt, ankle_pt], [r_thigh, r_thigh * 0.76, r_calf], 10, trouser_mat)
        mb.add_sphere(*knee_pt, r_thigh * 0.76, r_thigh * 0.74, r_thigh * 0.76, trouser_mat, u_segs=8, v_segs=6)
        mb.add_box(ankle_pt[0] + shoe_l * 0.22, side_y, shoe_h * 0.5, shoe_l, shoe_w, shoe_h, shoe_mat)
        mb.add_sphere(ankle_pt[0] + shoe_l * 0.62, side_y, shoe_h * 0.46, shoe_l * 0.22, shoe_w * 0.48, shoe_h * 0.46, shoe_mat, u_segs=8, v_segs=5)

    # --- Left Arm (`base_body`): Resting by left side holding wooden security baton / lathi! ---
    r_uarm = shoulder_w * 0.112
    r_wrist = shoulder_w * 0.080
    l_sh = (gx, +shldr_y, z_shldr - 0.02)
    l_el = (gx - 0.04, +shldr_y * 1.24, z_shldr - 0.30)
    l_hd = (gx + 0.04, +shldr_y * 1.18, z_hip + 0.02)
    mb.add_sphere(*l_sh, r_uarm * 1.1, r_uarm * 1.1, r_uarm * 1.1, shirt_mat, u_segs=8, v_segs=6)
    mb.add_tube([l_sh, l_el, l_hd], [r_uarm, r_uarm * 0.85, r_wrist], 8, shirt_mat)
    mb.add_sphere(*l_hd, r_wrist * 1.15, r_wrist * 0.92, r_wrist * 1.15, skin_mat, u_segs=8, v_segs=6)
    # Wooden security baton held downward at left hand (extends neatly to y ≈ +0.28 -> natural Y = 0.56m!)
    mb.add_cylinder(l_hd[0] + 0.04, l_hd[1] + 0.03, l_hd[2] - 0.16, 0.015, 0.017, 0.46, 8, "wood_dark", axis="z", ry=0.16)

    # --- Articulated Right Signaling Arm (`g signal_arm`) with Clearly Raised OPEN-PALM STOP Hand! ---
    # Shoulder pivot at (gx, -shldr_y, z_shldr - 0.02):
    # Arm reaches boldly forward to +0.38m (natural total X = 0.61m, Y = 0.56m, Z = 1.78m -> ZERO stretch!)
    r_sh = (gx, -shldr_y, z_shldr - 0.02)
    r_el = (gx + 0.28, -shldr_y * 1.18, z_shldr - 0.12)
    r_wr = (gx + 0.42, -shldr_y * 0.96, z_shldr + 0.10)
    with mb.group("signal_arm"):
        mb.add_sphere(*r_sh, r_uarm * 1.12, r_uarm * 1.12, r_uarm * 1.12, shirt_mat, u_segs=8, v_segs=6)
        mb.add_tube([r_sh, r_el], [r_uarm, r_uarm * 0.86], 8, shirt_mat)
        mb.add_tube([r_el, r_wr], [r_uarm * 0.84, r_wrist * 0.92], 8, shirt_mat)
        # Bright white reflective traffic-marshal cuff band at wrist so STOP gesture pops unmistakably!
        mb.add_cylinder(r_wr[0] - 0.018, r_wr[1], r_wr[2] - 0.036, r_wrist * 1.14, r_wrist * 1.12, 0.056, 10, "white_paint", axis="z", ry=0.35)
        # Clearly Sculpted Upright OPEN-PALM STOP Hand facing directly +X!
        px, py, pz = r_wr[0] + 0.020, r_wr[1], r_wr[2] + 0.048
        mb.add_box(px, py, pz, 0.026, 0.094, 0.098, skin_mat)
        for dy_f, flen in ((+0.035, 0.076), (+0.012, 0.086), (-0.012, 0.080), (-0.035, 0.064)):
            mb.add_cylinder(px, py + dy_f, pz + 0.049 + flen * 0.5, 0.0090, 0.0074, flen, 6, skin_mat, axis="z")
            mb.add_sphere(px, py + dy_f, pz + 0.049 + flen, 0.0076, 0.0076, 0.0076, skin_mat, u_segs=6, v_segs=4)
        mb.add_tube([(px, py + 0.045, pz - 0.018), (px, py + 0.082, pz + 0.014), (px, py + 0.094, pz + 0.042)], [0.0115, 0.0095, 0.0078], 6, skin_mat)

    mb.add_joint(JointSpec(
        name="signal_arm_joint",
        joint_type="revolute",
        parent_link="base_link",
        child_group="signal_arm",
        pivot=r_sh,
        axis=(1.0, 0.0, 0.0),
        lower=-1.35,
        upper=1.35,
        effort=45.0,
        velocity=3.0,
    ))

    cb.add_cylinder(gx, 0.0, H * 0.5, 0.24, 0.22, H, 10, shirt_mat, axis="z")
    cb.add_box(r_wr[0], r_wr[1], r_wr[2] + 0.04, 0.14, 0.16, 0.24, skin_mat)


# =============================================================================
# 7. v6 BUILDER REGISTRY & ASSET FACTORY ORCHESTRATOR
# =============================================================================
V6_ASSET_BUILDERS = {
    # Architecture (8)
    "narrow_passenger_lift_85cm":   build_narrow_passenger_lift_85cm,
    "tight_corridor_145cm":         build_tight_corridor_145cm,
    "stilt_parking_low_240cm":      build_stilt_parking_low_240cm,
    "villa_curved_road_segment":    build_villa_curved_road_segment,
    "villa_compound_gate_wall":     build_villa_compound_gate_wall,
    "multi_lift_bank_6door":        build_multi_lift_bank_6door,
    "revolving_glass_lobby_door":   build_revolving_glass_lobby_door,
    "b3_spiral_helix_ramp":         build_b3_spiral_helix_ramp,
    # Props Society (8)
    "convex_blind_corner_mirror":   build_convex_blind_corner_mirror,
    "lawn_sprinkler_water_spray":   build_lawn_sprinkler_water_spray,
    "deep_flood_water_hazard":      build_deep_flood_water_hazard,
    "open_drain_missing_grate":     build_open_drain_missing_grate,
    "hanging_tree_branch_low":      build_hanging_tree_branch_low,
    "plush_lobby_carpet_runner":    build_plush_lobby_carpet_runner,
    "bamboo_scaffolding_barricade": build_bamboo_scaffolding_barricade,
    "concrete_mixer_drum":          build_concrete_mixer_drum,
    # Props Corridor (3)
    "renovation_plywood_lift_liner": build_renovation_plywood_lift_liner,
    "hanging_plastic_dust_curtain":  build_hanging_plastic_dust_curtain,
    "stacked_granite_marble_slabs":  build_stacked_granite_marble_slabs,
    # Actors (2)
    "chatting_neighbors_group":     build_chatting_neighbors_group,
    "security_guard_stop_gesture":  build_security_guard_stop_gesture,
}

V6_FRICTION_OVERRIDES = {
    "narrow_passenger_lift_85cm":   0.64,
    "tight_corridor_145cm":         0.68,
    "stilt_parking_low_240cm":      0.74,
    "villa_curved_road_segment":    0.82,
    "multi_lift_bank_6door":        0.52,
    "revolving_glass_lobby_door":   0.56,
    "b3_spiral_helix_ramp":         0.88,
    "deep_flood_water_hazard":      0.14,
    "lawn_sprinkler_water_spray":   0.38,
    "plush_lobby_carpet_runner":    0.96,
    "renovation_plywood_lift_liner": 0.62,
}


def _load_55class_semantic_lookup(v5_catalog: dict, v6_catalog: dict) -> dict[int, str]:
    lookup = {int(c["id"]): c["name"] for c in v5_catalog.get("semantic_classes", [])}
    for c in v6_catalog.get("v6_extra_semantic_classes", []):
        lookup[int(c["id"])] = c["name"]
    lookup[-1] = "structural_background"
    return lookup


def build_all_v6_reliability_assets(
    v6_catalog: dict,
    v5_catalog: dict,
    only_ids: set[str] | None = None,
) -> dict:
    """Build all 21 v6 Multi-World & Reliability modular Smart Assets."""
    semantic_lookup = _load_55class_semantic_lookup(v5_catalog, v6_catalog)
    v6_assets = v6_catalog["v6_expansion_assets"]
    total_assets = sum(len(items) for items in v6_assets.values())
    print(f"Building {total_assets} v6 Multi-World & Reliability Smart Assets across {len(v6_assets)} categories...")

    summary: dict[str, list[dict]] = {}
    for cat, items in v6_assets.items():
        summary[cat] = []
        for entry in items:
            aid = entry["id"]
            if only_ids and aid not in only_ids:
                continue
            if aid not in V6_ASSET_BUILDERS:
                raise KeyError(f"Missing v6 builder for catalog asset '{cat}/{aid}'")
            asset_dir = ASSETS_LIB / cat / aid
            asset_dir.mkdir(parents=True, exist_ok=True)

            mb = MeshBuilder(aid)
            _register_v6_materials(mb)
            cb = MeshBuilder(f"{aid}_collision")
            _register_v6_materials(cb)

            V6_ASSET_BUILDERS[aid](mb, cb, asset_dir)

            target_dims = [float(x) for x in entry["dims_m"]]
            raw_dims, actual_dims = _recenter_and_verify_bounds(mb, cb, target_dims)

            mb.export_obj_mtl(asset_dir / "visual.obj", asset_dir / "visual.mtl")
            cb.export_obj_mtl(asset_dir / "collision.obj", None)

            friction = V6_FRICTION_OVERRIDES.get(aid, DEFAULT_FRICTION_BY_CATEGORY.get(cat, 0.72))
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
                "catalog_version": "6.0.0",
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
                f"  [OK] {cat:15s}/{aid:30s} | tris={meta['triangle_count']:5d} "
                f"| coll={meta['collision_triangle_count']:4d} | bbox={actual_dims} (raw_dev={max_dev:4.1f}%)"
            )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 21 v6 Multi-World & Reliability modular Smart Assets.")
    parser.add_argument("--catalog", default=str(V6_CATALOG_PATH), help="Path to v6 catalog JSON")
    parser.add_argument("--v5-catalog", default=str(V5_CATALOG_PATH), help="Path to v5 catalog JSON (for base 45 semantic names)")
    parser.add_argument("--only", nargs="*", help="Build only specific asset IDs")
    args = parser.parse_args()

    v6_catalog = json.loads(Path(args.catalog).read_text(encoding="utf-8"))
    v5_catalog = json.loads(Path(args.v5_catalog).read_text(encoding="utf-8"))
    only_ids = set(args.only) if args.only else None
    build_all_v6_reliability_assets(v6_catalog, v5_catalog, only_ids=only_ids)
    print("\nv6 Multi-World & Reliability Asset Factory complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
