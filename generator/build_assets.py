#!/usr/bin/env python3
"""
Procedural 3D Mesh (.obj/.mtl) and PBR Texture (.png: Albedo, Roughness, Normal) Generator
for DeccanHeights_Sim reusable Indian assets & HydBot-4W.

Produces realistic, reusable engine-neutral assets consumed by Gazebo Harmonic, NVIDIA Isaac Sim (OpenUSD),
and Blender / WebGL pipelines.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "exports" / "assets"
TEX_DIR = ASSETS_DIR / "textures"
MESH_DIR = ASSETS_DIR / "meshes"


# =============================================================================
# 1. PROCEDURAL PBR TEXTURES (ALBEDO + ROUGHNESS + NORMAL)
# =============================================================================
def _save_pbr_set(name: str, albedo: Image.Image, rough_val: int, height_map: Image.Image | None = None) -> dict[str, Path]:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    p_alb = TEX_DIR / f"{name}_albedo.png"
    p_rgh = TEX_DIR / f"{name}_roughness.png"
    p_nrm = TEX_DIR / f"{name}_normal.png"
    albedo.save(p_alb)

    w, h = albedo.size
    if height_map is None:
        rough = Image.new("L", (w, h), rough_val)
        nrm = Image.new("RGB", (w, h), (128, 128, 255))
    else:
        hm = height_map.convert("L")
        px = hm.load()
        rough = Image.new("L", (w, h), rough_val)
        rpx = rough.load()
        nrm = Image.new("RGB", (w, h), (128, 128, 255))
        npx = nrm.load()
        strength = 2.6
        for y in range(h):
            ym1 = (y - 1) % h
            yp1 = (y + 1) % h
            for x in range(w):
                xm1 = (x - 1) % w
                xp1 = (x + 1) % w
                dx = (px[xp1, y] - px[xm1, y]) / 255.0 * strength
                dy = (px[x, yp1] - px[x, ym1]) / 255.0 * strength
                nx, ny, nz = -dx, -dy, 1.0
                inv = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz)
                npx[x, y] = (
                    max(0, min(255, int((nx * inv * 0.5 + 0.5) * 255))),
                    max(0, min(255, int((ny * inv * 0.5 + 0.5) * 255))),
                    max(0, min(255, int((nz * inv * 0.5 + 0.5) * 255))),
                )
                # Deeper joints have higher roughness
                r_mod = min(255, max(12, rough_val + int((128 - px[x, y]) * 0.35)))
                rpx[x, y] = r_mod

    rough.save(p_rgh)
    nrm.save(p_nrm)
    return {"albedo": p_alb, "roughness": p_rgh, "normal": p_nrm}


def generate_all_textures() -> dict[str, dict[str, Path]]:
    rng = random.Random(2026)
    out: dict[str, dict[str, Path]] = {}

    # 1. Interlocking Zigzag Hyderabad Paver Blocks (rich Visual Odometry keypoints!)
    S = 256
    alb = Image.new("RGB", (S, S), (138, 130, 122))
    hm = Image.new("L", (S, S), 210)
    da, dh = ImageDraw.Draw(alb), ImageDraw.Draw(hm)
    bw, bh = 32, 16
    for row in range(0, S // bh + 2):
        offset = (bw // 2) if (row % 2 == 1) else 0
        for col in range(-1, S // bw + 2):
            x0, y0 = col * bw + offset, row * bh
            shade = rng.randint(-14, 14)
            tint = (150 + shade, 138 + shade, 128 + shade) if (row + col) % 3 != 0 else (164 + shade, 126 + shade, 114 + shade)
            da.rectangle([x0 + 1, y0 + 1, x0 + bw - 2, y0 + bh - 2], fill=tint, outline=(85, 80, 76))
            dh.rectangle([x0 + 1, y0 + 1, x0 + bw - 2, y0 + bh - 2], fill=225 + rng.randint(-10, 10), outline=65)
    out["interlocking_paver"] = _save_pbr_set("interlocking_paver", alb, rough_val=215, height_map=hm)

    # 2. Basement B1 Epoxy Floor with Painted Bay Markings & Tire Wear
    alb = Image.new("RGB", (S, S), (96, 106, 118))
    hm = Image.new("L", (S, S), 180)
    da, dh = ImageDraw.Draw(alb), ImageDraw.Draw(hm)
    for _ in range(900):
        px, py = rng.randint(0, S - 1), rng.randint(0, S - 1)
        v = rng.randint(-10, 10)
        da.point((px, py), fill=(96 + v, 106 + v, 118 + v))
    # Expansion joints + painted yellow parking guide stripe
    da.line([(0, S // 2), (S, S // 2)], fill=(70, 78, 88), width=2)
    dh.line([(0, S // 2), (S, S // 2)], fill=90, width=2)
    da.rectangle([0, 14, S, 24], fill=(234, 179, 8))
    out["basement_epoxy"] = _save_pbr_set("basement_epoxy", alb, rough_val=105, height_map=hm)

    # 3. Basement Pillar with Yellow-Black Diagonal Chevron Hazard Stripes & B1 Stencil
    alb = Image.new("RGB", (S, S), (168, 174, 182))
    hm = Image.new("L", (S, S), 190)
    da = ImageDraw.Draw(alb)
    # Lower hazard band (y: 165..245)
    da.rectangle([0, 165, S, 245], fill=(234, 179, 8))
    for sx in range(-S, S * 2, 32):
        da.polygon([(sx, 245), (sx + 16, 245), (sx + 56, 165), (sx + 40, 165)], fill=(20, 24, 31))
    # Pillar code placard (stops visual SLAM perceptual aliasing!)
    da.rectangle([58, 74, 198, 134], fill=(30, 58, 95), outline=(248, 250, 252), width=3)
    da.text((88, 96), "B1 - A4", fill=(255, 255, 255))
    out["basement_pillar"] = _save_pbr_set("basement_pillar", alb, rough_val=205, height_map=hm)

    # 4. Raised Rubber Speed Breaker (Yellow-Black Ribbed Blocks)
    alb = Image.new("RGB", (S, S), (24, 24, 27))
    hm = Image.new("L", (S, S), 160)
    da, dh = ImageDraw.Draw(alb), ImageDraw.Draw(hm)
    for i in range(4):
        x0 = i * (S // 4)
        col = (250, 204, 21) if i % 2 == 0 else (24, 24, 27)
        da.rectangle([x0, 0, x0 + S // 4 - 1, S], fill=col)
        for ry in range(12, S, 18):
            dh.line([(x0 + 4, ry), (x0 + S // 4 - 4, ry)], fill=245, width=4)
    out["speed_breaker"] = _save_pbr_set("speed_breaker", alb, rough_val=190, height_map=hm)

    # 5. Polished Reflective Indian Granite Tower Lobby (Low Roughness = Mirror Camera Trap!)
    alb = Image.new("RGB", (S, S), (212, 204, 196))
    hm = Image.new("L", (S, S), 235)
    da, dh = ImageDraw.Draw(alb), ImageDraw.Draw(hm)
    for _ in range(3000):
        px, py = rng.randint(0, S - 1), rng.randint(0, S - 1)
        c = rng.choice([(170, 162, 154), (235, 230, 224), (132, 125, 120)])
        da.point((px, py), fill=c)
    for g in range(0, S, 64):
        da.line([(g, 0), (g, S)], fill=(155, 148, 140), width=1)
        da.line([(0, g), (S, g)], fill=(155, 148, 140), width=1)
        dh.line([(g, 0), (g, S)], fill=140, width=1)
        dh.line([(0, g), (S, g)], fill=140, width=1)
    out["polished_granite"] = _save_pbr_set("polished_granite", alb, rough_val=24, height_map=hm)

    # 6. Residential Floor 12 Vitrified Tile
    alb = Image.new("RGB", (S, S), (236, 233, 228))
    hm = Image.new("L", (S, S), 230)
    da, dh = ImageDraw.Draw(alb), ImageDraw.Draw(hm)
    for g in range(0, S, 64):
        da.line([(g, 0), (g, S)], fill=(195, 190, 184), width=1)
        da.line([(0, g), (S, g)], fill=(195, 190, 184), width=1)
        dh.line([(g, 0), (g, S)], fill=175, width=1)
        dh.line([(0, g), (S, g)], fill=175, width=1)
    out["vitrified_corridor"] = _save_pbr_set("vitrified_corridor", alb, rough_val=48, height_map=hm)

    # 7. Tower Facade with Balconies & Windows
    alb = Image.new("RGB", (S, S), (222, 216, 206))
    hm = Image.new("L", (S, S), 195)
    da, dh = ImageDraw.Draw(alb), ImageDraw.Draw(hm)
    for fy in range(0, S, 32):
        da.rectangle([0, fy, S, fy + 5], fill=(168, 162, 152))
        dh.rectangle([0, fy, S, fy + 5], fill=240)
        for wx in range(12, S - 12, 42):
            da.rectangle([wx, fy + 8, wx + 28, fy + 26], fill=(56, 82, 110), outline=(240, 240, 240), width=1)
            dh.rectangle([wx, fy + 8, wx + 28, fy + 26], fill=110)
    out["tower_facade"] = _save_pbr_set("tower_facade", alb, rough_val=165, height_map=hm)

    # 8. HydBot-4W Industrial Shell Texture (3 Stacked Locker Seams + Cyan LED Strip)
    alb = Image.new("RGB", (S, S), (242, 246, 250))
    da = ImageDraw.Draw(alb)
    da.rectangle([0, 0, S, 32], fill=(24, 34, 48))        # Top camera crown
    da.rectangle([0, 30, S, 37], fill=(56, 189, 248))     # Cyan LED indicator strip
    da.rectangle([20, 48, S - 20, 96], outline=(148, 163, 184), width=3)   # Bay 3
    da.rectangle([20, 106, S - 20, 154], outline=(148, 163, 184), width=3) # Bay 2
    da.rectangle([20, 164, S - 20, 232], outline=(148, 163, 184), width=3) # Bay 1
    da.text((88, 238), "HYDBOT-4W", fill=(30, 41, 59))
    out["hydbot_shell"] = _save_pbr_set("hydbot_shell", alb, rough_val=70)

    return out


# =============================================================================
# 2. PROCEDURAL 3D MESH GENERATOR (WAVEFRONT .OBJ + .MTL)
# =============================================================================
class ObjBuilder:
    def __init__(self, name: str, mtl_name: str = "default"):
        self.name = name
        self.mtl_name = mtl_name
        self.verts: list[tuple[float, float, float]] = []
        self.uvs: list[tuple[float, float]] = []
        self.faces: list[tuple[tuple[int, int], ...]] = []

    def add_box(self, cx: float, cy: float, cz: float, sx: float, sy: float, sz: float) -> None:
        hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
        base_v = len(self.verts) + 1
        base_uv = len(self.uvs) + 1
        corners = [
            (cx - hx, cy - hy, cz - hz),
            (cx + hx, cy - hy, cz - hz),
            (cx + hx, cy + hy, cz - hz),
            (cx - hx, cy + hy, cz - hz),
            (cx - hx, cy - hy, cz + hz),
            (cx + hx, cy - hy, cz + hz),
            (cx + hx, cy + hy, cz + hz),
            (cx - hx, cy + hy, cz + hz),
        ]
        self.verts.extend(corners)
        self.uvs.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
        quads = [
            (0, 3, 2, 1),  # bottom
            (4, 5, 6, 7),  # top
            (0, 1, 5, 4),  # front
            (2, 3, 7, 6),  # back
            (1, 2, 6, 5),  # right
            (3, 0, 4, 7),  # left
        ]
        for q in quads:
            self.faces.append(tuple((base_v + vi, base_uv + ui) for ui, vi in enumerate(q)))

    def add_extruded_polygon(self, pts_xy: list[tuple[float, float]], z0: float, z1: float) -> None:
        n = len(pts_xy)
        base_v = len(self.verts) + 1
        base_uv = len(self.uvs) + 1
        for x, y in pts_xy:
            self.verts.append((x, y, z0))
        for x, y in pts_xy:
            self.verts.append((x, y, z1))
        self.uvs.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
        # Side quads
        for i in range(n):
            j = (i + 1) % n
            self.faces.append((
                (base_v + i, base_uv),
                (base_v + j, base_uv + 1),
                (base_v + n + j, base_uv + 2),
                (base_v + n + i, base_uv + 3),
            ))
        # Top & bottom fans
        for i in range(1, n - 1):
            self.faces.append(((base_v + n, base_uv), (base_v + n + i, base_uv + 1), (base_v + n + i + 1, base_uv + 2)))
            self.faces.append(((base_v, base_uv), (base_v + i + 1, base_uv + 1), (base_v + i, base_uv + 2)))

    def add_cylinder(self, cx: float, cy: float, cz: float, radius: float, height: float, segs: int = 16, axis: str = "z") -> None:
        pts = [(cx + math.cos(2 * math.pi * i / segs) * radius, cy + math.sin(2 * math.pi * i / segs) * radius) for i in range(segs)]
        if axis == "z":
            self.add_extruded_polygon(pts, cz - height / 2.0, cz + height / 2.0)
        elif axis == "y":
            # Wheel oriented with axle along Y
            base_v = len(self.verts) + 1
            base_uv = len(self.uvs) + 1
            self.uvs.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
            for sign in (-1.0, 1.0):
                for i in range(segs):
                    ang = 2 * math.pi * i / segs
                    self.verts.append((cx + math.cos(ang) * radius, cy + sign * height / 2.0, cz + math.sin(ang) * radius))
            for i in range(segs):
                j = (i + 1) % segs
                self.faces.append(((base_v + i, base_uv), (base_v + j, base_uv + 1), (base_v + segs + j, base_uv + 2), (base_v + segs + i, base_uv + 3)))
            for i in range(1, segs - 1):
                self.faces.append(((base_v, base_uv), (base_v + i + 1, base_uv + 1), (base_v + i, base_uv + 2)))
                self.faces.append(((base_v + segs, base_uv), (base_v + segs + i, base_uv + 1), (base_v + segs + i + 1, base_uv + 2)))

    def write(self, path: Path, tex_rel: str | None = None, kd: tuple[float, float, float] = (0.8, 0.8, 0.8)) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        mtl_path = path.with_suffix(".mtl")
        mtl_lines = [
            f"newmtl {self.mtl_name}",
            f"Kd {kd[0]:.3f} {kd[1]:.3f} {kd[2]:.3f}",
            "Ks 0.25 0.25 0.25",
            "Ns 64.0",
        ]
        if tex_rel:
            mtl_lines.append(f"map_Kd {tex_rel}")
        mtl_path.write_text("\n".join(mtl_lines) + "\n", encoding="utf-8")

        lines = [f"# Procedural 3D Asset: {self.name}", f"mtllib {mtl_path.name}", f"o {self.name}", f"usemtl {self.mtl_name}"]
        for x, y, z in self.verts:
            lines.append(f"v {x:.5f} {y:.5f} {z:.5f}")
        for u, v in self.uvs:
            lines.append(f"vt {u:.4f} {v:.4f}")
        for f in self.faces:
            toks = " ".join(f"{vi}/{ti}" for vi, ti in f)
            lines.append(f"f {toks}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path


def rounded_rect_pts(length: float, width: float, radius: float, segs_per_corner: int = 4) -> list[tuple[float, float]]:
    hl, hw = length / 2.0 - radius, width / 2.0 - radius
    centers = [(hl, hw, 0.0), (-hl, hw, math.pi / 2), (-hl, -hw, math.pi), (hl, -hw, 1.5 * math.pi)]
    pts: list[tuple[float, float]] = []
    for cx, cy, start_a in centers:
        for i in range(segs_per_corner + 1):
            a = start_a + (math.pi / 2.0) * (i / segs_per_corner)
            pts.append((cx + math.cos(a) * radius, cy + math.sin(a) * radius))
    return pts


def generate_all_meshes() -> dict[str, Path]:
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    meshes: dict[str, Path] = {}

    # 1. HydBot-4W Rounded Slim Body (50W x 66L x 95H cm + sensor crown)
    hb = ObjBuilder("hydbot_4w_body", "hydbot_mat")
    base_pts = rounded_rect_pts(0.66, 0.50, 0.09)
    hb.add_extruded_polygon(base_pts, 0.075, 0.285)  # Heavy bottom chassis
    upper_pts = rounded_rect_pts(0.62, 0.48, 0.085)
    hb.add_extruded_polygon(upper_pts, 0.285, 0.86)  # 3 stacked cargo lockers
    crown_pts = rounded_rect_pts(0.54, 0.42, 0.08)
    hb.add_extruded_polygon(crown_pts, 0.86, 0.95)   # 360° 6-camera crown
    meshes["hydbot_4w_body"] = hb.write(MESH_DIR / "hydbot_4w_body.obj", "../textures/hydbot_shell_albedo.png", (0.94, 0.96, 0.98))

    # 2. HydBot-4W 10-inch Non-Marking Grey Tire
    wh = ObjBuilder("hydbot_4w_wheel", "tpr_tire_mat")
    wh.add_cylinder(0.0, 0.0, 0.0, radius=0.12, height=0.065, segs=20, axis="y")
    meshes["hydbot_4w_wheel"] = wh.write(MESH_DIR / "hydbot_4w_wheel.obj", None, (0.48, 0.52, 0.56))

    # 3. Multi-Part Indian SUV (Lower Body + Cabin + 4 Wheels)
    suv = ObjBuilder("indian_suv", "suv_mat")
    suv.add_box(0.0, 0.0, 0.62, 4.45, 1.85, 0.72)   # Lower chassis
    suv.add_box(-0.25, 0.0, 1.28, 2.35, 1.62, 0.66) # Cabin greenhouse
    for wx in (-1.35, 1.35):
        for wy in (-0.86, 0.86):
            suv.add_cylinder(wx, wy, 0.34, 0.34, 0.24, segs=14, axis="y")
    meshes["indian_suv"] = suv.write(MESH_DIR / "indian_suv.obj", None, (0.82, 0.86, 0.90))

    # 4. Indian Two-Wheeler Scooter
    sc = ObjBuilder("parked_scooter", "scooter_mat")
    sc.add_box(0.0, 0.0, 0.42, 1.45, 0.52, 0.34)    # Floorboard & body
    sc.add_box(0.55, 0.0, 0.78, 0.26, 0.46, 0.62)   # Front apron
    sc.add_box(0.52, 0.0, 1.08, 0.14, 0.68, 0.10)   # Handlebar
    sc.add_box(-0.28, 0.0, 0.72, 0.72, 0.36, 0.18)  # Seat
    sc.add_cylinder(0.62, 0.0, 0.24, 0.24, 0.10, segs=12, axis="y")
    sc.add_cylinder(-0.58, 0.0, 0.24, 0.24, 0.10, segs=12, axis="y")
    meshes["parked_scooter"] = sc.write(MESH_DIR / "parked_scooter.obj", None, (0.25, 0.32, 0.42))

    # 5. Trapezoidal 3D Raised Rubber Speed Breaker (True 7.5 cm Bump Profile!)
    sb = ObjBuilder("speed_breaker_wedge", "speed_breaker_mat")
    # Extrude trapezoidal profile along 6m road width
    sb.add_box(0.0, 0.0, 0.025, 6.0, 0.38, 0.05)
    sb.add_box(0.0, 0.0, 0.0625, 6.0, 0.22, 0.025)
    meshes["speed_breaker_wedge"] = sb.write(MESH_DIR / "speed_breaker_wedge.obj", "../textures/speed_breaker_albedo.png", (0.98, 0.80, 0.08))

    # 6. Basement Structural Pillar (with beveled edges + hazard stencil texture)
    pil = ObjBuilder("basement_pillar", "pillar_mat")
    pil.add_extruded_polygon(rounded_rect_pts(0.75, 0.75, 0.06, 2), 0.0, 3.4)
    meshes["basement_pillar"] = pil.write(MESH_DIR / "basement_pillar.obj", "../textures/basement_pillar_albedo.png", (0.65, 0.68, 0.72))

    # 7. Smart Parcel Locker Bank (at Service Gate / Tower Lobby)
    lk = ObjBuilder("smart_locker_bank", "locker_mat")
    lk.add_box(0.0, 0.0, 0.975, 2.4, 0.65, 1.95)
    lk.add_box(0.0, -0.34, 1.25, 0.40, 0.04, 0.32)  # Touchscreen kiosk
    meshes["smart_locker_bank"] = lk.write(MESH_DIR / "smart_locker_bank.obj", None, (0.12, 0.23, 0.38))

    # 8. Frameless Glass Lobby Door with Steel Handles
    gd = ObjBuilder("glass_lobby_door", "glass_mat")
    gd.add_box(0.0, 0.0, 1.20, 1.40, 0.03, 2.40)    # Glass panel
    gd.add_cylinder(0.55, 0.06, 1.10, 0.02, 0.65, segs=8, axis="z")
    gd.add_cylinder(0.55, -0.06, 1.10, 0.02, 0.65, segs=8, axis="z")
    meshes["glass_lobby_door"] = gd.write(MESH_DIR / "glass_lobby_door.obj", None, (0.72, 0.90, 0.98))

    # 9. Corridor Clutter: Wooden Shoe Rack + Potted Plant
    sr = ObjBuilder("corridor_shoe_rack", "wood_mat")
    sr.add_box(0.0, 0.0, 0.475, 0.85, 0.36, 0.95)
    meshes["corridor_shoe_rack"] = sr.write(MESH_DIR / "corridor_shoe_rack.obj", None, (0.48, 0.24, 0.08))

    pp = ObjBuilder("potted_plant", "plant_mat")
    pp.add_cylinder(0.0, 0.0, 0.22, 0.18, 0.44, segs=12, axis="z")
    pp.add_cylinder(0.0, 0.0, 0.58, 0.24, 0.34, segs=10, axis="z")
    meshes["potted_plant"] = pp.write(MESH_DIR / "potted_plant.obj", None, (0.12, 0.52, 0.24))

    return meshes


def main() -> None:
    tex = generate_all_textures()
    meshes = generate_all_meshes()
    print(f"Generated {len(tex)} PBR texture sets (albedo/roughness/normal) in {TEX_DIR}")
    print(f"Generated {len(meshes)} reusable 3D meshes (.obj + .mtl) in {MESH_DIR}")


if __name__ == "__main__":
    main()
