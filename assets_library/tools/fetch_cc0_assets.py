#!/usr/bin/env python3
"""
Poly Haven CC0 1K PBR Texture & HDRI Fetcher for DeccanHeights_Sim v4.

Queries the official Poly Haven public API (`https://api.polyhaven.com/files/<asset_id>`)
using `flooring_materials[*].polyhaven_candidates` and `hdri_presets` from
`config/indian_society_v2_catalog.json`.

Downloads real CC0 1K PBR maps (albedo, roughness, normal) into:
  assets_library/materials_pbr_1k/<mat_id>/{albedo.png, roughness.png, normal.png}
and 1K/2K HDRIs into:
  assets_library/materials_pbr_1k/hdris/<preset_id>.hdr

If offline, rate-limited, or if a material has no Poly Haven candidates (e.g. monsoon_puddle_water),
gracefully falls back to the pure-Python procedural 1K PBR generator in
`generator/build_modular_assets.py` and writes a clean CC0 attribution manifest at:
  assets_library/materials_pbr_1k/materials_manifest.json
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent.parent
CATALOG_PATH = ROOT / "config" / "indian_society_v2_catalog.json"
MAT_PBR_DIR = ROOT / "assets_library" / "materials_pbr_1k"
HDRI_DIR = MAT_PBR_DIR / "hdris"
MANIFEST_PATH = MAT_PBR_DIR / "materials_manifest.json"

POLYHAVEN_FILES_API = "https://api.polyhaven.com/files/{asset_id}"
USER_AGENT = "DeccanHeightsSim-AssetFetcher/2.0 (CC0 Robotics Simulation)"


def _http_get_bytes(url: str, timeout: float) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _query_polyhaven_files(asset_id: str, timeout: float) -> dict:
    raw = _http_get_bytes(POLYHAVEN_FILES_API.format(asset_id=asset_id), timeout=timeout)
    return json.loads(raw.decode("utf-8"))


def _extract_map_url(files_json: dict, channel_keys: tuple[str, ...], resolution: str) -> str | None:
    for ck in channel_keys:
        node = files_json.get(ck)
        if not isinstance(node, dict):
            continue
        res_node = node.get(resolution) or node.get("1k") or node.get("2k")
        if not isinstance(res_node, dict):
            continue
        for fmt in ("png", "jpg", "jpeg"):
            fmt_node = res_node.get(fmt)
            if isinstance(fmt_node, dict) and "url" in fmt_node:
                return str(fmt_node["url"])
    return None


def _download_image_as_png(url: str, dest: Path, mode: str, timeout: float, target_px: int = 1024) -> None:
    data = _http_get_bytes(url, timeout=timeout)
    img = Image.open(io.BytesIO(data)).convert(mode)
    if img.size != (target_px, target_px):
        img = img.resize((target_px, target_px), Image.Resampling.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest, optimize=True)


def _generate_fallback_sky_preview(preset_id: str, spec: dict, dest: Path) -> Path:
    """Generate a lightweight synthetic equirectangular sky-dome fallback PNG when offline."""
    w, h = 1024, 512
    elev = float(spec.get("elevation_deg", 45))
    lux = float(spec.get("sun_lux", 50000))
    if preset_id == "hyderabad_noon":
        zenith, horizon, ground, sun_col = (58, 128, 224), (192, 222, 246), (118, 112, 104), (255, 252, 232)
    elif preset_id == "sunset_glare":
        zenith, horizon, ground, sun_col = (54, 68, 128), (244, 134, 64), (72, 58, 52), (255, 214, 128)
    elif preset_id == "monsoon_overcast":
        zenith, horizon, ground, sun_col = (102, 112, 124), (168, 176, 184), (82, 86, 90), (204, 210, 216)
    else:  # night_patrol
        zenith, horizon, ground, sun_col = (10, 14, 28), (24, 30, 48), (14, 16, 20), (196, 210, 232)

    img = Image.new("RGB", (w, h))
    draw = ImageDraw.Draw(img)
    mid = h // 2
    for y in range(h):
        if y < mid:
            t = y / max(1, mid - 1)
            c = tuple(int(zenith[i] * (1 - t) + horizon[i] * t) for i in range(3))
        else:
            t = (y - mid) / max(1, h - mid - 1)
            c = tuple(int(horizon[i] * (1 - t) + ground[i] * t) for i in range(3))
        draw.line([(0, y), (w, y)], fill=c)

    if elev > -5 and lux > 100:
        sy = int(mid - (elev / 90.0) * mid)
        sx = int(w * 0.35)
        for rad, alpha_fac in ((48, 0.35), (26, 0.7), (14, 1.0)):
            col = tuple(min(255, int(horizon[i] * (1 - alpha_fac) + sun_col[i] * alpha_fac)) for i in range(3))
            draw.ellipse([sx - rad, sy - rad, sx + rad, sy + rad], fill=col)

    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest, optimize=True)
    return dest


def fetch_cc0_materials_and_hdris(
    resolution: str = "1k",
    hdri_resolution: str = "1k",
    timeout: float = 8.0,
    force: bool = False,
    offline: bool = False,
    fetch_materials: bool = True,
    fetch_hdris: bool = True,
) -> dict:
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))

    # Lazy import procedural fallback generator from generator/build_modular_assets.py
    sys.path.insert(0, str(ROOT / "generator"))
    from build_modular_assets import generate_single_pbr_material

    manifest: dict = {
        "schema_version": catalog.get("schema_version", "2.0.0"),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "license": "CC0-1.0",
        "polyhaven_api": "https://api.polyhaven.com/files/<asset_id>",
        "materials": {},
        "hdris": {},
    }

    network_ok = not offline

    if fetch_materials:
        for mat_id, spec in catalog["flooring_materials"].items():
            mat_dir = MAT_PBR_DIR / mat_id
            p_alb = mat_dir / "albedo.png"
            p_rgh = mat_dir / "roughness.png"
            p_nrm = mat_dir / "normal.png"
            candidates = list(spec.get("polyhaven_candidates", []))

            source = "procedural_cc0_fallback"
            chosen_candidate = None
            note = "Procedural 1K PBR generator (CC0)"

            if network_ok and candidates and (force or not (p_alb.exists() and p_rgh.exists() and p_nrm.exists())):
                for cand in candidates:
                    try:
                        fjson = _query_polyhaven_files(cand, timeout=timeout)
                        u_alb = _extract_map_url(fjson, ("Diffuse", "diff", "albedo"), resolution)
                        u_rgh = _extract_map_url(fjson, ("Rough", "rough", "arm"), resolution)
                        u_nrm = _extract_map_url(fjson, ("nor_gl", "nor_dx", "Normal"), resolution)
                        if u_alb and u_rgh and u_nrm:
                            _download_image_as_png(u_alb, p_alb, "RGB", timeout=timeout)
                            _download_image_as_png(u_rgh, p_rgh, "L", timeout=timeout)
                            _download_image_as_png(u_nrm, p_nrm, "RGB", timeout=timeout)
                            source = "polyhaven_cc0"
                            chosen_candidate = cand
                            note = f"Downloaded from Poly Haven CC0 ({cand} @ {resolution})"
                            print(f"[PolyHaven] {mat_id:24s} <- {cand} ({resolution} CC0)")
                            break
                    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                        note = f"Offline/API fallback ({type(exc).__name__}); using procedural 1K PBR"
                        if isinstance(exc, (urllib.error.URLError, TimeoutError, OSError)):
                            network_ok = False
                            break

            if source != "polyhaven_cc0":
                if force or not (p_alb.exists() and p_rgh.exists() and p_nrm.exists()):
                    generate_single_pbr_material(mat_id, spec, out_dir=mat_dir)
                print(f"[Fallback ] {mat_id:24s} <- procedural 1K PBR ({note})")

            manifest["materials"][mat_id] = {
                "label": spec.get("label", mat_id),
                "source": source,
                "polyhaven_asset_id": chosen_candidate,
                "license": "CC0-1.0",
                "resolution": "1024x1024",
                "dry_friction": spec.get("dry_friction"),
                "wet_friction": spec.get("wet_friction"),
                "roughness": spec.get("roughness"),
                "note": note,
                "files": {
                    "albedo": str(p_alb.relative_to(ROOT).as_posix()),
                    "roughness": str(p_rgh.relative_to(ROOT).as_posix()),
                    "normal": str(p_nrm.relative_to(ROOT).as_posix()),
                },
            }

    if fetch_hdris:
        HDRI_DIR.mkdir(parents=True, exist_ok=True)
        for preset_id, spec in catalog.get("hdri_presets", {}).items():
            ph_id = spec["polyhaven_id"]
            hdr_path = HDRI_DIR / f"{preset_id}.hdr"
            fb_path = HDRI_DIR / f"{preset_id}_fallback.png"
            source = "procedural_sky_fallback"
            note = "Synthetic equirectangular sky preview (offline fallback)"
            out_file = fb_path

            if network_ok and (force or not hdr_path.exists()):
                try:
                    fjson = _query_polyhaven_files(ph_id, timeout=timeout)
                    hdri_node = fjson.get("hdri", {})
                    res_node = hdri_node.get(hdri_resolution) or hdri_node.get("1k") or hdri_node.get("2k") or {}
                    fmt_node = res_node.get("hdr") or res_node.get("exr")
                    if isinstance(fmt_node, dict) and "url" in fmt_node:
                        data = _http_get_bytes(str(fmt_node["url"]), timeout=timeout)
                        hdr_path.write_bytes(data)
                        source = "polyhaven_cc0"
                        note = f"Downloaded from Poly Haven CC0 ({ph_id} @ {hdri_resolution})"
                        out_file = hdr_path
                        print(f"[PolyHaven] HDRI {preset_id:19s} <- {ph_id} ({hdri_resolution} CC0)")
                except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                    note = f"Offline/API fallback ({type(exc).__name__}); synthetic sky preview"
                    if isinstance(exc, (urllib.error.URLError, TimeoutError, OSError)):
                        network_ok = False
            elif hdr_path.exists():
                source = "polyhaven_cc0"
                note = f"Existing Poly Haven CC0 HDRI ({ph_id})"
                out_file = hdr_path

            if source != "polyhaven_cc0":
                if force or not fb_path.exists():
                    _generate_fallback_sky_preview(preset_id, spec, fb_path)
                print(f"[Fallback ] HDRI {preset_id:19s} <- {fb_path.name}")

            manifest["hdris"][preset_id] = {
                "polyhaven_id": ph_id,
                "source": source,
                "license": "CC0-1.0",
                "sun_lux": spec.get("sun_lux"),
                "elevation_deg": spec.get("elevation_deg"),
                "note": note,
                "file": str(out_file.relative_to(ROOT).as_posix()),
            }

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nManifest written: {MANIFEST_PATH}")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch CC0 1K PBR textures & HDRIs from Poly Haven with procedural fallback.")
    parser.add_argument("--resolution", default="1k", choices=["1k", "2k"], help="Texture resolution (default: 1k)")
    parser.add_argument("--hdri-resolution", default="1k", choices=["1k", "2k"], help="HDRI resolution (default: 1k)")
    parser.add_argument("--timeout", type=float, default=6.0, help="HTTP timeout seconds (default: 6.0)")
    parser.add_argument("--force", action="store_true", help="Re-download or regenerate existing assets")
    parser.add_argument("--offline", action="store_true", help="Skip network calls and use procedural CC0 fallback directly")
    parser.add_argument("--no-materials", action="store_true", help="Skip flooring PBR materials")
    parser.add_argument("--no-hdris", action="store_true", help="Skip HDRI presets")
    args = parser.parse_args()

    fetch_cc0_materials_and_hdris(
        resolution=args.resolution,
        hdri_resolution=args.hdri_resolution,
        timeout=args.timeout,
        force=args.force,
        offline=args.offline,
        fetch_materials=not args.no_materials,
        fetch_hdris=not args.no_hdris,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
