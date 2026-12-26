#!/usr/bin/env python3
"""
Poly Haven CC0 1K/2K Photo PBR Texture & HDRI Fetcher for DeccanHeights_Sim v5.

Queries the official Poly Haven public API (`https://api.polyhaven.com/files/<asset_id>`)
using `flooring_materials[*].polyhaven_candidates` from `config/indian_society_v5_catalog.json`
(default; configurable via `--catalog`) and `hdri_presets` (auto-merged from v2 catalog when
not duplicated in v5).

Downloads REAL photographic CC0 PBR maps into:
  assets_library/materials_pbr_1k/<mat_id>/{albedo.png, roughness.png, normal.png}
  - `Diffuse` / `diff` / `albedo` -> RGB `albedo.png` (1024x1024 PNG)
  - `Rough` / `rough` (or green channel of packed `arm`) -> L `roughness.png` (1024x1024 PNG)
  - `nor_gl` (or green-inverted `nor_dx`) -> RGB `normal.png` (1024x1024 PNG)
and 1K/2K HDRIs into:
  assets_library/materials_pbr_1k/hdris/<preset_id>.hdr

Use `--force` to replace procedural fallback PNGs with real photographic CC0 textures from
Poly Haven. If offline, rate-limited, or if a material has no Poly Haven candidates
(e.g. `monsoon_puddle_water`), gracefully falls back to the pure-Python procedural 1K PBR
generators (`build_v5_expansion_assets.py` / `build_modular_assets.py`) and writes a clean
CC0 attribution manifest at `assets_library/materials_pbr_1k/materials_manifest.json`.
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

from PIL import Image, ImageChops, ImageDraw

ROOT = Path(__file__).resolve().parent.parent.parent
V5_CATALOG_PATH = ROOT / "config" / "indian_society_v5_catalog.json"
V4_CATALOG_PATH = ROOT / "config" / "indian_society_v2_catalog.json"
CATALOG_PATH = V5_CATALOG_PATH
MAT_PBR_DIR = ROOT / "assets_library" / "materials_pbr_1k"
HDRI_DIR = MAT_PBR_DIR / "hdris"
MANIFEST_PATH = MAT_PBR_DIR / "materials_manifest.json"

POLYHAVEN_FILES_API = "https://api.polyhaven.com/files/{asset_id}"
USER_AGENT = "DeccanHeightsSim-AssetFetcher/5.0 (CC0 Robotics Simulation)"


def _http_get_bytes(url: str, timeout: float) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _query_polyhaven_files(asset_id: str, timeout: float) -> dict:
    raw = _http_get_bytes(POLYHAVEN_FILES_API.format(asset_id=asset_id), timeout=timeout)
    return json.loads(raw.decode("utf-8"))


def _extract_map_info(
    files_json: dict,
    channel_keys: tuple[str, ...],
    resolution: str,
) -> tuple[str | None, str | None]:
    """Return `(url, matched_channel_key)` for the best available PNG/JPG map at requested resolution."""
    res_order: list[str] = []
    for r in (resolution, "1k", "2k"):
        if r not in res_order:
            res_order.append(r)

    for ck in channel_keys:
        node = files_json.get(ck)
        if not isinstance(node, dict):
            continue
        for res in res_order:
            res_node = node.get(res)
            if not isinstance(res_node, dict):
                continue
            for fmt in ("png", "jpg", "jpeg"):
                fmt_node = res_node.get(fmt)
                if isinstance(fmt_node, dict) and fmt_node.get("url"):
                    return str(fmt_node["url"]), ck
    return None, None


def _extract_map_url(files_json: dict, channel_keys: tuple[str, ...], resolution: str) -> str | None:
    """Backward-compatible wrapper returning just the resolved map URL."""
    url, _ = _extract_map_info(files_json, channel_keys, resolution)
    return url


def _convert_image_bytes_to_png(
    data: bytes,
    dest: Path,
    mode: str,
    target_px: int = 1024,
    extract_green_channel: bool = False,
    invert_green_normal: bool = False,
) -> None:
    """Decode PNG/JPG bytes via Pillow, normalize channel convention, resize cleanly, and save PNG."""
    with Image.open(io.BytesIO(data)) as raw_img:
        if extract_green_channel:
            # Poly Haven `arm` packs AO (R), Roughness (G), Metalness (B)
            rgb = raw_img.convert("RGB")
            img = rgb.split()[1]  # Exact roughness channel as mode 'L'
        elif invert_green_normal:
            # Convert DirectX tangent-space normal (`nor_dx`) to OpenGL (`nor_gl`) by flipping G
            r, g, b = raw_img.convert("RGB").split()
            img = Image.merge("RGB", (r, ImageChops.invert(g), b))
        else:
            img = raw_img.convert(mode)

        if img.size != (target_px, target_px):
            img = img.resize((target_px, target_px), Image.Resampling.LANCZOS)
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.save(dest, format="PNG", optimize=True)


def _download_image_as_png(
    url: str,
    dest: Path,
    mode: str,
    timeout: float,
    target_px: int = 1024,
    extract_green_channel: bool = False,
    invert_green_normal: bool = False,
) -> None:
    data = _http_get_bytes(url, timeout=timeout)
    _convert_image_bytes_to_png(
        data,
        dest=dest,
        mode=mode,
        target_px=target_px,
        extract_green_channel=extract_green_channel,
        invert_green_normal=invert_green_normal,
    )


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


def _rel_posix(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT).as_posix())
    except ValueError:
        return str(p.as_posix())


def _resolve_catalog_path(catalog_arg: str | Path | None) -> Path:
    if catalog_arg is None:
        return V5_CATALOG_PATH if V5_CATALOG_PATH.exists() else V4_CATALOG_PATH
    p = Path(catalog_arg)
    if not p.is_absolute():
        p = ROOT / p
    return p


def _load_hdri_presets(catalog: dict) -> dict:
    if catalog.get("hdri_presets"):
        return dict(catalog["hdri_presets"])
    if V4_CATALOG_PATH.exists():
        v4 = json.loads(V4_CATALOG_PATH.read_text(encoding="utf-8"))
        if v4.get("hdri_presets"):
            return dict(v4["hdri_presets"])
    return {}


def fetch_cc0_materials_and_hdris(
    catalog_path: str | Path | None = None,
    resolution: str = "1k",
    hdri_resolution: str = "1k",
    timeout: float = 12.0,
    force: bool = False,
    offline: bool = False,
    fetch_materials: bool = True,
    fetch_hdris: bool = True,
) -> dict:
    cat_path = _resolve_catalog_path(catalog_path)
    catalog = json.loads(cat_path.read_text(encoding="utf-8"))
    target_px = 2048 if resolution == "2k" else 1024

    # Load previous manifest so non-forced runs preserve existing source provenance
    prev_manifest: dict = {}
    if MANIFEST_PATH.exists():
        try:
            prev_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            prev_manifest = {}

    # Lazy import procedural fallback generator supporting all 14 v4+v5 flooring materials
    sys.path.insert(0, str(ROOT / "generator"))
    try:
        from build_v5_expansion_assets import generate_v5_pbr_material as _gen_fallback_pbr
    except ImportError:
        from build_modular_assets import generate_single_pbr_material as _gen_fallback_pbr

    try:
        cat_rel = str(cat_path.relative_to(ROOT).as_posix())
    except ValueError:
        cat_rel = str(cat_path)

    manifest: dict = {
        "schema_version": catalog.get("schema_version", "5.0.0"),
        "catalog": cat_rel,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "license": "CC0-1.0",
        "polyhaven_api": "https://api.polyhaven.com/files/<asset_id>",
        "summary": {
            "total_materials": 0,
            "polyhaven_downloaded": 0,
            "procedural_fallback": 0,
            "total_hdris": 0,
            "hdris_polyhaven": 0,
        },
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
            files_exist = p_alb.exists() and p_rgh.exists() and p_nrm.exists()
            candidates = list(spec.get("polyhaven_candidates", []))

            prev_entry = prev_manifest.get("materials", {}).get(mat_id, {})
            source = "procedural_cc0_fallback"
            chosen_candidate = None
            downloaded_urls: dict[str, str] = {}
            note = "Procedural 1K PBR generator (CC0)"

            if not force and files_exist and prev_entry.get("source") == "polyhaven_cc0":
                source = "polyhaven_cc0"
                chosen_candidate = prev_entry.get("polyhaven_asset_id")
                downloaded_urls = dict(prev_entry.get("downloaded_urls", {}))
                note = prev_entry.get("note", f"Existing Poly Haven CC0 ({chosen_candidate})")
                print(f"[Cached   ] {mat_id:26s} <- {chosen_candidate} (existing Poly Haven CC0)")
            elif network_ok and candidates and (force or not files_exist):
                last_err: str | None = None
                for cand in candidates:
                    try:
                        fjson = _query_polyhaven_files(cand, timeout=timeout)
                        u_alb, k_alb = _extract_map_info(fjson, ("Diffuse", "diff", "col", "albedo", "BaseColor"), resolution)
                        u_rgh, k_rgh = _extract_map_info(fjson, ("Rough", "rough", "roughness", "arm"), resolution)
                        u_nrm, k_nrm = _extract_map_info(fjson, ("nor_gl", "Normal", "normal", "nor_dx"), resolution)
                        if not (u_alb and u_rgh and u_nrm):
                            last_err = f"Candidate '{cand}' missing channels (alb={k_alb}, rgh={k_rgh}, nrm={k_nrm})"
                            continue

                        _download_image_as_png(u_alb, p_alb, "RGB", timeout=timeout, target_px=target_px)
                        _download_image_as_png(
                            u_rgh,
                            p_rgh,
                            "L",
                            timeout=timeout,
                            target_px=target_px,
                            extract_green_channel=(k_rgh == "arm"),
                        )
                        _download_image_as_png(
                            u_nrm,
                            p_nrm,
                            "RGB",
                            timeout=timeout,
                            target_px=target_px,
                            invert_green_normal=(k_nrm == "nor_dx"),
                        )
                        source = "polyhaven_cc0"
                        chosen_candidate = cand
                        downloaded_urls = {
                            "albedo": u_alb,
                            "roughness": u_rgh,
                            "normal": u_nrm,
                        }
                        note = f"Downloaded from Poly Haven CC0 ({cand} @ {resolution}: {k_alb}/{k_rgh}/{k_nrm})"
                        print(f"[PolyHaven] {mat_id:26s} <- {cand} ({resolution} CC0: {k_alb}/{k_rgh}/{k_nrm})")
                        break
                    except urllib.error.HTTPError as exc:
                        # Single missing/rate-limited slug should try the next candidate, NOT kill network_ok!
                        last_err = f"HTTP {exc.code} for '{cand}'"
                        print(f"[Warn     ] {mat_id:26s} candidate '{cand}' returned HTTP {exc.code}; trying next...")
                        continue
                    except (urllib.error.URLError, TimeoutError, OSError) as exc:
                        last_err = f"Network/offline ({type(exc).__name__})"
                        network_ok = False
                        break
                    except (json.JSONDecodeError, ValueError) as exc:
                        last_err = f"Decode error for '{cand}' ({type(exc).__name__})"
                        continue

                if source != "polyhaven_cc0" and last_err:
                    note = f"{last_err}; using procedural 1K PBR"

            if source != "polyhaven_cc0":
                if not files_exist or (force and not candidates):
                    _gen_fallback_pbr(mat_id, spec, out_dir=mat_dir)
                elif force and not network_ok and not files_exist:
                    _gen_fallback_pbr(mat_id, spec, out_dir=mat_dir)
                print(f"[Fallback ] {mat_id:26s} <- procedural 1K PBR ({note})")

            manifest["materials"][mat_id] = {
                "label": spec.get("label", mat_id),
                "roughness_tier": spec.get("roughness_tier"),
                "source": source,
                "polyhaven_asset_id": chosen_candidate,
                "license": "CC0-1.0",
                "resolution": f"{target_px}x{target_px}",
                "dry_friction": spec.get("dry_friction"),
                "wet_friction": spec.get("wet_friction"),
                "roughness": spec.get("roughness"),
                "bump_mm": spec.get("bump_mm"),
                "note": note,
                "downloaded_urls": downloaded_urls,
                "files": {
                    "albedo": _rel_posix(p_alb),
                    "roughness": _rel_posix(p_rgh),
                    "normal": _rel_posix(p_nrm),
                },
            }

        manifest["summary"]["total_materials"] = len(manifest["materials"])
        manifest["summary"]["polyhaven_downloaded"] = sum(
            1 for m in manifest["materials"].values() if m["source"] == "polyhaven_cc0"
        )
        manifest["summary"]["procedural_fallback"] = sum(
            1 for m in manifest["materials"].values() if m["source"] != "polyhaven_cc0"
        )

    if fetch_hdris:
        HDRI_DIR.mkdir(parents=True, exist_ok=True)
        hdri_presets = _load_hdri_presets(catalog)
        for preset_id, spec in hdri_presets.items():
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
                        print(f"[PolyHaven] HDRI {preset_id:21s} <- {ph_id} ({hdri_resolution} CC0)")
                except urllib.error.HTTPError as exc:
                    note = f"HTTP {exc.code} for HDRI '{ph_id}'"
                except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                    note = f"Offline/API fallback ({type(exc).__name__})"
                    if isinstance(exc, (urllib.error.URLError, TimeoutError, OSError)):
                        network_ok = False

            # Preserve existing .hdr on disk even if offline with --force
            if source != "polyhaven_cc0" and hdr_path.exists() and hdr_path.stat().st_size > 0:
                source = "polyhaven_cc0"
                note = f"Existing Poly Haven CC0 HDRI ({ph_id})"
                out_file = hdr_path
                print(f"[Cached   ] HDRI {preset_id:21s} <- {hdr_path.name} (existing Poly Haven CC0)")
            elif source != "polyhaven_cc0":
                if force or not fb_path.exists():
                    _generate_fallback_sky_preview(preset_id, spec, fb_path)
                print(f"[Fallback ] HDRI {preset_id:21s} <- {fb_path.name}")

            manifest["hdris"][preset_id] = {
                "polyhaven_id": ph_id,
                "source": source,
                "license": "CC0-1.0",
                "sun_lux": spec.get("sun_lux"),
                "elevation_deg": spec.get("elevation_deg"),
                "note": note,
                "file": _rel_posix(out_file),
            }

        manifest["summary"]["total_hdris"] = len(manifest["hdris"])
        manifest["summary"]["hdris_polyhaven"] = sum(
            1 for h in manifest["hdris"].values() if h["source"] == "polyhaven_cc0"
        )

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    s = manifest["summary"]
    print(
        f"\nManifest written: {MANIFEST_PATH} "
        f"(materials: {s['polyhaven_downloaded']}/{s['total_materials']} Poly Haven CC0, "
        f"{s['procedural_fallback']} procedural | HDRIs: {s['hdris_polyhaven']}/{s['total_hdris']})"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch CC0 1K/2K photo PBR textures & HDRIs from Poly Haven with procedural fallback."
    )
    parser.add_argument(
        "--catalog",
        default=str(V5_CATALOG_PATH.relative_to(ROOT).as_posix()),
        help="Path to catalog JSON (default: config/indian_society_v5_catalog.json)",
    )
    parser.add_argument("--resolution", default="1k", choices=["1k", "2k"], help="Texture resolution (default: 1k)")
    parser.add_argument("--hdri-resolution", default="1k", choices=["1k", "2k"], help="HDRI resolution (default: 1k)")
    parser.add_argument("--timeout", type=float, default=12.0, help="HTTP timeout seconds (default: 12.0)")
    parser.add_argument("--force", action="store_true", help="Replace existing/procedural PBR PNGs with Poly Haven CC0 textures")
    parser.add_argument("--offline", action="store_true", help="Skip network calls and use procedural CC0 fallback directly")
    parser.add_argument("--no-materials", action="store_true", help="Skip flooring PBR materials")
    parser.add_argument("--no-hdris", action="store_true", help="Skip HDRI presets")
    args = parser.parse_args()

    fetch_cc0_materials_and_hdris(
        catalog_path=args.catalog,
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
