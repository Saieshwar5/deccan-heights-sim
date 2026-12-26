#!/usr/bin/env python3
"""
NVIDIA Isaac Sim Replicator — Domain Randomization & Synthetic Dataset Pipeline
for DeccanHeights_Sim (20-Acre West Hyderabad Gated Community).

Generates 10,000+ RTX-rendered RGB, Metric Depth, Semantic Segmentation, Instance Segmentation,
and 2D/3D Bounding Box training frames for camera-first Indian residential robotics
(HydBot-4W, CleanBot-4W, WasteBot-HD, GuardBot-Cam).

Domain Randomization Axes:
  1. Hyderabad Solar & Night Patrol Lighting: 20 lux (night) to 100,000 lux (Deccan midday sun),
     low-angle sunset glare (8-18 deg), monsoon overcast, B1 fluorescent flicker, & SUV headlight glare.
  2. Monsoon Wet Granite & Surface PBR Roughness: continuous 0.03 (mirror reflection trap) to 0.85 (dusty dry),
     with dynamic swapping of 512px HD wet granite, paver, epoxy, and vitrified tile textures.
  3. Unstructured Indian Chaos Placement: randomized Indian SUVs, Swiggy/resident scooters,
     festival wedding pandals, 12,000L water tankers, pedestrians, playing kids, stray dogs & trolleys.

Usage (inside NVIDIA Isaac Sim Python environment):
    ./python.sh exports/isaac_usd/deccan_heights_replicator.py --num-frames 10000 --headless
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


# -------------------------------------------------------------------------
# Scene & Asset Paths (Resolved Relative to exports/isaac_usd/)
# -------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
EXPORTS_DIR = SCRIPT_DIR.parent
DEFAULT_STAGE_USDA = SCRIPT_DIR / "deccan_heights.usda"
MESH_DIR = EXPORTS_DIR / "assets" / "meshes"
TEX_HD_DIR = EXPORTS_DIR / "assets" / "textures_hd"
DEFAULT_OUT_DIR = EXPORTS_DIR / "synthetic_dataset_rtx_10k"

# Semantic Taxonomy aligned with config/asset_catalog.json
SEMANTIC_CLASSES: dict[str, int] = {
    "pillar": 1,
    "car": 2,
    "scooter": 3,
    "speed_breaker": 4,
    "drivable_marking": 5,
    "glass_door": 6,
    "puddle": 7,
    "smart_locker": 8,
    "human_adult": 9,
    "human_child": 10,
    "corridor_clutter": 11,
    "plant": 12,
    "fire_door": 13,
    "caution_cone": 14,
    "water_tanker": 15,
    "festival_pandal": 16,
    "boom_gate": 17,
    "stray_dog": 18,
    "housekeeping_trolley": 19,
    "drivable_paver": 20,
    "basement_epoxy": 21,
    "reflective_granite": 22,
    "vitrified_corridor": 23,
}

# Robot Camera Rig Presets (height_m, hfov_deg, pitch_deg, res_wh)
ROBOT_CAMERA_PRESETS: dict[str, dict[str, Any]] = {
    "hydbot_4w": {"cam_z": 0.88, "focal_length_mm": 12.6, "pitch_deg": -8.0, "res": (1280, 720)},
    "cleanbot_4w": {"cam_z": 0.50, "focal_length_mm": 12.6, "pitch_deg": -12.0, "res": (1280, 720)},
    "wastebot_hd": {"cam_z": 0.58, "focal_length_mm": 12.6, "pitch_deg": -8.0, "res": (1280, 720)},
    "guardbot_cam": {"cam_z": 1.18, "focal_length_mm": 18.0, "pitch_deg": -5.0, "res": (1920, 1080)},
}

# Representative West Hyderabad Camera Sampling Zones (min_xyz, max_xyz)
CAMERA_ZONES: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]] = [
    ("podium_walkways", (42.0, 74.0, 0.0), (246.0, 202.0, 0.0)),
    ("service_gate_hub", (176.0, 8.0, 0.0), (248.0, 34.0, 0.0)),
    ("perimeter_driveway_east", (268.0, 22.0, 0.0), (278.0, 258.0, 0.0)),
    ("basement_b1_aisles", (24.0, 32.0, -3.6), (266.0, 246.0, -3.6)),
    ("hdr_ramp_east_transition", (271.0, 48.0, -3.5), (277.0, 84.0, 0.0)),
    ("floor_12_corridor", (2.0, -0.5, 38.0), (26.0, 0.5, 38.0)),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Isaac Sim Replicator Domain Randomization for DeccanHeights_Sim."
    )
    parser.add_argument("--usd-path", type=Path, default=DEFAULT_STAGE_USDA, help="Path to deccan_heights.usda")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for RTX dataset")
    parser.add_argument("--num-frames", type=int, default=10000, help="Number of randomized frames to render (default: 10000)")
    parser.add_argument("--seed", type=int, default=2026, help="Global Replicator RNG seed")
    parser.add_argument("--robot-preset", choices=list(ROBOT_CAMERA_PRESETS.keys()), default="hydbot_4w")
    parser.add_argument("--width", type=int, default=1280, help="Render width in pixels")
    parser.add_argument("--height", type=int, default=720, help="Render height in pixels")
    parser.add_argument("--rt-subframes", type=int, default=8, help="RTX path-tracing subframes per capture")
    parser.add_argument("--headless", action="store_true", help="Run Isaac Sim in headless cloud/GPU mode")
    return parser.parse_args()


def _launch_simulation_app(headless: bool) -> Any:
    """Boot NVIDIA Isaac Sim SimulationApp (supports both Isaac Sim 4.5+ and legacy omni.isaac.kit)."""
    config = {
        "headless": headless,
        "renderer": "RayTracedLighting",
        "anti_aliasing": 3,
        "samples_per_pixel_per_frame": 16,
        "denoiser": True,
    }
    try:
        from isaacsim.simulation_app import SimulationApp  # type: ignore[import-not-found]
    except ImportError:
        from omni.isaac.kit import SimulationApp  # type: ignore[import-not-found]
    return SimulationApp(config)


def _write_dataset_manifest(args: argparse.Namespace) -> Path:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "world": "DeccanHeights_Sim",
        "stage_usd": str(args.usd_path),
        "robot_preset": args.robot_preset,
        "num_frames": args.num_frames,
        "resolution": [args.width, args.height],
        "seed": args.seed,
        "domain_randomization": {
            "lighting_lux_range": [20.0, 100000.0],
            "sun_elevation_deg_range": [-15.0, 82.0],
            "color_temp_kelvin_range": [2700, 6800],
            "wet_granite_roughness_range": [0.03, 0.85],
            "paver_roughness_range": [0.18, 0.92],
            "b1_epoxy_roughness_range": [0.12, 0.58],
            "dynamic_chaos_assets": [
                "indian_suv.obj",
                "parked_scooter.obj",
                "festival_tent_pandal.obj",
                "water_tanker_truck.obj",
                "resident_pedestrian.obj",
                "playing_child.obj",
                "stray_dog.obj",
                "housekeeping_trolley.obj",
            ],
        },
        "outputs": [
            "rgb",
            "distance_to_image_plane",
            "semantic_segmentation",
            "instance_segmentation",
            "bounding_box_2d_tight",
            "bounding_box_3d",
            "normals",
        ],
        "semantic_classes": SEMANTIC_CLASSES,
    }
    manifest_path = args.output_dir / "replicator_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def build_replicator_graph(args: argparse.Namespace) -> None:
    """Construct and execute the full omni.replicator.core DR graph."""
    import omni.replicator.core as rep  # type: ignore[import-not-found]
    import omni.usd  # type: ignore[import-not-found]

    rep.set_global_seed(args.seed)

    # 1. Open DeccanHeights_Sim OpenUSD stage
    usd_ctx = omni.usd.get_context()
    if args.usd_path.exists():
        usd_ctx.open_stage(str(args.usd_path))

    with rep.new_layer(name="DeccanHeights_DR_Layer"):
        # -----------------------------------------------------------------
        # 2. Lighting Rig: Hyderabad 20 lux (Night) -> 100,000 lux (Noon)
        # -----------------------------------------------------------------
        hyderabad_sun = rep.create.light(
            light_type="Distant",
            intensity=65000.0,
            temperature=5600.0,
            angle=1.2,
            rotation=(-68.0, 15.0, 25.0),
            name="HyderabadSunDR",
        )
        sky_dome = rep.create.light(
            light_type="Dome",
            intensity=1200.0,
            temperature=6200.0,
            name="HyderabadSkyDomeDR",
        )
        b1_tube_lights = rep.create.light(
            light_type="Rect",
            intensity=160.0,
            temperature=4200.0,
            scale=(2.4, 0.35, 1.0),
            position=rep.distribution.uniform((30.0, 35.0, -0.35), (260.0, 245.0, -0.35)),
            rotation=(90.0, 0.0, 0.0),
            count=18,
            name="BasementTubeLightsDR",
        )
        robot_led_headlight = rep.create.light(
            light_type="Sphere",
            intensity=2500.0,
            temperature=5800.0,
            scale=0.12,
            name="RobotHeadlightDR",
        )

        # -----------------------------------------------------------------
        # 3. Dynamic Chaos Asset Pools (SUVs, Scooters, Tents, Water Tankers, Pedestrians)
        # -----------------------------------------------------------------
        def _asset_uri(filename: str) -> str:
            return str((MESH_DIR / filename).resolve())

        suv_pool = rep.create.from_usd(
            _asset_uri("indian_suv.obj"),
            semantics=[("class", "car")],
            count=8,
        )
        scooter_pool = rep.create.from_usd(
            _asset_uri("parked_scooter.obj"),
            semantics=[("class", "scooter")],
            count=6,
        )
        pandal_pool = rep.create.from_usd(
            _asset_uri("festival_tent_pandal.obj"),
            semantics=[("class", "festival_pandal")],
            count=2,
        )
        tanker_pool = rep.create.from_usd(
            _asset_uri("water_tanker_truck.obj"),
            semantics=[("class", "water_tanker")],
            count=2,
        )
        resident_pool = rep.create.from_usd(
            _asset_uri("resident_pedestrian.obj"),
            semantics=[("class", "human_adult")],
            count=12,
        )
        child_pool = rep.create.from_usd(
            _asset_uri("playing_child.obj"),
            semantics=[("class", "human_child")],
            count=4,
        )
        dog_pool = rep.create.from_usd(
            _asset_uri("stray_dog.obj"),
            semantics=[("class", "stray_dog")],
            count=3,
        )
        trolley_pool = rep.create.from_usd(
            _asset_uri("housekeeping_trolley.obj"),
            semantics=[("class", "housekeeping_trolley")],
            count=4,
        )

        # -----------------------------------------------------------------
        # 4. Randomizer Registrations
        # -----------------------------------------------------------------
        @rep.randomizer.register
        def randomize_hyderabad_lighting() -> Any:
            # Continuous log-like envelope across 20 lux (night patrol) .. 100,000 lux (harsh Deccan noon)
            with hyderabad_sun:
                rep.modify.attribute(
                    "inputs:intensity",
                    rep.distribution.choice(
                        [
                            rep.distribution.uniform(20.0, 350.0),        # Night patrol
                            rep.distribution.uniform(6000.0, 22000.0),    # Monsoon overcast
                            rep.distribution.uniform(18000.0, 38000.0),   # Low-angle sunset glare
                            rep.distribution.uniform(65000.0, 100000.0),  # Harsh Hyderabad noon
                        ],
                        weights=[0.20, 0.25, 0.25, 0.30],
                    ),
                )
                rep.modify.attribute("inputs:colorTemperature", rep.distribution.uniform(2700.0, 6800.0))
                rep.modify.attribute("inputs:angle", rep.distribution.uniform(0.4, 6.5))
                rep.modify.pose(
                    rotation=rep.distribution.uniform((-82.0, -35.0, 0.0), (-8.0, 35.0, 360.0))
                )
            with sky_dome:
                rep.modify.attribute("inputs:intensity", rep.distribution.uniform(25.0, 3200.0))
                rep.modify.attribute("inputs:colorTemperature", rep.distribution.uniform(3200.0, 7200.0))
            with b1_tube_lights:
                rep.modify.attribute("inputs:intensity", rep.distribution.uniform(80.0, 240.0))
            with robot_led_headlight:
                rep.modify.attribute("inputs:intensity", rep.distribution.choice([0.0, 1800.0, 3600.0]))
            return hyderabad_sun.node

        @rep.randomizer.register
        def randomize_wet_granite_and_surfaces() -> Any:
            # Wet granite roughness sweep: 0.03 (mirror monsoon reflection trap) -> 0.85 (dry dusty stone)
            granite_shaders = rep.get.prims(path_pattern="/World/Looks/GraniteLobbyMat/Shader")
            with granite_shaders:
                rep.modify.attribute("inputs:roughness", rep.distribution.uniform(0.03, 0.85))
                rep.modify.attribute("inputs:metallic", rep.distribution.uniform(0.02, 0.22))

            granite_tex = rep.get.prims(path_pattern="/World/Looks/GraniteLobbyMat/AlbedoTex")
            with granite_tex:
                rep.modify.attribute(
                    "inputs:file",
                    rep.distribution.choice(
                        [
                            str((TEX_HD_DIR / "monsoon_wet_granite_hd_albedo.png").resolve()),
                            str((EXPORTS_DIR / "assets" / "textures" / "polished_granite_albedo.png").resolve()),
                        ]
                    ),
                )

            paver_shaders = rep.get.prims(path_pattern="/World/Looks/PaverMat/Shader")
            with paver_shaders:
                rep.modify.attribute("inputs:roughness", rep.distribution.uniform(0.18, 0.92))

            epoxy_shaders = rep.get.prims(path_pattern="/World/Looks/EpoxyMat/Shader")
            with epoxy_shaders:
                rep.modify.attribute("inputs:roughness", rep.distribution.uniform(0.12, 0.58))

            vitrified_shaders = rep.get.prims(path_pattern="/World/Looks/VitrifiedTileMat/Shader")
            with vitrified_shaders:
                rep.modify.attribute("inputs:roughness", rep.distribution.uniform(0.05, 0.35))

            puddles = rep.get.prims(path_pattern="/World/WaterPuddles/.*")
            with puddles:
                rep.modify.visibility(rep.distribution.choice([True, False], weights=[0.65, 0.35]))
                rep.modify.pose(
                    scale=rep.distribution.uniform((1.4, 1.0, 0.015), (4.8, 3.6, 0.015))
                )
            return granite_shaders.node

        @rep.randomizer.register
        def randomize_dynamic_chaos() -> Any:
            # SUVs on perimeter driveway & Basement B1 drive aisles
            with suv_pool:
                rep.modify.pose(
                    position=rep.distribution.choice(
                        [
                            rep.distribution.uniform((14.0, 14.0, 0.0), (276.0, 24.0, 0.0)),
                            rep.distribution.uniform((270.0, 26.0, 0.0), (278.0, 260.0, 0.0)),
                            rep.distribution.uniform((24.0, 32.0, -3.6), (264.0, 246.0, -3.6)),
                        ]
                    ),
                    rotation=rep.distribution.uniform((0.0, 0.0, 0.0), (0.0, 0.0, 360.0)),
                )
                rep.randomizer.color(
                    colors=rep.distribution.choice(
                        [
                            (0.95, 0.97, 0.99),
                            (0.12, 0.16, 0.23),
                            (0.39, 0.45, 0.55),
                            (0.60, 0.11, 0.11),
                            (0.11, 0.30, 0.84),
                        ]
                    )
                )

            # Swiggy / resident two-wheeler scooters encroaching at Service Gate & curbs
            with scooter_pool:
                rep.modify.pose(
                    position=rep.distribution.uniform((178.0, 10.0, 0.0), (242.0, 28.0, 0.0)),
                    rotation=rep.distribution.uniform((0.0, 0.0, 0.0), (0.0, 0.0, 360.0)),
                )

            # Festival / wedding shamiyana pandals blocking podium plazas
            with pandal_pool:
                rep.modify.visibility(rep.distribution.choice([True, False], weights=[0.55, 0.45]))
                rep.modify.pose(
                    position=rep.distribution.uniform((80.0, 82.0, 0.0), (204.0, 192.0, 0.0)),
                    rotation=rep.distribution.uniform((0.0, 0.0, -25.0), (0.0, 0.0, 25.0)),
                )

            # 12,000L Hyderabad Private Water Tankers partially blocking perimeter / service gate
            with tanker_pool:
                rep.modify.visibility(rep.distribution.choice([True, False], weights=[0.70, 0.30]))
                rep.modify.pose(
                    position=rep.distribution.choice(
                        [
                            rep.distribution.uniform((268.0, 85.0, 0.0), (276.0, 185.0, 0.0)),
                            rep.distribution.uniform((190.0, 14.0, 0.0), (228.0, 26.0, 0.0)),
                        ]
                    ),
                    rotation=rep.distribution.choice([(0.0, 0.0, 0.0), (0.0, 0.0, 90.0), (0.0, 0.0, 180.0)]),
                )

            # Walking Residents, Playing Kids, Stray Dogs & Housekeeping Trolleys
            with resident_pool:
                rep.modify.pose(
                    position=rep.distribution.uniform((48.0, 74.0, 0.0), (240.0, 204.0, 0.0)),
                    rotation=rep.distribution.uniform((0.0, 0.0, 0.0), (0.0, 0.0, 360.0)),
                )
            with child_pool:
                rep.modify.pose(
                    position=rep.distribution.uniform((150.0, 104.0, 0.0), (234.0, 148.0, 0.0)),
                    rotation=rep.distribution.uniform((0.0, 0.0, 0.0), (0.0, 0.0, 360.0)),
                )
            with dog_pool:
                rep.modify.pose(
                    position=rep.distribution.uniform((16.0, 14.0, 0.0), (268.0, 248.0, 0.0)),
                    rotation=rep.distribution.uniform((0.0, 0.0, 0.0), (0.0, 0.0, 360.0)),
                )
            with trolley_pool:
                rep.modify.pose(
                    position=rep.distribution.choice(
                        [
                            rep.distribution.uniform((52.0, 72.0, 0.0), (236.0, 204.0, 0.0)),
                            rep.distribution.uniform((44.0, 52.0, -3.6), (230.0, 224.0, -3.6)),
                            rep.distribution.uniform((4.0, -0.55, 38.0), (24.0, 0.55, 38.0)),
                        ]
                    ),
                    rotation=rep.distribution.uniform((0.0, 0.0, 0.0), (0.0, 0.0, 360.0)),
                )
            return suv_pool.node

        # -----------------------------------------------------------------
        # 5. Robot Stereo / Patrol Camera Rig & RTX Render Product
        # -----------------------------------------------------------------
        rig = ROBOT_CAMERA_PRESETS[args.robot_preset]
        cam_z = rig["cam_z"]
        pitch = rig["pitch_deg"]

        cam_left = rep.create.camera(
            focal_length=rig["focal_length_mm"],
            clipping_range=(0.08, 120.0),
            name=f"{args.robot_preset}_cam_left",
        )
        cam_right = rep.create.camera(
            focal_length=rig["focal_length_mm"],
            clipping_range=(0.08, 120.0),
            name=f"{args.robot_preset}_cam_right",
        )

        @rep.randomizer.register
        def randomize_robot_viewpoint() -> Any:
            zone_choices = [
                rep.distribution.uniform((lo[0], lo[1], lo[2] + cam_z), (hi[0], hi[1], hi[2] + cam_z))
                for _, lo, hi in CAMERA_ZONES
            ]
            pos_dist = rep.distribution.choice(zone_choices)
            rot_dist = rep.distribution.uniform((pitch - 3.0, -2.0, 0.0), (pitch + 3.0, 2.0, 360.0))
            with cam_left:
                rep.modify.pose(position=pos_dist, rotation=rot_dist)
            with cam_right:
                rep.modify.pose(position=pos_dist, rotation=rot_dist)
            with robot_led_headlight:
                rep.modify.pose(position=pos_dist)
            return cam_left.node

        rp_left = rep.create.render_product(cam_left, (args.width, args.height))
        rp_right = rep.create.render_product(cam_right, (args.width, args.height))

        # -----------------------------------------------------------------
        # 6. BasicWriter: Export 10,000+ Synchronized RTX RGB/Depth/Semantic Frames
        # -----------------------------------------------------------------
        writer = rep.WriterRegistry.get("BasicWriter")
        writer.initialize(
            output_dir=str(args.output_dir),
            rgb=True,
            distance_to_image_plane=True,
            semantic_segmentation=True,
            colorize_semantic_segmentation=True,
            instance_segmentation=True,
            bounding_box_2d_tight=True,
            bounding_box_3d=True,
            normals=True,
        )
        writer.attach([rp_left, rp_right])

        # -----------------------------------------------------------------
        # 7. Frame Trigger Loop (10,000+ Randomized Frames)
        # -----------------------------------------------------------------
        with rep.trigger.on_frame(num_frames=args.num_frames, rt_subframes=args.rt_subframes):
            rep.randomizer.randomize_hyderabad_lighting()
            rep.randomizer.randomize_wet_granite_and_surfaces()
            rep.randomizer.randomize_dynamic_chaos()
            rep.randomizer.randomize_robot_viewpoint()

    rep.orchestrator.run()
    rep.orchestrator.wait_until_complete()


def main() -> None:
    args = parse_args()
    manifest_path = _write_dataset_manifest(args)
    print(f"[DeccanHeights Replicator] Manifest written to: {manifest_path}")
    print(
        f"[DeccanHeights Replicator] Launching Isaac Sim for {args.num_frames:,} randomized RTX frames "
        f"({args.width}x{args.height}, robot={args.robot_preset})..."
    )
    sim_app = _launch_simulation_app(headless=args.headless)
    try:
        build_replicator_graph(args)
        print(f"[DeccanHeights Replicator] Completed {args.num_frames:,} frames -> {args.output_dir}")
    finally:
        sim_app.close()


if __name__ == "__main__":
    main()
