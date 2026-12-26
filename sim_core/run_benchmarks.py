#!/usr/bin/env python3
"""
Full-System Multi-Scenario Benchmark Runner & Synthetic Camera AI Dataset Generator
for DeccanHeights_Sim + HydBot-4W.

Runs 6 realistic West Hyderabad gated-society scenarios at 5 Hz–20 Hz physics/autonomy ticks:
  1. normal_day_podium        (100k lux noon, 4 robots, 35 orders/hr)
  2. peak_8pm_dinner_rush     (night + LEDs, 7 robots, 80 orders/hr, 3-bay batching)
  3. monsoon_wet_puddles      (wet granite mu=0.24, reflective puddles, speed breakers)
  4. kids_and_scooter_chaos   (curious child crowding + encroaching scooters)
  5. basement_b1_reversing    (blind reversing SUV + headlight glare + B1 cellular dead zones + 1:10 HDR ramp)
  6. direct_f12_lift_and_fire (full Gate -> B1 -> Service Lift -> Floor 12 Flat 1204 bidirectional delivery + Fire Alarm halt)

Also captures 4 synchronized synthetic AI camera frames (RGB + Depth + Semantic Mask + JSON BBoxes)
saved to exports/synthetic_dataset/.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim_core.autonomy import HydBotAutonomyController
from sim_core.fleet_manager import HyderabadFleetManager
from sim_core.perception import CameraFirstPerception, WorldObject
from sim_core.physics import HydBotPhysicsModel


def build_world_objects(society: dict[str, Any], monsoon: bool = False) -> list[WorldObject]:
    objs: list[WorldObject] = []
    # Speed breakers on podium perimeter
    for sb in society["speed_breakers"]:
        objs.append(
            WorldObject(
                obj_id=sb["id"], label="speed_breaker", semantic_id=4, level="G",
                x=sb["x"], y=sb["y"], width=6.0, height=0.075, rgb=(250, 204, 21),
                traversable=True, is_speed_breaker=True,
            )
        )
    # Tower frameless glass lobby doors (ultrasonic safety test!)
    for t in society["towers"]:
        lx, ly = t["lobby_xy"]
        objs.append(
            WorldObject(
                obj_id=f"glass_{t['id']}", label="glass_door", semantic_id=6, level="G",
                x=lx, y=ly + (1.1 if t["y"] < 140 else -1.1), width=2.2, height=2.4,
                rgb=(186, 230, 253), traversable=False, is_glass=True,
            )
        )
    # Encroaching scooters
    for idx, (sx, sy) in enumerate([(185.0, 18.5), (208.0, 21.5), (269.0, 100.0), (21.0, 112.0)], start=1):
        objs.append(
            WorldObject(
                obj_id=f"scooter_{idx}", label="scooter", semantic_id=3, level="G",
                x=sx, y=sy, width=0.75, height=1.15, rgb=(220, 38, 38),
            )
        )
    # Reflective puddles (monsoon camera stereo-depth trap)
    puddle_coords = [(196.0, 26.0, "G"), (145.0, 102.0, "G"), (145.0, 188.0, "G"), (266.0, 92.0, "B1")]
    for idx, (px, py, lvl) in enumerate(puddle_coords, start=1):
        if monsoon or idx == 1:
            objs.append(
                WorldObject(
                    obj_id=f"puddle_{idx}", label="puddle", semantic_id=7, level=lvl,
                    x=px, y=py, width=2.8, height=0.02, rgb=(56, 189, 248),
                    traversable=True, is_puddle=True,
                )
            )
    # Basement B1 representative pillars & SUVs along main route
    for idx, x in enumerate(range(40, 260, 24), start=1):
        objs.append(
            WorldObject(
                obj_id=f"B1-A{idx}", label="pillar", semantic_id=1, level="B1",
                x=float(x), y=132.0, width=0.75, height=3.4, rgb=(156, 163, 175),
            )
        )
        objs.append(
            WorldObject(
                obj_id=f"suv_B1_{idx}", label="car", semantic_id=2, level="B1",
                x=float(x) + 4.5, y=132.0, width=1.85, height=1.72, rgb=(203, 213, 225),
            )
        )
    # Floor 12 corridor clutter (shoe racks protrude 0.36m from wall, potted plants 0.36m)
    for idx, (cx, cy, lbl, w, h, rgb) in enumerate(
        [
            (16.4, 0.74, "corridor_clutter", 0.36, 0.95, (120, 53, 15)),
            (20.6, 0.74, "corridor_clutter", 0.36, 0.95, (120, 53, 15)),
            (17.5, -0.74, "plant", 0.34, 0.80, (21, 128, 61)),
            (22.8, -0.74, "plant", 0.34, 0.80, (21, 128, 61)),
        ],
        start=1,
    ):
        objs.append(
            WorldObject(
                obj_id=f"f12_clutter_{idx}", label=lbl, semantic_id=11, level="F12",
                x=cx, y=cy, width=w, height=h, rgb=rgb,
            )
        )
    return objs


def run_scenario(
    name: str,
    society: dict[str, Any],
    rmf_graph: dict[str, Any],
    *,
    lighting_key: str,
    num_robots: int,
    orders_per_hr: float,
    duration_s: float = 900.0,
    monsoon: bool = False,
    direct_f12: bool = False,
    spawn_kids_block: bool = False,
    spawn_b1_reversing_suv: bool = False,
    trigger_fire_at_s: float | None = None,
    seed: int = 42,
) -> tuple[dict[str, Any], HyderabadFleetManager, list[WorldObject]]:
    physics = HydBotPhysicsModel(ambient_temp_c=42.0 if lighting_key == "hyderabad_noon" else 31.0)
    perc_eng = CameraFirstPerception(seed=seed)
    ctrl = HydBotAutonomyController()
    fleet = HyderabadFleetManager(society, rmf_graph, num_robots=num_robots, seed=seed)
    world_objs = build_world_objects(society, monsoon=monsoon)
    lighting = society["lighting_presets"][lighting_key]
    dead_zones = society["basement_b1"]["cellular_dead_zones"]

    # Seed immediate starter orders so robots begin work at t=0
    for _ in range(num_robots * 2):
        fleet.spawn_orders(0.0, 36000.0, 1.0, direct_f12=direct_f12)

    dt = 0.2  # 5 Hz fast high-fidelity step (4,500 steps for 15-min rush)
    steps = int(duration_s / dt)
    max_vio_drift = 0.0
    max_motor_temp = 0.0
    max_spill_risk = 0.0
    hdr_events = 0
    dead_zone_ticks = 0
    fire_halts = 0
    puddle_overrides = 0

    for k in range(steps):
        t = k * dt
        fleet.spawn_orders(t, orders_per_hr, dt, direct_f12=direct_f12)
        fleet.dispatch_tick(t)

        fire_active = trigger_fire_at_s is not None and t >= trigger_fire_at_s

        # Dynamic chaos injections
        dyn_objs = list(world_objs)
        if spawn_kids_block and 90.0 <= t <= 115.0:
            u0 = fleet.units[0].physics
            dyn_objs.append(
                WorldObject(
                    obj_id="curious_child_1", label="human_child", semantic_id=10, level=u0.level,
                    x=u0.x + math.cos(u0.yaw) * 0.85, y=u0.y + math.sin(u0.yaw) * 0.85,
                    width=0.40, height=1.05, rgb=(249, 115, 22),
                )
            )
        if spawn_b1_reversing_suv and 120.0 <= t <= 145.0:
            dyn_objs.append(
                WorldObject(
                    obj_id="blind_reversing_suv", label="car", semantic_id=2, level="B1",
                    x=145.0, y=140.0 + math.sin(t) * 3.0, width=1.9, height=1.8,
                    rgb=(239, 68, 68), has_headlight_glare=True,
                )
            )

        for unit in fleet.units:
            st = unit.physics
            auto = unit.autonomy
            cur_step = auto.plan[auto.step_idx] if auto.step_idx < len(auto.plan) else None
            ramp_pct = cur_step.ramp_grade_pct if (cur_step and cur_step.is_ramp) else 0.0

            perc = perc_eng.sense(st, dyn_objs, lighting, dead_zones, dt, drive_sign=auto.drive_sign)
            cmd_v, cmd_w, e_brake = ctrl.compute_control(
                st, auto, perc, dt, fire_alarm=fire_active, monsoon_wet=monsoon
            )

            surf_mu = 0.24 if (monsoon and st.level == "G") else (0.72 if st.level == "B1" else 0.85)
            over_sb = perc.speed_breaker_ahead_m is not None and perc.speed_breaker_ahead_m < 0.7
            led_on = st.level == "B1" or lighting_key == "night_patrol"
            physics.step(
                st, cmd_v, cmd_w, dt,
                surface_friction=surf_mu,
                ramp_grade_pct=ramp_pct,
                over_speed_breaker=over_sb,
                led_on=led_on,
                emergency_brake=e_brake,
            )

            max_vio_drift = max(max_vio_drift, perc.vio_drift_m)
            max_motor_temp = max(max_motor_temp, st.motor_temp_c)
            max_spill_risk = max(max_spill_risk, st.spill_risk_peak)
            if perc.hdr_blind_active:
                hdr_events += 1
            if perc.in_cellular_dead_zone:
                dead_zone_ticks += 1
            if perc.puddle_override_active:
                puddle_overrides += 1
            if fire_active and abs(st.v) < 0.05:
                fire_halts += 1

    delivered = fleet.completed_orders
    avg_delivery_min = (
        round(sum((o.delivered_s - o.created_s) for o in delivered if o.delivered_s is not None) / len(delivered) / 60.0, 2)
        if delivered else 0.0
    )
    total_dist_km = round(sum(u.physics.distance_traveled_m for u in fleet.units) / 1000.0, 2)
    total_wh_used = round(sum(u.physics.energy_used_wh for u in fleet.units), 1)
    wh_per_km = round(total_wh_used / max(0.01, total_dist_km), 1)
    collisions = sum(u.autonomy.collisions for u in fleet.units)
    e_brakes = sum(u.autonomy.emergency_brakes for u in fleet.units)
    glass_stops = sum(u.autonomy.glass_ultrasonic_stops for u in fleet.units)
    lift_spins_avoided = sum(u.autonomy.lift_spins_avoided for u in fleet.units)
    teleop_rescues = sum(u.autonomy.teleop_rescues for u in fleet.units)

    summary = {
        "scenario": name,
        "lighting": lighting_key,
        "duration_min": round(duration_s / 60.0, 1),
        "robots": num_robots,
        "orders_delivered": len(delivered),
        "orders_pending_end": len(fleet.pending_orders),
        "avg_delivery_time_min": avg_delivery_min,
        "collisions": collisions,
        "emergency_brakes_triggered": e_brakes,
        "glass_door_ultrasonic_stops": glass_stops,
        "teleop_rescues": teleop_rescues,
        "lift_spins_avoided_bidirectional": lift_spins_avoided,
        "max_vio_drift_m": round(max_vio_drift, 3),
        "max_curry_spill_risk_0_100": round(max_spill_risk, 1),
        "max_motor_temp_c": round(max_motor_temp, 1),
        "total_fleet_distance_km": total_dist_km,
        "energy_wh_per_km": wh_per_km,
        "hdr_ramp_ticks_bridged": hdr_events,
        "b1_dead_zone_offline_ticks": dead_zone_ticks,
        "puddle_semantic_overrides": puddle_overrides,
        "fire_alarm_halt_verified": (fire_halts > 0) if trigger_fire_at_s else None,
        "pass": collisions == 0 and len(delivered) > 0 and max_vio_drift <= 0.20,
    }
    return summary, fleet, world_objs


def main() -> None:
    society = json.loads((ROOT / "config" / "society_master_spec.json").read_text())
    rmf_graph = json.loads((ROOT / "exports" / "rmf" / "deccan_heights_traffic_graph.json").read_text())

    scenarios_cfg = [
        ("normal_day_podium", dict(lighting_key="hyderabad_noon", num_robots=4, orders_per_hr=35, duration_s=900)),
        ("peak_8pm_dinner_rush", dict(lighting_key="night_patrol", num_robots=7, orders_per_hr=80, duration_s=1200)),
        ("monsoon_wet_puddles", dict(lighting_key="monsoon_overcast", num_robots=5, orders_per_hr=45, duration_s=900, monsoon=True)),
        ("kids_and_scooter_chaos", dict(lighting_key="sunset_glare", num_robots=4, orders_per_hr=35, duration_s=600, spawn_kids_block=True)),
        ("basement_b1_reversing_suv", dict(lighting_key="hyderabad_noon", num_robots=5, orders_per_hr=50, duration_s=900, spawn_b1_reversing_suv=True, direct_f12=True)),
        ("direct_f12_lift_and_fire", dict(lighting_key="hyderabad_noon", num_robots=4, orders_per_hr=40, duration_s=900, direct_f12=True, trigger_fire_at_s=820.0)),
    ]

    results = []
    perc_exporter = CameraFirstPerception(seed=777)
    synth_dir = ROOT / "exports" / "synthetic_dataset"
    synth_manifest = []

    for sname, kwargs in scenarios_cfg:
        summary, fleet, wobjs = run_scenario(sname, society, rmf_graph, **kwargs)
        results.append(summary)
        print(f"[{'PASS' if summary['pass'] else 'FAIL'}] {sname}: {summary['orders_delivered']} orders delivered, "
              f"{summary['collisions']} collisions, avg {summary['avg_delivery_time_min']}m, "
              f"VIO drift <= {summary['max_vio_drift_m']}m, spill risk {summary['max_curry_spill_risk_0_100']}/100")

        # Export synchronized synthetic camera dataset frames from key scenarios!
        if sname in ("normal_day_podium", "monsoon_wet_puddles", "basement_b1_reversing_suv", "direct_f12_lift_and_fire"):
            sample_st = fleet.units[0].physics
            if sname == "normal_day_podium":
                sample_st.level, sample_st.x, sample_st.y, sample_st.z, sample_st.yaw = "G", 198.0, 12.0, 0.0, 1.57
            elif sname == "monsoon_wet_puddles":
                sample_st.level, sample_st.x, sample_st.y, sample_st.z, sample_st.yaw = "G", 174.0, 82.0, 0.0, -1.57
            elif sname == "basement_b1_reversing_suv":
                sample_st.level, sample_st.x, sample_st.y, sample_st.z, sample_st.yaw = "B1", 95.0, 138.0, -3.6, 0.0
            elif sname == "direct_f12_lift_and_fire":
                sample_st.level, sample_st.x, sample_st.y, sample_st.z, sample_st.yaw = "F12", 14.5, 0.0, 38.0, 0.0
            meta = perc_exporter.export_synthetic_frame(
                synth_dir, sname, sample_st, wobjs, kwargs["lighting_key"]
            )
            synth_manifest.append(meta)

    bench_dir = ROOT / "exports" / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "world": society["world_name"],
        "robot": "HydBot-4W (50x66x95cm 4WS Camera-First)",
        "all_passed": all(r["pass"] for r in results),
        "scenarios": results,
        "synthetic_dataset_frames": len(synth_manifest),
    }
    out_json = bench_dir / "benchmark_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (synth_dir / "dataset_index.json").write_text(json.dumps(synth_manifest, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark report to {out_json}")
    print(f"Saved {len(synth_manifest)} synchronized RGB/Depth/Semantic training sets to {synth_dir}")


if __name__ == "__main__":
    main()
