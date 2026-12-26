#!/usr/bin/env python3
"""
Procedural Random Chaos Scenario Fuzzer & Multi-Core Monte Carlo Benchmark Engine
for DeccanHeights_Sim (West Hyderabad 20-Acre Gated Community, 1,920 Flats).

Generates reproducible randomized Hyderabad society stress-test scenarios combining:
  - Authentic time-of-day & lighting profiles (hyderabad_noon, sunset_glare, monsoon_overcast, night_patrol)
  - Weather / monsoon states and ambient temperatures (22°C–44°C)
  - Large dynamic living-world populations (300–1,200 residents, kids, guards, dogs, scooters, SUVs)
  - Mixed autonomous multi-robot fleets (16–32 robots across delivery, cleaning, waste, security)
  - 2–5 simultaneously injected Indian gated-community chaos events from ALL_CHAOS_EVENTS (12 total)

Executes campaigns across all CPU cores via concurrent.futures.ProcessPoolExecutor and exports:
  - exports/monte_carlo/campaign_report.json
  - exports/monte_carlo/random_scenarios_catalog.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# 12 Authentic Indian Gated-Community Chaos Events
# ---------------------------------------------------------------------------

ALL_CHAOS_EVENTS: list[str] = [
    "FESTIVAL_TENT_BLOCKAGE",
    "WATER_TANKER_FIRE_LANE",
    "DG_POWER_CUT_B1_BLACKOUT",
    "BROKEN_SERVICE_LIFT_T1",
    "BLIND_REVERSING_SUV_WAVE",
    "CURIOUS_KIDS_SURROUND",
    "SWIGGY_SCOOTER_JAM_GATE",
    "STRAY_DOG_PACK_DART",
    "WET_LOBBY_MOP_SIGN",
    "OPEN_SUV_BOOT_PROTRUSION",
    "FALSE_FIRE_ALARM_DRILL",
    "CELLULAR_TOWER_GLITCH",
]

CHAOS_EVENT_CATALOG: dict[str, dict[str, Any]] = {
    "FESTIVAL_TENT_BLOCKAGE": {
        "level": "G",
        "severity": 8.0,
        "description": "Ganesh Chaturthi / Diwali shamiana pandal blocks primary podium walkway",
    },
    "WATER_TANKER_FIRE_LANE": {
        "level": "G",
        "severity": 8.5,
        "description": "Private HMWSSB water tanker parks across perimeter fire lane near towers",
    },
    "DG_POWER_CUT_B1_BLACKOUT": {
        "level": "B1",
        "severity": 9.0,
        "description": "TSSPDCL grid outage plunges B1 into 15s blackout before DG backup engages",
    },
    "BROKEN_SERVICE_LIFT_T1": {
        "level": "F12",
        "severity": 7.5,
        "description": "Tower 1 service lift enters maintenance lockout forcing alternate tower/lobby routing",
    },
    "BLIND_REVERSING_SUV_WAVE": {
        "level": "B1",
        "severity": 9.5,
        "description": "Multiple SUVs reverse out of B1 bays with high-beam headlight glare & blind spots",
    },
    "CURIOUS_KIDS_SURROUND": {
        "level": "G",
        "severity": 7.5,
        "description": "Evening kids swarm around delivery & cleaning robots near play zone and park",
    },
    "SWIGGY_SCOOTER_JAM_GATE": {
        "level": "G",
        "severity": 7.0,
        "description": "Peak dinner rush delivery riders double-park scooters at MyGate service hub",
    },
    "STRAY_DOG_PACK_DART": {
        "level": "G",
        "severity": 8.5,
        "description": "Pack of stray community dogs darts unpredictably across perimeter driveways",
    },
    "WET_LOBBY_MOP_SIGN": {
        "level": "G",
        "severity": 6.5,
        "description": "Freshly mopped polished granite lobby (mu=0.24) with yellow caution A-frame cones",
    },
    "OPEN_SUV_BOOT_PROTRUSION": {
        "level": "B1",
        "severity": 8.0,
        "description": "Unloading SUV leaves raised rear tailgate overhanging B1 driving aisle at camera height",
    },
    "FALSE_FIRE_ALARM_DRILL": {
        "level": "ALL",
        "severity": 9.0,
        "description": "Society-wide fire alarm evacuation drill triggers mandatory fleet safe-halt & lift recall",
    },
    "CELLULAR_TOWER_GLITCH": {
        "level": "ALL",
        "severity": 7.0,
        "description": "4G/5G macro-cell drop degrades cloud telemetry forcing autonomous onboard fallback",
    },
}

TIME_OF_DAY_PROFILES: list[dict[str, Any]] = [
    {
        "name": "early_morning_joggers",
        "clock_range": (6, 8),
        "lighting_key": "sunset_glare",
        "monsoon_prob": 0.25,
        "temp_range": (22.0, 28.0),
    },
    {
        "name": "morning_school_office_rush",
        "clock_range": (8, 11),
        "lighting_key": "hyderabad_noon",
        "monsoon_prob": 0.15,
        "temp_range": (27.0, 35.0),
    },
    {
        "name": "deccan_midday_heat",
        "clock_range": (11, 15),
        "lighting_key": "hyderabad_noon",
        "monsoon_prob": 0.05,
        "temp_range": (35.0, 44.0),
    },
    {
        "name": "hyderabad_monsoon_squall",
        "clock_range": (14, 18),
        "lighting_key": "monsoon_overcast",
        "monsoon_prob": 1.00,
        "temp_range": (22.0, 29.0),
    },
    {
        "name": "golden_sunset_kids_play",
        "clock_range": (17, 19),
        "lighting_key": "sunset_glare",
        "monsoon_prob": 0.20,
        "temp_range": (29.0, 37.0),
    },
    {
        "name": "peak_8pm_dinner_rush",
        "clock_range": (19, 22),
        "lighting_key": "night_patrol",
        "monsoon_prob": 0.30,
        "temp_range": (24.0, 32.0),
    },
    {
        "name": "late_night_security_patrol",
        "clock_range": (22, 23),
        "lighting_key": "night_patrol",
        "monsoon_prob": 0.25,
        "temp_range": (22.0, 28.0),
    },
]

# Per-worker cached immutable config dicts to avoid repeated JSON disk loads
_WORKER_SOCIETY: dict[str, Any] | None = None
_WORKER_RMF_GRAPH: dict[str, Any] | None = None


def _load_world_configs() -> tuple[dict[str, Any], dict[str, Any]]:
    global _WORKER_SOCIETY, _WORKER_RMF_GRAPH
    if _WORKER_SOCIETY is None:
        soc_path = ROOT / "config" / "society_master_spec.json"
        _WORKER_SOCIETY = json.loads(soc_path.read_text(encoding="utf-8"))
    if _WORKER_RMF_GRAPH is None:
        rmf_path = ROOT / "exports" / "rmf" / "deccan_heights_traffic_graph.json"
        _WORKER_RMF_GRAPH = json.loads(rmf_path.read_text(encoding="utf-8"))
    return _WORKER_SOCIETY, _WORKER_RMF_GRAPH


def _init_worker() -> None:
    """Preload society specification and RMF traffic graph once per worker process."""
    _load_world_configs()


def _percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile without external dependencies."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[int(pos)]
    return ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)


# ---------------------------------------------------------------------------
# Procedural Scenario Generator
# ---------------------------------------------------------------------------


def generate_random_scenario(seed: int, duration_s: float = 300.0) -> dict[str, Any]:
    """
    Generate a fully specified, reproducible randomized Hyderabad gated-community
    stress scenario from an integer seed.

    Ranges guaranteed:
      - lighting_key: valid key from society_master_spec.json['lighting_presets']
      - ambient_temp_c: [22.0, 44.0] °C
      - num_agents: [300, 1200] living-world dynamic agents
      - robot_counts: mixed delivery/cleaning/waste/security totaling [16, 32]
      - chaos_events: [2, 5] unique events sampled from ALL_CHAOS_EVENTS
      - duration_s: default 300.0 s (configurable via CLI --duration)
    """
    rng = random.Random(seed)
    profile = rng.choice(TIME_OF_DAY_PROFILES)
    lighting_key = str(profile["lighting_key"])
    monsoon = rng.random() < float(profile["monsoon_prob"])

    # If monsoon triggers during daytime non-overcast, optionally shift lighting to overcast
    if monsoon and lighting_key == "hyderabad_noon":
        lighting_key = "monsoon_overcast"

    t_lo, t_hi = profile["temp_range"]
    if monsoon:
        ambient_temp_c = round(rng.uniform(22.0, min(29.5, t_hi)), 1)
    else:
        ambient_temp_c = round(rng.uniform(t_lo, t_hi), 1)
    ambient_temp_c = max(22.0, min(44.0, ambient_temp_c))

    hr_lo, hr_hi = profile["clock_range"]
    hour = rng.randint(hr_lo, hr_hi)
    minute = rng.choice((0, 10, 15, 20, 30, 40, 45, 50))
    clock_hhmm = f"{hour:02d}:{minute:02d}"

    # Dynamic living-world population across G, B1, F12 (mean ~750 -> ~75,000+ over 100 scenarios)
    num_agents = rng.randint(300, 1200)

    # Mixed multi-robot fleet totaling 16..32 across all 4 functional classes
    total_robots = rng.randint(16, 32)
    delivery = max(5, min(total_robots - 6, int(round(total_robots * rng.uniform(0.34, 0.50)))))
    rem = total_robots - delivery
    cleaning = max(2, min(rem - 4, int(round(rem * rng.uniform(0.28, 0.44)))))
    rem2 = rem - cleaning
    waste = max(2, min(rem2 - 2, int(round(rem2 * rng.uniform(0.38, 0.62)))))
    security = rem2 - waste
    robot_counts = {
        "delivery": delivery,
        "cleaning": cleaning,
        "waste": waste,
        "security": security,
    }
    assert sum(robot_counts.values()) == total_robots

    # Sample 2..5 simultaneous chaos events
    num_chaos = rng.randint(2, 5)
    chaos_events = sorted(rng.sample(ALL_CHAOS_EVENTS, k=num_chaos))
    chaos_severity = round(
        sum(float(CHAOS_EVENT_CATALOG[ev]["severity"]) for ev in chaos_events), 2
    )

    return {
        "scenario_id": f"DH-MC-{seed:05d}",
        "seed": int(seed),
        "time_of_day_profile": str(profile["name"]),
        "clock_time_hhmm": clock_hhmm,
        "lighting_key": lighting_key,
        "monsoon": bool(monsoon),
        "ambient_temp_c": ambient_temp_c,
        "num_agents": int(num_agents),
        "robot_counts": robot_counts,
        "total_robots": int(total_robots),
        "chaos_events": chaos_events,
        "num_chaos_events": len(chaos_events),
        "chaos_severity_score": chaos_severity,
        "duration_s": float(duration_s),
        "dt_s": 0.25,
    }


# ---------------------------------------------------------------------------
# Single Episode Execution Engine
# ---------------------------------------------------------------------------


def _compute_stress_index(
    scenario_cfg: dict[str, Any],
    fleet_metrics: dict[str, Any],
    passed: bool,
) -> float:
    """Compute a normalized composite difficulty/stress index for ranking hardest scenarios."""
    chaos_term = float(scenario_cfg.get("chaos_severity_score", 0.0)) * 1.4
    crowd_term = (float(scenario_cfg.get("num_agents", 300)) / 1200.0) * 18.0
    weather_term = 8.0 if scenario_cfg.get("monsoon") else 0.0
    lighting_term = 6.0 if scenario_cfg.get("lighting_key") in ("night_patrol", "sunset_glare") else 0.0
    incident_term = (
        min(25.0, float(fleet_metrics.get("near_misses_avoided", 0)) * 0.25)
        + min(20.0, float(fleet_metrics.get("emergency_brakes", 0)) * 0.35)
        + min(15.0, float(fleet_metrics.get("reroutes_around_chaos", 0)) * 0.6)
        + float(fleet_metrics.get("max_vio_drift_m", 0.0)) * 45.0
        + float(fleet_metrics.get("max_spill_risk", 0.0)) * 0.15
    )
    failure_penalty = 35.0 if not passed else 0.0
    collision_penalty = float(fleet_metrics.get("collisions", 0)) * 20.0
    return round(
        chaos_term + crowd_term + weather_term + lighting_term + incident_term + failure_penalty + collision_penalty,
        2,
    )


def run_single_episode(
    scenario_cfg: dict[str, Any],
    society: dict[str, Any] | None = None,
    rmf_graph: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Execute one complete LivingSocietyWorld + UnifiedMultiRobotFleet episode at dt=0.25s.

    Returns detailed telemetry combining scenario metadata, agent statistics,
    multi-robot fleet metrics, and per-chaos-event survival flags.
    """
    from sim_core.living_world import LivingSocietyWorld
    from sim_core.multi_robot_fleet import UnifiedMultiRobotFleet

    if society is None or rmf_graph is None:
        loaded_soc, loaded_rmf = _load_world_configs()
        society = society if society is not None else loaded_soc
        rmf_graph = rmf_graph if rmf_graph is not None else loaded_rmf

    t0 = time.perf_counter()

    seed = int(scenario_cfg["seed"])
    num_agents = int(scenario_cfg["num_agents"])
    lighting_key = str(scenario_cfg["lighting_key"])
    monsoon = bool(scenario_cfg["monsoon"])
    chaos_events = list(scenario_cfg["chaos_events"])
    robot_counts = dict(scenario_cfg["robot_counts"])
    duration_s = float(scenario_cfg.get("duration_s", 300.0))
    dt = float(scenario_cfg.get("dt_s", 0.25))

    lighting_presets = society["lighting_presets"]
    lighting_preset = lighting_presets.get(lighting_key, lighting_presets["hyderabad_noon"])

    lw = LivingSocietyWorld(
        society,
        seed=seed,
        num_agents=num_agents,
        lighting_key=lighting_key,
        monsoon=monsoon,
        chaos_events=chaos_events,
    )
    fleet = UnifiedMultiRobotFleet(
        society,
        rmf_graph,
        counts=robot_counts,
        seed=seed,
    )

    steps = max(1, int(round(duration_s / dt)))
    fire_alarm_ticks = 0
    last_lw_step: dict[str, Any] = {}

    for step_idx in range(steps):
        sim_time_s = step_idx * dt
        robot_obs = [
            (u.physics.level, u.physics.x, u.physics.y, u.profile.radius_m)
            for u in fleet.units
            if u.autonomy.mode != "RIDING_LIFT"
        ]
        last_lw_step = lw.step(dt, sim_time_s, robot_obstacles=robot_obs) or {}
        fire_alarm = bool(getattr(lw, "fire_drill_active", False))
        if fire_alarm:
            fire_alarm_ticks += 1
        fleet.step(
            dt,
            sim_time_s,
            lw,
            lighting_preset,
            monsoon,
            fire_alarm=fire_alarm,
        )

    lw_stats = lw.get_stats() or {}
    fleet_metrics = fleet.get_metrics() or {}
    elapsed_wall_s = round(time.perf_counter() - t0, 3)

    # Summarize living-world agents by kind and level from lw.agents
    agents_list = getattr(lw, "agents", []) or []
    by_kind = Counter(getattr(a, "kind", "unknown") for a in agents_list)
    by_level = Counter(getattr(a, "level", "G") for a in agents_list)
    reversing_count = sum(1 for a in agents_list if getattr(a, "reversing", False))
    glare_count = sum(1 for a in agents_list if getattr(a, "headlight_glare", False))

    passed = bool(fleet_metrics.get("pass", False))
    chaos_survival_flags = {ev: passed for ev in chaos_events}
    stress_index = _compute_stress_index(scenario_cfg, fleet_metrics, passed)

    return {
        "scenario_id": scenario_cfg["scenario_id"],
        "seed": seed,
        "scenario": scenario_cfg,
        "wall_time_s": elapsed_wall_s,
        "steps_executed": steps,
        "fire_alarm_ticks": fire_alarm_ticks,
        "agent_counts": {
            "requested": num_agents,
            "active_end": len(agents_list),
            "by_kind": dict(sorted(by_kind.items())),
            "by_level": dict(sorted(by_level.items())),
            "reversing_vehicles_end": reversing_count,
            "headlight_glare_sources_end": glare_count,
        },
        "world_stats": lw_stats,
        "last_world_tick": last_lw_step,
        "fleet_metrics": fleet_metrics,
        "chaos_survival_flags": chaos_survival_flags,
        "stress_index": stress_index,
        "pass": passed,
    }


def _worker_run_episode(scenario_cfg: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker entry point for ProcessPoolExecutor."""
    society, rmf_graph = _load_world_configs()
    return run_single_episode(scenario_cfg, society=society, rmf_graph=rmf_graph)


# ---------------------------------------------------------------------------
# Multi-Core Monte Carlo Campaign Engine
# ---------------------------------------------------------------------------


def run_monte_carlo_campaign(
    num_scenarios: int = 100,
    base_seed: int = 1000,
    workers: int = 4,
    duration_s: float = 300.0,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Run a multi-core Monte Carlo benchmark campaign of `num_scenarios` procedurally
    fuzzed Hyderabad gated-society chaos scenarios across `workers` CPU cores.

    Saves:
      - exports/monte_carlo/random_scenarios_catalog.json
      - exports/monte_carlo/campaign_report.json
    """
    t_campaign_start = time.perf_counter()
    target_dir = out_dir if out_dir is not None else (ROOT / "exports" / "monte_carlo")
    target_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate and export deterministic scenario catalog
    scenarios_catalog = [
        generate_random_scenario(base_seed + i, duration_s=duration_s)
        for i in range(num_scenarios)
    ]

    catalog_payload = {
        "world": "DeccanHeights_Sim",
        "generator": "scenario_fuzzer.py",
        "base_seed": int(base_seed),
        "num_scenarios": int(num_scenarios),
        "duration_s": float(duration_s),
        "all_chaos_events": list(ALL_CHAOS_EVENTS),
        "chaos_event_catalog": CHAOS_EVENT_CATALOG,
        "scenarios": scenarios_catalog,
    }
    catalog_path = target_dir / "random_scenarios_catalog.json"
    catalog_path.write_text(json.dumps(catalog_payload, indent=2), encoding="utf-8")

    # 2. Execute episodes in parallel across CPU cores
    effective_workers = max(1, min(int(workers), max(1, num_scenarios)))
    episodes: list[dict[str, Any]] = []

    if effective_workers == 1:
        society, rmf_graph = _load_world_configs()
        for cfg in scenarios_catalog:
            episodes.append(run_single_episode(cfg, society=society, rmf_graph=rmf_graph))
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=effective_workers,
            initializer=_init_worker,
        ) as executor:
            futures = [executor.submit(_worker_run_episode, cfg) for cfg in scenarios_catalog]
            for fut in concurrent.futures.as_completed(futures):
                episodes.append(fut.result())

    # Deterministic ordering by seed
    episodes.sort(key=lambda ep: int(ep["seed"]))
    total_wall_s = round(time.perf_counter() - t_campaign_start, 2)

    # 3. Aggregate rich campaign analytics
    total_scenarios = len(episodes)
    passed_scenarios = sum(1 for ep in episodes if ep["pass"])
    failed_scenarios = total_scenarios - passed_scenarios
    pass_rate_pct = round((passed_scenarios / max(1, total_scenarios)) * 100.0, 2)

    total_agent_instances = sum(int(ep["scenario"]["num_agents"]) for ep in episodes)
    total_robot_instances = sum(int(ep["scenario"]["total_robots"]) for ep in episodes)

    def _fsum(key: str) -> float:
        return sum(float(ep["fleet_metrics"].get(key, 0.0)) for ep in episodes)

    def _isum(key: str) -> int:
        return sum(int(ep["fleet_metrics"].get(key, 0)) for ep in episodes)

    total_orders_delivered = _isum("orders_delivered")
    total_area_cleaned_m2 = round(_fsum("area_cleaned_m2"), 2)
    total_waste_bins_hauled = _isum("waste_bins_hauled")
    total_patrol_checkpoints = _isum("patrol_checkpoints")
    total_collisions = _isum("collisions")
    total_near_misses_avoided = _isum("near_misses_avoided")
    total_emergency_brakes = _isum("emergency_brakes")
    total_teleop_rescues = _isum("teleop_rescues")
    total_lift_spins_avoided = _isum("lift_spins_avoided")
    total_reroutes_around_chaos = _isum("reroutes_around_chaos")
    total_hdr_bridges_survived = _isum("hdr_bridges_survived")
    total_distance_km = round(_fsum("total_distance_km"), 2)

    vio_drifts = [float(ep["fleet_metrics"].get("max_vio_drift_m", 0.0)) for ep in episodes]
    spill_risks = [float(ep["fleet_metrics"].get("max_spill_risk", 0.0)) for ep in episodes]
    energies = [
        float(ep["fleet_metrics"].get("energy_wh_per_km", 0.0))
        for ep in episodes
        if float(ep["fleet_metrics"].get("energy_wh_per_km", 0.0)) > 0.0
    ]

    p50_vio_drift_m = round(_percentile(vio_drifts, 50.0), 4)
    p95_vio_drift_m = round(_percentile(vio_drifts, 95.0), 4)
    max_vio_drift_m = round(max(vio_drifts, default=0.0), 4)

    p50_spill_risk = round(_percentile(spill_risks, 50.0), 2)
    p95_spill_risk = round(_percentile(spill_risks, 95.0), 2)
    max_spill_risk = round(max(spill_risks, default=0.0), 2)

    avg_energy_wh_per_km = round(sum(energies) / max(1, len(energies)), 2)

    # Per-chaos-event survival statistics across all 12 chaos events
    per_chaos_stats: dict[str, dict[str, Any]] = {}
    for ev in ALL_CHAOS_EVENTS:
        matching = [ep for ep in episodes if ev in ep["scenario"]["chaos_events"]]
        cnt = len(matching)
        ev_passed = sum(1 for ep in matching if ep["pass"])
        ev_collisions = sum(int(ep["fleet_metrics"].get("collisions", 0)) for ep in matching)
        ev_reroutes = sum(int(ep["fleet_metrics"].get("reroutes_around_chaos", 0)) for ep in matching)
        ev_near_misses = sum(int(ep["fleet_metrics"].get("near_misses_avoided", 0)) for ep in matching)
        ev_brakes = sum(int(ep["fleet_metrics"].get("emergency_brakes", 0)) for ep in matching)
        per_chaos_stats[ev] = {
            "count": cnt,
            "passed": ev_passed,
            "pass_rate_pct": round((ev_passed / cnt) * 100.0, 2) if cnt > 0 else None,
            "total_collisions": ev_collisions,
            "avg_reroutes_around_chaos": round(ev_reroutes / cnt, 2) if cnt > 0 else 0.0,
            "avg_near_misses_avoided": round(ev_near_misses / cnt, 2) if cnt > 0 else 0.0,
            "avg_emergency_brakes": round(ev_brakes / cnt, 2) if cnt > 0 else 0.0,
            "severity": CHAOS_EVENT_CATALOG[ev]["severity"],
            "level": CHAOS_EVENT_CATALOG[ev]["level"],
        }

    # Per-lighting preset breakdown
    lighting_keys = sorted({str(ep["scenario"]["lighting_key"]) for ep in episodes})
    per_lighting_stats: dict[str, dict[str, Any]] = {}
    for lk in lighting_keys:
        matching = [ep for ep in episodes if ep["scenario"]["lighting_key"] == lk]
        cnt = len(matching)
        lk_passed = sum(1 for ep in matching if ep["pass"])
        per_lighting_stats[lk] = {
            "count": cnt,
            "passed": lk_passed,
            "pass_rate_pct": round((lk_passed / max(1, cnt)) * 100.0, 2),
            "total_collisions": sum(int(ep["fleet_metrics"].get("collisions", 0)) for ep in matching),
            "avg_vio_drift_m": round(
                sum(float(ep["fleet_metrics"].get("max_vio_drift_m", 0.0)) for ep in matching) / max(1, cnt),
                4,
            ),
        }

    # Top 10 hardest stress episodes ranked by composite stress_index
    hardest_sorted = sorted(episodes, key=lambda ep: float(ep["stress_index"]), reverse=True)
    top_10_hardest: list[dict[str, Any]] = []
    for rank, ep in enumerate(hardest_sorted[:10], start=1):
        sc = ep["scenario"]
        fm = ep["fleet_metrics"]
        top_10_hardest.append(
            {
                "rank": rank,
                "scenario_id": ep["scenario_id"],
                "seed": ep["seed"],
                "stress_index": ep["stress_index"],
                "pass": ep["pass"],
                "time_of_day_profile": sc["time_of_day_profile"],
                "lighting_key": sc["lighting_key"],
                "monsoon": sc["monsoon"],
                "ambient_temp_c": sc["ambient_temp_c"],
                "num_agents": sc["num_agents"],
                "total_robots": sc["total_robots"],
                "chaos_events": sc["chaos_events"],
                "collisions": fm.get("collisions", 0),
                "near_misses_avoided": fm.get("near_misses_avoided", 0),
                "emergency_brakes": fm.get("emergency_brakes", 0),
                "reroutes_around_chaos": fm.get("reroutes_around_chaos", 0),
                "orders_delivered": fm.get("orders_delivered", 0),
                "area_cleaned_m2": fm.get("area_cleaned_m2", 0.0),
                "waste_bins_hauled": fm.get("waste_bins_hauled", 0),
                "patrol_checkpoints": fm.get("patrol_checkpoints", 0),
                "max_vio_drift_m": fm.get("max_vio_drift_m", 0.0),
                "max_spill_risk": fm.get("max_spill_risk", 0.0),
            }
        )

    # Compact per-episode records for full auditability
    episode_summaries: list[dict[str, Any]] = []
    for ep in episodes:
        sc = ep["scenario"]
        fm = ep["fleet_metrics"]
        episode_summaries.append(
            {
                "scenario_id": ep["scenario_id"],
                "seed": ep["seed"],
                "lighting_key": sc["lighting_key"],
                "monsoon": sc["monsoon"],
                "ambient_temp_c": sc["ambient_temp_c"],
                "num_agents": sc["num_agents"],
                "robot_counts": sc["robot_counts"],
                "chaos_events": sc["chaos_events"],
                "stress_index": ep["stress_index"],
                "wall_time_s": ep["wall_time_s"],
                "pass": ep["pass"],
                "fleet_metrics": fm,
                "agent_counts": ep["agent_counts"],
                "chaos_survival_flags": ep["chaos_survival_flags"],
            }
        )

    report: dict[str, Any] = {
        "world": "DeccanHeights_Sim",
        "campaign_config": {
            "num_scenarios": total_scenarios,
            "base_seed": int(base_seed),
            "workers": effective_workers,
            "cpu_count": os.cpu_count() or 1,
            "duration_s": float(duration_s),
            "dt_s": 0.25,
            "wall_time_s": total_wall_s,
            "scenarios_per_sec": round(total_scenarios / max(0.01, total_wall_s), 2),
        },
        "total_scenarios": total_scenarios,
        "passed_scenarios": passed_scenarios,
        "failed_scenarios": failed_scenarios,
        "pass_rate_pct": pass_rate_pct,
        "total_agent_instances_simulated": total_agent_instances,
        "avg_agents_per_scenario": round(total_agent_instances / max(1, total_scenarios), 1),
        "total_robot_instances_simulated": total_robot_instances,
        "total_orders_delivered": total_orders_delivered,
        "total_area_cleaned_m2": total_area_cleaned_m2,
        "total_waste_bins_hauled": total_waste_bins_hauled,
        "total_patrol_checkpoints": total_patrol_checkpoints,
        "total_collisions": total_collisions,
        "total_near_misses_avoided": total_near_misses_avoided,
        "total_emergency_brakes": total_emergency_brakes,
        "total_teleop_rescues": total_teleop_rescues,
        "total_reroutes_around_chaos": total_reroutes_around_chaos,
        "total_lift_spins_avoided": total_lift_spins_avoided,
        "total_hdr_bridges_survived": total_hdr_bridges_survived,
        "total_distance_km": total_distance_km,
        "p50_vio_drift_m": p50_vio_drift_m,
        "p95_vio_drift_m": p95_vio_drift_m,
        "max_vio_drift_m": max_vio_drift_m,
        "p50_spill_risk": p50_spill_risk,
        "p95_spill_risk": p95_spill_risk,
        "max_spill_risk": max_spill_risk,
        "avg_energy_wh_per_km": avg_energy_wh_per_km,
        "per_chaos_event_survival_stats": per_chaos_stats,
        "per_lighting_stats": per_lighting_stats,
        "top_10_hardest_stress_episodes": top_10_hardest,
        "episodes": episode_summaries,
    }

    report_path = target_dir / "campaign_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run DeccanHeights_Sim Multi-Core Monte Carlo Chaos Fuzzing Campaign."
    )
    parser.add_argument(
        "--scenarios",
        type=int,
        default=100,
        help="Number of randomized Hyderabad chaos scenarios to execute (default: 100).",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=1000,
        help="Starting deterministic RNG seed (default: 1000).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel ProcessPoolExecutor workers (default: 4).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=300.0,
        help="Simulated duration per episode in seconds (default: 300.0).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT / "exports" / "monte_carlo"),
        help="Output directory for campaign_report.json and random_scenarios_catalog.json.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    out_dir = Path(args.out_dir)

    print(
        f"Launching DeccanHeights_Sim Monte Carlo Chaos Fuzzer: "
        f"{args.scenarios} scenarios | base_seed={args.base_seed} | "
        f"duration={args.duration:.0f}s | workers={args.workers}"
    )
    report = run_monte_carlo_campaign(
        num_scenarios=args.scenarios,
        base_seed=args.base_seed,
        workers=args.workers,
        duration_s=args.duration,
        out_dir=out_dir,
    )

    print("\n=== MONTE CARLO CAMPAIGN SUMMARY ===")
    print(
        f"Scenarios Passed   : {report['passed_scenarios']}/{report['total_scenarios']} "
        f"({report['pass_rate_pct']:.2f}%) in {report['campaign_config']['wall_time_s']}s"
    )
    print(
        f"Agents Simulated   : {report['total_agent_instances_simulated']:,} "
        f"(avg {report['avg_agents_per_scenario']}/scenario) | "
        f"Robot Instances: {report['total_robot_instances_simulated']:,}"
    )
    print(
        f"Mission Throughput : {report['total_orders_delivered']:,} orders | "
        f"{report['total_area_cleaned_m2']:,.1f} m² cleaned | "
        f"{report['total_waste_bins_hauled']:,} waste bins | "
        f"{report['total_patrol_checkpoints']:,} patrol checkpoints"
    )
    print(
        f"Safety & Autonomy  : {report['total_collisions']} collisions | "
        f"{report['total_near_misses_avoided']:,} near-misses avoided | "
        f"{report['total_reroutes_around_chaos']:,} chaos reroutes | "
        f"{report['total_lift_spins_avoided']:,} lift spins avoided"
    )
    print(
        f"VIO / Spill / Ener : P95 VIO drift={report['p95_vio_drift_m']}m | "
        f"P95 spill risk={report['p95_spill_risk']}/100 | "
        f"Avg energy={report['avg_energy_wh_per_km']} Wh/km"
    )
    print("\nPer-Chaos-Event Survival Rates:")
    for ev, st in report["per_chaos_event_survival_stats"].items():
        rate_str = f"{st['pass_rate_pct']:6.2f}%" if st["pass_rate_pct"] is not None else "   N/A "
        print(
            f"  {ev:<28s}  n={st['count']:3d}  pass={rate_str}  "
            f"coll={st['total_collisions']:2d}  avg_reroutes={st['avg_reroutes_around_chaos']:5.1f}"
        )
    print(f"\nSaved campaign report  -> {out_dir / 'campaign_report.json'}")
    print(f"Saved scenario catalog -> {out_dir / 'random_scenarios_catalog.json'}")


if __name__ == "__main__":
    main()
