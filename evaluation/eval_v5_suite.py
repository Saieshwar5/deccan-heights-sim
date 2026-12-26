#!/usr/bin/env python3
"""
Locked 60-Seed Hidden v5 Evaluation Suite (`seeds 8000..8059`) for HydBot-4W.

Evaluates ALL 6 stitched Indian gated-society zones (10 unseen seeds each) across
ALL 8 extreme lighting & weather regimes (summer 45C noon, sunset glare, HDR ramp
shock, monsoon storm, B1 low-light flicker, night streetlamps, night SUV highbeam
glare, DG blackout) with full Stage-3 Indian v5 hazards & Domain Randomization:
  - Rolling football/cricket balls + child-chasing-ball reflex
  - Motorcycles, thin-spoke bicycles, 11cm skateboards, silent golf carts,
    wheelchairs/baby prams, mud tree pots w/ spilled soil, dustbins, chappals,
    20L Bisleri cans, renovation ladders/cement, sleeping dogs
  - Harmless pigeon flocks (must NOT panic brake!)
  - Open staircase / pool-deck / 15cm curb cliff drop-offs (target: 0 cliff falls!)
  - Pet-dog invisible leashes (target: 0 leash cuts!)
  - Rangoli cultural no-go zones (target: 0 violations!)
  - Sambar-Safe Curry Spill Meter (target: P95 < 25!)

Benchmarks side-by-side on the EXACT same 60 locked hidden seeds (`8000..8059`):
  1. Rule-Based Baseline (`V5RuleBasedBaseline`)
  2. v5 BC Policy (`training/checkpoints/v5_bc_nav_policy.pt`)
  3. v5 DAgger+PPO Policy (`training/checkpoints/v5_ppo_nav_policy.pt`)

Writes:
  - `evaluation/eval_v5_report.json`
  - `evaluation/EVALUATION_V5_REPORT.md`
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim_core.indian_hazards_v5 import ALL_LIGHTING_REGIMES_V5, ALL_ZONES_V5
from sim_core.rl_env_v5 import (
    DeccanHeightsV5Env,
    V5RuleBasedBaseline,
    V5SmoothExpertDriver,
)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(xs[int(k)])
    return float(xs[f] + (xs[c] - xs[f]) * (k - f))


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def build_locked_v5_schedule(base_seed: int = 8000, num_seeds: int = 60) -> list[tuple[int, str, str]]:
    """Deterministic 60-seed hidden exam matrix covering all 6 zones x all 8 lighting regimes."""
    schedule: list[tuple[int, str, str]] = []
    per_zone = num_seeds // len(ALL_ZONES_V5)
    rem = num_seeds % len(ALL_ZONES_V5)
    cur_seed = base_seed
    reg_idx = 0
    for z_idx, zone in enumerate(ALL_ZONES_V5):
        count = per_zone + (1 if z_idx < rem else 0)
        for _ in range(count):
            regime = ALL_LIGHTING_REGIMES_V5[reg_idx % len(ALL_LIGHTING_REGIMES_V5)]
            schedule.append((cur_seed, zone, regime))
            cur_seed += 1
            reg_idx += 1
    return schedule


def load_v5_runners(
    requested: list[str],
    bc_ckpt: Path,
    ppo_ckpt: Path,
) -> list[tuple[str, str, Callable[[Any], list[float]], Callable[[], None]]]:
    runners: list[tuple[str, str, Callable[[Any], list[float]], Callable[[], None]]] = []

    if "rule" in requested:
        rb = V5RuleBasedBaseline()
        runners.append(("rule_based_v5", "Rule-Based Baseline", rb.act, rb.reset))

    if "bc" in requested and bc_ckpt.exists():
        import torch
        from training.train_v5_driving_brain import load_v5_policy

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        bc_model = load_v5_policy(bc_ckpt, device=device)
        runners.append(
            (
                "v5_bc_policy",
                "v5 BC Policy (4-Frame GPU)",
                lambda obs, m=bc_model, d=device: m.act(obs, device=d),
                lambda: None,
            )
        )

    if "ppo" in requested and ppo_ckpt.exists():
        import torch
        from training.train_v5_driving_brain import load_v5_policy

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ppo_model = load_v5_policy(ppo_ckpt, device=device)
        runners.append(
            (
                "v5_dagger_ppo_policy",
                "v5 DAgger+PPO Policy (4-Frame GPU)",
                lambda obs, m=ppo_model, d=device: m.act(obs, device=d),
                lambda: None,
            )
        )

    if "expert" in requested:
        exp = V5SmoothExpertDriver()
        runners.append(("v5_expert_ref", "v5 Smooth Expert (Upper Bound)", exp.act, exp.reset))

    return runners


def evaluate_policy_v5(
    policy_id: str,
    display_name: str,
    act_fn: Callable[[Any], list[float]],
    reset_fn: Callable[[], None],
    schedule: list[tuple[int, str, str]],
    curriculum_stage: int = 3,
    safety_shield: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    env = DeccanHeightsV5Env(
        zone="mixed",
        lighting_regime="random",
        curriculum_stage=curriculum_stage,
        domain_randomization=True,
        seed=schedule[0][0],
        safety_shield=safety_shield,
        max_steps=650,
    )

    episodes: list[dict[str, Any]] = []
    by_zone: dict[str, list[dict[str, Any]]] = {}
    by_regime: dict[str, list[dict[str, Any]]] = {}

    for seed, zone, regime in schedule:
        obs, _ = env.reset(
            seed=seed,
            options={"zone": zone, "lighting_regime": regime, "curriculum_stage": curriculum_stage},
        )
        reset_fn()
        info: dict[str, Any] = {}
        for _ in range(env.max_steps):
            act = act_fn(obs)
            obs, _, term, trunc, info = env.step(act)
            if term or trunc:
                break

        rec = {
            "seed": seed,
            "zone": zone,
            "lighting_regime": regime,
            "passed": bool(info["passed"]),
            "goal_reached": bool(info["goal_reached"]),
            "collisions": int(info["collisions"]),
            "cliff_falls": int(info["cliff_falls"]),
            "collision_cause": str(info["collision_cause"]),
            "rangoli_violations": int(info["rangoli_violations"]),
            "leash_violations": int(info["leash_violations"]),
            "spill_risk_peak": float(info["spill_risk_peak"]),
            "trip_time_s": float(info["sim_time_s"]),
            "episode_return": float(info["episode_return"]),
            "glass_stops": int(info["glass_stops"]),
            "lift_spins": int(info["lift_spins"]),
            "ball_safe_yields": int(info["ball_safe_yields"]),
            "pigeon_panic_brakes": int(info["pigeon_panic_brakes"]),
            "shield_interventions": int(info["shield_interventions"]),
            "cliff_shield_interventions": int(info["cliff_shield_interventions"]),
            "goal_dist_m": float(info["goal_dist_m"]),
        }
        episodes.append(rec)
        by_zone.setdefault(zone, []).append(rec)
        by_regime.setdefault(regime, []).append(rec)

    def _agg(recs: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(recs))
        spills = [r["spill_risk_peak"] for r in recs]
        return {
            "episodes": len(recs),
            "passed": sum(1 for r in recs if r["passed"]),
            "pass_rate_pct": round(100.0 * sum(1 for r in recs if r["passed"]) / n, 2),
            "goal_rate_pct": round(100.0 * sum(1 for r in recs if r["goal_reached"]) / n, 2),
            "collision_episodes": sum(1 for r in recs if r["collisions"] > 0),
            "collision_rate_pct": round(100.0 * sum(1 for r in recs if r["collisions"] > 0) / n, 2),
            "total_cliff_falls": sum(r["cliff_falls"] for r in recs),
            "total_rangoli_violations": sum(r["rangoli_violations"] for r in recs),
            "total_leash_violations": sum(r["leash_violations"] for r in recs),
            "p50_spill_risk": round(_percentile(spills, 50.0), 2),
            "p95_spill_risk": round(_percentile(spills, 95.0), 2),
            "avg_trip_time_s": round(_mean([r["trip_time_s"] for r in recs]), 2),
            "mean_return": round(_mean([r["episode_return"] for r in recs]), 2),
            "total_ball_safe_yields": sum(r["ball_safe_yields"] for r in recs),
            "total_pigeon_panic_brakes": sum(r["pigeon_panic_brakes"] for r in recs),
            "total_glass_stops": sum(r["glass_stops"] for r in recs),
            "total_lift_spins": sum(r["lift_spins"] for r in recs),
        }

    overall = _agg(episodes)
    per_zone = {z: _agg(recs) for z, recs in by_zone.items()}
    per_regime = {reg: _agg(recs) for reg, recs in by_regime.items()}
    failed_seeds = [
        {
            "seed": r["seed"],
            "zone": r["zone"],
            "lighting_regime": r["lighting_regime"],
            "cause": r["collision_cause"],
            "goal_dist_m": r["goal_dist_m"],
            "cliff_falls": r["cliff_falls"],
            "rangoli": r["rangoli_violations"],
            "leash": r["leash_violations"],
            "spill_peak": r["spill_risk_peak"],
        }
        for r in episodes
        if not r["passed"]
    ]

    elapsed = time.perf_counter() - t0
    print(
        f"[eval_v5] {display_name:34s} | pass={overall['pass_rate_pct']:5.1f}% ({overall['passed']}/{overall['episodes']}) "
        f"| col={overall['collision_rate_pct']:4.1f}% | cliff={overall['total_cliff_falls']} "
        f"| rang={overall['total_rangoli_violations']} | leash={overall['total_leash_violations']} "
        f"| p95_spill={overall['p95_spill_risk']:4.1f} | avg_t={overall['avg_trip_time_s']:4.1f}s ({elapsed:.1f}s)"
    )

    return {
        "policy_id": policy_id,
        "display_name": display_name,
        "wall_time_s": round(elapsed, 2),
        "overall": overall,
        "per_zone": per_zone,
        "per_lighting_regime": per_regime,
        "failed_seeds": failed_seeds[:15],
        "episodes": episodes,
    }


def render_v5_markdown(report: dict[str, Any]) -> str:
    cfg = report["config"]
    lines: list[str] = [
        "# DeccanHeights_Sim v5 + HydBot-4W — Locked 60-Seed Hidden Evaluation Report Card",
        "",
        f"- **Locked Hidden Exam Seeds:** `{cfg['base_seed']}..{cfg['base_seed'] + cfg['num_seeds'] - 1}` "
        f"(`{cfg['num_seeds']}` unseen Indian high-rise gated-society episodes)",
        "- **Coverage:** All **6 Stitched Zones** (10 seeds each) × All **8 Extreme Lighting & Weather Regimes** × Full **45-Class v5 Hazards** (rolling ball + chasing child reflex, motorcycles, bicycles, skateboards, silent golf carts, wheelchairs/prams, mud pots w/ spilled soil, dustbins, chappals, Bisleri cans, renovation clutter, sleeping dogs, harmless pigeons, open stair/pool/curb cliffs)",
        f"- **Difficulty:** Curriculum Stage `{cfg['curriculum_stage']}` + Full Domain Randomization (friction, payload 0–25 kg, CAN latency, sensor noise, rain/dust/glare/blackout)",
        f"- **Observation Integrity:** 100% partial egocentric **192-dim 4-frame temporal stack** (`48 × 4` float32 in `[-1, 1]` with radial closing velocity, 8 ultrasonics, 4 downward cliff sensors, local A* detour subgoal; zero hidden-state cheating)",
        f"- **Hardware Safety Shield:** `{'ENABLED' if cfg['safety_shield'] else 'DISABLED'}` (STM32 `< 20 ms` progressive ultrasonic + downward cliff shield)",
        "",
        "## 1. Overall Side-by-Side Comparison (Target: >= 80% Pass, 0 Cliff, 0 Leash, 0 Rangoli, P95 Spill < 25)",
        "",
        "| Policy | Pass Rate (0 Col + 0 Cliff + Goal) | Collision Rate | Cliff Falls | Rangoli Viol. | Leash Cuts | P95 Curry Spill (< 25) | Ball Safe Yields | Pigeon Panic Brakes | Avg Trip Time | Mean Return |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for p in report["policies"]:
        o = p["overall"]
        lines.append(
            f"| **{p['display_name']}** | **{o['pass_rate_pct']:.1f}%** ({o['passed']}/{o['episodes']}) "
            f"| {o['collision_rate_pct']:.1f}% | {o['total_cliff_falls']} "
            f"| {o['total_rangoli_violations']} | {o['total_leash_violations']} "
            f"| **{o['p95_spill_risk']:.1f}** (P50: {o['p50_spill_risk']:.1f}) "
            f"| {o['total_ball_safe_yields']} | {o['total_pigeon_panic_brakes']} "
            f"| {o['avg_trip_time_s']:.1f} s | {o['mean_return']:+.1f} |"
        )

    lines.extend(["", "## 2. Per-Zone Breakdown (All 6 Stitched Society Zones)", ""])
    zone_titles = {
        "zone_1_gate_retail": "Zone 1: Main Gate Barricades, Water Tanker & Supermarket Forecourt",
        "zone_2_driveway_owc": "Zone 2: Perimeter Broken Rough Pavers, Mini-Truck, Sleeping Dog & OWC Yard",
        "zone_3_podium_kids_park": "Zone 3: Central Podium, Silent Golf Cart, Ball+Child Reflex, Leash & Pigeons",
        "zone_4_clubhouse_stairs": "Zone 4: Clubhouse Wet Granite, Open Stair/Pool Cliffs & Frameless Glass Door",
        "zone_5_double_basement": "Zone 5: Double Cellar B1/B2, 1:10 HDR Ramp, Soapy Carwash & Cat Dart",
        "zone_6_tower_lift_f12": "Zone 6: Working Service Lift (0-deg Reverse Exit) & Floor 12 Renovation Corridor",
    }
    for z in ALL_ZONES_V5:
        lines.extend(
            [
                f"### {zone_titles.get(z, z)}",
                "",
                "| Policy | Pass Rate | Collisions | Cliff Falls | Rangoli | Leash | P95 Spill | Avg Time |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for p in report["policies"]:
            zb = p["per_zone"].get(z)
            if not zb:
                continue
            lines.append(
                f"| {p['display_name']} | {zb['pass_rate_pct']:.1f}% ({zb['passed']}/{zb['episodes']}) "
                f"| {zb['collision_episodes']} | {zb['total_cliff_falls']} "
                f"| {zb['total_rangoli_violations']} | {zb['total_leash_violations']} "
                f"| {zb['p95_spill_risk']:.1f} | {zb['avg_trip_time_s']:.1f} s |"
            )
        lines.append("")

    lines.extend(["## 3. Per-Lighting & Weather Regime Breakdown (All 8 Regimes)", ""])
    lines.append("| Lighting / Weather Regime | " + " | ".join(p["display_name"] for p in report["policies"]) + " |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in report["policies"]) + " |")
    for reg in ALL_LIGHTING_REGIMES_V5:
        cells = []
        for p in report["policies"]:
            rb = p["per_lighting_regime"].get(reg)
            if rb:
                cells.append(f"{rb['pass_rate_pct']:.0f}% ({rb['passed']}/{rb['episodes']}), spill {rb['p95_spill_risk']:.1f}")
            else:
                cells.append("-")
        lines.append(f"| `{reg}` | " + " | ".join(cells) + " |")

    lines.extend(["", "## 4. Sample Failure Diagnostics (Unpassed Hidden Seeds)", ""])
    for p in report["policies"]:
        fails = p["failed_seeds"][:6]
        lines.append(f"### {p['display_name']}")
        if not fails:
            lines.append("- Zero failed seeds across all 60 locked hidden v5 scenarios!")
        else:
            for f in fails:
                lines.append(
                    f"- Seed `{f['seed']}` (`{f['zone']}` | `{f['lighting_regime']}`): cause=`{f['cause']}`, "
                    f"rem_goal=`{f['goal_dist_m']}m`, cliff=`{f['cliff_falls']}`, rangoli=`{f['rangoli']}`, "
                    f"leash=`{f['leash']}`, spill=`{f['spill_peak']}`"
                )
        lines.append("")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Locked 60-Seed Hidden v5 Evaluation Suite (seeds 8000..8059).")
    p.add_argument("--base-seed", type=int, default=8000)
    p.add_argument("--num-seeds", type=int, default=60)
    p.add_argument("--curriculum-stage", type=int, default=3, choices=[1, 2, 3])
    p.add_argument("--policies", type=str, default="rule,bc,ppo", help="Comma-separated: rule,bc,ppo[,expert]")
    p.add_argument("--no-shield", action="store_true")
    p.add_argument("--bc-ckpt", type=str, default=str(ROOT / "training" / "checkpoints" / "v5_bc_nav_policy.pt"))
    p.add_argument("--ppo-ckpt", type=str, default=str(ROOT / "training" / "checkpoints" / "v5_ppo_nav_policy.pt"))
    p.add_argument("--out-dir", type=str, default=str(ROOT / "evaluation"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    requested = [x.strip().lower() for x in args.policies.split(",") if x.strip()]
    schedule = build_locked_v5_schedule(base_seed=args.base_seed, num_seeds=args.num_seeds)
    runners = load_v5_runners(requested=requested, bc_ckpt=Path(args.bc_ckpt), ppo_ckpt=Path(args.ppo_ckpt))

    print(
        f"[eval_v5_suite] Running locked v5 exam ({args.base_seed}..{args.base_seed + args.num_seeds - 1}, "
        f"{len(schedule)} scenarios, 6 zones x 8 regimes) across {len(runners)} policies..."
    )

    results = [
        evaluate_policy_v5(
            policy_id=pid,
            display_name=name,
            act_fn=act_fn,
            reset_fn=reset_fn,
            schedule=schedule,
            curriculum_stage=args.curriculum_stage,
            safety_shield=not args.no_shield,
        )
        for pid, name, act_fn, reset_fn in runners
    ]

    report = {
        "schema_version": "5.0.0",
        "config": {
            "base_seed": args.base_seed,
            "num_seeds": args.num_seeds,
            "curriculum_stage": args.curriculum_stage,
            "safety_shield": not args.no_shield,
            "zones": list(ALL_ZONES_V5),
            "lighting_regimes": list(ALL_LIGHTING_REGIMES_V5),
        },
        "policies": results,
    }

    json_path = out_dir / "eval_v5_report.json"
    md_path = out_dir / "EVALUATION_V5_REPORT.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_v5_markdown(report), encoding="utf-8")
    print(f"[eval_v5_suite] Saved JSON report -> {json_path}")
    print(f"[eval_v5_suite] Saved Markdown report card -> {md_path}")


if __name__ == "__main__":
    main()
