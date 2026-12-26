#!/usr/bin/env python3
"""
Locked 100-Seed Unseen Multi-World Generalization Exam (`seeds 9000..9099`)
for DeccanHeights_Sim v6 + HydBot-4W.

Exam Matrix (100% unseen — strictly disjoint from training/DAgger/PPO/val seeds!):
  - 20 unseen seeds x ALL 5 completely different Indian Society World Archetypes:
      1. `world_1_deccan_highrise`    (seeds 9000..9019)
      2. `world_2_tight_midsize`      (seeds 9020..9039)
      3. `world_3_villa_community`    (seeds 9040..9059)
      4. `world_4_luxury_glass_tower` (seeds 9060..9079)
      5. `world_5_heavy_renovation`   (seeds 9080..9099)
  - Uniformly mixes ALL 8 extreme lighting & weather regimes AND ALL 6 hardware
    fault profiles (`nominal`, `flat_tire_pull`, `dead_ultrasonic`,
    `summer_45c_derate`, `shifting_25kg_load`, `low_battery_sag`)!

Benchmarks side-by-side on the EXACT same 100 locked seeds (`9000..9099`):
  1. v6 Rule-Based Baseline (`V6RuleBasedBaseline`)
  2. v6 BC Policy (`training/checkpoints/v6_bc_multiworld.pt`)
  3. v6 Multi-World DAgger+PPO Policy (`training/checkpoints/v6_multiworld_nav_policy.pt`)

Saves:
  - `evaluation/eval_v6_multiworld_report.json`
  - `evaluation/EVALUATION_V6_MULTIWORLD_REPORT.md`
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

from sim_core.rl_env_v6 import (
    ALL_FAULT_MODES_V6,
    ALL_LIGHTING_REGIMES_V6,
    ALL_WORLDS_V6,
    MultiWorldIndianSocietyEnv,
    V6MultiWorldExpert,
    V6RuleBasedBaseline,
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


def build_locked_v6_schedule(
    base_seed: int = 9000, num_seeds: int = 100
) -> list[tuple[int, str, str, str]]:
    """Deterministic 100-seed unseen 5-world exam mixing all 8 regimes & all 6 hardware faults."""
    schedule: list[tuple[int, str, str, str]] = []
    per_world = num_seeds // len(ALL_WORLDS_V6)
    rem = num_seeds % len(ALL_WORLDS_V6)
    idx = 0
    for w_idx, world in enumerate(ALL_WORLDS_V6):
        count = per_world + (1 if w_idx < rem else 0)
        for _ in range(count):
            seed = base_seed + idx
            fault = ALL_FAULT_MODES_V6[idx % len(ALL_FAULT_MODES_V6)]
            regime = ALL_LIGHTING_REGIMES_V6[(idx + idx // len(ALL_FAULT_MODES_V6)) % len(ALL_LIGHTING_REGIMES_V6)]
            schedule.append((seed, world, regime, fault))
            idx += 1
    return schedule


def load_v6_runners(
    requested: list[str],
    bc_ckpt: Path,
    ppo_ckpt: Path,
) -> list[tuple[str, str, Callable[[Any], list[float]], Callable[[], None]]]:
    runners: list[tuple[str, str, Callable[[Any], list[float]], Callable[[], None]]] = []

    if "rule" in requested:
        rb = V6RuleBasedBaseline()
        runners.append(("v6_rule_based_baseline", "v6 Rule-Based Baseline", rb.act, rb.reset))

    if "bc" in requested and bc_ckpt.exists():
        import torch
        from training.train_v6_multiworld_brain import load_v6_policy

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        bc_model = load_v6_policy(bc_ckpt, device=device)
        runners.append(
            (
                "v6_bc_policy",
                "v6 BC Policy (4-Frame GPU)",
                lambda obs, m=bc_model, d=device: m.act(obs, device=d),
                lambda: None,
            )
        )

    if "ppo" in requested and ppo_ckpt.exists():
        import torch
        from training.train_v6_multiworld_brain import load_v6_policy

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ppo_model = load_v6_policy(ppo_ckpt, device=device)
        runners.append(
            (
                "v6_multiworld_dagger_ppo",
                "v6 Multi-World DAgger+PPO",
                lambda obs, m=ppo_model, d=device: m.act(obs, device=d),
                lambda: None,
            )
        )

    if "expert" in requested:
        exp = V6MultiWorldExpert()
        runners.append(("v6_expert_ref", "v6 Multi-World Expert (Ref)", exp.act, exp.reset))

    return runners


def evaluate_policy_v6(
    policy_id: str,
    display_name: str,
    act_fn: Callable[[Any], list[float]],
    reset_fn: Callable[[], None],
    schedule: list[tuple[int, str, str, str]],
    safety_shield: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    env = MultiWorldIndianSocietyEnv(
        world="all",
        lighting_regime="random",
        fault_mode="random",
        domain_randomization=True,
        seed=schedule[0][0],
        safety_shield=safety_shield,
        max_steps=750,
    )

    episodes: list[dict[str, Any]] = []
    by_world: dict[str, list[dict[str, Any]]] = {}
    by_fault: dict[str, list[dict[str, Any]]] = {}
    by_regime: dict[str, list[dict[str, Any]]] = {}

    for seed, world, regime, fault in schedule:
        obs, _ = env.reset(
            seed=seed,
            options={"world": world, "lighting_regime": regime, "fault_mode": fault},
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
            "world": world,
            "lighting_regime": regime,
            "fault_mode": fault,
            "passed": bool(info["passed"]),
            "goal_reached": bool(info["goal_reached"]),
            "collisions": int(info["collisions"]),
            "cliff_falls": int(info["cliff_falls"]),
            "deep_flood_entries": int(info["deep_flood_entries"]),
            "collision_cause": str(info["collision_cause"]),
            "rangoli_violations": int(info["rangoli_violations"]),
            "leash_violations": int(info["leash_violations"]),
            "spill_risk_peak": float(info["spill_risk_peak"]),
            "trip_time_s": float(info["sim_time_s"]),
            "episode_return": float(info["episode_return"]),
            "glass_stops": int(info["glass_stops"]),
            "ball_safe_yields": int(info["ball_safe_yields"]),
            "chatting_crowd_chime_passes": int(info["chatting_crowd_chime_passes"]),
            "lift_full_waits": int(info["lift_full_waits"]),
            "guard_stop_obeyed": int(info["guard_stop_obeyed"]),
            "guard_stop_violated": int(info["guard_stop_violated"]),
            "shield_interventions": int(info["shield_interventions"]),
            "cliff_shield_interventions": int(info["cliff_shield_interventions"]),
            "flood_shield_interventions": int(info["flood_shield_interventions"]),
            "goal_dist_m": float(info["goal_dist_m"]),
        }
        episodes.append(rec)
        by_world.setdefault(world, []).append(rec)
        by_fault.setdefault(fault, []).append(rec)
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
            "total_deep_flood_entries": sum(r["deep_flood_entries"] for r in recs),
            "total_rangoli_violations": sum(r["rangoli_violations"] for r in recs),
            "total_leash_violations": sum(r["leash_violations"] for r in recs),
            "p50_spill_risk": round(_percentile(spills, 50.0), 2),
            "p95_spill_risk": round(_percentile(spills, 95.0), 2),
            "avg_trip_time_s": round(_mean([r["trip_time_s"] for r in recs]), 2),
            "mean_return": round(_mean([r["episode_return"] for r in recs]), 2),
            "total_crowd_chime_passes": sum(r["chatting_crowd_chime_passes"] for r in recs),
            "total_lift_full_waits": sum(r["lift_full_waits"] for r in recs),
            "total_guard_stop_obeyed": sum(r["guard_stop_obeyed"] for r in recs),
            "total_guard_stop_violated": sum(r["guard_stop_violated"] for r in recs),
            "total_ball_safe_yields": sum(r["ball_safe_yields"] for r in recs),
            "total_glass_stops": sum(r["glass_stops"] for r in recs),
        }

    overall = _agg(episodes)
    per_world = {w: _agg(by_world.get(w, [])) for w in ALL_WORLDS_V6}
    per_fault = {f: _agg(by_fault.get(f, [])) for f in ALL_FAULT_MODES_V6}
    per_regime = {reg: _agg(by_regime.get(reg, [])) for reg in ALL_LIGHTING_REGIMES_V6}
    failed_seeds = [
        {
            "seed": r["seed"],
            "world": r["world"],
            "fault_mode": r["fault_mode"],
            "lighting_regime": r["lighting_regime"],
            "cause": r["collision_cause"],
            "goal_dist_m": r["goal_dist_m"],
            "cliff_falls": r["cliff_falls"],
            "deep_flood": r["deep_flood_entries"],
            "rangoli": r["rangoli_violations"],
            "leash": r["leash_violations"],
            "spill_peak": r["spill_risk_peak"],
        }
        for r in episodes
        if not r["passed"]
    ]

    elapsed = time.perf_counter() - t0
    print(
        f"[eval_v6] {display_name:28s} | pass={overall['pass_rate_pct']:5.1f}% ({overall['passed']:3d}/{overall['episodes']}) "
        f"| col={overall['collision_rate_pct']:4.1f}% | cliff={overall['total_cliff_falls']} "
        f"| flood={overall['total_deep_flood_entries']} | rang={overall['total_rangoli_violations']} "
        f"| leash={overall['total_leash_violations']} | p95_spill={overall['p95_spill_risk']:4.1f} "
        f"| chime={overall['total_crowd_chime_passes']} liftW={overall['total_lift_full_waits']} "
        f"guard={overall['total_guard_stop_obeyed']} ball={overall['total_ball_safe_yields']} ({elapsed:.1f}s)"
    )

    return {
        "policy_id": policy_id,
        "display_name": display_name,
        "wall_time_s": round(elapsed, 2),
        "overall": overall,
        "per_world": per_world,
        "per_fault_mode": per_fault,
        "per_lighting_regime": per_regime,
        "failed_seeds": failed_seeds[:20],
        "episodes": episodes,
    }


def render_v6_markdown(report: dict[str, Any]) -> str:
    cfg = report["config"]
    lines: list[str] = [
        "# DeccanHeights_Sim v6 + HydBot-4W — Locked 100-Seed 5-World Generalization Exam Report",
        "",
        f"- **Locked Unseen Exam Seeds:** `{cfg['base_seed']}..{cfg['base_seed'] + cfg['num_seeds'] - 1}` "
        f"(`{cfg['num_seeds']}` unseen episodes: **20 seeds × 5 completely different Indian Society World Archetypes**)",
        "- **Coverage:** All **5 Society World Archetypes** × All **8 Weather/Lighting Regimes** × All **6 Hardware Fault Profiles** (`nominal`, `flat_tire_pull`, `dead_ultrasonic`, `summer_45c_derate`, `shifting_25kg_load`, `low_battery_sag`)",
        "- **Observation & Control Integrity:** 100% partial egocentric **224-dim 4-frame temporal stack** (`56 × 4` float32 in `[-1, 1]`) + **3D Continuous Action** `[cmd_v_norm, cmd_omega_norm, voice_chime_trigger]` + Local 2D Grid A* Detour Subgoal (zero hidden-state cheating)",
        f"- **STM32 Hardware Safety Shield:** `{'ENABLED' if cfg['safety_shield'] else 'DISABLED'}` (progressive ultrasonic stop w/ dead-sensor fault isolation + downward cliff/open-drain halt + deep-flood `> 6 cm` abort guard)",
        "",
        "## 1. Overall Side-by-Side Comparison (Target: >= 88% Pass, 0 Cliff/Drain, 0 Deep Flood, 0 Rangoli/Leash, P95 Spill < 25)",
        "",
        "| Policy | Pass Rate | Collision Rate | Cliff / Drain Falls | Deep Flood Entries | Rangoli Viol. | Leash Cuts | P95 Curry Spill (< 25) | Avg Trip Time | Mean Return |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for p in report["policies"]:
        o = p["overall"]
        lines.append(
            f"| **{p['display_name']}** | **{o['pass_rate_pct']:.1f}%** ({o['passed']}/{o['episodes']}) "
            f"| {o['collision_rate_pct']:.1f}% | {o['total_cliff_falls']} "
            f"| {o['total_deep_flood_entries']} | {o['total_rangoli_violations']} "
            f"| {o['total_leash_violations']} "
            f"| **{o['p95_spill_risk']:.1f}** (P50: {o['p50_spill_risk']:.1f}) "
            f"| {o['avg_trip_time_s']:.1f} s | {o['mean_return']:+.1f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Interactive Social Psychology & Building Operations KPIs",
            "",
            "| Policy | Chatting Crowd Polite Chime Passes | Full-Lift Waits / Retries | Guard STOP Obeyed | Guard STOP Violated | Rolling-Ball Safe Yields | Frameless Glass Stops |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for p in report["policies"]:
        o = p["overall"]
        lines.append(
            f"| **{p['display_name']}** | {o['total_crowd_chime_passes']} | {o['total_lift_full_waits']} "
            f"| {o['total_guard_stop_obeyed']} | {o['total_guard_stop_violated']} "
            f"| {o['total_ball_safe_yields']} | {o['total_glass_stops']} |"
        )

    lines.extend(["", "## 3. Per-World Generalization Breakdown (20 Unseen Seeds per Indian Society Archetype)", ""])
    world_titles = {
        "world_1_deccan_highrise": "World 1 — Deccan Mega High-Rise (1.80m Corridor, 1.05m Lift, B1 Ramp, Kids Park Ball+Child, Rangoli, Leash)",
        "world_2_tight_midsize": "World 2 — Older Tight Mid-Size Apartment (1.45m Corridor, Narrow 0.85m Lift +35cm Margin, Shared 4m Road, Stilt Columns, Chatting Crowd)",
        "world_3_villa_community": "World 3 — Gated Villa Community (Curved Street, Sprinkler Wet Zone, Low Branch, Deep Flood >6cm NO-GO, Open Storm Drain Cliff, Dogs/Cyclists)",
        "world_4_luxury_glass_tower": "World 4 — Ultra-Luxury Glass & Marble Tower (Mirror Marble mu_wet=0.18, Revolving Glass NO-GO -> Side Swing Door, Plush Carpet Drag, 6-Lift Bank)",
        "world_5_heavy_renovation": "World 5 — Heavy Renovation Handover Society (Dusty 1.65m Corridor, Plywood Lift, Plastic Dust Curtain, Granite Slabs, Scaffolding, Mixer, Guard STOP/DETOUR)",
    }
    for w in ALL_WORLDS_V6:
        lines.extend(
            [
                f"### {world_titles.get(w, w)}",
                "",
                "| Policy | Pass Rate | Collisions | Cliff/Drain | Deep Flood | Rangoli | Leash | P95 Spill | Chime Passes | Full-Lift Waits | Guard Obeyed |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for p in report["policies"]:
            wb = p["per_world"].get(w)
            if not wb:
                continue
            lines.append(
                f"| {p['display_name']} | **{wb['pass_rate_pct']:.1f}%** ({wb['passed']}/{wb['episodes']}) "
                f"| {wb['collision_episodes']} | {wb['total_cliff_falls']} "
                f"| {wb['total_deep_flood_entries']} | {wb['total_rangoli_violations']} "
                f"| {wb['total_leash_violations']} | {wb['p95_spill_risk']:.1f} "
                f"| {wb['total_crowd_chime_passes']} | {wb['total_lift_full_waits']} | {wb['total_guard_stop_obeyed']} |"
            )
        lines.append("")

    lines.extend(["## 4. Hardware-Fault Resilience Breakdown (All 6 Fault Profiles Across All 5 Worlds)", ""])
    lines.append("| Hardware Fault Profile | " + " | ".join(p["display_name"] for p in report["policies"]) + " |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in report["policies"]) + " |")
    for flt in ALL_FAULT_MODES_V6:
        cells = []
        for p in report["policies"]:
            fb = p["per_fault_mode"].get(flt)
            if fb:
                cells.append(f"**{fb['pass_rate_pct']:.1f}%** ({fb['passed']}/{fb['episodes']}), spill {fb['p95_spill_risk']:.1f}")
            else:
                cells.append("-")
        lines.append(f"| `{flt}` | " + " | ".join(cells) + " |")

    lines.extend(["", "## 5. Weather & Lighting Regime Breakdown (All 8 Regimes)", ""])
    lines.append("| Weather / Lighting Regime | " + " | ".join(p["display_name"] for p in report["policies"]) + " |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in report["policies"]) + " |")
    for reg in ALL_LIGHTING_REGIMES_V6:
        cells = []
        for p in report["policies"]:
            rb = p["per_lighting_regime"].get(reg)
            if rb:
                cells.append(f"{rb['pass_rate_pct']:.0f}% ({rb['passed']}/{rb['episodes']}), spill {rb['p95_spill_risk']:.1f}")
            else:
                cells.append("-")
        lines.append(f"| `{reg}` | " + " | ".join(cells) + " |")

    lines.extend(["", "## 6. Sample Failure Diagnostics (Unpassed Locked Seeds)", ""])
    for p in report["policies"]:
        fails = p["failed_seeds"][:8]
        lines.append(f"### {p['display_name']}")
        if not fails:
            lines.append("- Zero failed seeds across all 100 locked unseen multi-world scenarios!")
        else:
            for f in fails:
                lines.append(
                    f"- Seed `{f['seed']}` (`{f['world']}` | `{f['fault_mode']}` | `{f['lighting_regime']}`): "
                    f"cause=`{f['cause']}`, rem_goal=`{f['goal_dist_m']}m`, cliff=`{f['cliff_falls']}`, "
                    f"flood=`{f['deep_flood']}`, rangoli=`{f['rangoli']}`, leash=`{f['leash']}`, spill=`{f['spill_peak']}`"
                )
        lines.append("")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Locked 100-Seed 5-World Generalization Exam (seeds 9000..9099).")
    p.add_argument("--base-seed", type=int, default=9000)
    p.add_argument("--num-seeds", type=int, default=100)
    p.add_argument("--policies", type=str, default="rule,bc,ppo", help="Comma-separated: rule,bc,ppo[,expert]")
    p.add_argument("--no-shield", action="store_true")
    p.add_argument("--bc-ckpt", type=str, default=str(ROOT / "training" / "checkpoints" / "v6_bc_multiworld.pt"))
    p.add_argument("--ppo-ckpt", type=str, default=str(ROOT / "training" / "checkpoints" / "v6_multiworld_nav_policy.pt"))
    p.add_argument("--out-dir", type=str, default=str(ROOT / "evaluation"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    requested = [x.strip().lower() for x in args.policies.split(",") if x.strip()]
    schedule = build_locked_v6_schedule(base_seed=args.base_seed, num_seeds=args.num_seeds)
    runners = load_v6_runners(requested=requested, bc_ckpt=Path(args.bc_ckpt), ppo_ckpt=Path(args.ppo_ckpt))

    print(
        f"[eval_v6_multiworld] Running locked 100-seed 5-world exam ({args.base_seed}..{args.base_seed + args.num_seeds - 1}, "
        f"{len(schedule)} unseen scenarios: 5 worlds x 8 regimes x 6 hardware faults) across {len(runners)} policies..."
    )

    results = [
        evaluate_policy_v6(
            policy_id=pid,
            display_name=name,
            act_fn=act_fn,
            reset_fn=reset_fn,
            schedule=schedule,
            safety_shield=not args.no_shield,
        )
        for pid, name, act_fn, reset_fn in runners
    ]

    report = {
        "schema_version": "6.0.0",
        "config": {
            "base_seed": args.base_seed,
            "num_seeds": args.num_seeds,
            "safety_shield": not args.no_shield,
            "worlds": list(ALL_WORLDS_V6),
            "lighting_regimes": list(ALL_LIGHTING_REGIMES_V6),
            "fault_modes": list(ALL_FAULT_MODES_V6),
        },
        "policies": results,
    }

    json_path = out_dir / "eval_v6_multiworld_report.json"
    md_path = out_dir / "EVALUATION_V6_MULTIWORLD_REPORT.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_v6_markdown(report), encoding="utf-8")
    print(f"[eval_v6_multiworld] Saved JSON report -> {json_path}")
    print(f"[eval_v6_multiworld] Saved Markdown report card -> {md_path}")


if __name__ == "__main__":
    main()
