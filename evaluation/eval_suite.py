#!/usr/bin/env python3
"""
Locked Hidden-Seed Benchmark Suite & Report Card for HydBot-4W (`seeds 5000..5059`).

Evaluates 60 unseen Indian high-rise gated society scenarios across all 3 arenas +
mixed chaos (15 seeds each, curriculum_stage=3, domain_randomization=True):
  - Seeds 5000..5014: Arena 1 — Working Service Lift & Floor 12 Corridor
  - Seeds 5015..5029: Arena 2 — Enclosed Cellar B1 & 1:10 Carved Ramp Tunnel
  - Seeds 5030..5044: Arena 3 — Gate, Barricades, Podium, Pet-Leash & Frameless Glass Lobby
  - Seeds 5045..5059: Mixed Full Indian Society Chaos

Benchmarks side-by-side on the EXACT same locked seeds:
  1. Rule-Based Baseline (`RuleBasedBaselineDriver`)
  2. BC Imitation Policy (`training/checkpoints/bc_nav_policy.pt`)
  3. PPO RL Policy (`training/checkpoints/ppo_nav_policy.zip` or `.pt`)

Exports:
  - `evaluation/eval_report.json`
  - `evaluation/EVALUATION_REPORT.md`

Usage:
  python evaluation/eval_suite.py
  python evaluation/eval_suite.py --num-seeds 60 --base-seed 5000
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

from sim_core.indian_hazards_v2 import ALL_ARENAS
from sim_core.rl_env import DeccanHeightsNavEnv, RuleBasedBaselineDriver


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


def build_locked_seed_schedule(base_seed: int = 5000, num_seeds: int = 60) -> list[tuple[int, str]]:
    """Build deterministic locked hidden-seed test matrix across all 3 arenas + mixed chaos."""
    buckets = [*ALL_ARENAS, "mixed"]
    per_bucket = num_seeds // len(buckets)
    rem = num_seeds % len(buckets)
    schedule: list[tuple[int, str]] = []
    cur_seed = base_seed
    for idx, b in enumerate(buckets):
        count = per_bucket + (1 if idx < rem else 0)
        for _ in range(count):
            schedule.append((cur_seed, b))
            cur_seed += 1
    return schedule


def load_policy_runners(
    requested: list[str],
    bc_ckpt: Path,
    ppo_zip: Path,
    ppo_pt: Path,
) -> list[tuple[str, str, Callable[[Any], list[float]], Callable[[], None]]]:
    """
    Load requested policy runners as `(policy_id, display_name, act_fn, reset_fn)`.
    All policies receive ONLY the 64-dim partial egocentric observation vector!
    """
    runners: list[tuple[str, str, Callable[[Any], list[float]], Callable[[], None]]] = []

    if "rule" in requested:
        rb = RuleBasedBaselineDriver()
        runners.append(("rule_based", "Rule-Based Baseline", rb.act, rb.reset))

    if "bc" in requested and bc_ckpt.exists():
        try:
            import torch
            from training.train_bc import load_bc_policy

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            bc_model = load_bc_policy(bc_ckpt, device=device)
            runners.append(
                (
                    "bc_imitation",
                    "BC Imitation Policy (PyTorch)",
                    lambda obs, m=bc_model, d=device: m.act(obs, device=d),
                    lambda: None,
                )
            )
        except Exception as exc:
            print(f"[eval_suite] Skipping BC policy ({bc_ckpt}): {exc}")

    if "ppo" in requested:
        if ppo_pt.exists():
            try:
                import torch
                from training.train_bc import load_bc_policy

                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                ppo_model = load_bc_policy(ppo_pt, device=device)
                runners.append(
                    (
                        "ppo_rl",
                        "PPO RL Policy (Curriculum)",
                        lambda obs, m=ppo_model, d=device: m.act(obs, device=d),
                        lambda: None,
                    )
                )
            except Exception as exc:
                print(f"[eval_suite] Skipping PPO .pt policy ({ppo_pt}): {exc}")
        elif ppo_zip.exists():
            try:
                from stable_baselines3 import PPO

                sb3_model = PPO.load(str(ppo_zip), device="cpu")
                runners.append(
                    (
                        "ppo_rl",
                        "PPO RL Policy (SB3)",
                        lambda obs, m=sb3_model: [float(x) for x in m.predict(obs, deterministic=True)[0]],
                        lambda: None,
                    )
                )
            except Exception as exc:
                print(f"[eval_suite] Skipping PPO .zip policy ({ppo_zip}): {exc}")

    return runners


def evaluate_policy(
    policy_id: str,
    display_name: str,
    act_fn: Callable[[Any], list[float]],
    reset_fn: Callable[[], None],
    schedule: list[tuple[int, str]],
    curriculum_stage: int = 3,
    safety_shield: bool = True,
) -> dict[str, Any]:
    """Run a single policy across the full locked hidden-seed suite."""
    t0 = time.perf_counter()
    env = DeccanHeightsNavEnv(
        arena="mixed",
        curriculum_stage=curriculum_stage,
        domain_randomization=True,
        seed=schedule[0][0],
        safety_shield=safety_shield,
        max_steps=650,
    )

    episodes: list[dict[str, Any]] = []
    bucket_records: dict[str, list[dict[str, Any]]] = {}

    for seed, bucket in schedule:
        obs, _ = env.reset(seed=seed, options={"arena": bucket, "curriculum_stage": curriculum_stage})
        reset_fn()
        info: dict[str, Any] = {}
        for _ in range(env.max_steps):
            act = act_fn(obs)
            obs, _, term, trunc, info = env.step(act)
            if term or trunc:
                break

        rec = {
            "seed": seed,
            "bucket": bucket,
            "actual_arena": info["arena"],
            "passed": bool(info["passed"]),
            "goal_reached": bool(info["goal_reached"]),
            "collisions": int(info["collisions"]),
            "collision_cause": str(info["collision_cause"]),
            "rangoli_violations": int(info["rangoli_violations"]),
            "leash_violations": int(info["leash_violations"]),
            "spill_risk_peak": float(info["spill_risk_peak"]),
            "trip_time_s": float(info["sim_time_s"]),
            "episode_return": float(info["episode_return"]),
            "glass_stops": int(info["glass_stops"]),
            "lift_spins": int(info["lift_spins"]),
            "shield_interventions": int(info["shield_interventions"]),
            "goal_dist_m": float(info["goal_dist_m"]),
        }
        episodes.append(rec)
        bucket_records.setdefault(bucket, []).append(rec)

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
            "total_rangoli_violations": sum(r["rangoli_violations"] for r in recs),
            "rangoli_violation_rate_pct": round(100.0 * sum(1 for r in recs if r["rangoli_violations"] > 0) / n, 2),
            "total_leash_violations": sum(r["leash_violations"] for r in recs),
            "leash_violation_rate_pct": round(100.0 * sum(1 for r in recs if r["leash_violations"] > 0) / n, 2),
            "p50_spill_risk": round(_percentile(spills, 50.0), 2),
            "p95_spill_risk": round(_percentile(spills, 95.0), 2),
            "avg_trip_time_s": round(_mean([r["trip_time_s"] for r in recs]), 2),
            "mean_return": round(_mean([r["episode_return"] for r in recs]), 2),
            "total_glass_stops": sum(r["glass_stops"] for r in recs),
            "total_lift_spins": sum(r["lift_spins"] for r in recs),
        }

    overall = _agg(episodes)
    per_bucket = {b: _agg(recs) for b, recs in bucket_records.items()}
    failed_seeds = [
        {
            "seed": r["seed"],
            "bucket": r["bucket"],
            "actual_arena": r["actual_arena"],
            "cause": r["collision_cause"],
            "goal_dist_m": r["goal_dist_m"],
            "rangoli": r["rangoli_violations"],
            "leash": r["leash_violations"],
            "spill_peak": r["spill_risk_peak"],
        }
        for r in episodes
        if not r["passed"]
    ]

    elapsed = time.perf_counter() - t0
    print(
        f"[eval_suite] {display_name:30s} | pass={overall['pass_rate_pct']:5.1f}% "
        f"| col={overall['collision_rate_pct']:4.1f}% | rangoli={overall['total_rangoli_violations']:2d} "
        f"| leash={overall['total_leash_violations']:2d} | p95_spill={overall['p95_spill_risk']:4.1f} "
        f"| avg_t={overall['avg_trip_time_s']:4.1f}s ({elapsed:.1f}s)"
    )

    return {
        "policy_id": policy_id,
        "display_name": display_name,
        "wall_time_s": round(elapsed, 2),
        "overall": overall,
        "per_arena": per_bucket,
        "failed_seeds": failed_seeds[:15],
        "episodes": episodes,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Format a clean GitHub-Flavored Markdown Evaluation Report Card."""
    cfg = report["config"]
    lines: list[str] = [
        "# DeccanHeights_Sim + HydBot-4W — Locked Hidden-Seed Evaluation Report Card",
        "",
        f"- **Locked Hidden Seeds:** `{cfg['base_seed']}..{cfg['base_seed'] + cfg['num_seeds'] - 1}` "
        f"(`{cfg['num_seeds']}` unseen Indian high-rise society scenarios)",
        f"- **Difficulty:** Curriculum Stage `{cfg['curriculum_stage']}` (Full Indian Society Micro-Hazards + Domain Randomization)",
        f"- **Hardware Safety Shield:** `{'ENABLED' if cfg['safety_shield'] else 'DISABLED'}` (STM32 `< 20 ms` 8-beam ultrasonic override)",
        "- **Observation Integrity:** 100% partial egocentric 64-dim vector (blind to frameless glass on camera radar, HDR/B1 blackout degraded, zero hidden-state cheating)",
        "",
        "## 1. Overall Side-by-Side Comparison",
        "",
        "| Policy | Pass Rate (0 Col + Goal) | Collision Rate | Rangoli Violations | Leash-Cut Violations | P95 Curry Spill Risk (target < 25) | Avg Trip Time | Mean Return |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for p in report["policies"]:
        o = p["overall"]
        lines.append(
            f"| **{p['display_name']}** | **{o['pass_rate_pct']:.1f}%** ({o['passed']}/{o['episodes']}) "
            f"| {o['collision_rate_pct']:.1f}% | {o['total_rangoli_violations']} ({o['rangoli_violation_rate_pct']:.1f}%) "
            f"| {o['total_leash_violations']} ({o['leash_violation_rate_pct']:.1f}%) "
            f"| {o['p95_spill_risk']:.1f} (P50: {o['p50_spill_risk']:.1f}) "
            f"| {o['avg_trip_time_s']:.1f} s | {o['mean_return']:+.1f} |"
        )

    if report.get("missing_policies"):
        lines.append("")
        lines.append(
            f"> **Note:** Checkpoints not yet trained during this run: `{', '.join(report['missing_policies'])}`. "
            "Run `training/record_teleop.py --auto-expert`, `training/train_bc.py`, and `training/train_nav_ppo.py` to populate all rows."
        )

    lines.extend(["", "## 2. Per-Arena Breakdown", ""])
    arena_labels = {
        "arena_1_lift_f12": "Arena 1: Working Service Lift & Floor 12 Corridor",
        "arena_2_basement_ramp": "Arena 2: Cellar B1 (Open Boot, Cat Dart, Blackout) & 1:10 Ramp",
        "arena_3_gate_podium_lobby": "Arena 3: Gate Barricades, Pet-Leash Podium & Frameless Glass Lobby",
        "mixed": "Mixed Chaos Indian Society Episodes",
    }

    for bucket, title in arena_labels.items():
        lines.extend(
            [
                f"### {title}",
                "",
                "| Policy | Pass Rate | Collision Rate | Rangoli Viol. | Leash Viol. | P95 Spill | Avg Time |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for p in report["policies"]:
            b = p["per_arena"].get(bucket)
            if not b:
                continue
            lines.append(
                f"| {p['display_name']} | {b['pass_rate_pct']:.1f}% ({b['passed']}/{b['episodes']}) "
                f"| {b['collision_rate_pct']:.1f}% | {b['total_rangoli_violations']} "
                f"| {b['total_leash_violations']} | {b['p95_spill_risk']:.1f} | {b['avg_trip_time_s']:.1f} s |"
            )
        lines.append("")

    lines.extend(["## 3. Sample Failure Diagnostics (Top Unpassed Hidden Seeds)", ""])
    for p in report["policies"]:
        fails = p["failed_seeds"][:5]
        lines.append(f"### {p['display_name']}")
        if not fails:
            lines.append("- Zero failed seeds across the entire locked evaluation suite!")
        else:
            for f in fails:
                lines.append(
                    f"- Seed `{f['seed']}` (`{f['actual_arena']}`): cause=`{f['cause']}`, "
                    f"rem_goal=`{f['goal_dist_m']}m`, rangoli=`{f['rangoli']}`, leash=`{f['leash']}`, spill=`{f['spill_peak']}`"
                )
        lines.append("")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run HydBot-4W Locked Hidden-Seed Evaluation Suite.")
    p.add_argument("--base-seed", type=int, default=5000, help="Starting hidden seed (default 5000).")
    p.add_argument("--num-seeds", type=int, default=60, help="Total hidden seeds (default 60 = 5000..5059).")
    p.add_argument("--curriculum-stage", type=int, default=3, choices=[1, 2, 3])
    p.add_argument("--policies", type=str, default="rule,bc,ppo", help="Comma-separated policies to benchmark.")
    p.add_argument("--no-shield", action="store_true", help="Disable ultrasonic hard-safety shield.")
    p.add_argument("--bc-ckpt", type=str, default=str(ROOT / "training" / "checkpoints" / "bc_nav_policy.pt"))
    p.add_argument("--ppo-zip", type=str, default=str(ROOT / "training" / "checkpoints" / "ppo_nav_policy.zip"))
    p.add_argument("--ppo-pt", type=str, default=str(ROOT / "training" / "checkpoints" / "ppo_nav_policy.pt"))
    p.add_argument("--out-dir", type=str, default=str(ROOT / "evaluation"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    requested = [x.strip().lower() for x in args.policies.split(",") if x.strip()]
    schedule = build_locked_seed_schedule(base_seed=args.base_seed, num_seeds=args.num_seeds)
    runners = load_policy_runners(
        requested=requested,
        bc_ckpt=Path(args.bc_ckpt),
        ppo_zip=Path(args.ppo_zip),
        ppo_pt=Path(args.ppo_pt),
    )

    loaded_ids = {r[0] for r in runners}
    missing = []
    if "bc" in requested and "bc_imitation" not in loaded_ids:
        missing.append("bc_nav_policy.pt")
    if "ppo" in requested and "ppo_rl" not in loaded_ids:
        missing.append("ppo_nav_policy.pt/.zip")

    print(
        f"[eval_suite] Running locked hidden-seed suite ({args.base_seed}..{args.base_seed + args.num_seeds - 1}, "
        f"{len(schedule)} scenarios) across {len(runners)} policies..."
    )

    policy_results = [
        evaluate_policy(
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
        "config": {
            "base_seed": args.base_seed,
            "num_seeds": args.num_seeds,
            "curriculum_stage": args.curriculum_stage,
            "safety_shield": not args.no_shield,
            "arenas": [*ALL_ARENAS, "mixed"],
        },
        "missing_policies": missing,
        "policies": policy_results,
    }

    json_path = out_dir / "eval_report.json"
    md_path = out_dir / "EVALUATION_REPORT.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    print(f"[eval_suite] Saved JSON report -> {json_path}")
    print(f"[eval_suite] Saved Markdown report card -> {md_path}")


if __name__ == "__main__":
    main()
