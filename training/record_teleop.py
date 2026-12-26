#!/usr/bin/env python3
"""
Interactive Keyboard Teleoperation & Auto-Expert Demonstration Recorder
for HydBot-4W (`DeccanHeightsNavEnv`).

Modes:
  1. Auto-Expert Batch Recorder (fast, clean demonstrations for Behavior Cloning):
       python training/record_teleop.py --auto-expert --episodes 120
  2. Interactive Keyboard Teleop (drive HydBot-4W live with WASD + Space brake):
       python training/record_teleop.py --arena arena_1_lift_f12 --curriculum 2

Saves compressed `training/demos/expert_demos.npz` containing:
  - obs:         float32 [N, 64]
  - actions:     float32 [N, 2]
  - rewards:     float32 [N]
  - dones:       bool    [N]
  - episode_ids: int32   [N]
Plus companion metadata `training/demos/expert_demos_meta.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover
    raise SystemExit("numpy is required for record_teleop.py (pip install numpy)") from exc

from sim_core.indian_hazards_v2 import ALL_ARENAS
from sim_core.rl_env import DeccanHeightsNavEnv, SmoothExpertDriver


def _poll_key_windows() -> str | None:
    """Non-blocking single-key read on Windows via msvcrt."""
    try:
        import msvcrt

        if msvcrt.kbhit():
            ch = msvcrt.getch()
            if ch in (b"\x00", b"\xe0"):
                msvcrt.getch()
                return None
            return ch.decode("utf-8", errors="ignore").lower()
    except Exception:
        return None
    return None


def _poll_key_posix() -> str | None:
    """Non-blocking single-key read on POSIX terminals."""
    try:
        import select

        if select.select([sys.stdin], [], [], 0.0)[0]:
            return sys.stdin.read(1).lower()
    except Exception:
        return None
    return None


def record_auto_expert(
    num_episodes: int,
    arena: str,
    curriculum_stage: int,
    seed: int,
    max_steps: int,
    filter_clean: bool,
    domain_randomization: bool,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Collect clean multi-arena expert demonstrations using `SmoothExpertDriver`."""
    env = DeccanHeightsNavEnv(
        arena=arena,
        curriculum_stage=curriculum_stage,
        domain_randomization=domain_randomization,
        seed=seed,
        safety_shield=True,
        max_steps=max_steps,
    )
    driver = SmoothExpertDriver()

    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    rew_list: list[float] = []
    done_list: list[bool] = []
    ep_id_list: list[int] = []

    kept_episodes = 0
    attempted = 0
    max_attempts = max(num_episodes * 3, num_episodes + 30)
    arena_counts: dict[str, int] = {a: 0 for a in ALL_ARENAS}
    spill_peaks: list[float] = []
    t0 = time.perf_counter()

    while kept_episodes < num_episodes and attempted < max_attempts:
        ep_seed = seed + attempted * 17
        # Balance across all 3 arenas when arena == "mixed"
        chosen_arena = ALL_ARENAS[attempted % len(ALL_ARENAS)] if arena == "mixed" else arena
        # Mix curriculum stages (2 & 3) so demos cover calm precision + full chaos
        ep_stage = curriculum_stage if curriculum_stage < 3 else (2 if (attempted % 3 == 0) else 3)

        obs, _ = env.reset(seed=ep_seed, options={"arena": chosen_arena, "curriculum_stage": ep_stage})
        driver.reset()

        ep_obs: list[np.ndarray] = []
        ep_act: list[np.ndarray] = []
        ep_rew: list[float] = []
        ep_done: list[bool] = []
        info: dict[str, Any] = {}

        for _ in range(max_steps):
            act = np.asarray(driver.act(obs), dtype=np.float32)
            next_obs, reward, term, trunc, info = env.step(act)
            done = bool(term or trunc)
            ep_obs.append(np.asarray(obs, dtype=np.float32))
            ep_act.append(act)
            ep_rew.append(float(reward))
            ep_done.append(done)
            obs = next_obs
            if done:
                break

        attempted += 1
        is_clean = (
            info.get("collisions", 1) == 0
            and info.get("rangoli_violations", 1) == 0
            and info.get("leash_violations", 1) == 0
            and (info.get("goal_reached", False) or info.get("episode_return", -999.0) > 25.0)
        )
        if filter_clean and not is_clean:
            continue

        for i in range(len(ep_obs)):
            obs_list.append(ep_obs[i])
            act_list.append(ep_act[i])
            rew_list.append(ep_rew[i])
            done_list.append(ep_done[i])
            ep_id_list.append(kept_episodes)

        kept_episodes += 1
        arena_counts[chosen_arena] = arena_counts.get(chosen_arena, 0) + 1
        spill_peaks.append(float(info.get("spill_risk_peak", 0.0)))

        if kept_episodes % 20 == 0 or kept_episodes == num_episodes:
            print(
                f"  [auto-expert] kept {kept_episodes}/{num_episodes} clean eps "
                f"(attempted={attempted}, frames={len(obs_list)})"
            )

    if not obs_list:
        raise RuntimeError("No demonstration frames recorded! Try passing --keep-all.")

    elapsed = time.perf_counter() - t0
    arrays = {
        "obs": np.stack(obs_list, axis=0).astype(np.float32),
        "actions": np.stack(act_list, axis=0).astype(np.float32),
        "rewards": np.asarray(rew_list, dtype=np.float32),
        "dones": np.asarray(done_list, dtype=np.bool_),
        "episode_ids": np.asarray(ep_id_list, dtype=np.int32),
    }
    meta = {
        "mode": "auto_expert",
        "episodes_kept": kept_episodes,
        "episodes_attempted": attempted,
        "clean_acceptance_rate_pct": round(100.0 * kept_episodes / max(1, attempted), 2),
        "total_frames": int(arrays["obs"].shape[0]),
        "obs_dim": int(arrays["obs"].shape[1]),
        "act_dim": int(arrays["actions"].shape[1]),
        "arena_counts": arena_counts,
        "curriculum_stage": curriculum_stage,
        "domain_randomization": domain_randomization,
        "mean_spill_risk_peak": round(float(np.mean(spill_peaks)), 2) if spill_peaks else 0.0,
        "p95_spill_risk_peak": round(float(np.percentile(spill_peaks, 95)), 2) if spill_peaks else 0.0,
        "wall_time_s": round(elapsed, 2),
    }
    return (arrays, meta)


def record_interactive_teleop(
    num_episodes: int,
    arena: str,
    curriculum_stage: int,
    seed: int,
    max_steps: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Interactive WASD keyboard teleoperation recorder for HydBot-4W."""
    env = DeccanHeightsNavEnv(
        arena=arena,
        curriculum_stage=curriculum_stage,
        domain_randomization=False,
        seed=seed,
        safety_shield=True,
        max_steps=max_steps,
        render_mode="ansi",
    )

    print("\n=== HydBot-4W Interactive Teleop Recorder ===")
    print("Controls: [W] Forward | [S] Bidirectional Reverse | [A] Left | [D] Right")
    print("          [Space] Calm Stop | [N] Next Episode | [Q] Save & Quit\n")

    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    rew_list: list[float] = []
    done_list: list[bool] = []
    ep_id_list: list[int] = []

    is_windows = os.name == "nt"
    poll_fn = _poll_key_windows if is_windows else _poll_key_posix

    quit_all = False
    recorded_eps = 0
    for ep in range(num_episodes):
        if quit_all:
            break
        obs, info = env.reset(seed=seed + ep)
        cmd_v, cmd_w = 0.0, 0.0
        print(f"\n--- Episode {ep + 1}/{num_episodes} | Arena: {info['arena']} ---")
        for step in range(max_steps):
            key = poll_fn()
            if key == "w":
                cmd_v = min(1.0, cmd_v + 0.25)
            elif key == "s":
                cmd_v = max(-1.0, cmd_v - 0.25)
            elif key == "a":
                cmd_w = min(1.0, cmd_w + 0.30)
            elif key == "d":
                cmd_w = max(-1.0, cmd_w - 0.30)
            elif key == " ":
                cmd_v, cmd_w = 0.0, 0.0
            elif key == "n":
                break
            elif key == "q":
                quit_all = True
                break
            else:
                cmd_w *= 0.80  # Gentle auto-center steering

            act = np.asarray([cmd_v, cmd_w], dtype=np.float32)
            next_obs, reward, term, trunc, info = env.step(act)
            done = bool(term or trunc)
            obs_list.append(np.asarray(obs, dtype=np.float32))
            act_list.append(act)
            rew_list.append(float(reward))
            done_list.append(done)
            ep_id_list.append(recorded_eps)
            obs = next_obs

            if step % 5 == 0 or done:
                hud = env.render() or ""
                print(f"\r{hud}  cmd=({cmd_v:+.2f},{cmd_w:+.2f})", end="", flush=True)
            if done:
                print(f"\nEpisode ended: passed={info['passed']} cause={info['collision_cause']}")
                break
            time.sleep(0.08)
        recorded_eps += 1

    if not obs_list:
        raise SystemExit("No teleop frames recorded.")

    arrays = {
        "obs": np.stack(obs_list, axis=0).astype(np.float32),
        "actions": np.stack(act_list, axis=0).astype(np.float32),
        "rewards": np.asarray(rew_list, dtype=np.float32),
        "dones": np.asarray(done_list, dtype=np.bool_),
        "episode_ids": np.asarray(ep_id_list, dtype=np.int32),
    }
    meta = {
        "mode": "interactive_teleop",
        "episodes_kept": recorded_eps,
        "total_frames": int(arrays["obs"].shape[0]),
        "obs_dim": int(arrays["obs"].shape[1]),
        "act_dim": int(arrays["actions"].shape[1]),
    }
    return (arrays, meta)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Record HydBot-4W teleop or auto-expert demonstrations.")
    p.add_argument("--auto-expert", action="store_true", help="Automatically record smooth expert demos.")
    p.add_argument("--episodes", type=int, default=120, help="Number of episodes to collect.")
    p.add_argument(
        "--arena",
        type=str,
        default="mixed",
        choices=["mixed", *ALL_ARENAS],
        help="Arena selection for recording.",
    )
    p.add_argument("--curriculum", type=int, default=3, choices=[1, 2, 3], help="Hazard difficulty stage.")
    p.add_argument("--seed", type=int, default=100, help="Base random seed (keep separate from eval seeds 5000+!).")
    p.add_argument("--max-steps", type=int, default=650, help="Max steps per episode.")
    p.add_argument("--keep-all", action="store_true", help="Keep imperfect episodes too (disable clean filtering).")
    p.add_argument("--no-dr", action="store_true", help="Disable domain randomization while recording.")
    p.add_argument(
        "--out",
        type=str,
        default=str(ROOT / "training" / "demos" / "expert_demos.npz"),
        help="Output .npz file path.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.auto_expert:
        print(
            f"[record_teleop] Generating {args.episodes} auto-expert episodes "
            f"(arena={args.arena}, curriculum={args.curriculum}, DR={not args.no_dr})..."
        )
        arrays, meta = record_auto_expert(
            num_episodes=args.episodes,
            arena=args.arena,
            curriculum_stage=args.curriculum,
            seed=args.seed,
            max_steps=args.max_steps,
            filter_clean=not args.keep_all,
            domain_randomization=not args.no_dr,
        )
    else:
        arrays, meta = record_interactive_teleop(
            num_episodes=args.episodes,
            arena=args.arena,
            curriculum_stage=args.curriculum,
            seed=args.seed,
            max_steps=args.max_steps,
        )

    np.savez_compressed(out_path, **arrays)
    meta_path = out_path.with_name(out_path.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[record_teleop] Saved {meta['total_frames']} frames ({meta['episodes_kept']} episodes) -> {out_path}")
    print(f"[record_teleop] Metadata -> {meta_path}")


if __name__ == "__main__":
    main()
