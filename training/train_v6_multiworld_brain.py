#!/usr/bin/env python3
"""
v6 Multi-World Generalization Driving Brain Trainer (BC + DAgger + GPU PPO + ONNX)
for HydBot-4W across ALL 5 Indian Society World Archetypes, ALL 8 Weather/Lighting
Regimes, and ALL 6 Hardware Fault Profiles on NVIDIA RTX 3050 CUDA.

Pipeline:
  Step 1: Collects 300 clean multi-world expert episodes (60 per society archetype,
          cycling across all 8 lighting regimes & all 6 hardware faults, strictly
          training seeds 1000..1999) -> `training/demos/v6_multiworld_demos.npz`.
  Step 2: Trains `HydBotV6MultiWorldNet` (`224 -> 256 -> 256 -> 128 -> 3`,
          LayerNorm + SiLU + SmoothL1/Huber loss) for 35 epochs on CUDA
          -> `training/checkpoints/v6_bc_multiworld.pt`.
  Step 3: Runs 2 rounds of Multi-World DAgger Hard-Seed Distillation on strictly
          training seeds (`2000..3999`), replaying learner rollouts & any failed
          world/fault episodes with exact `V6MultiWorldExpert` corrections.
  Step 4: Runs 150,000-step GPU PPO Fine-Tuning (Critic Warmup + KL-anchored trust
          region + held-out validation selection on seeds `7000..7049`, strictly
          disjoint from locked exam seeds `9000..9099`!)
          -> `training/checkpoints/v6_multiworld_nav_policy.pt` &
          `training/checkpoints/v6_training_metrics.json`.
  Step 5: Exports and verifies Jetson ONNX (`[batch, 224] -> [batch, 3]`)
          -> `exports/jetson_models/nav_policy_v6_multiworld.onnx` (`onnx.checker` PASSED!).

Usage:
  .venv_gpu\\Scripts\\python.exe training/train_v6_multiworld_brain.py --device cuda --timesteps 150000 --dagger-rounds 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
from torch.utils.data import DataLoader, TensorDataset

from sim_core.rl_env_v6 import (
    ACT_DIM,
    ALL_FAULT_MODES_V6,
    ALL_LIGHTING_REGIMES_V6,
    ALL_WORLDS_V6,
    FRAME_DIM,
    FRAME_STACK,
    OBS_DIM,
    MultiWorldIndianSocietyEnv,
    V6MultiWorldExpert,
)


# ---------------------------------------------------------------------------
# HydBotV6MultiWorldNet (224 -> 256 -> 256 -> 128 -> 3, LayerNorm + SiLU)
# ---------------------------------------------------------------------------


class HydBotV6MultiWorldNet(nn.Module):
    """
    4-Frame Temporal Memory Multi-World Continuous Control & Social Chime Policy.
    Input:  [B, 224] float32 normalized [-1, 1] (`56 x 4` egocentric stack)
    Output: [B, 3]   float32 in [-1, 1] (`[cmd_v_norm, cmd_omega_norm, voice_chime_trigger]`)
    """

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, act_dim),
            nn.Tanh(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    @torch.no_grad()
    def act(self, obs_vec: Any, device: torch.device | str = "cpu") -> list[float]:
        t = torch.as_tensor(obs_vec, dtype=torch.float32, device=device)
        if t.ndim == 1:
            t = t.unsqueeze(0)
        out = self.forward(t)[0].detach().cpu().numpy()
        return [float(out[0]), float(out[1]), float(out[2])]


class HydBotV6ActorCritic(nn.Module):
    """GPU PPO Actor-Critic wrapping `HydBotV6MultiWorldNet`."""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM):
        super().__init__()
        self.actor = HydBotV6MultiWorldNet(obs_dim=obs_dim, act_dim=act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -2.25))
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(
        self, obs: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor(obs)
        std = torch.exp(torch.clamp(self.log_std, -3.2, -0.5)).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = torch.clamp(dist.sample(), -1.0, 1.0)
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        value = self.get_value(obs)
        return (action, log_prob, entropy, value, mean)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        print("[train_v6] Warning: CUDA unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device_arg)


def load_v6_policy(checkpoint_path: str | Path, device: str | torch.device = "cpu") -> HydBotV6MultiWorldNet:
    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    model = HydBotV6MultiWorldNet(
        obs_dim=int(ckpt.get("obs_dim", OBS_DIM)),
        act_dim=int(ckpt.get("act_dim", ACT_DIM)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Step 1: Collect 300 Clean Multi-World Expert Episodes (60 per World Archetype)
# ---------------------------------------------------------------------------


def collect_v6_expert_demos(
    target_per_world: int,
    out_npz: Path,
    base_seed: int = 1000,
) -> dict[str, Any]:
    """Collect exactly `target_per_world` clean episodes per society archetype (300 total!)."""
    t0 = time.perf_counter()
    env = MultiWorldIndianSocietyEnv(
        world="all", lighting_regime="random", fault_mode="random",
        domain_randomization=True, seed=base_seed, max_steps=750,
    )
    expert = V6MultiWorldExpert()

    obs_chunks: list[np.ndarray] = []
    act_chunks: list[np.ndarray] = []
    ep_id_chunks: list[np.ndarray] = []
    world_counts: dict[str, int] = {w: 0 for w in ALL_WORLDS_V6}
    fault_counts: dict[str, int] = {f: 0 for f in ALL_FAULT_MODES_V6}

    total_target = target_per_world * len(ALL_WORLDS_V6)
    collected = 0
    attempt = 0

    print(
        f"[Step 1/5] Collecting {total_target} clean multi-world demos "
        f"({target_per_world}/world x 5 worlds x 8 regimes x 6 hardware faults)..."
    )

    for w_idx, wname in enumerate(ALL_WORLDS_V6):
        w_attempt = 0
        max_w_attempts = int(target_per_world * 1.8) + 20
        while world_counts[wname] < target_per_world and w_attempt < max_w_attempts:
            reg = ALL_LIGHTING_REGIMES_V6[(w_attempt + w_idx) % len(ALL_LIGHTING_REGIMES_V6)]
            flt = ALL_FAULT_MODES_V6[w_attempt % len(ALL_FAULT_MODES_V6)]
            ep_seed = base_seed + w_idx * 200 + w_attempt
            w_attempt += 1
            attempt += 1

            obs, _ = env.reset(
                seed=ep_seed,
                options={"world": wname, "lighting_regime": reg, "fault_mode": flt},
            )
            expert.reset()
            ep_obs: list[np.ndarray] = []
            ep_act: list[list[float]] = []
            info: dict[str, Any] = {}

            for _ in range(env.max_steps):
                act = expert.act(obs)
                ep_obs.append(obs.copy())
                ep_act.append(act)
                obs, _, term, trunc, info = env.step(act)
                if term or trunc:
                    break

            is_clean = (
                info.get("passed", False)
                and info.get("cliff_falls", 0) == 0
                and info.get("deep_flood_entries", 0) == 0
                and info.get("rangoli_violations", 0) == 0
                and info.get("leash_violations", 0) == 0
                and info.get("guard_stop_violated", 0) == 0
                and info.get("spill_risk_peak", 100.0) <= 23.5
            )
            if not is_clean:
                continue

            arr_o = np.asarray(ep_obs, dtype=np.float32)
            arr_a = np.asarray(ep_act, dtype=np.float32)
            obs_chunks.append(arr_o)
            act_chunks.append(arr_a)
            ep_id_chunks.append(np.full(len(arr_o), collected, dtype=np.int32))
            world_counts[wname] += 1
            fault_counts[flt] += 1
            collected += 1

        print(
            f"  {wname:26s}: {world_counts[wname]:2d}/{target_per_world} clean demos "
            f"({w_attempt} attempts, elapsed={time.perf_counter()-t0:.1f}s)"
        )

    all_obs = np.concatenate(obs_chunks, axis=0)
    all_act = np.concatenate(act_chunks, axis=0)
    all_ep = np.concatenate(ep_id_chunks, axis=0)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, obs=all_obs, actions=all_act, episode_ids=all_ep)
    elapsed = time.perf_counter() - t0
    print(f"[Step 1/5] Saved {collected} episodes ({len(all_obs)} frames, shape={all_obs.shape}) -> {out_npz} ({elapsed:.1f}s)")
    return {
        "episodes": collected,
        "attempts": attempt,
        "frames": int(len(all_obs)),
        "world_counts": world_counts,
        "fault_counts": fault_counts,
        "wall_time_s": round(elapsed, 2),
        "path": str(out_npz),
    }


# ---------------------------------------------------------------------------
# Step 2: GPU Behavior Cloning (Smooth L1 / Huber Loss)
# ---------------------------------------------------------------------------


def train_supervised_v6(
    obs: np.ndarray,
    actions: np.ndarray,
    episode_ids: np.ndarray,
    device: torch.device,
    epochs: int = 35,
    batch_size: int = 512,
    lr: float = 1.5e-3,
    obs_noise_std: float = 0.010,
    init_model: HydBotV6MultiWorldNet | None = None,
    seed: int = 42,
    tag: str = "BC",
) -> tuple[HydBotV6MultiWorldNet, dict[str, Any]]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    unique_eps = np.unique(episode_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_eps)
    n_val = max(1, int(round(len(unique_eps) * 0.12))) if len(unique_eps) > 1 else 0
    val_set = set(unique_eps[:n_val].tolist())
    val_mask = np.isin(episode_ids, list(val_set)) if n_val > 0 else np.zeros(len(obs), dtype=bool)
    train_mask = ~val_mask

    tr_x, tr_y = obs[train_mask], np.clip(actions[train_mask], -0.999, 0.999)
    va_x, va_y = obs[val_mask], np.clip(actions[val_mask], -0.999, 0.999)

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(tr_x), torch.from_numpy(tr_y)), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(va_x), torch.from_numpy(va_y)), batch_size=1024, shuffle=False)

    model = init_model.to(device) if init_model is not None else HydBotV6MultiWorldNet(OBS_DIM, ACT_DIM).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)
    criterion = nn.SmoothL1Loss(beta=0.10)

    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    last_train = 0.0
    last_mae = 0.0

    for ep in range(1, epochs + 1):
        model.train()
        tr_sum, tr_n = 0.0, 0
        for bx, by in tr_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            if obs_noise_std > 0.0:
                bx = torch.clamp(bx + torch.randn_like(bx) * obs_noise_std, -1.0, 1.0)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(bx), by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_sum += float(loss.item()) * len(bx)
            tr_n += len(bx)
        scheduler.step()
        last_train = tr_sum / max(1, tr_n)

        model.eval()
        va_sum, va_mae_sum, va_n = 0.0, 0.0, 0
        with torch.no_grad():
            for bx, by in va_loader:
                bx = bx.to(device, non_blocking=True)
                by = by.to(device, non_blocking=True)
                pred = model(bx)
                va_sum += float(criterion(pred, by).item()) * len(bx)
                va_mae_sum += float(torch.abs(pred - by).mean().item()) * len(bx)
                va_n += len(bx)
        val_loss = va_sum / max(1, va_n)
        last_mae = va_mae_sum / max(1, va_n)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"  [{tag}] epoch {ep:2d}/{epochs} | train_huber={last_train:.5f} | val_huber={val_loss:.5f} | val_mae={last_mae:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return (
        model,
        {
            "epochs": epochs,
            "train_frames": int(len(tr_x)),
            "val_frames": int(len(va_x)),
            "best_val_huber": round(best_val, 6),
            "final_train_huber": round(last_train, 6),
            "final_val_mae": round(last_mae, 5),
            "wall_time_s": round(time.perf_counter() - t0, 2),
        },
    )


# ---------------------------------------------------------------------------
# Held-Out Validation Helper (Strictly Seeds 7000..7049 — NEVER touches 9000..9099!)
# ---------------------------------------------------------------------------


def evaluate_v6_validation(
    model: HydBotV6MultiWorldNet,
    device: torch.device,
    val_base_seed: int = 7000,
    n_val: int = 50,
) -> dict[str, Any]:
    """Deterministic multi-world validation across all 5 worlds x 8 regimes x 6 faults."""
    model.eval()
    env = MultiWorldIndianSocietyEnv(
        world="all", lighting_regime="random", fault_mode="random",
        domain_randomization=True, seed=val_base_seed, max_steps=750,
    )
    passes = 0
    cols = 0
    cliffs = 0
    floods = 0
    rangs = 0
    leashes = 0
    guard_viols = 0
    chimes = 0
    lift_waits = 0
    guard_obeys = 0
    spills: list[float] = []
    rets: list[float] = []
    per_world_pass: dict[str, int] = {w: 0 for w in ALL_WORLDS_V6}
    per_world_n: dict[str, int] = {w: 0 for w in ALL_WORLDS_V6}

    for i in range(n_val):
        w = ALL_WORLDS_V6[i % len(ALL_WORLDS_V6)]
        reg = ALL_LIGHTING_REGIMES_V6[(i + i // 5) % len(ALL_LIGHTING_REGIMES_V6)]
        flt = ALL_FAULT_MODES_V6[i % len(ALL_FAULT_MODES_V6)]
        obs, _ = env.reset(
            seed=val_base_seed + i,
            options={"world": w, "lighting_regime": reg, "fault_mode": flt},
        )
        info: dict[str, Any] = {}
        for _ in range(env.max_steps):
            act = model.act(obs, device=device)
            obs, _, term, trunc, info = env.step(act)
            if term or trunc:
                break
        per_world_n[w] += 1
        if info.get("passed", False):
            passes += 1
            per_world_pass[w] += 1
        cols += int(info.get("collisions", 0))
        cliffs += int(info.get("cliff_falls", 0))
        floods += int(info.get("deep_flood_entries", 0))
        rangs += int(info.get("rangoli_violations", 0))
        leashes += int(info.get("leash_violations", 0))
        guard_viols += int(info.get("guard_stop_violated", 0))
        chimes += int(info.get("chatting_crowd_chime_passes", 0))
        lift_waits += int(info.get("lift_full_waits", 0))
        guard_obeys += int(info.get("guard_stop_obeyed", 0))
        spills.append(float(info.get("spill_risk_peak", 0.0)))
        rets.append(float(info.get("episode_return", 0.0)))

    pass_pct = 100.0 * passes / max(1, n_val)
    p95_spill = float(np.percentile(spills, 95)) if spills else 0.0
    mean_ret = float(np.mean(rets)) if rets else 0.0
    score = (
        3.0 * pass_pct
        + 0.35 * mean_ret
        - 50.0 * cliffs
        - 50.0 * floods
        - 25.0 * leashes
        - 15.0 * rangs
        - 20.0 * guard_viols
        - 2.0 * max(0.0, p95_spill - 22.0)
    )
    return {
        "n_val": n_val,
        "pass_rate_pct": round(pass_pct, 2),
        "per_world_pass": {w: f"{per_world_pass[w]}/{per_world_n[w]}" for w in ALL_WORLDS_V6},
        "collisions": cols,
        "cliff_falls": cliffs,
        "deep_flood_entries": floods,
        "rangoli_violations": rangs,
        "leash_violations": leashes,
        "guard_stop_violated": guard_viols,
        "chatting_crowd_chime_passes": chimes,
        "lift_full_waits": lift_waits,
        "guard_stop_obeyed": guard_obeys,
        "p95_spill": round(p95_spill, 2),
        "mean_return": round(mean_ret, 2),
        "selection_score": round(score, 2),
    }


# ---------------------------------------------------------------------------
# Step 3: Multi-World DAgger Hard-Seed Distillation
# ---------------------------------------------------------------------------


def run_multiworld_dagger(
    model: HydBotV6MultiWorldNet,
    base_obs: np.ndarray,
    base_act: np.ndarray,
    base_ep_ids: np.ndarray,
    device: torch.device,
    rounds: int = 2,
    episodes_per_round: int = 120,
    retrain_epochs: int = 22,
) -> tuple[HydBotV6MultiWorldNet, list[dict[str, Any]]]:
    """
    Multi-World DAgger on strictly training seeds (2000..3999):
    Rolls out learner across all 5 worlds x 6 hardware faults x 8 lighting regimes,
    queries `V6MultiWorldExpert` for corrective labels on every visited state
    (2x oversampling failed / hard fault episodes!), and retrains on CUDA.
    """
    env = MultiWorldIndianSocietyEnv(
        world="all", lighting_regime="random", fault_mode="random",
        domain_randomization=True, seed=2000, max_steps=750,
    )
    expert = V6MultiWorldExpert()

    agg_obs = [base_obs]
    agg_act = [base_act]
    agg_ep = [base_ep_ids]
    next_ep = int(base_ep_ids.max()) + 1
    round_logs: list[dict[str, Any]] = []

    best_val = evaluate_v6_validation(model, device=device)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for r_idx in range(1, rounds + 1):
        t0 = time.perf_counter()
        print(f"\n[Step 3/5] === Multi-World DAgger Round {r_idx}/{rounds} ({episodes_per_round} training rollouts) ===")
        model.eval()
        new_obs: list[np.ndarray] = []
        new_act: list[np.ndarray] = []
        new_ep: list[np.ndarray] = []

        passes = 0
        hard_eps = 0
        seed_offset = 2000 + r_idx * 500
        beta = 0.10 if r_idx == 1 else 0.0

        for i in range(episodes_per_round):
            w = ALL_WORLDS_V6[i % len(ALL_WORLDS_V6)]
            reg = ALL_LIGHTING_REGIMES_V6[(i + i // 5) % len(ALL_LIGHTING_REGIMES_V6)]
            flt = ALL_FAULT_MODES_V6[i % len(ALL_FAULT_MODES_V6)]
            obs, _ = env.reset(
                seed=seed_offset + i,
                options={"world": w, "lighting_regime": reg, "fault_mode": flt},
            )
            expert.reset()

            ep_obs: list[np.ndarray] = []
            ep_exp: list[list[float]] = []
            info: dict[str, Any] = {}

            for _ in range(env.max_steps):
                exp_a = expert.act(obs)
                lrn_a = model.act(obs, device=device)
                ep_obs.append(obs.copy())
                ep_exp.append(exp_a)
                exec_a = exp_a if (beta > 0.0 and (i % 8 == 0)) else lrn_a
                obs, _, term, trunc, info = env.step(exec_a)
                if term or trunc:
                    break

            passed = bool(info.get("passed", False))
            has_issue = (
                (not passed)
                or info.get("cliff_falls", 0) > 0
                or info.get("deep_flood_entries", 0) > 0
                or info.get("rangoli_violations", 0) > 0
                or info.get("leash_violations", 0) > 0
                or info.get("guard_stop_violated", 0) > 0
                or info.get("spill_risk_peak", 0.0) > 21.5
            )
            if passed:
                passes += 1

            if has_issue:
                hard_eps += 1
                arr_o = np.asarray(ep_obs, dtype=np.float32)
                arr_a = np.asarray(ep_exp, dtype=np.float32)
                for _dup in range(2):
                    new_obs.append(arr_o)
                    new_act.append(arr_a)
                    new_ep.append(np.full(len(arr_o), next_ep, dtype=np.int32))
                    next_ep += 1
            elif i % 2 == 0:
                arr_o = np.asarray(ep_obs, dtype=np.float32)
                arr_a = np.asarray(ep_exp, dtype=np.float32)
                new_obs.append(arr_o)
                new_act.append(arr_a)
                new_ep.append(np.full(len(arr_o), next_ep, dtype=np.int32))
                next_ep += 1

        if new_obs:
            agg_obs.extend(new_obs)
            agg_act.extend(new_act)
            agg_ep.extend(new_ep)

        full_obs = np.concatenate(agg_obs, axis=0)
        full_act = np.concatenate(agg_act, axis=0)
        full_ep = np.concatenate(agg_ep, axis=0)
        print(
            f"  [DAgger R{r_idx}] rollout_pass={100.0*passes/episodes_per_round:.1f}% | "
            f"hard_eps_mined={hard_eps} | total_frames={len(full_obs)}"
        )

        model, train_info = train_supervised_v6(
            obs=full_obs,
            actions=full_act,
            episode_ids=full_ep,
            device=device,
            epochs=retrain_epochs,
            batch_size=512,
            lr=8.0e-4,
            obs_noise_std=0.008,
            init_model=model,
            seed=100 + r_idx,
            tag=f"DAgger-R{r_idx}",
        )
        val_info = evaluate_v6_validation(model, device=device)
        improved = val_info["selection_score"] >= best_val["selection_score"]
        if improved:
            best_val = val_info
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"  [DAgger R{r_idx} VAL] pass={val_info['pass_rate_pct']:.1f}% | col={val_info['collisions']} "
            f"| cliff={val_info['cliff_falls']} | flood={val_info['deep_flood_entries']} "
            f"| rang={val_info['rangoli_violations']} | leash={val_info['leash_violations']} "
            f"| p95_spill={val_info['p95_spill']:.1f} | per_world={val_info['per_world_pass']} "
            f"({'BEST' if improved else 'kept'})"
        )
        round_logs.append(
            {
                "round": r_idx,
                "rollout_pass_pct": round(100.0 * passes / max(1, episodes_per_round), 2),
                "hard_episodes_mined": hard_eps,
                "total_frames": int(len(full_obs)),
                "train_info": train_info,
                "val_info": val_info,
                "wall_time_s": round(time.perf_counter() - t0, 2),
            }
        )

    model.load_state_dict(best_state)
    model.eval()
    return (model, round_logs)


# ---------------------------------------------------------------------------
# Step 4: 150,000-Step GPU PPO Fine-Tuning (KL-Anchored + Best Val Retained)
# ---------------------------------------------------------------------------


def run_gpu_ppo_v6(
    init_actor: HydBotV6MultiWorldNet,
    device: torch.device,
    total_timesteps: int = 150000,
    n_envs: int = 8,
    seed: int = 42,
) -> tuple[HydBotV6MultiWorldNet, dict[str, Any]]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    ac = HydBotV6ActorCritic(OBS_DIM, ACT_DIM).to(device)
    ac.actor.load_state_dict(init_actor.state_dict())
    with torch.no_grad():
        ac.log_std.fill_(-2.35)

    ref_actor = HydBotV6MultiWorldNet(OBS_DIM, ACT_DIM).to(device)
    ref_actor.load_state_dict(init_actor.state_dict())
    ref_actor.eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)

    best_val = evaluate_v6_validation(ac.actor, device=device)
    best_state = {k: v.detach().cpu().clone() for k, v in ac.actor.state_dict().items()}
    print(
        f"\n[Step 4/5] === GPU PPO Fine-Tuning ({total_timesteps} timesteps, n_envs={n_envs}, device={device}) ===\n"
        f"  [PPO Init VAL] pass={best_val['pass_rate_pct']:.1f}% | p95_spill={best_val['p95_spill']:.1f} "
        f"| ret={best_val['mean_return']:+.1f} | score={best_val['selection_score']:.1f} "
        f"| worlds={best_val['per_world_pass']}"
    )

    envs = [
        MultiWorldIndianSocietyEnv(
            world="all", lighting_regime="random", fault_mode="random",
            domain_randomization=True, seed=4000 + i * 73, max_steps=750,
        )
        for i in range(n_envs)
    ]
    obs_np = np.stack(
        [
            e.reset(
                seed=4000 + i * 73,
                options={
                    "world": ALL_WORLDS_V6[i % len(ALL_WORLDS_V6)],
                    "lighting_regime": ALL_LIGHTING_REGIMES_V6[i % len(ALL_LIGHTING_REGIMES_V6)],
                    "fault_mode": ALL_FAULT_MODES_V6[i % len(ALL_FAULT_MODES_V6)],
                },
            )[0]
            for i, e in enumerate(envs)
        ],
        axis=0,
    )

    rollout_steps = 512
    batch_size = 512
    ppo_epochs = 4
    gamma, gae_lambda, clip_coef = 0.99, 0.95, 0.12
    ent_coef, vf_coef, anchor_coef = 0.0004, 0.5, 0.30

    critic_opt = torch.optim.AdamW(ac.critic.parameters(), lr=3.0e-4, weight_decay=1e-4)
    joint_opt = torch.optim.AdamW(
        [
            {"params": ac.actor.parameters(), "lr": 2.0e-5},
            {"params": [ac.log_std], "lr": 2.0e-5},
            {"params": ac.critic.parameters(), "lr": 2.5e-4},
        ],
        weight_decay=1e-4,
    )

    num_updates = max(2, math.ceil(total_timesteps / (rollout_steps * n_envs)))
    global_steps = 0
    ep_returns: list[float] = []
    ep_passes: list[int] = []
    ep_spills: list[float] = []
    val_history: list[dict[str, Any]] = [{"step": 0, **best_val}]
    ep_counter = 0

    for upd in range(1, num_updates + 1):
        buf_obs = np.zeros((rollout_steps, n_envs, OBS_DIM), dtype=np.float32)
        buf_act = np.zeros((rollout_steps, n_envs, ACT_DIM), dtype=np.float32)
        buf_logp = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        buf_rew = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        buf_done = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        buf_val = np.zeros((rollout_steps, n_envs), dtype=np.float32)

        ac.eval()
        for t in range(rollout_steps):
            buf_obs[t] = obs_np
            with torch.no_grad():
                obs_t = torch.from_numpy(obs_np).to(device)
                act_t, logp_t, _, val_t, _ = ac.get_action_and_value(obs_t)
            act_np = act_t.cpu().numpy()
            buf_act[t] = act_np
            buf_logp[t] = logp_t.cpu().numpy()
            buf_val[t] = val_t.cpu().numpy()

            next_obs_list = []
            for i, e in enumerate(envs):
                n_obs, rew, term, trunc, info = e.step(act_np[i])
                done = bool(term or trunc)
                buf_rew[t, i] = rew
                buf_done[t, i] = 1.0 if done else 0.0
                if done:
                    ep_returns.append(float(info.get("episode_return", 0.0)))
                    ep_passes.append(1 if info.get("passed", False) else 0)
                    ep_spills.append(float(info.get("spill_risk_peak", 0.0)))
                    ep_counter += 1
                    # Include 10% procedural worlds in PPO rollouts for maximum multi-world generalization!
                    next_w = "procedural" if (ep_counter % 10 == 0) else ALL_WORLDS_V6[(ep_counter + i) % len(ALL_WORLDS_V6)]
                    n_obs, _ = e.reset(
                        options={
                            "world": next_w,
                            "lighting_regime": ALL_LIGHTING_REGIMES_V6[(ep_counter + i) % len(ALL_LIGHTING_REGIMES_V6)],
                            "fault_mode": ALL_FAULT_MODES_V6[(ep_counter + i) % len(ALL_FAULT_MODES_V6)],
                        }
                    )
                next_obs_list.append(n_obs)
            obs_np = np.stack(next_obs_list, axis=0)
            global_steps += n_envs

        with torch.no_grad():
            next_val = ac.get_value(torch.from_numpy(obs_np).to(device)).cpu().numpy()

        adv = np.zeros_like(buf_rew)
        last_gae = np.zeros(n_envs, dtype=np.float32)
        for t in reversed(range(rollout_steps)):
            nonterm = 1.0 - buf_done[t]
            nv = next_val if t == rollout_steps - 1 else buf_val[t + 1]
            delta = buf_rew[t] + gamma * nv * nonterm - buf_val[t]
            last_gae = delta + gamma * gae_lambda * nonterm * last_gae
            adv[t] = last_gae
        returns = adv + buf_val

        b_obs = torch.from_numpy(buf_obs.reshape(-1, OBS_DIM)).to(device)
        b_act = torch.from_numpy(buf_act.reshape(-1, ACT_DIM)).to(device)
        b_logp = torch.from_numpy(buf_logp.reshape(-1)).to(device)
        b_adv = torch.from_numpy(adv.reshape(-1)).to(device)
        b_ret = torch.from_numpy(returns.reshape(-1)).to(device)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        n_samples = len(b_obs)
        idxs = np.arange(n_samples)
        ac.train()
        is_warmup = upd <= 2

        for _ in range(ppo_epochs):
            np.random.shuffle(idxs)
            for start in range(0, n_samples, batch_size):
                mb = idxs[start : start + batch_size]
                if is_warmup:
                    pred_v = ac.get_value(b_obs[mb])
                    v_loss = 0.5 * ((pred_v - b_ret[mb]) ** 2).mean()
                    critic_opt.zero_grad(set_to_none=True)
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(ac.critic.parameters(), 0.5)
                    critic_opt.step()
                else:
                    _, new_logp, ent, new_val, mean_act = ac.get_action_and_value(b_obs[mb], b_act[mb])
                    ratio = torch.exp(new_logp - b_logp[mb])
                    pg1 = -b_adv[mb] * ratio
                    pg2 = -b_adv[mb] * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()
                    v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                    with torch.no_grad():
                        ref_act = ref_actor(b_obs[mb])
                    anchor_loss = ((mean_act - ref_act) ** 2).mean()
                    loss = pg_loss + vf_coef * v_loss + anchor_coef * anchor_loss - ent_coef * ent.mean()
                    joint_opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                    joint_opt.step()

        if upd == 2 or upd % 6 == 0 or upd == num_updates:
            w = min(40, len(ep_passes))
            tr_pass = 100.0 * float(np.mean(ep_passes[-w:])) if w else 0.0
            tr_ret = float(np.mean(ep_returns[-w:])) if w else 0.0
            tr_spill = float(np.percentile(ep_spills[-w:], 95)) if w else 0.0

            val_res = evaluate_v6_validation(ac.actor, device=device)
            val_history.append({"step": global_steps, **val_res})
            improved = val_res["selection_score"] >= best_val["selection_score"]
            if improved:
                best_val = val_res
                best_state = {k: v.detach().cpu().clone() for k, v in ac.actor.state_dict().items()}
            print(
                f"  [GPU-PPO] upd={upd:2d}/{num_updates} steps={global_steps:6d} | "
                f"tr_pass={tr_pass:5.1f}% ret={tr_ret:+5.1f} sp95={tr_spill:4.1f} | "
                f"VAL pass={val_res['pass_rate_pct']:5.1f}% sp95={val_res['p95_spill']:4.1f} "
                f"cliff={val_res['cliff_falls']} flood={val_res['deep_flood_entries']} "
                f"({'BEST' if improved else 'kept'})"
            )

    best_actor = HydBotV6MultiWorldNet(OBS_DIM, ACT_DIM).to(device)
    best_actor.load_state_dict(best_state)
    best_actor.eval()
    return (
        best_actor,
        {
            "total_timesteps": global_steps,
            "n_envs": n_envs,
            "episodes_completed": len(ep_returns),
            "best_val": best_val,
            "val_history": val_history,
            "wall_time_s": round(time.perf_counter() - t0, 2),
        },
    )


# ---------------------------------------------------------------------------
# Step 5: Verified ONNX Export (`nav_policy_v6_multiworld.onnx`)
# ---------------------------------------------------------------------------


def export_v6_onnx(model: HydBotV6MultiWorldNet, out_onnx: Path, opset: int = 17) -> dict[str, Any]:
    import onnx

    cpu_model = HydBotV6MultiWorldNet(OBS_DIM, ACT_DIM).cpu()
    cpu_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
    cpu_model.eval()

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros((1, OBS_DIM), dtype=torch.float32)
    with torch.no_grad():
        dummy_out = cpu_model(dummy).numpy()[0].tolist()

    export_kwargs: dict[str, Any] = {
        "input_names": ["obs_224"],
        "output_names": ["action_3"],
        "dynamic_axes": {"obs_224": {0: "batch"}, "action_3": {0: "batch"}},
        "opset_version": opset,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(cpu_model, (dummy,), str(out_onnx), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(cpu_model, (dummy,), str(out_onnx), **export_kwargs)

    onnx_model = onnx.load(str(out_onnx))
    onnx.checker.check_model(onnx_model)

    info = {
        "onnx_path": str(out_onnx),
        "size_kb": round(out_onnx.stat().st_size / 1024.0, 2),
        "sha256": _sha256(out_onnx),
        "opset": opset,
        "input_shape": ["batch", OBS_DIM],
        "output_shape": ["batch", ACT_DIM],
        "onnx_checker_passed": True,
        "dummy_action_out": [round(float(x), 5) for x in dummy_out],
    }
    print(f"[Step 5/5] Verified ONNX -> {out_onnx} ({info['size_kb']} KB, onnx.checker=PASS)")
    return info


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train HydBot-4W v6 Multi-World Generalization Brain (BC + DAgger + GPU PPO).")
    p.add_argument("--demos-per-world", type=int, default=60, help="Clean expert episodes per society archetype (60x5=300).")
    p.add_argument("--reuse-demos", action="store_true", help="Reuse existing v6_multiworld_demos.npz if present.")
    p.add_argument("--bc-epochs", type=int, default=35, help="Initial GPU Behavior Cloning epochs.")
    p.add_argument("--dagger-rounds", type=int, default=2, help="Multi-World DAgger hard-seed distillation rounds.")
    p.add_argument("--dagger-episodes", type=int, default=120, help="Learner rollouts per DAgger round.")
    p.add_argument("--timesteps", type=int, default=150000, help="GPU PPO fine-tuning timesteps.")
    p.add_argument("--n-envs", type=int, default=8, help="Parallel environments for PPO rollouts.")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(
        f"[train_v6] HydBot-4W v6 Multi-World Generalization Brain | Device={device} ({gpu_name}) | "
        f"HydBotV6MultiWorldNet: {OBS_DIM} ({FRAME_DIM}x{FRAME_STACK}) -> 256 -> 256 -> 128 -> {ACT_DIM}"
    )

    demos_path = ROOT / "training" / "demos" / "v6_multiworld_demos.npz"
    bc_ckpt_path = ROOT / "training" / "checkpoints" / "v6_bc_multiworld.pt"
    ppo_ckpt_path = ROOT / "training" / "checkpoints" / "v6_multiworld_nav_policy.pt"
    metrics_path = ROOT / "training" / "checkpoints" / "v6_training_metrics.json"
    onnx_path = ROOT / "exports" / "jetson_models" / "nav_policy_v6_multiworld.onnx"

    t_all = time.perf_counter()

    # Step 1: Collect 300 clean multi-world expert episodes (60 per world archetype)
    if args.reuse_demos and demos_path.exists():
        print(f"[Step 1/5] Reusing existing demos -> {demos_path}")
        demo_meta = {"reused": True, "path": str(demos_path)}
    else:
        demo_meta = collect_v6_expert_demos(target_per_world=args.demos_per_world, out_npz=demos_path, base_seed=1000)

    data = np.load(demos_path)
    obs_all = data["obs"].astype(np.float32)
    act_all = data["actions"].astype(np.float32)
    ep_all = data["episode_ids"].astype(np.int32)

    # Step 2: 35-epoch GPU Behavior Cloning
    print(f"\n[Step 2/5] Training GPU Behavior Cloning ({args.bc_epochs} epochs, {len(obs_all)} frames)...")
    bc_model, bc_train_meta = train_supervised_v6(
        obs=obs_all, actions=act_all, episode_ids=ep_all, device=device,
        epochs=args.bc_epochs, batch_size=512, lr=1.5e-3, obs_noise_std=0.010,
        seed=args.seed, tag="BC-v6",
    )
    bc_val = evaluate_v6_validation(bc_model, device=device)
    print(
        f"[Step 2/5] BC Held-Out Val (50 seeds): pass={bc_val['pass_rate_pct']:.1f}% | col={bc_val['collisions']} "
        f"| cliff={bc_val['cliff_falls']} | flood={bc_val['deep_flood_entries']} "
        f"| rang={bc_val['rangoli_violations']} | leash={bc_val['leash_violations']} "
        f"| p95_spill={bc_val['p95_spill']:.1f} | worlds={bc_val['per_world_pass']}"
    )

    bc_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "policy_type": "v6_bc_multiworld_net",
            "obs_dim": OBS_DIM,
            "frame_dim": FRAME_DIM,
            "frame_stack": FRAME_STACK,
            "act_dim": ACT_DIM,
            "arch": [256, 256, 128],
            "norm": "LayerNorm",
            "activation": "SiLU",
            "state_dict": {k: v.detach().cpu() for k, v in bc_model.state_dict().items()},
            "val_metrics": bc_val,
            "device_trained": str(device),
            "gpu_name": gpu_name,
        },
        bc_ckpt_path,
    )
    print(f"[Step 2/5] Saved BC checkpoint -> {bc_ckpt_path}")

    # Step 3: 2 Rounds of Multi-World DAgger Hard-Seed Distillation
    dagger_model = HydBotV6MultiWorldNet(OBS_DIM, ACT_DIM).to(device)
    dagger_model.load_state_dict(bc_model.state_dict())
    dagger_logs: list[dict[str, Any]] = []
    if args.dagger_rounds > 0:
        dagger_model, dagger_logs = run_multiworld_dagger(
            model=dagger_model, base_obs=obs_all, base_act=act_all, base_ep_ids=ep_all,
            device=device, rounds=args.dagger_rounds, episodes_per_round=args.dagger_episodes,
            retrain_epochs=22,
        )

    # Step 4: 150,000-step GPU PPO Fine-Tuning (KL-Anchored + Best Val Retained)
    if args.timesteps > 0:
        final_model, ppo_meta = run_gpu_ppo_v6(
            init_actor=dagger_model, device=device,
            total_timesteps=args.timesteps, n_envs=args.n_envs, seed=args.seed,
        )
    else:
        final_model = dagger_model
        ppo_meta = {"skipped": True, "best_val": evaluate_v6_validation(final_model, device=device)}

    torch.save(
        {
            "policy_type": "v6_multiworld_dagger_ppo_net",
            "obs_dim": OBS_DIM,
            "frame_dim": FRAME_DIM,
            "frame_stack": FRAME_STACK,
            "act_dim": ACT_DIM,
            "arch": [256, 256, 128],
            "norm": "LayerNorm",
            "activation": "SiLU",
            "state_dict": {k: v.detach().cpu() for k, v in final_model.state_dict().items()},
            "val_metrics": ppo_meta.get("best_val", {}),
            "device_trained": str(device),
            "gpu_name": gpu_name,
        },
        ppo_ckpt_path,
    )
    print(f"[Step 4/5] Saved Multi-World DAgger+PPO checkpoint -> {ppo_ckpt_path}")

    # Step 5: Verified ONNX Export
    onnx_meta = export_v6_onnx(final_model, onnx_path, opset=17)

    metrics = {
        "schema_version": "6.0.0",
        "device": str(device),
        "gpu_name": gpu_name,
        "obs_dim": OBS_DIM,
        "act_dim": ACT_DIM,
        "architecture": "HydBotV6MultiWorldNet (224 -> 256 -> 256 -> 128 -> 3, LayerNorm + SiLU)",
        "demo_collection": demo_meta,
        "bc_training": bc_train_meta,
        "bc_val": bc_val,
        "dagger_rounds": dagger_logs,
        "ppo_finetuning": ppo_meta,
        "onnx_export": onnx_meta,
        "total_wall_time_s": round(time.perf_counter() - t_all, 2),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\n[train_v6] ALL DONE in {metrics['total_wall_time_s']:.1f}s! Metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
