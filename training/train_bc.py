#!/usr/bin/env python3
"""
PyTorch GPU Behavior Cloning (Imitation Learning) Trainer for HydBot-4W.

Trains a compact 64 -> 128 -> 128 -> 2 MLP policy (`HydBotNavMLP`) on CUDA
(RTX 3050 4 GB Laptop GPU, with seamless CPU fallback) from `expert_demos.npz`.

Architecture intentionally matches Stable-Baselines3 `MlpPolicy` (`net_arch=[128, 128]`,
`activation_fn=nn.Tanh`) so `training/train_nav_ppo.py` can perform exact zero-loss
weight warm-starting before Curriculum RL fine-tuning!

Usage:
  python training/train_bc.py --demos training/demos/expert_demos.npz --epochs 40 --device auto
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as exc:  # pragma: no cover
    raise SystemExit("PyTorch and numpy are required for train_bc.py") from exc


class HydBotNavMLP(nn.Module):
    """
    Compact deterministic continuous-control driving policy for HydBot-4W.
    64-dim egocentric observation -> 128 -> 128 -> 2-dim [cmd_v_norm, cmd_omega_norm] in [-1, 1].
    Sub-millisecond TensorRT FP16 inference on Jetson Orin Nano 8 GB!
    """

    def __init__(self, obs_dim: int = 64, act_dim: int = 2, hidden_dims: tuple[int, int] = (128, 128)):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dims = tuple(hidden_dims)
        self.fc1 = nn.Linear(obs_dim, hidden_dims[0])
        self.act1 = nn.Tanh()
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.act2 = nn.Tanh()
        self.head = nn.Linear(hidden_dims[1], act_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.fc1(obs))
        x = self.act2(self.fc2(x))
        # Matches SB3 MlpPolicy linear action_net + Box[-1, 1] clipping bit-for-bit!
        return torch.clamp(self.head(x), -1.0, 1.0)

    @torch.no_grad()
    def act(self, obs_vec: Any, device: torch.device | str = "cpu") -> list[float]:
        t = torch.as_tensor(obs_vec, dtype=torch.float32, device=device)
        if t.ndim == 1:
            t = t.unsqueeze(0)
        out = self.forward(t)[0].detach().cpu().numpy()
        return [float(out[0]), float(out[1])]


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        print("[train_bc] Warning: CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device_arg)


def load_bc_policy(checkpoint_path: str | Path, device: str | torch.device = "cpu") -> HydBotNavMLP:
    """Load a trained `HydBotNavMLP` checkpoint saved by `train_bc.py` or `train_nav_ppo.py`."""
    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    obs_dim = int(ckpt.get("obs_dim", 64))
    act_dim = int(ckpt.get("act_dim", 2))
    hidden_dims = tuple(ckpt.get("hidden_dims", (128, 128)))
    model = HydBotNavMLP(obs_dim=obs_dim, act_dim=act_dim, hidden_dims=hidden_dims).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def train_behavior_cloning(
    demos_path: Path,
    out_path: Path,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    obs_noise_std: float = 0.015,
    val_ratio: float = 0.15,
    device_arg: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Train HydBotNavMLP via Behavior Cloning with episode-level train/val split."""
    if not demos_path.exists():
        raise FileNotFoundError(
            f"Demo file not found: {demos_path}. Run `python training/record_teleop.py --auto-expert` first."
        )

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = resolve_device(device_arg)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    data = np.load(demos_path)
    obs = data["obs"].astype(np.float32)
    actions = np.clip(data["actions"].astype(np.float32), -0.999, 0.999)
    ep_ids = data["episode_ids"].astype(np.int32) if "episode_ids" in data else np.zeros(len(obs), dtype=np.int32)

    # Episode-level split to avoid frame leakage between train and validation
    unique_eps = np.unique(ep_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_eps)
    n_val_eps = max(1, int(round(len(unique_eps) * val_ratio))) if len(unique_eps) > 1 else 0
    val_ep_set = set(unique_eps[:n_val_eps].tolist())

    if n_val_eps > 0:
        val_mask = np.isin(ep_ids, list(val_ep_set))
        train_mask = ~val_mask
    else:
        split = max(1, int(len(obs) * (1.0 - val_ratio)))
        train_mask = np.zeros(len(obs), dtype=bool)
        train_mask[:split] = True
        val_mask = ~train_mask

    train_obs, train_act = obs[train_mask], actions[train_mask]
    val_obs, val_act = obs[val_mask], actions[val_mask]

    train_ds = TensorDataset(torch.from_numpy(train_obs), torch.from_numpy(train_act))
    val_ds = TensorDataset(torch.from_numpy(val_obs), torch.from_numpy(val_act))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    obs_dim = int(obs.shape[1])
    act_dim = int(actions.shape[1])
    model = HydBotNavMLP(obs_dim=obs_dim, act_dim=act_dim, hidden_dims=(128, 128)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)
    criterion = nn.MSELoss()

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(
        f"[train_bc] Device={device} ({gpu_name}) | train_frames={len(train_obs)} "
        f"val_frames={len(val_obs)} | obs_dim={obs_dim} act_dim={act_dim}"
    )

    best_val_mse = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_count = 0
        for bx, by in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            if obs_noise_std > 0.0:
                bx = torch.clamp(bx + torch.randn_like(bx) * obs_noise_std, -1.0, 1.0)
            optimizer.zero_grad(set_to_none=True)
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(bx)
            tr_count += len(bx)

        scheduler.step()
        train_mse = tr_loss_sum / max(1, tr_count)

        model.eval()
        va_loss_sum = 0.0
        va_mae_sum = 0.0
        va_count = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx = bx.to(device, non_blocking=True)
                by = by.to(device, non_blocking=True)
                pred = model(bx)
                va_loss_sum += float(criterion(pred, by).item()) * len(bx)
                va_mae_sum += float(torch.abs(pred - by).mean().item()) * len(bx)
                va_count += len(bx)

        val_mse = va_loss_sum / max(1, va_count)
        val_mae = va_mae_sum / max(1, va_count)
        history.append(
            {
                "epoch": epoch,
                "train_mse": round(train_mse, 6),
                "val_mse": round(val_mse, 6),
                "val_mae": round(val_mae, 6),
                "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
            }
        )

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"  Epoch {epoch:3d}/{epochs} | train_mse={train_mse:.5f} | "
                f"val_mse={val_mse:.5f} | val_mae={val_mae:.4f} | best={best_val_mse:.5f}"
            )

    elapsed = time.perf_counter() - t0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "policy_type": "behavior_cloning_mlp",
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "hidden_dims": [128, 128],
        "activation": "tanh",
        "state_dict": best_state if best_state is not None else model.state_dict(),
        "best_val_mse": round(best_val_mse, 6),
        "final_train_mse": round(history[-1]["train_mse"], 6),
        "epochs": epochs,
        "device_trained": str(device),
        "gpu_name": gpu_name,
    }
    torch.save(checkpoint, out_path)

    metrics = {
        "checkpoint": str(out_path),
        "demos_source": str(demos_path),
        "device": str(device),
        "gpu_name": gpu_name,
        "train_frames": int(len(train_obs)),
        "val_frames": int(len(val_obs)),
        "epochs": epochs,
        "best_val_mse": round(best_val_mse, 6),
        "final_train_mse": round(history[-1]["train_mse"], 6),
        "final_val_mae": round(history[-1]["val_mae"], 6),
        "wall_time_s": round(elapsed, 2),
        "history": history,
    }
    metrics_path = out_path.parent / "bc_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[train_bc] Saved best BC checkpoint (val_mse={best_val_mse:.5f}) -> {out_path}")
    print(f"[train_bc] Metrics -> {metrics_path}")
    return metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train HydBot-4W Behavior Cloning policy on GPU/CPU.")
    p.add_argument(
        "--demos",
        type=str,
        default=str(ROOT / "training" / "demos" / "expert_demos.npz"),
        help="Path to recorded demonstrations .npz file.",
    )
    p.add_argument(
        "--out",
        type=str,
        default=str(ROOT / "training" / "checkpoints" / "bc_nav_policy.pt"),
        help="Output PyTorch checkpoint path.",
    )
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--obs-noise", type=float, default=0.015, help="Gaussian obs jitter for DAgger-lite robustness.")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    train_behavior_cloning(
        demos_path=Path(args.demos),
        out_path=Path(args.out),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        obs_noise_std=args.obs_noise,
        device_arg=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
