"""
Gymnasium RL Environment (`DeccanHeightsNavEnv`) & Observation-Only Drivers
for HydBot-4W Navigation in Indian High-Rise Gated Societies.

Features:
  - Standard `gymnasium.Env` API (`reset`, `step`, `observation_space`, `action_space`)
    with 64-dim strictly egocentric, no-cheating normalized `[-1, 1]` observation vector:
      [0..31]  16-sector semantic obstacle radar (dist_norm, danger_code) — blind to
               frameless glass & degraded during HDR / B1 DG power-cut blackouts!
      [32..39] 8 deterministic ultrasonic bumper beams (detects frameless glass,
               closed lift doors & close obstacles within 2.5m even in pitch dark)
      [40..51] 12 robot kinematic & context states (v, omega, accel, pitch, payload,
               wetness est, HDR blind, B1 blackout, lift door open, bidirectional mode,
               last_cmd_v, last_cmd_omega)
      [52..63] 12 local goal + Indian micro-hazard cues (goal dist/cos/sin, nearest
               Rangoli dist/sin/cos, nearest Pet-Leash segment dist/sin/cos, nearest
               speed breaker/hose ahead, ultrasonic frameless-glass signature, spill risk)
  - Continuous 2D bidirectional action space: [cmd_v_norm (-1..+1), cmd_omega_norm (-1..+1)]
  - Realistic `HydBotPhysicsModel` dynamics with full Domain Randomization:
      friction (0.18..0.95), payload (0..25 kg), motor latency FIFO (1..4 ticks = 20..80ms),
      sensor Gaussian noise, random HDR blackouts, and Monte Carlo hard seeds.
  - Sambar-Safe + Culturally-Safe Reward Function:
      dense progress, goal bonus (+40), collision (-50, terminates), vulnerable social
      bubble penalties (toddlers/kids/elderly/dogs/cats), leash-cut (-25), rangoli (-15),
      curry spill & speed-breaker overspeed penalties, plus optional STM32-style
      ultrasonic hard-safety shield (`safety_shield=True`).
  - Includes `RuleBasedBaselineDriver` (for benchmarking) and `SmoothExpertDriver`
    (for generating clean realizable teleop demonstrations for Behavior Cloning).
"""

from __future__ import annotations

import math
import random
from collections import deque
from typing import Any

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:  # pragma: no cover - minimal fallback for bare stdlib checks
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False

try:
    import gymnasium as gym
    from gymnasium import spaces
    _HAS_GYM = True
except ImportError:  # pragma: no cover - minimal fallback shim
    _HAS_GYM = False

    class _FallbackBox:
        def __init__(self, low: float, high: float, shape: tuple[int, ...], dtype: Any = float):
            self.low = low
            self.high = high
            self.shape = shape
            self.dtype = dtype

        def sample(self) -> list[float]:
            return [random.uniform(float(self.low), float(self.high)) for _ in range(self.shape[0])]

    class _FallbackSpaces:
        Box = _FallbackBox

    class _FallbackEnv:
        metadata: dict[str, Any] = {}

        def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
            raise NotImplementedError

        def step(self, action: Any):
            raise NotImplementedError

    class _FallbackGym:
        Env = _FallbackEnv

    gym = _FallbackGym()  # type: ignore[assignment]
    spaces = _FallbackSpaces()  # type: ignore[assignment]

from sim_core.indian_hazards_v2 import (
    ALL_ARENAS,
    DANGER_BUMP,
    DANGER_CULTURAL_OR_GROUND,
    DANGER_HUMAN_ADULT,
    DANGER_NONE,
    DANGER_STATIC,
    DANGER_VEHICLE,
    DANGER_VULNERABLE_DYNAMIC,
    ArenaConfig,
    IndianHazardEngine,
)
from sim_core.physics import HydBotPhysicsModel, RobotPhysicsState

OBS_DIM = 64
ACT_DIM = 2


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _to_obs_array(values: list[float]) -> Any:
    if _HAS_NUMPY:
        return np.asarray(values, dtype=np.float32)
    return [float(x) for x in values]


def _to_action_pair(action: Any) -> tuple[float, float]:
    return (_clamp(float(action[0]), -1.0, 1.0), _clamp(float(action[1]), -1.0, 1.0))


class DeccanHeightsNavEnv(gym.Env):
    """
    Partial-observability Gymnasium RL environment for HydBot-4W autonomous navigation
    across West Hyderabad high-rise gated society arenas and Indian micro-hazards.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 10}

    # Physical speed & rate caps
    MAX_V_MPS = 1.35
    MAX_OMEGA_RADS = 1.10
    SUBSTEPS = 2  # Native 20 Hz physics (2 x 0.05s = 0.10s policy step); latency buffer uses 1..4 ticks (15-80ms)!

    def __init__(
        self,
        arena: str = "mixed",
        curriculum_stage: int = 1,
        domain_randomization: bool = True,
        seed: int = 42,
        safety_shield: bool = True,
        max_steps: int = 650,
        dt: float = 0.10,
        hard_seed_prob: float = 0.25,
        render_mode: str | None = None,
    ):
        super().__init__()
        self.arena = arena
        self.curriculum_stage = int(_clamp(curriculum_stage, 1, 3))
        self.domain_randomization = bool(domain_randomization)
        self.base_seed = int(seed)
        self.safety_shield = bool(safety_shield)
        self.max_steps = int(max_steps)
        self.dt = float(dt)
        self.hard_seed_prob = float(hard_seed_prob)
        self.render_mode = render_mode

        dtype_f32 = np.float32 if _HAS_NUMPY else float
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=dtype_f32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(ACT_DIM,), dtype=dtype_f32)

        self._ep_rng = random.Random(self.base_seed)
        self.engine = IndianHazardEngine(seed=self.base_seed)
        self.physics = HydBotPhysicsModel(ambient_temp_c=36.0)
        self.robot: RobotPhysicsState | None = None
        self.cfg: ArenaConfig | None = None

        # Episode state
        self._wp_idx: int = 0
        self._step_count: int = 0
        self._prev_goal_dist: float = 0.0
        self._last_action: tuple[float, float] = (0.0, 0.0)
        self._cmd_queue: deque[tuple[float, float]] = deque()
        self._latency_ticks: int = 1
        self._sensor_noise_scale: float = 1.0
        self._random_hdr_time: float | None = None
        self._bidirectional_mode: float = 1.0
        self._inst_spill_risk: float = 0.0
        self._last_ultra: list[float] = [2.5] * 8
        self._last_radar_d: list[float] = [10.0] * 16
        self._last_radar_g: list[float] = [0.0] * 16

        # Episode telemetry metrics
        self._ep_collisions: int = 0
        self._ep_rangoli_violations: int = 0
        self._ep_leash_violations: int = 0
        self._ep_shield_triggers: int = 0
        self._ep_glass_stops: int = 0
        self._ep_lift_spins: int = 0
        self._ep_near_misses: int = 0
        self._ep_return: float = 0.0
        self._collision_cause: str = "none"
        self._goal_reached: bool = False
        self._exited_lift_cleanly: bool = False
        self._glass_stop_counted: set[str] = set()

    def set_curriculum_stage(self, stage: int) -> None:
        self.curriculum_stage = int(_clamp(stage, 1, 3))

    def _active_target(self) -> tuple[float, float]:
        assert self.cfg is not None
        idx = min(self._wp_idx, len(self.cfg.waypoints) - 1)
        return self.cfg.waypoints[idx]

    def _final_goal(self) -> tuple[float, float]:
        assert self.cfg is not None
        return self.cfg.waypoints[-1]

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        if _HAS_GYM:
            super().reset(seed=seed)
        if seed is not None:
            self._ep_rng = random.Random(int(seed))
            ep_seed = int(seed)
        else:
            ep_seed = self._ep_rng.randint(0, 2**31 - 1)

        arena_override = options.get("arena") if options else None
        stage_override = options.get("curriculum_stage") if options else None
        use_arena = arena_override or self.arena
        use_stage = int(stage_override) if stage_override is not None else self.curriculum_stage

        # Domain Randomization parameters
        if self.domain_randomization:
            friction_scale = self._ep_rng.uniform(0.55, 1.15)
            payload_kg = self._ep_rng.uniform(0.0, 25.0)
            self._latency_ticks = self._ep_rng.randint(1, 4)  # 20..80ms CAN/RS485 motor latency!
            self._sensor_noise_scale = self._ep_rng.uniform(0.6, 1.6)
            ambient_temp = self._ep_rng.uniform(23.0, 44.0)
            self._random_hdr_time = (
                self._ep_rng.uniform(5.0, 28.0) if (use_stage >= 2 and self._ep_rng.random() < 0.35) else None
            )
        else:
            friction_scale = 1.0
            payload_kg = 10.0
            self._latency_ticks = 1
            self._sensor_noise_scale = 0.5
            ambient_temp = 34.0
            self._random_hdr_time = None

        self.physics = HydBotPhysicsModel(ambient_temp_c=ambient_temp)
        self.cfg = self.engine.reset(
            arena=use_arena,
            curriculum_stage=use_stage,
            seed=ep_seed,
            friction_scale=friction_scale,
            hard_seed_prob=self.hard_seed_prob if self.domain_randomization else 0.0,
        )

        self.robot = RobotPhysicsState(
            robot_id="hydbot_rl_0",
            x=self.cfg.start_x,
            y=self.cfg.start_y,
            z=0.0,
            level=self.cfg.level,
            yaw=self.cfg.start_yaw,
            payload_kg=payload_kg,
        )

        self._wp_idx = 0
        self._step_count = 0
        self._last_action = (0.0, 0.0)
        self._cmd_queue = deque([(0.0, 0.0)] * self._latency_ticks, maxlen=self._latency_ticks)
        self._bidirectional_mode = -1.0 if self.cfg.bidirectional_start else 1.0
        self._inst_spill_risk = 0.0

        self._ep_collisions = 0
        self._ep_rangoli_violations = 0
        self._ep_leash_violations = 0
        self._ep_shield_triggers = 0
        self._ep_glass_stops = 0
        self._ep_lift_spins = 0
        self._ep_near_misses = 0
        self._ep_return = 0.0
        self._collision_cause = "none"
        self._goal_reached = False
        self._exited_lift_cleanly = False
        self._glass_stop_counted.clear()

        tx, ty = self._active_target()
        self._prev_goal_dist = math.hypot(tx - self.robot.x, ty - self.robot.y)

        obs = self._build_observation()
        info = self._build_info()
        return (obs, info)

    def _build_observation(self) -> Any:
        assert self.robot is not None and self.cfg is not None
        r = self.robot

        # 1. 16-sector semantic obstacle radar (blind to frameless glass, degraded on HDR/blackout)
        rd, rg = self.engine.compute_camera_radar_16(
            r.x, r.y, r.yaw, max_range=10.0, noise_scale=self._sensor_noise_scale
        )
        self._last_radar_d = rd
        self._last_radar_g = rg

        # 2. 8 deterministic ultrasonic bumper beams (detects frameless glass & close obstacles!)
        ultra = self.engine.compute_ultrasonic_beams(
            r.x, r.y, r.yaw, max_range=2.5, noise_std=0.015 * self._sensor_noise_scale
        )
        self._last_ultra = ultra

        obs: list[float] = []
        # [0..31] 16-sector radar: (dist_norm, danger_code)
        for sec in range(16):
            obs.append(_clamp(2.0 * (rd[sec] / 10.0) - 1.0, -1.0, 1.0))
            obs.append(_clamp(rg[sec], -1.0, 1.0))

        # [32..39] 8 ultrasonic beams
        for u in ultra:
            obs.append(_clamp(2.0 * (u / 2.5) - 1.0, -1.0, 1.0))

        # [40..51] 12 robot kinematic & context signals
        mu_true, _, _ = self.engine.get_floor_properties(r.x, r.y)
        mu_est = _clamp(mu_true + self._ep_rng.gauss(0.0, 0.04 * self._sensor_noise_scale), 0.18, 0.95)
        wet_est = 1.0 - 2.0 * ((mu_est - 0.18) / (0.95 - 0.18))

        hdr_flag = 1.0 if self.engine.hdr_blind_timer_s > 0.0 else -1.0
        b1_flag = 1.0 if self.engine.b1_blackout_active else -1.0

        if self.engine.service_lift is not None and abs(r.x - self.engine.service_lift.door_x) < 2.2:
            lift_flag = 1.0 if self.engine.service_lift.is_passable else -1.0
        else:
            lift_flag = 0.0

        obs.extend(
            [
                _clamp(r.v / self.MAX_V_MPS, -1.0, 1.0),
                _clamp(r.omega / self.MAX_OMEGA_RADS, -1.0, 1.0),
                _clamp(r.accel / 2.40, -1.0, 1.0),
                _clamp(r.pitch_deg / 15.0, -1.0, 1.0),
                _clamp((r.payload_kg / 25.0) * 2.0 - 1.0, -1.0, 1.0),
                _clamp(wet_est, -1.0, 1.0),
                hdr_flag,
                b1_flag,
                lift_flag,
                self._bidirectional_mode,
                _clamp(self._last_action[0], -1.0, 1.0),
                _clamp(self._last_action[1], -1.0, 1.0),
            ]
        )

        # [52..63] 12 local goal + semantic micro-hazard cues
        tx, ty = self._active_target()
        dx, dy = tx - r.x, ty - r.y
        g_dist = math.hypot(dx, dy)
        g_ang = (math.atan2(dy, dx) - r.yaw + math.pi) % (2.0 * math.pi) - math.pi

        cues = self.engine.get_semantic_micro_cues(r.x, r.y, r.yaw, cue_range=6.0)
        rangoli_norm = _clamp(2.0 * (cues["rangoli_dist_m"] / 6.0) - 1.0, -1.0, 1.0)
        leash_norm = _clamp(2.0 * (cues["leash_dist_m"] / 6.0) - 1.0, -1.0, 1.0)
        bump_norm = _clamp(2.0 * (cues["bump_ahead_m"] / 6.0) - 1.0, -1.0, 1.0)

        # Frameless-glass signature: center ultrasonic beam (0 deg) detects a solid barrier (<1.55m)
        # while center camera sector (0 deg) sees straight through the transparent glass!
        glass_hit = (ultra[0] < 1.55) and (rd[0] > ultra[0] + 0.75)
        glass_sig = 1.0 if glass_hit else -1.0

        obs.extend(
            [
                _clamp(2.0 * min(g_dist, 25.0) / 25.0 - 1.0, -1.0, 1.0),
                math.cos(g_ang),
                math.sin(g_ang),
                rangoli_norm,
                _clamp(cues["rangoli_sin"], -1.0, 1.0),
                _clamp(cues["rangoli_cos"], -1.0, 1.0),
                leash_norm,
                _clamp(cues["leash_sin"], -1.0, 1.0),
                _clamp(cues["leash_cos"], -1.0, 1.0),
                bump_norm,
                glass_sig,
                _clamp(2.0 * min(self._inst_spill_risk, 50.0) / 50.0 - 1.0, -1.0, 1.0),
            ]
        )

        assert len(obs) == OBS_DIM
        return _to_obs_array(obs)

    def _build_info(self) -> dict[str, Any]:
        assert self.robot is not None and self.cfg is not None
        gx, gy = self._final_goal()
        goal_dist = math.hypot(gx - self.robot.x, gy - self.robot.y)
        passed = bool(self._goal_reached and self._ep_collisions == 0)
        return {
            "arena": self.cfg.arena_name,
            "curriculum_stage": self.curriculum_stage,
            "hard_seed_tag": self.cfg.hard_seed_tag,
            "step": self._step_count,
            "sim_time_s": round(self.engine.sim_time_s, 2),
            "goal_reached": self._goal_reached,
            "passed": passed,
            "goal_dist_m": round(goal_dist, 3),
            "collisions": self._ep_collisions,
            "collision_cause": self._collision_cause,
            "rangoli_violations": self._ep_rangoli_violations,
            "leash_violations": self._ep_leash_violations,
            "spill_risk_peak": round(self.robot.spill_risk_peak, 2),
            "inst_spill_risk": round(self._inst_spill_risk, 2),
            "shield_interventions": self._ep_shield_triggers,
            "glass_stops": self._ep_glass_stops,
            "lift_spins": self._ep_lift_spins,
            "near_misses_avoided": self._ep_near_misses,
            "distance_m": round(self.robot.distance_traveled_m, 2),
            "soc_pct": self.robot.soc_pct,
            "latency_ticks": self._latency_ticks,
            "episode_return": round(self._ep_return, 3),
        }

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        assert self.robot is not None and self.cfg is not None
        r = self.robot
        cfg = self.cfg

        act_v_norm, act_w_norm = _to_action_pair(action)
        prev_act_v, prev_act_w = self._last_action
        self._last_action = (act_v_norm, act_w_norm)
        self._step_count += 1

        # Optional random HDR sun-glare injection
        if self._random_hdr_time is not None and self.engine.sim_time_s >= self._random_hdr_time:
            self.engine.hdr_blind_timer_s = max(self.engine.hdr_blind_timer_s, 1.0)
            self._random_hdr_time = None

        sub_dt = self.dt / self.SUBSTEPS
        reward = 0.0
        terminated = False
        step_collision = False
        step_rangoli = False
        step_leash = False
        step_bubble_pen = 0.0
        step_over_bump = False
        step_peak_spill = 0.0

        # Cap velocity magnitude to arena's safe design limit
        v_limit = min(self.MAX_V_MPS, cfg.speed_cap_mps)

        for _ in range(self.SUBSTEPS):
            # Push new command into motor latency FIFO (1..4 ticks = 20..80ms real CAN/RS485 delay)
            cmd_v_raw = act_v_norm * v_limit
            cmd_w_raw = act_w_norm * self.MAX_OMEGA_RADS
            self._cmd_queue.append((cmd_v_raw, cmd_w_raw))
            cmd_v, cmd_w = self._cmd_queue[0]

            # Deterministic STM32-style Ultrasonic Hard-Safety Shield (<20ms hardware override)
            emergency_brake = False
            if self.safety_shield:
                u_now = self.engine.compute_ultrasonic_beams(r.x, r.y, r.yaw, max_range=2.5, noise_std=0.0)
                if cmd_v > 0.04:
                    center_d = u_now[0]
                    wing_d = min(u_now[1], u_now[2])
                    if center_d < 0.50 or wing_d < 0.34:
                        cmd_v = 0.0
                        # Only bypass comfort jerk cap when high-speed collision is < 22cm imminent!
                        emergency_brake = (abs(r.v) > 0.85 and center_d < 0.22)
                        self._ep_shield_triggers += 1
                elif cmd_v < -0.04:
                    center_d = u_now[5]
                    wing_d = min(u_now[6], u_now[7])
                    if center_d < 0.50 or wing_d < 0.34:
                        cmd_v = 0.0
                        emergency_brake = (abs(r.v) > 0.85 and center_d < 0.22)
                        self._ep_shield_triggers += 1

            prev_x, prev_y = r.x, r.y
            mu, grade, _ = self.engine.get_floor_properties(r.x, r.y)
            ev_pre = self.engine.check_step_events(prev_x, prev_y, r.x, r.y, r.v)
            over_bump_now = ev_pre["over_speed_breaker"] or ev_pre["over_hose_or_cable"]

            phys_out = self.physics.step(
                r,
                cmd_v=cmd_v,
                cmd_omega=cmd_w,
                dt=sub_dt,
                surface_friction=mu,
                ramp_grade_pct=grade,
                over_speed_breaker=over_bump_now,
                led_on=(self.engine.get_ambient_lux(r.x, r.y) < 300.0),
                emergency_brake=emergency_brake,
            )
            step_peak_spill = max(step_peak_spill, phys_out["inst_spill_risk"])

            # Step Indian micro-hazards & lift/glass doors
            self.engine.step(sub_dt, r.x, r.y, r.v, r.yaw)

            # Track ultrasonic glass door opening stops
            for gd in self.engine.glass_doors:
                if gd.state == "OPENING" and gd.door_id not in self._glass_stop_counted:
                    self._ep_glass_stops += 1
                    self._glass_stop_counted.add(gd.door_id)

            # Check collisions, rangoli, leash, social safety bubbles
            ev = self.engine.check_step_events(prev_x, prev_y, r.x, r.y, r.v)
            step_bubble_pen += ev["social_bubble_penalty"] * sub_dt
            if ev["over_speed_breaker"] or ev["over_hose_or_cable"]:
                step_over_bump = True
            if ev["rangoli_violation"]:
                step_rangoli = True
                self._ep_rangoli_violations += 1
            if ev["leash_violation"]:
                step_leash = True
                self._ep_leash_violations += 1
            if ev["near_miss_avoided"]:
                self._ep_near_misses += 1
            if ev["collision"]:
                step_collision = True
                self._ep_collisions += 1
                self._collision_cause = ev["collision_cause"]
                break

        self._inst_spill_risk = step_peak_spill

        # Track bidirectional lift exit etiquette (Arena 1)
        if self.engine.service_lift is not None:
            in_lift = self.engine.service_lift.robot_inside_cabin(r.x, r.y)
            if in_lift and abs(r.omega) > 0.35:
                self._ep_lift_spins += 1
                reward -= 1.5  # Penalize 180-deg spinning inside narrow lift cabin!
            if not in_lift and r.x > 3.4 and not self._exited_lift_cleanly:
                self._exited_lift_cleanly = True
                if self._ep_lift_spins == 0:
                    reward += 5.0  # Clean 0-deg bidirectional reverse exit bonus!
                self._bidirectional_mode = -1.0  # HydBot can glide smoothly in either direction

        # Dense Progress Reward toward active waypoint & final goal
        tx, ty = self._active_target()
        curr_dist = math.hypot(tx - r.x, ty - r.y)
        progress = self._prev_goal_dist - curr_dist
        reward += 4.0 * progress
        self._prev_goal_dist = curr_dist

        # Advance intermediate waypoints / check final goal (generous intermediate radius so detours flow smoothly!)
        wp_tol = 1.85 if self._wp_idx < len(cfg.waypoints) - 1 else 1.05
        if curr_dist < wp_tol:
            if self._wp_idx < len(cfg.waypoints) - 1:
                self._wp_idx += 1
                reward += 6.0
                ntx, nty = self._active_target()
                self._prev_goal_dist = math.hypot(ntx - r.x, nty - r.y)
            else:
                self._goal_reached = True
                reward += 40.0
                terminated = True

        # Sambar-Safe & Culturally-Safe Penalties
        if step_collision:
            reward -= 50.0
            terminated = True
        if step_rangoli:
            reward -= 15.0
        if step_leash:
            reward -= 25.0
        if step_bubble_pen > 0.0:
            reward -= min(4.0, step_bubble_pen * 1.6)

        # Curry / sambar spill risk & speed-breaker calm-driving shaping
        if step_peak_spill > 18.0:
            reward -= 0.08 * (step_peak_spill - 18.0)
        if step_over_bump and abs(r.v) > 0.55:
            reward -= 2.5 * (abs(r.v) - 0.55)

        # Action smoothness & small time cost
        d_act = abs(act_v_norm - prev_act_v) + abs(act_w_norm - prev_act_w)
        reward -= 0.04 * d_act + 0.03

        truncated = (not terminated) and (self._step_count >= self.max_steps)
        if truncated:
            reward -= 15.0  # Timeout / stuck penalty

        self._ep_return += reward
        obs = self._build_observation()
        info = self._build_info()
        return (obs, float(reward), terminated, truncated, info)

    def render(self) -> str | None:
        if self.robot is None or self.cfg is None:
            return None
        r = self.robot
        tx, ty = self._final_goal()
        dist = math.hypot(tx - r.x, ty - r.y)
        text = (
            f"[{self.cfg.arena_name}] t={self.engine.sim_time_s:5.1f}s "
            f"pos=({r.x:5.2f},{r.y:5.2f}) yaw={math.degrees(r.yaw):6.1f}deg "
            f"v={r.v:+5.2f}m/s spill={r.spill_risk_peak:4.1f} goal_d={dist:5.2f}m "
            f"col={self._ep_collisions} rangoli={self._ep_rangoli_violations} leash={self._ep_leash_violations}"
        )
        if self.render_mode == "ansi":
            return text
        return text


# ---------------------------------------------------------------------------
# Observation-Only Baseline & Expert Drivers (Zero Cheating: 64-dim Obs Only!)
# ---------------------------------------------------------------------------


def _unpack_obs(obs: Any) -> dict[str, Any]:
    """Decode the 64-dim normalized observation back into physical units."""
    radar_d = [((float(obs[2 * i]) + 1.0) * 0.5) * 10.0 for i in range(16)]
    radar_g = [float(obs[2 * i + 1]) for i in range(16)]
    ultra = [((float(obs[32 + i]) + 1.0) * 0.5) * 2.5 for i in range(8)]
    return {
        "radar_d": radar_d,
        "radar_g": radar_g,
        "ultra": ultra,
        "v": float(obs[40]) * DeccanHeightsNavEnv.MAX_V_MPS,
        "omega": float(obs[41]) * DeccanHeightsNavEnv.MAX_OMEGA_RADS,
        "wet_est": float(obs[45]),
        "hdr_blind": float(obs[46]) > 0.0,
        "b1_blackout": float(obs[47]) > 0.0,
        "lift_flag": float(obs[48]),
        "bidir_mode": float(obs[49]),
        "goal_dist": ((float(obs[52]) + 1.0) * 0.5) * 25.0,
        "goal_cos": float(obs[53]),
        "goal_sin": float(obs[54]),
        "rangoli_d": ((float(obs[55]) + 1.0) * 0.5) * 6.0,
        "rangoli_sin": float(obs[56]),
        "rangoli_cos": float(obs[57]),
        "leash_d": ((float(obs[58]) + 1.0) * 0.5) * 6.0,
        "leash_sin": float(obs[59]),
        "leash_cos": float(obs[60]),
        "bump_d": ((float(obs[61]) + 1.0) * 0.5) * 6.0,
        "glass_sig": float(obs[62]) > 0.0,
        "spill_inst": ((float(obs[63]) + 1.0) * 0.5) * 50.0,
    }


class RuleBasedBaselineDriver:
    """
    Classical observation-only reactive navigation baseline for DeccanHeightsNavEnv.
    Uses ONLY the 64-dim egocentric observation (16-sector radar, 8 ultrasonics, goal
    vector, lift/glass flags). Serves as the honest baseline against BC and PPO policies!
    """

    def __init__(self) -> None:
        self._avoid_bias: float = 1.0

    def reset(self) -> None:
        self._avoid_bias = 1.0

    def predict(self, obs: Any, deterministic: bool = True) -> tuple[Any, None]:
        act = self.act(obs)
        return (_to_obs_array(act), None)

    def act(self, obs: Any) -> list[float]:
        s = _unpack_obs(obs)
        goal_ang = math.atan2(s["goal_sin"], s["goal_cos"])

        # Decide forward (+1) vs bidirectional reverse (-1)
        if s["bidir_mode"] < 0.0 and abs(goal_ang) > math.pi * 0.5:
            drive_sign = -1.0
            eff_err = (goal_ang - math.pi + math.pi) % (2.0 * math.pi) - math.pi
            front_u = min(s["ultra"][5], s["ultra"][6], s["ultra"][7])
            front_secs = (8, 7, 9, 6, 10)
            left_clearance = min(s["radar_d"][11], s["radar_d"][12], s["ultra"][4])
            right_clearance = min(s["radar_d"][4], s["radar_d"][5], s["ultra"][3])
        else:
            drive_sign = 1.0
            eff_err = goal_ang
            front_u = min(s["ultra"][0], s["ultra"][1], s["ultra"][2])
            front_secs = (0, 1, 15, 2, 14)
            left_clearance = min(s["radar_d"][2], s["radar_d"][3], s["ultra"][3])
            right_clearance = min(s["radar_d"][13], s["radar_d"][14], s["ultra"][4])

        # Wait cleanly for closed service lift door or frameless glass door
        if s["lift_flag"] < -0.5 and front_u < 1.35:
            return [0.0, 0.0]
        if s["glass_sig"] and front_u < 1.35:
            return [0.0, 0.0]

        # Basic potential-field obstacle repulsion from front radar sectors
        repulse = 0.0
        min_front_d = front_u
        for idx in front_secs:
            d = s["radar_d"][idx]
            g = s["radar_g"][idx]
            if g <= 0.0:
                continue  # Ignore traversable bumps/puddles/rangolis in basic reactive controller
            if idx == front_secs[0] and d < min_front_d:
                min_front_d = d
            if d < 2.2:
                sec_ang = idx * (2.0 * math.pi / 16.0)
                if sec_ang > math.pi:
                    sec_ang -= 2.0 * math.pi
                if drive_sign < 0.0:
                    sec_ang = (sec_ang - math.pi + math.pi) % (2.0 * math.pi) - math.pi
                w = (2.2 - d) / 2.2
                if abs(sec_ang) < 0.15:
                    repulse += (0.75 if left_clearance >= right_clearance else -0.75) * w
                else:
                    repulse += (-0.65 if sec_ang > 0.0 else 0.65) * w

        omega = _clamp(1.25 * eff_err + repulse, -0.95, 0.95)
        speed = 0.80
        if s["bump_d"] < 2.0:
            speed = min(speed, 0.42)
        if s["hdr_blind"] or s["b1_blackout"]:
            speed = min(speed, 0.50)
        if min_front_d < 1.3:
            speed *= max(0.18, (min_front_d - 0.40) / 0.90)
        if front_u < 0.50:
            speed = 0.0
            omega = 0.65 if left_clearance >= right_clearance else -0.65
        if abs(eff_err) > 1.05:
            speed = 0.0

        return [_clamp(drive_sign * speed, -1.0, 1.0), _clamp(omega, -1.0, 1.0)]


class SmoothExpertDriver:
    """
    Calm, culturally-aware, sambar-safe 64-dim observation-only Expert Driver used
    for `--auto-expert` demonstration recording (Behavior Cloning warm-start).

    Enhancements over the naive reactive baseline:
      - Multi-sector gap selection (picks the widest obstacle-free heading toward goal)
      - Proactive Rangoli & Pet-Leash line-segment avoidance using egocentric cues
      - Smooth jerk-friendly speed modulation over speed breakers, hoses, EV cables, and wet marble
      - Early yield for vulnerable actors (toddlers, children, elderly, dogs, cats)
      - Zero-spin bidirectional Service Lift exit & deterministic ultrasonic glass-door stop
    """

    def __init__(self) -> None:
        self._prev_v: float = 0.0
        self._prev_w: float = 0.0
        self._stuck_steps: int = 0
        self._escape_dir: float = 1.0

    def reset(self) -> None:
        self._prev_v = 0.0
        self._prev_w = 0.0
        self._stuck_steps = 0
        self._escape_dir = 1.0

    def predict(self, obs: Any, deterministic: bool = True) -> tuple[Any, None]:
        return (_to_obs_array(self.act(obs)), None)

    def act(self, obs: Any) -> list[float]:
        s = _unpack_obs(obs)
        goal_ang = math.atan2(s["goal_sin"], s["goal_cos"])

        # 1. Bidirectional mode: reverse smoothly out of service lift (and along F12 corridor!) without spinning
        reverse_mode = (s["bidir_mode"] < 0.0) and (abs(goal_ang) > math.pi * 0.42)
        drive_sign = -1.0 if reverse_mode else 1.0
        if reverse_mode:
            eff_goal_ang = (goal_ang - math.pi + math.pi) % (2.0 * math.pi) - math.pi
            front_u_center = s["ultra"][5]
            front_u_wing = min(s["ultra"][6], s["ultra"][7])
            u_left, u_right = s["ultra"][4], s["ultra"][3]
        else:
            eff_goal_ang = goal_ang
            front_u_center = s["ultra"][0]
            front_u_wing = min(s["ultra"][1], s["ultra"][2])
            u_left, u_right = s["ultra"][3], s["ultra"][4]
        front_u = min(front_u_center, front_u_wing + 0.12)

        # 2. Mandatory calm stop for closed service lift door or frameless glass door
        if s["lift_flag"] < -0.5 and front_u_center < 1.55:
            return self._smooth(0.0, 0.0)
        if s["glass_sig"] and front_u_center < 1.55:
            return self._smooth(0.0, 0.0)

        # 3. Evaluate all 16 candidate headings in active hemisphere (DWA-like gap scoring!)
        best_score = -1e9
        best_ang = eff_goal_ang
        min_vulnerable_ahead = 10.0
        # Slight consistent right-hand-traffic tie-breaker prevents symmetric barricade oscillation!
        side_tiebreak = -0.18 if not reverse_mode else 0.05

        for sec in range(16):
            raw_ang = sec * (2.0 * math.pi / 16.0)
            if raw_ang > math.pi:
                raw_ang -= 2.0 * math.pi
            rel_ang = (raw_ang - math.pi + math.pi) % (2.0 * math.pi) - math.pi if reverse_mode else raw_ang
            if abs(rel_ang) > math.radians(105.0):
                continue

            # Only positive danger codes are physical solid obstacles; negative codes are bumps/puddles/rangoli
            d_c = s["radar_d"][sec] if s["radar_g"][sec] > 0.0 else 10.0
            g_c = s["radar_g"][sec]
            d_l = s["radar_d"][(sec + 1) % 16] if s["radar_g"][(sec + 1) % 16] > 0.0 else 10.0
            d_r = s["radar_d"][(sec - 1) % 16] if s["radar_g"][(sec - 1) % 16] > 0.0 else 10.0
            clearance = min(d_c, 0.72 * d_l + 0.45, 0.72 * d_r + 0.45)

            if g_c >= DANGER_HUMAN_ADULT and abs(rel_ang) < math.radians(68.0):
                min_vulnerable_ahead = min(min_vulnerable_ahead, s["radar_d"][sec])

            # Penalize steering toward Rangoli doorstep artwork or invisible Pet Leash segment!
            cultural_pen = 0.0
            if s["rangoli_d"] < 2.2:
                r_ang = math.atan2(s["rangoli_sin"], s["rangoli_cos"])
                if reverse_mode:
                    r_ang = (r_ang - math.pi + math.pi) % (2.0 * math.pi) - math.pi
                ang_diff = abs((rel_ang - r_ang + math.pi) % (2.0 * math.pi) - math.pi)
                if ang_diff < 0.85:
                    cultural_pen += (2.2 - s["rangoli_d"]) * (0.85 - ang_diff) * 6.5

            if s["leash_d"] < 3.6:
                l_ang = math.atan2(s["leash_sin"], s["leash_cos"])
                if reverse_mode:
                    l_ang = (l_ang - math.pi + math.pi) % (2.0 * math.pi) - math.pi
                ang_diff = abs((rel_ang - l_ang + math.pi) % (2.0 * math.pi) - math.pi)
                if ang_diff < 1.25:
                    cultural_pen += (3.6 - s["leash_d"]) * (1.25 - ang_diff) * 7.2

            goal_diff = abs((rel_ang - eff_goal_ang + math.pi) % (2.0 * math.pi) - math.pi)
            vuln_pen = 3.2 * max(0.0, 2.4 - d_c) if g_c >= DANGER_HUMAN_ADULT else 0.0
            tight_pen = 4.6 * max(0.0, 1.45 - clearance)
            score = (
                3.4 * math.cos(goal_diff)
                + 0.75 * min(clearance, 5.5)
                + side_tiebreak * math.sin(rel_ang)
                - tight_pen
                - vuln_pen
                - cultural_pen
            )
            if score > best_score:
                best_score = score
                best_ang = rel_ang

        # Fine continuous steering toward goal when straight-ahead center corridor is clear
        front_idx = 8 if reverse_mode else 0
        front_center_clear = s["radar_d"][front_idx] if s["radar_g"][front_idx] > 0.0 else 10.0
        front_wing_clear = min(
            s["radar_d"][(front_idx + 1) % 16] if s["radar_g"][(front_idx + 1) % 16] > 0.0 else 10.0,
            s["radar_d"][(front_idx - 1) % 16] if s["radar_g"][(front_idx - 1) % 16] > 0.0 else 10.0,
        )
        if (
            front_center_clear > 2.6
            and front_wing_clear > 1.35
            and front_u_center > 1.35
            and s["rangoli_d"] > 1.5
            and s["leash_d"] > 2.6
            and abs(eff_goal_ang) < 0.55
        ):
            steer_ang = eff_goal_ang
        else:
            steer_ang = best_ang

        # Gentle side-wall centering bias ONLY when within 24cm of wall (lets robot hug opposite wall past Rangolis!)
        side_push = 0.0
        if u_left < 0.24 and u_right > 0.30:
            side_push -= 1.15 * (0.24 - u_left)
        elif u_right < 0.24 and u_left > 0.30:
            side_push += 1.15 * (0.24 - u_right)

        # In reverse mode, +omega rotates BOTH +x and -x CCW -> same sign as steer_ang!
        omega_cmd = _clamp(1.45 * steer_ang + side_push, -0.88, 0.88)
        if reverse_mode and s["lift_flag"] > 0.5 and front_u_center > 0.60 and abs(eff_goal_ang) < 0.35:
            omega_cmd = _clamp(0.45 * eff_goal_ang, -0.18, 0.18)

        # 4. Sambar-Safe Smooth Speed Schedule
        speed = 0.96
        if s["wet_est"] > 0.35:
            speed = min(speed, 0.80)
        if s["bump_d"] < 1.8:
            speed = min(speed, 0.34)  # Keeps hot sambar/curry spill risk < 16!
        if s["hdr_blind"] or s["b1_blackout"]:
            speed = min(speed, 0.62)
        if min_vulnerable_ahead < 2.3:
            speed = min(speed, max(0.05, 0.35 * (min_vulnerable_ahead - 0.72)))
        if s["rangoli_d"] < 1.1 or s["leash_d"] < 1.6:
            speed = min(speed, 0.48)
        if front_center_clear < 1.6:
            speed = min(speed, max(0.15, 0.50 * (front_center_clear - 0.42)))
        if front_u_center < 1.25:
            speed = min(speed, max(0.0, 0.70 * (front_u_center - 0.48)))

        # Smooth turn-in-place if solid obstacle directly ahead
        if front_u_center < 0.48 or front_u_wing < 0.28 or front_center_clear < 0.48:
            self._stuck_steps += 1
            if self._stuck_steps > 14:
                self._escape_dir *= -1.0
                self._stuck_steps = 0
            turn_dir = 1.0 if u_left >= u_right else -1.0
            if front_u_center < 0.36:
                return self._smooth(-0.16 * drive_sign, 0.65 * turn_dir * self._escape_dir)
            return self._smooth(0.0, _clamp(omega_cmd if abs(omega_cmd) > 0.25 else 0.65 * turn_dir, -0.85, 0.85))

        if abs(steer_ang) > 1.15:
            return self._smooth(0.0, _clamp(omega_cmd, -0.82, 0.82))

        self._stuck_steps = max(0, self._stuck_steps - 1)
        v_cmd = drive_sign * speed * max(0.32, math.cos(min(1.15, abs(steer_ang))))
        return self._smooth(v_cmd, omega_cmd)

    def _smooth(self, target_v: float, target_w: float) -> list[float]:
        # Smooth slew-rate limiter so Behavior Cloning learns calm, zero-spill motions
        max_dv = 0.26
        max_dw = 0.32
        v = self._prev_v + _clamp(target_v - self._prev_v, -max_dv, max_dv)
        w = self._prev_w + _clamp(target_w - self._prev_w, -max_dw, max_dw)
        self._prev_v = _clamp(v, -1.0, 1.0)
        self._prev_w = _clamp(w, -1.0, 1.0)
        return [self._prev_v, self._prev_w]


if __name__ == "__main__":
    env = DeccanHeightsNavEnv(arena="mixed", curriculum_stage=3, domain_randomization=True, seed=42)
    driver = SmoothExpertDriver()
    for a in ALL_ARENAS:
        obs, info = env.reset(seed=42, options={"arena": a, "curriculum_stage": 3})
        driver.reset()
        total_r = 0.0
        for _ in range(450):
            act = driver.act(obs)
            obs, r, term, trunc, info = env.step(act)
            total_r += r
            if term or trunc:
                break
        print(
            f"[{a}] steps={info['step']} pass={info['passed']} goal={info['goal_reached']} "
            f"col={info['collisions']} ({info['collision_cause']}) rangoli={info['rangoli_violations']} "
            f"leash={info['leash_violations']} spill={info['spill_risk_peak']} ret={total_r:.1f}"
        )
