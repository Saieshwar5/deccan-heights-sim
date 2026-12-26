"""
Gymnasium-Compatible 3D MuJoCo Physics Environment for HydBot-4W (DeccanHeights_Sim).

Features:
  - Supports all 3 Indian gated-society 3D obstacle courses:
      "ramp"          -> exports/mujoco/arena_ramp_course.xml
      "speed_breaker" -> exports/mujoco/arena_speed_breaker_course.xml
      "lift_sill"     -> exports/mujoco/arena_lift_sill_course.xml
      "standalone"    -> exports/mujoco/hydbot_4w.xml
  - Exact Zero-Scrub 4-Wheel Steering (4WS) Ackermann / Counter-Steer / Bidirectional
    Reverse / In-Place Pivot kinematic controller (`compute_4ws_wheel_commands`).
  - Domain Randomization on `reset()`:
      * Dynamic cargo mass across Bays 1-3 (0..25 kg, updating body_mass & inertia via mj_setConst)
      * Floor friction (0.20..0.90) & wet/dry zone toggle
      * Suspension stiffness (+/- 15%) with matched damping
      * Motor command latency (1..4 control ticks)
  - TRUE 3D physical KPIs directly from MuJoCo sensors & contacts:
      * max_pitch_deg, max_roll_deg, tip_over_detected
      * curry_spill_risk (from 3D top-bay Bay 3 accelerometer at z=0.81 m)
      * belly_scrape_contacts & wall_collision_contacts
      * wheel_slip_ratio & energy_wh (from real hub torque * angular velocity)
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    import mujoco

    HAS_MUJOCO = True
except ImportError:  # pragma: no cover
    mujoco = None  # type: ignore[assignment]
    HAS_MUJOCO = False

try:
    import gymnasium as gym
    from gymnasium import spaces

    HAS_GYMNASIUM = True
except ImportError:  # pragma: no cover
    gym = None  # type: ignore[assignment]
    spaces = None  # type: ignore[assignment]
    HAS_GYMNASIUM = False


ROOT_DIR = Path(__file__).resolve().parents[1]
MUJOCO_EXPORT_DIR = ROOT_DIR / "exports" / "mujoco"

COURSE_XML_MAP: dict[str, Path] = {
    "ramp": MUJOCO_EXPORT_DIR / "arena_ramp_course.xml",
    "speed_breaker": MUJOCO_EXPORT_DIR / "arena_speed_breaker_course.xml",
    "lift_sill": MUJOCO_EXPORT_DIR / "arena_lift_sill_course.xml",
    "standalone": MUJOCO_EXPORT_DIR / "hydbot_4w.xml",
}

# Canonical HydBot-4W physical parameters (from config/hydbot_4w_spec.json)
WHEELBASE_M = 0.46
TRACK_WIDTH_M = 0.42
WHEEL_RADIUS_M = 0.12
EMPTY_MASS_KG = 38.0
MAX_PAYLOAD_KG = 25.0
BASE_COMPUTE_POWER_W = 28.0
GRAVITY_MPS2 = 9.81

WHEEL_NAMES = ("fl", "fr", "rl", "rr")
WHEEL_POSITIONS: dict[str, tuple[float, float]] = {
    "fl": (+0.5 * WHEELBASE_M, +0.5 * TRACK_WIDTH_M),
    "fr": (+0.5 * WHEELBASE_M, -0.5 * TRACK_WIDTH_M),
    "rl": (-0.5 * WHEELBASE_M, +0.5 * TRACK_WIDTH_M),
    "rr": (-0.5 * WHEELBASE_M, -0.5 * TRACK_WIDTH_M),
}

# Cargo bay definitions: (body_name, tare_mass_kg, max_payload_kg, half_dims_xyz)
BAY_SPECS: tuple[tuple[str, float, float, tuple[float, float, float]], ...] = (
    ("bay_bottom_heavy", 1.00, 15.0, (0.24, 0.19, 0.105)),
    ("bay_mid_hot_food", 0.75, 5.0, (0.24, 0.19, 0.070)),
    ("bay_top_hot_food", 0.75, 5.0, (0.24, 0.19, 0.065)),
)


@dataclass(frozen=True)
class FourWSCommand:
    """Output of exact zero-scrub 4-Wheel Steering & Drive kinematic solver."""

    steer_rad: dict[str, float]
    wheel_omega_rad_s: dict[str, float]
    wheel_speed_mps: dict[str, float]
    ctrl_vector: list[float]  # [steer_fl, fr, rl, rr, drive_fl, fr, rl, rr]
    mode: str


def compute_4ws_wheel_commands(
    v: float,
    omega: float,
    vy: float = 0.0,
    wheelbase: float = WHEELBASE_M,
    track_width: float = TRACK_WIDTH_M,
    wheel_radius: float = WHEEL_RADIUS_M,
    max_steer_rad: float = 1.55,
    max_wheel_omega: float = 15.0,
    current_steer_rad: dict[str, float] | None = None,
) -> FourWSCommand:
    """
    Exact Zero-Scrub 4-Wheel Independent Steering & Drive (4WS/4WD) kinematic solver.

    Computes the exact contact-patch velocity vector for every wheel:
        v_ix = v  - omega * y_i
        v_iy = vy + omega * x_i

    Automatically wraps steering angles into [-pi/2, +pi/2] and flips wheel angular
    velocity sign for seamless bidirectional reverse driving (zero steering flip when
    reversing straight out of a service lift!) and pure zero-scrub in-place pivoting.

    When `current_steer_rad` is supplied, applies cosine steer-alignment gating so drive
    wheels wait smoothly while steering knuckles slew into a new configuration (e.g.,
    straight -> pivot), eliminating marble/granite tire scrub marks.
    """
    half_l = 0.5 * wheelbase
    half_w = 0.5 * track_width
    coords = {
        "fl": (+half_l, +half_w),
        "fr": (+half_l, -half_w),
        "rl": (-half_l, +half_w),
        "rr": (-half_l, -half_w),
    }

    if abs(v) < 1e-4 and abs(vy) < 1e-4 and abs(omega) < 1e-4:
        zeros = {w: 0.0 for w in WHEEL_NAMES}
        # Hold current steering angle smoothly at zero speed to avoid dry static scrub
        if current_steer_rad is not None:
            steer_hold = {
                w: max(-max_steer_rad, min(max_steer_rad, float(current_steer_rad.get(w, 0.0))))
                for w in WHEEL_NAMES
            }
        else:
            steer_hold = dict(zeros)
        return FourWSCommand(
            steer_rad=steer_hold,
            wheel_omega_rad_s=dict(zeros),
            wheel_speed_mps=dict(zeros),
            ctrl_vector=[steer_hold[w] for w in WHEEL_NAMES] + [0.0, 0.0, 0.0, 0.0],
            mode="idle",
        )

    steer_rad: dict[str, float] = {}
    wheel_speed: dict[str, float] = {}
    wheel_omega: dict[str, float] = {}

    for w in WHEEL_NAMES:
        xi, yi = coords[w]
        vx_i = v - omega * yi
        vy_i = vy + omega * xi
        mag = math.hypot(vx_i, vy_i)
        if mag < 1e-6:
            delta = 0.0
            signed_v = 0.0
        else:
            raw_ang = math.atan2(vy_i, vx_i)
            # Keep steer within [-pi/2, +pi/2] via bidirectional hub motor reversal
            if raw_ang > 0.5 * math.pi:
                delta = raw_ang - math.pi
                signed_v = -mag
            elif raw_ang < -0.5 * math.pi:
                delta = raw_ang + math.pi
                signed_v = -mag
            else:
                delta = raw_ang
                signed_v = +mag

        delta = max(-max_steer_rad, min(max_steer_rad, delta))

        # Optional steer-sync gating to prevent lateral scrub during rapid slew
        if current_steer_rad is not None and w in current_steer_rad:
            err = abs(delta - float(current_steer_rad[w]))
            if err > 0.18:
                signed_v *= max(0.08, math.cos(min(err, 0.5 * math.pi)))

        omega_w = max(-max_wheel_omega, min(max_wheel_omega, signed_v / wheel_radius))
        steer_rad[w] = delta
        wheel_speed[w] = omega_w * wheel_radius
        wheel_omega[w] = omega_w

    # Classify kinematic mode for diagnostics & telemetry
    if abs(vy) > 1e-3:
        mode = "crab_4ws"
    elif abs(v) < 0.03 and abs(omega) >= 1e-4:
        mode = "in_place_pivot"
    elif abs(omega) < 1e-4:
        mode = "reverse" if v < 0.0 else "straight"
    else:
        mode = "ackermann_4ws"

    ctrl_vec = [steer_rad[w] for w in WHEEL_NAMES] + [wheel_omega[w] for w in WHEEL_NAMES]
    return FourWSCommand(
        steer_rad=steer_rad,
        wheel_omega_rad_s=wheel_omega,
        wheel_speed_mps=wheel_speed,
        ctrl_vector=ctrl_vec,
        mode=mode,
    )


def _quat_to_euler(q: tuple[float, float, float, float] | Any) -> tuple[float, float, float]:
    """Convert MuJoCo quaternion (w, x, y, z) to (roll, pitch, yaw) radians (ZYX intrinsic)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def _world_to_body_vec(
    q: tuple[float, float, float, float] | Any,
    v: tuple[float, float, float] | Any,
) -> tuple[float, float, float]:
    """Rotate world-frame 3D vector into body frame using conjugate of quaternion (w, x, y, z)."""
    w, qx, qy, qz = float(q[0]), -float(q[1]), -float(q[2]), -float(q[3])
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    # v' = v + 2 * q_vec x (q_vec x v + w * v)
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    rx = vx + w * tx + (qy * tz - qz * ty)
    ry = vy + w * ty + (qz * tx - qx * tz)
    rz = vz + w * tz + (qx * ty - qy * tx)
    return rx, ry, rz


def _split_payload_across_bays(total_payload_kg: float) -> tuple[float, float, float]:
    """Distribute a total payload (0..25 kg) realistically across Bays 1-3 (15/5/5 max)."""
    p = max(0.0, min(MAX_PAYLOAD_KG, float(total_payload_kg)))
    b1 = min(15.0, p * 0.60)
    b2 = min(5.0, p * 0.20)
    b3 = min(5.0, p * 0.20)
    rem = p - (b1 + b2 + b3)
    if rem > 1e-6:
        add1 = min(15.0 - b1, rem)
        b1 += add1
        rem -= add1
    if rem > 1e-6:
        add2 = min(5.0 - b2, rem)
        b2 += add2
        rem -= add2
    if rem > 1e-6:
        b3 = min(5.0, b3 + rem)
    return (b1, b2, b3)


_EnvBase = gym.Env if HAS_GYMNASIUM else object


class HydBotMuJoCoEnv(_EnvBase):
    """
    Production-ready Gymnasium-compatible 3D MuJoCo physics environment for HydBot-4W.

    Action space (2D):
        [v_cmd_mps, omega_cmd_rad_s] in [-1.35, 1.35] x [-1.2, 1.2]

    Observation space (30D float32):
        0..2:   chassis position [x, y, z] (m)
        3..5:   chassis orientation [roll, pitch_nose_up, yaw] (rad)
        6..8:   chassis body-frame linear velocity [vx, vy, vz] (m/s)
        9..11:  chassis IMU accelerometer [ax, ay, az] (m/s^2)
        12..14: chassis IMU gyro [gx, gy, gz] (rad/s)
        15..17: Bay 3 top hot-food accelerometer [ax, ay, az] (m/s^2)
        18..21: 4 wheel encoder angular velocities [fl, fr, rl, rr] (rad/s)
        22..25: 4 steering joint positions [fl, fr, rl, rr] (rad)
        26..29: 4 suspension slide deflections [fl, fr, rl, rr] (m)
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        course: str = "ramp",
        control_hz: float = 20.0,
        max_episode_steps: int = 800,
        domain_randomization: bool = False,
        render_mode: str | None = None,
        xml_path: str | Path | None = None,
    ) -> None:
        if not HAS_MUJOCO:
            raise RuntimeError(
                "MuJoCo is not installed in the active Python environment. "
                "Install `mujoco` (e.g. in `.venv_gpu`) to simulate HydBotMuJoCoEnv."
            )
        if not HAS_NUMPY:
            raise RuntimeError("NumPy is required to run HydBotMuJoCoEnv.")

        if xml_path is not None:
            resolved_xml = Path(xml_path)
            self.course = course
        else:
            if course not in COURSE_XML_MAP:
                raise ValueError(
                    f"Unknown course '{course}'. Expected one of: {sorted(COURSE_XML_MAP)}"
                )
            self.course = course
            resolved_xml = COURSE_XML_MAP[course]

        if not resolved_xml.exists():
            raise FileNotFoundError(
                f"MJCF file not found: {resolved_xml}. Run `python generator/build_mujoco_models.py` first."
            )

        self.xml_path = resolved_xml
        self.control_hz = float(control_hz)
        self.control_dt = 1.0 / self.control_hz
        self.max_episode_steps = int(max_episode_steps)
        self.domain_randomization = bool(domain_randomization)
        self.render_mode = render_mode

        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        self.sim_dt = float(self.model.opt.timestep)
        self.n_substeps = max(1, int(round(self.control_dt / self.sim_dt)))

        # Gymnasium spaces
        if HAS_GYMNASIUM:
            self.action_space = spaces.Box(
                low=np.array([-1.35, -1.20], dtype=np.float32),
                high=np.array([+1.35, +1.20], dtype=np.float32),
                dtype=np.float32,
            )
            self.observation_space = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(30,),
                dtype=np.float32,
            )

        # Cache model element IDs & baseline parameters for clean reset / DR
        self._cache_model_handles()
        self._baseline_geom_friction = self.model.geom_friction.copy()
        self._baseline_jnt_stiffness = self.model.jnt_stiffness.copy()
        self._baseline_dof_damping = self.model.dof_damping.copy()
        self._baseline_body_mass = self.model.body_mass.copy()
        self._baseline_body_inertia = self.model.body_inertia.copy()

        self._rng = random.Random(42)
        self._renderer: Any = None

        # Runtime state
        self._step_count = 0
        self._sim_time_s = 0.0
        self._latency_ticks = 0
        self._cmd_queue: deque[tuple[float, float, float]] = deque()
        self._active_dr: dict[str, Any] = {}
        # Physical 1st-order liquid-slosh low-pass filter (3.0 Hz cutoff, tau = 53.1 ms) on
        # Bay 3 cup-frame proper acceleration with upright gravity [0, 0, g] subtracted cleanly.
        # Real viscous curry/sambar in an insulated tiffin spill tray responds at ~3 Hz rather
        # than 2 ms (500 Hz) rigid-body contact spikes.
        self._slosh_cutoff_hz = 3.0
        self._slosh_tau_s = 1.0 / (2.0 * math.pi * self._slosh_cutoff_hz)
        self._bay3_net_lpf: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._prev_bay3_net_lpf: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._reset_kpi_accumulators()

    def _cache_model_handles(self) -> None:
        m = self.model
        obj_sensor = mujoco.mjtObj.mjOBJ_SENSOR
        obj_body = mujoco.mjtObj.mjOBJ_BODY
        obj_joint = mujoco.mjtObj.mjOBJ_JOINT
        obj_geom = mujoco.mjtObj.mjOBJ_GEOM
        obj_act = mujoco.mjtObj.mjOBJ_ACTUATOR

        self._sensor_slices: dict[str, tuple[int, int]] = {}
        for i in range(m.nsensor):
            name = mujoco.mj_id2name(m, obj_sensor, i)
            if name:
                adr = int(m.sensor_adr[i])
                dim = int(m.sensor_dim[i])
                self._sensor_slices[name] = (adr, adr + dim)

        self._chassis_body_id = mujoco.mj_name2id(m, obj_body, "hydbot_chassis")
        self._root_jnt_id = mujoco.mj_name2id(m, obj_joint, "hydbot_root_joint")
        self._root_qpos_adr = int(m.jnt_qposadr[self._root_jnt_id])

        self._bay_body_ids: dict[str, int] = {
            name: mujoco.mj_name2id(m, obj_body, name) for name, _, _, _ in BAY_SPECS
        }
        self._susp_jnt_ids: dict[str, int] = {
            w: mujoco.mj_name2id(m, obj_joint, f"susp_{w}_joint") for w in WHEEL_NAMES
        }
        self._susp_dof_ids: dict[str, int] = {
            w: int(m.jnt_dofadr[jid]) for w, jid in self._susp_jnt_ids.items()
        }
        self._steer_act_ids: dict[str, int] = {
            w: mujoco.mj_name2id(m, obj_act, f"act_steer_{w}") for w in WHEEL_NAMES
        }
        self._drive_act_ids: dict[str, int] = {
            w: mujoco.mj_name2id(m, obj_act, f"act_drive_{w}") for w in WHEEL_NAMES
        }

        self._belly_geom_ids: set[int] = set()
        for gname in ("chassis_belly_scrape", "chassis_skid_front", "chassis_skid_rear"):
            gid = mujoco.mj_name2id(m, obj_geom, gname)
            if gid >= 0:
                self._belly_geom_ids.add(int(gid))
        self._upper_geom_id = mujoco.mj_name2id(m, obj_geom, "chassis_upper_col")
        self._wheel_geom_ids = {
            mujoco.mj_name2id(m, obj_geom, f"wheel_{w}_tire") for w in WHEEL_NAMES
        }

        # Categorize environment geoms for wet-toggle and friction randomization
        self._geom_names: dict[int, str] = {}
        self._floor_geom_ids: list[int] = []
        self._wet_toggle_geom_ids: list[int] = []
        for gid in range(m.ngeom):
            gname = mujoco.mj_id2name(m, obj_geom, gid) or f"geom_{gid}"
            self._geom_names[gid] = gname
            if int(m.geom_contype[gid]) == 1 and int(m.geom_priority[gid]) == 1:
                if "wall" not in gname and "curb" not in gname and "jamb" not in gname:
                    self._floor_geom_ids.append(gid)
                if "wet" in gname:
                    self._wet_toggle_geom_ids.append(gid)

    def _sensor(self, name: str) -> Any:
        s0, s1 = self._sensor_slices[name]
        return self.data.sensordata[s0:s1]

    def _reset_kpi_accumulators(self) -> None:
        self._max_pitch_deg = 0.0
        self._max_roll_deg = 0.0
        self._max_abs_yaw_deg = 0.0
        self._tip_over_detected = False
        self._curry_spill_risk = 0.0
        self._curry_spill_samples: list[float] = []
        self._peak_bay3_planar_g = 0.0
        self._peak_bay3_vert_g = 0.0
        self._peak_bay3_jerk = 0.0
        self._belly_scrape_contacts = 0
        self._belly_scrape_events = 0
        self._belly_scrape_geoms: set[str] = set()
        self._in_belly_contact = False
        self._wall_collision_contacts = 0
        self._wall_collision_geoms: set[str] = set()
        self._slip_samples: list[float] = []
        self._peak_wheel_slip_ratio = 0.0
        self._energy_wh = 0.0
        self._mech_energy_wh = 0.0
        self._distance_traveled_m = 0.0
        self._last_xy: tuple[float, float] | None = None
        self._max_z_m = 0.0
        self._min_z_m = 999.0
        self._max_susp_comp_m = 0.0
        self._last_4ws_mode = "idle"

    def set_payload(self, bay1_kg: float = 0.0, bay2_kg: float = 0.0, bay3_kg: float = 0.0) -> float:
        """Dynamically set cargo bay payload masses (kg) and refresh MuJoCo inertia."""
        payloads = (
            max(0.0, min(15.0, float(bay1_kg))),
            max(0.0, min(5.0, float(bay2_kg))),
            max(0.0, min(5.0, float(bay3_kg))),
        )
        for (bay_name, tare_m, _max_m, (hx, hy, hz)), add_m in zip(BAY_SPECS, payloads):
            bid = self._bay_body_ids[bay_name]
            total_m = tare_m + add_m
            lx, ly, lz = 2.0 * hx, 2.0 * hy, 2.0 * hz
            self.model.body_mass[bid] = total_m
            self.model.body_inertia[bid, 0] = total_m * (ly * ly + lz * lz) / 12.0
            self.model.body_inertia[bid, 1] = total_m * (lx * lx + lz * lz) / 12.0
            self.model.body_inertia[bid, 2] = total_m * (lx * lx + ly * ly) / 12.0
        mujoco.mj_setConst(self.model, self.data)
        return float(sum(payloads))

    def set_wet_mode(self, wet: bool) -> dict[str, float]:
        """Toggle realistic monsoon wet vs dry friction on the course's wet-sensitive surfaces."""
        updated: dict[str, float] = {}
        if self.course == "ramp":
            mu_wet_zone = 0.24 if wet else 0.85
            for gid in self._wet_toggle_geom_ids:
                self.model.geom_friction[gid, 0] = mu_wet_zone
                updated[self._geom_names[gid]] = mu_wet_zone
        elif self.course == "lift_sill":
            mu_lobby = 0.22 if wet else 0.62
            for gid in self._wet_toggle_geom_ids:
                self.model.geom_friction[gid, 0] = mu_lobby
                updated[self._geom_names[gid]] = mu_lobby
        elif self.course == "speed_breaker":
            mu_paver = 0.54 if wet else 0.85
            for gid in self._floor_geom_ids:
                gname = self._geom_names[gid]
                if "paver" in gname:
                    self.model.geom_friction[gid, 0] = mu_paver
                    updated[gname] = mu_paver
        return updated

    def set_floor_friction(self, mu: float) -> None:
        """Set sliding friction across all traversable floor/ramp surfaces."""
        mu_clamped = max(0.15, min(1.20, float(mu)))
        for gid in self._floor_geom_ids:
            self.model.geom_friction[gid, 0] = mu_clamped

    def set_suspension_scale(self, stiffness_scale: float) -> None:
        """Scale suspension spring stiffness & sqrt-matched damping on all 4 corners."""
        scale = max(0.5, min(1.8, float(stiffness_scale)))
        damp_scale = math.sqrt(scale)
        for w in WHEEL_NAMES:
            jid = self._susp_jnt_ids[w]
            did = self._susp_dof_ids[w]
            self.model.jnt_stiffness[jid] = self._baseline_jnt_stiffness[jid] * scale
            self.model.dof_damping[did] = self._baseline_dof_damping[did] * damp_scale

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        if HAS_GYMNASIUM:
            super().reset(seed=seed)  # type: ignore[misc]
        if seed is not None:
            self._rng.seed(seed)

        opts = dict(options or {})

        # Restore baseline model constants
        self.model.geom_friction[:] = self._baseline_geom_friction
        self.model.jnt_stiffness[:] = self._baseline_jnt_stiffness
        self.model.dof_damping[:] = self._baseline_dof_damping
        self.model.body_mass[:] = self._baseline_body_mass
        self.model.body_inertia[:] = self._baseline_body_inertia

        # Domain Randomization (overridable by deterministic `options`)
        dr_active = bool(opts.get("domain_randomization", self.domain_randomization))
        if "bay_payloads_kg" in opts:
            b1, b2, b3 = opts["bay_payloads_kg"]
        elif "payload_kg" in opts:
            b1, b2, b3 = _split_payload_across_bays(float(opts["payload_kg"]))
        elif dr_active:
            b1 = self._rng.uniform(0.0, 15.0)
            b2 = self._rng.uniform(0.0, 5.0)
            b3 = self._rng.uniform(0.0, 5.0)
        else:
            b1, b2, b3 = (0.0, 0.0, 0.0)
        total_payload = self.set_payload(b1, b2, b3)

        if "floor_friction" in opts:
            applied_mu: float | str = float(opts["floor_friction"])
            self.set_floor_friction(applied_mu)
        elif "wet_surface" in opts:
            wet_flag = bool(opts["wet_surface"])
            self.set_wet_mode(wet_flag)
            applied_mu = "wet" if wet_flag else "dry"
        elif dr_active:
            applied_mu = self._rng.uniform(0.20, 0.90)
            self.set_floor_friction(applied_mu)
        else:
            applied_mu = "nominal_xml"

        if "susp_stiffness_scale" in opts:
            susp_scale = float(opts["susp_stiffness_scale"])
        elif dr_active:
            susp_scale = self._rng.uniform(0.85, 1.15)
        else:
            susp_scale = 1.0
        self.set_suspension_scale(susp_scale)

        if "motor_latency_ticks" in opts:
            self._latency_ticks = max(0, int(opts["motor_latency_ticks"]))
        elif dr_active:
            self._latency_ticks = self._rng.randint(1, 4)
        else:
            self._latency_ticks = 0

        # Reset kinematic state & spawn pose
        mujoco.mj_resetData(self.model, self.data)
        spawn_x, spawn_y, spawn_yaw = (0.0, 0.0, 0.0)
        if self.course == "ramp" and opts.get("lane") == "1_8":
            spawn_y = 4.0
        if "spawn_xy_yaw" in opts:
            spawn_x, spawn_y, spawn_yaw = (float(v) for v in opts["spawn_xy_yaw"])

        spawn_z = float(opts.get("spawn_z", 0.020))
        qadr = self._root_qpos_adr
        self.data.qpos[qadr + 0] = spawn_x
        self.data.qpos[qadr + 1] = spawn_y
        self.data.qpos[qadr + 2] = spawn_z
        half_yaw = 0.5 * spawn_yaw
        self.data.qpos[qadr + 3] = math.cos(half_yaw)
        self.data.qpos[qadr + 4] = 0.0
        self.data.qpos[qadr + 5] = 0.0
        self.data.qpos[qadr + 6] = math.sin(half_yaw)
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # Quiet suspension settling (0.30 s) so initial drop doesn't pollute spill/KPIs
        settle_steps = int(opts.get("settle_substeps", 150))
        for _ in range(settle_steps):
            mujoco.mj_step(self.model, self.data)

        self._step_count = 0
        self._sim_time_s = 0.0
        self._cmd_queue = deque([(0.0, 0.0, 0.0)] * self._latency_ticks)
        self._reset_kpi_accumulators()

        pos = self._sensor("chassis_pos")
        self._last_xy = (float(pos[0]), float(pos[1]))
        self._max_z_m = float(pos[2])
        self._min_z_m = float(pos[2])
        b3a = self._sensor("bay3_curry_accel")
        init_net = (float(b3a[0]), float(b3a[1]), float(b3a[2]) - GRAVITY_MPS2)
        self._bay3_net_lpf = init_net
        self._prev_bay3_net_lpf = init_net

        self._active_dr = {
            "total_mass_kg": round(EMPTY_MASS_KG + total_payload, 2),
            "payload_kg": round(total_payload, 2),
            "bay_payloads_kg": [round(b1, 2), round(b2, 2), round(b3, 2)],
            "floor_friction": round(applied_mu, 3) if isinstance(applied_mu, float) else applied_mu,
            "susp_stiffness_scale": round(susp_scale, 3),
            "motor_latency_ticks": self._latency_ticks,
            "spawn_xy_yaw": [round(spawn_x, 3), round(spawn_y, 3), round(spawn_yaw, 4)],
        }

        obs = self._get_obs()
        info = {"domain_params": dict(self._active_dr), "kpis": self.get_kpis()}
        return obs, info

    def _current_steer_dict(self) -> dict[str, float]:
        return {w: float(self._sensor(f"steer_pos_{w}")[0]) for w in WHEEL_NAMES}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Execute one Gymnasium control step with action = [v_cmd_mps, omega_cmd_rad_s]."""
        v_cmd = float(action[0])
        omega_cmd = float(action[1])
        vy_cmd = float(action[2]) if len(action) >= 3 else 0.0
        return self.step_twist(v_cmd, omega_cmd, vy_cmd=vy_cmd)

    def step_twist(
        self,
        v_cmd: float,
        omega_cmd: float,
        vy_cmd: float = 0.0,
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Step the 3D physics world with chassis twist command (v_cmd, omega_cmd, optional vy_cmd)."""
        v_clamped = max(-1.35, min(1.35, float(v_cmd)))
        w_clamped = max(-1.20, min(1.20, float(omega_cmd)))
        vy_clamped = max(-0.50, min(0.50, float(vy_cmd)))

        # Apply motor latency FIFO queue (1..4 ticks under DR)
        if self._latency_ticks > 0:
            self._cmd_queue.append((v_clamped, w_clamped, vy_clamped))
            v_exec, w_exec, vy_exec = self._cmd_queue.popleft()
        else:
            v_exec, w_exec, vy_exec = v_clamped, w_clamped, vy_clamped

        # Substep accumulators for physical 4.0 Hz liquid-slosh 1st-order LPF & energy
        slosh_alpha = self.sim_dt / (self._slosh_tau_s + self.sim_dt)
        fx, fy, fz = self._bay3_net_lpf
        sub_peak_planar_g = 0.0
        sub_peak_vert_g = 0.0
        step_energy_wh = 0.0

        for _ in range(self.n_substeps):
            curr_steer = self._current_steer_dict()
            cmd_4ws = compute_4ws_wheel_commands(
                v_exec,
                w_exec,
                vy=vy_exec,
                current_steer_rad=curr_steer,
            )
            self._last_4ws_mode = cmd_4ws.mode
            self.data.ctrl[:8] = cmd_4ws.ctrl_vector

            mujoco.mj_step(self.model, self.data)
            self._sim_time_s += self.sim_dt

            # Orientation & tip-over check
            quat = self._sensor("chassis_quat")
            roll, pitch, yaw = _quat_to_euler(quat)
            roll_deg = abs(math.degrees(roll))
            pitch_deg = abs(math.degrees(pitch))
            yaw_deg = abs(math.degrees(yaw))
            if pitch_deg > self._max_pitch_deg:
                self._max_pitch_deg = pitch_deg
            if roll_deg > self._max_roll_deg:
                self._max_roll_deg = roll_deg
            if yaw_deg > self._max_abs_yaw_deg:
                self._max_abs_yaw_deg = yaw_deg

            pos = self._sensor("chassis_pos")
            z_curr = float(pos[2])
            if z_curr > self._max_z_m:
                self._max_z_m = z_curr
            if z_curr < self._min_z_m:
                self._min_z_m = z_curr
            if pitch_deg > 35.0 or roll_deg > 30.0 or z_curr < -0.20:
                self._tip_over_detected = True

            # Bay 3 curry accelerometer (proper acceleration in cup frame at z = 0.81 m).
            # Subtract upright cup gravity [0, 0, +g] so flat rest = [0, 0, 0] while pitch/roll
            # tilts naturally project gravity tangentially into (ax, ay) and vertical heave/airtime
            # appears in (az - g). Pass through 4.0 Hz first-order liquid-slosh low-pass filter!
            b3 = self._sensor("bay3_curry_accel")
            nx = float(b3[0])
            ny = float(b3[1])
            nz = float(b3[2]) - GRAVITY_MPS2
            fx += slosh_alpha * (nx - fx)
            fy += slosh_alpha * (ny - fy)
            fz += slosh_alpha * (nz - fz)
            planar_g = math.hypot(fx, fy) / GRAVITY_MPS2
            vert_g = abs(fz) / GRAVITY_MPS2
            if planar_g > sub_peak_planar_g:
                sub_peak_planar_g = planar_g
            if vert_g > sub_peak_vert_g:
                sub_peak_vert_g = vert_g

            # Suspension peak compression
            for w in WHEEL_NAMES:
                sc = float(self._sensor(f"susp_pos_{w}")[0])
                if sc > self._max_susp_comp_m:
                    self._max_susp_comp_m = sc

            # Contact inspection: belly/skid scrapes & upper-body wall collisions
            belly_hit_now = False
            for ci in range(int(self.data.ncon)):
                con = self.data.contact[ci]
                g1, g2 = int(con.geom1), int(con.geom2)
                if g1 in self._belly_geom_ids or g2 in self._belly_geom_ids:
                    other = g2 if g1 in self._belly_geom_ids else g1
                    self._belly_scrape_contacts += 1
                    self._belly_scrape_geoms.add(self._geom_names.get(other, str(other)))
                    belly_hit_now = True
                elif g1 == self._upper_geom_id or g2 == self._upper_geom_id:
                    other = g2 if g1 == self._upper_geom_id else g1
                    self._wall_collision_contacts += 1
                    self._wall_collision_geoms.add(self._geom_names.get(other, str(other)))
            if belly_hit_now and not self._in_belly_contact:
                self._belly_scrape_events += 1
            self._in_belly_contact = belly_hit_now

            # True mechanical & electrical energy from MuJoCo actuator forces * joint speeds
            p_mech = 0.0
            for w in WHEEL_NAMES:
                tau = float(self._sensor(f"drive_trq_{w}")[0])
                w_vel = float(self._sensor(f"wheel_vel_{w}")[0])
                p_mech += abs(tau * w_vel)
            p_steer = 0.0
            for w in WHEEL_NAMES:
                aid = self._steer_act_ids[w]
                tau_s = float(self.data.actuator_force[aid])
                w_s = float(self.data.actuator_velocity[aid])
                p_steer += abs(tau_s * w_s)
            p_elec = BASE_COMPUTE_POWER_W + (p_mech / 0.78) + (p_steer / 0.70) + (8.0 if p_mech > 0.5 else 0.0)
            self._mech_energy_wh += p_mech * (self.sim_dt / 3600.0)
            d_wh = p_elec * (self.sim_dt / 3600.0)
            self._energy_wh += d_wh
            step_energy_wh += d_wh

        # Control-rate filtered slosh jerk & physical curry spill risk (0..100).
        # Gentle tilts stay well inside the insulated tiffin freeboard (< 35), while combined
        # high-speed horizontal whip + vertical unweighting/slam surges quadratically (> 55).
        self._bay3_net_lpf = (fx, fy, fz)
        pax, pay, paz = self._prev_bay3_net_lpf
        jerk_3d = math.sqrt(
            (fx - pax) ** 2 + (fy - pay) ** 2 + (fz - paz) ** 2
        ) / self.control_dt
        self._prev_bay3_net_lpf = (fx, fy, fz)

        self._peak_bay3_planar_g = max(self._peak_bay3_planar_g, sub_peak_planar_g)
        self._peak_bay3_vert_g = max(self._peak_bay3_vert_g, sub_peak_vert_g)
        self._peak_bay3_jerk = max(self._peak_bay3_jerk, jerk_3d)

        slosh_g = math.hypot(sub_peak_planar_g, 0.90 * sub_peak_vert_g)
        inst_spill = min(
            100.0,
            12.0 * sub_peak_planar_g
            + 15.0 * sub_peak_vert_g
            + 16.0 * (slosh_g ** 2)
            + 0.12 * min(jerk_3d, 35.0),
        )
        self._curry_spill_samples.append(inst_spill)
        if inst_spill > self._curry_spill_risk:
            self._curry_spill_risk = inst_spill

        # Wheel slip ratio: compare body longitudinal speed vs projected wheel peripheral speed
        quat_end = self._sensor("chassis_quat")
        linvel_w = self._sensor("chassis_linvel")
        vx_body, vy_body, _ = _world_to_body_vec(quat_end, linvel_w)
        wheel_vx_list = []
        for w in WHEEL_NAMES:
            w_vel = float(self._sensor(f"wheel_vel_{w}")[0])
            s_pos = float(self._sensor(f"steer_pos_{w}")[0])
            wheel_vx_list.append(w_vel * WHEEL_RADIUS_M * math.cos(s_pos))
        mean_wheel_vx = sum(wheel_vx_list) / 4.0
        denom = max(abs(mean_wheel_vx), abs(vx_body), 0.15)
        if max(abs(mean_wheel_vx), abs(vx_body)) > 0.08:
            slip = min(1.0, abs(mean_wheel_vx - vx_body) / denom)
        else:
            slip = 0.0
        self._slip_samples.append(slip)
        if slip > self._peak_wheel_slip_ratio:
            self._peak_wheel_slip_ratio = slip

        # Distance traveled
        pos_end = self._sensor("chassis_pos")
        curr_xy = (float(pos_end[0]), float(pos_end[1]))
        if self._last_xy is not None:
            self._distance_traveled_m += math.hypot(
                curr_xy[0] - self._last_xy[0], curr_xy[1] - self._last_xy[1]
            )
        self._last_xy = curr_xy

        self._step_count += 1
        terminated = bool(self._tip_over_detected)
        truncated = bool(self._step_count >= self.max_episode_steps)

        # Clean RL reward shaping (progress - spill penalty - slip penalty - belly/wall penalty)
        reward = (
            0.5 * vx_body
            - 0.02 * inst_spill
            - 0.50 * slip
            - (5.0 if self._in_belly_contact else 0.0)
            - (50.0 if self._tip_over_detected else 0.0)
        )

        obs = self._get_obs()
        info = {
            "sim_time_s": round(self._sim_time_s, 3),
            "inst_spill_risk": round(inst_spill, 2),
            "inst_wheel_slip": round(slip, 4),
            "step_energy_wh": round(step_energy_wh, 6),
            "vx_body_mps": round(vx_body, 3),
            "vy_body_mps": round(vy_body, 3),
            "4ws_mode": self._last_4ws_mode,
            "kpis": self.get_kpis(),
        }
        return obs, float(reward), terminated, truncated, info

    def _get_obs(self) -> Any:
        pos = self._sensor("chassis_pos")
        quat = self._sensor("chassis_quat")
        roll, pitch, yaw = _quat_to_euler(quat)
        linvel_w = self._sensor("chassis_linvel")
        vx_b, vy_b, vz_b = _world_to_body_vec(quat, linvel_w)
        imu_a = self._sensor("chassis_accel")
        imu_g = self._sensor("chassis_gyro")
        b3_a = self._sensor("bay3_curry_accel")
        w_vels = [float(self._sensor(f"wheel_vel_{w}")[0]) for w in WHEEL_NAMES]
        s_pos = [float(self._sensor(f"steer_pos_{w}")[0]) for w in WHEEL_NAMES]
        susp_p = [float(self._sensor(f"susp_pos_{w}")[0]) for w in WHEEL_NAMES]

        obs_list = [
            float(pos[0]), float(pos[1]), float(pos[2]),
            roll, -pitch, yaw,  # nose-up positive pitch
            vx_b, vy_b, vz_b,
            float(imu_a[0]), float(imu_a[1]), float(imu_a[2]),
            float(imu_g[0]), float(imu_g[1]), float(imu_g[2]),
            float(b3_a[0]), float(b3_a[1]), float(b3_a[2]),
            *w_vels,
            *s_pos,
            *susp_p,
        ]
        return np.asarray(obs_list, dtype=np.float32)

    def get_kpis(self) -> dict[str, Any]:
        """Return full 3D physical validation KPIs computed directly from MuJoCo sensors."""
        pos = self._sensor("chassis_pos")
        quat = self._sensor("chassis_quat")
        roll, pitch, yaw = _quat_to_euler(quat)
        if self._curry_spill_samples:
            sorted_spill = sorted(self._curry_spill_samples)
            p95_idx = min(len(sorted_spill) - 1, int(0.95 * len(sorted_spill)))
            spill_p95 = sorted_spill[p95_idx]
        else:
            spill_p95 = 0.0

        mean_slip = (
            sum(self._slip_samples) / len(self._slip_samples) if self._slip_samples else 0.0
        )
        return {
            "course": self.course,
            "sim_time_s": round(self._sim_time_s, 3),
            "final_pos_xyz": [round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(pos[2]), 3)],
            "final_yaw_deg": round(math.degrees(yaw), 2),
            "final_pitch_deg": round(-math.degrees(pitch), 2),
            "final_roll_deg": round(math.degrees(roll), 2),
            "max_pitch_deg": round(self._max_pitch_deg, 2),
            "max_roll_deg": round(self._max_roll_deg, 2),
            "max_abs_yaw_deg": round(self._max_abs_yaw_deg, 2),
            "tip_over_detected": bool(self._tip_over_detected),
            "curry_spill_risk": round(self._curry_spill_risk, 2),
            "curry_spill_risk_p95": round(spill_p95, 2),
            "peak_bay3_planar_g": round(self._peak_bay3_planar_g, 3),
            "peak_bay3_vert_g": round(self._peak_bay3_vert_g, 3),
            "peak_bay3_jerk_mps3": round(self._peak_bay3_jerk, 2),
            "belly_scrape_contacts": int(self._belly_scrape_contacts),
            "belly_scrape_events": int(self._belly_scrape_events),
            "belly_scrape_geoms": sorted(self._belly_scrape_geoms),
            "wall_collision_contacts": int(self._wall_collision_contacts),
            "wall_collision_geoms": sorted(self._wall_collision_geoms),
            "wheel_slip_ratio": round(mean_slip, 4),
            "peak_wheel_slip_ratio": round(self._peak_wheel_slip_ratio, 4),
            "energy_wh": round(self._energy_wh, 4),
            "mech_energy_wh": round(self._mech_energy_wh, 4),
            "distance_traveled_m": round(self._distance_traveled_m, 3),
            "max_z_m": round(self._max_z_m, 3),
            "max_susp_compression_mm": round(self._max_susp_comp_m * 1000.0, 2),
        }

    def render(self) -> Any:
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        self._renderer.update_scene(self.data, camera="track_side_cam")
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
