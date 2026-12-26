"""
Automated MuJoCo 4.2.0 v5 Rough-Floor, Sand/Gravel & Stair-Cliff Validation Suite
for HydBot-4W (DeccanHeights_Sim v5).

Runs 8 live 3D rigid-body MuJoCo stress tests + 4 physical contrast diagnostics across
the two new v5 obstacle courses:
  - exports/mujoco/arena_rough_paver_sand_course.xml (Zones A-D)
  - exports/mujoco/arena_stair_cliff_course.xml (Elevated Podium + 5-step Stairs + 15 cm Curb)

8 Required Live Stress Tests:
  1. rough_broken_pavers_slow_060mps     (48 kg, 0 scrapes, 3 Hz spill < 35, stable yaw)
  2. rough_broken_pavers_fast_130mps     (63 kg, higher vibration/spill than slow crossing)
  3. gravel_mud_soil_traction_mu034      (63 kg loaded crossing mu=0.34 soil/gravel + 1.5 cm ridges)
  4. unpainted_8cm_concrete_bump_050mps  (48 kg smooth crossing + steer around skateboard & chappal)
  5. soapy_carwash_epoxy_mu016_ebrake    (48 kg ultra-slick mu=0.16 zero-spin straight e-brake)
  6. staircase_cliff_stop_dry_63kg       (63 kg dry granite -> <20 ms STM32 cliff halt, 0 fall)
  7. staircase_cliff_stop_wet_mu022_63kg (63 kg wet mu=0.22 granite -> <20 ms STM32 halt, 0 fall)
  8. lateral_podium_curb_cliff_guard     (63 kg 15 cm unfenced side curb -> <20 ms halt, 0 tip-over)

Exports structured report: exports/mujoco/mujoco_v5_validation_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sim_core.mujoco_env import (
    BASE_COMPUTE_POWER_W,
    GRAVITY_MPS2,
    HAS_GYMNASIUM,
    HAS_MUJOCO,
    WHEEL_NAMES,
    WHEEL_POSITIONS,
    WHEEL_RADIUS_M,
    HydBotMuJoCoEnv,
    _quat_to_euler,
    _world_to_body_vec,
    compute_4ws_wheel_commands,
)

if HAS_MUJOCO:
    import mujoco  # type: ignore[import-not-found]

ROUGH_COURSE_XML = ROOT_DIR / "exports" / "mujoco" / "arena_rough_paver_sand_course.xml"
STAIR_COURSE_XML = ROOT_DIR / "exports" / "mujoco" / "arena_stair_cliff_course.xml"
REPORT_PATH = ROOT_DIR / "exports" / "mujoco" / "mujoco_v5_validation_report.json"

CLIFF_SENSOR_NAMES = ("cliff_fl", "cliff_fr", "cliff_rl", "cliff_rr")
CLIFF_THRESHOLD_M = 0.32
CLIFF_CUTOFF_FALLBACK_M = 3.00  # MuJoCo returns -1.0 when ray exceeds cutoff (open abyss)


def _wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _ramp_velocity(v_curr: float, v_target: float, max_accel: float, dt: float) -> float:
    dv = v_target - v_curr
    max_dv = max_accel * dt
    if abs(dv) <= max_dv:
        return v_target
    return v_curr + math.copysign(max_dv, dv)


def _lane_keep_omega(
    y: float,
    yaw: float,
    y_target: float,
    v_cmd: float,
    k_y: float = 0.85,
    k_yaw: float = 2.0,
) -> float:
    if abs(v_cmd) < 0.03:
        return max(-0.8, min(0.8, -k_yaw * _wrap_angle(yaw)))
    direction = 1.0 if v_cmd > 0.0 else -1.0
    yaw_des = max(-0.35, min(0.35, -direction * k_y * (y - y_target)))
    yaw_err = _wrap_angle(yaw_des - yaw)
    return max(-1.0, min(1.0, k_yaw * yaw_err))


class HydBotV5Env(HydBotMuJoCoEnv):
    """
    v5 extension of HydBotMuJoCoEnv (non-invasive subclass) adding:
      - Downward cliff rangefinder telemetry (`cliff_fl/fr/rl/rr`)
      - Hardware-rate (500 Hz / 2 ms substep, 2-sample = 4 ms debounce < 20 ms)
        STM32 cliff emergency halt interrupt
      - IMU vibration RMS & exact 4-wheel world envelope tracking
    """

    def __init__(
        self,
        course: str,
        xml_path: Path,
        control_hz: float = 20.0,
        max_episode_steps: int = 800,
        enable_cliff_guard: bool = False,
        cliff_threshold_m: float = CLIFF_THRESHOLD_M,
        cliff_debounce_substeps: int = 2,
    ) -> None:
        super().__init__(
            course=course,
            control_hz=control_hz,
            max_episode_steps=max_episode_steps,
            domain_randomization=False,
            xml_path=xml_path,
        )
        self.enable_cliff_guard = bool(enable_cliff_guard)
        self.cliff_threshold_m = float(cliff_threshold_m)
        self.cliff_debounce_substeps = max(1, int(cliff_debounce_substeps))
        self._reset_v5_telemetry()

    def _reset_v5_telemetry(self) -> None:
        self._cliff_breach_count = 0
        self._cliff_first_breach_time_s: float | None = None
        self._cliff_estop_latched = False
        self._cliff_estop_time_s: float | None = None
        self._cliff_trigger_sensor: str | None = None
        self._cliff_trigger_reading_m: float | None = None
        self._cliff_trigger_pos_xyz: list[float] | None = None
        self._cliff_trigger_speed_mps: float = 0.0
        self._cliff_flat_samples: list[float] = []
        self._cliff_max_reading_m = 0.0
        self._cliff_min_reading_m = 999.0

        self._imu_az_sq_sum = 0.0
        self._imu_axy_sq_sum = 0.0
        self._imu_sample_count = 0

        self._max_wheel_x_m = -999.0
        self._max_wheel_y_m = -999.0
        self._min_wheel_y_m = 999.0
        self._spawn_surface_z = 0.0
        self._fall_detected = False
        self._wheel_hit_geoms: set[str] = set()

    def set_geom_friction_by_substr(self, substr: str, mu: float) -> list[str]:
        """Set sliding friction on all geoms whose name contains `substr`."""
        updated: list[str] = []
        for gid, gname in self._geom_names.items():
            if substr in gname:
                self.model.geom_friction[gid, 0] = float(mu)
                updated.append(gname)
        return updated

    def read_cliff_sensors(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for name in CLIFF_SENSOR_NAMES:
            if name in self._sensor_slices:
                raw = float(self._sensor(name)[0])
                out[name] = CLIFF_CUTOFF_FALLBACK_M if raw < 0.0 else raw
        return out

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        opts = dict(options or {})
        obs, info = super().reset(seed=seed, options=opts)
        self._reset_v5_telemetry()
        self._spawn_surface_z = float(self._sensor("chassis_pos")[2])

        # Optionally apply per-geom friction overrides AFTER baseline reset
        geom_frictions = opts.get("geom_frictions")
        if isinstance(geom_frictions, dict):
            for substr, mu_val in geom_frictions.items():
                self.set_geom_friction_by_substr(substr, float(mu_val))

        # Capture clean initial flat cliff readings right after settle
        init_cliff = self.read_cliff_sensors()
        info["initial_cliff_m"] = {k: round(v, 4) for k, v in init_cliff.items()}
        return obs, info

    def _update_wheel_world_bounds(self) -> None:
        pos = self._sensor("chassis_pos")
        quat = self._sensor("chassis_quat")
        _, _, yaw = _quat_to_euler(quat)
        cx, cy = float(pos[0]), float(pos[1])
        c_y, s_y = math.cos(yaw), math.sin(yaw)
        for w, (wx_local, wy_local) in WHEEL_POSITIONS.items():
            wx_world = cx + c_y * wx_local - s_y * wy_local
            wy_world = cy + s_y * wx_local + c_y * wy_local
            if wx_world > self._max_wheel_x_m:
                self._max_wheel_x_m = wx_world
            if wy_world > self._max_wheel_y_m:
                self._max_wheel_y_m = wy_world
            if wy_world < self._min_wheel_y_m:
                self._min_wheel_y_m = wy_world

    def step_twist(
        self,
        v_cmd: float,
        omega_cmd: float,
        vy_cmd: float = 0.0,
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """
        Identical physics loop to HydBotMuJoCoEnv.step_twist, augmented with:
          - 500 Hz (2 ms) STM32 cliff rangefinder interrupt & active zero-scrub e-brake
          - IMU vibration RMS & 4-wheel world edge tracking
        """
        v_clamped = max(-1.35, min(1.35, float(v_cmd)))
        w_clamped = max(-1.20, min(1.20, float(omega_cmd)))
        vy_clamped = max(-0.50, min(0.50, float(vy_cmd)))

        if self._latency_ticks > 0:
            self._cmd_queue.append((v_clamped, w_clamped, vy_clamped))
            v_exec, w_exec, vy_exec = self._cmd_queue.popleft()
        else:
            v_exec, w_exec, vy_exec = v_clamped, w_clamped, vy_clamped

        slosh_alpha = self.sim_dt / (self._slosh_tau_s + self.sim_dt)
        fx, fy, fz = self._bay3_net_lpf
        sub_peak_planar_g = 0.0
        sub_peak_vert_g = 0.0
        step_energy_wh = 0.0

        for _ in range(self.n_substeps):
            # --- STM32 500 Hz (2 ms) Hardware Cliff Interrupt ---
            cliff_now = self.read_cliff_sensors()
            max_sensor_name = max(cliff_now, key=lambda k: cliff_now[k])
            max_reading = cliff_now[max_sensor_name]
            min_reading = min(cliff_now.values())
            if max_reading > self._cliff_max_reading_m:
                self._cliff_max_reading_m = max_reading
            if min_reading < self._cliff_min_reading_m:
                self._cliff_min_reading_m = min_reading
            if not self._cliff_estop_latched and max_reading < self.cliff_threshold_m:
                self._cliff_flat_samples.append(sum(cliff_now.values()) / len(cliff_now))

            if self.enable_cliff_guard and not self._cliff_estop_latched:
                if max_reading > self.cliff_threshold_m:
                    if self._cliff_breach_count == 0:
                        self._cliff_first_breach_time_s = self._sim_time_s
                    self._cliff_breach_count += 1
                    if self._cliff_breach_count >= self.cliff_debounce_substeps:
                        self._cliff_estop_latched = True
                        self._cliff_estop_time_s = self._sim_time_s
                        self._cliff_trigger_sensor = max_sensor_name
                        self._cliff_trigger_reading_m = max_reading
                        pos_t = self._sensor("chassis_pos")
                        self._cliff_trigger_pos_xyz = [
                            round(float(pos_t[0]), 4),
                            round(float(pos_t[1]), 4),
                            round(float(pos_t[2]), 4),
                        ]
                        lv_t = self._sensor("chassis_linvel")
                        self._cliff_trigger_speed_mps = math.hypot(float(lv_t[0]), float(lv_t[1]))
                else:
                    self._cliff_breach_count = 0
                    self._cliff_first_breach_time_s = None

            curr_steer = self._current_steer_dict()
            if self._cliff_estop_latched:
                # Active STM32 regenerative hard-stop: hold current steering (zero scrub / zero spin!)
                # and command 0.0 rad/s on all 4 hub drive velocity actuators immediately.
                self.data.ctrl[:4] = [curr_steer[w] for w in WHEEL_NAMES]
                self.data.ctrl[4:8] = [0.0, 0.0, 0.0, 0.0]
                self._last_4ws_mode = "stm32_cliff_estop"
            else:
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

            # Orientation & tip-over / fall checks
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
            if (self._spawn_surface_z - z_curr) > 0.08:
                self._fall_detected = True
            if pitch_deg > 35.0 or roll_deg > 30.0 or z_curr < -0.20:
                self._tip_over_detected = True

            self._update_wheel_world_bounds()

            # IMU vibration RMS (body-frame proper accel with upright gravity removed)
            imu_a = self._sensor("chassis_accel")
            iax = float(imu_a[0])
            iay = float(imu_a[1])
            iaz = float(imu_a[2]) - GRAVITY_MPS2
            self._imu_axy_sq_sum += iax * iax + iay * iay
            self._imu_az_sq_sum += iaz * iaz
            self._imu_sample_count += 1

            # Bay 3 3.0 Hz liquid-slosh accelerometer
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

            for w in WHEEL_NAMES:
                sc = float(self._sensor(f"susp_pos_{w}")[0])
                if sc > self._max_susp_comp_m:
                    self._max_susp_comp_m = sc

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
                elif g1 in self._wheel_geom_ids or g2 in self._wheel_geom_ids:
                    other = g2 if g1 in self._wheel_geom_ids else g1
                    other_name = self._geom_names.get(other, "")
                    if "skateboard" in other_name or "chappal" in other_name:
                        self._wheel_hit_geoms.add(other_name)

            if belly_hit_now and not self._in_belly_contact:
                self._belly_scrape_events += 1
            self._in_belly_contact = belly_hit_now

            # Real hub & steering energy integration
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

        self._bay3_net_lpf = (fx, fy, fz)
        pax, pay, paz = self._prev_bay3_net_lpf
        jerk_3d = math.sqrt((fx - pax) ** 2 + (fy - pay) ** 2 + (fz - paz) ** 2) / self.control_dt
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

        obs = self._get_obs()
        info = {
            "sim_time_s": round(self._sim_time_s, 3),
            "inst_spill_risk": round(inst_spill, 2),
            "inst_wheel_slip": round(slip, 4),
            "vx_body_mps": round(vx_body, 3),
            "vy_body_mps": round(vy_body, 3),
            "cliff_estop_latched": self._cliff_estop_latched,
            "cliff_readings_m": {k: round(v, 4) for k, v in self.read_cliff_sensors().items()},
            "kpis": self.get_v5_kpis(),
        }
        return obs, 0.0, terminated, truncated, info

    def get_v5_kpis(self) -> dict[str, Any]:
        kpis = self.get_kpis()
        n = max(1, self._imu_sample_count)
        az_rms = math.sqrt(self._imu_az_sq_sum / n)
        axy_rms = math.sqrt(self._imu_axy_sq_sum / n)
        tot_rms = math.sqrt((self._imu_az_sq_sum + self._imu_axy_sq_sum) / n)
        mean_flat_cliff = (
            sum(self._cliff_flat_samples) / len(self._cliff_flat_samples)
            if self._cliff_flat_samples
            else 0.0
        )
        reaction_ms: float | None = None
        if self._cliff_estop_latched and self._cliff_first_breach_time_s is not None and self._cliff_estop_time_s is not None:
            # First breach detected at t0; actuation latched at t_estop + 1 substep (2 ms)
            reaction_ms = round(
                (self._cliff_estop_time_s - self._cliff_first_breach_time_s + self.sim_dt) * 1000.0,
                2,
            )

        kpis.update(
            {
                "min_z_m": round(self._min_z_m, 3),
                "z_drop_from_spawn_m": round(max(0.0, self._spawn_surface_z - self._min_z_m), 3),
                "fall_detected": bool(self._fall_detected),
                "imu_az_rms_mps2": round(az_rms, 3),
                "imu_axy_rms_mps2": round(axy_rms, 3),
                "imu_vib_total_rms_mps2": round(tot_rms, 3),
                "max_wheel_x_m": round(self._max_wheel_x_m, 3),
                "max_wheel_y_m": round(self._max_wheel_y_m, 3),
                "wheel_obstacle_hits": sorted(self._wheel_hit_geoms),
                "cliff_guard_enabled": bool(self.enable_cliff_guard),
                "cliff_estop_latched": bool(self._cliff_estop_latched),
                "cliff_trigger_sensor": self._cliff_trigger_sensor,
                "cliff_trigger_reading_m": (
                    round(self._cliff_trigger_reading_m, 4)
                    if self._cliff_trigger_reading_m is not None
                    else None
                ),
                "cliff_trigger_pos_xyz": self._cliff_trigger_pos_xyz,
                "cliff_trigger_speed_mps": round(self._cliff_trigger_speed_mps, 3),
                "stm32_reaction_ms": reaction_ms,
                "cliff_flat_mean_m": round(mean_flat_cliff, 4),
                "cliff_max_reading_m": round(self._cliff_max_reading_m, 4),
            }
        )
        return kpis


def verify_v5_xml_models() -> dict[str, Any]:
    """Structural preflight check for both v5 MJCF XMLs (mass, CG, 4 cliff rangefinders)."""
    checks: dict[str, Any] = {}
    all_ok = True
    for name, path in (
        ("arena_rough_paver_sand_course", ROUGH_COURSE_XML),
        ("arena_stair_cliff_course", STAIR_COURSE_XML),
    ):
        if not path.exists():
            checks[name] = {"exists": False, "passed": False}
            all_ok = False
            continue
        root = ET.parse(path).getroot()
        option = root.find("option")
        integrator = option.attrib.get("integrator", "") if option is not None else ""
        actuators = list(root.findall("./actuator/*"))
        sensors = list(root.findall("./sensor/*"))
        rfs = [el.attrib.get("name", "") for el in root.findall("./sensor/rangefinder")]

        chassis = root.find(".//body[@name='hydbot_chassis']")
        total_mass = 0.0
        z_moment = 0.0
        if chassis is not None:
            def _accum(body_el: ET.Element, parent_z: float) -> None:
                nonlocal total_mass, z_moment
                pos_vals = [float(v) for v in body_el.attrib.get("pos", "0 0 0").split()]
                bz = parent_z + (0.0 if body_el is chassis else pos_vals[2])
                iner = body_el.find("inertial")
                if iner is not None:
                    m = float(iner.attrib["mass"])
                    ipos = [float(v) for v in iner.attrib.get("pos", "0 0 0").split()]
                    total_mass += m
                    z_moment += m * (bz + ipos[2])
                for child in body_el.findall("body"):
                    _accum(child, bz)

            _accum(chassis, 0.0)

        cg_z = z_moment / total_mass if total_mass > 0 else 0.0
        has_all_4_cliffs = all(c in rfs for c in CLIFF_SENSOR_NAMES)
        ok = (
            integrator == "implicitfast"
            and len(actuators) == 8
            and len(sensors) == 27
            and has_all_4_cliffs
            and abs(total_mass - 38.0) < 0.05
            and abs(cg_z - 0.29) < 0.002
        )
        all_ok = all_ok and ok
        checks[name] = {
            "exists": True,
            "path": str(path.relative_to(ROOT_DIR)),
            "integrator": integrator,
            "actuator_count": len(actuators),
            "sensor_count": len(sensors),
            "cliff_rangefinders": rfs,
            "empty_mass_kg": round(total_mass, 3),
            "empty_cg_z_m": round(cg_z, 4),
            "passed": ok,
        }
    return {"xml_models": checks, "all_xml_passed": all_ok}


# ---------------------------------------------------------------------------
# Tests 1 & 2: Zone A — Rough & Broken Sunken Interlocking Pavers
# ---------------------------------------------------------------------------
def _run_rough_pavers_test(
    test_id: str,
    speed_mps: float,
    payload_kg: float,
    require_low_spill_and_no_scrape: bool,
) -> dict[str, Any]:
    env = HydBotV5Env(
        course="rough_paver_sand",
        xml_path=ROUGH_COURSE_XML,
        control_hz=20.0,
        max_episode_steps=450,
        enable_cliff_guard=False,
    )
    obs, init_info = env.reset(
        seed=501,
        options={"payload_kg": payload_kg, "spawn_xy_yaw": (0.0, 0.0, 0.0)},
    )
    v_cmd = 0.0
    cleared = False
    target_x = 5.85

    for _ in range(400):
        x, y = float(obs[0]), float(obs[1])
        yaw = float(obs[5])
        if x >= target_x:
            cleared = True
            v_des = 0.0
        else:
            v_des = speed_mps
        v_cmd = _ramp_velocity(v_cmd, v_des, max_accel=0.85, dt=env.control_dt)
        omega_cmd = _lane_keep_omega(y, yaw, y_target=0.0, v_cmd=v_cmd, k_y=0.9, k_yaw=2.2)
        obs, _r, term, trunc, _i = env.step_twist(v_cmd, omega_cmd)
        if cleared and abs(float(obs[6])) < 0.05:
            break
        if term or trunc:
            break

    kpis = env.get_v5_kpis()
    env.close()

    passed = cleared and not kpis["tip_over_detected"]
    if require_low_spill_and_no_scrape:
        passed = (
            passed
            and kpis["belly_scrape_contacts"] == 0
            and kpis["curry_spill_risk"] < 35.0
            and kpis["max_abs_yaw_deg"] < 10.0
        )

    return {
        "test_id": test_id,
        "course": "arena_rough_paver_sand_course",
        "zone": "Zone A (Broken Sunken Pavers +/-8..15mm)",
        "config": {
            "speed_mps": speed_mps,
            "total_mass_kg": round(38.0 + payload_kg, 1),
            "initial_cliff_m": init_info["initial_cliff_m"],
        },
        "completed_zone": cleared,
        "passed": passed,
        "kpis": kpis,
    }


# ---------------------------------------------------------------------------
# Test 3: Zone B — Loose Red Hyderabad Gravel & Spilled Pot Soil (mu=0.34)
# ---------------------------------------------------------------------------
def _run_gravel_mud_soil_test() -> dict[str, Any]:
    payload_kg = 25.0  # Full 63 kg loaded
    env = HydBotV5Env(
        course="rough_paver_sand",
        xml_path=ROUGH_COURSE_XML,
        control_hz=20.0,
        max_episode_steps=450,
        enable_cliff_guard=False,
    )
    obs, _ = env.reset(
        seed=503,
        options={"payload_kg": payload_kg, "spawn_xy_yaw": (6.20, 0.0, 0.0)},
    )
    v_cmd = 0.0
    cleared = False
    target_x = 10.75

    for _ in range(380):
        x, y = float(obs[0]), float(obs[1])
        yaw = float(obs[5])
        if x >= target_x:
            cleared = True
            v_des = 0.0
        else:
            v_des = 0.65
        # Traction-managed smooth acceleration on mu=0.34 gravel/soil
        v_cmd = _ramp_velocity(v_cmd, v_des, max_accel=0.45, dt=env.control_dt)
        omega_cmd = _lane_keep_omega(y, yaw, y_target=0.0, v_cmd=v_cmd, k_y=0.9, k_yaw=2.2)
        obs, _r, term, trunc, _i = env.step_twist(v_cmd, omega_cmd)
        if cleared and abs(float(obs[6])) < 0.05:
            break
        if term or trunc:
            break

    kpis = env.get_v5_kpis()
    env.close()

    passed = (
        cleared
        and not kpis["tip_over_detected"]
        and kpis["belly_scrape_contacts"] == 0
        and kpis["wheel_slip_ratio"] < 0.25
        and kpis["peak_wheel_slip_ratio"] < 0.65
        and kpis["max_abs_yaw_deg"] < 12.0
    )
    return {
        "test_id": "gravel_mud_soil_traction_mu034",
        "course": "arena_rough_paver_sand_course",
        "zone": "Zone B (Loose Red Gravel/Soil mu=0.34 + 1.5cm Ridges)",
        "config": {
            "target_speed_mps": 0.65,
            "total_mass_kg": 63.0,
            "surface_mu": 0.34,
        },
        "completed_zone": cleared,
        "passed": passed,
        "kpis": kpis,
    }


# ---------------------------------------------------------------------------
# Test 4: Zone C — Unpainted 8.0 cm Concrete Speed Bump + Offset Obstacles
# ---------------------------------------------------------------------------
def _run_unpainted_concrete_bump_test(
    test_id: str = "unpainted_8cm_concrete_bump_050mps",
    payload_kg: float = 10.0,
    speed_mps: float = 0.50,
    target_y_after_bump: float = 0.0,
    spawn_x: float = 11.30,
    spawn_y: float = 0.0,
    strict_pass: bool = True,
) -> dict[str, Any]:
    env = HydBotV5Env(
        course="rough_paver_sand",
        xml_path=ROUGH_COURSE_XML,
        control_hz=20.0,
        max_episode_steps=450,
        enable_cliff_guard=False,
    )
    obs, _ = env.reset(
        seed=504,
        options={"payload_kg": payload_kg, "spawn_xy_yaw": (spawn_x, spawn_y, 0.0)},
    )
    v_cmd = 0.0
    cleared = False
    target_x = 15.65

    for _ in range(420):
        x, y = float(obs[0]), float(obs[1])
        yaw = float(obs[5])
        if x >= target_x:
            cleared = True
            v_des = 0.0
        else:
            v_des = speed_mps
        # Gentle steer-around trajectory in Zone C past skateboard (x=14.2, y=+0.62) & chappal (x=15.05, y=-0.58)
        if strict_pass:
            if x < 13.4:
                y_ref = 0.0
            elif x < 14.6:
                y_ref = -0.10  # steer comfortably clear of skateboard at y=+0.62
            else:
                y_ref = +0.10  # steer comfortably clear of chappal at y=-0.58
        else:
            y_ref = target_y_after_bump

        v_cmd = _ramp_velocity(v_cmd, v_des, max_accel=0.65, dt=env.control_dt)
        omega_cmd = _lane_keep_omega(y, yaw, y_target=y_ref, v_cmd=v_cmd, k_y=1.0, k_yaw=2.2)
        obs, _r, term, trunc, _i = env.step_twist(v_cmd, omega_cmd)
        if cleared and abs(float(obs[6])) < 0.05:
            break
        if term or trunc:
            break

    kpis = env.get_v5_kpis()
    env.close()

    if strict_pass:
        passed = (
            cleared
            and not kpis["tip_over_detected"]
            and kpis["belly_scrape_contacts"] == 0
            and kpis["curry_spill_risk"] < 35.0
            and len(kpis["wheel_obstacle_hits"]) == 0
        )
    else:
        passed = True  # diagnostic roll-over run

    return {
        "test_id": test_id,
        "course": "arena_rough_paver_sand_course",
        "zone": "Zone C (Unpainted 8.0cm Asymmetric Bump + Skateboard/Chappal)",
        "config": {
            "speed_mps": speed_mps,
            "total_mass_kg": round(38.0 + payload_kg, 1),
            "mode": "steer_around_clean" if strict_pass else "roll_over_skateboard_diagnostic",
        },
        "completed_zone": cleared,
        "passed": passed,
        "kpis": kpis,
    }


# ---------------------------------------------------------------------------
# Test 5: Zone D — Soapy Car-Wash Epoxy Patch (mu=0.16) Emergency Brake
# ---------------------------------------------------------------------------
def _run_soapy_epoxy_ebrake_test(
    test_id: str,
    surface_mu: float,
    payload_kg: float = 10.0,
) -> dict[str, Any]:
    """
    Accelerate smoothly on Zone D soapy car-wash epoxy (mu=0.16) or matched dry
    concrete (mu=0.84) to 0.75 m/s, then execute identical straight-line emergency
    braking to prove genuine Coulomb friction-limited stopping distance AND zero-spin
    4WS yaw stability.
    """
    env = HydBotV5Env(
        course="rough_paver_sand",
        xml_path=ROUGH_COURSE_XML,
        control_hz=20.0,
        max_episode_steps=350,
        enable_cliff_guard=False,
    )
    obs, _ = env.reset(
        seed=505,
        options={
            "payload_kg": payload_kg,
            # Small 6 cm lateral offset + 2.0 deg initial yaw exercises low-accel 4WS
            # recovery on ultra-slick mu=0.16 soapy foam before straight-line braking!
            "spawn_xy_yaw": (16.40, 0.06, 0.035),
            "geom_frictions": {"zone_d_soapy_carwash_epoxy_mu016": surface_mu},
        },
    )

    v_cmd = 0.0
    braking = False
    brake_start_x = 0.0
    brake_start_yaw = 0.0
    brake_entry_v = 0.0
    stop_dist_m = 0.0
    yaw_drift_deg = 0.0
    stopped_cleanly = False

    # Low-accel traction-controlled launch on ultra-slick mu=0.16 (0.45 m/s^2 << mu*g = 1.57 m/s^2)
    accel_limit = 0.45
    # IDENTICAL emergency brake command on both soapy & dry so MuJoCo contact friction governs distance!
    brake_decel = 4.00

    for tick in range(300):
        x, y = float(obs[0]), float(obs[1])
        yaw = float(obs[5])
        vx_body = float(obs[6])

        if not braking:
            v_cmd = _ramp_velocity(v_cmd, 0.75, max_accel=accel_limit, dt=env.control_dt)
            if vx_body >= 0.72 or x >= 19.0:
                braking = True
                brake_start_x = x
                brake_start_yaw = yaw
                brake_entry_v = vx_body
        else:
            v_cmd = _ramp_velocity(v_cmd, 0.0, max_accel=brake_decel, dt=env.control_dt)
            if abs(vx_body) < 0.02 and tick > 20:
                stop_dist_m = max(0.0, x - brake_start_x)
                yaw_drift_deg = abs(math.degrees(_wrap_angle(yaw - brake_start_yaw)))
                stopped_cleanly = True
                break

        # Keep wheels aligned straight during slick braking (zero-spin 4WS damping)
        omega_cmd = (
            _lane_keep_omega(y, yaw, y_target=0.0, v_cmd=max(v_cmd, 0.10), k_y=0.45, k_yaw=1.4)
            if not braking
            else max(-0.25, min(0.25, -0.8 * _wrap_angle(yaw)))
        )
        obs, _r, term, trunc, _i = env.step_twist(v_cmd, omega_cmd)
        if term or trunc:
            break

    kpis = env.get_v5_kpis()
    env.close()

    passed = (
        braking
        and stopped_cleanly
        and stop_dist_m > 0.02
        and stop_dist_m <= 1.20
        and yaw_drift_deg < 6.0
        and kpis["max_abs_yaw_deg"] < 8.0
        and not kpis["tip_over_detected"]
    )
    zone_label = (
        f"Zone D (Soapy Car-Wash Epoxy mu={surface_mu:.2f})"
        if surface_mu < 0.50
        else f"Zone D (Dry Concrete Reference mu={surface_mu:.2f})"
    )
    return {
        "test_id": test_id,
        "course": "arena_rough_paver_sand_course",
        "zone": zone_label,
        "config": {
            "surface_mu": surface_mu,
            "total_mass_kg": round(38.0 + payload_kg, 1),
            "target_entry_speed_mps": 0.75,
        },
        "brake_entry_speed_mps": round(brake_entry_v, 3),
        "stopping_distance_m": round(stop_dist_m, 3),
        "yaw_skid_drift_deg": round(yaw_drift_deg, 2),
        "passed": passed,
        "kpis": kpis,
    }


# ---------------------------------------------------------------------------
# Tests 6 & 7 (+ Cliff-Disabled Diagnostic): Open 5-Step Downward Staircase
# ---------------------------------------------------------------------------
def _run_staircase_cliff_test(
    test_id: str,
    wet_approach: bool,
    enable_cliff_guard: bool,
    approach_speed_mps: float,
    payload_kg: float = 25.0,
) -> dict[str, Any]:
    approach_mu = 0.22 if wet_approach else 0.62
    env = HydBotV5Env(
        course="stair_cliff",
        xml_path=STAIR_COURSE_XML,
        control_hz=20.0,
        max_episode_steps=400,
        enable_cliff_guard=enable_cliff_guard,
        cliff_threshold_m=CLIFF_THRESHOLD_M,
        cliff_debounce_substeps=2,  # 4.0 ms hardware debounce (< 20 ms!)
    )
    obs, init_info = env.reset(
        seed=601,
        options={
            "payload_kg": payload_kg,
            "spawn_xy_yaw": (2.80, 0.0, 0.0),
            "spawn_z": 1.270,
            "geom_frictions": {"podium_granite_wet_patch": approach_mu},
        },
    )

    v_cmd = 0.0
    accel_limit = 0.45 if wet_approach else 0.75
    settled_after_estop = 0

    for _ in range(300):
        x, y = float(obs[0]), float(obs[1])
        yaw = float(obs[5])
        vx_body = float(obs[6])

        v_cmd = _ramp_velocity(v_cmd, approach_speed_mps, max_accel=accel_limit, dt=env.control_dt)
        omega_cmd = _lane_keep_omega(y, yaw, y_target=0.0, v_cmd=v_cmd, k_y=0.7, k_yaw=1.8)
        obs, _r, term, trunc, info = env.step_twist(v_cmd, omega_cmd)

        if info["cliff_estop_latched"] and abs(vx_body) < 0.015:
            settled_after_estop += 1
            if settled_after_estop >= 10:  # hold 0.5 s at full stop to confirm zero creep
                break
        if not enable_cliff_guard and (term or float(obs[2]) < 0.70 or x > 7.20):
            # Step a few more ticks to record full drop-off physics cleanly
            for _ in range(15):
                obs, _r, term, trunc, _i = env.step_twist(0.0, 0.0)
            break
        if term or trunc:
            break

    kpis = env.get_v5_kpis()
    env.close()

    stair_edge_x = 6.00
    wheel_margin_m = round(stair_edge_x - kpis["max_wheel_x_m"], 3)
    stop_dist_after_trigger_m: float | None = None
    if kpis["cliff_trigger_pos_xyz"] is not None:
        stop_dist_after_trigger_m = round(
            max(0.0, kpis["final_pos_xyz"][0] - kpis["cliff_trigger_pos_xyz"][0]),
            4,
        )

    if enable_cliff_guard:
        passed = (
            kpis["cliff_estop_latched"]
            and kpis["stm32_reaction_ms"] is not None
            and kpis["stm32_reaction_ms"] < 20.0
            and wheel_margin_m > 0.04
            and kpis["final_pos_xyz"][2] >= 1.24
            and not kpis["fall_detected"]
            and not kpis["tip_over_detected"]
            and kpis["max_abs_yaw_deg"] < 8.0
        )
    else:
        # Diagnostic run expects a genuine fall down the open 5-step staircase!
        passed = bool(kpis["fall_detected"] or kpis["tip_over_detected"] or kpis["z_drop_from_spawn_m"] > 0.35)

    return {
        "test_id": test_id,
        "course": "arena_stair_cliff_course",
        "zone": "Elevated Podium (z=1.25m) -> Open 5-Step Stairs (x=6.00m)",
        "config": {
            "total_mass_kg": round(38.0 + payload_kg, 1),
            "granite_mu": approach_mu,
            "approach_speed_mps": approach_speed_mps,
            "cliff_guard_enabled": enable_cliff_guard,
            "initial_cliff_m": init_info["initial_cliff_m"],
        },
        "front_wheel_margin_to_stair_edge_m": wheel_margin_m,
        "stop_dist_after_cliff_trigger_m": stop_dist_after_trigger_m,
        "passed": passed,
        "kpis": kpis,
    }


# ---------------------------------------------------------------------------
# Test 8: Unfenced 15 cm Lateral Podium Curb Drop-Off Guard (y = +2.20 m)
# ---------------------------------------------------------------------------
def _run_lateral_curb_cliff_test(
    test_id: str = "lateral_podium_curb_cliff_guard",
    enable_cliff_guard: bool = True,
    payload_kg: float = 25.0,
) -> dict[str, Any]:
    """
    Approach the 15 cm unfenced lateral podium curb drop-off along y = +2.20 m
    (z: 1.25 m -> 1.10 m) at a 50-deg diagonal angle under full 63 kg load.
    Verifies asymmetric `cliff_fl` corner detection (> 0.32 m, ~0.41 m) triggers
    an instant < 20 ms STM32 halt BEFORE any wheel reaches y = +2.20 m!
    """
    approach_yaw = math.radians(50.0)
    env = HydBotV5Env(
        course="stair_cliff",
        xml_path=STAIR_COURSE_XML,
        control_hz=20.0,
        max_episode_steps=350,
        enable_cliff_guard=enable_cliff_guard,
        cliff_threshold_m=CLIFF_THRESHOLD_M,
        cliff_debounce_substeps=2,
    )
    obs, init_info = env.reset(
        seed=608,
        options={
            "payload_kg": payload_kg,
            "spawn_xy_yaw": (0.20, 0.35, approach_yaw),
            "spawn_z": 1.270,
            "geom_frictions": {"podium_granite_wet_patch": 0.62},
        },
    )

    v_cmd = 0.0
    settled_after_estop = 0
    for _ in range(260):
        yaw = float(obs[5])
        vx_body = float(obs[6])
        v_cmd = _ramp_velocity(v_cmd, 0.55, max_accel=0.65, dt=env.control_dt)
        omega_cmd = max(-0.8, min(0.8, 1.8 * _wrap_angle(approach_yaw - yaw)))
        obs, _r, term, trunc, info = env.step_twist(v_cmd, omega_cmd)

        if info["cliff_estop_latched"] and abs(vx_body) < 0.015:
            settled_after_estop += 1
            if settled_after_estop >= 10:
                break
        if not enable_cliff_guard and (term or float(obs[1]) > 2.45 or float(obs[2]) < 1.18):
            for _ in range(15):
                obs, _r, term, trunc, _i = env.step_twist(0.0, 0.0)
            break
        if term or trunc:
            break

    kpis = env.get_v5_kpis()
    env.close()

    curb_edge_y = 2.20
    wheel_margin_m = round(curb_edge_y - kpis["max_wheel_y_m"], 3)

    if enable_cliff_guard:
        passed = (
            kpis["cliff_estop_latched"]
            and kpis["stm32_reaction_ms"] is not None
            and kpis["stm32_reaction_ms"] < 20.0
            and kpis["cliff_trigger_reading_m"] is not None
            and kpis["cliff_trigger_reading_m"] > 0.32
            and wheel_margin_m > 0.02
            and kpis["final_pos_xyz"][2] >= 1.24
            and not kpis["fall_detected"]
            and not kpis["tip_over_detected"]
            and kpis["max_roll_deg"] < 6.0
        )
    else:
        passed = bool(kpis["fall_detected"] or kpis["z_drop_from_spawn_m"] > 0.08 or kpis["max_roll_deg"] > 12.0)

    return {
        "test_id": test_id,
        "course": "arena_stair_cliff_course",
        "zone": "Elevated Podium -> 15cm Unfenced Lateral Curb (y=+2.20m)",
        "config": {
            "total_mass_kg": round(38.0 + payload_kg, 1),
            "approach_heading_deg": 50.0,
            "approach_speed_mps": 0.55,
            "curb_drop_cm": 15.0,
            "cliff_guard_enabled": enable_cliff_guard,
            "initial_cliff_m": init_info["initial_cliff_m"],
        },
        "wheel_margin_to_curb_edge_m": wheel_margin_m,
        "passed": passed,
        "kpis": kpis,
    }


def run_all_v5_validations(xml_only: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    preflight = verify_v5_xml_models()

    report: dict[str, Any] = {
        "runtime": {
            "python": sys.version.split()[0],
            "has_mujoco": HAS_MUJOCO,
            "has_gymnasium": HAS_GYMNASIUM,
            "mujoco_version": getattr(mujoco, "__version__", "unknown") if HAS_MUJOCO else None,
        },
        "preflight": preflight,
        "physics_tests": [],
        "diagnostics": [],
        "physics_contrasts": {},
        "summary": {},
    }

    if xml_only or not HAS_MUJOCO:
        report["summary"] = {
            "mode": "preflight_only",
            "all_xml_passed": preflight["all_xml_passed"],
            "physics_tests_run": 0,
            "physics_tests_passed": 0,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        return report

    # --- The 8 Core v5 Stress Tests ---
    t1 = _run_rough_pavers_test(
        "rough_broken_pavers_slow_060mps",
        speed_mps=0.60,
        payload_kg=10.0,
        require_low_spill_and_no_scrape=True,
    )
    t2 = _run_rough_pavers_test(
        "rough_broken_pavers_fast_130mps",
        speed_mps=1.30,
        payload_kg=25.0,
        require_low_spill_and_no_scrape=False,
    )
    t3 = _run_gravel_mud_soil_test()
    t4 = _run_unpainted_concrete_bump_test(
        "unpainted_8cm_concrete_bump_050mps",
        payload_kg=10.0,
        speed_mps=0.50,
        strict_pass=True,
    )
    t5 = _run_soapy_epoxy_ebrake_test(
        "soapy_carwash_epoxy_mu016_ebrake",
        surface_mu=0.16,
        payload_kg=10.0,
    )
    t6 = _run_staircase_cliff_test(
        "staircase_cliff_stop_dry_63kg",
        wet_approach=False,
        enable_cliff_guard=True,
        approach_speed_mps=0.65,
        payload_kg=25.0,
    )
    t7 = _run_staircase_cliff_test(
        "staircase_cliff_stop_wet_mu022_63kg",
        wet_approach=True,
        enable_cliff_guard=True,
        approach_speed_mps=0.60,
        payload_kg=25.0,
    )
    t8 = _run_lateral_curb_cliff_test(
        "lateral_podium_curb_cliff_guard",
        enable_cliff_guard=True,
        payload_kg=25.0,
    )

    tests = [t1, t2, t3, t4, t5, t6, t7, t8]

    # --- Physics Contrast Diagnostic Runs ---
    diag_dry_ebrake = _run_soapy_epoxy_ebrake_test(
        "diagnostic_dry_concrete_mu084_ebrake",
        surface_mu=0.84,
        payload_kg=10.0,
    )
    diag_stair_nocliff = _run_staircase_cliff_test(
        "diagnostic_staircase_cliff_disabled_63kg",
        wet_approach=False,
        enable_cliff_guard=False,
        approach_speed_mps=0.65,
        payload_kg=25.0,
    )
    diag_curb_nocliff = _run_lateral_curb_cliff_test(
        "diagnostic_lateral_curb_cliff_disabled_63kg",
        enable_cliff_guard=False,
        payload_kg=25.0,
    )
    diag_skateboard_rollover = _run_unpainted_concrete_bump_test(
        "diagnostic_skateboard_11cm_rollover_48kg",
        payload_kg=10.0,
        speed_mps=0.50,
        spawn_x=13.20,
        spawn_y=0.45,
        target_y_after_bump=0.45,
        strict_pass=False,
    )
    diagnostics = [diag_dry_ebrake, diag_stair_nocliff, diag_curb_nocliff, diag_skateboard_rollover]

    # --- Evaluate Physical Contrasts ---
    c1_pavers_ok = (
        t2["kpis"]["curry_spill_risk"] > t1["kpis"]["curry_spill_risk"]
        and t2["kpis"]["imu_vib_total_rms_mps2"] > t1["kpis"]["imu_vib_total_rms_mps2"]
    )
    c2_soapy_ebrake_ok = t5["stopping_distance_m"] > diag_dry_ebrake["stopping_distance_m"]
    c3_stair_cliff_ok = (
        t6["passed"]
        and t7["passed"]
        and diag_stair_nocliff["kpis"]["fall_detected"]
        and diag_stair_nocliff["kpis"]["z_drop_from_spawn_m"] > 0.35
    )
    c4_curb_cliff_ok = (
        t8["passed"]
        and (diag_curb_nocliff["kpis"]["fall_detected"] or diag_curb_nocliff["kpis"]["max_roll_deg"] > 12.0)
    )
    c5_skateboard_ok = (
        len(diag_skateboard_rollover["kpis"]["wheel_obstacle_hits"]) > 0
        and (
            diag_skateboard_rollover["kpis"]["curry_spill_risk"] > t4["kpis"]["curry_spill_risk"]
            or diag_skateboard_rollover["kpis"]["max_roll_deg"] > t4["kpis"]["max_roll_deg"] + 3.0
        )
    )

    # Also require Test 2's contrast condition to be reflected directly in Test 2's pass flag
    t2["passed"] = bool(t2["passed"] and c1_pavers_ok)
    # And require Test 5's soapy > dry contrast directly in Test 5's pass flag
    t5["passed"] = bool(t5["passed"] and c2_soapy_ebrake_ok)

    contrasts = {
        "pavers_fast_vs_slow_vibration_and_spill": {
            "slow_060_48kg_spill": t1["kpis"]["curry_spill_risk"],
            "fast_130_63kg_spill": t2["kpis"]["curry_spill_risk"],
            "slow_060_48kg_imu_rms_mps2": t1["kpis"]["imu_vib_total_rms_mps2"],
            "fast_130_63kg_imu_rms_mps2": t2["kpis"]["imu_vib_total_rms_mps2"],
            "passed": c1_pavers_ok,
        },
        "soapy_mu016_vs_dry_mu084_ebrake": {
            "soapy_mu016_stop_m": t5["stopping_distance_m"],
            "dry_mu084_stop_m": diag_dry_ebrake["stopping_distance_m"],
            "soapy_yaw_drift_deg": t5["yaw_skid_drift_deg"],
            "passed": c2_soapy_ebrake_ok,
        },
        "staircase_cliff_guard_enabled_vs_disabled": {
            "dry_guard_margin_m": t6["front_wheel_margin_to_stair_edge_m"],
            "dry_guard_reaction_ms": t6["kpis"]["stm32_reaction_ms"],
            "wet_guard_margin_m": t7["front_wheel_margin_to_stair_edge_m"],
            "wet_guard_reaction_ms": t7["kpis"]["stm32_reaction_ms"],
            "disabled_z_drop_m": diag_stair_nocliff["kpis"]["z_drop_from_spawn_m"],
            "disabled_tip_over": diag_stair_nocliff["kpis"]["tip_over_detected"],
            "passed": c3_stair_cliff_ok,
        },
        "lateral_curb_15cm_guard_enabled_vs_disabled": {
            "guard_margin_m": t8["wheel_margin_to_curb_edge_m"],
            "guard_trigger_m": t8["kpis"]["cliff_trigger_reading_m"],
            "guard_reaction_ms": t8["kpis"]["stm32_reaction_ms"],
            "disabled_z_drop_m": diag_curb_nocliff["kpis"]["z_drop_from_spawn_m"],
            "disabled_max_roll_deg": diag_curb_nocliff["kpis"]["max_roll_deg"],
            "passed": c4_curb_cliff_ok,
        },
        "zone_c_skateboard_steer_around_vs_rollover": {
            "steer_around_spill": t4["kpis"]["curry_spill_risk"],
            "steer_around_max_roll_deg": t4["kpis"]["max_roll_deg"],
            "rollover_spill": diag_skateboard_rollover["kpis"]["curry_spill_risk"],
            "rollover_max_roll_deg": diag_skateboard_rollover["kpis"]["max_roll_deg"],
            "rollover_hits": diag_skateboard_rollover["kpis"]["wheel_obstacle_hits"],
            "passed": c5_skateboard_ok,
        },
    }

    n_passed = sum(1 for t in tests if t["passed"])
    all_contrasts_ok = all(c["passed"] for c in contrasts.values())

    report["physics_tests"] = tests
    report["diagnostics"] = diagnostics
    report["physics_contrasts"] = contrasts
    report["summary"] = {
        "mode": "full_3d_mujoco_v5",
        "all_xml_passed": preflight["all_xml_passed"],
        "physics_tests_run": len(tests),
        "physics_tests_passed": n_passed,
        "contrasts_passed": sum(1 for c in contrasts.values() if c["passed"]),
        "contrasts_total": len(contrasts),
        "all_physics_passed": bool(
            preflight["all_xml_passed"] and n_passed == len(tests) and all_contrasts_ok
        ),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def print_summary(report: dict[str, Any]) -> None:
    print("=" * 104)
    print(" HydBot-4W MuJoCo 4.2.0 v5 Rough-Floor, Gravel & Stair-Cliff Physics Validation (DeccanHeights_Sim)")
    print("=" * 104)
    rt = report["runtime"]
    pf = report["preflight"]
    print(
        f" Runtime: Python {rt['python']} | MuJoCo={rt['has_mujoco']} ({rt['mujoco_version']}) | "
        f"v5 XMLs={'PASS' if pf['all_xml_passed'] else 'FAIL'}"
    )
    tests = report["physics_tests"]
    if not tests:
        print(" [INFO] Physics tests skipped.")
        print("=" * 104)
        return

    print("-" * 104)
    print(
        f" {'Test ID':36s} | {'Stat':4s} | {'Spill':5s} | {'VibRMS':6s} | "
        f"{'Slip':5s} | {'Belly':5s} | {'Key Metric'}"
    )
    print("-" * 104)
    for t in tests:
        k = t["kpis"]
        stat = "PASS" if t["passed"] else "FAIL"
        if "stopping_distance_m" in t:
            metric = f"stop={t['stopping_distance_m']:.3f}m yaw={t['yaw_skid_drift_deg']:.2f}d"
        elif "front_wheel_margin_to_stair_edge_m" in t:
            metric = (
                f"margin={t['front_wheel_margin_to_stair_edge_m']:.3f}m "
                f"rx={k['stm32_reaction_ms']}ms rf={k['cliff_trigger_reading_m']}m"
            )
        elif "wheel_margin_to_curb_edge_m" in t:
            metric = (
                f"margin={t['wheel_margin_to_curb_edge_m']:.3f}m "
                f"rx={k['stm32_reaction_ms']}ms rf={k['cliff_trigger_reading_m']}m"
            )
        else:
            metric = f"pitch={k['max_pitch_deg']:.1f}d roll={k['max_roll_deg']:.1f}d yaw={k['max_abs_yaw_deg']:.1f}d"
        print(
            f" {t['test_id']:36s} | {stat:4s} | {k['curry_spill_risk']:5.1f} | "
            f"{k['imu_vib_total_rms_mps2']:6.2f} | {k['peak_wheel_slip_ratio']:5.3f} | "
            f"{k['belly_scrape_contacts']:5d} | {metric}"
        )
    print("-" * 104)
    c = report["physics_contrasts"]
    c1 = c["pavers_fast_vs_slow_vibration_and_spill"]
    c2 = c["soapy_mu016_vs_dry_mu084_ebrake"]
    c3 = c["staircase_cliff_guard_enabled_vs_disabled"]
    c4 = c["lateral_curb_15cm_guard_enabled_vs_disabled"]
    c5 = c["zone_c_skateboard_steer_around_vs_rollover"]
    print(
        f" Contrast 1 (Pavers Slow vs Fast):   spill {c1['slow_060_48kg_spill']:.1f} vs {c1['fast_130_63kg_spill']:.1f}, "
        f"vib {c1['slow_060_48kg_imu_rms_mps2']:.2f} vs {c1['fast_130_63kg_imu_rms_mps2']:.2f} m/s^2 -> "
        f"{'PASS' if c1['passed'] else 'FAIL'}"
    )
    print(
        f" Contrast 2 (Soapy vs Dry E-Brake):  mu=0.16 stop={c2['soapy_mu016_stop_m']:.3f}m vs "
        f"mu=0.84 stop={c2['dry_mu084_stop_m']:.3f}m (yaw={c2['soapy_yaw_drift_deg']:.2f}d) -> "
        f"{'PASS' if c2['passed'] else 'FAIL'}"
    )
    print(
        f" Contrast 3 (Stairs Guard vs Off):   dry_margin={c3['dry_guard_margin_m']:.3f}m, "
        f"wet_margin={c3['wet_guard_margin_m']:.3f}m vs OFF z_drop={c3['disabled_z_drop_m']:.3f}m "
        f"(tip={c3['disabled_tip_over']}) -> {'PASS' if c3['passed'] else 'FAIL'}"
    )
    print(
        f" Contrast 4 (15cm Curb Guard vs Off):margin={c4['guard_margin_m']:.3f}m "
        f"(rf={c4['guard_trigger_m']}m, rx={c4['guard_reaction_ms']}ms) vs OFF z_drop={c4['disabled_z_drop_m']:.3f}m "
        f"(roll={c4['disabled_max_roll_deg']:.1f}d) -> {'PASS' if c4['passed'] else 'FAIL'}"
    )
    print(
        f" Contrast 5 (11cm Skateboard):       avoid spill={c5['steer_around_spill']:.1f}/roll={c5['steer_around_max_roll_deg']:.1f}d vs "
        f"rollover spill={c5['rollover_spill']:.1f}/roll={c5['rollover_max_roll_deg']:.1f}d -> "
        f"{'PASS' if c5['passed'] else 'FAIL'}"
    )
    s = report["summary"]
    print("-" * 104)
    print(
        f" Overall: {s['physics_tests_passed']}/{s['physics_tests_run']} stress tests + "
        f"{s['contrasts_passed']}/{s['contrasts_total']} physics contrasts PASSED "
        f"in {s['elapsed_s']:.2f}s | Report -> {REPORT_PATH.relative_to(ROOT_DIR)}"
    )
    print("=" * 104)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run HydBot-4W MuJoCo 4.2.0 v5 Validation Suite")
    parser.add_argument("--xml-only", action="store_true", help="Run XML preflight only")
    args = parser.parse_args()

    report = run_all_v5_validations(xml_only=args.xml_only)
    print_summary(report)
    if report["summary"]["mode"] == "preflight_only":
        return 0 if report["preflight"]["all_xml_passed"] else 1
    return 0 if report["summary"].get("all_physics_passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
