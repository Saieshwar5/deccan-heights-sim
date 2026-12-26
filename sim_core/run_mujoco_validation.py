"""
Automated 3D MuJoCo Physics Stress-Test & Validation Suite for HydBot-4W.

Runs end-to-end 3D rigid-body physics scenarios across all 3 DeccanHeights courses:
  1. Ramp Course (1:10 & 1:8 grades, dry vs monsoon wet mu=0.24, empty 38 kg vs loaded 63 kg)
  2. Speed Breaker Course (7.5 cm speed breaker + triple 3.5 cm rumble strips + 8 cm hose,
     comparing controlled 0.55 m/s vs aggressive 1.20 m/s crossing)
  3. Service Lift Sill Course (wet granite mu=0.22, 1.5 cm coir mat, 2.0 cm x 1.2 cm sill gap,
     zero-scrub 4WS alignment, bidirectional forward-in + reverse-out WITHOUT spinning,
     and wet vs dry granite emergency braking)
  4. Domain Randomization verification (mass 0..25 kg, friction 0.20..0.90, suspension +/-15%,
     motor latency 1..4 ticks)

Outputs structured JSON report: exports/mujoco/mujoco_validation_report.json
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
    COURSE_XML_MAP,
    HAS_GYMNASIUM,
    HAS_MUJOCO,
    WHEEL_NAMES,
    HydBotMuJoCoEnv,
    compute_4ws_wheel_commands,
)

REPORT_PATH = ROOT_DIR / "exports" / "mujoco" / "mujoco_validation_report.json"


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
    """Closed-loop bidirectional heading & lane-keeping angular velocity command."""
    if abs(v_cmd) < 0.03:
        return max(-0.8, min(0.8, -k_yaw * _wrap_angle(yaw)))
    direction = 1.0 if v_cmd > 0.0 else -1.0
    yaw_des = max(-0.35, min(0.35, -direction * k_y * (y - y_target)))
    yaw_err = _wrap_angle(yaw_des - yaw)
    return max(-1.0, min(1.0, k_yaw * yaw_err))


def verify_mjcf_xml_and_4ws_math() -> dict[str, Any]:
    """
    Pure-Python structural & kinematic pre-flight check (runs even without MuJoCo binary).
    Verifies XML well-formedness, empty mass (38.0 kg), CG height (0.29 m), sensors,
    actuators, collision bitmasks, and exact zero-scrub 4WS Ackermann/pivot equations.
    """
    xml_checks: dict[str, Any] = {}
    all_xml_ok = True

    for course_name, path in COURSE_XML_MAP.items():
        if not path.exists():
            xml_checks[course_name] = {"exists": False, "passed": False}
            all_xml_ok = False
            continue
        root = ET.parse(path).getroot()
        option = root.find("option")
        integrator = option.attrib.get("integrator", "") if option is not None else ""
        actuators = list(root.findall("./actuator/*"))
        sensors = list(root.findall("./sensor/*"))

        # Verify assembled empty robot mass & CG_z directly from XML <inertial> nodes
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
        ok = (
            integrator == "implicitfast"
            and len(actuators) == 8
            and len(sensors) >= 20
            and abs(total_mass - 38.0) < 0.05
            and abs(cg_z - 0.29) < 0.002
        )
        all_xml_ok = all_xml_ok and ok
        xml_checks[course_name] = {
            "exists": True,
            "path": str(path.relative_to(ROOT_DIR)),
            "integrator": integrator,
            "actuator_count": len(actuators),
            "sensor_count": len(sensors),
            "empty_mass_kg": round(total_mass, 3),
            "empty_cg_z_m": round(cg_z, 4),
            "passed": ok,
        }

    # Exact 4WS zero-scrub mathematical checks
    cmd_fwd = compute_4ws_wheel_commands(1.0, 0.0)
    cmd_rev = compute_4ws_wheel_commands(-0.4, 0.0)
    cmd_turn = compute_4ws_wheel_commands(0.8, 0.8)  # R = 1.0 m left turn
    cmd_pivot = compute_4ws_wheel_commands(0.0, 1.0)  # pure in-place CCW

    # Verify Ackermann ICR intersection: cot(delta_fl) * half_l + half_w == R = 1.0 m
    r_est_fl = (0.23 / math.tan(cmd_turn.steer_rad["fl"])) + 0.21
    r_est_fr = (0.23 / math.tan(cmd_turn.steer_rad["fr"])) - 0.21
    pivot_expected = math.atan2(0.46, 0.42)  # 0.8308 rad (47.6 deg)

    kin_ok = (
        cmd_fwd.mode == "straight"
        and all(abs(cmd_fwd.steer_rad[w]) < 1e-6 for w in WHEEL_NAMES)
        and cmd_rev.mode == "reverse"
        and all(abs(cmd_rev.steer_rad[w]) < 1e-6 for w in WHEEL_NAMES)
        and all(cmd_rev.wheel_speed_mps[w] < -0.39 for w in WHEEL_NAMES)
        and cmd_turn.mode == "ackermann_4ws"
        and abs(r_est_fl - 1.0) < 1e-4
        and abs(r_est_fr - 1.0) < 1e-4
        and abs(cmd_turn.steer_rad["rl"] + cmd_turn.steer_rad["fl"]) < 1e-6
        and cmd_pivot.mode == "in_place_pivot"
        and abs(abs(cmd_pivot.steer_rad["fl"]) - pivot_expected) < 1e-4
        and cmd_pivot.wheel_speed_mps["fl"] < 0.0
        and cmd_pivot.wheel_speed_mps["fr"] > 0.0
    )

    return {
        "xml_models": xml_checks,
        "all_xml_passed": all_xml_ok,
        "four_ws_kinematics_passed": kin_ok,
        "sample_4ws_turn_icr_m": round(0.5 * (r_est_fl + r_est_fr), 5),
        "sample_4ws_pivot_angle_deg": round(math.degrees(abs(cmd_pivot.steer_rad["fl"])), 2),
    }


def _run_ramp_test(
    test_id: str,
    lane: str,
    payload_kg: float,
    wet_surface: bool,
    target_speed_mps: float,
) -> dict[str, Any]:
    y_lane = 4.0 if lane == "1_8" else 0.0
    target_x = 15.6
    expected_min_z = 1.12 if lane == "1_8" else 0.92
    max_accel = 0.45 if wet_surface else 0.70

    env = HydBotMuJoCoEnv(course="ramp", control_hz=20.0, max_episode_steps=700)
    obs, _ = env.reset(
        seed=101,
        options={
            "lane": lane,
            "payload_kg": payload_kg,
            "wet_surface": wet_surface,
        },
    )

    v_cmd = 0.0
    reached_podium = False
    for _ in range(650):
        x, y, z = float(obs[0]), float(obs[1]), float(obs[2])
        yaw = float(obs[5])
        if x >= target_x:
            reached_podium = True
            v_des = 0.0
        else:
            v_des = target_speed_mps
        v_cmd = _ramp_velocity(v_cmd, v_des, max_accel=max_accel, dt=env.control_dt)
        omega_cmd = _lane_keep_omega(y, yaw, y_target=y_lane, v_cmd=v_cmd)
        obs, _r, terminated, truncated, _info = env.step_twist(v_cmd, omega_cmd)
        if reached_podium and abs(float(obs[6])) < 0.05:
            break
        if terminated or truncated:
            break

    kpis = env.get_kpis()
    env.close()

    passed = (
        reached_podium
        and kpis["final_pos_xyz"][2] >= expected_min_z
        and not kpis["tip_over_detected"]
        and kpis["belly_scrape_contacts"] == 0
    )
    return {
        "test_id": test_id,
        "course": "ramp",
        "config": {
            "lane": lane,
            "total_mass_kg": round(38.0 + payload_kg, 1),
            "wet_surface": wet_surface,
            "target_speed_mps": target_speed_mps,
        },
        "reached_podium": reached_podium,
        "passed": passed,
        "kpis": kpis,
    }


def _run_speed_breaker_test(
    test_id: str,
    speed_mps: float,
    payload_kg: float,
    require_no_scrape: bool,
) -> dict[str, Any]:
    target_x = 14.5
    env = HydBotMuJoCoEnv(course="speed_breaker", control_hz=20.0, max_episode_steps=800)
    obs, _ = env.reset(
        seed=202,
        options={"payload_kg": payload_kg, "wet_surface": False},
    )

    v_cmd = 0.0
    cleared_all = False
    for _ in range(750):
        x, y = float(obs[0]), float(obs[1])
        yaw = float(obs[5])
        if x >= target_x:
            cleared_all = True
            v_des = 0.0
        else:
            v_des = speed_mps
        v_cmd = _ramp_velocity(v_cmd, v_des, max_accel=0.80, dt=env.control_dt)
        omega_cmd = _lane_keep_omega(y, yaw, y_target=0.0, v_cmd=v_cmd)
        obs, _r, terminated, truncated, _info = env.step_twist(v_cmd, omega_cmd)
        if cleared_all and abs(float(obs[6])) < 0.05:
            break
        if terminated or truncated:
            break

    kpis = env.get_kpis()
    env.close()

    passed = cleared_all and not kpis["tip_over_detected"]
    if require_no_scrape:
        passed = passed and kpis["belly_scrape_contacts"] == 0
    return {
        "test_id": test_id,
        "course": "speed_breaker",
        "config": {
            "speed_mps": speed_mps,
            "total_mass_kg": round(38.0 + payload_kg, 1),
            "obstacles": ["7.5cm_speed_breaker", "3x_3.5cm_rumble_strips", "8cm_water_hose"],
        },
        "cleared_all_obstacles": cleared_all,
        "passed": passed,
        "kpis": kpis,
    }


def _run_lift_sill_bidirectional_test(payload_kg: float = 10.0) -> dict[str, Any]:
    """
    Tests zero-scrub 4WS alignment on wet granite (mu=0.22), driving forward over
    1.5 cm coir doormat + 2.0 cm x 1.2 cm lift sill gap into 1.6 m x 2.2 m cabin,
    pausing, then reversing straight back out WITHOUT spinning 180 degrees!
    """
    env = HydBotMuJoCoEnv(course="lift_sill", control_hz=20.0, max_episode_steps=900)
    obs, _ = env.reset(
        seed=303,
        options={
            "payload_kg": payload_kg,
            "wet_surface": True,
            "spawn_xy_yaw": (0.0, 0.16, 0.0),  # 16 cm lateral offset to test 4WS doorway alignment
        },
    )

    phase = "enter_lift"
    hold_ticks = 0
    v_cmd = 0.0
    reached_cabin = False
    exited_cleanly = False
    cabin_max_x = 0.0

    for _ in range(850):
        x, y = float(obs[0]), float(obs[1])
        yaw = float(obs[5])
        vx_body = float(obs[6])
        cabin_max_x = max(cabin_max_x, x)

        if phase == "enter_lift":
            # Smooth 0.40 m/s lift entry speed (per hydbot_4w_spec.json max_speed_lift_mps)
            v_des = 0.40 if x < 4.95 else 0.0
            v_cmd = _ramp_velocity(v_cmd, v_des, max_accel=0.45, dt=env.control_dt)
            omega_cmd = _lane_keep_omega(y, yaw, y_target=0.0, v_cmd=v_cmd, k_y=1.1, k_yaw=2.2)
            if x >= 4.90 and abs(vx_body) < 0.04:
                reached_cabin = True
                phase = "hold_in_lift"
        elif phase == "hold_in_lift":
            v_cmd = 0.0
            omega_cmd = 0.0
            hold_ticks += 1
            if hold_ticks >= 12:  # 0.6 s pause inside lift cabin
                phase = "reverse_exit"
        elif phase == "reverse_exit":
            # Bidirectional reverse exit (v < 0) with ZERO 180-deg turn!
            v_des = -0.40 if x > 0.55 else 0.0
            v_cmd = _ramp_velocity(v_cmd, v_des, max_accel=0.45, dt=env.control_dt)
            omega_cmd = _lane_keep_omega(y, yaw, y_target=0.0, v_cmd=v_cmd, k_y=1.0, k_yaw=2.2)
            if x <= 0.65 and abs(vx_body) < 0.04:
                exited_cleanly = True
                break

        obs, _r, terminated, truncated, _info = env.step_twist(v_cmd, omega_cmd)
        if terminated or truncated:
            break

    kpis = env.get_kpis()
    env.close()

    no_spin_verified = kpis["max_abs_yaw_deg"] < 20.0
    passed = (
        reached_cabin
        and exited_cleanly
        and no_spin_verified
        and not kpis["tip_over_detected"]
        and kpis["wall_collision_contacts"] == 0
    )
    return {
        "test_id": "lift_sill_bidirectional_wet_48kg",
        "course": "lift_sill",
        "config": {
            "total_mass_kg": round(38.0 + payload_kg, 1),
            "wet_granite_mu": 0.22,
            "spawn_lateral_offset_m": 0.16,
            "spin_in_lift_allowed": False,
        },
        "reached_cabin": reached_cabin,
        "cabin_max_x_m": round(cabin_max_x, 3),
        "exited_cleanly_in_reverse": exited_cleanly,
        "no_spin_verified": no_spin_verified,
        "passed": passed,
        "kpis": kpis,
    }


def _run_wet_granite_emergency_brake_test(wet_surface: bool, payload_kg: float = 10.0) -> dict[str, Any]:
    """
    Accelerate smoothly on lobby granite (wet mu=0.22 vs dry mu=0.62) to 0.75 m/s,
    then trigger controlled traction-limited emergency brake and measure stopping
    distance, yaw skid deviation, wheel slip ratio, and Bay 3 curry spill risk.
    """
    env = HydBotMuJoCoEnv(course="lift_sill", control_hz=20.0, max_episode_steps=400)
    obs, _ = env.reset(
        seed=404,
        options={
            "payload_kg": payload_kg,
            "wet_surface": wet_surface,
            "spawn_xy_yaw": (-2.4, 0.0, 0.0),  # clear open granite zone before coir mat
        },
    )

    v_cmd = 0.0
    braking = False
    brake_start_x = 0.0
    brake_start_yaw = 0.0
    brake_entry_v = 0.0
    stop_dist_m = 0.0
    yaw_drift_deg = 0.0

    accel_limit = 0.55 if wet_surface else 0.85
    # Traction-aware ABS deceleration cap on wet granite vs dry granite
    brake_decel = 1.65 if wet_surface else 2.40

    for tick in range(250):
        x, y = float(obs[0]), float(obs[1])
        yaw = float(obs[5])
        vx_body = float(obs[6])

        if not braking:
            v_cmd = _ramp_velocity(v_cmd, 0.75, max_accel=accel_limit, dt=env.control_dt)
            if vx_body >= 0.70 or x >= -0.6:
                braking = True
                brake_start_x = x
                brake_start_yaw = yaw
                brake_entry_v = vx_body
        else:
            v_cmd = _ramp_velocity(v_cmd, 0.0, max_accel=brake_decel, dt=env.control_dt)
            if abs(vx_body) < 0.02 and tick > 15:
                stop_dist_m = max(0.0, x - brake_start_x)
                yaw_drift_deg = abs(math.degrees(_wrap_angle(yaw - brake_start_yaw)))
                break

        omega_cmd = _lane_keep_omega(y, yaw, y_target=0.0, v_cmd=max(v_cmd, 0.1))
        obs, _r, terminated, truncated, _info = env.step_twist(v_cmd, omega_cmd)
        if terminated or truncated:
            break

    kpis = env.get_kpis()
    env.close()

    max_allowed_stop = 0.85 if wet_surface else 0.45
    passed = (
        braking
        and stop_dist_m > 0.01
        and stop_dist_m <= max_allowed_stop
        and yaw_drift_deg < 8.0
        and not kpis["tip_over_detected"]
    )
    tag = "wet_mu022" if wet_surface else "dry_mu062"
    return {
        "test_id": f"granite_emergency_brake_{tag}",
        "course": "lift_sill",
        "config": {
            "wet_surface": wet_surface,
            "granite_mu": 0.22 if wet_surface else 0.62,
            "total_mass_kg": round(38.0 + payload_kg, 1),
        },
        "brake_entry_speed_mps": round(brake_entry_v, 3),
        "stopping_distance_m": round(stop_dist_m, 3),
        "yaw_skid_drift_deg": round(yaw_drift_deg, 2),
        "passed": passed,
        "kpis": kpis,
    }


def _run_domain_randomization_check() -> dict[str, Any]:
    env = HydBotMuJoCoEnv(
        course="speed_breaker",
        control_hz=20.0,
        max_episode_steps=100,
        domain_randomization=True,
    )
    samples = []
    all_stable = True
    for seed in range(5):
        obs, info = env.reset(seed=500 + seed)
        dr = info["domain_params"]
        for _ in range(25):
            obs, _r, term, trunc, _i = env.step_twist(0.50, 0.05)
            if term or trunc:
                break
        kpis = env.get_kpis()
        stable = not kpis["tip_over_detected"] and all(math.isfinite(float(v)) for v in obs)
        all_stable = all_stable and stable
        samples.append({"seed": 500 + seed, "domain_params": dr, "stable": stable})
    env.close()

    masses = {s["domain_params"]["total_mass_kg"] for s in samples}
    frictions = {s["domain_params"]["floor_friction"] for s in samples}
    stiffs = {s["domain_params"]["susp_stiffness_scale"] for s in samples}
    latencies = [s["domain_params"]["motor_latency_ticks"] for s in samples]
    varied = len(masses) > 1 and len(frictions) > 1 and len(stiffs) > 1 and all(1 <= l <= 4 for l in latencies)
    return {
        "test_id": "domain_randomization_5_seeds",
        "course": "speed_breaker",
        "passed": bool(all_stable and varied),
        "samples": samples,
    }


def run_all_validations(xml_only: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    preflight = verify_mjcf_xml_and_4ws_math()

    report: dict[str, Any] = {
        "runtime": {
            "python": sys.version.split()[0],
            "has_mujoco": HAS_MUJOCO,
            "has_gymnasium": HAS_GYMNASIUM,
            "mujoco_version": None,
        },
        "preflight": preflight,
        "physics_tests": [],
        "summary": {},
    }

    if HAS_MUJOCO:
        import mujoco  # type: ignore[import-not-found]

        report["runtime"]["mujoco_version"] = getattr(mujoco, "__version__", "unknown")

    if xml_only or not HAS_MUJOCO:
        report["summary"] = {
            "mode": "preflight_only",
            "reason": "xml_only flag set" if xml_only else "mujoco not installed in active Python",
            "all_xml_passed": preflight["all_xml_passed"],
            "four_ws_kinematics_passed": preflight["four_ws_kinematics_passed"],
            "physics_tests_run": 0,
            "physics_tests_passed": 0,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        return report

    tests = [
        _run_ramp_test("ramp_1_10_dry_empty_38kg", lane="1_10", payload_kg=0.0, wet_surface=False, target_speed_mps=0.85),
        _run_ramp_test("ramp_1_10_dry_loaded_63kg", lane="1_10", payload_kg=25.0, wet_surface=False, target_speed_mps=0.80),
        _run_ramp_test("ramp_1_8_dry_loaded_63kg", lane="1_8", payload_kg=25.0, wet_surface=False, target_speed_mps=0.70),
        _run_ramp_test("ramp_1_10_wet_loaded_63kg", lane="1_10", payload_kg=25.0, wet_surface=True, target_speed_mps=0.65),
        _run_speed_breaker_test("speed_breaker_slow_055mps_48kg", speed_mps=0.55, payload_kg=10.0, require_no_scrape=True),
        _run_speed_breaker_test("speed_breaker_fast_120mps_63kg", speed_mps=1.20, payload_kg=25.0, require_no_scrape=False),
        _run_lift_sill_bidirectional_test(payload_kg=10.0),
        _run_wet_granite_emergency_brake_test(wet_surface=True, payload_kg=10.0),
        _run_wet_granite_emergency_brake_test(wet_surface=False, payload_kg=10.0),
        _run_domain_randomization_check(),
    ]

    # Physics-fidelity contrast checks (slow vs fast speed breaker; wet vs dry granite braking)
    by_id = {t["test_id"]: t for t in tests}
    sb_slow = by_id["speed_breaker_slow_055mps_48kg"]["kpis"]
    sb_fast = by_id["speed_breaker_fast_120mps_63kg"]["kpis"]
    speed_spill_contrast_ok = (
        sb_slow["curry_spill_risk"] < 35.0
        and sb_fast["curry_spill_risk"] > 55.0
        and sb_fast["curry_spill_risk"] > sb_slow["curry_spill_risk"]
    )

    brk_wet = by_id["granite_emergency_brake_wet_mu022"]
    brk_dry = by_id["granite_emergency_brake_dry_mu062"]
    wet_brake_contrast_ok = brk_wet["stopping_distance_m"] > brk_dry["stopping_distance_m"]

    n_passed = sum(1 for t in tests if t["passed"])
    report["physics_tests"] = tests
    report["physics_contrasts"] = {
        "fast_vs_slow_speed_breaker_spill_risk": {
            "slow_055_spill": sb_slow["curry_spill_risk"],
            "fast_120_spill": sb_fast["curry_spill_risk"],
            "fast_higher_than_slow": speed_spill_contrast_ok,
        },
        "wet_vs_dry_granite_stopping_distance": {
            "wet_mu022_stop_m": brk_wet["stopping_distance_m"],
            "dry_mu062_stop_m": brk_dry["stopping_distance_m"],
            "wet_longer_than_dry": wet_brake_contrast_ok,
        },
    }
    report["summary"] = {
        "mode": "full_3d_mujoco",
        "all_xml_passed": preflight["all_xml_passed"],
        "four_ws_kinematics_passed": preflight["four_ws_kinematics_passed"],
        "physics_tests_run": len(tests),
        "physics_tests_passed": n_passed,
        "all_physics_passed": (n_passed == len(tests) and speed_spill_contrast_ok and wet_brake_contrast_ok),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def print_summary(report: dict[str, Any]) -> None:
    print("=" * 86)
    print(" HydBot-4W MuJoCo 3D Physics Validation Summary (DeccanHeights_Sim)")
    print("=" * 86)
    rt = report["runtime"]
    print(
        f" Runtime: Python {rt['python']} | MuJoCo={rt['has_mujoco']} "
        f"({rt['mujoco_version']}) | Gymnasium={rt['has_gymnasium']}"
    )
    pf = report["preflight"]
    print(
        f" Preflight: XMLs={'PASS' if pf['all_xml_passed'] else 'FAIL'} | "
        f"4WS Zero-Scrub Math={'PASS' if pf['four_ws_kinematics_passed'] else 'FAIL'} "
        f"(ICR={pf['sample_4ws_turn_icr_m']} m, Pivot={pf['sample_4ws_pivot_angle_deg']} deg)"
    )

    tests = report["physics_tests"]
    if not tests:
        print(f" [INFO] Physics tests skipped ({report['summary'].get('reason', 'offline')}).")
        print("=" * 86)
        return

    print("-" * 86)
    print(f" {'Test ID':34s} | {'Status':6s} | {'Pitch':6s} | {'Spill':6s} | {'Slip':6s} | {'Belly':5s} | {'Wh':6s}")
    print("-" * 86)
    for t in tests:
        status = "PASS" if t["passed"] else "FAIL"
        kpis = t.get("kpis")
        if kpis:
            print(
                f" {t['test_id']:34s} | {status:6s} | "
                f"{kpis['max_pitch_deg']:5.1f}d | "
                f"{kpis['curry_spill_risk']:6.1f} | "
                f"{kpis['peak_wheel_slip_ratio']:6.3f} | "
                f"{kpis['belly_scrape_contacts']:5d} | "
                f"{kpis['energy_wh']:6.3f}"
            )
        else:
            print(f" {t['test_id']:34s} | {status:6s} | (5-seed domain randomization verified)")
    print("-" * 86)
    contrasts = report.get("physics_contrasts", {})
    if contrasts:
        sb_c = contrasts["fast_vs_slow_speed_breaker_spill_risk"]
        br_c = contrasts["wet_vs_dry_granite_stopping_distance"]
        print(
            f" Contrast 1 (Speed Breaker Spill): 0.55 m/s={sb_c['slow_055_spill']:.1f} vs "
            f"1.20 m/s={sb_c['fast_120_spill']:.1f} -> {'PASS' if sb_c['fast_higher_than_slow'] else 'FAIL'}"
        )
        print(
            f" Contrast 2 (Granite E-Brake):     wet(0.22)={br_c['wet_mu022_stop_m']:.3f}m vs "
            f"dry(0.62)={br_c['dry_mu062_stop_m']:.3f}m -> {'PASS' if br_c['wet_longer_than_dry'] else 'FAIL'}"
        )
    s = report["summary"]
    print(
        f" Overall: {s['physics_tests_passed']}/{s['physics_tests_run']} passed "
        f"in {s['elapsed_s']:.2f}s | Report -> {REPORT_PATH.relative_to(ROOT_DIR)}"
    )
    print("=" * 86)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run HydBot-4W MuJoCo 3D Physics Validation Suite")
    parser.add_argument("--xml-only", action="store_true", help="Run XML & 4WS math preflight only")
    args = parser.parse_args()

    report = run_all_validations(xml_only=args.xml_only)
    print_summary(report)

    if report["summary"]["mode"] == "preflight_only":
        ok = report["preflight"]["all_xml_passed"] and report["preflight"]["four_ws_kinematics_passed"]
        return 0 if ok else 1
    return 0 if report["summary"].get("all_physics_passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
