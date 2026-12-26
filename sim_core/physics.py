"""
Realistic 4-Wheel Steering (4WS) Bidirectional Vehicle Dynamics, Suspension Bounce,
Wet-Friction Slip, Liquid Spill-Risk Meter, and LiFePO4 Battery Model for HydBot-4W.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class WheelState:
    steer_fl: float = 0.0
    steer_fr: float = 0.0
    steer_rl: float = 0.0
    steer_rr: float = 0.0
    slip_ratio: float = 0.0


@dataclass
class RobotPhysicsState:
    robot_id: str
    x: float
    y: float
    z: float = 0.0
    level: str = "G"           # "B1" | "G" | "F12"
    yaw: float = 0.0
    v: float = 0.0             # signed longitudinal velocity (+ forward, - bidirectional reverse)
    omega: float = 0.0         # yaw rate (rad/s)
    accel: float = 0.0         # m/s^2
    jerk: float = 0.0          # m/s^3
    pitch_deg: float = 0.0     # ramp + speed-breaker suspension pitch
    payload_kg: float = 8.0
    battery_wh: float = 1080.0
    capacity_wh: float = 1200.0
    motor_temp_c: float = 38.0
    spill_risk_peak: float = 0.0   # 0..100 (target < 25 so Indian curries/sambar never spill!)
    distance_traveled_m: float = 0.0
    energy_used_wh: float = 0.0
    wheels: WheelState = field(default_factory=WheelState)

    @property
    def soc_pct(self) -> float:
        return round(max(0.0, min(100.0, (self.battery_wh / self.capacity_wh) * 100.0)), 2)


class HydBotPhysicsModel:
    """20 Hz realistic ground-contact & power dynamics for 50x66x95cm HydBot-4W."""

    WHEELBASE = 0.46
    TRACK = 0.42
    EMPTY_MASS_KG = 38.0
    GRAVITY = 9.81
    MAX_ACCEL_DRY = 0.90       # smooth jerk-limited accel for hot food stability
    MAX_BRAKE_DRY = 2.40       # emergency ultrasonic braking
    MAX_JERK = 1.60            # m/s^3 comfort cap

    def __init__(self, ambient_temp_c: float = 36.0):
        self.ambient_temp_c = ambient_temp_c

    def compute_4ws_angles(self, v: float, omega: float) -> WheelState:
        """Compute exact zero-scrub symmetric 4-Wheel Steering angles (prevents marble skid marks!)."""
        ws = WheelState()
        if abs(omega) < 1e-4:
            return ws
        if abs(v) < 0.05:
            # Pure in-place zero-scrub rotation (wheels tangent to turning circle)
            ang = math.atan2(self.WHEELBASE, self.TRACK)
            ws.steer_fl = -ang
            ws.steer_fr = ang
            ws.steer_rl = ang
            ws.steer_rr = -ang
            return ws

        # Counter-steering 4WS (front & rear steer opposite for tight indoor radius)
        radius = v / omega
        half_l = self.WHEELBASE / 2.0
        half_w = self.TRACK / 2.0
        r_left = radius - half_w
        r_right = radius + half_w
        ws.steer_fl = math.atan2(half_l, r_left) if abs(r_left) > 0.05 else math.copysign(1.2, omega)
        ws.steer_fr = math.atan2(half_l, r_right) if abs(r_right) > 0.05 else math.copysign(1.2, omega)
        ws.steer_rl = -ws.steer_fl
        ws.steer_rr = -ws.steer_fr
        return ws

    def step(
        self,
        st: RobotPhysicsState,
        cmd_v: float,
        cmd_omega: float,
        dt: float,
        surface_friction: float = 0.85,
        ramp_grade_pct: float = 0.0,
        over_speed_breaker: bool = False,
        led_on: bool = False,
        emergency_brake: bool = False,
    ) -> dict[str, float]:
        """Advance vehicle kinematics, traction slip, suspension pitch, curry spill risk, and LFP battery."""
        total_mass = self.EMPTY_MASS_KG + st.payload_kg
        grade_rad = math.atan(ramp_grade_pct / 100.0)

        # Wet-surface traction limit (monsoon wet granite mu=0.24 limits safe braking/accel!)
        mu_eff = max(0.18, surface_friction)
        max_a_traction = mu_eff * self.GRAVITY * 0.65
        max_accel = min(self.MAX_ACCEL_DRY, max_a_traction)
        max_brake = min(self.MAX_BRAKE_DRY, mu_eff * self.GRAVITY * 0.90)

        desired_a = (cmd_v - st.v) / max(dt, 1e-3)
        if emergency_brake:
            # Bypass comfort jerk limit for life-safety emergency stop
            clamped_a = max(-max_brake, min(max_brake, desired_a))
        else:
            limit_a = max_brake if (cmd_v * st.v < 0 or abs(cmd_v) < abs(st.v)) else max_accel
            target_a = max(-limit_a, min(limit_a, desired_a))
            max_da = self.MAX_JERK * dt
            clamped_a = max(st.accel - max_da, min(st.accel + max_da, target_a))

        st.jerk = (clamped_a - st.accel) / max(dt, 1e-3)
        st.accel = clamped_a

        # Tire slip estimation on wet granite / steep ramp
        slip = 0.0
        if mu_eff < 0.35 and abs(st.accel) > 0.8:
            slip = min(0.28, (abs(st.accel) - 0.8) * 0.15)
        st.wheels = self.compute_4ws_angles(st.v, cmd_omega)
        st.wheels.slip_ratio = round(slip, 3)

        # Integrate pose
        st.v += st.accel * dt * (1.0 - slip)
        if abs(cmd_v) < 0.01 and abs(st.v) < 0.02:
            st.v = 0.0
        st.omega = max(-1.1, min(1.1, cmd_omega))
        st.yaw = (st.yaw + st.omega * dt + math.pi) % (2 * math.pi) - math.pi

        ds = st.v * dt
        st.x += math.cos(st.yaw) * ds
        st.y += math.sin(st.yaw) * ds
        st.z += math.sin(grade_rad) * ds
        st.distance_traveled_m += abs(ds)

        # Suspension pitch & Indian hot-food spill risk (0..100)
        bump_pitch = (abs(st.v) * 6.5) if over_speed_breaker else 0.0
        st.pitch_deg = round(math.degrees(grade_rad) + bump_pitch, 2)
        lat_g = abs(st.v * st.omega) / self.GRAVITY
        long_g = abs(st.accel) / self.GRAVITY
        bump_g = (abs(st.v) ** 2) * 0.42 if over_speed_breaker else 0.0
        inst_spill = min(100.0, (long_g * 55.0 + lat_g * 75.0 + bump_g * 80.0 + abs(st.jerk) * 3.5))
        st.spill_risk_peak = round(max(st.spill_risk_peak, inst_spill), 1)

        # Realistic Power & Thermal Model (Compute+6Cam + Rolling + Ramp Gravity + LED)
        rolling_w = 0.022 * total_mass * self.GRAVITY * abs(st.v) / 0.78
        gravity_w = max(0.0, total_mass * self.GRAVITY * math.sin(grade_rad) * st.v / 0.75)
        compute_cam_w = 28.0
        led_w = 12.0 if led_on else 0.0
        total_w = compute_cam_w + led_w + rolling_w + gravity_w + (8.0 if abs(st.v) > 0.05 else 0.0)

        delta_wh = total_w * (dt / 3600.0)
        st.energy_used_wh += delta_wh
        st.battery_wh = max(0.0, st.battery_wh - delta_wh)
        # Thermal equilibrium toward ambient + motor load heat (45°C Hyderabad summer test)
        target_temp = self.ambient_temp_c + 4.0 + (total_w / 22.0)
        st.motor_temp_c += (target_temp - st.motor_temp_c) * min(1.0, dt * 0.05)

        return {
            "power_w": round(total_w, 1),
            "inst_spill_risk": round(inst_spill, 1),
            "slip_ratio": round(slip, 3),
        }
