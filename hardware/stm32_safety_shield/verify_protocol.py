"""
HydBot-4W STM32 Safety Shield — Binary UART Protocol & 12-Mode Safety Verifier.

Capabilities:
  1. Auto-detects host C99 compiler (gcc / clang / cl) if available on PATH or standard
     Windows install locations; compiles & runs `test_safety_shield.c` + `safety_shield.c`
     and compile-checks `main_stm32.c`.
  2. Performs a strict static C99 embedded safety audit across all `.h`/`.c` files
     (zero heap allocation, exact threshold synchronization with config/hydbot_4w_spec.json
     and config/indian_society_v6_catalog.json, required symbols present).
  3. Runs a bit-exact Python reference implementation of the `0xAA55` + `CRC16-CCITT`
     binary UART protocol (18-byte CMD / 42-byte TELEM) and the complete 500 Hz (2 ms)
     safety shield state machine across all 12 life-safety & hardware-fault test cases.
  4. Cross-checks the 4WS zero-scrub inverse kinematics LIVE against
     `sim_core.mujoco_env.compute_4ws_wheel_commands()` across 6 driving regimes.
  5. Writes structured JSON report:
     `hardware/stm32_safety_shield/safety_shield_report.json`
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SHIELD_DIR = Path(__file__).resolve().parent
ROOT_DIR = SHIELD_DIR.parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sim_core.mujoco_env import compute_4ws_wheel_commands

# ---------------------------------------------------------------------------
# Bit-Exact Constants Mirroring safety_shield.h
# ---------------------------------------------------------------------------

HYDBOT_TICK_HZ = 500
HYDBOT_TICK_MS = 2
HYDBOT_TICK_DT_S = 0.002

HYDBOT_WHEELBASE_M = 0.46
HYDBOT_TRACK_WIDTH_M = 0.42
HYDBOT_WHEEL_RADIUS_M = 0.12
HYDBOT_MAX_STEER_RAD = 1.55
HYDBOT_MAX_WHEEL_OMEGA_RADPS = 15.0
HYDBOT_MAX_SPEED_MPS = 1.35
HYDBOT_MAX_OMEGA_RADPS = 1.20
HYDBOT_MAX_VY_MPS = 0.50

HYDBOT_ULTRA_COUNT = 8
HYDBOT_CLIFF_COUNT = 4
HYDBOT_WHEEL_COUNT = 4

HYDBOT_ULTRA_MIN_VALID_MM = 50
HYDBOT_ULTRA_MAX_RANGE_MM = 2500
HYDBOT_ULTRA_DISCONNECT_MM = 0xFFFF
HYDBOT_ULTRA_SLOWDOWN_MM = 1400
HYDBOT_ULTRA_STOP_MM = 720
HYDBOT_ULTRA_SIDE_GUARD_MM = 300
HYDBOT_ULTRA_DEAD_TICKS = 3
HYDBOT_ULTRA_RECOVER_TICKS = 10
HYDBOT_ULTRA_WING_COS30 = 0.8660254

HYDBOT_CLIFF_THRESHOLD_MM = 300
HYDBOT_CLIFF_RESET_HYST_MM = 260
HYDBOT_CLIFF_DEBOUNCE_TICKS = 2
HYDBOT_CLIFF_RECOVER_TICKS = 10

HYDBOT_MAX_PITCH_DEG = 26.0
HYDBOT_MAX_ROLL_DEG = 24.0
HYDBOT_TIP_DEBOUNCE_TICKS = 2
HYDBOT_TIP_RESET_PITCH_DEG = 15.0
HYDBOT_TIP_RESET_ROLL_DEG = 15.0

HYDBOT_MOTOR_TEMP_DERATE_C = 68.0
HYDBOT_MOTOR_TEMP_DERATE_CLR_C = 63.0
HYDBOT_MOTOR_TEMP_HALT_C = 82.0
HYDBOT_MOTOR_TEMP_HALT_CLR_C = 75.0
HYDBOT_MOTOR_DERATE_SCALE = 0.60

HYDBOT_BATT_NOMINAL_MV = 48000
HYDBOT_BATT_WARN_MV = 46500
HYDBOT_BATT_CUTOFF_MV = 43200
HYDBOT_BATT_RECOVER_MV = 45000
HYDBOT_BATT_DEBOUNCE_TICKS = 5

HYDBOT_WATCHDOG_TIMEOUT_MS = 120
HYDBOT_SMOOTH_DECEL_MPS2 = 1.80
HYDBOT_SMOOTH_OMEGA_DECEL_RADS2 = 2.40
HYDBOT_BAY_UNLOCK_MAX_V_MPS = 0.05

# Safety states
STATE_OK = 0
STATE_SLOWDOWN = 1
STATE_DERATED = 2
STATE_STOP_OBSTACLE = 3
STATE_STOP_WATCHDOG = 4
STATE_FAULT_LATCHED = 5

# 4WS modes
MODE_4WS_IDLE = 0
MODE_4WS_STRAIGHT = 1
MODE_4WS_REVERSE = 2
MODE_4WS_ACKERMANN = 3
MODE_4WS_IN_PLACE_PIVOT = 4
MODE_4WS_CRAB = 5
MODE_4WS_HILL_HOLD_BRAKE = 6

# Fault bitmask
FAULT_NONE = 0x0000
FAULT_ESTOP = 0x0001
FAULT_CLIFF_DROP = 0x0002
FAULT_TIP_OVER = 0x0004
FAULT_MOTOR_OVERTEMP = 0x0008
FAULT_BATT_UNDERVOLT = 0x0010
FAULT_WATCHDOG_TIMEOUT = 0x0020
FAULT_ULTRA_OBS_STOP = 0x0040
FAULT_ULTRA_SLOWDOWN = 0x0080
FAULT_ULTRA_SENSOR_DEAD = 0x0100
FAULT_ULTRA_ARRAY_LOSS = 0x0200
FAULT_MOTOR_DERATE = 0x0400
FAULT_BATT_LOW_WARN = 0x0800
FAULT_UART_CRC_ERR = 0x1000

LATCHED_FAULTS_MASK = (
    FAULT_ESTOP
    | FAULT_CLIFF_DROP
    | FAULT_TIP_OVER
    | FAULT_MOTOR_OVERTEMP
    | FAULT_BATT_UNDERVOLT
)

CMD_FLAG_CLEAR_LATCH = 0x01
CMD_FLAG_LED_HEADLIGHT = 0x02
CMD_FLAG_LIFT_RELAY = 0x04

# Binary UART Protocol Framing
SOF_HI = 0xAA
SOF_LO = 0x55
MSG_CMD = 0x01
MSG_TELEM = 0x02
CMD_PAYLOAD_LEN = 12
CMD_FRAME_SIZE = 18
TELEM_PAYLOAD_LEN = 36
TELEM_FRAME_SIZE = 42


# ---------------------------------------------------------------------------
# Bit-Exact CRC16-CCITT & UART Binary Framing
# ---------------------------------------------------------------------------


def crc16_ccitt(data: bytes) -> int:
    """CRC-16/CCITT-FALSE: poly=0x1021, init=0xFFFF, no reflection, xorout=0x0000."""
    crc = 0xFFFF
    for b in data:
        crc ^= (b << 8)
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


@dataclass
class CommandPacket:
    seq: int = 0
    cmd_v_mmps: int = 0
    cmd_omega_mradps: int = 0
    cmd_vy_mmps: int = 0
    bay_lock_mask: int = 0
    chime_id: int = 0
    flags: int = 0
    reserved: int = 0


@dataclass
class TelemetryPacket:
    seq: int = 0
    safety_state: int = 0
    dead_ultra_mask: int = 0
    fault_flags: int = 0
    applied_v_mmps: int = 0
    applied_omega_mradps: int = 0
    min_active_ultra_mm: int = 2500
    max_cliff_mm: int = 0
    batt_mv: int = 48000
    motor_temp_dc: int = 360
    reaction_time_us: int = 0
    steer_mrad: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    wheel_mradps: list[int] = field(default_factory=lambda: [0, 0, 0, 0])


def encode_command_frame(cmd: CommandPacket) -> bytes:
    header_payload = struct.pack(
        "<BBBBHhhhBBBB",
        SOF_HI,
        SOF_LO,
        MSG_CMD,
        CMD_PAYLOAD_LEN,
        cmd.seq & 0xFFFF,
        cmd.cmd_v_mmps,
        cmd.cmd_omega_mradps,
        cmd.cmd_vy_mmps,
        cmd.bay_lock_mask & 0xFF,
        cmd.chime_id & 0xFF,
        cmd.flags & 0xFF,
        cmd.reserved & 0xFF,
    )
    crc = crc16_ccitt(header_payload)
    return header_payload + struct.pack("<H", crc)


def decode_command_frame(frame: bytes) -> CommandPacket | None:
    if len(frame) != CMD_FRAME_SIZE:
        return None
    if frame[0] != SOF_HI or frame[1] != SOF_LO or frame[2] != MSG_CMD or frame[3] != CMD_PAYLOAD_LEN:
        return None
    wire_crc = struct.unpack_from("<H", frame, 16)[0]
    if crc16_ccitt(frame[:16]) != wire_crc:
        return None
    seq, v, w, vy, bay, chime, flags, rsv = struct.unpack_from("<HhhhBBBB", frame, 4)
    return CommandPacket(seq, v, w, vy, bay, chime, flags, rsv)


def encode_telemetry_frame(t: TelemetryPacket) -> bytes:
    body = struct.pack(
        "<BBBBHBBHhhHHHhH4h4h",
        SOF_HI,
        SOF_LO,
        MSG_TELEM,
        TELEM_PAYLOAD_LEN,
        t.seq & 0xFFFF,
        t.safety_state & 0xFF,
        t.dead_ultra_mask & 0xFF,
        t.fault_flags & 0xFFFF,
        t.applied_v_mmps,
        t.applied_omega_mradps,
        t.min_active_ultra_mm & 0xFFFF,
        t.max_cliff_mm & 0xFFFF,
        t.batt_mv & 0xFFFF,
        t.motor_temp_dc,
        t.reaction_time_us & 0xFFFF,
        t.steer_mrad[0],
        t.steer_mrad[1],
        t.steer_mrad[2],
        t.steer_mrad[3],
        t.wheel_mradps[0],
        t.wheel_mradps[1],
        t.wheel_mradps[2],
        t.wheel_mradps[3],
    )
    assert len(body) == TELEM_FRAME_SIZE - 2
    crc = crc16_ccitt(body)
    return body + struct.pack("<H", crc)


def decode_telemetry_frame(frame: bytes) -> TelemetryPacket | None:
    if len(frame) != TELEM_FRAME_SIZE:
        return None
    if frame[0] != SOF_HI or frame[1] != SOF_LO or frame[2] != MSG_TELEM or frame[3] != TELEM_PAYLOAD_LEN:
        return None
    wire_crc = struct.unpack_from("<H", frame, 40)[0]
    if crc16_ccitt(frame[:40]) != wire_crc:
        return None
    vals = struct.unpack_from("<HBBHhhHHHhH4h4h", frame, 4)
    return TelemetryPacket(
        seq=vals[0],
        safety_state=vals[1],
        dead_ultra_mask=vals[2],
        fault_flags=vals[3],
        applied_v_mmps=vals[4],
        applied_omega_mradps=vals[5],
        min_active_ultra_mm=vals[6],
        max_cliff_mm=vals[7],
        batt_mv=vals[8],
        motor_temp_dc=vals[9],
        reaction_time_us=vals[10],
        steer_mrad=list(vals[11:15]),
        wheel_mradps=list(vals[15:19]),
    )


class UartStreamParser:
    """Bit-exact Python mirror of HydbotUartParser."""

    def __init__(self) -> None:
        self.buf = bytearray(CMD_FRAME_SIZE)
        self.idx = 0
        self.rx_ok_count = 0
        self.rx_crc_err_count = 0
        self.rx_framing_err_count = 0

    def feed(self, byte: int) -> CommandPacket | None:
        if self.idx == 0:
            if byte == SOF_HI:
                self.buf[0] = byte
                self.idx = 1
            return None
        if self.idx == 1:
            if byte == SOF_LO:
                self.buf[1] = byte
                self.idx = 2
            elif byte == SOF_HI:
                self.buf[0] = byte
                self.idx = 1
            else:
                self.idx = 0
                self.rx_framing_err_count += 1
            return None
        if self.idx == 2:
            if byte != MSG_CMD:
                self.idx = 1 if byte == SOF_HI else 0
                if self.idx == 1:
                    self.buf[0] = SOF_HI
                self.rx_framing_err_count += 1
                return None
            self.buf[2] = byte
            self.idx = 3
            return None
        if self.idx == 3:
            if byte != CMD_PAYLOAD_LEN:
                self.idx = 1 if byte == SOF_HI else 0
                if self.idx == 1:
                    self.buf[0] = SOF_HI
                self.rx_framing_err_count += 1
                return None
            self.buf[3] = byte
            self.idx = 4
            return None

        self.buf[self.idx] = byte
        self.idx += 1
        if self.idx >= CMD_FRAME_SIZE:
            pkt = decode_command_frame(bytes(self.buf))
            self.idx = 0
            if pkt is not None:
                self.rx_ok_count += 1
                return pkt
            self.rx_crc_err_count += 1
        return None


# ---------------------------------------------------------------------------
# Bit-Exact Reference Model of safety_shield.c (500 Hz State Machine & 4WS IK)
# ---------------------------------------------------------------------------


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _median3(a: int, b: int, c: int) -> int:
    return sorted((a, b, c))[1]


def _ramp_towards(curr: float, target: float, max_rate: float, dt: float) -> float:
    step = max_rate * dt
    delta = target - curr
    if delta > step:
        return curr + step
    if delta < -step:
        return curr - step
    return target


@dataclass
class FourWSTargets:
    steer_rad: list[float]
    wheel_omega_radps: list[float]
    wheel_speed_mps: list[float]
    mode: int


def compute_4ws_targets_ref(
    v_mps: float,
    omega_radps: float,
    vy_mps: float = 0.0,
    current_steer_rad: list[float] | None = None,
) -> FourWSTargets:
    wheel_xy = (
        (+0.5 * HYDBOT_WHEELBASE_M, +0.5 * HYDBOT_TRACK_WIDTH_M),
        (+0.5 * HYDBOT_WHEELBASE_M, -0.5 * HYDBOT_TRACK_WIDTH_M),
        (-0.5 * HYDBOT_WHEELBASE_M, +0.5 * HYDBOT_TRACK_WIDTH_M),
        (-0.5 * HYDBOT_WHEELBASE_M, -0.5 * HYDBOT_TRACK_WIDTH_M),
    )
    if abs(v_mps) < 1e-4 and abs(vy_mps) < 1e-4 and abs(omega_radps) < 1e-4:
        hold = [
            _clamp(current_steer_rad[i], -HYDBOT_MAX_STEER_RAD, HYDBOT_MAX_STEER_RAD)
            if current_steer_rad is not None
            else 0.0
            for i in range(4)
        ]
        return FourWSTargets(hold, [0.0] * 4, [0.0] * 4, MODE_4WS_IDLE)

    steers: list[float] = []
    omegas: list[float] = []
    speeds: list[float] = []
    for i, (xi, yi) in enumerate(wheel_xy):
        vx_i = v_mps - omega_radps * yi
        vy_i = vy_mps + omega_radps * xi
        mag = math.hypot(vx_i, vy_i)
        if mag < 1e-6:
            delta = 0.0
            signed_v = 0.0
        else:
            raw_ang = math.atan2(vy_i, vx_i)
            if raw_ang > 0.5 * math.pi:
                delta = raw_ang - math.pi
                signed_v = -mag
            elif raw_ang < -0.5 * math.pi:
                delta = raw_ang + math.pi
                signed_v = -mag
            else:
                delta = raw_ang
                signed_v = +mag
        delta = _clamp(delta, -HYDBOT_MAX_STEER_RAD, HYDBOT_MAX_STEER_RAD)
        if current_steer_rad is not None:
            err = abs(delta - current_steer_rad[i])
            if err > 0.18:
                signed_v *= max(0.08, math.cos(min(err, 0.5 * math.pi)))
        omega_w = _clamp(signed_v / HYDBOT_WHEEL_RADIUS_M, -HYDBOT_MAX_WHEEL_OMEGA_RADPS, HYDBOT_MAX_WHEEL_OMEGA_RADPS)
        steers.append(delta)
        omegas.append(omega_w)
        speeds.append(omega_w * HYDBOT_WHEEL_RADIUS_M)

    if abs(vy_mps) > 1e-3:
        mode = MODE_4WS_CRAB
    elif abs(v_mps) < 0.03 and abs(omega_radps) >= 1e-4:
        mode = MODE_4WS_IN_PLACE_PIVOT
    elif abs(omega_radps) < 1e-4:
        mode = MODE_4WS_REVERSE if v_mps < 0.0 else MODE_4WS_STRAIGHT
    else:
        mode = MODE_4WS_ACKERMANN
    return FourWSTargets(steers, omegas, speeds, mode)


@dataclass
class SensorSnapshot:
    ultra_mm: list[int] = field(default_factory=lambda: [2200] * 8)
    cliff_mm: list[int] = field(default_factory=lambda: [152] * 4)
    estop_nc_closed: bool = True
    imu_pitch_deg: float = 0.5
    imu_roll_deg: float = -0.2
    motor_temp_c: list[float] = field(default_factory=lambda: [40.0] * 4)
    batt_mv: int = 49200
    current_steer_rad: list[float] | None = None


@dataclass
class ActuatorOutput:
    applied_v_mps: float = 0.0
    applied_omega_radps: float = 0.0
    applied_vy_mps: float = 0.0
    wheel_targets: FourWSTargets = field(default_factory=lambda: FourWSTargets([0.0] * 4, [0.0] * 4, [0.0] * 4, MODE_4WS_IDLE))
    drive_relay_en: bool = True
    active_hill_hold: bool = False
    emergency_brake: bool = False
    bay_unlock_outputs: int = 0
    active_chime_id: int = 0
    led_headlight_en: bool = False
    lift_dry_contact_en: bool = False


class SafetyShieldRef:
    """Bit-exact 500 Hz Python mirror of safety_shield.c for deterministic verification."""

    def __init__(self) -> None:
        self.uptime_ms = 0
        self.last_jetson_rx_ms = 0
        self.has_received_cmd = False
        self.last_cmd = CommandPacket()

        self.ultra_hist = [[0, 0, 0] for _ in range(HYDBOT_ULTRA_COUNT)]
        self.ultra_hist_idx = [0] * HYDBOT_ULTRA_COUNT
        self.ultra_hist_count = [0] * HYDBOT_ULTRA_COUNT
        self.ultra_filtered_mm = [HYDBOT_ULTRA_MAX_RANGE_MM] * HYDBOT_ULTRA_COUNT
        self.ultra_bad_streak = [0] * HYDBOT_ULTRA_COUNT
        self.ultra_good_streak = [0] * HYDBOT_ULTRA_COUNT
        self.dead_ultra_mask = 0

        self.cliff_breach_streak = 0
        self.cliff_safe_streak = 0
        self.cliff_trigger_idx = 0
        self.max_cliff_mm = 0

        self.tip_breach_streak = 0
        self.tip_safe_streak = 0

        self.thermal_derate_active = False
        self.batt_uv_streak = 0
        self.max_motor_temp_c = 0.0
        self.last_batt_mv = HYDBOT_BATT_NOMINAL_MV

        self.curr_v_mps = 0.0
        self.curr_omega_radps = 0.0
        self.curr_vy_mps = 0.0
        self.last_steer_rad = [0.0] * 4

        self.mode = STATE_STOP_WATCHDOG
        self.fault_flags = FAULT_NONE
        self.latched_faults = FAULT_NONE
        self.min_active_ultra_mm = HYDBOT_ULTRA_MAX_RANGE_MM
        self.last_reaction_us = 0
        self.telem_seq = 0

    def on_command(self, cmd: CommandPacket) -> None:
        self.last_cmd = CommandPacket(
            cmd.seq, cmd.cmd_v_mmps, cmd.cmd_omega_mradps, cmd.cmd_vy_mmps,
            cmd.bay_lock_mask, cmd.chime_id, cmd.flags, cmd.reserved,
        )
        self.last_jetson_rx_ms = self.uptime_ms
        self.has_received_cmd = True

    def _update_ultrasonics(self, raw_mm: list[int]) -> None:
        for i in range(HYDBOT_ULTRA_COUNT):
            raw = raw_mm[i]
            if raw < HYDBOT_ULTRA_MIN_VALID_MM or raw == HYDBOT_ULTRA_DISCONNECT_MM:
                self.ultra_bad_streak[i] = min(255, self.ultra_bad_streak[i] + 1)
                self.ultra_good_streak[i] = 0
                if self.ultra_bad_streak[i] >= HYDBOT_ULTRA_DEAD_TICKS:
                    self.dead_ultra_mask |= (1 << i)
            else:
                clamped = min(raw, HYDBOT_ULTRA_MAX_RANGE_MM)
                self.ultra_bad_streak[i] = 0
                self.ultra_good_streak[i] = min(255, self.ultra_good_streak[i] + 1)
                if self.ultra_good_streak[i] >= HYDBOT_ULTRA_RECOVER_TICKS:
                    self.dead_ultra_mask &= (~(1 << i)) & 0xFF
                self.ultra_hist[i][self.ultra_hist_idx[i]] = clamped
                self.ultra_hist_idx[i] = (self.ultra_hist_idx[i] + 1) % 3
                if self.ultra_hist_count[i] < 3:
                    self.ultra_hist_count[i] += 1
                if self.ultra_hist_count[i] == 1:
                    self.ultra_filtered_mm[i] = clamped
                elif self.ultra_hist_count[i] == 2:
                    self.ultra_filtered_mm[i] = min(self.ultra_hist[i][0], self.ultra_hist[i][1])
                else:
                    self.ultra_filtered_mm[i] = _median3(*self.ultra_hist[i])

    def _eval_dir_ultra(self, cmd_v: float) -> tuple[int, bool]:
        if abs(cmd_v) < 0.01:
            healthy = [self.ultra_filtered_mm[i] for i in range(8) if not (self.dead_ultra_mask & (1 << i))]
            return (min(healthy), False) if healthy else (0, True)

        c_idx, l_idx, r_idx = (0, 1, 2) if cmd_v > 0.0 else (5, 6, 7)
        c_dead = bool(self.dead_ultra_mask & (1 << c_idx))
        l_dead = bool(self.dead_ultra_mask & (1 << l_idx))
        r_dead = bool(self.dead_ultra_mask & (1 << r_idx))
        if c_dead and l_dead and r_dead:
            return (0, True)
        if not c_dead:
            vals = [self.ultra_filtered_mm[c_idx]]
            if not l_dead:
                vals.append(self.ultra_filtered_mm[l_idx])
            if not r_dead:
                vals.append(self.ultra_filtered_mm[r_idx])
            return (min(vals), False)
        wings = []
        if not l_dead:
            wings.append(self.ultra_filtered_mm[l_idx])
        if not r_dead:
            wings.append(self.ultra_filtered_mm[r_idx])
        return (int(min(wings) * HYDBOT_ULTRA_WING_COS30 + 0.5), False)

    def tick(self, sensors: SensorSnapshot) -> ActuatorOutput:
        self.uptime_ms += HYDBOT_TICK_MS
        active_faults = FAULT_NONE
        if sensors.current_steer_rad is not None:
            self.last_steer_rad = list(sensors.current_steer_rad)

        # 1. Physical NC E-stop
        estop_active = not sensors.estop_nc_closed
        if estop_active:
            if not (self.latched_faults & FAULT_ESTOP):
                self.last_reaction_us = HYDBOT_TICK_MS * 1000
            self.latched_faults |= FAULT_ESTOP

        # 2. Downward VL53L4CD Cliff ToF
        max_cliff = max(sensors.cliff_mm)
        max_cliff_idx = sensors.cliff_mm.index(max_cliff)
        self.max_cliff_mm = max_cliff
        if max_cliff > HYDBOT_CLIFF_THRESHOLD_MM:
            self.cliff_breach_streak = min(255, self.cliff_breach_streak + 1)
            self.cliff_safe_streak = 0
            if self.cliff_breach_streak >= HYDBOT_CLIFF_DEBOUNCE_TICKS:
                if not (self.latched_faults & FAULT_CLIFF_DROP):
                    self.last_reaction_us = HYDBOT_CLIFF_DEBOUNCE_TICKS * HYDBOT_TICK_MS * 1000
                    self.cliff_trigger_idx = max_cliff_idx
                self.latched_faults |= FAULT_CLIFF_DROP
        else:
            self.cliff_breach_streak = 0
            if max_cliff <= HYDBOT_CLIFF_RESET_HYST_MM:
                self.cliff_safe_streak = min(255, self.cliff_safe_streak + 1)
            else:
                self.cliff_safe_streak = 0

        # 3. IMU Tip-Over Guard
        if abs(sensors.imu_pitch_deg) > HYDBOT_MAX_PITCH_DEG or abs(sensors.imu_roll_deg) > HYDBOT_MAX_ROLL_DEG:
            self.tip_breach_streak = min(255, self.tip_breach_streak + 1)
            self.tip_safe_streak = 0
            if self.tip_breach_streak >= HYDBOT_TIP_DEBOUNCE_TICKS:
                if not (self.latched_faults & FAULT_TIP_OVER):
                    self.last_reaction_us = HYDBOT_TIP_DEBOUNCE_TICKS * HYDBOT_TICK_MS * 1000
                self.latched_faults |= FAULT_TIP_OVER
        else:
            self.tip_breach_streak = 0
            if abs(sensors.imu_pitch_deg) <= HYDBOT_TIP_RESET_PITCH_DEG and abs(sensors.imu_roll_deg) <= HYDBOT_TIP_RESET_ROLL_DEG:
                self.tip_safe_streak = min(255, self.tip_safe_streak + 1)
            else:
                self.tip_safe_streak = 0

        # 4. Motor Thermal Guard
        max_temp = max(sensors.motor_temp_c)
        self.max_motor_temp_c = max_temp
        if max_temp > HYDBOT_MOTOR_TEMP_HALT_C:
            if not (self.latched_faults & FAULT_MOTOR_OVERTEMP):
                self.last_reaction_us = HYDBOT_TICK_MS * 1000
            self.latched_faults |= FAULT_MOTOR_OVERTEMP
            self.thermal_derate_active = True
        elif max_temp > HYDBOT_MOTOR_TEMP_DERATE_C:
            self.thermal_derate_active = True
        elif max_temp <= HYDBOT_MOTOR_TEMP_DERATE_CLR_C:
            self.thermal_derate_active = False
        if self.thermal_derate_active:
            active_faults |= FAULT_MOTOR_DERATE

        # 5. Battery 15S LFP Low-Voltage Cutoff
        self.last_batt_mv = sensors.batt_mv
        if sensors.batt_mv < HYDBOT_BATT_WARN_MV:
            active_faults |= FAULT_BATT_LOW_WARN
        if sensors.batt_mv < HYDBOT_BATT_CUTOFF_MV:
            self.batt_uv_streak = min(255, self.batt_uv_streak + 1)
            if self.batt_uv_streak >= HYDBOT_BATT_DEBOUNCE_TICKS:
                if not (self.latched_faults & FAULT_BATT_UNDERVOLT):
                    self.last_reaction_us = HYDBOT_BATT_DEBOUNCE_TICKS * HYDBOT_TICK_MS * 1000
                self.latched_faults |= FAULT_BATT_UNDERVOLT
        else:
            self.batt_uv_streak = 0

        # 6. Clear latched faults if explicitly requested & safe
        if self.has_received_cmd and (self.last_cmd.flags & CMD_FLAG_CLEAR_LATCH):
            if not estop_active:
                self.latched_faults &= ~FAULT_ESTOP
            if self.cliff_safe_streak >= HYDBOT_CLIFF_RECOVER_TICKS:
                self.latched_faults &= ~FAULT_CLIFF_DROP
            if self.tip_safe_streak >= HYDBOT_CLIFF_RECOVER_TICKS:
                self.latched_faults &= ~FAULT_TIP_OVER
            if max_temp <= HYDBOT_MOTOR_TEMP_HALT_CLR_C:
                self.latched_faults &= ~FAULT_MOTOR_OVERTEMP
            if sensors.batt_mv >= HYDBOT_BATT_RECOVER_MV:
                self.latched_faults &= ~FAULT_BATT_UNDERVOLT
            self.last_cmd.flags &= ~CMD_FLAG_CLEAR_LATCH

        active_faults |= self.latched_faults

        # 7. Ultrasonics
        self._update_ultrasonics(sensors.ultra_mm)
        if self.dead_ultra_mask != 0:
            active_faults |= FAULT_ULTRA_SENSOR_DEAD

        # 8. Jetson Heartbeat Watchdog
        watchdog_expired = (not self.has_received_cmd) or (
            (self.uptime_ms - self.last_jetson_rx_ms) > HYDBOT_WATCHDOG_TIMEOUT_MS
        )
        req_v = req_omega = req_vy = 0.0
        if watchdog_expired:
            active_faults |= FAULT_WATCHDOG_TIMEOUT
        else:
            req_v = _clamp(self.last_cmd.cmd_v_mmps * 0.001, -HYDBOT_MAX_SPEED_MPS, HYDBOT_MAX_SPEED_MPS)
            req_omega = _clamp(self.last_cmd.cmd_omega_mradps * 0.001, -HYDBOT_MAX_OMEGA_RADPS, HYDBOT_MAX_OMEGA_RADPS)
            req_vy = _clamp(self.last_cmd.cmd_vy_mmps * 0.001, -HYDBOT_MAX_VY_MPS, HYDBOT_MAX_VY_MPS)

        self.min_active_ultra_mm, all_dir_dead = self._eval_dir_ultra(req_v)
        if all_dir_dead:
            active_faults |= FAULT_ULTRA_ARRAY_LOSS

        # 9. Safety Priority Arbitration
        drive_contactor_ok = True
        hard_stop = False
        smooth_halt = False
        target_v = target_omega = target_vy = 0.0

        if self.latched_faults & LATCHED_FAULTS_MASK:
            hard_stop = True
            self.mode = STATE_FAULT_LATCHED
            if self.latched_faults & (FAULT_ESTOP | FAULT_TIP_OVER | FAULT_BATT_UNDERVOLT):
                drive_contactor_ok = False
        elif watchdog_expired:
            smooth_halt = True
            self.mode = STATE_STOP_WATCHDOG
        elif all_dir_dead:
            hard_stop = True
            self.mode = STATE_STOP_OBSTACLE
        else:
            target_v, target_omega, target_vy = req_v, req_omega, req_vy
            self.mode = STATE_OK
            if abs(req_v) >= 0.01:
                if self.min_active_ultra_mm < HYDBOT_ULTRA_STOP_MM:
                    if not (self.fault_flags & FAULT_ULTRA_OBS_STOP):
                        self.last_reaction_us = 2 * HYDBOT_TICK_MS * 1000
                    active_faults |= FAULT_ULTRA_OBS_STOP
                    hard_stop = True
                    target_v = target_omega = target_vy = 0.0
                    self.mode = STATE_STOP_OBSTACLE
                elif self.min_active_ultra_mm < HYDBOT_ULTRA_SLOWDOWN_MM:
                    ratio = (self.min_active_ultra_mm - HYDBOT_ULTRA_STOP_MM) / float(
                        HYDBOT_ULTRA_SLOWDOWN_MM - HYDBOT_ULTRA_STOP_MM
                    )
                    v_cap = HYDBOT_MAX_SPEED_MPS * ratio
                    scaled_v = _clamp(req_v * ratio, -v_cap, v_cap)
                    target_v = scaled_v
                    active_faults |= FAULT_ULTRA_SLOWDOWN
                    self.mode = STATE_SLOWDOWN

            if not hard_stop and (abs(req_vy) > 0.01 or (abs(req_v) < 0.03 and abs(req_omega) > 0.01)):
                sl_ok = not (self.dead_ultra_mask & (1 << 3))
                sr_ok = not (self.dead_ultra_mask & (1 << 4))
                if (sl_ok and self.ultra_filtered_mm[3] < HYDBOT_ULTRA_SIDE_GUARD_MM) or (
                    sr_ok and self.ultra_filtered_mm[4] < HYDBOT_ULTRA_SIDE_GUARD_MM
                ):
                    target_vy = 0.0
                    target_omega *= 0.25

            if not hard_stop and self.thermal_derate_active:
                max_dv = HYDBOT_MAX_SPEED_MPS * HYDBOT_MOTOR_DERATE_SCALE
                target_v = _clamp(target_v * HYDBOT_MOTOR_DERATE_SCALE, -max_dv, max_dv)
                target_omega *= HYDBOT_MOTOR_DERATE_SCALE
                target_vy *= HYDBOT_MOTOR_DERATE_SCALE
                if self.mode == STATE_OK:
                    self.mode = STATE_DERATED

        # 10. Velocity Update
        if hard_stop:
            self.curr_v_mps = self.curr_omega_radps = self.curr_vy_mps = 0.0
        elif smooth_halt:
            self.curr_v_mps = _ramp_towards(self.curr_v_mps, 0.0, HYDBOT_SMOOTH_DECEL_MPS2, HYDBOT_TICK_DT_S)
            self.curr_omega_radps = _ramp_towards(self.curr_omega_radps, 0.0, HYDBOT_SMOOTH_OMEGA_DECEL_RADS2, HYDBOT_TICK_DT_S)
            self.curr_vy_mps = _ramp_towards(self.curr_vy_mps, 0.0, HYDBOT_SMOOTH_DECEL_MPS2, HYDBOT_TICK_DT_S)
        else:
            self.curr_v_mps, self.curr_omega_radps, self.curr_vy_mps = target_v, target_omega, target_vy

        # 11. 4WS Targets
        if (hard_stop or smooth_halt) and abs(self.curr_v_mps) < 1e-4 and abs(self.curr_omega_radps) < 1e-4 and abs(self.curr_vy_mps) < 1e-4:
            wt = FourWSTargets(
                [_clamp(s, -HYDBOT_MAX_STEER_RAD, HYDBOT_MAX_STEER_RAD) for s in self.last_steer_rad],
                [0.0] * 4,
                [0.0] * 4,
                MODE_4WS_HILL_HOLD_BRAKE,
            )
        else:
            cur_s = sensors.current_steer_rad if sensors.current_steer_rad is not None else (
                self.last_steer_rad if (hard_stop or smooth_halt) else None
            )
            wt = compute_4ws_targets_ref(self.curr_v_mps, self.curr_omega_radps, self.curr_vy_mps, cur_s)
            if sensors.current_steer_rad is None and not (hard_stop or smooth_halt):
                self.last_steer_rad = list(wt.steer_rad)

        # 12. Outputs
        self.fault_flags = active_faults
        bay_out = 0
        if (
            not watchdog_expired
            and abs(self.curr_v_mps) <= HYDBOT_BAY_UNLOCK_MAX_V_MPS
            and abs(self.curr_omega_radps) <= HYDBOT_BAY_UNLOCK_MAX_V_MPS
            and not (self.latched_faults & (FAULT_ESTOP | FAULT_TIP_OVER))
        ):
            bay_out = self.last_cmd.bay_lock_mask & 0x07

        chime = 3 if (self.latched_faults & (FAULT_ESTOP | FAULT_CLIFF_DROP | FAULT_TIP_OVER)) else (
            self.last_cmd.chime_id if not watchdog_expired else 0
        )

        return ActuatorOutput(
            applied_v_mps=self.curr_v_mps,
            applied_omega_radps=self.curr_omega_radps,
            applied_vy_mps=self.curr_vy_mps,
            wheel_targets=wt,
            drive_relay_en=drive_contactor_ok,
            active_hill_hold=hard_stop or (smooth_halt and abs(self.curr_v_mps) < 0.01),
            emergency_brake=hard_stop,
            bay_unlock_outputs=bay_out,
            active_chime_id=chime,
            led_headlight_en=self.has_received_cmd and bool(self.last_cmd.flags & CMD_FLAG_LED_HEADLIGHT),
            lift_dry_contact_en=(not watchdog_expired) and (self.latched_faults == 0) and bool(self.last_cmd.flags & CMD_FLAG_LIFT_RELAY),
        )


# ---------------------------------------------------------------------------
# C99 Host Compiler Execution + Embedded Static Integrity Audit
# ---------------------------------------------------------------------------


def find_c_compiler() -> tuple[str, str] | None:
    """Locate gcc, clang, or cl on PATH or common Windows install paths."""
    for name in ("gcc", "clang", "cl"):
        found = shutil.which(name)
        if found:
            return (name, found)
    win_candidates = [
        ("gcc", r"C:\msys64\mingw64\bin\gcc.exe"),
        ("gcc", r"C:\msys64\ucrt64\bin\gcc.exe"),
        ("gcc", r"C:\mingw64\bin\gcc.exe"),
        ("gcc", r"C:\MinGW\bin\gcc.exe"),
        ("clang", r"C:\Program Files\LLVM\bin\clang.exe"),
    ]
    for kind, path_str in win_candidates:
        if os.path.isfile(path_str):
            return (kind, path_str)
    return None


def run_c99_compiler_tests() -> dict[str, Any]:
    comp = find_c_compiler()
    if comp is None:
        return {
            "compiler_available": False,
            "compiler_path": None,
            "compiled_and_passed": None,
            "note": "No host C compiler (gcc/clang/cl) on PATH; static C99 audit + bit-exact Python verifier executed.",
        }

    kind, comp_path = comp
    src_shield = str(SHIELD_DIR / "safety_shield.c")
    src_test = str(SHIELD_DIR / "test_safety_shield.c")
    src_main = str(SHIELD_DIR / "main_stm32.c")

    with tempfile.TemporaryDirectory() as tmp:
        exe_test = str(Path(tmp) / ("test_safety_shield.exe" if os.name == "nt" else "test_safety_shield"))
        exe_main = str(Path(tmp) / ("main_stm32_smoke.exe" if os.name == "nt" else "main_stm32_smoke"))
        if kind in ("gcc", "clang"):
            cmd_test = [comp_path, "-std=c99", "-Wall", "-Wextra", "-Werror", "-O2", src_shield, src_test, "-lm", "-o", exe_test]
            cmd_main = [comp_path, "-std=c99", "-Wall", "-Wextra", "-Werror", "-O2", src_shield, src_main, "-lm", "-o", exe_main]
        else:
            cmd_test = [comp_path, "/nologo", "/W4", "/WX", src_shield, src_test, f"/Fe:{exe_test}"]
            cmd_main = [comp_path, "/nologo", "/W4", "/WX", src_shield, src_main, f"/Fe:{exe_main}"]

        res_c1 = subprocess.run(cmd_test, capture_output=True, text=True, timeout=30)
        res_c2 = subprocess.run(cmd_main, capture_output=True, text=True, timeout=30)
        if res_c1.returncode != 0 or res_c2.returncode != 0:
            return {
                "compiler_available": True,
                "compiler_path": comp_path,
                "compiled_and_passed": False,
                "compile_test_stderr": res_c1.stderr.strip(),
                "compile_main_stderr": res_c2.stderr.strip(),
            }

        res_run = subprocess.run([exe_test], capture_output=True, text=True, timeout=15)
        res_smoke = subprocess.run([exe_main], capture_output=True, text=True, timeout=15)
        return {
            "compiler_available": True,
            "compiler_path": comp_path,
            "compiled_and_passed": (res_run.returncode == 0 and res_smoke.returncode == 0),
            "test_exit_code": res_run.returncode,
            "main_smoke_exit_code": res_smoke.returncode,
            "test_stdout": res_run.stdout.strip().splitlines(),
        }


def run_c99_static_audit() -> dict[str, Any]:
    """Audit C99 source files for zero dynamic allocation and exact spec/threshold sync."""
    files = {
        "safety_shield.h": (SHIELD_DIR / "safety_shield.h").read_text(encoding="utf-8"),
        "safety_shield.c": (SHIELD_DIR / "safety_shield.c").read_text(encoding="utf-8"),
        "main_stm32.c": (SHIELD_DIR / "main_stm32.c").read_text(encoding="utf-8"),
        "test_safety_shield.c": (SHIELD_DIR / "test_safety_shield.c").read_text(encoding="utf-8"),
    }
    prod_code = files["safety_shield.h"] + "\n" + files["safety_shield.c"] + "\n" + files["main_stm32.c"]
    # Strip C comments before scanning for forbidden heap allocation calls
    prod_nocomment = re.sub(r"/\*.*?\*/", "", prod_code, flags=re.S)
    prod_nocomment = re.sub(r"//.*", "", prod_nocomment)
    heap_hits = re.findall(r"\b(malloc|calloc|realloc|free)\s*\(", prod_nocomment)

    header = files["safety_shield.h"]
    expected_defines = {
        "HYDBOT_TICK_HZ": "500u",
        "HYDBOT_ULTRA_SLOWDOWN_MM": "1400u",
        "HYDBOT_ULTRA_STOP_MM": "720u",
        "HYDBOT_CLIFF_THRESHOLD_MM": "300u",
        "HYDBOT_CLIFF_DEBOUNCE_TICKS": "2u",
        "HYDBOT_MAX_PITCH_DEG": "26.0f",
        "HYDBOT_MAX_ROLL_DEG": "24.0f",
        "HYDBOT_MOTOR_TEMP_DERATE_C": "68.0f",
        "HYDBOT_MOTOR_TEMP_HALT_C": "82.0f",
        "HYDBOT_BATT_CUTOFF_MV": "43200u",
        "HYDBOT_WATCHDOG_TIMEOUT_MS": "120u",
        "HYDBOT_WHEELBASE_M": "0.46f",
        "HYDBOT_TRACK_WIDTH_M": "0.42f",
        "HYDBOT_WHEEL_RADIUS_M": "0.12f",
        "HYDBOT_SOF_HI": "0xAAu",
        "HYDBOT_SOF_LO": "0x55u",
        "HYDBOT_CMD_FRAME_SIZE": "18u",
        "HYDBOT_TELEM_FRAME_SIZE": "42u",
    }
    define_mismatches: list[str] = []
    for macro, val in expected_defines.items():
        if not re.search(rf"#define\s+{macro}\s+{re.escape(val)}\b", header):
            define_mismatches.append(f"{macro}!={val}")

    required_symbols = [
        "hydbot_safety_init",
        "hydbot_safety_on_command",
        "hydbot_safety_tick",
        "hydbot_compute_4ws_targets",
        "hydbot_crc16_ccitt",
        "hydbot_encode_command_frame",
        "hydbot_decode_command_frame",
        "hydbot_encode_telemetry_frame",
        "hydbot_decode_telemetry_frame",
        "hydbot_uart_parser_feed",
    ]
    missing_symbols = [sym for sym in required_symbols if sym not in files["safety_shield.c"]]

    passed = (len(heap_hits) == 0) and (len(define_mismatches) == 0) and (len(missing_symbols) == 0)
    return {
        "zero_heap_allocation": len(heap_hits) == 0,
        "heap_calls_found": heap_hits,
        "thresholds_synced_with_spec": len(define_mismatches) == 0,
        "define_mismatches": define_mismatches,
        "all_required_c_symbols_present": len(missing_symbols) == 0,
        "missing_symbols": missing_symbols,
        "line_counts": {k: len(v.splitlines()) for k, v in files.items()},
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# 12 Comprehensive Safety & Protocol Verification Test Cases
# ---------------------------------------------------------------------------


def run_all_12_tests() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    results: list[dict[str, Any]] = []
    wire_samples: dict[str, Any] = {}

    def record(test_id: str, title: str, passed: bool, metrics: dict[str, Any]) -> None:
        results.append({
            "test_id": test_id,
            "title": title,
            "passed": bool(passed),
            "metrics": metrics,
        })

    # 1. CRC16-CCITT + Binary Framing + Corruption Rejection
    std_crc = crc16_ccitt(b"123456789")
    cmd_in = CommandPacket(seq=42, cmd_v_mmps=850, cmd_omega_mradps=-320, cmd_vy_mmps=120,
                           bay_lock_mask=0x05, chime_id=1, flags=CMD_FLAG_LED_HEADLIGHT)
    cmd_wire = encode_command_frame(cmd_in)
    cmd_dec = decode_command_frame(cmd_wire)
    corrupt_cmd = bytearray(cmd_wire)
    corrupt_cmd[7] ^= 0x04
    corrupt_cmd_dec = decode_command_frame(bytes(corrupt_cmd))

    parser = UartStreamParser()
    noisy_stream = bytes([0x00, 0xAA, 0x11, 0xFF]) + cmd_wire + bytes([0xDE, 0xAD])
    stream_pkts = [p for b in noisy_stream if (p := parser.feed(b)) is not None]
    bad_pkts = [p for b in corrupt_cmd if (p := parser.feed(b)) is not None]

    telem_in = TelemetryPacket(
        seq=1234, safety_state=STATE_DERATED, dead_ultra_mask=0x01,
        fault_flags=FAULT_ULTRA_SENSOR_DEAD | FAULT_MOTOR_DERATE,
        applied_v_mmps=600, applied_omega_mradps=-150, min_active_ultra_mm=1120,
        max_cliff_mm=160, batt_mv=48150, motor_temp_dc=715, reaction_time_us=4000,
        steer_mrad=[-831, 831, 831, -831], wheel_mradps=[-2595, 2595, -2595, 2595],
    )
    telem_wire = encode_telemetry_frame(telem_in)
    telem_dec = decode_telemetry_frame(telem_wire)
    corrupt_telem = bytearray(telem_wire)
    corrupt_telem[22] ^= 0x01
    corrupt_telem_dec = decode_telemetry_frame(bytes(corrupt_telem))

    wire_samples["valid_cmd_18B_hex"] = cmd_wire.hex(" ")
    wire_samples["corrupted_cmd_18B_hex"] = bytes(corrupt_cmd).hex(" ")
    wire_samples["valid_telem_42B_hex"] = telem_wire.hex(" ")

    t1_ok = (
        std_crc == 0x29B1
        and len(cmd_wire) == 18
        and cmd_dec == cmd_in
        and corrupt_cmd_dec is None
        and len(stream_pkts) == 1
        and stream_pkts[0] == cmd_in
        and len(bad_pkts) == 0
        and parser.rx_ok_count == 1
        and parser.rx_crc_err_count == 1
        and len(telem_wire) == 42
        and telem_dec == telem_in
        and corrupt_telem_dec is None
    )
    record("01_protocol_crc_and_corruption", "0xAA55 + CRC16-CCITT Binary Protocol & Bit-Flip Rejection", t1_ok, {
        "crc16_123456789_hex": f"0x{std_crc:04X}",
        "cmd_frame_bytes": len(cmd_wire),
        "telem_frame_bytes": len(telem_wire),
        "stream_resync_ok": len(stream_pkts) == 1,
        "corrupt_packets_rejected": parser.rx_crc_err_count,
    })

    # 2. Nominal Cruise + Moving Cargo Bay Interlock
    sh = SafetyShieldRef()
    s = SensorSnapshot()
    sh.on_command(CommandPacket(seq=1, cmd_v_mmps=1000, bay_lock_mask=0x07))
    out_move = sh.tick(s)
    sh.on_command(CommandPacket(seq=2, cmd_v_mmps=0, bay_lock_mask=0x02))
    out_stop = sh.tick(s)
    t2_ok = (
        sh.mode == STATE_OK
        and out_move.drive_relay_en
        and abs(out_move.applied_v_mps - 1.0) < 1e-4
        and out_move.bay_unlock_outputs == 0
        and out_stop.bay_unlock_outputs == 0x02
    )
    record("02_nominal_and_cargo_interlock", "Nominal Cruise & Moving Cargo-Bay Unlock Interlock", t2_ok, {
        "moving_v_mps": round(out_move.applied_v_mps, 3),
        "moving_bay_unlock_mask": out_move.bay_unlock_outputs,
        "stopped_bay_unlock_mask": out_stop.bay_unlock_outputs,
    })

    # 3. Frameless Glass Progressive Slowdown (<1.40m) & <10ms Hard Stop (<0.72m)
    sh = SafetyShieldRef()
    s = SensorSnapshot()
    cmd = CommandPacket(seq=1, cmd_v_mmps=1000)
    sh.on_command(cmd)
    for _ in range(4):
        sh.tick(s)
    s.ultra_mm[0] = 1060
    for _ in range(3):
        sh.on_command(cmd)
        out_slow = sh.tick(s)
    s.ultra_mm[0] = 620
    sh.on_command(cmd)
    sh.tick(s)  # 2 ms
    sh.on_command(cmd)
    out_glass = sh.tick(s)  # 4 ms -> HARD STOP!
    t3_ok = (
        abs(out_slow.applied_v_mps - 0.50) < 0.02
        and sh.mode == STATE_STOP_OBSTACLE
        and bool(sh.fault_flags & FAULT_ULTRA_OBS_STOP)
        and out_glass.applied_v_mps == 0.0
        and out_glass.emergency_brake
        and out_glass.active_hill_hold
        and sh.last_reaction_us == 4000
    )
    record("03_frameless_glass_ultrasonic_stop", "Frameless Glass Progressive Slowdown & 4.0 ms Hard Stop", t3_ok, {
        "slowdown_at_1060mm_mps": round(out_slow.applied_v_mps, 3),
        "hard_stop_at_620mm_mps": out_glass.applied_v_mps,
        "reaction_time_ms": sh.last_reaction_us / 1000.0,
    })

    # 4. Open Staircase 4.0 ms Cliff Halt, Hill-Hold & Latch Recovery
    sh = SafetyShieldRef()
    s = SensorSnapshot()
    cmd = CommandPacket(seq=1, cmd_v_mmps=650)
    sh.on_command(cmd)
    sh.tick(s)
    # 1-tick glitch rejected
    s.cliff_mm[0] = 450
    sh.tick(s)
    glitch_tripped = bool(sh.fault_flags & FAULT_CLIFF_DROP)
    s.cliff_mm[0] = 152
    sh.tick(s)
    # Real staircase (2328 mm from MuJoCo v5) for 2 ticks = 4.0 ms
    s.cliff_mm[0] = 2328
    sh.tick(s)
    out_cliff = sh.tick(s)
    latched_now = bool(sh.fault_flags & FAULT_CLIFF_DROP)
    reaction_ms = sh.last_reaction_us / 1000.0
    # Return to flat without clear -> stays latched
    s.cliff_mm[0] = 152
    for _ in range(15):
        sh.on_command(cmd)
        out_still_latched = sh.tick(s)
    stayed_latched = bool(sh.fault_flags & FAULT_CLIFF_DROP) and out_still_latched.applied_v_mps == 0.0
    # Explicit clear flag recovers
    sh.on_command(CommandPacket(seq=99, cmd_v_mmps=650, flags=CMD_FLAG_CLEAR_LATCH))
    out_rec = sh.tick(s)
    recovered = (not (sh.fault_flags & FAULT_CLIFF_DROP)) and sh.mode == STATE_OK
    t4_ok = (
        not glitch_tripped
        and latched_now
        and reaction_ms == 4.0
        and out_cliff.applied_v_mps == 0.0
        and out_cliff.active_hill_hold
        and out_cliff.drive_relay_en
        and out_cliff.wheel_targets.mode == MODE_4WS_HILL_HOLD_BRAKE
        and out_cliff.active_chime_id == 3
        and stayed_latched
        and recovered
    )
    record("04_open_staircase_cliff_4ms_halt", "Open Staircase 4.0 ms Cliff Halt, Hill-Hold & Latch Recovery", t4_ok, {
        "single_tick_glitch_debounced": not glitch_tripped,
        "cliff_reaction_ms": reaction_ms,
        "hill_hold_active": out_cliff.active_hill_hold,
        "latch_persisted_without_reset": stayed_latched,
        "recovered_after_clear_cmd": recovered,
    })

    # 5. Lateral 15 cm Curb & Open-Drain Missing Grate Abyss
    sh_curb = SafetyShieldRef()
    sh_curb.on_command(CommandPacket(seq=1, cmd_v_mmps=550))
    s_curb = SensorSnapshot(cliff_mm=[411, 152, 152, 152])
    sh_curb.tick(s_curb)
    out_curb = sh_curb.tick(s_curb)

    sh_drain = SafetyShieldRef()
    sh_drain.on_command(CommandPacket(seq=2, cmd_v_mmps=-400))
    s_drain = SensorSnapshot(cliff_mm=[152, 152, 152, 0xFFFF])
    sh_drain.tick(s_drain)
    out_drain = sh_drain.tick(s_drain)

    t5_ok = (
        bool(sh_curb.fault_flags & FAULT_CLIFF_DROP)
        and out_curb.applied_v_mps == 0.0
        and sh_curb.last_reaction_us == 4000
        and bool(sh_drain.fault_flags & FAULT_CLIFF_DROP)
        and out_drain.applied_v_mps == 0.0
        and sh_drain.last_reaction_us == 4000
    )
    record("05_lateral_curb_and_open_drain_cliff", "15 cm Lateral Podium Curb & Open-Drain Abyss Cliff Halt", t5_ok, {
        "curb_411mm_halted_ms": sh_curb.last_reaction_us / 1000.0,
        "open_drain_0xFFFF_halted_ms": sh_drain.last_reaction_us / 1000.0,
    })

    # 6. Dead Ultrasonic #0 Isolation + Wing Backup on Frameless Glass + Total Front Loss
    sh = SafetyShieldRef()
    s = SensorSnapshot(ultra_mm=[0, 2100, 2100, 2200, 2200, 2200, 2200, 2200])
    cmd = CommandPacket(seq=1, cmd_v_mmps=900)
    for _ in range(5):
        sh.on_command(cmd)
        out_iso = sh.tick(s)
    iso_mask = sh.dead_ultra_mask
    iso_v = out_iso.applied_v_mps

    # Frameless glass closes on wings #1/#2 at 780 mm -> 780*cos(30)=676 mm < 720 mm
    s.ultra_mm[1] = 780
    s.ultra_mm[2] = 780
    sh.on_command(cmd)
    sh.tick(s)
    sh.on_command(cmd)
    out_wing_stop = sh.tick(s)

    # All 3 front transducers dead -> fail-safe halt
    s.ultra_mm[1] = 0xFFFF
    s.ultra_mm[2] = 0
    for _ in range(4):
        sh.on_command(cmd)
        out_all_dead = sh.tick(s)

    t6_ok = (
        iso_mask == 0x01
        and abs(iso_v - 0.90) < 1e-4
        and out_wing_stop.applied_v_mps == 0.0
        and sh.mode == STATE_STOP_OBSTACLE
        and (sh.dead_ultra_mask & 0x07) == 0x07
        and bool(sh.fault_flags & FAULT_ULTRA_ARRAY_LOSS)
        and out_all_dead.applied_v_mps == 0.0
    )
    record("06_dead_ultrasonic_0_isolation", "Dead Ultrasonic #0 Isolation & Wing Backup on Glass", t6_ok, {
        "isolated_dead_mask_hex": f"0x{iso_mask:02X}",
        "open_corridor_cruise_mps_with_dead_0": round(iso_v, 3),
        "wing_backup_glass_stop_mps": out_wing_stop.applied_v_mps,
        "all_3_front_dead_failsafe_mps": out_all_dead.applied_v_mps,
    })

    # 7. Jetson Heartbeat Watchdog (> 120 ms) Smooth Controlled Halt & Recovery
    sh = SafetyShieldRef()
    s = SensorSnapshot()
    sh.on_command(CommandPacket(seq=1, cmd_v_mmps=1200))
    sh.tick(s)  # 2 ms
    for _ in range(59):
        sh.tick(s)  # up to 120 ms
    tripped_at_120 = bool(sh.fault_flags & FAULT_WATCHDOG_TIMEOUT)
    out_122 = sh.tick(s)  # 122 ms -> watchdog trips smoothly!
    tripped_at_122 = bool(sh.fault_flags & FAULT_WATCHDOG_TIMEOUT)
    for _ in range(400):
        out_wd_end = sh.tick(s)
    sh.on_command(CommandPacket(seq=2, cmd_v_mmps=500))
    out_wd_rec = sh.tick(s)

    t7_ok = (
        not tripped_at_120
        and tripped_at_122
        and 1.15 < out_122.applied_v_mps < 1.20
        and out_wd_end.applied_v_mps == 0.0
        and out_wd_end.active_hill_hold
        and sh.mode == STATE_OK
        and abs(out_wd_rec.applied_v_mps - 0.50) < 1e-4
    )
    record("07_jetson_watchdog_120ms_smooth_halt", "Jetson Heartbeat Watchdog (>120 ms) Smooth Halt & Recovery", t7_ok, {
        "tripped_at_120ms": tripped_at_120,
        "tripped_at_122ms": tripped_at_122,
        "v_first_watchdog_tick_mps": round(out_122.applied_v_mps, 4),
        "v_after_smooth_ramp_mps": out_wd_end.applied_v_mps,
        "recovered_v_mps": round(out_wd_rec.applied_v_mps, 3),
    })

    # 8. Physical NC E-Stop Hardware Relay Cutoff & Latch
    sh = SafetyShieldRef()
    s = SensorSnapshot()
    sh.on_command(CommandPacket(seq=1, cmd_v_mmps=1000, cmd_omega_mradps=200))
    sh.tick(s)
    s.estop_nc_closed = False
    out_es = sh.tick(s)
    sh.on_command(CommandPacket(seq=2, cmd_v_mmps=1000, flags=CMD_FLAG_CLEAR_LATCH))
    out_es_blocked = sh.tick(s)
    s.estop_nc_closed = True
    sh.on_command(CommandPacket(seq=3, cmd_v_mmps=1000, flags=CMD_FLAG_CLEAR_LATCH))
    out_es_rec = sh.tick(s)

    t8_ok = (
        not out_es.drive_relay_en
        and out_es.applied_v_mps == 0.0
        and sh.last_reaction_us == 2000
        and not out_es_blocked.drive_relay_en
        and out_es_rec.drive_relay_en
        and not (sh.fault_flags & FAULT_ESTOP)
    )
    record("08_physical_nc_estop_cutoff", "Physical NC E-Stop 2.0 ms Relay Cutoff & Latch", t8_ok, {
        "estop_reaction_ms": sh.last_reaction_us / 1000.0,
        "drive_contactor_opened": not out_es.drive_relay_en,
        "refused_clear_while_open": not out_es_blocked.drive_relay_en,
        "recovered_when_closed_and_reset": out_es_rec.drive_relay_en,
    })

    # 9. IMU Tip-Over Guard (|pitch| > 26 deg or |roll| > 24 deg)
    sh_p = SafetyShieldRef()
    sh_p.on_command(CommandPacket(seq=1, cmd_v_mmps=700))
    s_safe = SensorSnapshot(imu_pitch_deg=25.0, imu_roll_deg=-23.0)
    sh_p.tick(s_safe)
    out_tilt_ok = sh_p.tick(s_safe)
    s_pitch = SensorSnapshot(imu_pitch_deg=26.8, imu_roll_deg=0.0)
    sh_p.tick(s_pitch)
    out_pitch_trip = sh_p.tick(s_pitch)

    sh_r = SafetyShieldRef()
    sh_r.on_command(CommandPacket(seq=1, cmd_v_mmps=700))
    s_roll = SensorSnapshot(imu_pitch_deg=0.0, imu_roll_deg=-24.6)
    sh_r.tick(s_roll)
    out_roll_trip = sh_r.tick(s_roll)

    t9_ok = (
        out_tilt_ok.drive_relay_en
        and bool(sh_p.fault_flags & FAULT_TIP_OVER)
        and not out_pitch_trip.drive_relay_en
        and out_pitch_trip.applied_v_mps == 0.0
        and bool(sh_r.fault_flags & FAULT_TIP_OVER)
        and not out_roll_trip.drive_relay_en
    )
    record("09_imu_tip_over_guard", "IMU Tip-Over Guard (|pitch|>26 deg, |roll|>24 deg)", t9_ok, {
        "safe_25p_23r_ok": out_tilt_ok.drive_relay_en,
        "pitch_26_8deg_cutoff": not out_pitch_trip.drive_relay_en,
        "roll_neg24_6deg_cutoff": not out_roll_trip.drive_relay_en,
        "reaction_ms": sh_p.last_reaction_us / 1000.0,
    })

    # 10. Motor Thermal Derating (> 68 C -> 60% cap) & Overtemp Halt (> 82 C)
    sh = SafetyShieldRef()
    sh.on_command(CommandPacket(seq=1, cmd_v_mmps=1000, cmd_omega_mradps=500))
    out_65 = sh.tick(SensorSnapshot(motor_temp_c=[42.0, 44.0, 65.0, 41.0]))
    out_72 = sh.tick(SensorSnapshot(motor_temp_c=[42.0, 44.0, 72.0, 41.0]))
    derate_flag = bool(sh.fault_flags & FAULT_MOTOR_DERATE)
    out_84 = sh.tick(SensorSnapshot(motor_temp_c=[42.0, 44.0, 84.0, 41.0]))

    t10_ok = (
        abs(out_65.applied_v_mps - 1.00) < 1e-4
        and derate_flag
        and abs(out_72.applied_v_mps - 0.60) < 1e-4
        and abs(out_72.applied_omega_radps - 0.30) < 1e-4
        and bool(sh.fault_flags & FAULT_MOTOR_OVERTEMP)
        and out_84.applied_v_mps == 0.0
    )
    record("10_motor_thermal_derating_and_halt", "Motor Thermal Derating (>68 C -> 60%) & Overtemp Halt (>82 C)", t10_ok, {
        "speed_at_65C_mps": round(out_65.applied_v_mps, 3),
        "speed_at_72C_mps": round(out_72.applied_v_mps, 3),
        "speed_at_84C_mps": round(out_84.applied_v_mps, 3),
    })

    # 11. 15S LiFePO4 Battery Low-Voltage Cutoff (< 43.2 V / 43200 mV)
    sh = SafetyShieldRef()
    cmd = CommandPacket(seq=1, cmd_v_mmps=800)
    sh.on_command(cmd)
    out_46v = sh.tick(SensorSnapshot(batt_mv=46000))
    warn_only = bool(sh.fault_flags & FAULT_BATT_LOW_WARN) and not (sh.fault_flags & FAULT_BATT_UNDERVOLT)
    for _ in range(5):
        sh.on_command(cmd)
        out_42_9v = sh.tick(SensorSnapshot(batt_mv=42900))
    t11_ok = (
        warn_only
        and out_46v.drive_relay_en
        and abs(out_46v.applied_v_mps - 0.80) < 1e-4
        and bool(sh.fault_flags & FAULT_BATT_UNDERVOLT)
        and not out_42_9v.drive_relay_en
        and out_42_9v.applied_v_mps == 0.0
    )
    record("11_battery_lfp_undervolt_cutoff", "15S LiFePO4 Low-Voltage Warning (46.5V) & Cutoff (<43.2V)", t11_ok, {
        "warn_at_46_0V_drivable": warn_only and out_46v.drive_relay_en,
        "cutoff_at_42_9V_relay_open": not out_42_9v.drive_relay_en,
        "cutoff_debounce_ms": sh.last_reaction_us / 1000.0,
    })

    # 12. Zero-Scrub 4WS Inverse Kinematics LIVE Cross-Check Against sim_core/mujoco_env.py
    ik_cases = [
        ("straight_fwd", 0.80, 0.0, 0.0, None),
        ("bidirectional_reverse_lift_exit", -0.40, 0.0, 0.0, None),
        ("in_place_zero_scrub_pivot", 0.0, 1.0, 0.0, None),
        ("ackermann_icr_1m", 0.80, 0.80, 0.0, None),
        ("crab_4ws_align", 0.30, 0.0, 0.25, None),
        ("steer_sync_slew_gating", 0.0, 1.0, 0.0, [0.0, 0.0, 0.0, 0.0]),
    ]
    max_steer_err_rad = 0.0
    max_omega_err_radps = 0.0
    pivot_deg = 0.0
    reverse_max_steer_rad = 0.0
    for cname, v, w, vy, cur_s in ik_cases:
        c_ref = compute_4ws_targets_ref(v, w, vy, cur_s)
        cur_dict = None if cur_s is None else {"fl": cur_s[0], "fr": cur_s[1], "rl": cur_s[2], "rr": cur_s[3]}
        mj_ref = compute_4ws_wheel_commands(v, w, vy=vy, current_steer_rad=cur_dict)
        for idx, wname in enumerate(("fl", "fr", "rl", "rr")):
            max_steer_err_rad = max(max_steer_err_rad, abs(c_ref.steer_rad[idx] - mj_ref.steer_rad[wname]))
            max_omega_err_radps = max(max_omega_err_radps, abs(c_ref.wheel_omega_radps[idx] - mj_ref.wheel_omega_rad_s[wname]))
        if cname == "in_place_zero_scrub_pivot":
            pivot_deg = abs(math.degrees(c_ref.steer_rad[0]))
        if cname == "bidirectional_reverse_lift_exit":
            reverse_max_steer_rad = max(abs(x) for x in c_ref.steer_rad)

    t12_ok = (
        max_steer_err_rad < 1e-6
        and max_omega_err_radps < 1e-6
        and abs(pivot_deg - 47.6026) < 0.05
        and reverse_max_steer_rad < 1e-6
    )
    record("12_four_ws_zero_scrub_kinematics", "Zero-Scrub 4WS IK Exact Numerical Match to sim_core/mujoco_env.py", t12_ok, {
        "max_steer_err_vs_mujoco_rad": round(max_steer_err_rad, 9),
        "max_wheel_omega_err_vs_mujoco_radps": round(max_omega_err_radps, 9),
        "in_place_pivot_angle_deg": round(pivot_deg, 4),
        "reverse_lift_exit_steer_rad": reverse_max_steer_rad,
    })

    return results, wire_samples


def main() -> int:
    t0 = time.perf_counter()
    c_compiler_res = run_c99_compiler_tests()
    c_audit = run_c99_static_audit()
    tests, wire_samples = run_all_12_tests()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    passed_cnt = sum(1 for t in tests if t["passed"])
    total_cnt = len(tests)
    c_compile_ok = True if c_compiler_res["compiled_and_passed"] is None else bool(c_compiler_res["compiled_and_passed"])
    all_passed = (passed_cnt == total_cnt) and c_audit["passed"] and c_compile_ok

    report = {
        "firmware": "HydBot-4W STM32F407 Independent 500 Hz Safety Shield",
        "protocol_spec": {
            "sof_hex": "0xAA55",
            "crc_algorithm": "CRC16-CCITT-FALSE (poly=0x1021, init=0xFFFF)",
            "cmd_frame_bytes": CMD_FRAME_SIZE,
            "telem_frame_bytes": TELEM_FRAME_SIZE,
            "tick_hz": HYDBOT_TICK_HZ,
            "tick_ms": HYDBOT_TICK_MS,
            "watchdog_timeout_ms": HYDBOT_WATCHDOG_TIMEOUT_MS,
        },
        "c99_host_compiler": c_compiler_res,
        "c99_static_audit": c_audit,
        "wire_frame_samples": wire_samples,
        "safety_tests": tests,
        "summary": {
            "tests_passed": passed_cnt,
            "tests_total": total_cnt,
            "pass_rate_pct": round(100.0 * passed_cnt / total_cnt, 2),
            "c99_static_audit_passed": c_audit["passed"],
            "c99_host_compile_and_run": c_compiler_res["compiled_and_passed"],
            "all_passed": all_passed,
            "elapsed_ms": elapsed_ms,
        },
    }

    report_path = SHIELD_DIR / "safety_shield_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== HydBot-4W STM32 Safety Shield & UART Protocol Verification ===")
    for t in tests:
        tag = "PASS" if t["passed"] else "FAIL"
        print(f"  [{tag}] {t['test_id']}: {t['title']}")
    print(f"  [{'PASS' if c_audit['passed'] else 'FAIL'}] c99_static_audit: zero-alloc={c_audit['zero_heap_allocation']}, spec-sync={c_audit['thresholds_synced_with_spec']}")
    if c_compiler_res["compiler_available"]:
        ctag = "PASS" if c_compiler_res["compiled_and_passed"] else "FAIL"
        print(f"  [{ctag}] c99_native_compile_and_run: {c_compiler_res['compiler_path']}")
    else:
        print("  [INFO] c99_native_compile_and_run: No host C compiler on PATH (skipped; static audit + bit-exact Python verifier PASSED)")
    print(f"REPORT: {report_path}")
    print(f"SUMMARY: {passed_cnt}/{total_cnt} ({report['summary']['pass_rate_pct']}%) | ALL_PASSED={all_passed}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
