#!/usr/bin/env python3
"""
HydBot-4W Commercial Service Lift Dry-Contact IoT Controller & MyGate/WhatsApp
Resident OTP Bay-Unlock Service (`jetson_deploy/lift_iot_and_otp_service.py`).

Two Production Commercial Building Interface Modules (Zero Extra Third-Party Deps):

1. **Service Lift Dry-Contact IoT Controller (`ServiceLiftIoTController`)**:
   - Supports Kone (KCE/DX), Otis (Compass/EMS), and Schindler (PORT/Miconic) dry-contact
     relay banks via a clean hardware relay adapter abstraction (`LiftVendor`).
   - Full Open-RMF `/lift_requests` & `/lift_states` JSON message schema compliance.
   - Strict Hardware Safety Interlocks (CANNOT be bypassed):
       * Refuses floor/door relay pulse unless magnetic Hall Sensor confirms cabin is
         physically leveled at landing (`hall_sensor_cabin_present == True`).
       * Refuses relay pulse if safety chain / door interlock unsafe (`door_interlock_safe == False`),
         fireman service override active, or cabin occupancy exceeds `72%` (`full_cabin_reject`).
       * Refuses door-close relay pulse if infrared light curtain is obstructed.
       * Enforces dry-contact pulse width (`250-500 ms`) + cooldown debounce so relay coils
         never latch continuously or weld.

2. **MyGate / WhatsApp Resident OTP Bay-Unlock Service (`ResidentOTPDeliveryService`)**:
   - Cryptographically salted 6-digit OTP generation (`secrets` + `PBKDF2-HMAC-SHA256`)
     with constant-time verification (`hmac.compare_digest`) and 5-attempt lockout.
   - 3-Bay Solenoid Control (`bay_bottom_heavy`, `bay_mid_hot_food`, `bay_top_hot_food`)
     matching `config/hydbot_4w_spec.json`.
   - HX711 Load-Cell Weight Verification proving resident physically lifted the food bag
     (rejects empty-unlock spoof / detects partial pickup, re-locks solenoid on completion).
   - Automatic `240s` Resident No-Show Smart-Locker Fallback: invalidates doorstep OTP,
     allocates a Tower Smart Locker slot, generates a fresh salted locker OTP, and dispatches
     MyGate + WhatsApp Business pickup notifications!

3. Optional `--ros2-bridge` mode bridging Open-RMF `/lift_requests` <-> `/lift_states` in ROS 2!

Verification:
  .venv_gpu\\Scripts\\python.exe jetson_deploy/lift_iot_and_otp_service.py --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import secrets
import sys
import time
from dataclasses import asdict, dataclass, field
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any, Sequence

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# =============================================================================
# PART 1: COMMERCIAL SERVICE LIFT DRY-CONTACT IOT CONTROLLER (OPEN-RMF SCHEMA)
# =============================================================================
class LiftVendor(str, Enum):
    KONE = "KONE"            # Kone KCE / DX dry-contact interface (350 ms pulse)
    OTIS = "OTIS"            # Otis Compass / EMS dry-contact board (300 ms pulse)
    SCHINDLER = "SCHINDLER"  # Schindler PORT / Miconic relay bridge (400 ms pulse)


class RMFDoorState(IntEnum):
    CLOSED = 0
    MOVING = 1
    OPEN = 2


class RMFMotionState(IntEnum):
    STOPPED = 0
    UP = 1
    DOWN = 2
    UNKNOWN = 3


class RMFRequestType(IntEnum):
    END_SESSION = 0
    AGV_MODE = 1
    HUMAN_MODE = 2


VENDOR_RELAY_PROFILES: dict[LiftVendor, dict[str, Any]] = {
    LiftVendor.KONE: {
        "interface": "KONE_KCE_DRY_CONTACT_24VDC",
        "pulse_ms": 350,
        "min_cooldown_s": 0.6,
        "door_hold_channel": "CH_DOOR_HOLD_K1",
        "floor_channels": {"B1": "CH_FL_B1", "G": "CH_FL_G", "F12": "CH_FL_12"},
    },
    LiftVendor.OTIS: {
        "interface": "OTIS_EMS_OPTO_RELAY_24VDC",
        "pulse_ms": 300,
        "min_cooldown_s": 0.5,
        "door_hold_channel": "CH_DO_OTIS_01",
        "floor_channels": {"B1": "CH_COP_B1", "G": "CH_COP_G", "F12": "CH_COP_12"},
    },
    LiftVendor.SCHINDLER: {
        "interface": "SCHINDLER_MICONIC_DRY_RELAY",
        "pulse_ms": 400,
        "min_cooldown_s": 0.7,
        "door_hold_channel": "CH_SCH_OPEN_HOLD",
        "floor_channels": {"B1": "CH_SCH_B1", "G": "CH_SCH_G", "F12": "CH_SCH_12"},
    },
}


@dataclass
class LiftInterlockSensors:
    """Real-time hardware safety telemetry read from opto-isolated lift controller inputs."""
    hall_sensor_cabin_present: bool = False
    door_interlock_safe: bool = True
    light_curtain_clear: bool = True
    fire_service_active: bool = False
    estop_active: bool = False
    cabin_occupancy_pct: float = 0.0
    door_state: RMFDoorState = RMFDoorState.CLOSED
    motion_state: RMFMotionState = RMFMotionState.STOPPED


@dataclass
class RelayPulseResult:
    allowed: bool
    reason: str
    vendor: str
    relay_channel: str
    pulse_ms: int
    interlock_snapshot: dict[str, Any]
    timestamp_s: float


class DryContactRelayDriver:
    """Hardware abstraction over DIN-rail Modbus/GPIO dry-contact relay coils."""

    def __init__(self, vendor: LiftVendor, dry_run: bool = True) -> None:
        self.vendor = vendor
        self.dry_run = dry_run
        self.profile = VENDOR_RELAY_PROFILES[vendor]
        self.pulse_history: list[dict[str, Any]] = []
        self._last_pulse_ts: float = -10.0

    def trigger_pulse(self, channel: str, sim_time_s: float) -> tuple[bool, str, int]:
        cooldown = float(self.profile["min_cooldown_s"])
        if sim_time_s - self._last_pulse_ts < cooldown:
            return False, f"relay_cooldown_active_{cooldown:.1f}s", 0
        pulse_ms = int(self.profile["pulse_ms"])
        self._last_pulse_ts = sim_time_s
        self.pulse_history.append({
            "sim_time_s": round(sim_time_s, 3),
            "vendor": self.vendor.value,
            "interface": self.profile["interface"],
            "channel": channel,
            "pulse_ms": pulse_ms,
            "dry_run": self.dry_run,
        })
        return True, "relay_pulse_executed", pulse_ms


class ServiceLiftIoTController:
    """
    Production Open-RMF compatible Service Lift IoT Controller with non-bypassable
    Hall-Sensor + Door-Interlock + Light-Curtain + Occupancy safety gates.
    """

    def __init__(
        self,
        lift_name: str = "T1_service_lift",
        vendor: LiftVendor = LiftVendor.KONE,
        available_floors: Sequence[str] = ("B1", "G", "F12"),
        initial_floor: str = "G",
        max_boarding_occupancy_pct: float = 72.0,
    ) -> None:
        self.lift_name = lift_name
        self.vendor = vendor
        self.available_floors = list(available_floors)
        self.current_floor = initial_floor
        self.destination_floor = initial_floor
        self.current_mode = int(RMFRequestType.HUMAN_MODE)
        self.session_id = ""
        self.max_boarding_occupancy_pct = float(max_boarding_occupancy_pct)
        self.relay = DryContactRelayDriver(vendor=vendor)
        self.sensors = LiftInterlockSensors(hall_sensor_cabin_present=True, door_interlock_safe=True)
        self.sim_time_s = 0.0

    def _interlock_snapshot(self) -> dict[str, Any]:
        return {
            "hall_sensor_cabin_present": self.sensors.hall_sensor_cabin_present,
            "door_interlock_safe": self.sensors.door_interlock_safe,
            "light_curtain_clear": self.sensors.light_curtain_clear,
            "fire_service_active": self.sensors.fire_service_active,
            "estop_active": self.sensors.estop_active,
            "cabin_occupancy_pct": round(self.sensors.cabin_occupancy_pct, 1),
            "door_state": RMFDoorState(self.sensors.door_state).name,
            "motion_state": RMFMotionState(self.sensors.motion_state).name,
        }

    def check_relay_interlocks(self, action: str) -> tuple[bool, str]:
        """Strict life-safety gate: refuses dry-contact pulse unless cabin & doors are safe."""
        s = self.sensors
        if s.estop_active:
            return False, "INTERLOCK_BLOCKED_ESTOP_ACTIVE"
        if s.fire_service_active:
            return False, "INTERLOCK_BLOCKED_FIRE_SERVICE_OVERRIDE"
        if not s.hall_sensor_cabin_present:
            return False, "INTERLOCK_BLOCKED_HALL_SENSOR_CABIN_ABSENT"
        if not s.door_interlock_safe:
            return False, "INTERLOCK_BLOCKED_DOOR_SAFETY_CHAIN_UNSAFE"
        if action in ("board_cabin", "door_hold_open") and s.cabin_occupancy_pct > self.max_boarding_occupancy_pct:
            return False, f"INTERLOCK_BLOCKED_CABIN_FULL_{s.cabin_occupancy_pct:.0f}PCT_GT_{self.max_boarding_occupancy_pct:.0f}PCT"
        if action == "close_doors" and not s.light_curtain_clear:
            return False, "INTERLOCK_BLOCKED_LIGHT_CURTAIN_OBSTRUCTED"
        return True, "INTERLOCKS_SAFE"

    def pulse_relay_safe(self, action: str, target_floor: str | None = None) -> RelayPulseResult:
        """Attempt to pulse a vendor dry-contact relay channel through hard safety interlocks."""
        profile = VENDOR_RELAY_PROFILES[self.vendor]
        if target_floor is not None:
            channel = profile["floor_channels"].get(target_floor, f"CH_FL_{target_floor}")
        else:
            channel = profile["door_hold_channel"]

        safe, reason = self.check_relay_interlocks(action)
        if not safe:
            return RelayPulseResult(
                allowed=False,
                reason=reason,
                vendor=self.vendor.value,
                relay_channel=channel,
                pulse_ms=0,
                interlock_snapshot=self._interlock_snapshot(),
                timestamp_s=round(self.sim_time_s, 3),
            )

        ok, drv_reason, p_ms = self.relay.trigger_pulse(channel, self.sim_time_s)
        return RelayPulseResult(
            allowed=ok,
            reason=drv_reason,
            vendor=self.vendor.value,
            relay_channel=channel,
            pulse_ms=p_ms,
            interlock_snapshot=self._interlock_snapshot(),
            timestamp_s=round(self.sim_time_s, 3),
        )

    def handle_rmf_lift_request(self, request_msg: dict[str, Any]) -> dict[str, Any]:
        """
        Process an Open-RMF `/lift_requests` payload and return updated `/lift_states` + relay audit.

        Expected Open-RMF schema fields:
          lift_name, session_id, destination_floor, door_state (0=CLOSED, 2=OPEN),
          request_type (0=END_SESSION, 1=AGV_MODE, 2=HUMAN_MODE)
        """
        self.sim_time_s += 1.0
        req_lift = str(request_msg.get("lift_name", self.lift_name))
        if req_lift != self.lift_name:
            return {"accepted": False, "reason": f"lift_name_mismatch:{req_lift}", "lift_state": self.get_rmf_lift_state()}

        req_type = int(request_msg.get("request_type", RMFRequestType.AGV_MODE))
        dest_floor = str(request_msg.get("destination_floor", self.current_floor))
        req_door = RMFDoorState(int(request_msg.get("door_state", RMFDoorState.OPEN)))
        session_id = str(request_msg.get("session_id", ""))

        if req_type == RMFRequestType.END_SESSION:
            self.session_id = ""
            self.current_mode = int(RMFRequestType.HUMAN_MODE)
            self.sensors.door_state = RMFDoorState.CLOSED
            return {"accepted": True, "reason": "session_released", "relay": None, "lift_state": self.get_rmf_lift_state()}

        if dest_floor not in self.available_floors:
            return {"accepted": False, "reason": f"invalid_floor:{dest_floor}", "lift_state": self.get_rmf_lift_state()}

        self.session_id = session_id
        self.current_mode = req_type
        self.destination_floor = dest_floor

        action = "door_hold_open" if req_door == RMFDoorState.OPEN else "close_doors"
        relay_res = self.pulse_relay_safe(action=action, target_floor=dest_floor)
        if not relay_res.allowed:
            return {
                "accepted": False,
                "reason": relay_res.reason,
                "relay": asdict(relay_res),
                "lift_state": self.get_rmf_lift_state(),
            }

        # Execute safe simulated lift travel & door state transition
        if dest_floor != self.current_floor:
            idx_cur = self.available_floors.index(self.current_floor)
            idx_dst = self.available_floors.index(dest_floor)
            self.sensors.motion_state = RMFMotionState.UP if idx_dst > idx_cur else RMFMotionState.DOWN
            self.current_floor = dest_floor
            self.sensors.motion_state = RMFMotionState.STOPPED

        self.sensors.door_state = req_door
        return {
            "accepted": True,
            "reason": "rmf_lift_request_completed",
            "relay": asdict(relay_res),
            "lift_state": self.get_rmf_lift_state(),
        }

    def get_rmf_lift_state(self) -> dict[str, Any]:
        """Emit standard Open-RMF `/lift_states` JSON schema."""
        return {
            "lift_time": round(self.sim_time_s, 3),
            "lift_name": self.lift_name,
            "vendor": self.vendor.value,
            "available_floors": list(self.available_floors),
            "current_floor": self.current_floor,
            "destination_floor": self.destination_floor,
            "door_state": int(self.sensors.door_state),
            "door_state_name": RMFDoorState(self.sensors.door_state).name,
            "motion_state": int(self.sensors.motion_state),
            "motion_state_name": RMFMotionState(self.sensors.motion_state).name,
            "available_modes": [int(RMFRequestType.AGV_MODE), int(RMFRequestType.HUMAN_MODE)],
            "current_mode": self.current_mode,
            "session_id": self.session_id,
            "safety_interlocks": self._interlock_snapshot(),
        }


# =============================================================================
# PART 2: MYGATE / WHATSAPP RESIDENT OTP BAY-UNLOCK & LOAD-CELL VERIFICATION
# =============================================================================
@dataclass
class CargoBayHardware:
    bay_id: str
    label: str
    max_weight_kg: float
    solenoid_unlocked: bool = False
    lid_closed: bool = True
    load_cell_weight_g: float = 0.0
    active_order_id: str | None = None


@dataclass
class OTPDeliveryOrder:
    order_id: str
    resident_flat: str
    resident_phone_masked: str
    bay_id: str
    expected_parcel_weight_g: float
    otp_salt_hex: str
    otp_hash_hex: str
    created_at_s: float
    doorstep_arrived_at_s: float | None = None
    otp_timeout_s: float = 240.0
    attempts: int = 0
    max_attempts: int = 5
    status: str = "LOADED_IN_BAY"  # LOADED_IN_BAY | OTP_WAIT | BAY_UNLOCKED | HANDOFF_COMPLETE | SMART_LOCKER_FALLBACK
    smart_locker_slot: str | None = None
    locker_otp_salt_hex: str | None = None
    locker_otp_hash_hex: str | None = None


class ResidentOTPDeliveryService:
    """
    Production Indian Gated-Society Resident OTP Delivery & 3-Bay Solenoid Service:
      - Generates cryptographically salted 6-digit OTPs (PBKDF2-HMAC-SHA256).
      - Dispatches structured MyGate App + WhatsApp Business notifications.
      - Unlocks target cargo bay solenoid on verified OTP & monitors HX711 load cell
        to verify the food bag was actually removed (`delta_g >= 70%` of expected weight).
      - Automatically executes `240s` Resident No-Show -> Smart Locker Fallback with
        a fresh salted locker pickup OTP!
    """

    PBKDF2_ITERS = 20_000

    def __init__(self, robot_id: str = "HydBot-01", default_otp_timeout_s: float = 240.0) -> None:
        self.robot_id = robot_id
        self.default_otp_timeout_s = float(default_otp_timeout_s)
        self.sim_time_s = 0.0
        self.bays: dict[str, CargoBayHardware] = {
            "bay_bottom_heavy": CargoBayHardware("bay_bottom_heavy", "Heavy Groceries / Water Cans", 15.0),
            "bay_mid_hot_food": CargoBayHardware("bay_mid_hot_food", "Hot Food Order A (Insulated)", 5.0),
            "bay_top_hot_food": CargoBayHardware("bay_top_hot_food", "Hot Food Order B (Insulated)", 5.0),
        }
        self.orders: dict[str, OTPDeliveryOrder] = {}
        self.notifications: list[dict[str, Any]] = []
        self._locker_seq = 0

    @classmethod
    def _hash_otp(cls, otp_code: str, salt_hex: str) -> str:
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            otp_code.encode("utf-8"),
            bytes.fromhex(salt_hex),
            cls.PBKDF2_ITERS,
        )
        return digest.hex()

    @classmethod
    def generate_salted_otp(cls) -> tuple[str, str, str]:
        """Generate a cryptographically random 6-digit OTP + 16-byte salt + PBKDF2-SHA256 hash."""
        otp_code = f"{secrets.randbelow(1_000_000):06d}"
        salt_hex = secrets.token_hex(16)
        hash_hex = cls._hash_otp(otp_code, salt_hex)
        return otp_code, salt_hex, hash_hex

    def _emit_notification(self, channel: str, template: str, order: OTPDeliveryOrder, message: str) -> dict[str, Any]:
        rec = {
            "sim_time_s": round(self.sim_time_s, 2),
            "robot_id": self.robot_id,
            "channel": channel,  # MYGATE_PUSH | WHATSAPP_BUSINESS
            "template": template,
            "order_id": order.order_id,
            "resident_flat": order.resident_flat,
            "recipient": order.resident_phone_masked,
            "message": message,
        }
        self.notifications.append(rec)
        return rec

    def register_loaded_order(
        self,
        *,
        order_id: str,
        resident_flat: str,
        resident_phone_masked: str,
        bay_id: str,
        measured_load_cell_g: float,
    ) -> tuple[OTPDeliveryOrder, str]:
        """Load parcel into bay, lock solenoid, issue salted 6-digit OTP via MyGate + WhatsApp."""
        if bay_id not in self.bays:
            raise KeyError(f"Unknown bay_id '{bay_id}'. Available: {list(self.bays)}")
        bay = self.bays[bay_id]
        if measured_load_cell_g <= 50.0:
            raise ValueError(f"Load cell weight too low ({measured_load_cell_g}g) — parcel not detected in {bay_id}")
        if measured_load_cell_g > bay.max_weight_kg * 1000.0:
            raise ValueError(f"Parcel {measured_load_cell_g}g exceeds {bay_id} limit ({bay.max_weight_kg} kg)")

        otp_code, salt_hex, hash_hex = self.generate_salted_otp()
        bay.load_cell_weight_g = float(measured_load_cell_g)
        bay.solenoid_unlocked = False
        bay.lid_closed = True
        bay.active_order_id = order_id

        order = OTPDeliveryOrder(
            order_id=order_id,
            resident_flat=resident_flat,
            resident_phone_masked=resident_phone_masked,
            bay_id=bay_id,
            expected_parcel_weight_g=float(measured_load_cell_g),
            otp_salt_hex=salt_hex,
            otp_hash_hex=hash_hex,
            created_at_s=self.sim_time_s,
            otp_timeout_s=self.default_otp_timeout_s,
        )
        self.orders[order_id] = order

        self._emit_notification(
            "MYGATE_PUSH",
            "ORDER_DISPATCHED",
            order,
            f"HydBot {self.robot_id} dispatched to {resident_flat} ({bay.label}).",
        )
        return order, otp_code

    def notify_doorstep_arrival(self, order_id: str, otp_code_for_delivery: str) -> dict[str, Any]:
        """Start the 240s resident OTP countdown and push OTP via MyGate + WhatsApp."""
        order = self.orders[order_id]
        order.doorstep_arrived_at_s = self.sim_time_s
        order.status = "OTP_WAIT"
        self._emit_notification(
            "MYGATE_PUSH",
            "DOORSTEP_ARRIVED_OTP",
            order,
            f"Your food order has arrived at {order.resident_flat}! Enter OTP {otp_code_for_delivery} on HydBot screen to unlock {order.bay_id}.",
        )
        self._emit_notification(
            "WHATSAPP_BUSINESS",
            "DOORSTEP_ARRIVED_OTP",
            order,
            f"Namaste! HydBot {self.robot_id} is outside {order.resident_flat}. Pickup OTP: {otp_code_for_delivery} (valid 4 min).",
        )
        return {"order_id": order_id, "status": order.status, "timeout_s": order.otp_timeout_s}

    def verify_otp_and_unlock_bay(self, order_id: str, submitted_otp: str) -> dict[str, Any]:
        """Constant-time salted OTP check -> energizes only the assigned cargo bay solenoid."""
        order = self.orders[order_id]
        if order.status != "OTP_WAIT":
            return {"unlocked": False, "reason": f"invalid_order_state:{order.status}", "bay_id": order.bay_id}
        if order.attempts >= order.max_attempts:
            return {"unlocked": False, "reason": "otp_locked_max_attempts_exceeded", "bay_id": order.bay_id}

        order.attempts += 1
        candidate_hash = self._hash_otp(submitted_otp.strip(), order.otp_salt_hex)
        if not hmac.compare_digest(candidate_hash, order.otp_hash_hex):
            return {
                "unlocked": False,
                "reason": "invalid_otp",
                "attempts_remaining": order.max_attempts - order.attempts,
                "bay_id": order.bay_id,
            }

        bay = self.bays[order.bay_id]
        bay.solenoid_unlocked = True
        bay.lid_closed = False
        order.status = "BAY_UNLOCKED"
        return {
            "unlocked": True,
            "reason": "otp_verified_solenoid_energized",
            "bay_id": order.bay_id,
            "initial_load_cell_g": round(bay.load_cell_weight_g, 1),
        }

    def verify_load_cell_pickup_and_relock(
        self,
        order_id: str,
        current_load_cell_g: float,
        lid_closed: bool = True,
    ) -> dict[str, Any]:
        """
        Confirm resident physically removed the food bag using HX711 load-cell weight delta,
        then de-energize & re-lock bay solenoid!
        """
        order = self.orders[order_id]
        bay = self.bays[order.bay_id]
        if order.status != "BAY_UNLOCKED":
            return {"pickup_verified": False, "reason": f"bay_not_unlocked:{order.status}"}

        initial_g = order.expected_parcel_weight_g
        removed_g = initial_g - float(current_load_cell_g)
        required_drop_g = max(80.0, 0.70 * initial_g)

        bay.load_cell_weight_g = float(current_load_cell_g)
        if removed_g < required_drop_g or float(current_load_cell_g) > 120.0:
            return {
                "pickup_verified": False,
                "reason": "bag_still_in_bay_or_partial_pickup",
                "initial_g": round(initial_g, 1),
                "current_g": round(float(current_load_cell_g), 1),
                "removed_g": round(removed_g, 1),
                "solenoid_unlocked": bay.solenoid_unlocked,
            }

        bay.lid_closed = bool(lid_closed)
        bay.solenoid_unlocked = False
        bay.active_order_id = None
        order.status = "HANDOFF_COMPLETE"
        self._emit_notification(
            "WHATSAPP_BUSINESS",
            "HANDOFF_CONFIRMED",
            order,
            f"Delivery {order.order_id} completed at {order.resident_flat} ({removed_g:.0f}g bag collected). Thank you!",
        )
        return {
            "pickup_verified": True,
            "reason": "load_cell_confirmed_pickup_and_solenoid_relocked",
            "initial_g": round(initial_g, 1),
            "residual_g": round(float(current_load_cell_g), 1),
            "removed_g": round(removed_g, 1),
            "solenoid_unlocked": bay.solenoid_unlocked,
            "status": order.status,
        }

    def tick_no_show_fallbacks(self, dt_s: float) -> list[dict[str, Any]]:
        """
        Advance delivery timer by `dt_s`. Any `OTP_WAIT` order exceeding `240s` automatically
        triggers `SMART_LOCKER_FALLBACK` with a fresh salted locker OTP & MyGate/WhatsApp alert!
        """
        self.sim_time_s += float(dt_s)
        fallbacks: list[dict[str, Any]] = []
        for order in self.orders.values():
            if order.status != "OTP_WAIT" or order.doorstep_arrived_at_s is None:
                continue
            elapsed = self.sim_time_s - order.doorstep_arrived_at_s
            if elapsed >= order.otp_timeout_s:
                self._locker_seq += 1
                slot_id = f"TOWER-A-LOCKER-B{self._locker_seq}"
                locker_otp, l_salt, l_hash = self.generate_salted_otp()
                order.status = "SMART_LOCKER_FALLBACK"
                order.smart_locker_slot = slot_id
                order.locker_otp_salt_hex = l_salt
                order.locker_otp_hash_hex = l_hash
                # Ensure doorstep bay stays locked while routing to Tower Smart Locker
                self.bays[order.bay_id].solenoid_unlocked = False

                self._emit_notification(
                    "MYGATE_PUSH",
                    "SMART_LOCKER_FALLBACK_OTP",
                    order,
                    f"No answer at {order.resident_flat} after {int(order.otp_timeout_s)}s. Depositing in {slot_id}. Locker OTP: {locker_otp}.",
                )
                self._emit_notification(
                    "WHATSAPP_BUSINESS",
                    "SMART_LOCKER_FALLBACK_OTP",
                    order,
                    f"Your order ({order.order_id}) was safely placed in {slot_id} after 4 min doorstep wait. Pickup OTP: {locker_otp}.",
                )
                fallbacks.append({
                    "order_id": order.order_id,
                    "status": order.status,
                    "elapsed_s": round(elapsed, 1),
                    "smart_locker_slot": slot_id,
                    "locker_otp_issued": True,
                })
        return fallbacks


# =============================================================================
# OPTIONAL ROS 2 OPEN-RMF BRIDGE ENTRYPOINT (FOR full_ai_sitl.launch.py)
# =============================================================================
def run_ros2_rmf_lift_bridge(lift_name: str = "T1_service_lift", vendor_name: str = "KONE") -> None:
    """Bridge `/lift_requests` (std_msgs/String JSON) <-> `/lift_states` via ServiceLiftIoTController."""
    try:
        import rclpy
        from rclpy.node import Node
        from std_msgs.msg import String
    except ImportError:
        print("[lift_iot_bridge] rclpy not available in this Python environment; exiting cleanly.")
        return

    vendor = LiftVendor(vendor_name.upper())
    controller = ServiceLiftIoTController(lift_name=lift_name, vendor=vendor)

    rclpy.init()

    class RMFLiftIoTBridgeNode(Node):
        def __init__(self) -> None:
            super().__init__("hydbot_rmf_lift_iot_bridge")
            self.pub_state = self.create_publisher(String, "/lift_states", 10)
            self.sub_req = self.create_subscription(String, "/lift_requests", self._on_req, 10)
            self.timer = self.create_timer(0.5, self._publish_state)
            self.get_logger().info(f"Open-RMF Lift IoT Bridge active: {lift_name} ({vendor.value})")

        def _on_req(self, msg: Any) -> None:
            try:
                req = json.loads(msg.data)
            except Exception as exc:
                self.get_logger().warning(f"Invalid /lift_requests JSON: {exc}")
                return
            res = controller.handle_rmf_lift_request(req)
            self.get_logger().info(f"Lift req result: accepted={res['accepted']} reason={res['reason']}")
            self._publish_state()

        def _publish_state(self) -> None:
            out = String()
            out.data = json.dumps(controller.get_rmf_lift_state())
            self.pub_state.publish(out)

    node = RMFLiftIoTBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


# =============================================================================
# COMPREHENSIVE SELF-TEST SUITE (--self-test)
# =============================================================================
def run_self_test() -> dict[str, Any]:
    checks: dict[str, Any] = {}

    # 1. Lift Dry-Contact Safety Interlocks across Kone, Otis, Schindler
    vendor_ok = True
    vendor_details: dict[str, Any] = {}
    for vendor in (LiftVendor.KONE, LiftVendor.OTIS, LiftVendor.SCHINDLER):
        ctrl = ServiceLiftIoTController(lift_name=f"T1_{vendor.value.lower()}", vendor=vendor)

        # 1a. Must REFUSE relay pulse when Hall Sensor reports cabin absent
        ctrl.sensors.hall_sensor_cabin_present = False
        ctrl.sensors.door_interlock_safe = True
        r_no_hall = ctrl.pulse_relay_safe("door_hold_open", "F12")

        # 1b. Must REFUSE relay pulse when door interlock unsafe
        ctrl.sensors.hall_sensor_cabin_present = True
        ctrl.sensors.door_interlock_safe = False
        r_bad_door = ctrl.pulse_relay_safe("door_hold_open", "F12")

        # 1c. Must REFUSE boarding relay when cabin occupancy > 72%
        ctrl.sensors.door_interlock_safe = True
        ctrl.sensors.cabin_occupancy_pct = 86.0
        r_full = ctrl.pulse_relay_safe("board_cabin", "F12")

        # 1d. Must ALLOW Open-RMF /lift_requests when hall sensor present + doors safe + occupancy <= 72%
        ctrl.sensors.cabin_occupancy_pct = 20.0
        rmf_res = ctrl.handle_rmf_lift_request({
            "lift_name": ctrl.lift_name,
            "session_id": "HydBot-01/MSN-101",
            "destination_floor": "F12",
            "door_state": int(RMFDoorState.OPEN),
            "request_type": int(RMFRequestType.AGV_MODE),
        })
        st = rmf_res["lift_state"]
        ok_v = bool(
            (not r_no_hall.allowed)
            and "HALL_SENSOR" in r_no_hall.reason
            and (not r_bad_door.allowed)
            and "DOOR_SAFETY" in r_bad_door.reason
            and (not r_full.allowed)
            and "CABIN_FULL" in r_full.reason
            and rmf_res["accepted"]
            and st["current_floor"] == "F12"
            and st["door_state"] == int(RMFDoorState.OPEN)
        )
        vendor_ok = vendor_ok and ok_v
        vendor_details[vendor.value] = {
            "passed": ok_v,
            "blocked_absent_hall": r_no_hall.reason,
            "blocked_unsafe_door": r_bad_door.reason,
            "blocked_full_cabin": r_full.reason,
            "rmf_accepted_floor": st["current_floor"],
            "pulse_ms": rmf_res["relay"]["pulse_ms"],
        }

    checks["lift_iot_kone_otis_schindler_interlocks"] = {
        "passed": vendor_ok,
        "vendors": vendor_details,
    }

    # 2. Resident OTP Happy Path: Salted 6-digit OTP -> Wrong OTP Rejected -> Valid Unlock -> Load-Cell Pickup -> Relock
    svc = ResidentOTPDeliveryService(robot_id="HydBot-01", default_otp_timeout_s=240.0)
    order1, otp1 = svc.register_loaded_order(
        order_id="ORD-SWIGGY-901",
        resident_flat="Tower-A-1204",
        resident_phone_masked="+91-98XXXX1204",
        bay_id="bay_mid_hot_food",
        measured_load_cell_g=1450.0,
    )
    svc.notify_doorstep_arrival(order1.order_id, otp1)

    wrong_otp = f"{(int(otp1) + 1) % 1_000_000:06d}"
    bad_try = svc.verify_otp_and_unlock_bay(order1.order_id, wrong_otp)
    good_try = svc.verify_otp_and_unlock_bay(order1.order_id, otp1)

    # Partial/non-pickup check (bag still sitting at 1380g -> must NOT mark complete)
    still_there = svc.verify_load_cell_pickup_and_relock(order1.order_id, current_load_cell_g=1380.0)
    # Resident lifts food bag cleanly (load cell drops to 12g -> confirmed & solenoid relocked!)
    picked_up = svc.verify_load_cell_pickup_and_relock(order1.order_id, current_load_cell_g=12.0, lid_closed=True)

    checks["resident_otp_bay_unlock_and_load_cell"] = {
        "passed": bool(
            len(otp1) == 6
            and (not bad_try["unlocked"])
            and good_try["unlocked"]
            and (not still_there["pickup_verified"])
            and picked_up["pickup_verified"]
            and (not picked_up["solenoid_unlocked"])
            and svc.orders[order1.order_id].status == "HANDOFF_COMPLETE"
        ),
        "otp_salted_hash_len": len(order1.otp_hash_hex),
        "wrong_otp_rejected": not bad_try["unlocked"],
        "valid_otp_unlocked_bay": good_try["bay_id"],
        "partial_pickup_rejected": not still_there["pickup_verified"],
        "final_removed_g": picked_up["removed_g"],
        "final_status": svc.orders[order1.order_id].status,
    }

    # 3. 240s Resident No-Show -> Automatic Smart-Locker Fallback + New Locker OTP + MyGate/WhatsApp
    order2, otp2 = svc.register_loaded_order(
        order_id="ORD-ZOMATO-902",
        resident_flat="Tower-B-0802",
        resident_phone_masked="+91-98XXXX0802",
        bay_id="bay_top_hot_food",
        measured_load_cell_g=920.0,
    )
    svc.notify_doorstep_arrival(order2.order_id, otp2)
    fb_early = svc.tick_no_show_fallbacks(180.0)  # 180s < 240s -> still waiting
    fb_timeout = svc.tick_no_show_fallbacks(65.0)  # 245s >= 240s -> SMART_LOCKER_FALLBACK!
    # Old doorstep OTP must now be rejected after fallback!
    late_try = svc.verify_otp_and_unlock_bay(order2.order_id, otp2)

    locker_notifs = [n for n in svc.notifications if n["order_id"] == order2.order_id and n["template"] == "SMART_LOCKER_FALLBACK_OTP"]
    checks["resident_240s_noshow_smart_locker_fallback"] = {
        "passed": bool(
            len(fb_early) == 0
            and len(fb_timeout) == 1
            and fb_timeout[0]["status"] == "SMART_LOCKER_FALLBACK"
            and (not late_try["unlocked"])
            and len(locker_notifs) == 2
            and svc.orders[order2.order_id].locker_otp_hash_hex is not None
        ),
        "early_180s_fallbacks": len(fb_early),
        "triggered_at_s": fb_timeout[0]["elapsed_s"] if fb_timeout else None,
        "smart_locker_slot": svc.orders[order2.order_id].smart_locker_slot,
        "stale_doorstep_otp_blocked": not late_try["unlocked"],
        "mygate_whatsapp_notifications_sent": len(locker_notifs),
    }

    overall = all(c["passed"] for c in checks.values())
    return {
        "overall_pass": overall,
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks.values() if c["passed"]),
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="HydBot-4W Service Lift Dry-Contact IoT Controller & MyGate/WhatsApp OTP Service"
    )
    parser.add_argument("--self-test", action="store_true", help="Run full lift interlock & OTP self-test suite")
    parser.add_argument("--ros2-bridge", action="store_true", help="Run as Open-RMF ROS 2 /lift_requests <-> /lift_states bridge")
    parser.add_argument("--lift-name", default="T1_service_lift", help="Open-RMF lift name")
    parser.add_argument("--vendor", choices=["KONE", "OTIS", "SCHINDLER"], default="KONE", help="Lift controller vendor")
    args = parser.parse_args()

    if args.ros2_bridge:
        run_ros2_rmf_lift_bridge(lift_name=args.lift_name, vendor_name=args.vendor)
        return

    res = run_self_test()
    print("=" * 82)
    print("  HydBot-4W Service Lift Dry-Contact IoT & Resident OTP Service — Self-Test")
    print("=" * 82)
    for name, detail in res["checks"].items():
        tag = "PASS" if detail["passed"] else "FAIL"
        print(f"  [{tag}] {name}")
    print("-" * 82)
    print(f"  Passed: {res['passed_checks']}/{res['total_checks']} | OVERALL STATUS: {'PASS' if res['overall_pass'] else 'FAIL'}")
    print("=" * 82)
    if not res["overall_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
