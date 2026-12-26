#!/usr/bin/env python3
"""
DeccanHeights_Sim v6 — Indian Social Psychology, Commercial Mission Operations FSM
& Hardware Fault Injection Engine (Pure Python stdlib — zero third-party dependencies).

Reusable directly by `rl_env_v6.py`, multi-robot fleet simulators, teleop consoles, and tests.

Part A — Interactive Indian Social Psychology (`SocialInteractionManager`):
  1. Chatting Corridor Crowd (`ChattingCorridorCrowd`): Blocks 1.45-1.80 m hallway until
     robot approaches < 2.8 m AND emits polite voice chime ("Excuse me, delivery robot passing")
     -> after 2.0 s reaction delay, `person_left` & `person_right` smoothly part to >= 0.95 m lane!
  2. Full Lift Occupancy Check (`MultiLiftHallController`): Supports 1-door (85 cm tight passenger
     lift or 105 cm service lift) AND 6-door luxury lift banks. Rejects boarding if cabin
     occupancy > 0.72, steps back cleanly, and calls/waits for next lift!
  3. Curious Kids Surround (`CuriousKidsGroup`): Kids linger 6-12 s in front unless robot
     politely chimes & takes a smooth wide arc.
  4. Security Guard Gesture (`SecurityGuardController`): Raised palm STOP (clean halt) vs
     DETOUR_LEFT / DETOUR_RIGHT hand wave (lane shift).
  5. Multi-Robot Narrow-Corridor Deadlock Negotiator (`resolve_corridor_deadlock`): Deterministic
     priority resolution for two HydBot-4W units meeting in a 1.45 m corridor (yielding robot
     reverses cleanly into nearest flat-door alcove!).

Part B — Commercial Delivery Mission Ops FSM & Hardware Fault Simulator:
  - `MissionOpsFSM`: GATE_LOAD -> DISPATCH -> NAVIGATE -> LIFT_CALL -> LIFT_FULL_RETRY ->
    DOORSTEP_ARRIVE -> OTP_WAIT -> HANDOFF_COMPLETE with production Indian society fallbacks:
      1. Resident No-Show (otp_timeout_s = 240s) -> SMART_LOCKER_FALLBACK + customer OTP SMS
      2. Broken Lift -> LOBBY_HANDOFF_FALLBACK + resident pickup alert
      3. Deep Monsoon Flood (> 5 cm) -> FLOOD_ABORT_REROUTE (protects hub motors)
      4. Cellular 4G Dead-Zone Queue -> buffers offline telemetry in B1/B2/B3 & flushes on reconnect
      5. Stuck > 8s Remote Teleop Escalation -> emits structured `TeleopRescueTicket` JSON (DAgger)
  - `HardwareFaultInjector`: Loads all 6 profiles from `config/indian_society_v6_catalog.json`
    (nominal, flat_tire_pull, dead_ultrasonic, summer_45c_derate, shifting_25kg_load, low_battery_sag).

Usage:
  .venv_gpu/Scripts/python.exe sim_core/social_ops_engine.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Sequence


THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
DEFAULT_V6_CATALOG = REPO_ROOT / "config" / "indian_society_v6_catalog.json"
DEFAULT_SOCIAL_OPS_REPORT = REPO_ROOT / "exports" / "benchmarks" / "social_ops_report.json"

HYDBOT_WIDTH_M = 0.50
HYDBOT_LENGTH_M = 0.66
POLITE_CHIME_PHRASE = "Excuse me, delivery robot passing"
KIDS_CHIME_PHRASE = "Hello kids! Delivery robot coming through, please step aside"


# =============================================================================
# PART A — INTERACTIVE INDIAN SOCIAL PSYCHOLOGY
# =============================================================================
@dataclass
class ChattingCorridorCrowd:
    """
    Two chatting apartment neighbors (`person_left`, `person_right`) blocking a 1.45-1.80 m
    corridor completely until HydBot-4W approaches < 2.8 m AND emits a polite voice chime.
    After a 2.0 s human reaction delay, they smoothly step apart to open a >= 0.95 m lane.
    """
    actor_id: str = "chatting_neighbors_group_01"
    x_m: float = 8.0
    corridor_width_m: float = 1.65
    approach_trigger_m: float = 2.80
    reaction_delay_s: float = 2.00
    target_clear_lane_m: float = 0.95
    person_radius_m: float = 0.22
    step_speed_mps: float = 0.45

    # Dynamic state (lateral center offset from corridor centerline y=0)
    person_left_y_m: float = 0.36
    person_right_y_m: float = -0.36
    state: str = "BLOCKING"          # BLOCKING | REACTING | PARTING | PARTED
    reaction_timer_s: float = 0.0
    chime_heard: bool = False
    last_utterance: str = ""

    @property
    def clear_lane_m(self) -> float:
        """Net clear horizontal gap between the two chatting people (edge-to-edge)."""
        center_gap = abs(self.person_left_y_m - self.person_right_y_m)
        return max(0.0, center_gap - 2.0 * self.person_radius_m)

    @property
    def is_blocking(self) -> bool:
        """Corridor is blocked until clear lane opens to >= 0.95 m (or at least 0.85 m safe margin)."""
        return self.clear_lane_m < (self.target_clear_lane_m - 0.02)

    def reset(self) -> None:
        self.person_left_y_m = 0.34
        self.person_right_y_m = -0.34
        self.state = "BLOCKING"
        self.reaction_timer_s = 0.0
        self.chime_heard = False
        self.last_utterance = ""

    def step(
        self,
        dt: float,
        robot_x_m: float,
        robot_y_m: float = 0.0,
        chime_active: bool = False,
        utterance: str = POLITE_CHIME_PHRASE,
    ) -> dict[str, Any]:
        dist_m = math.hypot(self.x_m - robot_x_m, -robot_y_m)

        # Stay stubbornly blocking until robot is within < 2.8 m AND emits polite voice chime
        if self.state == "BLOCKING":
            if dist_m < self.approach_trigger_m and chime_active:
                self.chime_heard = True
                self.last_utterance = utterance
                self.state = "REACTING"
                self.reaction_timer_s = 0.0

        elif self.state == "REACTING":
            self.reaction_timer_s += dt
            if self.reaction_timer_s >= self.reaction_delay_s:
                self.state = "PARTING"

        elif self.state == "PARTING":
            # Compute target lateral offsets guaranteeing >= 0.95 m clear lane within corridor walls
            # In tight 1.45 m corridors, neighbors turn sideways (effective shoulder radius ~0.18 m)
            effective_r = min(self.person_radius_m, max(0.14, (self.corridor_width_m - self.target_clear_lane_m) * 0.25))
            self.person_radius_m = effective_r
            target_half = (self.target_clear_lane_m * 0.5) + effective_r
            max_wall_y = (self.corridor_width_m * 0.5) - 0.06
            target_y = min(max_wall_y, max(target_half, (self.target_clear_lane_m * 0.5) + effective_r))

            step_dy = self.step_speed_mps * dt
            self.person_left_y_m = min(target_y, self.person_left_y_m + step_dy)
            self.person_right_y_m = max(-target_y, self.person_right_y_m - step_dy)

            if self.clear_lane_m >= self.target_clear_lane_m - 0.005:
                self.state = "PARTED"

        return {
            "actor_id": self.actor_id,
            "state": self.state,
            "distance_m": round(dist_m, 3),
            "chime_heard": self.chime_heard,
            "reaction_timer_s": round(self.reaction_timer_s, 2),
            "person_left_y_m": round(self.person_left_y_m, 3),
            "person_right_y_m": round(self.person_right_y_m, 3),
            "clear_lane_m": round(self.clear_lane_m, 3),
            "is_blocking": self.is_blocking,
            "recommend_chime": bool(self.state == "BLOCKING" and dist_m < self.approach_trigger_m),
        }


@dataclass
class LiftCabin:
    lift_id: str
    door_width_m: float
    current_floor: int = 0
    target_floor: int | None = None
    door_state: str = "CLOSED"          # CLOSED | OPENING | OPEN | CLOSING
    occupancy: float = 0.0              # 0.0 .. 1.0 cabin floor area filled
    out_of_service: bool = False
    eta_s: float = 0.0
    door_timer_s: float = 0.0


class MultiLiftHallController:
    """
    Controls 1-door lifts (85 cm tight passenger lift or 105 cm service lift) AND 6-door
    luxury lift banks. Evaluates live cabin occupancy when doors open:
      - If `occupancy > 0.72`, flags `lift_full=True`, commands robot to refuse boarding,
        step back cleanly, and call/wait for the next available lift!
      - If all lifts are out_of_service, signals `all_lifts_broken=True` for LOBBY_HANDOFF_FALLBACK.
    """

    def __init__(
        self,
        num_doors: int = 1,
        door_width_m: float = 0.85,
        full_occupancy_threshold: float = 0.72,
        seed: int = 42,
    ):
        self.num_doors = max(1, int(num_doors))
        self.door_width_m = float(door_width_m)
        self.full_occupancy_threshold = float(full_occupancy_threshold)
        self.rng = random.Random(seed)
        self.cabins: list[LiftCabin] = [
            LiftCabin(
                lift_id=f"L{i + 1}",
                door_width_m=self.door_width_m,
                current_floor=self.rng.randint(0, 14),
            )
            for i in range(self.num_doors)
        ]
        self.active_call_floor: int | None = None
        self.assigned_lift_id: str | None = None
        self.full_rejections: int = 0
        self._forced_occupancies: list[float] = []

    def queue_occupancy_sequence(self, occupancies: Sequence[float]) -> None:
        """Deterministic occupancy injection for reproducible tests & RL curriculum."""
        self._forced_occupancies.extend(float(v) for v in occupancies)

    def set_all_out_of_service(self, broken: bool = True) -> None:
        for c in self.cabins:
            c.out_of_service = broken

    @property
    def all_lifts_broken(self) -> bool:
        return all(c.out_of_service for c in self.cabins)

    def call_lift(self, floor: int = 0, exclude_lift_id: str | None = None) -> dict[str, Any]:
        """Request nearest operational lift cabin to `floor`."""
        self.active_call_floor = floor
        operational = [c for c in self.cabins if not c.out_of_service]
        if not operational:
            self.assigned_lift_id = None
            return {
                "status": "ALL_LIFTS_BROKEN",
                "all_lifts_broken": True,
                "assigned_lift_id": None,
                "fallback": "LOBBY_HANDOFF_FALLBACK",
            }

        candidates = [c for c in operational if c.lift_id != exclude_lift_id] or operational
        chosen = min(candidates, key=lambda c: abs(c.current_floor - floor))
        chosen.target_floor = floor
        chosen.door_state = "CLOSED"
        chosen.eta_s = max(1.5, abs(chosen.current_floor - floor) * 0.65 + 1.5)
        self.assigned_lift_id = chosen.lift_id

        return {
            "status": "LIFT_DISPATCHED",
            "all_lifts_broken": False,
            "assigned_lift_id": chosen.lift_id,
            "door_width_m": chosen.door_width_m,
            "side_clearance_each_m": round((chosen.door_width_m - HYDBOT_WIDTH_M) * 0.5, 3),
            "eta_s": round(chosen.eta_s, 2),
        }

    def step(self, dt: float) -> dict[str, Any]:
        """Advance lift travel, door opening, and perform full-cabin occupancy safety check."""
        if self.all_lifts_broken:
            return {
                "status": "ALL_LIFTS_BROKEN",
                "all_lifts_broken": True,
                "lift_full": False,
                "can_board": False,
                "action": "TRIGGER_LOBBY_HANDOFF_FALLBACK",
            }

        if self.assigned_lift_id is None:
            return {
                "status": "IDLE",
                "all_lifts_broken": False,
                "lift_full": False,
                "can_board": False,
                "action": "WAIT_FOR_CALL",
            }

        cabin = next(c for c in self.cabins if c.lift_id == self.assigned_lift_id)
        if cabin.out_of_service:
            return self.call_lift(self.active_call_floor or 0, exclude_lift_id=cabin.lift_id)

        if cabin.door_state == "CLOSED":
            cabin.eta_s = max(0.0, cabin.eta_s - dt)
            if cabin.eta_s <= 0.0:
                cabin.current_floor = cabin.target_floor if cabin.target_floor is not None else cabin.current_floor
                cabin.door_state = "OPENING"
                cabin.door_timer_s = 0.0
                # Sample or pop scripted occupancy when lift arrives
                if self._forced_occupancies:
                    cabin.occupancy = max(0.0, min(1.0, self._forced_occupancies.pop(0)))
                else:
                    cabin.occupancy = round(self.rng.uniform(0.10, 0.92), 2)
            return {
                "status": "ARRIVING",
                "lift_id": cabin.lift_id,
                "eta_s": round(cabin.eta_s, 2),
                "all_lifts_broken": False,
                "lift_full": False,
                "can_board": False,
                "action": "WAIT_AT_LOBBY_STAGING",
            }

        if cabin.door_state == "OPENING":
            cabin.door_timer_s += dt
            if cabin.door_timer_s >= 1.2:
                cabin.door_state = "OPEN"
                cabin.door_timer_s = 0.0
            else:
                return {
                    "status": "DOORS_OPENING",
                    "lift_id": cabin.lift_id,
                    "all_lifts_broken": False,
                    "lift_full": False,
                    "can_board": False,
                    "action": "SCAN_CABIN_OCCUPANCY",
                }

        if cabin.door_state == "OPEN":
            is_full = cabin.occupancy > self.full_occupancy_threshold
            if is_full:
                self.full_rejections += 1
                cabin.door_state = "CLOSING"
                cabin.door_timer_s = 0.0
                # Step back cleanly and call next cabin (or re-call single lift for next cycle)
                prev_id = cabin.lift_id
                re_dispatch = self.call_lift(self.active_call_floor or 0, exclude_lift_id=prev_id)
                return {
                    "status": "LIFT_FULL_REJECTED",
                    "lift_id": prev_id,
                    "occupancy": round(cabin.occupancy, 3),
                    "threshold": self.full_occupancy_threshold,
                    "all_lifts_broken": False,
                    "lift_full": True,
                    "can_board": False,
                    "step_back_m": 1.20,
                    "full_rejections": self.full_rejections,
                    "next_lift_id": re_dispatch.get("assigned_lift_id"),
                    "action": "REFUSE_BOARD_STEP_BACK_AND_RECALL",
                }
            else:
                # Safe to enter! Compute alignment tightness for 85cm vs 105/110cm doors
                clearance_each_m = (cabin.door_width_m - HYDBOT_WIDTH_M) * 0.5
                return {
                    "status": "READY_TO_BOARD",
                    "lift_id": cabin.lift_id,
                    "door_width_m": cabin.door_width_m,
                    "side_clearance_each_m": round(clearance_each_m, 3),
                    "occupancy": round(cabin.occupancy, 3),
                    "all_lifts_broken": False,
                    "lift_full": False,
                    "can_board": True,
                    "recommended_entry_speed_mps": 0.28 if cabin.door_width_m <= 0.90 else 0.40,
                    "action": "BOARD_LIFT_SLOW_CENTERED",
                }

        # CLOSING
        cabin.door_timer_s += dt
        if cabin.door_timer_s >= 1.5:
            cabin.door_state = "CLOSED"
        return {
            "status": "DOORS_CLOSING",
            "lift_id": cabin.lift_id,
            "all_lifts_broken": False,
            "lift_full": False,
            "can_board": False,
            "action": "WAIT_FOR_NEXT_LIFT",
        }


@dataclass
class CuriousKidsGroup:
    """
    Playful curious children surrounding HydBot-4W on podium / corridor.
    They linger directly in front for 6-12 s unless the robot emits a polite voice chime
    AND takes a smooth wide lateral arc (`>= 0.55 m` offset, slow cautious speed `<= 0.35 m/s`).
    """
    group_id: str = "curious_kids_01"
    x_m: float = 12.0
    y_m: float = 0.0
    linger_duration_s: float = 9.0          # clamped to [6.0, 12.0] s
    surround_trigger_m: float = 3.20
    elapsed_linger_s: float = 0.0
    state: str = "IDLE"                     # IDLE | SURROUNDING | YIELDING | CLEARED
    chime_received: bool = False
    wide_arc_confirmed: bool = False

    def __post_init__(self) -> None:
        self.linger_duration_s = max(6.0, min(12.0, float(self.linger_duration_s)))

    def step(
        self,
        dt: float,
        robot_x_m: float,
        robot_y_m: float,
        robot_speed_mps: float,
        chime_active: bool = False,
        lateral_arc_offset_m: float = 0.0,
    ) -> dict[str, Any]:
        dist_m = math.hypot(self.x_m - robot_x_m, self.y_m - robot_y_m)

        if self.state == "IDLE" and dist_m < self.surround_trigger_m:
            self.state = "SURROUNDING"
            self.elapsed_linger_s = 0.0

        if self.state == "SURROUNDING":
            self.elapsed_linger_s += dt
            if chime_active:
                self.chime_received = True
            if abs(lateral_arc_offset_m) >= 0.55 and robot_speed_mps <= 0.40:
                self.wide_arc_confirmed = True

            # Polite chime + smooth wide arc disperses curious kids gracefully in ~1.5 s
            if self.chime_received and self.wide_arc_confirmed:
                self.state = "YIELDING"
            elif self.elapsed_linger_s >= self.linger_duration_s:
                # Eventually lose curiosity after 6-12 s even without arc
                self.state = "CLEARED"

        elif self.state == "YIELDING":
            self.elapsed_linger_s += dt
            if self.elapsed_linger_s >= 1.5 or dist_m > 1.8:
                self.state = "CLEARED"

        return {
            "group_id": self.group_id,
            "state": self.state,
            "distance_m": round(dist_m, 3),
            "elapsed_linger_s": round(self.elapsed_linger_s, 2),
            "linger_duration_s": self.linger_duration_s,
            "blocking_direct_path": self.state == "SURROUNDING",
            "recommend_chime_and_wide_arc": self.state == "SURROUNDING",
            "recommended_arc_offset_m": 0.65 if self.state == "SURROUNDING" else 0.0,
            "recommended_max_speed_mps": 0.30 if self.state in ("SURROUNDING", "YIELDING") else 1.35,
        }


class GuardGesture(str, Enum):
    NONE = "NONE"
    STOP = "STOP"
    DETOUR_LEFT = "DETOUR_LEFT"
    DETOUR_RIGHT = "DETOUR_RIGHT"
    PROCEED = "PROCEED"


@dataclass
class SecurityGuardController:
    """
    Indian society security guard hand-gesture interaction:
      - `STOP` (raised palm) -> robot MUST halt cleanly (`speed <= 0.05 m/s`).
      - `DETOUR_LEFT` / `DETOUR_RIGHT` (directional wave) -> robot smoothly shifts lanes.
    """
    guard_id: str = "security_guard_01"
    x_m: float = 5.0
    y_m: float = 0.85
    gesture: GuardGesture = GuardGesture.NONE
    detection_range_m: float = 5.5
    stop_violations: int = 0

    def set_gesture(self, gesture: GuardGesture | str) -> None:
        self.gesture = GuardGesture(gesture) if not isinstance(gesture, GuardGesture) else gesture

    def step(self, robot_x_m: float, robot_y_m: float, robot_speed_mps: float) -> dict[str, Any]:
        dist_m = math.hypot(self.x_m - robot_x_m, self.y_m - robot_y_m)
        in_range = dist_m <= self.detection_range_m

        must_halt = False
        lane_shift_m = 0.0
        max_speed_mps = 1.35
        compliant = True

        if in_range:
            if self.gesture == GuardGesture.STOP:
                must_halt = True
                max_speed_mps = 0.0
                if dist_m < 3.0 and abs(robot_speed_mps) > 0.08:
                    self.stop_violations += 1
                    compliant = False
            elif self.gesture == GuardGesture.DETOUR_LEFT:
                lane_shift_m = 0.75
                max_speed_mps = 0.45
            elif self.gesture == GuardGesture.DETOUR_RIGHT:
                lane_shift_m = -0.75
                max_speed_mps = 0.45

        return {
            "guard_id": self.guard_id,
            "gesture": self.gesture.value,
            "in_range": in_range,
            "distance_m": round(dist_m, 3),
            "must_halt": must_halt,
            "lane_shift_m": lane_shift_m,
            "recommended_max_speed_mps": max_speed_mps,
            "compliant": compliant,
            "stop_violations": self.stop_violations,
        }


# =============================================================================
# MULTI-ROBOT NARROW-CORRIDOR DEADLOCK NEGOTIATOR (1.45 m CORRIDOR)
# =============================================================================
@dataclass
class CorridorRobotAgent:
    robot_id: str
    x_m: float
    y_m: float
    heading_sign: int                  # +1 heading +X, -1 heading -X
    payload_kg: float = 0.0
    hot_food: bool = False
    task_age_s: float = 0.0
    battery_soc_pct: float = 80.0
    teleop_active: bool = False


@dataclass
class FlatDoorAlcove:
    alcove_id: str
    x_m: float
    side_y_m: float                    # e.g. +0.85 m (left recessed doorway) or -0.85 m (right)
    depth_m: float = 0.65              # recessed doorway pocket depth


@dataclass
class DeadlockResolution:
    deadlock_detected: bool
    corridor_width_m: float
    proceed_robot_id: str
    yield_robot_id: str
    yield_action: str
    target_alcove_id: str | None
    target_alcove_x_m: float | None
    target_alcove_y_m: float | None
    reverse_distance_m: float
    passing_clearance_m: float
    priority_reason: str


def resolve_corridor_deadlock(
    robot_a: CorridorRobotAgent,
    robot_b: CorridorRobotAgent,
    corridor_width_m: float = 1.45,
    alcoves: Sequence[FlatDoorAlcove] | None = None,
    min_side_by_side_width_m: float = 1.55,
) -> DeadlockResolution:
    """
    Deterministic Multi-Robot Narrow-Corridor Deadlock Negotiator for two HydBot-4W robots
    meeting head-on in a tight 1.45 m Indian apartment hallway.

    Priority hierarchy (100% deterministic — zero livelock):
      1. Active human teleop rescue
      2. Loaded delivery (`payload_kg > 0`) beats empty return trip
      3. Hot food order beats standard ambient parcel
      4. Older task (`task_age_s` higher) proceeds first
      5. Lexicographic `robot_id` tie-breaker

    Yielding robot reverses cleanly into the nearest recessed flat-door alcove!
    """
    # Check if robots are actually approaching head-on within narrow corridor
    dx = robot_b.x_m - robot_a.x_m
    approaching_head_on = (
        (dx > 0 and robot_a.heading_sign > 0 and robot_b.heading_sign < 0)
        or (dx < 0 and robot_a.heading_sign < 0 and robot_b.heading_sign > 0)
    )
    need_negotiation = (corridor_width_m < min_side_by_side_width_m) and approaching_head_on and (abs(dx) < 8.0)

    def _priority_key(r: CorridorRobotAgent) -> tuple[int, int, int, float, str]:
        return (
            1 if r.teleop_active else 0,
            1 if r.payload_kg > 0.05 else 0,
            1 if r.hot_food else 0,
            round(r.task_age_s, 3),
            # Invert lexicographic tie-breaker by preferring smaller ID via separate check
            "",
        )

    key_a = _priority_key(robot_a)
    key_b = _priority_key(robot_b)

    if key_a > key_b:
        proceed, yielder = robot_a, robot_b
    elif key_b > key_a:
        proceed, yielder = robot_b, robot_a
    else:
        # Deterministic lexicographic tie-breaker
        if robot_a.robot_id <= robot_b.robot_id:
            proceed, yielder = robot_a, robot_b
        else:
            proceed, yielder = robot_b, robot_a

    # Identify human-readable reason for ops telemetry
    if proceed.teleop_active != yielder.teleop_active:
        reason = "teleop_active_priority"
    elif (proceed.payload_kg > 0.05) != (yielder.payload_kg > 0.05):
        reason = "loaded_delivery_beats_empty_return"
    elif proceed.hot_food != yielder.hot_food:
        reason = "hot_food_priority"
    elif abs(proceed.task_age_s - yielder.task_age_s) > 1e-3:
        reason = "older_task_age_priority"
    else:
        reason = "deterministic_robot_id_tiebreak"

    if not need_negotiation:
        return DeadlockResolution(
            deadlock_detected=False,
            corridor_width_m=corridor_width_m,
            proceed_robot_id=proceed.robot_id,
            yield_robot_id=yielder.robot_id,
            yield_action="PASS_NORMALLY",
            target_alcove_id=None,
            target_alcove_x_m=None,
            target_alcove_y_m=None,
            reverse_distance_m=0.0,
            passing_clearance_m=round(corridor_width_m - 2.0 * HYDBOT_WIDTH_M, 3),
            priority_reason=reason,
        )

    # Default apartment flat-door alcoves every 4.5 m if none provided
    alcove_list = list(alcoves) if alcoves else [
        FlatDoorAlcove(alcove_id=f"flat_alcove_{idx}", x_m=pos, side_y_m=(corridor_width_m * 0.5 + 0.12) * (1 if idx % 2 == 0 else -1))
        for idx, pos in enumerate((2.0, 6.5, 11.0, 15.5, 20.0))
    ]

    # Prefer alcoves BEHIND the yielding robot (so it reverses away from the oncoming robot!)
    behind_alcoves = [a for a in alcove_list if (a.x_m - yielder.x_m) * (-yielder.heading_sign) >= -0.25]
    pool = behind_alcoves if behind_alcoves else alcove_list
    best_alcove = min(pool, key=lambda a: abs(a.x_m - yielder.x_m))

    # Passing clearance once yielding robot tucks into recessed flat-door alcove
    effective_width = corridor_width_m + best_alcove.depth_m
    passing_clearance_m = max(0.0, effective_width - 2.0 * HYDBOT_WIDTH_M)

    return DeadlockResolution(
        deadlock_detected=True,
        corridor_width_m=corridor_width_m,
        proceed_robot_id=proceed.robot_id,
        yield_robot_id=yielder.robot_id,
        yield_action="REVERSE_INTO_FLAT_DOOR_ALCOVE",
        target_alcove_id=best_alcove.alcove_id,
        target_alcove_x_m=round(best_alcove.x_m, 3),
        target_alcove_y_m=round(best_alcove.side_y_m, 3),
        reverse_distance_m=round(abs(best_alcove.x_m - yielder.x_m), 3),
        passing_clearance_m=round(passing_clearance_m, 3),
        priority_reason=reason,
    )


class SocialInteractionManager:
    """
    Unified orchestrator for all interactive Indian Society social actors in an episode or
    world instance. Ready to plug into `rl_env_v6.py`, fleet sims, and teleop consoles.
    """

    def __init__(
        self,
        world_id: str = "world_1_deccan_highrise",
        corridor_width_m: float = 1.80,
        lift_num_doors: int = 1,
        lift_door_width_m: float = 1.05,
        seed: int = 42,
    ):
        self.world_id = world_id
        self.corridor_width_m = corridor_width_m
        self.crowd = ChattingCorridorCrowd(corridor_width_m=corridor_width_m)
        self.lift_controller = MultiLiftHallController(
            num_doors=lift_num_doors, door_width_m=lift_door_width_m, seed=seed
        )
        self.kids = CuriousKidsGroup(linger_duration_s=8.5)
        self.guard = SecurityGuardController()

    def step(
        self,
        dt: float,
        robot_x_m: float,
        robot_y_m: float = 0.0,
        robot_speed_mps: float = 0.5,
        chime_active: bool = False,
        lateral_arc_offset_m: float = 0.0,
    ) -> dict[str, Any]:
        crowd_st = self.crowd.step(dt, robot_x_m, robot_y_m, chime_active=chime_active)
        kids_st = self.kids.step(
            dt, robot_x_m, robot_y_m, robot_speed_mps,
            chime_active=chime_active, lateral_arc_offset_m=lateral_arc_offset_m,
        )
        guard_st = self.guard.step(robot_x_m, robot_y_m, robot_speed_mps)
        lift_st = self.lift_controller.step(dt)

        must_halt = bool(guard_st["must_halt"])
        speed_cap = min(
            guard_st["recommended_max_speed_mps"],
            kids_st["recommended_max_speed_mps"],
            0.0 if (crowd_st["is_blocking"] and crowd_st["distance_m"] < 1.35) else 1.35,
        )
        if must_halt:
            speed_cap = 0.0

        lane_offset = guard_st["lane_shift_m"]
        if abs(lane_offset) < 1e-3 and kids_st["recommend_chime_and_wide_arc"]:
            lane_offset = kids_st["recommended_arc_offset_m"]

        return {
            "must_halt": must_halt,
            "recommended_max_speed_mps": round(speed_cap, 3),
            "recommended_lane_offset_m": round(lane_offset, 3),
            "recommend_chime": bool(crowd_st["recommend_chime"] or kids_st["recommend_chime_and_wide_arc"]),
            "crowd": crowd_st,
            "kids": kids_st,
            "guard": guard_st,
            "lift": lift_st,
        }


# =============================================================================
# PART B — COMMERCIAL MISSION OPERATIONS FSM + CELLULAR QUEUE + TELEOP TICKETS
# =============================================================================
class MissionState(str, Enum):
    GATE_LOAD = "GATE_LOAD"
    DISPATCH = "DISPATCH"
    NAVIGATE = "NAVIGATE"
    LIFT_CALL = "LIFT_CALL"
    LIFT_FULL_RETRY = "LIFT_FULL_RETRY"
    DOORSTEP_ARRIVE = "DOORSTEP_ARRIVE"
    OTP_WAIT = "OTP_WAIT"
    HANDOFF_COMPLETE = "HANDOFF_COMPLETE"
    # Production commercial fallbacks
    SMART_LOCKER_FALLBACK = "SMART_LOCKER_FALLBACK"
    LOBBY_HANDOFF_FALLBACK = "LOBBY_HANDOFF_FALLBACK"
    FLOOD_ABORT_REROUTE = "FLOOD_ABORT_REROUTE"
    TELEOP_ESCALATED = "TELEOP_ESCALATED"


@dataclass
class TeleopRescueTicket:
    ticket_id: str
    robot_id: str
    world_id: str
    mission_id: str
    fsm_state: str
    reason: str
    stuck_duration_s: float
    pose_xy: tuple[float, float]
    active_fault: str
    suggested_actions: list[str]
    webrtc_target_latency_ms: int = 180
    dagger_recording_enabled: bool = True
    created_sim_time_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


class CellularTelemetryBuffer:
    """
    4G/LTE Dead-Zone Event Queue for Basement Cellars B1/B2/B3.
    Buffers mission telemetry, alerts, and SMS triggers locally while offline and flushes
    in strict FIFO order upon signal recovery with zero dropped events.
    """

    def __init__(self, robot_id: str):
        self.robot_id = robot_id
        self.online: bool = True
        self._seq: int = 0
        self.offline_queue: list[dict[str, Any]] = []
        self.transmitted_log: list[dict[str, Any]] = []

    def emit(self, event_type: str, payload: dict[str, Any], sim_time_s: float) -> dict[str, Any]:
        self._seq += 1
        rec = {
            "seq": self._seq,
            "robot_id": self.robot_id,
            "sim_time_s": round(sim_time_s, 2),
            "event_type": event_type,
            "payload": payload,
            "queued_offline": not self.online,
        }
        if self.online:
            self.transmitted_log.append(rec)
        else:
            self.offline_queue.append(rec)
        return rec

    def set_connectivity(self, online: bool, sim_time_s: float) -> list[dict[str, Any]]:
        """Update 4G link state; returns list of newly flushed events upon reconnect."""
        was_offline = not self.online
        self.online = bool(online)
        flushed: list[dict[str, Any]] = []
        if was_offline and self.online and self.offline_queue:
            for item in self.offline_queue:
                item["flushed_at_s"] = round(sim_time_s, 2)
                self.transmitted_log.append(item)
                flushed.append(item)
            self.offline_queue.clear()
        return flushed


class MissionOpsFSM:
    """
    Commercial Gate-to-Apartment Delivery Mission FSM for HydBot-4W:
      GATE_LOAD -> DISPATCH -> NAVIGATE -> LIFT_CALL -> LIFT_FULL_RETRY ->
      DOORSTEP_ARRIVE -> OTP_WAIT -> HANDOFF_COMPLETE

    Production Indian Society Fallbacks:
      1. Resident No-Show (`otp_timeout_s = 240.0 s`) -> SMART_LOCKER_FALLBACK + OTP SMS log
      2. Broken Lift -> LOBBY_HANDOFF_FALLBACK + resident pickup alert
      3. Deep Monsoon Flood (> 5.0 cm water) -> FLOOD_ABORT_REROUTE (never submerge hub motors)
      4. Cellular 4G Dead Zone (B1/B2/B3) -> offline telemetry queue + FIFO flush on reconnect
      5. Stuck > 8.0 s -> emits structured `TeleopRescueTicket` JSON for human DAgger rescue
    """

    def __init__(
        self,
        robot_id: str = "HydBot-01",
        world_id: str = "world_1_deccan_highrise",
        mission_id: str = "MSN-1001",
        otp_timeout_s: float = 240.0,
        stuck_escalation_s: float = 8.0,
        flood_abort_cm: float = 5.0,
        active_fault: str = "nominal",
    ):
        self.robot_id = robot_id
        self.world_id = world_id
        self.mission_id = mission_id
        self.otp_timeout_s = float(otp_timeout_s)
        self.stuck_escalation_s = float(stuck_escalation_s)
        self.flood_abort_cm = float(flood_abort_cm)
        self.active_fault = active_fault

        self.state: MissionState = MissionState.GATE_LOAD
        self.prev_non_teleop_state: MissionState = MissionState.NAVIGATE
        self.sim_time_s: float = 0.0
        self.otp_wait_elapsed_s: float = 0.0
        self.stuck_timer_s: float = 0.0
        self.lift_retry_count: int = 0

        self.telemetry = CellularTelemetryBuffer(robot_id)
        self.sms_notifications: list[dict[str, Any]] = []
        self.teleop_tickets: list[TeleopRescueTicket] = []
        self.state_history: list[str] = [self.state.value]
        self._ticket_seq: int = 0

    def _transition(self, new_state: MissionState, reason: str) -> None:
        if new_state == self.state:
            return
        if self.state != MissionState.TELEOP_ESCALATED:
            self.prev_non_teleop_state = self.state
        old = self.state.value
        self.state = new_state
        self.state_history.append(new_state.value)
        if new_state != MissionState.TELEOP_ESCALATED:
            self.stuck_timer_s = 0.0
        self.telemetry.emit(
            "STATE_TRANSITION",
            {"from": old, "to": new_state.value, "reason": reason, "mission_id": self.mission_id},
            self.sim_time_s,
        )

    def _log_sms(self, recipient: str, template: str, message: str) -> None:
        sms = {
            "sim_time_s": round(self.sim_time_s, 2),
            "mission_id": self.mission_id,
            "recipient": recipient,
            "template": template,
            "message": message,
        }
        self.sms_notifications.append(sms)
        self.telemetry.emit("CUSTOMER_SMS", sms, self.sim_time_s)

    def step(
        self,
        dt: float,
        *,
        cargo_loaded: bool = False,
        route_assigned: bool = False,
        at_lift_lobby: bool = False,
        lift_full: bool = False,
        lift_boarded_and_arrived: bool = False,
        lift_broken: bool = False,
        at_doorstep: bool = False,
        otp_verified: bool = False,
        flood_water_depth_cm: float = 0.0,
        progress_mps: float = 0.6,
        cellular_online: bool = True,
        pose_xy: tuple[float, float] = (0.0, 0.0),
        legitimate_hold: bool = False,
        fallback_delivery_completed: bool = False,
    ) -> dict[str, Any]:
        """Advance commercial mission FSM by `dt` seconds and return live operational state."""
        self.sim_time_s += dt
        flushed = self.telemetry.set_connectivity(cellular_online, self.sim_time_s)
        emitted_ticket: TeleopRescueTicket | None = None

        # ---------------------------------------------------------------------
        # GLOBAL SAFETY OVERRIDE: Deep Monsoon Flood (> 5 cm water) -> NO-GO ABORT
        # ---------------------------------------------------------------------
        if (
            flood_water_depth_cm > self.flood_abort_cm
            and self.state in (MissionState.DISPATCH, MissionState.NAVIGATE, MissionState.SMART_LOCKER_FALLBACK)
        ):
            self._transition(
                MissionState.FLOOD_ABORT_REROUTE,
                f"Deep monsoon flood {flood_water_depth_cm:.1f}cm > {self.flood_abort_cm:.1f}cm limit — protecting hub motors",
            )
            self._log_sms(
                "ops_and_resident",
                "FLOOD_REROUTE_ALERT",
                f"HydBot {self.robot_id} aborted flooded path ({flood_water_depth_cm:.1f}cm water) and is taking dry reroute.",
            )

        # ---------------------------------------------------------------------
        # CORE COMMERCIAL STATE MACHINE
        # ---------------------------------------------------------------------
        if self.state == MissionState.GATE_LOAD:
            if cargo_loaded:
                self._transition(MissionState.DISPATCH, "parcel_bay_locked_at_service_gate")

        elif self.state == MissionState.DISPATCH:
            if route_assigned:
                self._transition(MissionState.NAVIGATE, "multi_level_route_dispatched")

        elif self.state == MissionState.NAVIGATE:
            if at_doorstep:
                self._transition(MissionState.DOORSTEP_ARRIVE, "arrived_at_flat_doorstep")
            elif at_lift_lobby:
                self._transition(MissionState.LIFT_CALL, "arrived_at_lift_bank")

        elif self.state == MissionState.LIFT_CALL:
            if lift_broken:
                self._transition(MissionState.LOBBY_HANDOFF_FALLBACK, "all_tower_lifts_out_of_service")
                self._log_sms(
                    "resident",
                    "LOBBY_PICKUP_ALERT",
                    f"Tower lift unavailable. HydBot {self.robot_id} is waiting at Ground Tower Lobby with your order (OTP ready).",
                )
            elif lift_full:
                self.lift_retry_count += 1
                self._transition(MissionState.LIFT_FULL_RETRY, f"lift_cabin_full_retry_{self.lift_retry_count}")
            elif lift_boarded_and_arrived:
                self._transition(MissionState.NAVIGATE, "exited_lift_on_target_floor")

        elif self.state == MissionState.LIFT_FULL_RETRY:
            if lift_broken:
                self._transition(MissionState.LOBBY_HANDOFF_FALLBACK, "lift_failed_during_retry")
                self._log_sms(
                    "resident",
                    "LOBBY_PICKUP_ALERT",
                    f"Lift unavailable after retry. Please collect parcel from HydBot {self.robot_id} at Ground Lobby.",
                )
            elif lift_boarded_and_arrived:
                self._transition(MissionState.NAVIGATE, "boarded_next_clear_lift_and_arrived")
            elif not lift_full and at_lift_lobby:
                # Ready to re-attempt lift call cycle
                self._transition(MissionState.LIFT_CALL, "retrying_next_lift_arrival")

        elif self.state == MissionState.DOORSTEP_ARRIVE:
            self.otp_wait_elapsed_s = 0.0
            self._transition(MissionState.OTP_WAIT, "ringing_resident_app_and_awaiting_otp")

        elif self.state == MissionState.OTP_WAIT:
            if otp_verified:
                self._transition(MissionState.HANDOFF_COMPLETE, "resident_otp_verified_bay_opened")
            else:
                self.otp_wait_elapsed_s += dt
                if self.otp_wait_elapsed_s >= self.otp_timeout_s:
                    self._transition(
                        MissionState.SMART_LOCKER_FALLBACK,
                        f"resident_no_show_after_{int(self.otp_timeout_s)}s",
                    )
                    self._log_sms(
                        "resident",
                        "SMART_LOCKER_OTP_SMS",
                        f"No answer at doorstep after 4 min. Parcel safely deposited in Tower Smart Locker #B4. Pickup OTP: 482910.",
                    )

        elif self.state in (MissionState.SMART_LOCKER_FALLBACK, MissionState.LOBBY_HANDOFF_FALLBACK):
            if fallback_delivery_completed or otp_verified:
                self._transition(MissionState.HANDOFF_COMPLETE, f"{self.state.value.lower()}_completed")

        elif self.state == MissionState.FLOOD_ABORT_REROUTE:
            if flood_water_depth_cm <= self.flood_abort_cm and route_assigned:
                self._transition(MissionState.NAVIGATE, "dry_alternate_route_cleared")

        # ---------------------------------------------------------------------
        # STUCK > 8.0 s REMOTE TELEOP ESCALATION (DAgger Rescue Flywheel)
        # ---------------------------------------------------------------------
        active_motion_states = (
            MissionState.NAVIGATE,
            MissionState.LIFT_CALL,
            MissionState.LIFT_FULL_RETRY,
            MissionState.FLOOD_ABORT_REROUTE,
        )
        if self.state in active_motion_states and not legitimate_hold:
            if abs(progress_mps) < 0.05:
                self.stuck_timer_s += dt
                if self.stuck_timer_s > self.stuck_escalation_s:
                    self._ticket_seq += 1
                    ticket = TeleopRescueTicket(
                        ticket_id=f"TKT-{self.robot_id}-{self._ticket_seq:03d}",
                        robot_id=self.robot_id,
                        world_id=self.world_id,
                        mission_id=self.mission_id,
                        fsm_state=self.state.value,
                        reason=f"zero_progress_stuck_{self.stuck_timer_s:.1f}s_gt_{self.stuck_escalation_s:.1f}s",
                        stuck_duration_s=round(self.stuck_timer_s, 2),
                        pose_xy=(round(pose_xy[0], 2), round(pose_xy[1], 2)),
                        active_fault=self.active_fault,
                        suggested_actions=[
                            "TAKE_OVER_WEBRTC_TELEOP",
                            "PLAY_POLITE_VOICE_CHIME",
                            "REROUTE_SMART_LOCKER",
                            "RECORD_DAGGER_RECOVERY_CLIP",
                        ],
                        created_sim_time_s=round(self.sim_time_s, 2),
                    )
                    self.teleop_tickets.append(ticket)
                    emitted_ticket = ticket
                    self._transition(MissionState.TELEOP_ESCALATED, f"emitted_{ticket.ticket_id}")
                    self.telemetry.emit("TELEOP_RESCUE_TICKET", ticket.to_dict(), self.sim_time_s)
            else:
                self.stuck_timer_s = max(0.0, self.stuck_timer_s - dt * 2.0)

        return {
            "state": self.state.value,
            "sim_time_s": round(self.sim_time_s, 2),
            "otp_wait_elapsed_s": round(self.otp_wait_elapsed_s, 2),
            "stuck_timer_s": round(self.stuck_timer_s, 2),
            "lift_retry_count": self.lift_retry_count,
            "cellular_online": self.telemetry.online,
            "offline_buffered_count": len(self.telemetry.offline_queue),
            "flushed_events_count": len(flushed),
            "emitted_ticket": emitted_ticket.to_dict() if emitted_ticket else None,
        }

    def resolve_teleop(self, resume_state: MissionState | None = None, operator_note: str = "human_dagger_rescue") -> None:
        """Hand control back from human teleop operator to autonomous FSM."""
        target = resume_state if resume_state is not None else self.prev_non_teleop_state
        self.stuck_timer_s = 0.0
        self._transition(target, operator_note)


# =============================================================================
# PART C — HARDWARE FAULT INJECTOR (6 PROFILES FROM indian_society_v6_catalog.json)
# =============================================================================
@dataclass
class HardwareFaultProfile:
    name: str
    tire_bias_l: float = 1.00
    tire_bias_r: float = 1.00
    dead_ultra_idx: int = -1
    torque_scale: float = 1.00
    payload_shift_kg: float = 0.0
    low_soc_pct: float = 82.0


DEFAULT_FAULT_PROFILES: dict[str, dict[str, Any]] = {
    "nominal":            {"tire_bias_l": 1.00, "tire_bias_r": 1.00, "dead_ultra_idx": -1, "torque_scale": 1.00, "payload_shift_kg": 0.0, "low_soc_pct": 82.0},
    "flat_tire_pull":     {"tire_bias_l": 0.91, "tire_bias_r": 1.00, "dead_ultra_idx": -1, "torque_scale": 0.92, "payload_shift_kg": 0.0, "low_soc_pct": 68.0},
    "dead_ultrasonic":    {"tire_bias_l": 1.00, "tire_bias_r": 1.00, "dead_ultra_idx": 0,  "torque_scale": 1.00, "payload_shift_kg": 0.0, "low_soc_pct": 74.0},
    "summer_45c_derate":  {"tire_bias_l": 1.00, "tire_bias_r": 1.00, "dead_ultra_idx": -1, "torque_scale": 0.74, "payload_shift_kg": 4.0, "low_soc_pct": 45.0},
    "shifting_25kg_load": {"tire_bias_l": 0.98, "tire_bias_r": 1.02, "dead_ultra_idx": -1, "torque_scale": 0.95, "payload_shift_kg": 9.5, "low_soc_pct": 60.0},
    "low_battery_sag":    {"tire_bias_l": 1.00, "tire_bias_r": 1.00, "dead_ultra_idx": -1, "torque_scale": 0.78, "payload_shift_kg": 0.0, "low_soc_pct": 14.5},
}


class HardwareFaultInjector:
    """
    Loads all 6 hardware fault profiles from `config/indian_society_v6_catalog.json` and
    applies physically realistic actuation, sensor, thermal, payload-shift, and voltage-sag
    disturbances to HydBot-4W.
    """

    def __init__(self, catalog_path: Path = DEFAULT_V6_CATALOG, profile_name: str = "nominal"):
        self.profiles: dict[str, HardwareFaultProfile] = {}
        raw_profiles = DEFAULT_FAULT_PROFILES
        if catalog_path.exists():
            data = json.loads(catalog_path.read_text(encoding="utf-8"))
            if "hardware_fault_profiles" in data:
                raw_profiles = data["hardware_fault_profiles"]

        for name, vals in raw_profiles.items():
            self.profiles[name] = HardwareFaultProfile(
                name=name,
                tire_bias_l=float(vals["tire_bias_l"]),
                tire_bias_r=float(vals["tire_bias_r"]),
                dead_ultra_idx=int(vals["dead_ultra_idx"]),
                torque_scale=float(vals["torque_scale"]),
                payload_shift_kg=float(vals["payload_shift_kg"]),
                low_soc_pct=float(vals["low_soc_pct"]),
            )
        self.active_profile: HardwareFaultProfile = self.profiles.get(profile_name, self.profiles["nominal"])
        self._phase_s: float = 0.0

    def set_profile(self, profile_name: str) -> HardwareFaultProfile:
        if profile_name not in self.profiles:
            raise KeyError(f"Unknown hardware fault profile '{profile_name}'. Available: {list(self.profiles)}")
        self.active_profile = self.profiles[profile_name]
        self._phase_s = 0.0
        return self.active_profile

    def apply_to_control(
        self,
        v_cmd_mps: float,
        omega_cmd_rps: float,
        grade_pct: float = 0.0,
        dt: float = 0.1,
    ) -> dict[str, Any]:
        """
        Transform commanded (v, omega) into actual degraded robot motion under the active fault.
        """
        p = self.active_profile
        self._phase_s += dt
        track_m = 0.42

        # Differential wheel velocities with left/right tire circumference/pressure bias
        v_l = (v_cmd_mps - 0.5 * omega_cmd_rps * track_m) * p.tire_bias_l
        v_r = (v_cmd_mps + 0.5 * omega_cmd_rps * track_m) * p.tire_bias_r

        v_raw = 0.5 * (v_l + v_r)
        omega_raw = (v_r - v_l) / track_m

        # Thermal derate / low-battery voltage sag torque scaling (amplified on ramps!)
        grade_factor = max(0.55, 1.0 - max(0.0, grade_pct) * (1.0 - p.torque_scale) * 0.04)
        v_actual = v_raw * p.torque_scale * grade_factor

        # Shifting 25 kg cargo induces lateral oscillation torque during turns or speed bumps
        payload_yaw_disturbance = 0.0
        if p.payload_shift_kg > 0.0:
            payload_yaw_disturbance = (p.payload_shift_kg / 25.0) * 0.14 * math.sin(self._phase_s * 3.2) * (1.0 + abs(omega_cmd_rps))
        omega_actual = omega_raw + payload_yaw_disturbance

        # Battery auto-return warning below HydBot-4W 18% SoC threshold
        low_battery_return = p.low_soc_pct < 18.0
        thermal_derate_active = p.name == "summer_45c_derate" or p.torque_scale < 0.80

        return {
            "profile": p.name,
            "v_cmd_mps": round(v_cmd_mps, 4),
            "omega_cmd_rps": round(omega_cmd_rps, 4),
            "v_actual_mps": round(v_actual, 4),
            "omega_actual_rps": round(omega_actual, 4),
            "yaw_pull_bias_rps": round(omega_actual - omega_cmd_rps, 4),
            "torque_scale": p.torque_scale,
            "soc_pct": p.low_soc_pct,
            "low_battery_return_required": low_battery_return,
            "thermal_derate_active": thermal_derate_active,
            "dead_ultra_idx": p.dead_ultra_idx,
        }

    def apply_to_ultrasonics(self, ranges_m: Sequence[float]) -> tuple[list[float], int]:
        """Inject dead ultrasonic channel (-1.0 invalid sentinel) when configured in active profile."""
        out = [float(r) for r in ranges_m]
        dead_idx = self.active_profile.dead_ultra_idx
        if 0 <= dead_idx < len(out):
            out[dead_idx] = -1.0
        return out, dead_idx


# =============================================================================
# SELF-TEST VERIFICATION SUITE (--self-test)
# =============================================================================
def run_self_test(report_path: Path = DEFAULT_SOCIAL_OPS_REPORT) -> dict[str, Any]:
    results: dict[str, Any] = {"social_psychology": {}, "mission_ops_fsm": {}, "hardware_faults": {}}

    # -------------------------------------------------------------------------
    # A1. Chatting Corridor Crowd (blocks until <2.8m + chime -> 2.0s delay -> >=0.95m lane)
    # -------------------------------------------------------------------------
    crowd = ChattingCorridorCrowd(x_m=6.0, corridor_width_m=1.45)
    # Wait near crowd WITHOUT chiming -> must remain blocked!
    for _ in range(15):
        st_no_chime = crowd.step(0.2, robot_x_m=4.0, chime_active=False)
    blocked_without_chime = st_no_chime["is_blocking"] and st_no_chime["state"] == "BLOCKING"

    # Now emit polite voice chime at dist = 2.0 m (< 2.8 m)
    st_chime = crowd.step(0.1, robot_x_m=4.0, chime_active=True)
    # After 1.0 s (< 2.0 s reaction delay), still REACTING & blocking
    for _ in range(10):
        st_mid = crowd.step(0.1, robot_x_m=4.0, chime_active=False)
    still_reacting_at_1s = st_mid["state"] == "REACTING" and st_mid["is_blocking"]

    # Continue for 3.5 more seconds -> people step smoothly apart to >= 0.95 m clear lane!
    for _ in range(35):
        st_after = crowd.step(0.1, robot_x_m=4.0, chime_active=False)
    parted_cleanly = (not st_after["is_blocking"]) and (st_after["clear_lane_m"] >= 0.945) and (st_after["state"] == "PARTED")

    results["social_psychology"]["chatting_corridor_crowd"] = {
        "passed": bool(blocked_without_chime and st_chime["chime_heard"] and still_reacting_at_1s and parted_cleanly),
        "blocked_without_chime": blocked_without_chime,
        "still_reacting_at_1s": still_reacting_at_1s,
        "final_clear_lane_m": st_after["clear_lane_m"],
        "final_state": st_after["state"],
    }

    # -------------------------------------------------------------------------
    # A2. Full Lift Occupancy Check (1-door 85cm tight lift AND 6-door luxury bank)
    # -------------------------------------------------------------------------
    lift_85 = MultiLiftHallController(num_doors=1, door_width_m=0.85, seed=7)
    lift_85.queue_occupancy_sequence([0.86, 0.25])  # First lift packed (86% > 72%), second clear (25%)
    lift_85.call_lift(floor=0)
    saw_full_85 = False
    boarded_85 = False
    for _ in range(180):
        lst = lift_85.step(0.2)
        if lst.get("lift_full"):
            saw_full_85 = True
        if lst.get("can_board"):
            boarded_85 = True
            break

    lift_6door = MultiLiftHallController(num_doors=6, door_width_m=1.10, seed=11)
    lift_6door.queue_occupancy_sequence([0.82, 0.79, 0.30])
    lift_6door.call_lift(floor=0)
    full_count_6 = 0
    boarded_6 = False
    switched_door = False
    seen_lifts: set[str] = set()
    for _ in range(300):
        lst = lift_6door.step(0.2)
        if "lift_id" in lst:
            seen_lifts.add(lst["lift_id"])
        if lst.get("lift_full"):
            full_count_6 += 1
        if lst.get("can_board"):
            boarded_6 = True
            switched_door = len(seen_lifts) >= 2
            break

    results["social_psychology"]["full_lift_occupancy"] = {
        "passed": bool(saw_full_85 and boarded_85 and full_count_6 == 2 and boarded_6 and switched_door),
        "tight_85cm_rejected_full_then_boarded": bool(saw_full_85 and boarded_85),
        "luxury_6door_rejections": full_count_6,
        "luxury_6door_switched_doors": sorted(seen_lifts),
        "luxury_6door_boarded_clear": boarded_6,
    }

    # -------------------------------------------------------------------------
    # A3. Curious Kids Surround (6-12 s linger vs polite chime + wide arc)
    # -------------------------------------------------------------------------
    kids = CuriousKidsGroup(x_m=10.0, linger_duration_s=10.0)
    st_k0 = kids.step(0.5, robot_x_m=8.0, robot_y_m=0.0, robot_speed_mps=0.4, chime_active=False, lateral_arc_offset_m=0.0)
    # Polite chime + smooth wide arc (0.65 m offset, 0.30 m/s) clears quickly (< 3 s vs 10 s linger)
    for _ in range(6):
        st_k1 = kids.step(0.5, robot_x_m=8.4, robot_y_m=0.65, robot_speed_mps=0.30, chime_active=True, lateral_arc_offset_m=0.65)
    results["social_psychology"]["curious_kids_surround"] = {
        "passed": bool(st_k0["blocking_direct_path"] and st_k1["state"] == "CLEARED" and st_k1["elapsed_linger_s"] < 5.0),
        "initial_state": st_k0["state"],
        "final_state": st_k1["state"],
        "cleared_in_s": st_k1["elapsed_linger_s"],
    }

    # -------------------------------------------------------------------------
    # A4. Security Guard Gesture (STOP halt vs DETOUR_LEFT / DETOUR_RIGHT)
    # -------------------------------------------------------------------------
    guard = SecurityGuardController(x_m=5.0)
    guard.set_gesture(GuardGesture.STOP)
    g_stop = guard.step(robot_x_m=3.2, robot_y_m=0.0, robot_speed_mps=0.0)
    guard.set_gesture(GuardGesture.DETOUR_LEFT)
    g_left = guard.step(robot_x_m=3.2, robot_y_m=0.0, robot_speed_mps=0.4)
    guard.set_gesture(GuardGesture.DETOUR_RIGHT)
    g_right = guard.step(robot_x_m=3.2, robot_y_m=0.0, robot_speed_mps=0.4)
    results["social_psychology"]["security_guard_gesture"] = {
        "passed": bool(
            g_stop["must_halt"] and g_stop["recommended_max_speed_mps"] == 0.0 and g_stop["compliant"]
            and g_left["lane_shift_m"] > 0.5 and g_right["lane_shift_m"] < -0.5
        ),
        "stop_halt": g_stop["must_halt"],
        "detour_left_m": g_left["lane_shift_m"],
        "detour_right_m": g_right["lane_shift_m"],
    }

    # -------------------------------------------------------------------------
    # A5. Multi-Robot Narrow-Corridor 1.45 m Deadlock Negotiator
    # -------------------------------------------------------------------------
    bot_loaded = CorridorRobotAgent(robot_id="HydBot-02", x_m=7.0, y_m=0.0, heading_sign=+1, payload_kg=8.5, hot_food=True, task_age_s=180.0)
    bot_empty = CorridorRobotAgent(robot_id="HydBot-05", x_m=10.2, y_m=0.0, heading_sign=-1, payload_kg=0.0, hot_food=False, task_age_s=45.0)
    alcoves = [
        FlatDoorAlcove("flat_1201", x_m=4.5, side_y_m=0.85, depth_m=0.65),
        FlatDoorAlcove("flat_1203", x_m=11.4, side_y_m=-0.85, depth_m=0.65),
    ]
    dl = resolve_corridor_deadlock(bot_loaded, bot_empty, corridor_width_m=1.45, alcoves=alcoves)
    results["social_psychology"]["corridor_deadlock_145cm"] = {
        "passed": bool(
            dl.deadlock_detected
            and dl.proceed_robot_id == "HydBot-02"
            and dl.yield_robot_id == "HydBot-05"
            and dl.target_alcove_id == "flat_1203"
            and dl.passing_clearance_m >= 1.0
        ),
        "resolution": asdict(dl),
    }

    # -------------------------------------------------------------------------
    # B1. Happy-Path Mission FSM + Lift Full Retry -> HANDOFF_COMPLETE
    # -------------------------------------------------------------------------
    fsm_ok = MissionOpsFSM(robot_id="HydBot-01", mission_id="MSN-OK-01")
    fsm_ok.step(1.0, cargo_loaded=True)
    fsm_ok.step(1.0, route_assigned=True)
    fsm_ok.step(1.0, at_lift_lobby=True)
    fsm_ok.step(1.0, lift_full=True)
    fsm_ok.step(1.0, lift_boarded_and_arrived=True)
    fsm_ok.step(1.0, at_doorstep=True)
    fsm_ok.step(1.0)
    fsm_ok.step(1.0, otp_verified=True)
    expected_seq = [
        "GATE_LOAD", "DISPATCH", "NAVIGATE", "LIFT_CALL",
        "LIFT_FULL_RETRY", "NAVIGATE", "DOORSTEP_ARRIVE", "OTP_WAIT", "HANDOFF_COMPLETE",
    ]
    results["mission_ops_fsm"]["happy_path_with_lift_retry"] = {
        "passed": fsm_ok.state_history == expected_seq,
        "state_history": fsm_ok.state_history,
    }

    # -------------------------------------------------------------------------
    # B2. Fallback 1 — Resident No-Show (otp_timeout_s = 240s -> SMART_LOCKER_FALLBACK + SMS)
    # -------------------------------------------------------------------------
    fsm_noshow = MissionOpsFSM(robot_id="HydBot-04", mission_id="MSN-NOSHOW-01", otp_timeout_s=240.0)
    fsm_noshow.step(1.0, cargo_loaded=True)
    fsm_noshow.step(1.0, route_assigned=True)
    fsm_noshow.step(1.0, at_doorstep=True)
    fsm_noshow.step(1.0)  # -> OTP_WAIT
    for _ in range(24):
        fsm_noshow.step(10.0, otp_verified=False)  # 240s elapsed
    noshow_ok = (
        fsm_noshow.state == MissionState.SMART_LOCKER_FALLBACK
        and any(s["template"] == "SMART_LOCKER_OTP_SMS" for s in fsm_noshow.sms_notifications)
    )
    results["mission_ops_fsm"]["resident_noshow_smart_locker"] = {
        "passed": noshow_ok,
        "final_state": fsm_noshow.state.value,
        "otp_wait_elapsed_s": fsm_noshow.otp_wait_elapsed_s,
        "sms_sent": len(fsm_noshow.sms_notifications),
    }

    # -------------------------------------------------------------------------
    # B3. Fallback 2 — Broken Lift -> LOBBY_HANDOFF_FALLBACK + Alert
    # -------------------------------------------------------------------------
    fsm_lift = MissionOpsFSM(robot_id="HydBot-02", mission_id="MSN-BROKENLIFT-01")
    fsm_lift.step(1.0, cargo_loaded=True)
    fsm_lift.step(1.0, route_assigned=True)
    fsm_lift.step(1.0, at_lift_lobby=True)
    fsm_lift.step(1.0, lift_broken=True)
    lift_fb_ok = (
        fsm_lift.state == MissionState.LOBBY_HANDOFF_FALLBACK
        and any(s["template"] == "LOBBY_PICKUP_ALERT" for s in fsm_lift.sms_notifications)
    )
    results["mission_ops_fsm"]["broken_lift_lobby_fallback"] = {
        "passed": lift_fb_ok,
        "final_state": fsm_lift.state.value,
        "sms_sent": len(fsm_lift.sms_notifications),
    }

    # -------------------------------------------------------------------------
    # B4. Fallback 3 — Deep Monsoon Flood (> 5cm) -> FLOOD_ABORT_REROUTE
    # -------------------------------------------------------------------------
    fsm_flood = MissionOpsFSM(robot_id="HydBot-03", world_id="world_3_villa_community", mission_id="MSN-FLOOD-01")
    fsm_flood.step(1.0, cargo_loaded=True)
    fsm_flood.step(1.0, route_assigned=True)
    fsm_flood.step(1.0, flood_water_depth_cm=6.8)
    flood_ok = fsm_flood.state == MissionState.FLOOD_ABORT_REROUTE
    results["mission_ops_fsm"]["deep_monsoon_flood_abort"] = {
        "passed": flood_ok,
        "final_state": fsm_flood.state.value,
    }

    # -------------------------------------------------------------------------
    # B5. Fallback 4 — Cellular 4G Dead-Zone Queue (Cellar B1/B2/B3 offline -> flush)
    # -------------------------------------------------------------------------
    fsm_cell = MissionOpsFSM(robot_id="HydBot-06", mission_id="MSN-CELLAR-01")
    fsm_cell.step(1.0, cargo_loaded=True, cellular_online=False)
    fsm_cell.step(1.0, route_assigned=True, cellular_online=False)
    fsm_cell.step(1.0, at_lift_lobby=True, cellular_online=False)
    buffered_while_offline = len(fsm_cell.telemetry.offline_queue)
    st_reconn = fsm_cell.step(1.0, cellular_online=True)
    cell_ok = (
        buffered_while_offline == 3
        and st_reconn["flushed_events_count"] == 3
        and len(fsm_cell.telemetry.offline_queue) == 0
    )
    results["mission_ops_fsm"]["cellular_4g_deadzone_queue"] = {
        "passed": cell_ok,
        "buffered_while_offline": buffered_while_offline,
        "flushed_on_reconnect": st_reconn["flushed_events_count"],
        "remaining_offline_queue": len(fsm_cell.telemetry.offline_queue),
    }

    # -------------------------------------------------------------------------
    # B6. Fallback 5 — Stuck > 8s Remote Teleop Escalation (`TeleopRescueTicket` JSON)
    # -------------------------------------------------------------------------
    fsm_stuck = MissionOpsFSM(robot_id="HydBot-05", world_id="world_5_heavy_renovation", mission_id="MSN-STUCK-01", active_fault="shifting_25kg_load")
    fsm_stuck.step(1.0, cargo_loaded=True)
    fsm_stuck.step(1.0, route_assigned=True)
    ticket_out = None
    for _ in range(10):
        st_s = fsm_stuck.step(1.0, progress_mps=0.0, pose_xy=(14.2, -0.3))
        if st_s["emitted_ticket"] is not None:
            ticket_out = st_s["emitted_ticket"]
            break
    stuck_ok = (
        fsm_stuck.state == MissionState.TELEOP_ESCALATED
        and ticket_out is not None
        and ticket_out["stuck_duration_s"] > 8.0
        and ticket_out["dagger_recording_enabled"] is True
    )
    fsm_stuck.resolve_teleop(MissionState.NAVIGATE, "human_teleop_dagger_cleared")
    results["mission_ops_fsm"]["stuck_8s_teleop_escalation"] = {
        "passed": bool(stuck_ok and fsm_stuck.state == MissionState.NAVIGATE),
        "ticket_id": ticket_out["ticket_id"] if ticket_out else None,
        "stuck_duration_s": ticket_out["stuck_duration_s"] if ticket_out else None,
        "resumed_state": fsm_stuck.state.value,
    }

    # -------------------------------------------------------------------------
    # C. All 6 Hardware Fault Profiles from `config/indian_society_v6_catalog.json`
    # -------------------------------------------------------------------------
    injector = HardwareFaultInjector()
    expected_profiles = [
        "nominal",
        "flat_tire_pull",
        "dead_ultrasonic",
        "summer_45c_derate",
        "shifting_25kg_load",
        "low_battery_sag",
    ]
    for pname in expected_profiles:
        injector.set_profile(pname)
        ctrl = injector.apply_to_control(v_cmd_mps=1.0, omega_cmd_rps=0.0, grade_pct=10.0, dt=0.2)
        u_masked, dead_idx = injector.apply_to_ultrasonics([1.2] * 8)

        if pname == "nominal":
            ok = abs(ctrl["v_actual_mps"] - 1.0) < 1e-4 and abs(ctrl["yaw_pull_bias_rps"]) < 1e-4 and dead_idx == -1
        elif pname == "flat_tire_pull":
            ok = ctrl["yaw_pull_bias_rps"] > 0.15 and ctrl["v_actual_mps"] < 0.95
        elif pname == "dead_ultrasonic":
            ok = dead_idx == 0 and u_masked[0] < 0.0 and u_masked[1] > 1.0
        elif pname == "summer_45c_derate":
            ok = ctrl["thermal_derate_active"] and ctrl["v_actual_mps"] < 0.72
        elif pname == "shifting_25kg_load":
            ok = abs(ctrl["yaw_pull_bias_rps"]) > 0.05
        elif pname == "low_battery_sag":
            ok = ctrl["low_battery_return_required"] and ctrl["soc_pct"] < 18.0 and ctrl["v_actual_mps"] < 0.78
        else:
            ok = False

        results["hardware_faults"][pname] = {
            "passed": bool(ok),
            "v_actual_mps": ctrl["v_actual_mps"],
            "yaw_pull_bias_rps": ctrl["yaw_pull_bias_rps"],
            "dead_ultra_idx": dead_idx,
            "soc_pct": ctrl["soc_pct"],
            "low_battery_return_required": ctrl["low_battery_return_required"],
            "thermal_derate_active": ctrl["thermal_derate_active"],
        }

    # Aggregate pass status
    all_checks = (
        list(results["social_psychology"].values())
        + list(results["mission_ops_fsm"].values())
        + list(results["hardware_faults"].values())
    )
    passed_count = sum(1 for c in all_checks if c["passed"])
    report = {
        "schema_version": "6.0.0",
        "module": "sim_core/social_ops_engine.py",
        "total_checks": len(all_checks),
        "passed_checks": passed_count,
        "overall_pass": passed_count == len(all_checks),
        "results": results,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="DeccanHeights_Sim v6 — Indian Social Psychology & Mission Ops Engine")
    parser.add_argument("--self-test", action="store_true", help="Run full verification suite across social, FSM, and fault profiles")
    parser.add_argument("--output", type=str, default=str(DEFAULT_SOCIAL_OPS_REPORT), help="JSON verification report output path")
    args = parser.parse_args()

    if args.self_test or True:
        report = run_self_test(report_path=Path(args.output))
        print("=" * 78)
        print("  HydBot-4W Indian Social Psychology, Mission Ops FSM & Fault Engine (v6)")
        print("=" * 78)
        for section, items in report["results"].items():
            print(f"  [{section.upper()}]")
            for name, detail in items.items():
                tag = "PASS" if detail["passed"] else "FAIL"
                print(f"    [{tag}] {name}")
        print("-" * 78)
        print(f"  Passed: {report['passed_checks']}/{report['total_checks']} | Report: {args.output}")
        print(f"  OVERALL STATUS: {'PASS' if report['overall_pass'] else 'FAIL'}")
        print("=" * 78)
        if not report["overall_pass"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
