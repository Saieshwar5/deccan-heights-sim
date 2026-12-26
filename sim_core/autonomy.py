"""
Onboard Autonomy Stack for HydBot-4W:
  - Multi-Level A* Global Path Planner (Cellar B1 <-> Ground/Podium G <-> Tower Floor F12)
  - Bidirectional Drive Controller (uses Rear Stereo exiting Service Lifts -> zero 180° lift spin!)
  - Hazard & Social Speed Governor (speed breakers, wet granite, kids, glass ultrasonic stop)
  - Service Lift IoT State Machine + Fire Alarm Emergency Override + Teleop Fallback
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any

from sim_core.perception import PerceptionFrame
from sim_core.physics import RobotPhysicsState


@dataclass
class MissionStep:
    node_id: str
    level: str
    x: float
    y: float
    z: float
    edge_speed_cap: float = 1.25
    is_lift_portal: bool = False
    is_ramp: bool = False
    ramp_grade_pct: float = 0.0
    bidirectional_reverse: bool = False


@dataclass
class AutonomyState:
    mode: str = "IDLE"         # IDLE | NAVIGATING | WAIT_LIFT | BOARDING_LIFT | RIDING_LIFT | EXIT_LIFT_REV | HANDOFF | CHARGING | FIRE_HALT | TELEOP_RESCUE
    plan: list[MissionStep] = field(default_factory=list)
    step_idx: int = 0
    drive_sign: int = 1        # +1 forward (Front Stereo), -1 reverse (Rear Stereo)
    timer_s: float = 0.0
    blocked_timer_s: float = 0.0
    teleop_rescues: int = 0
    collisions: int = 0
    emergency_brakes: int = 0
    hdr_bridges_survived: int = 0
    glass_ultrasonic_stops: int = 0
    lift_spins_avoided: int = 0
    glass_wait_s: float = 0.0
    glass_clear_s: float = 0.0
    assigned_orders: list[dict[str, Any]] = field(default_factory=list)


class MultiLevelAStar:
    """A* global pathfinder over Open-RMF multi-floor society graph (B1, G, F12)."""

    def __init__(self, rmf_graph: dict[str, Any]):
        self.nodes: dict[str, dict[str, Any]] = {n["id"]: n for n in rmf_graph["nodes"]}
        self.adj: dict[str, list[tuple[str, dict[str, Any]]]] = {nid: [] for nid in self.nodes}
        for e in rmf_graph["edges"]:
            u, v = e["from"], e["to"]
            if u in self.adj and v in self.adj:
                self.adj[u].append((v, e))
                self.adj[v].append((u, e))

    def _dist(self, nid_a: str, nid_b: str) -> float:
        a, b = self.nodes[nid_a]["xyz"], self.nodes[nid_b]["xyz"]
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

    def find_path(self, start_id: str, goal_id: str) -> list[MissionStep]:
        if start_id not in self.nodes or goal_id not in self.nodes:
            return []
        pq: list[tuple[float, str]] = [(0.0, start_id)]
        g_cost: dict[str, float] = {start_id: 0.0}
        came_from: dict[str, tuple[str, dict[str, Any]]] = {}

        while pq:
            _, curr = heapq.heappop(pq)
            if curr == goal_id:
                break
            for nxt, edge in self.adj[curr]:
                step_cost = self._dist(curr, nxt)
                if edge.get("type") == "elevator_shaft":
                    step_cost = 45.0  # reflects ~45s equivalent vertical shaft cost
                cand = g_cost[curr] + step_cost
                if cand < g_cost.get(nxt, float("inf")):
                    g_cost[nxt] = cand
                    came_from[nxt] = (curr, edge)
                    heapq.heappush(pq, (cand + self._dist(nxt, goal_id), nxt))

        if goal_id not in came_from and start_id != goal_id:
            return []

        raw: list[tuple[str, dict[str, Any] | None]] = []
        cur = goal_id
        while cur != start_id:
            prev, edge = came_from[cur]
            raw.append((cur, edge))
            cur = prev
        raw.append((start_id, None))
        raw.reverse()

        steps: list[MissionStep] = []
        for idx, (nid, edge) in enumerate(raw):
            n = self.nodes[nid]
            xyz = n["xyz"]
            is_lift = bool(edge and edge.get("type") == "elevator_shaft")
            ramp_pct = float(edge.get("ramp_pct", 0.0)) if edge else 0.0
            # Exiting service lift onto F12/B1 uses bidirectional reverse (ZERO 180° spin!)
            prev_was_lift = idx > 0 and raw[idx - 1][1] is not None and raw[idx - 1][1].get("type") == "elevator_shaft"
            steps.append(
                MissionStep(
                    node_id=nid,
                    level=n["level"],
                    x=float(xyz[0]),
                    y=float(xyz[1]),
                    z=float(xyz[2]),
                    edge_speed_cap=float(edge.get("speed_cap_mps", 1.2)) if edge else 1.2,
                    is_lift_portal=is_lift,
                    is_ramp=ramp_pct > 0.0,
                    ramp_grade_pct=ramp_pct,
                    bidirectional_reverse=prev_was_lift,
                )
            )
        return steps


class HydBotAutonomyController:
    """Computes safe, jerk-limited (v, omega) commands from PerceptionFrame + MultiLevelAStar plan."""

    def compute_control(
        self,
        st: RobotPhysicsState,
        auto: AutonomyState,
        perc: PerceptionFrame,
        dt: float,
        fire_alarm: bool = False,
        monsoon_wet: bool = False,
    ) -> tuple[float, float, bool]:
        """Returns (cmd_v, cmd_omega, emergency_brake)."""
        # 1. Life-Safety Fire Alarm Override (immediately clear 6.5m fire-tender lane!)
        if fire_alarm:
            auto.mode = "FIRE_HALT"
            return (0.0, 0.0, True)

        if auto.mode in ("IDLE", "CHARGING") or auto.step_idx >= len(auto.plan):
            return (0.0, 0.0, False)

        if auto.glass_clear_s > 0.0:
            auto.glass_clear_s = max(0.0, auto.glass_clear_s - dt)

        # Track HDR survival seamlessly via IMU + Encoder VIO bridge
        if perc.hdr_blind_active and abs(st.v) > 0.1:
            auto.hdr_bridges_survived += 1

        # 2. Automatic Sliding Frameless-Glass Lobby Door Wait (Ultrasonic-Triggered!)
        if auto.glass_wait_s > 0.0:
            auto.glass_wait_s -= dt
            if auto.glass_wait_s <= 0.0:
                auto.glass_clear_s = 9.0  # Sliding lobby door open for safe glide-through
            return (0.0, 0.0, True)

        if perc.ultrasonic_glass_alert and auto.glass_clear_s <= 0.0:
            auto.glass_ultrasonic_stops += 1
            auto.emergency_brakes += 1
            auto.glass_wait_s = 1.6  # Stop safely, ping IoT/motion glass door, wait 1.6s to slide open
            return (0.0, 0.0, True)

        # 3. Lift Boarding / Riding State Machine
        if auto.mode == "RIDING_LIFT":
            auto.timer_s -= dt
            if auto.timer_s <= 0.0:
                target = auto.plan[auto.step_idx]
                st.level = target.level
                st.x, st.y, st.z = target.x, target.y, target.z
                auto.step_idx += 1
                auto.mode = "EXIT_LIFT_REV"
                auto.drive_sign = -1  # Bidirectional glide out — NEVER spin inside lift!
                auto.lift_spins_avoided += 1
            return (0.0, 0.0, False)

        if auto.mode == "HANDOFF":
            auto.timer_s -= dt
            if auto.timer_s <= 0.0:
                auto.mode = "NAVIGATING"
            return (0.0, 0.0, False)

        target = auto.plan[auto.step_idx]

        # Check if next step is a vertical elevator shaft transition
        if target.is_lift_portal and target.level != st.level:
            auto.mode = "RIDING_LIFT"
            auto.timer_s = 18.0  # Realistic Hyderabad 12-floor Service Lift ride + door cycle
            return (0.0, 0.0, False)

        # 4. Waypoint Tracking with Ramp Portal Level Sync & Bidirectional Steering
        dx = target.x - st.x
        dy = target.y - st.y
        dist_to_wp = math.hypot(dx, dy)

        # Mid-ramp portal threshold switches Ground <-> Cellar B1 so 100k <-> 150 lux HDR swing fires in motion!
        if target.is_ramp and target.level != st.level and dist_to_wp < 32.0:
            st.level = target.level
            st.z = target.z * 0.5

        if dist_to_wp < 0.95:
            st.level = target.level
            st.z = target.z
            auto.step_idx += 1
            if auto.mode == "EXIT_LIFT_REV":
                auto.mode = "NAVIGATING"
                auto.drive_sign = 1
            if auto.step_idx >= len(auto.plan):
                auto.mode = "IDLE"
                return (0.0, 0.0, False)
            return (0.0, 0.0, False)

        # Decide forward (+1) vs bidirectional reverse (-1)
        desired_heading = math.atan2(dy, dx)
        if target.bidirectional_reverse or auto.mode == "EXIT_LIFT_REV":
            auto.drive_sign = -1
        else:
            auto.drive_sign = 1

        effective_yaw = st.yaw if auto.drive_sign >= 0 else ((st.yaw + math.pi + math.pi) % (2 * math.pi) - math.pi)
        heading_err = (desired_heading - effective_yaw + math.pi) % (2 * math.pi) - math.pi

        # 5. Speed Governor (Social Etiquette + Speed Breakers + Wet Monsoon + HDR Caution)
        v_cap = target.edge_speed_cap
        if st.level == "F12":
            v_cap = min(v_cap, 0.72)
        if auto.mode == "EXIT_LIFT_REV":
            v_cap = min(v_cap, 0.42)
        if monsoon_wet or perc.puddle_override_active:
            v_cap = min(v_cap, 0.78)
        if perc.speed_breaker_ahead_m is not None and perc.speed_breaker_ahead_m < 4.5:
            # Slow cleanly to 0.55 m/s so hot sambar/curry spill risk stays low!
            v_cap = min(v_cap, 0.55)
        if perc.hdr_blind_active:
            # Cautious VIO-only bridge speed during 1.2s ramp exposure swing
            v_cap = min(v_cap, 0.65)

        # 6. Ultrasonic & Vision Collision Avoidance (Life-Safety Hard Stop)
        effective_obs = perc.nearest_obstacle_m
        effective_ultra = perc.ultrasonic_min_m
        if auto.glass_clear_s > 0.0 and "glass_door" in perc.nearest_obstacle_label:
            # Frameless sliding lobby door is confirmed open
            effective_obs = 99.0
            effective_ultra = 2.5

        if effective_obs < 0.95 or effective_ultra < 0.75:
            auto.emergency_brakes += 1
            auto.blocked_timer_s += dt
            if auto.blocked_timer_s > 12.0 and not perc.in_cellular_dead_zone:
                # Trigger Remote Human-in-the-Loop Teleop Nudge (clean sidestep recovery)
                auto.teleop_rescues += 1
                auto.blocked_timer_s = 0.0
                return (0.35 * auto.drive_sign, 0.45, False)
            return (0.0, 0.0, True)

        auto.blocked_timer_s = max(0.0, auto.blocked_timer_s - dt)

        # Smooth slow-down + local reactive sidestep bias around encroaching obstacles (0.95m..2.8m)
        avoid_omega = 0.0
        if effective_obs < 2.8:
            scale = max(0.25, (effective_obs - 0.95) / 1.85)
            v_cap *= scale
            for det in perc.detected_objects:
                if det["est_dist_m"] < 2.8 and abs(det["lateral_m"]) < 1.2 and det["label"] not in ("speed_breaker", "puddle"):
                    # Steer smoothly away from obstacle side
                    avoid_omega += (-0.42 if det["lateral_m"] >= 0 else 0.42) * (1.0 - det["est_dist_m"] / 2.8)

        # Proportional 4WS zero-scrub angular control + local avoidance bias
        cmd_omega = max(-0.95, min(0.95, 1.8 * heading_err + avoid_omega))
        if abs(heading_err) > 0.85:
            # Pivot cleanly in place using 4WS zero-scrub before accelerating
            cmd_v = 0.0
        else:
            cmd_v = auto.drive_sign * v_cap * max(0.25, math.cos(heading_err))

        return (cmd_v, cmd_omega, False)
