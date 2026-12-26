"""
Unified Multi-Robot Fleet Swarm for DeccanHeights_Sim.

Proves that ONE unified camera-first navigation brain (CameraFirstPerception +
Chaos-Aware MultiLevelAStar + HydBotAutonomyController + Shared Ramp/Corridor
Reservation + 4WS Bidirectional & Min-Max Clearance Reactive Avoidance) drives
4 distinct robot bodies operating simultaneously inside the 1,000+ agent West
Hyderabad society:

  1. delivery  (HydBot-4W,    default 12): 3-bay tower-batched Swiggy/Zomato/Blinkit/Zepto
                                           gate-to-lobby & gate-to-Floor-12 deliveries.
  2. cleaning  (CleanBot-4W,  default  4): 0.75 m brush sweep across podium walkways,
                                           tower lobbies, and Floor 12 corridors.
  3. waste     (WasteBot-HD,  default  4): 80 kg segregated bin hauling in Cellar B1
                                           from tower cores (T1-T8) to OWC/STP Waste Bay.
  4. security  (GuardBot-CAM, default  4): 6.5 m perimeter driveway loop & Cellar B1
                                           aisle patrols with checkpoint logging.

Pure Python 3.12 standard library only (zero numpy/scipy/pyyaml dependencies).
"""

from __future__ import annotations

import copy
import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Any

from sim_core.autonomy import AutonomyState, HydBotAutonomyController, MissionStep, MultiLevelAStar
from sim_core.living_world import DynamicAgent, LivingSocietyWorld
from sim_core.perception import CameraFirstPerception, WorldObject
from sim_core.physics import HydBotPhysicsModel, RobotPhysicsState


@dataclass(frozen=True)
class RobotBodyProfile:
    """Physical chassis & capability specification driven by the unified navigation brain."""

    robot_type: str
    model_name: str
    id_prefix: str
    radius_m: float
    width_m: float
    length_m: float
    height_m: float
    empty_mass_kg: float
    max_payload_kg: float
    battery_wh: float
    max_speed_mps: float
    brush_width_m: float = 0.0
    extra_accessory_w: float = 0.0


ROBOT_PROFILES: dict[str, RobotBodyProfile] = {
    "delivery": RobotBodyProfile(
        robot_type="delivery",
        model_name="HydBot-4W",
        id_prefix="HydBot",
        radius_m=0.33,
        width_m=0.50,
        length_m=0.66,
        height_m=0.95,
        empty_mass_kg=38.0,
        max_payload_kg=25.0,
        battery_wh=1200.0,
        max_speed_mps=1.35,
    ),
    "cleaning": RobotBodyProfile(
        robot_type="cleaning",
        model_name="CleanBot-4W",
        id_prefix="CleanBot",
        radius_m=0.36,
        width_m=0.62,
        length_m=0.74,
        height_m=0.88,
        empty_mass_kg=52.0,
        max_payload_kg=20.0,
        battery_wh=1600.0,
        max_speed_mps=1.15,
        brush_width_m=0.75,
        extra_accessory_w=38.0,
    ),
    "waste": RobotBodyProfile(
        robot_type="waste",
        model_name="WasteBot-HD",
        id_prefix="WasteBot",
        radius_m=0.45,
        width_m=0.78,
        length_m=0.94,
        height_m=1.05,
        empty_mass_kg=85.0,
        max_payload_kg=85.0,
        battery_wh=2400.0,
        max_speed_mps=1.15,
        extra_accessory_w=14.0,
    ),
    "security": RobotBodyProfile(
        robot_type="security",
        model_name="GuardBot-CAM",
        id_prefix="GuardBot",
        radius_m=0.34,
        width_m=0.54,
        length_m=0.68,
        height_m=1.24,
        empty_mass_kg=44.0,
        max_payload_kg=6.0,
        battery_wh=1800.0,
        max_speed_mps=1.40,
        extra_accessory_w=18.0,
    ),
}

DEFAULT_FLEET_COUNTS: dict[str, int] = {
    "delivery": 12,
    "cleaning": 4,
    "waste": 4,
    "security": 4,
}

# Precomputed 12 compass unit vectors for cancellation-free 4WS min-max clearance escape
_ESCAPE_DIRS: tuple[tuple[float, float], ...] = tuple(
    (math.cos(i * math.pi / 6.0), math.sin(i * math.pi / 6.0)) for i in range(12)
)


@dataclass
class FleetOrder:
    order_id: str
    platform: str
    tower_id: str
    target_node: str
    weight_kg: float
    hot_food: bool
    created_s: float
    assigned_s: float | None = None
    delivered_s: float | None = None
    rerouted_to_locker: bool = False


@dataclass
class MultiRobotUnit:
    """Single multi-purpose fleet robot sharing the unified camera-first brain."""

    robot_type: str
    profile: RobotBodyProfile
    physics: RobotPhysicsState
    autonomy: AutonomyState
    current_node: str
    goal_node: str = ""
    # Delivery state
    target_orders: list[FleetOrder] = field(default_factory=list)
    returning_to_hub: bool = False
    orders_delivered: int = 0
    # Cleaning state
    clean_circuit: list[str] = field(default_factory=list)
    clean_idx: int = 0
    area_cleaned_m2: float = 0.0
    # Waste state
    waste_towers: list[str] = field(default_factory=list)
    waste_idx: int = 0
    waste_loaded: bool = False
    waste_bins_hauled: int = 0
    # Security state
    patrol_circuit: list[str] = field(default_factory=list)
    patrol_idx: int = 0
    patrol_checkpoints: int = 0
    # Shared telemetry & safety state
    active_zone_lock: str | None = None
    pre_fire_mode: str | None = None
    in_emergency_brake: bool = False
    in_hdr_or_blackout: bool = False
    blackout_bridge_timer_s: float = 0.0
    near_miss_cooldown_s: float = 0.0
    near_misses_avoided: int = 0
    reroutes_around_chaos: int = 0
    hdr_bridges_survived: int = 0
    dwell_timer_s: float = 0.0
    replan_cooldown_s: float = 0.0


class ZoneReservationManager:
    """Conflict-free reservation controller for steep ramps, service lifts, narrow F12 corridors & OWC dock."""

    def __init__(self) -> None:
        self._locks: dict[str, tuple[str, float]] = {}

    def expire_stale(self, sim_time_s: float) -> None:
        stale = [zid for zid, (_, exp) in self._locks.items() if sim_time_s >= exp]
        for zid in stale:
            del self._locks[zid]

    def try_acquire(self, zone_id: str, robot_id: str, sim_time_s: float, lease_s: float = 42.0) -> bool:
        holder = self._locks.get(zone_id)
        if holder is None or holder[0] == robot_id or sim_time_s >= holder[1]:
            self._locks[zone_id] = (robot_id, sim_time_s + lease_s)
            return True
        return False

    def release(self, zone_id: str, robot_id: str) -> None:
        holder = self._locks.get(zone_id)
        if holder is not None and holder[0] == robot_id:
            del self._locks[zone_id]

    def release_all(self, robot_id: str) -> None:
        owned = [zid for zid, (rid, _) in self._locks.items() if rid == robot_id]
        for zid in owned:
            del self._locks[zid]


class ChaosAwarePlanner:
    """
    Wraps MultiLevelAStar over an internally enriched copy of the Open-RMF graph,
    adding Smart Lockers, podium tent bypasses, tanker fire-lane shoulder,
    50-65m security checkpoints, and Cellar B1 perimeter aisles without mutating
    the caller's graph.
    """

    def __init__(self, society: dict[str, Any], rmf_graph: dict[str, Any]):
        graph = copy.deepcopy(rmf_graph)
        existing_nodes = {n["id"] for n in graph["nodes"]}

        def add_node(nid: str, level: str, xyz: list[float], ntype: str) -> None:
            if nid not in existing_nodes:
                graph["nodes"].append({"id": nid, "level": level, "xyz": xyz, "type": ntype})
                existing_nodes.add(nid)

        existing_edges: set[tuple[str, str]] = {
            (e["from"], e["to"]) for e in graph["edges"]
        } | {(e["to"], e["from"]) for e in graph["edges"]}

        def add_edge(u: str, v: str, width_m: float = 3.2, speed_cap: float = 1.2, **extra: Any) -> None:
            if u in existing_nodes and v in existing_nodes and (u, v) not in existing_edges:
                edge: dict[str, Any] = {"from": u, "to": v, "width_m": width_m, "speed_cap_mps": speed_cap}
                edge.update(extra)
                graph["edges"].append(edge)
                existing_edges.add((u, v))
                existing_edges.add((v, u))

        # 1. Smart lockers + inner-curb perimeter patrol checkpoints + water tanker shoulder bypass (Level G)
        sl = society["gates_and_hubs"]["gate_smart_lockers"]
        add_node("gate_smart_lockers", "G", [float(sl["x"]), float(sl["y"]), 0.0], "smart_locker")
        add_node("main_gate_post", "G", [92.0, 15.8, 0.0], "checkpoint")
        add_node("south_mid_post", "G", [145.0, 15.8, 0.0], "checkpoint")
        add_node("retail_post", "G", [238.0, 15.8, 0.0], "checkpoint")
        add_node("east_south_post", "G", [271.2, 82.0, 0.0], "checkpoint")
        add_node("east_mid_post", "G", [271.2, 138.0, 0.0], "checkpoint")
        add_node("east_north_post", "G", [271.2, 200.0, 0.0], "checkpoint")
        add_node("east_tanker_bypass", "G", [267.2, 120.0, 0.0], "bypass")
        add_node("north_east_post", "G", [210.0, 261.2, 0.0], "checkpoint")
        add_node("north_mid_post", "G", [145.0, 261.2, 0.0], "checkpoint")
        add_node("north_west_post", "G", [80.0, 261.2, 0.0], "checkpoint")
        add_node("west_north_post", "G", [18.8, 200.0, 0.0], "checkpoint")
        add_node("west_mid_post", "G", [18.8, 138.0, 0.0], "checkpoint")
        add_node("west_south_post", "G", [18.8, 80.0, 0.0], "checkpoint")

        # Podium south connectors & festival-tent bypass walkways (outside (145,88) radius 9m)
        add_node("podium_ramp_top", "G", [198.0, 38.0, 0.0], "waypoint")
        add_node("podium_se_walkway", "G", [232.0, 38.0, 0.0], "waypoint")
        add_node("podium_tent_bypass_s", "G", [145.0, 74.5, 0.0], "bypass")
        add_node("podium_tent_bypass_e", "G", [164.0, 88.0, 0.0], "bypass")
        add_node("podium_tent_bypass_w", "G", [126.0, 88.0, 0.0], "bypass")

        # Perimeter patrol & access edges (inner curb shoulder keeps 4.5m+ separation from outer SUV lane!)
        add_edge("service_gate_hub", "gate_smart_lockers", 3.5, 1.05)
        add_edge("service_gate_hub", "south_mid_post", 6.5, 1.35)
        add_edge("south_mid_post", "main_gate_post", 6.5, 1.35)
        add_edge("main_gate_post", "ring_sw", 6.5, 1.35)
        add_edge("service_gate_hub", "retail_post", 6.5, 1.35)
        add_edge("retail_post", "ring_se", 6.5, 1.35)
        add_edge("ring_se", "east_south_post", 6.5, 1.35)
        add_edge("east_south_post", "east_mid_post", 6.5, 1.35)
        add_edge("east_south_post", "east_tanker_bypass", 3.2, 0.95)
        add_edge("east_tanker_bypass", "east_mid_post", 3.2, 0.95)
        add_edge("east_mid_post", "east_north_post", 6.5, 1.35)
        add_edge("east_north_post", "ring_ne", 6.5, 1.35)
        add_edge("ring_ne", "north_east_post", 6.5, 1.35)
        add_edge("north_east_post", "north_mid_post", 6.5, 1.35)
        add_edge("north_mid_post", "north_west_post", 6.5, 1.35)
        add_edge("north_west_post", "ring_nw", 6.5, 1.35)
        add_edge("ring_nw", "west_north_post", 6.5, 1.35)
        add_edge("west_north_post", "west_mid_post", 6.5, 1.35)
        add_edge("west_mid_post", "west_south_post", 6.5, 1.35)
        add_edge("west_south_post", "ring_sw", 6.5, 1.35)

        # Podium walkways & tent bypasses
        add_edge("service_gate_hub", "podium_ramp_top", 2.4, 1.10, ramp_pct=5.0)
        add_edge("charging_garage", "podium_ramp_top", 2.8, 1.10)
        add_edge("gate_supermarket", "podium_se_walkway", 3.0, 1.15)
        add_edge("charging_garage", "podium_se_walkway", 3.0, 1.15)
        add_edge("podium_se_walkway", "podium_ramp_top", 3.0, 1.15)
        add_edge("podium_se_walkway", "T4_lobby_g", 2.8, 1.15)
        add_edge("podium_ramp_top", "T4_lobby_g", 2.8, 1.15)
        add_edge("podium_ramp_top", "T3_lobby_g", 2.8, 1.15)
        add_edge("podium_ramp_top", "podium_tent_bypass_e", 3.0, 1.15)
        add_edge("podium_tent_bypass_s", "T1_lobby_g", 2.4, 1.10)
        add_edge("podium_tent_bypass_s", "T2_lobby_g", 2.4, 1.10)
        add_edge("podium_tent_bypass_s", "T3_lobby_g", 2.4, 1.10)
        add_edge("podium_tent_bypass_s", "T4_lobby_g", 2.4, 1.10)
        add_edge("podium_tent_bypass_s", "podium_tent_bypass_e", 2.6, 1.10)
        add_edge("podium_tent_bypass_s", "podium_tent_bypass_w", 2.6, 1.10)
        add_edge("podium_tent_bypass_e", "T3_lobby_g", 2.4, 1.10)
        add_edge("podium_tent_bypass_e", "T4_lobby_g", 2.4, 1.10)
        add_edge("podium_tent_bypass_e", "podium_north_mid", 3.0, 1.15)
        add_edge("podium_tent_bypass_w", "T1_lobby_g", 2.4, 1.10)
        add_edge("podium_tent_bypass_w", "T2_lobby_g", 2.4, 1.10)
        add_edge("podium_tent_bypass_w", "podium_north_mid", 3.0, 1.15)
        add_edge("podium_tent_bypass_w", "ring_sw", 3.0, 1.10)
        add_edge("T1_lobby_g", "T2_lobby_g", 2.4, 1.10)
        add_edge("T2_lobby_g", "T3_lobby_g", 2.4, 1.10)
        add_edge("T3_lobby_g", "T4_lobby_g", 2.4, 1.10)
        add_edge("T5_lobby_g", "T6_lobby_g", 2.4, 1.10)
        add_edge("T6_lobby_g", "T7_lobby_g", 2.4, 1.10)
        add_edge("T7_lobby_g", "T8_lobby_g", 2.4, 1.10)
        add_edge("T4_lobby_g", "T8_lobby_g", 2.6, 1.15)
        add_edge("T1_lobby_g", "T5_lobby_g", 2.6, 1.15)

        # 2. Cellar B1 perimeter aisles & mid-aisle security patrol checkpoints
        add_node("b1_ne_corner", "B1", [272.0, 218.0, -3.6], "waypoint")
        add_node("b1_se_corner", "B1", [272.0, 58.0, -3.6], "waypoint")
        add_node("b1_sw_corner", "B1", [20.0, 58.0, -3.6], "waypoint")
        add_node("b1_nw_corner", "B1", [20.0, 218.0, -3.6], "waypoint")
        add_node("b1_east_mid", "B1", [210.0, 140.0, -3.6], "checkpoint")
        add_node("b1_west_mid", "B1", [80.0, 140.0, -3.6], "checkpoint")

        add_edge("b1_center_hub", "b1_east_mid", 6.0, 1.25)
        add_edge("b1_east_mid", "b1_aisle_east", 6.0, 1.25)
        add_edge("b1_center_hub", "b1_west_mid", 6.0, 1.25)
        add_edge("b1_west_mid", "b1_aisle_west", 6.0, 1.25)
        add_edge("b1_ne_corner", "b1_owc_waste_bay", 6.0, 1.15)
        add_edge("b1_ne_corner", "b1_aisle_east", 6.0, 1.25)
        add_edge("b1_ne_corner", "b1_aisle_north", 6.0, 1.25)
        add_edge("b1_ne_corner", "T8_lift_b1", 6.0, 1.25)
        add_edge("b1_ne_corner", "T7_lift_b1", 6.0, 1.25)
        add_edge("b1_se_corner", "b1_ramp_east_bottom", 6.0, 1.20)
        add_edge("b1_se_corner", "b1_aisle_east", 6.0, 1.25)
        add_edge("b1_se_corner", "b1_aisle_south", 6.0, 1.25)
        add_edge("b1_se_corner", "T4_lift_b1", 6.0, 1.25)
        add_edge("b1_se_corner", "T3_lift_b1", 6.0, 1.25)
        add_edge("b1_sw_corner", "b1_aisle_west", 6.0, 1.25)
        add_edge("b1_sw_corner", "b1_aisle_south", 6.0, 1.25)
        add_edge("b1_sw_corner", "T1_lift_b1", 6.0, 1.25)
        add_edge("b1_sw_corner", "T2_lift_b1", 6.0, 1.25)
        add_edge("b1_nw_corner", "b1_ramp_west_bottom", 6.0, 1.20)
        add_edge("b1_nw_corner", "b1_aisle_north", 6.0, 1.25)
        add_edge("b1_nw_corner", "T5_lift_b1", 6.0, 1.25)
        add_edge("b1_nw_corner", "T6_lift_b1", 6.0, 1.25)

        # 3. F12 corridor linear connectivity for CleanBot sweeps
        for tw in ("T1", "T5"):
            add_edge(f"{tw}_flat_1201", f"{tw}_flat_1202", 1.25, 0.72)
            add_edge(f"{tw}_flat_1202", f"{tw}_f12_lift", 1.25, 0.72)
            add_edge(f"{tw}_f12_lift", f"{tw}_flat_1203", 1.25, 0.72)
            add_edge(f"{tw}_flat_1203", f"{tw}_flat_1204", 1.25, 0.72)

        self.base_astar = MultiLevelAStar(graph)
        self.nodes = self.base_astar.nodes
        self.adj = self.base_astar.adj

    @staticmethod
    def _seg_hits_circle(ax: float, ay: float, bx: float, by: float, cx: float, cy: float, r: float) -> bool:
        abx, aby = bx - ax, by - ay
        ab_len2 = abx * abx + aby * aby
        if ab_len2 < 1e-6:
            return (ax - cx) ** 2 + (ay - cy) ** 2 <= r * r
        t = max(0.0, min(1.0, ((cx - ax) * abx + (cy - ay) * aby) / ab_len2))
        px = ax + t * abx
        py = ay + t * aby
        return (px - cx) ** 2 + (py - cy) ** 2 <= r * r

    def _edge_blocked(
        self,
        u: str,
        v: str,
        edge: dict[str, Any],
        blocked_zones: list[dict[str, Any]],
        broken_lift_towers: set[str],
        static_hazards: list[dict[str, Any]],
    ) -> bool:
        if edge.get("type") == "elevator_shaft":
            for tw in broken_lift_towers:
                if u.startswith(f"{tw}_") or v.startswith(f"{tw}_"):
                    return True
            return False

        nu, nv = self.nodes[u], self.nodes[v]
        if nu["level"] != nv["level"]:
            return False
        lvl = nu["level"]
        ux, uy = float(nu["xyz"][0]), float(nu["xyz"][1])
        vx, vy = float(nv["xyz"][0]), float(nv["xyz"][1])

        for bz in blocked_zones:
            if bz["level"] == lvl:
                if self._seg_hits_circle(ux, uy, vx, vy, float(bz["x"]), float(bz["y"]), float(bz["radius"]) + 0.8):
                    return True
        for hz in static_hazards:
            if hz["level"] == lvl and hz.get("event") == "WATER_TANKER_FIRE_LANE":
                if self._seg_hits_circle(ux, uy, vx, vy, float(hz["x"]), float(hz["y"]), float(hz["radius"]) + 0.4):
                    return True
        return False

    def nearest_node(self, level: str, x: float, y: float, blocked_zones: list[dict[str, Any]] | None = None) -> str:
        best_id = "service_gate_hub"
        best_d2 = float("inf")
        bzs = blocked_zones or []
        for nid, n in self.nodes.items():
            if n["level"] != level:
                continue
            nx, ny = float(n["xyz"][0]), float(n["xyz"][1])
            blocked = False
            for bz in bzs:
                if bz["level"] == level:
                    r = float(bz["radius"]) + 0.8
                    if (nx - float(bz["x"])) ** 2 + (ny - float(bz["y"])) ** 2 <= r * r:
                        blocked = True
                        break
            if blocked:
                continue
            d2 = (nx - x) ** 2 + (ny - y) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_id = nid
        return best_id

    def find_path(
        self,
        start_id: str,
        goal_id: str,
        blocked_zones: list[dict[str, Any]] | None = None,
        broken_lift_towers: set[str] | None = None,
        static_hazards: list[dict[str, Any]] | None = None,
    ) -> tuple[list[MissionStep], bool]:
        """Compute chaos-aware A* path; returns (steps, rerouted_around_chaos)."""
        if start_id not in self.nodes or goal_id not in self.nodes:
            return ([], False)
        bzs = blocked_zones or []
        blifts = broken_lift_towers or set()
        shz = static_hazards or []

        if not bzs and not blifts and not any(h.get("event") == "WATER_TANKER_FIRE_LANE" for h in shz):
            return (self.base_astar.find_path(start_id, goal_id), False)

        nominal = self.base_astar.find_path(start_id, goal_id)
        nominal_blocked = False
        for i in range(len(nominal) - 1):
            a_st, b_st = nominal[i], nominal[i + 1]
            for nxt, edge in self.adj[a_st.node_id]:
                if nxt == b_st.node_id:
                    if self._edge_blocked(a_st.node_id, b_st.node_id, edge, bzs, blifts, shz):
                        nominal_blocked = True
                    break
            if nominal_blocked:
                break
        if not nominal_blocked and nominal:
            return (nominal, False)

        pq: list[tuple[float, str]] = [(0.0, start_id)]
        g_cost: dict[str, float] = {start_id: 0.0}
        came_from: dict[str, tuple[str, dict[str, Any]]] = {}

        while pq:
            _, curr = heapq.heappop(pq)
            if curr == goal_id:
                break
            for nxt, edge in self.adj[curr]:
                if self._edge_blocked(curr, nxt, edge, bzs, blifts, shz):
                    continue
                step_cost = self.base_astar._dist(curr, nxt)
                if edge.get("type") == "elevator_shaft":
                    step_cost = 45.0
                cand = g_cost[curr] + step_cost
                if cand < g_cost.get(nxt, float("inf")):
                    g_cost[nxt] = cand
                    came_from[nxt] = (curr, edge)
                    heapq.heappush(pq, (cand + self.base_astar._dist(nxt, goal_id), nxt))

        if goal_id not in came_from and start_id != goal_id:
            return ([], True)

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
        return (steps, True)


class UnifiedMultiRobotFleet:
    """
    Unified multi-robot fleet swarm proving ONE camera-first navigation brain drives
    HydBot-4W (delivery), CleanBot-4W (cleaning), WasteBot-HD (waste), and GuardBot-CAM (security).
    """

    PLATFORMS: tuple[str, ...] = ("Swiggy", "Zomato", "Blinkit", "Zepto", "GateSupermarket")

    def __init__(
        self,
        society: dict[str, Any],
        rmf_graph: dict[str, Any],
        counts: dict[str, int] | None = None,
        seed: int = 42,
    ):
        self.society = society
        self.rmf_graph = rmf_graph
        self.seed = seed
        self.rng = random.Random(seed)

        if counts is None:
            resolved_counts = dict(DEFAULT_FLEET_COUNTS)
        else:
            resolved_counts = {k: max(0, int(counts.get(k, 0))) for k in ("delivery", "cleaning", "waste", "security")}
        self.counts: dict[str, int] = resolved_counts

        # ONE Unified Brain shared across all 4 robot body types
        self.planner = ChaosAwarePlanner(society, rmf_graph)
        self.perception = CameraFirstPerception(seed=seed + 101)
        self.controller = HydBotAutonomyController()
        self.reservations = ZoneReservationManager()

        # Per-body physics model instances (same HydBotPhysicsModel dynamics, per-chassis mass)
        self._physics_models: dict[str, HydBotPhysicsModel] = {}
        for rtype, prof in ROBOT_PROFILES.items():
            pm = HydBotPhysicsModel(ambient_temp_c=36.0)
            pm.EMPTY_MASS_KG = prof.empty_mass_kg  # type: ignore[misc]
            self._physics_models[rtype] = pm

        # Precompute static society perception objects partitioned by level
        self._static_objs_by_level: dict[str, list[WorldObject]] = {"G": [], "B1": [], "F12": []}
        self._glass_doors_g: list[tuple[float, float]] = []
        self._build_static_world_objects()

        self.dead_zones: list[dict[str, Any]] = society["basement_b1"]["cellular_dead_zones"]
        kpz = society["podium_amenities"]["kids_play_zone"]
        self._kids_zone = (
            float(kpz["x"]),
            float(kpz["y"]),
            float(kpz["w"]) * 0.5,
            float(kpz["d"]) * 0.5,
            float(kpz["speed_cap_mps"]),
        )

        # Delivery order queue
        self.pending_orders: list[FleetOrder] = []
        self.completed_orders: list[FleetOrder] = []
        self._order_seq: int = 1

        # Fleet units & aggregate metrics
        self.units: list[MultiRobotUnit] = []
        self._active_collision_pairs: set[tuple[str, str]] = set()
        self._total_collisions: int = 0
        self._max_vio_drift_m: float = 0.0
        self._max_spill_risk: float = 0.0
        self._last_sim_time_s: float = 0.0
        self._step_count: int = 0

        self._spawn_fleet()

    def _build_static_world_objects(self) -> None:
        """Build static speed breakers, glass lobby doors, puddles, B1 pillars, and F12 clutter."""
        by_lvl = self._static_objs_by_level
        for sb in self.society["speed_breakers"]:
            by_lvl["G"].append(
                WorldObject(
                    obj_id=sb["id"],
                    label="speed_breaker",
                    semantic_id=4,
                    level="G",
                    x=float(sb["x"]),
                    y=float(sb["y"]),
                    width=6.0,
                    height=0.075,
                    rgb=(250, 204, 21),
                    traversable=True,
                    is_speed_breaker=True,
                )
            )
        for t in self.society["towers"]:
            lx, ly = float(t["lobby_xy"][0]), float(t["lobby_xy"][1])
            gy = ly + (1.1 if float(t["y"]) < 140.0 else -1.1)
            self._glass_doors_g.append((lx, gy))
            by_lvl["G"].append(
                WorldObject(
                    obj_id=f"glass_{t['id']}",
                    label="glass_door",
                    semantic_id=6,
                    level="G",
                    x=lx,
                    y=gy,
                    width=2.2,
                    height=2.4,
                    rgb=(186, 230, 253),
                    traversable=False,
                    is_glass=True,
                )
            )
        for idx, (px, py, lvl) in enumerate(
            ((196.0, 26.0, "G"), (145.0, 102.0, "G"), (145.0, 188.0, "G"), (266.0, 92.0, "B1")),
            start=1,
        ):
            by_lvl[lvl].append(
                WorldObject(
                    obj_id=f"puddle_{idx}",
                    label="puddle",
                    semantic_id=7,
                    level=lvl,
                    x=px,
                    y=py,
                    width=2.8,
                    height=0.02,
                    rgb=(56, 189, 248),
                    traversable=True,
                    is_puddle=True,
                )
            )
        for idx, x in enumerate(range(40, 260, 24), start=1):
            by_lvl["B1"].append(
                WorldObject(
                    obj_id=f"B1-P{idx}",
                    label="pillar",
                    semantic_id=1,
                    level="B1",
                    x=float(x),
                    y=132.0,
                    width=0.75,
                    height=3.4,
                    rgb=(156, 163, 175),
                )
            )
        for idx, (cx, cy, lbl, w, h, rgb) in enumerate(
            (
                (16.4, 0.74, "corridor_clutter", 0.36, 0.95, (120, 53, 15)),
                (20.6, 0.74, "corridor_clutter", 0.36, 0.95, (120, 53, 15)),
                (17.5, -0.74, "plant", 0.34, 0.80, (21, 128, 61)),
                (22.8, -0.74, "plant", 0.34, 0.80, (21, 128, 61)),
            ),
            start=1,
        ):
            by_lvl["F12"].append(
                WorldObject(
                    obj_id=f"f12_clutter_{idx}",
                    label=lbl,
                    semantic_id=11,
                    level="F12",
                    x=cx,
                    y=cy,
                    width=w,
                    height=h,
                    rgb=rgb,
                )
            )

    def _create_order(self, sim_time_s: float, tower_id: str | None = None, direct_f12: bool = False) -> FleetOrder:
        towers = self.society["towers"]
        if tower_id is not None:
            tw = next(t for t in towers if t["id"] == tower_id)
        else:
            pool = [t for t in towers if t["has_detailed_f12"]] if direct_f12 else towers
            tw = self.rng.choice(pool)
        platform = self.rng.choice(self.PLATFORMS)
        hot = platform in ("Swiggy", "Zomato")
        if direct_f12 and tw["has_detailed_f12"]:
            flat_num = self.rng.choice(("1201", "1202", "1203", "1204"))
            target_node = f"{tw['id']}_flat_{flat_num}"
        else:
            target_node = f"{tw['id']}_lobby_g"
        order = FleetOrder(
            order_id=f"ORD-{self._order_seq:04d}",
            platform=platform,
            tower_id=tw["id"],
            target_node=target_node,
            weight_kg=round(self.rng.uniform(1.4, 4.6) if hot else self.rng.uniform(2.5, 9.5), 1),
            hot_food=hot,
            created_s=sim_time_s,
        )
        self._order_seq += 1
        return order

    def _spawn_fleet(self) -> None:
        """Initialize all 4 robot archetypes in well-spaced, conflict-free steady-state slots."""
        nodes = self.planner.nodes

        # 1. Delivery Robots (HydBot-4W, default 12)
        deliv_prof = ROBOT_PROFILES["delivery"]
        deliv_slots: list[tuple[str, str, tuple[float, float], str, bool]] = [
            ("service_gate_hub", "T3_lobby_g", (198.0, 12.2), "T3", False),
            ("charging_garage", "T4_lobby_g", (214.0, 14.0), "T4", False),
            ("gate_supermarket", "T4_lobby_g", (236.0, 26.5), "T4", False),
            ("podium_se_walkway", "T4_lobby_g", (232.0, 40.0), "T4", False),
            ("podium_ramp_top", "T3_lobby_g", (198.0, 42.0), "T3", False),
            ("podium_tent_bypass_e", "T3_lobby_g", (166.0, 84.0), "T3", False),
            ("podium_tent_bypass_s", "T2_lobby_g", (141.0, 74.5), "T2", False),
            ("podium_tent_bypass_w", "T1_lobby_g", (120.0, 84.0), "T1", False),
            ("podium_north_mid", "T6_lobby_g", (142.0, 190.0), "T6", False),
            ("b1_ramp_east_bottom", "T5_flat_1204", (271.5, 78.0), "T5", True),   # Enters B1 -> T5 F12
            ("T5_lift_b1", "T5_flat_1204", (53.0, 218.0), "T5", True),            # Boards T5 lift -> F12 bidirectional glide!
            ("T1_lift_b1", "T1_flat_1204", (53.0, 58.0), "T1", True),             # Tests BROKEN_SERVICE_LIFT_T1 -> Smart Locker!
        ]
        for i in range(self.counts["delivery"]):
            slot = deliv_slots[i % len(deliv_slots)]
            start_node, goal_node, (sx, sy), tw_id, is_f12 = slot
            if i >= len(deliv_slots):
                sx += (i // len(deliv_slots)) * 2.5
                sy -= 2.0
            lvl = nodes[start_node]["level"]
            sz = float(nodes[start_node]["xyz"][2])
            st = RobotPhysicsState(
                robot_id=f"{deliv_prof.id_prefix}-{i+1:02d}",
                x=sx,
                y=sy,
                z=sz,
                level=lvl,
                battery_wh=deliv_prof.battery_wh * (0.80 + 0.16 * ((i % 3) / 2.0)),
                capacity_wh=deliv_prof.battery_wh,
            )
            batch_size = 2 if is_f12 else (3 if i % 2 == 0 else 2)
            batch = [self._create_order(0.0, tower_id=tw_id, direct_f12=is_f12) for _ in range(batch_size)]
            for o in batch:
                o.assigned_s = 0.0
                o.target_node = goal_node
            st.payload_kg = round(min(deliv_prof.max_payload_kg, sum(o.weight_kg for o in batch)), 1)
            plan, _ = self.planner.find_path(start_node, goal_node)
            step_idx = 1 if len(plan) > 1 else 0
            unit = MultiRobotUnit(
                robot_type="delivery",
                profile=deliv_prof,
                physics=st,
                autonomy=AutonomyState(mode="NAVIGATING" if plan else "IDLE", plan=plan, step_idx=step_idx),
                current_node=start_node,
                goal_node=goal_node,
                target_orders=batch,
            )
            self.units.append(unit)

        for _ in range(max(12, self.counts["delivery"] * 2)):
            self.pending_orders.append(self._create_order(0.0, direct_f12=(self.rng.random() < 0.22)))

        # 2. Cleaning Robots (CleanBot-4W, default 4) — Podium walkways, tower lobbies & Floor 12 corridor
        clean_prof = ROBOT_PROFILES["cleaning"]
        clean_circuits: list[tuple[str, list[str], tuple[float, float]]] = [
            ("T1_lobby_g", ["T1_lobby_g", "T2_lobby_g", "podium_south_mid", "T3_lobby_g", "T4_lobby_g", "podium_tent_bypass_s"], (61.0, 74.0)),
            ("T5_lobby_g", ["T5_lobby_g", "T6_lobby_g", "podium_north_mid", "T7_lobby_g", "T8_lobby_g"], (61.0, 202.0)),
            ("podium_north_mid", ["podium_north_mid", "podium_tent_bypass_e", "T4_lobby_g", "T8_lobby_g", "T7_lobby_g"], (152.0, 186.0)),
            ("T1_flat_1201", ["T1_flat_1201", "T1_flat_1202", "T1_f12_lift", "T1_flat_1203", "T1_flat_1204", "T1_flat_1203", "T1_f12_lift", "T1_flat_1202"], (4.0, -0.35)),
        ]
        for i in range(self.counts["cleaning"]):
            start_node, circuit, (sx, sy) = clean_circuits[i % len(clean_circuits)]
            if i >= len(clean_circuits):
                sx += 2.2
            lvl = nodes[start_node]["level"]
            sz = float(nodes[start_node]["xyz"][2])
            st = RobotPhysicsState(
                robot_id=f"{clean_prof.id_prefix}-{i+1:02d}",
                x=sx,
                y=sy,
                z=sz,
                level=lvl,
                payload_kg=14.0,
                battery_wh=clean_prof.battery_wh * 0.88,
                capacity_wh=clean_prof.battery_wh,
            )
            nxt = circuit[1 % len(circuit)]
            plan, _ = self.planner.find_path(start_node, nxt)
            step_idx = 1 if len(plan) > 1 else 0
            self.units.append(
                MultiRobotUnit(
                    robot_type="cleaning",
                    profile=clean_prof,
                    physics=st,
                    autonomy=AutonomyState(mode="NAVIGATING" if plan else "IDLE", plan=plan, step_idx=step_idx),
                    current_node=start_node,
                    goal_node=nxt,
                    clean_circuit=list(circuit),
                    clean_idx=1 % len(circuit),
                )
            )

        # 3. Waste Hauling Robots (WasteBot-HD, default 4) — 80 kg segregated bins in Cellar B1 -> OWC bay
        waste_prof = ROBOT_PROFILES["waste"]
        waste_starts: list[tuple[str, tuple[float, float], list[str]]] = [
            ("b1_ne_corner", (257.0, 226.0), ["T8_lift_b1", "T7_lift_b1", "T6_lift_b1", "T5_lift_b1"]),
            ("T8_lift_b1", (223.0, 218.0), ["T7_lift_b1", "T6_lift_b1", "T8_lift_b1", "T5_lift_b1"]),
            ("b1_aisle_east", (268.0, 178.0), ["T4_lift_b1", "T3_lift_b1", "T2_lift_b1", "T1_lift_b1"]),
            ("T4_lift_b1", (223.0, 58.0), ["T3_lift_b1", "T2_lift_b1", "T1_lift_b1", "T4_lift_b1"]),
        ]
        for i in range(self.counts["waste"]):
            start_node, (sx, sy), tw_seq = waste_starts[i % len(waste_starts)]
            if i >= len(waste_starts):
                sy -= 3.0
            st = RobotPhysicsState(
                robot_id=f"{waste_prof.id_prefix}-{i+1:02d}",
                x=sx,
                y=sy,
                z=-3.6,
                level="B1",
                payload_kg=80.0,
                battery_wh=waste_prof.battery_wh * 0.90,
                capacity_wh=waste_prof.battery_wh,
            )
            plan, _ = self.planner.find_path(start_node, "b1_owc_waste_bay")
            step_idx = 1 if len(plan) > 1 and math.hypot(plan[0].x - sx, plan[0].y - sy) < 12.0 else 0
            self.units.append(
                MultiRobotUnit(
                    robot_type="waste",
                    profile=waste_prof,
                    physics=st,
                    autonomy=AutonomyState(mode="NAVIGATING" if plan else "IDLE", plan=plan, step_idx=step_idx),
                    current_node=start_node,
                    goal_node="b1_owc_waste_bay",
                    waste_towers=list(tw_seq),
                    waste_idx=0,
                    waste_loaded=True,
                )
            )

        # 4. Security Patrol Robots (GuardBot-CAM, default 4) — 6.5m Perimeter Curb Loop & Cellar B1 Aisles
        sec_prof = ROBOT_PROFILES["security"]
        patrol_routes: list[tuple[str, list[str], tuple[float, float]]] = [
            (
                "main_gate_post",
                [
                    "main_gate_post", "south_mid_post", "service_gate_hub", "retail_post",
                    "ring_se", "east_south_post", "east_mid_post", "east_north_post",
                    "ring_ne", "north_east_post", "north_mid_post", "north_west_post",
                    "ring_nw", "west_north_post", "west_mid_post", "west_south_post", "ring_sw",
                ],
                (92.0, 15.8),
            ),
            (
                "ring_ne",
                [
                    "ring_ne", "north_east_post", "north_mid_post", "north_west_post",
                    "ring_nw", "west_north_post", "west_mid_post", "west_south_post",
                    "ring_sw", "main_gate_post", "south_mid_post", "service_gate_hub",
                    "retail_post", "ring_se", "east_south_post", "east_mid_post", "east_north_post",
                ],
                (268.0, 261.2),
            ),
            (
                "b1_center_hub",
                [
                    "b1_center_hub", "b1_east_mid", "b1_aisle_east", "b1_ne_corner",
                    "b1_aisle_north", "b1_nw_corner", "b1_aisle_west", "b1_west_mid",
                    "b1_center_hub", "b1_aisle_south", "b1_se_corner",
                ],
                (145.0, 141.0),
            ),
            (
                "ring_se",
                [
                    "ring_se", "b1_ramp_east_bottom", "b1_aisle_east", "b1_east_mid",
                    "b1_center_hub", "b1_west_mid", "b1_aisle_west", "b1_ramp_west_bottom",
                    "ring_nw", "west_north_post", "west_mid_post", "west_south_post",
                    "ring_sw", "main_gate_post", "south_mid_post", "retail_post",
                ],
                (271.2, 26.0),
            ),
        ]
        for i in range(self.counts["security"]):
            start_node, circuit, (sx, sy) = patrol_routes[i % len(patrol_routes)]
            if i >= len(patrol_routes):
                sx -= 2.5
            lvl = nodes[start_node]["level"]
            sz = float(nodes[start_node]["xyz"][2])
            st = RobotPhysicsState(
                robot_id=f"{sec_prof.id_prefix}-{i+1:02d}",
                x=sx,
                y=sy,
                z=sz,
                level=lvl,
                payload_kg=4.5,
                battery_wh=sec_prof.battery_wh * 0.92,
                capacity_wh=sec_prof.battery_wh,
            )
            nxt = circuit[1 % len(circuit)]
            plan, _ = self.planner.find_path(start_node, nxt)
            step_idx = 1 if len(plan) > 1 else 0
            self.units.append(
                MultiRobotUnit(
                    robot_type="security",
                    profile=sec_prof,
                    physics=st,
                    autonomy=AutonomyState(mode="NAVIGATING" if plan else "IDLE", plan=plan, step_idx=step_idx),
                    current_node=start_node,
                    goal_node=nxt,
                    patrol_circuit=list(circuit),
                    patrol_idx=1 % len(circuit),
                )
            )

    def _plan_for_unit(
        self,
        unit: MultiRobotUnit,
        start_node: str,
        goal_node: str,
        living_world: LivingSocietyWorld,
    ) -> list[MissionStep]:
        plan, rerouted = self.planner.find_path(
            start_node,
            goal_node,
            blocked_zones=living_world.blocked_zones,
            broken_lift_towers=living_world.broken_lift_towers,
            static_hazards=living_world.static_hazards,
        )
        if rerouted:
            unit.reroutes_around_chaos += 1
        return plan

    def _check_midroute_chaos(self, unit: MultiRobotUnit, living_world: LivingSocietyWorld) -> None:
        """Detect active chaos (festival tent, broken T1 lift, water tanker) and dynamically reroute."""
        auto = unit.autonomy
        st = unit.physics
        if auto.mode != "NAVIGATING" or auto.step_idx >= len(auto.plan) or unit.replan_cooldown_s > 0.0:
            return

        # 1. Broken T1 Service Lift -> Smart Locker fallback!
        if unit.robot_type == "delivery" and living_world.broken_lift_towers:
            for step in auto.plan[auto.step_idx:]:
                if step.is_lift_portal:
                    for tw in living_world.broken_lift_towers:
                        if step.node_id.startswith(f"{tw}_") or unit.goal_node.startswith(f"{tw}_"):
                            fallback = "gate_smart_lockers"
                            for o in unit.target_orders:
                                o.target_node = fallback
                                o.rerouted_to_locker = True
                            cur_nid = self.planner.nearest_node(st.level, st.x, st.y, living_world.blocked_zones)
                            plan = self._plan_for_unit(unit, cur_nid, fallback, living_world)
                            unit.reroutes_around_chaos += 1
                            unit.goal_node = fallback
                            auto.plan = plan
                            auto.step_idx = 0
                            unit.replan_cooldown_s = 12.0
                            return

        # 2. Festival Tent Blockage or Water Tanker intersecting remaining steps
        if living_world.blocked_zones or any(h.get("event") == "WATER_TANKER_FIRE_LANE" for h in living_world.static_hazards):
            rem = auto.plan[auto.step_idx:]
            needs_reroute = False
            px, py = st.x, st.y
            for s in rem:
                if s.level != st.level:
                    break
                for bz in living_world.blocked_zones:
                    if bz["level"] == st.level and ChaosAwarePlanner._seg_hits_circle(
                        px, py, s.x, s.y, float(bz["x"]), float(bz["y"]), float(bz["radius"]) + 0.6
                    ):
                        needs_reroute = True
                        break
                if not needs_reroute:
                    for hz in living_world.static_hazards:
                        if hz["level"] == st.level and hz.get("event") == "WATER_TANKER_FIRE_LANE":
                            if ChaosAwarePlanner._seg_hits_circle(
                                px, py, s.x, s.y, float(hz["x"]), float(hz["y"]), float(hz["radius"]) + 0.35
                            ):
                                needs_reroute = True
                                break
                if needs_reroute:
                    break
                px, py = s.x, s.y

            if needs_reroute and unit.goal_node:
                cur_nid = self.planner.nearest_node(st.level, st.x, st.y, living_world.blocked_zones)
                goal_nid = unit.goal_node
                gn = self.planner.nodes.get(goal_nid)
                if gn:
                    for bz in living_world.blocked_zones:
                        if bz["level"] == gn["level"] and math.hypot(gn["xyz"][0] - bz["x"], gn["xyz"][1] - bz["y"]) <= bz["radius"] + 1.0:
                            goal_nid = "podium_tent_bypass_s"
                            unit.goal_node = goal_nid
                            break
                plan = self._plan_for_unit(unit, cur_nid, goal_nid, living_world)
                if plan:
                    auto.plan = plan
                    auto.step_idx = 0
                    unit.replan_cooldown_s = 10.0

    def _required_zone_lock(self, unit: MultiRobotUnit, step: MissionStep | None) -> str | None:
        """Identify shared narrow bottleneck requiring conflict-free reservation."""
        if step is None:
            return None
        st = unit.physics
        nid = step.node_id
        # Steep 10% basement ramps (single-robot safety headway)
        if step.is_ramp:
            if nid in ("b1_ramp_east_bottom", "ring_se") and (st.level != step.level or (st.x > 260.0 and 35.0 <= st.y <= 90.0)):
                return "ramp_east_entry"
            if nid in ("b1_ramp_west_bottom", "ring_nw") and (st.level != step.level or (st.x < 30.0 and 188.0 <= st.y <= 240.0)):
                return "ramp_west_exit"
        # Service lifts & narrow 1.80m Floor 12 corridor landing share one tower vertical mutex
        if step.is_lift_portal or step.level == "F12" or st.level == "F12":
            if nid.startswith("T1_") or (st.level == "F12" and self._unit_f12_tower(unit) == "T1"):
                return "vertical_lift_f12_T1"
            if nid.startswith("T5_") or (st.level == "F12" and self._unit_f12_tower(unit) == "T5"):
                return "vertical_lift_f12_T5"
        # OWC/STP unloading dock — held ONLY while actively docking/unloading
        if unit.robot_type == "waste" and (unit.waste_loaded or unit.dwell_timer_s > 0.0):
            if nid == "b1_owc_waste_bay" and math.hypot(st.x - 266.0, st.y - 252.0) < 5.0:
                return "b1_owc_waste_bay"
        return None

    def _dispatch_missions(self, dt: float, sim_time_s: float, living_world: LivingSocietyWorld) -> None:
        """Dispatch & advance role-specific tasks across delivery, cleaning, waste & security."""
        if self.counts["delivery"] > 0 and self.rng.random() < (90.0 / 3600.0) * dt:
            self.pending_orders.append(self._create_order(sim_time_s, direct_f12=(self.rng.random() < 0.22)))

        for unit in self.units:
            auto = unit.autonomy
            st = unit.physics

            if unit.dwell_timer_s > 0.0:
                unit.dwell_timer_s = max(0.0, unit.dwell_timer_s - dt)
                continue

            if auto.mode == "CHARGING":
                st.battery_wh = min(st.capacity_wh, st.battery_wh + 650.0 * (dt / 3600.0))
                if st.soc_pct >= 85.0:
                    auto.mode = "IDLE"
                continue

            if auto.mode != "IDLE":
                continue

            if unit.goal_node:
                unit.current_node = unit.goal_node

            if unit.robot_type == "delivery":
                if unit.target_orders:
                    for o in unit.target_orders:
                        o.delivered_s = sim_time_s
                        self.completed_orders.append(o)
                        unit.orders_delivered += 1
                    unit.target_orders.clear()
                    st.payload_kg = 0.0
                    unit.returning_to_hub = True
                    ret_goal = "charging_garage" if st.soc_pct <= 22.0 else "service_gate_hub"
                    unit.goal_node = ret_goal
                    plan = self._plan_for_unit(unit, unit.current_node, ret_goal, living_world)
                    auto.plan = plan
                    auto.step_idx = 1 if len(plan) > 1 else 0
                    auto.mode = "NAVIGATING" if plan else "IDLE"
                    unit.dwell_timer_s = 1.8
                    continue

                if unit.returning_to_hub:
                    unit.returning_to_hub = False
                    if st.soc_pct <= 22.0:
                        auto.mode = "CHARGING"
                        continue

                if not self.pending_orders:
                    self.pending_orders.append(self._create_order(sim_time_s, direct_f12=(self.rng.random() < 0.20)))
                lead = self.pending_orders.pop(0)
                batch = [lead]
                w_sum = lead.weight_kg
                rem: list[FleetOrder] = []
                for o in self.pending_orders:
                    if len(batch) < 3 and o.tower_id == lead.tower_id and (w_sum + o.weight_kg) <= unit.profile.max_payload_kg:
                        batch.append(o)
                        w_sum += o.weight_kg
                    else:
                        rem.append(o)
                self.pending_orders = rem

                goal = lead.target_node
                if lead.tower_id in living_world.broken_lift_towers and "_flat_" in goal:
                    goal = "gate_smart_lockers"
                    unit.reroutes_around_chaos += 1
                    for o in batch:
                        o.target_node = goal
                        o.rerouted_to_locker = True

                for o in batch:
                    o.assigned_s = sim_time_s
                unit.target_orders = batch
                st.payload_kg = round(w_sum, 1)
                unit.goal_node = goal
                plan = self._plan_for_unit(unit, unit.current_node, goal, living_world)
                auto.plan = plan
                auto.step_idx = 1 if len(plan) > 1 else 0
                auto.mode = "NAVIGATING" if plan else "IDLE"

            elif unit.robot_type == "cleaning":
                if unit.clean_circuit:
                    unit.clean_idx = (unit.clean_idx + 1) % len(unit.clean_circuit)
                    nxt = unit.clean_circuit[unit.clean_idx]
                    unit.goal_node = nxt
                    plan = self._plan_for_unit(unit, unit.current_node, nxt, living_world)
                    auto.plan = plan
                    auto.step_idx = 1 if len(plan) > 1 else 0
                    auto.mode = "NAVIGATING" if plan else "IDLE"

            elif unit.robot_type == "waste":
                if unit.waste_loaded:
                    unit.waste_bins_hauled += 1
                    unit.waste_loaded = False
                    st.payload_kg = 0.0
                    unit.dwell_timer_s = 2.0
                    self.reservations.release("b1_owc_waste_bay", st.robot_id)
                    if unit.active_zone_lock == "b1_owc_waste_bay":
                        unit.active_zone_lock = None
                    nxt_tower = unit.waste_towers[unit.waste_idx % len(unit.waste_towers)]
                    unit.waste_idx = (unit.waste_idx + 1) % len(unit.waste_towers)
                    unit.goal_node = nxt_tower
                    plan = self._plan_for_unit(unit, unit.current_node, nxt_tower, living_world)
                    auto.plan = plan
                    auto.step_idx = 1 if len(plan) > 1 else 0
                    auto.mode = "NAVIGATING" if plan else "IDLE"
                else:
                    unit.waste_loaded = True
                    st.payload_kg = 80.0
                    unit.dwell_timer_s = 2.0
                    unit.goal_node = "b1_owc_waste_bay"
                    plan = self._plan_for_unit(unit, unit.current_node, "b1_owc_waste_bay", living_world)
                    auto.plan = plan
                    auto.step_idx = 1 if len(plan) > 1 else 0
                    auto.mode = "NAVIGATING" if plan else "IDLE"

            elif unit.robot_type == "security":
                unit.patrol_checkpoints += 1
                if unit.patrol_circuit:
                    unit.patrol_idx = (unit.patrol_idx + 1) % len(unit.patrol_circuit)
                    nxt = unit.patrol_circuit[unit.patrol_idx]
                    unit.goal_node = nxt
                    plan = self._plan_for_unit(unit, unit.current_node, nxt, living_world)
                    auto.plan = plan
                    auto.step_idx = 1 if len(plan) > 1 else 0
                    auto.mode = "NAVIGATING" if plan else "IDLE"

    @staticmethod
    def _unit_f12_tower(unit: MultiRobotUnit) -> str:
        """Identify which tower's Floor 12 corridor ('T1' or 'T5') a robot occupies."""
        for nid in (unit.goal_node, unit.current_node):
            if nid.startswith("T1_"):
                return "T1"
            if nid.startswith("T5_"):
                return "T5"
        if unit.autonomy.plan:
            nid = unit.autonomy.plan[min(unit.autonomy.step_idx, len(unit.autonomy.plan) - 1)].node_id
            if nid.startswith("T1_"):
                return "T1"
            if nid.startswith("T5_"):
                return "T5"
        return "T5"

    def _compute_reactive_avoidance(
        self,
        unit: MultiRobotUnit,
        cmd_v: float,
        cmd_omega: float,
        e_brake: bool,
        nearby_agents: list[DynamicAgent],
        other_robots: list[MultiRobotUnit],
        static_hazards: list[dict[str, Any]],
        dt: float,
    ) -> tuple[float, float, bool, float, float, float]:
        """
        Unified Velocity-Obstacle + CPA-Ray 12-Direction 4WS Reactive Shield.
        Returns (safe_v, safe_omega, triggered_brake, crab_dx, crab_dy, min_edge_gap).
        """
        st = unit.physics
        r_rob = unit.profile.radius_m
        max_spd = unit.profile.max_speed_mps
        active_yaw = st.yaw if unit.autonomy.drive_sign >= 0 else ((st.yaw + math.pi + math.pi) % (2 * math.pi) - math.pi)
        cos_y = math.cos(active_yaw)
        sin_y = math.sin(active_yaw)
        my_f12_tower = self._unit_f12_tower(unit) if st.level == "F12" else ""

        # Gather all threats within tactical bubble: (ox, oy, ovx, ovy, orad, is_fast)
        threats: list[tuple[float, float, float, float, float, bool]] = []
        for a in nearby_agents:
            is_fast = a.kind in ("suv", "scooter") or a.reversing or (a.vx * a.vx + a.vy * a.vy > 2.25)
            threats.append((a.x, a.y, a.vx, a.vy, a.radius, is_fast))
        for other in other_robots:
            ost = other.physics
            if ost.robot_id == st.robot_id or ost.level != st.level or other.autonomy.mode == "RIDING_LIFT":
                continue
            if st.level == "F12" and self._unit_f12_tower(other) != my_f12_tower:
                continue
            if abs(ost.x - st.x) < 4.5 and abs(ost.y - st.y) < 4.5:
                threats.append(
                    (ost.x, ost.y, math.cos(ost.yaw) * ost.v, math.sin(ost.yaw) * ost.v, other.profile.radius_m, False)
                )
        for hz in static_hazards:
            if hz["level"] == st.level:
                hx, hy = float(hz["x"]), float(hz["y"])
                if abs(hx - st.x) < 12.0 and abs(hy - st.y) < 12.0:
                    threats.append((hx, hy, 0.0, 0.0, float(hz["radius"]), False))

        if not threats:
            return (cmd_v, cmd_omega, e_brake, 0.0, 0.0, 99.0)

        # Dedicated F12 1.80m Narrow-Corridor Min-Max Lateral Lane Yield!
        if st.level == "F12":
            min_edge = 99.0
            near_miss = False
            triggered_brake = e_brake
            v_scale = 1.0
            for ox, oy, ovx, ovy, orad, _ in threats:
                edge = math.hypot(ox - st.x, oy - st.y) - (r_rob + orad)
                if edge < min_edge:
                    min_edge = edge
                if abs(ox - st.x) < 3.6 and edge < 1.2:
                    near_miss = True
                if abs(ox - st.x) < 1.6 and abs(oy - st.y) < (r_rob + orad + 0.08):
                    v_scale = min(v_scale, 0.25)

            pred_x = st.x + math.cos(st.yaw) * (st.v * 0.5 + cmd_v * v_scale * 0.5) * dt
            step_r = max_spd * dt

            def eval_f12(cx: float, cy: float) -> float:
                worst = 99.0
                for ox, oy, ovx, ovy, orad, _ in threats:
                    ms = r_rob + orad
                    e0 = math.hypot(cx - ox, cy - oy) - ms
                    e1 = math.hypot(cx - (ox + ovx * dt), cy - oy) - ms
                    e2 = math.hypot(cx - (ox + ovx * (2.0 * dt)), cy - oy) - ms
                    em = min(e0, e1, e2)
                    if em < worst:
                        worst = em
                return worst

            best_score = eval_f12(pred_x, st.y)
            best_dx = 0.0
            best_dy = 0.0
            for cand_y in (-0.46, -0.32, -0.16, 0.0, 0.16, 0.32, 0.46):
                dy_c = max(-step_r, min(step_r, cand_y - st.y))
                cy_c = max(-0.46, min(0.46, st.y + dy_c))
                sc = eval_f12(pred_x, cy_c)
                if sc > best_score + 1e-4:
                    best_score = sc
                    best_dx = 0.0
                    best_dy = cy_c - st.y
            if best_score < 0.18:
                triggered_brake = True
                for dx_c in (-step_r, step_r):
                    for cand_y in (-0.46, 0.0, 0.46):
                        dy_c = max(-step_r, min(step_r, cand_y - st.y))
                        cy_c = max(-0.46, min(0.46, st.y + dy_c))
                        sc = eval_f12(st.x + dx_c, cy_c)
                        if sc > best_score:
                            best_score = sc
                            best_dx = dx_c
                            best_dy = cy_c - st.y

            if near_miss and unit.near_miss_cooldown_s <= 0.0:
                unit.near_misses_avoided += 1
                unit.near_miss_cooldown_s = 2.0
            safe_v = 0.0 if triggered_brake else cmd_v * v_scale
            return (safe_v, cmd_omega, triggered_brake, best_dx, best_dy, min_edge)

        # Level G & Cellar B1: Velocity-Obstacle Speed Modulation + CPA-Ray 12-Dir Min-Max 4WS Escape
        v_scale = 1.0
        avoid_omega = 0.0
        triggered_brake = e_brake
        near_miss = False
        need_escape = False
        min_edge_now = 99.0

        rob_vx = math.cos(st.yaw) * cmd_v
        rob_vy = math.sin(st.yaw) * cmd_v

        for ox, oy, ovx, ovy, orad, is_fast in threats:
            dx = ox - st.x
            dy = oy - st.y
            dist = math.hypot(dx, dy)
            min_sep = r_rob + orad
            edge_gap = dist - min_sep
            if edge_gap < min_edge_now:
                min_edge_now = edge_gap
            if edge_gap > 4.2:
                continue

            fwd = dx * cos_y + dy * sin_y
            lat = -dx * sin_y + dy * cos_y
            v2 = ovx * ovx + ovy * ovy
            if v2 > 0.04:
                t_cpa = max(0.0, min(2.0, ((st.x - ox) * ovx + (st.y - oy) * ovy) / v2))
                cpa_edge = math.hypot(st.x - (ox + ovx * t_cpa), st.y - (oy + ovy * t_cpa)) - min_sep
            else:
                cpa_edge = edge_gap
            nx_edge = math.hypot((ox + ovx * dt) - st.x, (oy + ovy * dt) - st.y) - min_sep
            worst_edge = min(edge_gap, cpa_edge, nx_edge)
            closing = (dx * (rob_vx - ovx) + dy * (rob_vy - ovy)) / max(dist, 1e-3)

            brake_thresh = 1.85 if is_fast else 0.95
            slow_thresh = 3.60 if is_fast else 2.50
            escape_thresh = 3.10 if is_fast else 1.35

            if fwd > -0.25 and abs(lat) < (min_sep + (1.60 if is_fast else 0.95)):
                if worst_edge < slow_thresh:
                    ratio = max(0.0, (worst_edge - brake_thresh) / max(0.3, slow_thresh - brake_thresh))
                    v_scale = min(v_scale, ratio)
                    steer_sign = -1.0 if lat >= 0.0 else 1.0
                    avoid_omega += steer_sign * (0.50 * (1.0 - ratio) + 0.10)
                if worst_edge < brake_thresh and (fwd > 0.0 or closing > 0.15):
                    triggered_brake = True
                    near_miss = True

            if worst_edge < escape_thresh:
                need_escape = True
                near_miss = True
                if edge_gap < (1.25 if is_fast else 0.55):
                    triggered_brake = True

        if triggered_brake:
            safe_v = 0.0
            safe_omega = max(-0.60, min(0.60, avoid_omega))
        else:
            safe_v = max(-max_spd, min(max_spd, cmd_v * v_scale))
            w_cap = 0.58 if abs(safe_v) > 0.75 else 0.90
            safe_omega = max(-w_cap, min(w_cap, cmd_omega + avoid_omega))

        crab_dx = 0.0
        crab_dy = 0.0
        if need_escape:
            desired_a = (safe_v - st.v) / max(dt, 1e-3)
            pred_a = max(st.accel - 1.6 * dt, min(st.accel + 1.6 * dt, max(-2.4, min(0.9, desired_a))))
            pred_v = st.v + pred_a * dt
            base_x = st.x + math.cos(st.yaw) * pred_v * dt
            base_y = st.y + math.sin(st.yaw) * pred_v * dt
            step_r = max_spd * dt

            def eval_clearance(cx: float, cy: float) -> float:
                worst = 99.0
                for ox, oy, ovx, ovy, orad, is_fast in threats:
                    ms = r_rob + orad
                    e0 = math.hypot(cx - ox, cy - oy) - ms
                    e1 = math.hypot(cx - (ox + ovx * dt), cy - (oy + ovy * dt)) - ms
                    e_raw = e0 if e0 < e1 else e1
                    v2 = ovx * ovx + ovy * ovy
                    if v2 > 0.04:
                        # Closest Point of Approach along the threat's velocity ray -> naturally steps PERPENDICULAR out of oncoming lanes!
                        horizon = 2.0 if is_fast else 1.2
                        t_cpa = max(0.0, min(horizon, ((cx - ox) * ovx + (cy - oy) * ovy) / v2))
                        e_cpa = math.hypot(cx - (ox + ovx * t_cpa), cy - (oy + ovy * t_cpa)) - ms
                        soft_bias = 0.25 if (is_fast and e_raw > 0.20) else 0.0
                        em = e_raw if e_raw < (e_cpa - soft_bias) else (e_cpa - soft_bias)
                    else:
                        em = e_raw
                    if em < worst:
                        worst = em
                return worst

            best_score = eval_clearance(base_x, base_y)
            best_dx = 0.0
            best_dy = 0.0
            for ux, uy in _ESCAPE_DIRS:
                cand_dx = ux * step_r
                cand_dy = uy * step_r
                sc = eval_clearance(base_x + cand_dx, base_y + cand_dy)
                if sc > best_score:
                    best_score = sc
                    best_dx = cand_dx
                    best_dy = cand_dy
            # If coasting velocity or blind oncoming actor still threatens (< 0.25m), cancel coasting & engage burst 4WS yield
            if best_score < 0.25:
                cancel_x = math.cos(st.yaw) * pred_v * dt
                cancel_y = math.sin(st.yaw) * pred_v * dt
                for mult in (1.0, 1.75):
                    sr = step_r * mult
                    for ux, uy in _ESCAPE_DIRS:
                        cand_dx = ux * sr - cancel_x
                        cand_dy = uy * sr - cancel_y
                        sc = eval_clearance(base_x + cand_dx, base_y + cand_dy)
                        if sc > best_score:
                            best_score = sc
                            best_dx = cand_dx
                            best_dy = cand_dy
                    if best_score >= 0.25:
                        break
            crab_dx = best_dx
            crab_dy = best_dy

        if near_miss and unit.near_miss_cooldown_s <= 0.0:
            unit.near_misses_avoided += 1
            unit.near_miss_cooldown_s = 2.0

        return (safe_v, safe_omega, triggered_brake, crab_dx, crab_dy, min_edge_now)

    def _audit_collisions(self, living_world: LivingSocietyWorld) -> None:
        """Honest post-step physical overlap audit across robot-vs-agent and robot-vs-robot pairs."""
        current_pairs: set[tuple[str, str]] = set()
        for idx, u in enumerate(self.units):
            if u.autonomy.mode == "RIDING_LIFT":
                # Inside enclosed vertical elevator cabin, separated from corridor traffic
                continue
            st = u.physics
            r_u = u.profile.radius_m
            u_f12_tw = self._unit_f12_tower(u) if st.level == "F12" else ""
            for a in living_world.query_nearby(st.level, st.x, st.y, r_u + 1.5):
                d = math.hypot(st.x - a.x, st.y - a.y)
                if d < (r_u + a.radius) * 0.96:
                    pair = (st.robot_id, a.agent_id)
                    current_pairs.add(pair)
                    if pair not in self._active_collision_pairs:
                        self._total_collisions += 1
                        u.autonomy.collisions += 1
            for j in range(idx + 1, len(self.units)):
                v = self.units[j]
                if v.autonomy.mode == "RIDING_LIFT":
                    continue
                vst = v.physics
                if vst.level != st.level:
                    continue
                if st.level == "F12" and self._unit_f12_tower(v) != u_f12_tw:
                    continue
                d = math.hypot(st.x - vst.x, st.y - vst.y)
                if d < (r_u + v.profile.radius_m) * 0.96:
                    pair = (st.robot_id, vst.robot_id)
                    current_pairs.add(pair)
                    if pair not in self._active_collision_pairs:
                        self._total_collisions += 1
                        u.autonomy.collisions += 1
                        v.autonomy.collisions += 1

        self._active_collision_pairs = current_pairs

    def _ensure_initial_clearance(self, living_world: LivingSocietyWorld) -> None:
        """Ensure initial t=0 robot placement does not coincide with a randomly spawned living actor."""
        for unit in self.units:
            st = unit.physics
            r_u = unit.profile.radius_m
            nearby = living_world.query_nearby(st.level, st.x, st.y, 2.5)
            if not nearby:
                continue
            blocked = any(math.hypot(st.x - a.x, st.y - a.y) < r_u + a.radius + 0.35 for a in nearby)
            if not blocked:
                continue
            best_x, best_y = st.x, st.y
            best_min = -99.0
            for dist_try in (0.6, 1.2, 1.8):
                for ux, uy in _ESCAPE_DIRS:
                    cx = st.x + ux * dist_try
                    cy = st.y + uy * dist_try
                    if st.level == "F12":
                        cy = max(-0.46, min(0.46, cy))
                    mn = min(math.hypot(cx - a.x, cy - a.y) - (r_u + a.radius) for a in nearby)
                    if mn > best_min:
                        best_min = mn
                        best_x, best_y = cx, cy
                if best_min >= 0.45:
                    break
            st.x, st.y = best_x, best_y

    def step(
        self,
        dt: float,
        sim_time_s: float,
        living_world: LivingSocietyWorld,
        lighting: dict[str, Any] | str,
        monsoon: bool,
        fire_alarm: bool = False,
    ) -> dict[str, Any]:
        """Advance all 4 robot archetypes by `dt` seconds using ONE unified camera-first brain."""
        if self._step_count == 0:
            self._ensure_initial_clearance(living_world)
        self._step_count += 1
        self._last_sim_time_s = sim_time_s
        if isinstance(lighting, str):
            lighting_key = lighting
            lighting_preset = self.society["lighting_presets"].get(
                lighting, self.society["lighting_presets"]["hyderabad_noon"]
            )
        else:
            lighting_preset = lighting
            lighting_key = "night_patrol" if lighting_preset.get("robot_led_on") else "custom"

        effective_fire = bool(fire_alarm or living_world.fire_drill_active)
        self.reservations.expire_stale(sim_time_s)
        self._dispatch_missions(dt, sim_time_s, living_world)

        chaos_objs_by_lvl: dict[str, list[WorldObject]] = {"G": [], "B1": [], "F12": []}
        for wobj in living_world.get_static_hazard_objects():
            chaos_objs_by_lvl[wobj.level].append(wobj)

        kpz_x, kpz_y, kpz_hw, kpz_hd, kpz_cap = self._kids_zone

        for unit in self.units:
            st = unit.physics
            auto = unit.autonomy
            prof = unit.profile

            if unit.near_miss_cooldown_s > 0.0:
                unit.near_miss_cooldown_s = max(0.0, unit.near_miss_cooldown_s - dt)
            if unit.replan_cooldown_s > 0.0:
                unit.replan_cooldown_s = max(0.0, unit.replan_cooldown_s - dt)

            # Seamless False Fire Alarm Drill enter & post-drill recovery
            if effective_fire:
                if auto.mode != "FIRE_HALT":
                    unit.pre_fire_mode = auto.mode
            elif auto.mode == "FIRE_HALT":
                auto.mode = unit.pre_fire_mode or ("NAVIGATING" if auto.step_idx < len(auto.plan) else "IDLE")
                unit.pre_fire_mode = None

            self._check_midroute_chaos(unit, living_world)

            # 1. O(k) SpatialHashGrid tactical query (6.0 m bubble for fast SUVs/scooters)
            nearby_agents = living_world.query_nearby(st.level, st.x, st.y, 6.0)

            local_objs: list[WorldObject] = []
            for sobj in self._static_objs_by_level[st.level]:
                if abs(sobj.x - st.x) <= 14.0 and abs(sobj.y - st.y) <= 14.0:
                    local_objs.append(sobj)
            for cobj in chaos_objs_by_lvl[st.level]:
                if abs(cobj.x - st.x) <= 16.0 and abs(cobj.y - st.y) <= 16.0:
                    local_objs.append(cobj)
            for a in nearby_agents:
                local_objs.append(a.to_world_object())

            # 2. Unified Camera-First Perception + VIO + Ultrasonic Sensor Tick
            perc = self.perception.sense(
                st,
                local_objs,
                lighting_preset,
                self.dead_zones,
                dt,
                drive_sign=auto.drive_sign,
            )

            # DG Power Cut B1 Blackout (150 lux -> 2 lux) -> high-beam LEDs + VIO blackout bridge
            b1_blackout_now = st.level == "B1" and living_world.b1_blackout_active
            if b1_blackout_now:
                perc.ambient_lux = living_world.b1_ambient_lux
                if unit.blackout_bridge_timer_s <= 0.0 and not unit.in_hdr_or_blackout:
                    unit.blackout_bridge_timer_s = 1.6
                if unit.blackout_bridge_timer_s > 0.0:
                    unit.blackout_bridge_timer_s = max(0.0, unit.blackout_bridge_timer_s - dt)
                    perc.hdr_blind_active = True
                    perc.vio_drift_m = min(0.16, max(perc.vio_drift_m, 0.045 + abs(st.v) * 0.025))
            else:
                unit.blackout_bridge_timer_s = 0.0

            if living_world.cellular_glitch_active:
                perc.in_cellular_dead_zone = True

            if perc.hdr_blind_active:
                if not unit.in_hdr_or_blackout:
                    unit.in_hdr_or_blackout = True
                    unit.hdr_bridges_survived += 1
            else:
                unit.in_hdr_or_blackout = False

            # 3. Conflict-Free Ramp / Lift / Corridor Reservation
            cur_step = auto.plan[auto.step_idx] if auto.step_idx < len(auto.plan) else None
            req_lock = self._required_zone_lock(unit, cur_step) if auto.mode in ("NAVIGATING", "RIDING_LIFT", "EXIT_LIFT_REV") else None
            if unit.active_zone_lock is not None and unit.active_zone_lock != req_lock:
                self.reservations.release(unit.active_zone_lock, st.robot_id)
                unit.active_zone_lock = None

            waiting_for_zone = False
            if req_lock is not None:
                if self.reservations.try_acquire(req_lock, st.robot_id, sim_time_s):
                    unit.active_zone_lock = req_lock
                else:
                    waiting_for_zone = True

            # 4. Unified Autonomy Controller (exact same brain across all 4 robot bodies!)
            prev_step_idx = auto.step_idx
            if waiting_for_zone or unit.dwell_timer_s > 0.0:
                cmd_v, cmd_omega, e_brake = 0.0, 0.0, False
            else:
                prev_eb = auto.emergency_brakes
                cmd_v, cmd_omega, e_brake = self.controller.compute_control(
                    st, auto, perc, dt, fire_alarm=effective_fire, monsoon_wet=monsoon
                )
                if auto.emergency_brakes > prev_eb and unit.in_emergency_brake:
                    auto.emergency_brakes = prev_eb

            # Per-body speed envelope + Kids Zone + Wet Lobby Mop + Glass Lobby Door pre-slow (zero curry spill!)
            surf_mu = living_world.get_surface_friction(st.level, st.x, st.y)
            v_limit = prof.max_speed_mps
            if st.level == "G":
                if abs(st.x - kpz_x) <= kpz_hw and abs(st.y - kpz_y) <= kpz_hd:
                    v_limit = min(v_limit, kpz_cap)
                for gx, gy in self._glass_doors_g:
                    if abs(st.x - gx) < 3.6 and abs(st.y - gy) < 3.6:
                        v_limit = min(v_limit, 0.45)
                        break
            if surf_mu <= 0.20:
                v_limit = min(v_limit, 0.55)
            cmd_v = max(-v_limit, min(v_limit, cmd_v))
            if abs(cmd_v) > 0.75:
                cmd_omega = max(-0.62, min(0.62, cmd_omega))

            # 5. Unified Dynamic Reactive Braking & 12-Dir 4WS Sidestep Avoidance Shield
            # Active even during FIRE_HALT (with mission cmd_v=0) so halted robots yield to evacuating humans/vehicles!
            min_edge = 99.0
            if auto.mode not in ("RIDING_LIFT", "CHARGING"):
                cmd_v, cmd_omega, e_brake, crab_dx, crab_dy, min_edge = self._compute_reactive_avoidance(
                    unit, cmd_v, cmd_omega, e_brake, nearby_agents, self.units, living_world.static_hazards, dt
                )
                if effective_fire:
                    cmd_v = 0.0
                    e_brake = True
            else:
                crab_dx, crab_dy = 0.0, 0.0

            if e_brake:
                if not unit.in_emergency_brake:
                    unit.in_emergency_brake = True
                    auto.emergency_brakes += 1
            else:
                unit.in_emergency_brake = False

            # Use smooth jerk-limited braking for preventive stops; bypass jerk cap only on imminent contact!
            phys_e_brake = bool(e_brake and min_edge < 0.35 and abs(st.v) > 0.85)

            # 6. Chassis Physics & Power Integration (reusing HydBotPhysicsModel!)
            ramp_pct = cur_step.ramp_grade_pct if (cur_step and cur_step.is_ramp) else 0.0
            over_sb = perc.speed_breaker_ahead_m is not None and perc.speed_breaker_ahead_m < 0.7
            led_on = st.level == "B1" or lighting_key == "night_patrol" or b1_blackout_now

            prev_dist = st.distance_traveled_m
            self._physics_models[unit.robot_type].step(
                st,
                cmd_v,
                cmd_omega,
                dt,
                surface_friction=surf_mu,
                ramp_grade_pct=ramp_pct,
                over_speed_breaker=over_sb,
                led_on=led_on,
                emergency_brake=phys_e_brake,
            )

            # Apply physically bounded 4WS parallel crab sidestep if reactive shield engaged
            if abs(crab_dx) > 1e-4 or abs(crab_dy) > 1e-4:
                st.x += crab_dx
                st.y += crab_dy
                crab_dist = math.hypot(crab_dx, crab_dy)
                st.distance_traveled_m += crab_dist
                crab_ang = math.atan2(crab_dy, crab_dx) - st.yaw
                st.wheels.steer_fl = crab_ang
                st.wheels.steer_fr = crab_ang
                st.wheels.steer_rl = crab_ang
                st.wheels.steer_rr = crab_ang

            # Clamp cleanly to floor envelope
            if st.level == "F12":
                st.x = max(1.5, min(26.5, st.x))
                st.y = max(-0.46, min(0.46, st.y))
            elif st.level == "B1":
                st.x = max(13.0, min(277.0, st.x))
                st.y = max(23.0, min(257.0, st.y))
            else:
                st.x = max(8.0, min(282.0, st.x))
                st.y = max(7.0, min(273.0, st.y))

            # Realistic social arrival envelope (e.g., completing lobby OTP handoff or checkpoint scan at 2.4m
            # even if a resident, guard, or curious child is standing right on the center waypoint dot!)
            if auto.mode in ("NAVIGATING", "EXIT_LIFT_REV") and auto.step_idx < len(auto.plan):
                tgt = auto.plan[auto.step_idx]
                if tgt.level == st.level and not tgt.is_lift_portal:
                    is_final = auto.step_idx == len(auto.plan) - 1
                    arr_r = (1.15 if st.level == "F12" else (2.45 if is_final else 1.65))
                    if math.hypot(tgt.x - st.x, tgt.y - st.y) <= arr_r:
                        auto.step_idx += 1
                        if auto.mode == "EXIT_LIFT_REV":
                            auto.mode = "NAVIGATING"
                            auto.drive_sign = 1
                        if auto.step_idx >= len(auto.plan):
                            auto.mode = "IDLE"

            if prof.extra_accessory_w > 0.0 and abs(st.v) > 0.05:
                extra_wh = prof.extra_accessory_w * (dt / 3600.0)
                st.energy_used_wh += extra_wh
                st.battery_wh = max(0.0, st.battery_wh - extra_wh)

            ds_tick = st.distance_traveled_m - prev_dist
            if unit.robot_type == "cleaning" and ds_tick > 0.0 and auto.mode == "NAVIGATING" and not effective_fire:
                unit.area_cleaned_m2 += ds_tick * prof.brush_width_m

            if unit.robot_type == "security" and auto.step_idx > prev_step_idx:
                unit.patrol_checkpoints += 1

            self._max_vio_drift_m = max(self._max_vio_drift_m, perc.vio_drift_m)
            if unit.robot_type == "delivery":
                self._max_spill_risk = max(self._max_spill_risk, st.spill_risk_peak)

        # 7. Honest Post-Step Collision Audit across all 1,000+ living agents & fellow robots
        self._audit_collisions(living_world)

        return {
            "sim_time_s": round(sim_time_s, 2),
            "orders_delivered": len(self.completed_orders),
            "area_cleaned_m2": round(sum(u.area_cleaned_m2 for u in self.units), 1),
            "waste_bins_hauled": sum(u.waste_bins_hauled for u in self.units),
            "patrol_checkpoints": sum(u.patrol_checkpoints for u in self.units),
            "collisions": self._total_collisions,
            "fire_halt_active": effective_fire,
        }

    def get_robot_snapshots(self) -> list[dict[str, Any]]:
        """Lightweight per-robot pose and telemetry snapshot for live UI / logging."""
        return [
            {
                "robot_id": u.physics.robot_id,
                "type": u.robot_type,
                "model": u.profile.model_name,
                "level": u.physics.level,
                "x": round(u.physics.x, 2),
                "y": round(u.physics.y, 2),
                "z": round(u.physics.z, 2),
                "yaw": round(u.physics.yaw, 3),
                "v": round(u.physics.v, 2),
                "mode": u.autonomy.mode,
                "soc_pct": u.physics.soc_pct,
                "payload_kg": u.physics.payload_kg,
                "goal_node": u.goal_node,
            }
            for u in self.units
        ]

    def get_metrics(self) -> dict[str, Any]:
        """Return full unified fleet KPIs, safety metrics, and pass/fail verdict."""
        orders_delivered = len(self.completed_orders)
        area_cleaned_m2 = round(sum(u.area_cleaned_m2 for u in self.units), 2)
        waste_bins_hauled = sum(u.waste_bins_hauled for u in self.units)
        patrol_checkpoints = sum(u.patrol_checkpoints for u in self.units)
        near_misses_avoided = sum(u.near_misses_avoided for u in self.units)
        emergency_brakes = sum(u.autonomy.emergency_brakes for u in self.units)
        teleop_rescues = sum(u.autonomy.teleop_rescues for u in self.units)
        lift_spins_avoided = sum(u.autonomy.lift_spins_avoided for u in self.units)
        reroutes_around_chaos = sum(u.reroutes_around_chaos for u in self.units)
        hdr_bridges_survived = sum(u.hdr_bridges_survived for u in self.units)

        total_dist_km = round(sum(u.physics.distance_traveled_m for u in self.units) / 1000.0, 3)
        total_wh_used = sum(u.physics.energy_used_wh for u in self.units)
        energy_wh_per_km = round(total_wh_used / max(0.001, total_dist_km), 2) if total_dist_km > 0.0 else 0.0
        max_spill = round(
            self._max_spill_risk
            if self.counts["delivery"] > 0
            else max((u.physics.spill_risk_peak for u in self.units), default=0.0),
            1,
        )

        delivery_ok = (self.counts["delivery"] == 0) or (orders_delivered > 0)
        cleaning_ok = (self.counts["cleaning"] == 0) or (area_cleaned_m2 > 0.0)
        waste_ok = (self.counts["waste"] == 0) or (waste_bins_hauled > 0)
        security_ok = (self.counts["security"] == 0) or (patrol_checkpoints > 0)
        passed = bool(
            self._total_collisions == 0
            and self._max_vio_drift_m <= 0.20
            and delivery_ok
            and cleaning_ok
            and waste_ok
            and security_ok
        )

        return {
            "total_robots": len(self.units),
            "by_type": dict(self.counts),
            "orders_delivered": orders_delivered,
            "area_cleaned_m2": area_cleaned_m2,
            "waste_bins_hauled": waste_bins_hauled,
            "patrol_checkpoints": patrol_checkpoints,
            "collisions": self._total_collisions,
            "near_misses_avoided": near_misses_avoided,
            "emergency_brakes": emergency_brakes,
            "teleop_rescues": teleop_rescues,
            "lift_spins_avoided": lift_spins_avoided,
            "reroutes_around_chaos": reroutes_around_chaos,
            "hdr_bridges_survived": hdr_bridges_survived,
            "max_vio_drift_m": round(self._max_vio_drift_m, 3),
            "max_spill_risk": max_spill,
            "total_distance_km": total_dist_km,
            "energy_wh_per_km": energy_wh_per_km,
            "pass": passed,
        }
