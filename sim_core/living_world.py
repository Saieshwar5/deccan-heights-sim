"""
Spatial-Hash Accelerated 1,000+ Agent Living West Hyderabad Gated Community Engine
for DeccanHeights_Sim (20-acre, 8-tower, 1,920-flat society across Cellar B1,
Ground/Podium G, and Representative Floor 12).

Pure Python 3.12 standard library only (zero numpy/scipy/pyyaml dependencies).
Runs 1,000-1,500 live dynamic actors (residents, darting kids, reversing SUVs,
Swiggy/Zomato/Blinkit scooters, stray dogs, housekeeping trolleys, security guards)
plus 12 authentic Indian chaos events in O(N) time (< 5 ms per simulation tick).
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Any

from sim_core.perception import WorldObject


ALL_CHAOS_EVENTS: tuple[str, ...] = (
    "FESTIVAL_TENT_BLOCKAGE",
    "WATER_TANKER_FIRE_LANE",
    "DG_POWER_CUT_B1_BLACKOUT",
    "BROKEN_SERVICE_LIFT_T1",
    "BLIND_REVERSING_SUV_WAVE",
    "CURIOUS_KIDS_SURROUND",
    "SWIGGY_SCOOTER_JAM_GATE",
    "STRAY_DOG_PACK_DART",
    "WET_LOBBY_MOP_SIGN",
    "OPEN_SUV_BOOT_PROTRUSION",
    "FALSE_FIRE_ALARM_DRILL",
    "CELLULAR_TOWER_GLITCH",
)

# Maps dynamic agent kind -> (perception label, semantic_id in perception.SEMANTIC_PALETTE)
AGENT_SEMANTIC_MAP: dict[str, tuple[str, int]] = {
    "resident": ("human_adult", 9),
    "guard": ("human_adult", 9),
    "child": ("human_child", 10),
    "suv": ("car", 2),
    "scooter": ("scooter", 3),
    "dog": ("stray_dog", 10),
    "trolley": ("corridor_clutter", 11),
}


@dataclass
class DynamicAgent:
    """Single dynamic human, vehicle, pet, or service actor inside the gated society."""

    agent_id: str
    kind: str
    level: str
    x: float
    y: float
    z: float
    vx: float
    vy: float
    yaw: float
    radius: float
    height: float
    speed_pref: float
    target_x: float
    target_y: float
    reversing: bool = False
    headlight_glare: bool = False
    color_rgb: tuple[int, int, int] = (148, 163, 184)
    wait_s: float = 0.0

    def to_world_object(self) -> WorldObject:
        """Convert dynamic actor to a perception WorldObject for camera/ultrasonic sensing."""
        label, sem_id = AGENT_SEMANTIC_MAP.get(self.kind, ("human_adult", 9))
        return WorldObject(
            obj_id=self.agent_id,
            label=label,
            semantic_id=sem_id,
            level=self.level,
            x=self.x,
            y=self.y,
            width=self.radius * 2.0,
            height=self.height,
            rgb=self.color_rgb,
            traversable=False,
            is_glass=False,
            is_puddle=False,
            has_headlight_glare=self.headlight_glare,
            is_speed_breaker=False,
        )


class SpatialHashGrid:
    """O(1) insert / O(k) radius-query 2D spatial hash partitioned by floor level."""

    def __init__(self, cell_size: float = 12.0):
        if cell_size <= 0.0:
            raise ValueError("cell_size must be positive")
        self.cell_size: float = float(cell_size)
        self._inv_cell: float = 1.0 / self.cell_size
        self._cells: dict[tuple[str, int, int], list[DynamicAgent]] = {}

    def clear(self) -> None:
        self._cells.clear()

    def insert(self, agent: DynamicAgent) -> None:
        inv = self._inv_cell
        floor = math.floor
        key = (agent.level, floor(agent.x * inv), floor(agent.y * inv))
        bucket = self._cells.get(key)
        if bucket is None:
            self._cells[key] = [agent]
        else:
            bucket.append(agent)

    def rebuild(self, agents: list[DynamicAgent]) -> None:
        """Fast batch rebuild in a single O(N) pass."""
        cells = self._cells
        cells.clear()
        inv = self._inv_cell
        floor = math.floor
        for a in agents:
            ax = a.x * inv
            ay = a.y * inv
            cx = int(ax) if ax >= 0.0 else floor(ax)
            cy = int(ay) if ay >= 0.0 else floor(ay)
            key = (a.level, cx, cy)
            bucket = cells.get(key)
            if bucket is None:
                cells[key] = [a]
            else:
                bucket.append(a)

    def query(self, level: str, x: float, y: float, radius: float) -> list[DynamicAgent]:
        """Return all agents on `level` whose center lies within `radius` meters of (x, y)."""
        inv = self._inv_cell
        floor = math.floor
        min_cx = floor((x - radius) * inv)
        max_cx = floor((x + radius) * inv)
        min_cy = floor((y - radius) * inv)
        max_cy = floor((y + radius) * inv)
        r_sq = radius * radius
        cells = self._cells
        hits: list[DynamicAgent] = []
        for cx in range(min_cx, max_cx + 1):
            for cy in range(min_cy, max_cy + 1):
                bucket = cells.get((level, cx, cy))
                if bucket is None:
                    continue
                for a in bucket:
                    dx = a.x - x
                    dy = a.y - y
                    if dx * dx + dy * dy <= r_sq:
                        hits.append(a)
        return hits

    @property
    def populated_cells(self) -> int:
        return len(self._cells)


class LivingSocietyWorld:
    """
    Living West Hyderabad gated-community simulator with 1,000+ active agents,
    spatial-hash O(N) ticking, and 12 authentic Indian operational chaos events.
    """

    # Perimeter outer vehicle track waypoints (6.5m driveway outer lane so inner curb lane stays structured)
    _PERIMETER_LOOP_CW: tuple[tuple[float, float], ...] = (
        (13.6, 20.4),
        (92.0, 20.4),
        (198.0, 20.4),
        (276.4, 20.4),
        (276.4, 138.0),
        (276.4, 266.4),
        (145.0, 266.4),
        (13.6, 266.4),
        (13.6, 138.0),
    )

    _CENTRAL_PARK_LOOP: tuple[tuple[float, float], ...] = (
        (120.0, 110.0),
        (152.0, 110.0),
        (184.0, 110.0),
        (184.0, 138.0),
        (184.0, 166.0),
        (152.0, 166.0),
        (120.0, 166.0),
        (120.0, 138.0),
    )

    _B1_AISLE_LOOP: tuple[tuple[float, float], ...] = (
        (28.0, 141.5),
        (145.0, 141.5),
        (264.0, 141.5),
        (264.0, 224.0),
        (145.0, 224.0),
        (28.0, 224.0),
        (28.0, 141.5),
        (28.0, 54.0),
        (145.0, 54.0),
        (264.0, 54.0),
        (264.0, 141.5),
    )

    def __init__(
        self,
        society: dict[str, Any],
        seed: int = 42,
        num_agents: int = 1000,
        lighting_key: str = "hyderabad_noon",
        monsoon: bool = False,
        chaos_events: list[str] | None = None,
    ):
        self.society = society
        self.seed = seed
        self.rng = random.Random(seed)
        self.num_agents_requested = max(1, int(num_agents))
        self.lighting_key = lighting_key
        self.monsoon = monsoon
        self.chaos_events: set[str] = set(chaos_events or [])

        site = society["site_m"]
        self.width_x: float = float(site["width_x"])
        self.depth_y: float = float(site["depth_y"])
        self.basement_z: float = float(site["basement_z"])
        self.podium_z: float = float(site["podium_z"])
        self.floor_12_z: float = float(site["floor_12_z"])
        self.base_b1_lux: float = float(society["basement_b1"]["ambient_lux"])

        # Dynamic chaos state flags updated every step()
        self.b1_blackout_active: bool = False
        self.b1_ambient_lux: float = self.base_b1_lux
        self.fire_drill_active: bool = False
        self.cellular_glitch_active: bool = False
        self.broken_lift_towers: set[str] = set()

        # Static/area chaos zones inspected by robots & path planners
        self.blocked_zones: list[dict[str, Any]] = []
        self.static_hazards: list[dict[str, Any]] = []
        self.slick_zones: list[dict[str, Any]] = []

        # Precompute static building footprints on G as (cx, cy, half_w, half_d)
        self._g_buildings: list[tuple[float, float, float, float]] = []
        for t in society["towers"]:
            self._g_buildings.append((float(t["x"]), float(t["y"]), float(t["w"]) * 0.5 + 0.8, float(t["d"]) * 0.5 + 0.8))
        am = society["podium_amenities"]
        for key in ("clubhouse", "swimming_pool", "decorative_steps_nogo"):
            box = am[key]
            self._g_buildings.append((float(box["x"]), float(box["y"]), float(box["w"]) * 0.5 + 0.6, float(box["d"]) * 0.5 + 0.6))
        retail = society["gates_and_hubs"]["gate_retail_strip"]
        self._g_buildings.append((float(retail["x"]), float(retail["y"]), float(retail["width"]) * 0.5 + 0.5, float(retail["depth"]) * 0.5 + 0.5))

        self._tower_lobbies: list[tuple[float, float]] = [
            (float(t["lobby_xy"][0]), float(t["lobby_xy"][1])) for t in society["towers"]
        ]
        self._south_lobbies: list[tuple[float, float]] = self._tower_lobbies[:4]
        self._north_lobbies: list[tuple[float, float]] = self._tower_lobbies[4:]
        self._tower_b1_lifts: list[tuple[float, float]] = [
            (float(t["service_lift_xy"][0]), float(t["service_lift_xy"][1])) for t in society["towers"]
        ]
        self._speed_breakers: list[tuple[float, float]] = [
            (float(sb["x"]), float(sb["y"])) for sb in society["speed_breakers"]
        ]
        self._owc_xy: tuple[float, float] = (
            float(society["gates_and_hubs"]["utility_owc_stp_yard"]["x"]),
            float(society["gates_and_hubs"]["utility_owc_stp_yard"]["y"]) - 4.0,
        )

        # Configure static chaos zones BEFORE populating agents so spawns respect them
        self._configure_static_chaos()

        # Spatial hash grid + agent storage + parallel behavior metadata (avoids bloating DynamicAgent)
        self.grid = SpatialHashGrid(cell_size=12.0)
        self.agents: list[DynamicAgent] = []
        # Parallel compact metadata per agent: [subrole, route_idx, dir_sign, burst_s, anchor_x, anchor_y, phase_s]
        self._meta: list[list[Any]] = []
        self._tick_count: int = 0
        self.last_step_ms: float = 0.0
        self.sim_time_s: float = 0.0

        self._populate_agents()
        self._spawn_chaos_actors()
        self.grid.rebuild(self.agents)

    def _configure_static_chaos(self) -> None:
        """Initialize deterministic spatial/facility chaos events."""
        if "FESTIVAL_TENT_BLOCKAGE" in self.chaos_events:
            self.blocked_zones.append(
                {
                    "id": "festival_tent",
                    "event": "FESTIVAL_TENT_BLOCKAGE",
                    "level": "G",
                    "x": 145.0,
                    "y": 88.0,
                    "radius": 9.0,
                    "label": "festival_tent",
                }
            )
            self.static_hazards.append(
                {
                    "id": "festival_tent",
                    "event": "FESTIVAL_TENT_BLOCKAGE",
                    "level": "G",
                    "x": 145.0,
                    "y": 88.0,
                    "radius": 9.0,
                    "width": 18.0,
                    "height": 3.5,
                    "label": "festival_tent",
                    "semantic_id": 11,
                    "rgb": (234, 88, 12),
                }
            )

        if "WATER_TANKER_FIRE_LANE" in self.chaos_events:
            self.static_hazards.append(
                {
                    "id": "water_tanker_east",
                    "event": "WATER_TANKER_FIRE_LANE",
                    "level": "G",
                    "x": 273.0,
                    "y": 120.0,
                    "radius": 3.8,
                    "width": 7.6,
                    "height": 3.1,
                    "label": "water_tanker",
                    "semantic_id": 2,
                    "rgb": (37, 99, 235),
                }
            )

        if "BROKEN_SERVICE_LIFT_T1" in self.chaos_events:
            self.broken_lift_towers.add("T1")

        if "WET_LOBBY_MOP_SIGN" in self.chaos_events:
            for idx, (lx, ly) in enumerate(self._south_lobbies, start=1):
                self.slick_zones.append(
                    {
                        "id": f"wet_mop_T{idx}",
                        "event": "WET_LOBBY_MOP_SIGN",
                        "level": "G",
                        "x": lx,
                        "y": ly,
                        "radius": 5.5,
                        "mu": 0.19,
                    }
                )

        if "OPEN_SUV_BOOT_PROTRUSION" in self.chaos_events:
            for idx, (bx, by) in enumerate(((180.0, 138.0), (110.0, 138.0)), start=1):
                self.static_hazards.append(
                    {
                        "id": f"open_suv_boot_{idx}",
                        "event": "OPEN_SUV_BOOT_PROTRUSION",
                        "level": "B1",
                        "x": bx,
                        "y": by,
                        "radius": 1.3,
                        "width": 2.0,
                        "height": 1.45,
                        "label": "open_suv_boot",
                        "semantic_id": 2,
                        "rgb": (239, 68, 68),
                    }
                )

    def _inside_g_obstacle(self, x: float, y: float, margin: float = 0.4) -> bool:
        for cx, cy, hw, hd in self._g_buildings:
            if abs(x - cx) < hw + margin and abs(y - cy) < hd + margin:
                return True
        for bz in self.blocked_zones:
            if bz["level"] == "G":
                dx = x - bz["x"]
                dy = y - bz["y"]
                r = bz["radius"] + margin
                if dx * dx + dy * dy < r * r:
                    return True
        return False

    def _sample_podium_point(self) -> tuple[float, float]:
        """Sample a realistic walkable point on G podium walkways, central park, or tower lobbies."""
        rng = self.rng
        for _ in range(18):
            zone = rng.random()
            if zone < 0.28:
                # South podium walkway & T1-T4 lobbies
                x = rng.uniform(30.0, 256.0)
                y = rng.uniform(73.0, 92.0)
            elif zone < 0.54:
                # North podium walkway & T5-T8 lobbies
                x = rng.uniform(30.0, 256.0)
                y = rng.uniform(184.0, 203.0)
            elif zone < 0.80:
                # Central park loop & lawns
                x = rng.uniform(116.0, 188.0)
                y = rng.uniform(106.0, 170.0)
            elif zone < 0.92:
                # East/West N-S promenades
                x = rng.choice((30.0, 110.0, 196.0, 254.0)) + rng.uniform(-3.0, 3.0)
                y = rng.uniform(76.0, 198.0)
            else:
                # Retail promenade / Main Gate approach (keep service_gate_hub apron clear)
                if rng.random() < 0.55:
                    x = rng.uniform(222.0, 264.0)
                    y = rng.uniform(29.0, 38.0)
                else:
                    x = rng.uniform(78.0, 108.0)
                    y = rng.uniform(24.0, 42.0)
            if not self._inside_g_obstacle(x, y, margin=0.8):
                return (x, y)
        return (152.0, 138.0)

    def _add_agent(self, agent: DynamicAgent, meta: list[Any]) -> None:
        self.agents.append(agent)
        self._meta.append(meta)

    def _populate_agents(self) -> None:
        """Populate realistic proportions of num_agents across G, B1, and F12."""
        rng = self.rng
        n = self.num_agents_requested

        n_child = int(round(n * 0.14))
        n_suv = int(round(n * 0.12))
        n_scooter = int(round(n * 0.07))
        n_dog = int(round(n * 0.04))
        n_trolley = int(round(n * 0.03))
        n_guard = max(1, int(round(n * 0.02)))
        n_resident = max(1, n - (n_child + n_suv + n_scooter + n_dog + n_trolley + n_guard))

        # 1. Residents (~58%) — podium strollers, park joggers, B1 walkers, F12 corridor residents
        res_colors = (
            (59, 130, 246),
            (16, 185, 129),
            (245, 158, 11),
            (139, 92, 246),
            (236, 72, 153),
            (20, 184, 166),
        )
        n_f12_res = min(4, max(2, n_resident // 140))
        n_b1_res = max(4, int(n_resident * 0.09))
        n_g_res = n_resident - n_f12_res - n_b1_res

        for i in range(n_g_res):
            is_jogger = (i % 7 == 0)
            if is_jogger:
                idx = rng.randrange(len(self._CENTRAL_PARK_LOOP))
                px, py = self._CENTRAL_PARK_LOOP[idx]
                x = px + rng.uniform(-2.5, 2.5)
                y = py + rng.uniform(-2.5, 2.5)
                nxt = self._CENTRAL_PARK_LOOP[(idx + 1) % len(self._CENTRAL_PARK_LOOP)]
                tx, ty = nxt[0], nxt[1]
                spd = rng.uniform(1.9, 2.55)
                subrole = "jogger"
            else:
                x, y = self._sample_podium_point()
                tx, ty = self._sample_podium_point()
                idx = 0
                spd = rng.uniform(0.85, 1.35)
                subrole = "stroller"
            yaw = math.atan2(ty - y, tx - x)
            wait = rng.uniform(1.0, 4.5) if (not is_jogger and rng.random() < 0.14) else 0.0
            self._add_agent(
                DynamicAgent(
                    agent_id=f"res_g_{i+1:04d}",
                    kind="resident",
                    level="G",
                    x=x,
                    y=y,
                    z=self.podium_z,
                    vx=0.0 if wait > 0 else math.cos(yaw) * spd,
                    vy=0.0 if wait > 0 else math.sin(yaw) * spd,
                    yaw=yaw,
                    radius=0.28,
                    height=1.68,
                    speed_pref=spd,
                    target_x=tx,
                    target_y=ty,
                    color_rgb=res_colors[i % len(res_colors)],
                    wait_s=wait,
                ),
                [subrole, idx, 1, 0.0, x, y, 0.0],
            )

        for i in range(n_b1_res):
            x = rng.uniform(34.0, 256.0)
            y = rng.choice((58.0, 102.0, 134.0, 146.0, 178.0, 218.0)) + rng.uniform(-4.0, 4.0)
            tx, ty = rng.choice(self._tower_b1_lifts)
            spd = rng.uniform(0.9, 1.3)
            yaw = math.atan2(ty - y, tx - x)
            self._add_agent(
                DynamicAgent(
                    agent_id=f"res_b1_{i+1:03d}",
                    kind="resident",
                    level="B1",
                    x=x,
                    y=y,
                    z=self.basement_z,
                    vx=math.cos(yaw) * spd,
                    vy=math.sin(yaw) * spd,
                    yaw=yaw,
                    radius=0.28,
                    height=1.68,
                    speed_pref=spd,
                    target_x=tx,
                    target_y=ty,
                    color_rgb=res_colors[i % len(res_colors)],
                ),
                ["b1_walker", 0, 1, 0.0, x, y, 0.0],
            )

        for i in range(n_f12_res):
            lane_y = 0.62 if (i % 2 == 0) else -0.62
            x = rng.uniform(2.5, 25.5)
            tx = rng.choice((3.5, 9.5, 14.0, 18.5, 24.5))
            spd = rng.uniform(0.7, 1.05)
            yaw = 0.0 if tx >= x else math.pi
            self._add_agent(
                DynamicAgent(
                    agent_id=f"res_f12_{i+1:02d}",
                    kind="resident",
                    level="F12",
                    x=x,
                    y=lane_y,
                    z=self.floor_12_z,
                    vx=math.cos(yaw) * spd,
                    vy=0.0,
                    yaw=yaw,
                    radius=0.22,
                    height=1.66,
                    speed_pref=spd,
                    target_x=tx,
                    target_y=lane_y,
                    color_rgb=res_colors[i % len(res_colors)],
                    wait_s=rng.uniform(0.5, 3.0),
                ),
                ["f12_walker", 0, 1, 0.0, x, lane_y, 0.0],
            )

        # 2. Children (~14%) — Kids Play Zone (220,118), Central Park, and Tower Lobbies + 1 on F12
        kpz = self.society["podium_amenities"]["kids_play_zone"]
        kpz_x, kpz_y = float(kpz["x"]), float(kpz["y"])
        n_f12_kids = 1 if n_child >= 10 else 0
        n_g_kids = n_child - n_f12_kids
        for i in range(n_g_kids):
            roll = rng.random()
            if roll < 0.48:
                ax, ay = kpz_x, kpz_y
                x = kpz_x + rng.uniform(-12.0, 12.0)
                y = kpz_y + rng.uniform(-10.0, 10.0)
                subrole = "kids_zone"
            elif roll < 0.76:
                ax, ay = 152.0, 138.0
                x = rng.uniform(122.0, 182.0)
                y = rng.uniform(112.0, 164.0)
                subrole = "park_kid"
            else:
                ax, ay = rng.choice(self._tower_lobbies)
                x = ax + rng.uniform(-8.0, 8.0)
                y = ay + rng.uniform(-3.0, 6.0)
                if self._inside_g_obstacle(x, y, margin=0.6):
                    x, y = ax, ay + (2.5 if ay < 140.0 else -2.5)
                subrole = "lobby_kid"
            tx = ax + rng.uniform(-10.0, 10.0)
            ty = ay + rng.uniform(-8.0, 8.0)
            spd = rng.uniform(1.0, 1.55)
            yaw = math.atan2(ty - y, tx - x)
            self._add_agent(
                DynamicAgent(
                    agent_id=f"child_{i+1:03d}",
                    kind="child",
                    level="G",
                    x=x,
                    y=y,
                    z=self.podium_z,
                    vx=math.cos(yaw) * spd,
                    vy=math.sin(yaw) * spd,
                    yaw=yaw,
                    radius=0.22,
                    height=1.10,
                    speed_pref=spd,
                    target_x=tx,
                    target_y=ty,
                    color_rgb=(251, 146, 60),
                ),
                [subrole, 0, 1, 0.0, ax, ay, 0.0],
            )

        for i in range(n_f12_kids):
            lane_y = 0.62 if (i % 2 == 0) else -0.62
            x = 6.0 + i * 15.0
            tx = 22.0 if i == 0 else 5.0
            spd = 1.05
            self._add_agent(
                DynamicAgent(
                    agent_id=f"child_f12_{i+1:02d}",
                    kind="child",
                    level="F12",
                    x=x,
                    y=lane_y,
                    z=self.floor_12_z,
                    vx=spd if tx > x else -spd,
                    vy=0.0,
                    yaw=0.0 if tx > x else math.pi,
                    radius=0.20,
                    height=1.08,
                    speed_pref=spd,
                    target_x=tx,
                    target_y=lane_y,
                    color_rgb=(251, 146, 60),
                ),
                ["f12_kid", 0, 1, 0.0, 14.0, lane_y, 0.0],
            )

        # 3. SUVs (~12%) — Perimeter 6.5m driveway loop (G) & Cellar B1 aisles + reversing bays
        n_g_suv = int(round(n_suv * 0.55))
        n_b1_suv = n_suv - n_g_suv
        suv_colors = ((226, 232, 240), (148, 163, 184), (71, 85, 105), (239, 68, 68), (51, 65, 85))
        night_glare = self.lighting_key in ("night_patrol", "sunset_glare")

        n_pts = len(self._PERIMETER_LOOP_CW)
        for i in range(n_g_suv):
            idx = i % n_pts
            nxt = (idx + 1) % n_pts
            p0 = self._PERIMETER_LOOP_CW[idx]
            p1 = self._PERIMETER_LOOP_CW[nxt]
            frac = rng.uniform(0.05, 0.92)
            x = p0[0] + (p1[0] - p0[0]) * frac
            y = p0[1] + (p1[1] - p0[1]) * frac
            # Keep clear of parked water tanker if enabled
            if "WATER_TANKER_FIRE_LANE" in self.chaos_events and math.hypot(x - 273.0, y - 120.0) < 7.0:
                y = 95.0
            spd = rng.uniform(2.8, 4.4)
            yaw = math.atan2(p1[1] - y, p1[0] - x)
            self._add_agent(
                DynamicAgent(
                    agent_id=f"suv_g_{i+1:03d}",
                    kind="suv",
                    level="G",
                    x=x,
                    y=y,
                    z=self.podium_z,
                    vx=math.cos(yaw) * spd,
                    vy=math.sin(yaw) * spd,
                    yaw=yaw,
                    radius=1.05,
                    height=1.75,
                    speed_pref=spd,
                    target_x=p1[0],
                    target_y=p1[1],
                    reversing=False,
                    headlight_glare=night_glare,
                    color_rgb=suv_colors[i % len(suv_colors)],
                ),
                ["perim_suv", nxt, 1, 0.0, x, y, 0.0],
            )

        n_b1_cruise = n_b1_suv // 2
        n_b1_bay = n_b1_suv - n_b1_cruise
        b1_pts = len(self._B1_AISLE_LOOP)
        for i in range(n_b1_cruise):
            idx = i % b1_pts
            nxt = (idx + 1) % b1_pts
            p0 = self._B1_AISLE_LOOP[idx]
            p1 = self._B1_AISLE_LOOP[nxt]
            frac = rng.uniform(0.05, 0.92)
            x = p0[0] + (p1[0] - p0[0]) * frac
            y = p0[1] + (p1[1] - p0[1]) * frac
            spd = rng.uniform(2.0, 3.2)
            yaw = math.atan2(p1[1] - y, p1[0] - x)
            self._add_agent(
                DynamicAgent(
                    agent_id=f"suv_b1_c_{i+1:03d}",
                    kind="suv",
                    level="B1",
                    x=x,
                    y=y,
                    z=self.basement_z,
                    vx=math.cos(yaw) * spd,
                    vy=math.sin(yaw) * spd,
                    yaw=yaw,
                    radius=1.05,
                    height=1.75,
                    speed_pref=spd,
                    target_x=p1[0],
                    target_y=p1[1],
                    reversing=False,
                    headlight_glare=True,
                    color_rgb=suv_colors[i % len(suv_colors)],
                ),
                ["b1_cruise_suv", nxt, 1, 0.0, x, y, 0.0],
            )

        # B1 parking bay SUVs that periodically reverse out into aisles with headlight glare!
        bay_rows = (131.5, 149.0, 96.0, 182.0)
        for i in range(n_b1_bay):
            bx = 38.0 + ((i * 19.0) % 216.0)
            by = bay_rows[i % len(bay_rows)]
            rev_dir = 1.0 if by in (131.5, 96.0) else -1.0
            is_rev_now = (i % 3 == 0)
            ty = by + rev_dir * (5.2 if is_rev_now else 0.0)
            spd = rng.uniform(1.1, 1.65)
            phase = rng.uniform(0.0, 14.0)
            self._add_agent(
                DynamicAgent(
                    agent_id=f"suv_b1_bay_{i+1:03d}",
                    kind="suv",
                    level="B1",
                    x=bx,
                    y=by + (rev_dir * 2.0 if is_rev_now else 0.0),
                    z=self.basement_z,
                    vx=0.0,
                    vy=rev_dir * spd if is_rev_now else 0.0,
                    yaw=(-math.pi * 0.5) if rev_dir > 0 else (math.pi * 0.5),
                    radius=1.05,
                    height=1.75,
                    speed_pref=spd,
                    target_x=bx,
                    target_y=ty,
                    reversing=is_rev_now,
                    headlight_glare=is_rev_now,
                    color_rgb=suv_colors[i % len(suv_colors)],
                    wait_s=0.0 if is_rev_now else rng.uniform(2.0, 10.0),
                ),
                ["b1_bay_suv", 0, int(rev_dir), 0.0, bx, by, phase],
            )

        # 4. Scooters (~7%) — Swiggy/Zomato/Blinkit riders entering Service Gate & parking near hubs
        scooter_colors = ((249, 115, 22), (220, 38, 38), (234, 179, 8), (147, 51, 234))
        scooter_stops = (
            (194.0, 18.0),
            (204.0, 18.5),
            (188.0, 16.5),
            (226.0, 16.0),
            (256.0, 16.0),
            (92.0, 18.5),
            (165.0, 19.0),
            (270.0, 42.0),
        )
        for i in range(n_scooter):
            sx, sy = scooter_stops[i % len(scooter_stops)]
            x = sx + rng.uniform(-5.0, 5.0)
            y = sy + rng.uniform(-2.0, 3.0)
            tx, ty = rng.choice(scooter_stops)
            spd = rng.uniform(2.2, 3.6)
            yaw = math.atan2(ty - y, tx - x)
            wait = rng.uniform(2.0, 9.0) if (i % 3 == 0) else 0.0
            self._add_agent(
                DynamicAgent(
                    agent_id=f"scooter_{i+1:03d}",
                    kind="scooter",
                    level="G",
                    x=x,
                    y=y,
                    z=self.podium_z,
                    vx=0.0 if wait > 0 else math.cos(yaw) * spd,
                    vy=0.0 if wait > 0 else math.sin(yaw) * spd,
                    yaw=yaw,
                    radius=0.45,
                    height=1.35,
                    speed_pref=spd,
                    target_x=tx,
                    target_y=ty,
                    headlight_glare=night_glare,
                    color_rgb=scooter_colors[i % len(scooter_colors)],
                    wait_s=wait,
                ),
                ["delivery_scooter", 0, 1, 0.0, sx, sy, 0.0],
            )

        # 5. Dogs (~4%) — wandering near gates & park walkways with erratic turns
        dog_anchors = ((92.0, 22.0), (196.0, 24.0), (152.0, 138.0), (230.0, 128.0), (36.0, 188.0))
        for i in range(n_dog):
            ax, ay = dog_anchors[i % len(dog_anchors)]
            x = ax + rng.uniform(-12.0, 12.0)
            y = ay + rng.uniform(-8.0, 8.0)
            if self._inside_g_obstacle(x, y, margin=0.5):
                x, y = ax, ay
            tx = ax + rng.uniform(-14.0, 14.0)
            ty = ay + rng.uniform(-10.0, 10.0)
            spd = rng.uniform(1.2, 2.0)
            yaw = math.atan2(ty - y, tx - x)
            self._add_agent(
                DynamicAgent(
                    agent_id=f"dog_{i+1:03d}",
                    kind="dog",
                    level="G",
                    x=x,
                    y=y,
                    z=self.podium_z,
                    vx=math.cos(yaw) * spd,
                    vy=math.sin(yaw) * spd,
                    yaw=yaw,
                    radius=0.25,
                    height=0.65,
                    speed_pref=spd,
                    target_x=tx,
                    target_y=ty,
                    color_rgb=(161, 98, 7),
                ),
                ["stray_dog", 0, 1, 0.0, ax, ay, 0.0],
            )

        # 6. Housekeeping Trolleys (~3%) — between towers (G), B1 tower lifts <-> OWC bay, plus 1 on F12
        n_f12_tr = 1 if n_trolley >= 6 else 0
        n_b1_tr = (n_trolley - n_f12_tr) // 2
        n_g_tr = n_trolley - n_f12_tr - n_b1_tr

        for i in range(n_g_tr):
            lx, ly = self._tower_lobbies[i % len(self._tower_lobbies)]
            tx, ty = self._tower_lobbies[(i + 1) % len(self._tower_lobbies)]
            x = lx + rng.uniform(-3.0, 3.0)
            y = ly + (3.5 if ly < 140.0 else -3.5)
            spd = rng.uniform(0.65, 0.95)
            yaw = math.atan2(ty - y, tx - x)
            self._add_agent(
                DynamicAgent(
                    agent_id=f"trolley_g_{i+1:02d}",
                    kind="trolley",
                    level="G",
                    x=x,
                    y=y,
                    z=self.podium_z,
                    vx=math.cos(yaw) * spd,
                    vy=math.sin(yaw) * spd,
                    yaw=yaw,
                    radius=0.42,
                    height=1.05,
                    speed_pref=spd,
                    target_x=tx,
                    target_y=ty + (3.5 if ty < 140.0 else -3.5),
                    color_rgb=(147, 51, 234),
                ),
                ["g_trolley", i % len(self._tower_lobbies), 1, 0.0, lx, ly, 0.0],
            )

        for i in range(n_b1_tr):
            lx, ly = self._tower_b1_lifts[i % len(self._tower_b1_lifts)]
            ox, oy = self._owc_xy
            to_owc = (i % 2 == 0)
            x = lx + (ox - lx) * rng.uniform(0.1, 0.8)
            y = ly + (oy - ly) * rng.uniform(0.1, 0.8)
            tx, ty = (ox, oy) if to_owc else (lx, ly)
            spd = rng.uniform(0.7, 1.0)
            yaw = math.atan2(ty - y, tx - x)
            self._add_agent(
                DynamicAgent(
                    agent_id=f"trolley_b1_{i+1:02d}",
                    kind="trolley",
                    level="B1",
                    x=x,
                    y=y,
                    z=self.basement_z,
                    vx=math.cos(yaw) * spd,
                    vy=math.sin(yaw) * spd,
                    yaw=yaw,
                    radius=0.42,
                    height=1.05,
                    speed_pref=spd,
                    target_x=tx,
                    target_y=ty,
                    color_rgb=(126, 34, 206),
                ),
                ["b1_trolley", i % len(self._tower_b1_lifts), 1 if to_owc else -1, 0.0, lx, ly, 0.0],
            )

        for i in range(n_f12_tr):
            lane_y = -0.60
            x = 5.0 + i * 16.0
            tx = 23.0 if i == 0 else 4.0
            spd = 0.65
            self._add_agent(
                DynamicAgent(
                    agent_id=f"trolley_f12_{i+1:02d}",
                    kind="trolley",
                    level="F12",
                    x=x,
                    y=lane_y,
                    z=self.floor_12_z,
                    vx=spd if tx > x else -spd,
                    vy=0.0,
                    yaw=0.0 if tx > x else math.pi,
                    radius=0.25,
                    height=1.00,
                    speed_pref=spd,
                    target_x=tx,
                    target_y=lane_y,
                    color_rgb=(147, 51, 234),
                ),
                ["f12_trolley", 0, 1, 0.0, 14.0, lane_y, 0.0],
            )

        # 7. Security Guards (~2%) — Main Gate, Service Gate, Tower Lobbies, B1 entry
        guard_posts: list[tuple[str, float, float]] = [
            ("G", 88.0, 9.0),
            ("G", 96.0, 14.0),
            ("G", 193.0, 9.0),
            ("G", 203.0, 9.5),
            ("G", 16.0, 26.0),
            ("G", 272.0, 26.0),
            ("G", 272.0, 256.0),
            ("G", 16.0, 256.0),
            ("B1", 268.0, 88.0),
            ("B1", 145.0, 144.0),
        ]
        for lx, ly in self._tower_lobbies:
            guard_posts.append(("G", lx + 3.5, ly + (2.0 if ly < 140.0 else -2.0)))

        for i in range(n_guard):
            lvl, gx, gy = guard_posts[i % len(guard_posts)]
            z = self.podium_z if lvl == "G" else self.basement_z
            tx = gx + rng.uniform(-5.0, 5.0)
            ty = gy + rng.uniform(-3.0, 3.0)
            spd = rng.uniform(0.75, 1.05)
            yaw = math.atan2(ty - gy, tx - gx)
            self._add_agent(
                DynamicAgent(
                    agent_id=f"guard_{i+1:02d}",
                    kind="guard",
                    level=lvl,
                    x=gx,
                    y=gy,
                    z=z,
                    vx=0.0,
                    vy=0.0,
                    yaw=yaw,
                    radius=0.30,
                    height=1.76,
                    speed_pref=spd,
                    target_x=tx,
                    target_y=ty,
                    color_rgb=(30, 58, 138),
                    wait_s=rng.uniform(1.5, 5.0),
                ),
                ["guard_beat", 0, 1, 0.0, gx, gy, 0.0],
            )

    def _spawn_chaos_actors(self) -> None:
        """Spawn additional dynamic agents specified by active Indian chaos events."""
        rng = self.rng

        if "BLIND_REVERSING_SUV_WAVE" in self.chaos_events:
            # Extra active reversing SUVs along B1 main aisle y=140
            for idx, bx in enumerate((66.0, 94.0, 122.0, 154.0, 184.0, 214.0), start=1):
                by = 134.5 if (idx % 2 == 1) else 145.5
                rev_dir = 1 if by < 140.0 else -1
                ty = 139.2 if rev_dir > 0 else 140.8
                spd = 1.55
                self._add_agent(
                    DynamicAgent(
                        agent_id=f"chaos_rev_suv_{idx}",
                        kind="suv",
                        level="B1",
                        x=bx,
                        y=by,
                        z=self.basement_z,
                        vx=0.0,
                        vy=rev_dir * spd,
                        yaw=(-math.pi * 0.5) if rev_dir > 0 else (math.pi * 0.5),
                        radius=1.05,
                        height=1.78,
                        speed_pref=spd,
                        target_x=bx,
                        target_y=ty,
                        reversing=True,
                        headlight_glare=True,
                        color_rgb=(220, 38, 38),
                    ),
                    ["chaos_rev_suv", 0, rev_dir, 0.0, bx, by, float(idx)],
                )

        if "CURIOUS_KIDS_SURROUND" in self.chaos_events:
            # Extra active children crowding south podium & T1-T4 lobbies
            for idx in range(16):
                lx, ly = self._south_lobbies[idx % len(self._south_lobbies)]
                x = lx + rng.uniform(-7.0, 7.0)
                y = ly + rng.uniform(1.5, 11.0)
                if self._inside_g_obstacle(x, y, margin=0.8):
                    x, y = lx + rng.uniform(-4.0, 4.0), ly + 2.5
                tx = lx + rng.uniform(-9.0, 9.0)
                ty = ly + rng.uniform(1.0, 12.0)
                spd = rng.uniform(1.4, 2.2)
                yaw = math.atan2(ty - y, tx - x)
                self._add_agent(
                    DynamicAgent(
                        agent_id=f"chaos_kid_{idx+1:02d}",
                        kind="child",
                        level="G",
                        x=x,
                        y=y,
                        z=self.podium_z,
                        vx=math.cos(yaw) * spd,
                        vy=math.sin(yaw) * spd,
                        yaw=yaw,
                        radius=0.22,
                        height=1.08,
                        speed_pref=spd,
                        target_x=tx,
                        target_y=ty,
                        color_rgb=(249, 115, 22),
                    ),
                    ["chaos_kid", 0, 1, 0.0, lx, ly + 4.0, 0.0],
                )

        if "SWIGGY_SCOOTER_JAM_GATE" in self.chaos_events:
            # 6 scooters crowding around (196..204, 16..24)
            positions = (
                (196.2, 16.5),
                (198.4, 18.2),
                (200.6, 17.0),
                (203.2, 19.5),
                (197.0, 22.0),
                (202.0, 23.2),
            )
            for idx, (sx, sy) in enumerate(positions, start=1):
                tx = rng.uniform(196.0, 204.0)
                ty = rng.uniform(16.0, 24.0)
                spd = rng.uniform(1.0, 1.8)
                yaw = math.atan2(ty - sy, tx - sx)
                self._add_agent(
                    DynamicAgent(
                        agent_id=f"chaos_swiggy_scooter_{idx}",
                        kind="scooter",
                        level="G",
                        x=sx,
                        y=sy,
                        z=self.podium_z,
                        vx=0.0,
                        vy=0.0,
                        yaw=yaw,
                        radius=0.45,
                        height=1.35,
                        speed_pref=spd,
                        target_x=tx,
                        target_y=ty,
                        headlight_glare=self.lighting_key == "night_patrol",
                        color_rgb=(249, 115, 22) if idx % 2 else (220, 38, 38),
                        wait_s=rng.uniform(0.5, 3.0),
                    ),
                    ["chaos_gate_scooter", 0, 1, 0.0, 200.0, 20.0, 0.0],
                )

        if "STRAY_DOG_PACK_DART" in self.chaos_events:
            # Pack of 6 dogs darting across south driveway near speed breakers (92,18) & (198,18)
            for idx in range(6):
                sb_x, sb_y = (92.0, 18.0) if idx < 3 else (198.0, 18.0)
                x = sb_x + rng.uniform(-8.0, 8.0)
                y = sb_y + (-4.0 if idx % 2 == 0 else 4.5)
                tx = sb_x + rng.uniform(-7.0, 7.0)
                ty = sb_y + (4.5 if idx % 2 == 0 else -4.0)
                spd = rng.uniform(2.3, 3.4)
                yaw = math.atan2(ty - y, tx - x)
                self._add_agent(
                    DynamicAgent(
                        agent_id=f"chaos_stray_dog_{idx+1}",
                        kind="dog",
                        level="G",
                        x=x,
                        y=y,
                        z=self.podium_z,
                        vx=math.cos(yaw) * spd,
                        vy=math.sin(yaw) * spd,
                        yaw=yaw,
                        radius=0.25,
                        height=0.65,
                        speed_pref=spd,
                        target_x=tx,
                        target_y=ty,
                        color_rgb=(146, 64, 14),
                    ),
                    ["chaos_pack_dog", 0, 1, 1.5, sb_x, sb_y, 0.0],
                )

    def _update_time_chaos(self, sim_time_s: float) -> None:
        """Update time-windowed chaos states (DG blackout, fire drill, cellular glitch)."""
        if "DG_POWER_CUT_B1_BLACKOUT" in self.chaos_events:
            # 8s DG transfer windows: 40..48s, 160..168s (and every 120s cycle thereafter)
            mod_t = sim_time_s % 120.0
            self.b1_blackout_active = sim_time_s >= 40.0 and (40.0 <= mod_t <= 48.0)
            self.b1_ambient_lux = 2.0 if self.b1_blackout_active else self.base_b1_lux
        else:
            self.b1_blackout_active = False
            self.b1_ambient_lux = self.base_b1_lux

        if "FALSE_FIRE_ALARM_DRILL" in self.chaos_events:
            self.fire_drill_active = 200.0 <= sim_time_s <= 215.0
        else:
            self.fire_drill_active = False

        if "CELLULAR_TOWER_GLITCH" in self.chaos_events:
            self.cellular_glitch_active = 90.0 <= sim_time_s <= 120.0
        else:
            self.cellular_glitch_active = False

    def _pick_next_target(self, a: DynamicAgent, m: list[Any]) -> None:
        """O(1) next-waypoint selection tailored to each agent's role & floor level."""
        rng = self.rng
        subrole = m[0]

        if subrole == "jogger":
            nxt = (m[1] + 1) % len(self._CENTRAL_PARK_LOOP)
            m[1] = nxt
            a.target_x, a.target_y = self._CENTRAL_PARK_LOOP[nxt]
        elif subrole == "stroller":
            if rng.random() < 0.14:
                a.wait_s = rng.uniform(2.0, 5.5)
            if self.fire_drill_active:
                # Residents gather in central park open assembly ground during fire drill
                a.target_x = rng.uniform(126.0, 178.0)
                a.target_y = rng.uniform(116.0, 160.0)
            else:
                a.target_x, a.target_y = self._sample_podium_point()
        elif subrole == "b1_walker":
            if rng.random() < 0.5:
                a.target_x, a.target_y = rng.choice(self._tower_b1_lifts)
            else:
                a.target_x = rng.uniform(36.0, 256.0)
                a.target_y = rng.choice((96.0, 134.0, 146.0, 182.0))
        elif subrole in ("f12_walker", "f12_kid", "f12_trolley"):
            a.target_x = rng.choice((3.5, 9.5, 14.0, 18.5, 24.5))
            a.target_y = m[5]
            if subrole == "f12_walker" and rng.random() < 0.35:
                a.wait_s = rng.uniform(1.5, 4.0)
        elif subrole in ("kids_zone", "park_kid", "lobby_kid", "chaos_kid"):
            ax, ay = m[4], m[5]
            span = 11.0 if subrole != "park_kid" else 22.0
            tx = ax + rng.uniform(-span, span)
            ty = ay + rng.uniform(-span * 0.75, span * 0.75)
            if not self._inside_g_obstacle(tx, ty, margin=0.6):
                a.target_x, a.target_y = tx, ty
            else:
                a.target_x, a.target_y = ax, ay
        elif subrole == "perim_suv":
            nxt = (m[1] + 1) % len(self._PERIMETER_LOOP_CW)
            m[1] = nxt
            a.target_x, a.target_y = self._PERIMETER_LOOP_CW[nxt]
        elif subrole == "b1_cruise_suv":
            nxt = (m[1] + 1) % len(self._B1_AISLE_LOOP)
            m[1] = nxt
            a.target_x, a.target_y = self._B1_AISLE_LOOP[nxt]
        elif subrole in ("b1_bay_suv", "chaos_rev_suv"):
            bx, by = m[4], m[5]
            rev_dir = m[2]
            if a.reversing:
                # Reached aisle edge -> pause briefly then pull back into parking bay
                a.reversing = False
                a.headlight_glare = (subrole == "chaos_rev_suv")
                a.target_x = bx
                a.target_y = by
                a.wait_s = rng.uniform(1.0, 2.5) if subrole == "chaos_rev_suv" else rng.uniform(2.0, 5.0)
            else:
                # Back out from bay into B1 aisle with active reverse + headlight glare!
                a.reversing = True
                a.headlight_glare = True
                a.target_x = bx
                a.target_y = by + rev_dir * (5.2 if subrole == "b1_bay_suv" else 4.8)
                a.wait_s = rng.uniform(0.6, 1.8) if subrole == "chaos_rev_suv" else rng.uniform(3.0, 9.0)
        elif subrole == "delivery_scooter":
            a.wait_s = rng.uniform(2.0, 7.0)
            stops = ((194.0, 18.0), (204.0, 18.5), (188.0, 16.5), (226.0, 16.0), (92.0, 18.5), (270.0, 42.0))
            tx, ty = rng.choice(stops)
            a.target_x = tx + rng.uniform(-3.0, 3.0)
            a.target_y = ty + rng.uniform(-1.5, 2.0)
        elif subrole == "chaos_gate_scooter":
            a.wait_s = rng.uniform(1.0, 3.5)
            a.target_x = rng.uniform(196.0, 204.0)
            a.target_y = rng.uniform(16.0, 24.0)
        elif subrole == "stray_dog":
            ax, ay = m[4], m[5]
            a.target_x = ax + rng.uniform(-14.0, 14.0)
            a.target_y = ay + rng.uniform(-10.0, 10.0)
        elif subrole == "chaos_pack_dog":
            sb_x, sb_y = m[4], m[5]
            a.target_x = sb_x + rng.uniform(-9.0, 9.0)
            a.target_y = sb_y + (4.8 if a.y < sb_y else -4.2)
            m[3] = rng.uniform(1.2, 2.6)  # immediate dart energy
        elif subrole == "g_trolley":
            nxt = (m[1] + 1) % len(self._tower_lobbies)
            m[1] = nxt
            lx, ly = self._tower_lobbies[nxt]
            a.target_x = lx
            a.target_y = ly + (3.5 if ly < 140.0 else -3.5)
            a.wait_s = rng.uniform(1.5, 3.5)
        elif subrole == "b1_trolley":
            if m[2] > 0:
                # Reached OWC waste bay -> head back to a tower core
                m[2] = -1
                nxt = (m[1] + 1) % len(self._tower_b1_lifts)
                m[1] = nxt
                a.target_x, a.target_y = self._tower_b1_lifts[nxt]
            else:
                # Reached tower lift -> haul to OWC bay
                m[2] = 1
                a.target_x, a.target_y = self._owc_xy
            a.wait_s = rng.uniform(1.5, 3.5)
        elif subrole == "guard_beat":
            ax, ay = m[4], m[5]
            a.target_x = ax + rng.uniform(-6.0, 6.0)
            a.target_y = ay + rng.uniform(-4.0, 4.0)
            a.wait_s = rng.uniform(2.5, 6.0)

    def step(
        self,
        dt: float,
        sim_time_s: float,
        robot_obstacles: list[tuple[str, float, float, float]] | None = None,
    ) -> dict[str, Any]:
        """Advance all 1,000+ living agents in O(N) time and rebuild the SpatialHashGrid."""
        t0 = time.perf_counter()
        self.sim_time_s = sim_time_s
        self._tick_count += 1
        self._update_time_chaos(sim_time_s)

        sqrt = math.sqrt
        atan2 = math.atan2
        floor = math.floor
        rng_random = self.rng.random
        cells = self.grid._cells
        inv_cell = self.grid._inv_cell
        new_cells: dict[tuple[str, int, int], list[DynamicAgent]] = {}
        new_cells_get = new_cells.get

        tent_active = "FESTIVAL_TENT_BLOCKAGE" in self.chaos_events
        tanker_active = "WATER_TANKER_FIRE_LANE" in self.chaos_events
        tick_mod = self._tick_count & 3
        yaw_mod = self._tick_count & 1
        reversing_suvs = 0
        monsoon_damp = 0.88 if self.monsoon else 1.0
        max_gx = self.width_x - 8.0
        max_gy = self.depth_y - 7.0
        max_bx = self.width_x - 14.0
        max_by = self.depth_y - 24.0
        speed_breakers = self._speed_breakers

        agents = self.agents
        meta = self._meta

        for i, a in enumerate(agents):
            kind = a.kind
            if a.reversing and kind == "suv":
                reversing_suvs += 1

            # 1. Pause / chat / parked wait countdown
            ws = a.wait_s
            if ws > 0.0:
                a.wait_s = ws - dt
                a.vx = 0.0
                a.vy = 0.0
                lvl = a.level
                ax_c = a.x * inv_cell
                ay_c = a.y * inv_cell
                key = (lvl, int(ax_c) if ax_c >= 0.0 else floor(ax_c), int(ay_c) if ay_c >= 0.0 else floor(ay_c))
                bkt = new_cells_get(key)
                if bkt is None:
                    new_cells[key] = [a]
                else:
                    bkt.append(a)
                continue

            m = meta[i]
            ax = a.x
            ay = a.y
            # 2. Target vector & waypoint transitions
            dx = a.target_x - ax
            dy = a.target_y - ay
            dist_sq = dx * dx + dy * dy
            arrive_sq = 4.84 if kind == "suv" else (1.96 if kind == "scooter" else 1.0)
            target_changed = False
            if dist_sq <= arrive_sq:
                self._pick_next_target(a, m)
                dx = a.target_x - ax
                dy = a.target_y - ay
                dist_sq = dx * dx + dy * dy
                target_changed = True

            inv_dist = (1.0 / sqrt(dist_sq)) if dist_sq > 1e-9 else 10000.0
            ux = dx * inv_dist
            uy = dy * inv_dist

            # 3. Kind-specific realistic speed & burst/erratic steering
            spd = a.speed_pref * monsoon_damp
            lvl = a.level
            if kind == "child":
                if m[3] > 0.0:
                    m[3] -= dt
                    spd = min(3.2, a.speed_pref * 1.95)
                elif rng_random() < (0.09 if m[0] == "chaos_kid" else 0.035) * dt:
                    m[3] = 1.6 + rng_random() * 1.2
                    self._pick_next_target(a, m)
                    target_changed = True
            elif kind == "dog":
                if m[3] > 0.0:
                    m[3] -= dt
                    spd = min(3.6, a.speed_pref * 1.65)
                elif rng_random() < 0.08 * dt:
                    m[3] = 1.2 + rng_random() * 1.3
                    self._pick_next_target(a, m)
                    target_changed = True
                jitter = (rng_random() - 0.5) * 0.45
                ux, uy = ux - uy * jitter, uy + ux * jitter
                n2 = ux * ux + uy * uy
                if n2 > 1e-9:
                    inv_n = 1.0 / sqrt(n2)
                    ux *= inv_n
                    uy *= inv_n
            elif kind == "suv" and lvl == "G":
                for sbx, sby in speed_breakers:
                    if -6.0 < ax - sbx < 6.0 and -6.0 < ay - sby < 6.0:
                        if spd > 1.6:
                            spd = 1.6
                        break
                if tanker_active and 267.0 < ax < 279.0 and 110.0 < ay < 130.0 and spd > 1.4:
                    spd = 1.4

            # 4. Sampled O(1) local neighbor avoidance via previous SpatialHashGrid cell
            sep_x = 0.0
            sep_y = 0.0
            if (i & 3) == tick_mod and lvl != "F12":
                bucket = cells.get((lvl, int(ax * inv_cell), int(ay * inv_cell)))
                if bucket is not None:
                    ar = a.radius
                    checked = 0
                    for nb in bucket:
                        if nb is a:
                            continue
                        ndx = ax - nb.x
                        ndy = ay - nb.y
                        min_d = ar + nb.radius + 0.55
                        d2 = ndx * ndx + ndy * ndy
                        if 1e-6 < d2 < min_d * min_d:
                            d = sqrt(d2)
                            push = (min_d - d) * 1.2 / d
                            sep_x += ndx * push
                            sep_y += ndy * push
                        checked += 1
                        if checked >= 4:
                            break

            if robot_obstacles:
                ar = a.radius
                yield_margin = 1.65 if kind in ("suv", "scooter") else 0.95
                for rlvl, rx, ry, rr in robot_obstacles:
                    if rlvl != lvl:
                        continue
                    ndx = ax - rx
                    ndy = ay - ry
                    min_d = ar + rr + yield_margin
                    d2 = ndx * ndx + ndy * ndy
                    if 1e-6 < d2 < min_d * min_d:
                        d = sqrt(d2)
                        # Human drivers/riders/walkers see glowing 95cm robots: slow down & steer around
                        if (rx - ax) * ux + (ry - ay) * uy > 0.0:
                            spd *= max(0.15, (d - (ar + rr)) / max(0.4, yield_margin))
                        push = (min_d - d) * 2.8 / d
                        sep_x += ndx * push
                        sep_y += ndy * push

            vx = ux * spd + sep_x
            vy = uy * spd + sep_y
            v_sq = vx * vx + vy * vy
            max_v = max(0.8, spd * 1.25)
            if v_sq > max_v * max_v:
                scale = max_v / sqrt(v_sq)
                vx *= scale
                vy *= scale

            nx = ax + vx * dt
            ny = ay + vy * dt

            # 5. Respect chaos static obstacles & level boundaries cleanly
            if lvl == "G":
                if tent_active:
                    tdx = nx - 145.0
                    tdy = ny - 88.0
                    tr = 9.3 + a.radius
                    td2 = tdx * tdx + tdy * tdy
                    if td2 < tr * tr:
                        td = sqrt(td2) if td2 > 1e-6 else 1.0
                        nx = 145.0 + (tdx / td) * tr
                        ny = 88.0 + (tdy / td) * tr
                if tanker_active:
                    kdx = nx - 273.0
                    kdy = ny - 120.0
                    kr = 4.05 + a.radius
                    if kdx * kdx + kdy * kdy < kr * kr:
                        nx = 273.0 - kr
                if nx < 8.0:
                    nx = 8.0
                elif nx > max_gx:
                    nx = max_gx
                if ny < 7.0:
                    ny = 7.0
                elif ny > max_gy:
                    ny = max_gy
                key = ("G", int(nx * inv_cell), int(ny * inv_cell))
            elif lvl == "B1":
                if nx < 14.0:
                    nx = 14.0
                elif nx > max_bx:
                    nx = max_bx
                if ny < 24.0:
                    ny = 24.0
                elif ny > max_by:
                    ny = max_by
                key = ("B1", int(nx * inv_cell), int(ny * inv_cell))
            else:  # F12 corridor
                if nx < 1.8:
                    nx = 1.8
                elif nx > 26.2:
                    nx = 26.2
                ny = m[5]
                key = ("F12", int(nx * inv_cell), floor(ny * inv_cell))

            a.x = nx
            a.y = ny
            a.vx = vx
            a.vy = vy
            if not a.reversing and v_sq > 0.0025 and (target_changed or (i & 1) == yaw_mod):
                a.yaw = atan2(vy, vx)

            bkt = new_cells_get(key)
            if bkt is None:
                new_cells[key] = [a]
            else:
                bkt.append(a)

        # 6. Swap fresh SpatialHashGrid cells in O(1)
        self.grid._cells = new_cells
        self.last_step_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "sim_time_s": round(sim_time_s, 2),
            "total_agents": len(agents),
            "b1_blackout_active": self.b1_blackout_active,
            "b1_ambient_lux": self.b1_ambient_lux,
            "fire_drill_active": self.fire_drill_active,
            "cellular_glitch_active": self.cellular_glitch_active,
            "reversing_suvs": reversing_suvs,
            "step_ms": round(self.last_step_ms, 3),
        }

    def query_nearby(self, level: str, x: float, y: float, radius: float) -> list[DynamicAgent]:
        """O(k) SpatialHashGrid query for dynamic agents within `radius` meters of (x, y)."""
        return self.grid.query(level, x, y, radius)

    def get_surface_friction(self, level: str, x: float, y: float) -> float:
        """Return local floor traction coefficient mu (drops to 0.19 on wet mopped granite!)."""
        for sz in self.slick_zones:
            if sz["level"] == level:
                dx = x - sz["x"]
                dy = y - sz["y"]
                if dx * dx + dy * dy <= sz["radius"] * sz["radius"]:
                    return float(sz["mu"])
        if self.monsoon and level == "G":
            return 0.24
        if level == "B1":
            return 0.72
        return 0.85

    def get_ambient_lux(self, level: str) -> float:
        """Return effective ambient illumination lux for the given floor level."""
        if level == "B1":
            return self.b1_ambient_lux
        if level == "F12":
            return 420.0
        preset = self.society["lighting_presets"].get(self.lighting_key, {"sun_lux": 50000})
        return float(preset["sun_lux"])

    def get_static_hazard_objects(self, level: str | None = None) -> list[WorldObject]:
        """Convert active static chaos hazards into perception WorldObjects."""
        objs: list[WorldObject] = []
        for hz in self.static_hazards:
            if level is not None and hz["level"] != level:
                continue
            objs.append(
                WorldObject(
                    obj_id=hz["id"],
                    label=hz["label"],
                    semantic_id=int(hz["semantic_id"]),
                    level=hz["level"],
                    x=float(hz["x"]),
                    y=float(hz["y"]),
                    width=float(hz["width"]),
                    height=float(hz["height"]),
                    rgb=tuple(hz["rgb"]),
                    traversable=False,
                )
            )
        return objs

    def get_stats(self) -> dict[str, Any]:
        """Return full population breakdown, chaos flags, and spatial-hash performance stats."""
        by_kind: dict[str, int] = {}
        by_level: dict[str, int] = {"G": 0, "B1": 0, "F12": 0}
        reversing_suvs = 0
        for a in self.agents:
            by_kind[a.kind] = by_kind.get(a.kind, 0) + 1
            by_level[a.level] = by_level.get(a.level, 0) + 1
            if a.kind == "suv" and a.reversing:
                reversing_suvs += 1

        return {
            "total_agents": len(self.agents),
            "by_kind": by_kind,
            "by_level": by_level,
            "lighting_key": self.lighting_key,
            "monsoon": self.monsoon,
            "chaos_events": sorted(self.chaos_events),
            "b1_blackout_active": self.b1_blackout_active,
            "b1_ambient_lux": self.b1_ambient_lux,
            "fire_drill_active": self.fire_drill_active,
            "cellular_glitch_active": self.cellular_glitch_active,
            "broken_lift_towers": sorted(self.broken_lift_towers),
            "blocked_zones_count": len(self.blocked_zones),
            "static_hazards_count": len(self.static_hazards),
            "slick_zones_count": len(self.slick_zones),
            "reversing_suvs": reversing_suvs,
            "grid_cell_size_m": self.grid.cell_size,
            "grid_populated_cells": self.grid.populated_cells,
            "last_step_ms": round(self.last_step_ms, 3),
        }
