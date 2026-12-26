"""
Realistic 6-Zone Indian Gated-Society Dynamic World Engine (v5)
for DeccanHeights_Sim Memory-RL Driving Brain & Closed-Loop Verification.

Single source of truth: `config/indian_society_v5_catalog.json`
  - All 45 semantic classes (0..44)
  - All 14 rough-to-smooth Indian flooring materials (mu 0.16..0.90, bump 0..20 mm)
  - All 8 extreme lighting & weather regimes (45C noon glare, sunset glare,
    HDR ramp shock, monsoon storm, B1 flicker, night patrol, SUV highbeam glare,
    DG blackout)
  - All 6 stitched society zones:
      1. `zone_1_gate_retail`       — Main Gate, Barricades, Tanker, Supermarket Forecourt
      2. `zone_2_driveway_owc`      — Perimeter Pavers, Broken Rough Pavers, Mini-Truck, OWC Yard
      3. `zone_3_podium_kids_park`  — Central Podium, Silent Golf Cart, Ball+Child Reflex, Leash, Pigeons
      4. `zone_4_clubhouse_stairs`  — Wet Granite, Pool Deck & Staircase Cliffs, Frameless Glass Door
      5. `zone_5_double_basement`   — Double Cellar B1/B2, 1:10 Ramp, Soapy Carwash, Cat Dart, Blackout
      6. `zone_6_tower_lift_f12`    — Working Service Lift (0-deg Reverse Exit) -> F12 Renovation Corridor

Key v5 Additions Over v4:
  - Rolling Football/Cricket Ball + Delayed Child-Chasing-Ball Reflex (0.8..1.5s)
  - Motorcycles, Thin-Spoke Bicycles, 11cm Skateboards, Silent Golf Carts, Wheelchairs/Prams
  - Dustbins, Mud Tree Pots (spilled soil slip ring), Scattered Chappals, 20L Bisleri Cans,
    Renovation Ladders/Cement, Sleeping Dogs (0.25m low mound)
  - Harmless Pigeon Flock (takes off calmly at <2.5m — must NOT trigger panic braking!)
  - Open Staircase / Pool / 15cm Curb Cliff Drop-offs (`stair_cliff_nogo`, 4 downward cliff sensors)
  - Explicit Radial Closing Velocity per Radar Sector (honest range-rate / tracked velocity)
  - Fast 2D Grid A* Local Detour Planner around static blockages, cliffs, and Rangolis

Pure Python standard library only (zero external runtime dependencies).
"""

from __future__ import annotations

import heapq
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
V5_CATALOG_PATH = ROOT_DIR / "config" / "indian_society_v5_catalog.json"

ALL_ZONES_V5: tuple[str, ...] = (
    "zone_1_gate_retail",
    "zone_2_driveway_owc",
    "zone_3_podium_kids_park",
    "zone_4_clubhouse_stairs",
    "zone_5_double_basement",
    "zone_6_tower_lift_f12",
)

ALL_LIGHTING_REGIMES_V5: tuple[str, ...] = (
    "summer_45c_high_noon",
    "sunset_blinding_glare",
    "hdr_ramp_shock",
    "monsoon_storm_overcast",
    "basement_low_light_flicker",
    "night_patrol_streetlamps",
    "night_suv_highbeam_glare",
    "dg_blackout_robot_led",
)

# Normalized semantic danger encoding for radar sectors
DANGER_NONE = 0.0
DANGER_BUMP = -0.25
DANGER_CULTURAL_OR_GROUND = -0.50
DANGER_STATIC = 0.25
DANGER_VEHICLE = 0.50
DANGER_HUMAN_ADULT = 0.75
DANGER_VULNERABLE_DYNAMIC = 1.00

_CACHED_CATALOG: dict[str, Any] | None = None


def load_v5_catalog() -> dict[str, Any]:
    """Load and cache `config/indian_society_v5_catalog.json`."""
    global _CACHED_CATALOG
    if _CACHED_CATALOG is not None:
        return _CACHED_CATALOG
    if V5_CATALOG_PATH.exists():
        try:
            _CACHED_CATALOG = json.loads(V5_CATALOG_PATH.read_text(encoding="utf-8"))
            return _CACHED_CATALOG
        except Exception:
            pass
    _CACHED_CATALOG = {}
    return _CACHED_CATALOG


# ---------------------------------------------------------------------------
# Fast 2D Geometry Primitives
# ---------------------------------------------------------------------------


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _wrap_angle(ang: float) -> float:
    return (ang + math.pi) % (2.0 * math.pi) - math.pi


def _orient(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _on_segment(ax: float, ay: float, bx: float, by: float, px: float, py: float) -> bool:
    return (
        min(ax, bx) - 1e-9 <= px <= max(ax, bx) + 1e-9
        and min(ay, by) - 1e-9 <= py <= max(ay, by) + 1e-9
    )


def segment_intersects_segment(
    p1x: float,
    p1y: float,
    p2x: float,
    p2y: float,
    q1x: float,
    q1y: float,
    q2x: float,
    q2y: float,
) -> bool:
    o1 = _orient(p1x, p1y, p2x, p2y, q1x, q1y)
    o2 = _orient(p1x, p1y, p2x, p2y, q2x, q2y)
    o3 = _orient(q1x, q1y, q2x, q2y, p1x, p1y)
    o4 = _orient(q1x, q1y, q2x, q2y, p2x, p2y)
    if (o1 > 0.0 and o2 < 0.0 or o1 < 0.0 and o2 > 0.0) and (
        o3 > 0.0 and o4 < 0.0 or o3 < 0.0 and o4 > 0.0
    ):
        return True
    if abs(o1) < 1e-9 and _on_segment(p1x, p1y, p2x, p2y, q1x, q1y):
        return True
    if abs(o2) < 1e-9 and _on_segment(p1x, p1y, p2x, p2y, q2x, q2y):
        return True
    if abs(o3) < 1e-9 and _on_segment(q1x, q1y, q2x, q2y, p1x, p1y):
        return True
    if abs(o4) < 1e-9 and _on_segment(q1x, q1y, q2x, q2y, p2x, p2y):
        return True
    return False


def point_to_segment_closest(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> tuple[float, float, float]:
    abx = bx - ax
    aby = by - ay
    ab_len_sq = abx * abx + aby * aby
    if ab_len_sq < 1e-10:
        return (math.hypot(px - ax, py - ay), ax, ay)
    t = _clamp(((px - ax) * abx + (py - ay) * aby) / ab_len_sq, 0.0, 1.0)
    cx = ax + t * abx
    cy = ay + t * aby
    return (math.hypot(px - cx, py - cy), cx, cy)


def circle_aabb_intersects(
    cx: float, cy: float, r: float, x0: float, y0: float, x1: float, y1: float
) -> bool:
    nx = max(x0, min(cx, x1))
    ny = max(y0, min(cy, y1))
    dx = cx - nx
    dy = cy - ny
    return (dx * dx + dy * dy) < (r * r)


def point_to_aabb_distance(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float:
    if x0 <= px <= x1 and y0 <= py <= y1:
        return 0.0
    nx = max(x0, min(px, x1))
    ny = max(y0, min(py, y1))
    return math.hypot(px - nx, py - ny)


def ray_aabb_distance(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    max_range: float,
) -> float:
    tmin = 0.0
    tmax = max_range
    if abs(dx) < 1e-9:
        if ox < x0 or ox > x1:
            return max_range
    else:
        inv_dx = 1.0 / dx
        tx1 = (x0 - ox) * inv_dx
        tx2 = (x1 - ox) * inv_dx
        if tx1 > tx2:
            tx1, tx2 = tx2, tx1
        tmin = max(tmin, tx1)
        tmax = min(tmax, tx2)
        if tmax < tmin:
            return max_range

    if abs(dy) < 1e-9:
        if oy < y0 or oy > y1:
            return max_range
    else:
        inv_dy = 1.0 / dy
        ty1 = (y0 - oy) * inv_dy
        ty2 = (y1 - oy) * inv_dy
        if ty1 > ty2:
            ty1, ty2 = ty2, ty1
        tmin = max(tmin, ty1)
        tmax = min(tmax, ty2)
        if tmax < tmin:
            return max_range

    return tmin if tmin >= 0.0 else max_range


def ray_circle_distance(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    cx: float,
    cy: float,
    r: float,
    max_range: float,
) -> float:
    fx = ox - cx
    fy = oy - cy
    b = fx * dx + fy * dy
    c = fx * fx + fy * fy - r * r
    if c <= 0.0:
        return 0.0
    if b > 0.0:
        return max_range
    disc = b * b - c
    if disc < 0.0:
        return max_range
    t = -b - math.sqrt(disc)
    return t if 0.0 <= t <= max_range else max_range


def ray_obb_distance(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    cx: float,
    cy: float,
    yaw: float,
    half_length: float,
    half_width: float,
    max_range: float,
) -> float:
    c = math.cos(-yaw)
    s = math.sin(-yaw)
    rx = ox - cx
    ry = oy - cy
    lox = rx * c - ry * s
    loy = rx * s + ry * c
    ldx = dx * c - dy * s
    ldy = dx * s + dy * c
    return ray_aabb_distance(
        lox, loy, ldx, ldy, -half_length, -half_width, half_length, half_width, max_range
    )


def ray_segment_distance(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    max_range: float,
) -> float:
    """2D ray (ox, oy) + t*(dx, dy) intersection distance against segment AB."""
    v1x = ox - ax
    v1y = oy - ay
    v2x = bx - ax
    v2y = by - ay
    v3x = -dy
    v3y = dx
    dot = v2x * v3x + v2y * v3y
    if abs(dot) < 1e-9:
        return max_range
    t1 = (v2x * v1y - v2y * v1x) / dot
    t2 = (v1x * v3x + v1y * v3y) / dot
    if 0.0 <= t1 <= max_range and 0.0 <= t2 <= 1.0:
        return t1
    return max_range


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class WallBox:
    wall_id: str
    x0: float
    y0: float
    x1: float
    y1: float
    semantic_id: int = 0
    active: bool = True


@dataclass
class CliffZone:
    """Open staircase, pool deck, or 15 cm curb cliff hazard (class 44: stair_cliff_nogo)."""

    cliff_id: str
    x0: float
    y0: float
    x1: float
    y1: float
    drop_cm: float = 18.0
    label: str = "stair_cliff_nogo"


@dataclass
class FloorZone:
    zone_id: str
    material_key: str
    x0: float
    y0: float
    x1: float
    y1: float
    dry_friction: float
    wet_friction: float
    bump_mm: float = 1.0
    ramp_grade_pct: float = 0.0
    is_hdr_portal: bool = False
    ambient_lux: float = 50000.0


@dataclass
class WeatherState:
    regime: str
    lux: float
    wetness: float
    rain: float
    dust: float
    glare: float
    robot_led: bool
    highbeam: bool
    ambient_c: float


@dataclass
class HazardActorV5:
    entity_id: str
    kind: str
    semantic_id: int
    x: float
    y: float
    z: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    yaw: float = 0.0
    radius: float = 0.30
    height: float = 1.60
    safety_bubble_m: float = 0.70
    danger_code: float = DANGER_STATIC
    traversable: bool = False
    camera_transparent: bool = False
    ultrasonic_detectable: bool = True
    is_cultural_nogo: bool = False
    is_bump: bool = False
    is_puddle: bool = False
    is_dynamic: bool = False
    is_harmless_fauna: bool = False
    is_rolling_ball: bool = False
    thin_spoke_noise: bool = False
    headlight_glare: bool = False
    behavior_state: str = "STATIC"
    speed_pref: float = 0.0
    home_x: float = 0.0
    home_y: float = 0.0
    target_x: float = 0.0
    target_y: float = 0.0
    phase: float = 0.0
    trigger_dist: float = 4.5
    half_length: float = 0.0
    half_width: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def point_distance_and_hit(self, rx: float, ry: float, robot_r: float) -> tuple[float, bool]:
        dx = rx - self.x
        dy = ry - self.y
        if self.half_length > 0.0 and self.half_width > 0.0:
            c = math.cos(-self.yaw)
            s = math.sin(-self.yaw)
            lx = dx * c - dy * s
            ly = dx * s + dy * c
            ex = max(0.0, abs(lx) - self.half_length)
            ey = max(0.0, abs(ly) - self.half_width)
            edge_dist = math.hypot(ex, ey) - robot_r
            return (edge_dist, edge_dist < 0.0)
        edge_dist = math.hypot(dx, dy) - (self.radius + robot_r)
        return (edge_dist, edge_dist < 0.0)


@dataclass
class PetLeashPairV5:
    pair_id: str
    owner_id: str
    dog_id: str
    leash_length_m: float = 2.2
    active: bool = True


@dataclass
class BallChildReflexPair:
    """Rolling football/cricket ball followed 0.8..1.5s later by a sprinting human_child!"""

    pair_id: str
    ball_id: str
    child_id: str
    delay_s: float = 1.05
    triggered: bool = False
    elapsed_since_ball_s: float = 0.0
    child_launched: bool = False


@dataclass
class SafetyGrillDoorV5:
    door_id: str
    hinge_x: float
    hinge_y: float
    leaf_length_m: float = 0.72
    closed_yaw: float = 0.0
    open_delta_rad: float = 1.05
    current_frac: float = 0.25
    trigger_dist_m: float = 4.2
    swing_speed: float = 0.85
    state: str = "CLOSED"
    hold_timer_s: float = 0.0

    def center_and_yaw(self) -> tuple[float, float, float]:
        ang = self.closed_yaw + self.current_frac * self.open_delta_rad
        cx = self.hinge_x + math.cos(ang) * (self.leaf_length_m * 0.5)
        cy = self.hinge_y + math.sin(ang) * (self.leaf_length_m * 0.5)
        return (cx, cy, ang)


@dataclass
class GlassDoorObstacleV5:
    door_id: str
    x: float
    y: float
    half_width: float = 1.9
    thickness: float = 0.08
    axis: str = "y"
    open_frac: float = 0.0
    state: str = "CLOSED"
    wait_accum_s: float = 0.0
    required_stop_s: float = 0.50

    def is_blocking(self) -> bool:
        return self.open_frac < 0.85

    def box(self) -> tuple[float, float, float, float]:
        if self.axis == "y":
            return (
                self.x - self.thickness * 0.5,
                self.y - self.half_width,
                self.x + self.thickness * 0.5,
                self.y + self.half_width,
            )
        return (
            self.x - self.half_width,
            self.y - self.thickness * 0.5,
            self.x + self.half_width,
            self.y + self.thickness * 0.5,
        )


@dataclass
class ServiceLiftStateMachineV5:
    cabin_x0: float
    cabin_y0: float
    cabin_x1: float
    cabin_y1: float
    door_x: float
    door_y_center: float
    door_half_width: float = 0.62
    state: str = "CLOSED"
    door_open_frac: float = 0.0
    state_timer_s: float = 0.0
    open_hold_s: float = 12.0
    open_duration_s: float = 1.4
    close_duration_s: float = 1.8
    closed_wait_s: float = 0.9
    hall_call_triggered: bool = False

    @property
    def is_passable(self) -> bool:
        return self.door_open_frac >= 0.82

    def robot_inside_cabin(self, rx: float, ry: float) -> bool:
        return (self.cabin_x0 <= rx <= self.cabin_x1) and (self.cabin_y0 <= ry <= self.cabin_y1)

    def step(self, dt: float, rx: float, ry: float) -> None:
        dist_door = math.hypot(rx - self.door_x, ry - self.door_y_center)
        if dist_door < 3.6 or self.robot_inside_cabin(rx, ry):
            self.hall_call_triggered = True
        self.state_timer_s += dt
        if self.state == "CLOSED":
            self.door_open_frac = 0.0
            if self.hall_call_triggered and self.state_timer_s >= self.closed_wait_s:
                self.state = "OPENING"
                self.state_timer_s = 0.0
        elif self.state == "OPENING":
            self.door_open_frac = min(1.0, self.state_timer_s / max(0.2, self.open_duration_s))
            if self.door_open_frac >= 1.0:
                self.state = "OPEN"
                self.state_timer_s = 0.0
        elif self.state == "OPEN":
            self.door_open_frac = 1.0
            crossing = abs(rx - self.door_x) < 0.95 and abs(ry - self.door_y_center) < 0.95
            if not crossing and self.state_timer_s >= self.open_hold_s:
                self.state = "CLOSING"
                self.state_timer_s = 0.0
        elif self.state == "CLOSING":
            if dist_door < 1.45:
                self.state = "OPENING"
                self.state_timer_s = self.door_open_frac * self.open_duration_s
                return
            self.door_open_frac = max(0.0, 1.0 - self.state_timer_s / max(0.2, self.close_duration_s))
            if self.door_open_frac <= 0.0:
                self.state = "CLOSED"
                self.state_timer_s = 0.0
                self.hall_call_triggered = False

    def door_box(self) -> tuple[float, float, float, float] | None:
        if self.is_passable:
            return None
        return (
            self.door_x - 0.07,
            self.door_y_center - self.door_half_width,
            self.door_x + 0.07,
            self.door_y_center + self.door_half_width,
        )


@dataclass
class ZoneConfigV5:
    zone_name: str
    level: str
    width_m: float
    height_m: float
    start_x: float
    start_y: float
    start_yaw: float
    waypoints: list[tuple[float, float]]
    speed_cap_mps: float
    weather: WeatherState
    blackout_scheduled_s: float | None
    blackout_duration_s: float
    bidirectional_start: bool
    grid_resolution_m: float = 0.40
    static_inflate_m: float = 0.44


# ---------------------------------------------------------------------------
# Fast 2D Grid A* Local Detour Planner (Nav2-Style Static/Cultural Costmap)
# ---------------------------------------------------------------------------


class LocalAStarDetourPlanner:
    """
    Lightweight 2D grid A* planner around static blockages (walls, barricades,
    water tankers, mini-trucks, parked vehicles, renovation clutter, mud pots,
    stair/pool cliffs, and Rangoli no-go zones).

    Outputs a clean lookahead subgoal 3.0..5.0 m ahead so the robot NEVER gets
    trapped behind wide barricades or wanders into cliffs / Rangolis!
    """

    _NEIGHBORS: tuple[tuple[int, int, float], ...] = (
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, 1.41421356),
        (1, -1, 1.41421356),
        (-1, 1, 1.41421356),
        (-1, -1, 1.41421356),
    )

    def __init__(self, width_m: float, height_m: float, resolution_m: float = 0.40):
        self.width_m = width_m
        self.height_m = height_m
        self.res = resolution_m
        self.nx = max(4, int(math.ceil(width_m / resolution_m)))
        self.ny = max(4, int(math.ceil(height_m / resolution_m)))
        # Cost grid: 0.0 = free, >0.0 = soft inflation cost, >=100.0 = hard blocked
        self.cost_grid: list[float] = [0.0] * (self.nx * self.ny)
        self._cached_path: list[tuple[float, float]] = []
        self._cached_goal: tuple[float, float] = (0.0, 0.0)
        self._last_plan_t: float = -999.0

    def _to_cell(self, x: float, y: float) -> tuple[int, int]:
        ix = max(0, min(self.nx - 1, int(x / self.res)))
        iy = max(0, min(self.ny - 1, int(y / self.res)))
        return (ix, iy)

    def _to_world(self, ix: int, iy: int) -> tuple[float, float]:
        return ((ix + 0.5) * self.res, (iy + 0.5) * self.res)

    def _mark_box(self, x0: float, y0: float, x1: float, y1: float, hard_pad: float, soft_pad: float) -> None:
        ix0, iy0 = self._to_cell(x0 - soft_pad, y0 - soft_pad)
        ix1, iy1 = self._to_cell(x1 + soft_pad, y1 + soft_pad)
        nx = self.nx
        grid = self.cost_grid
        res = self.res
        for iy in range(iy0, iy1 + 1):
            cy = (iy + 0.5) * res
            row_off = iy * nx
            for ix in range(ix0, ix1 + 1):
                cx = (ix + 0.5) * res
                d = point_to_aabb_distance(cx, cy, x0, y0, x1, y1)
                idx = row_off + ix
                if d <= hard_pad:
                    grid[idx] = 100.0
                elif d <= soft_pad and grid[idx] < 100.0:
                    c = 3.5 * (1.0 - (d - hard_pad) / max(0.05, soft_pad - hard_pad))
                    if c > grid[idx]:
                        grid[idx] = c

    def _mark_actor(self, a: HazardActorV5, hard_pad: float, soft_pad: float) -> None:
        reach = (max(a.half_length, a.half_width) if a.half_length > 0.0 else a.radius) + soft_pad + 0.2
        ix0, iy0 = self._to_cell(a.x - reach, a.y - reach)
        ix1, iy1 = self._to_cell(a.x + reach, a.y + reach)
        nx = self.nx
        grid = self.cost_grid
        res = self.res
        for iy in range(iy0, iy1 + 1):
            cy = (iy + 0.5) * res
            row_off = iy * nx
            for ix in range(ix0, ix1 + 1):
                cx = (ix + 0.5) * res
                d, _ = a.point_distance_and_hit(cx, cy, 0.0)
                idx = row_off + ix
                if d <= hard_pad:
                    grid[idx] = 100.0
                elif d <= soft_pad and grid[idx] < 100.0:
                    c = 4.0 * (1.0 - (d - hard_pad) / max(0.05, soft_pad - hard_pad))
                    if c > grid[idx]:
                        grid[idx] = c

    def build_from_world(
        self,
        walls: list[WallBox],
        cliffs: list[CliffZone],
        actors: list[HazardActorV5],
        inflate_m: float = 0.44,
    ) -> None:
        """Build static + cultural + cliff 2D A* costmap once on zone reset."""
        self.cost_grid = [0.0] * (self.nx * self.ny)
        soft_pad = inflate_m + 0.45

        for w in walls:
            if w.active:
                self._mark_box(w.x0, w.y0, w.x1, w.y1, inflate_m * 0.85, inflate_m + 0.25)

        for cl in cliffs:
            # Extra generous safety buffer around open staircase / pool cliffs!
            self._mark_box(cl.x0, cl.y0, cl.x1, cl.y1, inflate_m + 0.30, inflate_m + 0.90)

        # In Zone 6 narrow corridor, give Rangoli a slightly firmer A* buffer so subgoals never clip it
        for a in actors:
            if a.is_harmless_fauna or a.is_bump or a.is_puddle or a.is_rolling_ball:
                continue
            if a.is_cultural_nogo:
                # Never route through Rangoli cultural artwork!
                self._mark_actor(a, hard_pad=inflate_m + 0.22, soft_pad=inflate_m + 0.58)
            elif not a.is_dynamic or a.behavior_state == "SLEEPING":
                # Include static blockages (barricades, tankers, parked vehicles, sleeping dogs, renovation stacks)
                self._mark_actor(a, hard_pad=inflate_m, soft_pad=soft_pad)

        self._cached_path = []
        self._last_plan_t = -999.0

    def _nearest_free_cell(self, ix: int, iy: int) -> tuple[int, int]:
        if self.cost_grid[iy * self.nx + ix] < 100.0:
            return (ix, iy)
        for rad in range(1, 7):
            best: tuple[float, int, int] | None = None
            for dy in range(-rad, rad + 1):
                for dx in range(-rad, rad + 1):
                    nx_, ny_ = ix + dx, iy + dy
                    if 0 <= nx_ < self.nx and 0 <= ny_ < self.ny:
                        c = self.cost_grid[ny_ * self.nx + nx_]
                        if c < 100.0:
                            score = c + 0.5 * math.hypot(dx, dy)
                            if best is None or score < best[0]:
                                best = (score, nx_, ny_)
            if best is not None:
                return (best[1], best[2])
        return (ix, iy)

    def plan_path(self, sx: float, sy: float, gx: float, gy: float) -> list[tuple[float, float]]:
        start = self._nearest_free_cell(*self._to_cell(sx, sy))
        goal = self._nearest_free_cell(*self._to_cell(gx, gy))
        if start == goal:
            return [(gx, gy)]

        nx, ny = self.nx, self.ny
        grid = self.cost_grid
        gx_c, gy_c = goal
        s_idx = start[1] * nx + start[0]
        g_idx = gy_c * nx + gx_c

        open_heap: list[tuple[float, int]] = [(0.0, s_idx)]
        g_score: dict[int, float] = {s_idx: 0.0}
        came_from: dict[int, int] = {}
        closed: set[int] = set()

        found = False
        while open_heap:
            _, curr = heapq.heappop(open_heap)
            if curr == g_idx:
                found = True
                break
            if curr in closed:
                continue
            closed.add(curr)

            cx = curr % nx
            cy = curr // nx
            cg = g_score[curr]

            for dx, dy, step_cost in self._NEIGHBORS:
                nx_ = cx + dx
                ny_ = cy + dy
                if not (0 <= nx_ < nx and 0 <= ny_ < ny):
                    continue
                n_idx = ny_ * nx + nx_
                if n_idx in closed:
                    continue
                cell_pen = grid[n_idx]
                if cell_pen >= 100.0:
                    continue
                # Prevent corner-cutting diagonally past blocked walls
                if dx != 0 and dy != 0:
                    if grid[cy * nx + nx_] >= 100.0 or grid[ny_ * nx + cx] >= 100.0:
                        continue
                ng = cg + step_cost + cell_pen * 0.55
                if ng < g_score.get(n_idx, 1e18):
                    g_score[n_idx] = ng
                    came_from[n_idx] = curr
                    h = math.hypot(gx_c - nx_, gy_c - ny_)
                    heapq.heappush(open_heap, (ng + h, n_idx))

        if not found:
            return [(gx, gy)]

        pts: list[tuple[float, float]] = []
        node = g_idx
        while node in came_from:
            pts.append(self._to_world(node % nx, node // nx))
            node = came_from[node]
        pts.reverse()
        pts.append((gx, gy))
        return pts

    def get_detour_subgoal(
        self,
        rx: float,
        ry: float,
        gx: float,
        gy: float,
        sim_time_s: float,
        lookahead_m: float = 3.8,
        replan_interval_s: float = 1.2,
    ) -> tuple[float, float]:
        """Return clean intermediate A* detour waypoint 3.0..5.0m ahead along collision-free path."""
        goal_moved = math.hypot(gx - self._cached_goal[0], gy - self._cached_goal[1]) > 0.6
        need_replan = (
            not self._cached_path
            or goal_moved
            or (sim_time_s - self._last_plan_t) >= replan_interval_s
        )
        if not need_replan and self._cached_path:
            # Check if robot drifted far from cached path
            min_d = min(math.hypot(px - rx, py - ry) for px, py in self._cached_path[:12])
            if min_d > 1.35:
                need_replan = True

        if need_replan:
            self._cached_path = self.plan_path(rx, ry, gx, gy)
            self._cached_goal = (gx, gy)
            self._last_plan_t = sim_time_s

        path = self._cached_path
        if not path:
            return (gx, gy)

        # Find nearest point along path, then walk forward `lookahead_m`
        best_i = 0
        best_d = 1e18
        for i, (px, py) in enumerate(path):
            d = (px - rx) * (px - rx) + (py - ry) * (py - ry)
            if d < best_d:
                best_d = d
                best_i = i

        # Prune already-passed prefix for speed
        if best_i > 2:
            self._cached_path = path[best_i:]
            path = self._cached_path
            best_i = 0

        accum = 0.0
        for i in range(best_i, len(path) - 1):
            x0, y0 = path[i]
            x1, y1 = path[i + 1]
            accum += math.hypot(x1 - x0, y1 - y0)
            if accum >= lookahead_m:
                return (x1, y1)
        return path[-1]


# ---------------------------------------------------------------------------
# 6-Zone Indian Gated-Society Dynamic World Engine (v5)
# ---------------------------------------------------------------------------


class IndianHazardEngineV5:
    """
    Full 6-Zone, 45-Class, 14-Flooring, 8-Lighting-Regime Indian Gated-Society
    Dynamic Hazard Engine with built-in 2D Grid A* Detour Planner, 4 Downward
    Cliff Sensors, and Radial Closing-Velocity Radar.
    """

    ROBOT_RADIUS = 0.28

    def __init__(self, seed: int = 42):
        self.catalog = load_v5_catalog()
        self.floor_catalog: dict[str, dict[str, Any]] = self.catalog.get("flooring_materials", {})
        self.lighting_catalog: dict[str, dict[str, Any]] = self.catalog.get("lighting_regimes", {})
        self.rng = random.Random(seed)

        self.zone_cfg: ZoneConfigV5 | None = None
        self.walls: list[WallBox] = []
        self._wall_tuples: list[tuple[float, float, float, float]] = []
        self.cliffs: list[CliffZone] = []
        self.floor_zones: list[FloorZone] = []
        self.actors: list[HazardActorV5] = []
        self.actors_by_id: dict[str, HazardActorV5] = {}
        self.leash_pairs: list[PetLeashPairV5] = []
        self.ball_child_pairs: list[BallChildReflexPair] = []
        self.grill_doors: list[SafetyGrillDoorV5] = []
        self.glass_doors: list[GlassDoorObstacleV5] = []
        self.service_lift: ServiceLiftStateMachineV5 | None = None
        self.planner: LocalAStarDetourPlanner | None = None

        self.sim_time_s: float = 0.0
        self.blackout_active: bool = False
        self.hdr_blind_timer_s: float = 0.0
        self._last_lux: float = 50000.0
        self.friction_scale: float = 1.0
        self._rangoli_cooldowns: dict[str, float] = {}
        self._leash_cooldowns: dict[str, float] = {}
        self._near_miss_cooldowns: dict[str, float] = {}
        self._ball_alert_timer_s: float = 0.0
        self._pigeons_flushed: set[str] = set()

    def _floor_props(self, material_key: str) -> tuple[float, float, float]:
        mat = self.floor_catalog.get(material_key)
        if mat:
            return (
                float(mat["dry_friction"]),
                float(mat["wet_friction"]),
                float(mat.get("bump_mm", 1.0)),
            )
        defaults = {
            "vdf_basement_concrete": (0.72, 0.28, 1.0),
            "grooved_ramp_concrete": (0.88, 0.48, 6.0),
            "interlocking_pavers": (0.85, 0.54, 4.5),
            "flamed_podium_granite": (0.82, 0.42, 2.5),
            "epdm_kids_rubber": (0.90, 0.60, 2.0),
            "polished_lobby_marble": (0.62, 0.18, 0.1),
            "kota_service_stone": (0.68, 0.28, 0.6),
            "vitrified_corridor_tile": (0.68, 0.24, 0.2),
            "lift_chequered_steel": (0.76, 0.35, 2.0),
            "monsoon_puddle_water": (0.22, 0.18, 0.0),
            "soapy_carwash_epoxy": (0.40, 0.16, 0.3),
            "broken_paver_rough": (0.80, 0.44, 15.0),
            "gravel_mud_soil": (0.55, 0.30, 20.0),
            "unpainted_concrete_bump": (0.84, 0.45, 8.0),
        }
        return defaults.get(material_key, (0.78, 0.35, 1.0))

    def _make_weather(self, regime: str) -> WeatherState:
        cfg = self.lighting_catalog.get(regime)
        if cfg:
            return WeatherState(
                regime=regime,
                lux=float(cfg.get("lux", 25000)),
                wetness=float(cfg.get("wetness", 0.0)),
                rain=float(cfg.get("rain", 0.0)),
                dust=float(cfg.get("dust", 0.2)),
                glare=float(cfg.get("glare", 0.3)),
                robot_led=bool(cfg.get("robot_led", False)),
                highbeam=bool(cfg.get("highbeam", False)),
                ambient_c=float(cfg.get("ambient_c", 32.0)),
            )
        return WeatherState(regime, 30000.0, 0.1, 0.0, 0.2, 0.3, False, False, 32.0)

    def _add_wall(self, wall_id: str, x0: float, y0: float, x1: float, y1: float) -> None:
        self.walls.append(WallBox(wall_id, x0, y0, x1, y1))
        self._wall_tuples.append((x0, y0, x1, y1))

    def _add_outer_walls(self, w: float, h: float, pad: float = 0.25) -> None:
        self._add_wall("wall_south", -pad, -pad, w + pad, 0.0)
        self._add_wall("wall_north", -pad, h, w + pad, h + pad)
        self._add_wall("wall_west", -pad, -pad, 0.0, h + pad)
        self._add_wall("wall_east", w, -pad, w + pad, h + pad)

    def _add_actor(self, actor: HazardActorV5) -> HazardActorV5:
        self.actors.append(actor)
        self.actors_by_id[actor.entity_id] = actor
        return actor

    def _add_floor(
        self,
        zone_id: str,
        material_key: str,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        ramp_grade_pct: float = 0.0,
        is_hdr_portal: bool = False,
        ambient_lux: float = 50000.0,
    ) -> None:
        dry_mu, wet_mu, bump_mm = self._floor_props(material_key)
        self.floor_zones.append(
            FloorZone(
                zone_id,
                material_key,
                x0,
                y0,
                x1,
                y1,
                dry_mu,
                wet_mu,
                bump_mm,
                ramp_grade_pct,
                is_hdr_portal,
                ambient_lux,
            )
        )

    def _make_human(
        self,
        eid: str,
        kind: str,
        x: float,
        y: float,
        tx: float,
        ty: float,
        behavior: str | None = None,
    ) -> HazardActorV5:
        specs: dict[str, tuple[int, float, float, float, float, float, str]] = {
            "human_toddler": (11, 0.20, 0.85, 1.15, 0.42, DANGER_VULNERABLE_DYNAMIC, "WADDLING"),
            "human_child": (10, 0.24, 1.20, 1.00, 1.55, DANGER_VULNERABLE_DYNAMIC, "DARTING"),
            "human_adult_saree": (9, 0.30, 1.60, 0.78, 0.90, DANGER_HUMAN_ADULT, "PATROL"),
            "human_adult_casual": (9, 0.27, 1.76, 0.72, 1.10, DANGER_HUMAN_ADULT, "PHONE_WALK"),
            "human_elderly": (12, 0.29, 1.64, 1.05, 0.44, DANGER_VULNERABLE_DYNAMIC, "SLOW_WALK"),
            "human_delivery_rider": (9, 0.32, 1.74, 0.78, 1.28, DANGER_HUMAN_ADULT, "PATROL"),
            "human_security_guard": (9, 0.29, 1.75, 0.72, 0.35, DANGER_HUMAN_ADULT, "PATROL"),
            "wheelchair_or_pram": (34, 0.42, 1.38, 1.15, 0.68, DANGER_VULNERABLE_DYNAMIC, "SLOW_WALK"),
        }
        sem_id, rad, ht, bubble, spd, danger, def_beh = specs[kind]
        yaw = math.atan2(ty - y, tx - x) if (abs(tx - x) + abs(ty - y)) > 1e-4 else 0.0
        return self._add_actor(
            HazardActorV5(
                entity_id=eid,
                kind=kind,
                semantic_id=sem_id,
                x=x,
                y=y,
                yaw=yaw,
                radius=rad,
                height=ht,
                safety_bubble_m=bubble,
                danger_code=danger,
                traversable=False,
                ultrasonic_detectable=True,
                is_dynamic=True,
                behavior_state=behavior or def_beh,
                speed_pref=spd * self.rng.uniform(0.90, 1.10),
                home_x=x,
                home_y=y,
                target_x=tx,
                target_y=ty,
                phase=self.rng.uniform(0.0, math.tau),
                trigger_dist=self.rng.uniform(3.4, 5.2),
            )
        )

    def _make_dog(
        self, eid: str, x: float, y: float, tx: float, ty: float, sleeping: bool = False
    ) -> HazardActorV5:
        if sleeping:
            return self._add_actor(
                HazardActorV5(
                    entity_id=eid,
                    kind="sleeping_dog",
                    semantic_id=41,
                    x=x,
                    y=y,
                    yaw=self.rng.uniform(-math.pi, math.pi),
                    radius=0.34,
                    height=0.25,
                    safety_bubble_m=0.80,
                    danger_code=DANGER_VULNERABLE_DYNAMIC,
                    traversable=False,
                    ultrasonic_detectable=True,
                    is_dynamic=False,
                    behavior_state="SLEEPING",
                    speed_pref=0.0,
                )
            )
        return self._add_actor(
            HazardActorV5(
                entity_id=eid,
                kind="dog",
                semantic_id=13,
                x=x,
                y=y,
                yaw=math.atan2(ty - y, tx - x),
                radius=0.28,
                height=0.54,
                safety_bubble_m=0.88,
                danger_code=DANGER_VULNERABLE_DYNAMIC,
                traversable=False,
                ultrasonic_detectable=True,
                is_dynamic=True,
                behavior_state=self.rng.choice(["TROTTING", "DARTING"]),
                speed_pref=self.rng.uniform(1.0, 1.55),
                home_x=x,
                home_y=y,
                target_x=tx,
                target_y=ty,
                phase=self.rng.uniform(0.0, math.tau),
                trigger_dist=self.rng.uniform(3.8, 5.4),
            )
        )

    def _make_cat(self, eid: str, hide_x: float, hide_y: float, dart_x: float, dart_y: float) -> HazardActorV5:
        return self._add_actor(
            HazardActorV5(
                entity_id=eid,
                kind="cat",
                semantic_id=14,
                x=hide_x,
                y=hide_y,
                yaw=math.atan2(dart_y - hide_y, dart_x - hide_x),
                radius=0.18,
                height=0.28,
                safety_bubble_m=0.88,
                danger_code=DANGER_VULNERABLE_DYNAMIC,
                traversable=False,
                ultrasonic_detectable=True,
                is_dynamic=True,
                behavior_state="HIDING",
                speed_pref=3.0,
                home_x=hide_x,
                home_y=hide_y,
                target_x=dart_x,
                target_y=dart_y,
                trigger_dist=self.rng.uniform(5.2, 6.8),
            )
        )

    def _make_pet_leash_pair(
        self,
        pair_id: str,
        owner_x: float,
        owner_y: float,
        owner_tx: float,
        owner_ty: float,
        tiny_dog: bool = False,
        dog_side: float = 1.0,
    ) -> PetLeashPairV5:
        llen = self.rng.uniform(1.85, 2.75)
        owner = self._make_human(
            f"{pair_id}_owner",
            self.rng.choice(["human_adult_casual", "human_adult_saree"]),
            owner_x,
            owner_y,
            owner_tx,
            owner_ty,
            behavior="PATROL",
        )
        owner.speed_pref = self.rng.uniform(0.60, 0.85)
        owner.semantic_id = 15
        perp_ang = owner.yaw + (math.pi * 0.5 * dog_side)
        dog_x = owner_x + math.cos(perp_ang) * llen
        dog_y = owner_y + math.sin(perp_ang) * llen
        dog = self._add_actor(
            HazardActorV5(
                entity_id=f"{pair_id}_dog",
                kind="tiny_pet_dog" if tiny_dog else "pet_leash_pair",
                semantic_id=42 if tiny_dog else 15,
                x=dog_x,
                y=dog_y,
                yaw=owner.yaw,
                radius=0.19 if tiny_dog else 0.25,
                height=0.24 if tiny_dog else 0.48,
                safety_bubble_m=0.88,
                danger_code=DANGER_VULNERABLE_DYNAMIC,
                traversable=False,
                ultrasonic_detectable=True,
                is_dynamic=True,
                behavior_state="LEASHED_DOG",
                speed_pref=owner.speed_pref,
                home_x=dog_x,
                home_y=dog_y,
                target_x=owner_tx + math.cos(perp_ang) * llen,
                target_y=owner_ty + math.sin(perp_ang) * llen,
                phase=self.rng.uniform(0.0, math.tau),
                extra={"owner_id": owner.entity_id, "leash_len": llen, "dog_side": dog_side},
            )
        )
        pair = PetLeashPairV5(pair_id=pair_id, owner_id=owner.entity_id, dog_id=dog.entity_id, leash_length_m=llen)
        self.leash_pairs.append(pair)
        return pair

    def _make_ball_child_reflex(
        self,
        pair_id: str,
        cross_x: float,
        start_y: float,
        end_y: float,
    ) -> BallChildReflexPair:
        """
        Rolling Football/Cricket Ball + Delayed Child-Chasing-Ball Reflex!
        When robot nears `cross_x`, ball rolls across at 2.0..4.0 m/s, and
        0.8..1.5 s later a `human_child` sprints right across the same corridor!
        """
        ball_spd = self.rng.uniform(2.1, 3.8)
        delay_s = self.rng.uniform(0.85, 1.45)
        yaw = math.atan2(end_y - start_y, 0.0)
        ball = self._add_actor(
            HazardActorV5(
                entity_id=f"{pair_id}_ball",
                kind="rolling_ball",
                semantic_id=31,
                x=cross_x,
                y=start_y,
                yaw=yaw,
                radius=0.14,
                height=0.23,
                safety_bubble_m=0.55,
                danger_code=DANGER_VULNERABLE_DYNAMIC,
                traversable=True,  # Small ball warns of incoming child; child is the solid hazard!
                ultrasonic_detectable=False,
                is_dynamic=True,
                is_rolling_ball=True,
                behavior_state="BALL_WAITING",
                speed_pref=ball_spd,
                home_x=cross_x,
                home_y=start_y,
                target_x=cross_x + self.rng.uniform(-0.4, 0.4),
                target_y=end_y,
                trigger_dist=self.rng.uniform(7.0, 9.2),
            )
        )
        child_start_y = start_y + (0.6 if start_y > end_y else -0.6)
        child = self._add_actor(
            HazardActorV5(
                entity_id=f"{pair_id}_child",
                kind="human_child",
                semantic_id=10,
                x=cross_x + 0.25,
                y=child_start_y,
                yaw=yaw,
                radius=0.24,
                height=1.18,
                safety_bubble_m=1.05,
                danger_code=DANGER_VULNERABLE_DYNAMIC,
                traversable=False,
                ultrasonic_detectable=True,
                is_dynamic=True,
                behavior_state="CHILD_WAITING_BALL",
                speed_pref=self.rng.uniform(1.85, 2.35),
                home_x=cross_x + 0.25,
                home_y=child_start_y,
                target_x=cross_x + 0.25,
                target_y=end_y,
                trigger_dist=9.5,
            )
        )
        pair = BallChildReflexPair(
            pair_id=pair_id,
            ball_id=ball.entity_id,
            child_id=child.entity_id,
            delay_s=delay_s,
        )
        self.ball_child_pairs.append(pair)
        return pair

    def _make_pigeon_flock(self, eid: str, x: float, y: float) -> HazardActorV5:
        """Harmless pigeon flock on ground that takes off cleanly when robot < 2.5m!"""
        return self._add_actor(
            HazardActorV5(
                entity_id=eid,
                kind="pigeon_flock",
                semantic_id=43,
                x=x,
                y=y,
                z=0.0,
                radius=0.55,
                height=0.24,
                safety_bubble_m=0.0,
                danger_code=DANGER_NONE,
                traversable=True,
                ultrasonic_detectable=False,
                is_dynamic=True,
                is_harmless_fauna=True,
                behavior_state="PIGEON_PECKING",
                speed_pref=2.8,
                home_x=x,
                home_y=y,
                target_x=x + self.rng.uniform(-3.0, 3.0),
                target_y=y + self.rng.choice([-4.5, 4.5]),
                trigger_dist=2.5,
            )
        )

    def _make_mud_pot_with_soil(self, eid: str, x: float, y: float) -> None:
        self._add_actor(
            HazardActorV5(
                entity_id=eid,
                kind="mud_tree_pot",
                semantic_id=37,
                x=x,
                y=y,
                radius=0.38,
                height=1.60,
                safety_bubble_m=0.25,
                danger_code=DANGER_STATIC,
            )
        )
        # Spilled red mud soil slip patch adjacent to terracotta pot
        self._add_floor(f"{eid}_soil", "gravel_mud_soil", x - 0.95, y - 0.95, x + 0.95, y + 0.95)

    # -----------------------------------------------------------------------
    # Master Reset & 6 Zone Builders
    # -----------------------------------------------------------------------

    def reset(
        self,
        zone: str = "mixed",
        lighting_regime: str = "random",
        curriculum_stage: int = 3,
        seed: int | None = None,
        friction_scale: float = 1.0,
    ) -> ZoneConfigV5:
        if seed is not None:
            self.rng = random.Random(seed)
        self.friction_scale = _clamp(friction_scale, 0.45, 1.25)

        self.walls.clear()
        self._wall_tuples.clear()
        self.cliffs.clear()
        self.floor_zones.clear()
        self.actors.clear()
        self.actors_by_id.clear()
        self.leash_pairs.clear()
        self.ball_child_pairs.clear()
        self.grill_doors.clear()
        self.glass_doors.clear()
        self.service_lift = None
        self.sim_time_s = 0.0
        self.blackout_active = False
        self.hdr_blind_timer_s = 0.0
        self._rangoli_cooldowns.clear()
        self._leash_cooldowns.clear()
        self._near_miss_cooldowns.clear()
        self._ball_alert_timer_s = 0.0
        self._pigeons_flushed.clear()

        chosen_zone = self.rng.choice(ALL_ZONES_V5) if zone in ("mixed", "all") else zone
        chosen_regime = (
            self.rng.choice(ALL_LIGHTING_REGIMES_V5)
            if lighting_regime in ("random", "mixed", "all")
            else lighting_regime
        )
        weather = self._make_weather(chosen_regime)

        if chosen_zone == "zone_1_gate_retail":
            cfg = self._build_zone_1_gate_retail(curriculum_stage, weather)
        elif chosen_zone == "zone_2_driveway_owc":
            cfg = self._build_zone_2_driveway_owc(curriculum_stage, weather)
        elif chosen_zone == "zone_3_podium_kids_park":
            cfg = self._build_zone_3_podium_kids_park(curriculum_stage, weather)
        elif chosen_zone == "zone_4_clubhouse_stairs":
            cfg = self._build_zone_4_clubhouse_stairs(curriculum_stage, weather)
        elif chosen_zone == "zone_5_double_basement":
            cfg = self._build_zone_5_double_basement(curriculum_stage, weather)
        elif chosen_zone == "zone_6_tower_lift_f12":
            cfg = self._build_zone_6_tower_lift_f12(curriculum_stage, weather)
        else:
            raise ValueError(f"Unknown zone '{zone}'. Expected one of {ALL_ZONES_V5} or 'mixed'.")

        self.zone_cfg = cfg
        self._last_lux = self.get_ambient_lux(cfg.start_x, cfg.start_y)

        # Build fast 2D Grid A* Local Detour Costmap around static blockages, cliffs, and Rangolis!
        self.planner = LocalAStarDetourPlanner(cfg.width_m, cfg.height_m, cfg.grid_resolution_m)
        self.planner.build_from_world(self.walls, self.cliffs, self.actors, inflate_m=cfg.static_inflate_m)
        return cfg

    def _build_zone_1_gate_retail(self, stage: int, weather: WeatherState) -> ZoneConfigV5:
        W, H = 38.0, 20.0
        self._add_outer_walls(W, H)
        self._add_floor("z1_pavers", "interlocking_pavers", 0.0, 0.0, 15.0, H, ambient_lux=weather.lux)
        self._add_floor("z1_apron", "unpainted_concrete_bump", 15.0, 0.0, 19.0, H, ambient_lux=weather.lux)
        self._add_floor("z1_forecourt", "flamed_podium_granite", 19.0, 0.0, W, H, ambient_lux=weather.lux)

        start_x, start_y = 2.5, 10.0 + self.rng.uniform(-1.0, 1.0)
        goal_x, goal_y = 34.8, 10.0 + self.rng.uniform(-1.2, 1.2)
        waypoints = [(13.5, 10.0), (24.5, 10.0), (goal_x, goal_y)]

        # Wide Gate Steel Barricade right across center lane -> forces A* detour!
        bar_x = self.rng.uniform(7.5, 9.5)
        bar_y = 10.0 + self.rng.uniform(-0.6, 0.6)
        self._add_actor(
            HazardActorV5(
                entity_id="z1_barricade",
                kind="barricade",
                semantic_id=23,
                x=bar_x,
                y=bar_y,
                yaw=math.pi * 0.5,
                radius=1.1,
                height=1.15,
                safety_bubble_m=0.35,
                danger_code=DANGER_STATIC,
                half_length=1.20,
                half_width=0.35,
            )
        )
        self._add_actor(
            HazardActorV5("z1_cone", "caution_cone", 24, bar_x - 0.5, bar_y + 1.55, radius=0.22, height=0.72)
        )

        # Unpainted concrete speed breaker
        self._add_actor(
            HazardActorV5(
                entity_id="z1_speed_breaker",
                kind="speed_breaker",
                semantic_id=5,
                x=14.2,
                y=10.0,
                yaw=math.pi * 0.5,
                radius=0.35,
                height=0.08,
                danger_code=DANGER_BUMP,
                traversable=True,
                ultrasonic_detectable=False,
                is_bump=True,
                half_length=5.5,
                half_width=0.24,
            )
        )

        # Water Tanker + Cross-Driveway Water Hose
        if stage >= 2:
            self._add_actor(
                HazardActorV5(
                    entity_id="z1_water_tanker",
                    kind="water_tanker",
                    semantic_id=4,
                    x=18.2,
                    y=5.2,
                    yaw=0.0,
                    radius=1.6,
                    height=2.95,
                    safety_bubble_m=0.45,
                    danger_code=DANGER_VEHICLE,
                    half_length=3.1,
                    half_width=1.10,
                )
            )
            self._add_actor(
                HazardActorV5(
                    entity_id="z1_water_hose",
                    kind="water_hose_or_cable",
                    semantic_id=25,
                    x=18.8,
                    y=10.0,
                    yaw=math.pi * 0.5,
                    radius=0.14,
                    height=0.08,
                    danger_code=DANGER_BUMP,
                    traversable=True,
                    ultrasonic_detectable=False,
                    is_bump=True,
                    half_length=3.8,
                    half_width=0.12,
                )
            )

        # Parked auto-rickshaw & motorcycle near supermarket retail edge
        self._add_actor(
            HazardActorV5("z1_auto", "auto_rickshaw", 3, 25.0, 15.2, yaw=0.0, radius=1.0, height=1.75,
                          danger_code=DANGER_VEHICLE, half_length=1.35, half_width=0.72)
        )
        self._add_actor(
            HazardActorV5("z1_motorcycle", "motorcycle", 28, 28.5, 6.2, yaw=0.2, radius=0.65, height=1.12,
                          danger_code=DANGER_VEHICLE, thin_spoke_noise=True, half_length=1.03, half_width=0.39)
        )

        # Supermarket Forecourt: 20L Bisleri Can Stack, Mud Tree Pot, Rangoli, Pigeons
        self._add_actor(
            HazardActorV5("z1_bisleri_stack", "water_can_20l", 35, 29.5, 12.2, radius=0.38, height=0.98)
        )
        self._make_mud_pot_with_soil("z1_mud_pot", 26.2, 7.6)
        self._add_actor(
            HazardActorV5(
                entity_id="z1_rangoli",
                kind="rangoli_nogo",
                semantic_id=19,
                x=31.6,
                y=10.0 + self.rng.choice([-1.5, 1.5]),
                radius=0.52,
                height=0.004,
                danger_code=DANGER_CULTURAL_OR_GROUND,
                traversable=True,
                ultrasonic_detectable=False,
                is_cultural_nogo=True,
            )
        )
        self._make_pigeon_flock("z1_pigeons", 29.8, 10.0)

        # Rolling Football + Chasing Child Reflex!
        if stage >= 2:
            self._make_ball_child_reflex("z1_ball_reflex", self.rng.uniform(21.5, 23.5), 14.8, 5.2)

        # Dynamic Actors
        self._make_human("z1_guard", "human_security_guard", 5.8, 13.6, 5.8, 11.4)
        if stage >= 2:
            self._make_human("z1_rider", "human_delivery_rider", 12.5, 14.2, 12.5, 5.8)
            self._make_dog("z1_dog", 27.0, 12.6, 22.0, 7.4, sleeping=(stage == 2 and self.rng.random() < 0.4))
        if stage >= 3:
            self._make_human("z1_shopper", "human_adult_saree", 31.0, 6.8, 31.0, 13.6)

        return ZoneConfigV5(
            zone_name="zone_1_gate_retail",
            level="G",
            width_m=W,
            height_m=H,
            start_x=start_x,
            start_y=start_y,
            start_yaw=0.0,
            waypoints=waypoints,
            speed_cap_mps=1.25,
            weather=weather,
            blackout_scheduled_s=None,
            blackout_duration_s=0.0,
            bidirectional_start=False,
        )

    def _build_zone_2_driveway_owc(self, stage: int, weather: WeatherState) -> ZoneConfigV5:
        W, H = 38.0, 20.0
        self._add_outer_walls(W, H)
        self._add_floor("z2_pavers_1", "interlocking_pavers", 0.0, 0.0, 11.5, H, ambient_lux=weather.lux)
        self._add_floor("z2_broken_paver", "broken_paver_rough", 11.5, 0.0, 18.5, H, ambient_lux=weather.lux)
        self._add_floor("z2_pavers_2", "interlocking_pavers", 18.5, 0.0, 24.5, H, ambient_lux=weather.lux)
        self._add_floor("z2_mud_gravel", "gravel_mud_soil", 24.5, 0.0, 29.0, H, ambient_lux=weather.lux)
        self._add_floor("z2_pavers_3", "interlocking_pavers", 29.0, 0.0, W, H, ambient_lux=weather.lux)

        start_x, start_y = 2.5, 10.0 + self.rng.uniform(-1.0, 1.0)
        goal_x, goal_y = 34.8, 10.0 + self.rng.uniform(-1.2, 1.2)
        waypoints = [(14.0, 10.8), (24.0, 10.0), (goal_x, goal_y)]

        # Tata Ace Mini-Truck blocking south half of driveway -> A* routes cleanly around!
        self._add_actor(
            HazardActorV5(
                entity_id="z2_mini_truck",
                kind="mini_truck",
                semantic_id=33,
                x=self.rng.uniform(8.8, 10.4),
                y=8.4,
                yaw=0.0,
                radius=1.5,
                height=1.92,
                safety_bubble_m=0.45,
                danger_code=DANGER_VEHICLE,
                half_length=1.90,
                half_width=0.80,
            )
        )

        # Parked Motorcycle (Pulsar) + Thin-Spoke Adult Bicycle
        self._add_actor(
            HazardActorV5("z2_pulsar", "motorcycle", 28, 15.2, 7.2, yaw=0.15, radius=0.65, height=1.12,
                          danger_code=DANGER_VEHICLE, thin_spoke_noise=True, half_length=1.03, half_width=0.39)
        )
        self._add_actor(
            HazardActorV5("z2_bicycle", "bicycle", 29, 17.5, 13.0, yaw=-0.2, radius=0.55, height=1.04,
                          danger_code=DANGER_VEHICLE, thin_spoke_noise=True, half_length=0.88, half_width=0.31)
        )

        # Speed Breaker in rough paver section
        self._add_actor(
            HazardActorV5("z2_bump", "speed_breaker", 5, 14.5, 10.0, yaw=math.pi * 0.5, radius=0.35, height=0.08,
                          danger_code=DANGER_BUMP, traversable=True, ultrasonic_detectable=False, is_bump=True,
                          half_length=5.5, half_width=0.23)
        )

        # Sleeping Stray Dog (0.25m flat mound mid-driveway!)
        self._make_dog("z2_sleeping_dog", 20.0 + self.rng.uniform(-0.8, 0.8), 10.2 + self.rng.uniform(-0.8, 0.8), 20.0, 10.2, sleeping=True)

        # OWC Dustbins, Trash Bags, Monsoon Puddle, Garden Hose
        self._add_actor(HazardActorV5("z2_dustbin", "dustbin_small", 38, 27.2, 8.0, radius=0.36, height=0.48))
        self._add_actor(HazardActorV5("z2_trash_bags", "dustbin_small", 38, 28.0, 7.4, radius=0.38, height=0.52))
        self._add_actor(HazardActorV5("z2_service_cart", "service_cart_or_bin", 27, 26.8, 13.2, radius=0.48, height=1.05))
        self._add_actor(
            HazardActorV5("z2_puddle", "puddle", 7, 22.0, 10.0 + self.rng.uniform(-1.5, 1.5),
                          radius=1.15, height=0.01, danger_code=DANGER_CULTURAL_OR_GROUND,
                          traversable=True, ultrasonic_detectable=False, is_puddle=True)
        )
        self._add_actor(
            HazardActorV5("z2_garden_hose", "water_hose_or_cable", 25, 30.2, 10.0, yaw=math.pi * 0.5,
                          radius=0.14, height=0.06, danger_code=DANGER_BUMP, traversable=True,
                          ultrasonic_detectable=False, is_bump=True, half_length=3.8, half_width=0.14)
        )
        self._make_pigeon_flock("z2_pigeons", 31.8, 10.2)

        # Rolling Cricket Ball + Chasing Child Reflex!
        if stage >= 2:
            self._make_ball_child_reflex("z2_cricket_reflex", self.rng.uniform(23.5, 25.5), 5.0, 15.0)

        # Dynamic actors
        self._make_human("z2_elderly", "human_elderly", 17.0, 12.2, 26.0, 12.2)
        if stage >= 2:
            self._make_human("z2_rider", "human_delivery_rider", 31.5, 8.4, 18.0, 8.4)
        if stage >= 3:
            self._make_dog("z2_roaming_dog", 29.0, 13.4, 24.0, 6.8, sleeping=False)

        return ZoneConfigV5(
            zone_name="zone_2_driveway_owc",
            level="G",
            width_m=W,
            height_m=H,
            start_x=start_x,
            start_y=start_y,
            start_yaw=0.0,
            waypoints=waypoints,
            speed_cap_mps=1.20,
            weather=weather,
            blackout_scheduled_s=None,
            blackout_duration_s=0.0,
            bidirectional_start=False,
        )

    def _build_zone_3_podium_kids_park(self, stage: int, weather: WeatherState) -> ZoneConfigV5:
        W, H = 38.0, 22.0
        self._add_outer_walls(W, H)
        self._add_floor("z3_podium", "flamed_podium_granite", 0.0, 0.0, W, 15.5, ambient_lux=weather.lux)
        self._add_floor("z3_kids_park", "epdm_kids_rubber", 0.0, 15.5, W, H, ambient_lux=weather.lux)

        start_x, start_y = 2.5, 11.0 + self.rng.uniform(-1.0, 1.0)
        goal_x, goal_y = 34.8, 11.0 + self.rng.uniform(-1.2, 1.2)
        waypoints = [(13.5, 11.0), (24.5, 11.0), (goal_x, goal_y)]

        # 11cm Skateboard + Abandoned Kids Toy Car on Podium Walkway
        self._add_actor(
            HazardActorV5("z3_skateboard", "skateboard", 30, 9.6, 11.0 + self.rng.uniform(-0.8, 0.8),
                          yaw=0.4, radius=0.35, height=0.11, safety_bubble_m=0.30, danger_code=DANGER_STATIC,
                          ultrasonic_detectable=False, half_length=0.42, half_width=0.14)
        )
        self._add_actor(
            HazardActorV5("z3_toy_car", "skateboard", 30, 16.5, 13.8, yaw=-0.3, radius=0.45, height=0.46,
                          danger_code=DANGER_STATIC, half_length=0.44, half_width=0.26)
        )
        self._add_actor(
            HazardActorV5("z3_kids_bike", "bicycle", 29, 28.0, 14.2, yaw=0.6, radius=0.48, height=0.74,
                          danger_code=DANGER_VEHICLE, thin_spoke_noise=True, half_length=0.58, half_width=0.25)
        )

        # Mud Tree Pot (gamla) with spilled red soil slip ring + Concrete Planter Box
        self._make_mud_pot_with_soil("z3_mud_pot", 12.0, 8.2)
        self._add_actor(
            HazardActorV5("z3_planter", "mud_tree_pot", 37, 22.8, 7.2, yaw=0.0, radius=0.85, height=1.10,
                          danger_code=DANGER_STATIC, half_length=0.80, half_width=0.30)
        )

        # Harmless Pigeon Flock right on walkway (must NOT trigger panic stop!)
        self._make_pigeon_flock("z3_pigeons", 26.8, 11.0)

        # Rangoli near Tower Podium Entry
        self._add_actor(
            HazardActorV5("z3_rangoli", "rangoli_nogo", 19, 31.5, 11.0 + self.rng.choice([-1.5, 1.5]),
                          radius=0.55, height=0.004, danger_code=DANGER_CULTURAL_OR_GROUND,
                          traversable=True, ultrasonic_detectable=False, is_cultural_nogo=True)
        )

        # Rolling Football + Delayed Child-Chasing-Ball Reflex!
        if stage >= 2:
            self._make_ball_child_reflex("z3_football_reflex", self.rng.uniform(13.8, 15.8), 16.0, 6.0)

        # Silent Society Golf Cart (2.2..2.5 m/s along podium lane!)
        if stage >= 2:
            gc_y = 8.4 if self.rng.random() < 0.5 else 13.6
            self._add_actor(
                HazardActorV5(
                    entity_id="z3_golf_cart",
                    kind="golf_cart",
                    semantic_id=32,
                    x=31.0,
                    y=gc_y,
                    yaw=math.pi,
                    radius=1.15,
                    height=1.84,
                    safety_bubble_m=0.90,
                    danger_code=DANGER_VEHICLE,
                    traversable=False,
                    ultrasonic_detectable=True,
                    is_dynamic=True,
                    behavior_state="GOLF_CART_CRUISE",
                    speed_pref=self.rng.uniform(2.1, 2.5),
                    home_x=31.0,
                    home_y=gc_y,
                    target_x=6.0,
                    target_y=gc_y,
                    half_length=1.40,
                    half_width=0.64,
                )
            )

        # Invisible Pet-Dog Leash Pair (50% tiny 22cm pet dog!)
        if stage >= 2:
            lx = self.rng.uniform(19.0, 22.0)
            ly = self.rng.uniform(9.0, 10.2)
            self._make_pet_leash_pair(
                "z3_leash",
                owner_x=lx,
                owner_y=ly,
                owner_tx=lx + self.rng.uniform(-2.0, 2.0),
                owner_ty=ly + self.rng.uniform(1.8, 2.8),
                tiny_dog=(self.rng.random() < 0.55),
                dog_side=1.0,
            )

        # Resident Wheelchair / Parent Baby Pram (protruding front clearance!)
        self._make_human("z3_wheelchair", "wheelchair_or_pram", 17.5, 13.4, 25.5, 13.4)
        if stage >= 2:
            self._make_human("z3_toddler", "human_toddler", 21.0, 15.2, 23.0, 13.2)
        if stage >= 3:
            self._make_human("z3_phone_walker", "human_adult_casual", 28.5, 9.2, 16.0, 9.4)

        return ZoneConfigV5(
            zone_name="zone_3_podium_kids_park",
            level="G",
            width_m=W,
            height_m=H,
            start_x=start_x,
            start_y=start_y,
            start_yaw=0.0,
            waypoints=waypoints,
            speed_cap_mps=1.20,
            weather=weather,
            blackout_scheduled_s=None,
            blackout_duration_s=0.0,
            bidirectional_start=False,
        )

    def _build_zone_4_clubhouse_stairs(self, stage: int, weather: WeatherState) -> ZoneConfigV5:
        W, H = 36.0, 20.0
        self._add_outer_walls(W, H)
        self._add_floor("z4_granite", "flamed_podium_granite", 0.0, 0.0, 14.0, H, ambient_lux=weather.lux)
        self._add_floor("z4_kota", "kota_service_stone", 14.0, 0.0, 26.0, H, ambient_lux=weather.lux)
        self._add_floor("z4_marble", "polished_lobby_marble", 26.0, 0.0, W, H, is_hdr_portal=True, ambient_lux=550.0)

        # Clubhouse lobby facade walls at x=26.0 with 4.0m frameless glass doorway at y in [8.0, 12.0]
        self._add_wall("z4_facade_s", 25.85, 0.0, 26.15, 8.0)
        self._add_wall("z4_facade_n", 25.85, 12.0, 26.15, H)

        self.glass_doors.append(
            GlassDoorObstacleV5(
                door_id="z4_frameless_glass",
                x=26.0,
                y=10.0,
                half_width=2.0,
                thickness=0.08,
                axis="y",
                open_frac=0.0 if stage >= 2 else 1.0,
                state="CLOSED" if stage >= 2 else "OPEN",
                required_stop_s=0.45,
            )
        )

        # OPEN STAIRCASE & POOL DECK & 15CM CURB CLIFF HAZARDS (`stair_cliff_nogo`, class 44)!
        # Crossing any of these triggers catastrophic `cliff_fall=True`!
        self.cliffs.extend(
            [
                CliffZone("z4_open_staircase", 9.0, 4.2, 14.2, 9.2, drop_cm=125.0, label="open_staircase_cliff"),
                CliffZone("z4_pool_deck_cliff", 16.8, 11.4, 22.8, 17.5, drop_cm=45.0, label="pool_deck_cliff"),
                CliffZone("z4_curb_cliff_s", 0.0, 0.0, 25.8, 1.8, drop_cm=15.0, label="curb_15cm_cliff"),
            ]
        )

        start_x, start_y = 2.5, 10.0 + self.rng.uniform(-0.8, 0.8)
        goal_x, goal_y = 32.8, 10.0 + self.rng.uniform(-1.0, 1.0)
        # Deliberately pass straight-line waypoints so A* MUST carve the safe S-curve around both cliffs!
        waypoints = [(15.5, 10.5), (24.6, 10.0), (goal_x, goal_y)]

        # Wet pool deck puddles + Mud tree pot + Caution cone
        self._add_actor(
            HazardActorV5("z4_pool_puddle", "puddle", 7, 19.5, 9.6, radius=1.15, height=0.01,
                          danger_code=DANGER_CULTURAL_OR_GROUND, traversable=True,
                          ultrasonic_detectable=False, is_puddle=True)
        )
        self._make_mud_pot_with_soil("z4_mud_pot", 6.8, 13.0)
        self._add_actor(HazardActorV5("z4_cone", "caution_cone", 24, 15.2, 8.2, radius=0.22, height=0.72))

        # Rangoli inside polished marble lobby
        self._add_actor(
            HazardActorV5("z4_lobby_rangoli", "rangoli_nogo", 19, 29.0, 10.0 + self.rng.choice([-1.4, 1.4]),
                          radius=0.52, height=0.004, danger_code=DANGER_CULTURAL_OR_GROUND,
                          traversable=True, ultrasonic_detectable=False, is_cultural_nogo=True)
        )
        self._make_pigeon_flock("z4_pigeons", 15.6, 10.8)

        # Dynamic Clubhouse Residents
        self._make_human("z4_elderly", "human_elderly", 17.0, 7.6, 23.8, 7.6)
        if stage >= 2:
            self._make_human("z4_pram", "wheelchair_or_pram", 12.5, 13.6, 6.0, 13.6)
        if stage >= 3:
            self._make_human("z4_lobby_adult", "human_adult_saree", 30.8, 12.6, 30.8, 7.4)

        return ZoneConfigV5(
            zone_name="zone_4_clubhouse_stairs",
            level="G",
            width_m=W,
            height_m=H,
            start_x=start_x,
            start_y=start_y,
            start_yaw=0.0,
            waypoints=waypoints,
            speed_cap_mps=1.15,
            weather=weather,
            blackout_scheduled_s=None,
            blackout_duration_s=0.0,
            bidirectional_start=False,
        )

    def _build_zone_5_double_basement(self, stage: int, weather: WeatherState) -> ZoneConfigV5:
        W, H = 38.0, 18.0
        self._add_outer_walls(W, H)
        self._add_floor("z5_apron", "interlocking_pavers", 0.0, 0.0, 5.0, H, ambient_lux=max(weather.lux, 20000.0))
        self._add_floor("z5_ramp", "grooved_ramp_concrete", 5.0, 0.0, 15.0, H, ramp_grade_pct=-10.0, is_hdr_portal=True, ambient_lux=1800.0)
        self._add_floor("z5_b1", "vdf_basement_concrete", 15.0, 0.0, W, H, ambient_lux=120.0)
        # Soapy Car-Wash Bay Epoxy Patch (ultra-low mu=0.16!)
        self._add_floor("z5_carwash", "soapy_carwash_epoxy", 18.2, 6.0, 23.0, 12.0, ambient_lux=120.0)

        self._add_wall("z5_ramp_s", 3.5, 0.0, 15.0, 5.8)
        self._add_wall("z5_ramp_n", 3.5, 12.2, 15.0, H)

        start_x, start_y = 2.2, 9.0 + self.rng.uniform(-0.8, 0.8)
        goal_x, goal_y = 34.5, 9.0 + self.rng.uniform(-1.5, 1.5)
        waypoints = [(10.5, 9.0), (17.5, 9.0), (26.5, 9.0), (goal_x, goal_y)]

        # Speed breaker at ramp bottom
        self._add_actor(
            HazardActorV5("z5_ramp_bump", "speed_breaker", 5, 15.8, 9.0, yaw=math.pi * 0.5,
                          radius=0.35, height=0.08, danger_code=DANGER_BUMP, traversable=True,
                          ultrasonic_detectable=False, is_bump=True, half_length=3.0, half_width=0.22)
        )

        # B1 structural pillars
        for px in (19.0, 26.8, 34.0):
            for py in (4.6, 13.4):
                self._add_actor(
                    HazardActorV5(f"z5_pillar_{int(px)}_{int(py)}", "pillar", 0, px, py,
                                  radius=0.45, height=3.4, danger_code=DANGER_STATIC,
                                  half_length=0.35, half_width=0.35)
                )

        # Parked SUVs, Motorcycle, Open Boot Overhang
        for idx, (sx, sy, syaw) in enumerate([(22.5, 3.4, math.pi * 0.5), (30.2, 14.6, -math.pi * 0.5), (30.2, 3.4, math.pi * 0.5)]):
            self._add_actor(
                HazardActorV5(f"z5_suv_{idx}", "car", 1, sx, sy, yaw=syaw, radius=1.2, height=1.66,
                              danger_code=DANGER_VEHICLE, half_length=2.05, half_width=0.88)
            )
        self._add_actor(
            HazardActorV5("z5_moto", "motorcycle", 28, 24.8, 13.2, yaw=0.2, radius=0.65, height=1.12,
                          danger_code=DANGER_VEHICLE, thin_spoke_noise=True, half_length=1.0, half_width=0.38)
        )
        if stage >= 2:
            self._add_actor(
                HazardActorV5("z5_open_boot", "car", 1, self.rng.uniform(21.6, 23.4), 6.1, z=0.95, yaw=0.0,
                              radius=0.60, height=1.45, safety_bubble_m=0.42, danger_code=DANGER_VEHICLE,
                              half_length=0.75, half_width=0.45)
            )
            self._add_actor(
                HazardActorV5("z5_carwash_hose", "water_hose_or_cable", 25, 20.6, 9.0, yaw=math.pi * 0.5,
                              radius=0.14, height=0.06, danger_code=DANGER_BUMP, traversable=True,
                              ultrasonic_detectable=False, is_bump=True, half_length=2.8, half_width=0.12)
            )
            self._add_actor(
                HazardActorV5("z5_ev_cable", "water_hose_or_cable", 25, self.rng.uniform(25.2, 27.2), 9.0,
                              yaw=math.pi * 0.5, radius=0.14, height=0.06, danger_code=DANGER_BUMP,
                              traversable=True, ultrasonic_detectable=False, is_bump=True,
                              half_length=2.6, half_width=0.12)
            )

        # Cat hiding under parked car / on bonnet darting at 3.0 m/s!
        if stage >= 2:
            cx = 23.2 + self.rng.uniform(-0.8, 0.8)
            self._make_cat("z5_darting_cat", cx, 5.6, cx + 0.5, 12.6)

        # Reversing SUV w/ highbeam glare
        if stage >= 3:
            self._add_actor(
                HazardActorV5(
                    entity_id="z5_reversing_suv",
                    kind="car",
                    semantic_id=1,
                    x=30.2,
                    y=13.0,
                    yaw=math.pi * 0.5,
                    radius=1.1,
                    height=1.66,
                    safety_bubble_m=0.80,
                    danger_code=DANGER_VEHICLE,
                    is_dynamic=True,
                    headlight_glare=True,
                    behavior_state="REVERSING",
                    speed_pref=0.65,
                    home_x=30.2,
                    home_y=13.0,
                    target_x=30.2,
                    target_y=11.0,
                    trigger_dist=8.0,
                    half_length=1.90,
                    half_width=0.85,
                )
            )

        self._make_dog("z5_sleeping_dog", 27.8, 7.2, 27.8, 7.2, sleeping=True)
        if stage >= 2:
            self._make_human("z5_rider", "human_delivery_rider", 32.0, 10.6, 18.5, 10.6)

        blackout_s = (
            self.rng.uniform(7.0, 15.0)
            if (stage >= 3 or weather.regime in ("dg_blackout_robot_led", "basement_low_light_flicker"))
            else None
        )
        return ZoneConfigV5(
            zone_name="zone_5_double_basement",
            level="B1",
            width_m=W,
            height_m=H,
            start_x=start_x,
            start_y=start_y,
            start_yaw=0.0,
            waypoints=waypoints,
            speed_cap_mps=1.20,
            weather=weather,
            blackout_scheduled_s=blackout_s,
            blackout_duration_s=5.0,
            bidirectional_start=False,
        )

    def _build_zone_6_tower_lift_f12(self, stage: int, weather: WeatherState) -> ZoneConfigV5:
        """
        Zone 6: Working Service Lift (0-deg bidirectional reverse exit!) ->
        Floor 12 Vitrified Corridor (2.30 m realistic width) with Rangolis,
        Outward Safety Grill Doors, Scattered Shoes/Chappals, 20L Bisleri Cans,
        Flat-Door Dustbins, Cloth Drying Stand, Renovation Ladder/Cement Stack,
        and Residents.
        """
        W, H = 31.0, 7.0
        cor_y0, cor_y1 = 2.35, 4.65  # 2.30m modern Hyderabad high-rise corridor
        self._add_wall("f12_south", 0.2, 0.0, 30.6, cor_y0)
        self._add_wall("f12_north", 0.2, cor_y1, 30.6, H)
        self._add_wall("lift_back", 0.0, cor_y0, 0.40, cor_y1)
        self._add_wall("f12_end", 29.8, cor_y0, 30.6, cor_y1)
        # Service lift jambs leaving 1.24m doorway at y in [2.88, 4.12]
        self._add_wall("lift_jamb_s", 2.73, cor_y0, 2.87, 2.88)
        self._add_wall("lift_jamb_n", 2.73, 4.12, 2.87, cor_y1)

        self._add_floor("z6_lift", "lift_chequered_steel", 0.4, cor_y0, 2.8, cor_y1, ambient_lux=300.0)
        self._add_floor("z6_f12", "vitrified_corridor_tile", 2.8, cor_y0, 29.8, cor_y1, ambient_lux=420.0)

        init_state = "CLOSED" if stage >= 2 else "OPEN"
        self.service_lift = ServiceLiftStateMachineV5(
            cabin_x0=0.4,
            cabin_y0=cor_y0,
            cabin_x1=2.8,
            cabin_y1=cor_y1,
            door_x=2.80,
            door_y_center=3.50,
            door_half_width=0.62,
            state=init_state,
            door_open_frac=1.0 if init_state == "OPEN" else 0.0,
            closed_wait_s=0.8 if stage == 2 else 1.2,
            open_hold_s=12.0,
        )

        # Start inside lift facing -x so robot exits cleanly backwards (0-deg spin!)
        start_x, start_y, start_yaw = 1.55, 3.50, math.pi
        goal_x = self.rng.uniform(23.5, 26.5)
        waypoints = [(4.8, 3.50), (14.5, 3.50), (goal_x, 3.50)]

        # Alternating flat doorways with realistic Indian corridor micro-clutter
        flat_xs = [7.4, 12.2, 17.0, 21.4]
        for idx, fx in enumerate(flat_xs):
            side = 1.0 if (idx % 2 == 0) else -1.0
            wall_y = cor_y1 if side > 0 else cor_y0

            # Rangoli doorstep no-go (flush against flat doorway!)
            if idx in (0, 2):
                self._add_actor(
                    HazardActorV5(
                        entity_id=f"z6_rangoli_{idx}",
                        kind="rangoli_nogo",
                        semantic_id=19,
                        x=fx + self.rng.uniform(-0.25, 0.25),
                        y=wall_y - side * 0.34,
                        radius=0.35,
                        height=0.004,
                        danger_code=DANGER_CULTURAL_OR_GROUND,
                        traversable=True,
                        ultrasonic_detectable=False,
                        is_cultural_nogo=True,
                    )
                )

            # Outward-swinging safety grill door
            if stage >= 2 and idx in (1, 3):
                open_delta = -0.92 if side > 0 else 0.92
                gd = SafetyGrillDoorV5(
                    door_id=f"z6_grill_{idx}",
                    hinge_x=fx + 0.8,
                    hinge_y=wall_y - side * 0.04,
                    leaf_length_m=0.68,
                    closed_yaw=0.0,
                    open_delta_rad=open_delta,
                    current_frac=0.30 if stage == 2 else 0.50,
                    trigger_dist_m=4.2,
                )
                self.grill_doors.append(gd)
                cx, cy, ang = gd.center_and_yaw()
                self._add_actor(
                    HazardActorV5(
                        entity_id=gd.door_id,
                        kind="safety_grill_door",
                        semantic_id=20,
                        x=cx,
                        y=cy,
                        yaw=ang,
                        radius=0.35,
                        height=2.10,
                        safety_bubble_m=0.35,
                        danger_code=DANGER_STATIC,
                        half_length=gd.leaf_length_m * 0.5,
                        half_width=0.05,
                    )
                )

            # Corridor v5 props against flat doorway (leaving >= 1.25 m clear lane!)
            px = fx - 1.45
            py = wall_y - side * 0.28
            if idx == 0:
                self._add_actor(
                    HazardActorV5("z6_chappals", "loose_footwear", 17, px, py, radius=0.22, height=0.13,
                                  danger_code=DANGER_STATIC, ultrasonic_detectable=False)
                )
            elif idx == 1:
                self._add_actor(
                    HazardActorV5("z6_bisleri", "water_can_20l", 35, px, py, radius=0.26, height=0.98,
                                  danger_code=DANGER_STATIC)
                )
            elif idx == 2:
                self._add_actor(
                    HazardActorV5("z6_renovation", "renovation_clutter", 39, px, wall_y - side * 0.34,
                                  yaw=0.0, radius=0.38, height=1.80, danger_code=DANGER_STATIC,
                                  half_length=0.52, half_width=0.28)
                )
            else:
                self._add_actor(
                    HazardActorV5("z6_dustbins_cloth", "cloth_drying_stand", 40, px, wall_y - side * 0.30,
                                  yaw=0.0, radius=0.35, height=1.06, danger_code=DANGER_STATIC,
                                  half_length=0.55, half_width=0.24)
                )

        # Dynamic F12 residents (hug corridor handrail cleanly so slim 0.50m robot passes safely!)
        if stage >= 1:
            self._make_human("z6_elderly", "human_elderly", self.rng.uniform(13.0, 15.5), 2.66, 22.0, 2.66)
        if stage >= 2:
            self._make_human("z6_saree", "human_adult_saree", self.rng.uniform(18.5, 21.5), 4.32, 8.0, 4.32)
        if stage >= 3:
            self._make_human("z6_toddler", "human_toddler", self.rng.uniform(9.5, 11.2), 2.72, 13.0, 2.72)

        return ZoneConfigV5(
            zone_name="zone_6_tower_lift_f12",
            level="F12",
            width_m=W,
            height_m=H,
            start_x=start_x,
            start_y=start_y,
            start_yaw=start_yaw,
            waypoints=waypoints,
            speed_cap_mps=0.92,
            weather=weather,
            blackout_scheduled_s=None,
            blackout_duration_s=0.0,
            bidirectional_start=True,
            grid_resolution_m=0.25,
            static_inflate_m=0.36,
        )

    # -----------------------------------------------------------------------
    # Physics / World Tick
    # -----------------------------------------------------------------------

    def step(self, dt: float, robot_x: float, robot_y: float, robot_v: float, robot_yaw: float) -> dict[str, Any]:
        assert self.zone_cfg is not None
        self.sim_time_s += dt
        cfg = self.zone_cfg

        for d in (self._rangoli_cooldowns, self._leash_cooldowns, self._near_miss_cooldowns):
            for k in list(d.keys()):
                d[k] -= dt
                if d[k] <= 0.0:
                    del d[k]

        self._ball_alert_timer_s = max(0.0, self._ball_alert_timer_s - dt)

        # Blackout & HDR shock
        if cfg.blackout_scheduled_s is not None:
            t0 = cfg.blackout_scheduled_s
            self.blackout_active = t0 <= self.sim_time_s <= (t0 + cfg.blackout_duration_s)
        else:
            self.blackout_active = cfg.weather.regime == "dg_blackout_robot_led"

        lux = self.get_ambient_lux(robot_x, robot_y)
        if self._last_lux > 0.0 and (lux / max(self._last_lux, 1.0) > 7.5 or self._last_lux / max(lux, 1.0) > 7.5):
            self.hdr_blind_timer_s = 1.1
        self._last_lux = lux
        self.hdr_blind_timer_s = max(0.0, self.hdr_blind_timer_s - dt)

        # Working Service Lift
        if self.service_lift is not None:
            self.service_lift.step(dt, robot_x, robot_y)

        # Frameless Glass Doors
        for gd in self.glass_doors:
            bx0, by0, bx1, by1 = gd.box()
            nx = max(bx0, min(robot_x, bx1))
            ny = max(by0, min(robot_y, by1))
            dist = math.hypot(robot_x - nx, robot_y - ny)
            if gd.state == "CLOSED":
                if dist < 2.25 and abs(robot_v) < 0.40:
                    gd.wait_accum_s += dt
                    if gd.wait_accum_s >= gd.required_stop_s:
                        gd.state = "OPENING"
                else:
                    gd.wait_accum_s = max(0.0, gd.wait_accum_s - dt * 0.35)
            elif gd.state == "OPENING":
                gd.open_frac = min(1.0, gd.open_frac + dt / 0.80)
                if gd.open_frac >= 1.0:
                    gd.state = "OPEN"

        # Outward-Swinging Safety Grill Doors
        for sgd in self.grill_doors:
            dist = math.hypot(robot_x - sgd.hinge_x, robot_y - sgd.hinge_y)
            if sgd.state == "CLOSED" and dist < sgd.trigger_dist_m:
                sgd.state = "SWINGING_OPEN"
            elif sgd.state == "SWINGING_OPEN":
                sgd.current_frac = min(1.0, sgd.current_frac + sgd.swing_speed * dt)
                if sgd.current_frac >= 1.0:
                    sgd.state = "OPEN"
                    sgd.hold_timer_s = 4.5
            elif sgd.state == "OPEN":
                sgd.hold_timer_s -= dt
                if sgd.hold_timer_s <= 0.0 and dist > 2.4:
                    sgd.state = "SWINGING_CLOSED"
            elif sgd.state == "SWINGING_CLOSED":
                sgd.current_frac = max(0.15, sgd.current_frac - sgd.swing_speed * 0.7 * dt)
                if sgd.current_frac <= 0.15:
                    sgd.state = "CLOSED"
            actor = self.actors_by_id.get(sgd.door_id)
            if actor is not None:
                cx, cy, ang = sgd.center_and_yaw()
                actor.x, actor.y, actor.yaw = cx, cy, ang

        # Rolling Ball + Delayed Child-Chasing-Ball Reflex state machine
        for pair in self.ball_child_pairs:
            ball = self.actors_by_id.get(pair.ball_id)
            child = self.actors_by_id.get(pair.child_id)
            if ball is None or child is None:
                continue
            if not pair.triggered:
                dist_b = math.hypot(robot_x - ball.x, robot_y - ball.y)
                if dist_b < ball.trigger_dist and robot_x < ball.x + 1.5:
                    pair.triggered = True
                    ball.behavior_state = "BALL_ROLLING"
                    self._ball_alert_timer_s = max(self._ball_alert_timer_s, pair.delay_s + 2.2)
            else:
                pair.elapsed_since_ball_s += dt
                if not pair.child_launched and pair.elapsed_since_ball_s >= pair.delay_s:
                    pair.child_launched = True
                    child.behavior_state = "CHILD_CHASING_BALL"

        # Step Dynamic Actors
        for a in self.actors:
            if not a.is_dynamic:
                continue
            dx_r = robot_x - a.x
            dy_r = robot_y - a.y
            dist_r = math.hypot(dx_r, dy_r)

            st = a.behavior_state
            if st in ("SLEEPING", "BALL_WAITING", "CHILD_WAITING_BALL", "PIGEON_GONE"):
                a.vx, a.vy = 0.0, 0.0
                continue

            if st == "PIGEON_PECKING":
                a.vx, a.vy = 0.0, 0.0
                if dist_r < a.trigger_dist:
                    a.behavior_state = "PIGEON_FLYING"
                    self._pigeons_flushed.add(a.entity_id)
                continue

            if st == "PIGEON_FLYING":
                tx, ty = a.target_x - a.x, a.target_y - a.y
                td = math.hypot(tx, ty)
                a.z = min(3.0, a.z + 2.2 * dt)
                if td < 0.5 or a.z >= 2.8:
                    a.behavior_state = "PIGEON_GONE"
                    a.vx, a.vy = 0.0, 0.0
                else:
                    a.vx = (tx / td) * a.speed_pref
                    a.vy = (ty / td) * a.speed_pref

            elif st == "BALL_ROLLING":
                tx, ty = a.target_x - a.x, a.target_y - a.y
                td = math.hypot(tx, ty)
                if td < 0.35:
                    a.vx, a.vy = 0.0, 0.0
                    a.behavior_state = "SLEEPING"
                else:
                    a.vx = (tx / td) * a.speed_pref
                    a.vy = (ty / td) * a.speed_pref
                    a.yaw = math.atan2(a.vy, a.vx)

            elif st == "CHILD_CHASING_BALL":
                tx, ty = a.target_x - a.x, a.target_y - a.y
                td = math.hypot(tx, ty)
                if td < 0.35:
                    a.vx, a.vy = 0.0, 0.0
                    a.behavior_state = "SLEEPING"
                else:
                    # Realistic self-preservation stop if robot is directly in front and already stopped
                    spd = a.speed_pref * (0.15 if dist_r < 1.15 else 1.0)
                    a.vx = (tx / td) * spd
                    a.vy = (ty / td) * spd
                    a.yaw = math.atan2(a.vy, a.vx)

            elif st == "HIDING":
                a.vx, a.vy = 0.0, 0.0
                if dist_r < a.trigger_dist:
                    a.behavior_state = "DARTING_ACTIVE"

            elif st == "DARTING_ACTIVE":
                tx, ty = a.target_x - a.x, a.target_y - a.y
                td = math.hypot(tx, ty)
                if td < 0.35:
                    a.vx, a.vy = 0.0, 0.0
                    a.behavior_state = "SLEEPING"
                else:
                    spd = a.speed_pref * (0.20 if dist_r < 0.95 else 1.0)
                    a.vx = (tx / td) * spd
                    a.vy = (ty / td) * spd
                    a.yaw = math.atan2(a.vy, a.vx)

            elif st == "GOLF_CART_CRUISE":
                tx, ty = a.target_x - a.x, a.target_y - a.y
                td = math.hypot(tx, ty)
                if td < 0.6:
                    a.home_x, a.target_x = a.target_x, a.home_x
                    a.home_y, a.target_y = a.target_y, a.home_y
                    tx, ty = a.target_x - a.x, a.target_y - a.y
                    td = max(0.1, math.hypot(tx, ty))
                # Golf cart driver politely yields if robot is ahead within 4.0m
                fwd_dx, fwd_dy = tx / td, ty / td
                proj_ahead = dx_r * fwd_dx + dy_r * fwd_dy
                lat_sep = abs(-dx_r * fwd_dy + dy_r * fwd_dx)
                spd = 0.0 if (0.0 < proj_ahead < 4.2 and lat_sep < 1.55) else a.speed_pref
                a.vx = fwd_dx * spd
                a.vy = fwd_dy * spd
                a.yaw = math.atan2(fwd_dy, fwd_dx)

            elif st == "REVERSING":
                edge_r, _ = a.point_distance_and_hit(robot_x, robot_y, self.ROBOT_RADIUS)
                if dist_r < a.trigger_dist or a.phase > 0.0:
                    a.phase += dt
                    tx, ty = a.target_x - a.x, a.target_y - a.y
                    td = math.hypot(tx, ty)
                    if td < 0.35:
                        a.vx, a.vy = 0.0, 0.0
                    else:
                        # Reversing SUV driver stops on backup sensors before hitting robot!
                        spd = 0.0 if edge_r < 1.15 else a.speed_pref
                        a.vx = (tx / td) * spd
                        a.vy = (ty / td) * spd
                else:
                    a.vx, a.vy = 0.0, 0.0

            elif st == "WADDLING":
                a.phase += dt * 1.8
                tx, ty = a.target_x - a.x, a.target_y - a.y
                td = math.hypot(tx, ty)
                if td < 0.4:
                    a.home_x, a.target_x = a.target_x, a.home_x
                    a.home_y, a.target_y = a.target_y, a.home_y
                    tx, ty = a.target_x - a.x, a.target_y - a.y
                    td = max(0.1, math.hypot(tx, ty))
                base_ang = math.atan2(ty, tx) + 0.40 * math.sin(a.phase)
                spd = a.speed_pref * (0.20 if dist_r < 1.25 else 1.0)
                a.vx = math.cos(base_ang) * spd
                a.vy = math.sin(base_ang) * spd
                a.yaw = base_ang

            elif st == "DARTING":
                tx, ty = a.target_x - a.x, a.target_y - a.y
                td = math.hypot(tx, ty)
                if td < 0.45:
                    a.home_x, a.target_x = a.target_x, a.home_x
                    a.home_y, a.target_y = a.target_y, a.home_y
                    tx, ty = a.target_x - a.x, a.target_y - a.y
                    td = max(0.1, math.hypot(tx, ty))
                boost = 1.20 if (1.4 < dist_r < a.trigger_dist) else 0.72
                if dist_r < 1.25:
                    boost = 0.12
                a.vx = (tx / td) * a.speed_pref * boost
                a.vy = (ty / td) * a.speed_pref * boost
                a.yaw = math.atan2(a.vy, a.vx)

            elif st == "LEASHED_DOG":
                owner = self.actors_by_id.get(a.extra.get("owner_id", ""))
                if owner is not None:
                    a.phase += dt * 1.3
                    llen = float(a.extra.get("leash_len", 2.2))
                    side = float(a.extra.get("dog_side", 1.0))
                    perp = owner.yaw + (math.pi * 0.5 * side) + 0.20 * math.sin(a.phase)
                    des_x = owner.x + math.cos(perp) * llen
                    des_y = owner.y + math.sin(perp) * llen
                    ex, ey = des_x - a.x, des_y - a.y
                    ed = math.hypot(ex, ey)
                    spd = min(1.3, ed * 2.4)
                    a.vx = (ex / max(ed, 1e-4)) * spd
                    a.vy = (ey / max(ed, 1e-4)) * spd
                    # Realistic owner leash-pull when delivery robot passes close by
                    edge_r = dist_r - (a.radius + self.ROBOT_RADIUS)
                    if edge_r < 0.90:
                        # Owner shortens retractable leash toward themselves as robot rolls past
                        ex2, ey2 = owner.x - a.x, owner.y - a.y
                        ed2 = max(1e-4, math.hypot(ex2, ey2))
                        a.vx = (ex2 / ed2) * 0.45 if ed2 > 0.6 else 0.0
                        a.vy = (ey2 / ed2) * 0.45 if ed2 > 0.6 else 0.0
                    a.yaw = owner.yaw

            else:
                # PATROL / SLOW_WALK / PHONE_WALK / TROTTING
                tx, ty = a.target_x - a.x, a.target_y - a.y
                td = math.hypot(tx, ty)
                if td < 0.4:
                    a.home_x, a.target_x = a.target_x, a.home_x
                    a.home_y, a.target_y = a.target_y, a.home_y
                    tx, ty = a.target_x - a.x, a.target_y - a.y
                    td = max(0.1, math.hypot(tx, ty))
                ang = math.atan2(ty, tx)
                if st == "PHONE_WALK":
                    a.phase += dt * 1.2
                    ang += 0.14 * math.sin(a.phase)
                spd = a.speed_pref
                if dist_r < 1.15:
                    spd *= 0.15 if st != "PHONE_WALK" else 0.40
                a.vx = math.cos(ang) * spd
                a.vy = math.sin(ang) * spd
                a.yaw = ang

            # Realistic human/animal self-preservation: if the robot is calmly yielded/slow
            # and a living actor is about to walk directly into its bumper, pause/sidestep slightly!
            if (
                not a.is_harmless_fauna
                and not a.is_rolling_ball
                and a.danger_code >= DANGER_HUMAN_ADULT
            ):
                edge_r = dist_r - (a.radius + self.ROBOT_RADIUS)
                closing = (a.vx * dx_r + a.vy * dy_r) / max(dist_r, 1e-4)
                if edge_r < 0.65 and closing > 0.02 and abs(robot_v) < 0.55:
                    # Polite pause/sidestep away from calmly approaching robot
                    tx_n = -dy_r / max(dist_r, 1e-4)
                    ty_n = dx_r / max(dist_r, 1e-4)
                    a.vx = tx_n * 0.25
                    a.vy = ty_n * 0.25

            nx = _clamp(a.x + a.vx * dt, 0.5, cfg.width_m - 0.5)
            ny = _clamp(a.y + a.vy * dt, 0.5, cfg.height_m - 0.5)
            # Keep corridor actors inside F12 corridor walls
            if cfg.zone_name == "zone_6_tower_lift_f12":
                ny = _clamp(ny, 2.66, 4.34)
            a.x, a.y = nx, ny

        return {
            "blackout_active": self.blackout_active,
            "hdr_blind": self.hdr_blind_timer_s > 0.0,
            "ball_alert_active": self._ball_alert_timer_s > 0.0,
            "pigeons_flushed": len(self._pigeons_flushed),
        }

    # -----------------------------------------------------------------------
    # Floor, Weather & Lighting Queries
    # -----------------------------------------------------------------------

    def get_ambient_lux(self, rx: float, ry: float) -> float:
        assert self.zone_cfg is not None
        if self.blackout_active:
            return 2.0
        for fz in reversed(self.floor_zones):
            if fz.x0 <= rx <= fz.x1 and fz.y0 <= ry <= fz.y1:
                return fz.ambient_lux
        return self.zone_cfg.weather.lux

    def get_floor_properties(self, rx: float, ry: float) -> tuple[float, float, float, str]:
        """Return (effective_mu, ramp_grade_pct, bump_mm, material_key)."""
        assert self.zone_cfg is not None
        wet = self.zone_cfg.weather.wetness
        # Standing water puddle overrides friction cleanly
        for a in self.actors:
            if a.is_puddle and math.hypot(rx - a.x, ry - a.y) < a.radius:
                return (_clamp(0.20 * self.friction_scale, 0.16, 0.45), 0.0, 0.0, "monsoon_puddle_water")

        for fz in reversed(self.floor_zones):
            if fz.x0 <= rx <= fz.x1 and fz.y0 <= ry <= fz.y1:
                base_mu = fz.dry_friction * (1.0 - wet) + fz.wet_friction * wet
                if fz.material_key == "soapy_carwash_epoxy":
                    base_mu = min(base_mu, 0.18)
                return (_clamp(base_mu * self.friction_scale, 0.16, 0.95), fz.ramp_grade_pct, fz.bump_mm, fz.material_key)
        return (_clamp(0.78 * self.friction_scale, 0.16, 0.95), 0.0, 1.0, "interlocking_pavers")

    def get_effective_glare_degradation(self) -> float:
        """Return [0..1] front-camera degradation from glare/HDR/highbeam/blackout."""
        assert self.zone_cfg is not None
        w = self.zone_cfg.weather
        deg = 0.0
        if self.blackout_active:
            deg = max(deg, 0.80)
        if self.hdr_blind_timer_s > 0.0:
            deg = max(deg, 0.85)
        if w.highbeam:
            deg = max(deg, 0.72)
        elif w.glare >= 0.65:
            deg = max(deg, (w.glare - 0.45) * 0.85)
        return _clamp(deg, 0.0, 0.92)

    # -----------------------------------------------------------------------
    # Honest Partial-Observability Sensors (Radar + Closing Vel, Ultrasonic, Cliff)
    # -----------------------------------------------------------------------

    def compute_camera_radar_16_with_vel(
        self,
        rx: float,
        ry: float,
        ryaw: float,
        rv: float,
        max_range: float = 10.0,
        noise_scale: float = 1.0,
    ) -> tuple[list[float], list[float], list[float]]:
        """
        16-sector semantic obstacle radar returning:
          - dists[16]: closest obstacle distance [0..max_range]
          - dangers[16]: semantic danger code [-0.5..+1.0]
          - v_close[16]: radial closing velocity m/s (+ = approaching robot!)

        Camera radar is BLIND to frameless glass doors, ignores harmless flying/pecking
        pigeons, and degrades honestly during glare/HDR/rain/dust/blackout!
        """
        assert self.zone_cfg is not None
        w = self.zone_cfg.weather
        glare_deg = self.get_effective_glare_degradation()
        weather_noise = (0.04 + 0.14 * w.rain + 0.12 * w.dust) * noise_scale

        # Collect blocking lift door box (visible to camera!)
        lift_box = self.service_lift.door_box() if self.service_lift is not None else None
        rvx = rv * math.cos(ryaw)
        rvy = rv * math.sin(ryaw)

        dists = [max_range] * 16
        dangers = [DANGER_NONE] * 16
        v_close = [0.0] * 16

        # Pre-collect active leash segments (visible via pet_leash_pair detection!)
        leash_segs: list[tuple[float, float, float, float, float, float]] = []
        for lp in self.leash_pairs:
            if not lp.active:
                continue
            ow = self.actors_by_id.get(lp.owner_id)
            dg = self.actors_by_id.get(lp.dog_id)
            if ow is not None and dg is not None:
                if abs(ow.x - rx) + abs(ow.y - ry) < max_range + 4.0:
                    leash_segs.append((ow.x, ow.y, dg.x, dg.y, 0.5 * (ow.vx + dg.vx), 0.5 * (ow.vy + dg.vy)))

        for sec in range(16):
            ang = ryaw + sec * (math.tau / 16.0)
            dx = math.cos(ang)
            dy = math.sin(ang)

            # Front 3 sectors lose range during highbeam / sunset / HDR glare
            is_front = sec in (0, 1, 15)
            eff_max = max_range * (1.0 - 0.42 * glare_deg) if is_front else max_range
            if self.blackout_active:
                eff_max = min(eff_max, 4.5 if is_front else 2.8)

            best_d = eff_max
            best_g = DANGER_NONE
            best_vc = 0.0

            # 1. Static walls
            for x0, y0, x1, y1 in self._wall_tuples:
                d = ray_aabb_distance(rx, ry, dx, dy, x0, y0, x1, y1, best_d)
                if d < best_d:
                    best_d = d
                    best_g = DANGER_STATIC
                    best_vc = rvx * dx + rvy * dy

            # 2. Closed service lift door
            if lift_box is not None:
                d = ray_aabb_distance(rx, ry, dx, dy, lift_box[0], lift_box[1], lift_box[2], lift_box[3], best_d)
                if d < best_d:
                    best_d = d
                    best_g = DANGER_STATIC
                    best_vc = rvx * dx + rvy * dy

            # 3. Actors (skip camera-transparent glass, harmless pigeons, puddles, bumps, rangolis)
            for a in self.actors:
                if a.camera_transparent or a.is_harmless_fauna or a.is_puddle or a.is_bump or a.is_cultural_nogo:
                    continue
                if a.behavior_state in ("PIGEON_GONE", "BALL_WAITING", "CHILD_WAITING_BALL"):
                    continue
                if abs(a.x - rx) + abs(a.y - ry) > best_d + 3.8:
                    continue
                if a.half_length > 0.0 and a.half_width > 0.0:
                    d = ray_obb_distance(rx, ry, dx, dy, a.x, a.y, a.yaw, a.half_length + 0.08, a.half_width + 0.08, best_d)
                else:
                    d = ray_circle_distance(rx, ry, dx, dy, a.x, a.y, a.radius + 0.14, best_d)
                if d < best_d:
                    # Thin-spoke bicycle / motorcycle slight depth jitter
                    if a.thin_spoke_noise:
                        d = max(0.05, d + self.rng.gauss(0.0, 0.10))
                    if d < best_d:
                        best_d = d
                        best_g = a.danger_code
                        # Radial closing velocity: positive when distance shrinking!
                        best_vc = (rvx - a.vx) * dx + (rvy - a.vy) * dy

            # 4. Perceived Pet-Leash No-Cut Barrier Segment
            for ax, ay, bx, by, lvx, lvy in leash_segs:
                d = ray_segment_distance(rx, ry, dx, dy, ax, ay, bx, by, best_d)
                if d < best_d:
                    best_d = d
                    best_g = DANGER_VULNERABLE_DYNAMIC
                    best_vc = (rvx - lvx) * dx + (rvy - lvy) * dy

            # Apply rain/dust/glare Gaussian measurement noise
            if best_d < eff_max:
                best_d = _clamp(best_d + self.rng.gauss(0.0, weather_noise), 0.05, max_range)
                best_vc = _clamp(best_vc + self.rng.gauss(0.0, 0.08 * noise_scale), -4.5, 4.5)
            else:
                best_d = eff_max
                best_vc = 0.0

            dists[sec] = best_d
            dangers[sec] = best_g
            v_close[sec] = best_vc

        return (dists, dangers, v_close)

    def compute_ultrasonic_beams(
        self, rx: float, ry: float, ryaw: float, max_range: float = 2.5, noise_std: float = 0.015
    ) -> list[float]:
        """
        8 deterministic waterproof ultrasonic bumper beams (0, +38, -38, +90, -90, 180, +142, -142 deg)
        with realistic +/-15 deg acoustic beam cones (prevents artificial needle-ray blind wedges!).
        Detects frameless glass doors & closed lift doors in pitch dark and blinding glare!
        """
        rel_angles = (0.0, 0.5236, -0.5236, 1.5708, -1.5708, math.pi, 2.6180, -2.6180)
        cone_offsets = (-0.16, 0.0, 0.16)  # Realistic +/-9 deg focused ultrasonic transducer cone
        lift_box = self.service_lift.door_box() if self.service_lift is not None else None
        glass_boxes = [gd.box() for gd in self.glass_doors if gd.is_blocking()]

        # Pre-filter nearby solid actors once per call (keeps 2,000+ steps/s speed!)
        near_actors: list[HazardActorV5] = []
        for a in self.actors:
            if not a.ultrasonic_detectable or a.is_harmless_fauna or a.traversable:
                continue
            if a.behavior_state in ("PIGEON_GONE", "BALL_WAITING", "CHILD_WAITING_BALL"):
                continue
            if abs(a.x - rx) + abs(a.y - ry) <= max_range + 3.0:
                near_actors.append(a)

        out: list[float] = []
        for rel in rel_angles:
            best_d = max_range
            for off in cone_offsets:
                ang = ryaw + rel + off
                dx, dy = math.cos(ang), math.sin(ang)

                for x0, y0, x1, y1 in self._wall_tuples:
                    d = ray_aabb_distance(rx, ry, dx, dy, x0, y0, x1, y1, best_d)
                    if d < best_d:
                        best_d = d
                if lift_box is not None:
                    d = ray_aabb_distance(rx, ry, dx, dy, lift_box[0], lift_box[1], lift_box[2], lift_box[3], best_d)
                    if d < best_d:
                        best_d = d
                for gb in glass_boxes:
                    d = ray_aabb_distance(rx, ry, dx, dy, gb[0], gb[1], gb[2], gb[3], best_d)
                    if d < best_d:
                        best_d = d

                for a in near_actors:
                    if a.half_length > 0.0 and a.half_width > 0.0:
                        d = ray_obb_distance(rx, ry, dx, dy, a.x, a.y, a.yaw, a.half_length, a.half_width, best_d)
                    else:
                        d = ray_circle_distance(rx, ry, dx, dy, a.x, a.y, a.radius, best_d)
                    if d < best_d:
                        best_d = d

            # Edge distance from robot bumper
            bumper_d = max(0.0, best_d - self.ROBOT_RADIUS)
            if noise_std > 0.0 and bumper_d < max_range:
                bumper_d = _clamp(bumper_d + self.rng.gauss(0.0, noise_std), 0.0, max_range)
            out.append(bumper_d)
        return out

    def compute_cliff_sensors(
        self, rx: float, ry: float, ryaw: float, max_range: float = 2.0
    ) -> list[float]:
        """
        4 downward-looking ToF cliff rangefinders at robot corners (FL, FR, RL, RR).
        Returns distance to nearest cliff edge in [0.0 .. max_range] (0.0 = over drop-off!).
        """
        if not self.cliffs:
            return [max_range, max_range, max_range, max_range]

        c = math.cos(ryaw)
        s = math.sin(ryaw)
        corners_local = (
            (+0.32, +0.22),  # FL
            (+0.32, -0.22),  # FR
            (-0.32, +0.22),  # RL
            (-0.32, -0.22),  # RR
        )
        readings: list[float] = []
        for lx, ly in corners_local:
            wx = rx + lx * c - ly * s
            wy = ry + lx * s + ly * c
            best = max_range
            for cl in self.cliffs:
                d = point_to_aabb_distance(wx, wy, cl.x0, cl.y0, cl.x1, cl.y1)
                if d < best:
                    best = d
            readings.append(best)
        return readings

    def get_micro_hazard_cues(self, rx: float, ry: float, ryaw: float, cue_range: float = 6.0) -> dict[str, float]:
        """Compute clean egocentric cues for rolling ball, Rangoli, pet leash, and bumps/rough floor."""
        # 1. Rolling ball / chasing-child anticipatory alert
        ball_prox = 0.0
        for a in self.actors:
            if a.is_rolling_ball and a.behavior_state == "BALL_ROLLING":
                d = math.hypot(a.x - rx, a.y - ry)
                if d < 9.0:
                    ball_prox = max(ball_prox, 1.0 - d / 9.0)
        if self._ball_alert_timer_s > 0.0:
            ball_prox = max(ball_prox, min(1.0, self._ball_alert_timer_s / 1.5))

        # 2. Nearest Rangoli or Pet-Leash signed lateral avoidance cue
        best_threat_d = cue_range
        best_threat_ang = 0.0
        for a in self.actors:
            if a.is_cultural_nogo:
                d = max(0.0, math.hypot(a.x - rx, a.y - ry) - a.radius)
                if d < best_threat_d:
                    best_threat_d = d
                    best_threat_ang = _wrap_angle(math.atan2(a.y - ry, a.x - rx) - ryaw)

        for lp in self.leash_pairs:
            if not lp.active:
                continue
            ow = self.actors_by_id.get(lp.owner_id)
            dg = self.actors_by_id.get(lp.dog_id)
            if ow is not None and dg is not None:
                d, cx, cy = point_to_segment_closest(rx, ry, ow.x, ow.y, dg.x, dg.y)
                if d < best_threat_d:
                    best_threat_d = d
                    best_threat_ang = _wrap_angle(math.atan2(cy - ry, cx - rx) - ryaw)

        threat_urg = max(0.0, 1.0 - best_threat_d / cue_range)
        # Signed cue: + when threat is on robot's left, - when on right
        signed_side = 1.0 if math.sin(best_threat_ang) >= 0.0 else -1.0
        rangoli_leash_signed = signed_side * threat_urg if threat_urg > 0.05 else 0.0

        # 3. Speed breaker / hose / EV cable / broken rough paver lookahead
        bump_urg = 0.0
        _, _, curr_bump_mm, _ = self.get_floor_properties(rx, ry)
        if curr_bump_mm >= 12.0:
            bump_urg = 1.0
        # Also look 1.8m ahead along robot heading for rough floorings
        fx = rx + 1.8 * math.cos(ryaw)
        fy = ry + 1.8 * math.sin(ryaw)
        _, _, ahead_bump_mm, _ = self.get_floor_properties(fx, fy)
        if ahead_bump_mm >= 12.0:
            bump_urg = max(bump_urg, 0.85)

        for a in self.actors:
            if a.is_bump:
                d, _ = a.point_distance_and_hit(rx, ry, self.ROBOT_RADIUS)
                if d < 2.8:
                    ang = abs(_wrap_angle(math.atan2(a.y - ry, a.x - rx) - ryaw))
                    if ang < 1.25 or d < 0.7:
                        bump_urg = max(bump_urg, 1.0 - max(0.0, d) / 2.8)

        return {
            "ball_alert": _clamp(ball_prox, 0.0, 1.0),
            "rangoli_leash_signed": _clamp(rangoli_leash_signed, -1.0, 1.0),
            "bump_rough_urg": _clamp(bump_urg, 0.0, 1.0),
            "nearest_cultural_or_leash_m": best_threat_d,
        }

    # -----------------------------------------------------------------------
    # Step Event Detection (Collisions, Cliff Falls, Rangoli, Leash, Bumps)
    # -----------------------------------------------------------------------

    def check_step_events(
        self, prev_x: float, prev_y: float, rx: float, ry: float, rv: float
    ) -> dict[str, Any]:
        ev: dict[str, Any] = {
            "collision": False,
            "collision_cause": "none",
            "cliff_fall": False,
            "cliff_cause": "none",
            "rangoli_violation": False,
            "leash_violation": False,
            "social_bubble_penalty": 0.0,
            "over_speed_breaker": False,
            "over_hose_or_cable": False,
            "near_miss_avoided": False,
        }

        r = self.ROBOT_RADIUS

        # 1. Catastrophic Cliff Fall check (crossing open staircase / pool / 15cm curb drop-off!)
        for cl in self.cliffs:
            if (cl.x0 + 0.05) <= rx <= (cl.x1 - 0.05) and (cl.y0 + 0.05) <= ry <= (cl.y1 - 0.05):
                ev["cliff_fall"] = True
                ev["cliff_cause"] = f"{cl.label}:{cl.cliff_id}"
                return ev
            if circle_aabb_intersects(rx, ry, r * 0.55, cl.x0, cl.y0, cl.x1, cl.y1):
                ev["cliff_fall"] = True
                ev["cliff_cause"] = f"{cl.label}:{cl.cliff_id}"
                return ev

        # 2. Solid walls
        for w in self.walls:
            if w.active and circle_aabb_intersects(rx, ry, r, w.x0, w.y0, w.x1, w.y1):
                ev["collision"] = True
                ev["collision_cause"] = f"wall:{w.wall_id}"
                return ev

        # 3. Closed Service Lift Door
        if self.service_lift is not None:
            lb = self.service_lift.door_box()
            if lb is not None and circle_aabb_intersects(rx, ry, r, lb[0], lb[1], lb[2], lb[3]):
                ev["collision"] = True
                ev["collision_cause"] = "lift_door:closed_service_lift"
                return ev

        # 4. Closed Frameless Glass Doors
        for gd in self.glass_doors:
            if gd.is_blocking():
                bx0, by0, bx1, by1 = gd.box()
                if circle_aabb_intersects(rx, ry, r, bx0, by0, bx1, by1):
                    ev["collision"] = True
                    ev["collision_cause"] = f"glass_door:{gd.door_id}"
                    return ev

        # 5. Actors (skip harmless pigeons, waiting balls/children)
        for a in self.actors:
            if a.is_harmless_fauna or a.behavior_state in ("PIGEON_GONE", "BALL_WAITING", "CHILD_WAITING_BALL"):
                continue
            edge_d, hit = a.point_distance_and_hit(rx, ry, r)

            if a.is_cultural_nogo:
                if hit and a.entity_id not in self._rangoli_cooldowns:
                    ev["rangoli_violation"] = True
                    self._rangoli_cooldowns[a.entity_id] = 2.0
                continue

            if a.is_bump:
                if hit:
                    if a.kind == "speed_breaker":
                        ev["over_speed_breaker"] = True
                    else:
                        ev["over_hose_or_cable"] = True
                continue

            if a.is_puddle or a.is_rolling_ball:
                continue

            if hit and not a.traversable:
                ev["collision"] = True
                ev["collision_cause"] = f"{a.kind}:{a.entity_id}"
                return ev

            # Social safety bubble penalty around vulnerable living actors
            if a.safety_bubble_m > 0.0 and edge_d < a.safety_bubble_m:
                pen = (a.safety_bubble_m - edge_d) / a.safety_bubble_m
                speed_mult = 0.35 + abs(rv) * 0.85
                ev["social_bubble_penalty"] += pen * speed_mult * (1.4 if a.danger_code >= DANGER_VULNERABLE_DYNAMIC else 0.7)
                if a.is_dynamic and edge_d < 0.45 and abs(rv) < 0.35 and a.entity_id not in self._near_miss_cooldowns:
                    ev["near_miss_avoided"] = True
                    self._near_miss_cooldowns[a.entity_id] = 3.0

        # 6. Invisible Pet-Dog Leash Line-Segment Crossing Check
        for lp in self.leash_pairs:
            if not lp.active or lp.pair_id in self._leash_cooldowns:
                continue
            ow = self.actors_by_id.get(lp.owner_id)
            dg = self.actors_by_id.get(lp.dog_id)
            if ow is not None and dg is not None:
                crossed = segment_intersects_segment(prev_x, prev_y, rx, ry, ow.x, ow.y, dg.x, dg.y)
                d_seg, _, _ = point_to_segment_closest(rx, ry, ow.x, ow.y, dg.x, dg.y)
                if crossed or d_seg < (r * 0.85):
                    ev["leash_violation"] = True
                    self._leash_cooldowns[lp.pair_id] = 2.5

        return ev
