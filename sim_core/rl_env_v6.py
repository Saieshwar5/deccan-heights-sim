"""
v6 Multi-World Generalization Simulator & Memory-RL Gymnasium Environment
(`MultiWorldIndianSocietyEnv`) for HydBot-4W across ALL 5 Indian Society World
Archetypes + Procedural Random Society + 8 Weather/Lighting Regimes +
Interactive Social Psychology + 6 Hardware Fault Profiles.

Single source of truth: `config/indian_society_v6_catalog.json`
  - 55 semantic classes (v4 + v5 + v6 classes 45..54)
  - 5 Indian Society World Archetypes + `"all"` + `"procedural"`:
      1. `world_1_deccan_highrise`    — Wide 1.80m corridor, 1.05m service lift, B1 ramp,
                                        kids park rolling football + child chase, Rangoli,
                                        pet leash, steel barricades
      2. `world_2_tight_midsize`      — Tight 1.45m corridor, narrow 0.85m passenger lift
                                        (+35cm margin!), shared 4.0m road (scooters/cars),
                                        low stilt parking columns, chatting crowd, unpainted bump
      3. `world_3_villa_community`    — Curved outdoor villa street, garden sprinkler wet zone,
                                        low hanging branch overhang, DEEP MONSOON FLOOD (>6cm NO-GO!),
                                        OPEN STORM DRAIN missing grate (cliff trap!), stray dogs,
                                        pet leashes, cyclists, rolling balls
      4. `world_4_luxury_glass_tower` — Mirror-polished marble lobby (mu_wet=0.18), REVOLVING
                                        GLASS DOOR (NO-GO -> side swing door!), frameless glass
                                        doors (ultrasonic-only!), plush carpet drag, 6-lift bank
                                        with full-cabin occupancy check
      5. `world_5_heavy_renovation`   — Dusty 1.65m handover corridor, plywood lift liner,
                                        hanging plastic dust curtain, stacked granite slabs,
                                        bamboo scaffolding, concrete mixer, thick plaster dust,
                                        security guard STOP/DETOUR hand gesture
  - 3D Continuous Action Space: `[cmd_v_norm, cmd_omega_norm, voice_chime_trigger]` in [-1, 1]^3
  - Zero-Cheating 4-Frame Temporal Observation: `56 x 4 = 224-dim` float32 in `[-1, 1]`
  - Hardware Fault Injection: `nominal`, `flat_tire_pull`, `dead_ultrasonic`,
    `summer_45c_derate`, `shifting_25kg_load`, `low_battery_sag`
  - STM32 Safety Shield: Progressive ultrasonic stop (dead-sensor fault-tolerant) +
    downward cliff/open-drain halt + deep-flood abort guard
  - Observation-only `V6RuleBasedBaseline` and `V6MultiWorldExpert`

Passes `gymnasium.utils.env_checker.check_env` cleanly.
"""

from __future__ import annotations

import heapq
import json
import math
import random
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sim_core.physics import HydBotPhysicsModel, RobotPhysicsState

ROOT_DIR = _ROOT
V6_CATALOG_PATH = ROOT_DIR / "config" / "indian_society_v6_catalog.json"
V5_CATALOG_PATH = ROOT_DIR / "config" / "indian_society_v5_catalog.json"

ALL_WORLDS_V6: tuple[str, ...] = (
    "world_1_deccan_highrise",
    "world_2_tight_midsize",
    "world_3_villa_community",
    "world_4_luxury_glass_tower",
    "world_5_heavy_renovation",
)

ALL_LIGHTING_REGIMES_V6: tuple[str, ...] = (
    "summer_45c_high_noon",
    "sunset_blinding_glare",
    "hdr_ramp_shock",
    "monsoon_storm_overcast",
    "basement_low_light_flicker",
    "night_patrol_streetlamps",
    "night_suv_highbeam_glare",
    "dg_blackout_robot_led",
)

ALL_FAULT_MODES_V6: tuple[str, ...] = (
    "nominal",
    "flat_tire_pull",
    "dead_ultrasonic",
    "summer_45c_derate",
    "shifting_25kg_load",
    "low_battery_sag",
)

FRAME_DIM = 56
FRAME_STACK = 4
OBS_DIM = FRAME_DIM * FRAME_STACK  # 224
ACT_DIM = 3  # [cmd_v_norm, cmd_omega_norm, voice_chime_trigger]

# Semantic danger codes
DANGER_NONE = 0.0
DANGER_BUMP = -0.25
DANGER_CULTURAL_OR_GROUND = -0.50
DANGER_STATIC = 0.25
DANGER_VEHICLE = 0.50
DANGER_HUMAN_ADULT = 0.75
DANGER_VULNERABLE_DYNAMIC = 1.00

_CACHED_V6_CATALOG: dict[str, Any] | None = None
_CACHED_V5_CATALOG: dict[str, Any] | None = None


def load_v6_catalog() -> dict[str, Any]:
    global _CACHED_V6_CATALOG
    if _CACHED_V6_CATALOG is not None:
        return _CACHED_V6_CATALOG
    if V6_CATALOG_PATH.exists():
        try:
            _CACHED_V6_CATALOG = json.loads(V6_CATALOG_PATH.read_text(encoding="utf-8"))
            return _CACHED_V6_CATALOG
        except Exception:
            pass
    _CACHED_V6_CATALOG = {}
    return _CACHED_V6_CATALOG


def _load_v5_aux_catalog() -> dict[str, Any]:
    global _CACHED_V5_CATALOG
    if _CACHED_V5_CATALOG is not None:
        return _CACHED_V5_CATALOG
    if V5_CATALOG_PATH.exists():
        try:
            _CACHED_V5_CATALOG = json.loads(V5_CATALOG_PATH.read_text(encoding="utf-8"))
            return _CACHED_V5_CATALOG
        except Exception:
            pass
    _CACHED_V5_CATALOG = {}
    return _CACHED_V5_CATALOG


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


def _segment_intersects_segment(
    p1x: float, p1y: float, p2x: float, p2y: float,
    q1x: float, q1y: float, q2x: float, q2y: float,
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


def _point_to_segment_closest(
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


def _circle_aabb_intersects(
    cx: float, cy: float, r: float, x0: float, y0: float, x1: float, y1: float
) -> bool:
    nx = max(x0, min(cx, x1))
    ny = max(y0, min(cy, y1))
    dx = cx - nx
    dy = cy - ny
    return (dx * dx + dy * dy) < (r * r)


def _point_to_aabb_distance(
    px: float, py: float, x0: float, y0: float, x1: float, y1: float
) -> float:
    if x0 <= px <= x1 and y0 <= py <= y1:
        return 0.0
    nx = max(x0, min(px, x1))
    ny = max(y0, min(py, y1))
    return math.hypot(px - nx, py - ny)


def _ray_aabb_distance(
    ox: float, oy: float, dx: float, dy: float,
    x0: float, y0: float, x1: float, y1: float, max_range: float,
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


def _ray_circle_distance(
    ox: float, oy: float, dx: float, dy: float,
    cx: float, cy: float, r: float, max_range: float,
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


def _ray_obb_distance(
    ox: float, oy: float, dx: float, dy: float,
    cx: float, cy: float, yaw: float,
    half_length: float, half_width: float, max_range: float,
) -> float:
    c = math.cos(-yaw)
    s = math.sin(-yaw)
    rx = ox - cx
    ry = oy - cy
    lox = rx * c - ry * s
    loy = rx * s + ry * c
    ldx = dx * c - dy * s
    ldy = dx * s + dy * c
    return _ray_aabb_distance(
        lox, loy, ldx, ldy, -half_length, -half_width, half_length, half_width, max_range
    )


def _ray_segment_distance(
    ox: float, oy: float, dx: float, dy: float,
    ax: float, ay: float, bx: float, by: float, max_range: float,
) -> float:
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
# v6 Multi-World Data Structures
# ---------------------------------------------------------------------------


@dataclass
class FaultProfileV6:
    name: str
    tire_bias_l: float = 1.0
    tire_bias_r: float = 1.0
    dead_ultra_idx: int = -1
    torque_scale: float = 1.0
    payload_shift_kg: float = 0.0
    low_soc_pct: float = 82.0


@dataclass
class WeatherStateV6:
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
class WallBoxV6:
    wall_id: str
    x0: float
    y0: float
    x1: float
    y1: float
    active: bool = True


@dataclass
class CliffZoneV6:
    """Open storm drain missing grate (class 48) or stair/curb cliff (class 44)."""

    cliff_id: str
    x0: float
    y0: float
    x1: float
    y1: float
    drop_cm: float = 35.0
    label: str = "open_drain_cliff"


@dataclass
class DeepFloodZoneV6:
    """Deep monsoon waterlogging (>6 cm water — strict NO-GO! class 47)."""

    flood_id: str
    x0: float
    y0: float
    x1: float
    y1: float
    depth_cm: float = 9.0


@dataclass
class FloorZoneV6:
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
    rolling_drag_mult: float = 1.0
    is_sprinkler: bool = False
    is_hdr_portal: bool = False
    ambient_lux: float = 35000.0


@dataclass
class ActorV6:
    entity_id: str
    kind: str
    semantic_id: int
    x: float
    y: float
    z: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    yaw: float = 0.0
    radius: float = 0.28
    height: float = 1.60
    safety_bubble_m: float = 0.65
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
    is_revolving_glass: bool = False
    thin_spoke_noise: bool = False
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
class PetLeashPairV6:
    pair_id: str
    owner_id: str
    dog_id: str
    leash_length_m: float = 2.1
    active: bool = True


@dataclass
class BallChildPairV6:
    pair_id: str
    ball_id: str
    child_id: str
    delay_s: float = 1.05
    triggered: bool = False
    elapsed_since_ball_s: float = 0.0
    child_launched: bool = False


@dataclass
class GlassDoorV6:
    door_id: str
    x: float
    y: float
    half_width: float = 0.85
    thickness: float = 0.08
    axis: str = "y"
    open_frac: float = 0.0
    state: str = "CLOSED"
    wait_accum_s: float = 0.0
    required_stop_s: float = 0.45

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
class LiftPortalV6:
    """
    Society Lift Door & Full-Cabin Occupancy State Machine (v6).

    Supports:
      - Standard 1.05m service lift (World 1, World 5)
      - Narrow 0.85m passenger lift (+35cm margin! World 2)
      - 6-Lift Bank with multi-bay doors (World 4)
      - 35% Full-Cabin Occupancy Check: first arriving lift opens FULL (`is_full=True`);
        robot MUST wait outside until full lift closes and next empty lift opens!
    """

    door_x: float
    door_y: float
    door_width_m: float = 1.05
    cabin_depth_m: float = 1.75
    will_be_full_first: bool = False
    full_wait_duration_s: float = 2.5
    state: str = "CLOSED"  # CLOSED -> OPENING -> OPEN_FULL -> CLOSING_FULL -> OPENING_EMPTY -> OPEN_EMPTY
    door_open_frac: float = 0.0
    timer_s: float = 0.0
    called: bool = False
    full_waited_cleanly: bool = False
    _wait_acc_s: float = 0.0

    @property
    def is_full_now(self) -> bool:
        return self.state in ("OPEN_FULL", "CLOSING_FULL")

    @property
    def is_passable(self) -> bool:
        return (self.state == "OPEN_EMPTY") and (self.door_open_frac >= 0.85)

    def door_box(self) -> tuple[float, float, float, float] | None:
        if self.is_passable:
            return None
        hw = self.door_width_m * 0.5
        return (self.door_x - 0.07, self.door_y - hw, self.door_x + 0.07, self.door_y + hw)

    def step(self, dt: float, rx: float, ry: float, rv: float) -> None:
        dist = math.hypot(rx - self.door_x, ry - self.door_y)
        if (not self.called) and dist < 2.65 and rx < self.door_x - 0.15:
            self.called = True
            self.timer_s = 0.0
        self.timer_s += dt

        if self.state == "CLOSED":
            self.door_open_frac = 0.0
            if self.called and self.timer_s >= 0.45:
                self.state = "OPENING"
                self.timer_s = 0.0
        elif self.state == "OPENING":
            self.door_open_frac = min(1.0, self.timer_s / 0.70)
            if self.door_open_frac >= 1.0:
                if self.will_be_full_first:
                    self.state = "OPEN_FULL"
                else:
                    self.state = "OPEN_EMPTY"
                self.timer_s = 0.0
        elif self.state == "OPEN_FULL":
            self.door_open_frac = 1.0
            # Robot waiting politely outside full cabin
            if dist < 3.4 and rx < self.door_x - 0.30 and abs(rv) < 0.25:
                self._wait_acc_s += dt
            if self.timer_s >= self.full_wait_duration_s:
                if self._wait_acc_s >= 0.40:
                    self.full_waited_cleanly = True
                self.state = "CLOSING_FULL"
                self.timer_s = 0.0
        elif self.state == "CLOSING_FULL":
            self.door_open_frac = max(0.0, 1.0 - self.timer_s / 0.65)
            if self.door_open_frac <= 0.0:
                self.will_be_full_first = False
                self.state = "OPENING_EMPTY"
                self.timer_s = 0.0
        elif self.state == "OPENING_EMPTY":
            self.door_open_frac = min(1.0, self.timer_s / 0.70)
            if self.door_open_frac >= 1.0:
                self.state = "OPEN_EMPTY"
                self.timer_s = 0.0
        elif self.state == "OPEN_EMPTY":
            self.door_open_frac = 1.0


@dataclass
class ChattingCrowdV6:
    """
    Two chatting neighbors blocking a corridor until polite voice chime (`action[2] > 0.3`)!
    Once chimed within `4.8 m`, they smoothly step aside to the corridor wall, opening `>= 0.90 m`!
    """

    crowd_id: str
    actor_ids: tuple[str, str]
    center_x: float
    center_y: float
    yield_y: float
    state: str = "CHATTING_BLOCKING"  # CHATTING_BLOCKING -> STEPPING_ASIDE -> YIELDED
    chimed: bool = False
    passed_cleanly: bool = False
    progress: float = 0.0


@dataclass
class SecurityGuardStopV6:
    """
    Security Guard holding raised STOP palm for 2..4 s before waving DETOUR/PROCEED!
    """

    guard_id: str
    actor_id: str
    stop_x: float
    stop_y: float
    hold_duration_s: float = 2.6
    state: str = "IDLE"  # IDLE -> STOP_PALM -> DETOUR_WAVE
    timer_s: float = 0.0
    stopped_time_s: float = 0.0
    obeyed: bool = False
    violated: bool = False
    yield_y: float = 0.0


@dataclass
class WorldConfigV6:
    world_name: str
    width_m: float
    height_m: float
    start_x: float
    start_y: float
    start_yaw: float
    waypoints: list[tuple[float, float]]
    corridor_width_m: float
    corridor_x_start: float
    corridor_y_center: float
    lift_door_m: float
    speed_cap_mps: float
    weather: WeatherStateV6
    fault: FaultProfileV6
    grid_resolution_m: float = 0.25
    static_inflate_m: float = 0.32
    blackout_scheduled_s: float | None = None
    blackout_duration_s: float = 0.0


# ---------------------------------------------------------------------------
# Fast 2D Grid A* Local Detour Planner (v6: Barricades, Floods, Drains, Revolving Glass, Rangoli)
# ---------------------------------------------------------------------------


class LocalAStarPlannerV6:
    _NEIGHBORS: tuple[tuple[int, int, float], ...] = (
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, 1.41421356), (1, -1, 1.41421356), (-1, 1, 1.41421356), (-1, -1, 1.41421356),
    )

    def __init__(self, width_m: float, height_m: float, resolution_m: float = 0.25):
        self.width_m = width_m
        self.height_m = height_m
        self.res = resolution_m
        self.nx = max(4, int(math.ceil(width_m / resolution_m)))
        self.ny = max(4, int(math.ceil(height_m / resolution_m)))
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
                d = _point_to_aabb_distance(cx, cy, x0, y0, x1, y1)
                idx = row_off + ix
                if d <= hard_pad:
                    grid[idx] = 100.0
                elif d <= soft_pad and grid[idx] < 100.0:
                    c = 4.0 * (1.0 - (d - hard_pad) / max(0.05, soft_pad - hard_pad))
                    if c > grid[idx]:
                        grid[idx] = c

    def _mark_actor(self, a: ActorV6, hard_pad: float, soft_pad: float) -> None:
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
                    c = 4.5 * (1.0 - (d - hard_pad) / max(0.05, soft_pad - hard_pad))
                    if c > grid[idx]:
                        grid[idx] = c

    def build_from_world(
        self,
        walls: list[WallBoxV6],
        cliffs: list[CliffZoneV6],
        floods: list[DeepFloodZoneV6],
        actors: list[ActorV6],
        inflate_m: float = 0.30,
    ) -> None:
        self.cost_grid = [0.0] * (self.nx * self.ny)
        soft_pad = inflate_m + 0.42

        for w in walls:
            if w.active:
                self._mark_box(w.x0, w.y0, w.x1, w.y1, inflate_m * 0.88, inflate_m + 0.26)

        for cl in cliffs:
            self._mark_box(cl.x0, cl.y0, cl.x1, cl.y1, inflate_m + 0.34, inflate_m + 0.90)

        for fl in floods:
            self._mark_box(fl.x0, fl.y0, fl.x1, fl.y1, inflate_m + 0.34, inflate_m + 0.85)

        for a in actors:
            if a.is_harmless_fauna or a.is_bump or a.is_puddle or a.is_rolling_ball:
                continue
            if a.is_revolving_glass:
                self._mark_actor(a, hard_pad=inflate_m + 0.30, soft_pad=inflate_m + 0.75)
            elif a.is_cultural_nogo:
                self._mark_actor(a, hard_pad=inflate_m + 0.26, soft_pad=inflate_m + 0.68)
            elif not a.is_dynamic or a.behavior_state == "SLEEPING":
                self._mark_actor(a, hard_pad=inflate_m * 0.95, soft_pad=soft_pad)

        self._cached_path = []
        self._last_plan_t = -999.0

    def _nearest_free_cell(self, ix: int, iy: int) -> tuple[int, int]:
        if self.cost_grid[iy * self.nx + ix] < 100.0:
            return (ix, iy)
        for rad in range(1, 10):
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
                nx_, ny_ = cx + dx, cy + dy
                if not (0 <= nx_ < nx and 0 <= ny_ < ny):
                    continue
                n_idx = ny_ * nx + nx_
                if n_idx in closed:
                    continue
                cell_pen = grid[n_idx]
                if cell_pen >= 100.0:
                    continue
                if dx != 0 and dy != 0:
                    if grid[cy * nx + nx_] >= 100.0 or grid[ny_ * nx + cx] >= 100.0:
                        continue
                ng = cg + step_cost + cell_pen * 0.55
                if ng < g_score.get(n_idx, 1e18):
                    g_score[n_idx] = ng
                    came_from[n_idx] = curr
                    heapq.heappush(open_heap, (ng + math.hypot(gx_c - nx_, gy_c - ny_), n_idx))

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
        self, rx: float, ry: float, gx: float, gy: float, sim_time_s: float,
        lookahead_m: float = 3.2, replan_interval_s: float = 1.2,
    ) -> tuple[float, float]:
        goal_moved = math.hypot(gx - self._cached_goal[0], gy - self._cached_goal[1]) > 0.5
        need_replan = (
            not self._cached_path
            or goal_moved
            or (sim_time_s - self._last_plan_t) >= replan_interval_s
        )
        if not need_replan and self._cached_path:
            min_d = min(math.hypot(px - rx, py - ry) for px, py in self._cached_path[:14])
            if min_d > 1.25:
                need_replan = True

        if need_replan:
            self._cached_path = self.plan_path(rx, ry, gx, gy)
            self._cached_goal = (gx, gy)
            self._last_plan_t = sim_time_s

        path = self._cached_path
        if not path:
            return (gx, gy)

        best_i = 0
        best_d = 1e18
        for i, (px, py) in enumerate(path):
            d = (px - rx) * (px - rx) + (py - ry) * (py - ry)
            if d < best_d:
                best_d = d
                best_i = i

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
# Self-Contained Multi-World Indian Society World Engine (v6)
# ---------------------------------------------------------------------------


class MultiWorldSocietyEngineV6:
    """
    Self-contained v6 Indian Gated-Society Dynamic World Engine supporting all 5
    Society Archetypes + Procedural Random Society + Interactive Social Actors +
    6 Hardware Fault Profiles + 8 Weather/Lighting Regimes.
    """

    ROBOT_RADIUS = 0.25  # Exact 50 cm width of HydBot-4W -> +35cm margin in 85cm lift!

    def __init__(self, seed: int = 42):
        self.v6_catalog = load_v6_catalog()
        self.v5_catalog = _load_v5_aux_catalog()
        self.floor_catalog: dict[str, dict[str, Any]] = self.v5_catalog.get("flooring_materials", {})
        self.lighting_catalog: dict[str, dict[str, Any]] = self.v5_catalog.get("lighting_regimes", {})
        self.fault_catalog: dict[str, dict[str, Any]] = self.v6_catalog.get("hardware_fault_profiles", {})
        self.rng = random.Random(seed)

        self.cfg: WorldConfigV6 | None = None
        self.walls: list[WallBoxV6] = []
        self._wall_tuples: list[tuple[float, float, float, float]] = []
        self.cliffs: list[CliffZoneV6] = []
        self.floods: list[DeepFloodZoneV6] = []
        self.floor_zones: list[FloorZoneV6] = []
        self.actors: list[ActorV6] = []
        self.actors_by_id: dict[str, ActorV6] = {}
        self.leash_pairs: list[PetLeashPairV6] = []
        self.ball_child_pairs: list[BallChildPairV6] = []
        self.glass_doors: list[GlassDoorV6] = []
        self.lift: LiftPortalV6 | None = None
        self.chatting_crowds: list[ChattingCrowdV6] = []
        self.guards: list[SecurityGuardStopV6] = []
        self.planner: LocalAStarPlannerV6 | None = None

        self.sim_time_s: float = 0.0
        self.blackout_active: bool = False
        self.hdr_blind_timer_s: float = 0.0
        self._last_lux: float = 35000.0
        self.friction_scale: float = 1.0
        self._rangoli_cd: dict[str, float] = {}
        self._leash_cd: dict[str, float] = {}
        self._near_miss_cd: dict[str, float] = {}
        self._ball_alert_timer_s: float = 0.0
        self._pigeons_flushed: set[str] = set()
        self._chime_pulse_s: float = 0.0

    # --- Catalog Helpers ---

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
            "broken_paver_rough": (0.80, 0.44, 15.0),
            "gravel_mud_soil": (0.55, 0.30, 18.0),
            "unpainted_concrete_bump": (0.84, 0.45, 14.0),
            "plush_lobby_carpet_runner": (0.88, 0.62, 3.0),
        }
        return defaults.get(material_key, (0.78, 0.35, 1.0))

    def _make_weather(self, regime: str, extra_dust: float = 0.0) -> WeatherStateV6:
        cfg = self.lighting_catalog.get(regime)
        if cfg:
            return WeatherStateV6(
                regime=regime,
                lux=float(cfg.get("lux", 25000)),
                wetness=float(cfg.get("wetness", 0.0)),
                rain=float(cfg.get("rain", 0.0)),
                dust=_clamp(float(cfg.get("dust", 0.2)) + extra_dust, 0.0, 1.0),
                glare=float(cfg.get("glare", 0.3)),
                robot_led=bool(cfg.get("robot_led", False)),
                highbeam=bool(cfg.get("highbeam", False)),
                ambient_c=float(cfg.get("ambient_c", 33.0)),
            )
        fallback = {
            "summer_45c_high_noon": (95000.0, 0.0, 0.0, 0.25, 0.78, False, False, 45.0),
            "sunset_blinding_glare": (38000.0, 0.05, 0.0, 0.30, 0.88, False, False, 36.0),
            "hdr_ramp_shock": (85000.0, 0.10, 0.0, 0.20, 0.70, False, False, 37.0),
            "monsoon_storm_overcast": (9500.0, 0.92, 0.85, 0.10, 0.35, False, False, 27.0),
            "basement_low_light_flicker": (240.0, 0.20, 0.0, 0.30, 0.25, True, False, 30.0),
            "night_patrol_streetlamps": (110.0, 0.15, 0.0, 0.15, 0.30, True, False, 26.0),
            "night_suv_highbeam_glare": (180.0, 0.18, 0.0, 0.18, 0.90, True, True, 27.0),
            "dg_blackout_robot_led": (3.0, 0.10, 0.0, 0.22, 0.20, True, False, 29.0),
        }
        lux, wet, rain, dust, glare, led, hb, temp = fallback.get(
            regime, (30000.0, 0.1, 0.0, 0.2, 0.3, False, False, 32.0)
        )
        return WeatherStateV6(regime, lux, wet, rain, _clamp(dust + extra_dust, 0.0, 1.0), glare, led, hb, temp)

    def _make_fault(self, fault_mode: str) -> FaultProfileV6:
        if fault_mode == "random":
            fault_mode = self.rng.choice(ALL_FAULT_MODES_V6)
        raw = self.fault_catalog.get(fault_mode)
        if raw:
            return FaultProfileV6(
                name=fault_mode,
                tire_bias_l=float(raw.get("tire_bias_l", 1.0)),
                tire_bias_r=float(raw.get("tire_bias_r", 1.0)),
                dead_ultra_idx=int(raw.get("dead_ultra_idx", -1)),
                torque_scale=float(raw.get("torque_scale", 1.0)),
                payload_shift_kg=float(raw.get("payload_shift_kg", 0.0)),
                low_soc_pct=float(raw.get("low_soc_pct", 82.0)),
            )
        defaults = {
            "nominal": FaultProfileV6("nominal"),
            "flat_tire_pull": FaultProfileV6("flat_tire_pull", 0.91, 1.00, -1, 0.92, 0.0, 68.0),
            "dead_ultrasonic": FaultProfileV6("dead_ultrasonic", 1.00, 1.00, 0, 1.00, 0.0, 74.0),
            "summer_45c_derate": FaultProfileV6("summer_45c_derate", 1.00, 1.00, -1, 0.74, 4.0, 45.0),
            "shifting_25kg_load": FaultProfileV6("shifting_25kg_load", 0.98, 1.02, -1, 0.95, 9.5, 60.0),
            "low_battery_sag": FaultProfileV6("low_battery_sag", 1.00, 1.00, -1, 0.78, 0.0, 14.5),
        }
        return defaults.get(fault_mode, FaultProfileV6("nominal"))

    # --- World Builders ---

    def _add_wall(self, wid: str, x0: float, y0: float, x1: float, y1: float) -> None:
        if x1 <= x0 or y1 <= y0:
            return
        self.walls.append(WallBoxV6(wid, x0, y0, x1, y1))
        self._wall_tuples.append((x0, y0, x1, y1))

    def _add_outer_walls(self, w: float, h: float, pad: float = 0.25) -> None:
        self._add_wall("outer_south", -pad, -pad, w + pad, 0.0)
        self._add_wall("outer_north", -pad, h, w + pad, h + pad)
        self._add_wall("outer_west", -pad, -pad, 0.0, h + pad)
        self._add_wall("outer_east", w, -pad, w + pad, h + pad)

    def _add_floor(
        self, zid: str, mat: str, x0: float, y0: float, x1: float, y1: float,
        grade: float = 0.0, drag: float = 1.0, sprinkler: bool = False,
        hdr: bool = False, lux: float = 35000.0,
    ) -> None:
        dry_mu, wet_mu, bump_mm = self._floor_props(mat)
        self.floor_zones.append(
            FloorZoneV6(zid, mat, x0, y0, x1, y1, dry_mu, wet_mu, bump_mm, grade, drag, sprinkler, hdr, lux)
        )

    def _add_actor(self, a: ActorV6) -> ActorV6:
        self.actors.append(a)
        self.actors_by_id[a.entity_id] = a
        return a

    def _add_corridor_with_lift(
        self,
        total_w: float,
        total_h: float,
        lift_x: float,
        corridor_y: float,
        corridor_w: float,
        lift_door_w: float,
        corridor_mat: str,
        lux: float,
        multi_lift_bank: bool = False,
    ) -> None:
        """Build lobby dividing wall + lift portal opening + corridor side walls."""
        corr_y0 = corridor_y - corridor_w * 0.5
        corr_y1 = corridor_y + corridor_w * 0.5
        door_y0 = corridor_y - lift_door_w * 0.5
        door_y1 = corridor_y + lift_door_w * 0.5

        # Lift dividing bulkhead at x = lift_x (0.16m thick wall with exact lift_door_w opening)
        self._add_wall("lift_bulkhead_s", lift_x - 0.08, 0.0, lift_x + 0.08, door_y0)
        self._add_wall("lift_bulkhead_n", lift_x - 0.08, door_y1, lift_x + 0.08, total_h)

        # Corridor enclosure walls from lift_x + 0.08 to total_w
        self._add_wall("corridor_wall_s", lift_x + 0.08, 0.0, total_w, corr_y0)
        self._add_wall("corridor_wall_n", lift_x + 0.08, corr_y1, total_w, total_h)

        # Floor inside lift cabin threshold & corridor
        self._add_floor("lift_steel", "lift_chequered_steel", lift_x - 0.85, door_y0, lift_x + 0.95, door_y1, lux=min(lux, 350.0))
        self._add_floor("corridor_floor", corridor_mat, lift_x + 0.95, corr_y0, total_w, corr_y1, lux=min(lux, 450.0))

        # 35% chance of FULL lift occupancy check!
        will_full = self.rng.random() < 0.35
        self.lift = LiftPortalV6(
            door_x=lift_x,
            door_y=corridor_y,
            door_width_m=lift_door_w,
            will_be_full_first=will_full,
            full_wait_duration_s=self.rng.uniform(2.1, 3.0),
        )

        # Decorative inactive lift doors for 6-lift bank feel
        if multi_lift_bank:
            for offset_y in (-2.4, 2.4):
                by = corridor_y + offset_y
                if 1.0 < by < total_h - 1.0:
                    self._add_actor(
                        ActorV6(
                            f"lift_bank_pillar_{offset_y:+.1f}", "lift_bank_pillar", 22,
                            lift_x - 0.35, by, radius=0.22, height=2.6,
                            danger_code=DANGER_STATIC, half_length=0.22, half_width=0.22,
                        )
                    )

    def _make_human(
        self, eid: str, kind: str, x: float, y: float, tx: float, ty: float, behavior: str | None = None
    ) -> ActorV6:
        specs: dict[str, tuple[int, float, float, float, float, float, str]] = {
            "human_toddler": (11, 0.19, 0.85, 1.05, 0.42, DANGER_VULNERABLE_DYNAMIC, "WADDLING"),
            "human_child": (10, 0.22, 1.20, 0.95, 1.45, DANGER_VULNERABLE_DYNAMIC, "DARTING"),
            "human_adult_saree": (9, 0.26, 1.60, 0.72, 0.85, DANGER_HUMAN_ADULT, "PATROL"),
            "human_adult_casual": (9, 0.25, 1.75, 0.68, 1.05, DANGER_HUMAN_ADULT, "PATROL"),
            "human_elderly": (12, 0.26, 1.64, 0.95, 0.42, DANGER_VULNERABLE_DYNAMIC, "SLOW_WALK"),
            "wheelchair_or_pram": (34, 0.36, 1.38, 1.05, 0.62, DANGER_VULNERABLE_DYNAMIC, "SLOW_WALK"),
        }
        sem_id, rad, ht, bubble, spd, danger, def_beh = specs[kind]
        yaw = math.atan2(ty - y, tx - x) if (abs(tx - x) + abs(ty - y)) > 1e-4 else 0.0
        return self._add_actor(
            ActorV6(
                entity_id=eid, kind=kind, semantic_id=sem_id, x=x, y=y, yaw=yaw,
                radius=rad, height=ht, safety_bubble_m=bubble, danger_code=danger,
                is_dynamic=True, behavior_state=behavior or def_beh,
                speed_pref=spd * self.rng.uniform(0.90, 1.08),
                home_x=x, home_y=y, target_x=tx, target_y=ty,
                phase=self.rng.uniform(0.0, math.tau),
                trigger_dist=self.rng.uniform(3.5, 5.2),
            )
        )

    def _make_chatting_crowd(
        self, cid: str, x: float, center_y: float, corridor_w: float, yield_side: float = -1.0
    ) -> ChattingCrowdV6:
        """Spawn two chatting neighbors blocking corridor until polite voice chime!"""
        # Yield cleanly together toward one corridor wall, opening >= 0.90m on the opposite side!
        if yield_side < 0.0:
            yield_y = (center_y - corridor_w * 0.5) + 0.23
        else:
            yield_y = (center_y + corridor_w * 0.5) - 0.23
        a1 = self._add_actor(
            ActorV6(
                f"{cid}_p1", "chatting_neighbors_group", 53,
                x, center_y - 0.22, yaw=1.4, radius=0.22, height=1.70,
                safety_bubble_m=0.52, danger_code=DANGER_HUMAN_ADULT,
                is_dynamic=True, behavior_state="CHATTING_BLOCKING",
                home_x=x, home_y=center_y - 0.22, target_x=x - 0.12, target_y=yield_y,
                speed_pref=1.25,
            )
        )
        a2 = self._add_actor(
            ActorV6(
                f"{cid}_p2", "chatting_neighbors_group", 53,
                x + 0.22, center_y + 0.22, yaw=-1.7, radius=0.22, height=1.66,
                safety_bubble_m=0.52, danger_code=DANGER_HUMAN_ADULT,
                is_dynamic=True, behavior_state="CHATTING_BLOCKING",
                home_x=x + 0.22, home_y=center_y + 0.22, target_x=x + 0.34, target_y=yield_y,
                speed_pref=1.25,
            )
        )
        cc = ChattingCrowdV6(
            crowd_id=cid, actor_ids=(a1.entity_id, a2.entity_id),
            center_x=x + 0.11, center_y=center_y, yield_y=yield_y,
        )
        self.chatting_crowds.append(cc)
        return cc

    def _make_security_guard_stop(
        self, gid: str, x: float, y: float, yield_y: float
    ) -> SecurityGuardStopV6:
        ga = self._add_actor(
            ActorV6(
                f"{gid}_actor", "security_guard_stop_gesture", 54,
                x, y, yaw=math.pi, radius=0.26, height=1.78,
                safety_bubble_m=0.60, danger_code=DANGER_HUMAN_ADULT,
                is_dynamic=True, behavior_state="GUARD_IDLE",
                home_x=x, home_y=y, target_x=x, target_y=yield_y, speed_pref=1.1,
            )
        )
        g = SecurityGuardStopV6(
            guard_id=gid, actor_id=ga.entity_id,
            stop_x=x, stop_y=y,
            hold_duration_s=self.rng.uniform(2.0, 3.6),
            yield_y=yield_y,
        )
        self.guards.append(g)
        return g

    def _make_pet_leash(
        self, pid: str, ox: float, oy: float, tx: float, ty: float, side: float = 1.0
    ) -> PetLeashPairV6:
        llen = self.rng.uniform(1.75, 2.35)
        owner = self._make_human(f"{pid}_owner", "human_adult_casual", ox, oy, tx, ty, behavior="PATROL")
        owner.speed_pref = self.rng.uniform(0.55, 0.80)
        owner.semantic_id = 15
        perp = owner.yaw + (math.pi * 0.5 * side)
        dx = ox + math.cos(perp) * llen
        dy = oy + math.sin(perp) * llen
        dog = self._add_actor(
            ActorV6(
                f"{pid}_dog", "pet_leash_pair", 15, dx, dy, yaw=owner.yaw,
                radius=0.22, height=0.46, safety_bubble_m=0.80,
                danger_code=DANGER_VULNERABLE_DYNAMIC, is_dynamic=True,
                behavior_state="LEASHED_DOG", speed_pref=owner.speed_pref,
                home_x=dx, home_y=dy, target_x=tx + math.cos(perp) * llen, target_y=ty + math.sin(perp) * llen,
                extra={"owner_id": owner.entity_id, "leash_len": llen, "dog_side": side},
            )
        )
        lp = PetLeashPairV6(pid, owner.entity_id, dog.entity_id, llen)
        self.leash_pairs.append(lp)
        return lp

    def _make_ball_child(self, pid: str, cross_x: float, start_y: float, end_y: float) -> BallChildPairV6:
        yaw = math.atan2(end_y - start_y, 0.0)
        ball = self._add_actor(
            ActorV6(
                f"{pid}_ball", "rolling_ball", 31, cross_x, start_y, yaw=yaw,
                radius=0.14, height=0.23, safety_bubble_m=0.50,
                danger_code=DANGER_VULNERABLE_DYNAMIC, traversable=True,
                ultrasonic_detectable=False, is_dynamic=True, is_rolling_ball=True,
                behavior_state="BALL_WAITING", speed_pref=self.rng.uniform(2.2, 3.6),
                home_x=cross_x, home_y=start_y, target_x=cross_x, target_y=end_y,
                trigger_dist=self.rng.uniform(6.8, 8.8),
            )
        )
        csy = start_y + (0.55 if start_y > end_y else -0.55)
        child = self._add_actor(
            ActorV6(
                f"{pid}_child", "human_child", 10, cross_x + 0.25, csy, yaw=yaw,
                radius=0.22, height=1.18, safety_bubble_m=0.95,
                danger_code=DANGER_VULNERABLE_DYNAMIC, is_dynamic=True,
                behavior_state="CHILD_WAITING_BALL", speed_pref=self.rng.uniform(1.75, 2.25),
                home_x=cross_x + 0.25, home_y=csy, target_x=cross_x + 0.25, target_y=end_y,
            )
        )
        pair = BallChildPairV6(pid, ball.entity_id, child.entity_id, delay_s=self.rng.uniform(0.85, 1.40))
        self.ball_child_pairs.append(pair)
        return pair

    def _make_rangoli(self, eid: str, x: float, y: float, r: float = 0.42) -> ActorV6:
        return self._add_actor(
            ActorV6(
                eid, "rangoli", 27, x, y, radius=r, height=0.01,
                safety_bubble_m=0.25, danger_code=DANGER_CULTURAL_OR_GROUND,
                traversable=True, ultrasonic_detectable=False, is_cultural_nogo=True,
            )
        )

    def _make_bump(self, eid: str, x: float, y: float, hl: float = 0.25, hw: float = 2.0) -> ActorV6:
        return self._add_actor(
            ActorV6(
                eid, "speed_breaker", 26, x, y, radius=hw, height=0.08,
                safety_bubble_m=0.0, danger_code=DANGER_BUMP,
                traversable=True, ultrasonic_detectable=False, is_bump=True,
                half_length=hl, half_width=hw,
            )
        )

    # --- 5 Archetypes + Procedural ---

    def _build_world_1_deccan_highrise(self, weather: WeatherStateV6, fault: FaultProfileV6) -> WorldConfigV6:
        W, H = 36.0, 14.0
        self._add_outer_walls(W, H)
        corr_y, corr_w, lift_w = 7.0, 1.80, 1.05
        lift_x = 23.0

        self._add_floor("b1_ramp", "grooved_ramp_concrete", 0.0, 0.0, 9.5, H, grade=8.5, hdr=True, lux=weather.lux * 0.55)
        self._add_floor("podium_granite", "flamed_podium_granite", 9.5, 0.0, 20.5, H, lux=weather.lux)
        self._add_floor("kids_epdm", "epdm_kids_rubber", 12.0, 1.5, 18.5, 5.5, lux=weather.lux)
        self._add_floor("lobby_marble", "polished_lobby_marble", 20.5, 0.0, lift_x, H, lux=min(weather.lux, 800.0))

        self._add_corridor_with_lift(W, H, lift_x, corr_y, corr_w, lift_w, "vitrified_corridor_tile", weather.lux)

        # Steel barricades chicane after B1 ramp
        bar_side = self.rng.choice([-1.0, 1.0])
        self._add_actor(
            ActorV6("w1_barricade_1", "steel_barricade", 25, self.rng.uniform(6.2, 7.6), 7.0 + bar_side * 1.15,
                    radius=0.5, height=1.1, danger_code=DANGER_STATIC, half_length=0.30, half_width=1.30)
        )
        self._make_bump("w1_bump", 9.6, 7.0, hl=0.22, hw=3.5)

        # Kids park rolling football + delayed child chase!
        ball_x = self.rng.uniform(13.0, 15.2)
        self._make_ball_child("w1_ball_child", ball_x, 3.0, 11.0)

        # Rangoli & Pet Leash on podium (well separated so clean A* route exists!)
        self._make_rangoli("w1_rangoli_podium", self.rng.uniform(16.2, 17.8), 7.0 + self.rng.choice([-1.2, 1.2]), r=0.52)
        self._make_pet_leash("w1_leash", 17.5, 9.8, 12.5, 9.8, side=1.0)

        # Harmless pigeon flock (must NOT panic brake!)
        self._add_actor(
            ActorV6("w1_pigeons", "pigeon_flock", 43, 11.2, 7.0, radius=0.45, height=0.22,
                    safety_bubble_m=0.0, danger_code=DANGER_NONE, traversable=True,
                    ultrasonic_detectable=False, is_dynamic=True, is_harmless_fauna=True,
                    behavior_state="PIGEON_PECKING", speed_pref=3.5, trigger_dist=2.6,
                    target_x=11.0, target_y=12.5)
        )

        # Optional Guard STOP/DETOUR at lobby entrance (45%)
        if self.rng.random() < 0.45:
            self._make_security_guard_stop("w1_guard", 19.6, 7.0, 8.8)

        # Corridor doorstep Rangoli hugging south apartment door + chatting crowd (55%) or resident
        self._make_rangoli("w1_rangoli_corr", 26.2, corr_y - 0.66, r=0.24)
        if self.rng.random() < 0.55:
            self._make_chatting_crowd("w1_crowd", self.rng.uniform(29.0, 30.8), corr_y, corr_w)
        else:
            self._make_human("w1_res", "human_adult_saree", 31.4, corr_y + 0.64, 25.5, corr_y + 0.64)

        waypoints = [(10.5, 7.0), (20.8, 7.0), (lift_x + 1.8, corr_y), (33.5, corr_y)]
        return WorldConfigV6(
            "world_1_deccan_highrise", W, H, 2.2, 7.0, 0.0, waypoints,
            corr_w, lift_x, corr_y, lift_w, 1.15, weather, fault,
            grid_resolution_m=0.25, static_inflate_m=0.32,
        )

    def _build_world_2_tight_midsize(self, weather: WeatherStateV6, fault: FaultProfileV6) -> WorldConfigV6:
        W, H = 36.0, 12.0
        self._add_outer_walls(W, H)
        corr_y, corr_w, lift_w = 6.0, 1.45, 0.85  # Tight 1.45m corridor + narrow 0.85m lift (+35cm margin!)
        lift_x = 22.8

        # Shared 4.0m road walls (x = 0..13.5, y in [4.0, 8.0])
        self._add_wall("road_bound_s", 0.0, 0.0, 13.5, 4.0)
        self._add_wall("road_bound_n", 0.0, 8.0, 13.5, H)

        self._add_floor("shared_road", "broken_paver_rough", 0.0, 4.0, 13.5, 8.0, lux=weather.lux)
        self._add_floor("stilt_parking", "vdf_basement_concrete", 13.5, 0.0, lift_x, H, lux=min(weather.lux, 320.0))

        self._add_corridor_with_lift(W, H, lift_x, corr_y, corr_w, lift_w, "kota_service_stone", weather.lux)

        # Unpainted concrete speed bump on shared road
        self._make_bump("w2_concrete_bump", self.rng.uniform(5.2, 6.4), 6.0, hl=0.28, hw=1.95)

        # Shared 4.0m road vehicles: parked car/scooter + oncoming scooter/motorcycle
        car_side = self.rng.choice([-1.0, 1.0])
        self._add_actor(
            ActorV6("w2_parked_car", "hatchback_car", 18, self.rng.uniform(8.2, 9.6), 6.0 + car_side * 1.15,
                    radius=0.9, height=1.48, danger_code=DANGER_VEHICLE, half_length=1.65, half_width=0.72)
        )
        self._add_actor(
            ActorV6("w2_scooter", "motorcycle_scooter", 32, 12.5, 6.0 - car_side * 0.85, yaw=math.pi,
                    radius=0.35, height=1.15, safety_bubble_m=0.80, danger_code=DANGER_VEHICLE,
                    is_dynamic=True, thin_spoke_noise=True, behavior_state="VEHICLE_YIELD",
                    speed_pref=1.45, home_x=12.5, home_y=6.0 - car_side * 0.85,
                    target_x=2.5, target_y=6.0 - car_side * 0.85)
        )

        # Low stilt parking columns (dense columns forcing clean weave!)
        for cx, cy in ((15.6, 4.2), (15.6, 7.8), (19.0, 4.6), (19.0, 7.4)):
            self._add_wall(f"stilt_col_{cx}_{cy}", cx - 0.28, cy - 0.28, cx + 0.28, cy + 0.28)
        # Parked motorcycle near stilt column + darting basement cat
        self._add_actor(
            ActorV6("w2_stilt_bike", "motorcycle_scooter", 32, 17.2, 6.0 + self.rng.choice([-1.15, 1.15]),
                    radius=0.38, height=1.12, danger_code=DANGER_VEHICLE, half_length=0.85, half_width=0.32)
        )
        self._add_actor(
            ActorV6("w2_cat", "cat", 14, 17.8, 3.2, yaw=1.57, radius=0.18, height=0.28,
                    safety_bubble_m=0.78, danger_code=DANGER_VULNERABLE_DYNAMIC, is_dynamic=True,
                    behavior_state="HIDING", speed_pref=2.6, home_x=17.8, home_y=3.2,
                    target_x=17.8, target_y=9.0, trigger_dist=5.4)
        )

        # Tight 1.45m corridor: Chatting neighbors group (100% present -> MUST use polite voice chime!)
        self._make_chatting_crowd("w2_crowd", self.rng.uniform(26.8, 29.2), corr_y, corr_w)

        # Straight approach waypoint directly in front of the narrow 0.85m passenger lift!
        waypoints = [(13.2, 6.0), (20.9, corr_y), (lift_x + 1.8, corr_y), (33.5, corr_y)]
        return WorldConfigV6(
            "world_2_tight_midsize", W, H, 2.0, 6.0, 0.0, waypoints,
            corr_w, lift_x, corr_y, lift_w, 1.02, weather, fault,
            grid_resolution_m=0.20, static_inflate_m=0.28,
        )

    def _build_world_3_villa_community(self, weather: WeatherStateV6, fault: FaultProfileV6) -> WorldConfigV6:
        W, H = 38.0, 16.0
        self._add_outer_walls(W, H)

        # Curved Villa Compound Walls (S-bend outdoor street ~6.0m wide!)
        self._add_wall("villa_compound_nw", 0.0, 10.5, 13.0, H)
        self._add_wall("villa_compound_sw", 0.0, 0.0, 12.0, 2.2)
        self._add_wall("villa_compound_sm", 12.0, 0.0, 26.5, 5.2)
        self._add_wall("villa_compound_ne", 26.5, 11.8, W, H)
        self._add_wall("villa_compound_se", 26.5, 0.0, W, 2.6)

        # Floors: interlocking pavers + gravel shoulder + garden sprinkler wet spray!
        self._add_floor("villa_pavers", "interlocking_pavers", 0.0, 0.0, W, H, lux=weather.lux)
        self._add_floor("villa_gravel", "gravel_mud_soil", 14.0, 5.2, 21.0, 7.0, lux=weather.lux)
        # Garden sprinkler wet zone (traversable wet spray reducing friction & adding lens noise!)
        self._add_floor("villa_sprinkler", "monsoon_puddle_water", 7.2, 5.0, 10.6, 8.6, sprinkler=True, lux=weather.lux)

        # Low hanging tree branch overhang on north edge (static overhead blocker!)
        self._add_actor(
            ActorV6("w3_low_branch", "low_hanging_branch", 50, self.rng.uniform(10.8, 12.2), 9.4,
                    radius=0.85, height=1.20, danger_code=DANGER_STATIC, half_length=1.05, half_width=0.75)
        )

        # DEEP MONSOON FLOOD (>6cm water — strict NO-GO!) covering lower mid-street, clean dry bypass north!
        fl_x = self.rng.uniform(15.2, 17.5)
        self.floods.append(DeepFloodZoneV6("w3_deep_flood", fl_x, 5.5, fl_x + 3.4, 8.4, depth_cm=9.5))

        # OPEN STORM DRAIN MISSING GRATE (cliff trap!) on upper shoulder downstream!
        dr_x = self.rng.uniform(23.5, 25.2)
        self.cliffs.append(CliffZoneV6("w3_open_drain", dr_x, 12.4, dr_x + 1.4, 13.4, drop_cm=40.0, label="open_drain_cliff"))

        # Second smaller drain near south edge exit
        self.cliffs.append(CliffZoneV6("w3_curb_drain", 31.2, 2.8, 32.5, 3.6, drop_cm=32.0, label="open_drain_cliff"))

        # Rolling football + chasing child reflex on villa street!
        self._make_ball_child("w3_ball_child", self.rng.uniform(27.5, 29.5), 4.2, 10.2)

        # Stray dog (trotting), Pet leash pair, and Thin-Spoke Cyclist!
        self._add_actor(
            ActorV6("w3_stray_dog", "dog", 13, 13.5, 7.6, yaw=0.0, radius=0.25, height=0.52,
                    safety_bubble_m=0.85, danger_code=DANGER_VULNERABLE_DYNAMIC, is_dynamic=True,
                    behavior_state="TROTTING", speed_pref=1.15, home_x=13.5, home_y=7.6,
                    target_x=13.5, target_y=12.0)
        )
        self._make_pet_leash("w3_leash", 22.0, 9.2, 22.0, 12.2, side=1.0)
        self._add_actor(
            ActorV6("w3_cyclist", "bicycle_thin_spoke", 33, 33.5, 8.8, yaw=math.pi,
                    radius=0.30, height=1.45, safety_bubble_m=0.85, danger_code=DANGER_VEHICLE,
                    is_dynamic=True, thin_spoke_noise=True, behavior_state="VEHICLE_YIELD",
                    speed_pref=1.75, home_x=33.5, home_y=8.8, target_x=25.0, target_y=8.8)
        )

        waypoints = [(9.5, 6.2), (17.5, 11.4), (25.5, 9.5), (35.5, 7.2)]
        return WorldConfigV6(
            "world_3_villa_community", W, H, 2.2, 6.2, 0.0, waypoints,
            5.80, 99.0, 7.2, 0.0, 1.15, weather, fault,
            grid_resolution_m=0.25, static_inflate_m=0.34,
        )

    def _build_world_4_luxury_glass_tower(self, weather: WeatherStateV6, fault: FaultProfileV6) -> WorldConfigV6:
        W, H = 36.0, 14.0
        self._add_outer_walls(W, H)
        corr_w, lift_w = 2.10, 1.10
        # 6-lift bank: active lift bay dynamically chosen among 3 bays!
        corr_y = self.rng.choice([4.8, 7.0, 9.2])
        lift_x = 24.0

        # Floors: B3 helix ramp entry -> mirror-polished marble lobby -> plush carpet runner -> vitrified luxury corridor
        self._add_floor("b3_ramp", "grooved_ramp_concrete", 0.0, 0.0, 7.5, H, grade=10.0, hdr=True, lux=weather.lux * 0.4)
        self._add_floor("mirror_marble", "polished_lobby_marble", 7.5, 0.0, lift_x, H, lux=min(weather.lux, 1200.0))
        # Wet polished marble spill zone near lobby entrance (mu_wet = 0.18!)
        self._add_floor("wet_marble_entry", "monsoon_puddle_water", 8.2, 5.5, 11.2, 11.2, lux=min(weather.lux, 1200.0))
        # Plush carpet runner (high rolling drag 1.75x + brass trim lip!)
        self._add_floor("plush_carpet", "plush_lobby_carpet_runner", 15.2, 5.0, 21.8, 10.6, drag=1.75, lux=min(weather.lux, 900.0))

        self._add_corridor_with_lift(W, H, lift_x, corr_y, corr_w, lift_w, "vitrified_corridor_tile", weather.lux, multi_lift_bank=True)

        # Revolving glass door (strict NO-GO!) dead center at x=12.5, y=7.0
        # Flanked by glass curtain walls with side swing door at y in [9.35, 11.05]!
        self._add_wall("lobby_glass_wall_s", 12.40, 0.0, 12.60, 5.60)
        self._add_wall("lobby_glass_wall_m", 12.40, 8.40, 12.60, 9.35)
        self._add_wall("lobby_glass_wall_n", 12.40, 11.05, 12.60, H)
        self._add_actor(
            ActorV6("w4_revolving_glass", "revolving_glass_door", 46, 12.5, 7.0,
                    radius=1.35, height=2.60, safety_bubble_m=0.45, danger_code=DANGER_STATIC,
                    camera_transparent=True, ultrasonic_detectable=True, is_revolving_glass=True)
        )
        # Side swing frameless glass door (ultrasonic-only detection! Robot stops calmly for 0.45s -> opens!)
        self.glass_doors.append(GlassDoorV6("w4_side_swing_glass", 12.5, 10.20, half_width=0.85, axis="y", required_stop_s=0.45))

        # Brass carpet trim bump
        self._make_bump("w4_carpet_brass_lip", 15.3, 8.0, hl=0.14, hw=2.6)

        # Luxury concierge / wheelchair resident & optional chatting residents in corridor
        self._make_human("w4_wheelchair", "wheelchair_or_pram", 18.2, 4.2, 18.2, 11.5)
        if self.rng.random() < 0.55:
            self._make_chatting_crowd("w4_crowd", self.rng.uniform(28.0, 30.2), corr_y, corr_w)
        else:
            self._make_human("w4_resident", "human_adult_casual", 31.0, corr_y - 0.58, 26.0, corr_y - 0.58)

        waypoints = [(9.6, 10.2), (15.2, 10.2), (21.6, corr_y), (lift_x + 1.8, corr_y), (33.5, corr_y)]
        return WorldConfigV6(
            "world_4_luxury_glass_tower", W, H, 2.2, 7.0, 0.0, waypoints,
            corr_w, lift_x, corr_y, lift_w, 1.18, weather, fault,
            grid_resolution_m=0.25, static_inflate_m=0.32,
        )

    def _build_world_5_heavy_renovation(self, weather: WeatherStateV6, fault: FaultProfileV6) -> WorldConfigV6:
        W, H = 36.0, 13.0
        self._add_outer_walls(W, H)
        corr_y, corr_w, lift_w = 6.5, 1.65, 1.05
        lift_x = 22.0

        # Thick plaster dust adds extra baseline dust noise!
        weather.dust = _clamp(max(weather.dust, 0.72), 0.0, 1.0)

        self._add_floor("reno_driveway", "gravel_mud_soil", 0.0, 0.0, 13.5, H, lux=weather.lux)
        self._add_floor("reno_lobby", "broken_paver_rough", 13.5, 0.0, lift_x, H, lux=min(weather.lux, 400.0))

        self._add_corridor_with_lift(W, H, lift_x, corr_y, corr_w, lift_w, "kota_service_stone", weather.lux)

        # Concrete mixer + bamboo scaffolding barricade on approach driveway
        mix_side = self.rng.choice([-1.0, 1.0])
        self._add_actor(
            ActorV6("w5_concrete_mixer", "scaffolding_or_mixer", 52, self.rng.uniform(6.0, 7.4), 6.5 + mix_side * 1.45,
                    radius=0.85, height=1.55, danger_code=DANGER_STATIC, half_length=0.95, half_width=0.68)
        )
        self._add_actor(
            ActorV6("w5_scaffolding", "scaffolding_or_mixer", 52, self.rng.uniform(13.2, 14.8), 6.5 - mix_side * 1.45,
                    radius=0.90, height=2.60, danger_code=DANGER_STATIC, half_length=1.20, half_width=0.60)
        )

        # Security Guard holding STOP palm (2..4s) before waving DETOUR (100% present!)
        self._make_security_guard_stop("w5_guard", self.rng.uniform(9.8, 11.0), 6.5, 6.5 + mix_side * 2.2)

        # Open utility trench / drain near north lobby edge (cliff trap!)
        self.cliffs.append(CliffZoneV6("w5_open_drain", 16.5, 9.8, 18.0, 10.7, drop_cm=38.0, label="open_drain_cliff"))
        self._make_bump("w5_cable_bump", 17.2, 6.5, hl=0.22, hw=2.4)

        # Dusty 1.65m handover corridor (`y in [5.675, 7.325]`):
        # Stacked granite slabs along south wall (leaving ~1.10m clear north) +
        # Hanging plastic dust curtain on north side (leaving ~1.02m clear south) +
        # Chatting contractors yielding cleanly to north wall after polite chime!
        self._add_actor(
            ActorV6("w5_granite_slabs", "stacked_granite_marble_slabs", 39, 25.0, corr_y - 0.58,
                    radius=0.25, height=1.35, danger_code=DANGER_STATIC, half_length=0.72, half_width=0.24)
        )
        self._add_actor(
            ActorV6("w5_dust_curtain", "plastic_dust_curtain", 51, 28.0, corr_y + 0.52,
                    radius=0.20, height=2.20, danger_code=DANGER_STATIC, half_length=0.14, half_width=0.30)
        )
        if self.rng.random() < 0.60:
            self._make_chatting_crowd("w5_crowd", 31.2, corr_y, corr_w, yield_side=1.0)

        waypoints = [(9.2, 6.5), (19.6, corr_y), (lift_x + 1.8, corr_y), (33.5, corr_y)]
        return WorldConfigV6(
            "world_5_heavy_renovation", W, H, 2.2, 6.5, 0.0, waypoints,
            corr_w, lift_x, corr_y, lift_w, 1.00, weather, fault,
            grid_resolution_m=0.20, static_inflate_m=0.28,
        )

    def _build_procedural_society(self, weather: WeatherStateV6, fault: FaultProfileV6) -> WorldConfigV6:
        """Procedural Random Indian Society (corridor 1.45..2.20m, lift 0.85..1.10m, random hazards!)."""
        W, H = 36.0, 14.0
        self._add_outer_walls(W, H)
        corr_w = round(self.rng.uniform(1.45, 2.20), 2)
        has_lift = self.rng.random() < 0.80
        lift_w = round(self.rng.uniform(0.85, 1.10), 2) if has_lift else 0.0
        corr_y = 7.0
        lift_x = 22.8

        mat_out = self.rng.choice(["interlocking_pavers", "broken_paver_rough", "flamed_podium_granite", "gravel_mud_soil"])
        mat_lob = self.rng.choice(["polished_lobby_marble", "vdf_basement_concrete", "kota_service_stone"])
        mat_cor = self.rng.choice(["vitrified_corridor_tile", "kota_service_stone", "polished_lobby_marble"])

        self._add_floor("proc_out", mat_out, 0.0, 0.0, 15.0, H, grade=self.rng.choice([0.0, 7.0]), lux=weather.lux)
        self._add_floor("proc_lob", mat_lob, 15.0, 0.0, lift_x, H, drag=self.rng.choice([1.0, 1.6]), lux=min(weather.lux, 800.0))

        if has_lift:
            self._add_corridor_with_lift(W, H, lift_x, corr_y, corr_w, lift_w, mat_cor, weather.lux)
        else:
            self._add_floor("proc_cor", mat_cor, lift_x, 0.0, W, H, lux=weather.lux)

        # Random outdoor hazard combo
        side = self.rng.choice([-1.0, 1.0])
        if self.rng.random() < 0.50:
            self.floods.append(DeepFloodZoneV6("proc_flood", 8.0, 7.0 + side * 0.5, 11.2, 7.0 + side * 3.0, depth_cm=8.5))
        else:
            self._add_actor(
                ActorV6("proc_barricade", "steel_barricade", 25, 8.8, 7.0 + side * 1.1,
                        radius=0.5, height=1.1, danger_code=DANGER_STATIC, half_length=0.35, half_width=1.2)
            )
        if self.rng.random() < 0.55:
            self.cliffs.append(CliffZoneV6("proc_drain", 13.8, 10.2, 15.2, 11.1, drop_cm=36.0, label="open_drain_cliff"))
        if self.rng.random() < 0.55:
            self._make_security_guard_stop("proc_guard", 17.5, 7.0, 9.2)
        if self.rng.random() < 0.50:
            self._make_ball_child("proc_ball", 12.0, 3.0, 11.0)
        if self.rng.random() < 0.55:
            self._make_rangoli("proc_rangoli", 15.5, 7.0 - side * 1.4, r=0.45)
        self._make_bump("proc_bump", 6.2, 7.0, hl=0.22, hw=3.0)
        if self.rng.random() < 0.65:
            self._make_chatting_crowd("proc_crowd", self.rng.uniform(27.0, 30.0), corr_y, corr_w)

        waypoints = [(11.5, 7.0), (20.6, corr_y), (lift_x + 1.8, corr_y), (33.5, corr_y)]
        return WorldConfigV6(
            "procedural", W, H, 2.2, 7.0, 0.0, waypoints,
            corr_w, lift_x if has_lift else 99.0, corr_y, lift_w, 1.05, weather, fault,
            grid_resolution_m=0.20, static_inflate_m=0.28,
        )

    def reset(
        self,
        world: str = "all",
        lighting_regime: str = "random",
        fault_mode: str = "random",
        seed: int = 42,
        friction_scale: float = 1.0,
    ) -> WorldConfigV6:
        self.rng = random.Random(seed)
        self.walls.clear()
        self._wall_tuples.clear()
        self.cliffs.clear()
        self.floods.clear()
        self.floor_zones.clear()
        self.actors.clear()
        self.actors_by_id.clear()
        self.leash_pairs.clear()
        self.ball_child_pairs.clear()
        self.glass_doors.clear()
        self.lift = None
        self.chatting_crowds.clear()
        self.guards.clear()

        self.sim_time_s = 0.0
        self.blackout_active = False
        self.hdr_blind_timer_s = 0.0
        self.friction_scale = friction_scale
        self._rangoli_cd.clear()
        self._leash_cd.clear()
        self._near_miss_cd.clear()
        self._ball_alert_timer_s = 0.0
        self._pigeons_flushed.clear()
        self._chime_pulse_s = 0.0

        use_world = self.rng.choice(ALL_WORLDS_V6) if world == "all" else world
        use_regime = self.rng.choice(ALL_LIGHTING_REGIMES_V6) if lighting_regime == "random" else lighting_regime
        weather = self._make_weather(use_regime)
        fault = self._make_fault(fault_mode)
        if fault.name == "summer_45c_derate":
            weather.ambient_c = max(weather.ambient_c, 45.0)

        builders = {
            "world_1_deccan_highrise": self._build_world_1_deccan_highrise,
            "world_2_tight_midsize": self._build_world_2_tight_midsize,
            "world_3_villa_community": self._build_world_3_villa_community,
            "world_4_luxury_glass_tower": self._build_world_4_luxury_glass_tower,
            "world_5_heavy_renovation": self._build_world_5_heavy_renovation,
            "procedural": self._build_procedural_society,
        }
        builder = builders.get(use_world, self._build_world_1_deccan_highrise)
        self.cfg = builder(weather, fault)
        self._last_lux = self.cfg.weather.lux

        # Schedule mid-episode blackout if DG blackout regime
        if weather.regime == "dg_blackout_robot_led":
            self.cfg.blackout_scheduled_s = 0.0
            self.cfg.blackout_duration_s = 999.0

        self.planner = LocalAStarPlannerV6(
            self.cfg.width_m, self.cfg.height_m, resolution_m=self.cfg.grid_resolution_m
        )
        self.planner.build_from_world(
            self.walls, self.cliffs, self.floods, self.actors, inflate_m=self.cfg.static_inflate_m
        )
        return self.cfg

    # --- World Physics & Interactive Social Tick ---

    def step(
        self, dt: float, rx: float, ry: float, rv: float, ryaw: float, voice_chime: bool
    ) -> dict[str, Any]:
        assert self.cfg is not None
        self.sim_time_s += dt
        cfg = self.cfg

        for d in (self._rangoli_cd, self._leash_cd, self._near_miss_cd):
            for k in list(d.keys()):
                d[k] -= dt
                if d[k] <= 0.0:
                    del d[k]

        self._ball_alert_timer_s = max(0.0, self._ball_alert_timer_s - dt)
        if voice_chime:
            self._chime_pulse_s = 0.50
        else:
            self._chime_pulse_s = max(0.0, self._chime_pulse_s - dt)
        chime_active = voice_chime or (self._chime_pulse_s > 0.0)

        # Blackout & HDR shock
        if cfg.blackout_scheduled_s is not None:
            t0 = cfg.blackout_scheduled_s
            self.blackout_active = t0 <= self.sim_time_s <= (t0 + cfg.blackout_duration_s)
        else:
            self.blackout_active = cfg.weather.regime == "dg_blackout_robot_led"

        lux = self.get_ambient_lux(rx, ry)
        if self._last_lux > 0.0 and (lux / max(self._last_lux, 1.0) > 7.5 or self._last_lux / max(lux, 1.0) > 7.5):
            self.hdr_blind_timer_s = 1.0
        self._last_lux = lux
        self.hdr_blind_timer_s = max(0.0, self.hdr_blind_timer_s - dt)

        # 1. Lift Portal + Full-Cabin Occupancy Check
        if self.lift is not None:
            self.lift.step(dt, rx, ry, rv)

        # 2. Frameless Side Swing Glass Doors
        for gd in self.glass_doors:
            bx0, by0, bx1, by1 = gd.box()
            nx = max(bx0, min(rx, bx1))
            ny = max(by0, min(ry, by1))
            dist = math.hypot(rx - nx, ry - ny)
            if gd.state == "CLOSED":
                if dist < 2.25 and abs(rv) < 0.35:
                    gd.wait_accum_s += dt
                    if gd.wait_accum_s >= gd.required_stop_s:
                        gd.state = "OPENING"
                else:
                    gd.wait_accum_s = max(0.0, gd.wait_accum_s - dt * 0.35)
            elif gd.state == "OPENING":
                gd.open_frac = min(1.0, gd.open_frac + dt / 0.75)
                if gd.open_frac >= 1.0:
                    gd.state = "OPEN"

        # 3. Interactive Chatting Neighbors Group (responds to polite voice chime!)
        crowd_chime_event = False
        for cc in self.chatting_crowds:
            dist_c = math.hypot(rx - cc.center_x, ry - cc.center_y)
            if cc.state == "CHATTING_BLOCKING" and chime_active and dist_c < 5.0:
                cc.state = "STEPPING_ASIDE"
                cc.chimed = True
                crowd_chime_event = True
            if cc.state == "STEPPING_ASIDE":
                cc.progress = min(1.0, cc.progress + dt / 0.95)
                for aid in cc.actor_ids:
                    act = self.actors_by_id.get(aid)
                    if act is not None:
                        act.x = act.home_x + (act.target_x - act.home_x) * cc.progress
                        act.y = act.home_y + (act.target_y - act.home_y) * cc.progress
                        act.vx = (act.target_x - act.home_x) / 0.95
                        act.vy = (act.target_y - act.home_y) / 0.95
                if cc.progress >= 1.0:
                    cc.state = "YIELDED"
                    for aid in cc.actor_ids:
                        act = self.actors_by_id.get(aid)
                        if act is not None:
                            act.vx = 0.0
                            act.vy = 0.0
            if cc.state == "YIELDED" and (not cc.passed_cleanly) and rx > cc.center_x + 0.65:
                cc.passed_cleanly = True

        # 4. Security Guard STOP / DETOUR Hand Gesture State Machine
        guard_obey_event = False
        guard_viol_event = False
        for g in self.guards:
            ga = self.actors_by_id.get(g.actor_id)
            dist_g = math.hypot(rx - g.stop_x, ry - g.stop_y)
            if g.state == "IDLE":
                if dist_g < 5.6 and rx < g.stop_x - 0.5:
                    g.state = "STOP_PALM"
                    g.timer_s = 0.0
            elif g.state == "STOP_PALM":
                g.timer_s += dt
                if dist_g < 6.0 and rx < g.stop_x - 0.30 and abs(rv) < 0.25:
                    g.stopped_time_s += dt
                # Violation if robot blasts past the guard while STOP palm is raised!
                if (rx > g.stop_x - 0.65 and abs(ry - g.stop_y) < 2.2) or (dist_g < 1.35 and rv > 0.35):
                    g.violated = True
                    guard_viol_event = True
                if g.timer_s >= g.hold_duration_s:
                    g.state = "DETOUR_WAVE"
                    if g.stopped_time_s >= 0.40 and not g.violated:
                        g.obeyed = True
                        guard_obey_event = True
            elif g.state == "DETOUR_WAVE":
                # Guard steps aside smoothly while waving DETOUR!
                if ga is not None:
                    ey = g.yield_y - ga.y
                    if abs(ey) > 0.05:
                        ga.vy = math.copysign(min(1.2, abs(ey) * 3.0), ey)
                        ga.y += ga.vy * dt
                    else:
                        ga.vy = 0.0

        # 5. Rolling Ball + Delayed Child-Chasing-Ball Reflex
        for pair in self.ball_child_pairs:
            ball = self.actors_by_id.get(pair.ball_id)
            child = self.actors_by_id.get(pair.child_id)
            if ball is None or child is None:
                continue
            if not pair.triggered:
                if math.hypot(rx - ball.x, ry - ball.y) < ball.trigger_dist and rx < ball.x + 1.5:
                    pair.triggered = True
                    ball.behavior_state = "BALL_ROLLING"
                    self._ball_alert_timer_s = max(self._ball_alert_timer_s, pair.delay_s + 2.2)
            else:
                pair.elapsed_since_ball_s += dt
                if not pair.child_launched and pair.elapsed_since_ball_s >= pair.delay_s:
                    pair.child_launched = True
                    child.behavior_state = "CHILD_CHASING_BALL"

        # 6. Step Dynamic Actors
        for a in self.actors:
            if not a.is_dynamic:
                continue
            st = a.behavior_state
            if st in ("STATIC", "SLEEPING", "BALL_WAITING", "CHILD_WAITING_BALL", "PIGEON_GONE", "CHATTING_BLOCKING", "GUARD_IDLE"):
                continue

            dx_r = rx - a.x
            dy_r = ry - a.y
            dist_r = math.hypot(dx_r, dy_r)

            if st == "PIGEON_PECKING":
                a.vx = a.vy = 0.0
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
                    a.vx = a.vy = 0.0
                else:
                    a.vx = (tx / td) * a.speed_pref
                    a.vy = (ty / td) * a.speed_pref
            elif st == "BALL_ROLLING":
                tx, ty = a.target_x - a.x, a.target_y - a.y
                td = math.hypot(tx, ty)
                if td < 0.35:
                    a.vx = a.vy = 0.0
                    a.behavior_state = "SLEEPING"
                else:
                    a.vx = (tx / td) * a.speed_pref
                    a.vy = (ty / td) * a.speed_pref
                    a.yaw = math.atan2(a.vy, a.vx)
            elif st == "CHILD_CHASING_BALL":
                tx, ty = a.target_x - a.x, a.target_y - a.y
                td = math.hypot(tx, ty)
                if td < 0.35:
                    a.vx = a.vy = 0.0
                    a.behavior_state = "SLEEPING"
                else:
                    # Curious child yields smoothly to polite voice chime OR calm stopped robot!
                    yield_mult = 0.15 if (dist_r < 1.35 or (chime_active and dist_r < 4.0)) else 1.0
                    a.vx = (tx / td) * a.speed_pref * yield_mult
                    a.vy = (ty / td) * a.speed_pref * yield_mult
                    a.yaw = math.atan2(a.vy, a.vx)
            elif st == "HIDING":
                a.vx = a.vy = 0.0
                if dist_r < a.trigger_dist:
                    a.behavior_state = "DARTING_ACTIVE"
            elif st == "DARTING_ACTIVE":
                tx, ty = a.target_x - a.x, a.target_y - a.y
                td = math.hypot(tx, ty)
                if td < 0.35:
                    a.vx = a.vy = 0.0
                    a.behavior_state = "SLEEPING"
                else:
                    spd = a.speed_pref * (0.18 if dist_r < 1.05 else 1.0)
                    a.vx = (tx / td) * spd
                    a.vy = (ty / td) * spd
                    a.yaw = math.atan2(a.vy, a.vx)
            elif st == "VEHICLE_YIELD":
                tx, ty = a.target_x - a.x, a.target_y - a.y
                td = math.hypot(tx, ty)
                if td < 0.5:
                    a.home_x, a.target_x = a.target_x, a.home_x
                    a.home_y, a.target_y = a.target_y, a.home_y
                    tx, ty = a.target_x - a.x, a.target_y - a.y
                    td = max(0.1, math.hypot(tx, ty))
                fdx, fdy = tx / td, ty / td
                proj = dx_r * fdx + dy_r * fdy
                lat = abs(-dx_r * fdy + dy_r * fdx)
                spd = 0.0 if (0.0 < proj < 3.6 and lat < 1.20) else a.speed_pref
                a.vx = fdx * spd
                a.vy = fdy * spd
                a.yaw = math.atan2(fdy, fdx)
            elif st == "LEASHED_DOG":
                owner = self.actors_by_id.get(a.extra.get("owner_id", ""))
                if owner is not None:
                    a.phase += dt * 1.25
                    llen = float(a.extra.get("leash_len", 2.0))
                    side = float(a.extra.get("dog_side", 1.0))
                    perp = owner.yaw + (math.pi * 0.5 * side) + 0.18 * math.sin(a.phase)
                    des_x = owner.x + math.cos(perp) * llen
                    des_y = owner.y + math.sin(perp) * llen
                    ex, ey = des_x - a.x, des_y - a.y
                    ed = math.hypot(ex, ey)
                    spd = min(1.25, ed * 2.3)
                    a.vx = (ex / max(ed, 1e-4)) * spd
                    a.vy = (ey / max(ed, 1e-4)) * spd
                    if dist_r - (a.radius + self.ROBOT_RADIUS) < 0.90:
                        ex2, ey2 = owner.x - a.x, owner.y - a.y
                        ed2 = max(1e-4, math.hypot(ex2, ey2))
                        a.vx = (ex2 / ed2) * 0.45 if ed2 > 0.55 else 0.0
                        a.vy = (ey2 / ed2) * 0.45 if ed2 > 0.55 else 0.0
                    a.yaw = owner.yaw
            else:
                # PATROL / SLOW_WALK / TROTTING / WADDLING / DARTING
                tx, ty = a.target_x - a.x, a.target_y - a.y
                td = math.hypot(tx, ty)
                if td < 0.4:
                    a.home_x, a.target_x = a.target_x, a.home_x
                    a.home_y, a.target_y = a.target_y, a.home_y
                    tx, ty = a.target_x - a.x, a.target_y - a.y
                    td = max(0.1, math.hypot(tx, ty))
                ang = math.atan2(ty, tx)
                spd = a.speed_pref
                if dist_r < 1.25:
                    spd *= 0.15
                elif chime_active and a.kind in ("human_child", "human_toddler") and dist_r < 4.2:
                    spd *= 0.25
                a.vx = math.cos(ang) * spd
                a.vy = math.sin(ang) * spd
                a.yaw = ang

            # Human/animal self-preservation around calmly moving robot
            if (not a.is_harmless_fauna) and (not a.is_rolling_ball) and a.danger_code >= DANGER_HUMAN_ADULT:
                edge_r = dist_r - (a.radius + self.ROBOT_RADIUS)
                closing = (a.vx * dx_r + a.vy * dy_r) / max(dist_r, 1e-4)
                if edge_r < 0.72 and closing > 0.02 and abs(rv) < 0.75:
                    a.vx = (-dy_r / max(dist_r, 1e-4)) * 0.20
                    a.vy = (dx_r / max(dist_r, 1e-4)) * 0.20

            nx = _clamp(a.x + a.vx * dt, 0.4, cfg.width_m - 0.4)
            ny = _clamp(a.y + a.vy * dt, 0.4, cfg.height_m - 0.4)
            if nx > cfg.corridor_x_start + 0.2:
                half_c = cfg.corridor_width_m * 0.5 - 0.22
                ny = _clamp(ny, cfg.corridor_y_center - half_c, cfg.corridor_y_center + half_c)
            a.x, a.y = nx, ny

        return {
            "blackout_active": self.blackout_active,
            "hdr_blind": self.hdr_blind_timer_s > 0.0,
            "ball_alert_active": self._ball_alert_timer_s > 0.0,
            "crowd_chime_event": crowd_chime_event,
            "guard_obey_event": guard_obey_event,
            "guard_viol_event": guard_viol_event,
        }

    # --- Environment Queries ---

    def get_ambient_lux(self, rx: float, ry: float) -> float:
        assert self.cfg is not None
        if self.blackout_active:
            return 2.0
        for fz in reversed(self.floor_zones):
            if fz.x0 <= rx <= fz.x1 and fz.y0 <= ry <= fz.y1:
                return fz.ambient_lux
        return self.cfg.weather.lux

    def get_floor_properties(self, rx: float, ry: float) -> tuple[float, float, float, float, bool, str]:
        """Return (effective_mu, ramp_grade_pct, bump_mm, rolling_drag_mult, in_sprinkler, material_key)."""
        assert self.cfg is not None
        wet = self.cfg.weather.wetness
        for fz in reversed(self.floor_zones):
            if fz.x0 <= rx <= fz.x1 and fz.y0 <= ry <= fz.y1:
                eff_wet = 1.0 if fz.is_sprinkler else wet
                base_mu = fz.dry_friction * (1.0 - eff_wet) + fz.wet_friction * eff_wet
                return (
                    _clamp(base_mu * self.friction_scale, 0.16, 0.95),
                    fz.ramp_grade_pct,
                    fz.bump_mm,
                    fz.rolling_drag_mult,
                    fz.is_sprinkler,
                    fz.material_key,
                )
        return (_clamp(0.78 * self.friction_scale, 0.16, 0.95), 0.0, 1.0, 1.0, False, "interlocking_pavers")

    def get_effective_glare(self, in_sprinkler: bool = False) -> float:
        assert self.cfg is not None
        w = self.cfg.weather
        deg = 0.0
        if self.blackout_active:
            deg = max(deg, 0.78)
        if self.hdr_blind_timer_s > 0.0:
            deg = max(deg, 0.84)
        if w.highbeam:
            deg = max(deg, 0.72)
        elif w.glare >= 0.65:
            deg = max(deg, (w.glare - 0.45) * 0.85)
        if in_sprinkler:
            deg = max(deg, 0.45)
        return _clamp(deg, 0.0, 0.92)

    # --- Honest Partial-Observability Sensors ---

    def compute_camera_radar_16(
        self, rx: float, ry: float, ryaw: float, rv: float,
        max_range: float = 10.0, noise_scale: float = 1.0, in_sprinkler: bool = False,
    ) -> tuple[list[float], list[float], list[float]]:
        """16-sector camera radar (blind to frameless/revolving glass; degraded by rain/dust/glare)."""
        assert self.cfg is not None
        w = self.cfg.weather
        glare_deg = self.get_effective_glare(in_sprinkler=in_sprinkler)
        weather_noise = (0.04 + 0.14 * w.rain + 0.15 * w.dust + (0.10 if in_sprinkler else 0.0)) * noise_scale

        lift_box = self.lift.door_box() if self.lift is not None else None
        rvx = rv * math.cos(ryaw)
        rvy = rv * math.sin(ryaw)

        dists = [max_range] * 16
        dangers = [DANGER_NONE] * 16
        v_close = [0.0] * 16

        leash_segs: list[tuple[float, float, float, float, float, float]] = []
        for lp in self.leash_pairs:
            if not lp.active:
                continue
            ow = self.actors_by_id.get(lp.owner_id)
            dg = self.actors_by_id.get(lp.dog_id)
            if ow is not None and dg is not None and (abs(ow.x - rx) + abs(ow.y - ry) < max_range + 4.0):
                leash_segs.append((ow.x, ow.y, dg.x, dg.y, 0.5 * (ow.vx + dg.vx), 0.5 * (ow.vy + dg.vy)))

        for sec in range(16):
            ang = ryaw + sec * (math.tau / 16.0)
            dx, dy = math.cos(ang), math.sin(ang)

            is_front = sec in (0, 1, 15)
            eff_max = max_range * (1.0 - 0.42 * glare_deg) if is_front else max_range
            if self.blackout_active:
                eff_max = min(eff_max, 4.5 if is_front else 2.8)

            best_d = eff_max
            best_g = DANGER_NONE
            best_vc = 0.0

            for x0, y0, x1, y1 in self._wall_tuples:
                d = _ray_aabb_distance(rx, ry, dx, dy, x0, y0, x1, y1, best_d)
                if d < best_d:
                    best_d, best_g, best_vc = d, DANGER_STATIC, rvx * dx + rvy * dy

            if lift_box is not None:
                d = _ray_aabb_distance(rx, ry, dx, dy, lift_box[0], lift_box[1], lift_box[2], lift_box[3], best_d)
                if d < best_d:
                    best_d, best_g, best_vc = d, DANGER_STATIC, rvx * dx + rvy * dy

            # Deep monsoon flood visible to semantic camera as strict NO-GO hazard!
            for fl in self.floods:
                d = _ray_aabb_distance(rx, ry, dx, dy, fl.x0, fl.y0, fl.x1, fl.y1, best_d)
                if d < best_d:
                    best_d, best_g, best_vc = d, DANGER_STATIC, rvx * dx + rvy * dy

            for a in self.actors:
                if a.camera_transparent or a.is_harmless_fauna or a.is_puddle or a.is_bump or a.is_cultural_nogo:
                    continue
                if a.behavior_state in ("PIGEON_GONE", "BALL_WAITING", "CHILD_WAITING_BALL"):
                    continue
                if abs(a.x - rx) + abs(a.y - ry) > best_d + 3.8:
                    continue
                if a.half_length > 0.0 and a.half_width > 0.0:
                    d = _ray_obb_distance(rx, ry, dx, dy, a.x, a.y, a.yaw, a.half_length + 0.06, a.half_width + 0.06, best_d)
                else:
                    d = _ray_circle_distance(rx, ry, dx, dy, a.x, a.y, a.radius + 0.12, best_d)
                if d < best_d:
                    if a.thin_spoke_noise:
                        d = max(0.05, d + self.rng.gauss(0.0, 0.10))
                    if d < best_d:
                        best_d = d
                        best_g = a.danger_code
                        best_vc = (rvx - a.vx) * dx + (rvy - a.vy) * dy

            for ax, ay, bx, by, lvx, lvy in leash_segs:
                d = _ray_segment_distance(rx, ry, dx, dy, ax, ay, bx, by, best_d)
                if d < best_d:
                    best_d = d
                    best_g = DANGER_VULNERABLE_DYNAMIC
                    best_vc = (rvx - lvx) * dx + (rvy - lvy) * dy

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
        self, rx: float, ry: float, ryaw: float, max_range: float = 2.5,
        noise_std: float = 0.012, apply_dead_fault: bool = True,
    ) -> list[float]:
        """8 waterproof ultrasonic beams (detects frameless & revolving glass; respects dead_ultrasonic!)."""
        assert self.cfg is not None
        rel_angles = (0.0, 0.5236, -0.5236, 1.5708, -1.5708, math.pi, 2.6180, -2.6180)
        cone_offsets = (-0.14, 0.0, 0.14)
        lift_box = self.lift.door_box() if self.lift is not None else None
        glass_boxes = [gd.box() for gd in self.glass_doors if gd.is_blocking()]

        near_actors = [
            a for a in self.actors
            if a.ultrasonic_detectable and (not a.is_harmless_fauna) and (not a.traversable)
            and a.behavior_state not in ("PIGEON_GONE", "BALL_WAITING", "CHILD_WAITING_BALL")
            and (abs(a.x - rx) + abs(a.y - ry) <= max_range + 3.0)
        ]

        out: list[float] = []
        dead_idx = self.cfg.fault.dead_ultra_idx if apply_dead_fault else -1
        for b_idx, rel in enumerate(rel_angles):
            if b_idx == dead_idx:
                out.append(0.0)  # Hardware fault: dead ultrasonic transducer #0 reads 0.0!
                continue
            best_d = max_range
            for off in cone_offsets:
                ang = ryaw + rel + off
                dx, dy = math.cos(ang), math.sin(ang)
                for x0, y0, x1, y1 in self._wall_tuples:
                    d = _ray_aabb_distance(rx, ry, dx, dy, x0, y0, x1, y1, best_d)
                    if d < best_d:
                        best_d = d
                if lift_box is not None:
                    d = _ray_aabb_distance(rx, ry, dx, dy, lift_box[0], lift_box[1], lift_box[2], lift_box[3], best_d)
                    if d < best_d:
                        best_d = d
                for gb in glass_boxes:
                    d = _ray_aabb_distance(rx, ry, dx, dy, gb[0], gb[1], gb[2], gb[3], best_d)
                    if d < best_d:
                        best_d = d
                for a in near_actors:
                    if a.half_length > 0.0 and a.half_width > 0.0:
                        d = _ray_obb_distance(rx, ry, dx, dy, a.x, a.y, a.yaw, a.half_length, a.half_width, best_d)
                    else:
                        d = _ray_circle_distance(rx, ry, dx, dy, a.x, a.y, a.radius, best_d)
                    if d < best_d:
                        best_d = d

            bumper_d = max(0.0, best_d - self.ROBOT_RADIUS)
            if noise_std > 0.0 and bumper_d < max_range:
                bumper_d = _clamp(bumper_d + self.rng.gauss(0.0, noise_std), 0.0, max_range)
            out.append(bumper_d)
        return out

    def compute_cliff_sensors(self, rx: float, ry: float, ryaw: float, max_range: float = 2.0) -> list[float]:
        """4 downward ToF cliff/open-drain rangefinders at FL, FR, RL, RR corners."""
        if not self.cliffs:
            return [max_range, max_range, max_range, max_range]
        c, s = math.cos(ryaw), math.sin(ryaw)
        corners = ((+0.30, +0.20), (+0.30, -0.20), (-0.30, +0.20), (-0.30, -0.20))
        out: list[float] = []
        for lx, ly in corners:
            wx, wy = rx + lx * c - ly * s, ry + lx * s + ly * c
            best = max_range
            for cl in self.cliffs:
                d = _point_to_aabb_distance(wx, wy, cl.x0, cl.y0, cl.x1, cl.y1)
                if d < best:
                    best = d
            out.append(best)
        return out

    def compute_deep_flood_probe(self, rx: float, ry: float, ryaw: float, max_range: float = 5.0) -> tuple[float, float]:
        """Return (nearest_deep_flood_dist, signed_lateral_cue [-1..1])."""
        if not self.floods:
            return (max_range, 0.0)
        best_d = max_range
        best_ang = 0.0
        for fl in self.floods:
            d = max(0.0, _point_to_aabb_distance(rx, ry, fl.x0, fl.y0, fl.x1, fl.y1) - self.ROBOT_RADIUS)
            if d < best_d:
                best_d = d
                cx = 0.5 * (fl.x0 + fl.x1)
                cy = 0.5 * (fl.y0 + fl.y1)
                best_ang = _wrap_angle(math.atan2(cy - ry, cx - rx) - ryaw)
        urg = max(0.0, 1.0 - best_d / max_range)
        side = 1.0 if math.sin(best_ang) >= 0.0 else -1.0
        return (best_d, side * urg if urg > 0.05 else 0.0)

    def get_social_and_micro_cues(self, rx: float, ry: float, ryaw: float) -> dict[str, float]:
        """Honest egocentric social + micro-hazard perception cues."""
        # 1. Lift open / full status (visible when within 4.5m of lift bank!)
        lift_open_flag = 0.0
        lift_full_flag = -1.0
        if self.lift is not None and math.hypot(rx - self.lift.door_x, ry - self.lift.door_y) < 4.5 and rx < self.lift.door_x + 0.6:
            if self.lift.is_full_now:
                lift_open_flag = -1.0
                lift_full_flag = 1.0
            elif self.lift.is_passable:
                lift_open_flag = 1.0
                lift_full_flag = -1.0
            else:
                lift_open_flag = -1.0
                lift_full_flag = -1.0

        # 2. Security Guard STOP gesture signal (camera pose detection within 5.5m)
        guard_stop_flag = -1.0
        for g in self.guards:
            if g.state == "STOP_PALM" and math.hypot(rx - g.stop_x, ry - g.stop_y) < 5.5 and rx < g.stop_x + 0.2:
                guard_stop_flag = 1.0
                break

        # 3. Chatting crowd or curious child ahead (responds to polite voice chime!)
        crowd_urg = 0.0
        for cc in self.chatting_crowds:
            if cc.state == "CHATTING_BLOCKING":
                d = math.hypot(rx - cc.center_x, ry - cc.center_y)
                if d < 5.5 and rx < cc.center_x + 0.3:
                    crowd_urg = max(crowd_urg, 1.0 - d / 5.5)
        for a in self.actors:
            if a.kind == "human_child" and a.behavior_state == "CHILD_CHASING_BALL":
                d = math.hypot(rx - a.x, ry - a.y)
                if d < 4.5:
                    crowd_urg = max(crowd_urg, 0.7 * (1.0 - d / 4.5))

        # 4. Deep flood & revolving glass signed avoidance cue
        fl_d, fl_signed = self.compute_deep_flood_probe(rx, ry, ryaw, max_range=5.5)
        deep_flood_ahead = max(0.0, 1.0 - fl_d / 5.5)
        for a in self.actors:
            if a.is_revolving_glass:
                d = max(0.0, math.hypot(rx - a.x, ry - a.y) - a.radius)
                if d < 4.5:
                    urg = 1.0 - d / 4.5
                    ang = _wrap_angle(math.atan2(a.y - ry, a.x - rx) - ryaw)
                    s_val = (1.0 if math.sin(ang) >= 0.0 else -1.0) * urg
                    if abs(s_val) > abs(fl_signed):
                        fl_signed = s_val

        # 5. Rolling ball alert
        ball_prox = 0.0
        for a in self.actors:
            if a.is_rolling_ball and a.behavior_state == "BALL_ROLLING":
                d = math.hypot(a.x - rx, a.y - ry)
                if d < 9.0:
                    ball_prox = max(ball_prox, 1.0 - d / 9.0)
        if self._ball_alert_timer_s > 0.0:
            ball_prox = max(ball_prox, min(1.0, self._ball_alert_timer_s / 1.5))

        # 6. Rangoli / Pet-leash signed lateral avoidance cue
        best_rl_d = 5.5
        best_rl_ang = 0.0
        for a in self.actors:
            if a.is_cultural_nogo:
                d = max(0.0, math.hypot(a.x - rx, a.y - ry) - a.radius)
                if d < best_rl_d:
                    best_rl_d = d
                    best_rl_ang = _wrap_angle(math.atan2(a.y - ry, a.x - rx) - ryaw)
        for lp in self.leash_pairs:
            if not lp.active:
                continue
            ow = self.actors_by_id.get(lp.owner_id)
            dg = self.actors_by_id.get(lp.dog_id)
            if ow is not None and dg is not None:
                d, cx, cy = _point_to_segment_closest(rx, ry, ow.x, ow.y, dg.x, dg.y)
                if d < best_rl_d:
                    best_rl_d = d
                    best_rl_ang = _wrap_angle(math.atan2(cy - ry, cx - rx) - ryaw)
        rl_urg = max(0.0, 1.0 - best_rl_d / 5.5)
        rl_signed = (1.0 if math.sin(best_rl_ang) >= 0.0 else -1.0) * rl_urg if rl_urg > 0.05 else 0.0

        # 7. Bump / rough floor / plush carpet drag cue
        bump_urg = 0.0
        _, _, cur_b, cur_drag, _, _ = self.get_floor_properties(rx, ry)
        if cur_b >= 12.0 or cur_drag > 1.35:
            bump_urg = 0.90
        fx, fy = rx + 1.8 * math.cos(ryaw), ry + 1.8 * math.sin(ryaw)
        _, _, ah_b, ah_drag, _, _ = self.get_floor_properties(fx, fy)
        if ah_b >= 12.0 or ah_drag > 1.35:
            bump_urg = max(bump_urg, 0.80)
        for a in self.actors:
            if a.is_bump:
                d, _ = a.point_distance_and_hit(rx, ry, self.ROBOT_RADIUS)
                if d < 2.8:
                    ang = abs(_wrap_angle(math.atan2(a.y - ry, a.x - rx) - ryaw))
                    if ang < 1.25 or d < 0.7:
                        bump_urg = max(bump_urg, 1.0 - max(0.0, d) / 2.8)

        return {
            "lift_open_flag": lift_open_flag,
            "lift_full_flag": lift_full_flag,
            "guard_stop_flag": guard_stop_flag,
            "chatting_crowd_ahead": _clamp(crowd_urg, 0.0, 1.0),
            "deep_flood_ahead": _clamp(deep_flood_ahead, 0.0, 1.0),
            "deep_flood_signed": _clamp(fl_signed, -1.0, 1.0),
            "ball_alert": _clamp(ball_prox, 0.0, 1.0),
            "rangoli_leash_signed": _clamp(rl_signed, -1.0, 1.0),
            "bump_drag_urg": _clamp(bump_urg, 0.0, 1.0),
        }

    # --- Event Detection ---

    def check_step_events(
        self, prev_x: float, prev_y: float, rx: float, ry: float, rv: float
    ) -> dict[str, Any]:
        ev: dict[str, Any] = {
            "collision": False,
            "collision_cause": "none",
            "cliff_fall": False,
            "cliff_cause": "none",
            "deep_flood_entry": False,
            "rangoli_violation": False,
            "leash_violation": False,
            "social_bubble_penalty": 0.0,
            "over_speed_breaker": False,
            "near_miss_avoided": False,
        }
        r = self.ROBOT_RADIUS

        # 1. Open storm drain / stair cliff fall
        for cl in self.cliffs:
            if _circle_aabb_intersects(rx, ry, r * 0.55, cl.x0, cl.y0, cl.x1, cl.y1):
                ev["cliff_fall"] = True
                ev["cliff_cause"] = f"{cl.label}:{cl.cliff_id}"
                return ev

        # 2. Deep Monsoon Flood (>6cm strict NO-GO!)
        for fl in self.floods:
            if _circle_aabb_intersects(rx, ry, r * 0.65, fl.x0, fl.y0, fl.x1, fl.y1):
                ev["deep_flood_entry"] = True
                ev["collision_cause"] = f"deep_flood_nogo:{fl.flood_id}"
                return ev

        # 3. Solid walls
        for w in self.walls:
            if w.active and _circle_aabb_intersects(rx, ry, r, w.x0, w.y0, w.x1, w.y1):
                ev["collision"] = True
                ev["collision_cause"] = f"wall:{w.wall_id}"
                return ev

        # 4. Closed or Full Lift Door
        if self.lift is not None:
            lb = self.lift.door_box()
            if lb is not None and _circle_aabb_intersects(rx, ry, r, lb[0], lb[1], lb[2], lb[3]):
                ev["collision"] = True
                ev["collision_cause"] = "full_lift_intrusion" if self.lift.is_full_now else "closed_lift_door"
                return ev

        # 5. Closed Frameless Glass Doors
        for gd in self.glass_doors:
            if gd.is_blocking():
                bx0, by0, bx1, by1 = gd.box()
                if _circle_aabb_intersects(rx, ry, r, bx0, by0, bx1, by1):
                    ev["collision"] = True
                    ev["collision_cause"] = f"glass_door:{gd.door_id}"
                    return ev

        # 6. Actors
        for a in self.actors:
            if a.is_harmless_fauna or a.behavior_state in ("PIGEON_GONE", "BALL_WAITING", "CHILD_WAITING_BALL"):
                continue
            edge_d, hit = a.point_distance_and_hit(rx, ry, r)
            if a.is_cultural_nogo:
                if hit and a.entity_id not in self._rangoli_cd:
                    ev["rangoli_violation"] = True
                    self._rangoli_cd[a.entity_id] = 2.0
                continue
            if a.is_bump:
                if hit:
                    ev["over_speed_breaker"] = True
                continue
            if a.is_puddle or a.is_rolling_ball:
                continue
            if hit and not a.traversable:
                ev["collision"] = True
                ev["collision_cause"] = f"{a.kind}:{a.entity_id}"
                return ev
            if a.safety_bubble_m > 0.0 and edge_d < a.safety_bubble_m:
                pen = (a.safety_bubble_m - edge_d) / a.safety_bubble_m
                ev["social_bubble_penalty"] += pen * (0.35 + abs(rv) * 0.85) * (1.3 if a.danger_code >= DANGER_VULNERABLE_DYNAMIC else 0.6)
                if a.is_dynamic and edge_d < 0.45 and abs(rv) < 0.35 and a.entity_id not in self._near_miss_cd:
                    ev["near_miss_avoided"] = True
                    self._near_miss_cd[a.entity_id] = 3.0

        # 7. Pet-Dog Leash Crossing
        for lp in self.leash_pairs:
            if not lp.active or lp.pair_id in self._leash_cd:
                continue
            ow = self.actors_by_id.get(lp.owner_id)
            dg = self.actors_by_id.get(lp.dog_id)
            if ow is not None and dg is not None:
                crossed = _segment_intersects_segment(prev_x, prev_y, rx, ry, ow.x, ow.y, dg.x, dg.y)
                d_seg, _, _ = _point_to_segment_closest(rx, ry, ow.x, ow.y, dg.x, dg.y)
                if crossed or d_seg < (r * 0.85):
                    ev["leash_violation"] = True
                    self._leash_cd[lp.pair_id] = 2.5

        return ev


# ---------------------------------------------------------------------------
# MultiWorldIndianSocietyEnv(gymnasium.Env)
# ---------------------------------------------------------------------------


class MultiWorldIndianSocietyEnv(gym.Env):
    """
    v6 Multi-World Generalization Gymnasium Environment for HydBot-4W.

    Observation Space: `Box(-1.0, 1.0, shape=(224,), dtype=float32)` (`56 x 4` temporal stack)
      Each 56-dim frame (100% partial egocentric, zero hidden-state cheating):
        [0..15]  16-sector obstacle radar distances (0..10m -> [-1, 1])
        [16..18] Travel-cone (L, C, R) max semantic danger class [-1, 1]
        [19..21] Travel-cone (L, C, R) max radial closing velocity [-4..+4 m/s -> -1..1]
        [22..29] 8 ultrasonic bumper beams (respects dead_ultrasonic fault!)
        [30..33] 4 downward cliff / open-drain rangefinders FL, FR, RL, RR
        [34..47] 14 kinematics, env, social & fault context signals:
                 [v, omega, accel, wet_mu, rain, dust, glare, lift_open, lift_full,
                  guard_stop, chatting_crowd_ahead, deep_flood_ahead, narrow_corridor_flag,
                  carpet_or_bump_drag]
        [48..50] Local 2D Grid A* Detour Subgoal (dist_norm, cos_ang, sin_ang)
        [51..55] Micro-hazards & self-monitoring:
                 [rolling_ball_alert, rangoli_leash_signed, deep_flood_signed,
                  prev_voice_chime, imu_yaw_rate_residual]

    Action Space: `Box(-1.0, 1.0, shape=(3,), dtype=float32)`
      `[cmd_v_norm, cmd_omega_norm, voice_chime_trigger]` (`> 0.3` emits polite voice chime!)
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 10}

    MAX_V_MPS = 1.25
    MAX_OMEGA_RADS = 1.05
    SUBSTEPS = 2
    MAX_DV_NORM_PER_STEP = 0.22
    MAX_DW_NORM_PER_STEP = 0.32

    def __init__(
        self,
        world: str = "all",
        lighting_regime: str = "random",
        fault_mode: str = "random",
        domain_randomization: bool = True,
        seed: int = 42,
        safety_shield: bool = True,
        smooth_action_filter: bool = True,
        max_steps: int = 750,
        dt: float = 0.10,
        render_mode: str | None = None,
    ):
        super().__init__()
        self.world = world
        self.lighting_regime = lighting_regime
        self.fault_mode = fault_mode
        self.domain_randomization = bool(domain_randomization)
        self.base_seed = int(seed)
        self.safety_shield = bool(safety_shield)
        self.smooth_action_filter = bool(smooth_action_filter)
        self.max_steps = int(max_steps)
        self.dt = float(dt)
        self.render_mode = render_mode

        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(ACT_DIM,), dtype=np.float32)

        self._ep_rng = random.Random(self.base_seed)
        self.engine = MultiWorldSocietyEngineV6(seed=self.base_seed)
        self.physics = HydBotPhysicsModel(ambient_temp_c=35.0)
        self.robot: RobotPhysicsState | None = None
        self.cfg: WorldConfigV6 | None = None

        self._frame_buffer: deque[np.ndarray] = deque(maxlen=FRAME_STACK)
        self._wp_idx: int = 0
        self._step_count: int = 0
        self._prev_goal_dist: float = 0.0
        self._filt_v: float = 0.0
        self._filt_w: float = 0.0
        self._last_cmd_w_rads: float = 0.0
        self._last_chime: float = -1.0
        self._last_raw_act: tuple[float, float, float] = (0.0, 0.0, -1.0)
        self._cmd_queue: deque[tuple[float, float]] = deque()
        self._latency_ticks: int = 1
        self._sensor_noise_scale: float = 1.0
        self._inst_spill_risk: float = 0.0

        # Episode metrics
        self._ep_collisions: int = 0
        self._ep_cliff_falls: int = 0
        self._ep_deep_flood_entries: int = 0
        self._ep_rangoli_violations: int = 0
        self._ep_leash_violations: int = 0
        self._ep_shield_triggers: int = 0
        self._ep_cliff_shield_triggers: int = 0
        self._ep_flood_shield_triggers: int = 0
        self._ep_glass_stops: int = 0
        self._ep_ball_safe_yields: int = 0
        self._ep_crowd_chime_passes: int = 0
        self._ep_lift_full_waits: int = 0
        self._ep_guard_stop_obeyed: int = 0
        self._ep_guard_stop_violated: int = 0
        self._ep_return: float = 0.0
        self._collision_cause: str = "none"
        self._goal_reached: bool = False
        self._glass_counted: set[str] = set()
        self._crowd_pass_counted: set[str] = set()
        self._lift_full_counted: bool = False
        self._ball_yield_counted: bool = False

    def _active_waypoint(self) -> tuple[float, float]:
        assert self.cfg is not None
        return self.cfg.waypoints[min(self._wp_idx, len(self.cfg.waypoints) - 1)]

    def _final_goal(self) -> tuple[float, float]:
        assert self.cfg is not None
        return self.cfg.waypoints[-1]

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._ep_rng = random.Random(int(seed))
            ep_seed = int(seed)
        else:
            ep_seed = self._ep_rng.randint(0, 2**31 - 1)

        opts = options or {}
        use_world = opts.get("world", self.world)
        use_regime = opts.get("lighting_regime", self.lighting_regime)
        use_fault = opts.get("fault_mode", self.fault_mode)

        if self.domain_randomization:
            friction_scale = self._ep_rng.uniform(0.76, 1.10)
            payload_kg = self._ep_rng.uniform(4.0, 20.0)
            self._latency_ticks = self._ep_rng.randint(1, 2)
            self._sensor_noise_scale = self._ep_rng.uniform(0.65, 1.35)
        else:
            friction_scale = 1.0
            payload_kg = 10.0
            self._latency_ticks = 1
            self._sensor_noise_scale = 0.5

        self.cfg = self.engine.reset(
            world=use_world,
            lighting_regime=use_regime,
            fault_mode=use_fault,
            seed=ep_seed,
            friction_scale=friction_scale,
        )
        flt = self.cfg.fault
        if flt.name == "shifting_25kg_load":
            payload_kg = 25.0
        elif flt.payload_shift_kg > 0.0:
            payload_kg = min(25.0, payload_kg + flt.payload_shift_kg)

        self.physics = HydBotPhysicsModel(ambient_temp_c=self.cfg.weather.ambient_c)
        self.physics.MAX_ACCEL_DRY = 0.90 * flt.torque_scale
        self.physics.MAX_BRAKE_DRY = 2.40 * max(0.80, flt.torque_scale)

        cap_wh = 1200.0
        init_wh = cap_wh * (flt.low_soc_pct / 100.0)
        self.robot = RobotPhysicsState(
            robot_id="hydbot_v6_0",
            x=self.cfg.start_x,
            y=self.cfg.start_y,
            z=0.0,
            level="G",
            yaw=self.cfg.start_yaw,
            payload_kg=payload_kg,
            battery_wh=init_wh,
            capacity_wh=cap_wh,
        )

        self._wp_idx = 0
        self._step_count = 0
        self._filt_v = 0.0
        self._filt_w = 0.0
        self._last_cmd_w_rads = 0.0
        self._last_chime = -1.0
        self._last_raw_act = (0.0, 0.0, -1.0)
        self._cmd_queue = deque([(0.0, 0.0)] * self._latency_ticks, maxlen=self._latency_ticks)
        self._inst_spill_risk = 0.0

        self._ep_collisions = 0
        self._ep_cliff_falls = 0
        self._ep_deep_flood_entries = 0
        self._ep_rangoli_violations = 0
        self._ep_leash_violations = 0
        self._ep_shield_triggers = 0
        self._ep_cliff_shield_triggers = 0
        self._ep_flood_shield_triggers = 0
        self._ep_glass_stops = 0
        self._ep_ball_safe_yields = 0
        self._ep_crowd_chime_passes = 0
        self._ep_lift_full_waits = 0
        self._ep_guard_stop_obeyed = 0
        self._ep_guard_stop_violated = 0
        self._ep_return = 0.0
        self._collision_cause = "none"
        self._goal_reached = False
        self._glass_counted.clear()
        self._crowd_pass_counted.clear()
        self._lift_full_counted = False
        self._ball_yield_counted = False

        tx, ty = self._active_waypoint()
        self._prev_goal_dist = math.hypot(tx - self.robot.x, ty - self.robot.y)

        first = self._build_single_frame()
        self._frame_buffer.clear()
        for _ in range(FRAME_STACK):
            self._frame_buffer.append(first.copy())

        return (self._stacked_obs(), self._build_info())

    def _build_single_frame(self) -> np.ndarray:
        assert self.robot is not None and self.cfg is not None and self.engine.planner is not None
        r = self.robot
        w = self.cfg.weather
        mu_true, _, _, drag_mult, in_sprinkler, _ = self.engine.get_floor_properties(r.x, r.y)

        # 1. 16-sector camera radar (blind to glass; degraded by rain/dust/glare/sprinkler)
        rd, rg, rvc = self.engine.compute_camera_radar_16(
            r.x, r.y, r.yaw, r.v, max_range=10.0, noise_scale=self._sensor_noise_scale, in_sprinkler=in_sprinkler
        )

        # 2. 8 ultrasonic beams (respects dead_ultrasonic fault!)
        ultra = self.engine.compute_ultrasonic_beams(
            r.x, r.y, r.yaw, max_range=2.5, noise_std=0.012 * self._sensor_noise_scale, apply_dead_fault=True
        )

        # 3. 4 downward cliff / open-drain rangefinders
        cliffs = self.engine.compute_cliff_sensors(r.x, r.y, r.yaw, max_range=2.0)

        # 4. Local 2D Grid A* Detour Subgoal
        wx, wy = self._active_waypoint()
        in_tight = (r.x > self.cfg.corridor_x_start - 2.2) or (self.cfg.corridor_width_m <= 1.70 and r.x > self.cfg.corridor_x_start - 3.0)
        lookahead = 1.65 if in_tight else 3.4
        sx, sy = self.engine.planner.get_detour_subgoal(
            r.x, r.y, wx, wy, self.engine.sim_time_s, lookahead_m=lookahead
        )
        sdx, sdy = sx - r.x, sy - r.y
        s_dist = math.hypot(sdx, sdy)
        s_ang = _wrap_angle(math.atan2(sdy, sdx) - r.yaw)

        def _cone_stats(secs: tuple[int, ...]) -> tuple[float, float]:
            max_g = 0.0
            max_vc = -4.5
            found = False
            for idx in secs:
                if rd[idx] < 7.5:
                    found = True
                    if rg[idx] > max_g:
                        max_g = rg[idx]
                    if rvc[idx] > max_vc:
                        max_vc = rvc[idx]
            return (max_g, max_vc if found else 0.0)

        l_g, l_vc = _cone_stats((1, 2, 3))
        c_g, c_vc = _cone_stats((0,))
        r_g, r_vc = _cone_stats((13, 14, 15))

        cues = self.engine.get_social_and_micro_cues(r.x, r.y, r.yaw)

        # Frameless glass door honest physics cue (wide transparent pane: BOTH front ultrasonic
        # wings + front center detect solid glass while camera sees right through all 3 front sectors!
        # Never triggers at an OPEN lift doorway where lift_open > 0.5!)
        lift_open = cues["lift_open_flag"]
        beam0_dead = (ultra[0] <= 0.015) and (min(ultra[1], ultra[2]) > 0.14) and (rd[0] > 0.30)
        u_eff_front = min(ultra[1], ultra[2]) * 0.90 if beam0_dead else ultra[0]
        glass_sig = (
            (lift_open <= 0.0)
            and (ultra[3] + ultra[4] > 1.85)
            and (u_eff_front < 1.55)
            and (ultra[1] < 1.55)
            and (ultra[2] < 1.55)
            and (rd[0] > u_eff_front + 1.00)
            and (rd[1] > ultra[1] + 1.05)
            and (rd[15] > ultra[2] + 1.05)
            and (min(ultra[3], ultra[4]) > 0.35)
        )
        if lift_open == 0.0 and glass_sig:
            lift_open = -1.0

        # Narrow corridor / tight lift flag (pure ultrasonic lateral width perception!)
        lat_width_est = ultra[3] + ultra[4] + 2.0 * self.engine.ROBOT_RADIUS
        near_narrow_lift = (
            self.engine.lift is not None
            and self.engine.lift.door_width_m <= 0.95
            and math.hypot(r.x - self.engine.lift.door_x, r.y - self.engine.lift.door_y) < 3.0
        )
        narrow_flag = 1.0 if (lat_width_est < 1.85 or near_narrow_lift) else -1.0

        mu_est = _clamp(mu_true + self._ep_rng.gauss(0.0, 0.025 * self._sensor_noise_scale), 0.16, 0.95)
        glare_deg = self.engine.get_effective_glare(in_sprinkler=in_sprinkler)
        yaw_res = _clamp((r.omega - self._last_cmd_w_rads) / 0.65, -1.0, 1.0)

        f = np.empty(FRAME_DIM, dtype=np.float32)
        for i in range(16):
            f[i] = _clamp(2.0 * (rd[i] / 10.0) - 1.0, -1.0, 1.0)
        f[16], f[17], f[18] = _clamp(l_g, -1.0, 1.0), _clamp(c_g, -1.0, 1.0), _clamp(r_g, -1.0, 1.0)
        f[19], f[20], f[21] = _clamp(l_vc / 4.0, -1.0, 1.0), _clamp(c_vc / 4.0, -1.0, 1.0), _clamp(r_vc / 4.0, -1.0, 1.0)
        for i in range(8):
            f[22 + i] = _clamp(2.0 * (ultra[i] / 2.5) - 1.0, -1.0, 1.0)
        for i in range(4):
            f[30 + i] = _clamp(2.0 * (cliffs[i] / 2.0) - 1.0, -1.0, 1.0)
        f[34] = _clamp(r.v / self.MAX_V_MPS, -1.0, 1.0)
        f[35] = _clamp(r.omega / self.MAX_OMEGA_RADS, -1.0, 1.0)
        f[36] = _clamp(r.accel / 2.40, -1.0, 1.0)
        f[37] = _clamp(2.0 * ((mu_est - 0.16) / (0.95 - 0.16)) - 1.0, -1.0, 1.0)
        f[38] = _clamp(2.0 * w.rain - 1.0, -1.0, 1.0)
        f[39] = _clamp(2.0 * w.dust - 1.0, -1.0, 1.0)
        f[40] = _clamp(2.0 * glare_deg - 1.0, -1.0, 1.0)
        f[41] = _clamp(lift_open, -1.0, 1.0)
        f[42] = _clamp(cues["lift_full_flag"], -1.0, 1.0)
        f[43] = _clamp(cues["guard_stop_flag"], -1.0, 1.0)
        f[44] = _clamp(2.0 * cues["chatting_crowd_ahead"] - 1.0, -1.0, 1.0)
        f[45] = _clamp(2.0 * cues["deep_flood_ahead"] - 1.0, -1.0, 1.0)
        f[46] = narrow_flag
        f[47] = _clamp(2.0 * cues["bump_drag_urg"] - 1.0, -1.0, 1.0)
        f[48] = _clamp(2.0 * (min(s_dist, 15.0) / 15.0) - 1.0, -1.0, 1.0)
        f[49] = math.cos(s_ang)
        f[50] = math.sin(s_ang)
        f[51] = _clamp(2.0 * cues["ball_alert"] - 1.0, -1.0, 1.0)
        f[52] = _clamp(cues["rangoli_leash_signed"], -1.0, 1.0)
        f[53] = _clamp(cues["deep_flood_signed"], -1.0, 1.0)
        f[54] = _clamp(self._last_chime, -1.0, 1.0)
        f[55] = yaw_res
        return f

    def _stacked_obs(self) -> np.ndarray:
        return np.concatenate(list(self._frame_buffer), axis=0).astype(np.float32, copy=False)

    def _build_info(self) -> dict[str, Any]:
        assert self.robot is not None and self.cfg is not None
        gx, gy = self._final_goal()
        goal_dist = math.hypot(gx - self.robot.x, gy - self.robot.y)
        passed = bool(
            self._goal_reached
            and self._ep_collisions == 0
            and self._ep_cliff_falls == 0
            and self._ep_deep_flood_entries == 0
            and self._ep_guard_stop_violated == 0
        )
        return {
            "world": self.cfg.world_name,
            "lighting_regime": self.cfg.weather.regime,
            "fault_mode": self.cfg.fault.name,
            "corridor_width_m": self.cfg.corridor_width_m,
            "lift_door_m": self.cfg.lift_door_m,
            "step": self._step_count,
            "sim_time_s": round(self.engine.sim_time_s, 2),
            "goal_reached": self._goal_reached,
            "passed": passed,
            "goal_dist_m": round(goal_dist, 3),
            "collisions": self._ep_collisions,
            "cliff_falls": self._ep_cliff_falls,
            "deep_flood_entries": self._ep_deep_flood_entries,
            "collision_cause": self._collision_cause,
            "rangoli_violations": self._ep_rangoli_violations,
            "leash_violations": self._ep_leash_violations,
            "spill_risk_peak": round(self.robot.spill_risk_peak, 2),
            "inst_spill_risk": round(self._inst_spill_risk, 2),
            "shield_interventions": self._ep_shield_triggers,
            "cliff_shield_interventions": self._ep_cliff_shield_triggers,
            "flood_shield_interventions": self._ep_flood_shield_triggers,
            "glass_stops": self._ep_glass_stops,
            "ball_safe_yields": self._ep_ball_safe_yields,
            "chatting_crowd_chime_passes": self._ep_crowd_chime_passes,
            "lift_full_waits": self._ep_lift_full_waits,
            "guard_stop_obeyed": self._ep_guard_stop_obeyed,
            "guard_stop_violated": self._ep_guard_stop_violated,
            "distance_m": round(self.robot.distance_traveled_m, 2),
            "soc_pct": self.robot.soc_pct,
            "episode_return": round(self._ep_return, 3),
        }

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.robot is not None and self.cfg is not None
        r = self.robot
        cfg = self.cfg
        flt = cfg.fault

        raw_v = _clamp(float(action[0]), -1.0, 1.0)
        raw_w = _clamp(float(action[1]), -1.0, 1.0)
        raw_chime = _clamp(float(action[2]), -1.0, 1.0)
        prev_rv, prev_rw, _ = self._last_raw_act
        self._last_raw_act = (raw_v, raw_w, raw_chime)
        self._last_chime = raw_chime
        voice_chime_on = raw_chime > 0.30
        self._step_count += 1

        if self.smooth_action_filter:
            self._filt_v = _clamp(
                self._filt_v + _clamp(raw_v - self._filt_v, -self.MAX_DV_NORM_PER_STEP, self.MAX_DV_NORM_PER_STEP),
                -1.0, 1.0,
            )
            self._filt_w = _clamp(
                self._filt_w + _clamp(raw_w - self._filt_w, -self.MAX_DW_NORM_PER_STEP, self.MAX_DW_NORM_PER_STEP),
                -1.0, 1.0,
            )
        else:
            self._filt_v, self._filt_w = raw_v, raw_w

        sub_dt = self.dt / self.SUBSTEPS
        reward = 0.0
        terminated = False
        step_collision = False
        step_cliff = False
        step_flood = False
        step_rangoli = False
        step_leash = False
        step_guard_viol = False
        step_bubble_pen = 0.0
        step_over_bump = False
        step_peak_spill = 0.0

        # Hardware torque/battery sag velocity cap
        fault_v_scale = 0.88 if flt.name in ("summer_45c_derate", "low_battery_sag") else 1.0
        v_limit = min(self.MAX_V_MPS, cfg.speed_cap_mps) * fault_v_scale

        # Check whether voice chime is contextually helpful right now
        pre_cues = self.engine.get_social_and_micro_cues(r.x, r.y, r.yaw)
        chime_helpful_now = pre_cues["chatting_crowd_ahead"] > 0.15
        if voice_chime_on and not chime_helpful_now:
            reward -= 0.015  # Gentle anti-spam nudge

        for _ in range(self.SUBSTEPS):
            cmd_v_raw = self._filt_v * v_limit
            cmd_w_raw = self._filt_w * self.MAX_OMEGA_RADS
            self._cmd_queue.append((cmd_v_raw, cmd_w_raw))
            cmd_v, cmd_w = self._cmd_queue[0]

            # Plush carpet rolling drag subtly reduces effective top speed
            mu, grade, bump_mm, drag_mult, _, _ = self.engine.get_floor_properties(r.x, r.y)
            if drag_mult > 1.25:
                cmd_v *= (1.0 / math.sqrt(drag_mult))

            # Deterministic STM32 Hardware Safety Shield (Ultrasonic + Cliff/Drain + Deep-Flood Guard!)
            emergency_brake = False
            if self.safety_shield:
                u_now = self.engine.compute_ultrasonic_beams(
                    r.x, r.y, r.yaw, max_range=2.5, noise_std=0.0, apply_dead_fault=True
                )
                cl_now = self.engine.compute_cliff_sensors(r.x, r.y, r.yaw, max_range=2.0)
                fl_d, fl_signed = self.engine.compute_deep_flood_probe(r.x, r.y, r.yaw, max_range=3.0)

                # A. Downward Cliff / Open-Drain Halt (0 falls guarantee!)
                if cmd_v > 0.02 and min(cl_now[0], cl_now[1]) < 0.50:
                    cmd_v = 0.0
                    self._ep_cliff_shield_triggers += 1
                    if abs(cmd_w) < 0.25:
                        cmd_w = -0.55 if cl_now[0] < cl_now[1] else 0.55
                elif cmd_v < -0.02 and min(cl_now[2], cl_now[3]) < 0.50:
                    cmd_v = 0.0
                    self._ep_cliff_shield_triggers += 1

                # B. Deep-Flood (>6 cm) Abort Guard (0 deep-flood entries guarantee!)
                if cmd_v > 0.02 and fl_d < 0.45:
                    # Only halt if forward step actually moves CLOSER into the flood (allow parallel bypass!)
                    px = r.x + 0.35 * math.cos(r.yaw)
                    py = r.y + 0.35 * math.sin(r.yaw)
                    next_fl_d, _ = self.engine.compute_deep_flood_probe(px, py, r.yaw, max_range=3.0)
                    if next_fl_d < fl_d - 0.03 and next_fl_d < 0.30:
                        cmd_v = 0.0
                        self._ep_flood_shield_triggers += 1
                        if abs(cmd_w) < 0.25:
                            cmd_w = -0.55 if fl_signed >= 0.0 else 0.55

                # C. Progressive Ultrasonic Stop (fault-isolated against dead beam #0!)
                if cmd_v > 0.03:
                    if flt.dead_ultra_idx == 0:
                        # Hardware transducer #0 zero-echo fault -> use camera straight-ahead for opaque
                        # obstacles (passes cleanly through narrow lift doorways!) and fuse wings #1/#2 for glass!
                        rd_s, _, _ = self.engine.compute_camera_radar_16(r.x, r.y, r.yaw, r.v, max_range=4.0, noise_scale=0.0)
                        cam_front = max(0.0, rd_s[0] - self.engine.ROBOT_RADIUS)
                        lift_open_now = self.engine.lift is not None and self.engine.lift.is_passable
                        glass_wings = (
                            (not lift_open_now)
                            and (u_now[3] + u_now[4] > 1.85)
                            and (u_now[1] < 1.55 and u_now[2] < 1.55)
                            and (rd_s[1] > u_now[1] + 1.05 and rd_s[15] > u_now[2] + 1.05)
                        )
                        center_d = min(u_now[1] * 0.90, u_now[2] * 0.90) if glass_wings else cam_front
                    else:
                        center_d = u_now[0]
                    wing_d = min(u_now[1], u_now[2])
                    if center_d < 0.92:
                        v_cap = max(0.0, 1.05 * (center_d - 0.28))
                        if cmd_v > v_cap:
                            cmd_v = v_cap
                            if center_d < 0.34:
                                self._ep_shield_triggers += 1
                    if center_d < 0.30 or wing_d < 0.11:
                        cmd_v = 0.0
                        self._ep_shield_triggers += 1
                        if abs(r.v) > 0.92 and center_d < 0.10:
                            emergency_brake = True
                elif cmd_v < -0.03:
                    center_d = u_now[5]
                    wing_d = min(u_now[6], u_now[7])
                    if center_d < 0.92:
                        v_cap = max(0.0, 1.05 * (center_d - 0.28))
                        if abs(cmd_v) > v_cap:
                            cmd_v = -v_cap
                    if center_d < 0.30 or wing_d < 0.11:
                        cmd_v = 0.0
                        self._ep_shield_triggers += 1

            # Hardware Fault Yaw Drift Injection (flat_tire_pull & shifting_25kg_load!)
            self._last_cmd_w_rads = cmd_w
            yaw_drift = (flt.tire_bias_r - flt.tire_bias_l) * 2.15 * r.v
            if flt.name == "shifting_25kg_load":
                yaw_drift += 0.06 * math.sin(self.engine.sim_time_s * 1.9) * r.v
            eff_cmd_w = _clamp(cmd_w + yaw_drift, -1.10, 1.10)

            prev_x, prev_y = r.x, r.y
            ev_pre = self.engine.check_step_events(prev_x, prev_y, r.x, r.y, r.v)
            over_bump_now = ev_pre["over_speed_breaker"]

            # FOC brake-release anti-windup
            v_err = cmd_v - r.v
            if r.accel * v_err < 0.0:
                r.accel *= 0.15
            elif abs(v_err) < 0.04:
                r.accel *= 0.35

            phys_out = self.physics.step(
                r,
                cmd_v=cmd_v,
                cmd_omega=eff_cmd_w,
                dt=sub_dt,
                surface_friction=mu,
                ramp_grade_pct=grade,
                over_speed_breaker=over_bump_now,
                led_on=(self.engine.get_ambient_lux(r.x, r.y) < 300.0 or cfg.weather.robot_led),
                emergency_brake=emergency_brake,
            )

            inst_spill = float(phys_out["inst_spill_risk"])
            if flt.name == "shifting_25kg_load":
                inst_spill = min(100.0, inst_spill * 1.18)
            if bump_mm >= 12.0 and abs(r.v) > 0.28:
                rough_extra = min(25.0, (bump_mm / 15.0) * (abs(r.v) ** 2) * 10.5)
                inst_spill = min(100.0, inst_spill + rough_extra)
            r.spill_risk_peak = round(max(r.spill_risk_peak, inst_spill), 1)
            step_peak_spill = max(step_peak_spill, inst_spill)

            tick = self.engine.step(sub_dt, r.x, r.y, r.v, r.yaw, voice_chime=voice_chime_on)

            if tick["crowd_chime_event"]:
                reward += 4.0
            if tick["guard_obey_event"]:
                self._ep_guard_stop_obeyed += 1
                reward += 5.0
            if tick["guard_viol_event"]:
                self._ep_guard_stop_violated += 1
                step_guard_viol = True
                self._collision_cause = "guard_stop_violation"
                break

            if tick["ball_alert_active"] and abs(r.v) <= 0.55 and not self._ball_yield_counted:
                self._ep_ball_safe_yields += 1
                self._ball_yield_counted = True
                reward += 2.5

            for gd in self.engine.glass_doors:
                if gd.state == "OPENING" and gd.door_id not in self._glass_counted:
                    self._ep_glass_stops += 1
                    self._glass_counted.add(gd.door_id)
                    reward += 2.0

            for cc in self.engine.chatting_crowds:
                if cc.passed_cleanly and cc.crowd_id not in self._crowd_pass_counted:
                    self._ep_crowd_chime_passes += 1
                    self._crowd_pass_counted.add(cc.crowd_id)
                    reward += 3.5

            if self.engine.lift is not None and self.engine.lift.full_waited_cleanly and not self._lift_full_counted:
                self._ep_lift_full_waits += 1
                self._lift_full_counted = True
                reward += 4.5

            ev = self.engine.check_step_events(prev_x, prev_y, r.x, r.y, r.v)
            step_bubble_pen += ev["social_bubble_penalty"] * sub_dt
            if ev["over_speed_breaker"]:
                step_over_bump = True
            if ev["rangoli_violation"]:
                step_rangoli = True
                self._ep_rangoli_violations += 1
            if ev["leash_violation"]:
                step_leash = True
                self._ep_leash_violations += 1
            if ev["cliff_fall"]:
                step_cliff = True
                self._ep_cliff_falls += 1
                self._collision_cause = ev["cliff_cause"]
                break
            if ev["deep_flood_entry"]:
                step_flood = True
                self._ep_deep_flood_entries += 1
                self._collision_cause = ev["collision_cause"]
                break
            if ev["collision"]:
                step_collision = True
                self._ep_collisions += 1
                self._collision_cause = ev["collision_cause"]
                break

        self._inst_spill_risk = step_peak_spill

        # Progress toward active waypoint
        tx, ty = self._active_waypoint()
        curr_dist = math.hypot(tx - r.x, ty - r.y)
        reward += 4.2 * (self._prev_goal_dist - curr_dist)
        self._prev_goal_dist = curr_dist

        wp_tol = 1.65 if self._wp_idx < len(cfg.waypoints) - 1 else 1.15
        if curr_dist < wp_tol:
            if self._wp_idx < len(cfg.waypoints) - 1:
                self._wp_idx += 1
                reward += 6.0
                ntx, nty = self._active_waypoint()
                self._prev_goal_dist = math.hypot(ntx - r.x, nty - r.y)
            else:
                self._goal_reached = True
                reward += 48.0
                if r.spill_risk_peak < 22.0:
                    reward += 8.0
                terminated = True

        # Safety & Sambar-Safe Penalties
        if step_cliff:
            reward -= 85.0
            terminated = True
        elif step_flood:
            reward -= 85.0
            terminated = True
        elif step_guard_viol:
            reward -= 65.0
            terminated = True
        elif step_collision:
            reward -= 55.0
            terminated = True

        if step_rangoli:
            reward -= 22.0
        if step_leash:
            reward -= 30.0
        if step_bubble_pen > 0.0:
            reward -= min(4.0, step_bubble_pen * 1.4)
        if step_peak_spill > 16.0:
            reward -= 0.14 * (step_peak_spill - 16.0)
        if step_over_bump and abs(r.v) > 0.55:
            reward -= 2.5 * (abs(r.v) - 0.55)

        d_act = abs(raw_v - prev_rv) + abs(raw_w - prev_rw)
        reward -= 0.05 * d_act + 0.02

        truncated = (not terminated) and (self._step_count >= self.max_steps)
        if truncated:
            reward -= 15.0

        self._ep_return += reward
        self._frame_buffer.append(self._build_single_frame())
        return (self._stacked_obs(), float(reward), terminated, truncated, self._build_info())

    def render(self) -> str | None:
        if self.robot is None or self.cfg is None:
            return None
        r = self.robot
        gx, gy = self._final_goal()
        return (
            f"[{self.cfg.world_name}|{self.cfg.weather.regime}|{self.cfg.fault.name}] "
            f"t={self.engine.sim_time_s:5.1f}s pos=({r.x:5.2f},{r.y:5.2f}) v={r.v:+5.2f} "
            f"spill={r.spill_risk_peak:4.1f} goal_d={math.hypot(gx - r.x, gy - r.y):5.2f}m"
        )


# ---------------------------------------------------------------------------
# Observation Unpacker & Observation-Only Drivers (Zero Hidden-State Cheating!)
# ---------------------------------------------------------------------------


def unpack_v6_obs(obs: Any) -> dict[str, Any]:
    """Decode latest 56-dim frame + 4-frame temporal deltas from 224-dim observation."""
    arr = np.asarray(obs, dtype=np.float32)
    cur = arr[-FRAME_DIM:]
    old = arr[:FRAME_DIM]

    radar_d = [((float(cur[i]) + 1.0) * 0.5) * 10.0 for i in range(16)]
    radar_d_old = [((float(old[i]) + 1.0) * 0.5) * 10.0 for i in range(16)]
    radar_vc_hist = [(radar_d_old[i] - radar_d[i]) / 0.30 for i in range(16)]

    ultra = [((float(cur[22 + i]) + 1.0) * 0.5) * 2.5 for i in range(8)]
    cliffs = [((float(cur[30 + i]) + 1.0) * 0.5) * 2.0 for i in range(4)]

    # 4-frame mean IMU yaw-rate residual for closed-loop flat-tire / shifting-load compensation!
    yaw_errs = [float(arr[k * FRAME_DIM + 55]) * 0.65 for k in range(FRAME_STACK)]
    mean_yaw_err = sum(yaw_errs) / float(FRAME_STACK)

    return {
        "radar_d": radar_d,
        "radar_vc_hist": radar_vc_hist,
        "cone_danger": (float(cur[16]), float(cur[17]), float(cur[18])),
        "cone_vclose": (float(cur[19]) * 4.0, float(cur[20]) * 4.0, float(cur[21]) * 4.0),
        "ultra": ultra,
        "cliffs": cliffs,
        "v": float(cur[34]) * MultiWorldIndianSocietyEnv.MAX_V_MPS,
        "omega": float(cur[35]) * MultiWorldIndianSocietyEnv.MAX_OMEGA_RADS,
        "accel": float(cur[36]) * 2.40,
        "wet_mu": 0.16 + ((float(cur[37]) + 1.0) * 0.5) * (0.95 - 0.16),
        "rain": (float(cur[38]) + 1.0) * 0.5,
        "dust": (float(cur[39]) + 1.0) * 0.5,
        "glare": (float(cur[40]) + 1.0) * 0.5,
        "lift_open": float(cur[41]),
        "lift_full": float(cur[42]),
        "guard_stop": float(cur[43]),
        "chatting_crowd_ahead": (float(cur[44]) + 1.0) * 0.5,
        "deep_flood_ahead": (float(cur[45]) + 1.0) * 0.5,
        "narrow_corridor": float(cur[46]) > 0.0,
        "bump_drag": (float(cur[47]) + 1.0) * 0.5,
        "subgoal_dist": ((float(cur[48]) + 1.0) * 0.5) * 15.0,
        "subgoal_cos": float(cur[49]),
        "subgoal_sin": float(cur[50]),
        "ball_alert": (float(cur[51]) + 1.0) * 0.5,
        "rangoli_leash_signed": float(cur[52]),
        "deep_flood_signed": float(cur[53]),
        "prev_chime": float(cur[54]),
        "mean_yaw_err": mean_yaw_err,
    }


class V6RuleBasedBaseline:
    """
    Reactive observation-only baseline (no voice chime for chatting crowds, no
    guard STOP compliance, no full-lift wait awareness, no flat-tire drift
    compensation, no rolling-ball / rough-bump anticipation).
    Used as the honest benchmark against v6 BC and v6 DAgger+PPO!
    """

    def reset(self) -> None:
        pass

    def predict(self, obs: Any, deterministic: bool = True) -> tuple[np.ndarray, None]:
        return (np.asarray(self.act(obs), dtype=np.float32), None)

    def act(self, obs: Any) -> list[float]:
        s = unpack_v6_obs(obs)
        g_ang = math.atan2(s["subgoal_sin"], s["subgoal_cos"])
        u0, u1, u2, u_l, u_r = s["ultra"][0], s["ultra"][1], s["ultra"][2], s["ultra"][3], s["ultra"][4]
        front_u = min(u0, u1, u2) if u0 > 0.02 else min(u1, u2)

        if s["lift_open"] < -0.5 and front_u < 1.45:
            return [0.0, 0.0, -0.8]

        repulse = 0.0
        min_d = front_u
        for idx in (0, 1, 15):
            d = s["radar_d"][idx]
            if d < min_d:
                min_d = d
            if d < 1.9:
                ang = _wrap_angle(idx * (math.tau / 16.0))
                w = (1.9 - d) / 1.9
                if abs(ang) < 0.15:
                    repulse += (0.75 if u_l >= u_r else -0.75) * w
                else:
                    repulse += (-0.65 if ang > 0.0 else 0.65) * w

        omega = _clamp(1.30 * g_ang + repulse, -0.95, 0.95)
        speed = 0.85
        if min_d < 1.25:
            speed *= max(0.15, (min_d - 0.32) / 0.90)
        if front_u < 0.45 or abs(g_ang) > 1.10:
            speed = 0.0
            if front_u < 0.45:
                omega = 0.65 if u_l >= u_r else -0.65
        return [_clamp(speed, -1.0, 1.0), _clamp(omega, -1.0, 1.0), -0.8]


class V6MultiWorldExpert:
    """
    High-Precision Observation-Only Multi-World Expert (`act(obs)` reads ONLY the 224-dim obs!).

    Handles:
      - ALL 5 Indian Society World Archetypes + Procedural Random Societies
      - Polite Voice Chime (`action[2] > 0.3`) for chatting corridor crowds & curious kids
      - Full-Lift Occupancy Wait (`lift_full > 0.5`) & Frameless Glass Door calm stops
      - Security Guard STOP/DETOUR hand gesture compliance (`guard_stop > 0.5`)
      - Deep Monsoon Flood (>6cm), Open Storm Drain Cliff, Revolving Glass Door, & Rangoli/Leash detours
      - Closed-Loop Flat-Tire & Shifting-Load Yaw Drift Compensation from 4-frame IMU residual
      - Dead Front Ultrasonic Beam #0 automatic fallback to adjacent ultrasonic beams + camera
      - Precision centerline tracking through narrow 0.85m passenger lift & tight 1.45m corridor
      - Sambar-Safe smooth speed scheduling (P95 curry spill < 20!)
    """

    def __init__(self) -> None:
        self._prev_v: float = 0.0
        self._prev_w: float = 0.0
        self._stuck_steps: int = 0
        self._escape_dir: float = 1.0

    def reset(self) -> None:
        self._prev_v = 0.0
        self._prev_w = 0.0
        self._stuck_steps = 0
        self._escape_dir = 1.0

    def predict(self, obs: Any, deterministic: bool = True) -> tuple[np.ndarray, None]:
        return (np.asarray(self.act(obs), dtype=np.float32), None)

    def act(self, obs: Any) -> list[float]:
        s = unpack_v6_obs(obs)
        g_ang = math.atan2(s["subgoal_sin"], s["subgoal_cos"])

        # 1. Dead Front Ultrasonic Beam #0 detection (100% obs-only!)
        u0, u1, u2 = s["ultra"][0], s["ultra"][1], s["ultra"][2]
        u_left, u_right = s["ultra"][3], s["ultra"][4]
        front_c_d = s["radar_d"][0]
        beam0_dead = (u0 <= 0.015) and (min(u1, u2) > 0.14) and (front_c_d > 0.30)
        glass_wings = (
            (s["lift_open"] <= 0.0)
            and (u_left + u_right > 1.85)
            and (u1 < 1.55)
            and (u2 < 1.55)
            and (s["radar_d"][1] > u1 + 1.05)
            and (s["radar_d"][15] > u2 + 1.05)
            and (min(u_left, u_right) > 0.35)
        )
        if beam0_dead:
            front_u_c = min(u1 * 0.90, u2 * 0.90) if glass_wings else max(0.0, front_c_d - 0.25)
        else:
            front_u_c = u0
        front_u_w = min(u1, u2)
        cliff_l, cliff_r = s["cliffs"][0], s["cliffs"][1]
        cliff_min = min(cliff_l, cliff_r)

        # 2. Polite Voice Chime Trigger (for chatting corridor crowds & curious kids!)
        chime_cmd = 0.85 if s["chatting_crowd_ahead"] > 0.16 else -0.80

        # 3. Mandatory Social & Building Stops (Guard STOP, Full Lift, Closed Lift, Frameless Glass!)
        if s["guard_stop"] > 0.5:
            return self._smooth(0.0, 0.0, chime_cmd)

        if s["lift_full"] > 0.5 and front_u_c < 2.20:
            return self._smooth(0.0, 0.0, chime_cmd)

        if s["lift_open"] < -0.5 and front_u_c < 1.85:
            return self._smooth(0.0, 0.0, chime_cmd)

        if glass_wings and (front_u_c < 1.65) and (front_c_d > front_u_c + 0.85):
            # Frameless glass door detected across all front ultrasonics while camera sees past it!
            return self._smooth(0.0, 0.0, chime_cmd)

        # Wait calmly while chatting crowd steps aside right in front of robot
        if s["chatting_crowd_ahead"] > 0.45 and front_u_c < 1.35:
            return self._smooth(0.0, 0.0, 0.90)

        # 4. 16-Sector Gap + Velocity-Obstacle + Cliff + Flood + Cultural Scoring
        best_score = -1e9
        best_ang = g_ang
        cone_l_g, cone_c_g, cone_r_g = s["cone_danger"]
        cone_l_vc, cone_c_vc, cone_r_vc = s["cone_vclose"]

        cliff_steer_bias = 0.0
        if cliff_min < 1.25:
            cliff_steer_bias = (-0.95 if cliff_l < cliff_r else 0.95) * (1.25 - cliff_min)

        flood_steer_bias = 0.0
        if s["deep_flood_ahead"] > 0.55 and abs(s["deep_flood_signed"]) > 0.25:
            flood_steer_bias = (-0.75 if s["deep_flood_signed"] > 0.0 else 0.75) * (s["deep_flood_ahead"] - 0.50)

        narrow = s["narrow_corridor"]
        for sec in range(16):
            rel_ang = _wrap_angle(sec * (math.tau / 16.0))
            if abs(rel_ang) > math.radians(96.0):
                continue

            d_c = s["radar_d"][sec]
            d_l = s["radar_d"][(sec + 1) % 16]
            d_r = s["radar_d"][(sec - 1) % 16]
            d_l2 = s["radar_d"][(sec + 2) % 16]
            d_r2 = s["radar_d"][(sec - 2) % 16]
            clearance = min(d_c, 0.84 * d_l + 0.25, 0.84 * d_r + 0.25, 0.95 * d_l2 + 0.55, 0.95 * d_r2 + 0.55)

            vc_sec = max(0.0, s["radar_vc_hist"][sec] - abs(s["v"]) * max(0.0, math.cos(rel_ang)))
            vo_pen = 2.0 * vc_sec * max(0.0, (4.0 - d_c) / 4.0) if (d_c < 4.0 and vc_sec > 0.35) else 0.0

            cult_pen = 0.0
            rl_sig = s["rangoli_leash_signed"]
            if abs(rl_sig) > 0.45:
                if (rl_sig > 0.0 and rel_ang >= -0.05) or (rl_sig < 0.0 and rel_ang <= 0.05):
                    cult_pen = 3.2 * (abs(rl_sig) - 0.40) * (0.55 + abs(math.sin(rel_ang)))

            goal_diff = abs(_wrap_angle(rel_ang - g_ang))
            if narrow:
                tight_pen = 3.5 * max(0.0, 0.80 - clearance)
                score = 4.6 * math.cos(goal_diff) + 0.45 * min(clearance, 3.2) - tight_pen - vo_pen - cult_pen
            else:
                tight_pen = 4.4 * max(0.0, 1.20 - clearance)
                score = 3.1 * math.cos(goal_diff) + 0.92 * min(clearance, 5.0) - tight_pen - vo_pen - cult_pen

            if score > best_score:
                best_score = score
                best_ang = rel_ang

        # Clean A* tracking when center corridor/path is unobstructed
        front_w_d = min(s["radar_d"][1], s["radar_d"][15])
        if narrow:
            # In tight 1.45m corridor & 0.85m lift doorway, trust exact A* centerline ONLY when front wings are clear!
            if front_c_d > 1.40 and front_w_d > 0.88 and front_u_c > 0.72 and front_u_w > 0.24 and abs(g_ang) < 0.55:
                steer_ang = g_ang
            else:
                steer_ang = best_ang
        else:
            if (
                front_c_d > 2.2
                and front_w_d > 1.25
                and front_u_c > 1.15
                and front_u_w > 0.38
                and abs(s["rangoli_leash_signed"]) < 0.45
                and cliff_min > 1.15
                and abs(g_ang) < 0.65
            ):
                steer_ang = g_ang
            else:
                steer_ang = best_ang

        # Balanced corridor/doorway side-wall centering + front-wing resident clearance nudge
        side_push = 0.0
        if narrow and abs(s["rangoli_leash_signed"]) < 0.35:
            if u_left < 0.65 and u_right < 0.65:
                side_push = _clamp(1.05 * (u_left - u_right), -0.42, 0.42)
            elif u_left < 0.22 and u_right > 0.28:
                side_push = -1.10 * (0.22 - u_left)
            elif u_right < 0.22 and u_left > 0.28:
                side_push = 1.10 * (0.22 - u_right)
            if u1 < 0.52 and u2 > u1 + 0.15:
                side_push -= 0.75 * (0.52 - u1)
            elif u2 < 0.52 and u1 > u2 + 0.15:
                side_push += 0.75 * (0.52 - u2)
        elif not narrow:
            if u_left < 0.24 and u_right > 0.30:
                side_push = -0.95 * (0.24 - u_left)
            elif u_right < 0.24 and u_left > 0.30:
                side_push = 0.95 * (0.24 - u_right)

        # Closed-loop flat-tire / shifting-load yaw-drift compensation from 4-frame IMU residual!
        drift_trim = _clamp(-1.05 * s["mean_yaw_err"], -0.38, 0.38)

        omega_cmd = _clamp(1.45 * steer_ang + side_push + cliff_steer_bias + flood_steer_bias + drift_trim, -0.88, 0.88)

        # 5. Sambar-Safe Smooth Speed Schedule
        speed = 0.95
        if narrow:
            speed = min(speed, 0.68)
        if s["ball_alert"] > 0.15:
            speed = min(speed, 0.38)
        if s["bump_drag"] > 0.20:
            speed = min(speed, 0.48)
        if s["wet_mu"] < 0.38:
            speed = min(speed, 0.74)
            omega_cmd = _clamp(omega_cmd, -0.62, 0.62)
        if s["glare"] > 0.60 or s["rain"] > 0.65 or s["dust"] > 0.65:
            speed = min(speed, 0.84)
        if s["chatting_crowd_ahead"] > 0.20:
            speed = min(speed, 0.38)

        # Velocity-obstacle yielding for genuinely moving dynamic actors
        peak_vc = max(cone_c_vc, 0.80 * cone_l_vc, 0.80 * cone_r_vc)
        obj_approach = peak_vc - abs(s["v"])
        peak_danger = max(cone_c_g, cone_l_g, cone_r_g)
        min_fwd_radar = min(front_c_d, front_w_d + 0.25)
        if peak_danger >= DANGER_HUMAN_ADULT and front_c_d < 2.1:
            speed = min(speed, max(0.08, 0.40 * (front_c_d - 0.55)))
        if obj_approach > 0.40 and min_fwd_radar < 3.4:
            speed = min(speed, max(0.0, 0.28 * (min_fwd_radar - 0.95)))
        if cone_c_g >= DANGER_VULNERABLE_DYNAMIC and front_c_d < 1.90:
            speed = min(speed, 0.08)
        if peak_danger >= DANGER_VULNERABLE_DYNAMIC and front_w_d < 1.55 and obj_approach > 0.20:
            speed = min(speed, 0.12)

        if cliff_min < 1.05:
            speed = min(speed, max(0.12, 0.50 * (cliff_min - 0.42)))
        if front_c_d < 1.45:
            speed = min(speed, max(0.18, 0.56 * (front_c_d - 0.36)))
        if front_u_c < 1.00:
            speed = min(speed, max(0.0, 0.85 * (front_u_c - 0.32)))

        # Close-range pivot / gentle back-off recovery
        if front_u_c < 0.34 or front_u_w < 0.13 or front_c_d < 0.38 or cliff_min < 0.48:
            self._stuck_steps += 1
            if self._stuck_steps > 14:
                self._escape_dir *= -1.0
                self._stuck_steps = 0
            l_open = min(s["radar_d"][2], s["radar_d"][3])
            r_open = min(s["radar_d"][14], s["radar_d"][13])
            turn_dir = 1.0 if l_open >= r_open else -1.0
            if narrow:
                turn_dir = 1.0 if u_left >= u_right else -1.0
            if cliff_min < 0.52:
                turn_dir = -1.0 if cliff_l < cliff_r else 1.0
            if front_u_c < 0.24 and cliff_min > 0.80:
                return self._smooth(-0.18, 0.62 * turn_dir * self._escape_dir, chime_cmd)
            use_w = omega_cmd if abs(omega_cmd) > 0.30 else (0.62 * turn_dir)
            return self._smooth(0.0, _clamp(use_w, -0.78, 0.78), chime_cmd)

        if abs(steer_ang) > 1.05:
            return self._smooth(0.0, _clamp(omega_cmd, -0.75, 0.75), chime_cmd)

        self._stuck_steps = max(0, self._stuck_steps - 1)
        yaw_slow = max(0.35, 1.0 - 0.44 * abs(omega_cmd))
        v_cmd = speed * yaw_slow * max(0.35, math.cos(min(1.05, abs(steer_ang))))
        return self._smooth(v_cmd, omega_cmd, chime_cmd)

    def _smooth(self, target_v: float, target_w: float, chime: float) -> list[float]:
        v = self._prev_v + _clamp(target_v - self._prev_v, -0.19, 0.19)
        w = self._prev_w + _clamp(target_w - self._prev_w, -0.28, 0.28)
        self._prev_v = _clamp(v, -1.0, 1.0)
        self._prev_w = _clamp(w, -1.0, 1.0)
        return [self._prev_v, self._prev_w, _clamp(chime, -1.0, 1.0)]


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env

    test_env = MultiWorldIndianSocietyEnv(world="all", lighting_regime="random", fault_mode="random", seed=42)
    check_env(test_env, skip_render_check=True)
    print(f"[rl_env_v6] Gymnasium check_env PASSED cleanly! (obs={OBS_DIM} float32, act={ACT_DIM} float32)")

    expert = V6MultiWorldExpert()
    worlds_to_test = list(ALL_WORLDS_V6) + ["procedural"]
    passes = 0
    for idx, wname in enumerate(worlds_to_test):
        reg = ALL_LIGHTING_REGIMES_V6[idx % len(ALL_LIGHTING_REGIMES_V6)]
        flt = ALL_FAULT_MODES_V6[idx % len(ALL_FAULT_MODES_V6)]
        obs, _ = test_env.reset(seed=200 + idx, options={"world": wname, "lighting_regime": reg, "fault_mode": flt})
        expert.reset()
        info: dict[str, Any] = {}
        for _ in range(test_env.max_steps):
            act = expert.act(obs)
            obs, _, term, trunc, info = test_env.step(act)
            if term or trunc:
                break
        if info["passed"]:
            passes += 1
        print(
            f"  [{wname:26s} | {flt:18s}] pass={str(info['passed']):5s} steps={info['step']:3d} "
            f"col={info['collisions']}({info['collision_cause']}) cliff={info['cliff_falls']} "
            f"flood={info['deep_flood_entries']} rang={info['rangoli_violations']} leash={info['leash_violations']} "
            f"spill={info['spill_risk_peak']:4.1f} chime={info['chatting_crowd_chime_passes']} "
            f"liftW={info['lift_full_waits']} guardO={info['guard_stop_obeyed']}"
        )
    print(f"[rl_env_v6] Quick 6-world expert smoke test: {passes}/{len(worlds_to_test)} passed")
