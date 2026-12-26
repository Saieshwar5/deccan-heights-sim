"""
Realistic Indian High-Rise Society Micro-Hazard & Actor Engine (v2)
for DeccanHeights_Sim RL Gymnasium Training & Hidden-Seed Evaluation.

Models nuanced West Hyderabad gated-community scenarios across all 28 semantic
classes and 10 flooring materials from `config/indian_society_v2_catalog.json`:
  - Diverse human groups: toddler (0.85m, erratic waddle), child (1.20m, darting/crowding),
    adult_saree (1.60m, wider drape), adult_casual (1.76m, phone-distracted),
    elderly (1.64m, 0.45 m/s slow walker), delivery_rider (1.74m, bulky backpack),
    security_guard (1.75m).
  - Animals & Invisible Leash Trap: stray_dog (sleeping mid-road or trotting/darting),
    society_cat (hides next to parked cars & suddenly darts at 3.0 m/s), and
    pet_dog_leash_pair (human + dog separated by 1.8-3.2m with line-segment invisible
    leash barrier triggering `leash_violation` if robot cuts between them).
  - Cultural & Structural Hazards: rangoli_nogo (doorstep artwork triggering
    `rangoli_violation`), society_barricade, outward-swinging safety_grill_door,
    water_hose, ev_cable, loose_footwear, open_car_boot overhang, frameless
    glass_door (camera-transparent, ultrasonic-only!), and Working Service Lift
    Door State Machine (CLOSED -> OPENING -> OPEN -> CLOSING with bidirectional exit).
  - Supports Arena 1 (`arena_1_lift_f12`), Arena 2 (`arena_2_basement_ramp`),
    Arena 3 (`arena_3_gate_podium_lobby`), and `mixed` chaos episodes.

Pure Python standard library only (zero external runtime dependencies).
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT_DIR / "config" / "indian_society_v2_catalog.json"

# Canonical 28 semantic classes (loaded from catalog with static fallback)
DEFAULT_SEMANTIC_IDS: dict[str, int] = {
    "pillar": 0,
    "car": 1,
    "scooter": 2,
    "auto_rickshaw": 3,
    "water_tanker": 4,
    "speed_breaker": 5,
    "glass_door": 6,
    "puddle": 7,
    "smart_locker": 8,
    "human_adult": 9,
    "human_child": 10,
    "human_toddler": 11,
    "human_elderly": 12,
    "dog": 13,
    "cat": 14,
    "pet_leash_pair": 15,
    "shoe_rack": 16,
    "loose_footwear": 17,
    "potted_plant": 18,
    "rangoli_nogo": 19,
    "safety_grill_door": 20,
    "fire_door": 21,
    "lift_door": 22,
    "barricade": 23,
    "caution_cone": 24,
    "water_hose_or_cable": 25,
    "bicycle_or_stroller": 26,
    "service_cart_or_bin": 27,
}

# Hardest failed seeds extracted from exports/monte_carlo/campaign_report.json
HARD_MONTE_CARLO_SEEDS: tuple[int, ...] = (
    1061,
    1030,
    1024,
    1006,
    1042,
    1060,
    1041,
    1007,
    1000,
    1093,
)

ALL_ARENAS: tuple[str, ...] = (
    "arena_1_lift_f12",
    "arena_2_basement_ramp",
    "arena_3_gate_podium_lobby",
)

# Normalized semantic danger encoding for the 16-sector camera radar
DANGER_NONE = 0.0
DANGER_BUMP = -0.25
DANGER_CULTURAL_OR_GROUND = -0.50
DANGER_STATIC = 0.25
DANGER_VEHICLE = 0.50
DANGER_HUMAN_ADULT = 0.75
DANGER_VULNERABLE_DYNAMIC = 1.00


def load_v2_catalog() -> dict[str, Any]:
    """Load `config/indian_society_v2_catalog.json` if present, else empty dict."""
    if CATALOG_PATH.exists():
        try:
            return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


# ---------------------------------------------------------------------------
# Fast 2D Computational Geometry Primitives
# ---------------------------------------------------------------------------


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
    """Exact 2D closed line-segment intersection test (used for invisible pet leash trap)."""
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
    """Return (distance, closest_x, closest_y) from point (px, py) to segment AB."""
    abx = bx - ax
    aby = by - ay
    ab_len_sq = abx * abx + aby * aby
    if ab_len_sq < 1e-10:
        return (math.hypot(px - ax, py - ay), ax, ay)
    t = ((px - ax) * abx + (py - ay) * aby) / ab_len_sq
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    cx = ax + t * abx
    cy = ay + t * aby
    return (math.hypot(px - cx, py - cy), cx, cy)


def circle_aabb_intersects(
    cx: float, cy: float, r: float, x0: float, y0: float, x1: float, y1: float
) -> bool:
    """True if circle (cx, cy, r) overlaps axis-aligned box [x0, x1] x [y0, y1]."""
    nx = max(x0, min(cx, x1))
    ny = max(y0, min(cy, y1))
    dx = cx - nx
    dy = cy - ny
    return (dx * dx + dy * dy) < (r * r)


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
    """2D ray-vs-AABB hit distance (returns max_range on miss)."""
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
    """2D ray-vs-circle hit distance along unit ray (dx, dy)."""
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
    if 0.0 <= t <= max_range:
        return t
    return max_range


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
    """Exact 2D ray-vs-oriented-bounding-box distance (barricades, SUVs, grill doors, boots)."""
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


# ---------------------------------------------------------------------------
# Data Structures: Walls, Floor Zones, Actors, Leash Pairs, Doors, Lift
# ---------------------------------------------------------------------------


@dataclass
class WallBox:
    """Solid architectural wall or barrier axis-aligned box."""

    wall_id: str
    x0: float
    y0: float
    x1: float
    y1: float
    semantic_id: int = 0
    is_glass: bool = False
    is_lift_door: bool = False
    active: bool = True


@dataclass
class FloorZone:
    """Flooring material & optional ramp grade / HDR portal zone."""

    zone_id: str
    material_key: str
    x0: float
    y0: float
    x1: float
    y1: float
    dry_friction: float
    wet_friction: float
    ramp_grade_pct: float = 0.0
    is_hdr_portal: bool = False
    ambient_lux: float = 50000.0


@dataclass
class HazardActor:
    """Single dynamic or static Indian society micro-hazard entity."""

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
    is_overhang: bool = False
    is_cultural_nogo: bool = False
    is_bump: bool = False
    is_puddle: bool = False
    is_dynamic: bool = False
    headlight_glare: bool = False
    behavior_state: str = "STATIC"
    speed_pref: float = 0.0
    home_x: float = 0.0
    home_y: float = 0.0
    target_x: float = 0.0
    target_y: float = 0.0
    phase: float = 0.0
    trigger_dist: float = 3.5
    # Optional oriented rectangle half-extents for elongated hazards (barricades, hoses, speed breakers, open boots)
    half_length: float = 0.0
    half_width: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def point_distance_and_hit(self, rx: float, ry: float, robot_r: float) -> tuple[float, bool]:
        """Compute edge distance from robot center to this hazard, and whether footprint overlaps."""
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
        dist = math.hypot(dx, dy)
        edge_dist = dist - (self.radius + robot_r)
        return (edge_dist, edge_dist < 0.0)


@dataclass
class PetLeashPair:
    """Human + Pet Dog linked by a 1.8-3.2m invisible retractable leash line-segment barrier."""

    pair_id: str
    owner_id: str
    dog_id: str
    leash_length_m: float = 2.4
    active: bool = True
    cooldown_s: float = 0.0


@dataclass
class SafetyGrillDoor:
    """Outward-swinging metal safety grill door that narrows a 1.8m F12 flat corridor."""

    door_id: str
    hinge_x: float
    hinge_y: float
    leaf_length_m: float = 0.88
    closed_yaw: float = 0.0
    open_delta_rad: float = 1.35  # ~77 deg swing into corridor
    current_frac: float = 0.0     # 0.0 closed flush with wall -> 1.0 swung outward
    target_frac: float = 0.0
    trigger_dist_m: float = 4.2
    swing_speed: float = 0.95
    state: str = "CLOSED"         # CLOSED | SWINGING_OPEN | OPEN | SWINGING_CLOSED
    hold_timer_s: float = 0.0

    def tip_xy(self) -> tuple[float, float]:
        ang = self.closed_yaw + self.current_frac * self.open_delta_rad
        return (
            self.hinge_x + math.cos(ang) * self.leaf_length_m,
            self.hinge_y + math.sin(ang) * self.leaf_length_m,
        )

    def center_and_yaw(self) -> tuple[float, float, float]:
        ang = self.closed_yaw + self.current_frac * self.open_delta_rad
        cx = self.hinge_x + math.cos(ang) * (self.leaf_length_m * 0.5)
        cy = self.hinge_y + math.sin(ang) * (self.leaf_length_m * 0.5)
        return (cx, cy, ang)


@dataclass
class GlassDoorObstacle:
    """
    Frameless transparent lobby glass door:
      - Invisible to camera semantic radar (`camera_transparent=True`)
      - ONLY detected by the 8 ultrasonic beams (`ultrasonic_detectable=True`)
      - Automatically slides open after robot stops safely via ultrasonic (<1.4m, |v|<0.18 m/s)
    """

    door_id: str
    x: float
    y: float
    half_width: float = 1.8
    thickness: float = 0.08
    axis: str = "y"               # "y" means door spans along y (blocks motion in x)
    open_frac: float = 0.0        # 0 = closed glass wall, 1 = slid open
    state: str = "CLOSED"         # CLOSED | OPENING | OPEN
    wait_accum_s: float = 0.0
    required_stop_s: float = 0.9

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
class ServiceLiftStateMachine:
    """
    Working Indian Service Lift Door State Machine:
      CLOSED -> OPENING -> OPEN -> CLOSING -> CLOSED
    Supports bidirectional reverse exit (zero 180-deg spin inside 2.2m x 1.8m cabin).
    """

    cabin_x0: float
    cabin_y0: float
    cabin_x1: float
    cabin_y1: float
    door_x: float
    door_y_center: float
    door_half_width: float = 0.55
    state: str = "CLOSED"         # CLOSED | OPENING | OPEN | CLOSING
    door_open_frac: float = 0.0
    state_timer_s: float = 0.0
    open_hold_s: float = 10.0
    open_duration_s: float = 1.6
    close_duration_s: float = 1.8
    closed_wait_s: float = 1.2
    hall_call_triggered: bool = False
    bidirectional_exit_mode: bool = True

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
            # Keep lift open while robot is crossing threshold; close after hold timeout
            crossing = abs(rx - self.door_x) < 0.85 and abs(ry - self.door_y_center) < 0.85
            if not crossing and self.state_timer_s >= self.open_hold_s:
                self.state = "CLOSING"
                self.state_timer_s = 0.0
        elif self.state == "CLOSING":
            # Safety light-curtain re-opens if robot approaches threshold while closing
            if dist_door < 1.35:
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
class ArenaConfig:
    """Complete spawned arena configuration for an episode."""

    arena_name: str
    level: str
    width_m: float
    height_m: float
    start_x: float
    start_y: float
    start_yaw: float
    waypoints: list[tuple[float, float]]
    speed_cap_mps: float
    monsoon_wet: bool
    b1_blackout_scheduled_s: float | None
    b1_blackout_duration_s: float
    bidirectional_start: bool
    hard_seed_tag: str = ""


# ---------------------------------------------------------------------------
# Indian High-Rise Society Micro-Hazard & Actor Engine
# ---------------------------------------------------------------------------


class IndianHazardEngine:
    """
    Self-contained micro-hazard & dynamic actor engine for all 3 focused arenas
    plus mixed chaotic Indian society episodes.
    """

    ROBOT_RADIUS = 0.30  # Slim HydBot-4W (50x66 cm -> ~0.30m effective circle radius)

    def __init__(self, seed: int = 42):
        self.catalog = load_v2_catalog()
        self.floor_catalog: dict[str, dict[str, Any]] = self.catalog.get("flooring_materials", {})
        self.rng = random.Random(seed)
        self.arena_cfg: ArenaConfig | None = None
        self.walls: list[WallBox] = []
        self.floor_zones: list[FloorZone] = []
        self.actors: list[HazardActor] = []
        self.actors_by_id: dict[str, HazardActor] = {}
        self.leash_pairs: list[PetLeashPair] = []
        self.grill_doors: list[SafetyGrillDoor] = []
        self.glass_doors: list[GlassDoorObstacle] = []
        self.service_lift: ServiceLiftStateMachine | None = None

        self.sim_time_s: float = 0.0
        self.b1_blackout_active: bool = False
        self.hdr_blind_timer_s: float = 0.0
        self._last_lux: float = 50000.0
        self._rangoli_cooldowns: dict[str, float] = {}
        self._leash_cooldowns: dict[str, float] = {}
        self._near_miss_cooldowns: dict[str, float] = {}
        self.friction_scale: float = 1.0

    def _floor_mu(self, material_key: str) -> tuple[float, float]:
        mat = self.floor_catalog.get(material_key)
        if mat:
            return (float(mat["dry_friction"]), float(mat["wet_friction"]))
        defaults = {
            "vitrified_corridor_tile": (0.68, 0.24),
            "lift_chequered_steel": (0.76, 0.35),
            "kota_service_stone": (0.68, 0.28),
            "vdf_basement_concrete": (0.72, 0.28),
            "grooved_ramp_concrete": (0.88, 0.48),
            "interlocking_pavers": (0.85, 0.54),
            "flamed_podium_granite": (0.82, 0.42),
            "polished_lobby_marble": (0.62, 0.20),
            "monsoon_puddle_water": (0.22, 0.18),
        }
        return defaults.get(material_key, (0.78, 0.35))

    def _add_actor(self, actor: HazardActor) -> HazardActor:
        self.actors.append(actor)
        self.actors_by_id[actor.entity_id] = actor
        return actor

    def _make_human(
        self,
        eid: str,
        kind: str,
        x: float,
        y: float,
        tx: float,
        ty: float,
        behavior: str | None = None,
    ) -> HazardActor:
        """Create one of the 7 authentic Indian society human archetypes."""
        specs: dict[str, tuple[int, float, float, float, float, float, str]] = {
            # kind -> (sem_id, radius, height, safety_bubble, speed, danger, default_state)
            "human_toddler": (11, 0.20, 0.85, 1.20, 0.42, DANGER_VULNERABLE_DYNAMIC, "WADDLING"),
            "human_child": (10, 0.24, 1.20, 1.00, 1.55, DANGER_VULNERABLE_DYNAMIC, "DARTING"),
            "human_adult_saree": (9, 0.33, 1.60, 0.80, 0.95, DANGER_HUMAN_ADULT, "PATROL"),
            "human_adult_casual": (9, 0.28, 1.76, 0.75, 1.15, DANGER_HUMAN_ADULT, "PHONE_WALK"),
            "human_elderly": (12, 0.30, 1.64, 1.10, 0.45, DANGER_VULNERABLE_DYNAMIC, "SLOW_WALK"),
            "human_delivery_rider": (9, 0.34, 1.74, 0.80, 1.38, DANGER_HUMAN_ADULT, "PATROL"),
            "human_security_guard": (9, 0.30, 1.75, 0.75, 0.35, DANGER_HUMAN_ADULT, "PATROL"),
        }
        sem_id, rad, ht, bubble, spd, danger, def_beh = specs[kind]
        yaw = math.atan2(ty - y, tx - x) if (abs(tx - x) + abs(ty - y)) > 1e-4 else 0.0
        return self._add_actor(
            HazardActor(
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
                camera_transparent=False,
                ultrasonic_detectable=True,
                is_dynamic=True,
                behavior_state=behavior or def_beh,
                speed_pref=spd * self.rng.uniform(0.88, 1.12),
                home_x=x,
                home_y=y,
                target_x=tx,
                target_y=ty,
                phase=self.rng.uniform(0.0, 2.0 * math.pi),
                trigger_dist=self.rng.uniform(3.2, 5.2),
            )
        )

    def _make_dog(
        self, eid: str, x: float, y: float, tx: float, ty: float, sleeping: bool = False
    ) -> HazardActor:
        beh = "SLEEPING" if sleeping else self.rng.choice(["TROTTING", "DARTING"])
        return self._add_actor(
            HazardActor(
                entity_id=eid,
                kind="stray_dog",
                semantic_id=13,
                x=x,
                y=y,
                yaw=math.atan2(ty - y, tx - x) if not sleeping else self.rng.uniform(-math.pi, math.pi),
                radius=0.30,
                height=0.54,
                safety_bubble_m=0.90,
                danger_code=DANGER_VULNERABLE_DYNAMIC,
                traversable=False,
                ultrasonic_detectable=True,
                is_dynamic=True,
                behavior_state=beh,
                speed_pref=0.0 if sleeping else self.rng.uniform(1.05, 1.65),
                home_x=x,
                home_y=y,
                target_x=tx,
                target_y=ty,
                phase=self.rng.uniform(0.0, 2.0 * math.pi),
                trigger_dist=self.rng.uniform(3.8, 5.5),
            )
        )

    def _make_cat(self, eid: str, hide_x: float, hide_y: float, dart_x: float, dart_y: float) -> HazardActor:
        """Society cat hiding next to a parked car/planter that suddenly darts at 3.0 m/s!"""
        return self._add_actor(
            HazardActor(
                entity_id=eid,
                kind="society_cat",
                semantic_id=14,
                x=hide_x,
                y=hide_y,
                yaw=math.atan2(dart_y - hide_y, dart_x - hide_x),
                radius=0.18,
                height=0.28,
                safety_bubble_m=0.90,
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
                phase=0.0,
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
        leash_len: float | None = None,
        dog_side: float = 1.0,
    ) -> PetLeashPair:
        """Spawn a resident walking a pet dog on an invisible 1.8-3.2m retractable leash."""
        llen = leash_len if leash_len is not None else self.rng.uniform(1.85, 3.05)
        owner = self._make_human(
            f"{pair_id}_owner",
            self.rng.choice(["human_adult_casual", "human_adult_saree"]),
            owner_x,
            owner_y,
            owner_tx,
            owner_ty,
            behavior="PATROL",
        )
        owner.speed_pref = self.rng.uniform(0.65, 0.95)
        owner.semantic_id = 15  # pet_leash_pair semantic group
        perp_ang = owner.yaw + (math.pi * 0.5 * dog_side)
        dog_x = owner_x + math.cos(perp_ang) * llen
        dog_y = owner_y + math.sin(perp_ang) * llen
        dog = self._add_actor(
            HazardActor(
                entity_id=f"{pair_id}_dog",
                kind="pet_dog_leash_dog",
                semantic_id=15,
                x=dog_x,
                y=dog_y,
                yaw=owner.yaw,
                radius=0.26,
                height=0.50,
                safety_bubble_m=0.90,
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
                phase=self.rng.uniform(0.0, 2.0 * math.pi),
                extra={"owner_id": owner.entity_id, "leash_len": llen, "dog_side": dog_side},
            )
        )
        pair = PetLeashPair(pair_id=pair_id, owner_id=owner.entity_id, dog_id=dog.entity_id, leash_length_m=llen)
        self.leash_pairs.append(pair)
        return pair

    # -----------------------------------------------------------------------
    # Arena Builders
    # -----------------------------------------------------------------------

    def reset(
        self,
        arena: str = "mixed",
        curriculum_stage: int = 2,
        seed: int | None = None,
        friction_scale: float = 1.0,
        hard_seed_prob: float = 0.25,
    ) -> ArenaConfig:
        """Reset engine and spawn a complete Indian high-rise society arena."""
        if seed is not None:
            self.rng = random.Random(seed)
        self.friction_scale = max(0.3, min(1.3, friction_scale))
        self.walls.clear()
        self.floor_zones.clear()
        self.actors.clear()
        self.actors_by_id.clear()
        self.leash_pairs.clear()
        self.grill_doors.clear()
        self.glass_doors.clear()
        self.service_lift = None
        self.sim_time_s = 0.0
        self.b1_blackout_active = False
        self.hdr_blind_timer_s = 0.0
        self._rangoli_cooldowns.clear()
        self._leash_cooldowns.clear()
        self._near_miss_cooldowns.clear()

        chosen_arena = arena
        if arena == "mixed":
            chosen_arena = self.rng.choice(ALL_ARENAS)

        hard_tag = ""
        if curriculum_stage >= 3 and self.rng.random() < hard_seed_prob:
            mc_seed = self.rng.choice(HARD_MONTE_CARLO_SEEDS)
            hard_tag = f"MC_HARD_{mc_seed}"

        if chosen_arena == "arena_1_lift_f12":
            cfg = self._build_arena_1_lift_f12(curriculum_stage, hard_tag)
        elif chosen_arena == "arena_2_basement_ramp":
            cfg = self._build_arena_2_basement_ramp(curriculum_stage, hard_tag)
        elif chosen_arena == "arena_3_gate_podium_lobby":
            cfg = self._build_arena_3_gate_podium_lobby(curriculum_stage, hard_tag)
        else:
            raise ValueError(f"Unknown arena '{arena}'. Expected one of {ALL_ARENAS} or 'mixed'.")

        self.arena_cfg = cfg
        self._last_lux = self.get_ambient_lux(cfg.start_x, cfg.start_y)
        return cfg

    def _add_outer_walls(self, w: float, h: float, pad: float = 0.25) -> None:
        self.walls.extend(
            [
                WallBox("wall_south", -pad, -pad, w + pad, 0.0),
                WallBox("wall_north", -pad, h, w + pad, h + pad),
                WallBox("wall_west", -pad, -pad, 0.0, h + pad),
                WallBox("wall_east", w, -pad, w + pad, h + pad),
            ]
        )

    def _build_arena_1_lift_f12(self, stage: int, hard_tag: str) -> ArenaConfig:
        """
        Arena 1: Working Service Lift (2.2m x 1.8m) + Enclosed Floor 12 Corridor
        (26m x 1.80m clear width, vitrified tile, rangoli decals, outward-swinging
        safety grill doors, shoe racks, loose chappals, elderly/toddler/saree residents).
        """
        W, H = 28.0, 6.0
        # Corridor spans y in [2.1, 3.9] (exact 1.80m width!), x in [2.6, 26.8]
        # Lift cabin sits at x in [0.4, 2.6], y in [2.1, 3.9] (2.2m x 1.8m!)
        cor_y0, cor_y1 = 2.10, 3.90
        self.walls.extend(
            [
                WallBox("f12_south_wall", 0.2, 0.0, 27.6, cor_y0),
                WallBox("f12_north_wall", 0.2, cor_y1, 27.6, H),
                WallBox("lift_back_wall", 0.0, cor_y0, 0.40, cor_y1),
                WallBox("f12_end_wall", 26.8, cor_y0, 27.6, cor_y1),
                # Lift jamb walls beside 1.1m door opening (y in [2.45, 3.55])
                WallBox("lift_jamb_s", 2.53, cor_y0, 2.67, 2.45),
                WallBox("lift_jamb_n", 2.53, 3.55, 2.67, cor_y1),
            ]
        )

        mu_lift_d, mu_lift_w = self._floor_mu("lift_chequered_steel")
        mu_tile_d, mu_tile_w = self._floor_mu("vitrified_corridor_tile")
        self.floor_zones.extend(
            [
                FloorZone("lift_floor", "lift_chequered_steel", 0.4, cor_y0, 2.6, cor_y1, mu_lift_d, mu_lift_w, 0.0, False, 320.0),
                FloorZone("f12_corridor", "vitrified_corridor_tile", 2.6, cor_y0, 26.8, cor_y1, mu_tile_d, mu_tile_w, 0.0, False, 420.0),
            ]
        )

        # Working Service Lift State Machine
        init_state = "CLOSED" if stage >= 2 else "OPEN"
        self.service_lift = ServiceLiftStateMachine(
            cabin_x0=0.4,
            cabin_y0=cor_y0,
            cabin_x1=2.6,
            cabin_y1=cor_y1,
            door_x=2.60,
            door_y_center=3.00,
            door_half_width=0.55,
            state=init_state,
            door_open_frac=1.0 if init_state == "OPEN" else 0.0,
            closed_wait_s=0.9 if stage == 2 else 1.4,
            open_hold_s=11.0,
            bidirectional_exit_mode=True,
        )

        # Robot starts inside lift facing -x (it drove forward IN earlier, so now it
        # glides OUT in bidirectional reverse along +x with ZERO 180-deg lift spin!)
        start_x, start_y = 1.45, 3.00
        start_yaw = math.pi  # facing back of lift; moving +x requires cmd_v < 0!

        goal_x = self.rng.uniform(19.5, 22.5)
        waypoints = [(4.2, 3.00), (11.5, 3.00), (goal_x, 3.00)]

        # Corridor clutter, rangolis, outward-swinging safety grill doors
        # Place hazards on alternating walls leaving >= 0.85m clear navigable path for 0.50m HydBot-4W
        flat_xs = [6.5, 10.5, 14.8, 19.0]
        for idx, fx in enumerate(flat_xs):
            side = 1.0 if (idx % 2 == 0) else -1.0
            wall_y = cor_y1 if side > 0 else cor_y0

            # Rangoli doorstep cultural no-go zone (0.48m radius against doorway)
            if stage >= 1 and (idx in (0, 2) or self.rng.random() < 0.65):
                ry = wall_y - side * 0.42
                self._add_actor(
                    HazardActor(
                        entity_id=f"rangoli_{idx}",
                        kind="rangoli_nogo",
                        semantic_id=19,
                        x=fx + self.rng.uniform(-0.3, 0.3),
                        y=ry,
                        radius=0.42,
                        height=0.004,
                        safety_bubble_m=0.0,
                        danger_code=DANGER_CULTURAL_OR_GROUND,
                        traversable=True,
                        ultrasonic_detectable=False,
                        is_cultural_nogo=True,
                    )
                )

            # Outward-swinging flat safety grill door
            if stage >= 2 and idx in (1, 3):
                closed_yaw = math.pi if side > 0 else 0.0
                open_delta = 1.15 if side > 0 else 1.15
                # Ensure swing opens into corridor: north wall swings downward (-y), south swings upward (+y)
                if side > 0:
                    closed_yaw = 0.0
                    open_delta = -1.05  # swings from +x toward -y into corridor
                else:
                    closed_yaw = 0.0
                    open_delta = 1.05   # swings from +x toward +y into corridor
                gd = SafetyGrillDoor(
                    door_id=f"grill_door_{idx}",
                    hinge_x=fx + 1.1,
                    hinge_y=wall_y - side * 0.04,
                    leaf_length_m=0.76,
                    closed_yaw=closed_yaw,
                    open_delta_rad=open_delta,
                    current_frac=0.25 if stage == 2 else 0.45,
                    trigger_dist_m=4.5,
                )
                self.grill_doors.append(gd)
                cx, cy, ang = gd.center_and_yaw()
                self._add_actor(
                    HazardActor(
                        entity_id=gd.door_id,
                        kind="safety_grill_door",
                        semantic_id=20,
                        x=cx,
                        y=cy,
                        yaw=ang,
                        radius=0.40,
                        height=2.10,
                        safety_bubble_m=0.40,
                        danger_code=DANGER_STATIC,
                        traversable=False,
                        ultrasonic_detectable=True,
                        half_length=gd.leaf_length_m * 0.5,
                        half_width=0.05,
                    )
                )

            # Wooden shoe rack or loose chappals / potted plant beside opposite side of flat door
            prop_x = fx - 1.35
            prop_y = wall_y - side * 0.22
            if idx % 2 == 0:
                self._add_actor(
                    HazardActor(
                        entity_id=f"shoe_rack_{idx}",
                        kind="shoe_rack",
                        semantic_id=16,
                        x=prop_x,
                        y=prop_y,
                        yaw=0.0,
                        radius=0.28,
                        height=0.92,
                        safety_bubble_m=0.25,
                        danger_code=DANGER_STATIC,
                        half_length=0.40,
                        half_width=0.17,
                    )
                )
            else:
                self._add_actor(
                    HazardActor(
                        entity_id=f"footwear_{idx}",
                        kind="loose_footwear",
                        semantic_id=17,
                        x=prop_x,
                        y=prop_y,
                        radius=0.20,
                        height=0.08,
                        safety_bubble_m=0.15,
                        danger_code=DANGER_STATIC,
                        traversable=False,
                        ultrasonic_detectable=False,  # Low chappals below ultrasonic beam!
                    )
                )

        # Dynamic F12 corridor residents (hugging corridor sides so 0.50m HydBot-4W has real passing margin!)
        if stage >= 1:
            self._make_human(
                "f12_elderly",
                "human_elderly",
                self.rng.uniform(11.0, 14.5),
                2.48 if self.rng.random() < 0.5 else 3.52,
                21.0,
                2.48,
            )
        if stage >= 2:
            self._make_human(
                "f12_saree",
                "human_adult_saree",
                self.rng.uniform(16.0, 19.5),
                3.52,
                6.0,
                3.52,
            )
        if stage >= 3:
            self._make_human(
                "f12_toddler",
                "human_toddler",
                self.rng.uniform(8.2, 11.0),
                2.55,
                13.5,
                2.55,
            )

        monsoon_wet = stage >= 3 and (self.rng.random() < 0.35)
        return ArenaConfig(
            arena_name="arena_1_lift_f12",
            level="F12",
            width_m=W,
            height_m=H,
            start_x=start_x,
            start_y=start_y,
            start_yaw=start_yaw,
            waypoints=waypoints,
            speed_cap_mps=0.92,
            monsoon_wet=monsoon_wet,
            b1_blackout_scheduled_s=None,
            b1_blackout_duration_s=0.0,
            bidirectional_start=True,
            hard_seed_tag=hard_tag,
        )

    def _build_arena_2_basement_ramp(self, stage: int, hard_tag: str) -> ArenaConfig:
        """
        Arena 2: Enclosed Cellar B1 (pillars, reversing SUVs, open SUV boot overhang,
        hiding/darting society cat at 3.0 m/s, EV charging cables, puddles, DG blackout)
        + 1:10 Carved Grooved Ramp Tunnel with 100k -> 150 lux HDR exposure portal.
        """
        W, H = 36.0, 18.0
        self._add_outer_walls(W, H)

        mu_ramp_d, mu_ramp_w = self._floor_mu("grooved_ramp_concrete")
        mu_b1_d, mu_b1_w = self._floor_mu("vdf_basement_concrete")
        self.floor_zones.extend(
            [
                FloorZone("outdoor_apron", "interlocking_pavers", 0.0, 0.0, 5.0, H, 0.85, 0.54, 0.0, False, 90000.0),
                FloorZone("ramp_1_10", "grooved_ramp_concrete", 5.0, 0.0, 15.0, H, mu_ramp_d, mu_ramp_w, -10.0, True, 1800.0),
                FloorZone("b1_cellar", "vdf_basement_concrete", 15.0, 0.0, W, H, mu_b1_d, mu_b1_w, 0.0, False, 150.0),
            ]
        )

        # Ramp tunnel retaining walls narrowing x in [3.5, 15.0] to y in [6.0, 12.0] (6m wide ramp)
        self.walls.extend(
            [
                WallBox("ramp_wall_s", 3.5, 0.0, 15.0, 6.0),
                WallBox("ramp_wall_n", 3.5, 12.0, 15.0, H),
            ]
        )

        start_x, start_y = 2.2, 9.0 + self.rng.uniform(-0.8, 0.8)
        start_yaw = 0.0
        goal_x = self.rng.uniform(31.5, 33.8)
        goal_y = self.rng.uniform(7.0, 11.0)
        waypoints = [(10.5, 9.0), (17.5, 9.0), (25.5, 9.0), (goal_x, goal_y)]

        # Speed breaker at bottom of ramp (x=15.8) -> curry spill test!
        self._add_actor(
            HazardActor(
                entity_id="b1_ramp_speed_breaker",
                kind="speed_breaker",
                semantic_id=5,
                x=15.8,
                y=9.0,
                yaw=math.pi * 0.5,
                radius=0.35,
                height=0.075,
                safety_bubble_m=0.0,
                danger_code=DANGER_BUMP,
                traversable=True,
                ultrasonic_detectable=False,
                is_bump=True,
                half_length=2.8,
                half_width=0.22,
            )
        )

        # Repeating B1 structural pillars (8m grid outside central driving aisle)
        for px in (19.0, 26.5, 33.5):
            for py in (5.0, 13.0):
                self._add_actor(
                    HazardActor(
                        entity_id=f"pillar_{int(px)}_{int(py)}",
                        kind="pillar",
                        semantic_id=0,
                        x=px,
                        y=py,
                        radius=0.45,
                        height=3.40,
                        safety_bubble_m=0.20,
                        danger_code=DANGER_STATIC,
                        half_length=0.35,
                        half_width=0.35,
                    )
                )

        # Parked SUVs along bays + Open SUV Boot Overhang protruding into B1 aisle!
        parked_spots = [(22.0, 3.6, math.pi * 0.5), (29.5, 14.4, -math.pi * 0.5), (29.5, 3.6, math.pi * 0.5)]
        for idx, (sx, sy, syaw) in enumerate(parked_spots):
            self._add_actor(
                HazardActor(
                    entity_id=f"b1_suv_{idx}",
                    kind="car",
                    semantic_id=1,
                    x=sx,
                    y=sy,
                    yaw=syaw,
                    radius=1.2,
                    height=1.66,
                    safety_bubble_m=0.35,
                    danger_code=DANGER_VEHICLE,
                    half_length=2.1,
                    half_width=0.90,
                )
            )

        # Open car boot overhang (protruding into lane at camera/chest height)
        if stage >= 2:
            boot_x = self.rng.uniform(21.5, 23.8)
            boot_y = 6.25
            self._add_actor(
                HazardActor(
                    entity_id="b1_open_car_boot",
                    kind="open_car_boot",
                    semantic_id=1,
                    x=boot_x,
                    y=boot_y,
                    z=0.95,
                    yaw=0.0,
                    radius=0.65,
                    height=1.45,
                    safety_bubble_m=0.45,
                    danger_code=DANGER_VEHICLE,
                    traversable=False,
                    ultrasonic_detectable=True,
                    is_overhang=True,
                    half_length=0.80,
                    half_width=0.48,
                )
            )

        # EV Charging Cable across driveway (requires slow crossing)
        if stage >= 2:
            self._add_actor(
                HazardActor(
                    entity_id="b1_ev_cable",
                    kind="ev_cable",
                    semantic_id=25,
                    x=self.rng.uniform(24.2, 26.8),
                    y=9.0,
                    yaw=math.pi * 0.5,
                    radius=0.15,
                    height=0.06,
                    safety_bubble_m=0.0,
                    danger_code=DANGER_BUMP,
                    traversable=True,
                    ultrasonic_detectable=False,
                    is_bump=True,
                    half_length=2.4,
                    half_width=0.14,
                )
            )

        # Monsoon seepage puddle in B1 near ramp base
        if stage >= 2:
            self._add_actor(
                HazardActor(
                    entity_id="b1_puddle",
                    kind="puddle",
                    semantic_id=7,
                    x=18.2,
                    y=9.0 + self.rng.uniform(-1.5, 1.5),
                    radius=1.15,
                    height=0.01,
                    safety_bubble_m=0.0,
                    danger_code=DANGER_CULTURAL_OR_GROUND,
                    traversable=True,
                    ultrasonic_detectable=False,
                    is_puddle=True,
                )
            )

        # Society Cat hiding next to parked SUV & darting across B1 lane at 3.0 m/s!
        if stage >= 2:
            cat_x = 22.8 + self.rng.uniform(-0.8, 0.8)
            self._make_cat("b1_darting_cat", cat_x, 5.8, cat_x + 0.6, 12.2)

        # Reversing SUV pulling out of bay (BLIND_REVERSING_SUV_WAVE)
        if stage >= 3:
            self._add_actor(
                HazardActor(
                    entity_id="b1_reversing_suv",
                    kind="suv",
                    semantic_id=1,
                    x=29.5,
                    y=13.2,
                    yaw=math.pi * 0.5,
                    radius=1.15,
                    height=1.66,
                    safety_bubble_m=0.80,
                    danger_code=DANGER_VEHICLE,
                    traversable=False,
                    ultrasonic_detectable=True,
                    is_dynamic=True,
                    headlight_glare=True,
                    behavior_state="REVERSING",
                    speed_pref=0.68,
                    home_x=29.5,
                    home_y=13.2,
                    target_x=29.5,
                    target_y=10.2,
                    trigger_dist=8.5,
                    half_length=1.95,
                    half_width=0.88,
                )
            )

        # Dynamic B1 actors (delivery rider / stray dog / waste bin)
        if stage >= 1:
            self._add_actor(
                HazardActor(
                    entity_id="b1_waste_bin",
                    kind="service_cart",
                    semantic_id=27,
                    x=20.2,
                    y=10.8,
                    radius=0.45,
                    height=1.08,
                    danger_code=DANGER_STATIC,
                )
            )
            self._make_dog("b1_stray_dog", 27.5, 7.4, 23.0, 10.6, sleeping=(stage == 1))
        if stage >= 2:
            self._make_human("b1_rider", "human_delivery_rider", 31.0, 10.4, 19.0, 7.8)

        # DG Power Cut B1 Blackout (stage >= 3 or hard seed)
        blackout_s = self.rng.uniform(7.0, 16.0) if (stage >= 3 or hard_tag) else None
        monsoon_wet = stage >= 2 and (self.rng.random() < 0.55)
        return ArenaConfig(
            arena_name="arena_2_basement_ramp",
            level="B1",
            width_m=W,
            height_m=H,
            start_x=start_x,
            start_y=start_y,
            start_yaw=start_yaw,
            waypoints=waypoints,
            speed_cap_mps=1.25,
            monsoon_wet=monsoon_wet,
            b1_blackout_scheduled_s=blackout_s,
            b1_blackout_duration_s=5.5,
            bidirectional_start=False,
            hard_seed_tag=hard_tag,
        )

    def _build_arena_3_gate_podium_lobby(self, stage: int, hard_tag: str) -> ArenaConfig:
        """
        Arena 3: Main Gate Driveway -> Barricade Detour -> Water Tanker & Cross-Driveway Hose ->
        Central Podium (Pet-Leash Invisible Trap, Toddler/Child/Elderly/Phone-Walker, Speed Breaker,
        Monsoon Puddle) -> Frameless Glass Tower Lobby Door (Ultrasonic-Only!) -> Smart Locker Goal.
        """
        W, H = 36.0, 20.0
        self._add_outer_walls(W, H)

        mu_paver_d, mu_paver_w = self._floor_mu("interlocking_pavers")
        mu_gran_d, mu_gran_w = self._floor_mu("flamed_podium_granite")
        mu_marb_d, mu_marb_w = self._floor_mu("polished_lobby_marble")
        self.floor_zones.extend(
            [
                FloorZone("gate_driveway", "interlocking_pavers", 0.0, 0.0, 13.0, H, mu_paver_d, mu_paver_w, 0.0, False, 75000.0),
                FloorZone("podium_granite", "flamed_podium_granite", 13.0, 0.0, 27.0, H, mu_gran_d, mu_gran_w, 0.0, False, 65000.0),
                FloorZone("tower_lobby", "polished_lobby_marble", 27.0, 0.0, W, H, mu_marb_d, mu_marb_w, 0.0, True, 550.0),
            ]
        )

        # Tower lobby entrance facade walls at x = 27.0 with 3.8m glass doorway at y in [8.1, 11.9]
        self.walls.extend(
            [
                WallBox("lobby_facade_s", 26.85, 0.0, 27.15, 8.1),
                WallBox("lobby_facade_n", 26.85, 11.9, 27.15, H),
            ]
        )

        # Frameless Glass Door across lobby entrance (CAMERA-TRANSPARENT, ULTRASONIC-ONLY!)
        self.glass_doors.append(
            GlassDoorObstacle(
                door_id="lobby_frameless_glass",
                x=27.0,
                y=10.0,
                half_width=1.90,
                thickness=0.08,
                axis="y",
                open_frac=0.0 if stage >= 2 else 1.0,
                state="CLOSED" if stage >= 2 else "OPEN",
                required_stop_s=0.55,
            )
        )

        start_x, start_y = 2.5, 10.0 + self.rng.uniform(-1.0, 1.0)
        start_yaw = 0.0
        goal_x, goal_y = 33.2, 10.0 + self.rng.uniform(-1.2, 1.2)
        waypoints = [(11.5, 10.0), (20.5, 10.0), (25.8, 10.0), (goal_x, goal_y)]

        # 1. Society Barricade blocking center lane -> forces smooth detour!
        bar_x = self.rng.uniform(7.5, 9.6)
        bar_y = 10.0 + self.rng.uniform(-0.6, 0.6)
        self._add_actor(
            HazardActor(
                entity_id="society_barricade_1",
                kind="society_barricade",
                semantic_id=23,
                x=bar_x,
                y=bar_y,
                yaw=math.pi * 0.5,
                radius=1.0,
                height=1.15,
                safety_bubble_m=0.40,
                danger_code=DANGER_STATIC,
                half_length=1.10,
                half_width=0.35,
            )
        )
        self._add_actor(
            HazardActor(
                entity_id="caution_cone_1",
                kind="caution_cone",
                semantic_id=24,
                x=bar_x - 0.5,
                y=bar_y + 1.40,
                radius=0.22,
                height=0.72,
                danger_code=DANGER_STATIC,
            )
        )

        # 2. Speed breaker on driveway (curry spill check)
        self._add_actor(
            HazardActor(
                entity_id="gate_speed_breaker",
                kind="speed_breaker",
                semantic_id=5,
                x=12.6,
                y=10.0,
                yaw=math.pi * 0.5,
                radius=0.35,
                height=0.075,
                safety_bubble_m=0.0,
                danger_code=DANGER_BUMP,
                traversable=True,
                ultrasonic_detectable=False,
                is_bump=True,
                half_length=4.5,
                half_width=0.22,
            )
        )

        # 3. Water Tanker parked beside fire lane + cross-driveway Water Hose!
        if stage >= 2:
            self._add_actor(
                HazardActor(
                    entity_id="water_tanker_1",
                    kind="water_tanker",
                    semantic_id=4,
                    x=15.0,
                    y=4.8,
                    yaw=0.0,
                    radius=1.6,
                    height=2.95,
                    safety_bubble_m=0.50,
                    danger_code=DANGER_VEHICLE,
                    half_length=3.2,
                    half_width=1.10,
                )
            )
            self._add_actor(
                HazardActor(
                    entity_id="water_tanker_hose",
                    kind="water_hose",
                    semantic_id=25,
                    x=15.6,
                    y=9.8,
                    yaw=math.pi * 0.5,
                    radius=0.14,
                    height=0.10,
                    safety_bubble_m=0.0,
                    danger_code=DANGER_BUMP,
                    traversable=True,
                    ultrasonic_detectable=False,
                    is_bump=True,
                    half_length=3.0,
                    half_width=0.12,
                )
            )

        # 4. Invisible Pet-Dog Leash Pair on Podium!
        if stage >= 2:
            leash_x = self.rng.uniform(18.5, 21.5)
            leash_y = self.rng.uniform(8.2, 9.4)
            self._make_pet_leash_pair(
                "podium_pet_leash",
                owner_x=leash_x,
                owner_y=leash_y,
                owner_tx=leash_x + self.rng.uniform(-2.5, 2.5),
                owner_ty=leash_y + self.rng.uniform(2.0, 3.2),
                dog_side=1.0,
            )

        # 5. Rangoli Kolam Cultural No-Go right inside lobby entrance!
        self._add_actor(
            HazardActor(
                entity_id="lobby_rangoli",
                kind="rangoli_nogo",
                semantic_id=19,
                x=29.8,
                y=10.0 + self.rng.choice([-1.20, 1.20]),
                radius=0.55,
                height=0.004,
                safety_bubble_m=0.0,
                danger_code=DANGER_CULTURAL_OR_GROUND,
                traversable=True,
                ultrasonic_detectable=False,
                is_cultural_nogo=True,
            )
        )

        # 6. Monsoon Puddle
        if stage >= 2:
            self._add_actor(
                HazardActor(
                    entity_id="podium_puddle",
                    kind="puddle",
                    semantic_id=7,
                    x=23.2,
                    y=10.0 + self.rng.uniform(-1.8, 1.8),
                    radius=1.15,
                    height=0.01,
                    safety_bubble_m=0.0,
                    danger_code=DANGER_CULTURAL_OR_GROUND,
                    traversable=True,
                    ultrasonic_detectable=False,
                    is_puddle=True,
                )
            )

        # 7. Diverse Indian Society Humans & Animals
        self._make_human("podium_elderly", "human_elderly", 17.5, 11.8, 24.5, 11.8)
        self._make_human("podium_phone_walker", "human_adult_casual", 22.5, 8.2, 13.5, 8.5)

        if stage >= 2:
            self._make_human("podium_toddler", "human_toddler", 20.0, 12.8, 21.0, 10.6)
            self._make_human("gate_rider", "human_delivery_rider", 5.8, 13.2, 5.8, 6.8)
            self._make_dog("podium_stray_dog", 14.5, 11.4, 19.0, 8.8, sleeping=(stage == 2 and self.rng.random() < 0.5))

        if stage >= 3:
            self._make_human("podium_darting_child", "human_child", 24.2, 14.0, 24.2, 6.8)
            self._make_cat("podium_cat", 21.5, 5.8, 22.0, 13.5)
            self._make_human("lobby_saree", "human_adult_saree", 31.0, 12.5, 31.0, 7.6)

        monsoon_wet = stage >= 2 and (self.rng.random() < 0.60)
        return ArenaConfig(
            arena_name="arena_3_gate_podium_lobby",
            level="G",
            width_m=W,
            height_m=H,
            start_x=start_x,
            start_y=start_y,
            start_yaw=start_yaw,
            waypoints=waypoints,
            speed_cap_mps=1.35,
            monsoon_wet=monsoon_wet,
            b1_blackout_scheduled_s=None,
            b1_blackout_duration_s=0.0,
            bidirectional_start=False,
            hard_seed_tag=hard_tag,
        )

    # -----------------------------------------------------------------------
    # Simulation Tick: Dynamic Actors, Leash Pairs, Grill Doors, Glass, Lift
    # -----------------------------------------------------------------------

    def step(
        self,
        dt: float,
        robot_x: float,
        robot_y: float,
        robot_v: float,
        robot_yaw: float,
    ) -> dict[str, Any]:
        """Advance all Indian micro-hazards, doors, lift state machine, and lighting by `dt`."""
        assert self.arena_cfg is not None
        self.sim_time_s += dt
        cfg = self.arena_cfg

        # Decrement violation cooldowns
        for d in (self._rangoli_cooldowns, self._leash_cooldowns, self._near_miss_cooldowns):
            for k in list(d.keys()):
                d[k] -= dt
                if d[k] <= 0.0:
                    del d[k]

        # 1. B1 DG Blackout & HDR Exposure Lag
        if cfg.b1_blackout_scheduled_s is not None:
            t0 = cfg.b1_blackout_scheduled_s
            self.b1_blackout_active = t0 <= self.sim_time_s <= (t0 + cfg.b1_blackout_duration_s)
        else:
            self.b1_blackout_active = False

        lux = self.get_ambient_lux(robot_x, robot_y)
        if self._last_lux > 0.0 and (lux / max(self._last_lux, 1.0) > 7.5 or self._last_lux / max(lux, 1.0) > 7.5):
            self.hdr_blind_timer_s = 1.2
        self._last_lux = lux
        self.hdr_blind_timer_s = max(0.0, self.hdr_blind_timer_s - dt)

        # 2. Working Service Lift State Machine
        if self.service_lift is not None:
            self.service_lift.step(dt, robot_x, robot_y)

        # 3. Frameless Glass Doors (PIR/ultrasonic safe approach opens automatic sliding glass!)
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
                gd.open_frac = min(1.0, gd.open_frac + dt / 0.85)
                if gd.open_frac >= 1.0:
                    gd.state = "OPEN"

        # 4. Outward-Swinging Safety Grill Doors
        for sgd in self.grill_doors:
            dist = math.hypot(robot_x - sgd.hinge_x, robot_y - sgd.hinge_y)
            if sgd.state == "CLOSED" and dist < sgd.trigger_dist_m:
                sgd.state = "SWINGING_OPEN"
                sgd.target_frac = 1.0
            elif sgd.state == "SWINGING_OPEN":
                sgd.current_frac = min(1.0, sgd.current_frac + sgd.swing_speed * dt)
                if sgd.current_frac >= 1.0:
                    sgd.state = "OPEN"
                    sgd.hold_timer_s = 4.5
            elif sgd.state == "OPEN":
                sgd.hold_timer_s -= dt
                if sgd.hold_timer_s <= 0.0 and dist > 2.2:
                    sgd.state = "SWINGING_CLOSED"
            elif sgd.state == "SWINGING_CLOSED":
                sgd.current_frac = max(0.15, sgd.current_frac - sgd.swing_speed * 0.7 * dt)
                if sgd.current_frac <= 0.15:
                    sgd.state = "CLOSED"

            actor = self.actors_by_id.get(sgd.door_id)
            if actor is not None:
                cx, cy, ang = sgd.center_and_yaw()
                actor.x, actor.y, actor.yaw = cx, cy, ang

        # 5. Dynamic Human / Animal / Reversing SUV Micro-Behaviors
        for a in self.actors:
            if not a.is_dynamic:
                continue
            dx_r = robot_x - a.x
            dy_r = robot_y - a.y
            dist_r = math.hypot(dx_r, dy_r)

            if a.behavior_state == "SLEEPING":
                a.vx, a.vy = 0.0, 0.0
                continue

            if a.behavior_state == "HIDING":
                # Society cat hides beside parked car until robot enters trigger distance, then darts at 3.0 m/s!
                a.vx, a.vy = 0.0, 0.0
                if dist_r < a.trigger_dist:
                    a.behavior_state = "DARTING_ACTIVE"
                continue

            if a.behavior_state == "DARTING_ACTIVE":
                tx, ty = a.target_x - a.x, a.target_y - a.y
                td = math.hypot(tx, ty)
                if td < 0.35:
                    a.vx, a.vy = 0.0, 0.0
                    a.behavior_state = "SLEEPING"  # Settled safely on far side
                else:
                    a.vx = (tx / td) * a.speed_pref
                    a.vy = (ty / td) * a.speed_pref
                    a.yaw = math.atan2(a.vy, a.vx)

            elif a.behavior_state == "WADDLING":
                # Toddler: slow erratic waddle with random lateral swings
                a.phase += dt * 1.9
                tx, ty = a.target_x - a.x, a.target_y - a.y
                td = math.hypot(tx, ty)
                if td < 0.4:
                    a.home_x, a.target_x = a.target_x, a.home_x
                    a.home_y, a.target_y = a.target_y, a.home_y
                    tx, ty = a.target_x - a.x, a.target_y - a.y
                    td = max(0.1, math.hypot(tx, ty))
                base_ang = math.atan2(ty, tx) + 0.55 * math.sin(a.phase)
                spd = a.speed_pref * (0.45 if dist_r < 1.2 else 1.0)
                a.vx = math.cos(base_ang) * spd
                a.vy = math.sin(base_ang) * spd
                a.yaw = base_ang

            elif a.behavior_state == "DARTING":
                # Child or darting dog: waits/trots, then dashes across lane when robot approaches
                tx, ty = a.target_x - a.x, a.target_y - a.y
                td = math.hypot(tx, ty)
                if td < 0.45:
                    a.home_x, a.target_x = a.target_x, a.home_x
                    a.home_y, a.target_y = a.target_y, a.home_y
                    tx, ty = a.target_x - a.x, a.target_y - a.y
                    td = max(0.1, math.hypot(tx, ty))
                boost = 1.25 if (1.35 < dist_r < a.trigger_dist) else 0.72
                # Polite self-preservation brake if robot is very close
                if dist_r < 1.15:
                    boost = 0.18
                a.vx = (tx / td) * a.speed_pref * boost
                a.vy = (ty / td) * a.speed_pref * boost
                a.yaw = math.atan2(a.vy, a.vx)

            elif a.behavior_state == "REVERSING":
                # Blind reversing SUV in B1 bay
                if dist_r < a.trigger_dist or a.phase > 0.0:
                    a.phase += dt
                    tx, ty = a.target_x - a.x, a.target_y - a.y
                    td = math.hypot(tx, ty)
                    if td < 0.35:
                        a.vx, a.vy = 0.0, 0.0
                    else:
                        spd = 0.0 if dist_r < 1.35 else a.speed_pref
                        a.vx = (tx / td) * spd
                        a.vy = (ty / td) * spd
                else:
                    a.vx, a.vy = 0.0, 0.0

            elif a.behavior_state == "LEASHED_DOG":
                owner = self.actors_by_id.get(a.extra.get("owner_id", ""))
                if owner is not None:
                    a.phase += dt * 1.4
                    llen = float(a.extra.get("leash_len", 2.3))
                    side = float(a.extra.get("dog_side", 1.0))
                    perp = owner.yaw + (math.pi * 0.5 * side) + 0.22 * math.sin(a.phase)
                    des_x = owner.x + math.cos(perp) * llen
                    des_y = owner.y + math.sin(perp) * llen
                    ex, ey = des_x - a.x, des_y - a.y
                    ed = math.hypot(ex, ey)
                    spd = min(1.4, ed * 2.5)
                    a.vx = (ex / max(ed, 1e-4)) * spd
                    a.vy = (ey / max(ed, 1e-4)) * spd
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
                if a.behavior_state == "PHONE_WALK":
                    a.phase += dt * 1.3
                    ang += 0.16 * math.sin(a.phase)
                # Realistic slight human yield when robot is nearly stopped nearby
                spd = a.speed_pref
                if dist_r < 0.95 and a.behavior_state != "PHONE_WALK":
                    spd *= 0.25
                a.vx = math.cos(ang) * spd
                a.vy = math.sin(ang) * spd
                a.yaw = ang

            # Realistic pedestrian/animal self-preservation around a yielded/slow robot:
            # Humans & pets sidestep or pause rather than walking blindly into a stopped robot,
            # while still colliding genuinely if the robot barrels into them at speed!
            min_sep = a.radius + self.ROBOT_RADIUS + 0.36
            if dist_r < min_sep + 0.65 and a.behavior_state not in ("SLEEPING", "HIDING", "REVERSING"):
                inv_d = 1.0 / max(dist_r, 1e-4)
                ux, uy = (a.x - robot_x) * inv_d, (a.y - robot_y) * inv_d
                robot_closing = (math.cos(robot_yaw) * robot_v) * ux + (math.sin(robot_yaw) * robot_v) * uy
                actor_toward = -(a.vx * ux + a.vy * uy)
                if actor_toward > 0.0 and robot_closing < 0.55:
                    tx_t, ty_t = -uy, ux
                    if (a.vx * tx_t + a.vy * ty_t) < 0.0:
                        tx_t, ty_t = -tx_t, -ty_t
                    if dist_r < min_sep + 0.18:
                        # Pause and give space rather than walking through the robot
                        a.vx = tx_t * 0.25 + ux * 0.22
                        a.vy = ty_t * 0.25 + uy * 0.22
                    else:
                        a.vx = (a.vx + actor_toward * ux) + tx_t * 0.30
                        a.vy = (a.vy + actor_toward * uy) + ty_t * 0.30

            nx = a.x + a.vx * dt
            ny = a.y + a.vy * dt

            # Keep actors within arena walls
            nx = max(0.5 + a.radius, min(cfg.width_m - 0.5 - a.radius, nx))
            ny = max(0.5 + a.radius, min(cfg.height_m - 0.5 - a.radius, ny))
            if cfg.arena_name == "arena_1_lift_f12":
                ny = max(2.12 + a.radius, min(3.88 - a.radius, ny))
                nx = max(3.5, min(26.2, nx))
            a.x = nx
            a.y = ny

        return {
            "sim_time_s": round(self.sim_time_s, 2),
            "ambient_lux": round(lux, 1),
            "hdr_blind_active": self.hdr_blind_timer_s > 0.0,
            "b1_blackout_active": self.b1_blackout_active,
            "lift_state": self.service_lift.state if self.service_lift else "NONE",
            "lift_door_open_frac": round(self.service_lift.door_open_frac, 2) if self.service_lift else 1.0,
        }

    # -----------------------------------------------------------------------
    # Queries: Flooring, Ambient Lux, Collisions, Cultural Traps, Sensors
    # -----------------------------------------------------------------------

    def get_floor_properties(self, x: float, y: float) -> tuple[float, float, bool]:
        """Return (surface_friction, ramp_grade_pct, in_puddle) at (x, y)."""
        assert self.arena_cfg is not None
        mu = 0.78
        grade = 0.0
        for z in self.floor_zones:
            if z.x0 <= x <= z.x1 and z.y0 <= y <= z.y1:
                mu = z.wet_friction if self.arena_cfg.monsoon_wet else z.dry_friction
                grade = z.ramp_grade_pct
                break

        in_puddle = False
        for a in self.actors:
            if a.is_puddle:
                if math.hypot(x - a.x, y - a.y) <= a.radius:
                    in_puddle = True
                    mu = min(mu, 0.20)
                    break

        mu = max(0.18, min(0.95, mu * self.friction_scale))
        return (mu, grade, in_puddle)

    def get_ambient_lux(self, x: float, y: float) -> float:
        if self.b1_blackout_active:
            return 2.0
        for z in self.floor_zones:
            if z.x0 <= x <= z.x1 and z.y0 <= y <= z.y1:
                return z.ambient_lux
        return 50000.0

    def check_step_events(
        self,
        prev_x: float,
        prev_y: float,
        x: float,
        y: float,
        robot_v: float,
        robot_radius: float = ROBOT_RADIUS,
    ) -> dict[str, Any]:
        """Evaluate collisions, cultural traps (rangoli/leash), social bubble, bumps, and flooring."""
        collision = False
        collision_cause = "none"
        rangoli_violation = False
        leash_violation = False
        over_speed_breaker = False
        over_hose_or_cable = False
        social_bubble_penalty = 0.0
        closest_vulnerable_m = 99.0
        closest_vulnerable_kind = "none"
        near_miss_avoided = False

        # 1. Solid architectural walls
        for w in self.walls:
            if w.active and circle_aabb_intersects(x, y, robot_radius, w.x0, w.y0, w.x1, w.y1):
                collision = True
                collision_cause = f"wall:{w.wall_id}"
                break

        # 2. Closed Service Lift Door
        if not collision and self.service_lift is not None:
            dbox = self.service_lift.door_box()
            if dbox is not None and circle_aabb_intersects(x, y, robot_radius, *dbox):
                collision = True
                collision_cause = "lift_door_closed"

        # 3. Closed Frameless Glass Door
        if not collision:
            for gd in self.glass_doors:
                if gd.is_blocking() and circle_aabb_intersects(x, y, robot_radius, *gd.box()):
                    collision = True
                    collision_cause = f"glass_door:{gd.door_id}"
                    break

        # 4. Actors, Props, Cultural Traps, Speed Breakers, Social Bubbles
        for a in self.actors:
            edge_dist, hit = a.point_distance_and_hit(x, y, robot_radius)

            if a.is_cultural_nogo:
                # Rangoli wheel cross check (uses footprint overlap)
                if hit and a.entity_id not in self._rangoli_cooldowns:
                    rangoli_violation = True
                    self._rangoli_cooldowns[a.entity_id] = 4.0
                continue

            if a.is_bump:
                if hit:
                    if a.kind == "speed_breaker":
                        over_speed_breaker = True
                    else:
                        over_hose_or_cable = True
                continue

            if a.is_puddle:
                continue

            if not a.traversable:
                if hit and not collision:
                    collision = True
                    collision_cause = f"{a.kind}:{a.entity_id}"
                # Social safety bubble check for vulnerable/living actors
                if a.safety_bubble_m > 0.0 and edge_dist < a.safety_bubble_m and a.danger_code >= DANGER_HUMAN_ADULT:
                    penetration = (a.safety_bubble_m - max(0.0, edge_dist)) / a.safety_bubble_m
                    # Toddlers, children, elderly, dogs/cats get higher safety priority
                    weight = 2.2 if a.kind == "human_toddler" else (
                        1.7 if a.kind in ("human_child", "human_elderly") else (
                            1.5 if a.kind in ("stray_dog", "society_cat", "pet_dog_leash_dog") else 0.8
                        )
                    )
                    speed_mult = 0.5 + 1.1 * min(1.5, abs(robot_v))
                    social_bubble_penalty += weight * penetration * speed_mult
                    if edge_dist < closest_vulnerable_m:
                        closest_vulnerable_m = max(0.0, edge_dist)
                        closest_vulnerable_kind = a.kind
                    if edge_dist < 0.45 and abs(robot_v) < 0.20 and a.entity_id not in self._near_miss_cooldowns:
                        near_miss_avoided = True
                        self._near_miss_cooldowns[a.entity_id] = 3.0

        # 5. Invisible Pet-Leash Line-Segment Trap
        for lp in self.leash_pairs:
            if not lp.active or lp.pair_id in self._leash_cooldowns:
                continue
            owner = self.actors_by_id.get(lp.owner_id)
            dog = self.actors_by_id.get(lp.dog_id)
            if owner is None or dog is None:
                continue
            seg_hit = segment_intersects_segment(prev_x, prev_y, x, y, owner.x, owner.y, dog.x, dog.y)
            seg_dist, _, _ = point_to_segment_closest(x, y, owner.x, owner.y, dog.x, dog.y)
            if seg_hit or seg_dist < (robot_radius * 0.85):
                leash_violation = True
                self._leash_cooldowns[lp.pair_id] = 4.0

        mu, grade, in_puddle = self.get_floor_properties(x, y)
        return {
            "collision": collision,
            "collision_cause": collision_cause,
            "rangoli_violation": rangoli_violation,
            "leash_violation": leash_violation,
            "over_speed_breaker": over_speed_breaker,
            "over_hose_or_cable": over_hose_or_cable,
            "in_puddle": in_puddle,
            "surface_friction": mu,
            "ramp_grade_pct": grade,
            "social_bubble_penalty": social_bubble_penalty,
            "closest_vulnerable_m": closest_vulnerable_m,
            "closest_vulnerable_kind": closest_vulnerable_kind,
            "near_miss_avoided": near_miss_avoided,
        }

    # -----------------------------------------------------------------------
    # Egocentric Partial Sensors (16-Sector Camera Radar + 8 Ultrasonic Beams)
    # -----------------------------------------------------------------------

    def compute_ultrasonic_beams(
        self,
        rx: float,
        ry: float,
        ryaw: float,
        max_range: float = 2.5,
        noise_std: float = 0.015,
    ) -> list[float]:
        """
        Compute 8 deterministic ultrasonic bumper beams (detects frameless glass,
        closed lift door, overhangs, walls, humans, and vehicles even in pitch dark!).
        Beam angles (deg): [0, +25, -25, +90, -90, 180, +155, -155].
        """
        beam_angles_deg = (0.0, 25.0, -25.0, 90.0, -90.0, 180.0, 155.0, -155.0)
        readings: list[float] = []

        # Collect active solid boxes (walls + closed lift door + closed frameless glass!)
        boxes: list[tuple[float, float, float, float]] = [
            (w.x0, w.y0, w.x1, w.y1) for w in self.walls if w.active
        ]
        if self.service_lift is not None:
            dbox = self.service_lift.door_box()
            if dbox is not None:
                boxes.append(dbox)
        for gd in self.glass_doors:
            if gd.is_blocking():
                boxes.append(gd.box())

        for deg in beam_angles_deg:
            ang = ryaw + math.radians(deg)
            dx = math.cos(ang)
            dy = math.sin(ang)
            # Ray starts from bumper rim
            ox = rx + dx * self.ROBOT_RADIUS
            oy = ry + dy * self.ROBOT_RADIUS
            best = max_range

            for b in boxes:
                d = ray_aabb_distance(ox, oy, dx, dy, b[0], b[1], b[2], b[3], best)
                if d < best:
                    best = d

            for a in self.actors:
                if not a.ultrasonic_detectable or a.traversable:
                    continue
                if a.half_length > 0.0 and a.half_width > 0.0:
                    d = ray_obb_distance(ox, oy, dx, dy, a.x, a.y, a.yaw, a.half_length, a.half_width, best)
                else:
                    d = ray_circle_distance(ox, oy, dx, dy, a.x, a.y, a.radius, best)
                if d < best:
                    best = d

            if noise_std > 0.0 and best < max_range:
                best = max(0.05, min(max_range, best + self.rng.gauss(0.0, noise_std)))
            readings.append(best)

        return readings

    def compute_camera_radar_16(
        self,
        rx: float,
        ry: float,
        ryaw: float,
        max_range: float = 10.0,
        noise_scale: float = 1.0,
    ) -> tuple[list[float], list[float]]:
        """
        Compute 16-sector (22.5 deg each) egocentric semantic camera radar.
        Returns (distances_m[16], danger_codes[16]).

        NO-CHEATING REALISM:
          - Frameless glass doors are COMPLETELY INVISIBLE to camera radar!
          - During HDR blackout or B1 DG blackout, effective vision range drops sharply
            with realistic noise/dropout so robot must rely on ultrasonics & VIO!
        """
        hdr_blind = self.hdr_blind_timer_s > 0.0
        blackout = self.b1_blackout_active
        eff_max = 2.2 if hdr_blind else (3.5 if blackout else max_range)

        dists = [max_range] * 16
        dangers = [DANGER_NONE] * 16

        # 1. Sample wall / lift-door distances along each sector center ray
        solid_boxes: list[tuple[float, float, float, float]] = [
            (w.x0, w.y0, w.x1, w.y1) for w in self.walls if w.active and not w.is_glass
        ]
        if self.service_lift is not None:
            dbox = self.service_lift.door_box()
            if dbox is not None:
                solid_boxes.append(dbox)

        for sec in range(16):
            # Sector 0 is centered at 0 rad (front); wraps [-pi, pi)
            sec_ang = (sec * (2.0 * math.pi / 16.0))
            if sec_ang > math.pi:
                sec_ang -= 2.0 * math.pi
            ang = ryaw + sec_ang
            dx, dy = math.cos(ang), math.sin(ang)
            ox = rx + dx * self.ROBOT_RADIUS
            oy = ry + dy * self.ROBOT_RADIUS
            best = eff_max
            for b in solid_boxes:
                d = ray_aabb_distance(ox, oy, dx, dy, b[0], b[1], b[2], b[3], best)
                if d < best:
                    best = d
            if best < eff_max:
                dists[sec] = best
                dangers[sec] = DANGER_STATIC

        # 2. Fast bounding-circle pre-filter + exact 3-ray-per-sector OBB/circle raycast
        if not hdr_blind:
            nearby_actors: list[tuple[HazardActor, float]] = []
            max_check_r = eff_max + self.ROBOT_RADIUS
            for a in self.actors:
                if a.camera_transparent:
                    continue
                bound_r = max(a.radius, math.hypot(a.half_length, a.half_width)) if a.half_length > 0.0 else a.radius
                if math.hypot(a.x - rx, a.y - ry) <= max_check_r + bound_r:
                    nearby_actors.append((a, bound_r))

            if nearby_actors:
                for sec in range(16):
                    sec_ang = sec * (2.0 * math.pi / 16.0)
                    if sec_ang > math.pi:
                        sec_ang -= 2.0 * math.pi
                    best_d = dists[sec]
                    best_g = dangers[sec]
                    for sub_off in (-0.14, 0.0, 0.14):
                        ang = ryaw + sec_ang + sub_off
                        dx, dy = math.cos(ang), math.sin(ang)
                        ox = rx + dx * self.ROBOT_RADIUS
                        oy = ry + dy * self.ROBOT_RADIUS
                        for a, bound_r in nearby_actors:
                            if blackout and a.is_dynamic and (sec & 3) == 3:
                                continue
                            # Quick forward projection reject
                            ax, ay = a.x - ox, a.y - oy
                            proj = ax * dx + ay * dy
                            if proj < -bound_r or proj > best_d + bound_r:
                                continue
                            perp = abs(-ax * dy + ay * dx)
                            if perp > bound_r:
                                continue
                            lim = best_d if best_d < eff_max else eff_max
                            if a.half_length > 0.0 and a.half_width > 0.0:
                                d = ray_obb_distance(ox, oy, dx, dy, a.x, a.y, a.yaw, a.half_length, a.half_width, lim)
                            else:
                                d = ray_circle_distance(ox, oy, dx, dy, a.x, a.y, a.radius, lim)
                            if d < best_d and d < eff_max:
                                best_d = d
                                best_g = a.danger_code
                    dists[sec] = best_d
                    dangers[sec] = best_g

        # 3. Realistic stereo depth noise
        for sec in range(16):
            if dists[sec] < max_range:
                sigma = (0.015 * dists[sec] + 0.02) * noise_scale * (2.5 if (hdr_blind or blackout) else 1.0)
                dists[sec] = max(0.05, min(max_range, dists[sec] + self.rng.gauss(0.0, sigma)))

        return (dists, dangers)

    def get_semantic_micro_cues(
        self, rx: float, ry: float, ryaw: float, cue_range: float = 6.0
    ) -> dict[str, float]:
        """Return nearest egocentric Rangoli, Pet-Leash segment, and Speed-Breaker/Hose cues."""
        rangoli_d, rangoli_sin, rangoli_cos = cue_range, 0.0, 0.0
        leash_d, leash_sin, leash_cos = cue_range, 0.0, 0.0
        bump_d = cue_range

        hdr_blind = self.hdr_blind_timer_s > 0.0
        if not hdr_blind:
            for a in self.actors:
                dx = a.x - rx
                dy = a.y - ry
                d = math.hypot(dx, dy)
                if d > cue_range + 1.5:
                    continue
                rel_ang = (math.atan2(dy, dx) - ryaw + math.pi) % (2.0 * math.pi) - math.pi
                edge_d, _ = a.point_distance_and_hit(rx, ry, self.ROBOT_RADIUS)
                edge_d = max(0.0, edge_d)

                if a.is_cultural_nogo and edge_d < rangoli_d:
                    rangoli_d = edge_d
                    rangoli_sin = math.sin(rel_ang)
                    rangoli_cos = math.cos(rel_ang)
                elif a.is_bump and (abs(rel_ang) < math.radians(75.0) or abs(rel_ang) > math.radians(105.0)) and edge_d < bump_d:
                    bump_d = edge_d

            for lp in self.leash_pairs:
                if not lp.active:
                    continue
                owner = self.actors_by_id.get(lp.owner_id)
                dog = self.actors_by_id.get(lp.dog_id)
                if owner is None or dog is None:
                    continue
                d_seg, cx, cy = point_to_segment_closest(rx, ry, owner.x, owner.y, dog.x, dog.y)
                edge_d = max(0.0, d_seg - self.ROBOT_RADIUS)
                if edge_d < leash_d:
                    leash_d = edge_d
                    rel_ang = (math.atan2(cy - ry, cx - rx) - ryaw + math.pi) % (2.0 * math.pi) - math.pi
                    leash_sin = math.sin(rel_ang)
                    leash_cos = math.cos(rel_ang)

        return {
            "rangoli_dist_m": min(cue_range, rangoli_d),
            "rangoli_sin": rangoli_sin,
            "rangoli_cos": rangoli_cos,
            "leash_dist_m": min(cue_range, leash_d),
            "leash_sin": leash_sin,
            "leash_cos": leash_cos,
            "bump_ahead_m": min(cue_range, bump_d),
        }


if __name__ == "__main__":
    # Quick self-test across all 3 arenas
    eng = IndianHazardEngine(seed=42)
    for arena_name in ALL_ARENAS:
        cfg = eng.reset(arena=arena_name, curriculum_stage=3, seed=42)
        u = eng.compute_ultrasonic_beams(cfg.start_x, cfg.start_y, cfg.start_yaw)
        rd, rg = eng.compute_camera_radar_16(cfg.start_x, cfg.start_y, cfg.start_yaw)
        info = eng.step(0.1, cfg.start_x, cfg.start_y, 0.0, cfg.start_yaw)
        print(
            f"[{arena_name}] actors={len(eng.actors)} walls={len(eng.walls)} "
            f"leashes={len(eng.leash_pairs)} glass={len(eng.glass_doors)} "
            f"lift={info['lift_state']} min_ultra={min(u):.2f}m min_radar={min(rd):.2f}m"
        )
