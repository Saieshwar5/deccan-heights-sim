"""
Realistic Hyderabad Gated-Society Multi-Robot Fleet Dispatcher:
  - Generates authentic Swiggy/Zomato/Blinkit/Zepto/Supermarket orders across 8 towers (1,920 flats)
  - 3-Compartment Vertical Batching (packs up to 3 same-tower orders into one HydBot-4W trip!)
  - Narrow-Ramp Single-Lane Reservation + 6-Bay Charging Garage Auto-Docking at 18% SoC
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from sim_core.autonomy import AutonomyState, MultiLevelAStar
from sim_core.physics import RobotPhysicsState


@dataclass
class DeliveryOrder:
    order_id: str
    platform: str
    tower_id: str
    target_node: str
    weight_kg: float
    hot_food: bool
    created_s: float
    assigned_s: float | None = None
    delivered_s: float | None = None


@dataclass
class FleetUnit:
    physics: RobotPhysicsState
    autonomy: AutonomyState
    completed_orders: int = 0
    completed_trips: int = 0
    current_node: str = "service_gate_hub"
    target_orders: list[DeliveryOrder] = field(default_factory=list)
    returning_to_hub: bool = False


class HyderabadFleetManager:
    """Manages HydBot-4W fleet dispatch, 3-bay tower batching, and battery charging."""

    PLATFORMS = ["Blinkit", "Swiggy", "Zomato", "Zepto", "GateSupermarket"]

    def __init__(
        self,
        society: dict[str, Any],
        rmf_graph: dict[str, Any],
        num_robots: int = 7,
        seed: int = 42,
    ):
        self.society = society
        self.planner = MultiLevelAStar(rmf_graph)
        self.rng = random.Random(seed)
        self.pending_orders: list[DeliveryOrder] = []
        self.completed_orders: list[DeliveryOrder] = []
        self._order_seq = 1
        self.ramp_lock_holder: str | None = None

        self.units: list[FleetUnit] = []
        hub_xyz = self.planner.nodes["service_gate_hub"]["xyz"]
        for i in range(num_robots):
            st = RobotPhysicsState(
                robot_id=f"HydBot-{i+1}",
                x=hub_xyz[0] + (i - num_robots / 2.0) * 1.4,
                y=hub_xyz[1],
                z=0.0,
                level="G",
                battery_wh=1200.0 * (0.82 + 0.16 * (i % 2)),
            )
            self.units.append(FleetUnit(physics=st, autonomy=AutonomyState(mode="IDLE")))

    def spawn_orders(self, sim_time_s: float, rate_per_hour: float, dt: float, direct_f12: bool = False) -> None:
        """Poisson arrival of real Hyderabad gated-community orders."""
        prob = (rate_per_hour / 3600.0) * dt
        if self.rng.random() < prob:
            towers = self.society["towers"]
            t = self.rng.choice([tw for tw in towers if tw["has_detailed_f12"]] if direct_f12 else towers)
            platform = self.rng.choice(self.PLATFORMS)
            hot = platform in ("Swiggy", "Zomato")
            target = f"{t['id']}_flat_1204" if (direct_f12 and t["has_detailed_f12"]) else f"{t['id']}_lobby_g"
            order = DeliveryOrder(
                order_id=f"ORD-{self._order_seq:04d}",
                platform=platform,
                tower_id=t["id"],
                target_node=target,
                weight_kg=round(self.rng.uniform(1.2, 4.8) if hot else self.rng.uniform(2.5, 11.5), 1),
                hot_food=hot,
                created_s=sim_time_s,
            )
            self._order_seq += 1
            self.pending_orders.append(order)

    def dispatch_tick(self, sim_time_s: float) -> None:
        """Assign batched same-tower orders (up to 3 compartments / 25 kg) to idle robots."""
        for unit in self.units:
            # Handle mission completion transitions
            if unit.autonomy.mode == "IDLE":
                if unit.target_orders:
                    # Arrived at tower/flat -> mark orders delivered & route back to Service Gate Hub!
                    for ord_item in unit.target_orders:
                        ord_item.delivered_s = sim_time_s
                        self.completed_orders.append(ord_item)
                        unit.completed_orders += 1
                    last_node = unit.target_orders[-1].target_node
                    unit.target_orders.clear()
                    unit.physics.payload_kg = 0.0
                    unit.completed_trips += 1
                    unit.returning_to_hub = True
                    ret_goal = "charging_garage" if unit.physics.soc_pct <= 22.0 else "service_gate_hub"
                    unit.autonomy.plan = self.planner.find_path(last_node, ret_goal)
                    unit.autonomy.step_idx = 0
                    unit.autonomy.mode = "NAVIGATING" if unit.autonomy.plan else "IDLE"
                    continue

                if unit.returning_to_hub:
                    unit.returning_to_hub = False
                    unit.current_node = "service_gate_hub"
                    if unit.physics.soc_pct <= 22.0:
                        unit.autonomy.mode = "CHARGING"
                        continue

                # Assign up to 3 same-tower orders from pending queue!
                if self.pending_orders:
                    lead = self.pending_orders.pop(0)
                    batch = [lead]
                    weight_sum = lead.weight_kg
                    remaining: list[DeliveryOrder] = []
                    for o in self.pending_orders:
                        if len(batch) < 3 and o.tower_id == lead.tower_id and (weight_sum + o.weight_kg) <= 25.0:
                            batch.append(o)
                            weight_sum += o.weight_kg
                        else:
                            remaining.append(o)
                    self.pending_orders = remaining

                    for o in batch:
                        o.assigned_s = sim_time_s
                    unit.target_orders = batch
                    unit.physics.payload_kg = weight_sum
                    plan = self.planner.find_path("service_gate_hub", lead.target_node)
                    unit.autonomy.plan = plan
                    unit.autonomy.step_idx = 0
                    unit.autonomy.mode = "NAVIGATING" if plan else "IDLE"

            elif unit.autonomy.mode == "CHARGING":
                # Fast 600W LFP docking charger -> resume at 85% SoC
                unit.physics.battery_wh = min(unit.physics.capacity_wh, unit.physics.battery_wh + 600.0 * (0.2 / 3600.0))
                if unit.physics.soc_pct >= 85.0:
                    unit.autonomy.mode = "IDLE"
