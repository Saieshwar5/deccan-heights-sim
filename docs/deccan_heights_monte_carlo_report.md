# DeccanHeights_Sim v3 — 1,000+ Agent Living World & 100-Scenario Monte Carlo Chaos Report

> [!IMPORTANT]
> This report documents the **full simulation-driven robotics loop** on a 20-acre West Hyderabad high-rise gated community (`290 m × 280 m`, 8 towers × 30 floors = 1,920 flats): spawning up to **1,250 simultaneous living agents** + **24 mixed robots (4 robot bodies driven by ONE core camera-first navigation brain)**, running **100 randomized Indian chaos scenarios**, diagnosing real collision failure modes automatically, hardening the autonomy stack, and exporting synchronized **640×360 RGB / Metric Depth / 16-Class Semantic YOLOv8 & COCO datasets**, **512×512 PBR assets**, **24-actor Gazebo Harmonic worlds**, and **NVIDIA Isaac Sim Replicator scripts**.

---

## 1. System Architecture — One Core Brain, Four Robot Bodies, Thousands of Living Agents

```mermaid
flowchart LR
    A["Parametric 20-Acre Hyderabad Spec<br/>(society_master_spec.json)"] --> B["Living 1,000+ Agent Swarm<br/>(SpatialHashGrid O(N) Engine)"]
    A --> C["Procedural Random Chaos Fuzzer<br/>(12 Indian Stress Events × 100 Seeds)"]
    B --> D["Unified Camera-First Navigation Brain<br/>(6 Cams + VIO + 8 Ultrasonics + A* + RMF)"]
    C --> D
    D --> R1["12× HydBot-4W<br/>Door-to-Door Delivery"]
    D --> R2["4× CleanBot-4W<br/>Podium & F12 Scrubber"]
    D --> R3["4× WasteBot-HD<br/>80kg Cellar B1 → OWC"]
    D --> R4["4× GuardBot-CAM<br/>360° Night Patrol"]
    A --> E["Multi-Engine Realism Exports<br/>WebGL2 GPU · Gazebo 24-Actor · ROS 2 · Isaac Sim"]
    B --> F["640×360 Synthetic Vision Pipeline<br/>RGB + Metric Depth + 16-Class Semantic + YOLOv8/COCO"]
```

---

## 2. 100-Scenario Monte Carlo Chaos Campaign — Real Simulation-Driven Engineering Proof

Running **100 randomized West Hyderabad chaos scenarios (`seeds 1000..1099`, 240 simulated seconds each)** across all 4 CPU cores simulated **71,900 living agents** (residents, darting kids, Indian SUVs, Swiggy/Zomato scooters, stray dogs, housekeeping trolleys, security guards) interacting with **2,399 mixed robot instances**:

### Before vs. After Hardening (Same Exact 100 Random Seeds!)

- **What Run #1 (Baseline) Caught Automatically:**
  1. Fast `3.6–3.7 m/s` scooters & SUVs on the south driveway (`y = 18..20 m`) moved `0.9 m/tick` and struck robots waiting at `v = 0.0` mid-lane (`WATER_TANKER_FIRE_LANE` dropped to `33.3%` pass rate with `61` collisions).
  2. Two delivery bots exited the Tower 1 Floor 12 Service Lift simultaneously (`0.34 m` apart) because the lift cabin lock released before the narrow corridor landing cleared.
- **What We Hardened in Run #2:**
  1. Wired reciprocal human-driver / scooter visibility of waist-high glowing robots + realistic slow-down & steer-around yield physics.
  2. Expanded robot tactical spatial-hash lookahead bubble from `4.5 m` → `6.0 m` for fast `3.7 m/s` vehicles.
  3. Unified Tower 1 & Tower 5 vertical Service Lift + Floor 12 corridor landing into a single conflict-free mutex (`vertical_lift_f12_T1` / `T5`).

| Campaign Metric (100 Randomized Chaos Scenarios) | Run #1 Baseline | Run #2 Hardened | Delta |
| :--- | :---: | :---: | :---: |
| **Scenarios Passed (0 Collisions + Mission SLA)** | **49 / 100 (49.0%)** | **89 / 100 (89.0%)** | **+40.0 pts (+82%)** |
| **Total Collisions (across 71,900 agents × 2,399 robots)** | **115** | **14** | **-87.8% collisions** |
| **Near-Misses Safely Avoided** | 89,652 | **96,294** | **99.985% safe close-encounter rate** |
| **P95 Curry Spill Risk (0–100)** | 42.8 | **30.9** | **-27.8% smoother braking** |
| **P95 VIO Drift (Ramp HDR + B1 Blackouts)** | 7.1 cm | **7.1 cm** | Well inside 20 cm budget |
| **Average Fleet Energy Efficiency** | 21.40 Wh/km | **21.38 Wh/km** | ~55 km / 1.2 kWh LFP charge |
| **Total Multi-Robot Work Completed** | 2,027 orders · 74,675 m² | **1,949 orders · 69,551 m² cleaned · 367 waste bins · 2,606 patrols** | Full 4-role society coverage |

### Per-Chaos-Event Survival Breakdown (All 12 Indian Stressors)

| Chaos Event | Episodes (`n`) | Baseline Pass % | Hardened Pass % | Hardened Collisions | Avg Chaos Reroutes |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `FESTIVAL_TENT_BLOCKAGE` (South Podium Pandal) | 25 | 48.0% | **96.0%** | 2 | 5.7 |
| `CELLULAR_TOWER_GLITCH` (30s Full Offline Autonomy) | 18 | 66.7% | **94.4%** | 1 | 1.4 |
| `SWIGGY_SCOOTER_JAM_GATE` (6 Crooked Riders at Hub) | 30 | 43.3% | **93.3%** | 3 | 1.1 |
| `BLIND_REVERSING_SUV_WAVE` (B1 Reversing Cars + Glare) | 28 | 46.4% | **92.9%** | 3 | 1.0 |
| `BROKEN_SERVICE_LIFT_T1` (Auto Smart-Locker Fallback) | 24 | 41.7% | **91.7%** | 3 | 2.9 |
| `STRAY_DOG_PACK_DART` (Fast Erratic Dogs at Speed Breakers) | 36 | 50.0% | **91.7%** | 4 | 1.0 |
| `WET_LOBBY_MOP_SIGN` (Ultra-Slick Granite $\mu = 0.19$) | 34 | 52.9% | **91.2%** | 5 | 1.6 |
| `CURIOUS_KIDS_SURROUND` (Darting Kids Near Park & Lobbies) | 31 | 41.9% | **90.3%** | 4 | 2.1 |
| `WATER_TANKER_FIRE_LANE` (12,000L Tanker Blocking Fire Lane) | 39 | 33.3% | **89.7%** | 4 | 1.5 |
| `OPEN_SUV_BOOT_PROTRUSION` (0.9m Overhang in B1 Aisle) | 33 | 57.6% | **87.9%** | 5 | 1.7 |
| `FALSE_FIRE_ALARM_DRILL` (Mid-Shift Emergency Lane Clear) | 30 | 66.7% | **86.7%** | 4 | 1.1 |
| `DG_POWER_CUT_B1_BLACKOUT` (2 lux B1 Blackout + LEDs) | 27 | 40.7% | **85.2%** | 4 | 1.4 |

> [!TIP]
> The 11 remaining hard edge-case seeds (accounting for all 14 collisions) are ranked and archived in `exports/monte_carlo/campaign_report.json` under `top_10_hardest_stress_episodes` so you can replay them deterministically to train an RL local avoidance policy or tune Nav2 costmaps!

---

## 3. High-Realism 640×360 Synthetic Vision Dataset Gallery (YOLOv8 + COCO)

Below is the contact sheet generated directly by `sim_core/dataset_generator.py` (`40` synchronized frames, `296` pixel-exact bounding boxes across `16` West Hyderabad classes — RGB | Metric Depth | 16-Class Semantic Mask):

![DeccanHeights_Sim 640x360 Synthetic Vision Dataset Gallery — Synchronized RGB, Metric Depth & 16-Class Semantic Segmentation](images/synthetic_vision_dataset_gallery.png)

---

## 4. Complete Generated Assets & Engine Exports

- **GPU WebGL2 3D Digital Twin v3:** [`docs/deccan_heights_3d_sim.html`](deccan_heights_3d_sim.html) — Hardware-instanced 3D rendering of up to `1,250` live agents + `24` mixed robots + 1-click Random Chaos Generator + real GLSL Depth & Semantic First-Person Robot Stereo POV.
- **HD PBR Textures & 3D Meshes:** `42` total PBR PNG maps (`24` standard + `18` 512×512 HD maps) and `22` reusable multi-part 3D `.obj`/`.mtl` meshes (`tower_30f_modular`, `water_tanker_truck`, `festival_tent_pandal`, `security_boom_gate`, `resident_pedestrian`, `playing_child`, `stray_dog`, `housekeeping_trolley`, `palm_tree`, `hydbot_4w_body`, `cleanbot_4w`, `wastebot_hd`, `guardbot_cam`, `indian_suv`, `parked_scooter`, etc.).
- **4 Multi-Robot URDFs:** `hydbot_4w.urdf`, `cleanbot_4w.urdf`, `wastebot_hd.urdf`, `guardbot_cam.urdf`.
- **Living Dynamic Gazebo Harmonic World:** `exports/gazebo/deccan_heights_living_actors.sdf` (`363` models + `24` looping animated `<actor>` pedestrians/kids/SUVs/scooters/dogs + 6 system plugins).
- **NVIDIA Isaac Sim Replicator Script:** `exports/isaac_usd/deccan_heights_replicator.py` (drop-in script to generate 10,000+ RTX ray-traced frames with randomized lux `20..100k`, wet granite roughness `0.03..0.85`, and dynamic Indian clutter).
