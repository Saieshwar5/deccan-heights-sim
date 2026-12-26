# DeccanHeights_Sim + HydBot-4W — Master Execution, Simulation & Robot Training Plan

This document preserves every architectural decision, market thesis, virtual-world realism plan, Sim-to-Real robot training playbook, hardware build roadmap, and GPU sizing guide developed for building **camera-first autonomous service robots for Indian high-rise gated communities (West Hyderabad reference).**

---

## 1. Core Business & Engineering Thesis (India Gated Communities)

- **Target Beachhead:** Medium-to-large high-rise gated societies (`1,000–3,000+` flats, 15–30 acres) in West Hyderabad (HITEC City, Kokapet, Puppalaguda, Narsingi, Kondapur), Bengaluru, Pune, and Mumbai—modeled on *My Home Bhooja/Avatar*, *Aparna Zenon*, and *Prestige High Fields* plus **Telangana G.O. Ms. No. 168 & NBC 2016** norms.
- **Why Gated Societies Win First in India:**
  1. High resident willingness to pay for privacy, security, and keeping hundreds of external delivery riders out of residential corridors and basements.
  2. Controlled, repeatable private infrastructure (80% vehicle-free podiums, continuous basements, service lifts, MyGate/NoBrokerHood security gates, DG-backed charging).
  3. **One Core Brain → Multiple Paid Services:** The exact same camera-first navigation stack powers:
     - **6 PM – 10 PM:** `HydBot-4W` Door-to-door Swiggy / Zomato / Blinkit / Zepto / Gate-Supermarket delivery (3 stacked bays).
     - **11 PM – 5 AM:** `CleanBot-4W` Podium & Floor-12 corridor wet-scrubbing + `GuardBot-CAM` 360° perimeter & basement security patrol.
     - **6 AM – 9 AM:** `WasteBot-HD` Cellar `B1` 80 kg segregated garbage hauling to the OWC/STP plant.

---

## 2. HydBot-4W Hardware Philosophy (`50 × 66 × 95 cm` Camera-First 4WS)

![HydBot-4W Concept Render](images/hydbot_4w_concept.jpg)

| Design Choice | Exact Spec | Why It Is Essential in Indian High-Rises |
| :--- | :--- | :--- |
| **Slim Rounded Rectangle** | `50 cm W × 66 cm L × 95 cm H` | Clears `105 cm` service lift doors by `+55 cm`, `85 cm` passenger lifts by `+35 cm`, and leaves `+92 cm` passing gap for humans in `1.8 m` corridors cluttered with shoe racks. |
| **Bidirectional 4-Wheel Steering (4WS)** | Front Stereo + Rear Stereo + Left/Right BEV + 4 independent steered hub wheels | **Never spins 180° inside narrow service lifts** (glides forward in, reverse out!) and never leaves black skid marks on polished marble/granite (non-marking grey TPR 10-inch tires). |
| **Ultra-Low Center of Gravity** | `29 cm` empty / `36 cm` loaded (`48V 25Ah` LFP battery + motors in bottom `25 cm`) | Achieves **`4.57×` static tip-over safety factor** on steepest Indian `1:8` (`7.13°`) basement ramps + `75 mm` ground clearance for `7.5 cm` speed breakers. |
| **Camera-First + Ultrasonic Safety Shield** | 6 hardware-synced global-shutter cameras + 200 Hz IMU + 4 encoders + 8 bumper ultrasonics | Cuts ₹1.5L LiDAR cost (~₹1.97L total India BOM), bridges `100k lux ↔ 150 lux ↔ 2 lux` ramp/blackout HDR swings via VIO, while `< 20 ms` deterministic ultrasonics catch frameless glass lobby doors invisible to cameras. |

---

## 3. Virtual World Realism Roadmap (The 3 Levels — Never Reinvent Physics or Ray-Tracing!)

We explicitly separate our simulation stack into **3 fidelity levels** so we use each engine for what it is best at:

| Level | Fidelity & Engine | What It Solves | Current Status |
| :--- | :--- | :--- | :--- |
| **Level 1: Greybox / Logic & Chaos Lab** | Pure Python spatial-hash engine (`living_world.py`, `scenario_fuzzer.py`) + GPU WebGL2 preview (`docs/deccan_heights_3d_sim.html`) | 100× faster than GPU engines on cheap CPUs: 1,000+ agent crowd physics, 100-scenario Monte Carlo chaos fuzzing (`71,900` agents), fleet sizing, battery/thermal ROI, non-pixel RL social-navigation training. | **BUILT & VERIFIED** (`16/16` suites, `89%` hardened pass across 12 chaos events). |
| **Level 2: True Photorealistic 3D World** | **Blender 4.x + NVIDIA Isaac Sim (OpenUSD RTX) / Gazebo Harmonic + ROS 2** | Real carved 1:10 basement ramp tunnels, enclosed B1 ceilings/pipes/tube-lights, recessed tower balconies, real high-poly Indian vehicles (Creta/Swift/Innova/Activa/Auto/Tanker), rigged Mixamo walking humans, ray-traced glass & wet-granite reflections, exact ROS 2 SITL. | **Scaffolding BUILT** (`deccan_heights.usda`, `deccan_heights_replicator.py`, 24-actor Gazebo SDF, 4 URDFs, ROS 2 `hydbot_sim`). **Next:** swap proxy `.obj` meshes for high-poly USD Indian cars + rigged humans on an RTX GPU. |
| **Level 3: Real-to-Sim Photorealistic Twin** | **3D Gaussian Splatting (`Nerfstudio` / `PostShot` / NVIDIA `3DGRUT` NuRec) → Isaac Sim** | Walk 1 real West Hyderabad society for 15–20 min with a phone/Insta360 → reconstruct 98%-real 3D environment (real paver stains, wet reflections, real B1 pillars) → drop dynamic 3D robots, SUVs, kids & rain inside it! | **PLANNED (Phase 2)** — fastest path to production camera realism. |

---

## 4. Complete Robot Training Playbook (Best Mix for Cheap, Reliable, Better Robots)

### 4.1 The Exact Sim vs. Real Training Split (By Sub-Brain)

| Sub-Brain | Launch Mix (Months 1–3) | Mature Mix (Month 6+) | Concrete Scale |
| :--- | :---: | :---: | :--- |
| **Camera Vision (Detection & Segmentation)** | **70% Photorealistic Sim + 30% Real** *(on pretrained backbone)* | **30% Sim + 70% Real** | `50k` synthetic RTX/3DGS frames + `5k–10k` real Hyderabad push-cart frames |
| **Metric Depth & Puddle/Glass Geometry** | **75% Pretrained + Sim / 25% Real** | **50% Sim / 50% Real** | `30k` sim depth pairs + 3–5 hrs LiDAR push-cart distillation |
| **Local Social Driving & Crowd Weaving** | **85% Sim (RL + Imitation) / 15% Real Teleop** | **60% Sim Chaos / 40% Real DAgger** | `100k+` simulated chaos km + `30–50` hrs real smooth teleop demos |
| **Localization / Stereo VIO** | **50% Sim HDR Stress / 50% Real Calibration** | **30% Sim / 70% Real Logs** | `100` HDR/blackout sim runs + `20` real ramp & cellar loops |
| **Life-Safety Shield (8 Ultrasonics + E-Stop)** | **0% AI — 100% Deterministic `< 20 ms` Rules** | **0% AI** | Independent STM32/ESP32 controller overriding all AI |

### 4.2 The 9 Training Methods to Combine
1. **Transfer Learning / Pretrained Backbones (Day 1):** Start from `YOLOv8-Nano` / `RT-DETR-Nano`, `DINOv2`, `DepthAnything V2`, `SAM 2` (never train vision from random weights).
2. **Synthetic Data + Aggressive Domain Randomization (Day 1):** Randomize `20–100k lux`, glare, rain streaks, lens blur, friction $\mu \in [0.18, 0.95]$, payload `0–25 kg`, motor latency `15–80 ms`, and all 12 Indian chaos events.
3. **Teacher–Student Auto-Labeling & LiDAR-to-Camera Distillation:**
   - Run heavy `GroundingDINO + SAM 2` offline in the cloud to auto-label `10k` real push-cart frames → train tiny `4 ms` Jetson TensorRT INT8 student models.
   - Mount **ONE** reference 3D LiDAR *only on the data push-cart* (never on production robots!) to distill millimeter depth into cheap ₹2,500 stereo cameras.
4. **Imitation Learning / Behavior Cloning (BC):** Warm-start smooth driving from `30–50` hrs of calm human teleop demonstrations (eliminates jerky RL motion & sambar spills).
5. **DAgger / Remote Teleop Data Flywheel:** 1 remote human operator supervises 5–20 live pilot robots via `< 250 ms` WebRTC; every 10-second rescue is auto-saved as a gold recovery clip + converted into a permanent Monte Carlo chaos test.
6. **Curriculum RL + Hard-Seed Replay:** Train local social-navigation policies in simulation starting easy → `1,000+` agents → focused replay on the hardest failed Monte Carlo seeds (`campaign_report.json`) + multi-body mass/width randomization.
7. **Hard-Negative / Active Learning Mining:** Discard 95% of boring hallway frames; train selectively on the 5% frames where vision disagreed with ultrasonics or had low confidence.
8. **Shadow Mode Validation:** Run new v2 AI models silently alongside proven v1 on real pilot robots before promoting to live wheel control.
9. **Dual-System AI (Fast Reflex + Slow VLM):** System 1 (`20–30 Hz` Jetson YOLO + VIO + RL + Ultrasonic Shield) handles 98% of driving offline; System 2 (lightweight VLM waking only if stuck `> 5 s`) handles India's weird open-world long tail (festival pandals, construction, guards waving detours).

> **Golden Validation Rule:** Train on mixed Synthetic + Real data, **but ALWAYS evaluate on a 100% REAL held-out Hyderabad test set** that the model never saw during training.

---

## 5. Step-by-Step 5-Phase Execution Plan (~₹2.5L – ₹3.5L Total to Pilot!)

- **Phase 1 (Weeks 1–2 | ₹0 Hardware — Software Completion):**
  - Build `sim_core/rl_env.py` + `training/train_nav_policy.py` (Imitation + Curriculum RL to push 100-seed Monte Carlo pass rate from `89% → 98%+`).
  - Build `training/train_vision_jetson.py` + `training/auto_label_pushcart.py` (YOLOv8n + TensorRT INT8 + GroundingDINO/SAM 2 auto-labeling).
  - Build real architectural **Blender 4.x builder** (carved 1:10 ramps, enclosed B1 ceiling/lights, recessed balconies, asset drop slots) + `hardware/hydbot_4w_build_manual.md` (full ₹45k push-cart + ₹1.97L robot wiring & BOM).
- **Phase 2 (Weeks 3–4 | ~₹45k–₹55k — Hyderabad Sensor Push-Cart):**
  - Mount `Jetson Orin Nano 8GB` + `2× hardware-synced global-shutter stereo cameras + IMU` + battery on a ₹3,000 aluminum trolley at `95 cm` height.
  - Walk 2–3 real West Hyderabad societies across Noon, Sunset, Monsoon/Wet, 8 PM rush, Cellar B1, and Service Lifts → record `20k` real frames + ROS 2 `.mcap` VIO logs + 15-min **3D Gaussian Splat** video.
  - **Go/No-Go Gate:** Achieve `> 92%` real detection accuracy and `< 5 cm` real ramp VIO drift on Jetson before fabricating any chassis!
- **Phase 3 (Weeks 5–10 | ~₹1.8L–₹2.2L — Physical Prototype Mule #1):**
  - Reuse the exact Phase 2 Jetson & cameras onto the `50 × 66 × 95 cm` 4WS chassis (`48V 25Ah LFP`, 10-inch non-marking grey TPR wheels, 3 solenoid-locked bays with load cells, IP54 monsoon visors, independent STM32 8-ultrasonic safety shield).
  - Deploy exact ROS 2 stack (`exports/ros2_ws/src/hydbot_sim`) and verify ramp climbing (`25 kg`), zero-skid marble turns, speed-breaker zero-spill cup test, and glass-door ultrasonic stops.
- **Phase 4 (Months 3–4 | 1 West Hyderabad Pilot Society — Gate → Tower Lobby):**
  - Free 60-day pilot solving RWA's #1 pain point (keeping external riders out of towers). Zero lift wiring needed initially!
  - Security loads Bay 2 (`< 10 s`) → autonomous delivery to Tower Lobby → WhatsApp/MyGate OTP unlock → remote teleop DAgger flywheel drops interventions from `1/3 trips` → `< 1/40 trips`.
- **Phase 5 (Months 5–6 | Full Gate → Flat 1204 & 3× Multi-Robot Revenue):**
  - Add Service Lift dry-contact IoT hall-call integration with Kone/Otis/Schindler AMC (`open_rmf_building.yaml`) for full doorstep delivery (bidirectional 0°-spin exit).
  - Deploy `CleanBot-4W` (overnight scrubbing) + `WasteBot-HD` (morning B1 bin hauling) on the exact same brain to triple recurring monthly RaaS revenue per society.

---

## 6. Laptop GPU vs. Cloud Burst Guide

- **4 GB GTX/RTX Laptop:** Run Blender, Gazebo + ROS 2, fast Python swarm/RL, and small `YOLOv8n` locally. Rent a **24 GB RTX 4090 cloud GPU (~₹40–₹70/hr on Vast.ai / RunPod)** for 3–5 hrs (~₹250 total!) whenever rendering 20k Isaac Sim RTX frames or training a full-society 3D Gaussian Splat.
- **8 GB RTX Laptop (e.g., RTX 4060/4070):** Runs Blender, Gazebo, UE5, modular-zone Isaac Sim, and zone-level 3D Gaussian Splatting locally; use cloud RTX only for giant overnight sweeps.
- **12–16 GB RTX Laptop (e.g., RTX 4080/4090):** Runs the entire stack—including full Isaac Sim RTX Replicator & Isaac Lab RL—locally.
