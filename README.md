# DeccanHeights_Sim + HydBot-4W — West Hyderabad Living Society Simulation & Autonomous Robot Platform

A full-stack **20-acre West Hyderabad high-rise gated community virtual proving ground** (`290 m × 280 m`, 8 towers × 30 floors = 1,920 flats) and **camera-first, bidirectional 4-wheel steering (`HydBot-4W`) multi-robot autonomy platform** — built to bridge fast 1,000+ agent Monte Carlo chaos testing, synthetic YOLOv8/COCO vision pipelines, ROS 2 + Gazebo Harmonic + Open-RMF software-in-the-loop, and NVIDIA Isaac Sim OpenUSD / Real-to-Sim 3D Gaussian Splatting workflows.

![HydBot-4W Industrial Concept Render](docs/images/hydbot_4w_concept.jpg)

---

## Core Strategy & Planning Docs (`docs/`)

All architectural blueprints, simulator realism plans, robot training mixes, and hardware roadmaps live right inside [`docs/`](docs/):

- **[`docs/MASTER_EXECUTION_AND_TRAINING_PLAN.md`](docs/MASTER_EXECUTION_AND_TRAINING_PLAN.md)** — Complete 5-phase execution plan (~₹2.5L–₹3.5L to first Hyderabad pilot), Level 1→2→3 photorealistic virtual world roadmap (Greybox → Blender/UE5/Isaac Sim → 3D Gaussian Splatting), exact Sim vs. Real training mix per sub-brain, all 9 robot training methods, and laptop GPU vs. ₹40/hr cloud burst guide.
- **[`docs/hyderabad_virtual_society_blueprint.md`](docs/hyderabad_virtual_society_blueprint.md)** — Master architectural & civil-code blueprint modeled on West Hyderabad gated communities (*My Home Bhooja/Avatar*, *Aparna Zenon*, *Prestige High Fields*) & Telangana G.O. Ms. No. 168 / NBC 2016 standards.
- **[`docs/deccan_heights_monte_carlo_report.md`](docs/deccan_heights_monte_carlo_report.md)** — Full 100-scenario Monte Carlo chaos fuzzing analysis (`71,900` living agents, `2,399` mixed robots, Before `49%` vs. Hardened `89%` pass rate, `-87.8%` collisions) + 12-panel synthetic vision contact sheet.
- **[`docs/deccan_heights_3d_sim.html`](docs/deccan_heights_3d_sim.html)** — Zero-dependency standalone **GPU WebGL 2.0 3D Digital Twin v3** (open directly in any browser to inspect 1,000+ live agents, 24 mixed robots, 12 live Indian chaos toggles, GLSL RGB/Depth/Semantic first-person robot camera, and `WASD` Manual Teleop).
- **[`docs/HYDBOT_DATASET_V1_REPORT.md`](docs/HYDBOT_DATASET_V1_REPORT.md)** — Complete Step 1 real-world + synthetic **14-class `HydBot_4W_YOLOv8_Dataset_v1`** audit report (`3,316` clean verified images, `11,620` sanitized bounding boxes across 7 real open-source Indian/robotics datasets + 120 synthetic Hyderabad edge cases, `0` synthetic leakage in Val/Test).

---

## Real-World + Synthetic 14-Class Training Dataset v1 (QA Proof)

![HydBot-4W Real+Synthetic Dataset v1 Visual QA Gallery](docs/images/hydbot_dataset_v1_qa_gallery.png)

![HydBot-4W Unified 14-Class Bounding Box Distribution](docs/images/hydbot_dataset_v1_class_chart.png)

---

## Synthetic Vision Dataset Gallery (`640×360` RGB | Metric Depth | 16-Class Semantic)

![DeccanHeights_Sim 640x360 Synthetic Vision Dataset Gallery](docs/images/synthetic_vision_dataset_gallery.png)

---

## Repository Structure

```text
deccan_heights_sim/
├── config/
│   ├── society_master_spec.json         # Parametric 20-acre layout (Cellar B1, Podium G, Floor 12)
│   ├── asset_catalog.json               # 14 reusable 3-layer modular smart assets (Collision + PBR + Semantic)
│   └── hydbot_4w_spec.json              # 50×66×95 cm HydBot-4W hardware spec & ₹1.97L India BOM
├── data_pipeline/
│   ├── gather_datasets.py               # Multi-source open-licensed Indian & ground-robot dataset harvester (7 HF + synthetic)
│   └── build_training_dataset.py        # 8-step cleaning, dHash dedup, 14-class remapping, stratified YOLOv8/COCO & QA packager
├── training/
│   ├── Train_HydBot_YOLOv8_Colab.ipynb  # 1-click Google Colab Free T4 GPU YOLOv8 training & Jetson ONNX export notebook
│   └── train_hydbot_yolov8.py           # 1-command local GeForce GPU training + ONNX export CLI
├── docs/
│   ├── MASTER_EXECUTION_AND_TRAINING_PLAN.md
│   ├── HYDBOT_DATASET_V1_REPORT.md      # Complete Step 1 dataset cleaning & 14-class audit report
│   ├── hydbot_dataset_v1_summary.json   # Machine-readable audit & class-weight summary
│   ├── hyderabad_virtual_society_blueprint.md
│   ├── deccan_heights_monte_carlo_report.md
│   ├── deccan_heights_3d_sim.html       # Standalone GPU WebGL2 3D Digital Twin v3
│   └── images/                          # Concept render, dataset QA proof gallery & class chart
├── generator/
│   ├── build_assets.py                  # 24 standard PBR PNGs + 10 core 3D .obj/.mtl meshes
│   ├── build_advanced_assets.py         # 18 HD 512×512 PBR PNGs + 12 multi-part 3D .obj/.mtl meshes
│   ├── build_all.py                     # Gazebo SDF 1.9, HydBot URDF, Isaac OpenUSD, Open-RMF graph, metrics
│   ├── build_dynamic_worlds.py          # 24-actor Gazebo Harmonic world, 3 extra robot URDFs, Isaac Replicator
│   └── build_ros2_pkg.py                # Colcon-ready ROS 2 `hydbot_sim` + Nav2 + RTAB-Map + Open-RMF
├── sim_core/
│   ├── physics.py                       # 4WS zero-scrub kinematics, wet-granite slip, ramp gravity, curry spill meter, LFP thermal
│   ├── perception.py                    # 6-cam FOV, 1:10 HDR ramp auto-exposure lag, VIO bridge, 8x ultrasonic glass guard
│   ├── autonomy.py                      # Multi-level A* (B1/G/F12), bidirectional 0°-spin lift exit, fire-alarm override
│   ├── fleet_manager.py                 # Single-role 3-bay tower batching & auto-charging dispatcher
│   ├── living_world.py                  # SpatialHashGrid O(N) 1,000+ living-agent society engine + 12 Indian chaos events
│   ├── multi_robot_fleet.py             # ONE core brain driving 4 robot bodies (Delivery, Cleaning, Waste, Security)
│   ├── run_benchmarks.py                # 6 deterministic Hyderabad stress benchmarks
│   ├── scenario_fuzzer.py               # Multi-core 100-scenario Monte Carlo random chaos fuzzer
│   └── dataset_generator.py             # 640×360 RGB + Metric Depth + 16-class Semantic + YOLOv8 & COCO exporter
├── exports/
│   ├── assets/                          # 42 PBR PNG maps + 22 reusable 3D .obj/.mtl models
│   ├── gazebo/                          # deccan_heights_b1_podium.sdf + deccan_heights_living_actors.sdf (24 actors)
│   ├── isaac_usd/                       # deccan_heights.usda + deccan_heights_replicator.py
│   ├── robot/                           # hydbot_4w.urdf, cleanbot_4w.urdf, wastebot_hd.urdf, guardbot_cam.urdf
│   ├── rmf/                             # deccan_heights_traffic_graph.json (B1/G/F12)
│   ├── ros2_ws/src/hydbot_sim/          # Complete ROS 2 launch + Nav2 + RTAB-Map + Open-RMF configs
│   ├── benchmarks/                      # Deterministic 6-scenario benchmark report
│   ├── monte_carlo/                     # 100-scenario baseline & hardened campaign reports + seed catalog
│   └── synthetic_dataset_v2/            # 40× 640×360 RGB/Depth/Semantic frames + 296 YOLOv8 & COCO boxes
└── tests/
    └── verify_exports.py                # 16-suite end-to-end automated verification harness
```

---

## Verified Simulation Highlights

- **16/16 End-to-End Automated Verification Suites Passing** (`python3 tests/verify_exports.py`).
- **Physical Safety Margins (`HydBot-4W`, `50 × 66 × 95 cm`):** `+55 cm` service lift door clearance, `+35 cm` passenger lift door clearance, `+92 cm` human passing room in cluttered `1.8 m` Floor 12 corridors, **`4.57×`** loaded tip-over safety factor on steepest `1:8` Indian ramps.
- **6/6 Deterministic Stress Scenarios:** `0 collisions`, `90 orders/hr` effective peak 8 PM rush throughput (7 robots w/ 3-bay batching), `679` monsoon reflective-puddle stereo overrides, `4.2 cm` max VIO drift across 1:10 HDR ramps, ultrasonic frameless-glass lobby stops, and bidirectional `0°`-spin lift exits.
- **100-Scenario Multi-Core Monte Carlo Chaos Campaign (`71,900` living agents, `2,399` mixed robots across 12 random Indian chaos events):**
  - **Run #1 Baseline:** `49.0%` pass rate (`115` collisions) — caught driveway vehicle strike & F12 lift-door race conditions.
  - **Run #2 Hardened:** **`89.0%` pass rate (`14` collisions — `-87.8%` collision reduction across `96,294` avoided near-misses = `99.985%` close-encounter safety)**, delivering `1,949` orders, cleaning `69,551 m²`, hauling `367` waste bins, and logging `2,606` security patrol checkpoints.

---

## Quick Start

Zero third-party dependencies beyond Python 3.10+ and Pillow (`PIL`):

```bash
# 1. Regenerate all 42 PBR textures, 22 3D meshes, Gazebo/Isaac/ROS 2 exports & 4 robot URDFs
python3 generator/build_assets.py
python3 generator/build_advanced_assets.py
python3 generator/build_all.py --seed 42 --monsoon
python3 generator/build_dynamic_worlds.py
python3 generator/build_ros2_pkg.py

# 2. Run 6 deterministic benchmarks + 40-frame 640x360 YOLOv8/COCO synthetic dataset pipeline
python3 sim_core/run_benchmarks.py
python3 sim_core/dataset_generator.py --frames 40

# 3. Run 100-scenario multi-core Monte Carlo random chaos campaign (1,000+ living agents)
python3 sim_core/scenario_fuzzer.py --scenarios 100 --workers 4 --duration 240

# 4. Run full 16-suite verification
python3 tests/verify_exports.py
```

### Launching in ROS 2 + Gazebo Harmonic (Ubuntu Linux)

```bash
cd exports/ros2_ws
colcon build --symlink-install
source install/setup.bash
ros2 launch hydbot_sim deccan_heights_sim.launch.py
```

### Opening in NVIDIA Isaac Sim (RTX GPU)

Load `exports/isaac_usd/deccan_heights.usda` or run `exports/isaac_usd/deccan_heights_replicator.py` inside Isaac Sim (`./python.sh exports/isaac_usd/deccan_heights_replicator.py`) to generate photorealistic RTX ray-traced RGB, Depth, and Semantic frames.
