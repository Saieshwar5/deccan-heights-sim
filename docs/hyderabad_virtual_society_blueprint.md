# Virtual Hyderabad High-Rise Gated Society — Master Blueprint (`DeccanHeights_Sim`)

> **Goal:** Design a realistic, engineering-accurate **medium-to-large Hyderabad high-rise gated community** virtual world capable of simulating **delivery, basement/podium cleaning, night security patrol, and waste-towing robots** across real Indian conditions—built modularly so the exact same world works for robotics physics/sensor simulation (Gazebo / NVIDIA Isaac Sim / ROS 2 / Open-RMF) and fleet-operations testing.

---

## 1. Real Hyderabad Benchmarks & Civil Engineering Standards

Modern West Hyderabad high-rise societies (HITEC City, Gachibowli, Financial District, Kokapet, Puppalaguda, Narsingi) share a remarkably consistent engineering template driven by Telangana's unlimited FSI, **G.O. Ms. No. 168 (TS-bPASS)**, and **NBC 2016 (National Building Code of India)**.

### Real Hyderabad Reference Communities Studied

| Society | Area | Towers & Height | Flats | Open Space | Key Structural Pattern |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **My Home Bhooja** *(HITEC City)* | 18 acres | 7 towers × 36 fl | ~1,780 | ~80% | Continuous multi-level basements + vehicle-free podium + grand granite lobbies |
| **My Home Avatar** *(Puppalaguda)* | 22.6 acres | 10 towers × 30 fl | ~2,780 | 83.5% | Perimeter driveway + huge central landscaped podium + clubhouse |
| **Prestige High Fields** *(Gachibowli)* | 21.85 acres | 10 towers × 33–34 fl | ~2,356 | ~78% | Continuous podium + basements + strict delivery/service lift separation |
| **Aparna Zenon** *(Puppalaguda)* | 30.15 acres | 14 towers × 3B+G+32 fl | ~3,664 | 75% | 3 continuous cellars + stilt + 86k sq.ft clubhouse + EV charging bays |

### Mandatory Engineering Dimensions (GHMC / HMDA & NBC 2016)
Every dimension in our virtual world will strictly match real Indian construction standards so virtual tests transfer cleanly to real sites:

| Architectural Element | Standard Hyderabad Engineering Spec | Why It Matters for Robots |
| :--- | :--- | :--- |
| **Site Footprint (Recommended)** | **20 Acres (`290 m × 280 m` = 81,200 m²)** | Big enough for 500–700 m round-trips, real battery drain, and multi-robot traffic without killing GPU FPS |
| **Peripheral Fire-Tender Driveway** | **6.0 m – 7.0 m clear width** (9.0 m inner curve radius, 4.5 m height) | Mandatory continuous paved loop around *every* tower—acts as the primary outdoor robot highway |
| **Basement Column Grid ("Cellar")** | **8.0 m × 8.0 m** structural bays (3 cars @ `2.5 m × 5.0 m`), **6.0 m** drive aisles, **2.8 m** clear beam height | Identical repeating columns stress-test LiDAR SLAM drift (*perceptual aliasing*) |
| **Basement Car Ramps** | **1:10 (10%) to 1:8 (12.5%)** slope, **6.0 m** two-way width + 1:20 transition grades | Stress-tests wheel motor torque, battery drain, and tipping stability under 30 kg payload |
| **Accessible Podium Ramps** | **1:12 (8.3%)** slope, **1.5 m** clear width, flat `1.5 m × 1.5 m` landings | Connects driveway/stilt drop-offs to elevated vehicle-free central podium |
| **Speed Breakers** | **60–80 mm high × 350 mm wide** (rubber/concrete) every 50–80 m on perimeter & ramp entries | Tests wheel diameter (8–10 in), ground clearance (≥70 mm), and IMU vibration |
| **Tower Service / Stretcher Lift** | **1.0 m – 1.1 m door width**, `1.6 m × 2.2 m` cabin | Primary vertical path for V2 door-to-door delivery & waste runs |
| **Residential Floor Corridors** | **1.8 m – 2.0 m architectural width** (effectively **1.2 m – 1.4 m** with shoe racks/plants) | Tests tight passing clearance, dynamic yielding, and zero-radius turning |

---

## 2. Recommended Master Layout: `DeccanHeights_Sim`

**Profile:** 20 Acres (`290 m × 280 m`) | **8 High-Rise Towers** (`T1`–`T8`, 30 floors each, ~2,000 flats) | **80% Vehicle-Free Central Podium** | **Continuous Underground Cellar (`B1`)** | **Clubhouse + Supermarket + Main/Service Gates**

### Top-Down Site Topology (Ground / Podium Level `Z = 0.0 m`)

```mermaid
flowchart TD
    ROAD["External Main Road (30 m Wide)"]
    MG["Main Gate (Residents & Visitors - Boom Barriers)"]
    SG["Service & Delivery Gate (MyGate Hub + Robot Charging Garage + Smart Lockers)"]
    SHOP["Gate Retail Strip (Supermarket, Pharmacy, Cafe)"]

    ROAD --> MG
    ROAD --> SG
    SG --> SHOP

    subgraph SOCIETY["DeccanHeights_Sim — 290 m x 280 m (20 Acres)"]
        direction TB
        RING["Outer 6.5 m Peripheral Fire-Tender Driveway Loop (Pavers + Speed Breakers + B1 Ramp Entry/Exit)"]

        subgraph NORTH["North Tower Wing"]
            T1["Tower 1 (Lobby + Service Lift)"]
            T2["Tower 2 (Lobby + Service Lift)"]
            T3["Tower 3 (Lobby + Service Lift)"]
            T4["Tower 4 (Lobby + Service Lift)"]
        end

        subgraph PODIUM["Central 80% Vehicle-Free Landscaped Podium (2.4 m Interlocking Walkways)"]
            CLUB["Clubhouse & Pool (45,000 sq.ft)"]
            PARK["Central Park, Amphitheatre & Jogging Track"]
            KIDS["Kids Play Zone & Pet Area (High-Caution Slow Zone)"]
            STEPS["Decorative Water Feature & Steps (Deliberate No-Go / Reroute Zone)"]
        end

        subgraph SOUTH["South Tower Wing + Utility Corner"]
            T5["Tower 5 (Lobby + Service Lift)"]
            T6["Tower 6 (Lobby + Service Lift)"]
            T7["Tower 7 (Lobby + Service Lift)"]
            T8["Tower 8 (Lobby + Service Lift)"]
            UTIL["Utility Yard (STP, OWC Waste Composter, DG Yard)"]
        end
    end

    MG --> RING
    SG --> RING
    RING --- NORTH
    RING --- SOUTH
    NORTH --- PODIUM
    SOUTH --- PODIUM
    RING --- UTIL
```

### Vertical 4-Layer Architecture

You do **not** need to render 30 identical empty floors per tower. Modeling **4 high-detail vertical layers** lets us test 100% of horizontal and vertical robotics scenarios at high FPS:

```mermaid
flowchart BT
    B1["Layer 0: Continuous Cellar B1 (Z = -3.6 m)\n- 260 m x 250 m flat epoxy/concrete grid under all 8 towers\n- 8 m x 8 m concrete columns + 400+ parked car bays + EV chargers\n- Basement Mailroom Hub, Waste/OWC Transfer Bay & Fire Doors\n- ZERO GPS & Simulated Cellular Dead Zones"]
    G["Layer 1: Ground & Podium (Z = 0.0 m)\n- 6.5 m Fire-Tender Loop + Speed Breakers + Main/Service Gates\n- 80% Car-Free Podium (paver walkways, 1:12 ramps, kids zone)\n- Reflective Granite Tower Lobbies + Automatic & Manual Glass Doors\n- Gate Supermarket/Pharmacy + Charging Garage"]
    F1["Layer 2A: Representative Residential Floor 1 (Towers T1 & T5, Z = +4.2 m)\n- Connected via Simulated Service Lift (Open-RMF)\n- 8 Flats/floor, 1.8 m vitrified-tile corridor, shoe racks, plants, garbage alcove"]
    F12["Layer 2B: Representative Upper Floor 12 (Towers T1 & T5, Z = +38.0 m)\n- Tests multi-floor lift scheduling, rush-hour waits & lift-shaft Wi-Fi handoff"]

    B1 -- "Two 1:10 Car Ramps + 8 Tower Service Lifts" --> G
    G -- "Simulated Service Lift (T1 & T5)" --> F1
    F1 -- "Simulated Service Lift (T1 & T5)" --> F12
```

---

## 3. What We Must Include Inside the Layout (Physical & Sensor Realism)

To avoid building a "pretty but useless" video game world, every zone must carry **real physical and sensor properties**:

### A. Surface Friction, Vibration & Optical Properties
1. **Basement Epoxy / Concrete (`B1`):** Medium grip when dry, slippery oil/water patches near ramps, dim 150-lux overhead LED lighting with deep shadows behind SUVs.
2. **Interlocking Concrete Paver Blocks (Driveway & Podium):** Subtle periodic bump geometry (`3–5 mm` joints) to test wheel odometry slip and IMU/LiDAR vibration noise.
3. **Polished Granite / Marble Tower Lobbies:** High mirror reflectivity (deliberately breaks naive camera-only depth estimation!), low wet friction (`μ = 0.25`) near mopped areas.
4. **Glass Lobby Doors & Mirrors:** Transparent glass panels that **LiDAR passes straight through**—forcing your robot to rely on **ultrasonic bumpers + camera/frame detection**!
5. **Rain / Water Puddles & Wet Concrete:** Shallow reflective puddles near ramp bottoms and garden sprinklers to test false-obstacle and splash handling.

### B. Real Indian Infrastructure & Functional Zones
- **Main Gate + Service Gate Hub (The Operations Brain):**
  - Security cabin, automated boom barriers, rider drop-off counter, **Smart Parcel Lockers**, and a **6-bay Robot Charging & Staging Garage**.
- **2-Level Basement Connectivity:**
  - Two 1:10 entry/exit ramps (North-East & South-West) with **blind curves + convex safety mirrors**.
  - All 8 tower basement lobbies accessible **without crossing outdoor traffic**—plus realistic **spring-loaded fire doors** (configurable as *auto-open*, *propped open*, or *closed barrier* to test real building constraints!).
- **Utility & Waste Loop (`OWC` / `STP`):**
  - Dedicated service path connecting every tower's basement garbage alcove to the South-East **Organic Waste Composter (OWC) / Garbage Transfer Bay** (for bin-towing robot tests).
- **Network & Localization Zones (Crucial!):**
  - **Outdoor Podium:** Good 4G/5G, degraded GPS ("urban canyon" multipath error of ±5–12 m next to 30-storey towers!).
  - **Basement `B1`:** **Zero GPS** + deliberate **4G/5G dead zones** (testing 100% onboard offline navigation + store-and-forward telemetry).

---

## 4. Complete Real-World Indian Scenario Suite (Stress-Testing Everything)

Before writing robot code, we define **every real scenario** our virtual world will automatically run as scripted benchmark tests across **4 robot roles** (*Delivery, Cleaning, Night Patrol, Waste Towing*):

### Category 1: Dynamic Human & Social Chaos
| Scenario | What Happens in the Sim | What Your Robot Must Prove |
| :--- | :--- | :--- |
| **Curious Kids Crowding** | 2–3 small child agents run up and stand 40 cm in front of the robot for 20 seconds | Smooth stop (zero bump), polite audio alert, patient wait → safe wide reroute or teleop ping |
| **Morning/Evening Rush** | 40+ joggers, elderly walkers (slow), strollers, and dog-walkers on the 2.4 m podium track | Social distance keeping (≥0.6 m), capping speed to ≤1.0 m/s in dense zones, no erratic zig-zagging |
| **Basement Trunk Unloading** | Resident stands behind an open SUV hatchback in a 6 m basement aisle for 90 seconds | Detects person + open boot overhang (above bumper height!), waits politely or takes alternate lane |
| **Lift-Lobby Congestion** | 5 people exit lift at once while robot waits to board *(V2 vertical test)* | Waits outside door sweep zone, yields to exiting humans before entering |

### Category 2: Vehicles, Parking & Obstructions
| Scenario | What Happens in the Sim | What Your Robot Must Prove |
| :--- | :--- | :--- |
| **Blind Reversing Car** | SUV backs out of a basement slot with 2 seconds warning | High-priority collision avoidance + reverse/yield maneuver with zero contact |
| **Illegally Parked Scooters** | Two-wheelers randomly parked along the perimeter driveway or ramp mouth, cutting path width to 1.1 m | Dynamic local replanning; if clear gap < 0.85 m, cleanly pauses and triggers remote operator alert |
| **Festival Pandal / Maintenance Block** | Temporary tent/cones completely block one side of the podium walkway | Global rerouting around the block via alternate podium path or Basement B1 |
| **Speed Breaker & Ramp Climb** | Robot climbs 1:10 ramp + crosses 8 cm speed breaker carrying 25 kg load | No high-centering/belly scrape, no wheelspin, no false LiDAR "wall" trigger when pitched upward! |

### Category 3: Indian Environmental & Sensor Traps
| Scenario | What Happens in the Sim | What Your Robot Must Prove |
| :--- | :--- | :--- |
| **Identical Basement Pillars** | Robot drives 250 m straight down symmetrical `8 m × 8 m` Basement B1 rows | LiDAR-Inertial SLAM (`FAST-LIO` / `AMCL`) stays localized within ±10 cm without jumping rows |
| **Glass Door + Shiny Granite** | Robot approaches clean glass lobby door over reflective polished granite | Ultrasonic bumper + frame detection prevents glass collision; ignores floor mirror reflections |
| **Harsh Noon Glare → Dark Basement** | Robot drives from bright 100,000-lux Hyderabad sun directly down ramp into 150-lux basement | Exposure recovery doesn't blind obstacle avoidance; LiDAR maintains uninterrupted safety |
| **Monsoon Wet Surface** | Puddles on paver driveway + wet slippery basement ramp (`μ = 0.25`) | Reduces speed & braking acceleration automatically; avoids deep puddles |

### Category 4: Multi-Robot Fleet & Operations Failures
| Scenario | What Happens in the Sim | What Your Robot Must Prove |
| :--- | :--- | :--- |
| **8:00 PM Dinner Rush** | 80 Blinkit/Swiggy orders arrive at Service Gate over 60 minutes across all 8 towers | Fleet dispatcher (Open-RMF) assigns 4–6 robots optimally, keeps avg wait < 10 min, zero gate gridlock |
| **Narrow-Ramp Deadlock** | Two robots approach a narrow 1.5 m accessible ramp from opposite directions | Fleet traffic negotiation makes one robot yield at the landing until the other clears |
| **Resident No-Show** | Resident fails to come down to Tower 4 Lobby within 3 minutes | Timeout → robot drops parcel in Tower Smart Locker (or returns to Gate Hub) & notifies app |
| **Low Battery Mid-Shift** | Robot hits 18% SoC after 35 ramp climbs | Finishes current delivery, refuses new tasks, autonomously navigates to Gate Charging Bay & docks |
| **Fire Alarm Emergency** | Society BMS broadcasts fire alert | All active robots immediately pull to nearest safe wall edge (clearing the 6 m fire-tender lane!) and halt |
| **Cellular Dead Zone** | Robot loses 4G in Basement B1 mid-delivery | Continues mission 100% autonomously onboard; syncs logs once signal returns |

---

## 5. How We Will Build It (Technical Architecture & Execution Plan)

### Golden Engineering Principle: *Single Spec → Multiple Simulators*
We will **not** hardcode everything inside one fragile tool. Instead, we define the entire 20-acre Hyderabad society in a **clean, parametric master specification** (exact real-world meters) and **procedurally generate** the 3D world files!

> **Why procedural generation?** Hand-placing 350 basement pillars, 400 parked cars, 8 towers, speed breakers, and lighting in Blender takes months and is painful to tweak. A clean Python world-generator builds the entire exact-scale 20-acre society in **seconds**, lets us randomize parked cars/clutter on every test run, and exports standard open formats!

### Recommended Project Architecture

```text
deccan_heights_sim/
├── config/
│   ├── society_master_spec.yaml    # Single source of truth: 290x280m layout, towers, ramps, grids, waypoints
│   ├── surfaces_physics.yaml       # Friction, roughness, bump noise (pavers, granite, wet epoxy, glass)
│   └── scenarios/                  # 8pm_rush.yaml, monsoon_wet.yaml, night_patrol.yaml, chaos_test.yaml
├── generator/
│   ├── build_world.py              # Procedurally generates exact-scale 3D geometry (glTF/OBJ + SDF + USD)
│   ├── build_rmf_map.py            # Generates Open-RMF traffic lanes, doors, lifts & charging graphs
│   └── spawn_chaos.py              # Randomizes parked cars, scooters, puddles, pedestrians & kids per run
├── assets/                         # Lightweight modular 3D models (Indian car, scooter, pillar, speed breaker, locker)
├── robot/
│   ├── urdf/india_base.urdf.xacro  # 60cm modular base (10" wheels, 15% ramp torque, 3D LiDAR, cameras, ultrasonics)
│   └── payloads/                   # Swappable top modules: delivery_box, patrol_mast, scrubber_deck, bin_tug
├── sim_engines/
│   ├── gazebo_ros2/                # Full ROS 2 + Gazebo Harmonic + Nav2 + Open-RMF launch stack
│   ├── isaac_sim/                  # Optional USD loader for photorealistic camera/glare/synthetic AI data
│   └── web_fleet_viewer/           # Optional lightweight interactive 2D/3D browser preview (fleet math & RWA demos!)
└── evaluation/
    └── kpi_scorer.py               # Automated pass/fail report: collisions, delivery time, Wh/km, rescues
```

### Phased Build Roadmap

| Phase | Deliverable | What You Can Test Immediately |
| :--- | :--- | :--- |
| **Phase 1: Master Spec + Visual Layout & Fleet Sandbox** | Exact `290 m × 280 m` parametric layout (`B1` + Ground/Podium + 8 Towers + Gate Hub) + interactive visual map/3D preview | Inspect every road, ramp, basement bay, distance, and run peak 8 PM fleet/battery simulations right in the browser |
| **Phase 2: Physics World Export (`Gazebo Harmonic / SDF` + `Open-RMF`)** | Full 3D Gazebo world with real collision meshes, 1:10 ramps, speed breakers, paver friction, and 350 basement pillars | Drive a simulated robot manually (`teleop`) over ramps and speed breakers; verify clearances & torque |
| **Phase 3: Modular India Robot Digital Twin (`URDF`)** | 60 cm base with simulated 360° 3D LiDAR, RGB-D cameras, ultrasonic bumper, IMU, wheel encoders, & battery drain | Run real **ROS 2 + SLAM + Nav2** mapping & autonomous navigation across Basement `B1` and Podium |
| **Phase 4: Indian Chaos & Multi-Robot Fleet Testing** | Scripted dynamic pedestrians, kids, reversing cars, parked scooters, glass doors, dead zones, & 4–6 robot Open-RMF dispatch | Automated overnight benchmark suite scoring 0 collisions, >98% completion, and exact fleet ROI math |
| **Phase 5: Vertical Service Lift Extension (`T1` & `T5`) + Photorealistic `USD`** | Add simulated Service Lifts + 2 cluttered residential floors + NVIDIA Isaac Sim `.usd` export | Test V2 flat-door delivery, wet-granite reflections, and synthetic Indian camera training datasets |

---

## 6. Key Decisions Before We Start Building

Before writing code or generating world files, please confirm these **4 choices** so we build the exact right thing for your setup:

1. **What should we build FIRST right now?**
   - **Option A (Fastest Visual + Engineering Start):** Build the **Parametric Hyderabad Society Generator (`society_master_spec.yaml` + Python builder)** *plus* an **interactive 3D browser Digital Twin & Fleet Simulator** (so you can immediately explore all 20 acres, switch between Basement `B1` and Podium, watch delivery/cleaning/patrol robots run 8 PM rush scenarios, and check battery/wait-time KPIs) *and* export **Gazebo `.sdf` / `URDF`** files from the exact same layout!
   - **Option B (Pure ROS 2 + Gazebo Stack First):** Go straight to generating the **ROS 2 + Gazebo Harmonic (`.sdf` + `URDF` + Nav2 + Open-RMF)** package ready to run on Ubuntu 24.04 Linux.
   - **Option C (NVIDIA Isaac Sim `.usd` First):** Focus on **OpenUSD (`.usd`)** generation for photorealistic rendering & synthetic camera/RL training (requires an NVIDIA RTX GPU on your machine).
2. **Primary Robot Mission for V1:** Should the first simulated fleet focus on **Gate-to-Tower Delivery**, **Basement/Podium Cleaning**, **Night Security Patrol**, or **all 3 sharing one modular base**?
3. **Include Upper Residential Floors + Service Lifts in V1, or start Horizontal-Only (`B1` + Podium + Tower Lobbies)?** *(Recommended: Horizontal-Only first, then add Service Lifts in Phase 5.)*
4. **Your Local Machine:** What OS and GPU will you run the full robotics simulator on later (e.g., Ubuntu Linux with RTX GPU, Windows laptop, or Mac)?
