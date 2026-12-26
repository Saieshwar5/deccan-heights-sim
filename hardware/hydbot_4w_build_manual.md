# HydBot-4W — India Hardware Build, Wiring & Safety Blueprint Manual

**Platform:** `HydBot-4W` (`500 × 660 × 950 mm` Bidirectional 4-Wheel Steering Camera-First Delivery Robot)  
**Target Market:** Indian High-Rise Gated Communities (West Hyderabad beachhead: HITEC City, Kokapet, Puppalaguda, Narsingi, Kondapur)  
**Single Source of Truth Alignment:**
- Robot physical & BOM spec: [hydbot_4w_spec.json](file:///c:/my_folder/deccan-heights-sim/config/hydbot_4w_spec.json)
- Hardware fault & multi-world taxonomy: [indian_society_v6_catalog.json](file:///c:/my_folder/deccan-heights-sim/config/indian_society_v6_catalog.json)
- Execution & training roadmap: [MASTER_EXECUTION_AND_TRAINING_PLAN.md](file:///c:/my_folder/deccan-heights-sim/docs/MASTER_EXECUTION_AND_TRAINING_PLAN.md)
- Validated 3D physics digital twin (`18/18` MuJoCo 4.2.0 tests): [hydbot_4w.xml](file:///c:/my_folder/deccan-heights-sim/exports/mujoco/hydbot_4w.xml), [mujoco_validation_report.json](file:///c:/my_folder/deccan-heights-sim/exports/mujoco/mujoco_validation_report.json), [mujoco_v5_validation_report.json](file:///c:/my_folder/deccan-heights-sim/exports/mujoco/mujoco_v5_validation_report.json)
- Independent 500 Hz STM32 safety firmware (`12/12` verified): [safety_shield.h](file:///c:/my_folder/deccan-heights-sim/hardware/stm32_safety_shield/safety_shield.h), [safety_shield.c](file:///c:/my_folder/deccan-heights-sim/hardware/stm32_safety_shield/safety_shield.c), [main_stm32.c](file:///c:/my_folder/deccan-heights-sim/hardware/stm32_safety_shield/main_stm32.c), [safety_shield_report.json](file:///c:/my_folder/deccan-heights-sim/hardware/stm32_safety_shield/safety_shield_report.json)

---

## Section 1 — Phase 2 `~₹45k` Hyderabad Sensor Push-Cart Guide

Before fabricating a single aluminum bracket or buying 4WS hub motors, build the **Phase 2 Hyderabad Sensor Push-Cart**. It mounts the exact Phase 3 compute, global-shutter stereo vision, IMU, ultrasonic ring, and cliff ToF safety electronics onto a lightweight aluminum trolley at the exact **`88 cm`** camera optical height (`z = 0.88 m`). Over **86% (`₹39,050`) of the push-cart BOM transfers directly into the Phase 3 HydBot-4W prototype** with zero wasted hardware.

### 1.1 Complete Phase 2 Push-Cart India BOM (`₹45,000`)

| # | Subsystem | Exact Component & Spec | Qty | Unit (₹) | Subtotal (₹) | India Sourcing | Reused in Phase 3? |
| :-: | :--- | :--- | :-: | --: | --: | :--- | :-: |
| 1 | Main AI Compute | **NVIDIA Jetson Orin Nano 8GB Super Dev Kit** (67 TOPS INT8, 15–25 W, Wi-Fi/BT) + 256 GB NVMe SSD | 1 | 23,500 | **23,500** | Robu.in / Evelta / RP Tech India | **Yes (100%)** |
| 2 | Front Stereo Vision | **2× Hardware-Synced Global Shutter Cameras** (OV9281/AR0234, `1280×720 @ 30 FPS`, `110°` HFOV M12 lens, external FSYNC cable) + `140 mm` rigid CNC aluminum baseline bar | 1 pair | 7,800 | **7,800** | Arducam India / Robu / e-con | **Yes (Front Stereo)** |
| 3 | VIO & Tilt IMU | **ICM-42688-P** (or BMI088) 6-Axis `200 Hz` SPI IMU rigidly bolted to stereo camera bar | 1 | 950 | **950** | Evelta / Mouser India | **Yes (100%)** |
| 4 | Safety MCU | **STM32F407VGT6** Dev Board (168 MHz Cortex-M4F; *alt: ESP32-S3-DevKitC-1*) + `SN65HVD230` CAN transceiver + `CP2102N` isolated UART bridge | 1 | 1,650 | **1,650** | Robu.in / Koti Electronics Hyd | **Yes (100%)** |
| 5 | Glass & Bumper Shield | **8× JSN-SR04T-V3.0** IP66 Waterproof Split-Probe Ultrasonics (`50–2500 mm`, 40 kHz) | 8 | 300 | **2,400** | Robu.in / Quartz Components | **Yes (100%)** |
| 6 | Cliff ToF Array | **4× VL53L4CD** Downward ToF Rangefinders (`1–1300 mm`, `100 Hz`) + `TCA9548A` 8-Ch I2C Mux | 4 + 1 | 650 / 150 | **2,750** | Robu.in / Evelta | **Yes (100%)** |
| 7 | Power & Buck Bus | Isolated **48V→12V (10A)** + **12V→5V (8A)** DC-DC Buck Converters + `12V 12Ah` LFP portable test pack + XT60 fuse block | 1 set | 2,450 | **2,450** | Robu.in / Local Solar Battery Hyd | **Buck Converters Yes** |
| 8 | Mechanical Rig | Folding aluminum platform push-trolley + `2020` T-slot mast (`88 cm` camera datum) + lower `7.6 cm` cliff pod bar + acrylic rain hood + silicone cabling | 1 set | 3,500 | **3,500** | Ranigunj / Balanagar Hardware Hyd | **Extrusions Yes** |
| | | **Phase 2 Push-Cart Total** | | | **₹45,000** | *(Carry-over into Phase 3: ₹39,050)* | **86.8% Reused** |

> **Optional LiDAR Teacher Rental (Data Cart Only — Never on Production Robots!):** Rent or borrow one 16-beam 3D LiDAR (e.g., Livox Mid-360 / RPLIDAR S2L) for 3–5 days on the push-cart only to record millimeter ground-truth depth for camera depth distillation (`docs/MASTER_EXECUTION_AND_TRAINING_PLAN.md` Section 4.2).

### 1.2 Push-Cart Sensor Geometry (Exact `hydbot_4w_spec.json` Datum)

Every mounting coordinate on the trolley MUST match the simulated robot body frame (`origin = ground contact center z = 0`, `+X` forward, `+Y` left, `+Z` up) so zero re-calibration is needed when moving models from sim → push-cart → Phase 3 robot:

| Sensor Group | Exact `[X, Y, Z]` (m) | Orientation `RPY` (deg) | Field Purpose |
| :--- | :--- | :--- | :--- |
| `cam_front_left` | `[+0.320, +0.070, 0.880]` | `[0°, +8° pitch down, 0°]` | `14.0 cm` stereo baseline, `110°` HFOV, `88 cm` exact waist-high perspective |
| `cam_front_right` | `[+0.320, -0.070, 0.880]` | `[0°, +8° pitch down, 0°]` | Hardware-synced via `30 Hz` PWM FSYNC pulse from STM32 TIM4 |
| `imu_site` | `[0.000, 0.000, 0.880]` *(cart bar)* / `[0, 0, 0.280]` *(robot)* | `[0°, 0°, 0°]` | Rigidly coupled to stereo bar on cart for Kalibr camera-IMU extrinsic calibration |
| `ultra_0..7` (`8× JSN-SR04T`) | Perimeter ring at `z = 0.280 m` | `0°, ±30°, ±90°, 180°, ±150°` | Frameless glass lobby doors & headlight blinding backup (`50–2500 mm`) |
| `cliff_fl/fr/rl/rr` (`4× VL53L4CD`) | `[±0.358, ±0.215, 0.076]` | `35°` down, `±20°` outward (`zaxis = [±0.770, ±0.280, -0.574]`) | Nominal flat floor `149–161 mm`; triggers `> 300 mm` on stairs, 15 cm curbs, missing drain grates |

### 1.3 Step-by-Step West Hyderabad Field Verification & Go/No-Go Protocol

Select **2–3 contrasting West Hyderabad gated societies** spanning our validated multi-world archetypes (`config/indian_society_v6_catalog.json`):
1. **Society A (World 1 — Mega High-Rise):** HITEC City / Puppalaguda / Kokapet (`1,500+` flats, My Home / Aparna style, `1.80 m` corridors, `1.05 m` service lifts, `B1/B2` basement ramps, vehicle-free granite podium).
2. **Society B (World 2 — Older Tight Mid-Size):** Kondapur / Miyapur (`1.45 m` corridor, `85 cm` narrow passenger lift, `2.40 m` low stilt parking, shared `4 m` vehicle driveway, broken pavers).
3. **Society C (World 3 / 5 — Villa Streets or Active Handover Tower):** Tellapur / Narsingi (curved tree-lined streets, open storm drains, garden sprinklers, handover renovation granite slabs & dust).

#### Field Execution Procedure (5 Days)
1. **Day 1 — Bench Calibration (Indoors):**
   - Run Kalibr AprilGrid stereo + IMU calibration (`< 0.35 px` reprojection error).
   - Verify hardware FSYNC skew `< 0.5 ms` between left/right global shutter timestamps.
   - Verify STM32 `500 Hz` safety shield UART link (`921600 bps`) using `verify_protocol.py` and confirm live buzzer chime on glass pane (`< 72 cm`) and stairwell drop (`> 30 cm`).
2. **Day 2–3 — 6-Regime Hyderabad Data Capture (`20,000+` Real Frames + ROS 2 `.mcap`):**
   - **Run 1 — High Noon (`12:30 PM`, `80k–100k lux`):** Walk Main Gate → Podium → Basement `B1` Ramp Portal (`100k lux → 150 lux` HDR shock) → Service Lift Lobby.
   - **Run 2 — Low-Angle Sunset Glare (`5:45 PM`):** Walk West-facing podium driveways directly into low orange sun + mirror-polished lobby marble reflections.
   - **Run 3 — Peak Delivery Rush (`8:00 PM`):** Capture Swiggy/Zomato scooters, kids playing with rolling footballs, leashed dogs, chatting neighbor groups, rangoli/diyas, corridor shoe racks, and SUV high-beam glare in `B1`.
   - **Run 4 — Wet / Monsoon Simulation (`6:30 AM` car-wash / sprinkler hour):** Capture wet granite puddles, soapy basement car-wash patches, and sprinkler spray droplets on hydrophobic lenses.
   - **Run 5 — Service Lift & Floor-12 Corridor Loop:** Push cart straight forward into Service Lift, ride to Floor 12, pull straight backward out (verifying rear-facing workflow), loop around corridor dead-end and back.
   - **Run 6 — 3D Gaussian Splat Capture:** Walk one complete society loop (`15 min` slow 360° smartphone/action-cam capture) for Level-3 Real-to-Sim digital twin reconstruction (`Nerfstudio` / `PostShot`).
3. **Day 4 — Cloud Auto-Label & Jetson TensorRT INT8 Benchmark:**
   - Run `training/auto_label_pushcart.py` (`GroundingDINO + SAM 2` offline teacher) on recorded frames, hold out **1 complete society** (`100%` unseen real test set!), fine-tune `YOLOv8n` / `RT-DETR-n`, export TensorRT INT8 engine on Jetson Orin Nano 8GB Super.
4. **Day 5 — Phase 2 → Phase 3 Hard Go/No-Go Gate:**

| Gate # | Verification Metric | Mandatory Pass Criterion | Failure Action (Do NOT Fabricate Chassis Until Fixed!) |
| :-: | :--- | :--- | :--- |
| **G1** | Held-out real Hyderabad object detection accuracy (55 classes incl. kids, leashes, speed breakers, wet puddles, shoe racks) | **`> 92.0%` mAP@0.5 / Recall** on unseen society | Mine hard negatives from failed clips + increase synthetic domain randomization |
| **G2** | Stereo-VIO + IMU position drift across `100k lux ↔ 150 lux` B1 ramp portal (`35 m` loop) | **`< 5.0 cm`** closed-loop drift (`0` tracking loss) | Tighten stereo-IMU hardware timestamp sync & tune exposure ceiling (`<= 8 ms` shutter) |
| **G3** | Jetson Orin Nano 8GB Super thermal & real-time latency at `42–45°C` Hyderabad outdoor ambient | **`≥ 25 FPS`** (`≤ 15 ms` TensorRT INT8), SoC `< 80°C` | Upgrade PWM heatsink fan shroud + verify 25W Super power mode |
| **G4** | STM32 frameless glass lobby door ultrasonic stop & open staircase cliff trigger (live push-cart) | **`100%` detection**, **`< 10 ms`** glass / **`4.0 ms`** cliff, `0` false stops on rough pavers | Adjust JSN-SR04T foam acoustic isolation rings & verify VL53L4CD `35°` tilt jig |

---

## Section 2 — Phase 3 `~₹1.97L` `HydBot-4W` 4WS Robot Chassis & Electrical Blueprint

Once all 4 Phase 2 Go/No-Go gates pass, transfer the push-cart electronics onto the **`50 × 66 × 95 cm`** `HydBot-4W` bidirectional 4-Wheel Steering (4WS) chassis.

### 2.1 Complete Phase 3 Production Prototype India BOM (`₹1,97,000`)

Matches `config/hydbot_4w_spec.json` (`estimated_india_bom_inr`) rupee-for-rupee:

| BOM Category (`hydbot_4w_spec.json`) | Detailed Components & Hyderabad Manufacturing | Spec Budget (₹) | Phase 2 Reuse (₹) | Net Phase 3 Cash (₹) |
| :--- | :--- | --: | --: | --: |
| **1. Chassis & FRP Shell** | `3030`/`2020` T-slot aluminum extrusion skeleton (`₹7,500`), CNC 6061-T6 bulkhead/suspension brackets & `3 mm` 5052 `20°` beveled belly skid plates (`₹8,500`), 4× coil-over struts `5600 N/m` (`₹4,000`), custom pearl-white IP54 FRP shell + monsoon visors + gaskets at Balanagar/Cherlapally FRP shop (`₹12,000`) | **32,000** | 1,500 | 30,500 |
| **2. 4WS Hub Motors & Drivers** | `4×` 10-inch (`240×65 mm`) non-marking grey TPR 48V 350W BLDC hub motors (`±22 N·m` peak, `1024 CPR` encoders) (`₹18,000`), `4×` FOC CAN ESCs (ODrive/VESC-class) (`₹12,000`), `4×` steering actuators (`±25 N·m`, `±90°` slew, `AS5048A` magnetic absolute encoders + 4WS kingpin yokes) (`₹14,000`) | **44,000** | 0 | 44,000 |
| **3. LiFePO4 48V 25Ah Pack** | `15S` Grade-A prismatic LiFePO4 pack (`48.0 V` nom, `25 Ah`, `1200 Wh`, `2800` cycles, IP65 steel/FR4 enclosure) + `60A` Smart BMS (CAN/RS485) + `54.75V 10A` CC/CV charger + `100A` DC contactor + ANL/MIDI fuse box | **26,000** | 0 | 26,000 |
| **4. 6× Global Shutter Cameras & LEDs** | `6×` hardware-synced global shutter cameras (`1280×720 @ 30 FPS`: Front Stereo + Rear Stereo `110°` + Left/Right BEV `140°`) (`₹23,400`), `2×` `12V 6W` wide-beam front/rear LED headlight bars (`10 m` range, auto-on `< 300 lux`) (`₹1,800`), GMSL/USB3 industrial hub + hydrophobic optical glass windows (`₹2,800`) | **28,000** | 7,800 | 20,200 |
| **5. Jetson Orin Nano & STM32 Safety** | NVIDIA Jetson Orin Nano 8GB Super + carrier board + 256 GB NVMe + industrial aluminum thermal shroud (`₹29,500`), custom 4-layer STM32F407VGT6 Safety Shield Carrier PCB (isolated CAN1, UART2, 48V contactor driver, 3× solenoid MOSFETs, lift opto-relays, buck rails `48V→12V/5V`) (`₹15,500`) | **45,000** | 26,600 | 18,400 |
| **6. Ultrasonics, IMU, 4G, Lockers & Misc** | `8×` JSN-SR04T waterproof ultrasonics (`₹2,400`), `4×` VL53L4CD cliff ToF + TCA9548A (`₹2,750`), ICM-42688-P IMU (`₹950`), Quectel EC25 4G/LTE modem + MIMO antenna (`₹3,400`), 3× 12V cargo solenoid locks + 3× HX711 load-cell trays + EPP hot-food liners + silicone spill trays (`₹6,500`), Class-D voice chime amp + speaker + IP67 connectors + mushroom NC E-Stop (`₹6,000`) | **22,000** | 6,100 | 15,900 |
| | **TOTAL `HydBot-4W` INDIA BOM** | **₹1,97,000** | **₹42,000*** | **₹1,55,000** |

*\*Includes `₹39,050` direct electronics carry-over plus `₹2,950` reused extrusions/buck/connectors.*

### 2.2 Exact Mechanical Geometry, 4WS Kinematics & Center-of-Gravity Budget

| Mechanical Parameter | Exact Design Value | Simulator Verification Source |
| :--- | :--- | :--- |
| **External Footprint (`W × L × H`)** | **`500 × 660 × 950 mm`**, corner radius `90 mm` | `hydbot_4w_spec.json` (`+55 cm` in 105 cm lift, `+35 cm` in 85 cm lift) |
| **Wheelbase (`L`) / Track (`W`)** | **`0.460 m`** (`±230 mm` X) / **`0.420 m`** (`±210 mm` Y) | `hydbot_4w.xml` (`susp_fl/fr/rl/rr`) |
| **Tire & Hub Motor** | `4×` **10-inch (`240 mm` OD × `65 mm` W)** non-marking grey TPR (`Shore 75A`, zero marble skid marks) | `hydbot_4w.xml` (`r = 0.12 m`, `±22 N·m` peak, `88 N·m` 4WD) |
| **4WS Steering Knuckles** | `4×` independent `±90°` (`±1.55 rad` soft cap), `±25 N·m`, **±47.60° pure zero-scrub pivot**, **0.0° reverse lift exit** | `mujoco_env.py` (`compute_4ws_wheel_commands`) |
| **Independent Suspension** | `4×` vertical slide struts, `35 mm` travel (`-20 / +25 mm`), `k = 5,600 N/m`, `c = 340 N·s/m`, mount `z = 104 mm` | `hydbot_4w.xml` (`susp_*_joint`) |
| **Belly Clearance & Skid Plates** | **`75 mm`** nominal keel, **`≥ 85 mm` (`8.5 cm`) loaded clearance** (`48–63 kg`) + **`20°` beveled front/rear aluminum skid plates** (`x = ±205 mm`, `z = 114 mm`) | `build_mujoco_models.py` (`0` belly scrapes across 7.5 cm & 8.0 cm bumps) |
| **Mass & Low-CG Stability** | Empty **`38.0 kg`** (`CG_z = 0.290 m`) / Loaded **`63.0 kg`** (`CG_z = 0.364 m`); **`4.57×`** static tip-over safety factor on `1:8` (`7.13°`) ramp; `16%` continuous climb | `hydbot_4w_spec.json` + `mujoco_validation_report.json` |

### 2.3 Three Solenoid-Locked Cargo Bays with HX711 Load Cells

All 3 lockers sit vertically stacked above the `48V 25Ah` battery vault (`z = 0.08–0.27 m`) with independent 12V fail-secure solenoids (locked when unpowered, hardware-interlocked by STM32 so **no bay can ever unlock when `|v| > 0.05 m/s`**) and 24-bit `HX711` load cells to verify parcel drop-off/pick-up and detect shifting loads:

| Bay ID | Elevation `Z` Range | Volume | Max Load | Load Cell + HX711 | Thermal & Spill Protection |
| :--- | :---: | :-: | :-: | :--- | :--- |
| **Bay 1 (`bay_bottom_heavy`)** | `28 – 54 cm` | `32 L` | **`15.0 kg`** | `20 kg` half-bridge + HX711 (`PB10/PB11`) | Heavy groceries, Blinkit/Zepto bags, 20 L Bisleri water can; anti-slip EPDM floor mat + rubber hold-down bumper |
| **Bay 2 (`bay_mid_hot_food`)** | `55 – 72 cm` | `15 L` | **`5.0 kg`** | `10 kg` bar cell + HX711 (`PB12/PB13`) | `15 mm` closed-cell EPP thermal liner (keeps biryani/sambar `> 68°C` for 45 min) + removable food-grade silicone spill tray (`25 mm` rim) |
| **Bay 3 (`bay_top_hot_food`)** | `73 – 89 cm` | `13 L` | **`5.0 kg`** | `10 kg` bar cell + HX711 (`PB14/PB15`) | `15 mm` EPP thermal liner + removable silicone spill tray; hosts `z = 81 cm` curry-slosh quality reference point |

### 2.4 Dual Fused Power Bus (`48V` Drive vs. Isolated `12V/5V` Logic)

**Critical Architectural Rule:** The `48V` motor drive bus and the `12V/5V` compute/safety logic bus are **electrically separated right after the BMS**. When the mushroom NC E-Stop is struck, or when a `63 kg` ramp stall causes brief high current draw, **ONLY the 48V Drive Contactor opens**—the Jetson Orin Nano, STM32F407, cameras, 4G modem, and telemetry logging remain `100%` powered with zero brownout!

```mermaid
flowchart LR
    BATT["48V 25Ah 15S LiFePO4 Pack (1200 Wh, 2800 Cycles)"] --> BMS["Smart BMS 60A Continuous (CAN Telemetry, 43.2V Cutoff)"]
    BMS --> F_MAIN["Main ANL Fuse 60A (Drive Bus)"]
    BMS --> F_LOG["Logic Fuse 15A (Pre-Contactor Tap)"]

    subgraph DRIVE_BUS ["Bus A: 48V High-Power Drive Bus (Cut by E-Stop)"]
        direction TB
        F_MAIN --> PRECHG["Pre-Charge 22 Ohm 25W + 100A DC Contactor"]
        ESTOP_SW["Physical NC Mushroom E-Stop (Series With Coil)"] --> PRECHG
        STM_EN["STM32 PE2 Contactor MOSFET (Series With Coil)"] --> PRECHG
        PRECHG --> F_DRV["4x 15A MIDI Fuses (Hub Motors) + 4x 10A Fuses (Steer)"]
        F_DRV --> HUBS["4x 48V 350W TPR Hub Motor ESCs (CAN1, 22 Nm Peak)"]
        F_DRV --> STEER["4x 4WS Steering Actuators (CAN1, 25 Nm, +-90 deg)"]
    end

    subgraph LOGIC_BUS ["Bus B: Galvanically Isolated Logic Bus (Always Alive During E-Stop)"]
        direction TB
        F_LOG --> BUCK12["Isolated 48V to 12V 15A DC-DC (180W)"]
        BUCK12 --> JETSON["Jetson Orin Nano 8GB Super (12V/19V, 28W Nominal)"]
        BUCK12 --> SOL["3x Cargo Bay 12V Solenoids + 12W LED Headlights + Chime Amp"]
        BUCK12 --> BUCK5["12V to 5V 10A Buck Converter"]
        BUCK5 --> STM32["STM32F407VGT6 Safety Shield (5V to 3.3V LDO)"]
        BUCK5 --> SENS["6x Global Shutter Cams + 8x JSN-SR04T + 4x VL53L4CD + 4G Modem"]
    end
```

### 2.5 IP54 Monsoon Visors, Cooling & Hydrophobic Optical Protection

Hyderabad experiences intense July–September monsoon downpours (`60+ mm/hr`) AND `45°C` May summer afternoons (`summer_45c_derate`):
- **Monsoon Camera Visors:** All 6 camera ports (`cam_front_left/right` at `z = 88 cm`, `cam_rear_left/right` at `z = 88 cm`, `cam_left/right_wide` at `z = 86 cm`) sit recessed `18 mm` inside `45 mm` overhanging UV-stabilized polycarbonate drip visors with `10°` downward rain-shedding slope.
- **Hydrophobic Lens Windows:** Flat `2 mm` anti-reflective optical glass windows sealed with `Shore 40A` silicone O-rings, treated bi-weekly with SiO2 hydrophobic nano-coating (prevents rain droplets & garden sprinkler mist from clinging to lenses).
- **Cliff Pod Drip Shields:** Each of the 4 downward `VL53L4CD` pods (`[±0.358, ±0.215, 0.076] m`) is housed in a matte-black anodized aluminum shroud with a `12 mm` upper splash skirt and clear `940 nm` IR-pass acrylic cover glass (zero stray splash interference, `> 92%` IR transmittance).
- **Summer `45°C` Thermal Management:** Bottom intake via labyrinth rain-baffle louvres + dual `60 mm` PWM 12V exhaust fans (`IP55` rated) beneath the top cowl + `ePTFE` IP67 pressure-equalization breather membrane. Each hub motor carries an embedded `10 kΩ` NTC thermistor monitored at `500 Hz` by STM32 (`> 68°C` caps speed to `60%`; `> 82°C` halts).

---

## Section 3 — Independent STM32 `< 20 ms` Safety Architecture & UART/CAN Protocol Spec

The AI stack on the Jetson Orin Nano **NEVER** directly drives motor inverters or cargo solenoids. Every command passes through an independent, zero-heap-allocation **STM32F407VGT6** running our deterministic **`500 Hz` (`2.0 ms` tick)** C99 safety firmware (`hardware/stm32_safety_shield/`).

### 3.1 Safety Control & Communication Architecture

```mermaid
flowchart TB
    JET["Jetson Orin Nano 8GB Super (ROS 2 + TensorRT Vision + Policy)"] -->|"USART2 921600 bps (18B CMD + CRC16-CCITT, 50 Hz)"| STM["STM32F407VGT6 Safety Shield (500 Hz / 2 ms TIM2 ISR, Zero Heap)"]
    STM -->|"USART2 921600 bps (42B TELEM + CRC16-CCITT, 50 Hz)"| JET

    ESTOP["Physical NC Mushroom E-Stop (PA0 EXTI0)"] -->|"Hardware under 5 ms + 2 ms ISR"| STM
    ULTRA["8x JSN-SR04T Ultrasonics (4-Phase Staggered)"] -->|"Median-3 + Dead-Beam Isolation (under 10 ms Glass Stop)"| STM
    CLIFF["4x VL53L4CD Cliff ToF (I2C1 + TCA9548A)"] -->|"2-Sample 4.0 ms Debounce (over 300 mm Latch)"| STM
    IMU["ICM-42688-P 200 Hz IMU (SPI1)"] -->|"Tip Guard (Pitch over 26 deg, Roll over 24 deg)"| STM
    ADC["ADC1 + BMS (15S LFP Voltage + 4x Motor NTC)"] -->|"43.2V Cutoff + 68C/82C Thermal Guard"| STM

    STM -->|"CAN1 500 kbps (IDs 0x100, 0x200..0x203, 0x210..0x213)"| MOT["4x 4WS Hub ESCs + 4x Steering Actuators (Zero-Scrub IK)"]
    STM -->|"PE2 Hard Contactor Gate"| RELAY["48V 100A Drive Contactor"]
    STM -->|"PE3..PE5 (Interlocked speed at most 0.05 m/s)"| BAYS["3x Cargo Bay Solenoids + HX711 Load Cells"]
    STM -->|"PE6 (2.5 kV Opto-Isolated Dry Contact)"| LIFT["Service Lift Hall/Car Call Relay (Kone/Otis/Schindler AMC-Safe)"]
```

### 3.2 Exact STM32F407VGT6 Pinout Table (Matches `main_stm32.c`)

| Peripheral | STM32F407 Pins | Bus / Rate | Connected Hardware & Function |
| :--- | :--- | :--- | :--- |
| **EXTI0 (IRQ Pri 0)** | `PA0` | Falling-edge IRQ (`< 5 µs`) | Physical **NC Mushroom E-Stop** sense (HIGH = healthy closed loop; LOW = pressed or broken wire -> instant `PE2` drop!) |
| **TIM2 (IRQ Pri 1)** | Internal (`84 MHz` APB1) | **`500 Hz` (`2.0 ms`)** | Deterministic safety tick (`PSC=83, ARR=1999`), drives `hydbot_safety_tick()` |
| **USART2** | `PA2` (TX), `PA3` (RX) | `921600 bps, 8N1` DMA | Binary Command/Telemetry link to Jetson Orin Nano (`18 B` RX / `42 B` TX, `CRC16-CCITT`) |
| **CAN1** | `PD0` (RX), `PD1` (TX) | `500 kbps` (`SN65HVD230`) | `0x100` Safety Heartbeat + Hill-Hold; `0x200..0x203` 4WS steer rad; `0x210..0x213` hub omega rad/s |
| **I2C1** | `PB6` (SCL), `PB7` (SDA) | `400 kHz` Fast-Mode | `TCA9548A` (addr `0x70`) Ch 0–3 → `4× VL53L4CD` downward cliff ToF (`cliff_fl/fr/rl/rr` @ `100 Hz`) |
| **SPI1** | `PA4` (CS), `PA5` (SCK), `PA6` (MISO), `PA7` (MOSI) | `8 MHz` DMA | `ICM-42688-P` 6-axis IMU (`200 Hz` pitch/roll tip-over guard + VIO hardware timestamping) |
| **TIM1 / TIM3 / GPIO** | `PE9, PE11, PE13, PE14` (Echo 0–3), `PC6..PC9` (Echo 4–7), `PD8..PD15` (Trig 0–7) | 4-Phase Staggered (`40 Hz`/sensor) | `8× JSN-SR04T` waterproof bumper ultrasonics (staggered pairs `0+5`, `1+7`, `2+6`, `3+4` prevent crosstalk!) |
| **ADC1** | `PC0` (VBAT/18), `PC1..PC4` (4× NTC) | `12-bit` DMA scan | `15S` LiFePO4 pack voltage (`43.2 V` cutoff) + 4× hub motor winding thermistors (`68°C` / `82°C`) |
| **Power & Safety GPIO** | `PE2` (Contactor), `PE3..PE5` (Bays 1–3), `PE6` (Lift Relay), `PE7` (LEDs) | Push-Pull + `10 kΩ` pull-down | Hardware fail-safe default LOW on MCU reset/IWDG fault! `PE2` opens `48V` drive contactor |
| **Cargo Load Cells** | `PB10/PB11`, `PB12/PB13`, `PB14/PB15` | Bit-banged `10 Hz` | `3× HX711` 24-bit ADC load cell amplifiers (Bay 1: 15 kg, Bay 2/3: 5 kg) |
| **IWDG** | Internal `32 kHz` LSI | **`50 ms`** timeout | Independent hardware watchdog; MCU lockup resets chip & releases `PE2` pull-down immediately |

### 3.3 Exact Byte-Level Binary UART Protocol Specification

- **Serial Parameters:** `921600 bps`, 8 data bits, No parity, 1 stop bit (`8N1`), 3.3 V TTL via galvanic isolator (`ADuM1201`).
- **Sync Header (`SOF`):** Big-endian 2-byte sync sequence `[0xAA, 0x55]` (`0xAA55`).
- **Payload Endianness:** Little-endian (`<`) for all multi-byte integers (`uint16_t`, `int16_t`).
- **Checksum:** **`CRC-16/CCITT-FALSE`** (polynomial `0x1021`, initial `0xFFFF`, MSB-first, no reflection, final XOR `0x0000`, verified standard test vector `CRC16("123456789") = 0x29B1`), computed over all preceding bytes `[0 .. N-3]`. Any corrupt packet is dropped silently and increments `rx_crc_err_count`.

#### A. Command Packet: Jetson → STM32 (`18 Bytes`, `50 Hz` nominal)

| Byte Offset | Size | Field Name | C Type | Units / Encoding |
| :-: | :-: | :--- | :--- | :--- |
| `0` | 1 | `sof_hi` | `uint8_t` | `0xAA` |
| `1` | 1 | `sof_lo` | `uint8_t` | `0x55` |
| `2` | 1 | `msg_type` | `uint8_t` | `0x01` (`HYDBOT_MSG_CMD`) |
| `3` | 1 | `payload_len` | `uint8_t` | `12` (`0x0C`) |
| `4..5` | 2 | `seq` | `uint16_t` LE | Monotonic command sequence number |
| `6..7` | 2 | `cmd_v_mmps` | `int16_t` LE | Signed longitudinal velocity (`mm/s`, clamped `±1350`) |
| `8..9` | 2 | `cmd_omega_mradps` | `int16_t` LE | Signed yaw rate (`mrad/s`, clamped `±1200`) |
| `10..11` | 2 | `cmd_vy_mmps` | `int16_t` LE | Signed lateral crab velocity (`mm/s`, clamped `±500`, default `0`) |
| `12` | 1 | `bay_lock_mask` | `uint8_t` | Bit 0=Bay1, Bit 1=Bay2, Bit 2=Bay3 (`1`=unlock; forced `0` if `|v| > 0.05 m/s`) |
| `13` | 1 | `chime_id` | `uint8_t` | `0`=silent, `1`=excuse-me, `2`=lift boarding, `3`=safety alarm, `4`=arrived |
| `14` | 1 | `flags` | `uint8_t` | Bit 0=`CLEAR_LATCH`, Bit 1=`LED_HEADLIGHT`, Bit 2=`LIFT_RELAY_PULSE` |
| `15` | 1 | `reserved` | `uint8_t` | `0x00` |
| `16..17` | 2 | `crc16` | `uint16_t` LE | `CRC16-CCITT` over bytes `0..15` |

*Verified wire example (`seq=42, v=+850 mm/s, omega=-320 mrad/s, vy=+120 mm/s, bay=0x05, chime=1, flags=0x02`):*  
`aa 55 01 0c 2a 00 52 03 c0 fe 78 00 05 01 02 00 f0 84`

#### B. Telemetry Packet: STM32 → Jetson (`42 Bytes`, `50 Hz`)

| Byte Offset | Size | Field Name | C Type | Units / Encoding |
| :-: | :-: | :--- | :--- | :--- |
| `0..3` | 4 | Header | `4× uint8_t` | `0xAA, 0x55, 0x02, 0x24` (`payload_len = 36`) |
| `4..5` | 2 | `seq` | `uint16_t` LE | Monotonic telemetry counter |
| `6` | 1 | `safety_state` | `uint8_t` | `0=OK, 1=SLOWDOWN, 2=DERATED, 3=STOP_OBS, 4=STOP_WD, 5=FAULT_LATCHED` |
| `7` | 1 | `dead_ultra_mask` | `uint8_t` | Bit `i=1` indicates JSN-SR04T `#i` is dead & isolated |
| `8..9` | 2 | `fault_flags` | `uint16_t` LE | Active + latched fault bitmask (see table below) |
| `10..11` | 2 | `applied_v_mmps` | `int16_t` LE | Safety-filtered velocity sent to 4WS IK (`mm/s`) |
| `12..13` | 2 | `applied_omega_mradps` | `int16_t` LE | Safety-filtered yaw rate (`mrad/s`) |
| `14..15` | 2 | `min_active_ultra_mm` | `uint16_t` LE | Effective directional ultrasonic clearance (`mm`, dead beams isolated) |
| `16..17` | 2 | `max_cliff_mm` | `uint16_t` LE | Maximum reading across 4 downward cliff ToF sensors (`mm`) |
| `18..19` | 2 | `batt_mv` | `uint16_t` LE | 15S LiFePO4 pack voltage (`mV`) |
| `20..21` | 2 | `motor_temp_dc` | `int16_t` LE | Hottest hub motor temperature in deci-°C (`715` = `71.5°C`) |
| `22..23` | 2 | `reaction_time_us` | `uint16_t` LE | Last safety trip latency in microseconds (`4000` = `4.0 ms`) |
| `24..31` | 8 | `steer_mrad[4]` | `4× int16_t` LE | 4WS knuckle targets `[FL, FR, RL, RR]` (`mrad`) |
| `32..39` | 8 | `wheel_mradps[4]` | `4× int16_t` LE | 4WS hub motor angular speeds `[FL, FR, RL, RR]` (`mrad/s`) |
| `40..41` | 2 | `crc16` | `uint16_t` LE | `CRC16-CCITT` over bytes `0..39` |

#### C. Fault Bitmask & Deterministic Arbitration Priority

| Bit | Hex Mask | Fault Symbol | Trigger Condition | Action & Latency |
| :-: | :---: | :--- | :--- | :--- |
| 0 | `0x0001` | `FAULT_ESTOP` | `PA0` NC loop opens | **Latched** (`2.0 ms` FW / `< 5 ms` HW): open `48V` contactor, `v = 0` |
| 1 | `0x0002` | `FAULT_CLIFF_DROP` | Any `cliff_fl/fr/rl/rr > 300 mm` for `2` ticks | **Latched** (`4.0 ms`): `v = 0`, hold steer, active regenerative hill-hold brake, alarm chime |
| 2 | `0x0004` | `FAULT_TIP_OVER` | `|pitch| > 26°` or `|roll| > 24°` for `2` ticks | **Latched** (`4.0 ms`): open `48V` contactor, `v = 0`, alarm chime |
| 3 | `0x0008` | `FAULT_MOTOR_OVERTEMP` | Any hub motor NTC `> 82.0°C` | **Latched** (`2.0 ms`): `v = 0`, hill-hold until `< 75.0°C` + reset |
| 4 | `0x0010` | `FAULT_BATT_UNDERVOLT` | 15S LFP `< 43.2 V` (`43200 mV`) for `5` ticks | **Latched** (`10.0 ms`): open `48V` contactor, `v = 0` (logic stays ON!) |
| 5 | `0x0020` | `FAULT_WATCHDOG_TIMEOUT` | No valid CRC16 Jetson cmd `> 120 ms` | Smooth controlled deceleration (`1.8 m/s²`), zero scrub, hill-hold at `0` |
| 6 | `0x0040` | `FAULT_ULTRA_OBS_STOP` | Directional healthy ultrasonic `< 720 mm` | Instant hard stop (`4.0 ms` median-3), catches frameless glass! |
| 7 | `0x0080` | `FAULT_ULTRA_SLOWDOWN` | Directional ultrasonic in `[720, 1400) mm` | Linear proportional speed cap from `100%` at `1.40 m` → `0%` at `0.72 m` |
| 8 | `0x0100` | `FAULT_ULTRA_SENSOR_DEAD` | Any transducer `< 50 mm` or `0xFFFF` × `3` ticks | Sets `dead_ultra_mask` bit, **isolates faulty beam**, uses adjacent wings (`× cos 30°`) |
| 9 | `0x0200` | `FAULT_ULTRA_ARRAY_LOSS` | All 3 beams in active travel direction dead | Fail-safe halt (`v = 0`) |
| 10 | `0x0400` | `FAULT_MOTOR_DERATE` | Any hub motor NTC `> 68.0°C` (clears `≤ 63°C`) | Caps speed & yaw rate to **`60%`** (Hyderabad `45°C` summer survival) |
| 11 | `0x0800` | `FAULT_BATT_LOW_WARN` | 15S LFP `< 46.5 V` (`~18%` SOC) | Non-halting telemetry flag triggers autonomous return-to-dock |

### 3.4 Watchdog Timing, Hardware E-Stop & AMC-Safe Service Lift Integration

1. **Jetson Watchdog (`120 ms`):** Jetson transmits `CMD` packets at `50 Hz` (`20 ms` period). Six consecutive dropped/corrupted packets (`122 ms > 120 ms`) trigger a smooth `1.80 m/s²` deceleration ramp while holding current 4WS steer angles—preventing sambar spills and marble tire scrub.
2. **Dual-Channel Hardware NC E-Stop:** The latching red mushroom button on the top rear bezel is wired **in series with the `100A` 48V contactor coil** AND sensed on `PA0` (`EXTI0`). Even if the STM32 were completely unpowered or stuck, striking E-Stop breaks the 48V traction bus mechanically in `< 5 ms`.
3. **Kone / Otis / Schindler AMC-Safe Service Lift Dry-Contact Integration:**
   - **Zero Safety-Chain Touch Rule:** Never wire into elevator door-interlock contacts, overspeed governors, brake circuits, or fireman recall switches. Doing so voids OEM AMC agreements and violates IS 14665 / NBC 2016 lift codes.
   - **Approved Dry-Contact Bridge:** Mount an external DIN-rail **Lift IoT Gateway** (ESP32-S3 + Ethernet/4G running `open_rmf` lift adapter) inside the Service Lift machine room or Hall/Car Operating Panel (LOP/COP) terminal strip, using **galvanically isolated (`2.5 kV`) optocouplers + zero-voltage SPST dry-contact reed relays** wired strictly **in parallel with the low-voltage (`12–24V DC`) pushbutton call inputs** (Hall Call Up/Down + Floor Car-Call buttons + Door-Hold button).
   - **Passive State Sensing:** Read cabin floor position and door-open status non-invasively via **opto-isolated tap on button LED returns** OR a magnetic reed/Hall floor sensor strip + ultrasonic door-leaf gap sensor—zero serial/CAN injection into Kone/Otis/Schindler proprietary controllers!
   - **Fire Alarm Override:** Wire a dry-contact input from the building Fire Alarm Control Panel (FACP) directly into the Lift IoT Gateway so any fire alarm immediately recalls robots clear of the `6.5 m` fire-tender lane and releases the lift to Fireman Mode (`sim_core/autonomy.py` `FIRE_HALT`).

---

## Section 4 — Pre-Pilot Bench & Ramp Acceptance Checklist

Every physical `HydBot-4W` unit MUST pass **100%** of these bench, track, and society acceptance tests—mapped 1-to-1 to our validated **18/18 MuJoCo 4.2.0 physics suite** and **12/12 STM32 safety firmware tests**—before entering a live West Hyderabad resident pilot.

### 4.1 STM32 Bench Safety & Firmware Verification (`12/12` Mandatory Pass)

Run `.\.venv_gpu\Scripts\python.exe hardware/stm32_safety_shield/verify_protocol.py` (must report **`12/12 PASS`** and `all_passed: true` in [safety_shield_report.json](file:///c:/my_folder/deccan-heights-sim/hardware/stm32_safety_shield/safety_shield_report.json)), then verify on the physical STM32 PCB bench:

- [ ] **B1 — Binary UART Protocol & Bit-Flip Test:** Stream 10,000 `50 Hz` frames (`0xAA55` + `CRC16-CCITT`) from Jetson; inject 50 corrupted 1-bit flips -> `0` corrupted frames accepted, `rx_crc_err_count == 50`.
- [ ] **B2 — Hardware NC E-Stop Latency:** Command `1.0 m/s` on chassis jack-stands; press mushroom E-Stop -> oscilloscope confirms `48V` drive bus drops `< 5 ms` (`2.0 ms` STM32 latch), Jetson `12V` stays uninterrupted, refuses restart until twist-released + explicit clear command.
- [ ] **B3 — Jetson Cable Pull Watchdog:** Pull UART connector while wheels spin at `1.20 m/s` -> smooth ramp-down starts at **`122 ms`**, reaches `0.0 m/s` in `~0.67 s`, active hill-hold engages; re-plugging recovers cleanly.
- [ ] **B4 — Cargo Locker Moving Interlock:** Command `bay_lock_mask = 0x07` while wheels spin at `0.30 m/s` -> `0` solenoids fire; drop to `0.0 m/s` -> Bay 2 unlocks cleanly.
- [ ] **B5 — Dead Ultrasonic `#0` Fault Injection:** Unplug Front-Center `JSN-SR04T #0` (open/short `0 mm`) -> telemetry sets `dead_ultra_mask = 0x01`, robot still drives cleanly down open corridor, AND halts in **`4.0 ms`** when a clear acrylic sheet approaches wings `#1/#2` at `78 cm` slant (`68 cm` normal).
- [ ] **B6 — IMU Tilt Jig (`26°` / `24°`):** Tilt robot on wooden wedge to `25°` pitch (stays armed) → `27°` pitch / `25°` roll -> latches `FAULT_TIP_OVER` in **`4.0 ms`**, opens `48V` contactor.
- [ ] **B7 — Motor Thermal & 15S LFP Voltage Bench Simulation:** Substitute precision decade resistor on NTC channel for `72°C` -> speed caps to exact **`60%`**; `84°C` -> latches halt. Dial bench PSU to `46.0 V` -> low-SOC warning only; dial to `42.9 V` (`< 43.2 V`) -> latches cutoff in **`10 ms`** & opens `48V` contactor.
- [ ] **B8 — Zero-Scrub 4WS Calibration:** Command pure pivot (`v=0, omega=+1.0 rad/s`) -> laser angle gauge confirms FL/RR = **`-47.6°`**, FR/RL = **`+47.6°`** (`±0.5°`); command reverse (`-0.40 m/s`) -> all 4 knuckles stay at **`0.0°`**.

### 4.2 Physical Ramp, Speed-Breaker, Wet-Granite, Glass & Cliff Acceptance Matrix (Matched to 18/18 MuJoCo Suite)

| Test # | Physical Acceptance Test | Test Payload & Surface | Validated MuJoCo 4.2.0 Benchmark | Physical Pass Tolerance | Check |
| :-: | :--- | :--- | :--- | :--- | :-: |
| **P1** | **Basement `1:10` Ramp Climb (Dry)** | `38 kg` empty & `63 kg` full (`15/5/5 kg`), grooved concrete | Pitch `≤ 7.28°`, `0` belly scrapes, slip `0.002`, `0.52 Wh` | Zero wheel spin, zero belly contact, steady `0.80 m/s` | `[ ]` |
| **P2** | **Steep `1:8` (`7.13°`) Ramp Climb (Loaded)** | **`63 kg`** full load, `1:8` basement ramp | Pitch `9.0°`, `0` scrapes, peak slip `0.028`, `0.58 Wh`, zero tip-over | Climbs continuously at `0.70 m/s`, motor temp `< 65°C`, holds stationary on hill-hold | `[ ]` |
| **P3** | **Monsoon Wet `1:10` Ramp Climb** | `63 kg` full load, hosed wet ramp (`μ ≈ 0.24`) | Pitch `7.17°`, `0` scrapes, peak slip `0.026`, `0.65 m/s` | Smooth climb without sideways yaw drift (`< 2°`) | `[ ]` |
| **P4** | **`7.5 cm` Speed-Breaker & `8 cm` Hose Cup-Spill Test** | `48 kg` (`Bay 3` open cup filled to `20 mm` below rim), `0.55 m/s` vs `1.20 m/s` | At `0.55 m/s`: `0` scrapes, spill risk `27.9` (safe); at `1.20 m/s`: spill risk `62.3` (splash contrast) | **`0 ml` spilled** at `0.55 m/s`, `0` belly scrapes across `7.5 cm` hump + `3× 3.5 cm` rumbles + `8 cm` hose | `[ ]` |
| **P5** | **Unpainted `8.0 cm` Concrete Bump + Obstacle Avoidance** | `48 kg`, `0.50 m/s`, offset skateboard & chappals | `0` scrapes, spill risk `18.6`, `0` wheel hits | Clean smooth traversal + camera steers clear of low ground clutter | `[ ]` |
| **P6** | **Broken Interlocking Pavers & Red Gravel (`μ ≈ 0.34`)** | `48 kg` (`0.60 m/s`) & `63 kg` (`0.65 m/s`), sunken `±15 mm` pavers + loose red soil | Pavers spill `14.6`, `0` scrapes; gravel slip `0.010`, yaw `< 1°` | Zero belly scrapes, zero stuck wheels, `VL53L4CD` cliff max `< 270 mm` (no false cliff trip!) | `[ ]` |
| **P7** | **Wet Polished Granite (`μ ≈ 0.22`) Zero-Skid Turn & E-Brake** | `48 kg`, wet marble/granite lobby, `0.72 m/s` e-brake + `360°` pivot | Dry stop `0.145 m`, Wet stop `0.203 m`, yaw drift **`0.0°`** | Stopping distance `≤ 0.28 m`, yaw drift **`< 2°`**, **ZERO black TPR tire marks** on white marble | `[ ]` |
| **P8** | **Soapy Car-Wash Epoxy (`μ ≈ 0.16`) Straight E-Brake** | `48 kg`, soapy wet B1 epoxy patch, `0.75 m/s` e-brake | Stop `0.223 m`, yaw drift **`0.25°`**, zero spin-out | Straight controlled halt (`≤ 0.35 m`, yaw drift `< 5°`) | `[ ]` |
| **P9** | **Bidirectional Service Lift Sill Entry & Reverse Exit** | `48 kg`, `±16 cm` lateral offset, `2.5 cm` sill gap, wet lobby | Reached cabin, `0` scrapes, `0` wall hits, **0° spin inside lift** | Forward in at `0.40 m/s`, reverses cleanly straight out via Rear Stereo (zero 180° turn!) | `[ ]` |
| **P10** | **Frameless Glass Lobby Door Ultrasonic Stop** | `63 kg`, `1.0 m/s` toward closed spotless `12 mm` tempered glass door | Slowdown starts `< 1.40 m`, hard stop `< 0.72 m` in **`4.0 ms`** | Smooth slowdown `< 1.40 m`, complete zero-contact halt `≥ 0.45 m` before glass (`< 10 ms` trigger) | `[ ]` |
| **P11** | **Open Staircase Cliff Halt (Dry & Wet Granite, `63 kg`)** | `63 kg`, `0.65 m/s` dry / `0.60 m/s` wet toward taped drop-off platform (tethered safety strap!) | Dry margin **`21.7 cm`**, wet margin **`17.5 cm`**, **`4.0 ms`** reaction, `0` fall | Front wheels halt **`≥ 15 cm`** before stair edge on wet granite; `FAULT_CLIFF_DROP` latched + hill-hold engaged | `[ ]` |
| **P12** | **`15 cm` Unfenced Lateral Podium Curb / Open Drain Grate** | `63 kg`, `50°` oblique approach at `0.55 m/s` to `15 cm` drop / missing drain cover | Margin **`20.1 cm`**, trigger `411 mm`, **`4.0 ms`** reaction, `0` tip-over | Halts with all 4 wheels cleanly on podium (`≥ 15 cm` margin); refuses restart until manually cleared | `[ ]` |

---

*End of `HydBot-4W` Hardware Blueprint & Safety Manual. All firmware source files, unit tests, and verification reports reside under [hardware/stm32_safety_shield/](file:///c:/my_folder/deccan-heights-sim/hardware/stm32_safety_shield/).*
