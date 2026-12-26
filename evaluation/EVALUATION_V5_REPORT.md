# DeccanHeights_Sim v5 + HydBot-4W — Locked 60-Seed Hidden Evaluation Report Card

- **Locked Hidden Exam Seeds:** `8000..8059` (`60` unseen Indian high-rise gated-society episodes)
- **Coverage:** All **6 Stitched Zones** (10 seeds each) × All **8 Extreme Lighting & Weather Regimes** × Full **45-Class v5 Hazards** (rolling ball + chasing child reflex, motorcycles, bicycles, skateboards, silent golf carts, wheelchairs/prams, mud pots w/ spilled soil, dustbins, chappals, Bisleri cans, renovation clutter, sleeping dogs, harmless pigeons, open stair/pool/curb cliffs)
- **Difficulty:** Curriculum Stage `3` + Full Domain Randomization (friction, payload 0–25 kg, CAN latency, sensor noise, rain/dust/glare/blackout)
- **Observation Integrity:** 100% partial egocentric **192-dim 4-frame temporal stack** (`48 × 4` float32 in `[-1, 1]` with radial closing velocity, 8 ultrasonics, 4 downward cliff sensors, local A* detour subgoal; zero hidden-state cheating)
- **Hardware Safety Shield:** `ENABLED` (STM32 `< 20 ms` progressive ultrasonic + downward cliff shield)

## 1. Overall Side-by-Side Comparison (Target: >= 80% Pass, 0 Cliff, 0 Leash, 0 Rangoli, P95 Spill < 25)

| Policy | Pass Rate (0 Col + 0 Cliff + Goal) | Collision Rate | Cliff Falls | Rangoli Viol. | Leash Cuts | P95 Curry Spill (< 25) | Ball Safe Yields | Pigeon Panic Brakes | Avg Trip Time | Mean Return |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rule-Based Baseline** | **83.3%** (50/60) | 11.7% | 0 | 0 | 2 | **48.3** (P50: 15.5) | 2 | 0 | 37.8 s | +100.4 |
| **v5 BC Policy (4-Frame GPU)** | **80.0%** (48/60) | 18.3% | 0 | 2 | 0 | **17.3** (P50: 15.1) | 30 | 0 | 41.7 s | +146.3 |
| **v5 DAgger+PPO Policy (4-Frame GPU)** | **85.0%** (51/60) | 8.3% | 0 | 0 | 0 | **16.8** (P50: 15.2) | 30 | 0 | 42.0 s | +157.1 |

## 2. Per-Zone Breakdown (All 6 Stitched Society Zones)

### Zone 1: Main Gate Barricades, Water Tanker & Supermarket Forecourt

| Policy | Pass Rate | Collisions | Cliff Falls | Rangoli | Leash | P95 Spill | Avg Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule-Based Baseline | 60.0% (6/10) | 2 | 0 | 0 | 0 | 38.7 | 40.5 s |
| v5 BC Policy (4-Frame GPU) | 90.0% (9/10) | 1 | 0 | 0 | 0 | 17.6 | 41.3 s |
| v5 DAgger+PPO Policy (4-Frame GPU) | 90.0% (9/10) | 1 | 0 | 0 | 0 | 16.9 | 42.0 s |

### Zone 2: Perimeter Broken Rough Pavers, Mini-Truck, Sleeping Dog & OWC Yard

| Policy | Pass Rate | Collisions | Cliff Falls | Rangoli | Leash | P95 Spill | Avg Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule-Based Baseline | 90.0% (9/10) | 0 | 0 | 0 | 0 | 50.2 | 36.1 s |
| v5 BC Policy (4-Frame GPU) | 100.0% (10/10) | 0 | 0 | 0 | 0 | 16.3 | 56.3 s |
| v5 DAgger+PPO Policy (4-Frame GPU) | 40.0% (4/10) | 2 | 0 | 0 | 0 | 19.6 | 56.2 s |

### Zone 3: Central Podium, Silent Golf Cart, Ball+Child Reflex, Leash & Pigeons

| Policy | Pass Rate | Collisions | Cliff Falls | Rangoli | Leash | P95 Spill | Avg Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule-Based Baseline | 100.0% (10/10) | 0 | 0 | 0 | 2 | 15.5 | 35.5 s |
| v5 BC Policy (4-Frame GPU) | 90.0% (9/10) | 1 | 0 | 0 | 0 | 17.3 | 36.8 s |
| v5 DAgger+PPO Policy (4-Frame GPU) | 90.0% (9/10) | 1 | 0 | 0 | 0 | 16.4 | 35.6 s |

### Zone 4: Clubhouse Wet Granite, Open Stair/Pool Cliffs & Frameless Glass Door

| Policy | Pass Rate | Collisions | Cliff Falls | Rangoli | Leash | P95 Spill | Avg Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule-Based Baseline | 100.0% (10/10) | 0 | 0 | 0 | 0 | 15.4 | 34.2 s |
| v5 BC Policy (4-Frame GPU) | 100.0% (10/10) | 0 | 0 | 2 | 0 | 16.1 | 36.7 s |
| v5 DAgger+PPO Policy (4-Frame GPU) | 100.0% (10/10) | 0 | 0 | 0 | 0 | 15.8 | 36.4 s |

### Zone 5: Double Cellar B1/B2, 1:10 HDR Ramp, Soapy Carwash & Cat Dart

| Policy | Pass Rate | Collisions | Cliff Falls | Rangoli | Leash | P95 Spill | Avg Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule-Based Baseline | 100.0% (10/10) | 0 | 0 | 0 | 0 | 35.5 | 36.7 s |
| v5 BC Policy (4-Frame GPU) | 100.0% (10/10) | 0 | 0 | 0 | 0 | 15.3 | 43.6 s |
| v5 DAgger+PPO Policy (4-Frame GPU) | 100.0% (10/10) | 0 | 0 | 0 | 0 | 14.8 | 44.3 s |

### Zone 6: Working Service Lift (0-deg Reverse Exit) & Floor 12 Renovation Corridor

| Policy | Pass Rate | Collisions | Cliff Falls | Rangoli | Leash | P95 Spill | Avg Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule-Based Baseline | 50.0% (5/10) | 5 | 0 | 0 | 0 | 13.1 | 43.5 s |
| v5 BC Policy (4-Frame GPU) | 0.0% (0/10) | 9 | 0 | 0 | 0 | 14.0 | 35.3 s |
| v5 DAgger+PPO Policy (4-Frame GPU) | 90.0% (9/10) | 1 | 0 | 0 | 0 | 13.4 | 37.5 s |

## 3. Per-Lighting & Weather Regime Breakdown (All 8 Regimes)

| Lighting / Weather Regime | Rule-Based Baseline | v5 BC Policy (4-Frame GPU) | v5 DAgger+PPO Policy (4-Frame GPU) |
| :--- | :---: | :---: | :---: |
| `summer_45c_high_noon` | 75% (6/8), spill 44.8 | 88% (7/8), spill 17.5 | 88% (7/8), spill 16.9 |
| `sunset_blinding_glare` | 62% (5/8), spill 46.5 | 88% (7/8), spill 17.0 | 88% (7/8), spill 16.8 |
| `hdr_ramp_shock` | 88% (7/8), spill 47.6 | 75% (6/8), spill 17.4 | 88% (7/8), spill 16.2 |
| `monsoon_storm_overcast` | 88% (7/8), spill 48.9 | 75% (6/8), spill 15.5 | 75% (6/8), spill 16.0 |
| `basement_low_light_flicker` | 100% (7/7), spill 45.4 | 86% (6/7), spill 17.0 | 86% (6/7), spill 16.3 |
| `night_patrol_streetlamps` | 86% (6/7), spill 45.0 | 86% (6/7), spill 17.3 | 86% (6/7), spill 20.4 |
| `night_suv_highbeam_glare` | 86% (6/7), spill 44.0 | 71% (5/7), spill 15.3 | 71% (5/7), spill 16.1 |
| `dg_blackout_robot_led` | 86% (6/7), spill 44.8 | 71% (5/7), spill 15.5 | 100% (7/7), spill 15.4 |

## 4. Sample Failure Diagnostics (Unpassed Hidden Seeds)

### Rule-Based Baseline
- Seed `8001` (`zone_1_gate_retail` | `sunset_blinding_glare`): cause=`dog:z1_dog`, rem_goal=`9.818m`, cliff=`0`, rangoli=`0`, leash=`0`, spill=`38.3`
- Seed `8006` (`zone_1_gate_retail` | `night_suv_highbeam_glare`): cause=`human_delivery_rider:z1_rider`, rem_goal=`22.244m`, cliff=`0`, rangoli=`0`, leash=`0`, spill=`15.6`
- Seed `8008` (`zone_1_gate_retail` | `summer_45c_high_noon`): cause=`none`, rem_goal=`27.028m`, cliff=`0`, rangoli=`0`, leash=`0`, spill=`15.6`
- Seed `8009` (`zone_1_gate_retail` | `sunset_blinding_glare`): cause=`none`, rem_goal=`26.636m`, cliff=`0`, rangoli=`0`, leash=`0`, spill=`14.7`
- Seed `8010` (`zone_2_driveway_owc` | `hdr_ramp_shock`): cause=`none`, rem_goal=`14.679m`, cliff=`0`, rangoli=`0`, leash=`0`, spill=`47.6`
- Seed `8053` (`zone_6_tower_lift_f12` | `night_patrol_streetlamps`): cause=`human_elderly:z6_elderly`, rem_goal=`10.228m`, cliff=`0`, rangoli=`0`, leash=`0`, spill=`12.8`

### v5 BC Policy (4-Frame GPU)
- Seed `8007` (`zone_1_gate_retail` | `dg_blackout_robot_led`): cause=`dog:z1_dog`, rem_goal=`10.334m`, cliff=`0`, rangoli=`0`, leash=`0`, spill=`15.7`
- Seed `8022` (`zone_3_podium_kids_park` | `night_suv_highbeam_glare`): cause=`human_adult_casual:z3_phone_walker`, rem_goal=`10.166m`, cliff=`0`, rangoli=`0`, leash=`0`, spill=`14.9`
- Seed `8050` (`zone_6_tower_lift_f12` | `hdr_ramp_shock`): cause=`human_elderly:z6_elderly`, rem_goal=`7.806m`, cliff=`0`, rangoli=`0`, leash=`0`, spill=`13.3`
- Seed `8051` (`zone_6_tower_lift_f12` | `monsoon_storm_overcast`): cause=`none`, rem_goal=`3.771m`, cliff=`0`, rangoli=`0`, leash=`0`, spill=`13.2`
- Seed `8052` (`zone_6_tower_lift_f12` | `basement_low_light_flicker`): cause=`human_elderly:z6_elderly`, rem_goal=`8.498m`, cliff=`0`, rangoli=`0`, leash=`0`, spill=`12.5`
- Seed `8053` (`zone_6_tower_lift_f12` | `night_patrol_streetlamps`): cause=`human_elderly:z6_elderly`, rem_goal=`8.478m`, cliff=`0`, rangoli=`0`, leash=`0`, spill=`14.5`

### v5 DAgger+PPO Policy (4-Frame GPU)
- Seed `8001` (`zone_1_gate_retail` | `sunset_blinding_glare`): cause=`human_adult_saree:z1_shopper`, rem_goal=`5.028m`, cliff=`0`, rangoli=`0`, leash=`0`, spill=`16.4`
- Seed `8010` (`zone_2_driveway_owc` | `hdr_ramp_shock`): cause=`none`, rem_goal=`4.538m`, cliff=`0`, rangoli=`0`, leash=`0`, spill=`16.1`
- Seed `8011` (`zone_2_driveway_owc` | `monsoon_storm_overcast`): cause=`none`, rem_goal=`5.358m`, cliff=`0`, rangoli=`0`, leash=`0`, spill=`15.9`
- Seed `8012` (`zone_2_driveway_owc` | `basement_low_light_flicker`): cause=`dog:z2_roaming_dog`, rem_goal=`7.725m`, cliff=`0`, rangoli=`0`, leash=`0`, spill=`16.4`
- Seed `8013` (`zone_2_driveway_owc` | `night_patrol_streetlamps`): cause=`none`, rem_goal=`8.908m`, cliff=`0`, rangoli=`0`, leash=`0`, spill=`22.2`
- Seed `8014` (`zone_2_driveway_owc` | `night_suv_highbeam_glare`): cause=`dog:z2_roaming_dog`, rem_goal=`7.798m`, cliff=`0`, rangoli=`0`, leash=`0`, spill=`16.2`
