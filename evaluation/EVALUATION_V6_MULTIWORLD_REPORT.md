# DeccanHeights_Sim v6 + HydBot-4W — Locked 100-Seed 5-World Generalization Exam Report

- **Locked Unseen Exam Seeds:** `9000..9099` (`100` unseen episodes: **20 seeds × 5 completely different Indian Society World Archetypes**)
- **Coverage:** All **5 Society World Archetypes** × All **8 Weather/Lighting Regimes** × All **6 Hardware Fault Profiles** (`nominal`, `flat_tire_pull`, `dead_ultrasonic`, `summer_45c_derate`, `shifting_25kg_load`, `low_battery_sag`)
- **Observation & Control Integrity:** 100% partial egocentric **224-dim 4-frame temporal stack** (`56 × 4` float32 in `[-1, 1]`) + **3D Continuous Action** `[cmd_v_norm, cmd_omega_norm, voice_chime_trigger]` + Local 2D Grid A* Detour Subgoal (zero hidden-state cheating)
- **STM32 Hardware Safety Shield:** `ENABLED` (progressive ultrasonic stop w/ dead-sensor fault isolation + downward cliff/open-drain halt + deep-flood `> 6 cm` abort guard)

## 1. Overall Side-by-Side Comparison (Target: >= 88% Pass, 0 Cliff/Drain, 0 Deep Flood, 0 Rangoli/Leash, P95 Spill < 25)

| Policy | Pass Rate | Collision Rate | Cliff / Drain Falls | Deep Flood Entries | Rangoli Viol. | Leash Cuts | P95 Curry Spill (< 25) | Avg Trip Time | Mean Return |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v6 Rule-Based Baseline** | **25.0%** (25/100) | 7.0% | 0 | 0 | 0 | 5 | **45.1** (P50: 32.3) | 67.4 s | +57.5 |
| **v6 BC Policy (4-Frame GPU)** | **98.0%** (98/100) | 2.0% | 0 | 0 | 0 | 0 | **19.1** (P50: 15.7) | 54.1 s | +194.9 |
| **v6 Multi-World DAgger+PPO** | **97.0%** (97/100) | 3.0% | 0 | 0 | 0 | 0 | **19.1** (P50: 15.9) | 54.3 s | +193.3 |

## 2. Interactive Social Psychology & Building Operations KPIs

| Policy | Chatting Crowd Polite Chime Passes | Full-Lift Waits / Retries | Guard STOP Obeyed | Guard STOP Violated | Rolling-Ball Safe Yields | Frameless Glass Stops |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v6 Rule-Based Baseline** | 0 | 26 | 0 | 0 | 8 | 20 |
| **v6 BC Policy (4-Frame GPU)** | 54 | 32 | 27 | 0 | 40 | 20 |
| **v6 Multi-World DAgger+PPO** | 54 | 32 | 27 | 0 | 40 | 20 |

## 3. Per-World Generalization Breakdown (20 Unseen Seeds per Indian Society Archetype)

### World 1 — Deccan Mega High-Rise (1.80m Corridor, 1.05m Lift, B1 Ramp, Kids Park Ball+Child, Rangoli, Leash)

| Policy | Pass Rate | Collisions | Cliff/Drain | Deep Flood | Rangoli | Leash | P95 Spill | Chime Passes | Full-Lift Waits | Guard Obeyed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| v6 Rule-Based Baseline | **50.0%** (10/20) | 0 | 0 | 0 | 0 | 0 | 40.0 | 0 | 8 | 0 |
| v6 BC Policy (4-Frame GPU) | **90.0%** (18/20) | 2 | 0 | 0 | 0 | 0 | 19.0 | 7 | 8 | 7 |
| v6 Multi-World DAgger+PPO | **85.0%** (17/20) | 3 | 0 | 0 | 0 | 0 | 19.1 | 7 | 8 | 7 |

### World 2 — Older Tight Mid-Size Apartment (1.45m Corridor, Narrow 0.85m Lift +35cm Margin, Shared 4m Road, Stilt Columns, Chatting Crowd)

| Policy | Pass Rate | Collisions | Cliff/Drain | Deep Flood | Rangoli | Leash | P95 Spill | Chime Passes | Full-Lift Waits | Guard Obeyed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| v6 Rule-Based Baseline | **0.0%** (0/20) | 0 | 0 | 0 | 0 | 0 | 45.6 | 0 | 3 | 0 |
| v6 BC Policy (4-Frame GPU) | **100.0%** (20/20) | 0 | 0 | 0 | 0 | 0 | 18.2 | 20 | 9 | 0 |
| v6 Multi-World DAgger+PPO | **100.0%** (20/20) | 0 | 0 | 0 | 0 | 0 | 19.0 | 20 | 9 | 0 |

### World 3 — Gated Villa Community (Curved Street, Sprinkler Wet Zone, Low Branch, Deep Flood >6cm NO-GO, Open Storm Drain Cliff, Dogs/Cyclists)

| Policy | Pass Rate | Collisions | Cliff/Drain | Deep Flood | Rangoli | Leash | P95 Spill | Chime Passes | Full-Lift Waits | Guard Obeyed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| v6 Rule-Based Baseline | **45.0%** (9/20) | 7 | 0 | 0 | 0 | 5 | 16.9 | 0 | 0 | 0 |
| v6 BC Policy (4-Frame GPU) | **100.0%** (20/20) | 0 | 0 | 0 | 0 | 0 | 19.1 | 0 | 0 | 0 |
| v6 Multi-World DAgger+PPO | **100.0%** (20/20) | 0 | 0 | 0 | 0 | 0 | 18.3 | 0 | 0 | 0 |

### World 4 — Ultra-Luxury Glass & Marble Tower (Mirror Marble mu_wet=0.18, Revolving Glass NO-GO -> Side Swing Door, Plush Carpet Drag, 6-Lift Bank)

| Policy | Pass Rate | Collisions | Cliff/Drain | Deep Flood | Rangoli | Leash | P95 Spill | Chime Passes | Full-Lift Waits | Guard Obeyed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| v6 Rule-Based Baseline | **30.0%** (6/20) | 0 | 0 | 0 | 0 | 0 | 46.7 | 0 | 8 | 0 |
| v6 BC Policy (4-Frame GPU) | **100.0%** (20/20) | 0 | 0 | 0 | 0 | 0 | 19.6 | 14 | 8 | 0 |
| v6 Multi-World DAgger+PPO | **100.0%** (20/20) | 0 | 0 | 0 | 0 | 0 | 19.8 | 14 | 8 | 0 |

### World 5 — Heavy Renovation Handover Society (Dusty 1.65m Corridor, Plywood Lift, Plastic Dust Curtain, Granite Slabs, Scaffolding, Mixer, Guard STOP/DETOUR)

| Policy | Pass Rate | Collisions | Cliff/Drain | Deep Flood | Rangoli | Leash | P95 Spill | Chime Passes | Full-Lift Waits | Guard Obeyed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| v6 Rule-Based Baseline | **0.0%** (0/20) | 0 | 0 | 0 | 0 | 0 | 36.7 | 0 | 7 | 0 |
| v6 BC Policy (4-Frame GPU) | **100.0%** (20/20) | 0 | 0 | 0 | 0 | 0 | 17.6 | 13 | 7 | 20 |
| v6 Multi-World DAgger+PPO | **100.0%** (20/20) | 0 | 0 | 0 | 0 | 0 | 18.0 | 13 | 7 | 20 |

## 4. Hardware-Fault Resilience Breakdown (All 6 Fault Profiles Across All 5 Worlds)

| Hardware Fault Profile | v6 Rule-Based Baseline | v6 BC Policy (4-Frame GPU) | v6 Multi-World DAgger+PPO |
| :--- | :---: | :---: | :---: |
| `nominal` | **23.5%** (4/17), spill 40.2 | **94.1%** (16/17), spill 16.9 | **100.0%** (17/17), spill 16.9 |
| `flat_tire_pull` | **29.4%** (5/17), spill 40.0 | **94.1%** (16/17), spill 16.6 | **94.1%** (16/17), spill 16.9 |
| `dead_ultrasonic` | **17.6%** (3/17), spill 40.5 | **100.0%** (17/17), spill 16.9 | **100.0%** (17/17), spill 17.9 |
| `summer_45c_derate` | **11.8%** (2/17), spill 32.7 | **100.0%** (17/17), spill 15.4 | **100.0%** (17/17), spill 15.1 |
| `shifting_25kg_load` | **31.2%** (5/16), spill 46.7 | **100.0%** (16/16), spill 19.6 | **93.8%** (15/16), spill 19.8 |
| `low_battery_sag` | **37.5%** (6/16), spill 32.5 | **100.0%** (16/16), spill 15.2 | **93.8%** (15/16), spill 15.3 |

## 5. Weather & Lighting Regime Breakdown (All 8 Regimes)

| Weather / Lighting Regime | v6 Rule-Based Baseline | v6 BC Policy (4-Frame GPU) | v6 Multi-World DAgger+PPO |
| :--- | :---: | :---: | :---: |
| `summer_45c_high_noon` | 8% (1/13), spill 46.1 | 100% (13/13), spill 19.0 | 100% (13/13), spill 19.1 |
| `sunset_blinding_glare` | 31% (4/13), spill 45.7 | 100% (13/13), spill 18.5 | 100% (13/13), spill 19.4 |
| `hdr_ramp_shock` | 23% (3/13), spill 42.3 | 100% (13/13), spill 19.6 | 100% (13/13), spill 19.4 |
| `monsoon_storm_overcast` | 23% (3/13), spill 40.1 | 100% (13/13), spill 18.7 | 100% (13/13), spill 18.2 |
| `basement_low_light_flicker` | 33% (4/12), spill 40.3 | 100% (12/12), spill 19.1 | 92% (11/12), spill 19.1 |
| `night_patrol_streetlamps` | 33% (4/12), spill 40.6 | 100% (12/12), spill 18.3 | 92% (11/12), spill 17.5 |
| `night_suv_highbeam_glare` | 25% (3/12), spill 40.2 | 100% (12/12), spill 17.7 | 100% (12/12), spill 18.8 |
| `dg_blackout_robot_led` | 25% (3/12), spill 42.7 | 83% (10/12), spill 17.5 | 92% (11/12), spill 18.6 |

## 6. Sample Failure Diagnostics (Unpassed Locked Seeds)

### v6 Rule-Based Baseline
- Seed `9000` (`world_1_deccan_highrise` | `nominal` | `summer_45c_high_noon`): cause=`none`, rem_goal=`10.983m`, cliff=`0`, flood=`0`, rangoli=`0`, leash=`0`, spill=`33.7`
- Seed `9002` (`world_1_deccan_highrise` | `dead_ultrasonic` | `hdr_ramp_shock`): cause=`none`, rem_goal=`10.928m`, cliff=`0`, flood=`0`, rangoli=`0`, leash=`0`, spill=`33.7`
- Seed `9003` (`world_1_deccan_highrise` | `summer_45c_derate` | `monsoon_storm_overcast`): cause=`none`, rem_goal=`4.68m`, cliff=`0`, flood=`0`, rangoli=`0`, leash=`0`, spill=`26.3`
- Seed `9006` (`world_1_deccan_highrise` | `nominal` | `dg_blackout_robot_led`): cause=`none`, rem_goal=`10.982m`, cliff=`0`, flood=`0`, rangoli=`0`, leash=`0`, spill=`34.0`
- Seed `9009` (`world_1_deccan_highrise` | `summer_45c_derate` | `hdr_ramp_shock`): cause=`none`, rem_goal=`11.02m`, cliff=`0`, flood=`0`, rangoli=`0`, leash=`0`, spill=`26.4`
- Seed `9012` (`world_1_deccan_highrise` | `nominal` | `night_suv_highbeam_glare`): cause=`none`, rem_goal=`4.653m`, cliff=`0`, flood=`0`, rangoli=`0`, leash=`0`, spill=`33.8`
- Seed `9014` (`world_1_deccan_highrise` | `dead_ultrasonic` | `summer_45c_high_noon`): cause=`none`, rem_goal=`10.93m`, cliff=`0`, flood=`0`, rangoli=`0`, leash=`0`, spill=`33.8`
- Seed `9015` (`world_1_deccan_highrise` | `summer_45c_derate` | `sunset_blinding_glare`): cause=`none`, rem_goal=`11.029m`, cliff=`0`, flood=`0`, rangoli=`0`, leash=`0`, spill=`26.3`

### v6 BC Policy (4-Frame GPU)
- Seed `9006` (`world_1_deccan_highrise` | `nominal` | `dg_blackout_robot_led`): cause=`human_adult_saree:w1_res`, rem_goal=`4.402m`, cliff=`0`, flood=`0`, rangoli=`0`, leash=`0`, spill=`16.6`
- Seed `9013` (`world_1_deccan_highrise` | `flat_tire_pull` | `dg_blackout_robot_led`): cause=`human_adult_saree:w1_res`, rem_goal=`4.808m`, cliff=`0`, flood=`0`, rangoli=`0`, leash=`0`, spill=`15.4`

### v6 Multi-World DAgger+PPO
- Seed `9004` (`world_1_deccan_highrise` | `shifting_25kg_load` | `basement_low_light_flicker`): cause=`wall:corridor_wall_n`, rem_goal=`6.783m`, cliff=`0`, flood=`0`, rangoli=`0`, leash=`0`, spill=`19.1`
- Seed `9005` (`world_1_deccan_highrise` | `low_battery_sag` | `night_patrol_streetlamps`): cause=`wall:corridor_wall_n`, rem_goal=`4.937m`, cliff=`0`, flood=`0`, rangoli=`0`, leash=`0`, spill=`15.0`
- Seed `9013` (`world_1_deccan_highrise` | `flat_tire_pull` | `dg_blackout_robot_led`): cause=`human_adult_saree:w1_res`, rem_goal=`4.548m`, cliff=`0`, flood=`0`, rangoli=`0`, leash=`0`, spill=`15.4`
