# DeccanHeights_Sim + HydBot-4W — Locked Hidden-Seed Evaluation Report Card

- **Locked Hidden Seeds:** `5000..5059` (`60` unseen Indian high-rise society scenarios)
- **Difficulty:** Curriculum Stage `3` (Full Indian Society Micro-Hazards + Domain Randomization)
- **Hardware Safety Shield:** `ENABLED` (STM32 `< 20 ms` 8-beam ultrasonic override)
- **Observation Integrity:** 100% partial egocentric 64-dim vector (blind to frameless glass on camera radar, HDR/B1 blackout degraded, zero hidden-state cheating)

## 1. Overall Side-by-Side Comparison

| Policy | Pass Rate (0 Col + Goal) | Collision Rate | Rangoli Violations | Leash-Cut Violations | P95 Curry Spill Risk (target < 25) | Avg Trip Time | Mean Return |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rule-Based Baseline** | **11.7%** (7/60) | 53.3% | 57 (35.0%) | 0 (0.0%) | 31.7 (P50: 16.8) | 41.1 s | +1.9 |
| **BC Imitation Policy (PyTorch)** | **18.3%** (11/60) | 51.7% | 31 (16.7%) | 0 (0.0%) | 100.0 (P50: 28.2) | 43.3 s | +9.3 |
| **PPO RL Policy (Curriculum)** | **13.3%** (8/60) | 65.0% | 0 (0.0%) | 0 (0.0%) | 100.0 (P50: 33.2) | 37.9 s | +1.3 |

## 2. Per-Arena Breakdown

### Arena 1: Working Service Lift & Floor 12 Corridor

| Policy | Pass Rate | Collision Rate | Rangoli Viol. | Leash Viol. | P95 Spill | Avg Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule-Based Baseline | 13.3% (2/15) | 86.7% | 46 | 0 | 15.3 | 26.6 s |
| BC Imitation Policy (PyTorch) | 40.0% (6/15) | 60.0% | 18 | 0 | 13.4 | 39.1 s |
| PPO RL Policy (Curriculum) | 0.0% (0/15) | 93.3% | 0 | 0 | 100.0 | 15.3 s |

### Arena 2: Cellar B1 (Open Boot, Cat Dart, Blackout) & 1:10 Ramp

| Policy | Pass Rate | Collision Rate | Rangoli Viol. | Leash Viol. | P95 Spill | Avg Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule-Based Baseline | 20.0% (3/15) | 33.3% | 0 | 0 | 39.5 | 52.8 s |
| BC Imitation Policy (PyTorch) | 6.7% (1/15) | 46.7% | 0 | 0 | 62.9 | 47.9 s |
| PPO RL Policy (Curriculum) | 20.0% (3/15) | 80.0% | 0 | 0 | 100.0 | 37.3 s |

### Arena 3: Gate Barricades, Pet-Leash Podium & Frameless Glass Lobby

| Policy | Pass Rate | Collision Rate | Rangoli Viol. | Leash Viol. | P95 Spill | Avg Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule-Based Baseline | 0.0% (0/15) | 26.7% | 0 | 0 | 25.1 | 52.0 s |
| BC Imitation Policy (PyTorch) | 0.0% (0/15) | 53.3% | 0 | 0 | 100.0 | 39.9 s |
| PPO RL Policy (Curriculum) | 0.0% (0/15) | 46.7% | 0 | 0 | 66.9 | 56.0 s |

### Mixed Chaos Indian Society Episodes

| Policy | Pass Rate | Collision Rate | Rangoli Viol. | Leash Viol. | P95 Spill | Avg Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule-Based Baseline | 13.3% (2/15) | 66.7% | 11 | 0 | 24.5 | 32.9 s |
| BC Imitation Policy (PyTorch) | 26.7% (4/15) | 46.7% | 13 | 0 | 64.1 | 46.3 s |
| PPO RL Policy (Curriculum) | 33.3% (5/15) | 40.0% | 0 | 0 | 66.6 | 42.8 s |

## 3. Sample Failure Diagnostics (Top Unpassed Hidden Seeds)

### Rule-Based Baseline
- Seed `5000` (`arena_1_lift_f12`): cause=`human_adult_saree:f12_saree`, rem_goal=`14.54m`, rangoli=`2`, leash=`0`, spill=`14.0`
- Seed `5001` (`arena_1_lift_f12`): cause=`safety_grill_door:grill_door_3`, rem_goal=`1.136m`, rangoli=`7`, leash=`0`, spill=`13.0`
- Seed `5002` (`arena_1_lift_f12`): cause=`human_adult_saree:f12_saree`, rem_goal=`13.971m`, rangoli=`1`, leash=`0`, spill=`14.1`
- Seed `5004` (`arena_1_lift_f12`): cause=`safety_grill_door:grill_door_1`, rem_goal=`8.486m`, rangoli=`3`, leash=`0`, spill=`12.8`
- Seed `5005` (`arena_1_lift_f12`): cause=`shoe_rack:shoe_rack_0`, rem_goal=`14.388m`, rangoli=`2`, leash=`0`, spill=`13.1`

### BC Imitation Policy (PyTorch)
- Seed `5000` (`arena_1_lift_f12`): cause=`safety_grill_door:grill_door_1`, rem_goal=`9.189m`, rangoli=`0`, leash=`0`, spill=`12.1`
- Seed `5001` (`arena_1_lift_f12`): cause=`safety_grill_door:grill_door_1`, rem_goal=`9.486m`, rangoli=`0`, leash=`0`, spill=`10.7`
- Seed `5002` (`arena_1_lift_f12`): cause=`wall:f12_south_wall`, rem_goal=`9.685m`, rangoli=`9`, leash=`0`, spill=`14.0`
- Seed `5006` (`arena_1_lift_f12`): cause=`human_elderly:f12_elderly`, rem_goal=`4.318m`, rangoli=`1`, leash=`0`, spill=`13.2`
- Seed `5009` (`arena_1_lift_f12`): cause=`loose_footwear:footwear_1`, rem_goal=`11.027m`, rangoli=`4`, leash=`0`, spill=`12.3`

### PPO RL Policy (Curriculum)
- Seed `5000` (`arena_1_lift_f12`): cause=`wall:lift_jamb_n`, rem_goal=`18.272m`, rangoli=`0`, leash=`0`, spill=`11.3`
- Seed `5001` (`arena_1_lift_f12`): cause=`wall:lift_jamb_n`, rem_goal=`19.092m`, rangoli=`0`, leash=`0`, spill=`11.6`
- Seed `5002` (`arena_1_lift_f12`): cause=`loose_footwear:footwear_1`, rem_goal=`11.47m`, rangoli=`0`, leash=`0`, spill=`11.7`
- Seed `5003` (`arena_1_lift_f12`): cause=`wall:lift_jamb_n`, rem_goal=`17.756m`, rangoli=`0`, leash=`0`, spill=`11.3`
- Seed `5004` (`arena_1_lift_f12`): cause=`wall:lift_jamb_n`, rem_goal=`18.02m`, rangoli=`0`, leash=`0`, spill=`11.4`
