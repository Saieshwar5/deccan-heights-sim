# HydBot-4W Production Vision Data Suite v2 (`HydBot_4W_Production_DataSuite_v2`)

A **4-Pack Production Multi-Brain Vision Suite** designed for door-to-door autonomous delivery robots operating in Indian high-rise gated communities (Main Gate → Podium → Basement B1 → Tower Lobby → Elevator → Corridor → Apartment Door).

Instead of cramming distant vehicles, 14-pixel elevator floor buttons, and apartment flat numbers into one overloaded detector, HydBot-4W runs **4 specialized, low-latency Jetson Orin Nano brains**:

| Pack | Role on Robot | Format | Clean Images | Verified Labels | Archive Size |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Pack 1: `Pack1_NavObstacle_20Class_v2`** | 20-Class Outdoor + Indoor Navigation & Safety (18 diverse sources incl. IIIT-Hyderabad `IDD`, IISc `UVH-26`, OpenImages V7 Kids/Doors/Bikes, COCO, IndoorVG, DoorDetect, Night Pedestrians, Wheelchairs, Indian Stairs & Trash) | YOLOv8 + COCO | **11,076** | **57,263 boxes** | `771.1 MB` |
| **Pack 2: `Pack2_DoorState_OpenClosed_v1`** | 2ms Door & Lift-Door Open vs. Closed State Classifier | YOLOv8-Cls ImageFolder | **1,063** | **1,063 states** (`open`/`closed`) | `37.5 MB` |
| **Pack 3: `Pack3_ElevatorButtons_v1`** | 18-Class High-Rise Elevator Panel & Button Detector (`B1/G/1..30/Open/Close/Up/Down/Alarm/LED`) | YOLOv8 + COCO | **1,913** | **19,317 button boxes** | `36.9 MB` |
| **Pack 4: `Pack4_ApartmentDoorNumbers_OCR_v1`** | 100% Real Apartment/House Door Number Per-Digit Detector (`0`–`9`) + Full-String OCR (`JSONL`/`CSV`) | YOLOv8 + COCO + OCR | **4,498** | **9,032 digit boxes + 4,498 strings** | `26.4 MB` |
| **Suite Total** | **4 Specialized Production Brains** | | **18,550** | **85,612 boxes + 5,561 cls/OCR** | **`871.9 MB`** |

> **Strict Quality & Integrity Guarantees (Verified with 0 Errors):**
> - **100% Real-World Val & Test:** Zero synthetic leakage into `val` (`1,354` real images) or `test` (`1,249` real images) of Pack 1; Packs 2, 3, and 4 are **100% real-world**.
> - **Visual QA Rejection Proof:** During visual QA inspection, a candidate room-number dataset (`w11342900/roomnumber`) was caught containing cartoon 3D synthetic houses and was immediately rejected so Pack 4 stays 100% real-world.
> - **64-bit Perceptual dHash Deduplication:** Automatically stripped exact & near-duplicate burst frames across all 4 packs (585 duplicates dropped in Pack 1, 86 in Pack 3, 37 in Pack 2, plus 1,850 bad/overlapping boxes sanitized in Pack 1).

## Pack 1 — Unified 20-Class Navigation & Obstacle Breakdown (`57,263` Clean Boxes)

| ID | Class Name | Train | Val (Real) | Test (Real) | Total Boxes | Loss Weight |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `00` | `person_adult` (incl. night B1 pedestrians) | 11,625 | 1,733 | 1,319 | **14,677** | `0.50×` |
| `01` | `child_kid` (OpenImages Boy/Girl + synthetic) | 856 | 131 | 109 | **1,096** | `1.62×` |
| `02` | `car` (Indian hatchbacks/SUVs/sedans) | 6,250 | 1,052 | 734 | **8,036** | `0.60×` |
| `03` | `two_wheeler` (scooters/motorcycles) | 6,303 | 1,375 | 745 | **8,423** | `0.58×` |
| `04` | `bicycle` (pedal bicycles) | 576 | 91 | 74 | **741** | `1.97×` |
| `05` | `three_wheeler` (Indian auto-rickshaws) | 1,844 | 597 | 240 | **2,681** | `1.03×` |
| `06` | `heavy_vehicle` (trucks, buses, water tankers) | 2,834 | 443 | 348 | **3,625** | `0.89×` |
| `07` | `dog` (stray & pet dogs) | 1,063 | 164 | 135 | **1,362** | `1.45×` |
| `08` | `wheelchair_or_cart` (wheelchairs, trolleys) | 1,339 | 209 | 169 | **1,717** | `1.29×` |
| `09` | `pothole_or_manhole` | 815 | 125 | 103 | **1,043** | `1.66×` |
| `10` | `speed_breaker` (IEEE Indian speed breakers) | 667 | 101 | 85 | **853** | `1.83×` |
| `11` | `cone_or_barrier` | 256 | 40 | 33 | **329** | `2.95×` |
| `12` | `stairs_or_curb` (incl. Indian indoor stairs) | 190 | 32 | 26 | **248** | `3.40×` |
| `13` | `potted_plant_or_tree` | 823 | 128 | 104 | **1,055** | `1.65×` |
| `14` | `bin_or_furniture` (bins, chairs, benches, luggage) | 2,249 | 324 | 292 | **2,865** | `1.00×` |
| `15` | `trash_or_floor_clutter` (Indian trash, shoes, boxes) | 1,514 | 233 | 196 | **1,943** | `1.21×` |
| `16` | `pole_or_pillar` | 71 | 11 | 10 | **92** | `5.00×` |
| `17` | `puddle_or_glass_trap` (glass, mirrors, puddles) | 293 | 46 | 38 | **377** | `2.76×` |
| `18` | `door_or_entrance` (apartment & indoor doors) | 964 | 149 | 126 | **1,239** | `1.52×` |
| `19` | `door_handle_or_panel` (handles, knobs, panels) | 3,834 | 560 | 467 | **4,861** | `0.77×` |

## Quick Start — 1-Click 4-Brain Training on Free Google Colab T4 GPU

1. Double-click **`Train_HydBot_Production_v2_Colab.ipynb`** inside this Google Drive folder → **Open with Google Colaboratory**.
2. Set **`Runtime → Change runtime type → T4 GPU`** → **Save**.
3. Click **`Runtime → Run all`** (you can toggle which of the 4 brains to train in Cell 2!). Trained PyTorch `.pt` and Jetson Orin Nano `.onnx` weights automatically save back into `MyDrive/HydBot_4W_Production_DataSuite_v2/trained_production_brains_v2/`.

## What You Still Must Capture Locally in Hyderabad (The Final 20% Production Edge)
Even with **18,550** diverse real images covering global + Indian benchmarks, **no public internet dataset** has:
1. Your **exact target society's elevator brand** (Kone/Otis/Schindler India touch-capacitive panels & stainless-steel mirror reflections).
2. **Indian apartment flat number plaques** (`A-1204`, `B-402` in brass/acrylic/wood on teakwood doors with shoe racks & rangoli outside).
3. **Low-angle (`0.55 m` robot camera height)** views of your own target society's Cellar B1 pillars, wet granite glare, and monsoon puddles.

Capturing just **500–1,000 smartphone images/video clips** at `0.55 m` height inside 2–3 real Hyderabad gated societies and fine-tuning these 4 pre-trained v2 brains on top of them closes the final gap to commercial deployment!
