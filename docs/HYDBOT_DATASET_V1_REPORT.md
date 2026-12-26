# HydBot-4W Training-Ready Dataset v1 (`HydBot_4W_YOLOv8_Dataset_v1`)

A **cleaned, deduplicated, blur-filtered, box-sanitized, and clip-aware stratified** YOLOv8 / YOLOv11 + COCO object-detection dataset combining **7 real open-source Indian & ground-robot datasets** with **synthetic Hyderabad gated-community edge cases**.

> **Zero Synthetic Leakage Rule:** `val` (`497` images) and `test` (`334` images) contain **100% REAL-WORLD images only**. Synthetic Hyderabad frames (`puddle_or_glass_trap`, `B1` pillars, `F12` corridor clutter) are placed exclusively in `train`.

## 1. Cleaning & Filtering Audit Funnel
- **Raw Labeled Candidates Scanned:** `3,827`
- **Dropped Corrupt / Unreadable:** `0`
- **Dropped Tiny (`< 200 px`):** `196`
- **Dropped Bad Exposure (Pitch-Black / Blown-Out):** `3`
- **Dropped Extreme Motion Blur:** `0`
- **Dropped Exact & Near-Duplicate Burst Frames (`dHash ≤ 4`):** `286`
- **Sanitized / Removed Invalid or Overlapping Boxes (`IoU > 0.85`):** `43`
- **Final Training-Ready Clean Images:** **`3,316`** (`train=2,485`, `val=497`, `test=334`)
- **Final Verified Clean Bounding Boxes:** **`11,620`**

## 2. Multi-Source Provenance
| Source Dataset | Raw Scanned | Clean Kept |
| :--- | :---: | :---: |
| `deccan_heights_synthetic` | 120 | **72** |
| `iisc_uvh26_indian` | 594 | **588** |
| `indian_speed_breakers` | 967 | **778** |
| `mixed_traffic_visaitech` | 289 | **286** |
| `obstacles_abtinzandi` | 1,088 | **1,021** |
| `potholes_keremberke` | 89 | **89** |
| `potholes_ryukijano` | 300 | **282** |
| `road_objects_tharun` | 380 | **200** |

## 3. Unified 14-Class Distribution
| ID | Class Name | Train Boxes | Val Boxes | Test Boxes | Total Boxes | Suggested Weight |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `00` | `person` | 280 | 48 | 37 | **365** | `1.51×` |
| `01` | `car` | 1,590 | 398 | 207 | **2,195** | `0.61×` |
| `02` | `two_wheeler` | 2,761 | 568 | 408 | **3,737** | `0.5×` |
| `03` | `three_wheeler` | 849 | 180 | 107 | **1,136** | `0.85×` |
| `04` | `heavy_vehicle` | 749 | 133 | 97 | **979** | `0.92×` |
| `05` | `dog` | 78 | 16 | 11 | **105** | `2.81×` |
| `06` | `pothole_or_manhole` | 799 | 143 | 101 | **1,043** | `0.89×` |
| `07` | `speed_breaker` | 652 | 113 | 85 | **850** | `0.99×` |
| `08` | `cone_or_barrier` | 247 | 49 | 33 | **329** | `1.59×` |
| `09` | `stairs_or_curb` | 110 | 22 | 17 | **149** | `2.36×` |
| `10` | `potted_plant_or_tree` | 126 | 25 | 17 | **168** | `2.22×` |
| `11` | `bin_or_furniture` | 323 | 55 | 42 | **420** | `1.41×` |
| `12` | `pole_or_pillar` | 68 | 14 | 10 | **92** | `3.0×` |
| `13` | `puddle_or_glass_trap` | 52 | 0 | 0 | **52** | `4.0×` |

## 4. Quick Start — Train in 1 Click (Google Colab or Your GeForce Laptop)
1. **Google Colab (Free T4 GPU):** Double-click `Train_HydBot_YOLOv8_Colab.ipynb` right inside this Google Drive folder → **Open with Google Colaboratory** → **Run All**!
2. **Local GeForce Laptop:**
```bash
unzip HydBot_4W_YOLOv8_Dataset_v1.zip
pip install ultralytics
yolo detect train model=yolov8n.pt data=HydBot_4W_YOLOv8_Dataset_v1/data.yaml epochs=60 imgsz=640 batch=16
```
