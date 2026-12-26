# HydBot-4W — Windows 11 + WSL2 Ubuntu 24.04 + ROS 2 Jazzy + Gazebo Harmonic SITL Guide

Concise, copy-paste setup guide to run the full **DeccanHeights_Sim v6 AI SITL stack** (Gazebo Harmonic + `ros_gz_bridge` + RTAB-Map Stereo VIO + 55-Class YOLO + StereoSGBM Costmap + 224-dim v6 Multi-World Policy + STM32 Safety Watchdog + Open-RMF Lift Bridge) with **NVIDIA RTX 3050 CUDA GPU passthrough** on Windows 11.

---

## 1. Install WSL2 Ubuntu 24.04 (Windows PowerShell — Admin)

Ensure you have the latest **Windows NVIDIA Game Ready / Studio Driver** installed on Windows 11 (do **not** install a separate Linux display driver inside WSL2 — WSLg automatically exposes `libcuda.so` and Vulkan/OpenGL acceleration!).

```powershell
wsl --install -d Ubuntu-24.04
wsl --set-default-version 2
wsl -d Ubuntu-24.04
```

Verify GPU passthrough inside Ubuntu 24.04:

```bash
nvidia-smi
glxinfo -B | grep -E "OpenGL renderer|Device" || true
```

---

## 2. Install ROS 2 Jazzy Jalisco + Gazebo Harmonic + RTAB-Map + Open-RMF

Run inside WSL2 Ubuntu 24.04:

```bash
sudo apt update && sudo apt install -y software-properties-common curl gnupg lsb-release git build-essential python3-pip python3-venv

# Enable ROS 2 Jazzy apt repository
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
  http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | \
  sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

sudo apt update && sudo apt install -y \
  ros-jazzy-desktop \
  ros-jazzy-ros-gz \
  ros-jazzy-robot-state-publisher \
  ros-jazzy-rtabmap-ros \
  ros-jazzy-nav2-bringup \
  ros-jazzy-rmf-demos-gz \
  python3-colcon-common-extensions \
  python3-opencv \
  python3-pil \
  python3-numpy \
  python3-serial

echo "source /opt/ros/jazzy/setup.bash" >> ~/.bashrc
source /opt/ros/jazzy/setup.bash
```

> **Note:** `ros-jazzy-ros-gz` pulls in **Gazebo Harmonic** (`gz sim`) and `ros_gz_bridge` matched to ROS 2 Jazzy.

---

## 3. Install PyTorch CUDA + Ultralytics YOLO for ROS 2 AI Nodes

Install into a venv inheriting ROS 2 system site-packages (`--system-site-packages` keeps `rclpy`, `sensor_msgs`, and `nav_msgs` visible alongside CUDA PyTorch):

```bash
cd /mnt/c/my_folder/deccan-heights-sim

python3 -m venv --system-site-packages ~/.venvs/hydbot_ros2
source ~/.venvs/hydbot_ros2/bin/activate

pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install ultralytics onnx onnxruntime-gpu

# Quick CUDA verification
python3 -c "import torch, rclpy; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 4. Build `hydbot_sim` ROS 2 Workspace (`--symlink-install`)

```bash
source /opt/ros/jazzy/setup.bash
source ~/.venvs/hydbot_ros2/bin/activate

cd /mnt/c/my_folder/deccan-heights-sim/exports/ros2_ws
colcon build --symlink-install --packages-select hydbot_sim
source install/setup.bash
```

---

## 5. Launch Full AI Software-in-the-Loop (SITL)

### Full Stitched Society (`deccan_heights_v5_stitched.sdf` + RTAB-Map + 55-cls Vision + v6 Policy + STM32 Bridge + Open-RMF Lift):

```bash
source /opt/ros/jazzy/setup.bash
source ~/.venvs/hydbot_ros2/bin/activate
source /mnt/c/my_folder/deccan-heights-sim/exports/ros2_ws/install/setup.bash

ros2 launch hydbot_sim full_ai_sitl.launch.py \
  world:=deccan_heights_v5_stitched \
  vision_backend:=pytorch \
  policy_backend:=pytorch \
  enable_rtabmap:=true \
  enable_rmf_lift_bridge:=true \
  enable_teleop_bridge:=true
```

### Targeted Training Arenas (Headless or GUI):

```bash
# Arena 1: Tower 1 Service Lift & Floor 12 Cluttered Corridor
ros2 launch hydbot_sim full_ai_sitl.launch.py world:=arena_1_lift_f12 headless:=false

# Arena 2: B1/B2 Steep Basement Ramp + HDR Lighting Transition
ros2 launch hydbot_sim full_ai_sitl.launch.py world:=arena_2_basement_ramp headless:=false

# Arena 3: Main Gate, Podium, Glass Lobby & Smart Locker
ros2 launch hydbot_sim full_ai_sitl.launch.py world:=arena_3_gate_podium_lobby headless:=false
```

When `enable_teleop_bridge:=true`, open the Live Multi-World WebRTC/HTTP Teleop & DAgger Console directly in your Windows browser at `http://localhost:8095/`.

---

## 6. Live Topic & Safety Verification Commands

Open a second WSL2 terminal (`source /opt/ros/jazzy/setup.bash`):

```bash
# Confirm live AI pipeline topics and publish rates
ros2 topic list | grep -E "hydbot|cmd_vel|lift"
ros2 topic hz /hydbot/local_costmap
ros2 topic hz /hydbot/raw_cmd_vel
ros2 topic hz /cmd_vel

# Inspect live safety overrides (glass, puddle, flood, cliff) & STM32 0xAA55 CRC status
ros2 topic echo /hydbot/safety_overrides
ros2 topic echo /hydbot/stm32_status

# Send a test Open-RMF service lift request to Floor 12 (Kone/Otis/Schindler IoT bridge)
ros2 topic pub --once /lift_requests std_msgs/msg/String \
  'data: "{\"lift_name\": \"T1_service_lift\", \"session_id\": \"HydBot-01\", \"destination_floor\": \"F12\", \"door_state\": 2, \"request_type\": 1}"'

# Inspect live Open-RMF /lift_states response
ros2 topic echo /lift_states
```

---

## 7. Deploying to Physical NVIDIA Jetson Orin Nano 8 GB (JetPack 6.x)

1. Copy `exports/jetson_models/` (`hydbot_vision_55cls.onnx`, `nav_policy_v6_multiworld.onnx`) onto the Jetson and build FP16 TensorRT engines:
   ```bash
   sudo nvpmodel -m 0 && sudo jetson_clocks
   /usr/src/tensorrt/bin/trtexec \
     --onnx=exports/jetson_models/hydbot_vision_55cls.onnx \
     --saveEngine=exports/jetson_models/hydbot_vision_55cls_fp16.engine --fp16
   /usr/src/tensorrt/bin/trtexec \
     --onnx=exports/jetson_models/nav_policy_v6_multiworld.onnx \
     --saveEngine=exports/jetson_models/nav_policy_v6_multiworld_fp16.engine --fp16 \
     --minShapes=obs_224:1x224 --optShapes=obs_224:1x224 --maxShapes=obs_224:4x224
   ```
2. Launch with TensorRT backend & physical STM32 UART (`/dev/ttyTHS1` @ 460800 baud):
   ```bash
   ros2 launch hydbot_sim full_ai_sitl.launch.py \
     vision_backend:=tensorrt policy_backend:=tensorrt serial_port:=/dev/ttyTHS1
   ```
3. Run the standalone 30 Hz edge benchmark anytime:
   ```bash
   python3 jetson_deploy/hydbot_runtime.py --simulate-jetson-bench --frames 24
   ```

---

## 8. WSL2 Troubleshooting Tips

- **Black Gazebo viewport on Windows 11 WSLg:** Export `export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA` before running `ros2 launch`.
- **Faster file I/O:** If colcon build is slow over `/mnt/c/`, clone or symlink the workspace to `~/deccan-heights-sim` inside WSL2 ext4.
- **Port 8095 Teleop Console from Windows:** WSL2 automatically forwards `0.0.0.0:8095` to Windows `http://localhost:8095/`.
