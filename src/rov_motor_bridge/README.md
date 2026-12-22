# rov_motor_bridge

ROS 2 package for an underwater ROV motor control firmware simulator and communication bridge.

It subscribes to velocity commands on `/cmd_vel`, forwards them over local UDP to a standalone 50 Hz firmware simulator, converts velocities to motor RPM using a REP-103 thruster mixing matrix, models motor response dynamics (deadband, first-order inertia lag, slew-rate limit, hard clamp, optional sensor noise, and watchdog timeout), and publishes the calculated RPM telemetry back to ROS 2 topics.

---

## System Architecture

![System Architecture](docs/system_architecture.png)

### Flow Summary
1. A command source (`rov_3d_sim`, `live_rov_sim`, or `ros2 topic pub`) publishes `geometry_msgs/msg/Twist` on `/cmd_vel`.
2. `motor_bridge_node` sends the velocity command over UDP (`127.0.0.1:5005`) to `firmware_sim`.
3. Every 20 ms (50 Hz), `firmware_sim` checks the 0.5 s watchdog timeout, mixes velocity into target RPMs, applies motor dynamics, and sends telemetry back over UDP (`127.0.0.1:5006`).
4. `motor_bridge_node` publishes `/motor_rpm`, `/motor_rpm_target`, and `/motor_status` at 50 Hz.
5. `rov_3d_sim` (and `live_rov_sim`) compute forward kinematics strictly from `/motor_rpm` to animate the ROV in real time.

---

## Topics

| Topic | Message Type | Direction | Rate | Description |
| :--- | :--- | :--- | :--- | :--- |
| `/cmd_vel` | `geometry_msgs/msg/Twist` | Subscribe | On demand | Body velocity command (`linear.x/y/z`, `angular.z`) |
| `/motor_rpm` | `std_msgs/msg/Float64MultiArray` | Publish | 50 Hz | Simulated actual RPM per thruster |
| `/motor_rpm_target` | `std_msgs/msg/Float64MultiArray` | Publish | 50 Hz | Mixer target RPM before lag and slew limiting |
| `/motor_status` | `std_msgs/msg/String` | Publish | 50 Hz | JSON status: `seq`, `cmd_seq`, `motor_names`, `motor_states`, `watchdog_active`, `fault_flags` |

Thruster ordering:
- 4-thruster mode (`config/motor_params.yaml`): `[FL, FR, RL, RR]`
- 6-thruster 3D mode (`config/motor_params_3d.yaml`): `[FL, FR, RL, RR, VL, VR]`

---

## 3D Simulation Preview

![3D ROV Simulation](docs/rov_3d_preview.png)

Controls inside `rov_3d_sim`:
- Mouse: drag to orbit camera, scroll wheel to zoom.
- Velocity sliders: `Surge (vx)`, `Sway (vy)`, `Heave (vz)`, `Yaw (wz)`.
- Preset buttons and `STOP / Test Watchdog (> 0.5 s)`.
- Keyboard: `W/S` surge, `A/D` sway, `Q/E` yaw, `R/F` heave, `Space` stop.

---

## Build

```bash
cd ~/Eyerov/rov_ws
source /opt/ros/lyrical/setup.bash
colcon build --symlink-install
source install/setup.bash
```

---

## Run the 3D Simulation (1 Terminal)

```bash
cd ~/Eyerov/rov_ws
source /opt/ros/lyrical/setup.bash
source install/setup.bash
ros2 launch rov_motor_bridge rov_3d_sim.launch.py
```

Optional arguments:
```bash
ros2 launch rov_motor_bridge rov_3d_sim.launch.py thrust_curve:=quadratic noise_std_rpm:=0.0
```

---

## Verify `/cmd_vel` and Telemetry in 3 Terminals

Stop any running 3D launch first so UDP ports `5005` and `5006` are free.

**Terminal 1 — Start simulator and ROS 2 bridge**
```bash
cd ~/Eyerov/rov_ws
source /opt/ros/lyrical/setup.bash
source install/setup.bash
ros2 launch rov_motor_bridge motor_sim.launch.py
```

**Terminal 2 — Monitor live RPM telemetry**
```bash
source /opt/ros/lyrical/setup.bash
ros2 topic echo /motor_rpm
```
(Replace `/motor_rpm` with `/motor_status` to watch `cmd_seq` increment and verify `watchdog_active`.)

**Terminal 3 — Publish `/cmd_vel` commands**
```bash
source /opt/ros/lyrical/setup.bash

# Forward + left turn (target RPM: [600, 3000, 600, 3000])
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.6, y: 0.0, z: 0.0}, angular: {z: 0.4}}"

# Proportional saturation (target RPM: [1000, 3000, 1000, 3000])
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.8, y: 0.0, z: 0.0}, angular: {z: 0.4}}"
```
Press `Ctrl+C` in Terminal 3 to stop publishing. After `0.5 s`, the watchdog sets the target velocity to zero and the motors decelerate smoothly back to rest.

### Check Publisher / Subscriber Connections Live
```bash
source /opt/ros/lyrical/setup.bash
ros2 topic info /cmd_vel -v    # confirms motor_bridge_node is subscribed
ros2 topic echo /cmd_vel       # prints incoming velocity commands
ros2 topic hz /cmd_vel         # confirms publish rate (~10 Hz)
ros2 run rqt_graph rqt_graph   # displays node/topic graph
```

---

## Motor Response Plot

![Step Response](docs/step_response.png)

---

## Unit Tests

The mixer, motor dynamics model, and UDP watchdog can be tested without running ROS 2:

```bash
cd ~/Eyerov/rov_ws/src/rov_motor_bridge
PYTHONPATH=. pytest -v
```

---

## Package Structure

```text
rov_motor_bridge/
├── config/
│   ├── motor_params.yaml         # 4-thruster configuration
│   └── motor_params_3d.yaml      # 6-thruster 3D configuration
├── launch/
│   ├── motor_sim.launch.py       # Headless simulator + bridge
│   └── rov_3d_sim.launch.py      # 6-thruster simulator + bridge + 3D GUI
├── rov_motor_bridge/
│   ├── thruster_mixer.py         # Mixing matrix, saturation, thrust curve (no ROS)
│   ├── motor_model.py            # Lag, slew limit, deadband, noise, FSM (no ROS)
│   ├── firmware_sim.py           # 50 Hz UDP simulator + watchdog (no ROS)
│   ├── ros2_bridge_node.py       # ROS 2 bridge node
│   ├── live_rov_sim.py           # 2D Tkinter visualizer
│   └── rov_3d_sim.py             # 3D PyQt6 visualizer & control console
├── scripts/
│   └── generate_plots.py         # Generates step_response.png and maneuver_comparison.png
├── docs/
│   ├── system_architecture.png
│   ├── rov_3d_preview.png
│   ├── step_response.png
│   └── maneuver_comparison.png
└── test/
    ├── test_mixer.py
    ├── test_motor_model.py
    └── test_udp_integration.py
```
