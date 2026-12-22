"""Interactive 3D underwater ROV simulation & velocity control console (ROS 2 + PyQt6).

Data flow (strictly end-to-end through ROS 2 & the decoupled firmware simulator):
    [Buttons / Velocity Sliders / Keyboard]
        -> publishes geometry_msgs/msg/Twist on /cmd_vel (10 Hz while active)
        -> motor_bridge_node -> UDP (:5005) -> firmware_sim (50 Hz, watchdog, mixer, dynamics)
        -> UDP (:5006) -> motor_bridge_node -> /motor_rpm, /motor_rpm_target, /motor_status
        -> 3D ROV Viewport moves STRICTLY from live /motor_rpm forward kinematics!

Supports both 4-thruster [FL, FR, RL, RR] and 6-thruster [FL, FR, RL, RR, VL, VR] telemetry.
Uses a pure NumPy + QPainter perspective 3D renderer (zero OpenGL dependency) so it runs
smoothly even inside virtual machines (VMware, WSLg, VirtualBox).
"""

from __future__ import annotations

from collections import deque
import json
import math
import random
import signal
import sys
import time
from typing import Deque, List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import Qt, QPointF, QRectF, QTimer
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRadialGradient,
)
from PyQt6.QtWidgets import (
    QApplication,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64MultiArray, String

MAX_RPM = 3000.0
ALL_MOTOR_NAMES = ('FL', 'FR', 'RL', 'RR', 'VL', 'VR')
MOTOR_HEX = ('#38bdf8', '#2dd4bf', '#a78bfa', '#fbbf24', '#f472b6', '#fb923c')

# Tank bounds in meters (REP-103: +X forward, +Y left, +Z up)
TANK_HALF_X = 3.0
TANK_HALF_Y = 3.0
TANK_Z_MIN = 0.0
TANK_Z_MAX = 4.0


def _rot_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """ZYX Euler rotation matrix (body -> world)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=np.float64)


def _box_faces(
    cx: float, cy: float, cz: float,
    hx: float, hy: float, hz: float,
    base_rgb: Tuple[int, int, int],
    edge_rgba: Tuple[int, int, int, int] = (15, 23, 42, 200),
    alpha: int = 255,
) -> List[Tuple[np.ndarray, Tuple[int, int, int, int], Tuple[int, int, int, int]]]:
    """Generate 6 shaded quad faces for an axis-aligned box in body coordinates."""
    v = np.array([
        [cx - hx, cy - hy, cz - hz],  # 0
        [cx + hx, cy - hy, cz - hz],  # 1
        [cx + hx, cy + hy, cz - hz],  # 2
        [cx - hx, cy + hy, cz - hz],  # 3
        [cx - hx, cy - hy, cz + hz],  # 4
        [cx + hx, cy - hy, cz + hz],  # 5
        [cx + hx, cy + hy, cz + hz],  # 6
        [cx - hx, cy + hy, cz + hz],  # 7
    ], dtype=np.float64)
    # Face index tuples + outward normal brightness factor
    defs = [
        ([4, 5, 6, 7], 1.15),  # top (+z)
        ([0, 3, 2, 1], 0.55),  # bottom (-z)
        ([1, 2, 6, 5], 0.95),  # front (+x)
        ([0, 4, 7, 3], 0.72),  # back (-x)
        ([2, 3, 7, 6], 0.85),  # left (+y)
        ([0, 1, 5, 4], 0.78),  # right (-y)
    ]
    r, g, b = base_rgb
    faces = []
    for idxs, shade in defs:
        rgb = (
            min(255, int(r * shade)),
            min(255, int(g * shade)),
            min(255, int(b * shade)),
            alpha,
        )
        faces.append((v[idxs], rgb, edge_rgba))
    return faces


class Rov3DRosNode(Node):
    """ROS 2 pub/sub bridge for the interactive 3D ROV simulator."""

    def __init__(self) -> None:
        super().__init__('rov_3d_sim')
        self.num_motors = 6
        self.motor_names: List[str] = list(ALL_MOTOR_NAMES)
        self.actual_rpm: List[float] = [0.0] * 6
        self.target_rpm: List[float] = [0.0] * 6
        self.motor_states: List[str] = ['IDLE'] * 6
        self.status: str = 'WAITING'
        self.watchdog_active: bool = False
        self.fault_flags: int = 0
        self.last_telemetry_time: float = 0.0
        self.last_cmd_pub_time: float = 0.0
        self.rx_count: int = 0
        self.tx_count: int = 0

        self.create_subscription(Float64MultiArray, '/motor_rpm', self._rpm_cb, 10)
        self.create_subscription(Float64MultiArray, '/motor_rpm_target', self._target_cb, 10)
        self.create_subscription(String, '/motor_status', self._status_cb, 10)
        self._cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

    def _rpm_cb(self, msg: Float64MultiArray) -> None:
        n = min(6, len(msg.data))
        if n >= 4:
            self.num_motors = n
            vals = [float(v) for v in msg.data[:n]]
            if n < 6:
                vals.extend([0.0] * (6 - n))
            self.actual_rpm = vals
            self.last_telemetry_time = time.monotonic()
            self.rx_count += 1

    def _target_cb(self, msg: Float64MultiArray) -> None:
        n = min(6, len(msg.data))
        if n >= 4:
            vals = [float(v) for v in msg.data[:n]]
            if n < 6:
                vals.extend([0.0] * (6 - n))
            self.target_rpm = vals

    def _status_cb(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
            self.status = str(payload.get('status', 'OK'))
            self.watchdog_active = bool(payload.get('watchdog_active', False))
            self.fault_flags = int(payload.get('fault_flags', 0))
            names = payload.get('motor_names', [])
            if len(names) >= 4:
                padded_names = [str(s) for s in names[:6]]
                while len(padded_names) < 6:
                    padded_names.append(ALL_MOTOR_NAMES[len(padded_names)])
                self.motor_names = padded_names
            states = payload.get('motor_states', [])
            if len(states) >= 4:
                padded_states = [str(s) for s in states[:6]]
                while len(padded_states) < 6:
                    padded_states.append('N/A')
                self.motor_states = padded_states
        except (ValueError, TypeError):
            pass

    def publish_cmd(self, vx: float, vy: float, vz: float, wz: float) -> None:
        twist = Twist()
        twist.linear.x = float(vx)
        twist.linear.y = float(vy)
        twist.linear.z = float(vz)
        twist.angular.z = float(wz)
        self._cmd_pub.publish(twist)
        self.last_cmd_pub_time = time.monotonic()
        self.tx_count += 1


class Viewport3D(QWidget):
    """Custom anti-aliased perspective-projected 3D underwater ROV viewport."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(520, 480)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)

        # Camera spherical orbit coordinates (looking at tank center)
        self.cam_azim = math.radians(-38.0)
        self.cam_elev = math.radians(24.0)
        self.cam_dist = 8.4
        self._drag_pos: Optional[QPointF] = None

        # ROV 3D kinematic state (updated strictly from /motor_rpm!)
        self.pos = np.array([0.0, 0.0, 2.0], dtype=np.float64)
        self.vel_body = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.yaw = 0.0
        self.wz = 0.0
        self.roll = 0.0
        self.pitch = 0.0
        self.wall_contact = False

        # Visual animation states
        self.rpm: List[float] = [0.0] * 6
        self.num_motors = 6
        self.prop_angles: List[float] = [0.0] * 6
        self.trail: Deque[np.ndarray] = deque(maxlen=220)
        self.bubbles: List[List[float]] = []  # [x, y, z, radius, speed, life]
        self._rng = random.Random(42)

        # Static 3D ROV chassis geometry (body frame, scaled visually ~0.85m long)
        self._chassis_faces = (
            # Yellow buoyancy fairing (EyeROV-style upper shell)
            _box_faces(0.0, 0.0, 0.14, 0.36, 0.22, 0.11, (245, 184, 24), (120, 80, 10, 180))
            # Dark carbon lower frame
            + _box_faces(0.0, 0.0, -0.04, 0.33, 0.24, 0.07, (36, 48, 66), (56, 189, 248, 120))
            # Left & right tubular skids
            + _box_faces(0.0, 0.24, -0.19, 0.35, 0.035, 0.035, (71, 85, 105), (15, 23, 42, 200))
            + _box_faces(0.0, -0.24, -0.19, 0.35, 0.035, 0.035, (71, 85, 105), (15, 23, 42, 200))
            # Skid vertical struts
            + _box_faces(0.20, 0.24, -0.12, 0.028, 0.028, 0.06, (100, 116, 139))
            + _box_faces(-0.20, 0.24, -0.12, 0.028, 0.028, 0.06, (100, 116, 139))
            + _box_faces(0.20, -0.24, -0.12, 0.028, 0.028, 0.06, (100, 116, 139))
            + _box_faces(-0.20, -0.24, -0.12, 0.028, 0.028, 0.06, (100, 116, 139))
            # Front camera dome housing
            + _box_faces(0.37, 0.0, 0.03, 0.065, 0.11, 0.08, (14, 116, 144), (125, 211, 252, 230))
            # Rear electronics canister
            + _box_faces(-0.36, 0.0, 0.03, 0.055, 0.09, 0.065, (51, 65, 85), (148, 163, 184, 160))
        )

        # Thruster mounts: (idx, name, body_pos, unit_thrust_dir)
        s2 = 1.0 / math.sqrt(2.0)
        self._thrusters = [
            (0, 'FL', np.array([0.28, 0.31, -0.02]), np.array([s2, -s2, 0.0])),
            (1, 'FR', np.array([0.28, -0.31, -0.02]), np.array([s2, s2, 0.0])),
            (2, 'RL', np.array([-0.28, 0.31, -0.02]), np.array([s2, s2, 0.0])),
            (3, 'RR', np.array([-0.28, -0.31, -0.02]), np.array([s2, -s2, 0.0])),
            (4, 'VL', np.array([0.0, 0.30, 0.11]), np.array([0.0, 0.0, 1.0])),
            (5, 'VR', np.array([0.0, -0.30, 0.11]), np.array([0.0, 0.0, 1.0])),
        ]

    def reset_pose(self) -> None:
        self.pos[:] = [0.0, 0.0, 2.0]
        self.vel_body[:] = [0.0, 0.0, 0.0]
        self.yaw = 0.0
        self.wz = 0.0
        self.roll = 0.0
        self.pitch = 0.0
        self.trail.clear()
        self.bubbles.clear()

    def reset_camera(self) -> None:
        self.cam_azim = math.radians(-38.0)
        self.cam_elev = math.radians(24.0)
        self.cam_dist = 8.4

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.position()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_pos is not None:
            delta = event.position() - self._drag_pos
            self._drag_pos = event.position()
            self.cam_azim -= delta.x() * 0.008
            self.cam_elev = max(math.radians(-5.0), min(math.radians(82.0), self.cam_elev + delta.y() * 0.008))
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        self._drag_pos = None

    def wheelEvent(self, event) -> None:
        steps = event.angleDelta().y() / 120.0
        self.cam_dist = max(4.2, min(16.0, self.cam_dist - steps * 0.6))
        self.update()

    def step_physics(self, actual_rpm: List[float], num_motors: int, dt: float) -> None:
        """Integrate 3D ROV pose strictly from simulated motor RPMs."""
        self.rpm = list(actual_rpm)
        self.num_motors = num_motors

        # Filter tiny idle noise so ROV rests smoothly when idle
        eff = [0.0 if abs(v) < 25.0 else v for v in actual_rpm]
        fl, fr, rl, rr, vl, vr = eff

        # Inverse of thruster_mixer.py (REP-103: +x fwd, +y left, +z up, +wz CCW)
        norm_surge = (fl + fr + rl + rr) / (4.0 * MAX_RPM)
        norm_sway = (-fl + fr + rl - rr) / (4.0 * MAX_RPM)
        norm_heave = (vl + vr) / (2.0 * MAX_RPM) if num_motors >= 6 else 0.0
        norm_yaw = (-fl + fr - rl + rr) / (4.0 * MAX_RPM)

        # Underwater hydrodynamic drag
        drag = math.exp(-dt / 0.45)
        target_v = np.array([norm_surge * 1.65, norm_sway * 1.45, norm_heave * 1.25])
        prev_v = self.vel_body.copy()
        self.vel_body = self.vel_body * drag + (1.0 - drag) * target_v
        self.wz = self.wz * drag + (1.0 - drag) * (norm_yaw * 1.85)

        # Subtle physical roll/pitch tilt proportional to surge/sway velocity & accel
        accel_b = (self.vel_body - prev_v) / max(dt, 1e-3)
        target_pitch = max(-0.18, min(0.18, -self.vel_body[0] * 0.045 - accel_b[0] * 0.03))
        target_roll = max(-0.18, min(0.18, -self.vel_body[1] * 0.055 - accel_b[1] * 0.03))
        tilt_blend = 1.0 - math.exp(-dt / 0.25)
        self.pitch += (target_pitch - self.pitch) * tilt_blend
        self.roll += (target_roll - self.roll) * tilt_blend

        # Integrate world position & yaw
        self.yaw += self.wz * dt
        rot_yaw = _rot_matrix(0.0, 0.0, self.yaw)
        vel_world = rot_yaw @ self.vel_body
        self.pos += vel_world * dt

        # Soft clamp within underwater test tank walls
        pad_xy = 0.48
        pad_z_low = 0.24
        pad_z_high = 0.30
        hit = False
        if self.pos[0] > TANK_HALF_X - pad_xy:
            self.pos[0] = TANK_HALF_X - pad_xy
            hit = True
        elif self.pos[0] < -TANK_HALF_X + pad_xy:
            self.pos[0] = -TANK_HALF_X + pad_xy
            hit = True
        if self.pos[1] > TANK_HALF_Y - pad_xy:
            self.pos[1] = TANK_HALF_Y - pad_xy
            hit = True
        elif self.pos[1] < -TANK_HALF_Y + pad_xy:
            self.pos[1] = -TANK_HALF_Y + pad_xy
            hit = True
        if self.pos[2] > TANK_Z_MAX - pad_z_high:
            self.pos[2] = TANK_Z_MAX - pad_z_high
            hit = True
        elif self.pos[2] < TANK_Z_MIN + pad_z_low:
            self.pos[2] = TANK_Z_MIN + pad_z_low
            hit = True
        self.wall_contact = hit

        # Record 3D trajectory trail
        if np.linalg.norm(vel_world) > 0.03:
            if not self.trail or np.linalg.norm(self.pos - self.trail[-1]) > 0.09:
                self.trail.append(self.pos.copy())

        # Spin propellers & spawn subtle cavitation bubbles from active thrusters
        rot_body = _rot_matrix(self.roll, self.pitch, self.yaw)
        for idx, _name, bpos, tdir in self._thrusters:
            if idx >= self.num_motors:
                continue
            val = eff[idx]
            self.prop_angles[idx] += (val / MAX_RPM) * 20.0 * dt
            if abs(val) > 350.0 and self._rng.random() < (abs(val) / MAX_RPM) * 0.45:
                wpos = self.pos + rot_body @ bpos
                wdir = rot_body @ (-tdir * (1.0 if val >= 0 else -1.0))
                jitter = np.array([
                    self._rng.uniform(-0.04, 0.04),
                    self._rng.uniform(-0.04, 0.04),
                    self._rng.uniform(-0.04, 0.04),
                ])
                bp = wpos + wdir * 0.14 + jitter
                self.bubbles.append([
                    float(bp[0]), float(bp[1]), float(bp[2]),
                    self._rng.uniform(2.0, 4.5),
                    self._rng.uniform(0.35, 0.75),
                    1.0,
                ])

        # Update rising bubbles
        alive_bubbles = []
        for b in self.bubbles:
            b[2] += b[4] * dt
            b[5] -= dt * 0.65
            if b[5] > 0.0 and b[2] < TANK_Z_MAX:
                alive_bubbles.append(b)
        self.bubbles = alive_bubbles[-85:]

        self.update()

    def _camera_basis(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        target = np.array([0.0, 0.0, 1.8], dtype=np.float64)
        ce, se = math.cos(self.cam_elev), math.sin(self.cam_elev)
        ca, sa = math.cos(self.cam_azim), math.sin(self.cam_azim)
        cam_pos = target + self.cam_dist * np.array([ce * ca, ce * sa, se], dtype=np.float64)

        forward = target - cam_pos
        forward /= np.linalg.norm(forward)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(forward, world_up)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        return cam_pos, right, up, forward

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()

        # Deep underwater gradient backdrop
        bg = QLinearGradient(0, 0, 0, h)
        bg.setColorAt(0.0, QColor(8, 34, 62))
        bg.setColorAt(0.45, QColor(7, 24, 46))
        bg.setColorAt(1.0, QColor(5, 14, 28))
        p.fillRect(0, 0, w, h, bg)

        cam_pos, right, up, forward = self._camera_basis()
        focal = min(w, h) * 1.15
        cx, cy = w * 0.5, h * 0.52

        def project(pt: np.ndarray) -> Optional[Tuple[float, float, float]]:
            rel = pt - cam_pos
            z = float(np.dot(rel, forward))
            if z <= 0.25:
                return None
            x = float(np.dot(rel, right))
            y = float(np.dot(rel, up))
            sx = cx + (x / z) * focal
            sy = cy - (y / z) * focal
            return sx, sy, z

        def draw_line_3d(a: np.ndarray, b: np.ndarray, pen: QPen) -> None:
            pa = project(a)
            pb = project(b)
            if pa is None or pb is None:
                return
            p.setPen(pen)
            p.drawLine(QPointF(pa[0], pa[1]), QPointF(pb[0], pb[1]))

        # 1. Underwater tank floor grid (z = 0)
        grid_pen = QPen(QColor(30, 82, 128, 120), 1.0)
        border_pen = QPen(QColor(56, 189, 248, 140), 1.6)
        for v in range(-3, 4):
            pen = border_pen if abs(v) == 3 else grid_pen
            draw_line_3d(np.array([v, -3.0, 0.0]), np.array([v, 3.0, 0.0]), pen)
            draw_line_3d(np.array([-3.0, v, 0.0]), np.array([3.0, v, 0.0]), pen)

        # Tank surface frame (z = 4.0) & vertical pillars
        surf_pen = QPen(QColor(125, 211, 252, 85), 1.2, Qt.PenStyle.DashLine)
        pillar_pen = QPen(QColor(56, 189, 248, 70), 1.0)
        corners_xy = [(-3.0, -3.0), (3.0, -3.0), (3.0, 3.0), (-3.0, 3.0)]
        for i in range(4):
            x0, y0 = corners_xy[i]
            x1, y1 = corners_xy[(i + 1) % 4]
            draw_line_3d(np.array([x0, y0, TANK_Z_MAX]), np.array([x1, y1, TANK_Z_MAX]), surf_pen)
            draw_line_3d(np.array([x0, y0, 0.0]), np.array([x0, y0, TANK_Z_MAX]), pillar_pen)

        # World REP-103 origin axes triad
        origin = np.array([-2.6, -2.6, 0.05])
        draw_line_3d(origin, origin + np.array([0.8, 0.0, 0.0]), QPen(QColor(248, 113, 113), 2.4))
        draw_line_3d(origin, origin + np.array([0.0, 0.8, 0.0]), QPen(QColor(74, 222, 128), 2.4))
        draw_line_3d(origin, origin + np.array([0.0, 0.0, 0.8]), QPen(QColor(96, 165, 250), 2.4))
        p.setFont(QFont('DejaVu Sans Mono', 8, QFont.Weight.Bold))
        for label, offset, col in (
            ('+X Fwd', np.array([0.96, 0.0, 0.0]), QColor(248, 113, 113)),
            ('+Y Left', np.array([0.0, 0.96, 0.0]), QColor(74, 222, 128)),
            ('+Z Up', np.array([0.0, 0.0, 0.96]), QColor(96, 165, 250)),
        ):
            pr = project(origin + offset)
            if pr is not None:
                p.setPen(col)
                p.drawText(QPointF(pr[0] - 16, pr[1] + 4), label)

        # 2. Projected depth shadow on tank floor + vertical drop line
        shadow_pt = np.array([self.pos[0], self.pos[1], 0.02])
        ps = project(shadow_pt)
        if ps is not None:
            scale = max(0.35, 1.0 - self.pos[2] / (TANK_Z_MAX * 1.4))
            rad = (focal / ps[2]) * 0.42 * scale
            grad = QRadialGradient(QPointF(ps[0], ps[1]), rad)
            grad.setColorAt(0.0, QColor(0, 0, 0, 145))
            grad.setColorAt(1.0, QColor(0, 0, 0, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(grad))
            p.drawEllipse(QPointF(ps[0], ps[1]), rad * 1.15, rad * 0.72)
            draw_line_3d(shadow_pt, self.pos, QPen(QColor(56, 189, 248, 70), 1.0, Qt.PenStyle.DotLine))

        # 3. Fading 3D trajectory wake trail
        if len(self.trail) > 1:
            n = len(self.trail)
            for i in range(1, n):
                frac = i / n
                col = QColor(56, 189, 248, int(25 + frac * 195))
                draw_line_3d(self.trail[i - 1], self.trail[i], QPen(col, 1.2 + frac * 2.0))

        # 4. Build depth-sorted 3D ROV faces
        rot_body = _rot_matrix(self.roll, self.pitch, self.yaw)
        draw_list: List[Tuple[float, QPolygonF, QColor, QColor, float]] = []

        for verts_b, rgba, edge_rgba in self._chassis_faces:
            verts_w = (rot_body @ verts_b.T).T + self.pos
            projected = [project(v) for v in verts_w]
            if any(pr is None for pr in projected):
                continue
            avg_z = sum(pr[2] for pr in projected) / len(projected)
            poly = QPolygonF([QPointF(pr[0], pr[1]) for pr in projected])
            draw_list.append((avg_z, poly, QColor(*rgba), QColor(*edge_rgba), 1.2))

        # Painter's algorithm: farthest first
        draw_list.sort(key=lambda item: item[0], reverse=True)
        for _depth, poly, fill, edge, lw in draw_list:
            p.setPen(QPen(edge, lw))
            p.setBrush(QBrush(fill))
            p.drawPolygon(poly)

        # 5. Heading (+X) bow vector arrow
        bow_a = self.pos + rot_body @ np.array([0.44, 0.0, 0.04])
        bow_b = self.pos + rot_body @ np.array([0.82, 0.0, 0.04])
        pa, pb = project(bow_a), project(bow_b)
        if pa is not None and pb is not None:
            p.setPen(QPen(QColor(56, 189, 248, 230), 2.8))
            p.drawLine(QPointF(pa[0], pa[1]), QPointF(pb[0], pb[1]))
            p.setBrush(QColor(125, 211, 252))
            p.drawEllipse(QPointF(pb[0], pb[1]), 4.0, 4.0)

        # 6. Thruster ducts, spinning 3-blade propellers, and glowing 3D thrust arrows
        thruster_order = []
        for idx, name, bpos, tdir in self._thrusters:
            if idx >= self.num_motors:
                continue
            wpos = self.pos + rot_body @ bpos
            pr = project(wpos)
            if pr is not None:
                thruster_order.append((pr[2], idx, name, bpos, tdir, wpos, pr))
        thruster_order.sort(key=lambda item: item[0], reverse=True)

        for _z, idx, name, bpos, tdir, wpos, (sx, sy, sz) in thruster_order:
            rpm = self.rpm[idx]
            norm = max(-1.0, min(1.0, rpm / MAX_RPM))
            r_px = max(7.0, min(22.0, (focal / sz) * 0.095))
            ring_col = QColor(MOTOR_HEX[idx])

            # Thrust vector plume shooting out of thruster opposite to thrust force
            if abs(norm) > 0.02:
                sign = 1.0 if norm >= 0 else -1.0
                plume_len = 0.22 + abs(norm) * 0.72
                w_end = wpos + (rot_body @ (-tdir * sign * plume_len))
                pe = project(w_end)
                if pe is not None:
                    plume_col = QColor(52, 211, 153, 190) if norm >= 0 else QColor(251, 113, 133, 190)
                    glow_col = QColor(52, 211, 153, 65) if norm >= 0 else QColor(251, 113, 133, 65)
                    p.setPen(QPen(glow_col, 9.0 + abs(norm) * 8.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                    p.drawLine(QPointF(sx, sy), QPointF(pe[0], pe[1]))
                    p.setPen(QPen(plume_col, 2.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                    p.drawLine(QPointF(sx, sy), QPointF(pe[0], pe[1]))

            # Shrouded thruster housing
            p.setBrush(QColor(11, 18, 32, 225))
            p.setPen(QPen(ring_col, 2.2))
            p.drawEllipse(QPointF(sx, sy), r_px, r_px)

            # Spinning 3-blade propeller
            ang = self.prop_angles[idx]
            p.setPen(QPen(QColor(226, 232, 240, 235), 2.0))
            for k in range(3):
                ba = ang + k * (2.0 * math.pi / 3.0)
                bx = math.cos(ba) * (r_px * 0.78)
                by = math.sin(ba) * (r_px * 0.78)
                p.drawLine(QPointF(sx, sy), QPointF(sx + bx, sy + by))

            # Thruster label pushed outward slightly for crisp readability
            radial = bpos / max(0.1, float(np.linalg.norm(bpos)))
            pl = project(self.pos + rot_body @ (bpos + radial * 0.16))
            p.setFont(QFont('DejaVu Sans Mono', 8, QFont.Weight.Bold))
            p.setPen(ring_col)
            if pl is not None:
                p.drawText(QPointF(pl[0] - 7, pl[1] + 4), name)
            else:
                p.drawText(QPointF(sx - 8, sy - r_px - 4), name)

        # 7. Rising underwater cavitation bubbles
        p.setPen(Qt.PenStyle.NoPen)
        for bx, by, bz, brad, _bspd, life in self.bubbles:
            pb = project(np.array([bx, by, bz]))
            if pb is not None:
                alpha = max(0, min(190, int(life * 160)))
                p.setBrush(QColor(186, 230, 253, alpha))
                p.drawEllipse(QPointF(pb[0], pb[1]), brad, brad)

        # 8. Minimal HUD overlay inside 3D view
        p.setFont(QFont('DejaVu Sans Mono', 8))
        p.setPen(QColor(203, 213, 225, 225))
        hdg = math.degrees(self.yaw) % 360.0
        speed = float(np.linalg.norm(self.vel_body))
        p.drawText(
            QPointF(12, 22),
            f'X:{self.pos[0]:+5.2f}m  Y:{self.pos[1]:+5.2f}m  Z:{self.pos[2]:4.2f}m  '
            f'HDG:{hdg:5.1f}°  SPD:{speed:4.2f}m/s',
        )
        if self.wall_contact:
            p.setPen(QColor(251, 191, 36, 230))
            p.drawText(QPointF(12, 40), 'TANK WALL LIMIT (click Reset Pose)')

        p.setFont(QFont('Segoe UI', 8))
        p.setPen(QColor(148, 163, 184, 195))
        p.drawText(QPointF(12, h - 26), 'Mouse: drag to orbit 3D  •  scroll to zoom')
        p.drawText(QPointF(12, h - 10), 'Keys: W/S surge • A/D sway • Q/E yaw • R/F heave • Space stop')


class RpmChartWidget(QWidget):
    """Fixed-scale (-3200 to +3200 RPM) 8-second live scrolling chart."""

    HISTORY_S = 8.0

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 170)
        self.t_hist: Deque[float] = deque(maxlen=400)
        self.act_hist: List[Deque[float]] = [deque(maxlen=400) for _ in range(6)]
        self.tgt_hist: List[Deque[float]] = [deque(maxlen=400) for _ in range(6)]
        self.num_motors = 6
        self.motor_names = list(ALL_MOTOR_NAMES)

    def push_sample(
        self, t_rel: float, actual: List[float], target: List[float], num_motors: int, names: List[str]
    ) -> None:
        self.t_hist.append(t_rel)
        self.num_motors = num_motors
        self.motor_names = names
        for i in range(6):
            self.act_hist[i].append(actual[i])
            self.tgt_hist[i].append(target[i])
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor('#0b1220'))

        pad_l, pad_r, pad_t, pad_b = 44, 10, 10, 22
        pw = max(1, w - pad_l - pad_r)
        ph = max(1, h - pad_t - pad_b)
        y_min, y_max = -3200.0, 3200.0

        def map_y(val: float) -> float:
            return pad_t + ph * (1.0 - (val - y_min) / (y_max - y_min))

        p.setFont(QFont('DejaVu Sans Mono', 7))
        for tick in (-3000, -1500, 0, 1500, 3000):
            yy = map_y(tick)
            p.setPen(QPen(QColor('#334155' if tick == 0 else '#1e293b'), 1.0))
            p.drawLine(QPointF(pad_l, yy), QPointF(w - pad_r, yy))
            p.setPen(QColor('#64748b'))
            p.drawText(QRectF(0, yy - 7, pad_l - 6, 14), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, str(tick))

        if len(self.t_hist) > 1:
            t_end = self.t_hist[-1]
            t_start = t_end - self.HISTORY_S
            ts_list = list(self.t_hist)

            def map_x(ts: float) -> float:
                return pad_l + pw * ((ts - t_start) / self.HISTORY_S)

            for i in range(self.num_motors):
                col = QColor(MOTOR_HEX[i])
                tgt_path = QPainterPath()
                act_path = QPainterPath()
                started = False
                for ts, tv, av in zip(ts_list, self.tgt_hist[i], self.act_hist[i]):
                    if ts < t_start:
                        continue
                    xx = map_x(ts)
                    yt = map_y(tv)
                    ya = map_y(av)
                    if not started:
                        tgt_path.moveTo(xx, yt)
                        act_path.moveTo(xx, ya)
                        started = True
                    else:
                        tgt_path.lineTo(xx, yt)
                        act_path.lineTo(xx, ya)
                if started:
                    dash_pen = QPen(col, 1.0, Qt.PenStyle.DashLine)
                    dash_col = QColor(col)
                    dash_col.setAlpha(130)
                    dash_pen.setColor(dash_col)
                    p.setPen(dash_pen)
                    p.drawPath(tgt_path)
                    p.setPen(QPen(col, 1.8))
                    p.drawPath(act_path)

        # Legend row
        lx = pad_l + 2
        for i in range(self.num_motors):
            col = QColor(MOTOR_HEX[i])
            p.setPen(QPen(col, 2.2))
            p.drawLine(QPointF(lx, h - 10), QPointF(lx + 11, h - 10))
            p.setPen(QColor('#cbd5e1'))
            p.drawText(QPointF(lx + 14, h - 6), self.motor_names[i])
            lx += 48


class ThrusterBarWidget(QWidget):
    """Horizontal RPM bar with bright target tick mark and FSM state readout."""

    def __init__(self, idx: int, name: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.idx = idx
        self.name = name
        self.actual = 0.0
        self.target = 0.0
        self.state = 'IDLE'
        self.setFixedHeight(22)

    def set_data(self, name: str, actual: float, target: float, state: str) -> None:
        self.name = name
        self.actual = actual
        self.target = target
        self.state = state
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()

        p.setFont(QFont('DejaVu Sans Mono', 9, QFont.Weight.Bold))
        p.setPen(QColor(MOTOR_HEX[self.idx]))
        p.drawText(QRectF(0, 0, 26, h), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.name)

        bar_x = 30.0
        bar_w = max(70.0, w - 168.0)
        mid = bar_x + bar_w * 0.5

        p.fillRect(QRectF(bar_x, 3, bar_w, h - 6), QColor('#0b1220'))
        p.setPen(QPen(QColor('#334155'), 1.0))
        p.drawRect(QRectF(bar_x, 3, bar_w, h - 6))
        p.drawLine(QPointF(mid, 3), QPointF(mid, h - 3))

        act_c = max(-MAX_RPM, min(MAX_RPM, self.actual))
        tgt_c = max(-MAX_RPM, min(MAX_RPM, self.target))
        ax = mid + (act_c / MAX_RPM) * (bar_w * 0.5 - 2.0)
        tx = mid + (tgt_c / MAX_RPM) * (bar_w * 0.5 - 2.0)

        fill_col = QColor(MOTOR_HEX[self.idx]) if act_c >= 0 else QColor('#fb7185')
        p.fillRect(QRectF(min(mid, ax), 5, abs(ax - mid), h - 10), fill_col)

        p.setPen(QPen(QColor('#f8fafc'), 2.0))
        p.drawLine(QPointF(tx, 1), QPointF(tx, h - 1))

        p.setFont(QFont('DejaVu Sans Mono', 8))
        p.setPen(QColor('#cbd5e1'))
        p.drawText(
            QRectF(bar_x + bar_w + 6, 0, 134, h),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            f'{self.actual:+6.0f} {self.state[:12]}',
        )


class Rov3DSimWindow(QMainWindow):
    """Main application window combining controls, pipeline strip, 3D tank & telemetry."""

    def __init__(self, node: Rov3DRosNode) -> None:
        super().__init__()
        self.node = node
        self.setWindowTitle('ROV 3D Simulation — ROS 2 Velocity Control & Motor Telemetry')
        self.resize(1240, 720)
        self.setStyleSheet("""
            QMainWindow, QWidget { background-color: #0b1220; color: #e2e8f0; }
            QGroupBox {
                background-color: #111d33;
                border: 1px solid #1e293b;
                border-radius: 6px;
                margin-top: 10px;
                padding: 8px;
                font-weight: bold;
                font-size: 11px;
                color: #94a3b8;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
            QPushButton {
                background-color: #1e3a5f;
                color: #e2e8f0;
                border: none;
                border-radius: 4px;
                padding: 6px 8px;
                font-size: 11px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #2563eb; }
            QPushButton#stopBtn { background-color: #991b1b; }
            QPushButton#stopBtn:hover { background-color: #dc2626; }
            QPushButton#utilBtn { background-color: #334155; }
            QPushButton#utilBtn:hover { background-color: #475569; }
            QSlider::groove:horizontal { height: 6px; background: #1e293b; border-radius: 3px; }
            QSlider::handle:horizontal {
                background: #38bdf8; width: 14px; margin: -4px 0; border-radius: 7px;
            }
        """)

        self.publishing = False
        self.cmd_vx = 0.0
        self.cmd_vy = 0.0
        self.cmd_vz = 0.0
        self.cmd_wz = 0.0
        self._start_time = time.monotonic()
        self._last_frame = self._start_time
        self._last_cmd_pub = 0.0
        self._last_chart_t = 0.0
        self._sliders_syncing = False

        self._build_ui()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(25)  # ~40 FPS smooth simulation & ROS 2 spin

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(10, 8, 10, 10)
        outer.setSpacing(8)

        # Top pipeline status strip showing real ROS 2 data flow
        pipe_bar = QHBoxLayout()
        self.pipe_labels: List[QLabel] = []
        for idx, text in enumerate((
            '1. GUI Controls',
            '── /cmd_vel ──►',
            '2. motor_bridge_node',
            '── UDP :5005/5006 ──►',
            '3. firmware_sim (50 Hz)',
            '── /motor_rpm ──►',
            '4. 3D ROV',
        )):
            lbl = QLabel(text)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            if idx % 2 == 0:
                lbl.setStyleSheet(
                    'background-color: #111d33; border: 1px solid #334155; '
                    'border-radius: 4px; padding: 4px 10px; font-weight: bold; font-size: 11px;'
                )
            else:
                lbl.setStyleSheet('color: #64748b; font-family: "DejaVu Sans Mono"; font-size: 10px;')
            pipe_bar.addWidget(lbl)
            self.pipe_labels.append(lbl)
        pipe_bar.addStretch()
        self.status_badge = QLabel('● WAITING FOR /motor_rpm')
        self.status_badge.setStyleSheet(
            'background-color: #111d33; border: 1px solid #334155; border-radius: 4px; '
            'padding: 4px 12px; color: #fbbf24; font-family: "DejaVu Sans Mono"; font-weight: bold;'
        )
        pipe_bar.addWidget(self.status_badge)
        outer.addLayout(pipe_bar)

        # Main 3-column layout: [Controls] | [3D Viewport] | [Telemetry & Chart]
        body = QHBoxLayout()
        body.setSpacing(10)
        outer.addLayout(body, stretch=1)

        # LEFT COLUMN: Interactive Velocity Sliders & Control Buttons
        left = QVBoxLayout()
        left.setSpacing(8)
        left_wrap = QWidget()
        left_wrap.setLayout(left)
        left_wrap.setFixedWidth(252)

        slider_box = QGroupBox('VELOCITY CONTROLS (→ /cmd_vel)')
        sg = QGridLayout(slider_box)
        self.sliders: dict[str, QSlider] = {}
        self.slider_vals: dict[str, QLabel] = {}
        for row, (key, title) in enumerate((
            ('vx', 'Surge (vx)'),
            ('vy', 'Sway (vy)'),
            ('vz', 'Heave (vz)'),
            ('wz', 'Yaw (wz)'),
        )):
            lbl = QLabel(title)
            lbl.setStyleSheet('color: #e2e8f0; font-size: 11px; font-weight: normal;')
            val_lbl = QLabel('+0.00')
            val_lbl.setStyleSheet('color: #38bdf8; font-family: "DejaVu Sans Mono"; font-size: 11px;')
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(-100, 100)
            sl.setValue(0)
            sl.valueChanged.connect(self._on_slider_changed)
            sg.addWidget(lbl, row * 2, 0)
            sg.addWidget(val_lbl, row * 2, 1)
            sg.addWidget(sl, row * 2 + 1, 0, 1, 2)
            self.sliders[key] = sl
            self.slider_vals[key] = val_lbl
        left.addWidget(slider_box)

        btn_box = QGroupBox('MANEUVER PRESET BUTTONS')
        bg = QGridLayout(btn_box)
        bg.setSpacing(6)
        presets = [
            ('Forward\n(+x)', (0.6, 0.0, 0.0, 0.0)),
            ('Reverse\n(-x)', (-0.6, 0.0, 0.0, 0.0)),
            ('Sway Left\n(+y)', (0.0, 0.6, 0.0, 0.0)),
            ('Sway Right\n(-y)', (0.0, -0.6, 0.0, 0.0)),
            ('Surface\n(+z Up)', (0.0, 0.0, 0.6, 0.0)),
            ('Dive\n(-z Down)', (0.0, 0.0, -0.6, 0.0)),
            ('Yaw Left\n(+wz CCW)', (0.0, 0.0, 0.0, 0.6)),
            ('Yaw Right\n(-wz CW)', (0.0, 0.0, 0.0, -0.6)),
            ('Fwd + Left\n(0.6, 0.4)', (0.6, 0.0, 0.0, 0.4)),
            ('Spiral Climb\n(0.5, 0.4, 0.4)', (0.5, 0.0, 0.4, 0.4)),
            ('Saturated\n(0.8, 0.4)', (0.8, 0.0, 0.0, 0.4)),
            ('Zero Hold\n(0, 0, 0, 0)', (0.0, 0.0, 0.0, 0.0)),
        ]
        for i, (text, cmd) in enumerate(presets):
            b = QPushButton(text)
            b.clicked.connect(lambda _checked=False, c=cmd: self._apply_cmd(*c, start_pub=True))
            bg.addWidget(b, i // 2, i % 2)
        left.addWidget(btn_box)

        action_box = QGroupBox('SAFETY && VIEW')
        ag = QVBoxLayout(action_box)
        stop_btn = QPushButton('STOP / Test Watchdog (> 0.5 s)')
        stop_btn.setObjectName('stopBtn')
        stop_btn.clicked.connect(self._stop_publishing)
        ag.addWidget(stop_btn)

        util_row = QHBoxLayout()
        reset_pose_btn = QPushButton('Reset Pose')
        reset_pose_btn.setObjectName('utilBtn')
        reset_pose_btn.clicked.connect(lambda: self.viewport.reset_pose())
        reset_cam_btn = QPushButton('Reset Camera')
        reset_cam_btn.setObjectName('utilBtn')
        reset_cam_btn.clicked.connect(lambda: self.viewport.reset_camera())
        util_row.addWidget(reset_pose_btn)
        util_row.addWidget(reset_cam_btn)
        ag.addLayout(util_row)

        self.cmd_mode_lbl = QLabel('Mode: Idle (listening to /cmd_vel)')
        self.cmd_mode_lbl.setWordWrap(True)
        self.cmd_mode_lbl.setStyleSheet('color: #7dd3fc; font-family: "DejaVu Sans Mono"; font-size: 10px;')
        ag.addWidget(self.cmd_mode_lbl)
        left.addWidget(action_box)
        left.addStretch()
        body.addWidget(left_wrap)

        # CENTER COLUMN: 3D Underwater ROV Viewport
        self.viewport = Viewport3D()
        body.addWidget(self.viewport, stretch=1)

        # RIGHT COLUMN: Thruster Telemetry Bars & Live Scrolling RPM Chart
        right = QVBoxLayout()
        right.setSpacing(8)
        right_wrap = QWidget()
        right_wrap.setLayout(right)
        right_wrap.setFixedWidth(365)

        bar_box = QGroupBox('MOTOR RPM TELEMETRY (TARGET TICK vs ACTUAL)')
        bl = QVBoxLayout(bar_box)
        bl.setSpacing(5)
        self.bar_widgets: List[ThrusterBarWidget] = []
        for idx, name in enumerate(ALL_MOTOR_NAMES):
            bw = ThrusterBarWidget(idx, name)
            bl.addWidget(bw)
            self.bar_widgets.append(bw)
        right.addWidget(bar_box)

        chart_box = QGroupBox('LIVE RPM CHART (8 s WINDOW, ±3200 RPM)')
        cl = QVBoxLayout(chart_box)
        self.chart = RpmChartWidget()
        cl.addWidget(self.chart)
        right.addWidget(chart_box, stretch=1)

        info_box = QGroupBox('ROS 2 PACKET COUNTERS')
        il = QVBoxLayout(info_box)
        self.counter_lbl = QLabel('TX: 0  •  RX: 0  •  6 thrusters')
        self.counter_lbl.setStyleSheet('color: #cbd5e1; font-family: "DejaVu Sans Mono"; font-size: 10px;')
        il.addWidget(self.counter_lbl)
        right.addWidget(info_box)

        body.addWidget(right_wrap)

    def _on_slider_changed(self) -> None:
        if self._sliders_syncing:
            return
        vx = self.sliders['vx'].value() / 100.0
        vy = self.sliders['vy'].value() / 100.0
        vz = self.sliders['vz'].value() / 100.0
        wz = self.sliders['wz'].value() / 100.0
        self._apply_cmd(vx, vy, vz, wz, start_pub=True, sync_sliders=False)

    def _apply_cmd(
        self, vx: float, vy: float, vz: float, wz: float,
        start_pub: bool = True, sync_sliders: bool = True,
    ) -> None:
        self.cmd_vx, self.cmd_vy, self.cmd_vz, self.cmd_wz = vx, vy, vz, wz
        if sync_sliders:
            self._sliders_syncing = True
            self.sliders['vx'].setValue(int(round(max(-1.0, min(1.0, vx)) * 100)))
            self.sliders['vy'].setValue(int(round(max(-1.0, min(1.0, vy)) * 100)))
            self.sliders['vz'].setValue(int(round(max(-1.0, min(1.0, vz)) * 100)))
            self.sliders['wz'].setValue(int(round(max(-1.0, min(1.0, wz)) * 100)))
            self._sliders_syncing = False
        self.slider_vals['vx'].setText(f'{vx:+.2f}')
        self.slider_vals['vy'].setText(f'{vy:+.2f}')
        self.slider_vals['vz'].setText(f'{vz:+.2f}')
        self.slider_vals['wz'].setText(f'{wz:+.2f}')

        if start_pub:
            self.publishing = True
            self.node.publish_cmd(vx, vy, vz, wz)
            self._last_cmd_pub = time.monotonic()
            self.cmd_mode_lbl.setText(
                f'Publishing /cmd_vel @ 10 Hz:\nvx={vx:+.2f} vy={vy:+.2f} vz={vz:+.2f} wz={wz:+.2f}'
            )

    def _stop_publishing(self) -> None:
        self.publishing = False
        self._sliders_syncing = True
        for sl in self.sliders.values():
            sl.setValue(0)
        self._sliders_syncing = False
        for lbl in self.slider_vals.values():
            lbl.setText('+0.00')
        self.cmd_vx = self.cmd_vy = self.cmd_vz = self.cmd_wz = 0.0
        self.cmd_mode_lbl.setText('Stopped /cmd_vel — watchdog triggers in 0.5 s!')

    def keyPressEvent(self, event) -> None:
        if event.isAutoRepeat():
            return
        k = event.key()
        step = 0.6
        if k == Qt.Key.Key_W:
            self._apply_cmd(step, 0.0, 0.0, 0.0)
        elif k == Qt.Key.Key_S:
            self._apply_cmd(-step, 0.0, 0.0, 0.0)
        elif k == Qt.Key.Key_A:
            self._apply_cmd(0.0, step, 0.0, 0.0)
        elif k == Qt.Key.Key_D:
            self._apply_cmd(0.0, -step, 0.0, 0.0)
        elif k == Qt.Key.Key_Q:
            self._apply_cmd(0.0, 0.0, 0.0, step)
        elif k == Qt.Key.Key_E:
            self._apply_cmd(0.0, 0.0, 0.0, -step)
        elif k == Qt.Key.Key_R:
            self._apply_cmd(0.0, 0.0, step, 0.0)
        elif k == Qt.Key.Key_F:
            self._apply_cmd(0.0, 0.0, -step, 0.0)
        elif k == Qt.Key.Key_Space:
            self._stop_publishing()
        else:
            super().keyPressEvent(event)

    def _tick(self) -> None:
        if not rclpy.ok():
            self.close()
            return

        for _ in range(10):
            if not rclpy.ok():
                break
            rclpy.spin_once(self.node, timeout_sec=0.0)

        now = time.monotonic()
        dt = max(0.001, min(0.08, now - self._last_frame))
        self._last_frame = now

        # Stream /cmd_vel at 10 Hz when GUI control mode is active
        if self.publishing and (now - self._last_cmd_pub) >= 0.10:
            self.node.publish_cmd(self.cmd_vx, self.cmd_vy, self.cmd_vz, self.cmd_wz)
            self._last_cmd_pub = now

        # Update 3D ROV motion strictly from received /motor_rpm telemetry
        self.viewport.step_physics(self.node.actual_rpm, self.node.num_motors, dt)

        # Update thruster telemetry bars
        for i in range(6):
            visible = i < self.node.num_motors
            self.bar_widgets[i].setVisible(visible)
            if visible:
                self.bar_widgets[i].set_data(
                    self.node.motor_names[i],
                    self.node.actual_rpm[i],
                    self.node.target_rpm[i],
                    self.node.motor_states[i],
                )

        # Append sample to rolling RPM chart at ~25 Hz
        t_rel = now - self._start_time
        if (t_rel - self._last_chart_t) >= 0.04:
            self.chart.push_sample(
                t_rel,
                self.node.actual_rpm,
                self.node.target_rpm,
                self.node.num_motors,
                self.node.motor_names,
            )
            self._last_chart_t = t_rel

        # Update status badge & pipeline strip highlights
        tel_fresh = self.node.last_telemetry_time > 0.0 and (now - self.node.last_telemetry_time) <= 1.0
        if not tel_fresh:
            badge_text, badge_col = '● NO TELEMETRY (START SIM)', '#fbbf24'
        elif self.node.status == 'FAULT':
            badge_text, badge_col = '● FAULT ACTIVE', '#f87171'
        elif self.node.watchdog_active:
            badge_text, badge_col = '● WATCHDOG TIMEOUT (RAMP→0)', '#fb923c'
        else:
            badge_text, badge_col = '● ACTIVE (OK)', '#34d399'
        self.status_badge.setText(badge_text)
        self.status_badge.setStyleSheet(
            f'background-color: #111d33; border: 1px solid {badge_col}; border-radius: 4px; '
            f'padding: 4px 12px; color: {badge_col}; font-family: "DejaVu Sans Mono"; font-weight: bold;'
        )

        # Light up pipeline stages
        stage_cols = [
            '#34d399' if self.publishing else '#475569',
            '#34d399' if tel_fresh else '#475569',
            '#fb923c' if (tel_fresh and self.node.watchdog_active) else ('#34d399' if tel_fresh else '#475569'),
            '#38bdf8' if tel_fresh else '#475569',
        ]
        for label_idx, col in zip((0, 2, 4, 6), stage_cols):
            self.pipe_labels[label_idx].setStyleSheet(
                f'background-color: #111d33; border: 1px solid {col}; '
                f'border-radius: 4px; padding: 4px 10px; font-weight: bold; font-size: 11px; color: #e2e8f0;'
            )

        self.counter_lbl.setText(
            f'TX: {self.node.tx_count}  •  RX: {self.node.rx_count}  •  '
            f'{self.node.num_motors} thrusters'
        )


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = Rov3DRosNode()
    app = QApplication(sys.argv)

    # Allow Ctrl+C from terminal to close PyQt window cleanly
    signal.signal(signal.SIGINT, lambda *_: app.quit())

    win = Rov3DSimWindow(node)
    win.show()
    try:
        app.exec()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
