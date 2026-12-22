"""Interactive 2D top-down ROV motion & thruster telemetry visualizer (ROS 2 + Tkinter).

Subscribes directly to the live telemetry topics produced by ``motor_bridge_node``:
    - /motor_rpm        (std_msgs/msg/Float64MultiArray)
    - /motor_rpm_target (std_msgs/msg/Float64MultiArray)
    - /motor_status     (std_msgs/msg/String)

Uses simple forward kinematics and linear underwater drag derived from the live
simulated RPM values to animate the ROV moving inside a top-down test tank with:
    - Spinning 45-degree X-config thrusters (FL, FR, RL, RR) & thrust arrows
    - Fading trajectory wake trail
    - Live status badge (IDLE / OK / WATCHDOG_TIMEOUT / FAULT)
    - Live RPM bar meters with target tick marks & FSM states
    - Fixed-scale scrolling RPM vs time chart (8 s window, -3200 to +3200 RPM)
    - Optional built-in command buttons (defaults to passive monitor mode so
      external ``ros2 topic pub`` commands and the 0.5 s watchdog work untouched)
"""

from __future__ import annotations

from collections import deque
import json
import math
import time
import tkinter as tk
from typing import Deque, List

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64MultiArray, String

MAX_RPM = 3000.0
MOTOR_NAMES = ('FL', 'FR', 'RL', 'RR')
MOTOR_COLORS = ('#38bdf8', '#2dd4bf', '#a78bfa', '#fbbf24')


class RovTelemetryNode(Node):
    """Lightweight ROS 2 node feeding live telemetry to the Tkinter visualizer."""

    def __init__(self) -> None:
        super().__init__('rov_live_visualizer')
        self.actual_rpm: List[float] = [0.0, 0.0, 0.0, 0.0]
        self.target_rpm: List[float] = [0.0, 0.0, 0.0, 0.0]
        self.motor_states: List[str] = ['IDLE', 'IDLE', 'IDLE', 'IDLE']
        self.status: str = 'WAITING'
        self.watchdog_active: bool = False
        self.last_msg_time: float = 0.0

        self.create_subscription(Float64MultiArray, '/motor_rpm', self._rpm_cb, 10)
        self.create_subscription(Float64MultiArray, '/motor_rpm_target', self._target_cb, 10)
        self.create_subscription(String, '/motor_status', self._status_cb, 10)
        self._cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

    def _rpm_cb(self, msg: Float64MultiArray) -> None:
        if len(msg.data) >= 4:
            self.actual_rpm = [float(v) for v in msg.data[:4]]
            self.last_msg_time = time.monotonic()

    def _target_cb(self, msg: Float64MultiArray) -> None:
        if len(msg.data) >= 4:
            self.target_rpm = [float(v) for v in msg.data[:4]]

    def _status_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            self.status = str(data.get('status', 'OK'))
            self.watchdog_active = bool(data.get('watchdog_active', False))
            states = data.get('motor_states', [])
            if len(states) >= 4:
                self.motor_states = [str(s) for s in states[:4]]
        except (ValueError, TypeError):
            pass

    def publish_cmd(self, vx: float, vy: float, wz: float) -> None:
        twist = Twist()
        twist.linear.x = float(vx)
        twist.linear.y = float(vy)
        twist.angular.z = float(wz)
        self._cmd_pub.publish(twist)


class LiveRovVisualizer:
    """Tkinter GUI rendering the animated ROV tank, thruster bars, and live RPM chart."""

    TANK_W = 620
    TANK_H = 560
    CHART_W = 470
    CHART_H = 220
    PX_PER_M = 65.0
    HISTORY_SECONDS = 8.0

    def __init__(self, node: RovTelemetryNode) -> None:
        self.node = node
        self.root = tk.Tk()
        self.root.title('ROV Live Simulation & Thruster Telemetry')
        self.root.configure(bg='#0b1220')
        self.root.resizable(False, False)

        # ROV kinematic state in tank pixel coordinates (heading=0 points UP)
        self.x = self.TANK_W / 2.0
        self.y = self.TANK_H / 2.0
        self.theta = 0.0
        self.vx_b = 0.0
        self.vy_b = 0.0
        self.wz_b = 0.0
        self.prop_angles = [0.0, 0.0, 0.0, 0.0]
        self.trail: Deque[tuple[float, float]] = deque(maxlen=180)

        # Rolling RPM history for the chart
        self.start_time = time.monotonic()
        self.last_frame_time = self.start_time
        self.last_cmd_pub_time = 0.0
        self.history_t: Deque[float] = deque(maxlen=400)
        self.history_actual: List[Deque[float]] = [deque(maxlen=400) for _ in range(4)]
        self.history_target: List[Deque[float]] = [deque(maxlen=400) for _ in range(4)]

        # Optional active built-in command (None = passive monitor mode)
        self.active_cmd: tuple[float, float, float] | None = None
        self.active_cmd_label = tk.StringVar(value='Mode: Passive Monitor (listening to /cmd_vel)')

        self._build_ui()
        self.root.protocol('WM_DELETE_WINDOW', self._on_close)
        self._running = True
        self._schedule_tick()

    def _build_ui(self) -> None:
        container = tk.Frame(self.root, bg='#0b1220', padx=12, pady=12)
        container.pack(fill=tk.BOTH, expand=True)

        # Left column: 2D underwater test tank
        left = tk.Frame(container, bg='#0b1220')
        left.grid(row=0, column=0, padx=(0, 12), sticky='n')

        tank_header = tk.Frame(left, bg='#0b1220')
        tank_header.pack(fill=tk.X, pady=(0, 6))
        tk.Label(
            tank_header,
            text='Top-Down Underwater Test Tank (REP-103)',
            bg='#0b1220',
            fg='#e2e8f0',
            font=('Segoe UI', 11, 'bold'),
        ).pack(side=tk.LEFT)
        self.pose_label = tk.Label(
            tank_header,
            text='x: 0.0 m  y: 0.0 m  hdg: 0°',
            bg='#0b1220',
            fg='#94a3b8',
            font=('DejaVu Sans Mono', 9),
        )
        self.pose_label.pack(side=tk.RIGHT)

        self.tank = tk.Canvas(
            left,
            width=self.TANK_W,
            height=self.TANK_H,
            bg='#0c2238',
            highlightthickness=2,
            highlightbackground='#1e3a5f',
        )
        self.tank.pack()

        hint = tk.Label(
            left,
            text='Green arrow = +RPM thrust   •   Orange arrow = -RPM thrust   •   Cyan arrow = +X bow',
            bg='#0b1220',
            fg='#64748b',
            font=('Segoe UI', 8),
        )
        hint.pack(anchor='w', pady=(4, 0))

        # Right column: status, bar meters, live scrolling chart, quick controls
        right = tk.Frame(container, bg='#0b1220')
        right.grid(row=0, column=1, sticky='n')

        # Status badge
        status_frame = tk.Frame(right, bg='#111d33', padx=10, pady=8, highlightthickness=1, highlightbackground='#1e293b')
        status_frame.pack(fill=tk.X, pady=(0, 10))
        tk.Label(
            status_frame,
            text='SYSTEM STATUS',
            bg='#111d33',
            fg='#94a3b8',
            font=('Segoe UI', 8, 'bold'),
        ).pack(side=tk.LEFT)
        self.status_badge = tk.Label(
            status_frame,
            text='● WAITING FOR /motor_rpm',
            bg='#111d33',
            fg='#fbbf24',
            font=('DejaVu Sans Mono', 9, 'bold'),
        )
        self.status_badge.pack(side=tk.RIGHT)

        # Bar meters for FL, FR, RL, RR
        bars_frame = tk.Frame(right, bg='#111d33', padx=10, pady=8, highlightthickness=1, highlightbackground='#1e293b')
        bars_frame.pack(fill=tk.X, pady=(0, 10))
        tk.Label(
            bars_frame,
            text='THRUSTER TELEMETRY (TARGET TICK vs ACTUAL RPM)',
            bg='#111d33',
            fg='#94a3b8',
            font=('Segoe UI', 8, 'bold'),
        ).pack(anchor='w', pady=(0, 6))

        self.bar_canvases: List[tk.Canvas] = []
        self.bar_texts: List[tk.Label] = []
        for idx, name in enumerate(MOTOR_NAMES):
            row = tk.Frame(bars_frame, bg='#111d33')
            row.pack(fill=tk.X, pady=3)
            tk.Label(
                row,
                text=name,
                width=3,
                bg='#111d33',
                fg=MOTOR_COLORS[idx],
                font=('DejaVu Sans Mono', 10, 'bold'),
            ).pack(side=tk.LEFT)
            c = tk.Canvas(row, width=250, height=18, bg='#0b1220', highlightthickness=1, highlightbackground='#1e293b')
            c.pack(side=tk.LEFT, padx=6)
            lbl = tk.Label(
                row,
                text='    0 RPM  IDLE',
                width=22,
                anchor='w',
                bg='#111d33',
                fg='#cbd5e1',
                font=('DejaVu Sans Mono', 8),
            )
            lbl.pack(side=tk.LEFT)
            self.bar_canvases.append(c)
            self.bar_texts.append(lbl)

        # Live scrolling RPM chart (8 s window, fixed -3200..+3200 RPM)
        chart_frame = tk.Frame(right, bg='#111d33', padx=10, pady=8, highlightthickness=1, highlightbackground='#1e293b')
        chart_frame.pack(fill=tk.X, pady=(0, 10))
        tk.Label(
            chart_frame,
            text='LIVE RPM HISTORY (8 s WINDOW, ±3200 RPM)',
            bg='#111d33',
            fg='#94a3b8',
            font=('Segoe UI', 8, 'bold'),
        ).pack(anchor='w', pady=(0, 4))
        self.chart = tk.Canvas(
            chart_frame,
            width=self.CHART_W,
            height=self.CHART_H,
            bg='#0b1220',
            highlightthickness=1,
            highlightbackground='#1e293b',
        )
        self.chart.pack()

        # Quick interactive command presets (optional)
        ctrl_frame = tk.Frame(right, bg='#111d33', padx=10, pady=8, highlightthickness=1, highlightbackground='#1e293b')
        ctrl_frame.pack(fill=tk.X)
        tk.Label(
            ctrl_frame,
            text='QUICK TEST COMMANDS (OPTIONAL — CLICK STOP FOR WATCHDOG)',
            bg='#111d33',
            fg='#94a3b8',
            font=('Segoe UI', 8, 'bold'),
        ).pack(anchor='w', pady=(0, 6))

        btn_grid = tk.Frame(ctrl_frame, bg='#111d33')
        btn_grid.pack(fill=tk.X)

        presets = [
            ('Forward\n(0.6, 0, 0)', (0.6, 0.0, 0.0)),
            ('Fwd + Left\n(0.6, 0, 0.4)', (0.6, 0.0, 0.4)),
            ('Sway Left\n(0, 0.6, 0)', (0.0, 0.6, 0.0)),
            ('Yaw Left\n(0, 0, 0.6)', (0.0, 0.0, 0.6)),
            ('Saturated\n(0.8, 0, 0.4)', (0.8, 0.0, 0.4)),
            ('Reverse\n(-0.5, 0, 0)', (-0.5, 0.0, 0.0)),
        ]
        for i, (label, cmd) in enumerate(presets):
            b = tk.Button(
                btn_grid,
                text=label,
                width=14,
                bg='#1e3a5f',
                fg='#e2e8f0',
                activebackground='#2563eb',
                activeforeground='white',
                relief=tk.FLAT,
                font=('Segoe UI', 8, 'bold'),
                command=lambda c=cmd, lbl=label.replace('\n', ' '): self._set_cmd(c, lbl),
            )
            b.grid(row=i // 3, column=i % 3, padx=3, pady=3, sticky='ew')
        for col in range(3):
            btn_grid.grid_columnconfigure(col, weight=1)

        bottom_btns = tk.Frame(ctrl_frame, bg='#111d33')
        bottom_btns.pack(fill=tk.X, pady=(4, 2))
        tk.Button(
            bottom_btns,
            text='Stop Cmd (Test Watchdog)',
            bg='#991b1b',
            fg='white',
            activebackground='#dc2626',
            activeforeground='white',
            relief=tk.FLAT,
            font=('Segoe UI', 8, 'bold'),
            command=self._clear_cmd,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 3))
        tk.Button(
            bottom_btns,
            text='Reset Pose',
            bg='#334155',
            fg='white',
            activebackground='#475569',
            activeforeground='white',
            relief=tk.FLAT,
            font=('Segoe UI', 8, 'bold'),
            command=self._reset_pose,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 3))

        tk.Label(
            ctrl_frame,
            textvariable=self.active_cmd_label,
            bg='#111d33',
            fg='#7dd3fc',
            font=('DejaVu Sans Mono', 8),
        ).pack(anchor='w', pady=(4, 0))

    def _set_cmd(self, cmd: tuple[float, float, float], label: str) -> None:
        self.active_cmd = cmd
        self.active_cmd_label.set(f'Publishing /cmd_vel @ 10 Hz: {label}')

    def _clear_cmd(self) -> None:
        self.active_cmd = None
        self.active_cmd_label.set('Mode: Passive Monitor (watchdog triggers after 0.5 s)')

    def _reset_pose(self) -> None:
        self.x = self.TANK_W / 2.0
        self.y = self.TANK_H / 2.0
        self.theta = 0.0
        self.vx_b = 0.0
        self.vy_b = 0.0
        self.wz_b = 0.0
        self.trail.clear()

    def _on_close(self) -> None:
        self._running = False
        self.root.destroy()

    def _update_physics(self, dt: float) -> None:
        rpm = self.node.actual_rpm
        # Filter tiny idle noise so the simulated ROV rests calmly at 0 RPM
        eff = [0.0 if abs(v) < 25.0 else v for v in rpm]
        fl, fr, rl, rr = eff

        # Forward kinematics matching thruster_mixer.py (REP-103: +x fwd, +y left, +wz CCW)
        norm_surge = (fl + fr + rl + rr) / (4.0 * MAX_RPM)
        norm_sway = (-fl + fr + rl - rr) / (4.0 * MAX_RPM)
        norm_yaw = (-fl + fr - rl + rr) / (4.0 * MAX_RPM)

        # Underwater acceleration with linear hydrodynamic drag
        drag = math.exp(-dt / 0.45)
        max_lin_mps = 1.6
        max_yaw_rps = 1.8
        self.vx_b = self.vx_b * drag + (1.0 - drag) * (norm_surge * max_lin_mps)
        self.vy_b = self.vy_b * drag + (1.0 - drag) * (norm_sway * max_lin_mps)
        self.wz_b = self.wz_b * drag + (1.0 - drag) * (norm_yaw * max_yaw_rps)

        # Integrate pose (theta=0 points UP on screen, +theta rotates CCW/left)
        self.theta += self.wz_b * dt
        fx, fy = -math.sin(self.theta), -math.cos(self.theta)
        lx, ly = -math.cos(self.theta), math.sin(self.theta)
        self.x += (self.vx_b * fx + self.vy_b * lx) * self.PX_PER_M * dt
        self.y += (self.vx_b * fy + self.vy_b * ly) * self.PX_PER_M * dt

        # Wrap smoothly across tank edges so ROV never gets lost off-screen
        margin = 10.0
        wrapped = False
        if self.x < -margin:
            self.x = self.TANK_W + margin
            wrapped = True
        elif self.x > self.TANK_W + margin:
            self.x = -margin
            wrapped = True
        if self.y < -margin:
            self.y = self.TANK_H + margin
            wrapped = True
        elif self.y > self.TANK_H + margin:
            self.y = -margin
            wrapped = True
        if wrapped:
            self.trail.clear()

        if math.hypot(self.vx_b, self.vy_b) > 0.03 or abs(self.wz_b) > 0.05:
            if not self.trail or math.hypot(self.x - self.trail[-1][0], self.y - self.trail[-1][1]) > 4.0:
                self.trail.append((self.x, self.y))

        # Spin propellers proportionally to actual RPM
        for i, val in enumerate(eff):
            self.prop_angles[i] += (val / MAX_RPM) * 18.0 * dt

    def _draw_tank(self) -> None:
        c = self.tank
        c.delete('all')

        # Grid lines every 1 m
        step = self.PX_PER_M
        x = (self.TANK_W / 2.0) % step
        while x < self.TANK_W:
            c.create_line(x, 0, x, self.TANK_H, fill='#14324f', width=1)
            x += step
        y = (self.TANK_H / 2.0) % step
        while y < self.TANK_H:
            c.create_line(0, y, self.TANK_W, y, fill='#14324f', width=1)
            y += step

        # Tank crosshair origin
        cx, cy = self.TANK_W / 2.0, self.TANK_H / 2.0
        c.create_line(cx - 10, cy, cx + 10, cy, fill='#254e73', width=1)
        c.create_line(cx, cy - 10, cx, cy + 10, fill='#254e73', width=1)

        # Fading trajectory trail
        if len(self.trail) > 1:
            n = len(self.trail)
            for i in range(1, n):
                p0 = self.trail[i - 1]
                p1 = self.trail[i]
                frac = i / n
                shade = int(45 + frac * 170)
                color = f'#{int(shade * 0.25):02x}{int(shade * 0.8):02x}{min(255, shade + 40):02x}'
                c.create_line(p0[0], p0[1], p1[0], p1[1], fill=color, width=2)

        # Body->screen helper
        fx, fy = -math.sin(self.theta), -math.cos(self.theta)
        lx, ly = -math.cos(self.theta), math.sin(self.theta)

        def to_screen(bx: float, by: float) -> tuple[float, float]:
            return (
                self.x + bx * fx + by * lx,
                self.y + bx * fy + by * ly,
            )

        # ROV hull polygon (pointed bow at +x)
        hull_pts = [
            to_screen(34, 0),    # nose tip
            to_screen(22, 19),   # bow left
            to_screen(-26, 19),  # stern left
            to_screen(-26, -19), # stern right
            to_screen(22, -19),  # bow right
        ]
        flat_hull = [coord for pt in hull_pts for coord in pt]
        c.create_polygon(flat_hull, fill='#1e293b', outline='#38bdf8', width=2)

        # Inner deck accent & electronics dome
        deck_pts = [to_screen(16, 11), to_screen(-18, 11), to_screen(-18, -11), to_screen(16, -11)]
        c.create_polygon([coord for pt in deck_pts for coord in pt], fill='#0f172a', outline='#334155', width=1)
        dx0, dy0 = to_screen(8, 5)
        dx1, dy1 = to_screen(-2, -5)
        c.create_oval(
            min(dx0, dx1), min(dy0, dy1), max(dx0, dx1), max(dy0, dy1),
            fill='#0284c7', outline='#7dd3fc', width=1,
        )

        # Bow +X heading arrow
        bow_start = to_screen(34, 0)
        bow_end = to_screen(54, 0)
        c.create_line(
            bow_start[0], bow_start[1], bow_end[0], bow_end[1],
            fill='#38bdf8', width=2, arrow=tk.LAST,
        )

        # Draw 4 X-config thrusters at body corners
        thruster_defs = [
            (0, 'FL', (22, 26), (1.0, -1.0)),
            (1, 'FR', (22, -26), (1.0, 1.0)),
            (2, 'RL', (-22, 26), (1.0, 1.0)),
            (3, 'RR', (-22, -26), (1.0, -1.0)),
        ]
        for idx, name, (bx, by), (tx, ty) in thruster_defs:
            px, py = to_screen(bx, by)
            rpm = self.node.actual_rpm[idx]
            norm = max(-1.0, min(1.0, rpm / MAX_RPM))

            # Strut connecting hull to thruster pod
            sx, sy = to_screen(bx * 0.72, by * 0.72)
            c.create_line(sx, sy, px, py, fill='#475569', width=3)

            # Pod circle
            r = 9
            ring_color = MOTOR_COLORS[idx]
            c.create_oval(px - r, py - r, px + r, py + r, fill='#0b1220', outline=ring_color, width=2)

            # Spinning propeller blades
            ang = self.prop_angles[idx]
            for b_off in (0.0, math.pi / 2.0):
                ba = ang + b_off
                bx_p = math.cos(ba) * (r - 2)
                by_p = math.sin(ba) * (r - 2)
                c.create_line(px - bx_p, py - by_p, px + bx_p, py + by_p, fill='#e2e8f0', width=1.6)

            # Thrust vector arrow scaled by RPM
            if abs(norm) > 0.02:
                inv = 1.0 / math.sqrt(tx * tx + ty * ty)
                arrow_len = 12.0 + abs(norm) * 38.0
                sign = 1.0 if norm >= 0 else -1.0
                ex, ey = to_screen(
                    bx + tx * inv * arrow_len * sign,
                    by + ty * inv * arrow_len * sign,
                )
                arrow_color = '#34d399' if norm >= 0 else '#fb7185'
                c.create_line(px, py, ex, ey, fill=arrow_color, width=3, arrow=tk.LAST)

            # Thruster label
            lx_lbl, ly_lbl = to_screen(bx, by + (15 if by > 0 else -15))
            c.create_text(lx_lbl, ly_lbl, text=name, fill=ring_color, font=('DejaVu Sans Mono', 8, 'bold'))

        # Update pose readout
        xm = (self.x - self.TANK_W / 2.0) / self.PX_PER_M
        ym = -(self.y - self.TANK_H / 2.0) / self.PX_PER_M
        hdg = math.degrees(self.theta) % 360.0
        self.pose_label.config(text=f'x: {xm:+.2f} m   y: {ym:+.2f} m   hdg: {hdg:5.1f}°')

    def _draw_bars(self) -> None:
        for i in range(4):
            c = self.bar_canvases[i]
            c.delete('all')
            w, h = 250, 18
            mid = w / 2.0
            c.create_line(mid, 0, mid, h, fill='#334155', width=1)

            actual = max(-MAX_RPM, min(MAX_RPM, self.node.actual_rpm[i]))
            target = max(-MAX_RPM, min(MAX_RPM, self.node.target_rpm[i]))

            ax = mid + (actual / MAX_RPM) * (mid - 4)
            color = MOTOR_COLORS[i] if actual >= 0 else '#fb7185'
            c.create_rectangle(min(mid, ax), 3, max(mid, ax), h - 3, fill=color, outline='')

            tx = mid + (target / MAX_RPM) * (mid - 4)
            c.create_line(tx, 1, tx, h - 1, fill='#f8fafc', width=2)

            state = self.node.motor_states[i]
            self.bar_texts[i].config(text=f'{actual:+6.0f} RPM  {state}')

    def _draw_chart(self, now: float) -> None:
        c = self.chart
        c.delete('all')
        w, h = self.CHART_W, self.CHART_H
        pad_l, pad_r, pad_t, pad_b = 42, 10, 10, 18
        pw = w - pad_l - pad_r
        ph = h - pad_t - pad_b
        y_min, y_max = -3200.0, 3200.0

        def map_y(val: float) -> float:
            frac = (val - y_min) / (y_max - y_min)
            return pad_t + ph * (1.0 - frac)

        # Horizontal grid lines
        for tick in (-3000, -1500, 0, 1500, 3000):
            yy = map_y(tick)
            c.create_line(pad_l, yy, w - pad_r, yy, fill='#1e293b' if tick != 0 else '#334155', width=1)
            c.create_text(pad_l - 6, yy, text=str(tick), anchor='e', fill='#64748b', font=('DejaVu Sans Mono', 7))

        t_end = now - self.start_time
        t_start = t_end - self.HISTORY_SECONDS

        def map_x(ts: float) -> float:
            return pad_l + pw * ((ts - t_start) / self.HISTORY_SECONDS)

        if len(self.history_t) > 1:
            ts_list = list(self.history_t)
            for idx in range(4):
                t_pts: List[float] = []
                a_pts: List[float] = []
                tgt_vals = list(self.history_target[idx])
                act_vals = list(self.history_actual[idx])
                for ts, tv, av in zip(ts_list, tgt_vals, act_vals):
                    if ts >= t_start:
                        xx = map_x(ts)
                        t_pts.extend((xx, map_y(tv)))
                        a_pts.extend((xx, map_y(av)))
                if len(t_pts) >= 4:
                    c.create_line(*t_pts, fill=MOTOR_COLORS[idx], width=1, dash=(3, 3))
                if len(a_pts) >= 4:
                    c.create_line(*a_pts, fill=MOTOR_COLORS[idx], width=2)

        # Legend
        for idx, name in enumerate(MOTOR_NAMES):
            lx = pad_l + 8 + idx * 54
            c.create_line(lx, h - 8, lx + 12, h - 8, fill=MOTOR_COLORS[idx], width=2)
            c.create_text(lx + 16, h - 8, text=name, anchor='w', fill='#cbd5e1', font=('DejaVu Sans Mono', 7))

    def _update_status(self, now: float) -> None:
        if self.node.last_msg_time == 0.0 or (now - self.node.last_msg_time) > 1.0:
            self.status_badge.config(text='● NO TELEMETRY (START SIM)', fg='#fbbf24')
        elif self.node.status == 'FAULT':
            self.status_badge.config(text='● FAULT ACTIVE', fg='#f87171')
        elif self.node.watchdog_active:
            self.status_badge.config(text='● WATCHDOG TIMEOUT (RAMP→0)', fg='#fb923c')
        else:
            self.status_badge.config(text='● ACTIVE (OK)', fg='#34d399')

    def _schedule_tick(self) -> None:
        if not self._running or not rclpy.ok():
            self._on_close()
            return

        # Pump incoming ROS 2 messages without blocking the GUI thread
        for _ in range(8):
            if not rclpy.ok():
                break
            rclpy.spin_once(self.node, timeout_sec=0.0)

        now = time.monotonic()
        dt = max(0.001, min(0.1, now - self.last_frame_time))
        self.last_frame_time = now

        # Optional built-in command publisher @ 10 Hz
        if self.active_cmd is not None and (now - self.last_cmd_pub_time) >= 0.10:
            self.node.publish_cmd(*self.active_cmd)
            self.last_cmd_pub_time = now

        # Append history sample
        t_rel = now - self.start_time
        self.history_t.append(t_rel)
        for i in range(4):
            self.history_actual[i].append(self.node.actual_rpm[i])
            self.history_target[i].append(self.node.target_rpm[i])

        self._update_physics(dt)
        self._draw_tank()
        self._draw_bars()
        self._draw_chart(now)
        self._update_status(now)

        # ~33 FPS smooth animation
        self.root.after(30, self._schedule_tick)

    def run(self) -> None:
        self.root.mainloop()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = RovTelemetryNode()
    try:
        viz = LiveRovVisualizer(node)
        viz.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
