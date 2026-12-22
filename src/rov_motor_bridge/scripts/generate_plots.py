"""Generate verification step-response and maneuver plots from the actual simulator."""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Allow running directly without installing the package
PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from rov_motor_bridge.motor_model import MotorBank, MotorParams
from rov_motor_bridge.thruster_mixer import MixerConfig, ThrusterMixer


def run_worked_example() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate t=0..4.0 s: idle -> (vx=0.6, wz=0.4) at 0.2 s -> watchdog drop at 2.2 s."""
    dt = 0.02
    n_steps = 201
    mixer = ThrusterMixer(MixerConfig(max_rpm=3000.0, k_yaw=1.0, thrust_curve='linear'))
    bank = MotorBank(
        mixer.motor_names,
        MotorParams(
            max_rpm=3000.0,
            tau_s=0.20,
            max_accel_rpm_s=2500.0,
            deadband_rpm=50.0,
            noise_std_rpm=0.0,
        ),
    )

    t = np.zeros(n_steps)
    targets = np.zeros((n_steps, 4))
    actuals = np.zeros((n_steps, 4))

    for i in range(n_steps):
        now = i * dt
        t[i] = now
        if 0.2 <= now < 2.2:
            cmd = mixer.mix(vx=0.6, vy=0.0, vz=0.0, wz=0.4)
        else:
            cmd = mixer.mix(vx=0.0, vy=0.0, vz=0.0, wz=0.0)
        targets[i] = cmd
        if i == 0:
            actuals[i] = 0.0
        else:
            actuals[i] = bank.step(cmd, dt)
    return t, targets, actuals


def run_maneuver_sequence() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate surge, sway left, yaw left, and oversized proportional saturation."""
    dt = 0.02
    segments = [
        (0.0, 1.5, (0.5, 0.0, 0.0), 'Surge (+x)'),
        (1.5, 3.0, (0.0, 0.6, 0.0), 'Sway (+y)'),
        (3.0, 4.5, (0.0, 0.0, 0.6), 'Yaw (+wz)'),
        (4.5, 6.0, (0.8, 0.0, 0.4), 'Saturated\n(0.8, 0.4)'),
        (6.0, 7.5, (0.0, 0.0, 0.0), 'Watchdog\nStop'),
    ]
    n_steps = int(7.5 / dt) + 1
    mixer = ThrusterMixer(MixerConfig(max_rpm=3000.0, k_yaw=1.0, thrust_curve='linear'))
    bank = MotorBank(
        mixer.motor_names,
        MotorParams(
            max_rpm=3000.0,
            tau_s=0.20,
            max_accel_rpm_s=2500.0,
            deadband_rpm=50.0,
            noise_std_rpm=5.0,
        ),
        seed=7,
    )

    t = np.zeros(n_steps)
    targets = np.zeros((n_steps, 4))
    actuals = np.zeros((n_steps, 4))

    for i in range(n_steps):
        now = i * dt
        t[i] = now
        vx = vy = wz = 0.0
        for start, end, (svx, svy, swz), _ in segments:
            if start <= now < end:
                vx, vy, wz = svx, svy, swz
                break
        cmd = mixer.mix(vx=vx, vy=vy, vz=0.0, wz=wz)
        targets[i] = cmd
        actuals[i] = bank.step(cmd, dt)
    return t, targets, actuals


def main() -> None:
    out_dir = os.path.join(PKG_ROOT, 'docs')
    os.makedirs(out_dir, exist_ok=True)

    # 1. Worked example step-response plot
    t, targets, actuals = run_worked_example()
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    ax.plot(t, targets[:, 1], '--', color='#0f766e', linewidth=1.6, alpha=0.8, label='FR & RR Target (3000 RPM)')
    ax.plot(t, actuals[:, 1], '-', color='#0f766e', linewidth=2.4, label='FR & RR Actual RPM')
    ax.plot(t, targets[:, 0], '--', color='#1d4ed8', linewidth=1.6, alpha=0.8, label='FL & RL Target (600 RPM)')
    ax.plot(t, actuals[:, 0], '-', color='#1d4ed8', linewidth=2.4, label='FL & RL Actual RPM')
    ax.axvline(0.2, color='#0f766e', linestyle=':', linewidth=1.3, label='cmd_vel received (0.2 s)')
    ax.axvline(2.2, color='#b45309', linestyle=':', linewidth=1.5, label='Watchdog timeout -> 0 (2.2 s)')

    ax.annotate(
        'Slew-limited ramp\n(2500 RPM/s)',
        xy=(0.70, 1250),
        xytext=(0.30, 1850),
        arrowprops=dict(arrowstyle='->', color='#334155', lw=1.1),
        fontsize=9,
        bbox=dict(boxstyle='round,pad=0.3', fc='#f8fafc', ec='#cbd5e1'),
    )
    ax.annotate(
        '1st-order inertia lag\n(tau = 0.20 s)',
        xy=(1.55, 2930),
        xytext=(1.42, 2150),
        arrowprops=dict(arrowstyle='->', color='#334155', lw=1.1),
        fontsize=9,
        bbox=dict(boxstyle='round,pad=0.3', fc='#f8fafc', ec='#cbd5e1'),
    )

    ax.set_title('ROV Motor Step Response — Forward + Left Turn (vx = 0.6, wz = 0.4, 50 Hz)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Time (s)', fontsize=10)
    ax.set_ylabel('Motor Speed (RPM)', fontsize=10)
    ax.set_xlim(0.0, 4.0)
    ax.set_ylim(-100, 3250)
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(loc='upper right', fontsize=8.5, frameon=True)
    fig.tight_layout()
    step_path = os.path.join(out_dir, 'step_response.png')
    fig.savefig(step_path)
    plt.close(fig)

    # 2. Multi-maneuver sequence plot (with 5 RPM sensor noise)
    t2, targets2, actuals2 = run_maneuver_sequence()
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)
    colors = ['#1d4ed8', '#0f766e', '#7c3aed', '#d97706']
    labels = ['FL', 'FR', 'RL', 'RR']
    for idx in range(4):
        ax.plot(t2, targets2[:, idx], '--', color=colors[idx], linewidth=1.0, alpha=0.45)
        ax.plot(t2, actuals2[:, idx], '-', color=colors[idx], linewidth=1.8, label=f'{labels[idx]} actual')

    phase_labels = [
        (0.75, 'Surge\n(+x)'),
        (2.25, 'Sway Left\n(+y)'),
        (3.75, 'Yaw Left\n(+wz)'),
        (5.25, 'Saturated\n(0.8, 0.4)'),
        (6.75, 'Watchdog\nStop'),
    ]
    for boundary in (1.5, 3.0, 4.5, 6.0):
        ax.axvline(boundary, color='#64748b', linestyle=':', linewidth=1.0, alpha=0.7)
    for center, text in phase_labels:
        ax.text(center, 3580, text, ha='center', va='top', fontsize=8.5, color='#334155', fontweight='bold')

    ax.set_title('Multi-Maneuver Verification (Surge, Sway, Yaw, Proportional Saturation, Watchdog Stop)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Time (s)', fontsize=10)
    ax.set_ylabel('Motor Speed (RPM)', fontsize=10)
    ax.set_xlim(0.0, 7.5)
    ax.set_ylim(-2300, 3720)
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(loc='lower left', ncol=4, fontsize=8.5, frameon=True)
    fig.tight_layout()
    maneuver_path = os.path.join(out_dir, 'maneuver_comparison.png')
    fig.savefig(maneuver_path)
    plt.close(fig)

    print(f'Saved: {step_path}')
    print(f'Saved: {maneuver_path}')


if __name__ == '__main__':
    main()
