"""Standalone ROV motor control firmware simulator (zero ROS dependencies).

Runs a deterministic fixed-rate control loop (default 50 Hz, dt = 0.02 s) that
mirrors real companion-PC <-> MCU communication over a local UDP loopback link:

    1. Drain pending UDP command packets (JSON: {vx, vy, vz, wz, seq})
    2. Watchdog failsafe: if no command arrives for > watchdog_timeout_s,
       force target velocity to (0, 0, 0, 0)
    3. Thruster mixer: Twist -> proportionally saturated target RPMs
    4. Motor physics model: deadband + 1st-order lag + slew limit + clamp + noise
    5. Assemble JSON telemetry packet and send back to the ROS 2 bridge via UDP
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import signal
import socket
import sys
import time
from typing import Any, Dict, Optional, Tuple

from .motor_model import MotorBank, MotorParams
from .thruster_mixer import MixerConfig, ThrusterMixer


@dataclass
class SimConfig:
    """Configuration for the standalone firmware simulator."""

    udp_host: str = '127.0.0.1'
    udp_port: int = 5005
    telemetry_host: str = '127.0.0.1'
    telemetry_port: int = 5006
    rate_hz: float = 50.0
    watchdog_timeout_s: float = 0.5
    max_rpm: float = 3000.0
    k_yaw: float = 1.0
    thrust_curve: str = 'linear'
    enable_vertical_thrusters: bool = False
    tau_s: float = 0.20
    max_accel_rpm_s: float = 2500.0
    deadband_rpm: float = 50.0
    noise_std_rpm: float = 0.0
    rng_seed: Optional[int] = None

    @classmethod
    def from_yaml(cls, path: str) -> 'SimConfig':
        """Load parameters from a ROS 2 style YAML file (or flat dict YAML)."""
        import yaml  # Imported locally so module works even without PyYAML if not loading file

        with open(path, 'r', encoding='utf-8') as f:
            raw = yaml.safe_load(f) or {}

        # Support ROS 2 node YAML format: firmware_sim -> ros__parameters
        if 'firmware_sim' in raw and isinstance(raw['firmware_sim'], dict):
            params = raw['firmware_sim'].get('ros__parameters', {})
        elif 'ros__parameters' in raw:
            params = raw['ros__parameters']
        else:
            params = raw

        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in params.items() if k in valid_fields}
        return cls(**filtered)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        fval = float(value)
        return fval if math.isfinite(fval) else default
    except (TypeError, ValueError):
        return default


class FirmwareSimulator:
    """Fixed-rate UDP motor control firmware simulator."""

    def __init__(self, config: SimConfig | None = None) -> None:
        self.config = config or SimConfig()
        if self.config.rate_hz <= 0.0:
            raise ValueError(f'rate_hz must be positive, got {self.config.rate_hz}')

        self.dt = 1.0 / self.config.rate_hz
        self.mixer = ThrusterMixer(
            MixerConfig(
                max_rpm=self.config.max_rpm,
                k_yaw=self.config.k_yaw,
                thrust_curve=self.config.thrust_curve,
                enable_vertical_thrusters=self.config.enable_vertical_thrusters,
            )
        )
        self.motor_bank = MotorBank(
            motor_names=self.mixer.motor_names,
            params=MotorParams(
                max_rpm=self.config.max_rpm,
                tau_s=self.config.tau_s,
                max_accel_rpm_s=self.config.max_accel_rpm_s,
                deadband_rpm=self.config.deadband_rpm,
                noise_std_rpm=self.config.noise_std_rpm,
            ),
            seed=self.config.rng_seed,
        )

        # Command & watchdog state
        self._cmd_vel: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._last_cmd_time: Optional[float] = None
        self._last_cmd_seq: int = 0
        self._telemetry_seq: int = 0
        self._malformed_packets: int = 0
        self._last_sender_addr: Optional[Tuple[str, int]] = None

        # UDP socket
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.config.udp_host, self.config.udp_port))
        self._sock.setblocking(False)
        self._running = False

    @property
    def bound_port(self) -> int:
        """Actual UDP port the simulator is bound to (helpful when port=0)."""
        return int(self._sock.getsockname()[1])

    @property
    def malformed_packets(self) -> int:
        return self._malformed_packets

    def _drain_commands(self, now: float) -> None:
        """Read all queued UDP command packets; keep the newest valid command."""
        while True:
            try:
                data, addr = self._sock.recvfrom(4096)
            except BlockingIOError:
                break
            except OSError:
                break

            try:
                payload = json.loads(data.decode('utf-8'))
                if not isinstance(payload, dict):
                    raise ValueError('Command packet must be a JSON object')
                vx = _safe_float(payload.get('vx', 0.0))
                vy = _safe_float(payload.get('vy', 0.0))
                vz = _safe_float(payload.get('vz', 0.0))
                wz = _safe_float(payload.get('wz', 0.0))
                seq = int(payload.get('seq', 0))
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError):
                self._malformed_packets += 1
                continue

            self._cmd_vel = (vx, vy, vz, wz)
            self._last_cmd_seq = seq
            self._last_cmd_time = now
            self._last_sender_addr = addr

    def step(self, now: Optional[float] = None) -> Dict[str, Any]:
        """Execute one deterministic 50 Hz control-loop iteration."""
        current_time = time.monotonic() if now is None else now

        # 1. Receive latest command packets
        self._drain_commands(current_time)

        # 2. Watchdog failsafe check
        if self._last_cmd_time is None:
            watchdog_active = False
            vx, vy, vz, wz = 0.0, 0.0, 0.0, 0.0
        elif (current_time - self._last_cmd_time) > self.config.watchdog_timeout_s:
            watchdog_active = True
            vx, vy, vz, wz = 0.0, 0.0, 0.0, 0.0
        else:
            watchdog_active = False
            vx, vy, vz, wz = self._cmd_vel

        # 3. Thruster mixing (inverse kinematics + proportional saturation)
        target_rpm = self.mixer.mix(vx, vy, vz, wz)

        # 4. Motor physics update
        actual_rpm = self.motor_bank.step(target_rpm, self.dt)

        # 5. Telemetry packet assembly
        self._telemetry_seq += 1
        fault_flags = self.motor_bank.fault_flags
        if fault_flags:
            status = 'FAULT'
        elif watchdog_active:
            status = 'WATCHDOG_TIMEOUT'
        else:
            status = 'OK'

        packet: Dict[str, Any] = {
            'seq': self._telemetry_seq,
            'cmd_seq': self._last_cmd_seq,
            'timestamp': time.time(),
            'motor_names': self.motor_bank.names,
            'target_rpm': [round(v, 3) for v in target_rpm],
            'actual_rpm': [round(v, 3) for v in actual_rpm],
            'motor_states': self.motor_bank.states,
            'watchdog_active': watchdog_active,
            'fault_flags': fault_flags,
            'status': status,
        }

        # Send to configured telemetry endpoint, and also reply to sender if different
        encoded = json.dumps(packet).encode('utf-8')
        targets = set()
        if self.config.telemetry_port > 0:
            targets.add((self.config.telemetry_host, self.config.telemetry_port))
        if self._last_sender_addr is not None:
            targets.add(self._last_sender_addr)

        for dest in targets:
            try:
                self._sock.sendto(encoded, dest)
            except OSError:
                # Peer not yet listening or transiently unreachable; keep looping.
                pass

        return packet

    def run(self) -> None:
        """Run the fixed-rate control loop until stopped."""
        self._running = True
        print(
            f'[firmware_sim] Listening on udp://{self.config.udp_host}:{self.bound_port} '
            f'-> telemetry udp://{self.config.telemetry_host}:{self.config.telemetry_port} '
            f'({self.config.rate_hz:.1f} Hz, watchdog={self.config.watchdog_timeout_s:.2f} s, '
            f'motors={list(self.mixer.motor_names)}, curve={self.config.thrust_curve})',
            flush=True,
        )

        next_tick = time.monotonic()
        try:
            while self._running:
                self.step(time.monotonic())
                next_tick += self.dt
                sleep_time = next_tick - time.monotonic()
                if sleep_time > 0.0:
                    time.sleep(sleep_time)
                else:
                    # Resync schedule if we fell behind significantly
                    next_tick = time.monotonic()
        finally:
            self.close()
            print('[firmware_sim] Shutdown complete.', flush=True)

    def stop(self) -> None:
        self._running = False

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Standalone ROV motor control firmware simulator (no ROS required).'
    )
    parser.add_argument('--config', type=str, default=None, help='Path to motor_params.yaml')
    parser.add_argument('--host', type=str, default=None, help='UDP bind host')
    parser.add_argument('--port', type=int, default=None, help='UDP bind port for /cmd_vel')
    parser.add_argument('--telemetry-host', type=str, default=None, help='UDP telemetry target host')
    parser.add_argument('--telemetry-port', type=int, default=None, help='UDP telemetry target port')
    parser.add_argument('--rate', type=float, default=None, help='Control loop frequency (Hz)')
    parser.add_argument('--thrust-curve', choices=('linear', 'quadratic'), default=None)
    parser.add_argument('--noise-std', type=float, default=None, help='Sensor noise std dev (RPM)')
    parser.add_argument(
        '--vertical-thrusters',
        action='store_true',
        default=None,
        help='Enable optional vertical thrusters (VL, VR)',
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    config = SimConfig.from_yaml(args.config) if args.config else SimConfig()
    if args.host is not None:
        config.udp_host = args.host
    if args.port is not None:
        config.udp_port = args.port
    if args.telemetry_host is not None:
        config.telemetry_host = args.telemetry_host
    if args.telemetry_port is not None:
        config.telemetry_port = args.telemetry_port
    if args.rate is not None:
        config.rate_hz = args.rate
    if args.thrust_curve is not None:
        config.thrust_curve = args.thrust_curve
    if args.noise_std is not None:
        config.noise_std_rpm = args.noise_std
    if args.vertical_thrusters is not None:
        config.enable_vertical_thrusters = args.vertical_thrusters

    sim = FirmwareSimulator(config)

    def _handle_signal(_signum: int, _frame: Any) -> None:
        sim.stop()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    sim.run()
    return 0


if __name__ == '__main__':
    sys.exit(main())
