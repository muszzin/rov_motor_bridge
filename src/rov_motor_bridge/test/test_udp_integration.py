"""End-to-end non-ROS UDP integration tests for FirmwareSimulator."""

import json
import socket

import pytest

from rov_motor_bridge.firmware_sim import FirmwareSimulator, SimConfig


def test_udp_command_tracking_and_watchdog_failsafe() -> None:
    # Bind telemetry receiver to an ephemeral port
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client.bind(('127.0.0.1', 0))
    client.settimeout(0.5)
    client_port = client.getsockname()[1]

    sim = FirmwareSimulator(
        SimConfig(
            udp_host='127.0.0.1',
            udp_port=0,
            telemetry_host='127.0.0.1',
            telemetry_port=client_port,
            rate_hz=50.0,
            watchdog_timeout_s=0.5,
            noise_std_rpm=0.0,
        )
    )
    sim_addr = ('127.0.0.1', sim.bound_port)

    try:
        # Send forward + left turn command at t = 0.0 s
        cmd = json.dumps({'vx': 0.6, 'vy': 0.0, 'vz': 0.0, 'wz': 0.4, 'seq': 101})
        client.sendto(cmd.encode('utf-8'), sim_addr)

        # Advance 10 ticks (0.20 s) while still inside watchdog window
        packet = {}
        for i in range(10):
            packet = sim.step(now=i * 0.02)

        assert packet['watchdog_active'] is False
        assert packet['status'] == 'OK'
        assert packet['cmd_seq'] == 101
        assert packet['target_rpm'] == pytest.approx([600.0, 3000.0, 600.0, 3000.0])
        assert packet['actual_rpm'][0] == pytest.approx(375.3, abs=0.2)
        assert packet['actual_rpm'][1] == pytest.approx(500.0, abs=0.2)

        # Verify UDP telemetry arrived at client socket
        data, _ = client.recvfrom(4096)
        rx = json.loads(data.decode('utf-8'))
        assert rx['motor_names'] == ['FL', 'FR', 'RL', 'RR']

        # Advance past watchdog timeout (no new cmd sent) -> t = 0.52 s
        packet = sim.step(now=0.52)
        assert packet['watchdog_active'] is True
        assert packet['status'] == 'WATCHDOG_TIMEOUT'
        assert packet['target_rpm'] == [0.0, 0.0, 0.0, 0.0]

        # Malformed packet is safely ignored and counted
        client.sendto(b'{not-valid-json', sim_addr)
        sim.step(now=0.54)
        assert sim.malformed_packets == 1
    finally:
        sim.close()
        client.close()


def test_udp_proportional_saturation() -> None:
    sim = FirmwareSimulator(
        SimConfig(
            udp_host='127.0.0.1',
            udp_port=0,
            telemetry_host='127.0.0.1',
            telemetry_port=0,
            rate_hz=50.0,
            noise_std_rpm=0.0,
        )
    )
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        cmd = json.dumps({'vx': 0.8, 'vy': 0.0, 'vz': 0.0, 'wz': 0.4, 'seq': 1})
        client.sendto(cmd.encode('utf-8'), ('127.0.0.1', sim.bound_port))
        packet = sim.step(now=0.0)
        assert packet['target_rpm'] == pytest.approx([1000.0, 3000.0, 1000.0, 3000.0])
    finally:
        sim.close()
        client.close()
