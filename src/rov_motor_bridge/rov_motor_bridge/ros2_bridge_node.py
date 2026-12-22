"""ROS 2 communication bridge node between /cmd_vel, UDP firmware sim, and RPM topics.

Subscriptions:
    /cmd_vel (geometry_msgs/msg/Twist)         Velocity command (vx, vy, vz, wz)

Publications:
    /motor_rpm (std_msgs/msg/Float64MultiArray)        Simulated actual RPM per thruster
    /motor_rpm_target (std_msgs/msg/Float64MultiArray) Target RPM prior to lag/slew
    /motor_status (std_msgs/msg/String)                JSON telemetry status metadata
"""

from __future__ import annotations

import json
import socket
from typing import Any, Dict, List, Optional

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64MultiArray, MultiArrayDimension, String


def _make_rpm_msg(values: List[float]) -> Float64MultiArray:
    """Build a Float64MultiArray message with labeled motor dimension."""
    msg = Float64MultiArray()
    dim = MultiArrayDimension()
    dim.label = 'motors'
    dim.size = len(values)
    dim.stride = len(values)
    msg.layout.dim = [dim]
    msg.layout.data_offset = 0
    msg.data = [float(v) for v in values]
    return msg


class MotorBridgeNode(Node):
    """Bridges ROS 2 DDS topics and the standalone UDP firmware simulator."""

    def __init__(self) -> None:
        super().__init__('motor_bridge_node')

        # Parameters
        self.declare_parameter('udp_host', '127.0.0.1')
        self.declare_parameter('udp_port', 5005)
        self.declare_parameter('telemetry_host', '127.0.0.1')
        self.declare_parameter('telemetry_port', 5006)
        self.declare_parameter('publish_rate_hz', 50.0)
        self.declare_parameter('publish_status_topic', True)
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('motor_rpm_topic', '/motor_rpm')
        self.declare_parameter('motor_rpm_target_topic', '/motor_rpm_target')
        self.declare_parameter('motor_status_topic', '/motor_status')

        self._udp_host = str(self.get_parameter('udp_host').value)
        self._udp_port = int(self.get_parameter('udp_port').value)
        self._telemetry_host = str(self.get_parameter('telemetry_host').value)
        self._telemetry_port = int(self.get_parameter('telemetry_port').value)
        self._publish_rate_hz = float(self.get_parameter('publish_rate_hz').value)
        self._publish_status = bool(self.get_parameter('publish_status_topic').value)

        cmd_vel_topic = str(self.get_parameter('cmd_vel_topic').value)
        rpm_topic = str(self.get_parameter('motor_rpm_topic').value)
        target_topic = str(self.get_parameter('motor_rpm_target_topic').value)
        status_topic = str(self.get_parameter('motor_status_topic').value)

        if self._publish_rate_hz <= 0.0:
            raise ValueError(f'publish_rate_hz must be positive, got {self._publish_rate_hz}')

        # Non-blocking UDP socket bound to telemetry port for bidirectional comms
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self._telemetry_host, self._telemetry_port))
        self._sock.setblocking(False)
        self._sim_addr = (self._udp_host, self._udp_port)

        self._cmd_seq: int = 0
        self._last_telemetry: Optional[Dict[str, Any]] = None
        self._last_watchdog_state: bool = False
        self._malformed_telemetry: int = 0

        # Subscriber
        self._cmd_sub = self.create_subscription(
            Twist,
            cmd_vel_topic,
            self._cmd_vel_callback,
            10,
        )

        # Publishers
        self._rpm_pub = self.create_publisher(Float64MultiArray, rpm_topic, 10)
        self._target_pub = self.create_publisher(Float64MultiArray, target_topic, 10)
        self._status_pub = (
            self.create_publisher(String, status_topic, 10)
            if self._publish_status
            else None
        )

        # Fixed-rate telemetry polling & publishing timer
        period = 1.0 / self._publish_rate_hz
        self._timer = self.create_timer(period, self._timer_callback)

        self.get_logger().info(
            f'Bridge active: {cmd_vel_topic} -> udp://{self._udp_host}:{self._udp_port} '
            f'| telemetry udp://{self._telemetry_host}:{self._telemetry_port} -> '
            f'{rpm_topic}, {target_topic} ({self._publish_rate_hz:.1f} Hz)'
        )

    def _cmd_vel_callback(self, msg: Twist) -> None:
        """Pack Twist command into JSON and forward over UDP to firmware simulator."""
        self._cmd_seq += 1
        packet = {
            'vx': float(msg.linear.x),
            'vy': float(msg.linear.y),
            'vz': float(msg.linear.z),
            'wz': float(msg.angular.z),
            'seq': self._cmd_seq,
        }
        try:
            self._sock.sendto(json.dumps(packet).encode('utf-8'), self._sim_addr)
        except OSError as exc:
            self.get_logger().warning(
                f'Failed to send UDP command to {self._sim_addr}: {exc}',
                throttle_duration_sec=2.0,
            )

    def _drain_telemetry(self) -> Optional[Dict[str, Any]]:
        """Drain pending UDP telemetry packets and return the newest valid packet."""
        latest: Optional[Dict[str, Any]] = None
        while True:
            try:
                data, _ = self._sock.recvfrom(8192)
            except BlockingIOError:
                break
            except OSError:
                break

            try:
                payload = json.loads(data.decode('utf-8'))
                if not isinstance(payload, dict):
                    raise ValueError('Telemetry packet must be a JSON object')
                if 'actual_rpm' not in payload or 'target_rpm' not in payload:
                    raise ValueError('Telemetry packet missing RPM fields')
                latest = payload
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                self._malformed_telemetry += 1
                continue
        return latest

    def _timer_callback(self) -> None:
        """Receive UDP telemetry and publish ROS 2 RPM topics."""
        packet = self._drain_telemetry()
        if packet is not None:
            self._last_telemetry = packet

        if self._last_telemetry is None:
            return

        tel = self._last_telemetry
        actual_rpm = tel.get('actual_rpm', [])
        target_rpm = tel.get('target_rpm', [])

        self._rpm_pub.publish(_make_rpm_msg(actual_rpm))
        self._target_pub.publish(_make_rpm_msg(target_rpm))

        watchdog_active = bool(tel.get('watchdog_active', False))
        if watchdog_active and not self._last_watchdog_state:
            self.get_logger().warning('Watchdog failsafe ACTIVE — ramping motors to 0 RPM.')
        elif not watchdog_active and self._last_watchdog_state:
            self.get_logger().info('Watchdog cleared — resuming velocity command tracking.')
        self._last_watchdog_state = watchdog_active

        if self._status_pub is not None:
            status_msg = String()
            status_msg.data = json.dumps({
                'seq': tel.get('seq', 0),
                'cmd_seq': tel.get('cmd_seq', 0),
                'timestamp': tel.get('timestamp', 0.0),
                'motor_names': tel.get('motor_names', []),
                'motor_states': tel.get('motor_states', []),
                'watchdog_active': watchdog_active,
                'fault_flags': tel.get('fault_flags', 0),
                'status': tel.get('status', 'UNKNOWN'),
            })
            self._status_pub.publish(status_msg)

    def destroy_node(self) -> bool:
        try:
            self._sock.close()
        except OSError:
            pass
        return super().destroy_node()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = MotorBridgeNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
