"""Pure-Python ROV thruster mixing matrix (zero ROS dependencies).

Uses ROS REP-103 body-frame sign conventions:
    +x : forward (surge)
    +y : left (sway)
    +z : up (heave)
    +wz: counter-clockwise rotation (yaw left)

Supported configurations:
    - 4-thruster planar X-config (default): [FL, FR, RL, RR]
    - 6-thruster config (optional):         [FL, FR, RL, RR, VL, VR]

Mixing equations (normalized):
    u_FL = vx - vy - k_yaw * wz
    u_FR = vx + vy + k_yaw * wz
    u_RL = vx + vy - k_yaw * wz
    u_RR = vx - vy + k_yaw * wz
    u_VL = vz   (when vertical thrusters enabled)
    u_VR = vz   (when vertical thrusters enabled)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Tuple

HORIZONTAL_NAMES: Tuple[str, ...] = ('FL', 'FR', 'RL', 'RR')
VERTICAL_NAMES: Tuple[str, ...] = ('VL', 'VR')
VALID_THRUST_CURVES: Tuple[str, ...] = ('linear', 'quadratic')


def _sanitize(value: float) -> float:
    """Return 0.0 if value is NaN or infinite, else float(value)."""
    fval = float(value)
    return fval if math.isfinite(fval) else 0.0


@dataclass(frozen=True)
class MixerConfig:
    """Configuration parameters for the ROV thruster mixer."""

    max_rpm: float = 3000.0
    k_yaw: float = 1.0
    thrust_curve: str = 'linear'
    enable_vertical_thrusters: bool = False

    def __post_init__(self) -> None:
        if self.max_rpm <= 0.0:
            raise ValueError(f'max_rpm must be positive, got {self.max_rpm}')
        if self.k_yaw < 0.0:
            raise ValueError(f'k_yaw must be non-negative, got {self.k_yaw}')
        if self.thrust_curve not in VALID_THRUST_CURVES:
            raise ValueError(
                f'thrust_curve must be one of {VALID_THRUST_CURVES}, got {self.thrust_curve!r}'
            )


class ThrusterMixer:
    """Converts desired ROV body velocities into individual thruster target RPMs."""

    def __init__(self, config: MixerConfig | None = None) -> None:
        self.config = config or MixerConfig()

    @property
    def motor_names(self) -> Tuple[str, ...]:
        """Ordered thruster names corresponding to mixer output indices."""
        if self.config.enable_vertical_thrusters:
            return HORIZONTAL_NAMES + VERTICAL_NAMES
        return HORIZONTAL_NAMES

    def compute_normalized(
        self,
        vx: float,
        vy: float,
        vz: float = 0.0,
        wz: float = 0.0,
    ) -> Tuple[List[float], float]:
        """Compute proportionally saturated normalized commands in [-1, 1].

        Returns:
            A tuple ``(commands, scale_factor)`` where ``scale_factor >= 1.0`` is
            the divisor applied to preserve heading ratio under saturation.
        """
        vx = _sanitize(vx)
        vy = _sanitize(vy)
        vz = _sanitize(vz)
        wz = _sanitize(wz)
        k_w = self.config.k_yaw

        raw = [
            vx - vy - k_w * wz,  # FL
            vx + vy + k_w * wz,  # FR
            vx + vy - k_w * wz,  # RL
            vx - vy + k_w * wz,  # RR
        ]
        if self.config.enable_vertical_thrusters:
            raw.extend([vz, vz])  # VL, VR

        max_abs = max((abs(u) for u in raw), default=0.0)
        scale = max(1.0, max_abs)
        normalized = [u / scale for u in raw]
        return normalized, scale

    def normalized_to_rpm(self, u: float) -> float:
        """Map a normalized command ``u in [-1, 1]`` to target RPM."""
        u_clamped = max(-1.0, min(1.0, _sanitize(u)))
        if self.config.thrust_curve == 'quadratic':
            # F ~ RPM * |RPM|  =>  RPM = sign(u) * MAX_RPM * sqrt(|u|)
            return math.copysign(
                self.config.max_rpm * math.sqrt(abs(u_clamped)),
                u_clamped,
            ) if u_clamped != 0.0 else 0.0
        return u_clamped * self.config.max_rpm

    def mix(
        self,
        vx: float,
        vy: float = 0.0,
        vz: float = 0.0,
        wz: float = 0.0,
    ) -> List[float]:
        """Convert body velocity command to target RPM per thruster."""
        normalized, _ = self.compute_normalized(vx, vy, vz, wz)
        return [self.normalized_to_rpm(u) for u in normalized]
