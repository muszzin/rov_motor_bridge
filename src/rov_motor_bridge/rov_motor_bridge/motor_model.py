"""Pure-Python brushless thruster dynamics model (zero ROS dependencies).

Models per-motor response at each discrete simulation tick ``dt``:
    1. Deadband check   : |target_rpm| < deadband_rpm -> effective target = 0
    2. First-order lag  : alpha = 1 - exp(-dt / tau)
                          raw_next = curr + alpha * (eff_target - curr)
    3. Slew-rate limit  : clamp(raw_next - curr, -max_accel * dt, +max_accel * dt)
    4. Hard RPM clamp   : clamp(next_rpm, -max_rpm, +max_rpm)
    5. Sensor noise     : optional N(0, noise_std_rpm) added only to telemetry
                          output so measurement noise never corrupts motor state
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import random
from typing import List, Sequence


class MotorState(str, Enum):
    """Operating state of an individual thruster."""

    IDLE = 'IDLE'
    RAMPING_UP = 'RAMPING_UP'
    STEADY_STATE = 'STEADY_STATE'
    RAMPING_DOWN = 'RAMPING_DOWN'
    FAULT = 'FAULT'


@dataclass(frozen=True)
class MotorParams:
    """Physical parameters for a single underwater thruster."""

    max_rpm: float = 3000.0
    tau_s: float = 0.20
    max_accel_rpm_s: float = 2500.0
    deadband_rpm: float = 50.0
    noise_std_rpm: float = 0.0
    steady_state_tol_rpm: float = 5.0
    idle_tol_rpm: float = 1.0

    def __post_init__(self) -> None:
        if self.max_rpm <= 0.0:
            raise ValueError(f'max_rpm must be positive, got {self.max_rpm}')
        if self.tau_s < 0.0:
            raise ValueError(f'tau_s must be non-negative, got {self.tau_s}')
        if self.max_accel_rpm_s <= 0.0:
            raise ValueError(f'max_accel_rpm_s must be positive, got {self.max_accel_rpm_s}')
        if self.deadband_rpm < 0.0:
            raise ValueError(f'deadband_rpm must be non-negative, got {self.deadband_rpm}')
        if self.noise_std_rpm < 0.0:
            raise ValueError(f'noise_std_rpm must be non-negative, got {self.noise_std_rpm}')


class MotorModel:
    """Discrete-time thruster response simulator for a single motor."""

    def __init__(
        self,
        name: str = 'M0',
        params: MotorParams | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.name = name
        self.params = params or MotorParams()
        self._rng = rng if rng is not None else random.Random()
        self._current_rpm: float = 0.0
        self._last_measured_rpm: float = 0.0
        self._effective_target_rpm: float = 0.0
        self._fault: bool = False
        self._state: MotorState = MotorState.IDLE

    @property
    def current_rpm(self) -> float:
        """True (noise-free) internal rotor speed in RPM."""
        return self._current_rpm

    @property
    def measured_rpm(self) -> float:
        """Last reported tachometer reading (may include sensor noise)."""
        return self._last_measured_rpm

    @property
    def effective_target_rpm(self) -> float:
        """Target RPM after applying deadband, hard limits, and fault override."""
        return self._effective_target_rpm

    @property
    def state(self) -> MotorState:
        """Current operating state."""
        return self._state

    @property
    def fault(self) -> bool:
        """Whether a fault condition is active on this motor."""
        return self._fault

    def set_fault(self, active: bool) -> None:
        """Inject or clear a simulated ESC/motor fault."""
        self._fault = bool(active)
        if self._fault:
            self._state = MotorState.FAULT

    def reset(self, rpm: float = 0.0) -> None:
        """Reset internal motor speed and fault state."""
        clamped = max(-self.params.max_rpm, min(self.params.max_rpm, float(rpm)))
        self._current_rpm = clamped
        self._last_measured_rpm = clamped
        self._effective_target_rpm = clamped
        self._fault = False
        self._state = MotorState.IDLE if abs(clamped) <= self.params.idle_tol_rpm else MotorState.STEADY_STATE

    def _compute_state(self, prev_rpm: float, next_rpm: float, eff_target: float) -> MotorState:
        if self._fault:
            return MotorState.FAULT
        if abs(eff_target) == 0.0 and abs(next_rpm) <= self.params.idle_tol_rpm:
            return MotorState.IDLE
        if abs(eff_target - next_rpm) <= self.params.steady_state_tol_rpm:
            return MotorState.STEADY_STATE
        if abs(next_rpm) > abs(prev_rpm) + 1e-6:
            return MotorState.RAMPING_UP
        if abs(next_rpm) < abs(prev_rpm) - 1e-6:
            return MotorState.RAMPING_DOWN
        return MotorState.STEADY_STATE

    def step(self, target_rpm: float, dt: float) -> float:
        """Advance motor physics by ``dt`` seconds and return measured RPM.

        Args:
            target_rpm: Commanded target RPM from the thruster mixer.
            dt: Simulation timestep in seconds (must be > 0).

        Returns:
            Simulated tachometer RPM reading (with optional Gaussian noise).
        """
        if dt <= 0.0:
            raise ValueError(f'dt must be positive, got {dt}')

        p = self.params
        prev_rpm = self._current_rpm

        if not math.isfinite(target_rpm):
            target_rpm = 0.0

        # 1. Fault & deadband check
        if self._fault or abs(target_rpm) < p.deadband_rpm:
            eff_target = 0.0
        else:
            eff_target = max(-p.max_rpm, min(p.max_rpm, float(target_rpm)))
        self._effective_target_rpm = eff_target

        # 2. First-order inertia lag
        if p.tau_s == 0.0:
            alpha = 1.0
        else:
            alpha = 1.0 - math.exp(-dt / p.tau_s)
        raw_next = prev_rpm + alpha * (eff_target - prev_rpm)

        # 3. Slew-rate acceleration limit
        max_delta = p.max_accel_rpm_s * dt
        delta = max(-max_delta, min(max_delta, raw_next - prev_rpm))

        # 4. Hard RPM clamp
        next_rpm = max(-p.max_rpm, min(p.max_rpm, prev_rpm + delta))
        self._current_rpm = next_rpm
        self._state = self._compute_state(prev_rpm, next_rpm, eff_target)

        # 5. Optional tachometer sensor noise (applied to measurement only)
        if p.noise_std_rpm > 0.0:
            measured = next_rpm + self._rng.gauss(0.0, p.noise_std_rpm)
            measured = max(-p.max_rpm, min(p.max_rpm, measured))
        else:
            measured = next_rpm
        self._last_measured_rpm = measured
        return measured


class MotorBank:
    """Manages an ordered collection of simulated thrusters."""

    def __init__(
        self,
        motor_names: Sequence[str],
        params: MotorParams | None = None,
        seed: int | None = None,
    ) -> None:
        self.params = params or MotorParams()
        self._rng = random.Random(seed)
        self.motors: List[MotorModel] = [
            MotorModel(name=name, params=self.params, rng=self._rng)
            for name in motor_names
        ]

    @property
    def names(self) -> List[str]:
        return [m.name for m in self.motors]

    @property
    def states(self) -> List[str]:
        return [m.state.value for m in self.motors]

    @property
    def fault_flags(self) -> int:
        """Bitmask where bit i is set if motor i has an active fault."""
        mask = 0
        for i, m in enumerate(self.motors):
            if m.fault:
                mask |= (1 << i)
        return mask

    def step(self, target_rpms: Sequence[float], dt: float) -> List[float]:
        """Advance all motors by ``dt`` seconds."""
        if len(target_rpms) != len(self.motors):
            raise ValueError(
                f'Expected {len(self.motors)} target RPMs, got {len(target_rpms)}'
            )
        return [m.step(t, dt) for m, t in zip(self.motors, target_rpms)]

    def reset(self) -> None:
        """Reset all motors to 0 RPM and clear faults."""
        for m in self.motors:
            m.reset(0.0)
