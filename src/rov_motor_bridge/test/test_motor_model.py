"""Unit tests for the pure-Python motor response dynamics model."""

import pytest

from rov_motor_bridge.motor_model import MotorBank, MotorModel, MotorParams, MotorState


def _default_params() -> MotorParams:
    return MotorParams(
        max_rpm=3000.0,
        tau_s=0.20,
        max_accel_rpm_s=2500.0,
        deadband_rpm=50.0,
        noise_std_rpm=0.0,
    )


def test_deadband_suppresses_small_targets() -> None:
    m = MotorModel('FL', _default_params())
    for _ in range(20):
        rpm = m.step(target_rpm=49.9, dt=0.02)
    assert rpm == 0.0
    assert m.effective_target_rpm == 0.0
    assert m.state == MotorState.IDLE


def test_worked_example_tick_by_tick_trace() -> None:
    """Verify exact numerical trace from the solution guide (50 Hz, dt = 0.02 s)."""
    dt = 0.02
    fl = MotorModel('FL', _default_params())
    fr = MotorModel('FR', _default_params())

    fl_hist = [fl.current_rpm]
    fr_hist = [fr.current_rpm]
    for _ in range(100):
        fl_hist.append(fl.step(600.0, dt))
        fr_hist.append(fr.step(3000.0, dt))

    # Check exact ticks matching the guide's reference table
    assert fl_hist[0] == pytest.approx(0.0, abs=0.1)
    assert fr_hist[0] == pytest.approx(0.0, abs=0.1)

    assert fl_hist[1] == pytest.approx(50.0, abs=0.1)
    assert fr_hist[1] == pytest.approx(50.0, abs=0.1)

    assert fl_hist[5] == pytest.approx(229.6, abs=0.2)
    assert fr_hist[5] == pytest.approx(250.0, abs=0.2)

    assert fl_hist[10] == pytest.approx(375.3, abs=0.2)
    assert fr_hist[10] == pytest.approx(500.0, abs=0.2)

    assert fl_hist[20] == pytest.approx(517.4, abs=0.2)
    assert fr_hist[20] == pytest.approx(1000.0, abs=0.2)

    assert fl_hist[50] == pytest.approx(595.9, abs=0.2)
    assert fr_hist[50] == pytest.approx(2500.0, abs=0.2)

    assert fl_hist[100] == pytest.approx(600.0, abs=0.2)
    assert fr_hist[100] == pytest.approx(2996.6, abs=0.2)

    # Ramp down for +1.60 s (80 ticks) to 0 RPM
    for _ in range(80):
        fl.step(0.0, dt)
        fr.step(0.0, dt)

    assert fl.current_rpm == pytest.approx(0.0, abs=0.5)
    assert fr.current_rpm == pytest.approx(24.9, abs=0.5)


def test_slew_rate_never_exceeded() -> None:
    params = _default_params()
    dt = 0.02
    max_step = params.max_accel_rpm_s * dt
    m = MotorModel('FR', params)

    prev = 0.0
    for target in [3000.0] * 50 + [-3000.0] * 100 + [0.0] * 80:
        curr = m.step(target, dt)
        assert abs(curr - prev) <= max_step + 1e-9
        prev = curr


def test_hard_clamp_enforced() -> None:
    m = MotorModel('FL', _default_params())
    for _ in range(200):
        assert -3000.0 <= m.step(10000.0, 0.02) <= 3000.0
    for _ in range(400):
        assert -3000.0 <= m.step(-10000.0, 0.02) <= 3000.0


def test_noise_does_not_corrupt_internal_state() -> None:
    params = MotorParams(noise_std_rpm=10.0)
    m_noisy = MotorModel('FL', params)
    m_clean = MotorModel('FL', MotorParams(noise_std_rpm=0.0))

    measured_vals = []
    for _ in range(100):
        measured_vals.append(m_noisy.step(1500.0, 0.02))
        m_clean.step(1500.0, 0.02)

    assert m_noisy.current_rpm == pytest.approx(m_clean.current_rpm, abs=1e-9)
    # Measured output should differ from clean state at least once
    assert any(abs(mv - m_clean.current_rpm) > 0.0 for mv in measured_vals)


def test_state_machine_transitions_and_fault() -> None:
    bank = MotorBank(['FL', 'FR'], _default_params(), seed=42)
    m = bank.motors[0]
    assert m.state == MotorState.IDLE

    m.step(1000.0, 0.02)
    assert m.state == MotorState.RAMPING_UP

    for _ in range(120):
        m.step(1000.0, 0.02)
    assert m.state == MotorState.STEADY_STATE

    m.step(0.0, 0.02)
    assert m.state == MotorState.RAMPING_DOWN

    for _ in range(150):
        m.step(0.0, 0.02)
    assert m.state == MotorState.IDLE

    m.set_fault(True)
    assert bank.fault_flags == 0b01
    m.step(2000.0, 0.02)
    assert m.state == MotorState.FAULT
    assert m.effective_target_rpm == 0.0

    m.set_fault(False)
    assert bank.fault_flags == 0
