"""Unit tests for the pure-Python ROV thruster mixer."""

import math
import pytest

from rov_motor_bridge.thruster_mixer import MixerConfig, ThrusterMixer


def test_forward_surge_all_equal_positive() -> None:
    mixer = ThrusterMixer(MixerConfig(max_rpm=3000.0, k_yaw=1.0))
    rpm = mixer.mix(vx=1.0, vy=0.0, vz=0.0, wz=0.0)
    assert rpm == pytest.approx([3000.0, 3000.0, 3000.0, 3000.0])


def test_reverse_surge_all_equal_negative() -> None:
    mixer = ThrusterMixer(MixerConfig(max_rpm=3000.0, k_yaw=1.0))
    rpm = mixer.mix(vx=-0.5)
    assert rpm == pytest.approx([-1500.0, -1500.0, -1500.0, -1500.0])


def test_sway_left_diagonal_pairs() -> None:
    mixer = ThrusterMixer(MixerConfig(max_rpm=3000.0, k_yaw=1.0))
    u, scale = mixer.compute_normalized(vx=0.0, vy=1.0, wz=0.0)
    assert scale == pytest.approx(1.0)
    assert u == pytest.approx([-1.0, 1.0, 1.0, -1.0])


def test_yaw_left_ccw_sign_convention() -> None:
    mixer = ThrusterMixer(MixerConfig(max_rpm=3000.0, k_yaw=1.0))
    u, scale = mixer.compute_normalized(vx=0.0, vy=0.0, wz=1.0)
    assert scale == pytest.approx(1.0)
    # Left motors (FL, RL) negative, right motors (FR, RR) positive
    assert u == pytest.approx([-1.0, 1.0, -1.0, 1.0])


def test_worked_example_forward_plus_left_turn() -> None:
    mixer = ThrusterMixer(MixerConfig(max_rpm=3000.0, k_yaw=1.0))
    rpm = mixer.mix(vx=0.6, vy=0.0, vz=0.0, wz=0.4)
    assert rpm == pytest.approx([600.0, 3000.0, 600.0, 3000.0])


def test_proportional_saturation_preserves_ratio() -> None:
    mixer = ThrusterMixer(MixerConfig(max_rpm=3000.0, k_yaw=1.0))
    # Raw: [0.40, 1.20, 0.40, 1.20] -> scaled by 1.20 -> [1/3, 1.0, 1/3, 1.0]
    u, scale = mixer.compute_normalized(vx=0.8, vy=0.0, vz=0.0, wz=0.4)
    assert scale == pytest.approx(1.2)
    assert u == pytest.approx([1.0 / 3.0, 1.0, 1.0 / 3.0, 1.0])
    rpm = mixer.mix(vx=0.8, vy=0.0, vz=0.0, wz=0.4)
    assert rpm == pytest.approx([1000.0, 3000.0, 1000.0, 3000.0])


def test_oversized_command_caps_at_max_rpm() -> None:
    mixer = ThrusterMixer(MixerConfig(max_rpm=3000.0, k_yaw=1.0))
    rpm = mixer.mix(vx=5.0, vy=0.0, wz=0.0)
    assert rpm == pytest.approx([3000.0, 3000.0, 3000.0, 3000.0])


def test_quadratic_thrust_curve() -> None:
    mixer = ThrusterMixer(MixerConfig(max_rpm=3000.0, thrust_curve='quadratic'))
    rpm = mixer.mix(vx=0.25)
    assert rpm == pytest.approx([1500.0, 1500.0, 1500.0, 1500.0])

    rpm_neg = mixer.mix(vx=-0.25)
    assert rpm_neg == pytest.approx([-1500.0, -1500.0, -1500.0, -1500.0])


def test_vertical_thrusters_heave() -> None:
    mixer = ThrusterMixer(
        MixerConfig(max_rpm=3000.0, enable_vertical_thrusters=True)
    )
    assert mixer.motor_names == ('FL', 'FR', 'RL', 'RR', 'VL', 'VR')
    rpm = mixer.mix(vx=0.0, vy=0.0, vz=0.5, wz=0.0)
    assert rpm == pytest.approx([0.0, 0.0, 0.0, 0.0, 1500.0, 1500.0])


def test_non_finite_inputs_sanitized_to_zero() -> None:
    mixer = ThrusterMixer()
    rpm = mixer.mix(vx=math.nan, vy=math.inf, vz=-math.inf, wz=0.0)
    assert rpm == [0.0, 0.0, 0.0, 0.0]


def test_invalid_config_raises() -> None:
    with pytest.raises(ValueError):
        MixerConfig(max_rpm=0.0)
    with pytest.raises(ValueError):
        MixerConfig(k_yaw=-0.1)
    with pytest.raises(ValueError):
        MixerConfig(thrust_curve='cubic')
