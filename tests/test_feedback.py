"""Regression tests for the published time grids and algebraic control rules."""

import json
from pathlib import Path

import numpy as np
import pytest

from uavpc.control.feedback import (
    ar4, bank_is_feasible, candidate_bank, native_compensation,
    native_targets, pulse, rotorpy_compensation, select_residual,
)
from uavpc.dynamics.physics import HOVER_SPEED, K_D, MASS
from uavpc.evaluation.tracking import reference, score_trace


ROOT = Path(__file__).resolve().parents[1]
DESIGN = json.loads((ROOT / "results/wind-tracking/crazyflow/design.json").read_text())
POLICY = DESIGN["policy"]


def known_reference(ratio):
    """Construct an analytic reference fixture. No dynamics propagation is used."""
    times = np.arange(1100 * ratio + 1) / (100 * ratio)
    position, velocity, _ = reference(times)
    states = np.zeros((len(times), 17))
    states[:, :3] = position
    states[:, 3:6] = velocity
    states[:, 9] = 1
    commands = np.zeros((1100 * ratio, 4))
    return states, commands


def test_action_grid_uses_previous_bin_and_first_native_command():
    states, commands = known_reference(5)
    hover = DESIGN["engine"]["hover_rpm"]
    commands[:] = hover
    commands[495] += 0.05 * hover
    commands[499] -= 0.2 * hover
    commands[501::5] += 0.1 * hover
    result = score_trace(states[1:], commands, hover_rpm=hover)
    assert result.action == pytest.approx(0.0001)
    assert result.action_at_boundaries == pytest.approx(result.action)
    assert result.cost == pytest.approx(result.action)
    states, commands = known_reference(1)
    commands[99] = 0.05 * HOVER_SPEED
    assert score_trace(states, commands).action == pytest.approx(result.action)


def test_failure_in_a_native_substep_fills_the_entire_bin():
    states, commands = known_reference(5)
    states[503, 2] = -0.1
    score = score_trace(states[1:], commands, hover_rpm=DESIGN["engine"]["hover_rpm"])
    assert score.failure_tick == 101
    assert score.valid_seconds == 0.0
    assert score.cost == 1110.0


def test_missing_data_is_not_a_physical_failure():
    states, commands = known_reference(1)
    with pytest.raises(ValueError, match="Incomplete trajectory"):
        score_trace(states[:-1], commands[:-1])
    states[1099, 2] = -0.1
    result = score_trace(states[:-1], commands[:-1])
    assert result.failure_tick == 1099
    assert result.failure_fill == pytest.approx(2.0)
    assert result.valid_seconds == pytest.approx(9.98)


def test_observer_opposes_the_estimated_wind():
    state = np.zeros(17)
    state[9] = 1
    state[13:] = HOVER_SPEED
    acc = rotorpy_compensation(state, 1.0)
    np.testing.assert_allclose(acc, [-4 * HOVER_SPEED * K_D / MASS, 0.0, 0.0])
    native = native_compensation(state, 1.0, -np.eye(3), 2.0)
    np.testing.assert_allclose(native, [-0.5, 0.0, 0.0])


def test_autoregression_uses_only_completed_samples():
    fit = json.loads((ROOT / "configs/phase06/fit.json").read_text())
    coef = fit["local_ar"]["ar4"]["coef"]
    np.testing.assert_array_equal(coef, POLICY["ar4_coefficients"])
    expected = np.dot(coef, [4.0, 3.0, 2.0, 1.0])
    values = ar4([999.0, 1.0, 2.0, 3.0, 4.0], coef)
    assert values[0] == pytest.approx(expected)
    assert values[1] == pytest.approx(np.dot(coef, [expected, 4.0, 3.0, 2.0]))
    with pytest.raises(ValueError):
        ar4([1.0, 2.0, 3.0], coef)


def test_gain_threshold_feasibility_and_ties():
    ok = np.ones(9, dtype=bool)
    costs = np.array([2.0, 1.0, 1.0] + [3.0] * 6)
    assert select_residual(costs, ok, 1.0) == 0
    assert select_residual(costs, ok, POLICY["threshold"]) == 1
    ok[1] = False
    assert select_residual(costs, ok, POLICY["threshold"]) == 2
    ok[0] = False
    assert select_residual(costs, ok, 0.0) == 0


def test_pulse_shape_anchor_and_unchanged_tail():
    np.testing.assert_allclose(pulse(), POLICY["raised_cosine_samples"])
    levels = np.array(POLICY["candidate_acceleration_levels_m_s2"])
    base = native_targets(np.arange(100, 150))
    bank = candidate_bank(100, np.zeros(3), levels, halvings=1)
    np.testing.assert_array_equal(bank[0], base)
    np.testing.assert_array_equal(bank[:, 10:], np.broadcast_to(base[10:], (9, 40, 16)))
    np.testing.assert_allclose(bank[:, :10, 6] - base[:10, 6], levels[:, None] * pulse() / 2,
                               atol=1e-15)


def test_mixer_cap_checks_every_substep_and_the_anchor():
    hover = DESIGN["engine"]["hover_rpm"]
    limits = DESIGN["engine"]["rotor_limits_rpm"]
    previews = np.full((9, 10, 5, 4), hover)
    assert bank_is_feasible(previews, limits, hover) == (False, False)
    previews[:, 0, 0, 0] += np.arange(9)
    assert bank_is_feasible(previews, limits, hover) == (True, False)
    previews[-1, -1, -1, -1] += 0.03 * hover
    assert bank_is_feasible(previews, limits, hover) == (False, False)
    previews[0, -1, -1, -1] = limits[0]
    assert bank_is_feasible(previews, limits, hover) == (False, True)
