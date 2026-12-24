"""Numerical components of the wind-tracking controller.

The observer consumes the most recently completed wind estimate. Prediction
and ranking use only information available at the request boundary.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from uavpc.dynamics import physics
from uavpc.evaluation.tracking import DT, reference


def ar4(completed, coefficients, horizon=50):
    """Autoregressive x-wind forecast, most recent completed sample first."""
    coefficients = np.asarray(coefficients, dtype=float)
    history = np.asarray(completed, dtype=float)[-4:]
    if history.shape != (4,) or coefficients.shape != (4,) or horizon < 1:
        raise ValueError("Expected four wind samples, four coefficients and a positive horizon")
    if not (np.isfinite(history).all() and np.isfinite(coefficients).all()):
        raise ValueError("Nonfinite AR input")
    values = list(history)
    for _ in range(horizon):
        values.append(float(np.asarray(values[-4:][::-1]) @ coefficients))
    return np.array(values[4:])


def rotorpy_compensation(current, estimated_wind):
    """RotorPy-derived world-frame disturbance compensation in m/s²."""
    state = np.asarray(current, dtype=float)
    if state.shape != (17,) or not np.isfinite(state).all() or not np.isfinite(estimated_wind):
        raise ValueError("Expected one finite public state and a wind estimate")
    rotation = physics.rotmat(state[6:10])
    body_wind = rotation.T @ np.array([estimated_wind, 0.0, 0.0])
    force = state[13:17].sum() * (rotation @ (physics.ROTOR_DRAG * body_wind))
    return -force / physics.MASS


def native_compensation(states, estimates, drag, mass):
    """Crazyflow compensation from body drag, public attitude and estimated wind."""
    rotation = Rotation.from_quat(np.asarray(states)[..., 6:10]).as_matrix()
    force_per_mps = -(rotation @ np.asarray(drag) @ rotation.swapaxes(-1, -2))[..., :, 0]
    return -force_per_mps * np.asarray(estimates)[..., None] / mass


def pulse(length=10):
    """Peak-normalized raised cosine over the 100 ms action interval."""
    if length < 3:
        raise ValueError("A pulse requires at least three samples")
    wave = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(length) / (length - 1)))
    return wave / wave.max()


def native_targets(ticks):
    """Reference position, velocity, acceleration, xyzw quaternion and body rate."""
    ticks = np.asarray(ticks)
    quat = np.broadcast_to([0.0, 0.0, 0.0, 1.0], (len(ticks), 4))
    return np.column_stack((*reference(ticks * DT), quat, np.zeros((len(ticks), 3))))


def candidate_bank(tick, compensation, levels, halvings=0):
    """Nine reference sequences with a 10-tick pulse and a common 40-tick tail."""
    levels = np.asarray(levels, dtype=float)
    if levels.shape != (9,) or levels[0] != 0 or np.count_nonzero(levels) != 8:
        raise ValueError("Expected the zero center and eight nonzero levels")
    if halvings < 0 or not np.isfinite(levels).all():
        raise ValueError("Invalid candidate scaling")
    base = native_targets(tick + np.arange(50))
    bank = np.broadcast_to(base, (9, *base.shape)).copy()
    bank[:, :10, 6:9] += compensation
    bank[:, :10, 6] += (levels / (2 ** halvings))[:, None] * pulse()
    return bank


def bank_is_feasible(motors, limits, hover_rpm, cap_fraction=0.02):
    """Check still-air mixer previews at 500 Hz before predictive scoring.

    The two booleans indicate an admissible bank and a saturated anchor.
    A saturated anchor ends the search. Otherwise a rejected bank can be
    retried at half amplitude, up to the configured limit.
    """
    motors = np.asarray(motors)
    if motors.shape != (9, 10, 5, 4):
        raise ValueError("Expected 9 candidates, 10 ticks, 5 mixer steps and 4 motors")
    low, high = limits
    saturated = ~np.isfinite(motors) | (motors <= low + 1e-8) | (motors >= high - 1e-8)
    peak = np.max(np.abs(motors - motors[0]))
    distinct = len(np.unique(motors.reshape(9, -1), axis=0)) == 9
    valid = not saturated.any() and peak <= cap_fraction * hover_rpm and distinct
    return bool(valid), bool(saturated[0].any())


def select_residual(costs, finite_path, threshold):
    """Choose the first finite minimizer only for a strict gain over the anchor."""
    costs = np.asarray(costs, dtype=float)
    finite_path = np.asarray(finite_path, dtype=bool)
    if costs.shape != (9,) or finite_path.shape != (9,) or not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Expected nine candidate evaluations and a nonnegative threshold")
    feasible = np.isfinite(costs) & finite_path
    if not feasible[0]:
        return 0
    best = int(np.where(feasible, costs, np.inf).argmin())
    return best if costs[0] - costs[best] > threshold else 0
