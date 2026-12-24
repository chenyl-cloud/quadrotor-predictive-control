"""Evaluate archived tracking trajectories with native-rate failure checks.

The common 100 Hz grid is for scoring. A RotorPy-derived record begins with
the initial state. A Crazyflow record starts at the first 500 Hz endpoint.
"""

from dataclasses import dataclass

import numpy as np

from uavpc.dynamics.physics import HOVER_SPEED


DT = 0.01
PREFIX = 100
TICKS = 1000
CAP = 100.0


def reference(seconds, kind="lissajous"):
    """Return position, velocity and acceleration in world coordinates."""
    if kind == "lissajous":
        rates, phase = [0.7, 0.9], [0.0, 0.0]
    elif kind == "circle":
        rates, phase = [0.8, 0.8], [0.0, np.pi / 2]
    else:
        raise ValueError(f"Unknown trajectory: {kind}")
    t = np.asarray(seconds, dtype=float)
    vectors = []
    for order in range(3):
        xy = [
            0.5 * rates[i]**order
            * np.sin(rates[i] * t + phase[i] + order * np.pi / 2)
            for i in range(2)
        ]
        z = np.ones_like(t) if order == 0 else np.zeros_like(t)
        vectors.append(np.stack([*xy, z], axis=-1))
    return tuple(vectors)


def first_violation(states, reference_position):
    """Return the first invalid endpoint as a zero-based index, or None."""
    failure = (
        ~np.isfinite(states).all(axis=-1)
        | (states[:, 2] < 0.0)
        | (np.linalg.norm(states[:, :3] - reference_position, axis=-1) > 3.0)
        | (np.linalg.norm(states[:, 3:6], axis=-1) > 10.0)
        | (np.linalg.norm(states[:, 10:13], axis=-1) > 30.0)
    )
    indices = np.flatnonzero(failure)
    return int(indices[0]) if indices.size else None


@dataclass(frozen=True)
class Score:
    cost: float
    position: float
    velocity: float
    action: float
    stage_cap: float
    failure_fill: float
    terminal: float
    penalty: float
    valid_seconds: float
    position_rmse_m: float
    failure_tick: int | None
    position_by_axis: np.ndarray
    rmse_by_axis: np.ndarray
    action_at_boundaries: float
    stage_costs: np.ndarray


def score_trace(states, issued, *, kind="lissajous", hover_rpm=None):
    """Score a ten-second evaluation following the one-second common prefix.

    Omit hover_rpm for the RotorPy-derived clock (rad/s). Supply native hover
    RPM for Crazyflow (five 2 ms steps per 10 ms bin). Recover a failure only
    from observed state bounds. A truncated file alone cannot imply failure.
    """
    states = np.asarray(states, dtype=np.float64)
    issued = np.asarray(issued, dtype=np.float64)
    native = hover_rpm is not None
    ratio = 5 if native else 1
    hover = float(hover_rpm) if native else HOVER_SPEED
    length = len(issued)
    if not np.isfinite(hover) or hover <= 0:
        raise ValueError("Expected a positive hover speed")
    if states.shape != (length + int(not native), 17) or issued.shape != (length, 4):
        raise ValueError("Invalid state or command dimensions")
    if length <= PREFIX * ratio or length > (PREFIX + TICKS) * ratio:
        raise ValueError("Unexpected record duration")
    endpoints = states[int(not native):]
    native_time = np.arange(1, length + 1) / (ratio * 100)
    violation = first_violation(endpoints, reference(native_time, kind)[0])
    failure_tick = None if violation is None else 1 + violation // ratio
    if violation is None and length != (PREFIX + TICKS) * ratio:
        raise ValueError("Incomplete trajectory without a recorded violation")
    valid = TICKS if violation is None else max(0, failure_tick - 1 - PREFIX)
    # Last state of each bin, first native command of each bin. At k=100
    # the first command difference is u[500]-u[495] or u[100]-u[99].
    grid = endpoints[ratio - 1::ratio][PREFIX:PREFIX + valid]
    commands = issued[::ratio][PREFIX - 1:PREFIX + valid]
    if not np.isfinite(commands).all():
        raise ValueError("Nonfinite command in the evaluated interval")
    pos, vel, _ = reference((PREFIX + 1 + np.arange(valid)) * DT, kind)
    squared = (grid[:, :3] - pos) ** 2
    position = squared.sum(axis=1) / 0.25**2
    velocity = 0.1 * np.sum(((grid[:, 3:6] - vel) / 0.5) ** 2, axis=1)
    action = 0.01 * np.mean((np.diff(commands, axis=0) / (0.05 * hover)) ** 2, axis=1)
    uncapped = position + velocity + action
    stages = np.full(TICKS, CAP)
    stages[:valid] = np.minimum(uncapped, CAP)
    terminal = 0.1 * (CAP if violation is not None else min(position[-1], CAP))
    penalty = CAP if violation is not None else 0.0
    rmse = np.sqrt(squared.mean(axis=0)) if valid else np.full(3, np.nan)
    return Score(
        cost=float(DT * stages.sum() + terminal + penalty),
        position=float(DT * position.sum()),
        velocity=float(DT * velocity.sum()),
        action=float(DT * action.sum()),
        stage_cap=float(DT * (stages[:valid] - uncapped).sum()),
        failure_fill=DT * (TICKS - valid) * CAP,
        terminal=float(terminal),
        penalty=penalty,
        valid_seconds=DT * valid,
        position_rmse_m=float(np.linalg.norm(rmse)),
        failure_tick=failure_tick,
        position_by_axis=DT * squared.sum(axis=0) / 0.25**2,
        rmse_by_axis=rmse,
        action_at_boundaries=float(DT * action[::10].sum()),
        stage_costs=stages,
    )
