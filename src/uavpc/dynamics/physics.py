"""Broadcast NumPy physics and an independent fixed-RotorPy reference.

Equations are a batched adaptation of MIT RotorPy commit
40b09697a6a1596d404a67f459941d46a39eedd3, vehicles/multirotor.py.
Vehicle parameters come from the same revision of crazyflie_params.py.
Public state is [position(3), velocity(3), quat_xyzw(4), body_rate(3),
rotor_speed_rad_s(4)]; wind is always a separate privileged input.
Ground contact and motor measurement noise are disabled.
"""
from functools import lru_cache
import numpy as np

DT = 0.01
STATE_DIM = 17
MASS = 0.03
GRAVITY = 9.81
INERTIA = np.diag([1.43e-5, 1.43e-5, 2.89e-5])
INV_INERTIA = np.linalg.inv(INERTIA)
ROTOR_GEOMETRY = 0.043 * np.array([
    [0.70710678118, 0.70710678118, 0.],
    [0.70710678118, -0.70710678118, 0.],
    [-0.70710678118, -0.70710678118, 0.],
    [-0.70710678118, 0.70710678118, 0.],
])
ROTOR_DIRECTIONS = np.array([1., -1., 1., -1.])
K_ETA = 2.3e-8
K_M = 7.8e-10
K_D = 10.2506e-7
K_Z = 7.553e-7
K_H = 0.
K_FLAP = 0.
PARASITIC_DRAG = np.array([0., 0., 0.])
ROTOR_DRAG = np.array([K_D, K_D, K_Z])
TAU_M = 0.072
ROTOR_SPEED_MIN = 0.
ROTOR_SPEED_MAX = 2500.
HOVER_SPEED = float(np.sqrt(MASS * GRAVITY / (4. * K_ETA)))
UPSTREAM_COMMIT = "40b09697a6a1596d404a67f459941d46a39eedd3"


def rotmat(q):
    """Body-to-world rotation; normalize like scipy Rotation.from_quat."""
    q = np.asarray(q, dtype=float)
    if q.shape[-1:] != (4,):
        raise ValueError("Quaternion trailing dimension must be 4 (xyzw)")
    qn = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(qn == 0):
        raise ValueError("Zero quaternion")
    x, y, z, w = np.moveaxis(q / qn, -1, 0)
    return np.stack([
        1 - 2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y),
    ], axis=-1).reshape(q.shape[:-1] + (3, 3))


def quat_derivative(q, w):
    """Scalar-last quaternion derivative, exactly the upstream convention."""
    q = np.asarray(q, dtype=float)
    w = np.asarray(w, dtype=float)
    return 0.5 * np.concatenate([
        q[..., 3:4] * w + np.cross(q[..., :3], w),
        -np.sum(q[..., :3] * w, axis=-1, keepdims=True),
    ], axis=-1)


def _broadcast_inputs(x, u, wind):
    x, u, wind = (np.asarray(a, dtype=float) for a in (x, u, wind))
    if x.shape[-1:] != (STATE_DIM,) or u.shape[-1:] != (4,) or wind.shape[-1:] != (3,):
        raise ValueError("Expected x (...,17), u (...,4), wind (...,3)")
    batch = np.broadcast_shapes(x.shape[:-1], u.shape[:-1], wind.shape[:-1])
    return (np.broadcast_to(x, batch+(STATE_DIM,)),
            np.broadcast_to(u, batch+(4,)),
            np.broadcast_to(wind, batch+(3,)))


def body_wrench(body_rates, rotor_speeds, body_airspeed):
    """Full upstream aero: hub local airspeed, drag, lift, flap and yaw."""
    body_rates, rotor_speeds, body_airspeed = (
        np.asarray(a, dtype=float) for a in (body_rates, rotor_speeds, body_airspeed)
    )
    local = body_airspeed[..., None, :] + np.cross(
        body_rates[..., None, :], ROTOR_GEOMETRY
    )
    thrust = np.zeros(local.shape, dtype=float)
    thrust[..., 2] = K_ETA * rotor_speeds**2 + K_H*np.sum(local[..., :2]**2, axis=-1)
    hub_drag = -rotor_speeds[..., :, None] * ROTOR_DRAG * local
    parasitic = -np.linalg.norm(body_airspeed, axis=-1, keepdims=True) * PARASITIC_DRAG * body_airspeed
    flap = -K_FLAP * rotor_speeds[..., :, None] * np.cross(local, np.array([0., 0., 1.]))
    force_each = thrust + hub_drag
    force = np.sum(force_each, axis=-2) + parasitic
    moment = np.sum(np.cross(ROTOR_GEOMETRY, force_each) + flap, axis=-2)
    moment[..., 2] += np.sum(ROTOR_DIRECTIONS * K_M * rotor_speeds**2, axis=-1)
    return force, moment


def rhs(x, u, wind):
    """Broadcast continuous derivative; clipped issued RPM-equivalent rad/s."""
    x, u, wind = _broadcast_inputs(x, u, wind)
    q, w, rotor = x[..., 6:10], x[..., 10:13], x[..., 13:17]
    rotation = rotmat(q)
    air = np.einsum("...ji,...j->...i", rotation, x[..., 3:6] - wind)
    force, moment = body_wrench(w, rotor, air)
    out = np.empty(x.shape, dtype=float)
    out[..., :3] = x[..., 3:6]
    out[..., 3:6] = np.einsum("...ij,...j->...i", rotation, force) / MASS
    out[..., 5] -= GRAVITY
    out[..., 6:10] = quat_derivative(q, w)
    iw = np.einsum("ij,...j->...i", INERTIA, w)
    out[..., 10:13] = np.einsum("ij,...j->...i", INV_INERTIA, moment - np.cross(w, iw))
    out[..., 13:17] = (np.clip(u, ROTOR_SPEED_MIN, ROTOR_SPEED_MAX) - rotor) / TAU_M
    return out


def step(x, u, wind, substeps=1):
    """One 10 ms left-endpoint constant-command/wind RK4 integration.

    Quaternion normalization is at every RK4 substep, not during q_dot.
    Physical rotor speeds are clamped only at the 10 ms public boundary,
    matching fixed upstream step(). No stochastic motor noise is added.
    """
    if not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError("substeps must be a positive integer")
    x, u, wind = _broadcast_inputs(x, u, wind)
    s = x.copy()
    h = DT / substeps
    for _ in range(substeps):
        k1 = rhs(s, u, wind)
        k2 = rhs(s + .5*h*k1, u, wind)
        k3 = rhs(s + .5*h*k2, u, wind)
        k4 = rhs(s + h*k3, u, wind)
        s += (h/6.) * (k1+2*k2+2*k3+k4)
        s[..., 6:10] /= np.linalg.norm(s[..., 6:10], axis=-1, keepdims=True)
    s[..., 13:17] = np.clip(s[..., 13:17], ROTOR_SPEED_MIN, ROTOR_SPEED_MAX)
    return s


def rollout(x, u, wind, substeps=1):
    """Roll candidate commands (...,T,4), returning (...,T,17).

    Wind must broadcast to (...,T,3); a constant (3,) is allowed. The wind
    sample at index j is held for [j*DT,(j+1)*DT).
    """
    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)
    wind = np.asarray(wind, dtype=float)
    if x.shape[-1:] != (STATE_DIM,) or u.ndim < 2 or u.shape[-1] != 4 or wind.shape[-1:] != (3,):
        raise ValueError("Expected x (...,17), u (...,T,4), wind broadcast (...,T,3)")
    steps = u.shape[-2]
    # Wind's penultimate axis is time. A (3,) vector has no time axis.
    wind_batch = wind.shape[:-2] if wind.ndim >= 2 else ()
    if wind.ndim >= 2 and wind.shape[-2] not in (1, steps):
        raise ValueError("Wind time dimension must be 1 or match commands")
    batch = np.broadcast_shapes(x.shape[:-1], u.shape[:-2], wind_batch)
    commands = np.broadcast_to(u, batch+(steps, 4))
    winds = np.broadcast_to(wind, batch+(steps, 3))
    s = np.broadcast_to(x, batch+(STATE_DIM,)).copy()
    states = np.empty(batch+(steps, STATE_DIM), dtype=float)
    for j in range(steps):
        s = step(s, commands[..., j, :], winds[..., j, :], substeps=substeps)
        states[..., j, :] = s
    return states


@lru_cache(maxsize=1)
def _reference_vehicle():
    # Imports stay lazy: the regular batched implementation needs only NumPy.
    from uavpc.simulators.rotorpy import Multirotor, parameters
    return Multirotor(parameters(), control_abstraction="cmd_motor_speeds",
                      aero=True, enable_ground=False,
                      integrator_kwargs={"method": "RK45", "rtol": 1e-10,
                                         "atol": 1e-12, "max_step": .001})


def reference_rhs(x, u, wind):
    """Independent fixed-upstream scalar derivative, useful for audits."""
    model = _reference_vehicle()
    x, u, wind = _broadcast_inputs(x, u, wind)
    result = np.empty(x.shape, dtype=float)
    for index in np.ndindex(x.shape[:-1]):
        public = x[index]
        private = np.concatenate([public[:13], wind[index], public[13:]])
        deriv = model._s_dot_fn(0., private, np.clip(u[index], ROTOR_SPEED_MIN, ROTOR_SPEED_MAX))
        result[index] = np.concatenate([deriv[:13], deriv[16:]])
    return result


def reference_step(x, u, wind):
    """Fixed-upstream tight RK45 reference, scalar or broadcast batch."""
    model = _reference_vehicle()
    x, u, wind = _broadcast_inputs(x, u, wind)
    result = np.empty(x.shape, dtype=float)
    # Upstream draws Normal(0,0) motor noise. Preserve global RNG so numerical
    # diagnostics cannot advance any unrelated user's generator.
    rng_state = np.random.get_state()
    try:
        for index in np.ndindex(x.shape[:-1]):
            s = x[index]
            state = {"x": s[:3].copy(), "v": s[3:6].copy(),
                     "q": s[6:10].copy(), "w": s[10:13].copy(),
                     "rotor_speeds": s[13:17].copy(), "wind": wind[index].copy()}
            future = model.step(state, {"cmd_motor_speeds": u[index].copy()}, DT)
            result[index] = np.concatenate([future[k] for k in ("x", "v", "q", "w", "rotor_speeds")])
    finally:
        np.random.set_state(rng_state)
    return result
