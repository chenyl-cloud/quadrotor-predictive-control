"""Differentiable P5 RK4, matching the frozen NumPy/RotorPy equations.

State: [x_world(3), v_world(3), q_xyzw(4), w_body(3), rotor_rad_s(4)].
All inputs must be float64 (default scientific path) or explicitly float32
tensors on one device, with one dtype. Constants inherit that dtype/device.
No upstream batched implementation or default tensor dtype is used.

A six-channel residual is [world linear acceleration, body angular
acceleration] in SI units, added once to the corresponding derivatives.
The learned-model caller must pass zero wind: its residual represents the
unknown acceleration over nominal zero-wind physics, never a second wind
correction. True wind is accepted only for explicitly privileged physics
diagnostics when residual is absent. Each step holds its residual fixed
across RK4 stages; a learned caller can recompute it from its own predicted
state at every subsequent public step, without future truth/teacher forcing.
"""
from functools import lru_cache
from numbers import Integral
import torch
from uavpc.dynamics import physics as np_physics

DT = np_physics.DT
STATE_DIM = np_physics.STATE_DIM
HOVER_SPEED = np_physics.HOVER_SPEED
UPSTREAM_COMMIT = np_physics.UPSTREAM_COMMIT
DEFAULT_DTYPE = torch.float64


@lru_cache(maxsize=8)
def _constants(device, dtype):
    def tensor(value):
        return torch.as_tensor(value, device=device, dtype=dtype)
    return {
        "inertia": tensor(np_physics.INERTIA),
        "inv_inertia": tensor(np_physics.INV_INERTIA),
        "geometry": tensor(np_physics.ROTOR_GEOMETRY),
        "directions": tensor(np_physics.ROTOR_DIRECTIONS),
        "rotor_drag": tensor(np_physics.ROTOR_DRAG),
        "parasitic_drag": tensor(np_physics.PARASITIC_DRAG),
        "gravity": tensor([0., 0., -np_physics.GRAVITY]),
    }


def _check_tensors(*inputs):
    if not inputs or any(not isinstance(a, torch.Tensor) for a in inputs):
        raise TypeError("Provide explicit torch tensors with dtype and device")
    first = inputs[0]
    if first.dtype not in (torch.float32, torch.float64):
        raise TypeError("Physics supports explicitly selected float64 or float32")
    if any(a.dtype != first.dtype or a.device != first.device for a in inputs[1:]):
        raise ValueError("Every physics input must have identical dtype and device")


def _broadcast_inputs(x, u, wind, residual):
    inputs = (x, u, wind) if residual is None else (x, u, wind, residual)
    _check_tensors(*inputs)
    if x.shape[-1:] != (17,) or u.shape[-1:] != (4,) or wind.shape[-1:] != (3,):
        raise ValueError("Expected x (...,17), u (...,4), wind (...,3)")
    shapes = [x.shape[:-1], u.shape[:-1], wind.shape[:-1]]
    if residual is not None:
        if residual.shape[-1:] != (6,):
            raise ValueError("Residual is (...,6) [a_world,alpha_body]")
        shapes.append(residual.shape[:-1])
    batch = torch.broadcast_shapes(*shapes)
    return (x.expand(batch+(17,)), u.expand(batch+(4,)),
            wind.expand(batch+(3,)),
            None if residual is None else residual.expand(batch+(6,)))


def rotmat(q):
    """Body-to-world rotation, normalized internally as in fixed RotorPy."""
    if not isinstance(q, torch.Tensor) or q.shape[-1:] != (4,):
        raise ValueError("Expected quaternion tensor (...,4), scalar last")
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    x, y, z, w = q.unbind(-1)
    return torch.stack((
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
    ), dim=-1).reshape(q.shape[:-1]+(3, 3))


def quat_derivative(q, w):
    return .5 * torch.cat((
        q[..., 3:4] * w + torch.cross(q[..., :3], w, dim=-1),
        -(q[..., :3]*w).sum(dim=-1, keepdim=True),
    ), dim=-1)


def body_wrench(body_rates, rotor_speeds, body_airspeed):
    """Full RotorPy rotor-local aero, body drag, flap, lift and yaw moment."""
    constants = _constants(body_rates.device, body_rates.dtype)
    rotor_shape = body_rates.shape[:-1]+(4, 3)
    geometry = constants["geometry"].expand(rotor_shape)
    local = body_airspeed.unsqueeze(-2) + torch.cross(
        body_rates.unsqueeze(-2).expand(rotor_shape), geometry, dim=-1)
    zero = torch.zeros_like(rotor_speeds)
    thrust_z = np_physics.K_ETA*rotor_speeds.square() + np_physics.K_H*local[..., :2].square().sum(-1)
    thrust = torch.stack((zero, zero, thrust_z), dim=-1)
    hub_drag = -rotor_speeds.unsqueeze(-1)*constants["rotor_drag"]*local
    parasitic = -torch.linalg.vector_norm(body_airspeed, dim=-1, keepdim=True)*constants["parasitic_drag"]*body_airspeed
    local_cross_z = torch.stack((local[..., 1], -local[..., 0], torch.zeros_like(local[..., 0])), dim=-1)
    flap = -np_physics.K_FLAP*rotor_speeds.unsqueeze(-1)*local_cross_z
    force_each = thrust + hub_drag
    force = force_each.sum(-2) + parasitic
    moment = (torch.cross(geometry, force_each, dim=-1) + flap).sum(-2)
    yaw = (constants["directions"]*np_physics.K_M*rotor_speeds.square()).sum(-1)
    z = torch.zeros_like(yaw)
    moment = moment + torch.stack((z, z, yaw), dim=-1)
    return force, moment


def _rhs_broadcast(x, u, wind, residual):
    constants = _constants(x.device, x.dtype)
    q, w, rotor = x[..., 6:10], x[..., 10:13], x[..., 13:17]
    rotation = rotmat(q)
    air = (rotation.transpose(-1, -2) @ (x[..., 3:6]-wind).unsqueeze(-1)).squeeze(-1)
    force, moment = body_wrench(w, rotor, air)
    acceleration = (rotation @ force.unsqueeze(-1)).squeeze(-1)/np_physics.MASS + constants["gravity"]
    iw = (constants["inertia"] @ w.unsqueeze(-1)).squeeze(-1)
    alpha = (constants["inv_inertia"] @ (moment-torch.cross(w, iw, dim=-1)).unsqueeze(-1)).squeeze(-1)
    if residual is not None:
        acceleration = acceleration + residual[..., :3]
        alpha = alpha + residual[..., 3:6]
    rotor_accel = (u.clamp(np_physics.ROTOR_SPEED_MIN, np_physics.ROTOR_SPEED_MAX)-rotor)/np_physics.TAU_M
    return torch.cat((x[..., 3:6], acceleration, quat_derivative(q, w), alpha, rotor_accel), dim=-1)


def rhs(x, u, wind, residual=None):
    """Broadcast derivative, with an optional six-channel acceleration residual.

    The optional residual is held independently of the RK4 stage. For learned
    residuals use zero wind; a true-wind physical RHS remains a diagnostic.
    """
    return _rhs_broadcast(*_broadcast_inputs(x, u, wind, residual))


def step(x, u, wind, residual=None, substeps=1):
    """One differentiable 10 ms public step; no detach/in-place state mutation."""
    if not isinstance(substeps, Integral) or substeps < 1:
        raise ValueError("substeps must be a positive integer")
    x, u, wind, residual = _broadcast_inputs(x, u, wind, residual)
    h = DT / substeps
    state = x
    for _ in range(substeps):
        k1 = _rhs_broadcast(state, u, wind, residual)
        k2 = _rhs_broadcast(state+.5*h*k1, u, wind, residual)
        k3 = _rhs_broadcast(state+.5*h*k2, u, wind, residual)
        k4 = _rhs_broadcast(state+h*k3, u, wind, residual)
        state = state + (h/6.)*(k1+2*k2+2*k3+k4)
        quat = state[..., 6:10]
        quat = quat / torch.linalg.vector_norm(quat, dim=-1, keepdim=True)
        state = torch.cat((state[..., :6], quat, state[..., 10:]), dim=-1)
    return torch.cat((state[..., :13],
                      state[..., 13:].clamp(np_physics.ROTOR_SPEED_MIN, np_physics.ROTOR_SPEED_MAX)), dim=-1)


def rollout(x, u, wind, residual=None, substeps=1):
    """Commands (...,T,4), wind (...,T,3), optional residual (...,T,6).

    Constant wind (3,) or residual (6,) can broadcast across time. The return
    is (...,T,17). A learned state-dependent head should loop over step()
    itself, recomputing residual only from its own predicted state/history.
    """
    inputs = (x, u, wind) if residual is None else (x, u, wind, residual)
    _check_tensors(*inputs)
    if x.shape[-1:] != (17,) or u.ndim < 2 or u.shape[-1] != 4 or wind.shape[-1:] != (3,):
        raise ValueError("Expected x (...,17), u (...,T,4), wind (...,T,3)")
    steps = u.shape[-2]
    shapes = [x.shape[:-1], u.shape[:-2]]
    for value, width in ((wind, 3), (residual, 6)):
        if value is None:
            continue
        if value.shape[-1:] != (width,):
            raise ValueError("Wrong wind/residual channel dimension")
        if value.ndim >= 2 and value.shape[-2] not in (1, steps):
            raise ValueError("Wind/residual time dimension must be 1 or T")
        shapes.append(value.shape[:-2] if value.ndim >= 2 else ())
    batch = torch.broadcast_shapes(*shapes)
    commands = u.expand(batch+(steps, 4))
    winds = wind.expand(batch+(steps, 3))
    residuals = None if residual is None else residual.expand(batch+(steps, 6))
    state = x.expand(batch+(17,))
    result = []
    for j in range(steps):
        state = step(state, commands[..., j, :], winds[..., j, :],
                     residual=None if residuals is None else residuals[..., j, :],
                     substeps=substeps)
        result.append(state)
    if not result:
        return x.new_empty(batch+(0, 17))
    return torch.stack(result, dim=-2)
