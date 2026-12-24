"""Exact discrete LTI augmentation for an action FIFO, in equilibrium deviations."""
import numpy as np

def augment_fifo(A, B, delay_steps):
    A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    if isinstance(delay_steps, bool) or not isinstance(delay_steps, int) or delay_steps < 0:
        raise ValueError('delay_steps must be a nonnegative integer')
    if A.ndim != 2 or A.shape[0] != A.shape[1] or B.ndim != 2 or B.shape[0] != A.shape[0]:
        raise ValueError('incompatible A/B dimensions')
    if not np.isfinite(A).all() or not np.isfinite(B).all():
        raise ValueError('nonfinite model')
    if delay_steps == 0:
        return A.copy(), B.copy()
    nx, nu = B.shape
    az = np.zeros((nx + nu*delay_steps, nx + nu*delay_steps))
    bz = np.zeros((nx + nu*delay_steps, nu))
    az[:nx, :nx] = A
    az[:nx, nx:nx+nu] = B
    if delay_steps > 1:
        az[nx:-nu, nx+nu:] = np.eye(nu*(delay_steps-1))
    bz[-nu:] = np.eye(nu)
    return az, bz
