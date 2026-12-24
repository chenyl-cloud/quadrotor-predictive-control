"""Causal inverse from completed public transitions; no wind-label access."""
import numpy as np
from scipy.optimize import minimize_scalar
from uavpc.dynamics import physics

def completed_wind(previous,issued,observed):
    """Two finite-difference Newton corrections without clipping the wind estimate."""
    previous,issued,observed=map(np.asarray,(previous,issued,observed))
    zero=physics.step(previous,issued,np.zeros(3))[...,3]
    one=physics.step(previous,issued,np.array([1.,0.,0.]))[...,3]
    slope=one-zero
    if np.any(np.abs(slope)<1e-8):raise ValueError("Unidentifiable public inverse")
    guess=(observed[...,3]-zero)/slope
    for _ in range(2):
        w=np.zeros(guess.shape+(3,));w[...,0]=guess
        predicted=physics.step(previous,issued,w)[...,3]
        guess=guess+(observed[...,3]-predicted)/slope
    return guess

def harmonic(history,steps=50):
    h=np.asarray(history,dtype=float)
    assert h.shape==(100,) and np.isfinite(h).all()
    t=np.arange(-100,0)*.01
    def fit(f,return_coef=False):
        a=np.column_stack([np.sin(2*np.pi*f*t),np.cos(2*np.pi*f*t)])
        coef=np.linalg.lstsq(a,h,rcond=None)[0]
        return coef if return_coef else np.mean((a@coef-h)**2)
    opt=minimize_scalar(fit,bounds=(.1,.5),method="bounded",
                        options={"xatol":1e-8,"maxiter":64})
    if not opt.success:raise RuntimeError("Harmonic fit did not converge")
    coef=fit(opt.x,True);future=np.arange(steps)*.01
    return np.column_stack([np.sin(2*np.pi*opt.x*future),np.cos(2*np.pi*opt.x*future)])@coef
