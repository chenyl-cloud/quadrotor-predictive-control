"""Spatial wind field and public shear geometry for the quadrotor model."""
import numpy as np
from uavpc.dynamics import physics

def validate_geometry(geometry):
    normal=np.asarray(geometry["normal"],dtype=float)
    offset=float(geometry["offset_m"])
    width=float(geometry["width_m"])
    if normal.shape!=(3,) or not np.isfinite(normal).all() or not np.isclose(np.linalg.norm(normal),1.):
        raise ValueError("Public spatial normal must be a finite unit vector")
    if not np.isfinite(offset) or not np.isfinite(width) or width<=0:
        raise ValueError("Finite positive spatial width required")
    return normal,offset,width

def local_wind(coefficients,positions,geometry):
    c,p=np.asarray(coefficients,dtype=float),np.asarray(positions,dtype=float)
    if c.shape[-1:]!=(2,) or p.shape[-1:]!=(3,) or not np.isfinite(c).all() or not np.isfinite(p).all():
        raise ValueError("Two coefficients and three-dimensional positions required")
    n,d,width=validate_geometry(geometry)
    phi=np.tanh((p@n-d)/width)
    wx=c[...,0]+phi*c[...,1]
    return np.stack((wx,np.zeros_like(wx),np.zeros_like(wx)),axis=-1)

def rollout(current,commands,coefficient_future,geometry,substeps=1):
    """Shared external coefficient scenario; each branch queries its own position.

    current (...,17), commands (...,K,T,4), coefficients (...,T,2).
    Geometry is public. No per-candidate random draw occurs in this function.
    Left-end-position wind is held over one 10ms integration step.
    """
    x=np.asarray(current,dtype=float);u=np.asarray(commands,dtype=float)
    c=np.asarray(coefficient_future,dtype=float)
    if x.shape[-1:]!=(17,) or u.ndim<3 or u.shape[-1]!=4 or c.ndim<2 or c.shape[-1]!=2 or c.shape[-2]!=u.shape[-2]:
        raise ValueError("Spatial rollout axes do not match")
    if not all(np.isfinite(v).all() for v in (x,u,c)) or np.any((u<0)|(u>2500)):
        raise ValueError("Nonfinite input or command outside known bounds")
    batch=np.broadcast_shapes(x.shape[:-1],u.shape[:-3],c.shape[:-2])
    K,T=u.shape[-3:-1]
    x=np.broadcast_to(x,batch+(17,))[...,None,:]
    x=np.broadcast_to(x,batch+(K,17)).copy()
    u=np.broadcast_to(u,batch+(K,T,4))
    c=np.broadcast_to(c,batch+(T,2))
    states=[]
    for h in range(T):
        w=local_wind(c[...,h,None,:],x[...,:3],geometry)
        x=physics.step(x,u[...,h,:],w,substeps=substeps)
        states.append(x)
    return np.stack(states,axis=-2)
