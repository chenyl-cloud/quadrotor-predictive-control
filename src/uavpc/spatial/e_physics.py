"""Differentiable spatial field with 10 ms zero-order hold at the left endpoint."""
import torch
from uavpc.dynamics import torch_physics as physics
from uavpc.dynamics.physics import HOVER_SPEED

ACTION_SCALE = 0.05 * HOVER_SPEED
STEP=physics.step

def rollout(current,commands,coefficients,geometry):
    # Root B, external scenario S, candidate K. No candidate feeds weather.
    B,S,T=coefficients.shape[:3];K=commands.shape[1]
    state=current[:,None,None,:].expand(B,S,K,17)
    u=commands[:,None].expand(B,S,K,T,4)
    result=[]
    for h in range(T):
        phi=torch.tanh(((state[...,:3]*geometry[:,None,None,:3]).sum(-1)-geometry[:,None,None,3])/geometry[:,None,None,4])
        wx=coefficients[:,:,h,0,None]+phi*coefficients[:,:,h,1,None]
        z=torch.zeros_like(wx);wind=torch.stack((wx,z,z),dim=-1)
        state=STEP(state,u[...,h,:],wind)
        result.append(state)
    return torch.stack(result,dim=-2)

def cost(states,commands,previous,reference_position,reference_velocity,weight):
    B,S,K,T,_=states.shape
    rp=reference_position[:,None,None];rv=reference_velocity[:,None,None]
    pe=(((states[...,:3]-rp)/.25)**2).sum(-1)
    ve=(((states[...,3:6]-rv)/.5)**2).sum(-1)
    previous=previous[:,None,None,:].expand(B,K,1,4)
    changes=torch.diff(torch.cat((previous,commands),dim=-2),dim=-2)
    ae=((changes/ACTION_SCALE)**2).mean(-1)[:,None]
    failure=(states[...,2]<0)|(torch.linalg.vector_norm(states[...,:3]-rp,dim=-1)>3)|(torch.linalg.vector_norm(states[...,3:6],dim=-1)>10)|(torch.linalg.vector_norm(states[...,10:13],dim=-1)>30)
    absorbed=failure.to(torch.int64).cummax(dim=-1).values.bool()
    stages=(pe+.1*ve+weight[:,None,None,None]*ae).clamp(max=100)
    stages=torch.where(absorbed,torch.full_like(stages,100),stages)
    hit=failure.any(-1)
    terminal=torch.where(hit,torch.full_like(pe[...,-1],100),pe[...,-1].clamp(max=100))
    result=.01*stages.sum(-1)+.1*terminal+100*hit
    return torch.where(torch.isfinite(states).all(dim=-1).all(dim=-1),result,torch.full_like(result,float("inf")))

def physical_mse(predicted,target):
    # Center candidate, mean coefficients; fixed SI scales and quaternion sign symmetry.
    x=predicted[:,0,0]
    p=(((x[...,:3]-target[...,:3])/.01)**2).mean(dim=(-1,-2))
    v=(((x[...,3:6]-target[...,3:6])/.05)**2).mean(dim=(-1,-2))
    q=torch.minimum(((x[...,6:10]-target[...,6:10])/.02).square().mean(dim=(-1,-2)),
                    ((x[...,6:10]+target[...,6:10])/.02).square().mean(dim=(-1,-2)))
    w=(((x[...,10:13]-target[...,10:13])/.5)**2).mean(dim=(-1,-2))
    return (p+v+q+w)/4

def cross_mse(residual):
    # Independent scenarios required. May be negative for a finite minibatch.
    S=residual.shape[1]
    assert S>=2
    return (residual.sum(1).square()-residual.square().sum(1))/(S*(S-1))
