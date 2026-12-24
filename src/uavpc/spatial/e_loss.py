"""Fixed common anchor and independent-scenario cross-MSE task alignment."""
import numpy as np
import torch
from . import e_model,e_physics

def label(data,key,ids,device):return torch.as_tensor(data[key][ids],device=device,dtype=torch.float64)

def pair_indices(target,device):
    # Three uniform, three near-best, three smallest-gap pairs per context.
    B,K=target.shape;i,j=torch.triu_indices(K,K,offset=1,device=device)
    uniform=torch.stack([torch.randperm(len(i),device=device)[:3] for _ in range(B)])
    order=target.argsort(dim=-1)[:,:3];a=torch.tensor([0,0,1],device=device);b=torch.tensor([1,2,2],device=device)
    near_i,near_j=order[:,a],order[:,b]
    close=(target[:,i]-target[:,j]).abs().argsort(dim=-1)[:,:3]
    return torch.cat((i[uniform],near_i,i[close]),dim=1),torch.cat((j[uniform],near_j,j[close]),dim=1)

def calculate(model,packet,target_coefficients,target_center_states,target_costs,weight,normalization,
              family,epsilon,pairs=None,physical_weight=.1):
    z=model.encode(packet);params=model.field(packet,z)
    likelihood=e_model.nll(params,target_coefficients)
    mean=params[0][:,None]
    predicted=e_physics.rollout(packet["current"],packet["commands"][:,:1],mean,packet["geometry"])
    physical=e_physics.physical_mse(predicted,target_center_states)
    anchor=likelihood+physical_weight*physical
    if family=="anchor":return anchor.mean(),dict(nll=likelihood.mean(),physical=physical.mean(),task=anchor.new_zeros(()))
    if family=="direct":
        cost=model.direct(packet,weight,normalization["cost_mean"],normalization["absolute_cost_scale"],z)
        task=((cost-target_costs)/normalization["absolute_cost_scale"]).square().mean(-1)
        return task.mean(),dict(nll=likelihood.mean(),physical=physical.mean(),task=task.mean())
    coefficients=e_model.sample(params,epsilon)
    states=e_physics.rollout(packet["current"],packet["commands"],coefficients,packet["geometry"])
    cost=e_physics.cost(states,packet["commands"],packet["previous"],packet["reference_position"],packet["reference_velocity"],weight)
    if family=="absolute":
        residual=(cost-target_costs[:,None])/normalization["absolute_cost_scale"]
    elif family=="relative":
        i,j=pair_indices(target_costs,cost.device) if pairs is None else pairs
        # Gather identical action pairs across the independent scenario axis.
        i=i[:,None].expand(-1,cost.shape[1],-1);j=j[:,None].expand(-1,cost.shape[1],-1)
        prediction=cost.gather(2,i)-cost.gather(2,j)
        target=target_costs.gather(1,i[:,0])-target_costs.gather(1,j[:,0])
        residual=(prediction-target[:,None])/normalization["pair_cost_scale"]
    else:raise ValueError(family)
    task=e_physics.cross_mse(residual).mean(-1)
    return (anchor+task).mean(),dict(nll=likelihood.mean(),physical=physical.mean(),task=task.mean())
