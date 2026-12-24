"""Loss variants for single-factor ablations."""
import torch
from . import e_model,e_physics

def independent_rollout(current,commands,coefficients,geometry):
    # B,S,K,T,2; each candidate has an independent field realization with same marginal law.
    B,S,K,T,_=coefficients.shape
    assert commands.shape==(B,K,T,4)
    state=current[:,None,None,:].expand(B,S,K,17)
    actions=commands[:,None].expand(B,S,K,T,4);output=[]
    for h in range(T):
        phi=torch.tanh(((state[...,:3]*geometry[:,None,None,:3]).sum(-1)-geometry[:,None,None,3])/geometry[:,None,None,4])
        wx=coefficients[:,:,:,h,0]+phi*coefficients[:,:,:,h,1]
        zero=torch.zeros_like(wx);wind=torch.stack((wx,zero,zero),dim=-1)
        state=e_physics.STEP(state,actions[...,h,:],wind)
        output.append(state)
    return torch.stack(output,dim=-2)

def calculate(model,packet,target_coefficients,target_center_states,target_costs,weight,norm,
              variant,pretrain,epsilon,pairs,auxiliary_epsilon=None):
    encoded=model.encode(packet);parameters=model.field(packet,encoded)
    likelihood=e_model.nll(parameters,target_coefficients)
    mean_states=e_physics.rollout(packet["current"],packet["commands"][:,:1],parameters[0][:,None],packet["geometry"])
    physical=e_physics.physical_mse(mean_states,target_center_states)
    anchor=.1*physical if variant=="no_probability" else likelihood+.1*physical
    if pretrain:return anchor.mean(),dict(nll=likelihood.mean(),physical=physical.mean(),task=anchor.new_zeros(()))
    if variant=="independent_candidates":
        assert auxiliary_epsilon is not None
        B,S,K,T,C=auxiliary_epsilon.shape
        assert epsilon.shape==(B,S,T,C) and C==2 and K==9
        # Repeat marginal parameters over candidates. No candidate identity enters the field model.
        expanded=tuple(p.repeat_interleave(K,dim=0) for p in parameters)
        independent_noise=auxiliary_epsilon.permute(0,2,1,3,4).reshape(B*K,S,T,C)
        coefficients=e_model.sample(expanded,independent_noise).reshape(B,K,S,T,C).permute(0,2,1,3,4)
        states=independent_rollout(packet["current"],packet["commands"],coefficients,packet["geometry"])
    else:
        coefficients=e_model.sample(parameters,epsilon)
        states=e_physics.rollout(packet["current"],packet["commands"],coefficients,packet["geometry"])
    costs=e_physics.cost(states,packet["commands"],packet["previous"],packet["reference_position"],packet["reference_velocity"],weight)
    i,j=pairs;i=i[:,None].expand(-1,costs.shape[1],-1);j=j[:,None].expand(-1,costs.shape[1],-1)
    target=target_costs.gather(1,i[:,0])-target_costs.gather(1,j[:,0])
    residual=(costs.gather(2,i)-costs.gather(2,j)-target[:,None])/norm["pair_cost_scale"]
    task=e_physics.cross_mse(residual).mean(-1)
    return (anchor+task).mean(),dict(nll=likelihood.mean(),physical=physical.mean(),task=task.mean())
