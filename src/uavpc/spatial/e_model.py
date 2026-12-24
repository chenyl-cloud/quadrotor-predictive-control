"""Common GRU64 with a joint-Gaussian exterior field and shared action-cost head."""
import math
import torch
from torch import nn
from uavpc.dynamics.physics import HOVER_SPEED

ACTION_SCALE = 0.05 * HOVER_SPEED

class WorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.GRU(35,64,batch_first=True)
        self.field_head=nn.Sequential(nn.Linear(86,128),nn.Tanh(),nn.Linear(128,202))
        self.cost_head=nn.Sequential(nn.Linear(587,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh(),nn.Linear(64,1))
        nn.init.zeros_(self.field_head[-1].weight);nn.init.zeros_(self.field_head[-1].bias)
        with torch.no_grad():
            self.field_head[-1].bias[100:200]=math.log(math.expm1(.5-.01))
            self.field_head[-1].bias[200]=math.atanh(.95/.995)
        nn.init.zeros_(self.cost_head[-1].weight);nn.init.zeros_(self.cost_head[-1].bias)
    def encode(self,packet):
        _,h=self.encoder(packet["features"])
        return h[0]
    def field(self,packet,encoded=None):
        z=self.encode(packet) if encoded is None else encoded
        # Coefficient belief never consumes actions, references, or task weight.
        a=self.field_head(torch.cat((z,packet["current_normalized"],packet["geometry_normalized"]),dim=-1))
        mean=a[:,:100].reshape(-1,50,2).double()
        std=(.01+torch.nn.functional.softplus(a[:,100:200])).reshape(-1,50,2).double()
        rho=(.995*torch.tanh(a[:,200])).double()
        corr=(.99*torch.tanh(a[:,201])).double()
        return mean,std,rho,corr
    def direct(self,packet,weight,cost_mean,cost_scale,encoded=None):
        z=self.encode(packet) if encoded is None else encoded;B,K,T,_=packet["commands"].shape
        current=packet["current"];u=(packet["commands"]-current[:,None,None,13:17])/ACTION_SCALE
        ref=torch.cat(((packet["reference_position"]-current[:,None,:3])/.25,
                       (packet["reference_velocity"]-current[:,None,3:6])/.5),dim=-1).reshape(B,300)
        base=torch.cat((z,packet["current_normalized"],packet["geometry_normalized"]),dim=-1)[:,None].expand(B,K,86)
        value=torch.cat((base,u.reshape(B,K,200).to(z.dtype),ref[:,None].expand(B,K,300).to(z.dtype),
                         (weight/.01)[:,None,None].expand(B,K,1).to(z.dtype)),dim=-1)
        return cost_mean+cost_scale*self.cost_head(value).squeeze(-1).double()
    @property
    def parameter_count(self):return sum(p.numel() for p in self.parameters())

def sample(parameters,epsilon):
    mean,std,rho,corr=parameters
    # epsilon(B,S,50,2), independent over S; shared across candidates.
    r=corr[:,None,None]
    eps=torch.stack((epsilon[...,0],r*epsilon[...,0]+torch.sqrt(1-r*r)*epsilon[...,1]),dim=-1)
    z=eps[:,:,0];result=[mean[:,None,0]+std[:,None,0]*z]
    r=rho[:,None,None];scale=torch.sqrt(1-r*r)
    for h in range(1,50):
        z=r*z+scale*eps[:,:,h]
        result.append(mean[:,None,h]+std[:,None,h]*z)
    return torch.stack(result,dim=2)

def nll(parameters,target):
    mean,std,rho,corr=parameters
    z=(target-mean)/std
    r=rho[:,None,None];whitened=torch.cat((z[:,:1],(z[:,1:]-r*z[:,:-1])/torch.sqrt(1-r*r)),dim=1)
    c=corr[:,None]
    quadratic=(whitened[...,0].square()-2*c*whitened[...,0]*whitened[...,1]+whitened[...,1].square())/(1-c*c)
    # Full 100-D joint density determinant, then divide by 100 coordinates.
    density=.5*quadratic.sum(-1)+std.log().sum(dim=(-1,-2))+.5*50*torch.log1p(-corr.square())+49*torch.log1p(-rho.square())+50*math.log(2*math.pi)
    return density/100
