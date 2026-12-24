"""History masking with a fixed architecture and parameter count."""
from .e_model import WorldModel

class LastTransitionWorldModel(WorldModel):
    def encode(self,packet):
        import torch
        features=packet["features"]
        masked=torch.cat((torch.zeros_like(features[:,:-1]),features[:,-1:]),dim=1)
        _,hidden=self.encoder(masked)
        return hidden[0]

def make(variant):
    assert variant in ("no_probability","no_history","independent_candidates")
    return LastTransitionWorldModel() if variant=="no_history" else WorldModel()
