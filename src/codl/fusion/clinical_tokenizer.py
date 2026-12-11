"""Use independent projections for the ten ordered MLP seeds."""
import torch
from torch import nn

class ClinicalTokenizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.projections=nn.ModuleList(nn.Linear(8,32) for _ in range(10))
        self.seed_embedding=nn.Parameter(torch.empty(10,32))
        nn.init.normal_(self.seed_embedding,std=.02)
        self.norm=nn.LayerNorm(32)

    def forward(self,x):
        if x.ndim!=3 or x.shape[1:]!=(10,8) or not torch.isfinite(x).all():
            raise ValueError("Invalid clinical seed tokens")
        return self.norm(torch.stack([layer(x[:,i]) for i,layer in enumerate(self.projections)],dim=1)
                         +self.seed_embedding)
