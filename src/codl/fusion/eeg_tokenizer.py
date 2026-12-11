"""Project ordered frozen LEAD channels."""
import torch
from torch import nn

class EEGTokenizer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        if channels not in (7,20):
            raise ValueError("Expected 7 or 20 channels")
        self.channels=channels
        self.linear=nn.Linear(128,32)
        self.position=nn.Parameter(torch.empty(channels,32))
        nn.init.normal_(self.position,std=.02)
        self.norm=nn.LayerNorm(32)

    def forward(self,x):
        if x.ndim!=3 or x.shape[1:]!=(self.channels,128) or not torch.isfinite(x).all():
            raise ValueError("Invalid frozen EEG features")
        return self.norm(self.linear(x)+self.position)
