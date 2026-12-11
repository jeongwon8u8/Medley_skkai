"""Clinical-anchored residual prediction and non-attention control."""
import torch
from torch import nn
from .eeg_tokenizer import EEGTokenizer
from .clinical_tokenizer import ClinicalTokenizer
from .clinical_anchored_cross_attention import BidirectionalBlock

class AttentionPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.score=nn.Linear(32,1)

    def forward(self,x):
        weight=self.score(x).squeeze(-1).softmax(dim=1)
        return (x*weight.unsqueeze(-1)).sum(dim=1),weight

class ResidualFusion(nn.Module):
    def __init__(self,channels,attention=True):
        super().__init__()
        self.eeg=EEGTokenizer(channels)
        self.clinical=ClinicalTokenizer()
        self.block=BidirectionalBlock() if attention else None
        if attention:
            self.eeg_pool=AttentionPool()
            self.clinical_pool=AttentionPool()
        self.head=nn.Sequential(nn.Linear(128 if attention else 64,64),nn.GELU(),nn.Dropout(.2),
                                nn.Linear(64,32),nn.GELU(),nn.Dropout(.2),nn.Linear(32,1))
        nn.init.normal_(self.head[-1].weight,std=1e-4)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,eeg,clinical,details=False):
        e,c=self.eeg(eeg),self.clinical(clinical)
        diagnostic={}
        if self.block is not None:
            e,c,ec,ce=self.block(e,c,details)
            e,ep=self.eeg_pool(e)
            c,cp=self.clinical_pool(c)
            fused=torch.cat((e,c,e*c,(e-c).abs()),dim=-1)
            diagnostic=dict(eeg_to_clinical=ec,clinical_to_eeg=ce,eeg_pool=ep,clinical_pool=cp)
        else:
            fused=torch.cat((e.mean(1),c.mean(1)),dim=-1)
        delta=self.head(fused).squeeze(-1)
        return (delta,diagnostic) if details else delta

def anchor(clinical,residual,scale):
    if clinical.shape!=residual.shape:
        raise ValueError("Clinical and residual predictions must align")
    return clinical+scale*residual
