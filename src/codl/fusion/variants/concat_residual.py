"""Five isolated modifications to the original Concat Residual path."""
import math
import torch
from torch import nn
from codl.fusion.residual_fusion import ResidualFusion

METHODS=("gated","bilinear","channel_attention","seed_attention","confidence_guided")


class ConcatVariant(ResidualFusion):
    def __init__(self,channels,method):
        if method not in METHODS:
            raise ValueError(f"Unknown variant: {method}")
        super().__init__(channels,attention=False)
        self.method=method
        if method in ("gated","confidence_guided"):
            self.gate=nn.Sequential(nn.Linear(65 if method=="confidence_guided" else 64,16),
                                    nn.GELU(),nn.Linear(16,1))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.constant_(self.gate[-1].bias,-1.)
        elif method=="bilinear":
            self.eeg_proj=nn.Linear(32,32)
            self.clinical_proj=nn.Linear(32,32)
            self.head[0]=nn.Linear(128,64)
        elif method=="channel_attention":
            self.query=nn.Linear(32,32,bias=False)
        elif method=="seed_attention":
            self.score=nn.Linear(32,1)
            nn.init.zeros_(self.score.weight)
            nn.init.zeros_(self.score.bias)

    def forward(self,eeg,clinical,details=False):
        # The ninth lane only carries a replicated, standardized scalar for confidence.
        expected=9 if self.method=="confidence_guided" else 8
        if clinical.ndim!=3 or clinical.shape[1:]!=(10,expected) or not torch.isfinite(clinical).all():
            raise ValueError("Unexpected clinical hidden/context shape")
        e,c=self.eeg(eeg),self.clinical(clinical[:,:,:8])
        ep,cp=e.mean(1),c.mean(1)
        diagnostics={}
        if self.method=="bilinear":
            ep,cp=self.eeg_proj(ep),self.clinical_proj(cp)
            z=torch.cat((ep,cp,ep*cp,(ep-cp).abs()),-1)
        else:
            if self.method=="channel_attention":
                weights=(e*self.query(cp).unsqueeze(1)).sum(-1).div(math.sqrt(32)).softmax(1)
                ep=(e*weights.unsqueeze(-1)).sum(1)
                diagnostics["channel_attention"]=weights
            if self.method=="seed_attention":
                weights=self.score(c).squeeze(-1).softmax(1)
                cp=(c*weights.unsqueeze(-1)).sum(1)
                diagnostics["seed_attention"]=weights
            z=torch.cat((ep,cp),-1)
        delta=self.head(z).squeeze(-1)
        if self.method in ("gated","confidence_guided"):
            g_input=(torch.cat((z,clinical[:,0,8:]),-1) if expected==9 else z)
            gate=self.gate(g_input).sigmoid()
            delta=delta*gate.squeeze(-1)
            diagnostics["gate"]=gate
        return (delta,diagnostics) if details else delta
