"""A single parallel, bidirectional pre-norm attention block."""
from torch import nn

class Direction(nn.Module):
    def __init__(self):
        super().__init__()
        self.query_norm=nn.LayerNorm(32)
        self.context_norm=nn.LayerNorm(32)
        self.attention=nn.MultiheadAttention(32,4,dropout=.2,batch_first=True)
        self.dropout=nn.Dropout(.2)
        self.ffnorm=nn.LayerNorm(32)
        self.ffn=nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Dropout(.2),nn.Linear(64,32))

    def forward(self,query,context,details):
        q,k=self.query_norm(query),self.context_norm(context)
        update,weight=self.attention(q,k,k,need_weights=details,average_attn_weights=False)
        x=query+self.dropout(update)
        return x+self.ffn(self.ffnorm(x)),weight

class BidirectionalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.eeg_to_clinical=Direction()
        self.clinical_to_eeg=Direction()

    def forward(self,eeg,clinical,details=False):
        e,ec=self.eeg_to_clinical(eeg,clinical,details)
        c,ce=self.clinical_to_eeg(clinical,eeg,details)
        return e,c,ec,ce
