"""Read the locked Clinical-Anchored inputs and add train-only confidence."""
import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/"cross_attention"))
import importlib.util
_spec=importlib.util.spec_from_file_location("anchored_data",HERE.parent/"cross_attention/data.py")
anchored=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(anchored)

def load_fold(channels,fold,device):
    x,split,uid,group,scale,stats=anchored.load(channels,fold,device)
    with np.load(anchored.OUT/f"clinical_fold{fold}/tokens.npz",allow_pickle=False) as data:
        raw=data["prediction"].astype(np.float64).var(axis=1)
    value=np.log(raw+1e-6)
    tr=split[0]
    center,spread=float(value[tr].mean()),float(value[tr].std())
    confidence=torch.as_tensor((value-center)/max(spread,1e-6),dtype=x[1].dtype,device=device)
    z=torch.cat((x[1],confidence[:,None,None].expand(-1,10,1)),dim=-1)
    return x,(x[0],z,x[2],x[3]),split,uid,group,scale,raw,confidence.cpu().numpy(),{"center":center,"std":spread}
