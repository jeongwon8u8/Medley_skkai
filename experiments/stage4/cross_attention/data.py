"""Load fixed, aligned research tensors and fit preprocessing on outer train."""
import json
from pathlib import Path

import numpy as np
import torch

from clinical_crossfit import OUT, ROOT, prior, inner_folds
from evaluation_state import sha256

def load(channels,fold,device):
    eeg,_,y,folds,groups,uid=prior.study_inputs()
    tr,va,te=folds[fold]
    source=ROOT/"lead_features"/("lead_leapd_7" if channels==7 else "lead_common_20")/"features_all.npz"
    manifest=json.loads((ROOT/"lead_features/manifest.json").read_text())
    if sha256(source)!=manifest["leapd_7" if channels==7 else "common_20"]["sha256"]:
        raise ValueError("Frozen EEG cache hash mismatch")
    folder=OUT/f"clinical_fold{fold}"
    path=folder/"tokens.npz"
    if sha256(path)!=json.loads((folder/"manifest.json").read_text())["cache"]:
        raise ValueError("Clinical cache hash mismatch")
    with np.load(path,allow_pickle=False) as z:
        np.testing.assert_array_equal(z["uid"],uid)
        np.testing.assert_array_equal(z["seeds"],prior.SEEDS)
        for i,(a,b) in enumerate(inner_folds(tr,groups)):
            np.testing.assert_array_equal(z[f"fit{i}"],a)
            np.testing.assert_array_equal(z[f"held{i}"],b)
        h,p=z["hidden"],z["prediction"]
    assert h.shape==(210,10,8) and p.shape==(210,10)
    assert np.isfinite(h).all() and np.isfinite(p).all()
    base=p.mean(1)
    residual_std=max(float((y[tr]-base[tr]).std()),1e-6)
    e,std_e=standardize(eeg[channels],tr)
    h,std_h=standardize(h,tr)
    x=tuple(torch.as_tensor(a,dtype=torch.float32,device=device) for a in (e,h,y,base))
    return x,(tr,va,te),uid,groups,residual_std,{"eeg":std_e,"clinical":std_h}


def standardize(x,rows):
    x=x.astype(np.float64)
    mean=x[rows].mean(0)
    deviation=x[rows].std(0)
    scale=np.where(deviation>0,deviation,1)
    return (x-mean)/scale,(mean.tolist(),scale.tolist())
