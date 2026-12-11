"""Fit an EEG-only baseline on the locked subject-level folds."""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"fusion_10seed"))
import run as previous
from codl.fusion.eeg_tokenizer import EEGTokenizer
from evaluation_state import atomic_directory, experiment_lock, save_json, sha256

OUT=previous.OUT.parent/"single_vs_multimodal_v1"
SEEDS=previous.SEEDS


class EEGOnlyMLP(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.tokenizer=EEGTokenizer(channels)
        self.head=nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, eeg):
        return self.head(self.tokenizer(eeg).mean(1)).squeeze(-1)


def study():
    eeg,_,y,folds,cohort,uid=previous.variants.anchored.prior.study_inputs()
    return eeg,y,folds,cohort,uid


def inputs(data,ch,fold):
    eeg,y,folds,_,_=data
    tr,va,te=folds[fold]
    arr,_=previous.variants.anchored.standardize(eeg[ch],tr)
    x=torch.as_tensor(arr,dtype=torch.float32,device="cuda")
    y=torch.as_tensor(y,dtype=torch.float32,device="cuda")
    center=float(y[tr].mean())
    scale=max(float(y[tr].std(unbiased=False)),1e-6)
    return x,y,(tr,va,te),center,scale


def fit(ch,seed,values,stage=None,smoke=False):
    started=time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    x,y,(tr,va,_),center,scale=values
    model=EEGOnlyMLP(ch).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-3)
    if smoke:
        rows=tr[:16]
        prediction=model(x[rows])
        loss=nn.functional.smooth_l1_loss(prediction,(y[rows]-center)/scale)
        assert prediction.shape==(len(rows),) and torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        opt.step()
        return
    best=float("inf")
    history=[]
    for epoch in range(1,101):
        model.train()
        order=np.random.default_rng(seed+epoch).permutation(tr)
        losses=[]
        for start in range(0,len(order),16):
            rows=order[start:start+16]
            opt.zero_grad()
            loss=nn.functional.smooth_l1_loss(model(x[rows]),(y[rows]-center)/scale)
            assert torch.isfinite(loss)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            mae=float((center+scale*model(x[va])-y[va]).abs().mean())
        history.append(dict(epoch=epoch,training_loss=float(np.mean(losses)),validation_mae=mae))
        if mae<best:
            chosen,best=epoch,mae
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch-chosen>=12:
            break
    ck=stage/"checkpoint.pt"
    torch.save(dict(state=state,center=center,scale=scale),ck)
    prediction=restore(ch,ck,x[va],center,scale)
    np.testing.assert_allclose(np.abs(prediction-y[va].cpu().numpy()).mean(),best,atol=1e-6,rtol=1e-6)
    save_json(stage/"validation.json",dict(params=sum(p.numel() for p in model.parameters()),
        validation_mae=best,best_epoch=chosen,seconds=time.perf_counter()-started,history=history))
    save_json(stage/"integrity.json",{name:sha256(stage/name) for name in ("checkpoint.pt","validation.json")})
    print(ch,seed,chosen,best,flush=True)


def restore(ch,path,x,center,scale):
    ck=torch.load(path,weights_only=True)
    assert (ck["center"],ck["scale"])==(center,scale)
    model=EEGOnlyMLP(ch).cuda().eval()
    model.load_state_dict(ck["state"],strict=True)
    with torch.inference_mode():
        p=(center+scale*model(x)).cpu().numpy()
    assert p.shape==(len(x),) and np.isfinite(p).all()
    return p


def path(ch,fold,seed):
    return OUT/f"eeg_only/mlp_10seed/{ch}ch/fold{fold}/seed{seed}"


def lock():
    audit=OUT/"audit/data_integrity.json"
    record=json.loads(audit.read_text())
    for key in ("input_and_source_hashes","prediction_and_ridge_hashes"):
        assert all(sha256(Path(p))==h for p,h in record[key].items())
    return dict(source=sha256(Path(__file__)),audit=sha256(audit),seed=list(SEEDS),
                lr=3e-4,weight_decay=1e-3,batch_size=16,max_epochs=100,patience=12,
                device=torch.cuda.get_device_name(),optimizer="AdamW",loss="SmoothL1",gradient_clip=1)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("smoke","train","evaluate"))
    p.add_argument("--channel",type=int,choices=(7,20))
    args=p.parse_args()
    torch.set_num_threads(1)
    data=study()
    root=OUT/"eeg_only/mlp_10seed"
    root.mkdir(parents=True,exist_ok=True)
    manifest=root/"manifest.json"
    if args.mode=="smoke":
        assert not manifest.exists()
        for ch in (7,20):
            synthetic=(torch.randn(32,ch,128,device="cuda"),torch.randn(32,device="cuda"),
                       (np.arange(16),np.arange(16,24),np.arange(24,32)),0,1)
            fit(ch,7,synthetic,smoke=True)
            fit(ch,7,inputs(data,ch,1),smoke=True)
            print(f"{ch}ch synthetic and real Train GPU smoke passed",flush=True)
        save_json(manifest,lock())
    elif args.mode=="train":
        assert json.loads(manifest.read_text())==lock()
        ch=args.channel
        assert ch in (7,20)
        worker=root/f"{ch}ch"
        worker.mkdir(exist_ok=True)
        with experiment_lock(worker):
            for fold in range(1,6):
                values=inputs(data,ch,fold)
                for seed in SEEDS:
                    dest=path(ch,fold,seed)
                    if not dest.exists():
                        with atomic_directory(dest) as stage:
                            fit(ch,seed,values,stage)
                    previous.validated(dest)
    else:
        assert json.loads(manifest.read_text())==lock()
        from compare import evaluate
        with experiment_lock(OUT):
            evaluate(data)


if __name__=="__main__":
    main()
