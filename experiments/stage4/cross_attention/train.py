"""Fit per-seed residual models and freeze a validation lock."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

from codl.fusion.residual_fusion import ResidualFusion,anchor
from data import load
from clinical_crossfit import OUT, ROOT
from evaluation_state import atomic_directory, experiment_lock, save_json, sha256

SEEDS=(7,17,27,37,47)
METHODS=("concat_residual","bidirectional_residual")
FOLDER=Path(__file__).resolve().parent
REPO=FOLDER.parents[2]
def provenance():
    paths=[FOLDER/f for f in ("data.py","clinical_crossfit.py","train.py","evaluate.py","evaluation_state.py",
                              "oof_stats.py","run_fold.py","run_fusions.py")]
    paths += [REPO/"src/codl/fusion"/f for f in ("clinical_tokenizer.py","eeg_tokenizer.py",
                                               "clinical_anchored_cross_attention.py","residual_fusion.py")]
    paths += [ROOT/"clinical.py",ROOT/"lead_features/manifest.json",ROOT.parents[1]/"raw/Clinical_Dataset.zip"]
    paths += [OUT/f"clinical_fold{i}"/"tokens.npz" for i in range(1,6)]
    paths += sorted((ROOT/"lead_features").glob("*/features_all.npz"))
    return {str(p):sha256(p) for p in paths}

def fit(x,split,channels,method,seed,scale,stage,smoke=False):
    e,c,y,base=x
    tr,va,_=split
    torch.manual_seed(seed)
    model=ResidualFusion(channels,method=="bidirectional_residual").to(e.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-3)
    baseline=float((base[va]-y[va]).abs().mean())
    best=float("inf")
    history=[]
    for epoch in range(1,2 if smoke else 101):
        model.train()
        batches=np.random.default_rng(seed+epoch).permutation(tr)
        losses,norms=[],[]
        for offset in range(0,len(batches),16):
            rows=batches[offset:offset+16]
            optimizer.zero_grad()
            loss=torch.nn.functional.smooth_l1_loss(model(e[rows],c[rows]),(y[rows]-base[rows])/scale)
            assert torch.isfinite(loss)
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss))
            norms.append(float(grad))
            if smoke: break
        model.eval()
        with torch.no_grad():
            delta=scale*model(e[va],c[va])
            pred=base[va]+delta
            mae=float((pred-y[va]).abs().mean())
        history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),gradient_norm=max(norms),
                            validation_mae=mae,clinical_improvement=baseline-mae,
                            clinical_mean=float(base[va].mean()),clinical_std=float(base[va].std()),
                            residual_mean=float(delta.mean()),residual_std=float(delta.std()),
                            fusion_mean=float(pred.mean()),fusion_std=float(pred.std())))
        if mae<best:
            selected,best=epoch,mae
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch-selected>=12: break
    fallback=not smoke and best>=baseline
    torch.save(dict(state=state,scale=scale,fallback=fallback),stage/"checkpoint.pt")
    restored=torch.load(stage/"checkpoint.pt",weights_only=True)
    model.load_state_dict(restored["state"])
    with torch.no_grad():
        restored_mae=float((anchor(base[va],model(e[va],c[va]),scale)-y[va]).abs().mean())
    np.testing.assert_allclose(restored_mae,best,rtol=1e-6)
    info=dict(params=sum(p.numel() for p in model.parameters()),best_epoch=selected,
              validation_mae=baseline if fallback else best,
              validation_mae_trained=best, fallback=fallback,history=history)
    save_json(stage/"validation.json",info)
    return info

def eeg_only(x,split,stage):
    e,_,y,_=x
    tr,va,_=split
    values=e.cpu().numpy().reshape(len(e),-1).astype(float)
    target=y.cpu().numpy()
    candidates=[Ridge(alpha=a).fit(values[tr],target[tr]) for a in np.logspace(-1,5,13)]
    errors=[float(np.abs(m.predict(values[va])-target[va]).mean()) for m in candidates]
    i=int(np.argmin(errors))
    m=candidates[i]
    np.savez(stage/"ridge.npz",weight=m.coef_,bias=m.intercept_,alpha=m.alpha)
    save_json(stage/"validation.json",dict(validation_mae=errors[i],params=int(m.coef_.size+1)))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    root=OUT/("smoke" if args.smoke else "validation")
    root.mkdir(exist_ok=True)
    with experiment_lock(root):
        bound=None if args.smoke else provenance()
        if bound is not None:
            plan=root/"plan.json"
            if plan.exists(): assert json.loads(plan.read_text())==bound
            else: save_json(plan,bound)
        files={}
        for channels in (7,20):
            for fold in ((1,) if args.smoke else range(1,6)):
                x,split,_,_,scale,scalers=load(channels,fold,"cuda")
                folder=root/f"{channels}ch"/f"fold{fold}"
                folder.mkdir(parents=True,exist_ok=True)
                if not args.smoke:
                    baseline=folder/"eeg_only"
                    if not baseline.exists():
                        with atomic_directory(baseline) as stage: eeg_only(x,split,stage)
                    files[str((baseline/"ridge.npz").relative_to(root))]=sha256(baseline/"ridge.npz")
                    if not (folder/"scalers.json").exists():
                        save_json(folder/"scalers.json",scalers)
                for method in METHODS:
                    for seed in ((7,) if args.smoke else SEEDS):
                        dest=folder/method/f"seed{seed}"
                        if not dest.exists():
                            with atomic_directory(dest) as stage:
                                result=fit(x,split,channels,method,seed,scale,stage,args.smoke)
                                save_json(stage/"integrity.json",{"checkpoint":sha256(stage/"checkpoint.pt"),
                                                                  "log":sha256(stage/"validation.json")})
                            print(channels,fold,method,seed,result["params"],result["validation_mae"],flush=True)
                        checks=json.loads((dest/"integrity.json").read_text())
                        assert sha256(dest/"checkpoint.pt")==checks["checkpoint"]
                        assert sha256(dest/"validation.json")==checks["log"]
                        files[str((dest/"checkpoint.pt").relative_to(root))]=checks["checkpoint"]
        if not args.smoke and not (root/"lock.json").exists():
            assert provenance()==bound
            save_json(root/"lock.json",dict(provenance=bound,checkpoints=files))

if __name__=="__main__":
    main()
