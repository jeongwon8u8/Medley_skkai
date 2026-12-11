"""Rebuild clinical train OOF tokens with cohort-stratified four-fold splits."""
import json
import sys
import subprocess
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from evaluation_state import atomic_directory, sha256

ROOT = Path("/workspace/private/results/unified_fusion_210")
OUT = ROOT.parent / "clinical_anchored_v1"
sys.path.append(str(ROOT))
import clinical as prior


def inner_folds(rows, cohort):
    for fit, held in StratifiedKFold(4, shuffle=True, random_state=7).split(rows, cohort[rows]):
        a, b = rows[fit], rows[held]
        assert not set(a).intersection(b)
        yield a, b


def encode(model, x, center):
    with torch.inference_mode():
        h = model.encode(x)
        p = model.head(h).flatten() + center
        torch.testing.assert_close(p, model(x) + center)
    return h.numpy(), p.numpy()


def main():
    torch.set_num_threads(1)
    _, x, target, folds, cohort, uid = prior.study_inputs()
    motor = prior.with_motor(x, target, cohort, uid)
    y = torch.as_tensor(target, dtype=torch.float32)
    scope = {}
    source = subprocess.check_output(["git", "-C", str(prior.REPO), "show",
        f"{prior.CLINICAL_REF}:src/codl/clinical/encoder_comparison/encoders.py"], text=True)
    exec(compile(source, "existing clinical encoder", "exec"), scope)
    encoder = scope["ClinicalEncoder"]
    OUT.mkdir(mode=0o700, exist_ok=True)
    for fold, (train,val,test) in folds.items():
        former = ROOT / "clinical_mlp" / f"fold{fold}"
        folder = OUT / f"clinical_fold{fold}"
        manifest=json.loads((former/"summary.json").read_text())
        for name,digest in manifest["files"].items():
            if sha256(former/name)!=digest:
                raise ValueError("Prior artifact hash mismatch")
        with np.load(former/"membership.npz", allow_pickle=False) as split:
            for key, expected in zip(("train","validation","test"),(train,val,test)):
                np.testing.assert_array_equal(split[key], expected)
        with np.load(former/"hidden.npz", allow_pickle=False) as cached:
            np.testing.assert_array_equal(cached["uid"],uid)
            old_h,old_p=cached["hidden"],cached["standalone_predictions"]
        if folder.exists():
            record=json.loads((folder/"manifest.json").read_text())
            assert record["source"]==manifest["files"] and record["cache"]==sha256(folder/"tokens.npz")
            continue
        h=np.full((210,10,8),np.nan,dtype=np.float32)
        p=np.full((210,10),np.nan,dtype=np.float32)
        ext=np.concatenate((val,test))
        values, stats=prior.preprocess(x,motor,cohort,train)
        for i, seed in enumerate(prior.SEEDS):
            ck=torch.load(former/f"seed{seed}.pt",weights_only=True)
            assert ck["preprocessing"]==stats and ck["seed"]==seed
            model=encoder("mlp",values[train]).eval()
            model.load_state_dict(ck["state_dict"])
            h[ext,i],p[ext,i]=encode(model,values[ext],ck["center"])
        np.testing.assert_allclose(h[ext],old_h[ext],rtol=1e-5,atol=1e-5)
        np.testing.assert_allclose(p[ext],old_p[ext],rtol=1e-5,atol=1e-5)
        print(f"Fold {fold}: original checkpoints and hidden/head equivalence verified",flush=True)
        splits=list(inner_folds(train,cohort))
        np.testing.assert_array_equal(np.sort(np.concatenate([b for _,b in splits])),np.sort(train))
        with atomic_directory(folder) as stage:
            for j,(fit,held) in enumerate(splits):
                sub,stop=train_test_split(fit,test_size=.2,random_state=7+j,stratify=cohort[fit])
                assert not np.intersect1d(np.r_[sub,stop],np.r_[held,val,test]).size
                vx,_=prior.preprocess(x,motor,cohort,sub)
                tx,stats=prior.preprocess(x,motor,cohort,fit)
                for i,seed in enumerate(prior.SEEDS):
                    _,_,epoch,mae=prior.fit_mlp(encoder,vx,y,sub,seed,val=stop)
                    model,center,_,_=prior.fit_mlp(encoder,tx,y,fit,seed,epochs=epoch,tune=False)
                    h[held,i],p[held,i]=encode(model,tx[held],center)
                    torch.save(dict(state_dict=model.state_dict(),preprocessing=stats,center=center,
                                    epoch=epoch,inner_val_mae=mae,seed=seed),stage/f"inner{j}_seed{seed}.pt")
            assert np.isfinite(h).all() and np.isfinite(p).all()
            path=stage/"tokens.npz"
            np.savez_compressed(path,uid=uid,hidden=h,prediction=p,seeds=prior.SEEDS,
                                **{f"fit{i}":a for i,(a,_) in enumerate(splits)},
                                **{f"held{i}":b for i,(_,b) in enumerate(splits)})
            (stage/"manifest.json").write_text(json.dumps({"cache":sha256(path),"source":manifest["files"]}))
        print(f"Fold {fold}: four-fold OOF complete",flush=True)

if __name__=="__main__":
    main()
