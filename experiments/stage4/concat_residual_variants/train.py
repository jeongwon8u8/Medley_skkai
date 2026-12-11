"""Train isolated Concat Residual variants with the original fit function."""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch

from codl.fusion.variants.concat_residual import ConcatVariant,METHODS
from data import HERE,REPO,anchored,load_fold
from evaluation_state import atomic_directory,experiment_lock,save_json,sha256

OUT=Path("/workspace/private/results/concat_residual_variants_v1")
SEEDS=(7,17,27,37,47)
OLD=anchored.OUT
SOURCE=anchored.ROOT
SPEC=importlib.util.spec_from_file_location("original_training",HERE.parent/"cross_attention/train.py")
# The original trainer imports data.load; use its original module during loading.
import sys
old_data=sys.modules["data"]
try:
    sys.modules["data"]=anchored
    original=importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(original)
finally:
    sys.modules["data"]=old_data

def plan():
    former=json.loads((OLD/"validation/lock.json").read_text())
    if original.provenance()!=former["provenance"]:
        raise ValueError("The original data or code differs from the Clinical-Anchored lock")
    sources={str(p):sha256(p) for p in list(HERE.glob("*.py"))+
             [REPO/"src/codl/fusion/variants/concat_residual.py",OLD/"validation/lock.json",
              OLD/"oof/7ch_predictions.csv",OLD/"oof/20ch_predictions.csv",OLD/"oof/report.json"]}
    for fold in range(1,6):
        folder=SOURCE/"clinical_mlp"/f"fold{fold}"
        manifest=json.loads((folder/"summary.json").read_text())
        for seed in range(7,98,10):
            name=f"seed{seed}.pt"
            if sha256(folder/name)!=manifest["files"][name]:
                raise ValueError("An outer clinical checkpoint hash differs")
    return dict(methods=list(METHODS),channels=[7,20],folds=list(range(1,6)),seeds=list(SEEDS),
                sources=sources,original_provenance=former["provenance"],
                holm=["15 model-vs-baseline pairs per channel and cohort",
                      "five channel contrasts per cohort in a separate family"])

def inputs(x,confidence,method):
    return confidence if method=="confidence_guided" else x

def synthetic():
    with torch.random.fork_rng(devices=[0]):
        for channels in (7,20):
            for method in METHODS:
                torch.manual_seed(7)
                model=ConcatVariant(channels,method).cuda()
                opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-3)
                e=torch.randn(3,channels,128,device="cuda")
                h=torch.randn(3,10,9 if method=="confidence_guided" else 8,device="cuda")
                y=model(e,h)
                assert y.shape==(3,) and torch.isfinite(y).all()
                y.square().mean().backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
                opt.step()
                model.eval()
                expected,diag=model(e,h,True)
                for key,v in diag.items():
                    assert torch.isfinite(v).all()
                    if key.endswith("attention"):
                        torch.testing.assert_close(v.sum(1),torch.ones(3,device="cuda"))
                    else:
                        assert ((v>0)&(v<1)).all()
                clone=ConcatVariant(channels,method).cuda().eval()
                clone.load_state_dict(model.state_dict())
                torch.testing.assert_close(clone(e,h),expected)
    print("Synthetic forward/backward/step/shape/eval reproducibility: 10 passed",flush=True)

def run(smoke):
    torch.set_num_threads(1)
    OUT.mkdir(mode=0o700,exist_ok=True)
    root=OUT/("smoke" if smoke else "validation")
    root.mkdir(exist_ok=True)
    with experiment_lock(root):
        identity=plan()
        manifest=root/"plan.json"
        if manifest.exists():
            assert json.loads(manifest.read_text())==identity
        else:
            save_json(manifest,identity)
        if smoke: synthetic()
        checks={}
        for channels in (7,20):
            for fold in ((1,) if smoke else range(1,6)):
                x,confidence,split,uid,groups,scale,raw,z,stats=load_fold(channels,fold,"cuda")
                for method in METHODS:
                    original.ResidualFusion=lambda channels,attention,method=method:ConcatVariant(channels,method)
                    for seed in ((7,) if smoke else SEEDS):
                        dest=root/f"{channels}ch"/f"fold{fold}"/method/f"seed{seed}"
                        if not dest.exists():
                            t=time.perf_counter()
                            torch.cuda.reset_peak_memory_stats()
                            with atomic_directory(dest) as stage:
                                row=original.fit(inputs(x,confidence,method),split,channels,method,seed,
                                                 scale,stage,smoke)
                                save_json(stage/"runtime.json",dict(seconds=time.perf_counter()-t,
                                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),confidence_scaler=stats))
                                save_json(stage/"integrity.json",
                                          {name:sha256(stage/name) for name in
                                           ("checkpoint.pt","validation.json","runtime.json")})
                            print("smoke" if smoke else "fit",channels,fold,method,seed,
                                  row["params"],row["validation_mae"],flush=True)
                        check=json.loads((dest/"integrity.json").read_text())
                        for name,digest in check.items():
                            assert sha256(dest/name)==digest
                        checks[str((dest/"checkpoint.pt").relative_to(root))]=check["checkpoint.pt"]
        if not smoke:
            assert len(checks)==250 and identity==plan()
            expected={"plan":identity,"checkpoints":checks}
            lock=root/"lock.json"
            if lock.exists(): assert json.loads(lock.read_text())==expected
            else: save_json(lock,expected)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    run(p.parse_args().smoke)
