"""Evaluate the locked clinical, EEG and residual models once per patient."""
import csv
import json
from collections import defaultdict

import numpy as np
import torch

from clinical_crossfit import OUT
from codl.fusion.residual_fusion import ResidualFusion,anchor
from data import load
from evaluation_state import atomic_directory,experiment_lock,save_json,sha256
from oof_stats import summarize
from run_fusions import assemble_oof
from train import METHODS,SEEDS,provenance


def attention_report(x):
    q=x.astype(np.float64)
    return dict(mean=q.mean(axis=(0,2,3)).tolist(),std=q.std(axis=(0,2,3)).tolist(),
                entropy=(-q*np.log(np.maximum(q,1e-12))).sum(axis=-1).mean(axis=(0,2)).tolist(),
                tokens=q.mean(axis=(0,1,2)).tolist(),queries=q.mean(axis=(0,1,3)).tolist())


def main():
    torch.set_num_threads(1)
    root=OUT/"validation"
    with experiment_lock(OUT):
        lock=json.loads((root/"lock.json").read_text())
        assert lock["provenance"]==provenance()
        assert len(lock["checkpoints"])==110
        for name,digest in lock["checkpoints"].items():
            assert sha256(root/name)==digest
        final=OUT/"oof"
        with atomic_directory(final) as stage:
            report={}
            for channels in (7,20):
                folds=defaultdict(list)
                diagnosis={}
                out=stage
                assignment=np.zeros(210,dtype=int)
                for fold in range(1,6):
                    x,(_,_,test),uid,groups,scale,_=load(channels,fold,"cuda")
                    e,c,y,p=x
                    assignment[test]=fold
                    folder=root/f"{channels}ch"/f"fold{fold}"
                    folds["clinical_only"].append((test,p[test].cpu().numpy()))
                    with np.load(folder/"eeg_only/ridge.npz",allow_pickle=False) as ridge:
                        result=e[test].cpu().numpy().reshape(len(test),-1)@ridge["weight"]+ridge["bias"]
                    folds["eeg_only"].append((test,result))
                    attention=defaultdict(list)
                    for method in METHODS:
                        predictions=[]
                        for seed in SEEDS:
                            ck=torch.load(folder/method/f"seed{seed}/checkpoint.pt",weights_only=True)
                            assert ck["scale"]==scale
                            net=ResidualFusion(channels,method=="bidirectional_residual").cuda().eval()
                            net.load_state_dict(ck["state"])
                            with torch.inference_mode():
                                delta,diag=net(e[test],c[test],details=True)
                                predictions.append((p[test] if ck["fallback"] else
                                                    anchor(p[test],delta,scale)).cpu().numpy())
                                for key,value in diag.items():
                                    attention[key].append(value.cpu().numpy())
                        folds[method].append((test,np.mean(predictions,axis=0)))
                    diagnosis[str(fold)]={}
                    for key,arrays in attention.items():
                        combined=np.mean(arrays,axis=0)
                        if combined.ndim==4:
                            diagnosis[str(fold)][key]=attention_report(combined)
                        np.save(out/f"{channels}ch_fold{fold}_{key}.npy",combined)
                target=y.cpu().numpy()
                predictions={key:assemble_oof(pieces,210) for key,pieces in folds.items()}
                report[f"{channels}ch"]=summarize(target,groups,predictions)
                save_json(out/f"{channels}ch_attention.json",diagnosis)
                with (out/f"{channels}ch_predictions.csv").open("x",newline="") as handle:
                    writer=csv.writer(handle)
                    writer.writerow(("subject_uid","cohort","fold","target","eeg_only","clinical_only",
                                     "concat_residual","bidirectional_residual","delta_moca","absolute_error"))
                    correction=predictions["bidirectional_residual"]-predictions["clinical_only"]
                    writer.writerows(zip(uid,groups,assignment,target,*[predictions[name] for name in
                        ("eeg_only","clinical_only",*METHODS)],correction,
                        np.abs(target-predictions["bidirectional_residual"])))
            save_json(stage/"report.json",report)
        print("Locked 210-patient OOF complete",flush=True)

if __name__=="__main__":
    main()
