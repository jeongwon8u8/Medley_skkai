"""Run locked OOF once and pair it with the existing four saved baselines."""
import csv,json
import numpy as np
import torch
from codl.fusion.variants.concat_residual import ConcatVariant,METHODS
from train import OUT,OLD,SEEDS,plan,inputs
from data import load_fold
from evaluation_state import atomic_directory,experiment_lock,save_json,sha256
from oof_stats import summarize,wilcoxon,holm,bootstrap_mean

BASELINES=("clinical_only","eeg_only","concat_residual","bidirectional_residual")

def paired(models,target,groups):
    errors={k:np.abs(v-target) for k,v in models.items()}
    table={}
    for label,mask in {"all":np.ones(210,bool),"pd_eeg":groups=="pd_eeg","iowa":groups=="iowa"}.items():
        rows=[]
        for left,right in models.pairs:
            delta=(errors[left]-errors[right])[mask]
            rows.append(dict(first=left,second=right,difference=float(delta.mean()),
                             ci=bootstrap_mean(delta,draws=10000,seed=7),**wilcoxon(delta)))
        for row,p in zip(rows,holm([row["p"] for row in rows])):
            row["p_holm"]=float(p)
        table[label]=rows
    return table

class Comparisons(dict):
    pass

def evaluate():
    root=OUT/"validation"
    with experiment_lock(OUT):
        lock=json.loads((root/"lock.json").read_text())
        assert lock["plan"]==plan() and len(lock["checkpoints"])==250
        for name,digest in lock["checkpoints"].items():
            assert sha256(root/name)==digest
        with atomic_directory(OUT/"oof") as stage:
            by_channel={}
            reports={}
            for channels in (7,20):
                prefix=f"{channels}ch"
                with (OLD/f"oof/{prefix}_predictions.csv").open() as file:
                    old=list(csv.DictReader(file))
                base={name:np.array([float(r[name]) for r in old]) for name in BASELINES}
                pred={name:np.full((210,5),np.nan) for name in METHODS}
                fallback={name:0 for name in METHODS}
                diag={}
                assignment=np.zeros(210,dtype=int)
                for fold in range(1,6):
                    x,u,(_,_,rows),uid,groups,scale,raw,z,stats=load_fold(channels,fold,"cuda")
                    assert not assignment[rows].any()
                    assignment[rows]=fold
                    target=x[2].cpu().numpy()
                    assert list(uid)==[r["subject_uid"] for r in old]
                    assert list(groups)==[r["cohort"] for r in old]
                    np.testing.assert_array_equal(target,[float(r["target"]) for r in old])
                    np.testing.assert_allclose(x[3][rows].cpu(),base["clinical_only"][rows],rtol=1e-6)
                    for method in METHODS:
                        e,h,_,anchor=inputs(x,u,method)
                        for i,seed in enumerate(SEEDS):
                            path=root/f"{prefix}/fold{fold}/{method}/seed{seed}/checkpoint.pt"
                            ck=torch.load(path,weights_only=True)
                            assert ck["scale"]==scale
                            net=ConcatVariant(channels,method).cuda().eval()
                            net.load_state_dict(ck["state"])
                            with torch.inference_mode():
                                residual,extra=net(e[rows],h[rows],True)
                                pred[method][rows,i]=(anchor[rows] if ck["fallback"] else
                                                     anchor[rows]+scale*residual).cpu().numpy()
                            fallback[method]+=int(ck["fallback"])
                            for key,value in extra.items():
                                v=value.cpu().numpy()
                                assert np.isfinite(v).all()
                                dim=v.shape[1]
                                store=diag.setdefault(method+"_"+key,np.full((210,5,dim),np.nan))
                                store[rows,i]=v
                        if method=="confidence_guided":
                            diag.setdefault("ensemble_variance",np.full(210,np.nan))[rows]=raw[rows]
                            diag.setdefault("confidence_z",np.full(210,np.nan))[rows]=z[rows]
                assert list(assignment)==[int(r["fold"]) for r in old]
                assert all(np.isfinite(v).all() for v in (*pred.values(),*diag.values()))
                full={**base,**{name:x.mean(1) for name,x in pred.items()}}
                by_channel[prefix]=full
                with (stage/f"{prefix}_predictions.csv").open("x",newline="") as file:
                    w=csv.writer(file)
                    w.writerow(("subject_uid","cohort","fold","target",*full))
                    w.writerows(zip(uid,groups,assignment,target,*full.values()))
                np.savez_compressed(stage/f"{prefix}_diagnostics.npz",uid=uid,fold=assignment,
                                    **diag,**{f"prediction_{k}":v for k,v in pred.items()})
                comparisons=Comparisons(full)
                comparisons.pairs=[(m,b) for m in METHODS for b in BASELINES if b!="eeg_only"]
                reports[prefix]=dict(metrics=summarize(target,groups,full),
                                     focused=paired(comparisons,target,groups),fallback=fallback)
            cross=Comparisons({f"{c}_{m}":by_channel[c][m] for c in by_channel for m in METHODS})
            cross.pairs=[(f"7ch_{m}",f"20ch_{m}") for m in METHODS]
            reports["channel_comparison"]=paired(cross,target,groups)
            save_json(stage/"report.json",reports)
        print("Locked OOF complete: 9 models, 2 channels, 210 aligned patients each",flush=True)

if __name__=="__main__":
    torch.set_num_threads(1)
    evaluate()
