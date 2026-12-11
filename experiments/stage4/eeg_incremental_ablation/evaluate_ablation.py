"""Evaluate fixed EEG perturbations and residual ablations."""
from pathlib import Path
import csv,json
import numpy as np
import torch
from sklearn.linear_model import Ridge
from run_ablation import (OUT,MODES,CH,SEEDS,SHUFFLE,BINS,prior,model,permutation,pretrained,validation)
from codl.fusion.residual_fusion import ResidualFusion
from evaluation_state import atomic_directory,save_json,sha256
from oof_stats import bootstrap_mean,holm,wilcoxon
from run_fusions import scores

CLIN="clinical_only"
FULL="full"
RIDGE="eeg_residual_ridge"
PAIRS=((FULL,CLIN),(FULL,"clinical_residual"),(FULL,"eeg_residual"),
       (FULL,"shuffled_train"),(RIDGE,CLIN),("eeg_residual_mlp",CLIN))
PERT=("eeg_zero","eeg_shuffle","clinical_mean","clinical_shuffle")

def predict(net,base,e,c,scale,fallback):
    with torch.inference_mode():
        result=(base if fallback else base+scale*net(e,c)).cpu().numpy()
    assert result.shape==(len(base),) and np.isfinite(result).all()
    return result

def restore(net,path,scale):
    ck=torch.load(path,weights_only=True,map_location="cpu")
    assert ck["scale"]==scale
    net.cuda().eval().load_state_dict(ck["state"],strict=True)
    return ck["fallback"]

def ridge(x,split):
    e,_,y,b=[v.cpu().numpy() for v in x]
    e=e.reshape(len(e),-1).astype(float)
    tr,va,te=split
    target=y-b
    candidates=[Ridge(alpha=a).fit(e[tr],target[tr]) for a in np.logspace(-1,5,13)]
    val=[np.abs(m.predict(e[va])-target[va]).mean() for m in candidates]
    best=candidates[int(np.argmin(val))]
    return b[te]+best.predict(e[te]),float(best.alpha),best.coef_,float(best.intercept_)

def channel(ch,stage):
    ref=prior.references(ch)
    uid,groups,folds,y=ref[:4]
    original=prior.OUT/f"evaluation/predictions/ensemble_10seed/{ch}ch.csv"
    with original.open() as file:
        rows=list(csv.DictReader(file))
    np.testing.assert_array_equal([r["subject_uid"] for r in rows],uid)
    full_saved=np.array([float(r["concat_residual"]) for r in rows])
    anchor=ref[5]
    values={m:np.full((210,10),np.nan) for m in (FULL,*MODES,"eeg_zero","clinical_mean")}
    values.update({m:np.full((210,10,len(SHUFFLE)),np.nan) for m in ("eeg_shuffle","clinical_shuffle")})
    ridge_pred=np.full(210,np.nan)
    eeg_variance=np.full(210,np.nan)
    params={m:set() for m in MODES}
    time={m:0.0 for m in MODES}
    hashes={}
    for fold in range(1,6):
        x,_,split,scale=prior.check_fold(ch,fold,ref)
        tr,_,test=split
        e,c,_,base=x
        pred,alpha,coeff,bias=ridge(x,split)
        ridge_pred[test]=pred
        np.savez_compressed(stage/f"{ch}ch_ridge_fold{fold}.npz",alpha=alpha,coef=coeff,bias=bias)
        eeg_variance[test]=e[test].cpu().numpy().var(axis=(1,2))
        perm=[permutation(test,groups,k+fold*1000) for k in SHUFFLE]
        for j,seed in enumerate(SEEDS):
            net=ResidualFusion(ch,False)
            fallback=restore(net,pretrained(ch,fold,seed),scale)
            test_e,test_c,base_t=e[test],c[test],base[test]
            for label,ee,cc in ((FULL,test_e,test_c),("eeg_zero",torch.zeros_like(test_e),test_c),
                                ("clinical_mean",test_e,torch.zeros_like(test_c))):
                values[label][test,j]=predict(net,base_t,ee,cc,scale,fallback)
            # Standardization maps the raw coordinate-wise training mean to zero.
            for h,donor in enumerate(perm):
                values["eeg_shuffle"][test,j,h]=predict(net,base_t,e[donor],test_c,scale,fallback)
                values["clinical_shuffle"][test,j,h]=predict(net,base_t,test_e,c[donor],scale,fallback)
            for method in MODES:
                p=validation(ch,fold,method,seed)
                check=prior.read(p/"integrity.json")
                for n,digest in check.items(): assert sha256(p/n)==digest
                hashes[str(p.relative_to(OUT))]=check
                ab=model(ch,method)
                f=restore(ab,p/"checkpoint.pt",scale)
                values[method][test,j]=predict(ab,base_t,test_e,test_c,scale,f)
                params[method].add(prior.read(p/"validation.json")["params"])
                time[method]+=prior.read(p/"time.json")["seconds"]
    assert all(np.isfinite(v).all() for v in (*values.values(),ridge_pred,eeg_variance))
    np.testing.assert_allclose(values[FULL].mean(1),full_saved,atol=5e-6,rtol=1e-7)
    preds={m:v.mean(1) if v.ndim==2 else v.mean((1,2)) for m,v in values.items()}
    preds[CLIN]=anchor
    preds[FULL]=full_saved
    preds[RIDGE]=ridge_pred
    preds["eeg_train_mean"]=preds["eeg_zero"]
    with (stage/f"{ch}ch_oof.csv").open("x",newline="") as file:
        w=csv.writer(file); w.writerow(("subject_uid","cohort","fold","target",*preds))
        w.writerows(zip(uid,groups,folds,y,*preds.values()))
    np.savez_compressed(stage/f"{ch}ch_diagnostics.npz",uid=uid,fold=folds,eeg_variance=eeg_variance,**values)
    masks={"all":np.ones(210,bool),"pd_eeg":groups=="pd_eeg","iowa":groups=="iowa"}
    summary={g:{m:scores(y[mask],p[mask]) for m,p in preds.items()} for g,mask in masks.items()}
    paired=[]
    for group,mask in masks.items():
        for family,pairs in (("main",PAIRS),("perturbation",tuple((m,FULL) for m in PERT))):
            batch=[]
            for a,b in pairs:
                delta=(np.abs(preds[a]-y)-np.abs(preds[b]-y))[mask]
                batch.append(dict(cohort=group,family=family,model=a,reference=b,delta=float(delta.mean()),
                                  ci=bootstrap_mean(delta,draws=10000,seed=7),**wilcoxon(delta)))
            for z,p in zip(batch,holm([z["p"] for z in batch])): z["holm_p"]=float(p)
            paired.extend(batch)
    variance={}
    for m,v in values.items():
        if v.ndim==2:
            seed_mae=np.abs(v-y[:,None]).mean(0)
            variance[m]=dict(seed_mae_mean=float(seed_mae.mean()),seed_mae_sd=float(seed_mae.std(ddof=1)),
                             mean_patient_seed_variance=float(v.var(1).mean()))
        else:
            repeat_mae=np.abs(v.mean(1)-y[:,None]).mean(0)
            variance[m]=dict(shuffle_mae_mean=float(repeat_mae.mean()),
                             shuffle_mae_sd=float(repeat_mae.std(ddof=1)),shuffle_mae=list(map(float,repeat_mae)))
    # Residual-space loss equals final prediction loss for the same anchor.
    residual={m:dict(**scores(y-anchor,preds[m]-anchor),final_mae=summary["all"][m]["mae"],
                     gain=summary["all"][m]["mae"]-summary["all"][CLIN]["mae"])
              for m in (CLIN,RIDGE,"eeg_residual_mlp",FULL)}
    residual[CLIN]["pearson"]=None
    residual[CLIN]["spearman"]=None
    base_error=np.abs(anchor-y)
    subgroups={"clinical_error≥3":base_error>=3,"clinical_error<3":base_error<3,
               **{f"MoCA [{l},{h})":(y>=l)&(y<h) for l,h in zip(BINS[:-1],BINS[1:])},
               "PD-EEG":masks["pd_eeg"],"Iowa":masks["iowa"]}
    subgroup=[]
    for label,mask in subgroups.items():
        if mask.any():
            for m in (FULL,"clinical_residual","eeg_residual","shuffled_train","eeg_residual_mlp",RIDGE):
                err=np.abs(preds[m]-y)
                subgroup.append(dict(group=label,model=m,n=int(mask.sum()),mae=float(err[mask].mean()),
                                     clinical_mae=float(base_error[mask].mean()),delta=float((err-base_error)[mask].mean())))
    var_relation={m:float(np.corrcoef(eeg_variance,np.abs(preds[m]-y))[0,1]) for m in (FULL,"eeg_residual",CLIN)}
    assert len(hashes)==200
    return dict(metrics=summary,paired=paired,stability=variance,residual=residual,
                subgroups=subgroup,variance_error_pearson=var_relation,seconds=time,
                params={m:next(iter(s)) for m,s in params.items()},hashes=hashes)

def evaluate():
    plan=prior.read(OUT/"plan.json")
    for group in ("sources","references","inputs"):
        assert all(sha256(Path(p))==h for p,h in plan[group].items())
    with atomic_directory(OUT/"evaluation") as stage:
        report={f"{ch}ch":channel(ch,stage) for ch in CH}
        save_json(stage/"summary.json",report)
        from report_ablation import build
        build(stage,report)
    print("400 new neural fits, 10 ridge selections, aligned 7ch and 20ch OOF verified",flush=True)
