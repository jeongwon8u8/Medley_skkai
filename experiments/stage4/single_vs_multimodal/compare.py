"""Join audited OOFs, compute patient-paired statistics, publish the reports."""
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from __main__ import OUT, SEEDS, inputs, path, previous, restore, sha256
from evaluation_state import save_json
from oof_stats import bootstrap_mean, holm, wilcoxon
from run_fusions import scores

ROOT=previous.OUT.parent
MODELS=previous.MODES
CLIN="clinical_only"
EEG="eeg_mlp"
CONCAT="concat_residual"
GROUPS=("all","pd_eeg","iowa")


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def write(path, rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("x",newline="") as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def aligned(rows,ref):
    ids=[(d["subject_uid"],d["cohort"],int(d["fold"]),float(d.get("target",d.get("moca")))) for d in rows]
    assert ids==list(zip(*ref[:4]))


def write_predictions(file,ref,columns):
    fields=("subject_uid","cohort","fold","target",*columns)
    write(file,[dict(zip(fields,row)) for row in zip(*ref[:4],*columns.values())])


def load_channel(study,ch,stage,integrity):
    tag=f"{ch}ch"
    ref=previous.references(ch)
    audit=json.loads((OUT/"audit/data_integrity.json").read_text())
    _,y,_,cohort,uid=study
    for a,b in zip((y,cohort,uid),(ref[3],ref[1],ref[0])):
        np.testing.assert_array_equal(a,b)
    analytical=previous.OUT/"evaluation"
    fused=read(analytical/f"predictions/ensemble_10seed/{tag}.csv")
    anchored=read(previous.OLD/f"oof/{tag}_predictions.csv")
    unified=ROOT/"unified_fusion_210"
    ridge=read(unified/f"fusion_cv/model_oof_test/{tag}_concat_ridge.csv")
    for table in (fused,anchored,ridge):
        aligned(table,ref)
    seeds={}
    meta={}
    for m in MODELS:
        rows=read(analytical/f"predictions/individual_seed_oof/{tag}/{m}.csv")
        aligned(rows,ref)
        seeds[m]=np.array([[float(r[f"seed{s}"]) for s in SEEDS] for r in rows])
        np.testing.assert_allclose(seeds[m].mean(1),[float(r[m]) for r in fused],atol=1e-10,rtol=0)
    eeg=np.full((210,10),np.nan)
    clinical=np.full_like(eeg,np.nan)
    outcomes=[]
    clinical_vals=[]
    for fold in range(1,6):
        x,y,split,center,scale=inputs(study,ch,fold)
        test=split[2]
        assert tuple(map(len,split))==(134,34,42)
        np.testing.assert_array_equal(np.sort(test),np.flatnonzero(ref[2]==fold))
        assert np.isnan(eeg[test]).all()
        token=previous.OLD/f"clinical_fold{fold}/tokens.npz"
        assert sha256(token)==audit["input_and_source_hashes"][str(token)]
        with np.load(token,allow_pickle=False) as f:
            np.testing.assert_array_equal(f["uid"],uid)
            clinical[test]=f["prediction"][test]
        clinical_vals.append(previous.read(unified/f"clinical_mlp/fold{fold}/summary.json"))
        for i,seed in enumerate(SEEDS):
            current=path(ch,fold,seed)
            integrity[str(current)]=previous.validated(current)
            eeg[test,i]=restore(ch,current/"checkpoint.pt",x[test],center,scale)
            outcomes.append(previous.read(current/"validation.json"))
    seeds[EEG]=eeg
    seeds[CLIN]=clinical
    assert all(v.shape==(210,10) and np.isfinite(v).all() for v in seeds.values())
    np.testing.assert_allclose(clinical.mean(1),ref[5],atol=4e-6,rtol=0)
    preds={m:v.mean(1) for m,v in seeds.items()}
    preds["eeg_ridge"]=np.array([float(r["eeg_only"]) for r in anchored])
    preds["concat_ridge"]=np.array([float(r["prediction"]) for r in ridge])
    assert all(v.shape==(210,) and np.isfinite(v).all() for v in preds.values())
    prior=previous.read(analytical/"statistics/metrics.json")[tag]
    meta.update({m:dict(params=prior[m]["params"],validation_mae=prior[m]["val_mae_10"],
                        time_seconds=None) for m in MODELS})
    meta[EEG]=dict(params=outcomes[0]["params"],validation_mae=float(np.mean([r["validation_mae"] for r in outcomes])),
                   time_seconds=sum(r["seconds"] for r in outcomes))
    meta[CLIN]=dict(params=225,validation_mae=float(np.mean([r["ensemble_validation_mae"] for r in clinical_vals])),
                    time_seconds=sum(r["elapsed_seconds"] for r in clinical_vals))
    meta["eeg_ridge"]=dict(params=ch*128+1,validation_mae=float(np.mean([previous.read(
      previous.OLD/f"validation/{tag}/fold{k}/eeg_only/validation.json")["validation_mae"] for k in range(1,6)])),time_seconds=None)
    legacy=read(unified/"model_metrics.csv")
    val=next(float(r["validation_mae_all"]) for r in legacy
             if r["channel"]==tag and r["model"]=="concat_ridge" and r["cohort"]=="all")
    meta["concat_ridge"]=dict(params=ch*128+81,validation_mae=val,time_seconds=None)
    for m,v in preds.items():
        group="clinical_only" if m==CLIN else "eeg_only" if m in (EEG,"eeg_ridge") else "multimodal"
        if m==CLIN and ch==20:
            continue
        columns={"prediction":v}
        if m in seeds:
            columns.update({f"seed{s}":seeds[m][:,i] for i,s in enumerate(SEEDS)})
            columns["seed_variance"]=seeds[m].var(1)
        write_predictions(stage/f"predictions/{group}/{'common' if m==CLIN else tag}_{m}.csv",ref,columns)
    return ref,preds,seeds,meta


def comparisons(results):
    families={}
    for ch in (7,20):
        for m in (CONCAT,EEG):
            families.setdefault("primary",[]).append((ch,m,ch,CLIN))
        for m in MODELS:
            families.setdefault("exploratory_modality",[]).append((ch,m,ch,EEG))
            if m!=CONCAT:
                families["exploratory_modality"].append((ch,m,ch,CLIN))
                families.setdefault("architecture",[]).append((ch,m,ch,CONCAT))
        for m,base in ((EEG,"eeg_ridge"),(CONCAT,"concat_ridge"),("concat_ridge",CLIN),("eeg_ridge",CLIN)):
            families.setdefault("linear",[]).append((ch,m,ch,base))
    for m in (*MODELS,EEG,"eeg_ridge","concat_ridge"):
        families.setdefault("channel",[]).append((7,m,20,m))
    out=[]
    for group in GROUPS:
        ref=results[7][0]
        mask=np.ones(210,bool) if group=="all" else ref[1]==group
        for family,pairs in families.items():
            rows=[]
            for a,m,b,n in pairs:
                y=ref[3][mask]
                delta=np.abs(results[a][1][m][mask]-y)-np.abs(results[b][1][n][mask]-y)
                low,high=bootstrap_mean(delta,draws=10000,seed=7)
                rows.append(dict(family=family,cohort=group,channel=a,model=m,reference_channel=b,
                    reference=n,n=int(mask.sum()),delta_mae=float(delta.mean()),ci_low=low,ci_high=high,
                    **wilcoxon(delta)))
            for row,p in zip(rows,holm([x["p"] for x in rows])):
                row["holm_p"]=float(p)
            out.extend(rows)
    return out


def evaluate(study):
    integrity={}
    dest=OUT/"evaluation"
    assert not dest.exists()
    with tempfile.TemporaryDirectory(dir=OUT,prefix=".evaluation-") as temporary:
        stage=Path(temporary)/"evaluation"
        stage.mkdir(mode=0o700)
        results={ch:load_channel(study,ch,stage,integrity) for ch in (7,20)}
        assert len(integrity)==100
        for a,b in zip(results[7][0][:4],results[20][0][:4]):
            np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(results[7][1][CLIN],results[20][1][CLIN])
        metrics=[]; variances=[]
        for ch,(ref,preds,seeds,meta) in results.items():
            for group in GROUPS:
                mask=np.ones(210,bool) if group=="all" else ref[1]==group
                target=ref[3][mask]
                for m,p in preds.items():
                    if ch==20 and m==CLIN: continue
                    category="Clinical" if m==CLIN else "EEG" if m in (EEG,"eeg_ridge") else "Multimodal"
                    row=dict(modality=category,model=m,channel="common" if m==CLIN else ch,cohort=group,
                             **scores(target,p[mask]),**meta[m])
                    if m in seeds:
                        vals=seeds[m][mask]
                        absolute=np.abs(vals-target[:,None]).mean(0)
                        var=vals.var(1); err=np.abs(p[mask]-target)
                        cor=float(np.corrcoef(var,err)[0,1]) if var.std() and err.std() else None
                        variances.append(dict(channel=row["channel"],model=m,cohort=group,
                            mean_patient_variance=float(var.mean()),variance_absolute_error_pearson=cor,
                            seed_mae_mean=float(absolute.mean()),seed_mae_sd=float(absolute.std(ddof=1)),
                            seed_mae={str(seed):float(value) for seed,value in zip(SEEDS,absolute)}))
                    metrics.append(row)
        stats=comparisons(results)
        stats_dir=stage/"statistics"
        write(stats_dir/"overall_metrics.csv",[r for r in metrics if r["cohort"]=="all"])
        write(stats_dir/"cohort_metrics.csv",[r for r in metrics if r["cohort"]!="all"])
        write(stats_dir/"paired_comparisons.csv",stats)
        keys=("family","cohort","channel","model","reference_channel","reference","delta_mae","ci_low","ci_high")
        write(stats_dir/"bootstrap_ci.csv",[{k:r[k] for k in keys} for r in stats])
        write(stats_dir/"seed_variance.csv",variances)
        save_json(stats_dir/"statistical_report.json",dict(metrics=metrics,variances=variances,paired=stats,
           draws=10000,method="patient paired percentile bootstrap and exact signed rank",
           holm_scope="family across both channels within each cohort"))
        save_json(stage/"integrity.json",dict(eeg_checkpoints=integrity,evaluator_sha256=sha256(Path(__file__)),
                  fit_manifest_sha256=sha256(OUT/"eeg_only/mlp_10seed/manifest.json")))
        from docs import build
        build(stage,metrics,variances,stats)
        stage.rename(dest)
    for name in ("predictions","statistics","reports"):
        (OUT/name).symlink_to(Path("evaluation")/name,target_is_directory=True)
    print("Validated 100 EEG MLP units, integrated OOF, published statistics and six reports",flush=True)
