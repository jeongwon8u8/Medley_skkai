"""Run from anywhere with original OOF CSV, ds007526 TSV, ds004584 TSV and output directory."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from run import UID, C0, MOTOR, C1, add_raw, predict

os.environ.setdefault("PD_DATASET_ROOT", ".")
from generate_cv_splits import generate, validate

def main(original, pd_tsv, iowa_tsv, out):
    torch.set_num_threads(1)
    old = pd.read_csv(original)
    base = old.query("experiment == 'C0_all' and model == 'mean' and seed == 7").set_index(UID, verify_integrity=True)
    data = base[['cohort','moca']].rename(columns={'moca':'moca_total'}).copy()
    for cohort, path, age, sex in [('pd_eeg',pd_tsv,'age','sex'),('iowa',iowa_tsv,'AGE','GENDER')]:
        raw = pd.read_csv(path,sep='\t',encoding='utf-8-sig').set_index('participant_id')
        raw.index = cohort+'__'+raw.index
        ids = data.index[data.cohort == cohort]
        data.loc[ids,'age'] = raw.loc[ids,age]
        data.loc[ids,'sex'] = raw.loc[ids,sex].map({'F':0.,'M':1.})
        add_raw(data,path,cohort)
    assert len(data)==210 and data[C0].notna().all().all()
    options = json.loads(Path(__file__).with_name('split_config.json').read_text())
    subjects = data.to_dict('index')
    folds = generate(subjects, options)
    validate(folds, subjects)
    results = []
    for fold in folds:
        k = fold['fold_id']
        assert set(fold['test']) == set(base.index[base.fold==k])
        for exp, cohort, features, models in [
            ('C0_all',None,C0,['gate']),
            ('iowa_motor_matched_C0','iowa',C0,['gate']),
            ('iowa_motor','iowa',MOTOR,['gate','domain']),
            ('pd_eeg_motor_matched_C0','pd_eeg',C0,['gate']),
            ('pd_eeg_motor','pd_eeg',MOTOR,['gate','domain']),
            ('pd_C1','pd_eeg',C1,['gate','domain'])]:
            eligible = data if cohort is None else data[data.cohort==cohort].dropna(subset=MOTOR)
            groups = [eligible.loc[[u for u in fold[s] if u in eligible.index]] for s in ['train','val','test']]
            tr,va,te = groups
            mean,sd = tr[features].mean(), tr[features].std(ddof=0).replace(0,1.)
            mean['sex'],sd['sex']=0.,1.
            x = [torch.tensor(((g[features]-mean)/sd).to_numpy(),dtype=torch.float32) for g in groups]
            y = [torch.tensor(g.moca_total.to_numpy(),dtype=torch.float32) for g in [tr,va]]
            reference = old[(old.experiment==exp)&(old.fold==k)]
            # Check train targets, test IDs and the validation-selected MLP checkpoint.
            for seed,model in [(7,'mean'),(7,'mlp')]+[(s,m) for s in [7,17,27] for m in models]:
                pred = predict(model,x,y,seed,SimpleNamespace(epochs=200))
                same = reference[(reference.seed==seed)&(reference.model==model)].set_index(UID)
                if len(same):
                    assert set(same.index)==set(te.index)
                    np.testing.assert_allclose(pred,same.loc[te.index,'prediction'],atol=1e-5,rtol=0)
                else:
                    results.append(pd.DataFrame(dict(experiment=exp,fold=k,seed=seed,model=model,subject_uid=te.index,
                        moca=te.moca_total.to_numpy(),prediction=pred)))
        print('Verified and completed fold',k,flush=True)
    oof=pd.concat(results,ignore_index=True)
    assert not oof.duplicated(['experiment','model','seed',UID]).any()
    oof['absolute_error']=(oof.prediction-oof.moca).abs()
    out.mkdir(parents=True,exist_ok=True)
    oof.to_csv(out/'oof.csv',index=False)
    g=['experiment','model','seed']
    scores=oof.groupby(g).absolute_error.mean()
    scores.to_csv(out/'seed_mae.csv')
    oof.groupby(g+['fold']).absolute_error.mean().to_csv(out/'fold_mae.csv')
    print(scores.groupby(level=[0,1]).mean().to_string())

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['original','pd_tsv','iowa_tsv','out']:
        parser.add_argument(name,type=Path)
    main(**vars(parser.parse_args()))
