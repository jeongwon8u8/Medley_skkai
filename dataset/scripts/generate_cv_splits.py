"""Generate and verify one canonical nested CV allocation from eligible subjects."""
import hashlib
import json
import platform
from collections import Counter
from statistics import mean,median,stdev

import sklearn
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from finalize_subject_manifest import ROOT, read, write, digest, bin_for

def generate(cohort,options):
    uids=sorted(cohort)
    bybin=[cohort[u]['cohort']+'_'+bin_for(float(cohort[u]['moca_total'])) for u in uids]
    seed=options['outer_seed']
    k=options['outer_folds']
    if min(Counter(bybin).values())<k:
        raise ValueError('Insufficient outer stratum count')
    folds=[]
    for fold,(dev,test) in enumerate(StratifiedKFold(k,shuffle=True,random_state=seed).split(uids,bybin),1):
        dev_strata=[bybin[j] for j in dev]
        counts=Counter(dev_strata)
        val_fraction=options['inner_validation_fraction_of_development']
        if any(n<2 for n in counts.values()):
            raise ValueError(f'Insufficient inner stratum samples in fold {fold}')
        train,val=next(StratifiedShuffleSplit(n_splits=1,test_size=val_fraction,random_state=seed+fold)
                       .split(dev,dev_strata))
        groups={'train':[dev[j] for j in train],'val':[dev[j] for j in val],'test':test}
        result={key:sorted(uids[j] for j in ix) for key,ix in groups.items()}
        for key,ix in groups.items():
            if {bybin[j] for j in ix}!=set(counts):
                raise ValueError(f'Empty stratum in fold {fold} {key}')
        folds.append(dict(fold_id=fold,outer_seed=seed,inner_seed=seed+fold,
                          dataset_version='main_pd_210_v1',**result))
    return folds

def validate(folds,cohort):
    ids=set(cohort)
    covered=Counter()
    assignment_count=0
    for fold in folds:
        train,val,test=(set(fold[k]) for k in ('train','val','test'))
        assert all(len(fold[k])==len(set(fold[k])) for k in ('train','val','test'))
        assert not(train&val or train&test or val&test)
        assert train|val|test==ids
        covered.update(test)
        assignment_count+=len(train)+len(val)+len(test)
    assert len(folds)==5 and covered==dict.fromkeys(ids,1)
    assert assignment_count==len(ids)*5

def main():
    cohort=read('manifests/final_subject_manifest.csv')
    assert len(cohort)==210 and all(r['eligibility_status']=='Eligible' for r in cohort.values())
    token=Counter(r['cohort'] for r in cohort.values())
    assert token=={'pd_eeg':110,'iowa':100}
    options=json.loads((ROOT/'config/split_config.json').read_text(encoding='utf-8-sig'))
    assert options['status']=='authorized'
    for path in ('clinical/final_clinical_features.csv','labels/final_targets.csv','manifests/preprocessed_eeg_manifest.csv'):
        linked=read(path)
        assert set(linked)==set(cohort)
        common=set(next(iter(cohort.values())))&set(next(iter(linked.values())))
        assert all(all(cohort[u][k]==r[k] for k in common) for u,r in linked.items())
        if path.startswith('clinical/'):
            assert set(next(iter(linked.values())))=={'subject_uid','age','sex'}
    folds=generate(cohort,options)
    validate(folds,cohort)
    assert folds==generate(dict(reversed(list(cohort.items()))),options)
    for fold in folds:
        (ROOT/'splits'/f"fold_{fold['fold_id']}.json").write_text(json.dumps(fold,indent=2)+'\n')
    assignments=[]
    summary=[]
    distribution=[]
    for fold in folds:
        for split in ('train','val','test'):
            for u in fold[split]:
                assignments.append(dict(subject_uid=u,cohort=cohort[u]['cohort'],fold_id=fold['fold_id'],split=split))
            rows=[cohort[u] for u in fold[split]]
            counts=Counter(r['cohort'] for r in rows)
            result=dict(fold_id=fold['fold_id'],split=split,n=len(rows),pd_eeg=counts['pd_eeg'],iowa=counts['iowa'])
            summary.append(result)
            for label in ('all','pd_eeg','iowa'):
                selected=[r for r in rows if label=='all' or r['cohort']==label]
                values=dict(**result,scope=label,scope_n=len(selected),female=sum(r['sex']=='F' for r in selected),
                            male=sum(r['sex']=='M' for r in selected))
                bins=Counter(bin_for(float(r['moca_total'])) for r in selected)
                values.update({b:bins[b] for b in ('low','intermediate','high')})
                for name,k in [('moca','moca_total'),('age','age'),('windows','n_valid_windows')]:
                    x=[float(r[k]) for r in selected]
                    values.update({name+'_'+h:round(fn(x),4) for h,fn in
                                  [('mean',mean),('sd',stdev),('median',median),('min',min),('max',max)]})
                    if name=='windows': values['windows_total']=int(sum(x))
                distribution.append(values)
    assert len(assignments)==1050 and len({(r['subject_uid'],r['fold_id']) for r in assignments})==1050
    write('splits/fold_assignments.csv',assignments)
    write('reports/fold_summary.csv',summary)
    write('reports/fold_distribution_statistics.csv',distribution)
    metadata=dict(dataset_version='main_pd_210_v1',split_version='cohort-moca-seed42-v1',
                  plan=options,algorithm='StratifiedKFold then StratifiedShuffleSplit',
                  inner_seeds=[f['inner_seed'] for f in folds],python=platform.python_version(),sklearn=sklearn.__version__,
                  hashes={path:digest(ROOT/path) for path in ('manifests/final_subject_manifest.csv',
                      'config/channel_config.json','config/preprocessing_config_step3_3.json')},
                  scope='One split shared by all model and channel configurations; no actual model training')
    (ROOT/'splits/split_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    report=dict(status='PASS',subjects=210,assignment_rows=1050,
                within_fold_overlap=0,test_coverage='210 subjects exactly once',
                eeg_clinical_targets='PASS',same_subject_windows_inherit_split='PASS via unique subject key',
                canonical_shared_files='PASS; consumer integration not run',stratification='PASS all six strata every partition',
                order_independence='PASS',iowa_unit_status='Convention-supported accepted',
                official_checkpoint='NOT VERIFIED; training gate only')
    (ROOT/'reports/split_validation_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
if __name__=='__main__': main()
