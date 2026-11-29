import os
"""Verify finalized EEG linkage and classify subjects using Step 3-3 dispositions."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(os.environ['PD_DATASET_ROOT']).resolve()

def read(path,key='subject_uid'):
    with (ROOT/path).open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    result={r[key]:r for r in rows}
    if len(result)!=len(rows):
        raise ValueError(f'Duplicate key in {path}')
    return result

def write(path,rows,fields=None):
    with (ROOT/path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def bin_for(moca):
    return 'low' if moca<22 else 'intermediate' if moca<26 else 'high'

def main():
    integrity=json.loads((ROOT/'reports/dataset_integrity_report.json').read_text())
    assert integrity['independent_reload']=={'status':'PASS','verified_files':210,'matched_subjects':210}
    policy=ROOT/'config/preprocessing_config_step3_3.json'
    assert digest(policy)==integrity['applied_config_sha256']
    applied=json.loads(policy.read_text())
    subjects=read('manifests/subject_manifest.csv')
    eeg=read('manifests/preprocessed_eeg_manifest.csv')
    dispositions=read('manifests/preprocessing_eligibility.csv')
    clinical=read('clinical/clinical_features.csv')
    targets=read('labels/targets.csv')
    raw=read('manifests/eeg_recording_manifest.csv','recording_uid')
    excluded=read('manifests/excluded_subjects_private.csv')
    assert all(set(x)==set(subjects) for x in (eeg,dispositions,clinical,targets))
    assert not set(subjects)&set(excluded)
    assert len(subjects)==210
    decision=json.loads((ROOT/'config/eligibility_decision.json').read_text(encoding='utf-8-sig'))
    assert decision['iowa_unit_status']=='Convention-supported' and decision['iowa_nominal_microvolts_accepted'] is True
    final,other=[],[]
    for uid,s in sorted(subjects.items()):
        e,d,c,t=(a[uid] for a in (eeg,dispositions,clinical,targets))
        r=raw[e['recording_uid']]
        cohort=s['cohort']
        assert cohort in ('pd_eeg','iowa') and s['diagnosis']=='PD'
        assert r['subject_uid']==uid and r['cohort']==e['cohort']==d['cohort']==cohort
        assert r['resting_state']==r['qc_pass']==r['common_20_available']=='True' and r['eye_condition']=='EO'
        assert e['source_relative_path']==r['eeg_relative_path']
        assert set(c)=={'subject_uid','age','sex'} and set(t)=={'subject_uid','moca_total'}
        assert math.isfinite(float(c['age'])) and c['sex'] in ('F','M')
        assert 0<=float(t['moca_total'])<=30 and float(t['moca_total']).is_integer()
        assert (s['age'],s['sex'],s['moca_total'])==(c['age'],c['sex'],t['moca_total'])
        assert e['preprocessing_version']==applied['version'] and e['channel_config']=='COMMON_20'
        assert e['qc_pass']=='True' and e['preprocessing_status']=='Success'
        samples=int(e['n_valid_windows'])
        assert samples>0 and json.loads(e['array_shape'])==[samples,20,1000] and int(e['sampling_rate'])==200
        path=ROOT/e['processed_eeg_path']
        assert path.is_file() and digest(path)==e['checksum']
        state=d['status']
        assert state in ('Eligible','Conditional')
        if cohort=='iowa':
            assert state=='Conditional' and applied['unit']['iowa']=='uV'
            state='Eligible'
        row={k:s[k] for k in ('subject_uid','source_subject_id','cohort','diagnosis','age','sex','moca_total')}
        row.update({k:e[k] for k in ('recording_uid','processed_eeg_path','n_valid_windows','n_channels','sampling_rate','channel_config','preprocessing_version')})
        row['eligibility_status']=state
        if state=='Eligible':
            final.append(row)
        else:
            other.append(dict(**row,reason=d['reason']))
    write('manifests/final_subject_manifest.csv',final)
    write('manifests/final_excluded_subjects_private.csv',other,[*final[0], 'reason'])
    write('clinical/final_clinical_features.csv',[clinical[r['subject_uid']] for r in final])
    write('labels/final_targets.csv',[targets[r['subject_uid']] for r in final])
    metrics=[]
    for label in ('pd_eeg','iowa','total'):
        initial=[r for r in subjects.values() if r['cohort']==label or label=='total']
        selected=[r for r in final if r['cohort']==label or label=='total']
        bins=Counter(bin_for(float(r['moca_total'])) for r in initial)
        item=dict(cohort=label,initial=len(initial),preprocessing_success=len(initial),post_qc_pass=len(initial),
                  common_20_valid=len(initial),clinical_valid=len(initial),moca_valid=len(initial),
                  eligible=len(selected),conditional=len(initial)-len(selected),ineligible=0,
                  candidate_low=bins['low'],candidate_intermediate=bins['intermediate'],candidate_high=bins['high'],
                  female=sum(r['sex']=='F' for r in selected),male=sum(r['sex']=='M' for r in selected))
        for name, values in {
            'moca':[float(r['moca_total']) for r in selected],
            'age':[float(r['age']) for r in selected],
            'windows':[int(r['n_valid_windows']) for r in selected],
            'duration_s':[float(eeg[r['subject_uid']]['raw_duration_seconds']) for r in selected],
        }.items():
            for k,f in [('min',min),('max',max),('mean',mean),('median',median),('sd',stdev)]:
                item[f'{name}_{k}']=round(f(values),4) if len(values)>1 else ''
        metrics.append(item)
    write('reports/final_cohort_summary.csv',metrics)
    write('reports/final_moca_score_counts.csv',[dict(score=v,eligible_count=sum(int(r['moca_total'])==v for r in final)) for v in range(31)])
    print('Data eligible:',len(final),'conditional or ineligible:',len(other))
if __name__=='__main__':main()
