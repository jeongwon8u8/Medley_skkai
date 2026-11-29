"""Validate the generated files without modifying manifest rows."""
import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(os.environ['PD_DATASET_ROOT']).resolve()
RAW = Path(os.environ['PD_RAW_ROOT']).resolve()

def read(path):
    with (ROOT/path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def validate():
    checks={}
    def check(name,condition):
        checks[name]='PASS' if condition else 'FAIL'

    s=read('manifests/subject_manifest.csv')
    r=read('manifests/eeg_recording_manifest.csv')
    e=read('manifests/excluded_subjects_private.csv')
    x=read('clinical/clinical_features.csv')
    y=read('labels/targets.csv')
    cfg=json.loads((ROOT/'config/channel_config.json').read_text(encoding='utf-8'))
    common=cfg['canonical_channel_order']
    ids={row['subject_uid']:row for row in s}
    check('unique_subjects',len(ids)==len(s))
    check('cohort_counts',Counter(row['cohort'] for row in s)=={'pd_eeg':110,'iowa':100})
    check('unique_recordings',len({row['recording_uid'] for row in r})==len(r))
    check('clinical_labels_one_to_one',all(len(z)==len(s) and {row['subject_uid'] for row in z}==set(ids) for z in (x,y)))
    check('clinical_only_age_sex',all(set(row)=={'subject_uid','age','sex'} for row in x))
    check('targets_only_moca',all(set(row)=={'subject_uid','moca_total'} for row in y))
    check('clinical_value_consistency',all(all(ids.get(row['subject_uid'],{}).get(k)==row[k] for k in ('age','sex')) for row in x))
    check('target_value_consistency',all(ids.get(row['subject_uid'],{}).get('moca_total')==row['moca_total'] for row in y))
    check('age_sex_complete',all(row['sex'] in ('F','M') and math.isfinite(float(row['age'])) for row in x))
    check('moca_range',all(0<=float(row['moca_total'])<=30 and float(row['moca_total']).is_integer() for row in y))
    check('recording_N_to_1',{row['subject_uid'] for row in r}==set(ids) and all(
        (row['cohort'],row['source_subject_id'])==tuple(ids.get(row['subject_uid'],{}).get(k) for k in ('cohort','source_subject_id')) for row in r))
    check('raw_paths',all((RAW/row['dataset_root_key']/row['eeg_relative_path']).is_file() and
          Path(row['eeg_path']).resolve()==(RAW/row['dataset_root_key']/row['eeg_relative_path']).resolve() for row in r))
    check('excluded_disjoint',not(set(ids)&{row['subject_uid'] for row in e}))
    check('no_out_of_scope_cohorts',all(row['cohort'] in ('pd_eeg','iowa') for row in s+r+e))
    check('cohort_prefixed_ids',all(row['subject_uid']==row['cohort']+'__'+row['source_subject_id'] for row in s+e))
    check('PD_candidates_only',all(row['diagnosis']=='PD' and row['eligibility_status']=='Candidate' for row in s))
    check('channel_config',common=='Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 C4 T8 P7 P3 P4 P8 O1 O2 CP1 CP2 P6'.split()
          and cfg['common_20']==common and cfg['common_17']==common[:-3]
          and cfg['leapd_7']=='P8 CP1 CP2 P6 O2 P4 F4'.split() and cfg['channel_index_base']==0)
    valid_map=[]
    rests=defaultdict(list)
    for row in r:
        names=json.loads(row['channel_names'])
        mapping=json.loads(row['channel_index_mapping'])
        valid_map.append(len(names)==int(row['n_channels']) and list(mapping)==[c for c in common if c in mapping]
            and all(type(i) is int and 0<=i<len(names) and names[i].casefold()==c.casefold() for c,i in mapping.items())
            and (row['common_20_available']=='True')==(len(mapping)==20))
        if row['resting_state']=='True':
            rests[row['subject_uid']].append(row)
    check('zero_based_channel_mapping',all(valid_map))
    check('eligible_rest_per_subject',all(len(rests[uid])==int(row['n_resting_recordings']) and
          any(all(q[k]=='True' for k in ('load_success','qc_pass','common_20_available')) for q in rests[uid]) for uid,row in ids.items()))
    check('three_flat_exclusions',sum(row['qc_pass']=='False' for row in e)==3)
    return checks

if __name__=='__main__':
    try:
        checks=validate()
    except (OSError,ValueError,KeyError,TypeError) as error:
        checks={'validation_execution':f'FAIL: {type(error).__name__}: {error}'}
    failed=[k for k,v in checks.items() if v!='PASS']
    result=dict(status='FAIL' if failed else 'PASS',checks=checks,failed=failed)
    (ROOT/'reports/manifest_validation_report.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(result['status'],len(checks),'checks',failed)
    raise SystemExit(bool(failed))
