"""Build the shared patient manifest from raw metadata and the final EDA QC."""
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(os.environ['PD_DATASET_ROOT']).resolve()
EDA = Path(os.environ['PD_EDA_OUTPUT']).resolve()

from dataset_eda import table, source_data, record_rows, number, moca, stats

ROOT = Path(os.environ['PD_RAW_ROOT']).resolve()
COHORTS = {'PD-EEG':('pd_eeg','ds007526'), 'Iowa':('iowa','ds004584')}
COMMON = 'Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 C4 T8 P7 P3 P4 P8 O1 O2 CP1 CP2 P6'.split()
STANDARD = COMMON[:-3]
LEAPD = 'P8 CP1 CP2 P6 O2 P4 F4'.split()

def write(path,rows):
    with (OUT/path).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)

def unique(rows, *keys):
    result={tuple(r[k] for k in keys):r for r in rows}
    if len(result)!=len(rows):
        raise ValueError(f'Duplicate rows for {keys}')
    return result

def main():
    qc=unique(table(EDA/'tables/final_main_recordings_private.csv'),'dataset','subject_id','file')
    old=unique(table(EDA/'tables/final_main_subjects_private.csv'),'dataset','subject_id')
    channel_audit=table(EDA/'tables/final_main_channels.csv')
    if {r['channel'] for r in channel_audit if r['common_direct']=='True'}!=set(COMMON):
        raise ValueError('Core channel list differs from final EDA')
    subjects, recordings, excluded, summaries=[],[],[],[]
    for name,(cohort,folder) in COHORTS.items():
        root=ROOT/folder
        people, _, dup=source_data(name,root)
        if dup:
            raise ValueError(f'Duplicate raw participant IDs in {name}')
        indexed=defaultdict(list)
        raw=list(record_rows(name,root))
        if {r['subject_id'] for r in raw}!=set(people):
            raise ValueError(f'Clinical/EEG ID mismatch in {name}')
        for r in raw:
            sid=r['subject_id']
            if people[sid]['_group']!='PD':
                continue
            uid=f'{cohort}__{sid}'
            is_rest=r['task']=='rest'
            audited=qc.get((name,sid,r['file']))
            if is_rest and (not audited or audited['labels'].split()!=r['labels'] or
                            number(audited['hz'])!=r['hz'] or number(audited['duration_s'])!=r['duration']):
                raise ValueError(f'Stale/missing recording QC for {uid}')
            path=root/r['file']
            if not path.is_file() or not r['valid']:
                raise ValueError(f'Invalid raw header/path for {uid}')
            usable=set(audited['usable_targets'].split()) if audited else set(r['exact'])
            mapping={c:r['labels'].index(r['exact'][c]) for c in COMMON if c in usable and c in r['exact']}
            src_session=r['session']
            row=dict(recording_uid=f"{uid}__{path.stem}",subject_uid=uid,cohort=cohort,source_subject_id=sid,
                     session_id=src_session if src_session.startswith('ses-') else 'Unknown',
                     task=r['task'],eeg_path=str(path.resolve()),dataset_root_key=folder,
                     eeg_relative_path=Path(r['file']).as_posix(),file_format='EEGLAB SET',
                     signal_storage=r['storage'],sampling_rate=r['hz'],duration_seconds=r['duration'],
                     n_channels=int(r['channels']),channel_names=json.dumps(r['labels']),resting_state=is_rest,
                     eye_condition='EO' if is_rest else 'Unknown',
                     eye_condition_evidence='Cohort rest protocol' if is_rest else 'Unknown',
                     medication_status='Unknown',medication_protocol='ON per cohort study',
                     reference=r['reference'],signal_unit=r['units'],power_line_hz=r['line'],
                     load_success=audited['loaded'] if audited else 'Unverified',
                     qc_pass=audited['qc_pass'] if audited else 'Unverified',
                     common_20_available=len(mapping)==len(COMMON),
                     channel_availability_basis='Signal QC and header' if audited else 'Header only',
                     channel_index_mapping=json.dumps(mapping),
                     flat_channels=audited['flat'] if audited else 'Unverified')
            indexed[sid].append(row)
        for sid, person in sorted(people.items()):
            if person['_group']!='PD':
                continue
            uid=f'{cohort}__{sid}'
            score=moca(person['_moca'])
            age=number(person['_age'])
            sex=person['_sex']
            prior=old[(name,sid)]
            if (prior['group']!='PD' or score!=number(prior['moca_score']) or
                    age!=number(prior['age']) or sex!=prior['sex']):
                raise ValueError(f'Raw clinical values differ from EDA for {uid}')
            rs=[r for r in indexed[sid] if r['resting_state']]
            valid=[r for r in rs if r['load_success']=='True' and r['qc_pass']=='True']
            if bool(valid)!=(prior['rest_qc_pass']=='True') or len(rs)!=int(prior['rest_candidates']):
                raise ValueError(f'Subject QC differs from recording QC for {uid}')
            def has(group):
                return any(set(group)<=json.loads(r['channel_index_mapping']).keys() for r in valid)
            reasons=[]
            if score is None: reasons.append('Missing or invalid MoCA')
            if age is None or sex not in ('F','M'): reasons.append('Incomplete age or sex')
            if not valid: reasons.append('No resting recording passed existing basic QC')
            elif not has(COMMON): reasons.append('COMMON_20 unavailable in QC-passed rest')
            base=dict(subject_uid=uid,source_subject_id=sid,cohort=cohort,diagnosis='PD',age=age,
                      sex=sex,moca_total=score,n_resting_recordings=len(rs),
                      eeg_available=any(r['load_success']=='True' for r in rs),qc_pass=bool(valid),
                      common_20_available=has(COMMON),common_17_available=has(STANDARD),leapd_7_available=has(LEAPD),
                      eligibility_status='Excluded' if reasons else 'Candidate',
                      eligibility_reason='; '.join(reasons) if reasons else 'Meets Step 2 criteria; preprocessing pending')
            if reasons:
                excluded.append(dict(**base,flat_channels='; '.join(r['flat_channels'] for r in rs),
                    flat_channel_roles='VREF reference auxiliary; F7/P9/FC1/O2 scalp EEG' if not valid and name=='PD-EEG' else 'N/A'))
            else:
                subjects.append(base)
                recordings.extend(indexed[sid])
        included=[s for s in subjects if s['cohort']==cohort]
        summaries.append(dict(cohort=cohort,manifest_subjects=len(included),valid_clinical=len(included),
                              valid_moca=len(included),rest_eeg_available=len(included),
                              common_20=len(included),conditional_or_excluded=sum(r['cohort']==cohort for r in excluded),
                              excluded_flat_scalp=sum(r['cohort']==cohort and not r['qc_pass'] for r in excluded),
                              recordings=sum(r['cohort']==cohort for r in recordings)))
    write('manifests/subject_manifest.csv',subjects)
    write('manifests/eeg_recording_manifest.csv',recordings)
    write('manifests/excluded_subjects_private.csv',excluded)
    write('clinical/clinical_features.csv',[{k:r[k] for k in ('subject_uid','age','sex')} for r in subjects])
    write('labels/targets.csv',[{k:r[k] for k in ('subject_uid','moca_total')} for r in subjects])
    write('reports/cohort_summary.csv',summaries)
    bucket=defaultdict(list)
    fields=('cohort','task','eye_condition','medication_status','medication_protocol','sampling_rate','reference','signal_unit')
    for r in recordings:
        bucket[tuple(r[k] for k in fields)].append(r)
    write('reports/recording_condition_summary.csv',[dict(zip(fields,k),recordings=len(rs),
          subjects=len({r['subject_uid'] for r in rs}),**{f'duration_{a}_s':b for a,b in stats([r['duration_seconds'] for r in rs]).items()})
          for k,rs in sorted(bucket.items())])
    config=dict(common_20=COMMON,common_17=STANDARD,leapd_7=LEAPD,canonical_channel_order=COMMON,
        excluded_channels=['Cz','Pz','PO7'],exclusion_reasons=dict(Cz='No independent PD-EEG Cz',Pz='Iowa online reference',PO7='Missing in PD-EEG'),
        channel_index_base=0,dataset_root_folders={c:f for c,f in COHORTS.values()})
    (OUT/'config/channel_config.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
    print(summaries)

if __name__=='__main__':
    main()
