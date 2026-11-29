"""Final read-only PD-EEG and Iowa EDA. No patient assignment."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from dataset_eda import (ROOT, TARGET, record_rows, source_data, eligible, moca,
                         stats, csv_out, inventory, longitudinal, recording_aggregates,
                         channel_matrix, coordinate_candidates, obj)

LEAPD = 'P8 PO7 CP1 CP2 P6 O2 P4 F4'.split()
GROUPS = {'standard19':TARGET[:19], 'additional4':TARGET[19:], 'leapd8':LEAPD, 'target23':TARGET}

def quality(path, labels):
    document = loadmat(path, simplify_cells=True)
    eeg = document.get('EEG', document)
    n, points, trials = (int(eeg[k]) for k in ('nbchan','pnts','trials'))
    data = eeg['data']
    if isinstance(data, str):
        companion = path.with_name(Path(data.replace(chr(92),'/')).name)
        samples = np.memmap(companion,mode='r',dtype='<f4',shape=(points*trials,n))
    else:
        if data.shape[0]!=n:
            raise ValueError('Embedded channel dimension mismatch')
        samples = data.reshape(n,-1,order='F').T
    if samples.shape != (points*trials,n):
        raise ValueError('Array shape mismatch')
    lo,hi = np.full(n,np.inf),np.full(n,-np.inf)
    nan,inf = np.zeros(n,dtype=np.int64),np.zeros(n,dtype=np.int64)
    for start in range(0,len(samples),32768):
        x=samples[start:start+32768]
        nan+=np.isnan(x).sum(axis=0)
        inf+=np.isinf(x).sum(axis=0)
        lo=np.minimum(lo,np.min(x,axis=0,where=np.isfinite(x),initial=np.inf))
        hi=np.maximum(hi,np.max(x,axis=0,where=np.isfinite(x),initial=-np.inf))
    return dict(samples=len(samples),sample_shape=f'{n} x {len(samples)}',nan=int(nan.sum()),inf=int(inf.sum()),
                flat=[label for label,low,high in zip(labels,lo,hi) if low==high],
                nonfinite=[label for label,x in zip(labels,nan+inf) if x])

def run():
    summary, recordings, patients, clinical, timing, conditions = [],[],[],[],[],[]
    source_records=[]
    for dataset,folder in [('PD-EEG','ds007526'),('Iowa','ds004584')]:
        root=ROOT/folder
        people,sources,duplicates=source_data(dataset,root)
        source=list(record_rows(dataset,root))
        source_records.extend(source)
        byid=defaultdict(list)
        for r in source:
            byid[r['subject_id']].append(r)
        ids=set(people)
        pd={k for k,v in people.items() if v['_group']=='PD'}
        target={k for k in pd if moca(people[k]['_moca']) is not None}
        clinical.extend(inventory(dataset,people,sources,target))
        conditions.extend(recording_aggregates(source))
        if dataset=='PD-EEG':
            timing.append(longitudinal(sources,people))
        else:
            timing.append(dict(dataset=dataset,timing_note='Individual MoCA-to-EEG interval unavailable locally; linked study preprint reports within one hour'))
        signal_byid=defaultdict(list)
        for r in source:
            if r['task']!='rest':
                continue
            q = dict(samples='',sample_shape='',nan='',inf='',flat=[],nonfinite=[])
            failure=r['error']
            if r['valid']:
                try:
                    q=quality(root/r['file'],r['labels'])
                except (OSError,ValueError,TypeError,KeyError) as error:
                    failure=type(error).__name__
            usable={k for k,v in r['exact'].items() if v not in q['flat']+q['nonfinite']} if not failure else set()
            flat_scalp=[c for c in q['flat'] if c.upper()!='VREF' and not c.upper().startswith('EOG')]
            passed=bool(q['samples']) and not(q['nan'] or q['inf'] or flat_scalp)
            row=dict(dataset=dataset,subject_id=r['subject_id'],file=r['file'],loaded=bool(q['samples']),
                     qc_pass=passed,error=failure,hz=r['hz'],duration_s=r['duration'],
                     labels=' '.join(r['labels']),usable_targets=' '.join(c for c in TARGET if c in usable),**q)
            for name,group in GROUPS.items():
                row[name]=set(group)<=usable
                row[name+'_missing']=' '.join(c for c in group if c not in usable)
            signal_byid[r['subject_id']].append(row)
            recordings.append(row)
        local=[]
        for item in eligible(dataset,people,byid):
            sid=item['subject_id']
            rs=signal_byid[sid]
            item.update(rest_loaded=sum(r['loaded'] for r in rs),rest_qc_pass=any(r['qc_pass'] for r in rs),
                        recorded_session_labels=len({r['session'] for r in byid[sid]}),
                        **{f'qc_{k}':any(r['qc_pass'] and r[k] for r in rs) for k in GROUPS})
            local.append(item)
        patients.extend(local)
        chosen=[s for s in local if s['subject_id'] in target]
        ready=[s for s in chosen if s['rest_qc_pass'] and s['clinical_age_sex']]
        keys=['subject_id' if dataset=='PD-EEG' else 'ID']
        original=Counter(r[keys[0]] for r in people.values() if r.get(keys[0],'').lower() not in ('','n/a','nan'))
        summaries=dict(dataset=dataset,total=len(people),pd=len(pd),hc=sum(p['_group']=='HC' for p in people.values()),
                duplicate_participant_ids=duplicates,duplicate_original_id_values=sum(n>1 for n in original.values()),
                metadata_missing_recording=len(ids-set(byid)),unmatched_recording_ids=len(set(byid)-ids),
                pd_rest=sum(any(r['task']=='rest' for r in byid[k]) for k in pd),
                pd_valid_moca=len(target),pd_moca_missing=sum(str(people[k]['_moca']).lower() in ('','n/a','nan','na') for k in pd),
                pd_moca_rest=sum(bool(s['rest_candidates']) for s in chosen),
                rest_load_all=sum(r['loaded'] for rs in signal_byid.values() for r in rs),
                rest_qc_all=sum(r['qc_pass'] for rs in signal_byid.values() for r in rs),
                scorable_age_sex=sum(s['clinical_age_sex'] for s in chosen),moca_rest_qc_age_sex=len(ready),
                pd_recording_count_distribution=str(dict(sorted(Counter(len(byid[k]) for k in pd).items()))),
                pd_session_count_distribution=str(dict(sorted(Counter(len({r['session'] for r in byid[k]}) for k in pd).items()))),
                **{k:sum(s[f'qc_{k}'] for s in ready) for k in GROUPS},
                **stats([s['moca_score'] for s in chosen]))
        summary.append(summaries)
    valid_ids={(s['dataset'],s['subject_id']) for s in patients if s['group']=='PD' and
               s['moca_status']=='valid' and s['clinical_age_sex'] and s['rest_qc_pass']}
    pool=[r for r in recordings if r['qc_pass'] and (r['dataset'],r['subject_id']) in valid_ids]
    intersection=set(TARGET).intersection(*(set(r['usable_targets'].split()) for r in pool)) if pool else set()
    channels=[]
    for channel in TARGET:
        row=dict(channel=channel,common_direct=channel in intersection)
        for d in ('PD-EEG','Iowa'):
            src=[r for r in pool if r['dataset']==d]
            row[d+'_direct']=sum(channel in r['usable_targets'].split() for r in src)
            row[d+'_denominator']=len(src)
        channels.append(row)
    for name, rows in [('summary',summary),('recordings_private',recordings),('subjects_private',patients),
                       ('clinical_inventory',clinical),('timing',timing),('recording_conditions',conditions),('channels',channels)]:
        csv_out('final_main_'+name,rows)
    for d in summary:
        print(d)
    for d in ('PD-EEG','Iowa'):
        print(d,Counter((tuple(r['flat']),r['nan'],r['inf']) for r in recordings if r['dataset']==d))
    print('Common direct:',len(intersection),' '.join(c for c in TARGET if c in intersection))
    return summary

if __name__=='__main__':
    run()
