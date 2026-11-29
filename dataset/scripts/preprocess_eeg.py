import os
"""Read-only manifest loader and deterministic COMMON_20 preprocessing."""
import csv
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import mne
import numpy as np
from scipy.signal import resample_poly

ROOT = Path(os.environ['PD_DATASET_ROOT']).resolve()

def config():
    path=ROOT/'config/preprocessing_config.json'
    c=json.loads(path.read_text(encoding='utf-8-sig'))
    lists=json.loads(path.with_name(c['channel_file']).read_text(encoding='utf-8-sig'))
    main=lists['common_20']
    if len(main)!=20 or len(set(main))!=20 or main!=lists['canonical_channel_order'] or set(main)&set(lists['excluded_channels']):
        raise ValueError('Invalid canonical channel list')
    if any(len(lists[k])!=n or len(set(lists[k]))!=n or not set(lists[k])<=set(main)
           for k,n in [('common_17',17),('leapd_7',7)]):
        raise ValueError('Invalid ablation list')
    contract={'recording':'EO rest','missing':'error','reference':'common20_car','hz':200,
              'patch_samples':200,'tail':'drop','format':'npz_float32','output_unit':'uV/100',
              'scale_uv':100,'notch':False,'artifact_reject_uv':None}
    if any(c[k]!=v for k,v in contract.items()):
        raise ValueError('Unsupported preprocessing contract')
    if not (0<c['bandpass'][0]<c['bandpass'][1]<c['hz']/2 and 0<c['stride_seconds']<=c['window_seconds']):
        raise ValueError('Invalid cutoff or window stride')
    if any(not (c[k]*c['hz']).is_integer() if isinstance(c[k]*c['hz'],float) else False
           for k in ('window_seconds','stride_seconds')) or c['window_seconds']*c['hz']%c['patch_samples']:
        raise ValueError('Sample alignment or patch mismatch')
    if any(c['unit'][k] not in ('V','uV',None) for k in ('pd_eeg','iowa')):
        raise ValueError('Unknown stored physical unit convention')
    return c,lists

def rows(name):
    with (ROOT/'manifests'/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def recordings():
    patients=rows('subject_manifest.csv')
    known={p['subject_uid']:p for p in patients}
    if len(known)!=len(patients):
        raise ValueError('Duplicate subject UID')
    selected=[]
    for r in rows('eeg_recording_manifest.csv'):
        if r['cohort'] not in ('pd_eeg','iowa') or r['resting_state']!='True':
            continue
        if r['eye_condition']!='EO' or any(r[k]!='True' for k in ('qc_pass','load_success','common_20_available')):
            continue
        p=known.get(r['subject_uid'])
        if not p or p['cohort']!=r['cohort'] or p['source_subject_id']!=r['source_subject_id'] or p['diagnosis']!='PD':
            raise ValueError('Recording to subject mismatch')
        selected.append(r)
    if set(known)!={r['subject_uid'] for r in selected} or len({r['recording_uid'] for r in selected})!=len(selected):
        raise ValueError('Incomplete eligible recording linkage')
    return selected

def indices(names,mapping,order):
    picks=[mapping.get(k) for k in order]
    if any(type(i) is not int or not 0<=i<len(names) or names[i].casefold()!=k.casefold()
           for k,i in zip(order,picks)) or len(set(picks))!=len(picks):
        raise ValueError('Missing or mismatched canonical channel index')
    return picks

def load_uv(r,c,order):
    unit=c['unit'][r['cohort']]
    if unit is None:
        raise ValueError('Stored physical signal unit is unverified')
    raw=mne.io.read_raw_eeglab(r['eeg_path'],preload=False,verbose='ERROR')
    expected=json.loads(r['channel_names'])
    if raw.ch_names!=expected or raw.info['sfreq']!=float(r['sampling_rate']):
        raise ValueError('Manifest channel order or sampling rate mismatch')
    picks=indices(raw.ch_names,json.loads(r['channel_index_mapping']),order)
    # EEGLAB reader applies 1e-6 to numeric storage values.
    return raw.get_data(picks=picks)*(1e6 if unit=='uV' else 1e12),int(raw.info['sfreq'])

def qc(x):
    if not np.isfinite(x).all() or (np.ptp(x,axis=1)==0).any():
        raise ValueError('Nonfinite or flat canonical signal')

def process(x,fs,c):
    qc(x)
    y=x-x.mean(axis=0,keepdims=True)
    y=mne.filter.filter_data(y,fs,*c['bandpass'],phase='zero',verbose='ERROR')
    ratio=Fraction(c['hz'],fs)
    y=resample_poly(y,ratio.numerator,ratio.denominator,axis=1,padtype='line')
    qc(y)
    length=int(c['window_seconds']*c['hz'])
    stride=int(c['stride_seconds']*c['hz'])
    starts=np.arange(0,y.shape[1]-length+1,stride,dtype=np.int64)
    if not len(starts):
        raise ValueError('No complete window')
    windows=np.stack([y[:,i:i+length] for i in starts])
    flags=np.max(np.abs(windows),axis=(1,2))>c['artifact_flag_uv']
    return y,(windows/c['scale_uv']).astype(np.float32),starts,flags

def ablation(windows,lists,key):
    return windows[:,[lists['common_20'].index(k) for k in lists[key]],:]

def cache_identity(c,r,order,kind='preprocessing',checkpoint=None,fold=None,fold_dependent=False):
    if kind=='embedding' and not checkpoint:
        raise ValueError('Embedding requires checkpoint identity')
    if fold_dependent and fold is None:
        raise ValueError('Fold-dependent cache requires fold ID')
    meta=dict(kind=kind,policy=c,subject_uid=r['subject_uid'],recording_uid=r['recording_uid'],
              channel_order=order,channel_configuration=f'{len(order)} channels',checkpoint=checkpoint,fold=fold)
    key=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
    return key,meta
