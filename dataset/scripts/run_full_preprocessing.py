"""Full preprocessing with an explicitly documented Iowa unit assumption."""
import csv,json,hashlib,time,os
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile
import numpy as np
from preprocess_eeg import ROOT,config,recordings,load_uv,process,cache_identity,qc

def write(path, rows):
    with (ROOT/path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)

def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def validate(path,key):
    with np.load(path,allow_pickle=False) as a:
        x=a['windows']; starts=a['starts']; flags=a['artifact_flags']
        assert a['cache_id'].item()==key and x.dtype==np.float32 and x.ndim==3 and x.shape[1:]==(20,1000)
        assert len(x)>0 and len(x)==len(starts)==len(flags) and np.array_equal(starts,np.arange(len(x))*1000)
        qc(x.transpose(1,0,2).reshape(20,-1))
        return list(x.shape),int(flags.sum()),float(np.abs(x).max())

def main():
    base,lists=config()
    c=json.loads((ROOT/'config/preprocessing_config_step3_3.json').read_text(encoding='utf-8'))
    expected={**base,'unit':{**base['unit'],'iowa':'uV'},'version':'step3-3-iowa-assumed-uv-v1',
              'iowa_unit_evidence':'Assumed uV under MNE EEGLAB convention per instruction to proceed; physical unit unverified'}
    if c!=expected:
        raise ValueError('Applied policy differs from validated pilot settings apart from documented Iowa assumption')
    order=lists['common_20']; rows=[]; repeats={}
    start=time.monotonic()
    for r in recordings():
        if root:=os.getenv('PD_RAW_ROOT'):
            r={**r,'eeg_path':str(Path(root)/r['dataset_root_key']/r['eeg_relative_path'])}
        cohort=r['cohort']; uid=r['subject_uid']; key, provenance=cache_identity(c,r,order)
        folder=ROOT/'eeg/common20'/cohort
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/f'{uid}__{key[:16]}.npz'
        meta=path.with_suffix('.json')
        row=dict(subject_uid=uid,recording_uid=r['recording_uid'],cohort=cohort,
                 source_eeg_path=r['eeg_path'],source_relative_path=r['eeg_relative_path'],dataset_root_key=r['dataset_root_key'],
                 processed_eeg_path=path.relative_to(ROOT).as_posix(),preprocessing_version=c['version'],
                 channel_config='COMMON_20',n_channels=20,sampling_rate=c['hz'],window_length_seconds=c['window_seconds'],
                 window_stride_seconds=c['stride_seconds'],signal_unit=c['output_unit'],reference=c['reference'],
                 raw_duration_seconds=r['duration_seconds'],failure_reason='')
        try:
            src=Path(r['eeg_path'])
            source_hash={src.name:digest(src)}
            if r['signal_storage']=='external float32':
                from scipy.io import loadmat
                doc=loadmat(src,simplify_cells=True)
                pointer=Path(str(doc.get('EEG',doc)['data']).replace(chr(92),'/')).name
                source_hash[pointer]=digest(src.with_name(pointer))
            reusable=False
            if path.is_file() and meta.is_file():
                try:
                    old=json.loads(meta.read_text())
                    reusable=old['source_sha256']==source_hash and old['checksum']==digest(path)
                    if reusable: validate(path,key)
                except (OSError,ValueError,KeyError,AssertionError,BadZipFile): reusable=False
            if not reusable or cohort not in repeats:
                x,fs=load_uv(r,c,order); y,w,s,f=process(x,fs,c)
                if cohort not in repeats:
                    _,again,starts,flags=process(x,fs,c)
                    assert np.array_equal(w,again) and np.array_equal(s,starts) and np.array_equal(f,flags)
                    repeats[cohort]='PASS exact repeat from same loaded raw signal'
                if not reusable:
                    temp=path.with_suffix('.partial')
                    with temp.open('wb') as stream:
                        np.savez_compressed(stream,windows=w,starts=s,artifact_flags=f,cache_id=key)
                    validate(temp,key)
                    temp.replace(path)
            shape,flagged,peak=validate(path,key)
            row.update(n_windows=shape[0],n_valid_windows=shape[0],n_rejected_windows=0,flagged_windows=flagged,
                       all_windows_flagged=flagged==shape[0],array_shape=json.dumps(shape),peak_uv=peak*c['scale_uv'],
                       preprocessing_status='Success',qc_pass=True,checksum=digest(path),storage_bytes=path.stat().st_size)
            temp=meta.with_suffix('.partial-json')
            temp.write_text(json.dumps({**provenance,**row,'source_sha256':source_hash,
                'ablation_indices':{k:[order.index(ch) for ch in lists[k]] for k in ('common_20','common_17','leapd_7')}},indent=2),encoding='utf-8')
            temp.replace(meta)
        except (ValueError, OSError, RuntimeError, KeyError, AssertionError, BadZipFile) as error:
            row.update(preprocessing_status='Failed',qc_pass=False,failure_reason=f'{type(error).__name__}: {error}',processed_eeg_path='')
        rows.append(row)
        if len(rows)%20==0: print('Completed',len(rows),flush=True)
    write('manifests/preprocessed_eeg_manifest.csv',rows)
    write('manifests/preprocessing_eligibility.csv',[dict(subject_uid=r['subject_uid'],cohort=r['cohort'],
        status=('Conditional' if r['cohort']=='iowa' else 'Eligible') if r['qc_pass'] else 'Failed',
        reason=('Physical unit assumption awaiting confirmation' if r['cohort']=='iowa' else '') if r['qc_pass'] else r['failure_reason']) for r in rows])
    write('reports/preprocessing_qc_private.csv',rows)
    write('reports/preprocessing_failures_private.csv',[r for r in rows if not r['qc_pass']] or [dict(status='No failures')])
    summary=[]
    for cohort in ('pd_eeg','iowa'):
        a=[r for r in rows if r['cohort']==cohort]; good=[r for r in a if r['qc_pass']]
        w=np.array([r['n_windows'] for r in good])
        summary.append(dict(cohort=cohort,subjects=len(a),success=len(good),failed=len(a)-len(good),
                            conditional=len(good) if cohort=='iowa' else 0,windows=int(w.sum()),
                            minimum=int(w.min()) if len(w) else '',maximum=int(w.max()) if len(w) else '',
                            mean=float(w.mean()) if len(w) else '',sd=float(w.std(ddof=1)) if len(w)>1 else '',
                            median=float(np.median(w)) if len(w) else '',q1=float(np.quantile(w,.25)) if len(w) else '',
                            q3=float(np.quantile(w,.75)) if len(w) else '',
                            all_flagged=sum(r['all_windows_flagged'] for r in good),
                            flagged_windows=sum(r['flagged_windows'] for r in good),
                            storage_bytes=sum(r['storage_bytes'] for r in good)))
    write('reports/preprocessing_summary.csv',summary)
    write('reports/window_distribution_summary.csv',summary)
    result=dict(status='PASS' if all(r['qc_pass'] for r in rows) else 'FAIL',physical_unit_status='Iowa assumed',
                official_model_forward='NOT VERIFIED',reproducibility=repeats,seconds=round(time.monotonic()-start,2),summary=summary)
    (ROOT/'reports/dataset_integrity_report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)
if __name__=='__main__': main()
