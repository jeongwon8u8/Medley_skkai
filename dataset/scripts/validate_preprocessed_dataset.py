"""Reload finalized caches and validate paths, provenance, subjects and checksums."""
import csv,json,os
from pathlib import Path
from run_full_preprocessing import ROOT, config, validate, digest, cache_identity
import numpy as np

def table(path):
    with (ROOT/path).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))

def main():
    _,lists=config()
    applied=json.loads((ROOT/'config/preprocessing_config_step3_3.json').read_text())
    sources={r['recording_uid']:r for r in table('manifests/eeg_recording_manifest.csv')}
    rows=table('manifests/preprocessed_eeg_manifest.csv')
    ids={r['subject_uid'] for r in rows}
    assert len(ids)==len(rows)==210
    for path in ('manifests/subject_manifest.csv','clinical/clinical_features.csv','labels/targets.csv',
                 'manifests/preprocessing_eligibility.csv'):
        other=table(path)
        assert len(other)==210 and {r['subject_uid'] for r in other}==ids
    assert all(set(r)=={'subject_uid','age','sex'} for r in table('clinical/clinical_features.csv'))
    good=[r for r in rows if r['preprocessing_status']=='Success']
    amplitude={}
    for r in good:
        relative=Path(r['processed_eeg_path'])
        path=(ROOT/relative).resolve()
        assert not relative.is_absolute() and path.is_relative_to(ROOT/'eeg/common20')
        assert r['cohort'] in ('pd_eeg','iowa') and digest(path)==r['checksum']
        m=json.loads(path.with_suffix('.json').read_text())
        assert all(str(m[k])==r[k] for k in ('subject_uid','recording_uid','preprocessing_version','checksum','sampling_rate'))
        src=sources[r['recording_uid']]
        assert src['subject_uid']==r['subject_uid'] and src['resting_state']=='True' and src['eye_condition']=='EO'
        assert src['eeg_relative_path']==r['source_relative_path']
        assert m['channel_order']==lists['common_20'] and m['policy']==applied
        expected_key,_=cache_identity(applied,src,lists['common_20'])
        for k in ('common_20','common_17','leapd_7'):
            assert [m['channel_order'][i] for i in m['ablation_indices'][k]]==lists[k]
        with np.load(path,allow_pickle=False) as data:
            key=str(data['cache_id'].item())
            assert key==expected_key and path.stem.endswith(key[:16])
            windows=data['windows']
            peak=np.abs(windows).max(axis=(0,2))*100
            amplitude.setdefault(r['cohort'],[]).append(peak)
        shape, flags, _ = validate(path,key)
        assert shape==json.loads(r['array_shape']) and flags==int(r['flagged_windows'])
    report=ROOT/'reports/dataset_integrity_report.json'
    result=json.loads(report.read_text())
    result['applied_config_sha256']=digest(ROOT/'config/preprocessing_config_step3_3.json')
    result['independent_reload']={'status':'PASS','verified_files':len(good),'matched_subjects':len(ids)}
    report.write_text(json.dumps(result,indent=2),encoding='utf-8')
    figures(good,amplitude,lists['common_20'])
    psd(good,sources,applied,lists['common_20'])
    status_figure(rows)
    print('PASS reloaded',len(good),'files')

def psd(good,sources,policy,order):
    import matplotlib.pyplot as plt
    from scipy.signal import welch
    from preprocess_eeg import load_uv
    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    for axis,cohort in zip(axes,('pd_eeg','iowa')):
        candidates=sorted((r for r in good if r['cohort']==cohort),key=lambda r:float(r['raw_duration_seconds']))
        if not candidates:
            axis.set_title(f'{cohort} unavailable')
            continue
        row=candidates[len(candidates)//2]
        src=sources[row['recording_uid']]
        if root:=os.getenv('PD_RAW_ROOT'):
            src={**src,'eeg_path':str(Path(root)/src['dataset_root_key']/src['eeg_relative_path'])}
        raw,hz=load_uv(src,policy,order)
        with np.load(ROOT/row['processed_eeg_path'],allow_pickle=False) as cache:
            processed=cache['windows'][:,0,:].reshape(-1)*policy['scale_uv']
        for x,fs,label in ((raw[0],hz,'Raw'),(processed,200,'Processed')):
            f,p=welch(x,fs=fs,nperseg=fs*2)
            axis.semilogy(f,p,label=label)
        axis.set(xlim=(0,75),title=cohort,xlabel='Hz',ylabel='PSD (nominal uV²/Hz)')
        axis.legend()
    fig.tight_layout()
    fig.savefig(ROOT/'figures/preprocessing/representative_psd.png',dpi=150)
    plt.close(fig)

def figures(good,amplitude,channels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=ROOT/'figures/preprocessing'; folder.mkdir(parents=True,exist_ok=True)
    fig,axs=plt.subplots(2,2,figsize=(13,8))
    for name,peaks in amplitude.items():
        rows=[r for r in good if r['cohort']==name]
        axs[0,0].hist([float(r['raw_duration_seconds']) for r in rows],bins=12,alpha=.6,label=name)
        axs[0,1].hist([int(r['n_windows']) for r in rows],bins=12,alpha=.6,label=name)
        axs[1,0].plot(channels,np.median(peaks,axis=0),label=name)
        axs[1,1].hist([int(r['flagged_windows'])/int(r['n_windows']) for r in rows],bins=np.linspace(0,1,11),alpha=.6,label=name)
    for ax,title in zip(axs.flat,('Recording duration (seconds)','Stored windows per subject',
                                'Median channel peak (uV; Iowa assumed)','Flagged window fraction (not rejected)')):
        ax.set_title(title); ax.legend()
    axs[1,0].tick_params(axis='x',rotation=60)
    fig.tight_layout(); fig.savefig(folder/'cohort_qc_distributions.png',dpi=150)
    plt.close(fig)

def status_figure(rows):
    import matplotlib.pyplot as plt
    fig,axis=plt.subplots(figsize=(6,3))
    names=['pd_eeg','iowa']
    successes=[sum(r['cohort']==c and r['qc_pass']=='True' for r in rows) for c in names]
    failures=[sum(r['cohort']==c and r['qc_pass']!='True' for r in rows) for c in names]
    axis.bar(names,successes,label='Technical QC passed')
    axis.bar(names,failures,bottom=successes,label='Failed')
    axis.set(ylabel='Subjects',title='Post-preprocessing QC')
    axis.legend()
    fig.tight_layout()
    fig.savefig(ROOT/'figures/preprocessing/cohort_post_qc.png',dpi=150)
    plt.close(fig)

if __name__=='__main__': main()
