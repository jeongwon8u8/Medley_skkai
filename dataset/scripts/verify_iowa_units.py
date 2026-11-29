"""Recheck ten records without replacing any preprocessed file."""
import csv,json
from collections import Counter
from pathlib import Path
import numpy as np
import mne
from scipy.io import loadmat
from preprocess_eeg import ROOT, config, recordings, load_uv, process
from run_full_preprocessing import digest

def metrics(x):
    return float(np.sqrt(np.mean(x*x))),float(np.std(x)),float(np.ptp(x))

def compare():
    _,lists=config()
    order=lists['common_20']
    policy=json.loads((ROOT/'config/preprocessing_config_step3_3.json').read_text())
    with (ROOT/'manifests/preprocessed_eeg_manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        cached={r['recording_uid']:r for r in csv.DictReader(f)}
    output=[]
    for cohort in ('iowa','pd_eeg'):
        records=sorted((r for r in recordings() if r['cohort']==cohort),
                       key=lambda r:(float(r['duration_seconds']),r['recording_uid']))
        for pos in np.linspace(0,len(records)-1,5,dtype=int):
            r=records[pos]
            path=Path(r['eeg_path'])
            doc=loadmat(path,simplify_cells=True)
            eeg=doc.get('EEG',doc)
            mapping=json.loads(r['channel_index_mapping'])
            picks=[mapping[ch] for ch in order]
            start=10*int(float(r['sampling_rate']))
            stop=15*int(float(r['sampling_rate']))
            eeg_data=eeg['data']
            if isinstance(eeg_data,str):
                companion=path.with_name(Path(eeg_data.replace(chr(92),'/')).name)
                numeric=np.memmap(companion,mode='r',dtype='<f4',shape=(int(eeg['pnts']),int(eeg['nbchan'])))
                direct=numeric[start:stop,picks].T.astype('float64')
            else:
                direct=eeg_data[picks,start:stop].astype('float64')
            raw=mne.io.read_raw_eeglab(path,preload=False,verbose='ERROR')
            loaded=raw.get_data(picks=picks,start=start,stop=stop)
            x_uv,fs=load_uv(r,policy,order)
            converted=x_uv[:,start:stop]
            np.testing.assert_allclose(loaded,direct*1e-6,rtol=1e-12,atol=1e-15)
            np.testing.assert_allclose(loaded*1e6,direct,rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(converted,direct,rtol=1e-12,atol=1e-12)
            _,windows,starts,flags=process(x_uv,fs,policy)
            old=cached[r['recording_uid']]
            cache=ROOT/old['processed_eeg_path']
            assert digest(cache)==old['checksum']
            with np.load(cache,allow_pickle=False) as f:
                saved=f['windows']
                original_max=float(np.max(np.abs(saved-windows)))
                np.testing.assert_array_equal(saved,windows)
                np.testing.assert_array_equal(f['starts'],starts)
                np.testing.assert_array_equal(f['artifact_flags'],flags)
                processed=saved[2].astype('float64')*policy['scale_uv']
            ratio=float(np.linalg.norm(loaded)/np.linalg.norm(direct))
            side=path.with_name(path.name.replace('_eeg.set','_channels.tsv'))
            with side.open(encoding='utf-8-sig',newline='') as f:
                units=sorted({v['units'] for v in csv.DictReader(f,delimiter='\t')})
            for j,ch in enumerate(order):
                row=dict(cohort=cohort,subject_uid=r['subject_uid'],channel=ch,original_hz=fs,processed_hz=200,
                         start_s=10,end_s=15,loaded_to_direct_norm_ratio=ratio,
                         mne_uv_max_abs_diff=float(np.abs(loaded[j]*1e6-direct[j]).max()),
                         pipeline_uv_max_abs_diff=float(np.abs(converted[j]-direct[j]).max()),
                         saved_recomputed_max_abs_diff=original_max,
                         sidecar_units=';'.join(units),
                         set_unit_related_fields=';'.join(k for k in eeg if any(s in k.lower() for s in ('unit','calib','gain'))))
                for label,signal in [('stored',direct[j]),('mne_v',loaded[j]),('mne_to_uv',loaded[j]*1e6),
                                     ('pipeline_uv',converted[j]),('saved_nominal_uv',processed[j])]:
                    row.update({label+'_'+k:v for k,v in zip(('rms','sd','ptp'),metrics(signal))})
                output.append(row)
    out=ROOT/'reports/iowa_unit_numerical_comparison_private.csv'
    with out.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,list(output[0]))
        writer.writeheader(); writer.writerows(output)
    for cohort in ('iowa','pd_eeg'):
        group=[r for r in output if r['cohort']==cohort]
        print(cohort,'records',len({r['subject_uid'] for r in group}),
              'unit and calibration',Counter((r['sidecar_units'],r['set_unit_related_fields']) for r in group))
        for key in ('stored_rms','stored_sd','stored_ptp','saved_nominal_uv_rms','saved_nominal_uv_sd','saved_nominal_uv_ptp'):
            print(key,np.quantile([r[key] for r in group],[0,.5,1]).round(5).tolist())
    print('PASS 10 exact replay checks; 200 channel comparisons')

if __name__=='__main__': compare()
