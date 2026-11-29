"""Validate an extracted standalone package without source paths."""
import csv,hashlib,json,math,sys
from collections import Counter
from pathlib import Path
from package_loader import SubjectDataset,table,safe_path

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def validate(root):
    root=Path(root).resolve()
    y=table(root/'labels/targets.csv')
    assert len(y)==210 and all(set(r)=={'subject_uid','moca_total'} and 0<=float(r['moca_total'])<=30 for r in y.values())
    subjects=list((root/'manifests').glob('*subject_manifest.csv'))
    assert len(subjects)==1
    s=table(subjects[0])
    assert s.keys()==y.keys() and Counter(r['cohort'] for r in s.values())=={'pd_eeg':110,'iowa':100}
    x=root/'clinical/clinical_features.csv'
    if x.is_file():
        x=table(x)
        assert x.keys()==y.keys() and all(set(r)=={'subject_uid','age','sex'} and r['sex'] in ('F','M') and math.isfinite(float(r['age'])) for r in x.values())
    else: x={}
    file=root/'manifests/preprocessed_eeg_manifest.csv'
    eeg=table(file) if file.is_file() else {}
    assert len(list(root.rglob('*.npz')))==len(eeg)
    if eeg:
        import numpy as np
        assert eeg.keys()==y.keys()
        c=json.loads((root/'config/channel_config.json').read_text(encoding='utf-8-sig'))
        order=c['canonical_channel_order']
        cfg=json.loads((root/'config/preprocessing_config.json').read_text(encoding='utf-8-sig'))
        assert order==c['common_20'] and len(order)==20 and len(set(order))==20
        assert all(set(c[k])<=set(order) for k in ('common_17','leapd_7'))
        assert len({v['processed_eeg_path'] for v in eeg.values()})==210
        for row in eeg.values():
            path=safe_path(root,row['processed_eeg_path'])
            assert digest(path)==row['checksum']
            side=json.loads(path.with_suffix('.json').read_text())
            assert side['channel_order']==order and side['subject_uid']==row['subject_uid']
            assert side['preprocessing_version']==row['preprocessing_version']==cfg['version']
            assert row['sampling_rate']=='200' and row['channel_config']=='COMMON_20'
            for k in ('common_20','common_17','leapd_7'):
                assert [order[j] for j in side['ablation_indices'][k]]==c[k]
            with np.load(path,allow_pickle=False) as data:
                assert set(data.files)=={'windows','starts','artifact_flags','cache_id'}
                a=data['windows']; n=int(row['n_valid_windows'])
                assert a.dtype==np.float32 and a.shape==(n,20,1000) and np.isfinite(a).all()
                assert data['artifact_flags'].dtype==np.bool_ and data['artifact_flags'].shape==(n,)
                assert np.array_equal(data['starts'],np.arange(n)*1000)
    tested=Counter()
    expected=set()
    for f in range(1,6):
        fold=json.loads((root/'splits'/f'fold_{f}.json').read_text())
        assigned=[]
        for split,n in [('train',134),('val',34),('test',42)]:
            choices=('common_20','common_17','leapd_7') if eeg else ('common_20',)
            for key in choices:
                ds=SubjectDataset(root,f,split,key)
                assert len(ds)==n and ds.uids==fold[split]
                if f==1:
                    sample=ds[0]; uid=ds.uids[0]
                    assert sample['subject_uid']==uid and sample['target']==float(y[uid]['moca_total'])
                    assert ('clinical' in sample)==bool(x)
                    if x:
                        assert sample['clinical']=={'age':float(x[uid]['age']),'sex':x[uid]['sex']}
                    if eeg: assert sample['eeg'].shape[1:]==({'common_20':20,'common_17':17,'leapd_7':7}[key],5,200)
            assigned.extend(fold[split])
            expected.update((uid,s[uid]['cohort'],str(f),split) for uid in fold[split])
            if split=='test': tested.update(fold[split])
        assert len(assigned)==len(set(assigned))==210 and set(assigned)==y.keys()
    assert tested==dict.fromkeys(y,1)
    with (root/'splits/fold_assignments.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==1050 and {(r['subject_uid'],r['cohort'],r['fold_id'],r['split']) for r in rows}==expected
    return dict(status='PASS',subjects=len(y),targets=len(y),clinical=len(x),eeg=len(eeg),folds=5,assignments=len(rows))

if __name__=='__main__':
    print(json.dumps(validate(Path(sys.argv[1]))))
