import os
"""Build three independent archives directly from the canonical local artifacts."""
import csv,io,json,shutil,zipfile
from collections import Counter
from pathlib import Path
from package_loader import table,safe_path
from package_validate_standalone import digest

ROOT = Path(os.environ['PD_DATASET_ROOT']).resolve()
OUT=ROOT/'packages'
CODE=Path(__file__).resolve().parent
SPLITS=['fold_assignments.csv','split_metadata.json']+[f'fold_{i}.json' for i in range(1,6)]
PACKS={'EEG_Dataset':(True,False,'eeg_subject_manifest.csv','load_eeg_dataset.py'),
       'Clinical_Dataset':(False,True,'clinical_subject_manifest.csv','load_clinical_dataset.py'),
       'Multimodal_Dataset':(True,True,'subject_manifest.csv','load_multimodal_dataset.py')}

def csv_data(rows):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    return f.getvalue().encode()

def audit():
    s=table(ROOT/'manifests/final_subject_manifest.csv')
    e=table(ROOT/'manifests/preprocessed_eeg_manifest.csv')
    x=table(ROOT/'clinical/final_clinical_features.csv')
    y=table(ROOT/'labels/final_targets.csv')
    assert s.keys()==e.keys()==x.keys()==y.keys() and len(s)==210
    assert Counter(r['cohort'] for r in s.values())=={'pd_eeg':110,'iowa':100}
    assert all(r['diagnosis']=='PD' and r['eligibility_status']=='Eligible' for r in s.values())
    with (ROOT/'manifests/eeg_recording_manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        raw={r['recording_uid']:r for r in csv.DictReader(f)}
    metadata=json.loads((ROOT/'splits/split_metadata.json').read_text())
    for path,sha in metadata['hashes'].items(): assert digest(ROOT/path)==sha
    cfg=json.loads((ROOT/'config/preprocessing_config_step3_3.json').read_text())
    channel=json.loads((ROOT/'config/channel_config.json').read_text(encoding='utf-8-sig'))
    order=channel['canonical_channel_order']
    test=Counter(); expected=set(); sides={}
    for f in range(1,6):
        fold=json.loads((ROOT/'splits'/f'fold_{f}.json').read_text())
        combined=[]
        for role,n in [('train',134),('val',34),('test',42)]:
            assert len(fold[role])==n
            combined+=fold[role]
            expected.update((u,s[u]['cohort'],str(f),role) for u in fold[role])
        assert len(combined)==len(set(combined))==210 and set(combined)==s.keys()
        test.update(fold['test'])
    assert test==dict.fromkeys(s,1)
    with (ROOT/'splits/fold_assignments.csv').open(encoding='utf-8-sig',newline='') as f:
        assignments=list(csv.DictReader(f))
    assert len(assignments)==1050 and {(r['subject_uid'],r['cohort'],r['fold_id'],r['split']) for r in assignments}==expected
    for u,r in e.items():
        src=raw[r['recording_uid']]
        assert src['subject_uid']==u and src['resting_state']==src['qc_pass']=='True' and src['eye_condition']=='EO'
        assert s[u]['processed_eeg_path']==r['processed_eeg_path'] and s[u]['moca_total']==y[u]['moca_total']
        assert all(s[u][k]==x[u][k] for k in ('age','sex'))
        assert r['qc_pass']=='True' and r['preprocessing_status']=='Success'
        path=safe_path(ROOT,r['processed_eeg_path'])
        assert digest(path)==r['checksum']
        side=json.loads(path.with_suffix('.json').read_text())
        assert side['subject_uid']==u and side['policy']==cfg and side['checksum']==r['checksum']
        assert side['channel_order']==order and r['preprocessing_version']==cfg['version']
        for k in ('common_20','common_17','leapd_7'):
            assert [order[i] for i in side['ablation_indices'][k]]==channel[k]
        sides[u]={k:side[k] for k in ('subject_uid','channel_order','ablation_indices','preprocessing_version','checksum')}
    return s,e,metadata,sides,cfg

SOURCES="""# Dataset sources and use

Both OpenNeuro snapshots declare CC0. The license permits reuse and redistribution, including transformations, to the extent applicable rights are covered. No separate research-only clause or modality-specific license was located in the snapshot metadata. CC0 does not grant privacy rights. This archive includes participant-level released clinical values and derived signals and is for controlled team handling under the project's instructions. No external distribution was performed.

- Katzir Z, Vered D, Maidan I. PD-EEG: Resting-State & Walking EEG in Parkinson's Disease, OpenNeuro v1.0.2. https://doi.org/10.18112/openneuro.ds007526.v1.0.2 . Related paper: Vered et al., Electroencephalography-Based Clustering Reveals Robust Neurophysiological Subtypes in Parkinson's Disease. https://doi.org/10.1002/mds.70348 . The source HowToAcknowledge field requests contacting the authors for acknowledgement guidance. This has not been done.
- Singh A, Cole R, Espinoza A, Cavanagh J, Narayanan NS. Rest eyes open, OpenNeuro v1.0.0. https://doi.org/10.18112/openneuro.ds004584.v1.0.0 . Release-linked paper: https://doi.org/10.1101/2022.07.26.22278079 . Rest EEG/MoCA paper: Anjum et al., https://doi.org/10.1038/s41531-023-00602-0 .
- License text: https://creativecommons.org/publicdomain/zero/1.0/ . Cite both snapshots and the relevant analysis papers.
"""
CARD="""# Medley PD data card

Current MoCA regression uses 210 PD subjects, 110 PD-EEG and 100 Iowa, EO rest only. Shared subject-level CV gives 134 train, 34 validation and 42 test per fold, stratified by cohort and MoCA bins, seed 42. Age and sex are the only clinical predictors. MoCA total is stored separately as a regression target.

EEG policy: COMMON_20 canonical order, 20-channel CAR, 0.3–45 Hz, 200 Hz polyphase resampling, nonoverlapping 5-second windows, incomplete tail dropped, nominal µV/100 fixed scaling. One compressed NPZ per subject with float32 windows [W,20,1000], starts (sample offsets), boolean artifact_flags and cache_id (opaque provenance key). All stored windows remain available; amplitude flags mark >100 µV and do not reject windows. One physical EEG copy per EEG-bearing archive, shared by COMMON_20, COMMON_17 and LEAPD_7. Subsets use the same window boundaries and CAR result.

Iowa: nominal µV is Convention-supported based on EEGLAB convention, MNE behavior and numerical reproduction. Iowa-specific physical unit metadata remains unverified. Local randomly initialized CBraMod accepted 20/17/7 inputs; official pretrained strict loading, forward and backward remain unverified. No model weights are distributed.

Fold policy: each model consumes the same canonical split. Train-only scaling, normalization and fitting. Validation is used for selection and early stopping and Test for final evaluation. Use independent initialization for each fold. Keep fold-specific learned embeddings and checkpoints isolated. Subject UID is a study linkage key, and cohort and paths are management metadata. UIDs embed the released source IDs and are pseudonymous, so these packages remain private.
"""

def build():
    s,e,meta,sides,cfg=audit()
    OUT.mkdir(exist_ok=True)
    payload=sum(int(r['storage_bytes']) for r in e.values())
    assert shutil.disk_usage(OUT).free>3*payload+20_000_000
    manifest=dict(dataset_version=meta['dataset_version'],split_version=meta['split_version'],
                  preprocessing_version=cfg['version'],distribution='local only; no team distribution performed',
                  input_hashes=meta['hashes'],archives={})
    meta_fields=('subject_uid','cohort','processed_eeg_path','n_valid_windows','n_channels','sampling_rate',
                 'window_length_seconds','window_stride_seconds','signal_unit','reference','preprocessing_version','channel_config','checksum')
    base=['subject_uid','cohort']
    for name,(has_eeg,has_clin,subject_file,loader) in PACKS.items():
        print('Building',name,flush=True)
        dest=OUT/f'{name}.zip'; partial=dest.with_suffix('.zip.partial')
        prefix=name+'/'
        source={}
        with zipfile.ZipFile(partial,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            def emit(rel,content): z.writestr(prefix+rel,content)
            def copy(rel,path,compression=None):
                origin=CODE/path.removeprefix('@code/') if path.startswith('@code/') else ROOT/path
                z.write(origin,prefix+rel,compress_type=compression)
                source[rel]=path
            for f in SPLITS: copy('splits/'+f,'splits/'+f)
            copy('labels/targets.csv','labels/final_targets.csv')
            copy('config/split_config.json','config/split_config.json')
            fields=base+(['processed_eeg_path','n_valid_windows','preprocessing_version'] if has_eeg else [])
            emit('manifests/'+subject_file,csv_data([{k:r[k] for k in fields} for r in s.values()]))
            if has_clin:
                copy('clinical/clinical_features.csv','clinical/final_clinical_features.csv')
                emit('config/clinical_feature_schema.json',json.dumps({'key':'subject_uid','features':{'age':'years numeric','sex':'F/M'},'target':'separate labels/targets.csv'},indent=2))
            if has_eeg:
                copy('config/channel_config.json','config/channel_config.json')
                copy('config/preprocessing_config.json','config/preprocessing_config_step3_3.json')
                emit('manifests/preprocessed_eeg_manifest.csv',csv_data([{k:r[k] for k in meta_fields} for r in e.values()]))
                for uid,r in e.items():
                    path=r['processed_eeg_path']
                    copy(path,path,zipfile.ZIP_STORED)
                    emit(str(Path(path).with_suffix('.json').as_posix()),json.dumps(sides[uid],indent=2))
            copy('scripts/package_loader.py','@code/package_loader.py')
            copy('scripts/validate_dataset.py','@code/package_validate_standalone.py')
            emit('scripts/'+loader,'from package_loader import SubjectDataset\n')
            emit('DATASET_SOURCES.md',SOURCES)
            emit('DATASET_CARD.md',CARD)
            emit('README.md',readme(name,subject_file,has_eeg,has_clin,loader))
            members=[dict(name=i.filename,bytes=i.file_size,compressed_bytes=i.compress_size) for i in z.infolist()]
        partial.replace(dest)
        manifest['archives'][dest.name]=dict(bytes=dest.stat().st_size,sha256=digest(dest),members=members,
            copied_source_paths=source,subjects=210,eeg=210 if has_eeg else 0,clinical=210 if has_clin else 0,
            targets=210,folds=5)
    (OUT/'PACKAGE_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    (OUT/'SHA256SUMS.txt').write_text(''.join(f"{v['sha256']}  {k}\n" for k,v in manifest['archives'].items()))
    (OUT/'PACKAGE_README.md').write_text(
      '# Local Medley PD archives\n\nEEG_Dataset has EEG and targets, Clinical_Dataset has age/sex and targets, and Multimodal_Dataset combines both. Each ZIP contains canonical splits, documentation and a standalone loader. Validate with SHA256SUMS.txt. These are local private packages. See the in-package DATASET_SOURCES.md for CC0 and source attribution guidance.\n',encoding='utf-8')

def readme(name,subject_file,eeg,clinical,loader):
    deps='Python 3.12 and NumPy 2.5.5 were tested.' if eeg else 'Python 3.12 standard library was tested.'
    modalities=(' e.g. [W,20,5,200] in sample["eeg"]. Switch channel_config to common_17 or leapd_7.' if eeg else '')
    clinical_note=(' Clinical values are in sample["clinical"]. If your trainer uses text, pass only this age/sex dictionary to its serializer at training time. No clinical text was materialized.' if clinical else '')
    return f"""# {name}

Extract the ZIP and use the extracted {name} directory as root. {deps} Paths use pathlib with package-relative EEG locations. Windows was tested. Colab and RunPod usage use the same root argument.

Install NumPy if this package includes EEG. Verify with python scripts/validate_dataset.py . from the package root. Data schema, preprocessing, scope and CV policy are in DATASET_CARD.md and DATASET_SOURCES.md.

```python
from pathlib import Path
import sys
root = Path("private_package_root/{name}")
sys.path.insert(0, str(root / "scripts"))
from {Path(loader).stem} import SubjectDataset
dataset = SubjectDataset(root, fold_id=1, split="train", channel_config="common_20")
subject = dataset[0]
```

The valid split values are train, val and test. Each item represents a subject with a scalar target.{modalities}{clinical_note} Use subject-balanced sampling and handle varying W with a per-subject loop or a masked time-axis collator. Archive subdirectories hold modality data, manifests/{subject_file} for linkage, labels for targets, splits for canonical assignments, and config for protocol. Never feed the subject key or metadata as predictors.
"""

if __name__=='__main__': build()
