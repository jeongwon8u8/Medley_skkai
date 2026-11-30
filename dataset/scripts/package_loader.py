"""Portable subject dataset with fold filtering and channel selection."""
import csv
import json
from pathlib import Path

def table(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    keyed={r['subject_uid']:r for r in rows}
    if len(keyed)!=len(rows):
        raise ValueError(f'Duplicate subject key in {path.name}')
    return keyed

def safe_path(root,relative):
    path=(root/relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError('Nonportable path')
    return path

RESERVED=('canonical_channel_order','excluded_channels','exclusion_reasons','channel_index_base','dataset_root_folders')

def resolve_channels(config,channel_config):
    """Channel selection as a hyperparameter.

    channel_config may be
      - a named set in config/channel_config.json (common_20, common_17, leapd_7, or a list you add there),
      - a list/tuple of channel names, e.g. ['P8','CP1','O2'],
      - a '+'-joined string, e.g. 'P8+CP1+O2'.
    Names are matched case-insensitively against canonical_channel_order; the given order is kept.
    Only stored channels can be chosen (Cz, Pz and PO7 are not in this release).
    """
    order=config['canonical_channel_order']
    if isinstance(channel_config,str) and channel_config in config and channel_config not in RESERVED:
        names=config[channel_config]
    elif isinstance(channel_config,str):
        names=[x.strip() for x in channel_config.split('+') if x.strip()]
    elif isinstance(channel_config,(list,tuple)):
        names=[str(x).strip() for x in channel_config]
    else:
        raise ValueError(f'Unknown channel configuration: {channel_config!r}')
    lower={x.lower():x for x in order}
    if not isinstance(names,list) or not names:
        raise ValueError(f'Empty or invalid channel configuration: {channel_config!r}')
    missing=[x for x in names if str(x).lower() not in lower]
    if missing:
        raise ValueError(f'Channels {missing} are not stored; choose from {order} or a named set')
    chosen=[lower[str(x).lower()] for x in names]
    if len(set(chosen))!=len(chosen):
        raise ValueError(f'Duplicate channels in {channel_config!r}')
    return chosen

class SubjectDataset:
    def __init__(self,root,fold_id,split,channel_config='common_20'):
        self.root=Path(root).resolve()
        if fold_id not in range(1,6) or split not in ('train','val','test'):
            raise ValueError('Use folds 1–5 and train/val/test')
        fold=json.loads((self.root/'splits'/f'fold_{fold_id}.json').read_text())
        self.uids=fold[split]
        self.labels=table(self.root/'labels/targets.csv')
        clinical=self.root/'clinical/clinical_features.csv'
        eeg=self.root/'manifests/preprocessed_eeg_manifest.csv'
        self.clinical=table(clinical) if clinical.is_file() else None
        self.eeg=table(eeg) if eeg.is_file() else None
        if len(set(self.uids))!=len(self.uids) or not set(self.uids)<=self.labels.keys():
            raise ValueError('Invalid split keys')
        if any(x is not None and x.keys()!=self.labels.keys() for x in (self.clinical,self.eeg)):
            raise ValueError('Modality key mismatch')
        if self.eeg is not None:
            c=json.loads((self.root/'config/channel_config.json').read_text(encoding='utf-8-sig'))
            self.channels=resolve_channels(c,channel_config)
            self.indices=[c['canonical_channel_order'].index(x) for x in self.channels]

    def __len__(self): return len(self.uids)

    def __getitem__(self,index):
        uid=self.uids[index]
        sample={'subject_uid':uid,'target':float(self.labels[uid]['moca_total'])}
        if self.clinical is not None:
            r=self.clinical[uid]
            if set(r)!={'subject_uid','age','sex'} or r['sex'] not in ('F','M'):
                raise ValueError('Invalid clinical input schema')
            sample['clinical']={'age':float(r['age']),'sex':r['sex']}
        if self.eeg is not None:
            import numpy as np
            r=self.eeg[uid]
            with np.load(safe_path(self.root,r['processed_eeg_path']),allow_pickle=False) as pack:
                values=pack['windows']
                n=int(r['n_valid_windows'])
                if values.shape!=(n,20,1000) or values.dtype!=np.float32 or n<1:
                    raise ValueError('Invalid EEG tensor')
                sample['eeg']=values[:,self.indices,:].reshape(n,len(self.channels),5,200)
                sample['artifact_flags']=pack['artifact_flags']
                sample['starts']=pack['starts']
                if any(sample[k].shape!=(n,) for k in ('artifact_flags','starts')) or not np.isfinite(sample['eeg']).all():
                    raise ValueError('Invalid EEG samples or metadata')
        return sample
