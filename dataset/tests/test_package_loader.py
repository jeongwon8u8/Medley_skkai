"""Synthetic consumer and configuration checks; private data is not required."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

DATASET=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(DATASET/'scripts'))
from package_loader import SubjectDataset, safe_path

class DatasetTests(unittest.TestCase):
    def test_modalities_and_channel_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for folder in ('clinical','labels','config','manifests','eeg','splits'):
                (root/folder).mkdir()
            uid='synthetic-participant-a'
            (root/'labels/targets.csv').write_text(f'subject_uid,moca_total\n{uid},24\n')
            (root/'clinical/clinical_features.csv').write_text(f'subject_uid,age,sex\n{uid},65,F\n')
            (root/'splits/fold_1.json').write_text(json.dumps(dict(train=[uid],val=[],test=[])))
            clinical=SubjectDataset(root,1,'train')[0]
            self.assertEqual(clinical['clinical'],{'age':65.,'sex':'F'})
            self.assertEqual(clinical['target'],24)
            self.assertNotIn('eeg',clinical)
            (root/'config/channel_config.json').write_bytes((DATASET/'config/channel_config.json').read_bytes())
            c=json.loads((root/'config/channel_config.json').read_text(encoding='utf-8-sig'))
            x=np.broadcast_to(np.arange(20,dtype=np.float32)[None,:,None],(2,20,1000))
            np.savez(root/'eeg/synthetic.npz',windows=x,starts=[0,1000],artifact_flags=[False,True])
            f=root/'manifests/preprocessed_eeg_manifest.csv'
            f.write_text(f'subject_uid,processed_eeg_path,n_valid_windows\n{uid},eeg/synthetic.npz,2\n')
            for key in ('common_20','common_17','leapd_7'):
                ds=SubjectDataset(root,1,'train',key)
                item=ds[0]
                self.assertEqual(item['subject_uid'],uid)
                self.assertEqual(item['eeg'].shape,(2,len(c[key]),5,200))
                np.testing.assert_array_equal(item['eeg'][0,:,0,0],[c['common_20'].index(ch) for ch in c[key]])
                self.assertEqual(item['artifact_flags'].tolist(),[False,True])
            for spec in (['P8','CP1','O2'],'P8+cp1+O2'):
                item=SubjectDataset(root,1,'train',spec)[0]
                self.assertEqual(item['eeg'].shape,(2,3,5,200))
                np.testing.assert_array_equal(item['eeg'][0,:,0,0],[c['common_20'].index(ch) for ch in ('P8','CP1','O2')])
            c2=dict(c,my_set=['Fz','P4'])
            (root/'config/channel_config.json').write_text(json.dumps(c2))
            self.assertEqual(SubjectDataset(root,1,'train','my_set').channels,['Fz','P4'])
            for bad in ('PO7+P8','Cz',['P8','P8'],'','unknown_set','excluded_channels'):
                with self.assertRaises(ValueError): SubjectDataset(root,1,'train',bad)
            (root/'clinical/clinical_features.csv').unlink()
            self.assertNotIn('clinical',SubjectDataset(root,1,'train')[0])
            with self.assertRaises(ValueError): SubjectDataset(root,6,'train')
            with self.assertRaises(ValueError): safe_path(root,'../escape')

    def test_config(self):
        def cfg(n): return json.loads((DATASET/'config'/f'{n}.json').read_text(encoding='utf-8-sig'))
        c=cfg('channel_config')
        self.assertEqual(len(set(c['common_20'])),20)
        self.assertEqual(c['common_20'],c['canonical_channel_order'])
        self.assertEqual(c['common_17'],[x for x in c['common_20'] if x not in ('CP1','CP2','P6')])
        self.assertEqual(c['leapd_7'],['P8','CP1','CP2','P6','O2','P4','F4'])
        self.assertEqual(cfg('split_config')['outer_seed'],42)
        self.assertEqual(cfg('preprocessing_config_step3_3')['hz'],200)
        self.assertFalse(cfg('eligibility_decision')['iowa_dataset_specific_physical_unit_verified'])

if __name__=='__main__':unittest.main()
