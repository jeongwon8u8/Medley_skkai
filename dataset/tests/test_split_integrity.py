import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))

class SplitTests(unittest.TestCase):
    def test_nested_split_replay(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{'PD_DATASET_ROOT':tmp}):
            from generate_cv_splits import generate,validate
            from pathlib import Path
            scope=Path(__file__).resolve().parents[1]
            options=json.loads((scope/'config/split_config.json').read_text(encoding='utf-8-sig'))
            people={f'synthetic-{cohort}-{i}':dict(cohort=cohort,moca_total=(18,24,28)[i%3])
                    for cohort in ('pd_eeg','iowa') for i in range(45)}
            folds=generate(people,options)
            validate(folds,people)
            self.assertEqual(folds,generate(dict(reversed(list(people.items()))),options))
            for f in folds:
                self.assertEqual(len(f['test']),18)
            with self.assertRaises(ValueError):
                generate(dict(list(people.items())[:4]),options)
