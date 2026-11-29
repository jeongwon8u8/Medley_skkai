"""Independently check the persisted assignment CSV and five JSON files."""
import csv,json,subprocess,sys
from collections import Counter
from pathlib import Path
ROOT_SCRIPT=Path(__file__).resolve().parent
from generate_cv_splits import ROOT,read,digest,validate

def main():
    cohort=read('manifests/final_subject_manifest.csv')
    paths=[ROOT/'splits'/f'fold_{i}.json' for i in range(1,6)]
    paths += [ROOT/'splits'/p for p in ('fold_assignments.csv','split_metadata.json')]
    files=paths+[ROOT/'reports'/p for p in ('fold_summary.csv','fold_distribution_statistics.csv','split_validation_report.json')]
    files += [ROOT/p for p in ('manifests/final_subject_manifest.csv','clinical/final_clinical_features.csv','labels/final_targets.csv')]
    def hashes(): return {str(p.relative_to(ROOT)):digest(p) for p in files}
    initial=hashes()
    subprocess.run([sys.executable,str(ROOT_SCRIPT/'finalize_subject_manifest.py')],check=True)
    subprocess.run([sys.executable,str(ROOT_SCRIPT/'generate_cv_splits.py')],check=True)
    assert hashes()==initial
    folds=[json.loads(p.read_text()) for p in paths[:5]]
    validate(folds,cohort)
    expected=Counter((u,cohort[u]['cohort'],f['fold_id'],k) for f in folds for k in ('train','val','test') for u in f[k])
    with paths[5].open(encoding='utf-8-sig',newline='') as stream:
        observed=Counter((r['subject_uid'],r['cohort'],int(r['fold_id']),r['split']) for r in csv.DictReader(stream))
    assert observed==expected and sum(observed.values())==1050
    out=dict(status='PASS',byte_identical=True,persisted_json_matches_csv=True,hashes=initial)
    (ROOT/'reports/reproducibility_report.json').write_text(json.dumps(out,indent=2)+'\n')
    print('PASS: persisted fold JSON/CSV and byte-identical rerun')

if __name__=='__main__': main()
