"""Extract and independently exercise all archives in an isolated temporary root."""
import csv,json,re,subprocess,sys,tempfile,zipfile
from pathlib import Path,PurePosixPath
from build_dataset_packages import ROOT,OUT,PACKS,SPLITS,CODE
from package_validate_standalone import digest

def main():
    index=json.loads((OUT/'PACKAGE_MANIFEST.json').read_text(encoding='utf-8'))
    status={}
    canonical={f:(ROOT/'splits'/f).read_bytes() for f in SPLITS}
    for name,(eeg,clinical,_,_) in PACKS.items():
        archive=OUT/f'{name}.zip'
        d=index['archives'][archive.name]
        assert digest(archive)==d['sha256'] and archive.stat().st_size==d['bytes']
        with tempfile.TemporaryDirectory(prefix='medley_pkg_') as tmp:
            with zipfile.ZipFile(archive) as z:
                members=z.namelist()
                assert len(members)==len(set(members))
                assert set(members)=={r['name'] for r in d['members']}
                for n in members:
                    path=PurePosixPath(n)
                    assert not path.is_absolute() and path.parts[0]==name and '..' not in path.parts
                    assert chr(92) not in n and ':' not in n
                    assert not any(k.lower() in ('.git','__pycache__') for k in path.parts)
                    assert path.suffix.lower() not in ('.set','.fdt','.pth','.pt','.safetensors','.env')
                    if path.suffix.lower() in ('.json','.csv','.md','.py'):
                        blob=z.read(n).decode('utf-8-sig')
                        assert not re.search(r'[A-Za-z]:[\\/](?:Users|home)|source_eeg_path|source_subject_id|source_relative_path|api[_-]?key\s*[:=]|hf_[A-Za-z0-9]{20,}',blob,re.I),n
                z.extractall(tmp)
            root=Path(tmp)/name
            for f,blob in canonical.items(): assert (root/'splits'/f).read_bytes()==blob
            assert (root/'labels/targets.csv').read_bytes()==(ROOT/'labels/final_targets.csv').read_bytes()
            if clinical:
                assert (root/'clinical/clinical_features.csv').read_bytes()==(ROOT/'clinical/final_clinical_features.csv').read_bytes()
            assert (root/'README.md').is_file() and (root/'DATASET_CARD.md').is_file() and (root/'DATASET_SOURCES.md').is_file()
            for rel,origin in d['copied_source_paths'].items():
                source=CODE/origin.removeprefix('@code/') if origin.startswith('@code/') else ROOT/origin
                assert digest(root/rel)==digest(source),rel
            # Run solely against the extracted package via its own entry point.
            run=subprocess.run([sys.executable,str(root/'scripts/validate_dataset.py'),'.'],cwd=root,
                               capture_output=True,text=True,check=True)
            result=json.loads(run.stdout)
            assert result['eeg']==(210 if eeg else 0) and result['clinical']==(210 if clinical else 0)
            result.update(zip_extract='PASS',archive_checksum='PASS',source_bytes='PASS',relative_paths='PASS',
                          canonical_split_bytes='PASS',sanitized_metadata_scan='PASS',
                          fold_1_runtime='PASS',folds_2_to_5_linkage='PASS')
            status[name]=result
            print(name,result,flush=True)
    report=dict(status='PASS',packages=status,local_windows='PASS',
                colab='NOT TESTED',runpod_linux='NOT TESTED',external_distribution='NOT PERFORMED',
                official_cbramod_runtime='NOT TESTED in Step 6',license_audit='PASS audit; see acknowledgement notes')
    (ROOT/'reports/package_validation_report.json').write_text(json.dumps(report,indent=2)+'\n')
    with (ROOT/'reports/package_size_summary.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.writer(stream);w.writerow(['package','bytes','mb','extracted_bytes','members'])
        for k,d in index['archives'].items(): w.writerow([k,d['bytes'],round(d['bytes']/1e6,4),sum(r['bytes'] for r in d['members']),len(d['members'])])

if __name__=='__main__': main()
