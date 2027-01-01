"""Check local private archive contents separately from published aggregates."""
from pathlib import Path
import zipfile,hashlib,sys,json,csv
base=Path(sys.argv[1])
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
audit=[]
for stage in ['L07','N07','H07','V07','D07','T07','E07','G07']:
    count=restored=members=0
    for i in range(1,6):
        path=base/'res07'/f'{stage}_{i}.zip'
        with zipfile.ZipFile(path) as z:
            manifest=json.loads(z.read('run.json'))['sha'] if 'run.json' in z.namelist() else json.loads(z.read('sha256.json'))
            for file,h in manifest.items():
                assert hashlib.sha256(z.read(file)).hexdigest()==h
                origin=(base if stage=='L07' else path.parent)/file
                assert digest(origin)==h
                members+=1
        count+=1
        copy=path.parent/'restored01'/path.name
        if copy.exists():
            assert digest(copy)==digest(path)
            restored+=1
    audit.append((stage,count,members,restored))
with open('final_archive_check.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['stage','verified_local_archives','verified_members','verified_existing_drive_restores'])
    w.writerows(audit)
print(audit)
