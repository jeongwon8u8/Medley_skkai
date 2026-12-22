"""Run inside a new private working directory on the original Medley Pod only.
Uses the original hash-pinned motor metadata loader. Never log subject values.
"""
import sys, pathlib, csv, json, numpy as np, torch, subprocess
from pathlib import Path
sys.path.append('/workspace/private/results/unified_fusion_210')
import clinical as prior
torch.set_num_threads(1)
e,x,y,folds,g,uid=prior.study_inputs()
motor=prior.with_motor(x,y,g,uid)
print('motor N, missing',len(motor),np.isnan(motor).sum(),flush=True)
with open('motor.csv','x') as f:
 w=csv.writer(f)
 w.writerow(['subject_uid','motor'])
 w.writerows(zip(uid,motor))
scope={}
exec(subprocess.check_output(['git','-C',str(prior.REPO),'show',prior.CLINICAL_REF+':src/codl/clinical/encoder_comparison/encoders.py']),scope)
for fold,(tr,va,te) in folds.items():
 base=Path('/workspace/private/results/clinical_anchored_v1')/f'clinical_fold{fold}'
 with np.load(base/'tokens.npz') as c,torch.no_grad():
  assert np.array_equal(c['seeds'],prior.SEEDS) and np.array_equal(c['uid'],uid)
  for k in range(5):
   fit,held=(tr,np.r_[va,te]) if k==4 else (c[f'fit{k}'],c[f'held{k}'])
   assert not np.intersect1d(fit,held).size
   xx,stats=prior.preprocess(x,motor,g,fit)
   net=scope['ClinicalEncoder']('mlp',xx[fit]).eval()
   for j,s in enumerate(prior.SEEDS):
    file=prior.BASE/'clinical_mlp'/f'fold{fold}'/f'seed{s}.pt' if k==4 else base/f'inner{k}_seed{s}.pt'
    ck=torch.load(file,weights_only=True,map_location="cpu")
    assert ck['preprocessing']==stats
    net.load_state_dict(ck['state_dict'])
    z=net.encode(xx[held])
    p=net.head(z).flatten()+ck['center']
    assert np.allclose(z.numpy(),c['hidden'][held,j],atol=1e-5) and np.allclose(p.numpy(),c['prediction'][held,j],atol=1e-5)
 print('verified clinical fold',fold,flush=True)
print('audit_pass')
