"""Run EEG incremental residual controls and locked perturbations."""
from pathlib import Path
import sys,random,time
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"fusion_10seed"))
import run as prior
from codl.fusion.residual_fusion import ResidualFusion
from codl.fusion.eeg_tokenizer import EEGTokenizer
from codl.fusion.clinical_tokenizer import ClinicalTokenizer
from evaluation_state import atomic_directory,experiment_lock,save_json,sha256

OUT=prior.OUT.parent/"eeg_incremental_ablation_v1"
MODES=("clinical_residual","eeg_residual","shuffled_train","eeg_residual_mlp")
CH=(7,20)
SEEDS=prior.SEEDS
SHUFFLE=tuple(range(301,311))
BINS=(0,21,26,31)

class Control(ResidualFusion):
    def __init__(self,ch,method):
        super().__init__(ch,False)
        self.method=method
        if method=="clinical_residual": del self.eeg
        if method=="eeg_residual": del self.clinical
        if method!="shuffled_train":
            self.head[0]=nn.Linear(32,64)

    def forward(self,e,c):
        if self.method=="shuffled_train": return super().forward(e,c)
        token=self.clinical(c) if self.method=="clinical_residual" else self.eeg(e)
        return self.head(token.mean(1)).squeeze(-1)

class ResidualMLP(nn.Module):
    def __init__(self,ch):
        super().__init__()
        self.tokenizer=EEGTokenizer(ch)
        self.head=nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def forward(self,e,c):
        return self.head(self.tokenizer(e).mean(1)).squeeze(-1)

def model(ch,method):
    return ResidualMLP(ch) if method=="eeg_residual_mlp" else Control(ch,method)

def permutation(rows,cohort,seed):
    rng=np.random.default_rng(seed)
    donors=rows.copy()
    for group in np.unique(cohort[rows]):
        mask=cohort[rows]==group
        donors[mask]=rng.permutation(rows[mask])
    assert np.array_equal(cohort[rows],cohort[donors])
    return donors

def pretrained(ch,fold,seed):
    previous=prior.OLD/"validation" if seed in prior.OLD_SEEDS else prior.OUT/"validation"
    return previous/prior.key(ch,fold,"concat_residual",seed)/"checkpoint.pt"

def validation(ch,fold,method,seed):
    return OUT/f"validation/{ch}ch/fold{fold}/{method}/seed{seed}"

def init():
    OUT.mkdir(mode=0o700,exist_ok=True)
    source=prior.read(prior.OUT/"manifest.json")
    old,prov=prior.old_inventory()
    assert source["existing"]==old and source["provenance"]==prov
    committed=prior.read(prior.OUT/"evaluation/integrity.json")
    for ch in CH:
        for fold in range(1,6):
            for seed in SEEDS:
                p=pretrained(ch,fold,seed)
                k=prior.key(ch,fold,"concat_residual",seed)
                digest=old[k]["hashes"]["checkpoint.pt"] if seed in prior.OLD_SEEDS else committed["new"][k]["checkpoint.pt"]
                assert sha256(p)==digest
    ref={}
    for ch in CH:
        p=prior.OUT/f"evaluation/predictions/ensemble_10seed/{ch}ch.csv"
        ref[str(p)]=sha256(p)
    identity=dict(sources={str(Path(__file__).resolve()):sha256(Path(__file__))},references=ref,
        inputs=prov["original_provenance"],seeds=list(SEEDS),shuffle_seeds=list(SHUFFLE),bins=list(BINS),
        shuffle_training="cohort within outer train, fixed donor map using 10000+fusion seed, original val/test",
        error_bins="clinical absolute error at least 3; MoCA [0,21),[21,26),[26,31)",
        statistics="six main paired comparisons per channel and cohort; perturbation separate")
    p=OUT/"plan.json"
    if p.exists(): assert prior.read(p)==identity
    else: save_json(p,identity)

def train(ch):
    assert prior.read(OUT/"plan.json")["sources"][str(Path(__file__).resolve())]==sha256(Path(__file__))
    w=OUT/f"worker{ch}"; w.mkdir(exist_ok=True)
    with experiment_lock(w):
        ref=prior.references(ch)
        for fold in range(1,6):
            x,_,split,scale=prior.check_fold(ch,fold,ref)
            for method in MODES:
                prior.variants.original.ResidualFusion=lambda channels,attention: model(channels,method)
                for seed in SEEDS:
                    dest=validation(ch,fold,method,seed)
                    if not dest.exists():
                        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                        values=x
                        if method=="shuffled_train":
                            tr=split[0]
                            eeg=x[0].clone()
                            eeg[tr]=x[0][permutation(tr,ref[1],10000+seed)]
                            values=(eeg,*x[1:])
                        started=time.perf_counter()
                        with atomic_directory(dest) as stage:
                            prior.variants.original.fit(values,split,ch,method,seed,scale,stage)
                            save_json(stage/"time.json",dict(seconds=time.perf_counter()-started))
                            save_json(stage/"integrity.json",{n:sha256(stage/n) for n in ("checkpoint.pt","validation.json","time.json")})
                        print(ch,fold,method,seed,flush=True)
                    for n,h in prior.read(dest/"integrity.json").items():
                        assert sha256(dest/n)==h

def main():
    torch.set_num_threads(1)
    if sys.argv[1]=="init": init()
    elif sys.argv[1]=="train": train(int(sys.argv[2]))
    else:
        from evaluate_ablation import evaluate
        with experiment_lock(OUT): evaluate()

if __name__=="__main__": main()
