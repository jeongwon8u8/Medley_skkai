import torch
from codl.fusion.residual_fusion import anchor,ResidualFusion

def test_anchor_moca_units():
    base=torch.tensor([10.,21.])
    torch.testing.assert_close(anchor(base,torch.zeros(2),5),base)
    torch.testing.assert_close(anchor(base,torch.tensor([2.,-1.]),5),torch.tensor([20.,16.]))
    assert ResidualFusion(7,attention=False)(torch.randn(2,7,128),torch.randn(2,10,8)).shape==(2,)


def test_clinical_anchor_unchanged_by_eeg_when_residual_is_zero():
    model=ResidualFusion(7).eval()
    c=torch.randn(2,10,8)
    base=torch.tensor([12.,23.])
    with torch.no_grad():
        model.head[-1].weight.zero_()
        for e in (torch.zeros(2,7,128),torch.randn(2,7,128)):
            torch.testing.assert_close(anchor(base,model(e,c),2.8),base)


def test_eeg_only_fit_ignores_clinical_inputs(tmp_path):
    import numpy as np
    import sys
    from pathlib import Path

    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments/stage4/cross_attention"))
    from train import eeg_only

    e=torch.arange(12*7*128,dtype=torch.float32).reshape(12,7,128)/1000
    c=torch.zeros(12,10,8)
    y=torch.linspace(12,24,12)
    baseline=torch.zeros(12)
    split=(np.arange(8),np.arange(8,10),np.arange(10,12))
    a,b=tmp_path/"a",tmp_path/"b"
    a.mkdir(); b.mkdir()
    eeg_only((e,c,y,baseline),split,a)
    eeg_only((e,c+100,y,baseline+100),split,b)
    with np.load(a/"ridge.npz") as first,np.load(b/"ridge.npz") as second:
        np.testing.assert_array_equal(first["weight"],second["weight"])
        np.testing.assert_array_equal(first["bias"],second["bias"])
