import pytest
import torch
from codl.fusion.clinical_tokenizer import ClinicalTokenizer

def test_independent_ordered_seed_projection():
    model=ClinicalTokenizer().eval()
    x=torch.randn(2,10,8)
    old=model(x)
    with torch.no_grad():
        model.projections[4].weight.add_(torch.randn(32,8))
    new=model(x)
    assert new.shape==(2,10,32)
    assert (old[:,4]-new[:,4]).abs().sum()>0
    torch.testing.assert_close(old[:,:4],new[:,:4])
    torch.testing.assert_close(old[:,5:],new[:,5:])
    with pytest.raises(ValueError): model(x[:,:9])
    with pytest.raises(ValueError): model(x*float("nan"))
    with pytest.raises(ValueError): model(x*float("inf"))
