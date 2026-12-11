import pytest
import torch
from codl.fusion.residual_fusion import ResidualFusion

@pytest.mark.parametrize("channels",[7,20])
def test_parallel_shapes_and_gradients(channels):
    torch.manual_seed(7)
    model=ResidualFusion(channels).eval()
    e=torch.randn(3,channels,128)
    c=torch.randn(3,10,8)
    p,d=model(e,c,details=True)
    assert p.shape==(3,)
    assert model.eeg(e).shape==(3,channels,32)
    assert d["eeg_to_clinical"].shape==(3,4,channels,10)
    assert d["clinical_to_eeg"].shape==(3,4,10,channels)
    p.square().mean().backward()
    for direction in (model.block.eeg_to_clinical,model.block.clinical_to_eeg):
        for module in (direction.attention,direction.ffn):
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
    assert not torch.equal(model(e+torch.randn_like(e),c),p)
    assert not torch.equal(model(e,c+torch.randn_like(c)),p)
