import io

import pytest
import torch
from codl.fusion.variants.concat_residual import ConcatVariant, METHODS


@pytest.mark.parametrize("channels", [7, 20])
@pytest.mark.parametrize("method", METHODS)
def test_variant_round_trip(channels, method):
    torch.manual_seed(7)
    model = ConcatVariant(channels, method)
    eeg = torch.randn(3, channels, 128)
    clinical = torch.randn(3, 10, 8)
    if method == "confidence_guided":
        context = torch.randn(3, 1, 1).expand(-1, 10, -1)
        clinical = torch.cat((clinical, context), dim=-1)
    prediction, aux = model(eeg, clinical, details=True)
    assert prediction.shape == (3,)
    assert torch.isfinite(prediction).all()
    if method in ("gated", "confidence_guided"):
        torch.testing.assert_close(aux["gate"], torch.full((3, 1), torch.sigmoid(torch.tensor(-1.)).item()))
    if method in ("channel_attention", "seed_attention"):
        weights = aux[method]
        assert weights.shape == (3, channels if method == "channel_attention" else 10)
        torch.testing.assert_close(weights.sum(1), torch.ones(3))
        if method == "seed_attention":
            torch.testing.assert_close(weights, torch.full_like(weights, 0.1))
    optimizer = torch.optim.AdamW(model.parameters())
    prediction.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    model.eval()
    checkpoint = io.BytesIO()
    torch.save(model.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored = ConcatVariant(channels, method).eval()
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    with torch.inference_mode():
        torch.testing.assert_close(restored(eeg, clinical), model(eeg, clinical), rtol=0, atol=0)
