import numpy as np
import pytest
import torch

from codl.fusion.paired import Select, compare, contributions, crossfit, tuned


@pytest.mark.parametrize("channels", [7, 20])
def test_channel_controls(channels):
    torch.manual_seed(2)
    c = torch.randn(8, 3)
    part = torch.randn(8, channels)
    mod = Select(3, channels)
    delta, w = mod(c, part)
    torch.testing.assert_close(delta, torch.zeros(8))
    torch.testing.assert_close(w, torch.ones_like(part))
    delta.square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in mod.parameters())
    with torch.no_grad():
        mod.gate[-1].weight.normal_()
    delta, w = mod(c, part)
    torch.testing.assert_close(w.sum(1), torch.full((8,), float(channels)))
    assert not torch.allclose(w, mod(c.flip(0), part)[1])


def test_holdout_isolation():
    r = np.random.default_rng(0)
    e, c, y = r.normal(size=(50, 21)), r.normal(size=(50, 3)), r.normal(size=50)
    tr, va, te = np.arange(30), np.arange(30, 40), np.arange(40, 50)
    cfg = {
        "head_lr": 0.001,
        "weight_decay": 0.01,
        "clip": 1.0,
        "batch_size": 32,
        "epochs": 2,
        "patience": 5,
    }
    args = (tr, va, te, 7, 1, cfg, [0.1, 10.0])
    pred, _, _ = compare(e, c, y, *args)
    y[te] += 100
    changed, _, _ = compare(e, c, y, *args)
    for k in pred:
        np.testing.assert_allclose(pred[k], changed[k])
    c[te] += 8
    np.testing.assert_allclose(pred["EEG"], compare(e, c, y, *args)[0]["EEG"])
    model, z = tuned(e, y, tr, va, [1.0])
    np.testing.assert_allclose(
        contributions(model, z, 7).sum(1) + model.intercept_, model.predict(z)
    )
    before = crossfit(e, y, tr, 7, 1, [0.1, 10.0])[0][0]
    y[0] += 50
    assert before == crossfit(e, y, tr, 7, 1, [0.1, 10.0])[0][0]
