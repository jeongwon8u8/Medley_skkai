"""Contract, symbolic shape and configured action-grid tests. No patient simulation."""
import json
from pathlib import Path

import pytest
import torch

from codl.fusion import novel
from codl.fusion.residual_fusion import ResidualFusion

CONFIG = json.loads((Path(__file__).resolve().parents[1] /
                     "experiments/stage4/novel_fusion/config.json").read_text())
GRID = torch.tensor(CONFIG["training"]["grid"])


def test_seed_and_rank_contract():
    assert CONFIG["pilot"] == CONFIG["expanded"][:3] == [7, 17, 27]
    assert len(CONFIG["expanded"]) == 10
    assert novel.pca_cap(134, 896) == 133
    assert [d for d in CONFIG["pca"] if d <= 133] == [128, 64, 32]
    assert set(CONFIG["factorial"].values()) == {
        "original_gain", "original_huber", "linear_gain", "linear_huber"}


@pytest.mark.parametrize("channels", [7, 20])
def test_symbolic_heads(channels):
    with torch.device("meta"):
        hidden = torch.empty(16, 10, 8)
        eeg = torch.empty(16, channels, 128)
        net = novel.FlatHead(channels * 128)
        assert net(eeg.flatten(1), hidden).shape == (16,)
        assert sum(p.numel() for p in net.parameters()) == (channels * 128 + 1)*64 + 65*32 + 33
        concat = ResidualFusion(channels, False)
        assert sum(p.numel() for p in concat.parameters()) == {7: 13953, 20: 14369}[channels]


def test_grid_telescopes_and_is_monotone():
    # Exact identity at the configuration's own action knots.
    g = novel.gain_targets(GRID, GRID)
    assert (g.abs() <= 1).all()
    assert (g.diff(dim=1) <= 0).all()
    assert torch.equal((g * GRID.diff()).sum(1), (GRID-GRID[0]).abs() - (GRID-GRID[-1]).abs())


def test_decision_symmetry_and_abstention():
    cfg = CONFIG["training"]
    d = novel.decide(GRID, GRID, cfg["temperature"], cfg["penalty"])
    assert torch.equal(d, -d.flip(0))
    assert torch.equal(d, GRID)
    assert not novel.decide(GRID, GRID, cfg["temperature"], 1.).any()


@pytest.mark.parametrize("loss", CONFIG["losses"])
def test_objective_gradient_on_action_grid(loss):
    score = GRID.clone().requires_grad_()
    value = novel.objective(score, GRID, 1., loss, GRID, CONFIG["training"]["temperature"])
    value.backward()
    assert torch.isfinite(value) and torch.isfinite(score.grad).all()
