import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def ablation():
    path = Path(__file__).resolve().parents[1] / "experiments/stage4/eeg_incremental_ablation/run_ablation.py"
    spec = importlib.util.spec_from_file_location("medley_ablation_test", path)
    mod = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "path", sys.path.copy())
        for name in ("run", "train", "data"):
            patch.delitem(sys.modules, name, raising=False)
        try:
            spec.loader.exec_module(mod)
        finally:
            for name in ("run", "train", "data"):
                sys.modules.pop(name, None)
    return mod


def test_cohort_permutation_only_uses_supplied_rows(ablation):
    cohort = np.repeat(["a", "b"], 10)
    rows = np.r_[0:8, 10:18]
    donors = ablation.permutation(rows, cohort, 57)
    np.testing.assert_array_equal(np.sort(donors), rows)
    np.testing.assert_array_equal(cohort[donors], cohort[rows])
    np.testing.assert_array_equal(donors, ablation.permutation(rows, cohort, 57))
    assert np.any(rows != donors)


@pytest.mark.parametrize("channels", [7, 20])
def test_controls_ignore_the_removed_modality(ablation, channels):
    eeg = torch.randn(2, channels, 128)
    clinical = torch.randn(2, 10, 8)
    c = ablation.model(channels, "clinical_residual").eval()
    e = ablation.model(channels, "eeg_residual").eval()
    torch.testing.assert_close(c(eeg, clinical), c(eeg + 100, clinical))
    torch.testing.assert_close(e(eeg, clinical), e(eeg, clinical + 100))
    torch.manual_seed(7)
    shuffled = ablation.model(channels, "shuffled_train").eval()
    torch.manual_seed(7)
    original = ablation.ResidualFusion(channels, False).eval()
    torch.testing.assert_close(shuffled(eeg, clinical), original(eeg, clinical))
