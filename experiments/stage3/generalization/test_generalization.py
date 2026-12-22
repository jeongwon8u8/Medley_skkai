"""Synthetic protocol tests only."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit import transform
from patient_metrics import attach, draws, metrics, paired, validate
from suite import stack


def dummy():
    return pd.DataFrame(
        {
            "subject_uid": list("abcde"),
            "cohort": ["a", "b", "a", "a", "a"],
            "fold": [1, 2, 3, 4, 5],
            "target": [10, 20, 20, 22, 30],
            "a": [11, 18, 20, 25, 28],
        }
    )


def test_independent_rows():
    df = dummy()
    other = df.rename(columns={"a": "b"}).iloc[::-1].copy()
    assert (attach(df, other).b == df.a).all()
    with pytest.raises(ValueError):
        validate(pd.concat([df, df]))
    with pytest.raises(ValueError):
        attach(df, other.iloc[1:])
    for key in ("fold", "target", "cohort"):
        bad = other.copy()
        bad.loc[0, key] = bad.loc[1, key]
        with pytest.raises(ValueError):
            attach(df, bad)
    with pytest.raises(ValueError):
        validate(df.assign(a=np.inf))


def test_source_only():
    c = np.array([[12.0, 0, 3], [15, 1, 7], [41, 0, np.nan], [55, 1, 55]])
    before = transform(c, [0, 1])
    c[-1] = [15, 0, 2]
    assert (before[:3] == transform(c, [0, 1])[:3]).all()
    assert before[2, 2] == 0 and before[2, 3] == 1
    assert before[3, 2] == 25


def test_metrics():
    df = dummy()
    y, p = df.target.values, df.a.values
    mae, rmse, r2, r, rho, bias = metrics(y, p)
    np.testing.assert_allclose(
        [mae, rmse, r2, r, rho, bias],
        [
            1.6,
            np.sqrt(18 / 5),
            1 - 18 / np.sum((y - y.mean()) ** 2),
            np.corrcoef(y, p)[0, 1],
            spearmanr(y, p).statistic,
            0,
        ],
    )
    assert np.isnan(metrics(y, p * 0)[3:5]).all()


def test_bootstrap():
    df = dummy()
    idx = draws(df.cohort.to_numpy(), 100)
    assert idx.shape == (100, 5) and ((idx == 1).sum(1) == 1).all()
    df["b"] = df.a
    result = paired(df, ["a", "b"], idx)[0]
    assert result["p"] == 1 and result["lo"] == result["hi"] == 0
    df["a"] = df.target
    df["b"] = df.target + 1
    assert paired(df, ["a", "b"], idx)[0]["p"] == 2 / 32


def test_cross_fold_aggregation(tmp_path):
    ref = dummy().set_index("subject_uid").drop(columns=["a"])
    for k in range(1, 6):
        pd.DataFrame({"subject_uid": list("edca"), "a": k}).to_csv(
            tmp_path / f"b_{k}.csv", index=False
        )
    avg, match = stack(tmp_path, "b", ref)
    assert len(avg) == 4 and (avg.a == 3).all() and (match.a == match.fold).all()
    pd.DataFrame({"subject_uid": list("edcb"), "a": 5}).to_csv(
        tmp_path / "b_5.csv", index=False
    )
    with pytest.raises(ValueError):
        stack(tmp_path, "b", ref)
