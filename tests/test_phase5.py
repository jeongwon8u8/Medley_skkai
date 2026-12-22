"""Small algebraic tests, not study data."""

import json
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
import pytest
from codl.fusion.montage import fit, decisions, predict

C = json.loads(
    (
        Path(__file__).resolve().parents[1]
        / "experiments/stage4/novel_fusion/phase5.json"
    ).read_text()
)


def arrays():
    rng = np.random.default_rng(16)
    return (
        rng.normal(size=(40, 30)),
        rng.normal(size=(40, 3)),
        rng.normal(size=24),
        rng.normal(size=8),
    )


def test_gram_width_and_df():
    x, c, r, v = arrays()
    runs, _, ref, _ = fit(x, c, r, v, 300, C)
    for k in ["gram", "dimension", "matched", "transfer"]:
        assert_allclose(runs[k][0].prediction, runs["dual"][0].prediction)
    more = np.column_stack([x, x, x])
    other, trace, _, _ = fit(more, c, r, v, 900, C, ref)
    assert_allclose(
        [a["df"] for a in trace if a["model"] == "matched"], ref["df"], atol=1e-7
    )
    assert_allclose(runs["dual"][0].meta["df"], other["transfer"][0].meta["df"])
    assert_allclose(
        runs["dual"][0].prediction, other["dimension"][0].prediction, atol=1e-8
    )
    assert_allclose(
        other["gram"][0].prediction, other["dimension"][0].prediction, atol=1e-8
    )


def test_holdout_isolation_and_export():
    x, c, r, v = arrays()
    runs, _, _, state = fit(x, c, r, v, 25, C)
    x[33:] += 9
    c[33:] *= -2
    new, _, _, _ = fit(x, c, r, v, 25, C)
    for name, (m, loss) in runs.items():
        assert_allclose(new[name][1], loss)
        assert_allclose(m.w, new[name][0].w)
        p, _, _ = predict(
            dict(state, w=m.w, u=m.u, bias=r.mean()), x[:33], c[:33], np.zeros(33)
        )
        assert_allclose(p, m.prediction[:33], atol=1e-8)
    for key in ("fixed", "fixed_group", "fixed_limit"):
        assert_allclose(runs[key][0].w, runs["ridge"][0].w)
    assert runs["group"][1] <= runs["dual"][1]
    with pytest.raises(ValueError):
        predict(dict(state, w=m.w, u=m.u), x, c, np.zeros((40, 1)))


def test_simple_decision():
    base = np.ones((2, 5))
    scores = dict(ridge=base, fixed=base - 0.03, dual=base - 0.035, group=base - 0.039)
    assert decisions(scores, C)[0] == "fixed"
    scores["group"] = base - 0.06
    assert decisions(scores, C)[0] == "group"
    scores["group"][1] += 1
    assert decisions(scores, C)[0] == "fixed"
    assert decisions(dict(ridge=base, fixed=base - 0.005), C)[0] == "ridge"
