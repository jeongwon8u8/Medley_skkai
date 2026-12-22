import numpy as np
from numpy.testing import assert_allclose
from codl.fusion.structured import (
    metric_ridge,
    matched,
    graph_transform,
    cohort_fit,
    products,
    selective,
    montage_blocks,
    candidates,
)


def inputs():
    # Algebraic fixtures only. No synthetic study outcomes are reported.
    g = np.random.default_rng(39)
    c = g.normal(size=(30, 3))
    return c @ g.normal(size=(3, 16)) + g.normal(size=(30, 16)), c, g.normal(size=24)


def test_pair_objective():
    x, c, y = inputs()
    m = matched(c[:24], 3)
    assert_allclose(m.sum(1), 0, atol=1e-12)
    i, j = np.where(np.triu(m, 1) < 0)
    scale = np.sqrt(24 / (2 * len(i)))
    z = np.column_stack((x, np.ones(len(x))))
    a = np.vstack((z[:24], scale * (z[i] - z[j])))
    b = np.r_[y, scale * (y[i] - y[j])]
    coef = np.linalg.solve(a.T @ a + np.diag([2] * 16 + [0]), a.T @ b)
    p, df = next(metric_ridge(x, y, [2], np.eye(24) + m))
    assert_allclose(p, z @ coef)
    assert 1 < df < 17


def test_graph_penalty():
    x, _, y = inputs()
    z = graph_transform(x, ["L", "R"], [("L", "R")], 0.5)
    w = x - x[:24].mean(0)
    pen = np.kron([[1.5, -0.5], [-0.5, 1.5]], np.eye(8))
    coef = np.linalg.solve(w[:24].T @ w[:24] + pen, w[:24].T @ y)
    assert_allclose(next(metric_ridge(z, y, [1]))[0], w @ coef + y.mean())


def test_group_solution():
    x, _, y = inputs()
    g = np.array(["pd_eeg"] * 12 + ["iowa"] * 12)
    assert_allclose(cohort_fit(x, y, g, 2, False)[0], next(metric_ridge(x, y, [2]))[0])
    p, _, q = cohort_fit(x, y, g, 2, True)
    loss = ((y - p[:24]) ** 2).reshape(2, 12).mean(1)
    assert 0 < q < 1 and abs(loss[0] - loss[1]) < 1e-4


def test_inductive():
    x, c, y = inputs()
    cfg = dict(
        ridge_logspace=[0, 0, 1],
        rank=3,
        attenuation=[0.5],
        scales=[1],
        neighbors=2,
        strength=[0.5],
        edges=[["a", "b"]],
    )

    def run():
        return {
            k: p[:25]
            for k, p, _ in candidates(
                x, c, np.array(["pd_eeg", "iowa"] * 12), y, cfg, ["a", "b"]
            )
        }

    before = run()
    x[25:] += 15
    c[25:] -= 5
    after = run()
    assert len(before) == 10
    for k in before:
        assert_allclose(before[k], after[k], atol=1e-9)
    a, b = products(x, c, 24, 3)
    assert a.shape == (30, 9) and b.shape == (30, 12)
    for _, _, gate in selective(x, c, 24, 2):
        assert min(gate) >= 0 and max(gate) <= 1


def test_montage():
    x, _, _ = inputs()
    t = x.reshape(30, 4, 4)
    a, b, extra = montage_blocks(t[:, [3, 1]], t, ["d", "b"], list("abcd"))
    assert_allclose(a, t[:, [3, 1]].reshape(30, 8))
    assert_allclose(b, 0)
    assert_allclose(extra, t[:, [0, 2]].reshape(30, 8))
