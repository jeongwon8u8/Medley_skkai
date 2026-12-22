"""Algebraic checks, never used to estimate study performance."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from codl.fusion import kernel_residual as kr


def fixture():
    rng = np.random.default_rng(17)
    return rng.normal(size=(28, 896)), rng.normal(size=(28, 3)), rng.normal(size=22)


def test_dual_equals_primal_and_trace():
    x, z, r = fixture()
    x = x[:, :12]
    p, d, info = kr.dual(x, z, r, 5, 11)
    a = kr.center(np.column_stack([x, z]), len(r))
    hat = a @ np.linalg.solve(
        a[:22].T @ a[:22] + np.diag([5] * 12 + [11] * 3), a[:22].T
    )
    assert_allclose(p, r.mean() + hat @ r)
    assert_allclose(info["df"], 1 + np.trace(hat[:22]))
    p, d, _ = kr.dual(x, z, r, 5, 11, True)
    assert_allclose(p - d, kr.smoother(kr.gram(a[:, :12], 22), r, 5)[0])


def test_train_only():
    x, c, r = fixture()

    def result():
        out = kr.projections(x, c, r)
        for k, z, _ in kr.adaptive(x, c, r):
            out[k] = z
        for k, z in kr.mixtures(x, c, len(r), 0.2).items():
            assert_allclose(np.diag(z)[:22].mean(), 1)
            assert_allclose(z[:22].mean(0), 0, atol=1e-10)
            assert np.linalg.eigvalsh(z).min() > -1e-8
            out[k] = z[:, :23]
        return {k: z[:23].copy() for k, z in out.items()}

    before = result()
    c[23:] += 10
    x[23:] *= -4
    for k, v in result().items():
        assert_allclose(v, before[k], atol=1e-10)


def test_gp_and_intervals():
    x, c, r = fixture()
    result, w = kr.uncertainty(x, r, np.ones(len(x)))
    gp, sd, var = result["gp"]
    k = kr.gram(x, len(r), True)
    assert_allclose(
        gp,
        r.mean() + k[:, :22] @ np.linalg.solve(k[:22, :22] + np.eye(22), r - r.mean()),
    )
    assert np.all((w >= 0) & (w <= 1)) and np.all(sd > 0)
    assert kr.interval_radius(np.arange(1, 35), np.ones(34), 0.9) == 32
    with pytest.raises(ValueError):
        kr.interval_radius(np.ones(4), np.ones(4), 0.95)
    stats = kr.interval_metrics(np.array([0, 2]), np.zeros(2), np.ones(2), 0.9)
    assert stats["coverage"] == 0.5
    assert_allclose(stats["score"], 12)


def test_alignment():
    x, _, _ = fixture()
    a = x.reshape(28, 7, 128)
    for m in kr.alignment(a, a[:, ::-1], list("abcdefg"), list("gfedcba")):
        assert_allclose(
            [m["exact"], m["cka"], m["cosine"], m["relative_l2"]], [1, 1, 1, 0]
        )
