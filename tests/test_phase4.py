import numpy as np
from numpy.testing import assert_allclose
from codl.fusion.interaction_audit import (
    Residual,
    center,
    permute,
    channel_basis,
    clinical_basis,
)


def fixture():
    rng = np.random.default_rng(11)
    return rng.normal(size=(36, 20)), rng.normal(size=(36, 6)), rng.normal(size=24)


def test_penalty_and_trace():
    x, z, r = fixture()
    model = Residual(x, r, 4)
    est = model.fit(z, 3, 5, profile=[1, 2, 0.5], ratio=1, mode="toward")
    j = center(np.column_stack((x, z)), 24)[:24]
    prior = np.linalg.solve(j[:, :20].T @ j[:, :20] + 4 * np.eye(20), j[:, :20].T)
    pen = np.diag([6] * 20 + [5, 10, 2.5] * 2)
    matrix = np.linalg.solve(
        j.T @ j + pen, j.T + np.vstack((3 * prior, np.zeros((6, 24))))
    )
    assert_allclose(np.r_[est.w, est.u], matrix @ r)
    assert_allclose(est.meta["df"], 1 + np.trace(j @ matrix))
    assert_allclose(model.matched(est.meta["df"]).meta["df"], est.meta["df"])


def test_fixed_and_inference():
    x, z, r = fixture()
    model = Residual(x, r, 4)
    fixed = model.fit(z, 4, 2, mode="fixed")
    assert_allclose(fixed.main, model.ref.main)
    assert_allclose(fixed.w, model.ref.w)
    changed = z.copy()
    changed[24:] = changed[24:][::-1]
    p = model.apply(fixed, changed)
    assert_allclose(p.prediction[:24], fixed.prediction[:24])
    assert_allclose(p.main, fixed.main)
    assert_allclose(p.delta[24:], fixed.delta[24:][::-1])
    assert_allclose(model.fit(z, 4, 2, mode="interaction").w, 0)


def test_large_montage_small_penalty():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(144, 2560))
    z = rng.normal(size=(144, 24))
    r = rng.normal(size=134)
    fit = Residual(x, r, 10000).fit(z, 0.1, 0.1)
    assert_allclose(center(x, 134) @ fit.w + r.mean(), fit.main, atol=1e-6)


def test_shuffle_blocks():
    c = np.arange(108).reshape(36, 3)
    groups = np.arange(36) % 2
    changed = permute(
        c, groups, [np.arange(12), np.arange(12, 24)], np.random.default_rng(9)
    )
    assert np.array_equal(c[24:], changed[24:])
    assert np.all(c[:24, 0] != changed[:24, 0])
    for start in (0, 12):
        for g in (0, 1):
            ids = np.arange(start + g, start + 12, 2)
            assert sorted(map(tuple, c[ids])) == sorted(map(tuple, changed[ids]))


def test_basis_inductive():
    x, z, _ = fixture()

    def compute():
        return np.column_stack(
            [channel_basis(x.reshape(36, 5, 4), 24), clinical_basis(x, z[:, :3], 24)]
        )

    before = compute()
    x[25:] *= 30
    z[25:] += 20
    assert_allclose(before[:25], compute()[:25])
