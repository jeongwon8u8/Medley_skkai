"""Run in approved storage only. Input arrays are aligned by upstream verified patient order."""

import sys
from pathlib import Path
from itertools import combinations
from math import factorial
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits


def run(path, out):
    out = Path(out)
    out.mkdir(exist_ok=False)
    rng = np.random.default_rng(7)
    with np.load(path, allow_pickle=False) as cache:
        z = dict(cache)
    x, s, y = z["lead"], z["spectral"], z["y"]
    assert x.shape == (210, 20, 128) and len(set(z["uid"])) == 210
    assert np.all((z["role"] == 2).sum(0) == 1) and z["role"].shape == (5, 210)
    assert np.isfinite(x).all() and np.isfinite(s).all()
    records = []
    effects = []
    for f, role in enumerate(z["role"]):
        tr, va, te = [np.flatnonzero(role == k) for k in range(3)]
        assert list(map(len, [tr, va, te])) == [134, 34, 42]
        c, b, h = z["clinical"][f], z["anchor"][f], z["hidden"][f]
        assert c.shape == (210, 4) and b.shape == (210,)

        def scale(a):
            return StandardScaler().fit(a[tr]).transform(a)

        X = scale(x.reshape(210, -1))
        S = scale(s)
        C = scale(c)
        H = scale(h)

        def fit(a, t):
            candidates = [
                Ridge(alpha=idx, solver="cholesky").fit(a[tr], t[tr])
                for idx in np.logspace(-3, 5, 13)
            ]
            return min(
                candidates, key=lambda m: np.abs(t[va] - m.predict(a[va])).mean()
            )

        def score(name, p):
            records.extend((f, i, name, y[i], v) for i, v in zip(te, p, strict=True))

        def effect(name, v):
            effects.extend((f, i, name, w) for i, w in zip(te, v, strict=True))

        def predict(name, a, anchor=0):
            base = np.broadcast_to(anchor, y.shape)
            reg = fit(a, y - base)
            score(name, base[te] + reg.predict(a[te]))
            return reg

        for name, a in [
            ("clinical", C),
            ("lead", X),
            ("spectral", S),
            ("direct", np.c_[C, X]),
        ]:
            predict(name, a)
        score("anchor", b[te])
        for name, a in [
            ("hidden", H),
            ("full", np.c_[H, X]),
            ("spectral_res", S),
            ("both", np.c_[S, X]),
        ]:
            predict(name, a, b)
        reg = predict("lead_res", X, b)
        for key, matrix, offset in [
            ("clinical", C, 0),
            ("lead", X, 0),
            ("direct", np.c_[C, X], 0),
            ("lead_res", X, b),
            ("hidden", H, b),
            ("full", np.c_[H, X], b),
        ]:
            projection = PCA(4, svd_solver="full").fit(matrix[tr])
            predict("matched_" + key, scale(projection.transform(matrix)), offset)
        pred = reg.predict(X[te])
        score("mean", b[te] + reg.predict(np.zeros_like(X[te])))
        shuffled = X.copy()
        shuffled[tr] = X[rng.permutation(tr)]
        predict("shuffle", shuffled, b)
        ortho = Ridge(alpha=1).fit(C[tr], X[tr])
        predict("orthogonal", scale(X - ortho.predict(C)), b)

        def perm(name, a, model, j, t):
            u = a[te].copy()
            base = np.abs(t[te] - model.predict(u))
            changes = []
            for _ in range(20):
                u[:, j] = a[rng.permutation(te), j]
                changes.append(np.abs(t[te] - model.predict(u)) - base)
            effect(name, np.mean(changes, axis=0))

        for j in range(20):
            sl = slice(128 * j, 128 * (j + 1))
            predict("drop_ch" + str(j), np.delete(X, sl, axis=1), b)
            perm("perm_ch" + str(j), X, reg, sl, y - b)
            effect("abs_shap_ch" + str(j), np.abs(X[te, sl] @ reg.coef_[sl]))
            effect(
                "coef_l2_ch" + str(j), np.full(len(te), np.linalg.norm(reg.coef_[sl]))
            )
        pca = PCA(n_components=32, svd_solver="full").fit(X[tr])
        pc = pca.transform(X)
        for idx, u in [(0, 8), (8, 32)]:
            effect(
                "pc" + str(idx),
                abs(pc[te, idx:u] @ (pca.components_[idx:u] @ reg.coef_)),
            )
        effect(
            "tail", abs(pred - reg.intercept_ - pc[te] @ (pca.components_ @ reg.coef_))
        )

        # Exact interventional SHAP for a supplied frozen clinical ensemble, using train background.
        def anchor(a):
            for layer in range(3):
                w, d = z["w" + str(layer)][f], z["d" + str(layer)][f]
                a = (
                    np.einsum("ni,sij->snj", a, w)
                    if layer == 0
                    else np.einsum("sni,sij->snj", a, w)
                ) + d[:, None, :]
                if layer < 2:
                    a = np.maximum(a, 0)
            return a.mean(0).ravel()

        if "w0" in z:
            np.testing.assert_allclose(anchor(c[te]), b[te], atol=1e-5)
            values = {}
            for mask in range(16):
                a = np.where((1 << np.arange(4)) & mask, c[te, None, :], c[None, tr, :])
                values[mask] = anchor(a.reshape(-1, 4)).reshape(len(te), -1).mean(1)
            for j in range(4):
                bit = 1 << j
                phi = sum(
                    factorial(k.bit_count())
                    * factorial(3 - k.bit_count())
                    / 24
                    * (values[k | bit] - values[k])
                    for k in range(16)
                    if not k & bit
                )
                effect("anchor_shap" + str(j), abs(phi))
                changes = []
                for _ in range(20):
                    u = c[te].copy()
                    u[:, j] = c[rng.permutation(te), j]
                    changes.append(abs(y[te] - anchor(u)) - abs(y[te] - b[te]))
                effect("anchor_perm" + str(j), np.mean(changes, axis=0))
        cr = fit(C, y)
        for j in range(4):
            predict("drop_c" + str(j), np.delete(C, j, axis=1))
            perm("perm_c" + str(j), C, cr, j, y)
            effect("std_coef" + str(j), np.full(len(te), cr.coef_[j] / y[tr].std()))
            effect("linear_abs_shap" + str(j), abs(C[te, j] * cr.coef_[j]))
        for j, k in combinations(range(4), 2):
            predict(f"interaction{j}{k}", np.c_[C, scale((C[:, j] * C[:, k])[:, None])])
        controls = {
            "full": X,
            "random": scale(rng.normal(size=X.shape)),
            "pc": scale(pc),
        }
        controls.update({f"ch{j}": X[:, 128 * j : 128 * (j + 1)] for j in range(20)})
        for j, t in enumerate(s.T):
            effect(f"target_{j}", t[te])
            effect(f"mean_{j}", np.full(len(te), t[tr].mean()))
            for name, a in controls.items():
                for kind, m in [
                    ("ols", LinearRegression().fit(a[tr], t[tr])),
                    ("ridge", fit(a, t)),
                ]:
                    effect(f"{kind}_{name}_{j}", m.predict(a[te]))
    df = pd.DataFrame(records, columns=["fold", "row", "model", "y", "pred"])
    df["ae"] = abs(df.y - df.pred)
    ef = pd.DataFrame(effects, columns=["fold", "row", "feature", "value"])
    for frame in [df, ef]:
        frame["cohort"] = z["cohort"][frame.row]
    df.to_csv(out / "private_predictions.csv", index=False)
    ef.to_csv(out / "private_effects.csv", index=False)
    probes = []
    for group, ids in [("all", np.arange(210))] + [
        (k, np.flatnonzero(z["cohort"] == k)) for k in np.unique(z["cohort"])
    ]:
        df[df.row.isin(ids)].groupby("model").ae.mean().to_csv(out / f"mae_{group}.csv")
        a = ef[ef.row.isin(ids)].pivot(index="row", columns="feature", values="value")
        a.mean().to_csv(out / f"effects_{group}.csv")
        for key in a:
            if key.startswith(("ols_", "ridge_", "mean_")):
                t = a["target_" + key.split("_")[-1]]
                p = a[key]
                probes.append(
                    (
                        group,
                        key,
                        1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum(),
                        abs(t - p).mean(),
                        t.corr(p, method="spearman"),
                    )
                )
    pd.DataFrame(probes, columns=["group", "probe", "r2", "mae", "rho"]).to_csv(
        out / "probes.csv", index=False
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run(*sys.argv[1:])
