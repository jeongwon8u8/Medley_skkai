"""v3 matched inner validation. No outer-test predictions."""

import sys
from itertools import product

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from deep_compare import partition
from model.data import X, cache, clinical, ids, work, y
from model.pipeline import save
from reference_data import directory, modules, root


def simple(m, a, b):
    feats, cols = m.extract_all(root, directory / "spectral.csv")
    Z = np.stack([feats[u] for u in ids])
    assert Z.shape == (210, 160)
    tr, va = partition(a)
    grid = [
        dict(kernel=k, C=c, epsilon=e, gamma=g)
        for k, c, e, g in product(
            ["linear", "rbf"], [0.1, 1, 10, 100], [0.1, 0.5, 1.0], ["scale", 0.01, 0.1]
        )
        if k != "linear" or g == "scale"
    ]
    _, params, _, _ = m.fit_select(SVR, grid, Z[tr], y[tr], Z[va], y[va])
    z = StandardScaler().fit(Z[a]).transform(Z)
    out = dict(
        mean=np.full(len(b), y[a].mean()),
        B2=SVR(**params).fit(z[a], y[a]).predict(z[b]),
    )
    c = clinical(a, np.r_[a, b])
    n = len(a)
    for name, drop in [
        ("clinicalRidge", []),
        ("withoutAge", [0]),
        ("withoutSex", [1]),
        ("withoutMotor", [2, 3]),
    ]:
        v = np.delete(c, drop, axis=1)
        out[name] = Ridge(10).fit(v[:n], y[a]).predict(v[n:])
    out["leadRidge"] = (
        Ridge(1e4)
        .fit(StandardScaler().fit(X[a]).transform(X[a]), y[a])
        .predict(StandardScaler().fit(X[a]).transform(X[b]))
    )
    return out


def geo(x):
    return np.exp(np.log(np.maximum(x, 1e-12)).mean(1))


def line(x, t, z):
    m, c = np.linalg.lstsq(np.c_[x, np.ones(len(t))], t, rcond=None)[0]
    return m * z + c


def v1(m, features, a, b):
    tr, va = partition(a)

    def score(key, t, q):
        band, order, k = key
        feat = features[band, order]
        x = m.crossfit_train_index(feat, t.tolist(), y[t], k)
        z = m.leapd_index(m.fit_leapd(feat, y[t], t.tolist(), k), feat, q.tolist())
        return line(x, y[t], z)

    key = min(
        product(m.BANDS, m.ORDERS, m.DIMS),
        key=lambda h: abs(score(h, tr, va) - y[va]).mean(),
    )
    return score(key, a, b)


def v2(m, features, a, b):
    # Independent per-channel search. Batch identical subspace fits across channels.
    best = np.full(20, -np.inf)
    train = np.empty((len(a), 20))
    test = np.empty((len(b), 20))
    for order, V in features.items():
        K = min(order - 1, 3)

        def apply(t, s):
            ds = []
            for group in [t[y[t] >= 26], t[y[t] < 26]]:
                v = V[group].transpose(1, 0, 2)
                mu = v.mean(1, keepdims=True)
                basis = np.linalg.svd(v - mu, full_matrices=False)[2][:, :K]
                z = V[s].transpose(1, 0, 2) - mu
                proj = z @ basis.transpose(0, 2, 1)
                ds.append(
                    np.stack(
                        [
                            np.linalg.norm(z - proj[:, :, :h] @ basis[:, :h], axis=2).T
                            for h in range(1, K + 1)
                        ],
                        -1,
                    )
                )
            return (ds[1] / (ds[0] + ds[1] + 1e-12)).reshape(
                len(s), 20, len(m.BANDS) * K
            )

        cf = np.empty((210, 20, len(m.BANDS) * K))
        for part in np.array_split(np.random.default_rng(0).permutation(a), 5):
            cf[part] = apply(np.setdiff1d(a, part), part)
        u = rankdata(cf[a], axis=0)
        t = rankdata(y[a])
        corr = ((u - u.mean(0)) * (t - t.mean())[:, None, None]).mean(0) / (
            t.std() * u.std(0)
        )
        k = np.argmax(corr, axis=1)
        ch = np.arange(20)
        rho = corr[ch, k]
        mask = rho > best
        best[mask] = rho[mask]
        train[:, mask] = cf[a][:, ch, k][:, mask]
        test[:, mask] = apply(a, b)[:, ch, k][:, mask]
    assert np.isfinite(best).all()
    return line(geo(train), y[a], geo(test))


def main(mode):
    m, n, s, _, _ = modules()
    if mode == "v1":
        assert (directory / "lpc_cache.npz").exists()
        u, f = m.load_lpc(root, directory)
        feats = {
            key: {ids.index(k): v for k, v in zip(u, val)} for key, val in f.items()
        }
    if mode == "v2":
        assert list(directory.glob("autocorr*.npz"))
        u, r = n.autocorr(root, directory, n.BANDS)
        r = r[[u.index(k) for k in ids]].reshape(210 * 20 * len(n.BANDS), -1)
        feats = {
            o: np.stack([n.lpc_from_r(v, o) for v in r]).reshape(210, -1, o)
            for o in n.ORDERS
        }
    for i in range(1, 6):
        for j in range(4):
            dest = work / f"{mode}_{i}_{j}.npz"
            if dest.exists():
                continue
            w = cache("inner01", i, j)
            a = w["a"]
            b = w["idx"]
            if mode == "simple":
                out = simple(s, a, b)
            elif mode == "v1":
                out = {"B1": v1(m, feats, a, b)}
            elif mode == "v2":
                out = {"B1paper": v2(n, feats, a, b)}
            else:
                raise ValueError(mode)
            save(dest, **out)
            print(mode, i, j, flush=True)


if __name__ == "__main__":
    main(sys.argv[2])
