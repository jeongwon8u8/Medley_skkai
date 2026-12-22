"""Post hoc stress test for Iowa to PD. Restore source anchor since only test outputs were archived."""

import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fit import clinical_fit
from sklearn.linear_model import Ridge
from study import modules, standardize, study


def one(job):
    data, f = job
    torch.set_num_threads(1)
    _, uid, arrays, c, y, folds, g = study(data)
    t, v, _ = folds[f]
    source = t[g[t] == "iowa"]
    stop = v[g[v] == "iowa"]
    target = np.flatnonzero(g == "pd_eeg")
    order = np.r_[source, stop, target]
    tr, va, te = np.split(np.arange(len(order)), [len(source), len(source) + len(stop)])
    labels = torch.full((len(order),), torch.nan)
    labels[: len(tr) + len(va)] = torch.Tensor(y[np.r_[source, stop]])
    mod = modules(data)
    cache = data / f"locked/iowa_{f}_base.npz"
    if not cache.exists():
        cache = data / f"candidate/iowa_{f}_base.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["uid"], uid[order])
            np.testing.assert_array_equal(z["n"], [len(tr), len(va)])
            b = torch.Tensor(z["anchor"])
        h = torch.empty((len(order), 0))  # ridge ignores hidden features
    else:
        h, b, _ = clinical_fit(mod, c[order], labels, tr, va, te)
    original = (
        pd.read_csv(data / f"locked/iowa_{f}.csv")
        .set_index("subject_uid")
        .loc[uid[target]]
    )
    np.testing.assert_allclose(b[te], original.clinical, atol=5e-6)
    rows = []
    results = {}
    for ch in [7, 20]:
        raw = arrays[ch][order].reshape(len(order), -1)
        x = torch.Tensor(standardize(raw, tr))
        p, alpha, w, bias = mod[3].ridge((x, h, labels, b), (tr, va, te))
        np.testing.assert_allclose(p, original["ridge" + str(ch)], atol=5e-6)
        x = x.numpy().astype(float)
        r = (labels - b).numpy()
        check = Ridge(alpha=alpha, solver="svd").fit(x[tr], r[tr])
        q = b[te].numpy() + check.predict(x[te])
        np.testing.assert_allclose(q, p, atol=1e-6)
        bounded = np.clip(x[te], x[tr].min(0), x[tr].max(0))
        alt = b[te].numpy() + bounded @ w + bias
        results[ch] = np.stack([p, alt])
        rows.append(
            {
                "fold": f,
                "ch": ch,
                "alpha": alpha,
                "min_sd": raw[tr].astype(float).std(0).min(),
                "z_train": abs(x[tr]).max(),
                "z_val": abs(x[va]).max(),
                "z_target": abs(x[te]).max(),
                "svd_max_diff": abs(q - p).max(),
                "mae": abs(p - y[target]).mean(),
                "sensitivity_mae": abs(alt - y[target]).mean(),
                "max_abs_correction": abs(p - b[te].numpy()).max(),
            }
        )
    return rows, results


if __name__ == "__main__":
    data, out = map(Path, sys.argv[1:])
    out.mkdir(parents=True, exist_ok=False)
    with get_context("spawn").Pool(4) as pool:
        runs = pool.map(one, [(data, f) for f in range(1, 6)])
    pd.DataFrame([r for rows, _ in runs for r in rows]).to_csv(
        out / "drift.csv", index=False
    )
    _, _, _, _, y, _, g = study(data)
    rows = []
    for ch in (7, 20):
        for policy, p in zip(
            ["original", "source_range"],
            np.mean([vals[ch] for _, vals in runs], axis=0),
        ):
            err = p - y[g == "pd_eeg"]
            rows.append(
                {
                    "ch": ch,
                    "policy": policy,
                    "mae": abs(err).mean(),
                    "bias": err.mean(),
                    "rmse": np.sqrt((err**2).mean()),
                    "outside": int(((p < 0) | (p > 30)).sum()),
                }
            )
    pd.DataFrame(rows).to_csv(out / "sensitivity.csv", index=False)
    print(pd.DataFrame(rows))
