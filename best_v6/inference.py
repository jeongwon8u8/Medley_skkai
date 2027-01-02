"""Patient-clustered MAE comparisons, exploratory and conditional on fitted models."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from model.data import boot, cache, groups, metrics, work, y

dest = Path("results")
cnn = ["B3", "B4_0", "B4_1", "B4_2", "B4_3"]


def holm(p):
    p = np.asarray(p)
    idx = p.argsort()
    adj = np.empty_like(p, dtype=float)
    adj[idx] = np.minimum(1, np.maximum.accumulate(p[idx] * np.arange(len(p), 0, -1)))
    return adj


def tests(diffs, planned):
    assert set(diffs) <= set(planned) and len(set(planned)) == len(planned)
    arr = np.stack(list(diffs.values())).T
    obs = np.abs(arr.sum(0))
    rng = np.random.default_rng(711)
    exceed = np.zeros(len(obs))
    for _ in range(100):
        signs = rng.choice([-1.0, 1.0], (1000, len(arr)))
        exceed += (abs(signs @ arr) >= obs - 1e-10).sum(0)
    p = dict(zip(diffs, (1 + exceed) / 100001))
    adj = holm([p.get(k, 1.0) for k in planned])
    ix = boot(groups)
    rows = []
    for k, v in zip(planned, adj):
        if k not in p:
            rows.append(dict(arm=k, status="pending"))
            continue
        x = diffs[k]
        lo, hi = np.quantile(x[ix].mean(1), [0.025, 0.975])
        rows.append(
            dict(
                arm=k,
                status="complete",
                patients=len(x),
                delta_mae=x.mean(),
                low95=lo,
                high95=hi,
                p_raw=p[k],
                p_holm=v,
                paired_dz=x.mean() / x.std(ddof=1) if x.std() > 1e-10 else 0,
            )
        )
    return pd.DataFrame(rows)


def predictions(i, j, done):
    w = cache("inner01", i, j)
    b = w["idx"]
    r = w["v"]
    base = y[b] - r
    tag = f"{i}_{j}.npz"
    data = {**np.load(work / ("controls_" + tag)), **np.load(work / ("train_" + tag))}
    pred = {k: base + v.mean(0) for k, v in data.items()}
    pred["anchor"] = base
    for key in ("simple", "v1", "v2"):
        pred.update(dict(np.load(work / (key + "_" + tag))))
    for k in done:
        pred[k] = np.mean(
            [np.load(work / f"cnn_{k}_{i}_{j}_{s}.npz")["p"] for s in range(3)], axis=0
        )
    assert all(v.shape == (42,) and np.isfinite(v).all() for v in pred.values())
    return b, pred


def main():
    done = [
        k
        for k in cnn
        if all(
            (work / f"cnn_{k}_{i}_{j}_{s}.npz").exists()
            for i in range(1, 6)
            for j in range(4)
            for s in range(3)
        )
    ]
    original = pd.read_csv(dest / "summary.csv").set_index("arm")
    ablations = sorted(set(original.index) - {"best"})
    refs = ["mean", "B1", "B1paper", "B2", "clinicalRidge", "leadRidge", *cnn]
    planned = [*ablations, *refs]
    errors = defaultdict(lambda: np.zeros(210))
    detail = []
    for i in range(1, 6):
        folds = [predictions(i, j, done) for j in range(4)]
        b = np.concatenate([v[0] for v in folds])
        assert len(set(b)) == 168
        for k in [*original.index, *refs, "withoutAge", "withoutSex", "withoutMotor"]:
            if k in cnn and k not in done:
                continue
            p = np.concatenate(
                [
                    d["best" if i == 5 and k.startswith("joint_") else k]
                    for _, d in folds
                ]
            )
            base = np.concatenate([d["anchor"] for _, d in folds])
            errors[k][b] += abs(y[b] - p) / 4
            detail.append(
                dict(
                    arm=k,
                    dev=i,
                    **metrics(y[b] - base, p - base, groups[b], y[b]),
                    pearson=np.corrcoef(y[b], p)[0, 1],
                    spearman=spearmanr(y[b], p).statistic,
                )
            )
    for k in original.index:
        assert abs(original.loc[k, "mae"] - errors[k].mean()) < 1e-7, k
    diffs = {k: errors[k] - errors["best"] for k in planned if k in errors}
    result = tests(diffs, planned)
    means = pd.DataFrame(detail).drop(columns="dev").groupby("arm").mean().reset_index()
    result = result.merge(means, on="arm", how="left")
    result.to_csv(dest / "holm.csv", index=False, float_format="%.10g")
    means.loc[means.arm.isin(["best", "anchor", "clinical", "eeg", *refs])].to_csv(
        dest / "comparison.csv", index=False, float_format="%.10g"
    )
    importance = {
        k: errors[k] - errors["clinicalRidge"]
        for k in ["withoutAge", "withoutSex", "withoutMotor"]
    }
    tests(importance, list(importance)).to_csv(
        dest / "clinical_importance.csv", index=False, float_format="%.10g"
    )
    print(
        result.loc[
            result.arm.isin(["clinical", "eeg", "anchor", "noLead", *refs]),
            ["arm", "mae", "delta_mae", "p_holm"],
        ]
    )


if __name__ == "__main__":
    main()
