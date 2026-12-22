"""Common evaluation of locked, patient-level predictions. No fitting here."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from study import require

# isort: split
from oof_stats import holm

KEY = ["subject_uid", "cohort", "target"]
NAMES = ["mae", "rmse", "r2", "pearson", "spearman", "bias"]


def validate(df):
    require(set(KEY) <= set(df.columns) and len(df) >= 2, "Missing identity or outcome")
    require(
        not df.isna().any().any() and df.subject_uid.is_unique,
        "Duplicate/missing patients or predictions",
    )
    require(df.subject_uid.astype(str).str.strip().ne("").all(), "Empty ID")
    require(df.target.between(0, 30).all(), "MoCA range")
    models = list(df.columns.difference(KEY + ["fold"]))
    require(models and np.isfinite(df[models].to_numpy(float)).all(), "Invalid scores")
    return models


def attach(reference, incoming):
    validate(reference)
    validate(incoming)
    keys = KEY + (["fold"] if "fold" in reference else [])
    require(set(keys) <= set(incoming.columns), "Missing fold")
    require(not (set(reference) & set(incoming) - set(keys)), "Duplicate model")
    merged = reference.merge(incoming, on=keys, how="inner", validate="one_to_one")
    require(
        len(merged) == len(reference) == len(incoming),
        "Wrong patients, fold, cohort or labels",
    )
    return merged


def divide(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan, dtype=float), where=y != 0)


def corr(a, b):
    varying = (np.ptp(a, axis=-1) > 0) & (np.ptp(b, axis=-1) > 0)
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    return np.where(
        varying,
        divide((a * b).sum(-1), np.sqrt((a * a).sum(-1) * (b * b).sum(-1))),
        np.nan,
    )


def metrics(y, p):
    e = p - y
    ss = np.square(y - y.mean(-1, keepdims=True)).sum(-1)
    return np.stack(
        [
            abs(e).mean(-1),
            np.sqrt((e * e).mean(-1)),
            1 - divide((e * e).sum(-1), ss),
            corr(y, p),
            corr(rankdata(y, axis=-1), rankdata(p, axis=-1)),
            e.mean(-1),
        ],
        axis=-1,
    )


def draws(groups, size=10000, seed=7):
    rng = np.random.default_rng(seed)
    chunks = []
    for g in sorted(set(groups)):
        ix = np.flatnonzero(groups == g)
        chunks.append(rng.choice(ix, (size, len(ix))))
    return np.hstack(chunks)


def intervals(y, p, idx):
    stats = np.vstack(
        [metrics(y[ix], p[ix]) for ix in np.array_split(idx, max(1, len(idx) // 500))]
    )
    result = {}
    for name, val, v in zip(NAMES, metrics(y, p), stats.T):
        v = v[np.isfinite(v)]
        a, b = np.quantile(v, [0.025, 0.975]) if len(v) else (np.nan, np.nan)
        result.update(
            {name: val, name + "_lo": a, name + "_hi": b, name + "_draws": len(v)}
        )
    return result


def paired(df, models, idx, seed=7):
    y = df.target.to_numpy()
    pairs = list(itertools.combinations(models, 2))
    if not pairs:
        return []
    errors = {m: abs(df[m].to_numpy() - y) for m in models}
    diff = np.column_stack([errors[a] - errors[b] for a, b in pairs])
    exact = len(y) <= 16
    trials = 2 ** len(y) if exact else 100000
    rng = np.random.default_rng(seed)
    extreme = np.zeros(len(pairs))
    for j in range(0, trials, 2000):
        n = min(trials - j, 2000)
        bits = (
            (np.arange(j, j + n)[:, None] >> np.arange(len(y))) & 1
            if exact
            else rng.integers(2, size=(n, len(y)))
        )
        extreme += (abs((2 * bits - 1) @ diff) >= abs(diff.sum(0)) - 1e-10).sum(0)
    p = (extreme + int(not exact)) / (trials + int(not exact))
    rows = []
    for (a, b), d, raw, adj in zip(pairs, diff.T, p, holm(p)):
        lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
        rows.append(
            {
                "model": a,
                "reference": b,
                "n": len(y),
                "delta": d.mean(),
                "lo": lo,
                "hi": hi,
                "p": raw,
                "holm_set": adj,
                "permutations": trials,
            }
        )
    return rows


def evaluate(df, main=None):
    models = validate(df)
    main = main or models
    require(set(main) <= set(models) and len(set(main)) == len(main), "Candidate set")
    idx = draws(df.cohort.to_numpy())
    y = df.target.to_numpy(float)
    scores, bins = [], []
    for model in models:
        p = df[model].to_numpy(float)
        e = p - y
        summary = (
            intervals(y, p, idx) if model in main else dict(zip(NAMES, metrics(y, p)))
        )
        scores.append(
            dict(
                model=model,
                n=len(y),
                **summary,
                loa_lower=e.mean() - 1.96 * e.std(ddof=1),
                loa_upper=e.mean() + 1.96 * e.std(ddof=1),
                pred_min=p.min(),
                pred_max=p.max(),
                outside=int(((p < 0) | (p > 30)).sum()),
                primary=model in main,
            )
        )
        for label, mask in [
            ("0-20", y < 21),
            ("21-25", (y >= 21) & (y < 26)),
            ("26-30", y >= 26),
        ]:
            if not mask.any():
                continue
            err = e[mask]
            bins.append(
                {
                    "model": model,
                    "band": label,
                    "n": len(err),
                    "actual": y[mask].mean(),
                    "predicted": p[mask].mean(),
                    "bias": err.mean(),
                    "mae": abs(err).mean(),
                    "rmse": np.sqrt((err**2).mean()),
                }
            )
    return scores, bins, paired(df, main, idx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--add", type=Path, action="append", default=[])
    args = parser.parse_args()
    df = pd.read_csv(args.reference, dtype={"subject_uid": str})
    for path in args.add:
        df = attach(df, pd.read_csv(path, dtype={"subject_uid": str}))
    args.output.mkdir(parents=True, exist_ok=False)
    for k, rows in zip(["scores", "bands", "paired"], evaluate(df)):
        pd.DataFrame(rows).to_csv(args.output / (k + ".csv"), index=False)
