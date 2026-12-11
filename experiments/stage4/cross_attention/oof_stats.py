"""Paired patient-level statistics for locked OOF predictions."""

from itertools import combinations

import numpy as np

from run_fusions import ranks, scores


def wilcoxon(delta):
    """Two-sided exact sign randomization on midranks, discarding zero differences."""
    x = np.asarray(delta, dtype=float)
    nonzero = x[x != 0]
    n = len(nonzero)
    if not n:
        return {"n_nonzero": 0, "statistic": 0.0, "p": 1.0}
    # Double midranks to keep the subset sums integer even with ties.
    ranks2 = (2 * (ranks(np.abs(nonzero)) + 1)).astype(int)
    total = int(ranks2.sum())
    positive = int(ranks2[nonzero > 0].sum())
    tail = min(positive, total - positive)
    counts = [1] + [0] * tail
    upper = 0
    for weight in ranks2.tolist():
        upper = min(tail, upper + weight)
        for value in range(upper, weight - 1, -1):
            counts[value] += counts[value - weight]
    p = min(1.0, 2 * sum(counts) / (1 << n))
    return {"n_nonzero": n, "statistic": tail / 2, "p": p}


def holm(p_values):
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected a vector of p-values in [0,1]")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def bootstrap_mean(delta, *, draws=10000, seed=7):
    delta = np.asarray(delta, dtype=float)
    if not len(delta) or draws < 1 or not np.isfinite(delta).all():
        raise ValueError("Bootstrap requires finite patient differences and positive draws")
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for start in range(0, draws, 512):
        stop = min(start + 512, draws)
        samples = rng.integers(len(delta), size=(stop - start, len(delta)))
        means[start:stop] = delta[samples].mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def summarize(target, cohort, predictions, *, draws=10000, seed=7):
    target = np.asarray(target)
    cohort = np.asarray(cohort)
    if (target.ndim != 1 or target.shape != cohort.shape or not np.isfinite(target).all()
            or not predictions):
        raise ValueError("Invalid aligned OOF inputs")
    predictions = {name: np.asarray(values) for name, values in predictions.items()}
    if any(x.shape != target.shape or not np.isfinite(x).all() for x in predictions.values()):
        raise ValueError("Predictions must cover the same patients exactly once")
    masks = {"all": np.ones(len(target), dtype=bool),
             **{group: cohort == group for group in ("pd_eeg", "iowa")}}
    reports = {}
    for group, mask in masks.items():
        if not mask.any():
            raise ValueError(f"No patients in {group}")
        y = target[mask]
        errors = {name: np.abs(pred[mask] - y) for name, pred in predictions.items()}
        comparisons = []
        for first, second in combinations(predictions, 2):
            delta = errors[first] - errors[second]
            comparisons.append({"first": first, "second": second,
                                "n": len(y), "mae_difference": float(delta.mean()),
                                "bootstrap_ci95": bootstrap_mean(delta, draws=draws, seed=seed),
                                **wilcoxon(delta)})
        for pair, p in zip(comparisons, holm([row["p"] for row in comparisons])):
            pair["p_holm"] = float(p)
        reports[group] = {"models": {name: scores(y, pred[mask])
                                     for name, pred in predictions.items()},
                          "paired": comparisons}
    return reports
