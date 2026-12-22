"""Subject-level reporting for locked predictions only."""
import csv
import json

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, roc_auc_score


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2),
                    encoding="utf-8")


def table(path, rows):
    if not rows:
        return
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scores(y, p, cohort):
    err = p - y
    varying = np.ptp(y) > 0 and np.ptp(p) > 0
    return dict(mae=float(np.abs(err).mean()), rmse=float(np.sqrt(np.mean(err**2))),
                r2=float(r2_score(y, p)) if np.ptp(y) else None,
                pearson=float(np.corrcoef(y, p)[0, 1]) if varying else None,
                spearman=float(spearmanr(y, p).statistic) if varying else None,
                **{g + "_mae": float(np.abs(err[cohort == g]).mean())
                   for g in ("pd_eeg", "iowa")})


def interval(values, index):
    return np.quantile(values[index].mean(1), [.025, .975]).tolist()


def summarize(out, records, uid, y, groups, cfg, seeds):
    by_model, folds, per_seed, ensemble = {}, [], [], []
    for name, seed, fold, test, pred, base, meta in records:
        by_model.setdefault(name, {}).setdefault(seed, []).append((test, pred, base))
        folds.append(dict(model=name, seed=seed, fold=fold,
                          **scores(y[test], pred, groups[test]),
                          validation_mae=meta["validation_mae"],
                          dimension=meta["dimension"], parameters=meta["parameters"],
                          fallback=meta.get("fallback", False)))
    table(out / "folds.csv", folds)
    predictions, summary, incomplete = {}, {}, []
    index = np.random.default_rng(cfg["bootstrap_seed"]).integers(
        0, len(y), (cfg["bootstrap"], len(y)))
    for name, runs in by_model.items():
        ps, metrics = [], []
        for seed, parts in runs.items():
            rows, pred, base = map(np.concatenate, zip(*parts))
            if not np.array_equal(np.sort(rows), np.arange(len(y))):
                incomplete.append([name, seed])
                continue
            order = np.argsort(rows)
            ps.append(pred[order])
            metrics.append(scores(y, ps[-1], groups))
            per_seed.append(dict(model=name, seed=seed, **metrics[-1]))
        if len(ps) != len(seeds):
            incomplete.append([name, "not_all_seeds"])
            continue
        p = predictions[name] = np.mean(ps, 0)
        anchor = base[order]
        for i, subject in enumerate(uid):
            ensemble.append(dict(model=name, uid=subject, truth=y[i], base=anchor[i],
                                 prediction=p[i], correction=p[i] - anchor[i]))
        stats = {}
        for key in metrics[0]:
            values = [row[key] for row in metrics if row[key] is not None]
            stats[key] = (dict(mean=float(np.mean(values)), sd=float(np.std(values)))
                          if values else None)
        summary[name] = dict(ensemble=scores(y, p, groups), seed_stats=stats,
                             mae_ci95=interval(abs(y - p), index))
        for key in ("parameters", "dimension", "validation_mae", "mae"):
            values = [row[key] for row in folds if row["model"] == name]
            summary[name]["fold_seed_" + key] = dict(mean=float(np.mean(values)),
                                                       sd=float(np.std(values)))
    table(out / "seeds.csv", per_seed)
    table(out / "ensemble_private.csv", ensemble)
    comparisons = []
    for name, p in predictions.items():
        for ref in ("clinical", "eeg_ridge", "concat_residual", "original_ridge"):
            if ref in predictions and ref != name:
                delta = abs(y - p) - abs(y - predictions[ref])
                lo, hi = interval(delta, index)
                comparisons.append(dict(model=name, reference=ref, delta_mae=delta.mean(),
                                        lower=lo, upper=hi))
    table(out / "paired.csv", comparisons)
    factorial = {}
    if set(cfg["factorial"].values()) <= predictions.keys():
        b, a, u, c = [abs(y - predictions[cfg["factorial"][k]])
                      for k in ("baseline", "A", "B", "C")]
        for name, diff in {"A-base": a-b, "B-base": u-b, "C-base": c-b,
                           "C-A": c-a, "C-B": c-u, "interaction": c-u-a+b}.items():
            factorial[name] = dict(delta_mae=float(diff.mean()), ci95=interval(diff, index))
    save(out / "summary.json", dict(models=summary, factorial=factorial, incomplete=incomplete))


def probes(z, raw, train, test):
    from sklearn.linear_model import LogisticRegression, Ridge
    result = {}
    for j, key in enumerate(("age", "sex", "motor")):
        t = raw[:, j]
        a = train[np.isfinite(t[train])]
        b = test[np.isfinite(t[test])]
        if not len(b) or len(np.unique(t[a])) < 2:
            result[key] = None
        elif j == 1:
            p = LogisticRegression(C=1, max_iter=2000).fit(z[a], t[a]).predict_proba(z[b])[:, 1]
            result[key] = dict(n=len(b), auc=float(roc_auc_score(t[b], p))
                               if len(np.unique(t[b])) == 2 else None)
        else:
            p = Ridge(alpha=10).fit(z[a], t[a]).predict(z[b])
            result[key] = dict(n=len(b), mae=float(abs(p-t[b]).mean()),
                               r2=float(r2_score(t[b], p)) if np.ptp(t[b]) else None)
    return result
