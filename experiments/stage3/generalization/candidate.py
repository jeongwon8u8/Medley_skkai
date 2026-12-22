"""Phase 5 candidate and fixed controls. Cross-site refits use only source statistics."""

import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fit import clinical_fit
from patient_metrics import evaluate, holm
from study import S4, inputs, modules, require, standardize, study

# isort: split
import functools
import operator

from phase5_lock import fit_fixed_group

from codl.fusion.montage import Residual, design, predict


def fit_one(job):
    root, out, src, f = job
    torch.set_num_threads(1)
    res, uid, e, c, y, folds, g = study(root)
    t, v, test = folds[f]
    if src == "internal":
        a, b, held = t, v, test
        _, base = inputs.check_tokens(res, f, uid, folds[f], g, {})
        anchor = base[np.r_[a, b, held]]
    else:
        a, b, held = t[g[t] == src], v[g[v] == src], np.flatnonzero(g != src)
        require(set(g[a]) == set(g[b]) == {src} and src not in g[held], "source split")
        old = (
            pd.read_csv(root / f"locked/{src}_{f}.csv")
            .set_index("subject_uid")
            .loc[uid[held]]
        )
        cache = root / f"locked/{src}_{f}_base.npz"
        if not cache.exists():
            cache = root / f"candidate/{src}_{f}_base.npz"
        order = np.r_[a, b, held]
        if cache.exists():
            with np.load(cache, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["uid"], uid[order])
                np.testing.assert_array_equal(saved["n"], [len(a), len(b)])
                anchor = saved["anchor"]
        else:
            # Older evaluation runs retained only target predictions.
            labels = torch.full((len(order),), torch.nan)
            labels[: len(a) + len(b)] = torch.Tensor(y[np.r_[a, b]])
            idx = np.split(np.arange(len(order)), [len(a), len(a) + len(b)])
            anchor = clinical_fit(modules(root), c[order], labels, *idx)[1].numpy()
            np.savez(
                out / f"{src}_{f}_base.npz",
                uid=uid[order],
                anchor=anchor,
                n=[len(a), len(b)],
            )
        np.testing.assert_allclose(anchor[-len(held) :], old.clinical, atol=5e-6)
    order = np.r_[a, b, held]
    require(len(order) == len(np.unique(order)), "overlapping folds")
    n, k = len(a), len(a) + len(b)
    cc = c.copy()
    cc[:, 0] = standardize(c[:, :1], a)[:, 0]
    for group in np.unique(g[a]):
        m = c[a[g[a] == group], 2]
        rows = g == group if src == "internal" else np.ones(len(g), bool)
        cc[rows, 2] = np.nan_to_num((c[rows, 2] - np.nanmean(m)) / (np.nanstd(m) or 1))
    cc = cc[order]
    r = y[a] - anchor[:n]
    rv = y[b] - anchor[n:k]
    p = {"subject_uid": uid[held], "clinical": anchor[k:]}
    settings = []
    sensitivity = {"subject_uid": uid[held]}
    for ch in (7, 20):
        x = standardize(e[ch], a)[order].reshape(len(order), -1)
        state, params = fit_fixed_group(x[:k], cc[:k], r, rv)
        full, main, _ = predict(state, x[k:], cc[k:], anchor[k:])
        z, _ = design(x[:k], cc[:k], n, 8)
        shared = Residual(x[:k], r, params["alpha"]).fit(
            z, params["alpha"], params["t"], mode="fixed"
        )
        simple = predict(dict(state, u=shared.u), x[k:], cc[k:], anchor[k:])[0]
        if src != "internal":
            restricted = np.clip(x[k:], x[:n].min(0), x[:n].max(0))
            alt = predict(state, restricted, cc[k:], anchor[k:])[0]
            sensitivity[f"fixed_group{ch}"] = alt
        p[f"fixed_group{ch}"] = full
        p[f"fixed{ch}"] = simple
        p[f"ridge{ch}"] = anchor[k:] + main
        settings.append(dict(study=src, fold=f, ch=ch, **params))
        if src != "internal":
            np.testing.assert_allclose(
                p[f"ridge{ch}"], old[f"ridge{ch}"], rtol=1e-4, atol=1e-4
            )
    if src != "internal":
        pd.DataFrame(sensitivity).to_csv(
            out / f"{src}_{f}_sensitivity_private.csv", index=False
        )
    pd.DataFrame(p).to_csv(out / f"{src}_{f}_private.csv", index=False)
    print(src, f, flush=True)
    return settings


def run(root, out, workers):
    out.mkdir(exist_ok=False, parents=True)
    jobs = [
        (root, out, src, f)
        for f in range(1, 6)
        for src in ["internal", "pd_eeg", "iowa"]
    ]
    with get_context("spawn").Pool(workers) as pool:
        settings = pool.map(fit_one, jobs, chunksize=1)
    pd.DataFrame(functools.reduce(operator.iadd, settings, [])).to_csv(
        out / "candidate_selection.csv", index=False
    )
    summarize(root, out)


def summarize(root, out):
    _, uid, _, _, y, _, g = study(root)
    tables = [[], [], []]
    stress = []
    for src, tag in [
        ("internal", "OOF"),
        ("pd_eeg", "PD_to_Iowa"),
        ("iowa", "Iowa_to_PD"),
    ]:
        rows = pd.concat(
            [pd.read_csv(out / f"{src}_{f}_private.csv") for f in range(1, 6)]
        )
        by = rows.groupby("subject_uid")
        require((by.size() == (1 if src == "internal" else 5)).all(), "Repeated rows")
        idx = g != src
        frame = by.mean().loc[uid[idx]].reset_index()
        frame["target"] = y[idx]
        frame["cohort"] = g[idx]
        if src == "internal":
            orig = pd.read_csv(S4 / "novel_fusion/phase5_aggregate/comparison.csv")
            for m in ["fixed_group", "fixed", "ridge"]:
                for ch in [7, 20]:
                    mae = abs(frame[m + str(ch)] - frame.target).mean()
                    np.testing.assert_allclose(
                        mae,
                        orig[(orig.model == m) & (orig.ch == ch)].mae.item(),
                        atol=1e-5,
                    )
        if src != "internal":
            extra = pd.concat(
                [
                    pd.read_csv(out / f"{src}_{f}_sensitivity_private.csv")
                    for f in range(1, 6)
                ]
            )
            alt = extra.groupby("subject_uid").mean().loc[uid[idx]]
            for m in alt.columns:
                for policy, values in [
                    ("original", frame[m].values),
                    ("source_range", alt[m].values),
                ]:
                    err = values - y[idx]
                    stress.append(
                        {
                            "study": tag,
                            "model": m,
                            "policy": policy,
                            "mae": abs(err).mean(),
                            "bias": err.mean(),
                            "outside": int(((values < 0) | (values > 30)).sum()),
                        }
                    )
        frame.to_csv(out / f"{tag}_private.csv", index=False)
        for label, d in [(tag, frame)] + (
            [
                (tag + "_" + cohort, frame[frame.cohort == cohort])
                for cohort in ["pd_eeg", "iowa"]
            ]
            if src == "internal"
            else []
        ):
            for lst, records in zip(tables, evaluate(d)):
                lst.extend(dict(study=label, **r) for r in records)
    pd.DataFrame(stress).to_csv(out / "candidate_sensitivity.csv", index=False)
    for records, name in zip(tables, ["scores", "bands", "paired"]):
        tab = pd.DataFrame(records)
        if name == "paired":
            tab["holm_family"] = tab.holm_set
            for group in [("PD_to_Iowa", "Iowa_to_PD"), ("OOF_iowa", "OOF_pd_eeg")]:
                mask = tab.study.isin(group)
                tab.loc[mask, "holm_family"] = holm(tab.loc[mask, "p"])
        tab.to_csv(out / f"candidate_{name}.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
