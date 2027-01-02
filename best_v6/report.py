"""Export aggregate paired internal-validation results only."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from model.data import boot, cache, effect, groups, metrics, work, y
from train import settings


def report():
    dest = Path("results")
    dest.mkdir(exist_ok=True)
    folds_joint = []
    rows = []
    parameters = []
    checks = []
    patient_delta = {}
    repeats = np.zeros(len(y), dtype=int)
    seed_rows = []
    for i in range(1, 6):
        folds = []
        for key, k, old, v in settings(i):
            parameters.append(
                dict(dev=i, arm=key + "_" + k, reference=old, alternative=v)
            )
        for j in range(4):
            p = f"{i}_{j}.npz"
            d = {**np.load(work / ("controls_" + p)), **np.load(work / ("train_" + p))}
            assert all(t + "_" + k in d for t, k, _, _ in settings(i))
            if i == 5:
                for name in folds_joint:
                    d[name] = d["best"]
            else:
                folds_joint = [k for k in d if k.startswith("joint_")]
            assert {
                "clinical",
                "clinical_network",
                "eeg",
                "lead",
                "spectral",
                "connect",
                "noLead",
                "noSpectral",
                "noConnectivity",
            } <= d.keys()
            z = np.load(work / ("replay_" + p))
            diff = abs(z["pred"] - d["best"]).max()
            assert diff < 1e-6
            checks.append(dict(dev=i, fold=j, max_abs_diff=diff))
            w = cache("inner01", i, j)
            folds.append((w["idx"], w["v"], d))
        idx, r = [np.concatenate([f[t] for f in folds]) for t in [0, 1]]
        assert len(np.unique(idx)) == 168
        repeats[idx] += 1
        g = groups[idx]
        ix = boot(g)
        yy = y[idx]

        def stack(k):
            return np.concatenate([f[2][k] for f in folds], axis=1)

        best = stack("best").mean(0)
        for key in [*d, "anchor"]:
            a = stack(key) if key != "anchor" else np.zeros((1, len(idx)))
            q = a.mean(0)
            patient_delta.setdefault(key, np.zeros(len(y)))[idx] += abs(r - q) - abs(
                r - best
            )
            pred = yy - r + q
            paired = effect(r, best, q, ix)
            rows.append(
                dict(
                    arm=key,
                    dev=i,
                    **metrics(r, q, g, yy),
                    delta_mae=paired["gain"],
                    dz=paired["dz"],
                    lo=paired["lo"],
                    hi=paired["hi"],
                    pearson=np.corrcoef(pred, yy)[0, 1],
                    spearman=spearmanr(pred, yy).statistic,
                    seed_sd=abs(a - r).mean(1).std(),
                    fold_sd=abs(q - r).reshape(4, 42).mean(1).std(),
                    clinical_gain=(abs(r) - abs(r - q)).mean(),
                )
            )
            for s, v in enumerate(a):
                for j, err in enumerate(abs(r - v).reshape(4, 42)):
                    seed_rows.append(
                        dict(
                            arm=key,
                            dev=i,
                            fold=j,
                            seed=7 + s * 10 if len(a) > 1 else -1,
                            mae=err.mean(),
                        )
                    )
    details = pd.DataFrame(rows)
    avg = (
        details.drop(columns=["dev", "lo", "hi", "dz"])
        .groupby("arm")
        .mean()
        .reset_index()
    )
    assert abs(avg.set_index("arm").loc["best", "mae"] - 2.2939181) < 1e-6
    assert (repeats == 4).all() and details.groupby("arm").size().eq(5).all()
    old = pd.read_csv(dest / "P5F20_summary.csv").set_index("key")
    ix = boot(groups)
    intervals = []
    for row in avg.itertuples():
        if row.arm.startswith("prior_") or row.arm == "best":
            key = "MAE10" if row.arm == "best" else row.arm.removeprefix("prior_")
            for col in ("mae", "rmse", "direction", "balanced", "up", "down"):
                assert abs(getattr(row, col) - old.loc[key, col]) < 1e-6, (key, col)
        change = patient_delta[row.arm] / repeats
        assert abs(change.mean() - row.delta_mae) < 1e-8
        lo, hi = np.quantile(change[ix].mean(1), [0.025, 0.975])
        sd = change.std(ddof=1)
        intervals.append(
            dict(
                arm=row.arm,
                low95=lo,
                high95=hi,
                paired_dz=change.mean() / sd if sd > 1e-10 else 0,
                worse_devs=int(
                    (details.loc[details.arm == row.arm, "delta_mae"] > 1e-8).sum()
                ),
            )
        )
    avg = avg.merge(pd.DataFrame(intervals), on="arm", validate="one_to_one")
    for name, data in [
        ("summary", avg),
        ("paired", details),
        ("parameters", parameters),
        ("replay", checks),
        ("seeds", seed_rows),
    ]:
        pd.DataFrame(data).to_csv(
            dest / (name + ".csv"), index=False, float_format="%.10g"
        )
    print(avg.shape, avg.nsmallest(6, "mae")[["arm", "mae", "delta_mae"]])


if __name__ == "__main__":
    report()
