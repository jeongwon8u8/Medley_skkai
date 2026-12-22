"""Post-lock checks and descriptive contrasts. Never modifies the selection log."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from inputs import prepare, require
from results import scores, table, interval
from codl.fusion.structured import products
from phase3_fit import HERE


def read(path):
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def audit(path):
    out = path / "full"
    logs = json.loads((out / "locked.json").read_text())
    smoke = json.loads((path / "smoke/locked.json").read_text())
    require(smoke["1"] == logs["1"], "smoke divergence")
    args = argparse.Namespace(
        private=path / "private/results",
        clinical=path / "private/raw/Clinical_Dataset.zip",
        motor=path / "motor.csv",
        channels=7,
    )
    uid, g, y, _, folds, _ = prepare(args)
    model_rows = read(out / "ensemble_private.csv")
    predictions = {}
    for row in model_rows:
        rec = predictions.setdefault(row["model"], {})
        require(row["uid"] not in rec, "duplicate patient")
        rec[row["uid"]] = float(row["prediction"])
    predictions = {k: np.array([v[i] for i in uid]) for k, v in predictions.items()}
    old = {
        r["model"]: float(r["mae"])
        for r in read(HERE / "phase2_aggregate/comparison.csv")
    }
    for name in [
        "original_ridge",
        "clinical",
        "combined",
        "concat_residual",
        "eeg_ridge",
    ]:
        require(
            abs(np.mean(abs(predictions[name] - y)) - old[name]) < 1e-5,
            "baseline drift",
        )
    direct = np.empty_like(y, dtype=float)
    for f, data in folds.items():
        tr, va, te = data["split"]
        order = np.r_[tr, va, te]
        x = data["eeg"][order].reshape(len(y), -1)
        c = data["c"][order]
        c = (c - c[: len(tr)].mean(0)) / c[: len(tr)].std(0)
        params = logs[str(f)]["settings"]["dual8"]
        z = products(x, c, len(tr), 8)[0]
        a, t = params["alpha"], params["interaction_alpha"]
        block = np.column_stack([x, np.sqrt(a / t) * z])
        target = y[tr] - data["base"][tr]
        est = Ridge(alpha=a).fit(block[: len(tr)], target)
        replay = data["base"][te] + est.predict(block[-len(te) :])
        require(np.max(abs(replay - predictions["dual8"][te])) < 1e-6, "dual replay")
        require(
            np.allclose(
                predictions["selected"][te], predictions[logs[str(f)]["winner"]][te]
            ),
            "policy",
        )
        direct[te] = (
            data["base"][te]
            + PLSRegression(n_components=4, scale=False)
            .fit(x[: len(tr)], target)
            .predict(x[-len(te) :])
            .ravel()
        )
    predictions["pls_direct"] = direct
    index = np.random.default_rng(7).integers(0, len(y), (10000, len(y)))
    effects = []
    for k, ref in [
        ("dual8", "original_ridge"),
        ("dual8", "combined"),
        ("dual8", "fixed"),
        ("fixed", "combined"),
        ("pls_direct", "original_ridge"),
    ]:
        diff = abs(predictions[k] - y) - abs(predictions[ref] - y)
        lo, hi = interval(diff, index)
        effects.append(
            dict(
                model=k,
                reference=ref,
                delta=diff.mean(),
                low=lo,
                high=hi,
                lower_error=int((diff < 0).sum()),
                higher_error=int((diff > 0).sum()),
            )
        )
    table(out / "contrasts.csv", effects)
    table(out / "pls_direct.csv", [scores(y, direct, g)])
    table(
        out / "pls_private.csv",
        [dict(uid=u, prediction=p) for u, p in zip(uid, direct)],
    )
    uncertainty = read(out / "intervals_private.csv")
    require(len(uncertainty) == len(uid) * 5 * 3, "missing intervals")
    for row in uncertainty:
        require(
            float(row["lower"]) <= float(row["prediction"]) <= float(row["upper"]),
            "invalid interval",
        )
    print("Smoke, prior controls, ridge reparameterization, policy, intervals OK")


if __name__ == "__main__":
    audit(Path.cwd())
