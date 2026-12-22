"""Independent verification for the directory layout documented in PHASE2_RESULTS."""

import csv
import json
import numpy as np
from pathlib import Path
from argparse import Namespace

from inputs import prepare, require
from codl.fusion.structured import metric_ridge
from pilot import restore
from results import table


def main():
    require(__debug__, "Run without -O")
    args = Namespace(
        private=Path("private/results"),
        clinical=Path("private/raw/Clinical_Dataset.zip"),
        motor=Path("motor.csv"),
        channels=7,
    )
    uid, g, y, _, data, _ = prepare(args)
    d = json.load(open("full/locked.json"))
    s = json.load(open("smoke/locked.json"))
    assert s["1"]["fits"] == d["1"]["fits"]
    records = list(csv.DictReader(open("full/patient_seed.csv")))
    assert len(records) == 210 * 3 * 15
    for seed in ("7", "17", "27"):
        for k in set(p["model"] for p in records):
            assert sorted(
                p["uid"] for p in records if p["model"] == k and p["seed"] == seed
            ) == sorted(uid)
    rows = []
    for f, a in data.items():
        t, v, e = a["split"]
        order = np.r_[t, v, e]
        ref, m = restore(args.private, a, f, 7, y)["original_ridge"]
        x = a["eeg"][order].reshape(len(y), -1)
        grid = np.logspace(-1, 5, 13)
        fit = list(metric_ridge(x, y[t] - a["base"][t], grid))
        idx = np.argmin(
            [
                abs(y[v] - a["base"][v] - p[len(t) : len(t) + len(v)]).mean()
                for p, _ in fit
            ]
        )
        assert np.isclose(m["alpha"], grid[idx])
        pred, df = fit[idx]
        print(
            "ridge max abs diff", abs(pred[np.argsort(order)] + a["base"] - ref).max()
        )
        assert np.allclose(pred[np.argsort(order)] + a["base"], ref, atol=1e-4)
        item = d[str(f)]
        for k, obj in dict(
            original_ridge=dict(alpha=m["alpha"], df=df, parameters=897), **item["fits"]
        ).items():
            rows.append(
                dict(
                    fold=f,
                    model=k,
                    validation=item["validation"][k],
                    alpha=obj["alpha"],
                    effective_df=obj.get("df", df),
                    head=obj["parameters"],
                    extra=next(
                        (
                            v
                            for j, v in obj.items()
                            if j in ("strength", "gamma", "scale", "pd_weight")
                        ),
                        "",
                    ),
                    fallback=obj.get("fallback", False),
                )
            )
    dest = Path("full/regularization.csv")
    if dest.exists():
        with dest.open() as fp:
            assert list(csv.DictReader(fp)) == [
                {k: str(v) for k, v in row.items()} for row in rows
            ]
    else:
        table(dest, rows)
    print("identities, smoke, ridge verified")


if __name__ == "__main__":
    main()
