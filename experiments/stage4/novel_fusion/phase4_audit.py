"""Verify saved components and fold locks without selecting or fitting new models."""

import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from inputs import require
from results import table


def audit(root):
    out = root / "full"
    locks = json.loads((out / "locked.json").read_text())
    short = json.loads((root / "smoke/locked.json").read_text())
    for key, values in short.items():
        require(locks[key][: len(values)] == values, "smoke discrepancy")
    cfg = json.loads((out / "manifest.json").read_text())["config"]
    groups = defaultdict(dict)
    anchors = {}
    parts = {}
    with (out / "predictions_private.csv").open() as f:
        for row in csv.DictReader(f):
            i = row["uid"]
            ch = int(row["ch"])
            fold = int(row["fold"])
            key = (ch, row["model"], int(row["seed"]))
            require(i not in groups[key], "duplicate OOF")
            base = float(row["base"])
            truth = float(row["target"])
            require(
                anchors.setdefault(i, (fold, base, truth)) == (fold, base, truth),
                "anchor drift",
            )
            p = float(row["prediction"])
            main = float(row["main"])
            require(
                abs(p - base - main - float(row["interaction"])) < 1e-8, "decomposition"
            )
            require(
                abs(main - float(row["ridge_main"]) - float(row["change"])) < 1e-8,
                "main drift",
            )
            groups[key][i] = abs(truth - p)
            if row["model"] == "dual":
                parts[ch, i] = main
    require(len(anchors) == 210, "patient count")
    with (out / "predictions_private.csv").open() as f:
        for row in csv.DictReader(f):
            if row["model"] == "inference_shuffle":
                require(
                    float(row["main"]) == parts[7, row["uid"]], "inference main changed"
                )
    for ch in (7, 20):
        for fold in range(1, 6):
            with np.load(out / f"coef_{ch}_{fold}.npz") as coef:
                w0 = coef["ridge_0_w"]
                require(np.allclose(coef["fixed_0_w"], w0, atol=1e-10), "fixed weights")
                for key in coef.files:
                    if key.endswith("_w"):
                        require(
                            np.allclose(coef[key] - w0, coef[key[:-2] + "_change"]),
                            "weight drift",
                        )
    with (out / "fold_scores.csv").open() as f:
        records = list(csv.DictReader(f))
    for fold in range(1, 6):
        df = {
            v["model"]: float(v["df"])
            for v in records
            if int(v["fold"]) == fold and v["ch"] == "7"
        }
        require(abs(df["dual"] - df["matched_df"]) < 1e-7, "effective dimension")
    with (out / "comparison.csv").open() as f:
        summary = list(csv.DictReader(f))
    rows = []
    for v in summary:
        ch = int(v["ch"])
        key = v["model"]
        values = []
        for seed in cfg["seeds"] if int(v["runs"]) > 1 else [0]:
            err = groups[ch, key, seed]
            require(err.keys() == anchors.keys(), "coverage")
            values.append(np.mean(list(err.values())))
        require(abs(np.mean(values) - float(v["mae"])) < 1e-10, "mae drift")
        if len(values) > 1:
            ref = np.mean(list(groups[ch, "dual", 0].values()))
            rows.append(
                dict(
                    model=key,
                    n=len(values),
                    mae_mean=np.mean(values),
                    mae_sd=np.std(values),
                    minimum=min(values),
                    maximum=max(values),
                    lower_than_dual=int(sum(np.array(values) < ref)),
                )
            )
    table(out / "stability.csv", rows)
    print(
        "Verified",
        len(groups),
        "OOF series, both montages, smoke, matched df, components and coefficients",
    )


if __name__ == "__main__":
    audit(Path.cwd())
