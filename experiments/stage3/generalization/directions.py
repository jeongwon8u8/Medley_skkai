"""Keep the earlier EEG-first and clinical-first Ridge models distinct from the MLP anchor."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from patient_metrics import evaluate, holm
from study import digest, read_table, require, study


def run(data, out):
    _res, uid, arrays, c, y, folds, g = study(data)
    require(
        digest(data / "paired.py")
        == "8b41913293491232d16f0e940333745a2477fbbee7e7660369f7afea3dadba59",
        "paired version",
    )
    sys.path.insert(0, str(data.resolve()))
    import paired

    torch.set_num_threads(1)
    cfg = {
        "head_lr": 0.001,
        "weight_decay": 0.01,
        "epochs": 30,
        "patience": 5,
        "clip": 1.0,
        "batch_size": 32,
    }
    out.mkdir(exist_ok=False, parents=True)
    names = {
        "A": "EEG_first",
        "B": "clinical_first",
        "C": "soft_selection",
        "Static": "static",
        "EEG": "EEG_Ridge",
        "Clinical": "clinical_Ridge",
        "Concat": "simple_concat",
    }
    clinical = data / "input/raw/Clinical_Dataset.zip"
    order = pd.Index(uid).get_indexer(
        [
            row["subject_uid"]
            for row in read_table(clinical, "clinical/clinical_features.csv")
        ]
    )
    outputs = [[], [], []]
    traces = []
    for src in ["replay208", "internal210", "pd_eeg", "iowa"]:
        available = order[np.isfinite(c[order, 2])] if src == "replay208" else order
        cross = src in ("pd_eeg", "iowa")
        target = available[g[available] != src] if cross else available
        frame = pd.DataFrame(
            {"subject_uid": uid[target], "cohort": g[target], "target": y[target]}
        )
        for ch in [7, 20]:
            parts = []
            for f, (t, v, test) in folds.items():

                def subset(rows, available=available, src=src, cross=cross):
                    take = available[np.isin(available, rows)]
                    return take[g[take] == src] if cross else take

                tr, va = subset(t), subset(v)
                te = target if cross else subset(test)
                require(
                    not np.intersect1d(te, np.r_[tr, va]).size, "Target in training"
                )
                labels = np.full(len(y), np.nan)
                trainval = np.r_[tr, va]
                labels[trainval] = y[trainval]
                arr = arrays[ch].astype(float).reshape(len(y), -1)
                pred, info, _ = paired.compare(
                    arr, c, labels, tr, va, te, ch, f, cfg, np.logspace(-1, 5, 13)
                )
                for key, value in pred.items():
                    traces.append(
                        {
                            "study": src,
                            "ch": ch,
                            "fold": f,
                            "model": names[key],
                            "n": len(te),
                            "mae": abs(value - y[te]).mean(),
                            "setting": info.get(key, info.get(key + "_epoch")),
                        }
                    )
                parts.append(
                    pd.DataFrame(
                        {names[k] + str(ch): p for k, p in pred.items()}, index=te
                    )
                )
            tab = pd.concat(parts).groupby(level=0)
            require((tab.size() == (5 if cross else 1)).all(), "Patient repetition")
            tmp = tab.mean().loc[target].reset_index(drop=True)
            if ch == 20:
                np.testing.assert_allclose(frame.clinical_Ridge7, tmp.clinical_Ridge20)
                tmp = tmp.drop(columns="clinical_Ridge20")
            frame = pd.concat([frame, tmp], axis=1)
        frame.rename(columns={"clinical_Ridge7": "clinical_Ridge"}, inplace=True)
        frame.to_csv(out / f"{src}_private.csv", index=False)
        for records, rows in zip(outputs, evaluate(frame)):
            records.extend(dict(study=src, **row) for row in rows)
        print(src, flush=True)
    for rows, name in zip(
        outputs, ["direction_scores", "direction_bands", "direction_paired"]
    ):
        df = pd.DataFrame(rows)
        if name == "direction_paired":
            mask = df.study.isin(["pd_eeg", "iowa"])
            df["holm_family"] = df.holm_set
            df.loc[mask, "holm_family"] = holm(df.loc[mask, "p"])
        df.to_csv(out / (name + ".csv"), index=False)
    pd.DataFrame(traces).to_csv(out / "direction_folds.csv", index=False)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
