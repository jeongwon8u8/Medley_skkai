"""Reproduce the 3 vs 10 seed comparison using the original patient folds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

from run import C0, C1, MOTOR, UID, add_raw, load_package, predict

SEEDS = tuple(range(7, 98, 10))


def experiments(data):
    yield "C0_all", data, C0
    yield "shared", data.dropna(subset=MOTOR), [*C0, "site", "motor"]
    for cohort in ("iowa", "pd_eeg"):
        matched = data[data.cohort == cohort].dropna(subset=MOTOR)
        yield cohort + "_motor_matched_C0", matched, C0
        yield cohort + "_motor", matched, MOTOR
    yield "pd_C1", data[data.cohort == "pd_eeg"].dropna(subset=C1), C1


def train(args):
    data, splits = load_package(args.package)
    add_raw(data, args.pd, "pd_eeg")
    add_raw(data, args.iowa, "iowa")
    data["site"] = (data.cohort == "iowa").astype(float)
    results = []
    for name, eligible, columns in experiments(data):
        rows = splits[splits[UID].isin(eligible.index)]
        for fold, group in rows.groupby("fold_id"):
            subsets = [
                eligible.loc[group.loc[group.split == k, UID]]
                for k in ("train", "val", "test")
            ]
            train, val, test = subsets
            mean = train[columns].mean()
            std = train[columns].std(ddof=0).replace(0, 1.0)
            for col in set(columns) & {"sex", "site"}:
                mean[col], std[col] = 0.0, 1.0
            frames = [(part[columns] - mean) / std for part in subsets]
            x = [
                torch.tensor(frame.to_numpy(), dtype=torch.float32) for frame in frames
            ]
            y = [
                torch.tensor(part.moca_total.to_numpy(), dtype=torch.float32)
                for part in (train, val)
            ]
            # The historical pooled Ridge fit used float64 pandas inputs.
            if name == "shared":
                candidates = [
                    Ridge(alpha=a).fit(frames[0], train.moca_total)
                    for a in (0.1, 1.0, 10.0, 100.0)
                ]
                best = min(
                    candidates,
                    key=lambda m: np.abs(m.predict(frames[1]) - val.moca_total).mean(),
                )
                ridge = best.predict(frames[2])
            else:
                ridge = predict("ridge", x, y, SEEDS[0], args)
            for seed in SEEDS:
                mlp = predict("mlp", x, y, seed, args)
                for model, values in (("ridge", ridge), ("mlp", mlp)):
                    results.append(
                        pd.DataFrame(
                            {
                                "experiment": name,
                                "fold": fold,
                                "subject_uid": test.index,
                                "moca": test.moca_total.to_numpy(),
                                "model": model,
                                "prediction": values,
                                "seed": seed,
                            }
                        )
                    )
    return pd.concat(results, ignore_index=True)


def scores(data, seeds):
    subset = data[data.seed.isin(seeds)].copy()
    subset["ae"] = (subset.prediction - subset.moca).abs()
    per_seed = subset.groupby(["experiment", "model", "seed"]).ae.mean()
    keys = ["experiment", UID, "fold", "moca"]
    ensemble = (
        subset[subset.model == "mlp"].groupby(keys, as_index=False).prediction.mean()
    )
    ensemble["ae"] = (ensemble.prediction - ensemble.moca).abs()
    ensemble["model"] = "MLP_ensemble"
    pooled = ensemble.groupby(["experiment", "model"]).ae.mean()
    return (
        pd.concat([per_seed.groupby(level=[0, 1]).mean(), pooled]),
        per_seed,
        ensemble,
    )


def summarize(data, out):
    keys = ["experiment", UID, "model"]
    groups = data.groupby(keys)
    if (
        set(data.seed) != set(SEEDS)
        or data.duplicated(keys + ["seed"]).any()
        or not groups.size().eq(len(SEEDS)).all()
        or not groups[["moca", "fold"]].nunique().eq(1).all().all()
        or not np.isfinite(data[["prediction", "moca"]]).all().all()
    ):
        raise ValueError("Incomplete or inconsistent OOF records")
    first, _, _ = scores(data, SEEDS[:3])
    full, by_seed, ensemble = scores(data, SEEDS)
    table = pd.DataFrame({"mae_3": first, "mae_10": full, "delta": full - first})
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "summary.csv")
    by_seed.to_csv(out / "mae_by_seed.csv")
    ensemble.to_csv(out / "ensemble_oof.csv", index=False)
    data.to_csv(out / "oof.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("package", "pd", "iowa", "out"):
        parser.add_argument(key, type=Path)
    parser.set_defaults(epochs=200)
    args = parser.parse_args()
    torch.set_num_threads(1)
    summarize(train(args), args.out)
