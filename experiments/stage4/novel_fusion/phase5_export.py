"""Export and audit fold-scoped fusion bundles. No clinical or LEAD weights."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from codl.fusion.montage import predict
from inputs import prepare, require
from run_fold import CHANNELS, load_cache


def score(path, eeg, channels, clinical, groups, anchor):
    """Raw cached EEG [N,C,128], age/sex/motor [N,3], group [N], anchor [N]."""
    with np.load(path, allow_pickle=False) as state:
        require(list(channels) == state["channels"].tolist(), "channel order")
        require(eeg.shape == (len(anchor), len(channels), 128), "EEG shape")
        x = (eeg.reshape(len(anchor), -1) - state["eeg_mu"]) / state["eeg_sd"]
        c = np.asarray(clinical, float).copy()
        groups = np.asarray(groups)
        require(
            c.shape == (len(anchor), 3) and groups.shape == (len(anchor),), "input rows"
        )
        require(
            np.isin(c[:, 1], [0, 1]).all() and not np.isinf(c[:, 2]).any(), "coding"
        )
        require(
            np.isin(groups, ["pd_eeg", "iowa"]).all(),
            "no validated scaler for this cohort",
        )
        c[:, 0] = (c[:, 0] - state["age_mu"]) / state["age_sd"]
        for group in ("pd_eeg", "iowa"):
            mu, sd = state[group]
            idx = groups == group
            c[idx, 2] = np.nan_to_num((c[idx, 2] - mu) / sd)
        return predict(state, x, c, anchor)


def export(root, out):
    decision = json.loads((out / "decision.json").read_text())
    name = decision["winner"]
    rows = list(csv.DictReader((out / "private.csv").read_text().splitlines()))
    smoke = list(csv.DictReader((root / "smoke/search.csv").read_text().splitlines()))
    full = list(csv.DictReader((out / "search.csv").read_text().splitlines()))
    require(smoke == full[: len(smoke)], "smoke drift")
    folder = out / "locked_fusion"
    folder.mkdir()
    args = SimpleNamespace(
        private=root / "private/results",
        motor=root / "motor.csv",
        clinical=root / "private/raw/Clinical_Dataset.zip",
    )
    for ch, key in [(7, "lead_leapd_7"), (20, "lead_common_20")]:
        args.channels = ch
        uid, g, _, raw, folds, _ = prepare(args)
        eeg = load_cache(
            args.private
            / "unified_fusion_210/lead_features"
            / key
            / "features_all.npz",
            ch,
            uid,
        )
        lookup = {
            row["uid"]: float(row["prediction"])
            for row in rows
            if row["model"] == name and int(row["ch"]) == ch
        }
        require(len(lookup) == len(uid), "OOF coverage")
        for f, data in folds.items():
            train, _, test = data["split"]
            with np.load(out / f"fusion_{ch}_{f}.npz", allow_pickle=False) as src:
                package = {
                    k: src[k]
                    for k in (
                        "basis",
                        "x_mean",
                        "c_mean",
                        "c_sd",
                        "z_mean",
                        "bias",
                        "channels",
                    )
                }
                package.update(
                    w=src[name + "_w"], u=src[name + "_u"], model=name, fold=f
                )
            t = eeg[train].reshape(len(train), -1).astype(float)
            package.update(
                eeg_mu=t.mean(0),
                eeg_sd=np.where(t.std(0) > 0, t.std(0), 1),
                age_mu=raw[train, 0].mean(),
                age_sd=raw[train, 0].std() or 1.0,
            )
            for group in ("pd_eeg", "iowa"):
                motor = raw[train[g[train] == group], 2]
                package[group] = np.array([np.nanmean(motor), np.nanstd(motor) or 1.0])
            path = folder / f"{ch}ch_fold{f}.npz"
            np.savez_compressed(path, **package)
            p, _, _ = score(
                path, eeg[test], CHANNELS[ch], raw[test], g[test], data["base"][test]
            )
            require(
                np.max(abs(p - np.array([lookup[i] for i in uid[test]]))) < 1e-6,
                "raw input replay",
            )
    print(name, "verified ten fold exports and smoke consistency")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(args.root, args.out)
