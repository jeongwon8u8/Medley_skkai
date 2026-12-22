"""Frozen primary research recipe. Refit from train + validation, no test data."""

from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
from codl.fusion.montage import design, Residual, predict
from codl.fusion.novel import fit_ridge
from inputs import prepare, require
from phase5_export import score
from run_fold import load_cache, CHANNELS

HERE = Path(__file__).resolve().parent


def fit_fixed_group(x, c, r_train, r_validation):
    """Training rows first, then validation. X,C are outputs of inputs.prepare."""
    cfg = json.loads((HERE / "phase5.json").read_text())
    n = len(r_train)
    require(
        len(x) == len(c) == n + len(r_validation) and c.shape[1] == 3, "train/val only"
    )
    x = x.reshape(len(x), -1)
    require(x.shape[1] in (896, 2560), "invalid channel count")
    z, state = design(x, c, n, cfg["rank"])
    _, params = fit_ridge(
        x,
        np.r_[r_train, r_validation],
        np.arange(n),
        np.arange(n, len(x)),
        np.logspace(-1, 5, 13),
    )
    alpha = params["alpha"]
    ridge = Residual(x, r_train, alpha)

    def loss(m):
        return abs(m.prediction[n:] - r_validation).mean()

    shared = min(
        (ridge.fit(z, alpha, t, mode="fixed") for t in cfg["interaction_grid"]),
        key=loss,
    )
    t = shared.meta["t"]
    chosen = min(
        [shared]
        + [
            ridge.fit(z, alpha, t, mode="fixed", profile=p) for p in cfg["profiles"][1:]
        ],
        key=loss,
    )
    state.update(w=chosen.w, u=chosen.u, bias=r_train.mean())
    return state, dict(alpha=alpha, t=t, profile=chosen.meta["profile"] or [1, 1, 1])


def replay(root, out):
    args = SimpleNamespace(
        private=root / "private/results",
        clinical=root / "private/raw/Clinical_Dataset.zip",
        motor=root / "motor.csv",
    )
    assert json.loads((out / "decision.json").read_text())["winner"] == "fixed_group"
    for ch, key in [(7, "lead_leapd_7"), (20, "lead_common_20")]:
        args.channels = ch
        uid, g, y, raw, folds, _ = prepare(args)
        eeg = load_cache(
            args.private
            / "unified_fusion_210/lead_features"
            / key
            / "features_all.npz",
            ch,
            uid,
        )
        for f, d in folds.items():
            tr, va, te = d["split"]
            idx = np.r_[tr, va]
            state, params = fit_fixed_group(
                d["eeg"][idx], d["c"][idx], y[tr] - d["base"][tr], y[va] - d["base"][va]
            )
            path = out / "locked_fusion" / f"{ch}ch_fold{f}.npz"
            p = score(path, eeg[te], CHANNELS[ch], raw[te], g[te], d["base"][te])
            q = predict(
                state, d["eeg"][te].reshape(len(te), -1), d["c"][te], d["base"][te]
            )
            for a, b in zip(p, q):
                require(np.max(abs(a - b)) < 1e-6, "refit drift")
            print(ch, f, params)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    replay(args.root, args.out)
