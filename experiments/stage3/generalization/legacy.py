"""Diagnostic only. Reproduce all 9 early age/sex fusion heads, with a fixed centering control."""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from study import require, study

# isort: split
import run_fusions as original


def run(root, out):
    torch.set_num_threads(1)
    _, _uid, arrays, c, y, folds, g = study(root)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for ch in [7, 20]:
        for method in original.METHODS:
            for f, (tr, va, te) in folds.items():
                for control in [False, True]:
                    offset = y[tr].mean() if control else 0.0
                    label = y - offset
                    label[te] = np.nan
                    inputs = (arrays, c[:, :2], label, folds, g)
                    x, _, _, _ = original.inputs(inputs, f, ch, "cpu")
                    cfg = dict(original.BUDGET, channels=ch)
                    with tempfile.TemporaryDirectory() as folder:
                        path = Path(folder)
                        info = original.train_candidate(
                            method, cfg, x, tr, va, label, path
                        )
                        ck = torch.load(
                            path / "checkpoint.pt",
                            map_location="cpu",
                            weights_only=True,
                        )
                    model = original.make_model(method, cfg, "cpu").eval()
                    model.load_state_dict(ck["state_dict"])
                    with torch.no_grad():
                        v = original.predict(model, x, va, method)[0].numpy() + offset
                        p = original.predict(model, x, te, method)[0].numpy() + offset
                    require(
                        p.shape == y[te].shape and np.isfinite(p).all(), "shape/finite"
                    )
                    np.testing.assert_allclose(
                        abs(v - y[va]).mean(), info["validation"]["mae"], atol=1e-5
                    )
                    rows.append(
                        {
                            "channel": ch,
                            "model": method,
                            "centered": control,
                            "fold": f,
                            "seed": cfg["seed"],
                            "epoch": info["selected_epoch"],
                            "val_mae": abs(v - y[va]).mean(),
                            "mae": abs(p - y[te]).mean(),
                            "bias": (p - y[te]).mean(),
                            "pred_mean": p.mean(),
                            "pred_sd": p.std(),
                            "outside": int(((p > 30) | (p < 0)).sum()),
                        }
                    )
            print(ch, method, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "legacy_folds.csv", index=False)
    df.groupby(["channel", "model", "centered"]).agg(
        mae=("mae", "mean"),
        validation=("val_mae", "mean"),
        bias=("bias", "mean"),
        max_fold=("mae", "max"),
        outside=("outside", "sum"),
    ).to_csv(out / "legacy.csv")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
