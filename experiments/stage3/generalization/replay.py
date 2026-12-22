"""Verify archived weights, original folds and residual definitions before scoring."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from study import S4, SEEDS, inputs, modules, require, standardize, study

# isort: split
from run_fold import ridge

# isort: split
from codl.fusion.interaction_audit import Residual, cross, standard
from codl.fusion.residual_fusion import ResidualFusion
from codl.fusion.structured import products


def frame(path, uid):
    f = pd.read_csv(path).set_index("subject_uid", verify_integrity=True)
    require(set(f.index) == set(uid), "Wrong patients")
    return f.loc[uid]


def dual8(x, c, b, tr, va, te, ytr, yva, alpha):
    order = np.r_[tr, va, te]
    n = len(tr)
    z = x[order].reshape(len(x), -1)
    pcs = products(z, np.ones((len(z), 1)), n, 8)[0]
    inter = cross(pcs, standard(c[order], n))
    model = Residual(z, ytr - b[tr], alpha)
    cfg = json.loads((S4 / "novel_fusion/phase3.json").read_text())
    grid = [model.fit(inter, a, t) for a in cfg["main"] for t in cfg["interaction"]]

    def loss(est):
        return np.mean(abs(est.prediction[n : n + len(va)] + b[va] - yva))

    best = min(grid, key=loss)
    return best.prediction[-len(te) :] + b[te]


def run(data, out):
    res, uid, arrays, c, y, folds, g = study(data)
    encoder, prior, _, ab = modules(data)
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    require(
        inputs.digest(data / "test_subjects.csv")
        == "6dc35934074cd9336b031be67fd6b5aecbef9ff4dcf9b009aab8f8cc844bd694",
        "Wrong external cohort",
    )
    ext = pd.read_csv(data / "test_subjects.csv").set_index(
        "subject_uid", verify_integrity=True
    )
    require(len(ext) == 14 and not set(ext.index) & set(uid), "BrainLat")
    xe = np.column_stack([ext.age, ext.sex.map({"M": 1, "F": 0})])
    require(np.isfinite(xe).all(), "BrainLat C0")
    c0 = np.vstack([c[:, :2], xe])
    ids = np.arange(210, 224)
    baseline, external = [], []
    pred = pd.DataFrame({"subject_uid": uid, "cohort": g, "target": y, "fold": 0})
    audit = []
    abdir = res / "eeg_incremental_ablation_v1/evaluation"
    versions = ["clinical_anchored_v1", "fusion_10seed_v1"]
    for f, (tr, va, te) in folds.items():
        pred.loc[te, "fold"] = f
        h, b = inputs.check_tokens(res, f, uid, (tr, va, te), g, {})
        hstd = torch.Tensor(standardize(h, tr))
        vals, _ = prior.preprocess(c[:, :2], c[:, 2], g, tr)
        extrows = np.r_[va, te]
        with np.load(res / versions[0] / f"clinical_fold{f}/tokens.npz") as cache:
            np.testing.assert_array_equal(cache["seeds"], SEEDS)
            for j, s in enumerate(SEEDS):
                ck = torch.load(
                    res / f"unified_fusion_210/clinical_mlp/fold{f}/seed{s}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                net = encoder("mlp", vals[tr]).eval()
                net.load_state_dict(ck["state_dict"])
                with torch.inference_mode():
                    np.testing.assert_allclose(
                        net.encode(vals[extrows]), h[extrows, j], atol=2e-5
                    )
                    np.testing.assert_allclose(
                        net(vals[extrows]) + ck["center"],
                        cache["prediction"][extrows, j],
                        atol=2e-5,
                    )
        pred.loc[te, "clinical"] = b[te]
        pred.loc[te, "mean"] = y[tr].mean()
        p = ridge(c0, y, tr, va, np.r_[te, ids])
        pred.loc[te, "C0"] = p[: len(te)]
        baseline.append(y[tr].mean())
        external.append(p[len(te) :])
        filled = c.copy()
        filled[:, 0] = standardize(c[:, :1], tr)[:, 0]
        for group in set(g):
            v = c[tr[g[tr] == group], 2]
            filled[g == group, 2] = np.nan_to_num(
                (c[g == group, 2] - np.nanmean(v)) / np.nanstd(v)
            )
        for ch in (7, 20):
            x = standardize(arrays[ch], tr)
            e = torch.Tensor(x)
            labels = torch.Tensor(y)
            labels[te] = torch.nan
            r, alpha, w, bias = ab.ridge(
                (e, hstd, labels, torch.Tensor(b)), (tr, va, te)
            )
            with np.load(abdir / f"{ch}ch_ridge_fold{f}.npz") as saved:
                np.testing.assert_allclose(
                    [alpha, bias], [saved["alpha"], saved["bias"]], atol=2e-6
                )
                np.testing.assert_allclose(w, saved["coef"], atol=2e-6)
            pred.loc[te, f"ridge{ch}"] = r
            pred.loc[te, f"dual{ch}"] = dual8(
                x, filled, b, tr, va, te, y[tr], y[va], alpha
            )
            with np.load(abdir / f"{ch}ch_diagnostics.npz") as diag:
                np.testing.assert_array_equal(diag["uid"], uid)
                predictions = []
                for j, seed in enumerate(SEEDS):
                    folder = (
                        res
                        / versions[j // 5]
                        / f"validation/{ch}ch/fold{f}/concat_residual/seed{seed}"
                    )
                    info = json.loads((folder / "validation.json").read_text())
                    ck = torch.load(
                        folder / "checkpoint.pt", map_location="cpu", weights_only=True
                    )
                    scale = float((y[tr] - b[tr]).std())
                    np.testing.assert_allclose(scale, ck["scale"], atol=2e-6)
                    model = ResidualFusion(ch, False).eval()
                    model.load_state_dict(ck["state"])
                    with torch.no_grad():
                        raw = b + scale * model(e, hstd).numpy()
                    p = b if ck["fallback"] else raw
                    require(ck["fallback"] == info["fallback"], "fallback mismatch")
                    np.testing.assert_allclose(
                        np.mean(abs(p[va] - y[va])), info["validation_mae"], atol=1e-5
                    )
                    diff = float(np.max(abs(p[te] - diag["full"][te, j])))
                    require(diff < 3e-5, "Concat checkpoint drift")
                    predictions.append(p[te])
                    audit.append(
                        {
                            "ch": ch,
                            "fold": f,
                            "seed": seed,
                            "alpha": alpha,
                            "scale": scale,
                            "fallback": ck["fallback"],
                            "max_diff": diff,
                            "val_mae": info["validation_mae"],
                        }
                    )
                pred.loc[te, f"concat{ch}"] = np.mean(predictions, axis=0)
    for ch in (7, 20):
        old = frame(abdir / f"{ch}ch_oof.csv", uid)
        fusion = frame(
            res / versions[1] / f"evaluation/predictions/ensemble_10seed/{ch}ch.csv",
            uid,
        )
        for table in (old, fusion):
            for key in ("cohort", "fold", "target"):
                np.testing.assert_array_equal(table[key], pred[key])
            np.testing.assert_allclose(table.clinical_only, pred.clinical, atol=3e-6)
        for key, name in [("full", "concat"), ("eeg_residual_ridge", "ridge")]:
            np.testing.assert_allclose(old[key], pred[f"{name}{ch}"], atol=5e-6)
            pred[f"{name}{ch}"] = old[key].values
        np.testing.assert_allclose(fusion.concat_residual, old.full, atol=1e-6)
        pred["clinical"] = old.clinical_only.values
        for key in fusion.columns.difference(
            ["target", "cohort", "fold", "concat_residual", "clinical_only"]
        ):
            pred[key + str(ch)] = fusion[key].values
        for key in old.columns.difference(
            ["target", "cohort", "fold", "full", "clinical_only", "eeg_residual_ridge"]
        ):
            pred[key + str(ch)] = old[key].values
        report = pd.read_csv(S4 / "novel_fusion/phase4_aggregate/comparison.csv")
        for name in ["ridge", "dual"]:
            expected = report[(report.ch == ch) & (report.model == name)].mae.item()
            np.testing.assert_allclose(
                np.mean(abs(pred[f"{name}{ch}"] - y)), expected, atol=1e-5
            )
    pred.to_csv(out / "internal.csv", index=False)
    pd.DataFrame(audit).to_csv(out / "checkpoints.csv", index=False)
    # External scores are opened only after predicting all fourteen subjects.
    pd.DataFrame(
        {
            "subject_uid": ext.index,
            "cohort": "BrainLat",
            "target": ext.moca_total.values,
            "C0": np.mean(external, axis=0),
            "mean": np.mean(baseline),
        }
    ).to_csv(out / "external.csv", index=False)
    print(
        "PASS",
        len(audit),
        max(row["max_diff"] for row in audit),
        sum(row["fallback"] for row in audit),
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
