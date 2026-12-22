"""Run from the repository root with PYTHONPATH=src. Default is audit only."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import traceback
import warnings
from time import perf_counter

import numpy as np
import scipy
import sklearn
import torch

from codl.fusion import novel
from inputs import digest, prepare, require
from results import probes, save, summarize, table

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def select_pilot(path, cfg, hashes):
    """Select within each outer fold. Never read the pilot test predictions or scores."""
    meta = json.loads((path / "manifest.json").read_text())
    require(meta["channels"] == 7 and meta["seeds"] == cfg["pilot"] and
            meta["hashes"] == hashes and meta["config"] == cfg, "Incompatible pilot")
    choices = {}
    for fold in range(1, 6):
        runs = [json.loads((path / f"fold{fold}" / f"seed{s}" / "fits.json").read_text())
                for s in cfg["pilot"]]
        eligible = set.intersection(*(set(r) for r in runs))
        candidates = sorted(n for n in eligible if n.startswith(("linear_", "ridge_", "mlp_"))
                            or n in ("original_gain", "original_mse", "original_mae"))
        require(bool(candidates), "No complete pilot challenger")
        choices[fold] = min(candidates, key=lambda n: np.mean(
            [r[n]["validation_mae"] for r in runs]))
    return choices


def run_fold(args, cfg, data, fold, seed, uid, groups, y, raw, records, issues, probe_rows):
    tr, va, te = data["split"]
    eeg, h, base, c = (data[key] for key in ("eeg", "h", "base", "c"))
    scale = data["scale"]
    z = eeg.reshape(len(y), -1)
    target = y - base
    alphas = np.logspace(*cfg["ridge_logspace"])
    folder = args.out / f"fold{fold}" / f"seed{seed}"
    folder.mkdir(parents=True)
    output = []
    details = {}
    choice = args.winners.get(fold)
    fixed = {"clinical", "eeg_ridge", "original_ridge", "concat_residual",
             *cfg["factorial"].values()}

    def wanted(name):
        return choice is None or name in fixed or name == choice

    def error(name, exc):
        issues.append(dict(fold=fold, seed=seed, model=name, status="failed",
                           reason=str(exc), trace=traceback.format_exc()))
        save(folder / "issues.json", issues)

    def record(name, pred, width, info, extra=0):
        require(np.isfinite(pred).all(), "Nonfinite prediction")
        meta = dict(info, dimension=width, scale=scale, residualizer_parameters=extra)
        meta["parameters"] += extra
        meta.setdefault("fit_seconds", 0.)
        details[name] = meta
        records.append((name, seed, fold, te, pred[te], base[te], meta))
        if name == choice:
            records.append(("validation_selected", seed, fold, te, pred[te], base[te], meta))
        for role, rows in [("validation", va), ("test", te)]:
            for i in rows:
                output.append(dict(model=name, seed=seed, fold=fold, split=role,
                                   uid=uid[i], cohort=groups[i], truth=y[i], base=base[i],
                                   prediction=pred[i], correction=pred[i] - base[i]))

    def ridge(name, x, extra=0, eeg_only=False, note=None):
        if not wanted(name):
            return
        if name in getattr(args, "restored", {}):
            pred, info = args.restored[name]
            record(name, pred, x.shape[1], info, extra)
            return
        try:
            tic = perf_counter()
            p, info = novel.fit_ridge(x, y if eeg_only else target, tr, va, alphas)
            info["fit_seconds"] = perf_counter() - tic
            record(name, p if eeg_only else base + p, x.shape[1], dict(info, **(note or {})), extra)
        except Exception as exc:
            error(name, exc)

    def net(name, x, loss, extra=0, concat=False):
        if not wanted(name):
            return
        if name in getattr(args, "restored", {}):
            pred, info = args.restored[name]
            record(name, pred, z.shape[1], info, extra)
            return
        try:
            tic = perf_counter()
            delta, info = novel.neural(x, h, y, base, tr, va, scale, seed, loss,
                                       cfg["training"], args.device, concat)
            info["fit_seconds"] = perf_counter() - tic
            record(name, base + delta, z.shape[1] if concat else x.shape[1], info, extra)
        except Exception as exc:
            error(name, exc)

    record("clinical", base, 3, dict(parameters=0, validation_mae=float(abs(target[va]).mean())))
    ridge("eeg_ridge", z, eeg_only=True)
    net("concat_residual", eeg, "huber", concat=True)
    ridge("original_ridge", z)
    ridge("mean_pool", eeg.mean(1))
    try:
        tic = perf_counter()
        projections = novel.compress(z, tr, cfg["pca"]) if choice is None else ()
        pca_seconds = None
        for k, projected, note in projections:
            if pca_seconds is None:
                pca_seconds = perf_counter() - tic
            note["shared_pca_seconds"] = pca_seconds
            if projected is None:
                issues.append(dict(model=f"pca_{k}", fold=fold, seed=seed,
                                   status="infeasible", **note))
            else:
                ridge(f"pca_{k}", projected, note=note)
    except Exception as exc:
        error("pca", exc)

    for method in cfg["representations"]:
        if choice and method not in ("original", "linear") and not choice.startswith(method + "_"):
            continue
        try:
            tic = perf_counter()
            x, extra = ((z, 0) if method == "original" else
                        novel.remove_clinical(c, z, tr, method, seed, cfg["residualizer"]))
            transform_seconds = perf_counter() - tic if method != "original" else 0.
        except Exception as exc:
            error(method, exc)
            continue
        if method != "original":
            ridge(method + "_ridge", x, extra)
        # Keep clinical re-entry as a separate arm; no clinical hidden in factorial heads.
        if method != "original":
            ridge(method + "_plus_clinical", np.column_stack((x, c)), extra)
        for loss in cfg["losses"]:
            net(method + "_" + loss, x, loss, extra)
        for key, info in details.items():
            if key.startswith(method + "_"):
                info["shared_transform_seconds"] = transform_seconds
        try:
            probe_rows.append(dict(fold=fold, seed=seed, representation=method,
                                   metrics=probes(x, raw, tr, te)))
        except Exception as exc:
            error(method + "_probe", exc)
    table(folder / "predictions_private.csv", output)
    save(folder / "fits.json", details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, default=Path("/workspace/private/results"))
    parser.add_argument("--clinical", type=Path, required=True)
    parser.add_argument("--motor", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--channels", type=int, choices=[7, 20], default=7)
    parser.add_argument("--stage", choices=["pilot", "expanded"], default="pilot")
    parser.add_argument("--pilot-dir", type=Path, help="Locked 7ch pilot for expansion")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    seeds = cfg[args.stage]
    require(seeds == list(range(7, 30 if args.stage == "pilot" else 100, 10)), "Seed lock")
    require(args.stage != "pilot" or args.channels == 7, "Pilot is 7ch")
    if args.fit:
        require(args.out is not None, "Set --out to a new private directory")
        out = args.out.resolve()
        require(not out.is_relative_to(ROOT), "Keep patient records outside Git")
        require(not out.exists(), "Refusing to overwrite an existing run")
    uid, groups, y, raw, folds, hashes = prepare(args)
    args.winners = {}
    if args.stage == "expanded":
        require(args.pilot_dir is not None, "Expansion requires --pilot-dir")
        args.winners = select_pilot(args.pilot_dir, cfg, hashes)
    print("Verified 210 subjects, frozen features, 5 splits and clinical OOF memberships.")
    if not args.fit:
        return
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    files = [*HERE.glob("*.py"), Path(novel.__file__), ROOT / "src/codl/fusion/residual_fusion.py",
             HERE.parent / "cross_attention" / "run_fold.py",
             ROOT / "src/codl/fusion/eeg_tokenizer.py",
             ROOT / "src/codl/fusion/clinical_tokenizer.py"]
    save(out / "manifest.json", dict(config=cfg, channels=args.channels, seeds=seeds,
         device=args.device, hashes=hashes, python=platform.python_version(),
         validation_selected=args.winners,
         libraries=[np.__version__, sklearn.__version__, scipy.__version__, torch.__version__],
         code={str(f.relative_to(ROOT)): digest(f) for f in files},
         git=subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()))
    records, issues, probe_rows = [], [], []
    for fold, data in folds.items():
        for seed in seeds:
            print(f"Fold {fold}, seed {seed}", flush=True)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                run_fold(args, cfg, data, fold, seed, uid, groups, y, raw, records, issues, probe_rows)
            issues.extend(dict(fold=fold, seed=seed, status="warning", reason=str(w.message))
                          for w in caught)
            save(out / "issues.json", issues)
            save(out / "probes.json", probe_rows)
    summarize(out, records, uid, y, groups, cfg, seeds)
    if any(row["status"] == "failed" for row in issues):
        raise SystemExit("Partial run. Review issues.json before using results.")


if __name__ == "__main__":
    main()
