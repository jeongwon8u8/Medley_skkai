"""Phase 2. First lock decisions across all folds, then evaluate once."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from inputs import prepare, require
from run_fold import CHANNELS
from pilot import restore, check_references
from results import save, summarize, table
from codl.fusion.structured import candidates, metric_ridge, montage_blocks

HERE = Path(__file__).resolve().parent


def tune(stream, val, validation_residual):
    best, log = {}, []
    for name, p, info in stream:
        err = float(np.mean(abs(validation_residual - p[val])))
        require(np.isfinite(p).all() and np.isfinite(err), "Nonfinite candidate")
        meta = dict(info, validation_mae=err)
        log.append(dict(model=name, **meta))
        if name not in best or err < best[name][1]["validation_mae"]:
            best[name] = (p, meta)
    return best, log


def montage(small, large, order, r, cfg):
    a, b, d = montage_blocks(small[order], large[order], CHANNELS[7], CHANNELS[20])
    grid = np.logspace(*cfg["ridge_logspace"])
    blocks = [("raw20", large[order].reshape(len(order), -1)), ("common", a)]
    if np.linalg.norm(b[: len(r)]) > 1e-9:
        blocks.append(("contrast", np.column_stack([a, b])))
    blocks.append(("extras", np.column_stack([a, b, d])))
    for key, z in blocks:
        for alpha, (pred, df) in zip(grid, metric_ridge(z, r, grid)):
            yield (
                key,
                pred,
                dict(
                    alpha=float(alpha),
                    df=df,
                    dimension=z.shape[1],
                    parameters=z.shape[1] + 1,
                ),
            )


def execute(args):
    start = perf_counter()
    torch.set_num_threads(1)
    cfg = {
        **json.loads((HERE / "config.json").read_text()),
        **json.loads((HERE / "phase2.json").read_text()),
    }
    seeds = cfg["pilot"][:1] if args.smoke else cfg["pilot"]
    args.channels = 7
    study = prepare(args)
    uid, g, y, _, folds, hashes = study
    args.out.mkdir(parents=True, exist_ok=False)
    logs, records, decisions, predictions = {}, [], {}, []
    for f in sorted(folds):
        data = folds[f]
        train, val, test = data["split"]
        order = np.r_[train, val, test]
        n = len(train)
        base = data["base"]
        refs = {s: restore(args.private, data, f, s, y) for s in seeds}
        x = data["eeg"][order].reshape(len(y), -1)
        target = y[train] - base[train]
        va = np.arange(n, n + len(val))
        candidate = candidates(x, data["c"][order], g[train], target, cfg, CHANNELS[7])
        fits, logs[f] = tune(candidate, va, y[val] - base[val])
        # A nonpositive explained fraction in every group gives exactly X.
        for key in ("select_channel", "select_group", "select_global"):
            if key not in fits:
                ref, meta = refs[seeds[0]]["original_ridge"]
                fits[key] = (
                    ref[order] - base[order],
                    dict(meta, dimension=x.shape[1], fallback=True, strength=0.0),
                )
        pooled = {
            k: np.mean([refs[s][k][0] for s in seeds], axis=0)
            for k in ("original_ridge", "concat_residual")
        }
        pooled["clinical"] = base
        scores = {k: float(abs(p[val] - y[val]).mean()) for k, p in pooled.items()}
        scores.update({k: m["validation_mae"] for k, (_, m) in fits.items()})
        winner = min(scores, key=scores.get)
        decisions[f] = dict(
            winner=winner,
            validation=scores,
            fits={k: m for k, (_, m) in fits.items()},
            baseline_alpha=refs[seeds[0]]["original_ridge"][1]["alpha"],
        )
        for s in seeds:
            runs = {
                k: (p, dict(m, dimension=x.shape[1])) for k, (p, m) in refs[s].items()
            }
            runs["clinical"] = (
                base,
                dict(dimension=3, parameters=0, validation_mae=scores["clinical"]),
            )
            for key, (p, meta) in fits.items():
                runs[key] = (base + p[np.argsort(order)], meta)
            runs["selected"] = runs[winner]
            for name, (p, m) in runs.items():
                records.append((name, s, f, test, p[test], base[test], m))
                predictions.extend(
                    dict(
                        model=name,
                        fold=f,
                        seed=s,
                        uid=uid[i],
                        base=base[i],
                        prediction=p[i],
                        correction=p[i] - base[i],
                    )
                    for i in test
                )
        if args.smoke:
            break
    save(args.out / "grid.json", logs)
    save(args.out / "locked.json", decisions)
    save(args.out / "run.json", dict(hashes=hashes, config=cfg, seeds=seeds))
    table(args.out / "patient_seed.csv", predictions)
    if args.smoke:
        require(all(np.isfinite(row[4]).all() for row in records), "Smoke predictions")
        print("Smoke OK", len(records), perf_counter() - start)
        return
    eligible = []
    for name in sorted(set.intersection(*(set(v["fits"]) for v in decisions.values()))):
        diff = np.array(
            [
                v["validation"]["original_ridge"] - v["validation"][name]
                for v in decisions.values()
            ]
        )
        if (
            diff.mean() >= cfg["min_improvement"]
            and (diff > 0).sum() >= cfg["min_wins"]
        ):
            eligible.append(name)
    save(args.out / "extension.json", eligible)
    if eligible:
        args.channels = 20
        other_uid, _, _, _, more, _ = prepare(args)
        require(np.array_equal(other_uid, uid), "Montage identity")
        extra = {}
        for f, data in folds.items():
            train, val, test = data["split"]
            order = np.r_[train, val, test]
            base = data["base"]
            r = y[train] - base[train]
            big = more[f]["eeg"]
            va = np.arange(len(train), len(train) + len(val))
            stream = montage(data["eeg"], big, order, r, cfg)
            fit, _ = tune(stream, va, y[val] - base[val])
            for key in eligible:
                stream = candidates(
                    big[order].reshape(len(y), -1),
                    data["c"][order],
                    g[train],
                    r,
                    cfg,
                    CHANNELS[20],
                    family=key,
                )
                sub, _ = tune(
                    (t for t in stream if t[0] == key), va, y[val] - base[val]
                )
                if key in sub:
                    fit[key + "_20"] = sub[key]
            extra[f] = {k: m for k, (_, m) in fit.items()}
            for k, (p, m) in fit.items():
                for s in seeds:
                    records.append(
                        (k, s, f, test, base[test] + p[-len(test) :], base[test], m)
                    )
        save(args.out / "montage.json", extra)
    save(args.out / "references.json", check_references(args, study))
    summarize(args.out, records, uid, y, g, cfg, seeds)
    stats = json.loads((args.out / "summary.json").read_text())
    require(not stats["incomplete"], "Missing results")
    rows = []
    for k, v in stats["models"].items():
        val_score = (
            np.mean(
                [
                    d["validation"][d["winner"] if k == "selected" else k]
                    for d in decisions.values()
                ]
            )
            if k in decisions[1]["validation"] or k == "selected"
            else v["fold_seed_validation_mae"]["mean"]
        )
        rows.append(
            dict(
                model=k,
                validation=val_score,
                **v["ensemble"],
                low=v["mae_ci95"][0],
                high=v["mae_ci95"][1],
                seed_sd=v["seed_stats"]["mae"]["sd"],
                parameters=v["fold_seed_parameters"]["mean"],
            )
        )
    table(args.out / "comparison.csv", rows)
    save(
        args.out / "complete.json",
        dict(seconds=perf_counter() - start, records=len(records)),
    )
    print("Finished", len(records), eligible)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ["private", "clinical", "motor", "out"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    execute(parser.parse_args())
