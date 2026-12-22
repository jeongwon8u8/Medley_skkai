"""Run from the approved private working directory. Create a new output path."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from inputs import prepare, require
from run_fold import CHANNELS
from results import save, table, scores, interval
from codl.fusion.montage import fit, decisions, predict

HERE = Path(__file__).resolve().parent


def report(out, cfg, uid, g, y, saved, meta):
    index = np.random.default_rng(cfg["bootstrap_seed"]).integers(
        len(y), size=(cfg["bootstrap"], len(y))
    )
    summary, paired = [], []
    fold_by = {(v["ch"], v["fold"], v["model"]): v for v in meta}
    for (ch, name), entry in saved.items():
        p = entry["prediction"]
        require(np.isfinite(p).all(), "missing prediction")
        err = abs(y - p)
        relevant = [row for row in meta if row["ch"] == ch and row["model"] == name]
        require(len(relevant) == 5, "incomplete folds")
        losses = []
        for f in range(1, 6):
            idx = entry["fold"] == f
            require(idx.sum() == 42, "fold mismatch")
            row = fold_by[ch, f, name]
            row.update(scores(y[idx], p[idx], g[idx]))
            losses.append(row["mae"])
        lo, hi = interval(err, index)
        means = {
            k: np.mean([v[k] for v in relevant])
            for k in (
                "validation",
                "df",
                "coef_change",
                "cosine",
                "main_change",
                "abs_interaction",
            )
        }
        summary.append(
            dict(
                ch=ch,
                model=name,
                **scores(y, p, g),
                **means,
                lo=lo,
                hi=hi,
                validation_sd=np.std([v["validation"] for v in relevant]),
                fold_sd=np.std(losses),
            )
        )
        for ref in ["ridge", "fixed", "dual"]:
            diff = err - abs(y - saved[ch, ref]["prediction"])
            left, right = interval(diff, index)
            paired.append(
                dict(
                    ch=ch,
                    model=name,
                    reference=ref,
                    delta=diff.mean(),
                    lo=left,
                    hi=right,
                )
            )
    prior = {
        (int(r["ch"]), r["model"]): float(r["mae"])
        for r in csv.DictReader(
            (HERE / "phase4_aggregate/comparison.csv").read_text().splitlines()
        )
    }
    for item in summary:
        ch, key = item["ch"], item["model"]
        old = {"moderate": "toward", "motor_aux": "penalty_motor"}.get(key, key)
        if (ch, old) in prior:
            require(abs(item["mae"] - prior[ch, old]) < 1e-5, "phase4 replay " + key)
    table(out / "comparison.csv", summary)
    table(out / "paired.csv", paired)
    table(out / "folds.csv", meta)
    table(
        out / "private.csv",
        [
            dict(
                ch=ch,
                model=name,
                uid=u,
                target=y[i],
                **{k: v[i] for k, v in entry.items()},
            )
            for (ch, name), entry in saved.items()
            for i, u in enumerate(uid)
        ],
    )


def run(args):
    start = perf_counter()
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    cfg = json.loads((HERE / "phase5.json").read_text())
    studies = {}
    for ch in [7, 20]:
        args.channels = ch
        studies[ch] = prepare(args)
    uid, g, y, _, folds, hashes = studies[7]
    require(
        np.array_equal(uid, studies[20][0]) and np.array_equal(y, studies[20][2]),
        "alignment",
    )
    save(out / "manifest.json", dict(hashes=hashes, config=cfg))
    trace, meta, saved = [], [], {}
    for f in sorted(folds):
        ref = None
        for ch in (7, 20):
            data = studies[ch][4][f]
            train, val, test = data["split"]
            order = np.r_[train, val, test]
            n = len(train)
            b = data["base"].astype(float)
            require(
                np.array_equal(b, folds[f]["base"])
                and all(
                    np.array_equal(i, j)
                    for i, j in zip(data["split"], folds[f]["split"])
                ),
                "anchor or split changed",
            )
            x = data["eeg"][order].reshape(len(uid), -1)
            c = data["c"][order]
            with np.load(
                args.private
                / "eeg_incremental_ablation_v1/evaluation"
                / f"{ch}ch_ridge_fold{f}.npz"
            ) as ck:
                a0 = float(ck["alpha"].item())
                w0 = ck["coef"].reshape(-1)
            runs, log, ref, state = fit(
                x, c, y[train] - b[train], y[val] - b[val], a0, cfg, ref
            )
            trace.extend(dict(ch=ch, fold=f, **row) for row in log)
            ridge = runs["ridge"][0]
            require(np.allclose(ridge.w, w0, atol=1e-6), "archived Ridge coefficients")
            weights = {}
            state.update(
                channels=np.asarray(CHANNELS[ch]), bias=np.array(ridge.main[:n].mean())
            )
            for name, (est, loss) in runs.items():
                idx = slice(-len(test), None)
                m = est.meta
                main = est.main[idx]
                inter = est.delta[idx]
                drift = main - ridge.main[idx]
                weights[name + "_w"] = est.w
                weights[name + "_u"] = est.u
                meta.append(
                    dict(
                        ch=ch,
                        fold=f,
                        model=name,
                        validation=loss,
                        alpha=m["alpha"],
                        t=m.get("t", ""),
                        gamma=m.get("attraction", 0),
                        profile=json.dumps(m.get("profile", [1, 1, 1])),
                        df=m["df"],
                        coef_change=np.linalg.norm(est.w - ridge.w)
                        / np.linalg.norm(ridge.w),
                        cosine=est.w
                        @ ridge.w
                        / (np.linalg.norm(est.w) * np.linalg.norm(ridge.w)),
                        main_change=abs(drift).mean(),
                        abs_interaction=abs(inter).mean(),
                    )
                )
                values = dict(
                    fold=f,
                    base=b[test],
                    main=main,
                    interaction=inter,
                    main_change=drift,
                    prediction=b[test] + main + inter,
                )
                entry = saved.setdefault(
                    (ch, name), {k: np.full(len(uid), np.nan) for k in values}
                )
                for k, v in values.items():
                    entry[k][test] = v
            path = out / f"fusion_{ch}_{f}.npz"
            np.savez_compressed(path, **state, **weights)
            with np.load(path, allow_pickle=False) as file:
                common = {k: file[k] for k in state}
                for name in runs:
                    loaded = dict(common, w=file[name + "_w"], u=file[name + "_u"])
                    p, main, delta = predict(loaded, x[idx], c[idx], b[test])
                    for k, v in [
                        ("prediction", p),
                        ("main", main),
                        ("interaction", delta),
                    ]:
                        require(
                            np.max(abs(saved[ch, name][k][test] - v)) < 1e-6,
                            "export mismatch",
                        )
        if args.smoke:
            break
    fields = list(dict.fromkeys(k for row in trace for k in row))
    table(out / "search.csv", [{k: row.get(k, "") for k in fields} for row in trace])
    if args.smoke:
        print("Smoke passed", len(meta), perf_counter() - start)
        return
    families = cfg["family"] + [
        "relative_" + k for k in ("dual", "moderate", "group", "moderate_group")
    ]
    loss = {
        k: np.array(
            [
                [
                    row["validation"]
                    for row in meta
                    if row["model"] == k and row["ch"] == ch
                ]
                for ch in (7, 20)
            ]
        )
        for k in families
    }
    winner, rows = decisions(loss, cfg)
    sensitivity = [
        decisions({k: np.delete(v, i, axis=1) for k, v in loss.items()}, cfg)[0]
        for i in range(5)
    ]
    save(
        out / "decision.json",
        dict(winner=winner, criteria=rows, leave_one_out=sensitivity),
    )
    table(out / "selection.csv", [dict(model=k, **v) for k, v in rows.items()])
    # Only the evaluation below uses held-out outcomes to score models.
    report(out, cfg, uid, g, y, saved, meta)
    result = dict(
        seconds=perf_counter() - start,
        cells=len(meta),
        records=len(saved) * len(y),
        winner=winner,
    )
    save(out / "complete.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("private", "clinical", "motor", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
