"""In-place study reader; run only in a private scratch directory."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from inputs import prepare, require
from phase4_fit import train
from results import save, table, scores, interval

HERE = Path(__file__).resolve().parent


def summarize(out, uid, y, groups, pred, meta, cfg):
    boot = np.random.default_rng(cfg["bootstrap_seed"]).integers(
        len(uid), size=(cfg["bootstrap"], len(uid))
    )
    rows = []
    errors = {}
    per_seed = []
    for ch, name in sorted(set((c, k) for c, k, s in pred)):
        seeds = sorted(s for c, k, s in pred if c == ch and k == name)
        estimates = []
        losses = []
        for s in seeds:
            p = pred[ch, name, s]
            require(np.isfinite(p).all(), "missing OOF")
            m = scores(y, p, groups)
            estimates.append(m)
            losses.append(abs(y - p))
            per_seed.append(dict(ch=ch, model=name, seed=s, **m))
        err = errors[ch, name] = np.mean(losses, axis=0)
        points = [v for v in meta if v["ch"] == ch and v["model"] == name]
        require(len(points) == len(seeds) * 5, "missing cells")
        avg = {k: np.mean([a[k] for a in estimates]) for k in estimates[0]}
        stats = {
            k: np.mean([a[k] for a in points])
            for k in (
                "validation",
                "df",
                "main_drift",
                "relative_drift",
                "cosine",
                "abs_delta",
            )
        }
        lo, hi = interval(err, boot)
        rows.append(
            dict(
                ch=ch,
                model=name,
                runs=len(seeds),
                **avg,
                **stats,
                seed_sd=np.std([a["mae"] for a in estimates]) if len(seeds) > 1 else "",
                lo=lo,
                hi=hi,
            )
        )
    contrasts = []
    for row in rows:
        key = (row["ch"], row["model"])
        for ref in ["ridge", "dual"]:
            d = errors[key] - errors[key[0], ref]
            lo, hi = interval(d, boot)
            row["delta_" + ref] = d.mean()
            contrasts.append(
                dict(
                    ch=key[0], model=key[1], reference=ref, delta=d.mean(), lo=lo, hi=hi
                )
            )
    montage = []
    for name in ("ridge", "combined", "dual", "fixed", "group"):
        diff = errors[20, name] - errors[7, name]
        change = diff - (errors[20, "ridge"] - errors[7, "ridge"])
        lo, hi = interval(change, boot)
        montage.append(
            dict(
                model=name,
                mae20_minus_7=diff.mean(),
                relative_change=change.mean(),
                lo=lo,
                hi=hi,
            )
        )
    table(out / "comparison.csv", rows)
    table(out / "paired.csv", contrasts)
    table(out / "montage.csv", montage)
    table(out / "seeds.csv", per_seed)
    table(out / "folds.csv", meta)
    prior = {
        a["model"]: float(a["mae"])
        for a in csv.DictReader(
            (HERE / "phase3_aggregate/comparison.csv").read_text().splitlines()
        )
    }
    for key, old in [
        ((7, "dual"), "dual8"),
        ((7, "fixed"), "fixed"),
        ((7, "combined"), "combined"),
        ((7, "ridge"), "original_ridge"),
        ((20, "ridge"), "ridge20"),
    ]:
        require(abs(errors[key].mean() - prior[old]) < 1e-5, "Phase 3 drift " + old)


def run(args):
    start = perf_counter()
    cfg = {}
    for file in ["config.json", "phase2.json", "phase3.json", "phase4.json"]:
        cfg.update(json.loads((HERE / file).read_text()))
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    logs, meta, pred, private, policy = {}, [], {}, [], {}
    for ch in (7, 20):
        args.channels = ch
        uid, g, y, _, folds, hashes = prepare(args)
        if ch == 7:
            original_uid = uid
            anchors = {f: d["base"] for f, d in folds.items()}
            save(out / "manifest.json", dict(inputs=hashes, config=cfg))
        require(np.array_equal(original_uid, uid), "montage order")
        for f, data in sorted(folds.items()):
            tr, va, te = data["split"]
            order = np.r_[tr, va, te]
            target = slice(-len(te), None)
            b = data["base"]
            require(np.array_equal(anchors[f], b), "clinical anchor changed")
            with np.load(
                args.private
                / "eeg_incremental_ablation_v1/evaluation"
                / f"{ch}ch_ridge_fold{f}.npz"
            ) as ck:
                archive = dict(
                    alpha=float(ck["alpha"].item()),
                    coef=ck["coef"].reshape(-1),
                    bias=ck["bias"].item(),
                )
            runs, trace = train(
                data["eeg"][order],
                data["c"][order],
                g[order],
                y[tr] - b[tr],
                y[va] - b[va],
                archive,
                f,
                cfg,
                cfg["seeds"][:1] if args.smoke else cfg["seeds"],
            )
            logs[f"{ch}_{f}"] = trace
            if ch == 7:
                policy[f] = next(
                    row["winner"] for row in trace if row["model"] == "policy"
                )
            ref = runs["ridge", 0][1]
            coef = {}
            for (name, s), (loss, est) in runs.items():
                main = est.main[target]
                delta = est.delta[target]
                wdiff = est.w - ref.w
                prefix = f"{name}_{s}"
                coef[prefix + "_w"] = est.w
                coef[prefix + "_change"] = wdiff
                coef[prefix + "_u"] = est.u
                intercept = est.main[: len(tr)].mean()
                coef[prefix + "_intercept"] = intercept
                require(
                    np.allclose(
                        data["eeg"][te].reshape(len(te), -1) @ est.w + intercept,
                        main,
                        atol=1e-5,
                    ),
                    "OOF main replay",
                )
                pred.setdefault((ch, name, s), np.full(len(uid), np.nan))[te] = (
                    b[te] + main + delta
                )
                denom = np.linalg.norm(ref.w)
                cosine = (
                    float(est.w @ ref.w / (denom * np.linalg.norm(est.w)))
                    if np.any(est.w)
                    else np.nan
                )
                meta.append(
                    dict(
                        ch=ch,
                        fold=f,
                        model=name,
                        seed=s,
                        validation=loss,
                        alpha=est.meta["alpha"],
                        t=est.meta.get("t", ""),
                        profile=json.dumps(est.meta.get("profile") or [1, 1, 1]),
                        df=est.meta["df"],
                        cosine=cosine,
                        relative_drift=np.linalg.norm(wdiff) / denom,
                        main_drift=abs(main - ref.main[target]).mean(),
                        abs_delta=abs(delta).mean(),
                        dimension=len(est.u),
                    )
                )
                for i, ix in enumerate(te):
                    private.append(
                        dict(
                            ch=ch,
                            model=name,
                            seed=s,
                            fold=f,
                            uid=uid[ix],
                            base=float(b[ix]),
                            ridge_main=ref.main[target][i],
                            main=main[i],
                            change=main[i] - ref.main[target][i],
                            interaction=delta[i],
                            prediction=b[ix] + main[i] + delta[i],
                        )
                    )
            np.savez_compressed(out / f"coef_{ch}_{f}.npz", **coef)
            if args.smoke:
                break
    decisions = {}
    for name in cfg["primary"]:

        def values(k):
            return np.array(
                [v["validation"] for v in meta if v["ch"] == 7 and v["model"] == k]
            )

        gain = values("ridge") - values(name)
        decisions[name] = dict(
            gain=float(gain.mean()),
            wins=int(sum(gain > 0)),
            eligible=bool(
                len(gain) == 5
                and gain.mean() >= cfg["threshold"]
                and sum(gain > 0) >= cfg["wins"]
            ),
        )
    save(out / "decisions.json", dict(policy=policy, criteria=decisions))
    save(out / "locked.json", logs)
    if not args.smoke:
        lookup = dict(zip(uid, y))
        for row in private:
            row["target"] = lookup[row["uid"]]
        summarize(out, uid, y, g, pred, meta, cfg)
        for row in meta:
            idx = folds[row["fold"]]["split"][2]
            row["mae"] = abs(
                y[idx] - pred[row["ch"], row["model"], row["seed"]][idx]
            ).mean()
        table(out / "fold_scores.csv", meta)
    table(out / "predictions_private.csv", private)
    result = dict(seconds=perf_counter() - start, cells=len(meta), rows=len(private))
    save(out / "complete.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("private", "clinical", "motor", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
