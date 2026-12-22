"""Run in an approved private directory with original archives restored."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.stats import norm, spearmanr
import torch
from inputs import prepare, require
from pilot import restore, check_references
from run_fold import CHANNELS, load_cache
from results import table, save, summarize
from phase3_fit import fit, HERE
from codl.fusion.kernel_residual import alignment, interval_radius, interval_metrics


def report_intervals(out, rows, levels):
    table(out / "intervals_private.csv", rows)
    summary = []
    for name in sorted({a["model"] for a in rows}):
        for level in levels:
            subset = [a for a in rows if a["level"] == level and a["model"] == name]

            def col(k):
                return np.array([a[k] for a in subset])

            for method in ["raw", "calibrated"]:
                if method == "raw" and name in [
                    "constant",
                    "clinical_sd",
                    "reliability",
                ]:
                    continue
                radius = col(method)
                corr = (
                    spearmanr(
                        col("sd"), abs(col("target") - col("prediction"))
                    ).statistic
                    if np.ptp(col("sd"))
                    else None
                )
                summary.append(
                    dict(
                        model=name,
                        method=method,
                        level=level,
                        **interval_metrics(
                            col("target"), col("prediction"), radius, level
                        ),
                        sd_error_rho=corr,
                        mean_sd=col("sd").mean(),
                        latent_sd=col("latent_sd").mean(),
                        pd_coverage=np.mean(
                            abs(col("target") - col("prediction"))[
                                col("group") == "pd_eeg"
                            ]
                            <= radius[col("group") == "pd_eeg"]
                        ),
                        iowa_coverage=np.mean(
                            abs(col("target") - col("prediction"))[
                                col("group") == "iowa"
                            ]
                            <= radius[col("group") == "iowa"]
                        ),
                    )
                )
    table(out / "calibration.csv", summary)


def run(args):
    start = perf_counter()
    torch.set_num_threads(1)
    cfg = json.loads((HERE / "phase3.json").read_text())
    args.channels = 7
    study = prepare(args)
    uid, g, y, _, folds, hashes = study
    args.channels = 20
    uid20, _, _, _, more, _ = prepare(args)
    require(np.array_equal(uid, uid20), "cross-montage order")
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    save(out / "manifest.json", dict(config=cfg, hashes=hashes))
    locked, records, intervals, contribution, extras = {}, [], [], [], []
    for f, small in sorted(folds.items()):
        train, val, test = small["split"]
        order = np.r_[train, val, test]
        n = len(train)
        ext = slice(n, n + len(val))
        target = slice(-len(test), None)
        base = small["base"][order]
        refs = [restore(args.private, small, f, s, y) for s in cfg["seed_checkpoints"]]
        controls = {
            k: (np.mean([ref[k][0][order] for ref in refs], axis=0), m)
            for k, (_, m) in refs[0].items()
        }
        with np.load(
            args.private / "clinical_anchored_v1" / f"clinical_fold{f}" / "tokens.npz"
        ) as ck:
            spread = ck["prediction"].astype(float)[order].std(1)
        pred, log, parts, unc, weight = fit(
            f,
            cfg,
            small["eeg"][order],
            more[f]["eeg"][order],
            small["c"][order],
            y[train] - base[:n],
            y[val] - base[ext],
            base,
            controls,
            spread,
            args.private,
        )
        locked[f] = log
        for key, p in pred.items():
            records.append(
                (key, "single", f, test, p[target], base[target], log["settings"][key])
            )
        for key, d in parts.items():
            m = log["settings"][key]
            contribution.append(
                dict(
                    fold=f,
                    model=key,
                    alpha=m["alpha"],
                    alpha_i=m["interaction_alpha"],
                    df_main=m["df_main"],
                    df_interaction=m["df_interaction"],
                    df=m["df"],
                    abs_interaction=np.abs(d[target]).mean(),
                    abs_main=abs(pred[key][target] - base[target] - d[target]).mean(),
                    validation_gain=abs(y[val] - pred[key][ext] + d[ext]).mean()
                    - m["validation_mae"],
                )
            )
        for i, ix in enumerate(test):
            extras.append(
                dict(
                    uid=uid[ix],
                    fold=f,
                    clinical_sd=spread[target][i],
                    weight=weight[target][i],
                    **{k: d[target][i] for k, d in parts.items()},
                )
            )
        for key, (corr, sd, latent) in unc.items():
            p = base + corr
            for level in cfg["interval_levels"]:
                q = interval_radius(y[val] - p[ext], sd[ext], level)
                for i, ix in enumerate(test):
                    j = i - len(test)
                    width = q * sd[j]
                    intervals.append(
                        dict(
                            uid=uid[ix],
                            fold=f,
                            group=g[ix],
                            level=level,
                            model=key,
                            prediction=p[j],
                            sd=sd[j],
                            latent_sd=np.sqrt(latent[j]),
                            raw=norm.ppf((1 + level) / 2) * sd[j],
                            calibrated=width,
                            lower=p[j] - width,
                            upper=p[j] + width,
                        )
                    )
        if args.smoke:
            break
    improvements = {}
    for name in cfg["primary"]:
        gains = [
            item["settings"]["original_ridge"]["validation_mae"]
            - item["settings"][name]["validation_mae"]
            for item in locked.values()
        ]
        improvements[name] = dict(
            gain=float(np.mean(gains)),
            wins=int(np.sum(np.array(gains) > 0)),
            eligible=bool(
                len(gains) == 5
                and np.mean(gains) >= 0.02
                and np.sum(np.array(gains) > 0) >= 4
            ),
        )
    save(out / "decisions.json", improvements)
    save(out / "locked.json", locked)
    table(out / "interaction.csv", contribution)
    table(out / "components_private.csv", extras)
    if args.smoke:
        require(all(np.isfinite(v[4]).all() for v in records), "smoke")
        print("Smoke OK", len(records), perf_counter() - start)
        return
    save(out / "checks.json", check_references(args, study))
    raw = args.private / "unified_fusion_210/lead_features"
    a, b = [
        load_cache(raw / key / "features_all.npz", ch, uid)
        for key, ch in [("lead_leapd_7", 7), ("lead_common_20", 20)]
    ]
    table(out / "alignment.csv", list(alignment(a, b, CHANNELS[7], CHANNELS[20])))
    by_id = dict(zip(uid, y))
    for row in intervals:
        row["target"] = by_id[row["uid"]]
    report_intervals(out, intervals, cfg["interval_levels"])
    summarize(out, records, uid, y, g, cfg, ["single"])
    report = json.loads((out / "summary.json").read_text())
    require(not report["incomplete"], "incomplete folds")
    rows = []
    for name, obj in report["models"].items():
        rows.append(
            dict(
                model=name,
                validation=obj["fold_seed_validation_mae"]["mean"],
                **obj["ensemble"],
                lo=obj["mae_ci95"][0],
                hi=obj["mae_ci95"][1],
                coefficients=obj["fold_seed_parameters"]["mean"],
            )
        )
    table(out / "comparison.csv", rows)
    save(
        out / "complete.json",
        dict(records=len(records), seconds=perf_counter() - start),
    )
    print("Finished", len(records), perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ["private", "clinical", "motor", "out"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
