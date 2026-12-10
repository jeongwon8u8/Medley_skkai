"""Use the team's frozen features and the original PR4 assignments."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
EEG = ROOT / "medley_pd/experiments/moca_finetuning"
REF = ROOT.parent / "clinical_ref"
sys.path[:0] = [
    str(EEG),
    str(ROOT / "src"),
    str(REF / "src/codl/clinical/encoder_comparison"),
]
import compare_frozen as frozen
import moca_data as md
import moca_finetune as ft

from codl.fusion.paired import compare

CHANNELS = {
    "common_20": [
        "Fp1",
        "Fp2",
        "F7",
        "F3",
        "Fz",
        "F4",
        "F8",
        "T7",
        "C3",
        "C4",
        "T8",
        "P7",
        "P3",
        "P4",
        "P8",
        "O1",
        "O2",
        "CP1",
        "CP2",
        "P6",
    ],
    "leapd_7": ["P8", "CP1", "CP2", "P6", "O2", "P4", "F4"],
}
EXTRA = {
    "common": [],
    "duration": ["duration"],
    "ledd": ["ledd"],
    "both": ["duration", "ledd"],
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git(path, *args):
    return subprocess.check_output(["git", "-C", path, *args], text=True).strip()


def load(a):
    if git(REF, "rev-parse", "HEAD") != "2fc961a1af8e03f9af5ced6b15ae128844601c84":
        raise ValueError("Wrong clinical reference")
    from run import load_package

    data, splits = load_package(a.clinical)
    folds = splits.pivot(index="subject_uid", columns="fold_id", values="split").loc[
        data.index
    ]
    if not data.moca_total.between(0, 30).all():
        raise ValueError("Invalid MoCA")
    if a.mode == "replay":
        return data, folds
    if not a.pd or not a.iowa:
        raise ValueError("Supply --pd and --iowa TSV paths")
    for cohort, path in [("pd_eeg", a.pd), ("iowa", a.iowa)]:
        pdset = cohort == "pd_eeg"
        tbl = pd.read_csv(path, sep="\t", encoding="utf-8-sig")
        if not pdset:
            tbl = tbl.rename(
                columns={
                    "GROUP": "group",
                    "AGE": "age",
                    "GENDER": "sex",
                    "MOCA": "moca",
                    "UPDRS": "motor",
                }
            )
        else:
            tbl = tbl.rename(
                columns={"updrs_part_iii": "motor", "disease_duration": "duration"}
            )
        tbl = tbl[tbl.group == "PD"].set_index("participant_id", verify_integrity=True)
        tbl.index = cohort + "__" + tbl.index.astype(str)
        ids = data.index[data.cohort == cohort]
        if not ids.isin(tbl.index).all():
            raise ValueError("Check participant_id linkage")
        tbl = tbl.loc[ids]
        if not (
            np.allclose(tbl.age, data.loc[ids, "age"])
            and np.allclose(tbl.moca, data.loc[ids, "moca_total"])
            and np.array_equal(tbl.sex.map({"F": 0, "M": 1}), data.loc[ids, "sex"])
        ):
            raise ValueError("Age, sex or MoCA linkage mismatch")
        for col in ["motor"] + (
            [x for x in ["duration", "ledd"] if any(x in EXTRA[m] for m in a.features)]
            if pdset
            else []
        ):
            v = pd.to_numeric(tbl[col], errors="raise")
            if (v < 0).any() or np.isinf(v).any():
                raise ValueError("Invalid clinical values")
            data.loc[ids, col] = v
    print(
        "Missing by cohort",
        data.groupby("cohort").count().rsub(data.groupby("cohort").size(), axis=0),
    )
    keep = data.dropna(subset=["motor"])
    if keep.groupby("cohort").size().to_dict() != {"pd_eeg": 108, "iowa": 100}:
        raise ValueError(
            "Unexpected common sample. Review motor definition and missing codes."
        )
    folds = folds.loc[keep.index]
    print("Matched", len(keep), folds.apply(pd.Series.value_counts))
    return keep, folds


def cache(path, channels, width, ids):
    with np.load(path, allow_pickle=False) as f:
        u = pd.Index(f["uids"].astype(str))
        x = f["features"]
        if (
            list(f["channels"]) != channels
            or len(u) != 210
            or not u.is_unique
            or not ids.isin(u).all()
            or x.shape != (210, len(channels) * width)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid UID, feature shape or channel order")
        return x[u.get_indexer(ids)].astype(float)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["audit", "replay", "smoke", "full"])
    for key in ["clinical", "pd", "iowa", "cache", "out"]:
        p.add_argument("--" + key, type=Path, required=key == "clinical")
    p.add_argument("--enc", nargs="+", choices=["lead", "cbramod"], default=["lead"])
    p.add_argument("--features", nargs="+", choices=list(EXTRA), default=["common"])
    a = p.parse_args()
    data, folds = load(a)
    if a.mode == "audit":
        return
    if not a.out or not a.cache or a.out.resolve().is_relative_to(ROOT):
        p.error("Specify --cache and a new --out outside Git")
    ids = data.index
    y = data.moca_total.to_numpy(float)
    rows = []
    metrics = []
    logs = {}
    a.out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "head": git(ROOT, "rev-parse", "HEAD"),
        "torch": str(torch.__version__),
        "mode": a.mode,
        "fusion_sha": digest(ROOT / "src/codl/fusion/paired.py"),
        "runner_sha": digest(Path(__file__)),
        "seed_rule": "0*100+fold",
        "alpha": frozen.ALPHAS.tolist(),
        "features": a.features,
        "clinical_sha": digest(a.clinical)
        if a.clinical.is_file()
        else digest(a.clinical / "splits/fold_assignments.csv"),
        "raw_sha": [digest(f) for f in [a.pd, a.iowa] if f],
        "cache": {},
    }
    for enc in a.enc:
        for name, ch in CHANNELS.items():
            spec = enc + "_" + name
            path = a.cache / spec / "features_all.npz"
            manifest["cache"][spec] = digest(path)
            e = cache(path, ch, 128 if enc == "lead" else 200, ids)
            for setting in ["common"] if a.mode == "replay" else a.features:
                for k in [1] if a.mode == "smoke" else range(1, 6):
                    seed = ft.DEFAULTS["seed"] * 100 + k
                    ft.seed_all(seed)
                    tr, va, te = [
                        np.flatnonzero(folds[k] == t) for t in ["train", "val", "test"]
                    ]
                    key = f"{spec}_{setting}_f{k}"
                    if a.mode == "replay":
                        from codl.fusion.paired import tuned

                        m, z = tuned(e, y, tr, va, frozen.ALPHAS)
                        preds = {"EEG": m.predict(z[te])}
                        logs[key] = {"EEG": float(m.alpha)}
                    else:
                        c = data[["age", "sex", "motor"] + EXTRA[setting]].to_numpy(
                            float
                        )
                        if not np.isfinite(c[tr]).any(axis=0).all():
                            raise ValueError("No available training values")
                        preds, logs[key], w = compare(
                            e,
                            c,
                            y,
                            tr,
                            va,
                            te,
                            len(ch),
                            seed,
                            ft.DEFAULTS,
                            frozen.ALPHAS,
                        )
                        np.savez(
                            a.out / (key + ".npz"),
                            weights=w,
                            uids=ids[te].to_numpy(str),
                            channels=ch,
                        )
                    preds["Mean"] = np.full(len(te), y[tr].mean())
                    if not np.isfinite(list(preds.values())).all():
                        raise ValueError("Invalid predictions")
                    f = pd.DataFrame(preds)
                    f["uid"] = ids[te]
                    f["target"] = y[te]
                    f["cohort"] = data.cohort.iloc[te].values
                    f["run"], f["input"], f["fold"] = spec, setting, k
                    rows.append(f)
                    for label, v in preds.items():
                        for co, res in md.metrics_by_cohort(
                            ids[te], y[te], v, data.cohort.to_dict()
                        ).items():
                            metrics.append(
                                dict(
                                    run=spec,
                                    input=setting,
                                    model=label,
                                    fold=k,
                                    cohort=co,
                                    **res,
                                )
                            )
                    print(key, "OK", flush=True)
    df = pd.concat(rows, ignore_index=True)
    if df.duplicated(["run", "input", "uid"]).any() or (
        a.mode != "smoke"
        and not df.groupby(["run", "input"]).size().eq(len(data)).all()
    ):
        raise ValueError("Incomplete OOF coverage")
    df.to_csv(a.out / "private_predictions.csv", index=False)
    met = pd.DataFrame(metrics)
    met.loc[met.model == "Mean", "spearman"] = np.nan
    met.to_csv(a.out / "by_fold.csv", index=False)
    summary = met.groupby(["run", "input", "model", "cohort"])[
        ["mae", "rmse", "r2", "spearman"]
    ].mean()
    summary.to_csv(a.out / "summary.csv")
    if a.mode == "full":
        gains = []
        for (spec, setting), g in df.groupby(["run", "input"]):
            for group in ["all", "pd_eeg", "iowa"]:
                subset = g if group == "all" else g[g.cohort == group]
                for base, model in [
                    ("EEG", "A"),
                    ("Clinical", "B"),
                    ("A", "B"),
                    ("A", "C"),
                    ("Static", "C"),
                    ("Concat", "A"),
                    ("Concat", "B"),
                    ("Concat", "C"),
                ]:
                    delta = (subset.target - subset[base]).abs() - (
                        subset.target - subset[model]
                    ).abs()
                    rng = np.random.default_rng(42)
                    boot = np.zeros(5000)
                    for co in subset.cohort.unique():
                        d = delta[subset.cohort == co].to_numpy()
                        boot += rng.choice(d, (5000, len(d))).sum(1) / len(delta)
                    lo, hi = np.quantile(boot, [0.025, 0.975])
                    gains.append(
                        {
                            "run": spec,
                            "input": setting,
                            "cohort": group,
                            "baseline": base,
                            "candidate": model,
                            "oof_gain": delta.mean(),
                            "worsened": (delta < 0).mean(),
                            "lo": lo,
                            "hi": hi,
                        }
                    )
        pd.DataFrame(gains).to_csv(a.out / "paired.csv", index=False)
    if a.mode == "replay":
        ref = pd.read_csv(EEG / "results/compare_by_fold.csv")
        ref = ref[(ref.variant == "고정+Ridge") & (ref.cohort == "all")]
        actual = met[(met.model == "EEG") & (met.cohort == "all")]
        check = actual.merge(
            ref, on=["run", "fold"], suffixes=("_new", "_team"), validate="1:1"
        )
        check["diff"] = check.mae_new - check.mae_team
        check.to_csv(a.out / "replay_check.csv", index=False)
        if len(check) != len(actual) or not check["diff"].abs().le(0.0005).all():
            raise ValueError(
                "Team result mismatch. Check cached features, splits and software."
            )
    (a.out / "run.json").write_text(json.dumps(dict(manifest, choices=logs), indent=2))
    (a.out / "DONE").touch()


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        main()
