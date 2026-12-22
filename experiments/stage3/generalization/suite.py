"""Aggregate once per patient, then unlock labels and evaluate all fixed candidates."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from patient_metrics import evaluate, holm, validate
from study import require

PRIMARY = ["clinical", "eeg7", "concat7", "ridge7", "eeg20", "concat20", "ridge20"]
INTERNAL = PRIMARY + ["dual7", "dual20", "C0", "mean"]


def stack(path, src, ref):
    parts = []
    for f in range(1, 6):
        frame = pd.read_csv(path / f"{src}_{f}.csv").set_index(
            "subject_uid", verify_integrity=True
        )
        expected = (
            ref.loc[ref.fold == f] if src == "internal" else ref.loc[ref.cohort != src]
        )
        require(set(frame.index) == set(expected.index), "Wrong test membership")
        require(not set(frame.columns) & set(ref.columns), "Overlapping predictions")
        frame = frame.loc[expected.index]
        require(np.isfinite(frame.values).all(), "Missing predictions")
        if parts:
            require(frame.columns.equals(parts[0].columns), "Different models")
        parts.append(frame)
    if src == "internal":
        return ref.join(
            pd.concat(parts, verify_integrity=True), validate="one_to_one"
        ), None
    sub = ref.loc[ref.cohort != src, ["cohort", "fold", "target"]]
    ensemble = parts[0].copy()
    ensemble[:] = np.stack([p.values for p in parts]).mean(0)
    matched = pd.concat(
        [p.loc[sub.fold == i] for i, p in enumerate(parts, 1)], verify_integrity=True
    )
    return sub.join(ensemble), sub.join(matched)


def run(root, out):
    out.mkdir(parents=True, exist_ok=False)
    locked = root / "locked"
    replay = root / "replay"
    ref = pd.read_csv(replay / "internal.csv").set_index(
        "subject_uid", verify_integrity=True
    )
    require(
        len(ref) == 210
        and ref.cohort.value_counts().to_dict() == {"pd_eeg": 110, "iowa": 100},
        "Cohort",
    )
    internal, _ = stack(locked, "internal", ref)
    studies = {"OOF": (internal, INTERNAL)}
    for group in ("iowa", "pd_eeg"):
        studies["OOF_" + group] = (internal[internal.cohort == group], INTERNAL)
    for src, tag in [("pd_eeg", "PD_to_Iowa"), ("iowa", "Iowa_to_PD")]:
        avg, single = stack(locked, src, ref[["cohort", "fold", "target"]])
        studies[tag] = (avg, PRIMARY)
        studies[tag + "_matched"] = (single, PRIMARY)
    studies["BrainLat"] = (
        pd.read_csv(replay / "external.csv").set_index("subject_uid"),
        ["mean", "C0"],
    )
    allrows = [[], [], []]
    diagnostics = []
    for tag, (frame, models) in studies.items():
        frame = frame.reset_index()
        frame.to_csv(out / (tag + "_private.csv"), index=False)
        print(tag, len(frame), flush=True)
        for group, rows in zip(allrows, evaluate(frame, models)):
            group.extend([dict(study=tag, **row) for row in rows])
        if "fold" in frame:
            for f, w in frame.groupby("fold"):
                for m in validate(w):
                    err = w[m] - w.target
                    diagnostics.append(
                        {
                            "study": tag,
                            "model": m,
                            "fold": f,
                            "n": len(w),
                            "mae": abs(err).mean(),
                            "bias": err.mean(),
                            "max_abs": abs(err).max(),
                            "sd": w[m].std(),
                            "outside": int((~w[m].between(0, 30)).sum()),
                        }
                    )
    for name, rows in zip(["scores", "bands", "paired"], allrows):
        table = pd.DataFrame(rows)
        if name == "paired":
            table["holm_family"] = table.holm_set
            for pair in [
                ("PD_to_Iowa", "Iowa_to_PD"),
                ("OOF_pd_eeg", "OOF_iowa"),
                ("PD_to_Iowa_matched", "Iowa_to_PD_matched"),
            ]:
                m = table.study.isin(pair)
                table.loc[m, "holm_family"] = holm(table.loc[m, "p"])
        table.to_csv(out / (name + ".csv"), index=False)
    pd.DataFrame(diagnostics).to_csv(out / "folds.csv", index=False)
    trace = []
    for file in sorted(locked.glob("*.json")):
        for item in json.loads(file.read_text()):
            trace.append(dict(job=file.stem, **item))
    pd.DataFrame(trace).to_csv(out / "selection.csv", index=False)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
