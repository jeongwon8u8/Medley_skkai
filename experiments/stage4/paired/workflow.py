"""Run tests and models from a checkout. Only the aggregate report is copied into Git."""

import csv
import hashlib
import os
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT.parent / "private"
OUT = DATA / "runs"
os.environ.update(
    PYTHONPATH=str(ROOT / "src"),
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    PYTHONUTF8="1",
)


def check(path, expected):
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            sys.exit("File differs from reference. Check version: " + path.name)


def call(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def prepare():
    check(
        DATA / "compare.zip",
        "6672a773e583338edd0f4f7d583bd2327816b7764acc6f902d68729220795b44",
    )
    check(
        DATA / "Clinical_Dataset.zip",
        "6775c88610e4156591b3eb719f39f59378cd16a14ddb84b1637befbabd24377d",
    )
    with zipfile.ZipFile(DATA / "compare.zip") as z:
        for enc in ("lead", "cbramod"):
            for ch in ("common_20", "leapd_7"):
                name = f"frozen/{enc}_{ch}/features_all.npz"
                dest = DATA / name
                if not dest.exists():
                    z.extract(name, DATA)
                if dest.read_bytes() != z.read(name):
                    sys.exit("Unexpected cache " + name)
    for ds, version, digest in [
        (
            "ds007526",
            "1.0.2",
            "f6dc5ddcfc55999ecd11a5751fb4c7bae10639229534acaf9b76d4e74358e2c3",
        ),
        (
            "ds004584",
            "1.0.0",
            "f4ead5d1590e0a8fc2ead9ffc2b653fa65bb685d85fa2f7174f10f44823b5926",
        ),
    ]:
        path = DATA / (ds + ".tsv")
        if not path.exists():
            url = f"https://raw.githubusercontent.com/OpenNeuroDatasets/{ds}/{version}/participants.tsv"
            with urllib.request.urlopen(url, timeout=60) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != digest:
                sys.exit("Unexpected public source version: " + ds)
            with path.open("xb") as f:
                f.write(raw)
        check(path, digest)
    print("INPUTS OK", flush=True)


def export():
    if any(not (OUT / k / "DONE").exists() for k in ["replay", "main", "extra"]):
        sys.exit("Finish replay, main and extra first.")
    lines = [
        "# PD MoCA Fusion",
        "",
        "PR #4 · 5-fold mean test MAE · lower is better. Frozen features.",
        "",
        "A = EEG-first residual, B = clinical-first residual, C = A with clinical channel weighting. Static uses shared weights. Common = age, sex, motor. Additional features use training-mean imputation for missing values.",
        "",
        "Replay uses 210 subjects. Main and extra use 208 subjects (PD-EEG 108, Iowa 100). Cohort columns use the same pooled model. These analyses are exploratory.",
        "",
    ]
    for stage in ["replay", "main", "extra"]:
        lines.extend(
            [
                "## " + stage,
                "",
                "| Encoder | Input | Model | All | PD-EEG | Iowa |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        groups = {}
        with (OUT / stage / "summary.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (r["run"], r["input"], r["model"])
                groups.setdefault(key, {})[r["cohort"]] = float(r["mae"])
        for key, v in sorted(groups.items()):
            lines.append(
                "| "
                + " | ".join(
                    [*key, *[f"{v[k]:.4f}" for k in ["all", "pd_eeg", "iowa"]]]
                )
                + " |"
            )
        lines.append("")
    p = HERE / "RESULTS.md"
    content = "\n".join(lines).rstrip() + "\n"
    if p.exists() and content != p.read_text(encoding="utf-8"):
        sys.exit("Existing RESULTS.md preserved. Review it first.")
    p.write_text(content, encoding="utf-8")
    print("AGGREGATE ONLY:", p)


def main():
    if len(sys.argv) != 2:
        sys.exit(
            "Choose test, prepare, audit, replay, smoke, main, extra, export or all"
        )
    action = sys.argv[1]
    args = ["--clinical", DATA / "Clinical_Dataset.zip", "--cache", DATA / "frozen"]
    raw = ["--pd", DATA / "ds007526.tsv", "--iowa", DATA / "ds004584.tsv"]
    phases = ["test", "prepare", "audit", "replay", "smoke", "main", "extra", "export"]
    if action not in phases + ["all"]:
        sys.exit("Unknown stage")
    for stage in phases if action == "all" else [action]:
        print("START", stage, flush=True)
        if stage == "test":
            call("-m", "pytest", "-q")
        elif stage == "prepare":
            prepare()
        elif stage == "export":
            export()
        elif stage == "audit":
            call(
                HERE / "run_paired.py",
                "audit",
                *args,
                *raw,
                "--features",
                "common",
                "both",
            )
        else:
            out = OUT / stage
            if out.exists():
                sys.exit(
                    "Existing output preserved: "
                    + str(out)
                    + ". Run the next stage or move previous outputs first."
                )
            extra = [] if stage == "replay" else raw
            if stage in ("main", "replay"):
                extra = extra + ["--enc", "lead", "cbramod"]
            if stage == "extra":
                extra = extra + ["--features", "duration", "ledd", "both"]
            call(
                HERE / "run_paired.py",
                stage if stage in ["replay", "smoke"] else "full",
                *args,
                *extra,
                "--out",
                out,
            )
        print("OK", stage, flush=True)


if __name__ == "__main__":
    main()
