"""Normalize only public aggregate fields; do not pool different study phases."""

import argparse
import csv
from pathlib import Path
from results import table

HERE = Path(__file__).resolve().parent


def history(first, fifth, destination):
    data = []

    def append(phase, file):
        with file.open(encoding="utf-8-sig") as fp:
            for row in csv.DictReader(fp):
                name = row.get("model", "pls_direct")
                ch = row.get("ch", "7")
                if phase == 3:
                    if name == "ridge20":
                        ch = "20"
                    if name.startswith("montage") or name in (
                        "common",
                        "decomposed",
                        "contrast",
                        "shared_extra",
                        "selected",
                    ):
                        ch = "7+20"
                protocol = {
                    1: "pilot",
                    2: "structured",
                    3: "kernel",
                    4: "interaction",
                    5: "final",
                }[phase]
                if name == "pls_direct":
                    protocol = "post_lock"
                if phase == 4 and int(row["runs"]) > 1:
                    protocol = "seed_mean"
                metrics = {
                    k: row[k]
                    for k in (
                        "mae",
                        "rmse",
                        "r2",
                        "pearson",
                        "spearman",
                        "pd_eeg_mae",
                        "iowa_mae",
                    )
                }
                data.append(
                    dict(
                        phase=phase,
                        protocol=protocol,
                        montage=ch,
                        model=name,
                        validation=row.get(
                            "validation", row.get("validation_mean", "")
                        ),
                        **metrics,
                        low=row.get("lo", row.get("low", row.get("ci_low", ""))),
                        high=row.get("hi", row.get("high", row.get("ci_high", ""))),
                    )
                )

    append(1, first)
    for phase in (2, 3, 4):
        src = HERE / f"phase{phase}_aggregate"
        append(phase, src / "comparison.csv")
        if phase == 3:
            append(3, src / "pls_direct.csv")
    append(5, fifth / "comparison.csv")
    table(destination, data)
    print("Aggregate entries", len(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pilot", type=Path)
    parser.add_argument("phase5", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    history(args.pilot, args.phase5, args.out)
