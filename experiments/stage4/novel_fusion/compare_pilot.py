"""Generate de-identified comparisons; recommendations are frozen using validation only."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean


def read_table(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def export(root):
    if json.loads((root/"complete.json").read_text())["cells"] != 15:
        raise ValueError("Expected all 15 cells")
    rows = read_table(root/"folds.csv")
    groups = {name:[r for r in rows if r["model"] == name] for name in {r["model"] for r in rows}}
    if len(groups) != 30 or any(len(records) != 15 for records in groups.values()):
        raise ValueError("Missing conditions")
    # Use validation errors only for this descriptive shortlist, never for outer predictions.
    val = {name:mean(float(r["validation_mae"]) for r in group) for name,group in groups.items()}
    eligible = [n for n in val if n.startswith(("linear_", "mlp_", "ridge_")) or
                n in ("original_gain","original_mae","original_mse")]
    choices = sorted(eligible, key=lambda n:(val[n], n))[:3]
    with (root/"validation_shortlist.json").open("x") as out:
        json.dump({k:val[k] for k in choices}, out, indent=2)
    summary = json.loads((root/"summary.json").read_text())
    models = summary["models"]
    diagnostics = {r["model"]:r for r in read_table(root/"diagnostics.csv")}
    refs = ("clinical","eeg_ridge","original_ridge","concat_residual")
    with (root/"comparison.csv").open("x", newline="", encoding="utf-8-sig") as stream:
        for i,name in enumerate(sorted(groups)):
            row = models[name]
            m = row["ensemble"]
            data = dict(model=name, validation_mean=val[name], **m,
                        ci_low=row["mae_ci95"][0],ci_high=row["mae_ci95"][1],
                        seed_mean=row["seed_stats"]["mae"]["mean"],
                        seed_sd=row["seed_stats"]["mae"]["sd"],
                        dimension=groups[name][0]["dimension"],
                        parameters=groups[name][0]["parameters"])
            data.update({"delta_"+k:m["mae"]-models[k]["ensemble"]["mae"] for k in refs})
            data.update(diagnostics[name])
            if i == 0:
                writer = csv.DictWriter(stream, fieldnames=list(data))
                writer.writeheader()
            writer.writerow(data)


if __name__ == "__main__":
    export(Path(sys.argv[1]))
