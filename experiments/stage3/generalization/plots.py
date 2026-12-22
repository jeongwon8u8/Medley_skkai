"""Patient-level plots for any locked prediction table, with unclipped axes."""

import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from patient_metrics import validate

LABELS = {
    "fixed_group": "Fixed Main + Group",
    "fixed": "Fixed Main",
    "EEG_first": "EEG-first Ridge",
    "clinical_first": "Clinical-first Ridge",
    "soft_selection": "Soft Selection",
    "clinical": "Clinical only",
    "eeg": "EEG only",
    "dual": "Dual8",
    "concat": "Concat Residual",
    "ridge": "EEG Residual Ridge",
    "C0": "Age + sex Ridge",
    "mean": "Source mean",
}


def label(m):
    for ch in ("20", "7"):
        if m.endswith(ch):
            return LABELS.get(m[: -len(ch)], m[: -len(ch)]) + "  /  " + ch + " ch"
    return LABELS.get(m, m)


def plot(df, m, title, path):
    y = df.target.values
    p = df[m].values
    e = p - y
    bias = e.mean()
    sd = e.std(ddof=1)
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 3.7), layout="constrained")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.spines[["bottom", "left"]].set_color("#BDD0DB")
        a.set_axisbelow(True)
        a.grid(color="#e4ecee", linewidth=0.6)
        a.tick_params(labelsize=8, colors="#455c70")
        a.xaxis.set_major_locator(MaxNLocator(6))
        a.yaxis.set_major_locator(MaxNLocator(6))
    left, right = axes
    bounds = [min(y.min(), p.min()) - 1, max(y.max(), p.max()) + 1]
    extreme = bounds[1] - bounds[0] > 50
    line = [y.min() - 1, y.max() + 1] if extreme else bounds
    left.plot(line, line, "--", lw=1, color="#8196a7")
    left.set(xlabel="Actual MoCA", ylabel="Predicted MoCA", xlim=line, ylim=bounds)
    right.set(xlabel="Mean of actual and predicted", ylabel="Predicted minus actual")
    for k, level in enumerate([bias, bias + 1.96 * sd, bias - 1.96 * sd]):
        right.axhline(
            level, lw=1.15, color="#bb592e" if k else "#283e59", ls="--" if k else "-"
        )
        right.text(
            0.99,
            level,
            f"{level:+.2f}",
            ha="right",
            va="center",
            transform=right.get_yaxis_transform(),
            fontsize=8,
            color="#6b3d26",
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1},
        )
    for g, color, name in [
        ("pd_eeg", "#007d79", "PD-EEG"),
        ("iowa", "#4765bc", "Iowa"),
        ("BrainLat", "#a76625", "BrainLat"),
    ]:
        mask = df.cohort.values == g
        if not mask.any():
            continue
        for a, x, v in [(left, y, p), (right, (p + y) / 2, e)]:
            a.scatter(
                x[mask],
                v[mask],
                s=20,
                alpha=0.66,
                c=color,
                edgecolors="white",
                linewidths=0.35,
                label=name,
            )
    if not df.cohort.isin(["pd_eeg", "iowa", "BrainLat"]).all():
        mask = ~df.cohort.isin(["pd_eeg", "iowa", "BrainLat"]).values
        left.scatter(y[mask], p[mask], s=15, color="#007d79", label="Other")
        right.scatter((p[mask] + y[mask]) / 2, e[mask], s=15, color="#007d79")
    if df.cohort.nunique() > 1:
        left.legend(frameon=False, fontsize=8, loc="upper left")
    left.set_title("Actual vs. predicted", loc="left", fontsize=11, fontweight="bold")
    right.set_title(
        "Bland–Altman   /   mean and 95% limits of agreement",
        loc="left",
        fontsize=10,
        fontweight="bold",
    )
    fig.suptitle(
        f"{title}    •    {label(m)}    •    n = {len(y)}    •    MAE {abs(e).mean():.3f}",
        fontsize=12,
        color="#153350",
        fontweight="bold",
    )
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def generate(path, out, models=None):
    df = pd.read_csv(path)
    keys = validate(df)
    out.mkdir(exist_ok=False, parents=True)
    for m in models or keys:
        if m not in keys or not m.replace("_", "").isalnum():
            raise ValueError("Model column")
        plot(
            df,
            m,
            path.stem.removesuffix("_private").replace("_to_", " → "),
            out / (m + ".png"),
        )


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
