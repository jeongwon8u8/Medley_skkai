from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).parent / "results"
a = pd.read_csv(root / "comparisons.csv")
b = pd.read_csv(root / "associations.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
for ax, d, lab, title, x in [
    (
        axes[0],
        a.query("u=='clinical' and v=='ridge'"),
        ["All (210)", "Iowa (100)", "PD-EEG (110)"],
        "A    MAE reduction (MoCA points)",
        "delta",
    ),
    (
        axes[1],
        b.query("group=='all' and k=='theta_alpha'"),
        [
            "MoCA",
            "Clinical residual",
            "Correction",
            "Absolute correction",
            "Error reduction",
        ],
        "B    Theta / alpha association (Spearman ρ)",
        "r",
    ),
]:
    ax.axvline(0, color="#888888", ls="--", lw=1)
    for i, (_, row) in enumerate(d.iterrows()):
        ax.plot([row.lo, row.hi], [i, i], color="#175875", lw=2)
        ax.scatter(row[x], i, color="#c0542c", zorder=3)
    ax.set_yticks(range(len(d)), lab)
    ax.set_ylim(len(d) - 0.4, -0.6)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=14)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(axis="x", alpha=0.14)
fig.savefig(root / "figure.svg")
fig.savefig(root / "figure.png", dpi=320)
