"""Vector manuscript draft and preview, no patient inputs."""

from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

mpl.rcParams.update(
    {"pdf.fonttype": 42, "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"}
)
fig, ax = plt.subplots(figsize=(16, 8))
fig.subplots_adjust(0, 0, 1, 1)
ax.set(xlim=(0, 16), ylim=(0, 8))
ax.axis("off")
ink = "#142d44"
gray = "#486073"
blue = "#165598"
green = "#05665c"
purple = "#694691"


def text(x, y, s, size=12, color=ink, bold=False, align="left"):
    ax.text(
        x,
        y,
        s,
        fontsize=size,
        color=color,
        fontweight="bold" if bold else "normal",
        ha=align,
        va="center",
    )


def box(x, y, w, title, sub, color, fill):
    ax.add_patch(
        FancyBboxPatch(
            (x, y - 0.47),
            w,
            0.94,
            boxstyle="round,pad=.015,rounding_size=.105",
            edgecolor=color,
            facecolor=fill,
            lw=1.3,
        )
    )
    text(x + w / 2, y + 0.135, title, 13, color, True, "center")
    text(x + w / 2, y - 0.175, sub, 11, ink, False, "center")


def arrow(points, color=gray):
    xs, ys = zip(*points[:-1])
    ax.plot(xs, ys, lw=1.6, color=color)
    ax.add_patch(
        FancyArrowPatch(
            points[-2],
            points[-1],
            arrowstyle="-|>",
            mutation_scale=15,
            color=color,
            lw=1.6,
            shrinkA=0,
            shrinkB=2,
        )
    )


def dot(x, y, color):
    ax.add_patch(Circle((x, y), 0.05, color=color))


text(
    0.48,
    7.5,
    "Fixed EEG main effect with group-regularized interactions",
    22,
    ink,
    True,
)
text(
    0.5,
    7.05,
    "MoCA regression    /    Primary montage: 7 electrodes    /    Frozen clinical and EEG encoders",
    13,
    gray,
)
for x, head in [
    (0.5, "INPUTS"),
    (4.15, "FEATURES"),
    (8.3, "PREDICTION PATHS"),
    (13.72, "OUTPUT"),
]:
    text(x, 6.51, head, 10, gray, True)
for y, title, sub, col, fill in [
    (5.72, "Clinical data", "Age  /  sex  /  motor", green, "#e7f5ef"),
    (2.0, "Frozen LEAD", "7 × 128 features", blue, "#e9f2fe"),
]:
    box(0.5, y, 2.52, title, sub, col, fill)
box(4.15, 5.72, 2.95, "Clinical MLP", "10-seed ensemble", green, "#e7f5ef")
box(
    4.15,
    3.98,
    2.95,
    "Interaction features",
    "8 PC scores × 3 inputs",
    purple,
    "#f3eef9",
)
box(4.15, 2, 2.95, "EEG main features", "896 standardized values", blue, "#e9f2fe")
box(8.3, 5.72, 3.42, "Clinical anchor", r"$b(C)$  ·  frozen", green, "#e7f5ef")
box(
    8.3,
    3.98,
    3.42,
    "Group ridge",
    r"$Z u$  ·  24 fitted coefficients",
    purple,
    "#f3eef9",
)
box(8.3, 2, 3.42, "Residual ridge", r"$d + X w_0$  ·  held fixed", blue, "#e9f2fe")
for y, col in [(5.72, green), (2, blue)]:
    arrow([(3.03, y), (4.13, y)], col)
arrow([(3.56, 5.72), (3.56, 3.98), (4.13, 3.98)], green)
dot(3.56, 5.72, green)
arrow([(5.63, 2.5), (5.63, 3.49)], blue)
text(5.8, 3, "PCA-8", 11, blue, True)
for y, col in [(5.72, green), (3.98, purple), (2, blue)]:
    arrow([(7.12, y), (8.28, y)], col)
    if y == 3.98:
        arrow([(11.74, y), (12.45, 3.98)], col)
    else:
        arrow([(11.74, y), (12.78, y), (12.78, 4.31 if y > 4 else 3.65)], col)
ax.add_patch(Circle((12.78, 3.98), 0.31, fc=ink))
text(12.78, 4, "+", 20, "white", True, "center")
arrow([(13.11, 3.98), (13.68, 3.98)], ink)
box(13.7, 3.98, 1.86, "MoCA", r"$\hat{y}$", ink, "#edf1f5")
ax.plot([0.5, 15.55], [1.13, 1.13], color="#c2d1dc", lw=1)
text(0.5, 0.79, "TRAINING", 11, purple, True)
text(
    2.06,
    0.79,
    r"Fit the EEG main effect on $y-b(C)$, then freeze it. Fit the interaction on $y-b(C)-d-Xw_0$.",
    12,
)
text(
    2.06,
    0.38,
    "Use cross-fitted training anchors. Select a shared penalty, then one of four group profiles on validation data only.",
    11,
    gray,
)
for ext in ("png", "pdf"):
    fig.savefig(Path(__file__).with_name("phase5_architecture." + ext), dpi=150)
plt.close(fig)
