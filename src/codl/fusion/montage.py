"""Phase-five block penalties and frozen fold inference. No encoder dependencies."""

from itertools import product
import numpy as np
from scipy.optimize import brentq
from .interaction_audit import Residual, cross, standard, center


def match_scale(kernel, target):
    """Find s with 1+trace[K(K+sI)^-1] equal to target, including the intercept."""
    eig = np.linalg.eigvalsh(kernel).clip(0)
    return brentq(lambda s: 1 + np.sum(eig / (eig + s)) - target, 1e-9, 1e9, xtol=1e-12)


def design(x, c, n, rank):
    # Same training PCA as structured.products, keeping the basis for deployment.
    xc = center(x, n)
    _, s, v = np.linalg.svd(xc[:n], full_matrices=False)
    if s[rank - 1] < 1e-10:
        raise ValueError("rank deficient")
    basis = v[:rank].T * np.sqrt(n) / s[:rank]
    z = cross(xc @ basis, standard(c, n))
    return z, dict(
        x_mean=x[:n].mean(0),
        c_mean=c[:n].mean(0),
        c_sd=np.maximum(c[:n].std(0), 1e-10),
        basis=basis,
        z_mean=z[:n].mean(0),
    )


def predict(state, x, c, base):
    """X: fold-standardized flattened LEAD; C: inputs.prepare c; base: paired clinical anchor."""
    x, c, base = map(lambda a: np.asarray(a, float), (x, c, base))
    if (
        x.ndim != 2
        or c.shape != (len(x), 3)
        or base.shape != (len(x),)
        or x.shape[1] != state["w"].size
    ):
        raise ValueError("invalid dimensions")
    if not all(np.isfinite(a).all() for a in (x, c, base)):
        raise ValueError("nonfinite input")
    xc = x - state["x_mean"]
    z = (
        cross(xc @ state["basis"], (c - state["c_mean"]) / state["c_sd"])
        - state["z_mean"]
    )
    main = xc @ state["w"] + state["bias"]
    correction = z @ state["u"] if state["u"].size else np.zeros(len(x))
    return base + main + correction, main, correction


def decisions(loss, cfg):
    """loss[name] is validation MAE [montage, fold]. No OOF target argument."""
    rows = {}
    for name, vals in loss.items():
        gain = loss["ridge"] - vals
        wins = int((gain[0] > 0).sum())
        eligible = bool(
            gain[0].mean() >= cfg["min_gain"]
            and wins >= cfg["wins"]
            and gain[1].mean() >= 0
        )
        rows[name] = dict(
            v7=float(vals[0].mean()),
            v20=float(vals[1].mean()),
            average=float(vals.mean()),
            wins=wins,
            eligible=eligible,
        )
    pool = [k for k, v in rows.items() if v["eligible"]]
    if not pool:
        return "ridge", rows
    cutoff = min(rows[k]["average"] for k in pool) + cfg["simplicity_margin"]
    for name in ("fixed", "dual", "moderate", "fixed_group", "group", "moderate_group"):
        for k in (name, "relative_" + name):
            if k in pool and rows[k]["average"] <= cutoff:
                return k, rows
    raise ValueError("unknown architecture")


def fit(x, c, r, rv, a0, cfg, reference=None):
    n = len(r)
    z, state = design(x, c, n, cfg["rank"])
    reg = Residual(x, r, a0)
    K = reg.k[:n, :n]
    zt = center(z, n)[:n]
    J = zt @ zt.T
    val = slice(n, n + len(rv))
    grid = list(product(cfg["main_grid"], cfg["interaction_grid"]))
    cache = {}

    def estimate(a, t, ratio=0.0, profile=(1, 1, 1), fixed=False):
        key = (float(a), float(t), ratio, tuple(profile), fixed)
        if key not in cache:
            mode = "fixed" if fixed else "toward" if ratio else "joint"
            cache[key] = reg.fit(
                z, float(a), float(t), mode=mode, ratio=ratio, profile=list(profile)
            )
        return cache[key]

    runs, trace = {}, []

    def choose(key, options):
        scores = [float(abs(v.prediction[val] - rv).mean()) for v in options]
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite validation MAE")
        i = int(np.argmin(scores))
        runs[key] = (options[i], scores[i])
        trace.extend(
            dict(model=key, cell=j, validation=loss, chosen=i == j, **v.meta)
            for j, (v, loss) in enumerate(zip(options, scores))
        )
        return i

    choose("ridge", [reg.ref])
    cells = [estimate(a, t) for a, t in grid]
    winner = choose("dual", cells)
    ref = dict(
        width=x.shape[1],
        kn=np.linalg.norm(K),
        jn=np.linalg.norm(J),
        df=[v.meta["df"] for v in cells],
        winner=winner,
    )
    if reference is None:
        reference = ref
    size = ref["width"] / reference["width"]
    choose("dimension", [estimate(a * size, t) for a, t in grid])
    choose(
        "gram",
        [
            estimate(a * ref["kn"] / reference["kn"], t * ref["jn"] / reference["jn"])
            for a, t in grid
        ],
    )
    matched = []
    for (a, t), df in zip(grid, reference["df"]):
        scale = 1.0 if reference is ref else match_scale(K / (a * size) + J / t, df)
        est = estimate(a * size * scale, t * scale)
        if abs(est.meta["df"] - df) > 1e-6:
            raise ArithmeticError("matched degrees")
        matched.append(est)
    choose("matched", matched)
    choose("transfer", [matched[reference["winner"]]])
    choose(
        "relative_dual",
        [
            estimate(a0 * q, t)
            for q, t in product(cfg["relative"], cfg["interaction_grid"])
        ],
    )
    choose("fixed", [estimate(a0, t, fixed=True) for t in cfg["interaction_grid"]])
    ft = runs["fixed"][0].meta["t"]
    choose(
        "fixed_group",
        [estimate(a0, ft, profile=m, fixed=True) for m in cfg["profiles"]],
    )
    for prefix in ("", "relative_"):
        picked = runs[prefix + "dual"][0].meta
        a, t = picked["alpha"], picked["t"]
        for name, g in cfg["ratios"].items():
            if not prefix or name == "moderate":
                choose(prefix + name, [estimate(a, t, ratio=g)])
        for key, g in [("group", 0.0), ("moderate_group", cfg["ratios"]["moderate"])]:
            choose(
                prefix + key,
                [estimate(a, t, ratio=g, profile=m) for m in cfg["profiles"]],
            )
        if not prefix:
            choose("fixed_limit", [estimate(a0, t, fixed=True)])
            choose(
                "motor_aux",
                [estimate(a, t, profile=(1, 1, b)) for b in cfg["relative"]],
            )
    return runs, trace, ref, state
