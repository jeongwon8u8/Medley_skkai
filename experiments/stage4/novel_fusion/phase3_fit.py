"""Fit one fold in [train, validation, test] order. No test labels accepted."""

import csv
from pathlib import Path
import numpy as np
from codl.fusion import kernel_residual as kr
from codl.fusion.structured import products, montage_blocks
from codl.fusion.novel import compress
from inputs import require
from run_fold import CHANNELS

HERE = Path(__file__).resolve().parent


def fit(f, cfg, small, big, c, r, rv, anchor, refs, spread, folder):
    n = len(r)
    val = slice(n, n + len(rv))
    x = small.reshape(len(small), -1)
    y20 = big.reshape(len(big), -1)
    c = kr.center(c, n) / np.maximum(c[:n].std(0), 1e-10)
    best, grid, parts = {}, [], {}

    def add(name, p, width, params, delta=None, **meta):
        require(np.isfinite(p).all(), "nonfinite prediction")
        err = float(abs(rv - p[val]).mean())
        info = dict(validation_mae=err, dimension=width, parameters=params, **meta)
        grid.append(dict(model=name, **info))
        if name not in best or err < best[name][1]["validation_mae"]:
            best[name] = (p, info)
            if delta is not None:
                parts[name] = delta

    def sweep(name, k, width, grid_alpha=None):
        for a in cfg["kernel_alpha"] if grid_alpha is None else grid_alpha:
            p, df = kr.smoother(k, r, a)
            add(name, p, width, width + 1 if width else n + 1, alpha=float(a), df=df)

    def linear(data):
        return kr.normalize(kr.gram(data, n), n)

    def raw(name, z):
        sweep(name, kr.gram(kr.center(z, n), n), z.shape[1], np.logspace(-1, 5, 13))

    add("clinical", np.zeros(len(x)), 3, 0)
    for key, (p, m) in refs.items():
        add(key, p - anchor, 896, m["parameters"], alpha=m.get("alpha"))
    ridge = best["original_ridge"][0]
    ra = refs["original_ridge"][1]["alpha"]
    with (HERE / "phase2_aggregate/regularization.csv").open() as fp:
        old = next(
            row
            for row in csv.DictReader(fp)
            if int(row["fold"]) == f and row["model"] == "combined"
        )
    for rank in cfg["ranks"]:
        z = products(x, c, n, rank)[0]
        size = x.shape[1] + z.shape[1]
        for a in cfg["main"]:
            for t in cfg["interaction"]:
                pred, d, m = kr.dual(x, z, r, a, t)
                add("dual" + str(rank), pred, size, size + 1, delta=d, **m)
        if rank == 8:
            a = float(old["alpha"])
            pred, d, m = kr.dual(x, z, r, a, a / float(old["extra"]) ** 2)
            add("combined", pred, size, size + 1, delta=d, **m)
            require(
                abs(best["combined"][1]["validation_mae"] - float(old["validation"]))
                < 1e-5,
                "phase2 replay",
            )
            for t in cfg["interaction"]:
                pred, d, m = kr.dual(x, z, r, ra, t, freeze=True)
                require(np.max(abs(pred - d - ridge)) < 1e-4, "frozen main mismatch")
                add("fixed", ridge + d, size, size + 1, delta=d, **m)
    kernels = kr.mixtures(x, c, n, cfg["secondary_mass"])
    base = kernels["linear"]
    trace = np.sum(kr.center(x, n)[:n] ** 2) / n
    require(
        np.max(abs(kr.smoother(base, r, ra / trace)[0] - ridge)) < 1e-4,
        "kernel mismatch",
    )
    require(
        np.allclose(
            base, np.mean([linear(small[:, i]) for i in range(7)], axis=0), atol=1e-6
        ),
        "channel sum",
    )
    for name, k in kernels.items():
        sweep(
            name,
            k,
            {"linear": 896, "k_ec": 899, "k_ei": 3584, "k_eci": 3587}.get(name, 0),
        )
    masses = {}
    for name, data, limits in kr.adaptive(x, c, r):
        masses[name] = limits
        sweep(name, linear(data), 896)
    for width, z, _ in compress(x, np.arange(n), [4, 128]):
        if width == 128:
            raw("pca128", z)
        else:
            sweep("pca4", linear(z), 4)
    for name, z in kr.projections(x, c, r).items():
        mass = cfg["secondary_mass"]
        block = linear(z)
        sweep(name, block, z.shape[1])
        sweep("x_" + name, (1 - mass) * base + mass * block, 896 + z.shape[1])
    with np.load(
        folder / "eeg_incremental_ablation_v1/evaluation" / f"20ch_ridge_fold{f}.npz"
    ) as ck:
        rid20 = y20 @ ck["coef"].reshape(-1) + ck["bias"].item()
        a = float(ck["alpha"].item())
        refit = kr.smoother(kr.gram(kr.center(y20, n), n), r, a)[0]
        require(np.max(abs(refit - rid20)) < 1e-4, "20ch mismatch")
        add("ridge20", rid20, 2560, 2561, alpha=a)
    mean, diff, extra = montage_blocks(small, big, CHANNELS[7], CHANNELS[20])
    for name, v in [
        ("montage_concat", np.column_stack([x, y20])),
        ("common", mean),
        ("shared_extra", np.column_stack([mean, extra])),
        ("decomposed", np.column_stack([mean, diff, extra])),
    ]:
        sweep(name, linear(v), v.shape[1])
    if np.linalg.norm(diff[:n]) > 1e-7:
        sweep("contrast", linear(diff), 896)
    for w in (0.25, 0.5, 0.75):
        p = w * ridge + (1 - w) * rid20
        add("montage_weighted", p, 3456, 3458, weight7=w)
        if w == 0.5:
            add("montage_equal", p, 3456, 3458, weight7=w)
    models, weight = kr.uncertainty(x, r, spread)
    intervals = {
        "constant": (np.zeros(len(x)), np.ones(len(x)), np.zeros(len(x))),
        "clinical_sd": (np.zeros(len(x)), np.maximum(spread, 1e-6), spread**2),
    }
    for key, (p, sd, latent) in models.items():
        add(key, p, 896, n + 1 if key == "gp" else 897)
        intervals[key] = (p, sd, latent)
    winner = min(cfg["primary"], key=lambda k: best[k][1]["validation_mae"])
    best["selected"] = best[winner]
    predictions = {k: p + anchor for k, (p, _) in best.items()}
    log = dict(
        winner=winner,
        settings={k: m for k, (_, m) in best.items()},
        grid=grid,
        masses=masses,
    )
    return predictions, log, parts, intervals, weight
