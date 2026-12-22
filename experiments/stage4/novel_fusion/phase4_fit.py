"""Fold-local controls. No target argument for the test portion."""

from itertools import product
import numpy as np
from codl.fusion.structured import products
from codl.fusion.interaction_audit import (
    Residual,
    cross,
    standard,
    permute,
    channel_basis,
    clinical_basis,
)
from inputs import require


def train(eeg, clinical, groups, r, rv, archive, fold, cfg, seeds):
    n = len(r)
    val = np.arange(n, n + len(rv))
    test = np.arange(n + len(rv), len(eeg))
    x = eeg.reshape(len(eeg), -1)
    c = standard(clinical, n)
    # Multiplication by a single constant recovers the existing standardized PC scores.
    p = products(x, np.ones((len(x), 1)), n, cfg["rank"])[0]
    z = cross(p, c)
    reg = Residual(x, r, archive["alpha"])
    require(np.max(abs(reg.ref.w - archive["coef"])) < 1e-6, "archived weights")
    require(
        np.max(abs(reg.ref.main - (x @ archive["coef"] + archive["bias"]))) < 1e-4,
        "archived prediction",
    )
    runs = {}
    trace = []

    def select(name, models, seed=0):
        best = None
        for est in models:
            loss = float(abs(est.prediction[val] - rv).mean())
            require(np.isfinite(loss), "invalid validation loss")
            trace.append(dict(model=name, seed=seed, validation=loss, **est.meta))
            if best is None or loss < best[0]:
                best = loss, est
        runs[name, seed] = best
        return best[1]

    def one(name, est, seed=0):
        return select(name, [est], seed)

    grid = list(product(cfg["main"], cfg["interaction"]))
    one("ridge", reg.ref)
    select(
        "combined",
        (
            reg.fit(z, a, a / (s * s))
            for s in cfg["scales"]
            for a in np.logspace(*cfg["ridge_logspace"])
        ),
    )
    dual = select("dual", (reg.fit(z, a, t) for a, t in grid))
    a, t = dual.meta["alpha"], dual.meta["t"]
    select(
        "fixed", (reg.fit(z, reg.alpha, b, mode="fixed") for b in cfg["interaction"])
    )

    def tuned(profile):
        return (
            dual if all(b == 1 for b in profile) else reg.fit(z, a, t, profile=profile)
        )

    select("group", (tuned(profile) for profile in cfg["ordered_profiles"]))
    if eeg.shape[1] != 7:
        return runs, trace
    one("toward", reg.fit(z, a, t, mode="toward", ratio=cfg["attraction_ratio"]))
    one("interaction_only", reg.fit(z, a, t, mode="interaction"))
    for key, idx in [
        ("age", [0]),
        ("sex", [1]),
        ("motor", [2]),
        ("age_sex", [0, 1]),
        ("age_motor", [0, 2]),
        ("sex_motor", [1, 2]),
    ]:
        one(key, reg.fit(cross(p, c[:, idx]), a, t))
        if len(idx) == 1:
            profiles = [
                [b if j == idx[0] else 1 for j in range(3)]
                for b in cfg["group_multiplier"]
            ]
            select("penalty_" + key, (tuned(profile) for profile in profiles))
    one("matched_df", reg.matched(dual.meta["df"]))
    select("main_grid", (reg.main(b) for b in cfg["main"]))
    one("channel_pc", reg.fit(cross(channel_basis(eeg, n), c), a, t))
    one("clinical_rank", reg.fit(cross(clinical_basis(x, c, n), c), a, t))
    winner = min(cfg["primary"], key=lambda key: runs[key, 0][0])
    runs["selected", 0] = runs[winner, 0]
    trace.append(dict(model="policy", winner=winner))
    for seed in seeds:
        rng = np.random.default_rng([seed, fold])
        shuffled = cross(p, permute(c, groups, [np.arange(n)], rng))
        fits = {(b, h): reg.fit(shuffled, b, h) for b, h in grid}
        one("train_shuffle", fits[a, t], seed)
        select("train_retuned", fits.values(), seed)
        perturb = permute(c, groups, [val, test], rng)
        one("inference_shuffle", reg.apply(dual, cross(p, perturb)), seed)
        proj = standard(x @ rng.normal(size=(x.shape[1], cfg["rank"])), n)
        one("random_projection", reg.fit(cross(proj, c), a, t), seed)
        noise = standard(rng.normal(size=p.shape), n)
        one("noise", reg.fit(cross(noise, c), a, t), seed)
    return runs, trace
