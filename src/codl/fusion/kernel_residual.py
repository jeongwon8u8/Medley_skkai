"""Inductive residual estimators. Rows [:len(r)] are the sole fitting sample."""

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.linalg import solve
from scipy.stats import norm
from sklearn.linear_model import BayesianRidge
from sklearn.cross_decomposition import PLSRegression


def center(x, n):
    return x - x[:n].mean(0)


def gram(x, n, rbf=False):
    if rbf:
        width = np.median(pdist(x[:n]))
        if width <= 0:
            raise ValueError("degenerate training distance")
        return np.exp(-cdist(x, x, "sqeuclidean") / (2 * width**2))
    return x @ x.T


def normalize(k, n):
    col = k[:, :n].mean(1)
    v = k - col[:, None] - col[None, :] + col[:n].mean()
    size = np.diag(v)[:n].mean()
    if not size > 1e-12:
        raise ValueError("zero training kernel")
    return v / size


def smoother(k, r, alpha):
    n = len(r)
    inv = solve(k[:n, :n] + np.eye(n) * alpha, np.eye(n), assume_a="pos")
    return r.mean() + k[:, :n] @ (inv @ (r - r.mean())), float(
        1 + np.trace(k[:n, :n] @ inv)
    )


def dual(x, z, r, a, t, freeze=False):
    n = len(r)
    main = gram(center(x, n), n) / a
    inter = gram(center(z, n), n) / t
    eye = np.eye(n)

    def hat(k):
        return solve(eye + k[:n, :n], k[:, :n].T, assume_a="pos").T

    if freeze:
        h = hat(main)
        j = hat(inter) @ (eye - h[:n])
    else:
        inv = solve(eye + main[:n, :n] + inter[:n, :n], eye, assume_a="pos")
        h = main[:, :n] @ inv
        j = inter[:, :n] @ inv
    delta = j @ (r - r.mean())
    return (
        r.mean() + h @ (r - r.mean()) + delta,
        delta,
        dict(
            alpha=float(a),
            interaction_alpha=float(t),
            df_main=float(np.trace(h[:n])),
            df_interaction=float(np.trace(j[:n])),
            df=float(1 + np.trace(h[:n] + j[:n])),
        ),
    )


def mixtures(e, c, n, mass):
    base = normalize(gram(e, n), n)
    clinical = normalize(gram(c, n), n)
    interaction = normalize(base * clinical, n)
    channels = e.reshape(len(e), 7, -1)
    channel = np.mean(
        [normalize(gram(z, n, True), n) for z in channels.transpose(1, 0, 2)], axis=0
    )
    return dict(
        linear=base,
        rbf=normalize(gram(e, n, True), n),
        k_ec=(1 - mass) * base + mass * clinical,
        k_ei=(1 - mass) * base + mass * interaction,
        k_eci=(1 - mass) * base + mass * (clinical + interaction) / 2,
        k_channel=channel,
    )


def adaptive(e, c, r):
    n = len(r)
    energy = ((e[:n].T @ (r - r.mean())) / n).reshape(7, 8, 16) ** 2

    def shrink(s):
        return np.clip(0.5 + 0.5 * s / max(s.mean(), 1e-12), 0.5, 2)

    channel = shrink(energy.mean((1, 2)))[:, None, None]
    group = shrink(energy.mean((0, 2)))[None, :, None]
    x = e.reshape(len(e), 7, 8, 16)
    joint = np.sqrt(channel * group)
    rms = np.sqrt((x[:n] ** 2).mean((2, 3)))
    design = np.column_stack([np.ones(len(c)), c])
    fitted = design @ np.linalg.lstsq(design[:n], rms, rcond=None)[0]
    mod = np.clip(fitted / np.maximum(rms.mean(0), 1e-12), 0.5, 2)
    for name, w in [
        ("channel", channel),
        ("group", group),
        ("joint", joint),
        ("clinical", joint * mod[:, :, None, None]),
    ]:
        yield (
            "adaptive_" + name,
            (x * np.sqrt(w)).reshape(e.shape),
            dict(min_mass=float(w[:n].min()), max_mass=float(w[:n].max())),
        )


def projections(x, c, r):
    n = len(r)
    x = center(x, n)
    pls = PLSRegression(n_components=4, scale=False).fit(x[:n], r)

    def sliced(t):
        groups = np.array_split(np.argsort(r, kind="stable"), 4)
        means = np.stack([t[i].mean(0) for i in groups])
        v = np.linalg.svd(means, full_matrices=False)[2][:3]
        return t @ v.T

    u = np.linalg.svd(x[:n].T @ center(c, n)[:n], full_matrices=False)[0][:, :3]
    shared = x @ u
    specific = sliced(x - shared @ u.T)
    return dict(
        pls=pls.transform(x),
        sir=sliced(x),
        shared=shared,
        specific=specific,
        shared_specific=np.column_stack([shared, specific]),
    )


def uncertainty(x, r, spread):
    n = len(r)
    k = gram(x, n, True)
    inv = solve(k[:n, :n] + np.eye(n), np.eye(n), assume_a="pos")
    h = k[:, :n] @ inv
    gp = r.mean() + h @ (r - r.mean())
    var = np.maximum(0, 1 - np.sum(h * k[:, :n], axis=1)) * r.var()
    bayes = BayesianRidge().fit(x[:n], r)
    mean, std = bayes.predict(x, return_std=True)
    noise = 1 / bayes.alpha_
    latent = np.maximum(0, std**2 - noise)
    eps = 1e-10

    def relative(s):
        return (s + eps) / (s[:n].mean() + eps)

    ratio = relative(spread**2)
    weight = ratio / (ratio + relative(latent))
    corrected = r.mean() + weight * (mean - r.mean())
    # Total residual predictive SD already contains the anchor error.
    return dict(
        gp=(gp, np.sqrt(var + r.var()), var),
        bayes=(mean, std, latent),
        reliability=(
            corrected,
            np.sqrt(noise + weight**2 * latent),
            weight**2 * latent,
        ),
    ), weight


def interval_radius(errors, scale, level):
    n = len(errors)
    k = int(np.ceil((n + 1) * level))
    if not 1 <= k <= n or np.any(scale <= 0):
        raise ValueError("Invalid calibration")
    return float(np.sort(np.abs(errors) / scale)[k - 1])


def interval_metrics(y, p, radius, level):
    miss = np.maximum(0, np.abs(y - p) - radius)
    return dict(
        coverage=float(np.mean(miss == 0)),
        width=float(np.mean(2 * radius)),
        score=float(np.mean(2 * radius + 2 * miss / (1 - level))),
        nominal_z=float(norm.ppf((1 + level) / 2)),
    )


def alignment(small, large, names, other):
    for j, name in enumerate(names):
        a = small[:, j].astype(float)
        b = large[:, other.index(name)].astype(float)

        def length(x):
            return np.linalg.norm(x, axis=1)

        cosine = (a * b).sum(1) / np.maximum(length(a) * length(b), 1e-12)
        rel = length(a - b) / np.maximum(length(a), 1e-12)
        g, h = [gram(center(x, len(x)), len(x)) for x in (a, b)]
        yield dict(
            channel=name,
            cosine=cosine.mean(),
            relative_l2=rel.mean(),
            exact=float(np.mean(np.all(a == b, axis=1))),
            cka=float(np.sum(g * h) / (np.linalg.norm(g) * np.linalg.norm(h))),
        )
