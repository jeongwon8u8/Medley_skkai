"""Low-complexity residual heads. Rows 0:n are training rows, labels are train-only."""

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist, pdist


def metric_ridge(x, r, alpha, metric=None):
    """Solve weighted ridge in sample space. Intercept unpenalized, PSD metrics allowed."""
    n = len(r)
    m = np.eye(n) if metric is None else metric
    w = m.sum(0) / m.sum()
    t = x[:n]
    z = x - w @ t
    d, u = eigh(m)
    root = u * np.sqrt(d.clip(0))
    a = root.T @ z[:n]
    vals, vec = eigh(a @ a.T)
    vals = vals.clip(0)
    rhs = vec.T @ (root.T @ (r - w @ r))
    projections = z @ (a.T @ vec)
    for strength in alpha:
        pred = w @ r + projections @ (rhs / (vals + strength))
        yield pred, float(1 + np.sum(vals / (vals + strength)))


def cohort_fit(x, r, groups, alpha, robust):
    """Two-group dual. Derivative-free bounded search plus endpoints."""
    g = groups == "pd_eeg"
    if not (0 < g.sum() < len(r)):
        raise ValueError("Missing training cohort")

    def solve(q):
        weights = np.where(g, q / g.sum(), (1 - q) / (~g).sum()) * len(r)
        p, df = next(metric_ridge(x, r, [alpha], np.diag(weights)))
        # At the optimum, minimized penalized SSE equals r' M (r - fitted).
        return float((weights * r) @ (r - p[: len(r)])), p, df

    q = 0.5
    if robust:
        res = minimize_scalar(lambda t: -solve(t)[0], bounds=(0, 1), method="bounded")
        if not res.success:
            raise RuntimeError("Group dual did not converge")
        q = max([0.0, res.x, 1.0], key=lambda t: solve(t)[0])
    return (*solve(q)[1:], float(q))


def matched(c, k):
    dist = cdist(c, c)
    np.fill_diagonal(dist, np.inf)
    if not 0 < k < len(c):
        raise ValueError("Invalid neighborhood")
    edges = np.zeros_like(dist)
    np.put_along_axis(edges, np.argsort(dist, axis=1, kind="stable")[:, :k], 1, axis=1)
    edges = np.maximum(edges, edges.T)
    return (np.diag(edges.sum(1)) - edges) * len(c) / edges.sum()


def graph_transform(x, channels, edges, gamma):
    incidence = np.zeros((len(edges), len(channels)))
    for row, (a, b) in zip(incidence, edges):
        row[channels.index(a)] = 1
        row[channels.index(b)] = -1
    d, v = eigh(incidence.T @ incidence)
    inv = (v / np.sqrt(1 + gamma * d)) @ v.T
    return (inv @ x.reshape(len(x), len(channels), -1)).reshape(x.shape)


def selective(x, c, n, channels):
    design = np.column_stack([np.ones(len(c)), c])

    def fit(idx):
        return np.linalg.lstsq(design[idx], x[idx], rcond=None)[0]

    pred = np.empty_like(x[:n])
    for fold in range(4):
        valid = np.arange(n) % 4 == fold
        pred[valid] = design[:n][valid] @ fit(np.flatnonzero(~valid))
    removed = design @ fit(np.arange(n))
    yield "global", removed, [1.0]
    width = x.shape[1] // channels
    for key, ids in [
        ("channel", np.arange(x.shape[1]) // width),
        ("group", np.arange(x.shape[1]) % width * 8 // width),
    ]:
        sse = np.bincount(ids, weights=((pred - x[:n]) ** 2).sum(0))
        total = np.bincount(ids, weights=((x[:n] - x[:n].mean(0)) ** 2).sum(0))
        score = (1 - sse / np.maximum(total, 1e-12)).clip(0, 1)
        gate = score / max(score.max(), 1e-12)
        yield key, removed * gate[ids], gate.tolist()


def products(x, c, n, rank):
    center = x[:n].mean(0)
    _, s, v = np.linalg.svd(x[:n] - center, full_matrices=False)
    if s[rank - 1] < 1e-10:
        raise ValueError("Insufficient rank")
    z = ((x - center) @ v[:rank].T) * np.sqrt(n) / s[:rank]
    dist = cdist(c, c[:n])
    chosen = [int(np.argmin(np.linalg.norm(c[:n], axis=1)))]
    for _ in range(3):
        chosen.append(int(np.argmax(dist[:n, chosen].min(1))))
    h = np.exp(-0.5 * (dist[:, chosen] / max(1e-8, np.median(pdist(c[:n])))) ** 2)
    h -= h[:n].mean(0)
    return tuple((z[:, :, None] * a[:, None, :]).reshape(len(c), -1) for a in (c, h))


def montage_blocks(small, large, names, other):
    if len(set(other)) != len(other) or len(set(names)) != len(names):
        raise ValueError("Repeated channels")
    aligned = large[:, [other.index(i) for i in names]]
    extras = large[:, [i for i, name in enumerate(other) if name not in names]]
    return tuple(
        a.reshape(len(a), -1)
        for a in ((small + aligned) / 2, (small - aligned) / 2, extras)
    )


def candidates(x, clinical, groups, r, cfg, channels, family=None):
    """Yield full predictions of residuals with no validation/test target access."""
    n = len(r)
    c = clinical - clinical[:n].mean(0)
    c /= np.maximum(c[:n].std(0), 1e-8)
    grid = np.logspace(*cfg["ridge_logspace"])

    def sweep(name, z, metric=None, **extra):
        for alpha, (pred, df) in zip(grid, metric_ridge(z, r, grid, metric)):
            yield (
                name,
                pred,
                dict(
                    alpha=float(alpha),
                    df=df,
                    parameters=z.shape[1] + 1,
                    dimension=z.shape[1],
                    **extra,
                ),
            )

    if family is None or family.startswith("select_"):
        for name, block, gates in selective(x, c, n, len(channels)):
            if np.any(block):
                for strength in cfg["attenuation"]:
                    yield from sweep(
                        "select_" + name,
                        x - strength * block,
                        strength=strength,
                        gates=gates,
                        transform_coefficients=4 * x.shape[1],
                    )
    if family in (None, "interaction", "combined", "conditional"):
        linear, nonlinear = products(x, c, n, cfg["rank"])
        yield from sweep("interaction", linear)
        for scale in cfg["scales"]:
            for name, z in [("combined", linear), ("conditional", nonlinear)]:
                yield from sweep(name, np.column_stack([x, scale * z]), scale=scale)
    if family in (None, "matched"):
        lap = matched(c[:n], cfg["neighbors"])
        for gamma in cfg["strength"]:
            yield from sweep("matched", x, np.eye(n) + gamma * lap, gamma=gamma)
    if family in (None, "graph"):
        for gamma in cfg["strength"]:
            z = graph_transform(x, channels, cfg["edges"], gamma)
            yield from sweep("graph", z, gamma=gamma)
    for name in ("balanced", "worst"):
        if family in (None, name):
            for alpha in grid:
                pred, df, q = cohort_fit(x, r, groups, alpha, name == "worst")
                yield (
                    name,
                    pred,
                    dict(
                        alpha=float(alpha),
                        df=df,
                        pd_weight=q,
                        parameters=x.shape[1] + 1,
                        dimension=x.shape[1],
                    ),
                )
