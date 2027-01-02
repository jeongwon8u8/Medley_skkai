"""Use patient-level features only. Refit both nested and validation paths."""

import json
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from . import expert, joint
from .data import (
    S,
    X,
    anchors,
    build,
    cache,
    folds,
    private,
    read,
    std,
    votes,
    work,
    y,
)

profiles = json.loads(Path(__file__).with_name("profiles.json").read_text())
SEEDS = list(range(7, 100, 10))


def connectivity():
    _, v = read(private / "signal")
    return np.column_stack(
        [
            np.stack([v[f"{k}{i}_{b}"] for i in range(210)])
            for k in "cp"
            for b in (1, 4, 8, 13)
        ]
    )


def splits(i, j):
    w = cache("inner01", i, j)
    a = w["a"]
    b = w["idx"]
    assert not set(np.r_[a, b]) & set(folds[i - 1][2])
    _, p = read(private / f"P6anc_{i}_{j}")
    anc = p["p"].mean(0)
    assert np.allclose(anc[: len(a)], y[a] - w["r"]) and np.allclose(
        anc[len(a) :], y[b] - w["v"]
    )
    for h, (tr, va) in enumerate(KFold(4, shuffle=True, random_state=42).split(a)):
        A, B = a[tr], a[va]
        dest = work / f"sub_{i}_{j}_{h}.npz"
        if not dest.exists():
            v = anchors(A, B)
            np.savez(dest, anc=np.r_[votes(A).mean(0), v.mean(0)], spread=v.std(0))
        sub = np.load(dest)
        yield A, B, va, sub["anc"], sub["spread"], True
    yield a, b, np.arange(len(a), len(a) + len(b)), anc, w["spread"], False


def prepare(i, j, split, conn, mask="all"):
    a, b, ix, anchor, spread, sub = split
    if mask == "eeg":
        anchor = np.full_like(anchor, y[a].mean())
    f = build(X, S, a, b, anchor, i, j)
    f.ix = ix
    f.sub = sub
    f.spread = spread
    f.spec = np.c_[f.z, std(S[f.u, :, 8], f.n)]
    f.conn = std(conn[f.u], f.n)
    f.scale = max(0.1, 1.4826 * np.median(abs(f.r - np.median(f.r))))
    if mask in ("clinical", "noLead", "spectral", "connect"):
        f.x = np.zeros_like(f.x)
        f.pc = np.zeros_like(f.pc)
    if mask in ("clinical", "noSpectral", "lead", "connect"):
        f.spec = np.zeros_like(f.spec)
        f.z = np.zeros_like(f.z)
        f.aux = np.zeros_like(f.aux)
    if mask in ("clinical", "noConnectivity", "lead", "spectral"):
        f.conn = np.zeros_like(f.conn)
    if mask == "eeg":
        f.anc *= 0
        f.c *= 0
        f.spread = np.zeros_like(spread)
    return f


def neural(f, ec=None, jc=None):
    cfg = profiles[str(f.i)]
    e = dict(cfg["expert"], **(ec or {}))
    q = (
        None
        if jc
        else np.concatenate([expert.fit(f, e, SEEDS[s : s + 5]) for s in (0, 5)])
    )
    if ec:
        return q, None
    if cfg["blend"] == "down75":
        return q, np.zeros_like(q)
    c = dict(cfg["joint"], **(jc or {}))
    step = c.pop("epoch", cfg["epoch"]) // 10 - 1
    if f.sub:
        v = joint.fit(f, [c], SEEDS)[step, 0]
    else:
        batch = cfg["batch"].copy()
        batch[cfg["index"]] = c
        first = joint.fit(f, batch, SEEDS[:5])[step, cfg["index"]]
        last = joint.fit(f, [c], SEEDS[5:])[step, 0]
        v = np.concatenate([first, last])
    return q, v


def combine(i, e, joint, override=None):
    key = profiles[str(i)]["blend"]
    if override is not None:
        return (1 - override) * e + override * joint
    if key == "down75":
        return np.where(e < 0, 0.75 * e, e)
    w = float(key[5:]) / 100
    return (1 - w) * e + w * joint


def actions(f, e):
    n = f.n

    def gram(v):
        return v @ v.T / v.shape[1]

    L = gram(f.x)
    C = np.c_[f.anc, f.c]
    A = 256 * gram(C)

    def solve(K):
        return K[n:, :n] @ np.linalg.solve(K[:n, :n] + 3 * np.eye(n), f.r)

    k = solve(L + A)
    group = solve(
        L + A - 256 / 5 * np.outer(C[:, -1], C[:, -1]) + 0.1 * gram(f.z) + gram(f.conn)
    )
    ee = Ridge(1e4).fit(f.x[:n], y[f.a]).predict(f.x[n:]) - f.anchor[n:]
    q = e.mean(0)
    z = np.c_[
        f.c[n:],
        f.anchor[n:],
        q,
        k,
        abs(q - k),
        q * k,
        (e > 0).mean(0),
        f.spread,
        f.aux[n:],
        ee,
        np.linalg.norm(f.x[n:], axis=1),
        e.std(0),
    ]
    return dict(raw=e.T, group=group, z=z, base=f.anchor[n:])


def gate(
    d,
    a,
    up=1.15,
    down=0.8,
    penalty=200,
    offset=-0.09,
    amplitude=1,
    clip=5,
    remove=(),
    fixed=None,
    seeds=10,
):
    n = len(a)
    e = d["raw"][:, :seeds]
    k = d["group"]
    z = d["z"].copy()
    z[:, 5] = e.mean(1)
    z[:, 7] = abs(z[:, 5] - z[:, 6])
    z[:, 8] = z[:, 5] * z[:, 6]
    z[:, 9] = (e > 0).mean(1)
    z[:, 15] = e.std(1)
    z = std(z, n).clip(-clip, clip)
    z[:, list(remove)] = 0
    u = np.where(e > 0, up * e, down * e)
    r = y[a] - d["base"][:n]
    target = (abs(u[:n].mean(1) - r) > abs(k[:n] - r)).astype(float)
    w = Ridge(penalty).fit(z[:n], target).predict(z[n:]).clip(0, 1)
    w = (w + offset).clip(0, 1) if fixed is None else fixed
    return amplitude * ((1 - w) * u[n:].T + w * k[n:])


def assemble(items):
    arrays = {}
    for f, d in items:
        for k, v in d.items():
            if k not in arrays:
                arrays[k] = np.empty((168, *v.shape[1:]))
            arrays[k][f.ix] = v
    return arrays


def save(file, **data):
    assert all(np.isfinite(v).all() for v in data.values())
    tmp = file.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    import time

    for attempt in range(8):
        try:
            os.replace(tmp, file)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05 * 2**attempt)
