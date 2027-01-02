"""Frozen-gate historical controls and nested refits."""

import numpy as np
from sklearn.linear_model import Ridge

from model.pipeline import (
    connectivity,
    gate,
    prepare,
    private,
    read,
    save,
    splits,
    work,
    y,
)


def run(i, j, conn):
    path = work / f"controls_{i}_{j}.npz"
    if path.exists():
        return
    z = dict(np.load(work / f"replay_{i}_{j}.npz"))
    _, lock = read(private / "P5_verified" / f"P5F20_{i}_{j}")
    assert np.max(abs(z["pred"] - lock["MAE10"])) < 1e-6
    out = {"best": lock["MAE10"]}
    for key in (
        "3",
        "5",
        "_fixed30",
        "_fixed45",
        "_fixedTrain",
        "_noSpec",
        "_noConnectivity",
        "_noEEG",
        "_noClinical",
        "_restoreMissing",
        "_noOffset",
        "_noSpectralGate",
        "_predGate",
        "_clinicalGate",
    ):
        out["prior_MAE" + key] = lock["MAE" + key]
    frames = [prepare(i, j, t, conn) for t in splits(i, j)]
    a = frames[-1].a
    for param, grid in dict(
        up=[1, 1.1, 1.2],
        down=[0.7, 0.9, 1],
        penalty=[0, 20, 2000],
        clip=[2, 10, np.inf],
        offset=[-0.14, -0.04],
        amplitude=[0.9, 1.1],
        fixed=[0, 1],
    ).items():
        for v in grid:
            out[f"gate_{param}_{v}"] = gate(z, a, **{param: v})
    for jx, key in enumerate(
        "age sex motor missing anchor expert baseKernel gap product votes spread TAR alpha eegRidge norm dispersion".split()
    ):
        out["omit_" + key] = gate(z, a, remove=[jx])
    for key in ["expert", "joint", "halfJoint"]:
        raw = z[key] if key != "halfJoint" else 0.5 * (z["expert"] + z["raw"])
        if i == 5 and key != "expert":
            raw = z["raw"]
        out["blend_" + key] = gate(dict(z, raw=raw), a)
    kernels = {}
    for f in frames:
        n = f.n

        def gram(x):
            return x @ x.T / x.shape[1]

        L = gram(f.x)
        C = np.c_[f.anc, f.c]
        A = 256 * gram(C)
        clinical = A - 256 / 5 * np.outer(C[:, -1], C[:, -1])
        spec = 0.1 * gram(f.z)
        G = gram(f.conn)
        M = L + clinical + spec + G

        def solve(m, alpha=3):
            return m[n:, :n] @ np.linalg.solve(m[:n, :n] + alpha * np.eye(n), f.r)

        np.testing.assert_allclose(solve(M), z["group"][f.ix], atol=1e-7)
        np.testing.assert_allclose(solve(L + A), z["z"][f.ix, 6], atol=1e-6)

        def record(name, p):
            kernels.setdefault(name, np.empty(168))[f.ix] = p

        for key, term in dict(
            lead=L, clinical=clinical, spectral=spec, connect=G
        ).items():
            for fac in [0, 0.5, 2]:
                record(f"kernel_{key}_x{fac}", solve(M + (fac - 1) * term))
        for t, key in enumerate(["anchor", "age", "sex", "motor"]):
            record(
                "kernel_without_" + key, solve(M - 256 / 5 * np.outer(C[:, t], C[:, t]))
            )
        for val in [1, 10]:
            record(f"kernel_alpha_{val}", solve(M, val))
            record(f"aux_alpha_{val}", solve(L + A, val))
        for val in [64, 1024]:
            record(f"aux_clinical_{val}", solve(L + val / 256 * A))
        for val in [1000, 100000]:
            record(
                f"eeg_alpha_{val}",
                Ridge(val).fit(f.x[:n], y[f.a]).predict(f.x[n:]) - f.anchor[n:],
            )
    for key, p in kernels.items():
        d = dict(z, z=z["z"].copy())
        if key.startswith("kernel"):
            d["group"] = p
        else:
            d["z"][:, 6 if key.startswith("aux") else 13] = p
        out[key] = gate(d, a)
    save(path, **out)
    print(i, j, flush=True)


if __name__ == "__main__":
    conn = connectivity()
    for i in range(1, 6):
        for j in range(4):
            run(i, j, conn)
