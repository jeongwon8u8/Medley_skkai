"""V00 and B0. Only aggregate statistics leave the private directory."""

import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

P = Path(sys.argv[1])


def rows(b):
    return list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))


def byte_sha(b):
    return hashlib.sha256(b).hexdigest()


def load(c):
    z = zipfile.ZipFile(P / "LEAD_features_comparison_private.zip")
    m = json.loads(z.read("FEATURE_MANIFEST.json"))
    pkg = json.loads((P / "PACKAGE_MANIFEST_v3.json").read_bytes())
    assert pkg["version"] == "main_pd_210_v3_raw"
    info = pkg["archives"]["EEG_Dataset_v3.zip"]
    assert (
        info["sha256"]
        == "973563e61c6aac3ef31c12bec42e7c5c0c307644415d9947fcd9efd16df44701"
    )
    hashes = info["files_sha256"]
    assert (
        hashes["EEG_Dataset/manifests/preprocessed_eeg_manifest.csv"]
        == m["source_archives"]["v3"]
    )
    key = (
        "fast_features/v3/lead_"
        + ("common_20" if c == 20 else "leapd_7")
        + "/features_all.npz"
    )
    raw = z.read(key)
    assert byte_sha(raw) == m["files"][key]["sha256"]
    d = np.load(io.BytesIO(raw))
    assert d["channels"].tolist() == m["files"][key]["channels"]
    ids = d["uids"].tolist()
    X = d["features"].astype(float)
    assert X.shape == (210, 128 * c) and len(set(ids)) == 210 and np.isfinite(X).all()
    old = zipfile.ZipFile(Path.home() / "Downloads/EEG_Dataset.zip")

    def verified(f):
        k = "EEG_Dataset/" + f
        b = old.read(k)
        assert byte_sha(b) == hashes[k]
        return b

    labels = {
        r["subject_uid"]: float(r["moca_total"])
        for r in rows(verified("labels/targets.csv"))
    }
    assert set(labels) == set(ids)
    y = np.array([labels[u] for u in ids])
    folds = []
    for i in range(1, 6):
        j = json.loads(verified(f"splits/fold_{i}.json"))
        a, b, h = [
            np.array([ids.index(u) for u in j[k]]) for k in ["train", "val", "test"]
        ]
        assert (len(a), len(b), len(h)) == (134, 34, 42) and len(
            set(np.r_[a, b, h])
        ) == 210
        folds.append((a, b, h))
    assert len(set(np.concatenate([f[2] for f in folds]))) == 210
    return X, ids, y, folds


from types import SimpleNamespace

import torch as T

T.set_num_threads(1)
X, ids, y, folds = load(20)
rest = P / "analysis01/restored01"
assert (
    hashlib.sha256((rest / "transfer.npz").read_bytes()).hexdigest()
    == "ce03c804e79390817be79580bd4563db4ce6e4fc2fe22e77507f763796da6304"
)
with zipfile.ZipFile(rest / "resume_verified01.zip") as z:
    import io

    ix = np.load(io.BytesIO(z.read("local_order.npy"))).argsort()
data = np.load(rest / "transfer.npz")
assert np.array_equal(X, data["X"][ix])
S = data["S"][ix].copy()
S[:, :, :10] = np.log(np.maximum(S[:, :, :10], 1e-12))
archive = zipfile.ZipFile(P / "AB_v3_results_private.zip")
gmap = {
    r["subject_uid"]: r["cohort"]
    for r in rows(archive.read("reproduction/aligned/team_v3_20ch.csv"))
}
groups = np.array([gmap[u] for u in ids])


def cache(stage, i, j):
    return np.load(P / stage / f"o{i}_i{j}.npz", allow_pickle=False)


def std(x, n):
    sd = x[:n].std(0)
    return (x - x[:n].mean(0)) / np.where(sd > 1e-9, sd, 1.0)


raw = {
    r["subject_uid"]: r
    for r in rows(archive.read("reproduction/kit/clinical_raw_210.csv"))
}
C = np.array(
    [
        [float(raw[k][s] or "nan") for s in ["age", "sex", "motor", "motor_missing"]]
        for k in ids
    ]
)


def clinical(a, u, drop=False, transfer=False):
    c = C.copy()
    for mask in (
        [np.ones(len(y), bool)]
        if transfer
        else [groups == t for t in np.unique(groups)]
    ):
        v = c[a[mask[a]], 2]
        c[mask, 2] = np.nan_to_num((c[mask, 2] - np.nanmean(v)) / np.nanstd(v))
    c = std(c[u], len(a))
    if drop:
        c[:, 2:] = 0
    return c


def build(x, s, a, b, anchor, i, j, drop=False, transfer=False):
    n = len(a)
    u = np.r_[a, b]
    assert len(set(u)) == len(u)
    xx = std(x[u], n)
    _, sv, v = np.linalg.svd(xx[:n], full_matrices=False)
    rank = int(sum(sv > sv[0] * 1e-10))
    pc = std(xx @ v[:rank].T, n)
    z = std(s[u].mean(1), n)
    anc = std(anchor[:, None], n)
    return SimpleNamespace(
        a=a,
        b=b,
        n=n,
        i=i,
        j=j,
        u=u,
        x=xx,
        pc=pc,
        z=z,
        c=clinical(a, u, drop, transfer),
        anc=anc,
        anchor=anchor,
        r=y[a] - anchor[:n],
        cohort=(groups[u] == "iowa").astype(int),
        aux=z[:, [8, 6]],
    )


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(folder):
    info = json.loads((folder / "run.json").read_text())
    for name, v in info["hashes"].items():
        assert sha(folder / name) == v
    return info, np.load(folder / "data.npz")


from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor


def anchors(a, b):
    c = clinical(a, np.r_[a, b])
    t = y[a] - y[a].mean()
    return np.array(
        [
            MLPRegressor(
                hidden_layer_sizes=(16, 8),
                activation="tanh",
                solver="adam",
                learning_rate_init=0.01,
                max_iter=80,
                tol=1e-4,
                random_state=s,
            )
            .fit(c[: len(a)], t)
            .predict(c[len(a) :])
            + y[a].mean()
            for s in (7, 17, 27, 37, 47)
        ]
    )


def votes(a):
    p = np.empty((5, len(a)))
    for tr, va in KFold(4, shuffle=True, random_state=42).split(a):
        p[:, va] = anchors(a[tr], a[va])
    return p


def metrics(r, q, g, yy):
    err = abs(r - q)
    hit = r * q > 0
    gain = abs(r) - err

    def rate(mask):
        return float(hit[mask].mean()) if mask.any() else np.nan

    up = rate(r > 0)
    down = rate(r < 0)
    return dict(
        mae=err.mean(),
        rmse=np.mean(err**2) ** 0.5,
        r2=1 - np.mean(err**2) / np.var(yy),
        direction=hit.mean(),
        balanced=(up + down) / 2,
        up=up,
        down=down,
        small=rate(abs(r) < 1),
        medium=rate((abs(r) >= 1) & (abs(r) < 3)),
        large=rate(abs(r) >= 3),
        coverage=(abs(q) > 1e-8).mean(),
        improved=(gain > 1e-8).mean(),
        size=abs(q).mean(),
        wrong=abs(q[r * q < 0]).sum() / len(r),
        over=np.maximum(0, np.sign(r) * q - 2 * abs(r)).mean(),
        pd=err[g == "pd_eeg"].mean() if (g == "pd_eeg").any() else np.nan,
        iowa=err[g == "iowa"].mean() if (g == "iowa").any() else np.nan,
    )


def effect(r, q, ref, ix):
    gain = abs(r - ref) - abs(r - q)
    lo, hi = np.quantile(gain[ix].mean(1), [0.025, 0.975])
    return dict(
        gain=gain.mean(),
        dz=gain.mean() / gain.std(ddof=1) if gain.std() > 0 else 0,
        lo=lo,
        hi=hi,
    )


def boot(g):
    rng = np.random.default_rng(234)
    return np.column_stack(
        [rng.choice(np.where(g == t)[0], (5000, sum(g == t))) for t in np.unique(g)]
    )


private = P / "phase4_cc79737"
work = P / "best_v6"
work.mkdir(exist_ok=True)
