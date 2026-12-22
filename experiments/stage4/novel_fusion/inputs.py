"""Read the original fixed study and verify the clinical_crossfit cache before fitting."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cross_attention"))
from run_fold import index_subjects, load_study, read_table


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def standardize(values, train):
    x = values.astype(np.float64)
    sd = x[train].std(0)
    return (x - x[train].mean(0)) / np.where(sd > 0, sd, 1)


def check_tokens(root, fold, uid, split, groups, fingerprints):
    folder = root / "clinical_anchored_v1" / f"clinical_fold{fold}"
    old = root / "unified_fusion_210" / "clinical_mlp" / f"fold{fold}"
    metadata = json.loads((folder / "manifest.json").read_text())
    tokens = folder / "tokens.npz"
    require(digest(tokens) == metadata["cache"], "Clinical token hash mismatch")
    fingerprints[f"fold{fold}"] = metadata["cache"]
    source = json.loads((old / "summary.json").read_text())["files"]
    require(source == metadata["source"], "Wrong clinical source")
    for name in ("membership.npz", "hidden.npz"):
        require(digest(old / name) == source[name], "Clinical source digest mismatch")
    with np.load(old / "membership.npz", allow_pickle=False) as membership:
        for key, rows in zip(("train", "validation", "test"), split):
            require(np.array_equal(membership[key], rows), "Original split mismatch")
    train, val, test = split
    with np.load(tokens, allow_pickle=False) as cache:
        require(np.array_equal(cache["uid"], uid), "OOF UID/order mismatch")
        seeds = cache["seeds"]
        require(seeds.shape == (10,) and len(np.unique(seeds)) == 10, "Clinical seeds")
        require(fingerprints.setdefault("clinical_seeds", seeds.tolist()) == seeds.tolist(),
                "Inconsistent seed order")
        h, p = cache["hidden"], cache["prediction"]
        require(h.shape == (210, 10, 8) and p.shape == (210, 10), "Clinical shape")
        require(np.isfinite(h).all() and np.isfinite(p).all(), "Clinical NaN/Inf")
        inner = StratifiedKFold(4, shuffle=True, random_state=7)
        for i, (a, b) in enumerate(inner.split(train, groups[train])):
            require(np.array_equal(cache[f"fit{i}"], train[a]) and
                    np.array_equal(cache[f"held{i}"], train[b]), "Unsafe OOF membership")
    ext = np.r_[val, test]
    with np.load(old / "hidden.npz", allow_pickle=False) as prior:
        require(np.array_equal(prior["uid"], uid), "Prior UID mismatch")
        for new, key in [(h, "hidden"), (p, "standalone_predictions")]:
            require(np.allclose(new[ext], prior[key][ext], rtol=1e-5, atol=1e-5),
                    "Outer clinical values changed")
    return h, p.mean(axis=1)


def prepare(args):
    features = args.private / "unified_fusion_210" / "lead_features"
    manifest = json.loads((features / "manifest.json").read_text())
    hashes, paths = {}, []
    for key in ("leapd_7", "common_20"):
        path = features / ("lead_" + key) / "features_all.npz"
        hashes[key] = digest(path)
        require(hashes[key] == manifest[key]["sha256"], "LEAD hash mismatch")
        paths.append(path)
    eeg, clinical, y, folds, groups = load_study(args.clinical, *paths)
    uid = np.array(sorted(index_subjects(read_table(args.clinical,
                                                    "clinical/clinical_features.csv"))))
    with args.motor.open(encoding="utf-8-sig", newline="") as stream:
        motor = index_subjects(list(csv.DictReader(stream)))
    require(set(uid) == set(motor), "Motor UID mismatch")
    c = np.column_stack((clinical, [float(motor[i]["motor"]) for i in uid]))
    require(np.isfinite(c[:, :2]).all() and not np.isinf(c[:, 2]).any(), "Clinical input")
    hashes["motor_file"] = digest(args.motor)
    hashes["aligned"] = hashlib.sha256(uid.tobytes() + c.tobytes() + y.tobytes()).hexdigest()
    data = {}
    for fold, split in folds.items():
        train, va, te = split
        require(tuple(map(len, split)) == (134, 34, 42) and
                np.array_equal(np.sort(np.concatenate(split)), np.arange(len(y))),
                "Outer split overlap or missing patients")
        h, base = check_tokens(args.private, fold, uid, split, groups, hashes)
        scale = max(float((y[train] - base[train]).std()), 1e-6)
        # Match the original clinical.preprocess motor units and train-only imputation.
        # The anchor retains its original fourth (missingness) indicator.
        filled = c.copy()
        filled[:, 0] = standardize(c[:, :1], train)[:, 0]
        for cohort in ("pd_eeg", "iowa"):
            idx = groups == cohort
            observed = c[train[idx[train]], 2]
            observed = observed[np.isfinite(observed)]
            require(len(observed) > 0, "No observed training motor scores in cohort")
            filled[idx, 2] = np.nan_to_num((c[idx, 2] - observed.mean()) / (observed.std() or 1.))
        data[fold] = dict(split=split, eeg=standardize(eeg[args.channels], train),
                          h=standardize(h, train), base=base, scale=scale,
                          c=filled)
    return uid, groups, y, c, data, hashes
