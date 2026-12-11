"""Run one fixed PR #4 fold or validate the original research inputs."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn

from codl.fusion.cross_attention import AgeSexTokenizer, CrossAttentionMoCA

CHANNELS = {
    7: "P8 CP1 CP2 P6 O2 P4 F4".split(),
    20: "Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 C4 T8 P7 P3 P4 P8 O1 O2 CP1 CP2 P6".split(),
}
COUNTS = {
    "pd_eeg": {"train": 71, "val": 17, "test": 22},
    "iowa": {"train": 63, "val": 17, "test": 20},
}


def read_table(source, relative):
    def parse(content):
        return list(csv.DictReader(content.splitlines()))

    if source.is_dir():
        path = source / relative
        if not path.is_file():
            path = source / "Clinical_Dataset" / relative
        return parse(path.read_text(encoding="utf-8-sig"))
    with ZipFile(source) as archive:
        matches = [name for name in archive.namelist()
                   if name == relative or name.endswith("/" + relative)]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {relative} in clinical archive")
        return parse(archive.read(matches[0]).decode("utf-8-sig"))


def index_subjects(rows):
    indexed = {row["subject_uid"]: row for row in rows}
    if len(indexed) != len(rows) or "" in indexed:
        raise ValueError("Missing or duplicate subject UID")
    return indexed


def load_study(clinical_source, cache7, cache20):
    clinical = index_subjects(read_table(clinical_source, "clinical/clinical_features.csv"))
    labels = index_subjects(read_table(clinical_source, "labels/targets.csv"))
    uids = sorted(clinical)
    if len(uids) != 210 or set(uids) != labels.keys():
        raise ValueError("Clinical inputs and labels must identify the same 210 patients")
    sex = {"F": 0, "M": 1}
    x = np.array([[float(clinical[u]["age"]), sex[clinical[u]["sex"]]] for u in uids])
    y = np.array([float(labels[u]["moca_total"]) for u in uids])
    if not np.isfinite(x).all() or not np.isfinite(y).all() or ((y < 0) | (y > 30)).any():
        raise ValueError("Invalid clinical values or MoCA scores")

    rows = read_table(clinical_source, "splits/fold_assignments.csv")
    if len(rows) != 1050 or {int(row["fold_id"]) for row in rows} != set(range(1, 6)):
        raise ValueError("Expected all five original folds")
    folds, cohort = {}, None
    test_hits = np.zeros(210, dtype=int)
    for fold in range(1, 6):
        indexed = index_subjects([r for r in rows if int(r["fold_id"]) == fold])
        if indexed.keys() != clinical.keys():
            raise ValueError(f"Patient mismatch in fold {fold}")
        current_cohort = np.array([indexed[u]["cohort"] for u in uids])
        if cohort is not None and not np.array_equal(cohort, current_cohort):
            raise ValueError("Cohort changes across folds")
        cohort = current_cohort
        roles = np.array([indexed[u]["split"] for u in uids])
        for group, expected in COUNTS.items():
            for role, count in expected.items():
                if np.count_nonzero((cohort == group) & (roles == role)) != count:
                    raise ValueError(f"Unexpected cohort/split count in fold {fold}")
        folds[fold] = tuple(np.flatnonzero(roles == role) for role in ("train", "val", "test"))
        test_hits[folds[fold][2]] += 1
    if not (test_hits == 1).all():
        raise ValueError("Each patient must appear in exactly one outer test fold")
    eeg = {c: load_cache(path, c, uids) for c, path in ((7, cache7), (20, cache20))}
    return eeg, x, y, folds, cohort


def load_cache(path, channels, uids):
    with np.load(path, allow_pickle=False) as archive:
        cache_uids = archive["uids"].astype(str)
        if cache_uids.shape != (len(uids),):
            raise ValueError(f"Invalid UID array in {path.name}")
        lookup = {uid: i for i, uid in enumerate(cache_uids)}
        features = archive["features"]
        if (len(lookup) != len(uids) or lookup.keys() != set(uids)
                or archive["channels"].astype(str).tolist() != CHANNELS[channels]
                or features.shape != (len(uids), channels * 128)
                or not np.isfinite(features).all()):
            raise ValueError(f"Invalid UID, channels or shape in {path.name}")
        aligned = features[[lookup[u] for u in uids]].astype(np.float32)
    if not np.isfinite(aligned).all():
        raise ValueError("EEG values exceed float32 range")
    return aligned.reshape(len(uids), channels, 128)


def scale(x, train):
    mean, std = x[train].mean(axis=0), x[train].std(axis=0)
    return (x - mean) / np.where(std == 0, 1, std)


def ridge(x, y, train, val, test):
    z = scale(x, train)
    fit = z[train]
    center = y[train].mean()
    # Dual Ridge uses a patient-by-patient system even for 2560 EEG features.
    gram = fit @ fit.T
    values, basis = np.linalg.eigh(gram)
    residual = basis.T @ (y[train] - center)
    weights = basis @ (residual[:, None] /
                       (np.maximum(values, 0)[:, None] + np.logspace(-1, 5, 13)))
    coef = fit.T @ weights
    selected = np.abs(z[val] @ coef + center - y[val, None]).mean(axis=0).argmin()
    return z[test] @ coef[:, selected] + center


def fit_fold(eeg, clinical, target, partition, *, direction, epochs, seed, device):
    train, val, test = partition
    torch.manual_seed(seed)
    eeg = torch.as_tensor(scale(eeg.astype(np.float64), train), dtype=torch.float32, device=device)
    clinical = clinical.copy()
    clinical[:, :1] = scale(clinical[:, :1], train)
    clinical = torch.as_tensor(clinical, dtype=torch.float32, device=device)
    y = torch.as_tensor(target, dtype=torch.float32, device=device)
    mean, std = y[train].mean(), y[train].std(unbiased=False).clamp_min(1e-6)
    model = CrossAttentionMoCA(eeg.shape[1], AgeSexTokenizer(32), 32, direction=direction).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    best, state, best_epoch = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in np.array_split(np.random.default_rng(seed + epoch).permutation(train),
                                    (len(train) + 15) // 16):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(eeg[batch], clinical[batch]), (y[batch] - mean) / std)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            mae = (model(eeg[val], clinical[val]) * std + mean - y[val]).abs().mean().item()
        if mae < best:
            best, best_epoch = mae, epoch
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= 5:
            break
    if state is None:
        raise RuntimeError("No finite validation checkpoint")
    model.load_state_dict(state)
    with torch.no_grad():
        prediction = model(eeg[test], clinical[test]) * std + mean
    return prediction.cpu().numpy(), best_epoch


def metrics(y, prediction):
    error = np.asarray(prediction) - y
    variance = np.square(y - y.mean()).sum()
    return {"n": len(y), "mae": float(np.abs(error).mean()),
            "rmse": float(np.sqrt(np.square(error).mean())),
            "r2": float(1 - np.square(error).sum() / variance) if variance else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("clinical", "cache7", "cache20"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(1, 6),
                        help="Run exactly one fold; omit to validate inputs only")
    parser.add_argument("--smoke", action="store_true",
                        help="Check one real training batch without updating weights or reading test metrics")
    parser.add_argument("--channels", type=int, choices=(7, 20), default=7)
    parser.add_argument("--direction", choices=("eeg_to_clinical", "clinical_to_eeg"),
                        default="eeg_to_clinical")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.smoke and args.fold is None:
        parser.error("--smoke requires --fold")
    eeg, clinical, y, folds, cohort = load_study(args.clinical, args.cache7, args.cache20)
    if args.fold is None:
        print(json.dumps({"subjects": len(y), "validated_folds": sorted(folds),
                          "cache_shapes": {c: data.shape for c, data in eeg.items()}}))
        return
    partition = folds[args.fold]
    train, _, test = partition
    selected = eeg[args.channels]
    if args.smoke:
        torch.manual_seed(args.seed)
        clinical = clinical.copy()
        clinical[:, :1] = scale(clinical[:, :1], train)
        batch = train[:16]
        eeg_batch = torch.as_tensor(scale(selected.astype(np.float64), train)[batch],
                                    dtype=torch.float32, device=args.device)
        clinical_batch = torch.as_tensor(clinical[batch], dtype=torch.float32, device=args.device)
        label = torch.as_tensor(y[batch] - y[train].mean(), dtype=torch.float32, device=args.device)
        model = CrossAttentionMoCA(args.channels, AgeSexTokenizer(32), 32,
                                   direction=args.direction).to(args.device)
        output = model(eeg_batch, clinical_batch)
        loss = nn.functional.mse_loss(output, label)
        loss.backward()
        if not torch.isfinite(loss) or any(
            p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()
        ):
            raise RuntimeError("Smoke test found missing or non-finite gradients")
        print(json.dumps({"fold": args.fold, "direction": args.direction,
                          "channels": args.channels, "batch_size": len(batch),
                          "forward_backward": "passed"}))
        return
    flat = selected.reshape(len(y), -1).astype(np.float64)
    fusion, epoch = fit_fold(selected, clinical, y, partition, direction=args.direction,
                             epochs=args.epochs, seed=args.seed, device=args.device)
    predictions = {
        "mean": np.full(len(test), y[train].mean()),
        "eeg_ridge": ridge(flat, y, *partition),
        "clinical_ridge": ridge(clinical, y, *partition),
        "concat_ridge": ridge(np.column_stack((flat, clinical)), y, *partition),
        "cross_attention_age_sex_tokenizer": fusion,
    }
    groups = {"all": np.ones(len(test), dtype=bool)}
    groups.update({group: cohort[test] == group for group in COUNTS})
    print(json.dumps({"fold": args.fold, "channels": args.channels, "direction": args.direction,
                      "seed": args.seed, "selected_epoch": epoch,
                      "metrics": {name: {group: metrics(y[test][mask], pred[mask])
                                         for group, mask in groups.items()}
                                  for name, pred in predictions.items()}}, indent=2))


if __name__ == "__main__":
    main()
