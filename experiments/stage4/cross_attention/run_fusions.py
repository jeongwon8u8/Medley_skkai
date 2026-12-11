"""Fit each predeclared fusion model on fixed folds and report locked OOF results."""

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn

from codl.fusion.cross_attention import AgeSexTokenizer
from codl.fusion.multimodal import METHODS, build_fusion, predict_with_details
from run_fold import load_study, metrics, read_table, scale

ROOT = Path(__file__).resolve().parents[3]
WEIGHTS = torch.linspace(0, 1, 21)


def save_json(path, value):
    with path.open("x") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def ranks(x):
    order = np.argsort(x, kind="stable")
    _, starts, counts = np.unique(x[order], return_index=True, return_counts=True)
    result = np.empty(len(x), dtype=float)
    result[order] = np.repeat(starts + (counts - 1) / 2, counts)
    return result


def correlation(a, b):
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def scores(y, prediction):
    return {**metrics(y, prediction), "pearson": correlation(y, prediction),
            "spearman": correlation(ranks(y), ranks(prediction))}


def inputs(study, fold, channels, device):
    all_eeg, clinical, target, folds, cohort = study
    train, val, test = folds[fold]
    eeg = scale(all_eeg[channels].astype(np.float64), train)
    clinical = clinical.copy()
    clinical[:, :1] = scale(clinical[:, :1], train)
    tensors = tuple(torch.as_tensor(x, dtype=torch.float32, device=device)
                    for x in (eeg, clinical, target))
    return tensors, (train, val, test), target, cohort


def make_model(method, config, device):
    width = config["width"]
    return build_fusion(method, config["channels"], AgeSexTokenizer(width), width,
                        width=width, rank=config["rank"]).to(device)


def predict(model, x, rows, method, *, calibrate=False, y=None):
    if method == "prediction_weighted" and calibrate:
        _, parts = predict_with_details(model, x[0][rows], x[1][rows])
        left, right = parts["eeg_prediction"][:, None], parts["clinical_prediction"][:, None]
        weights = WEIGHTS.to(left.device)
        losses = (left * weights + right * (1 - weights) - y[rows, None]).abs().mean(0)
        model.eeg_weight.copy_(weights[losses.argmin()])
    pred, details = predict_with_details(model, x[0][rows], x[1][rows])
    return pred, details


def train_candidate(method, config, x, train, val, target, folder):
    torch.manual_seed(config["seed"])
    model = make_model(method, config, x[0].device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    y = x[2]
    best, selected, state = float("inf"), 0, None
    history = []
    # Training and validation optimize the same MoCA-unit objective across candidates.
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        order = np.random.default_rng(config["seed"] + epoch).permutation(train)
        for start in range(0, len(order), config["batch_size"]):
            batch = order[start:start + config["batch_size"]]
            optimizer.zero_grad()
            if method.startswith("prediction_"):
                _, parts = predict_with_details(model, x[0][batch], x[1][batch])
                loss = (nn.functional.mse_loss(parts["eeg_prediction"], y[batch])
                        + nn.functional.mse_loss(parts["clinical_prediction"], y[batch])) / 2
            else:
                loss = nn.functional.mse_loss(model(x[0][batch], x[1][batch]), y[batch])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            pred, _ = predict(model, x, val, method, calibrate=True, y=y)
            mae = float((pred - y[val]).abs().mean())
        if not np.isfinite(mae):
            raise RuntimeError("Non-finite validation MAE")
        history.append({"epoch": epoch, "validation_mae": mae})
        if mae < best:
            best, selected = mae, epoch
            state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch - selected >= config["patience"]:
            break
    model.load_state_dict(state)
    with torch.no_grad():
        pred, details = predict(model, x, val, method)
    result = {"method": method, "selected_epoch": selected,
              "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "validation": scores(target[val], pred.cpu().numpy()), "history": history}
    if method.startswith("prediction_"):
        result["eeg_weight"] = float(model.eeg_weight)
        result["validation_components"] = {
            key: scores(target[val], value.cpu().numpy()) for key, value in details.items()
        }
    torch.save({"config": config, "method": method, "state_dict": state}, folder / "checkpoint.pt")
    if "gate" in details:
        np.savez_compressed(folder / "validation_gate.npz", gate=details["gate"].cpu().numpy(),
                            cohort_order_rows=val)
    save_json(folder / "validation.json", result)
    return result


def signature(paths):
    result = {}
    for key, path in paths.items():
        files = [path] if path.is_file() else [
            path / name for name in ("clinical/clinical_features.csv", "labels/targets.csv",
                                     "splits/fold_assignments.csv")
        ]
        if path.is_dir() and not files[0].exists():
            files = [path / "Clinical_Dataset" / file.relative_to(path) for file in files]
        result[key] = [hashlib.sha256(file.read_bytes()).hexdigest() for file in files]
    return result


def evaluate_checkpoint(study, fold, checkpoint, device):
    config, method = checkpoint["config"], checkpoint["method"]
    x, (_, _, test), _, _ = inputs(study, fold, config["channels"], device)
    model = make_model(method, config, device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        tensor, details = predict(model, x, test, method)
    prediction = tensor.cpu().numpy()
    if prediction.shape != (len(test),) or not np.isfinite(prediction).all():
        raise RuntimeError("Invalid outer test predictions")
    return test, prediction, details


def assemble_oof(partitions, size):
    """Restore canonical UID order and reject missing or repeated test patients."""
    result = np.empty(size, dtype=float)
    assigned = np.zeros(size, dtype=bool)
    for rows, predicted in partitions:
        rows, predicted = np.asarray(rows), np.asarray(predicted)
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or predicted.shape != rows.shape
                or (rows < 0).any() or (rows >= size).any()
                or len(np.unique(rows)) != len(rows) or assigned[rows].any()
                or not np.isfinite(predicted).all()):
            raise ValueError("Invalid or overlapping fold predictions")
        result[rows] = predicted
        assigned[rows] = True
    if not assigned.all():
        raise ValueError("OOF predictions do not cover every patient")
    return result


def compare_oof(study, clinical_source, out, plan, manifest, device):
    from oof_stats import summarize

    _, _, target, folds, cohort = study
    if sorted(plan["folds"]) != sorted(folds):
        raise ValueError("Model comparison requires all five fixed folds")
    if (plan["git_commit"] != manifest["git_commit"]
            or plan["source_sha256"] != manifest["source_sha256"]
            or any(plan[k] != manifest[k] for k in ("candidates", "budget", "folds"))):
        raise ValueError("Validation plan and lock do not match")
    candidates = plan["candidates"]
    # Check every predeclared checkpoint before consuming the one-time test phase.
    expected = manifest["checkpoint_sha256"]
    for candidate in candidates:
        for fold in folds:
            relative = f"fold{fold}/{candidate['channels']}ch/{candidate['method']}/checkpoint.pt"
            if hashlib.sha256((out / relative).read_bytes()).hexdigest() != expected.get(relative):
                raise ValueError(f"Checkpoint differs from locked validation artifact: {relative}")
    uids = sorted(row["subject_uid"] for row in
                  read_table(clinical_source, "clinical/clinical_features.csv"))
    fold_by_row = np.zeros(len(uids), dtype=int)
    for fold, (_, _, rows) in folds.items():
        fold_by_row[rows] = fold

    results = out / "model_oof_test"
    results.mkdir(mode=0o700)
    predictions = {}
    for candidate in candidates:
        channels, method = candidate["channels"], candidate["method"]
        model_id = f"{channels}ch_{method}"
        pieces = []
        for fold in sorted(folds):
            path = out / f"fold{fold}/{channels}ch/{method}/checkpoint.pt"
            checkpoint = torch.load(path, weights_only=True, map_location="cpu")
            if (checkpoint["method"] != method or checkpoint["config"] !=
                    {**plan["budget"], "channels": channels, "fold": fold,
                     "clinical_encoder": plan["clinical_encoder"]}):
                raise ValueError(f"Checkpoint differs from frozen validation plan: {path}")
            rows, pred, details = evaluate_checkpoint(study, fold, checkpoint, device)
            pieces.append((rows, pred))
            if "gate" in details:
                np.savez_compressed(results / f"{model_id}_fold{fold}_gate.npz",
                                    gate=details["gate"].cpu().numpy(), cohort_order_rows=rows)
        prediction = assemble_oof(pieces, len(target))
        predictions.setdefault(channels, {})[method] = prediction
        with (results / f"{model_id}.csv").open("x", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("subject_uid", "cohort", "fold", "moca", "prediction", "absolute_error"))
            writer.writerows(zip(uids, cohort, fold_by_row, target, prediction,
                                 np.abs(target - prediction)))
    report = {f"{channels}ch": summarize(target, cohort, models)
              for channels, models in predictions.items()}
    save_json(results / "report.json", {"protocol": "predeclared_model_comparison",
                                        "bootstrap_draws": 10000, "bootstrap_seed": 7,
                                        "holm_family": "all model pairs within each channel and cohort group",
                                        "channels": report})
    print(json.dumps({"model_channel_configurations": len(candidates), "subjects": len(target),
                      "report": str(results / "report.json")}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("validate", "compare-oof"))
    for key in ("clinical", "cache7", "cache20", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--channels", nargs="+", type=int, choices=(7, 20), default=[7, 20])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if (args.width < 4 or args.width % 4 or not 1 <= args.rank <= 8
            or min(args.epochs, args.patience) < 1):
        parser.error("Use a positive width divisible by 4, rank 1–8, and positive budgets")
    if any(len(v) != len(set(v)) for v in (args.channels, args.methods)):
        parser.error("Duplicate channels or methods")
    out = args.out.resolve()
    if out.is_relative_to(ROOT):
        parser.error("Keep all artifacts outside the repository")
    sources = {key: getattr(args, key) for key in ("clinical", "cache7", "cache20")}
    study = load_study(args.clinical, args.cache7, args.cache20)
    hashes = signature(sources)
    manifest = out / "validation_lock.json"
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if args.phase == "validate":
        out.mkdir(parents=True, exist_ok=False)
        checkpoint_hashes = {}
        folds = sorted(study[3])
        candidates = [{"method": method, "channels": channels} for channels in args.channels
                      for method in args.methods]
        budget = {"width": args.width, "rank": args.rank, "epochs": args.epochs,
                  "patience": args.patience, "seed": args.seed, "batch_size": 16, "lr": 1e-3}
        save_json(out / "plan.json", {"candidates": candidates, "folds": folds,
                                     "budget": budget, "clinical_encoder": "age_sex",
                                     "source_sha256": hashes, "git_commit": revision})
        for fold in folds:
            for channels in args.channels:
                x, (train, val, _), target, _ = inputs(study, fold, channels, args.device)
                config = {**budget, "channels": channels, "fold": fold, "clinical_encoder": "age_sex"}
                for method in args.methods:
                    relative = f"fold{fold}/{channels}ch/{method}"
                    folder = out / relative
                    folder.mkdir(parents=True)
                    result = train_candidate(method, config, x, train, val, target, folder)
                    checkpoint_path = f"{relative}/checkpoint.pt"
                    checkpoint_hashes[checkpoint_path] = hashlib.sha256(
                        (out / checkpoint_path).read_bytes()
                    ).hexdigest()
                    entry = {"path": relative, "method": method, "channels": channels,
                             "validation_mae": result["validation"]["mae"],
                             "trainable_parameters": result["trainable_parameters"]}
                    print(json.dumps({"fold": fold, **entry}), flush=True)
        save_json(manifest, {"source_sha256": hashes, "git_commit": revision,
                             "candidates": candidates, "budget": budget, "folds": folds,
                             "checkpoint_sha256": checkpoint_hashes})
    else:
        selected = json.loads(manifest.read_text())
        if hashes != selected["source_sha256"]:
            parser.error("Inputs differ from validation lock")
        if revision != selected["git_commit"]:
            parser.error("Git commit differs from validation lock")
        compare_oof(study, args.clinical, out, json.loads((out / "plan.json").read_text()),
                    selected, args.device)


if __name__ == "__main__":
    main()
