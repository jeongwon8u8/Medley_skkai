"""Fit each predeclared fusion model on fixed folds and report locked OOF results."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn

from codl.fusion.cross_attention import AgeSexTokenizer
from codl.fusion.multimodal import METHODS, build_fusion, predict_with_details
from evaluation_state import (artifact_hashes, atomic_directory, code_identity, experiment_lock,
                              load_json, require_match, save_json, sha256)
from run_fold import load_study, metrics, read_table, scale

ROOT = Path(__file__).resolve().parents[3]
WEIGHTS = torch.linspace(0, 1, 21)


BUDGET = {"width": 32, "rank": 4, "epochs": 30, "patience": 5,
          "seed": 7, "batch_size": 16, "lr": 1e-3}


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
    # Prediction-level heads learn independently; other models optimize fused MSE.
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
    checkpoint = {"config": config, "method": method, "state_dict": state}
    if method.startswith("prediction_"):
        checkpoint["eeg_weight"] = result["eeg_weight"]
    torch.save(checkpoint, folder / "checkpoint.pt")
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
        result[key] = [sha256(file) for file in files]
    return result


def evaluate_checkpoint(study, fold, checkpoint, device):
    config, method = checkpoint["config"], checkpoint["method"]
    x, (_, _, test), _, _ = inputs(study, fold, config["channels"], device)
    model = make_model(method, config, device)
    model.load_state_dict(checkpoint["state_dict"])
    if method.startswith("prediction_"):
        require_match(float(model.eeg_weight), checkpoint["eeg_weight"], "Checkpoint EEG weight")
        if method == "prediction_mean":
            require_match(float(model.eeg_weight), 0.5, "Fixed mean EEG weight")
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


def expected_units(plan):
    for fold in plan["folds"]:
        for candidate in plan["candidates"]:
            channels, method = candidate["channels"], candidate["method"]
            config = {**plan["budget"], "channels": channels, "fold": fold,
                      "clinical_encoder": plan["clinical_encoder"]}
            yield Path(f"fold{fold}/{channels}ch/{method}"), method, config


def verify_identity(saved, identity, input_hashes):
    require_match(saved["git_commit"], identity["git_commit"], "Git commit")
    require_match(saved["code_sha256"], identity["code_sha256"], "Source SHA-256")
    require_match(saved["source_sha256"], input_hashes, "Input SHA-256")


def verify_unit(folder, expected):
    complete = load_json(folder / "complete.json")
    require_match(complete["unit"], expected, f"Unit identity at {folder}")
    require_match(artifact_hashes(folder, exclude=("complete.json",)), complete["files"],
                  f"Artifact SHA-256 at {folder}")
    return complete["files"]


def validate_run(study, out, plan, device, *, resume=False):
    plan_path = out / "plan.json"
    lock_path = out / "validation_lock.json"
    if plan_path.exists():
        if not resume:
            raise FileExistsError("Validation already started; use --resume")
        require_match(plan, load_json(plan_path), "Validation plan")
    elif lock_path.exists() or any(out.glob("fold*")):
        raise ValueError("Existing validation artifacts have no plan")
    else:
        save_json(plan_path, plan)

    units = list(expected_units(plan))
    # Verify all existing work before resuming any training.
    hashes = {}
    for relative, method, config in units:
        folder = out / relative
        if folder.exists():
            hashes[str(relative / "checkpoint.pt")] = verify_unit(
                folder, {"method": method, "config": config}
            )["checkpoint.pt"]
    if lock_path.exists():
        require_match(load_json(lock_path), {**plan, "checkpoint_sha256": hashes},
                      "Completed validation lock")
        if len(hashes) != len(units):
            raise ValueError("Validation lock is incomplete")
        return

    for relative, method, config in units:
        key = str(relative / "checkpoint.pt")
        if key in hashes:
            continue
        x, (train, val, _), target, _ = inputs(
            study, config["fold"], config["channels"], device
        )
        with atomic_directory(out / relative) as stage:
            result = train_candidate(method, config, x, train, val, target, stage)
            files = artifact_hashes(stage)
            save_json(stage / "complete.json", {"unit": {"method": method, "config": config},
                                                 "files": files})
        hashes[key] = files["checkpoint.pt"]
        print(json.dumps({"path": str(relative), "validation_mae": result["validation"]["mae"],
                          "trainable_parameters": result["trainable_parameters"]}), flush=True)
    save_json(lock_path, {**plan, "checkpoint_sha256": hashes})


def locked_checkpoints(out, plan, manifest):
    require_match({k: manifest[k] for k in plan}, plan, "Validation lock")
    expected = manifest["checkpoint_sha256"]
    paths = {str(relative / "checkpoint.pt") for relative, _, _ in expected_units(plan)}
    require_match(set(expected), paths, "Locked checkpoint coverage")
    for key in sorted(paths):
        require_match(sha256(out / key), expected[key], f"Checkpoint SHA-256 at {key}")
    return expected


def compare_oof(study, clinical_source, out, plan, manifest, device, *, resume=False):
    from oof_stats import summarize

    _, _, target, folds, cohort = study
    if sorted(plan["folds"]) != sorted(folds):
        raise ValueError("Model comparison requires all five fixed folds")
    expected = locked_checkpoints(out, plan, manifest)
    results = out / "model_oof_test"
    journal = out / ".oof_progress"
    if results.exists():
        raise FileExistsError("Outer test results are already finalized")
    if journal.exists() and not resume:
        raise FileExistsError("Outer test already started; use --resume")
    journal.mkdir(mode=0o700, exist_ok=True)
    journal_lock = journal / "validation_snapshot.json"
    if journal_lock.exists():
        require_match(load_json(journal_lock), manifest, "OOF progress validation lock")
    elif any(journal.glob("fold*")):
        raise ValueError("Existing OOF work has no validation lock snapshot")
    else:
        save_json(journal_lock, manifest)
    units = list(expected_units(plan))

    # Reject corrupt prior results before evaluating any unfinished fold.
    completed = {}
    for relative, _, config in units:
        folder = journal / relative
        if folder.exists():
            key = str(relative / "checkpoint.pt")
            verify_unit(folder, {"checkpoint_sha256": expected[key], "config": config})
            with np.load(folder / "predictions.npz", allow_pickle=False) as data:
                rows, pred = data["rows"], data["prediction"]
            require_match(rows.tolist(), folds[config["fold"]][2].tolist(), f"Test rows at {relative}")
            if pred.shape != rows.shape or not np.isfinite(pred).all():
                raise ValueError(f"Invalid resumed predictions at {relative}")
            completed[relative] = (rows, pred)

    for relative, method, config in units:
        if relative in completed:
            continue
        key = str(relative / "checkpoint.pt")
        require_match(sha256(out / key), expected[key], f"Checkpoint SHA-256 at {key}")
        checkpoint = torch.load(out / key, weights_only=True, map_location="cpu")
        require_match(checkpoint["method"], method, f"Model at {key}")
        require_match(checkpoint["config"], config, f"Configuration at {key}")
        fold = config["fold"]
        rows, pred, details = evaluate_checkpoint(study, fold, checkpoint, device)
        require_match(rows.tolist(), folds[fold][2].tolist(), f"Test rows at {relative}")
        with atomic_directory(journal / relative) as stage:
            np.savez_compressed(stage / "predictions.npz", rows=rows, prediction=pred)
            if "gate" in details:
                np.savez_compressed(stage / "gate.npz", gate=details["gate"].cpu().numpy(),
                                    cohort_order_rows=rows)
            save_json(stage / "complete.json",
                      {"unit": {"checkpoint_sha256": expected[key], "config": config},
                       "files": artifact_hashes(stage)})
        completed[relative] = (rows, pred)

    uids = sorted(row["subject_uid"] for row in
                  read_table(clinical_source, "clinical/clinical_features.csv"))
    fold_by_row = np.zeros(len(uids), dtype=int)
    for fold, (_, _, rows) in folds.items():
        fold_by_row[rows] = fold

    predictions = {}
    with atomic_directory(results) as stage:
        for candidate in plan["candidates"]:
            channels, method = candidate["channels"], candidate["method"]
            model_id = f"{channels}ch_{method}"
            paths = [Path(f"fold{fold}/{channels}ch/{method}") for fold in sorted(folds)]
            prediction = assemble_oof((completed[path] for path in paths), len(target))
            predictions.setdefault(channels, {})[method] = prediction
            for path in paths:
                gate = journal / path / "gate.npz"
                if gate.exists():
                    shutil.copyfile(gate, stage / f"{model_id}_{path.parts[0]}_gate.npz")
            with (stage / f"{model_id}.csv").open("x", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(("subject_uid", "cohort", "fold", "moca", "prediction", "absolute_error"))
                writer.writerows(zip(uids, cohort, fold_by_row, target, prediction,
                                     np.abs(target - prediction)))
        report = {f"{channels}ch": summarize(target, cohort, models)
                  for channels, models in predictions.items()}
        save_json(stage / "report.json", {"protocol": "predeclared_model_comparison",
                                          "bootstrap_draws": 10000, "bootstrap_seed": 7,
                                          "holm_family": "all model pairs within each channel and cohort group",
                                          "channels": report})
    print(json.dumps({"model_channel_configurations": len(plan["candidates"]),
                      "subjects": len(target), "report": str(results / "report.json")},
                     ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("validate", "compare-oof"))
    for key in ("clinical", "cache7", "cache20", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(ROOT):
        parser.error("Keep all artifacts outside the repository")
    identity = code_identity(ROOT)
    sources = {key: getattr(args, key) for key in ("clinical", "cache7", "cache20")}
    hashes = signature(sources)
    if args.phase == "validate":
        out.mkdir(mode=0o700, parents=True, exist_ok=args.resume)
    with experiment_lock(out):
        if args.phase == "compare-oof":
            plan = load_json(out / "plan.json")
            manifest = load_json(out / "validation_lock.json")
            verify_identity(plan, identity, hashes)
            verify_identity(manifest, identity, hashes)
            require_match(plan["device"], args.device, "Execution device")
            locked_checkpoints(out, plan, manifest)
        study = load_study(args.clinical, args.cache7, args.cache20)
        require_match(signature(sources), hashes, "Input SHA-256 after loading")
        require_match(code_identity(ROOT), identity, "Git and source identity after loading")
        current_plan = {
            "candidates": [{"method": method, "channels": channels}
                           for channels in (7, 20) for method in METHODS],
            "folds": sorted(study[3]), "budget": BUDGET, "clinical_encoder": "age_sex",
            "source_sha256": hashes, "device": args.device, **identity,
        }
        if args.phase == "validate":
            validate_run(study, out, current_plan, args.device, resume=args.resume)
        else:
            require_match(plan, current_plan, "Fixed evaluation protocol")
            compare_oof(study, args.clinical, out, plan, manifest, args.device,
                        resume=args.resume)


if __name__ == "__main__":
    main()
