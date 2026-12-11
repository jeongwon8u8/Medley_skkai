"""Select fusion candidates on validation, then evaluate one locked winner per fold."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from torch import nn

from codl.fusion.cross_attention import AgeSexTokenizer
from codl.fusion.multimodal import METHODS, build_fusion, predict_with_details
from run_fold import load_study, metrics, scale

ROOT = Path(__file__).resolve().parents[3]
LEGACY = {"residual_eeg_first": "A", "residual_clinical_first": "B",
          "clinical_guided": "C", "static_selection": "Static"}
LEGACY_COMMIT = "b8aa8b7"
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


def legacy_predictions(study, fold, config, rows):
    source = subprocess.check_output(
        ["git", "show", f"{LEGACY_COMMIT}:src/codl/fusion/paired.py"], cwd=ROOT, text=True
    )
    module = ModuleType("paired_reference")
    exec(compile(source, f"git:{LEGACY_COMMIT}:paired.py", "exec"), module.__dict__)
    eeg, clinical, target, folds, _ = study
    train, val, _ = folds[fold]
    channels = config["channels"]
    legacy_cfg = {"epochs": config["epochs"], "patience": config["patience"],
                  "batch_size": config["batch_size"], "head_lr": config["lr"],
                  "weight_decay": 0.01, "clip": 1.0}
    pred, info, _ = module.compare(eeg[channels].reshape(len(target), -1), clinical,
                                   target, train, val, rows, channels, config["seed"],
                                   legacy_cfg, np.logspace(-1, 5, 13))
    return pred, info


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("validate", "test"))
    for key in ("clinical", "cache7", "cache20", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=list(range(1, 6)))
    parser.add_argument("--channels", nargs="+", type=int, choices=(7, 20), default=[7, 20])
    parser.add_argument("--methods", nargs="+", choices=(*METHODS, *LEGACY), default=list(METHODS))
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
    if any(len(v) != len(set(v)) for v in (args.folds, args.channels, args.methods)):
        parser.error("Duplicate folds, channels or methods")
    out = args.out.resolve()
    if out.is_relative_to(ROOT):
        parser.error("Keep all artifacts outside the repository")
    sources = {key: getattr(args, key) for key in ("clinical", "cache7", "cache20")}
    study = load_study(args.clinical, args.cache7, args.cache20)
    hashes = signature(sources)
    manifest = out / "selection.json"
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if args.phase == "validate":
        out.mkdir(parents=True, exist_ok=False)
        winners = {}
        candidates = [{"method": method, "channels": channels} for channels in args.channels
                      for method in args.methods]
        budget = {"width": args.width, "rank": args.rank, "epochs": args.epochs,
                  "patience": args.patience, "seed": args.seed, "batch_size": 16, "lr": 1e-3}
        save_json(out / "plan.json", {"candidates": candidates, "folds": args.folds,
                                     "budget": budget, "clinical_encoder": "age_sex",
                                     "source_sha256": hashes, "git_commit": revision})
        for fold in args.folds:
            entries = []
            for channels in args.channels:
                x, (train, val, _), target, _ = inputs(study, fold, channels, args.device)
                config = {**budget, "channels": channels, "fold": fold, "clinical_encoder": "age_sex"}
                legacy = None
                for method in args.methods:
                    relative = f"fold{fold}/{channels}ch/{method}"
                    folder = out / relative
                    folder.mkdir(parents=True)
                    if method in LEGACY:
                        if legacy is None:
                            legacy = legacy_predictions(study, fold, config, val)
                        pred, info = legacy
                        result = {"method": method, "validation": scores(target[val], pred[LEGACY[method]]),
                                  "trainable_parameters": (9 * channels + 24
                                                           if method in ("clinical_guided", "static_selection") else None),
                                  "reference": LEGACY_COMMIT, "fit_info": info}
                        torch.save({"config": config, "method": method, "reference": LEGACY_COMMIT},
                                   folder / "checkpoint.pt")
                        save_json(folder / "validation.json", result)
                    else:
                        result = train_candidate(method, config, x, train, val, target, folder)
                    entry = {"path": relative, "method": method, "channels": channels,
                             "validation_mae": result["validation"]["mae"],
                             "trainable_parameters": result["trainable_parameters"]}
                    entries.append(entry)
                    print(json.dumps({"fold": fold, **entry}), flush=True)
            winners[str(fold)] = min(entries, key=lambda row: row["validation_mae"])
        save_json(manifest, {"source_sha256": hashes, "git_commit": revision, "winners": winners})
    else:
        selected = json.loads(manifest.read_text())
        if hashes != selected["source_sha256"]:
            parser.error("Inputs differ from validation selection")
        if revision != selected["git_commit"]:
            parser.error("Git commit differs from validation selection")
        # Reserve the directory before evaluating, so a completed run cannot be repeated accidentally.
        results = out / "outer_test"
        results.mkdir()
        for key, winner in selected["winners"].items():
            checkpoint = torch.load(out / winner["path"] / "checkpoint.pt",
                                    weights_only=True, map_location="cpu")
            config, method = checkpoint["config"], checkpoint["method"]
            fold = int(key)
            x, (_, _, test), target, cohort = inputs(study, fold, config["channels"], args.device)
            details = {}
            if method in LEGACY:
                prediction = legacy_predictions(study, fold, config, test)[0][LEGACY[method]]
            else:
                model = make_model(method, config, args.device)
                model.load_state_dict(checkpoint["state_dict"])
                model.eval()
                with torch.no_grad():
                    tensor, details = predict(model, x, test, method)
                prediction = tensor.cpu().numpy()
            if not np.isfinite(prediction).all():
                raise RuntimeError("Non-finite selected test predictions")
            groups = {"all": np.ones(len(test), dtype=bool),
                      "pd_eeg": cohort[test] == "pd_eeg", "iowa": cohort[test] == "iowa"}
            record = {**winner, "metrics": {name: scores(target[test][mask], prediction[mask])
                                           for name, mask in groups.items()}}
            if "gate" in details:
                np.savez_compressed(results / f"fold{fold}_gate.npz",
                                    gate=details["gate"].cpu().numpy(), cohort_order_rows=test)
            if method.startswith("prediction_"):
                record["components"] = {name: scores(target[test], value.cpu().numpy())
                                        for name, value in details.items()}
            save_json(results / f"fold{fold}.json", record)
            print(json.dumps({"fold": fold, **record}), flush=True)


if __name__ == "__main__":
    main()
