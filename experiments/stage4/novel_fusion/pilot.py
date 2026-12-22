"""7ch pilot: verify existing coefficients and checkpoints before any new fitting."""
import argparse
import csv
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from codl.fusion.residual_fusion import ResidualFusion
from inputs import digest, prepare, require
from results import save, scores, summarize, table
from run import HERE, ROOT, run_fold


def restore(root, data, fold, seed, y):
    folder = root / "clinical_anchored_v1/validation/7ch" / f"fold{fold}"
    other = root / "eeg_incremental_ablation_v1/evaluation"
    x = data["eeg"].astype(np.float32)
    z = x.reshape(len(x), -1).astype(float)
    base = data["base"]
    val = data["split"][1]
    models = {}
    for name, path, key in [
        ("eeg_ridge", folder / "eeg_only/ridge.npz", "weight"),
        ("original_ridge", other / f"7ch_ridge_fold{fold}.npz", "coef"),
    ]:
        with np.load(path, allow_pickle=False) as ck:
            pred = z @ ck[key].reshape(-1) + float(ck["bias"].item())
            if name == "original_ridge":
                pred += base
            models[name] = pred, dict(parameters=z.shape[1]+1, alpha=float(ck["alpha"].item()),
                                      source=digest(path), validation_mae=float(abs(y[val]-pred[val]).mean()))
    path = folder / "concat_residual" / f"seed{seed}"
    ckpt = path / "checkpoint.pt"
    integrity = json.loads((path / "integrity.json").read_text())
    require(digest(ckpt) == integrity["checkpoint"], "Concat checkpoint hash")
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    require(np.isclose(state["scale"], data["scale"], atol=1e-6, rtol=1e-6), "Scale mismatch")
    net = ResidualFusion(7, False).eval()
    net.load_state_dict(state["state"])
    with torch.no_grad():
        delta = net(torch.from_numpy(x), torch.as_tensor(data["h"], dtype=torch.float32)).numpy()
    p = base if state["fallback"] else base + state["scale"] * delta
    mae = float(abs(y[val]-p[val]).mean())
    info = json.loads((path / "validation.json").read_text())
    require(abs(mae-info["validation_mae"]) < 1e-4, "Concat validation drift")
    models["concat_residual"] = p, dict(parameters=sum(v.numel() for v in net.parameters()),
                                       source=digest(ckpt), fallback=bool(state["fallback"]),
                                       validation_mae=mae)
    return models


def check_references(args, study):
    uid, groups, y, _, folds, _ = study
    source = args.private / "eeg_incremental_ablation_v1/evaluation/7ch_oof.csv"
    with source.open() as f:
        rows = list(csv.DictReader(f))
    require([r["subject_uid"] for r in rows] == list(uid), "Ablation UID mismatch")
    require([r["cohort"] for r in rows] == list(groups), "Ablation cohort mismatch")
    require(np.allclose([float(r["target"]) for r in rows], y), "Ablation target mismatch")
    old = args.private / "clinical_anchored_v1/oof/7ch_predictions.csv"
    with old.open() as f:
        reference = list(csv.DictReader(f))
    require([r["subject_uid"] for r in reference] == list(uid), "Clinical UID mismatch")
    combined = {k:np.empty(len(uid)) for k in ("clinical", "eeg_ridge","original_ridge","concat_5seed")}
    for fold, data in folds.items():
        tr, _, te = data["split"]
        require(all(int(rows[i]["fold"]) == fold for i in te), "OOF test membership")
        require(np.max(abs(data["eeg"][tr].mean(0))) < 1e-5, "EEG mean")
        require(data["eeg"].shape == (210, 7, 128), "EEG dimensions")
        restored = [restore(args.private, data, fold, s, y) for s in (7,17,27,37,47)]
        combined["clinical"][te] = data["base"][te]
        for name in ("original_ridge","eeg_ridge"):
            combined[name][te] = restored[0][name][0][te]
        combined["concat_5seed"][te] = np.mean([r["concat_residual"][0][te] for r in restored], 0)
    for name, data, key in [("clinical", rows, "clinical_only"),
                            ("eeg_ridge", reference, "eeg_only"),
                            ("original_ridge", rows, "eeg_residual_ridge"),
                            ("concat_5seed", reference, "concat_residual")]:
        require(np.allclose(combined[name], [float(r[key]) for r in data],
                            atol=1e-4, rtol=1e-6), name + " OOF mismatch")
    return {name:scores(y,p,groups) for name,p in combined.items()}


def one(payload):
    args, cfg, study, fold, seed = payload
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    uid, groups, y, raw, folds, _ = study
    records, issues, checks = [], [], []
    data = folds[fold]
    args.restored = restore(args.private, data, fold, seed, y)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_fold(args, cfg, data, fold, seed, uid, groups, y, raw, records, issues, checks)
    issues.extend(dict(fold=fold,seed=seed,status="warning",reason=str(w.message)) for w in caught)
    dest = args.out / f"fold{fold}" / f"seed{seed}"
    save(dest / "issues.json",issues)
    save(dest / "probes.json",checks)
    require(not any(i["status"]=="failed" for i in issues), "Check " + str(dest))
    require(len(records)==30 and len(checks)==4, "Incomplete pilot cell")
    report = {r[0]:scores(y[r[3]],r[4],groups[r[3]]) for r in records}
    save(dest / "test_metrics.json", report)
    print(f"verified fold {fold} seed {seed}", flush=True)
    return records, issues, checks


def main():
    parser = argparse.ArgumentParser()
    for name in ["private","clinical","motor","out"]:
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=[1,2,3,4], default=2)
    parser.add_argument("--smoke-only",action="store_true")
    args = parser.parse_args()
    args.winners, args.channels, args.device = {}, 7, "cpu"
    require(not args.out.resolve().is_relative_to(ROOT), "Private output required")
    os.umask(0o077)
    args.out.mkdir(parents=True,exist_ok=False,mode=0o700)
    torch.set_num_threads(1)
    start = perf_counter()
    cfg = json.loads((HERE/"config.json").read_text())
    require(cfg["pilot"]==[7,17,27], "Seed mismatch")
    study = prepare(args)
    uid, groups, y, _, folds, hashes = study
    save(args.out/"manifest.json",dict(config=cfg,channels=7,seeds=cfg["pilot"],hashes=hashes,
         engine="cpu",torch_version=torch.__version__,numpy_version=np.__version__,
         code={p.name:digest(p) for p in [*HERE.glob("*.py"),ROOT/"src/codl/fusion/novel.py"]},
         workers=args.workers,smoke_only=args.smoke_only))
    baseline = check_references(args,study)
    save(args.out/"baselines.json",baseline)
    print("Verified clinical and 5-seed concat OOF, Ridge and fixed splits",flush=True)
    tasks = [(args,cfg,study,k,s) for k in sorted(folds) for s in cfg["pilot"]]
    tic = perf_counter()
    completed = [one(tasks[0])]
    print("Smoke seconds:", perf_counter()-tic, flush=True)
    if args.smoke_only:
        return
    if args.workers == 1:
        completed.extend(map(one,tasks[1:]))
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            completed.extend(pool.map(one,tasks[1:]))
    records,issues,checks = [sum(items,[]) for items in zip(*completed)]
    save(args.out/"issues.json",issues)
    save(args.out/"probes.json",checks)
    probe_summary = []
    for method in cfg["representations"]:
        for feature, metric in [("age","mae"),("age","r2"),("motor","mae"),
                                ("motor","r2"),("sex","auc")]:
            values = [row["metrics"][feature][metric] for row in checks
                      if row["representation"]==method and row["metrics"][feature]
                      and row["metrics"][feature][metric] is not None]
            if values:
                probe_summary.append(dict(method=method,feature=feature,metric=metric,
                    n_cells=len(values),mean=np.mean(values),sd=np.std(values)))
    table(args.out/"probe_summary.csv",probe_summary)
    summarize(args.out, records,uid,y,groups,cfg,cfg["pilot"])
    diagnostics = []
    for name in sorted({r[0] for r in records}):
        subset = [r for r in records if r[0]==name]
        d = np.concatenate([r[4]-r[5] for r in subset])
        diagnostics.append(dict(model=name,fit_seconds=sum(r[6]["fit_seconds"] for r in subset),
            active_fraction=float((abs(d)>1e-6).mean()),mean_abs_adjustment=float(abs(d).mean()),
            fallback_count=sum(int(r[6].get("fallback",False)) for r in subset),
            shared_transform_seconds=sum(r[6].get("shared_transform_seconds",0.) for r in subset),
            shared_pca_seconds=sum(r[6].get("shared_pca_seconds",0.) for r in subset)))
    table(args.out/"diagnostics.csv",diagnostics)
    save(args.out/"complete.json",dict(seconds=perf_counter()-start, cells=len(completed)))


if __name__ == "__main__":
    main()
