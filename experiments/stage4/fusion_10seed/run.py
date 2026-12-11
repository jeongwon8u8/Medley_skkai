"""Extend the seven locked residual models with five additional fusion seeds."""
import argparse
import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "concat_residual_variants"))
import train as variants
from codl.fusion.residual_fusion import ResidualFusion
from codl.fusion.variants.concat_residual import ConcatVariant, METHODS
from evaluation_state import atomic_directory, experiment_lock, save_json, sha256
from oof_stats import bootstrap_mean, holm, wilcoxon
from run_fusions import scores

OUT = variants.OUT.parent / "fusion_10seed_v1"
OLD = variants.OLD
MODES = ("concat_residual", "bidirectional_residual", *METHODS)
OLD_SEEDS = variants.SEEDS
NEW_SEEDS = (57, 67, 77, 87, 97)
SEEDS = OLD_SEEDS + NEW_SEEDS
CHANNELS = (7, 20)
FAMILIES = {
    "ensemble_size": "10 minus 5 seeds, seven models per channel and cohort",
    "architecture": "six challengers minus Concat Residual per channel and cohort",
    "clinical": "seven fusion models minus Clinical-only per channel and cohort",
    "channels": "7ch minus 20ch, seven models per cohort",
}


def read(path):
    return json.loads(path.read_text())


def key(ch, fold, method, seed):
    return f"{ch}ch/fold{fold}/{method}/seed{seed}"


def factory(ch, method):
    if method in METHODS:
        return ConcatVariant(ch, method)
    return ResidualFusion(ch, method == "bidirectional_residual")


def parent(method):
    return variants.OUT if method in METHODS else OLD


def old_inventory():
    history = {
        OLD: read(OLD / "validation/lock.json"),
        variants.OUT: read(variants.OUT / "validation/lock.json"),
    }
    provenance = variants.plan()
    assert provenance == history[variants.OUT]["plan"]
    original = history[OLD]
    assert provenance["original_provenance"] == original["provenance"]
    items = {}
    for ch in CHANNELS:
        for fold in range(1, 6):
            for method in MODES:
                previous = parent(method)
                for seed in OLD_SEEDS:
                    unit = key(ch, fold, method, seed)
                    folder = previous / "validation" / unit
                    integrity = read(folder / "integrity.json")
                    if previous == OLD:
                        integrity = {"checkpoint.pt": integrity["checkpoint"], "validation.json": integrity["log"]}
                    digest = integrity["checkpoint.pt"]
                    locked = history[previous]
                    checks = locked["checkpoints"] if previous == variants.OUT else locked.get("files", locked.get("checkpoints"))
                    assert digest == checks[unit + "/checkpoint.pt"], unit
                    assert all(sha256(folder / name) == valid for name, valid in integrity.items()), unit
                    val = read(folder / "validation.json")
                    items[unit] = dict(path=str(folder), hashes=integrity, validation_mae=val["validation_mae"],
                                       best_epoch=val["best_epoch"], params=val["params"])
    assert len(items) == 350
    return items, provenance


def references(ch):
    def get(p):
        with (p / f"oof/{ch}ch_predictions.csv").open() as f:
            return list(csv.DictReader(f))
    a, b = get(OLD), get(variants.OUT)
    identity = lambda rows: [(r["subject_uid"], r["cohort"], int(r["fold"]), float(r["target"])) for r in rows]
    assert identity(a) == identity(b)
    uid, cohort, fold, y = map(np.asarray, zip(*identity(a)))
    assert len(uid) == len(set(uid)) == 210
    assert dict(zip(*np.unique(cohort, return_counts=True))) == {"pd_eeg": 110, "iowa": 100}
    assert np.array_equal(np.bincount(fold), [0, 42, 42, 42, 42, 42])
    predictions = {m: np.array([float(r[m]) for r in (b if m in METHODS else a)]) for m in MODES}
    clinical = np.array([float(r["clinical_only"]) for r in a])
    np.testing.assert_allclose(clinical, [float(r["clinical_only"]) for r in b], atol=0, rtol=0)
    return uid, cohort, fold, y, predictions, clinical


def infer(ch, method, path, inputs, rows, scale):
    e, h, y, clinical = inputs
    record = torch.load(path, weights_only=True, map_location="cpu")
    assert record["scale"] == scale, path
    net = factory(ch, method).cuda().eval()
    net.load_state_dict(record["state"], strict=True)
    with torch.inference_mode():
        residual = net(e[rows], h[rows])
        out = clinical[rows] if record["fallback"] else clinical[rows] + scale * residual
    assert out.shape == (len(rows),) and torch.isfinite(out).all(), path
    return out.cpu().numpy()


def check_fold(ch, fold, ref):
    x, conf, split, uid, cohort, scale, *_ = variants.load_fold(ch, fold, "cuda")
    assert tuple(map(len, split)) == (134, 34, 42)
    np.testing.assert_array_equal(uid, ref[0])
    np.testing.assert_array_equal(cohort, ref[1])
    np.testing.assert_array_equal(x[2].cpu(), ref[3])
    np.testing.assert_array_equal(np.sort(split[2]), np.flatnonzero(ref[2] == fold))
    np.testing.assert_allclose(x[3][split[2]].cpu(), ref[5][split[2]], atol=1e-6, rtol=1e-6)
    return x, conf, split, scale


def collect(ch, seed_list, choose, ref):
    predictions = {m: np.full((210, len(seed_list)), np.nan) for m in MODES}
    for fold in range(1, 6):
        x, conf, split, scale = check_fold(ch, fold, ref)
        rows = split[2]
        for m in MODES:
            for col, seed in enumerate(seed_list):
                path = choose(key(ch, fold, m, seed))
                predictions[m][rows, col] = infer(ch, m, path, variants.inputs(x, conf, m), rows, scale)
    assert all(np.isfinite(p).all() for p in predictions.values())
    return predictions


def sha_plan():
    files = [Path(__file__).resolve()]
    files += [parent / f"oof/{ch}ch_predictions.csv" for parent in (OLD, variants.OUT) for ch in CHANNELS]
    return {str(p): sha256(p) for p in sorted(files)}


def fit(ch, fold, method, seed, loaded):
    assert seed in NEW_SEEDS
    x, conf, split, scale = loaded
    unit = key(ch, fold, method, seed)
    path = OUT / "validation" / unit
    if not path.exists():
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        original = variants.original.ResidualFusion
        variants.original.ResidualFusion = lambda channels, attention: factory(channels, method)
        try:
            with atomic_directory(path) as stage:
                result = variants.original.fit(variants.inputs(x, conf, method), split, ch, method, seed, scale, stage)
                restored = infer(ch, method, stage / "checkpoint.pt", variants.inputs(x, conf, method), split[1], scale)
                np.testing.assert_allclose(np.abs(restored-x[2][split[1]].cpu().numpy()).mean(),
                                           result["validation_mae"], rtol=1e-6)
                save_json(stage / "integrity.json", {n:sha256(stage / n)
                          for n in ("checkpoint.pt", "validation.json")})
            print("completed", unit, result["best_epoch"], result["validation_mae"], flush=True)
        finally:
            variants.original.ResidualFusion = original
    return validated(path)


def validated(path):
    hashes = read(path / "integrity.json")
    assert set(hashes) == {"checkpoint.pt", "validation.json"}
    for name, digest in hashes.items():
        assert sha256(path / name) == digest, path
    return hashes


def initialize():
    assert subprocess.check_output(["git","branch","--show-current"], text=True).strip() == "feat/fusion-cross-attention"
    OUT.mkdir(exist_ok=True, mode=0o700)
    items, provenance = old_inventory()
    identity = dict(existing=items, provenance=provenance, source=sha_plan(), families=FAMILIES,
                    head=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                    status=subprocess.check_output(["git","status","--short"], text=True),
                    old_seeds=list(OLD_SEEDS), new_seeds=list(NEW_SEEDS), channels=list(CHANNELS),
                    optimizer="AdamW", lr=0.0003, weight_decay=0.001, batch_size=16,
                    max_epochs=100, patience=12, gradient_clip=1, loss="SmoothL1")
    path = OUT / "manifest.json"
    if path.exists():
        current = read(path)
        assert {k:v for k,v in current.items() if k not in ("status","reproduced_5seed_hashes")} == {k:v for k,v in identity.items() if k!="status"}
        return current
    return identity


def preflight(manifest):
    proof = OUT / "reproduced_5seed"
    if not proof.exists():
        proof_data = {}
        with atomic_directory(proof) as stage:
            for ch in CHANNELS:
                ref = references(ch)
                pred = collect(ch, OLD_SEEDS, lambda k:Path(manifest["existing"][k]["path"]) / "checkpoint.pt", ref)
                for m, values in pred.items():
                    mean = values.mean(1)
                    np.testing.assert_allclose(mean, ref[4][m], atol=5e-6, rtol=1e-7, err_msg=f"{ch} {m}")
                    proof_data[f"{ch}ch/{m}"] = dict(mae=float(np.abs(mean-ref[3]).mean()),
                                                        max_diff=float(np.abs(mean-ref[4][m]).max()))
                np.savez_compressed(stage / f"{ch}ch.npz", uid=ref[0], fold=ref[2], **pred)
            save_json(stage / "metrics.json", proof_data)
    print("Reproduced 14 existing OOF means and loaded 350 original checkpoints", flush=True)
    pilot = key(7,1,"concat_residual",57)
    fit(7,1,"concat_residual",57,check_fold(7,1,references(7)))
    x, conf, split, scale = check_fold(7,1,references(7))
    trial = infer(7,"concat_residual",OUT/"validation"/pilot/"checkpoint.pt",x,split[2],scale)
    assert trial.shape == (42,)
    print("7ch Concat Residual fold 1 seed 57 train / checkpoint / test path verified", flush=True)
    if not (OUT / "manifest.json").exists():
        manifest["reproduced_5seed_hashes"] = {p.name:sha256(p) for p in proof.iterdir()}
        save_json(OUT / "manifest.json", manifest)


def train_channel(ch):
    manifest=read(OUT/"manifest.json")
    assert manifest["source"] == sha_plan()
    with experiment_lock(OUT/f"worker{ch}"):
        ref=references(ch)
        for fold in range(1, 6):
            loaded=check_fold(ch,fold,ref)
            for method in MODES:
                for seed in NEW_SEEDS:
                    fit(ch,fold,method,seed,loaded)


def main():
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument("mode", choices=("preflight","train","evaluate"))
    parser.add_argument("--channel", type=int, choices=CHANNELS)
    args=parser.parse_args()
    if args.mode=="preflight":
        identity=initialize()
        with experiment_lock(OUT):
            preflight(identity)
    elif args.mode=="train":
        if args.channel is None:
            parser.error("--channel is required for train")
        (OUT/f"worker{args.channel}").mkdir(exist_ok=True)
        train_channel(args.channel)
    else:
        from report import evaluate
        with experiment_lock(OUT):
            evaluate()


if __name__=="__main__":
    main()
