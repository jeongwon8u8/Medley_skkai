"""Read the pinned 210-patient snapshot. Never run its machine-specific main()."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

S4 = Path(__file__).resolve().parents[2] / "stage4"
sys.path[:0] = [
    str(S4.parents[1] / "src"),
    str(S4 / "novel_fusion"),
    str(S4 / "cross_attention"),
]
import inputs
from inputs import digest, require
from run_fold import index_subjects, load_study, read_table

standardize = inputs.standardize
SEEDS = tuple(range(7, 98, 10))


def study(data):
    data = Path(data).resolve()
    snapshot = data / "input"
    results = snapshot / "results"
    unif = results / "unified_fusion_210"
    lead = unif / "lead_features"
    require(
        digest(snapshot / "MANIFEST.json")
        == "d29594de49a21179dd37d406bc5cfa87b5affe0da300a0cadb36290f1a17e5c4",
        "Wrong study snapshot",
    )
    hashes = json.loads((snapshot / "MANIFEST.json").read_text())["sha256"]
    for name, h in hashes.items():
        require(digest(snapshot / name) == h, "Snapshot changed: " + name)
    clinical = snapshot / "raw/Clinical_Dataset.zip"
    spec = json.loads((unif / "clinical_feature_manifest.json").read_text())
    require(digest(clinical) == spec["clinical_zip_sha256"], "clinical archive")
    arrays, x, y, folds, g = load_study(
        clinical,
        lead / "lead_leapd_7/features_all.npz",
        lead / "lead_common_20/features_all.npz",
    )
    uid = np.array(
        sorted(index_subjects(read_table(clinical, "clinical/clinical_features.csv")))
    )
    motor = np.full(len(uid), np.nan)
    for group, ds in [("pd_eeg", "ds007526"), ("iowa", "ds004584")]:
        path = data / (ds + ".tsv")
        require(digest(path) == spec["raw_motor_sha256"][group], "Wrong motor file")
        col = spec["source_motor_columns"][group]
        s = pd.read_csv(
            path, sep="\t", usecols=["participant_id", col], index_col="participant_id"
        )[col]
        require(s.index.is_unique, "Duplicate motor key")
        motor[g == group] = s.loc[
            [k.removeprefix(group + "__") for k in uid[g == group]]
        ]
    require(
        np.isnan(motor).sum() == 2 and np.isfinite(motor[g == "iowa"]).all(),
        "Missing motor",
    )
    return results, uid, arrays, np.column_stack([x, motor]), y, folds, g


def modules(data):
    # Reuse snapshot fit_mlp, pinned encoder and Stage 4 model definitions.
    path = Path(data).resolve()
    unif = path / "input/results/unified_fusion_210"
    require(
        digest(unif / "clinical.py")
        == "0cf03bec115015bc8e75ee2e41ca769c7fd0b8484ec8e729944386582fdfba99",
        "clinical version",
    )
    require(
        digest(path / "encoders.py")
        == "88182f9d7fe28a6a2f080e40b49a0c73cd6b2b30e88642f39be6689ec4724642",
        "encoder version",
    )
    sys.path[:0] = [
        str(path),
        str(unif),
        str(S4 / "single_vs_multimodal"),
        str(S4 / "eeg_incremental_ablation"),
    ]
    import clinical
    import eeg_only
    import encoders
    import evaluate_ablation

    return encoders.ClinicalEncoder, clinical, eeg_only, evaluate_ablation
