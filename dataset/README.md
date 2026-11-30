# PD MoCA dataset pipeline

The analysis cohort contains 210 PD participants, 110 from PD-EEG and 100 from Iowa. Only QC-passed eyes-open rest is used. The main experiment uses COMMON_20, with COMMON_17 and LEAPD_7 obtained by selecting channels from the same preprocessed windows. Clinical inputs are age in years and sex (F/M). The separate regression target is MoCA total.

All models share the same private canonical subject-level folds. Each fold has 134 train, 34 validation and 42 outer-test subjects. The PD-EEG contribution is 71/17/22 and Iowa is 63/17/20. Stratification uses cohort and MoCA bins <22, 22–25, and ≥26. The outer seed is 42 and the inner seed is 42 + one-based fold ID.

## Use an approved private package

Extract the relevant archive outside the repository and pass its extracted root. The EEG archive contains EEG and MoCA (621.30 MB), the Clinical archive contains age/sex and MoCA (17.68 kB), and the Multimodal archive combines them (621.31 MB). Each distribution contains the same split. The approved private team store is the intended distribution channel. A team link is not yet available.

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path("dataset/scripts").resolve()))
from package_loader import SubjectDataset

dataset = SubjectDataset(Path("private_package_root"), fold_id=1,
                         split="train", channel_config="common_20")
sample = dataset[0]
```

## Channel selection (hyperparameter)

`channel_config` accepts a named set from `config/channel_config.json` (`common_20`, `common_17`, `leapd_7`, or a new list added there), a list such as `['P8','CP1','O2']`, or a `+`-joined string such as `'P8+CP1+O2'`. Names are case-insensitive and the given order is kept. Only the 20 stored channels can be chosen; Cz, Pz and PO7 are not in this release. The returned EEG is `[W, len(channels), 5, 200]` and `dataset.channels` gives the order.

```python
SubjectDataset(root, 1, "train", channel_config="leapd_7")
SubjectDataset(root, 1, "train", channel_config="P8+CP1+CP2+P6+O2+P4+F4+Fz")
```

Choose the root of the EEG, Clinical or Multimodal archive for the corresponding modality. Set channel_config to common_17 or leapd_7 for either EEG-bearing package. EEG is [W,C,5,200], clinical is an age/sex dictionary, and target is a scalar. Subject keys and cohort are linkage or evaluation metadata. In Colab or RunPod, extract to an authorized local storage root and pass that root. The loader was verified on Windows; hosted environments have not been executed. Use NumPy for EEG. The Clinical loader works without NumPy or EEG.

## Reproduce in private workspaces

Use Python 3.12 with NumPy, SciPy, MNE, scikit-learn and Matplotlib. Package access needs only NumPy for EEG. Set PD_RAW_ROOT to the parent containing pinned ds007526 and ds004584 releases, PD_EDA_OUTPUT to a writable EDA root with tables/, and PD_DATASET_ROOT to a separate writable work root holding config/, manifests/, clinical/, labels/, reports/ and splits/ as needed by the pipeline. Initialize config/ in the private root using the configs here. Historical QC and acceptance decisions belong in the private work root. Avoid overwriting an approved manifest or split when reproducing.

1. Run final_main_eda.py for the final two-cohort audit, then build_subject_manifest.py and validate_manifest.py.
2. The applied policy is preprocessing_config_step3_3.json. run_full_preprocessing.py and validate_preprocessed_dataset.py operate on the private manifests. Stage the approved Step 3-3 reports/inputs for finalize_subject_manifest.py. This release is a portable code snapshot for audit and reuse; bootstrap of an entirely empty root and end-to-end raw reproduction were not exercised in this integration.
3. generate_cv_splits.py reproduces canonical allocation from the final manifest; validate_cv_splits.py checks saved JSON/CSV and deterministic rerun. Existing approved folds should be consumed directly by trainers.
4. build_dataset_packages.py and validate_dataset_packages.py produce and exercise local archives. The validated package directory remains outside Git.

Use fold-specific Train only for data-fitted preprocessing or model fitting, Validation for selection and early stopping, and Test for final evaluation. Do not use another fold's fine-tuned encoder or embeddings. Original training entry points remain separate from this dataset interface; consult the compatibility notes before integration.

[Dataset card](DATASET_CARD.md) · [Sources](DATASET_SOURCES.md) · [EDA and selection](eda/reports/DATASET_EDA.md) · [Pipeline and validation](eda/reports/PIPELINE_VALIDATION.md)
