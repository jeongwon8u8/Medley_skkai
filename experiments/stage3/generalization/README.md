# Patient-level MoCA generalization and validation

Evaluation 05 • 2026-12-22 • base 834dae6e51bdd31386be1a66ee05c98adf07c974.
The initial audit ran at f345cd4. Phase 5 added the locked fixed_group candidate.
No changes to Stage 4, splits, encoder weights or feature caches. All patient data, predictions,
plots and checkpoints stay outside Git. Use only a trusted team snapshot on a private machine.

## Start with locked patient predictions

Run from the repository root in the environment below. The reference CSV has one row per
patient with subject_uid, cohort, target, fold (for OOF), and one or more numeric prediction
columns. A candidate CSV must cover exactly the same patients, labels, cohorts and folds
in any order, with distinct model column names. Average windows within patients upstream.
Average seed predictions before evaluation. Never include covariates in these score tables.

~~~bash
D=experiments/stage3/generalization
P="$(realpath ../private)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src"
python "$D/patient_metrics.py" "$P/reference.csv" "$P/new_comparison" --add "$P/candidate.csv"
python "$D/plots.py" "$P/candidate.csv" "$P/new_plots"
~~~

Outputs include scores.csv, bands.csv and paired.csv. Signed bias = prediction minus truth.
R² and correlations are blank when undefined. The last two plot lines around the mean difference
are descriptive limits of agreement (mean ± 1.96 sample SD). No clipping to the score range.
Use different output directories for new runs. Keep the original frozen predictions for future comparisons.

## Restore inputs for this study

Tested with Python 3.12.16, torch 2.6.0+cpu, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0,
scikit-learn 1.8.0, matplotlib 3.10.8, pytest 9.2.0 and threadpoolctl 3.6.0.
Use an isolated environment. Get the approved Medley_210_LEAD_Concat_20261212.zip and
BrainLat source archives from the study custodian. Extract the former directly under
$P/input, retaining MANIFEST.json, raw and results. Place the latter ZIP(s) in $P/brain for EEG integrity checks.
Use a full clone with all team branch objects available. The following setup is for an empty private
input directory after extracting the snapshot. Use existing verified files if already present.

~~~bash
umask 077
set -eC
git show f068350a3349397c7a262660e179362a11f3492c:src/codl/clinical/encoder_comparison/encoders.py > "$P/encoders.py"
git show b8aa8b75c3a15dc0a3c5aec5ba4093740c30e711:src/codl/fusion/paired.py > "$P/paired.py"
for f in test_subjects.csv source_files.csv; do
  git show "796703cc586adab3e56b4387467c99cfb8a1beac:dataset/brainlat_moca14/$f" > "$P/$f"
done
curl -fsSL https://raw.githubusercontent.com/OpenNeuroDatasets/ds007526/1.0.2/participants.tsv > "$P/ds007526.tsv"
curl -fsSL https://raw.githubusercontent.com/OpenNeuroDatasets/ds004584/1.0.0/participants.tsv > "$P/ds004584.tsv"
python "$P/input/verify_snapshot.py"
~~~

The study loader checks the snapshot manifest, all listed file digests, clinical ZIP, motor
source versions, patient membership and ordered channels. Imported research code is version-pinned.
The original clinical.py is used only for its training helpers. Do not run its machine-specific main.
Use the archive contents exactly as issued, including line endings.

## Reproduce the evaluation

~~~bash
python "$D/replay.py" "$P" "$P/replay"
python "$D/brainlat.py" "$P" "$P/brainlat_audit.csv"
# Reuse an existing complete locked directory for subsequent analyses.
python "$D/fit.py" "$P" "$P/locked" 4
python "$D/suite.py" "$P" "$P/final"
python "$D/candidate.py" "$P" "$P/candidate" 4
python "$D/directions.py" "$P" "$P/directions"
python "$D/legacy.py" "$P" "$P/legacy"
python "$D/diagnose.py" "$P" "$P/drift"
for t in OOF PD_to_Iowa Iowa_to_PD BrainLat; do
  python "$D/plots.py" "$P/final/${t}_private.csv" "$P/plots/$t"
done
for t in OOF PD_to_Iowa Iowa_to_PD; do
  python "$D/plots.py" "$P/candidate/${t}_private.csv" "$P/plots/candidate_$t"
done
python -m pytest -q "$D/test_generalization.py"
PYTHONPATH="$PYTHONPATH:$P/input/results/unified_fusion_210" python -m pytest -q tests "$D/test_generalization.py"
~~~

Do not run Python with -O. The integer argument controls the worker count. Lower it for low-memory hosts.
Only run fit.py for missing predictions. The snapshot supplies the two frozen LEAD montages,
clinical OOF tokens, the seven 10-seed fusion ensemble tables, Concat checkpoints and the
residual ablation. It omits EEG-only MLP predictions. The CPU loop calls the original EEGOnlyMLP
with its original optimizer, minibatches, normalization, clipping and early stopping. The
residual network calls the original fit function. No EEG encoder training occurs.

## Protocol and output map

- replay checks 50 clinical and 100 Concat outer checkpoints, inner membership, saved Ridge
  coefficients and archived predictions. Inner clinical checkpoints are absent. Clinical inputs
  are age, sex and motor score, with the original missingness indicator. Neither CTT nor MoCA-derived
  inputs are used. The age/sex-only external Ridge and source-mean control use five training partitions.
- fit preserves the original folds. Internal train/validation/test sizes are 134/34/42.
  For transfer, intersect train and validation with the source cohort only (71/17 or 63/17).
  Source test patients in that fold remain unused. Mask all other labels with NaN.
  The target cohort receives five independent-of-target predictions per patient from overlapping
  training sets. Average them before scoring. The matched sensitivity uses only the corresponding
  original test fold for each target patient. Compare these estimands separately.
- For each source, standardize age and motor using training observations only. Missing motor gets
  standardized zero plus an indicator. Apply the same source units to target raw scores as an
  exploratory transport assumption. Never estimate target mean or variance. Motor scales are not
  externally harmonized. Transfer estimates are conditional on the chosen preprocessing and on
  prior cohort exposure during representation learning and model development.
- Four-way clinical cross-fitting uses seed 7 and inner 80/20 early stopping. Refit each inner
  model without its held-out patients. The source outer refit uses the median selected epoch
  across those four inner splits. This differs from the historical five-way epoch selection for
  the cached pooled outer model. Neural seeds are 7 through 97 in steps of 10. First-three
  screening outputs are retained for EEG and Concat. The clinical tokenizer requires ten hidden
  vectors throughout. Model and alpha selection use only validation MAE. Ridge uses 13 alphas
  from 0.1 to 100000. Residual target on train is y minus cross-fitted clinical anchor.
- suite produces scores, bands, paired contrasts, fold diagnostics and selection traces.
  EEG-only means the EEG MLP. ridge means the clinical MLP anchor plus flattened EEG Ridge.
  dual is the Phase 4 comparator. Screen and ablation columns are descriptive. The primary
  comparison block has 55 internal pairs, 42 across transfer directions and a separate
  matched family. OOF cohort subsets use a separate joint family. The BrainLat contrast stands alone.
- candidate adds Phase 5 fixed_group versus the same Ridge and shared-penalty fixed model.
  It calls the locked fit_fixed_group procedure on training and validation only and verifies
  both montages against the repository's aggregate results. Transfer is a source-only refit,
  never the pooled inference bundle. A new cohort cannot be scored with an unverified motor scaler.
  The code loads saved source anchors when present and checks them against the locked clinical
  predictions. For earlier runs with only target predictions it reconstructs them.
  Its separate family has 21 internal pairs and 42 across directions.
- directions uses the pinned paired.py without modifications. A = EEG Ridge plus clinical
  correction, B = clinical Ridge plus EEG correction, C = A with soft channel weights.
  Replay of the 208 complete cases is separate from the 210-patient analysis. Missing standardized
  motor is zero in the paired implementation. Seeds are fold numbers 1–5 as in that protocol.
  The pd_eeg and iowa fields name the training cohort. To reproduce legacy macro-fold scores,
  average the five MAEs in direction_folds.csv. All other summary metrics pool patients.
- legacy checks the nine original age/sex models with their original one-seed budget and a
  training-mean centering control. diagnose reconstructs the Iowa anchor, verifies the Ridge
  predictions with an SVD solver and measures the effect of limiting each test feature to the
  source training range. Both are post hoc diagnostics, never candidate selection.
- Bootstrap draws resample patients within cohort 10,000 times (seed 7). For paired MAE, use
  the same indices and two-sided paired sign randomization (100,000 draws, plus-one correction,
  exact through 16 patients), followed by Holm adjustment. Delta is model minus reference.
  Marginal 95% intervals do not include refitting or selection uncertainty. Use holm_family
  when available. Do not infer significance from interval overlap or from seed counts.
- BrainLat bundle validation checks SET/FDT digests, shapes, coordinates and exact name overlap.
  Name overlap is not montage equivalence. LEAD pretraining includes BrainLat. The held-out
  BrainLat results here are only for the age/sex model. Do not call LEAD results independent.

Key source documents are the [Phase 5 handoff](../../stage4/novel_fusion/PHASE5_HANDOFF.md),
[LEAD paper](https://arxiv.org/pdf/2502.01678), [CBraMod paper](https://arxiv.org/html/2412.07236v1)
and [S-CEReBrO model card](https://huggingface.co/PulpBio/S-CEReBrO).

The candidate_sensitivity.csv file is post hoc. It applies per-coordinate source training
minima and maxima to target EEG features before the frozen main and interaction terms.
The candidate, penalties and score range are unchanged. Do not promote this diagnostic
using target performance. The 7-channel clinical-first Ridge stress test is kept separately.
