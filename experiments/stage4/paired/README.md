# PD MoCA Fusion

This experiment compares EEG-first residual fusion (A), clinical-first residual fusion (B), and clinical-guided EEG channel weighting (C). It uses frozen LEAD and CBraMod embeddings with 7 and 20 channels and the fixed patient-level five folds from PR #4. EEG-only replay uses 210 participants. The paired experiment uses 208 participants with age, sex, and motor score. The LEAD ablation adds duration and LEDD separately and jointly.

## Reproduce on Windows

Start in the parent directory of the checkout, with the Fusion branch checked out in `repo`. The EEG baseline code comes from `dbaf109ed70fe4d1f26bdc972c60cd9a7ef6b5ff`. Obtain `compare.zip` and `Clinical_Dataset.zip` through the team’s approved channel and place the original files in a sibling directory named `private`. Run these commands on a fresh workspace. If the reference worktree and virtual environment are already set up, reuse them.

~~~powershell
git -C repo worktree add --detach ../clinical_ref 2fc961a1af8e03f9af5ced6b15ae128844601c84
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\repo\experiments\stage4\paired\requirements.txt
.\.venv\Scripts\python.exe .\repo\experiments\stage4\paired\workflow.py all
~~~

The verified CPU run used Python 3.12.6, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.17.0, and PyTorch 2.15.0+cpu. Setup downloads two versioned public OpenNeuro participant tables and checks their SHA-256 digests alongside the team archives. The workflow runs tests, prepares inputs, audits the cohort, replays the EEG baseline, runs the paired analysis and ablation, and exports the aggregate report.

See [RESULTS.md](RESULTS.md) for mean test MAE across folds. Run artifacts and patient-level predictions are written under `private/runs`. Keep `private` outside Git. The workflow preserves existing run directories, so use a fresh workspace for a complete rerun or invoke the next unfinished stage by name.
