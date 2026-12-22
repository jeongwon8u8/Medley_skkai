# Phase 4 · prespecified Dual8 ablations

Parent f602792. No encoder work. Use inputs.prepare on each frozen montage,
clinical 10-seed anchor b, same membership and motor preprocessing. Training responses
r=y-b use the original four-way out-of-fold b. Split 134 train / 34 validation / 42
test by subject in each of five folds. Fit transforms on training rows. No clinical
feature importance or subgroup inference. This is a repeated exploratory analysis.

## Before scoring

Use the same raw 896 or 2560 standardized main coordinates X. Center columns and
fit an intercept. With P the eight unit-SD training EEG PCs, Z has columns P_i C_j
for standardized clinical C=(age, sex, motor). Minimize

    ||r - d - Xw - Zu||² + a||w||² + Σ_j t_j||u_j||² + g||w - w0||².

w0 is archived Ridge. Record signed per-subject components, w, w−w0 and u privately.
Report coefficient cosine, relative norm drift, OOF main change and conditional
smoother trace, not nominal parameter count alone. Trace counts the intercept,
including dependence of the prior w0 on training r. Selection cost is excluded.

Use archived Ridge and replay phase 2 combined (13 existing alphas × scale .5/1,
t=a/scale²), phase 3 dual (3×3 inherited grid) and fixed (archived main, 3 t).
Same raw grids for both montages, no test-based rescaling. Validate prior scores
only after decision lock. All remaining comparisons are 7ch except group.

1. Ablate interaction columns only. Compare all nonempty clinical subsets at
   the all-variable fold penalties, plus Ridge. No per-subset tuning. These
   controlled paths are not measures of clinical importance.
2. Twenty fixed seeds. Shuffle complete C triples without fixed points within cohort
   and split. Training shuffle changes train only, inference shuffle changes
   validation and test separately without refitting. Preserve b and X. Use Dual8
   penalties for paired perturbations. Additionally retune train shuffle on the
   same nine grid entries to check sensitivity to the original tuning advantage.
   Compare train-standardized iid Gaussian 8d scores × C (noise) and standardized
   Gaussian random projection of X to 8d × C (EEG information). Report mean and
   SD of seed MAEs, not the error of averaged predictions. Match main-only
   effective df to the selected Dual8 trace by solving the monotone ridge equation.
   Also choose main-only a on the three main grid values, compare archived Ridge.
3. Freeze the main path, or set g=a at the selected Dual8 penalties to pull
   coefficients toward w0. Also fit interaction-only at shared selected t.
   The prior is a quadratic reparameterization, not a new regression family.
4. For each single-lane ablation, multiply only that penalty by 1/3,1,3.
   Group uses four preordered profiles (equal first and three cyclic permutations
   of 1/3,1,3); no Cartesian search. Split-wise validation MAE, first minimum.
   Keep the selected global a,t fixed. Report equal choices as aliases.
5. Compare PCA, random projection, one PC per electrode plus PC2 on the
   training electrode with the largest second singular value, and a clinical
   low-rank basis from SVD of X'C (up to three shared axes, crossed with C).
   A linear bilinear head on these axes is the same product model. No duplicate
   experiment. Keep alpha and t fixed, do not interpret unequal ranks as matched df.
6. Compare corresponding 7 and 20 channel controls including group. Absolute
   penalties retained to reproduce phase 3, feature count changes Gram scale.

Primary 7ch policy selects among ridge, dual, fixed, toward and group by fold-local
validation MAE. Flag a candidate only for further exploration when mean validation
gain over Ridge reaches 0.02 and it wins at least four folds. No post hoc swaps.
Lock all decisions before OOF scoring. Use paired patient bootstrap (10000 draws)
on fixed predictions and seed-mean subject errors for stochastic controls. No
formal permutation p-value, no retraining or multiplicity correction. Smoke fold 1
then full. Only aggregate tables and code may enter Git.
