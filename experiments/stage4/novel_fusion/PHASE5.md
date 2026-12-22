# Final development protocol · frozen before phase 5 fitting

Base f345cd4, 210 development subjects. The previous OOF estimates motivated this
protocol. They are not prospective evidence. Do not change selection on seeing test
scores. Do not train LEAD or the ten clinical networks. Use inputs.prepare and
verified archive coefficients. Same 134/34/42 split, training cross-fitted anchor b.
Use validation MAE within each fold, stable first minimum in listed grid order.
Deterministic fitting only. Save choices before calculating test metrics.

## Equations and scope

X is train-standardized frozen EEG, d=896/2560. P is the leading eight unit-SD
training PC scores, C has three training-standardized clinical columns after the
original motor handling. Z is row-wise P ⊗ C, centered on train, r=y−b. Use

    min ||r − intercept − Xw − Zu||² + a||w||² + g||w−w₀||² + t Σ m_j||u_j||².

w₀ is the montage Ridge using the archived validation choice a₀ on 13 log-spaced
values 0.1 to 100000. For fixed main keep w₀ unchanged and fit only u against
remaining train errors. The correction-stage intercept is the mean train residual.
No clinical variable selection. All grids in phase5.json.

## Experiment 1 · dual-path scale ablation

Reuse the 3×3 raw (a,t) grid for each Dual8 setting except relative. Training
centered Gram matrices K=XXᵀ, J=ZZᵀ. Compare five rules per montage.

1. absolute = original grid.
2. dimension = multiply a by d/896. Interaction dimension remains 24.
3. gram = multiply each penalty by its block Frobenius norm relative to the
   corresponding 7ch training block. Trace would duplicate dimension after scaling.
4. relative = a₀ × {1/3,1,3}, original t. No 7ch dependency.
5. matched = start at dimension scaling, multiply both penalties by a common
   positive root so 1 + tr(H) matches that grid cell's 7ch value, where
   L=K/a+J/t, H=L(I+L)⁻¹. Also transfer the 7ch winning cell unchanged by index
   to check the realized df lock. Independent validation choices may select
   different matched cells. The transfer is diagnostic only.

Reuse identical fits. No new 7ch variants for the normalized identities. Gram and
matched require corresponding 7ch training data, so these are diagnostic ablations.
Use shared a,t selected by absolute grid for controlled comparisons; separately
repeat the joint/anchored comparison at the relative-grid choice so adaptive
regularization is tested in combination, not chosen post hoc.

## Experiments 2 and 3

Dual g=0. Weak/moderate/strong g/a=0.25,1,4, holding a,t fixed. Fixed-limit uses
w₀ and that same t. The independently tuned fixed comparator chooses t from three
values. For group profiles hold the corresponding shared model's penalties fixed
and select one of the four ordered triplets, equal first. Compare joint, moderate
and fixed with groups. Auxiliary motor-only factor {1/3,1,3} applied to absolute
Dual8 only; discovered in phase 4, excluded from selection. Track w movement,
OOF main prediction drift, absolute interaction size, conditional df including
dependence on w₀, errors by cohort and paired patient bootstrap (10000 draws).
Decreased drift alone is not superiority. Group includes equal penalties, so
validation gains after extra search are optimistic.

## Experiment 4 · single development decision

Primary 7ch, 20ch as paired sensitivity. Compare the seven listed families plus
relative dual, moderate, group and moderate_group. Apply the same rule to both
montages. Candidates must improve mean validation MAE over montage Ridge by at
least 0.02 on 7ch, win ≥3 of 5 primary folds, and not worsen mean validation MAE
on 20ch. If none qualify, keep Ridge and freeze Fixed as the interaction comparator.
Otherwise minimize equal-montage mean validation MAE among eligible candidates.
Within 0.01 of the minimum prefer the simplest in this order: fixed, dual, moderate,
fixed_group, group, moderate_group. Prefer absolute to relative within a family.
These margins are operational, not clinical thresholds. Report sensitivity of
the decision to removing each validation fold without changing the final choice.
A pooled validation decision over reused folds is not an independent OOF policy.
No expansion, test-driven change, feature importance, or new external experiments.

## Handoff

Lock the chosen family, channel order, training-only transforms, residual target,
fixed hyperparameter grid, selection rule and scoring contract. Verify private
fold exports by reloading without training data. Store no subject rows or learned
weights in Git. Include an architecture draft, 1–5 historical inventory, ablation
tables and a report with limits and exact handoff instructions.
