# Phase 2 protocol · 7-channel MoCA regression

Base d32911a. Keep the original 210 subjects, train/validation/test 134/34/42, cached LEAD,
fixed ten-seed clinical anchor b and cross-fitted training targets r=y−b. Use inputs.prepare,
pilot.restore and results.summarize. No test label enters fitting or selection.
The pilot found PCA-128 nearly tied full Ridge, pooling worse, full linear removal worse,
and MLP removal inconclusive. Keep 896 coordinates in every primary combined head.

## Hypotheses and controls

Write X for train-standardized EEG, C for standardized age, sex and motor, Z for the first
eight train EEG PC scores standardized to unit variance. Fit an unpenalized intercept.
Unless specified, minimize ||r−Dβ−a||² + α||β||². Predict b+a+Dβ.
Count regression parameters including a separately from fitted transforms. Report effective
degrees of freedom conditional on transforms and weights, not tuning or anchor complexity.

1. Selective removal. Predict X from C by OLS. Compare X−λ_g ĈX globally, by electrode,
   or by groups of latent indices pooled across channels. Global λ in {.25,.5,.75}.
   For grouped removal multiply λ by clipped positive out-of-block explained variance
   relative to the best group (four deterministic train blocks, no MoCA). Freeze gates
   then refit mapping on train. A zero gate reuses Ridge. Tests whether predictable blocks
   can be attenuated without deleting all shared signal. This extends the comparison in
   [confound regression](https://www.sciencedirect.com/science/article/pii/S1053811918319463).
   Feature groups are statistical, without anatomical interpretation.
2. Additive control is the existing anchor plus Ridge. Fit interaction alone Z⊗C (24 slopes)
   and jointly [X,s Z⊗C]. Centering is not an identifiable pure effect decomposition under
   dependence, see [functional ANOVA](https://proceedings.mlr.press/v108/lengerich20a.html).
3. Conditional Ridge. β(c)=β₀+V₈ B h(c), V scaled PC directions. Use four centered Gaussian
   similarities to train-only farthest-point prototypes, bandwidth median train distance.
   Only 32 extra slopes. Linear h is exactly model 2, not an extra discovery.
   [Varying coefficients](https://doi.org/10.1111/j.2517-6161.1993.tb01939.x).
4. Matched differences. Add γ n/(2|P|) Σ((yᵢ−yⱼ)−(bᵢ−bⱼ)−(Xᵢ−Xⱼ)β)²
   over undirected three-nearest clinical train pairs. Equivalent to a sample Laplacian
   metric, not additional independent patients. Compare pointwise Ridge. Inspired by
   [difference regression](https://doi.org/10.1002/ail2.78).
5. Compare n times equal-cohort mean MSE and n times maximum cohort MSE with Ridge.
   Solve the two-group minimax by maximizing the concave weighted minimum over [0,1].
   No cohort target at inference. Track worst MAE separately, since training uses MSE.
   [Group DRO](https://arxiv.org/abs/1911.08731).
6. Add αγ Σ_adjacent ||β_i−β_j||² over a prespecified approximate scalp graph.
   Compare with ordinary Ridge. This is a spatial prior adapted from
   [GraphNet](https://nilearn.github.io/dev/decoding/space_net.html), sensitive to topology.
7. Conditional expansion only. Align shared electrodes by name. Split X7 and matched X20
   into mean and half-difference, retain remaining 13 channels separately. Compare common
   only, common + contrast, common + contrast + extras and both raw montages. This is an
   invertible block penalty comparison, not identifiable biological sources or
   [JIVE](https://arxiv.org/abs/1102.4110). Check exact duplicates before interpretation.

## Locked evaluation

Use pilot logspace alpha 0.1 through 100000 (13 values), additional block scales .5 and 1,
pair and graph strengths .25 and 1. Rank each variant by fold validation MAE, breaking
ties by grid order. Select the smallest validation error including original Ridge first,
clinical, Concat and all primary variants. EEG-only is a diagnostic. Report this fold-local
policy and fixed variants separately. Save validation decisions before test scoring.
No tuning on pooled OOF. Reuse seed 7/17/27 checkpoints and deterministic fits across
seeds. No independent variance claim. Bootstrap paired patients 10000 times.
A new family must beat original Ridge by at least 0.02 validation MAE on average and
win against it in at least four folds to justify exploratory extension. Do not transfer
pooled decisions back into primary predictions. Ten seeds only matter for stochastic
comparators. Keep the clinical ensemble fixed. No added compute purchase.
Smoke first fold/seed, then all folds. Budget a few minutes on local CPU for small
134-row dual systems after archive verification. New files only under fusion, this
experiment and its tests. No shared contract changes. Test limits, pair loss, graph
penalty, cohort minimax, held-out isolation and montage alignment before evaluation.
