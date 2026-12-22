# Phase 3 protocol, locked before fitting

Baseline commit 42e1a48. Keep inputs.prepare, pilot.restore, structured.products and
montage_blocks, novel.compress, results.summarize. The input split, 10-seed clinical
cross-fit and frozen LEAD do not change. Use one deterministic fit per setting and
average the three existing Concat predictions (7/17/27) before scoring. No seed SD
claim. E is train-standardized 896d, C train-standardized age/sex/motor after previous
imputation. Learn r = y − b from the 134 training patients, include an intercept.
Use 34 validation subjects, 42 test per fold. See phase3.json for finite grids.
Fit without test responses. Persist all decisions before scoring. Historical test
results motivated the questions, so this is exploratory.

Primary comparison: each fold chooses minimum validation MAE across Ridge first and
one prespecified representative per family, in config order for ties. Other variants
are descriptive ablations. Keep clinical, Concat, original and phase 2 combined as
fixed benchmarks. No post hoc winner transfer. Flag for independent replication only
if a representative improves validation over Ridge by ≥0.02 on average and in ≥4 folds.
Report all OOF estimates and paired patient bootstrap intervals conditional on fits.

1. Does a separate penalty rescue interactions? Minimize SSE + a||w||² + t||u||²
   on [E,Z], Z = standardized train PC scores ⊗ C. Compare ranks 4,8,16 independently,
   3×3 penalties per rank. At rank 8 also freeze restored Ridge and fit the remaining
   training residual on Z; no refitting the base. Report block predictions and trace
   contributions from K_j (I+Σ K_j)⁻¹, K_j=X_j X_j'/penalty. See
   [banded ridge](https://www.sciencedirect.com/science/article/pii/S1053811922008497).
   Phase 2 combined is replayed at its archived settings, not retuned.
2. Does clinical similarity change useful EEG neighborhoods? Center all Gram matrices
   against training rows, normalize training mean diagonal to one. Compare linear
   (same as original with rescaled alpha), RBF (median train distance), linear E
   plus linear C, E plus product E∘C, and all three. Share 20% mass evenly across
   secondary kernels. Average seven separately normalized channel RBFs. Also check
   normalized linear channel sum. These are fixed kernel mixtures, not learned MKL
   [review](https://www.jmlr.org/beta/papers/v12/gonen11a.html). Fit K(K+aI)⁻¹r.
3. Can adaptive penalties preserve all features? Estimate per-block mean squared
   training covariance with r, shrink halfway to uniform relative mass and clip to
   [0.5,2]. Use channel, eight latent groups, geometric combination and clinical
   modulation. Modulate each channel by clipped OLS-predicted RMS from C, normalized
   by mean train RMS. This is explicit input scaling, not independent evidence for
   causal relevance. Compare original/global and unweighted same-grid control.
4. Are supervised directions useful? Compare archived-style PCA128 and PCA4,
   four-component PLS on residuals, and three between-slice directions from quartiles
   of train r (unwhitened, inspired by [SIR](https://mistis.inrialpes.fr/docs/sir_li1991.pdf)).
   Clinical shared directions are left singular vectors of E'C, specific directions
   are residual slice directions after projection away from shared axes. Compare
   separate and pooled blocks plus original E with each supervised representation.
   Supervised directions and PLS never see validation outcomes. No independence claim.
5. Does montage context change shared electrodes? Reuse 7 and 20 Ridge, raw concat,
   aligned mean with 13 extras, mean alone, half difference alone if nonzero,
   mean + contrast + extras, and 50/50 or validation-weighted (.25,.5,.75) predictions.
   Quantify raw cosine, relative L2, exact match, linear CKA per shared electrode.
   Zero or duplicate contrasts are identified. A block reweighting is not a new source.
6. Compare fixed median-length RBF GP (unit signal and unit noise after training r
   standardization) and evidence-fitted Bayesian Ridge. GP posterior mean equals
   matched KRR [connection](https://www.cirm-math.fr/RepOrga/2536/Slides/MMS2020_MonotobuKanagawa.pdf).
   Test posterior reliability shrinkage using relative clinical ensemble spread versus
   EEG latent variance; a heuristic, not independent Gaussian errors. Calibrate fixed
   models only, using rank ceil((34+1)×coverage) of absolute standardized validation
   errors. Include a constant-width clinical control, a clinical spread control,
   raw Gaussian and calibrated intervals, mean width, coverage, and interval score.
   [Split calibration](https://stat.cmu.edu/~ryantibs/papers/conformal.pdf) relies on
   exchangeability. No conditional guarantee under cohort shifts or prior selection.

For uniform kernel comparisons use the same five normalized alpha values. Restored
controls retain their archived selection grid. PCA128 replays the pilot grid. All
method-specific results are secondary except the named policy. Fit transforms only
on training rows. Check algebraic identities, held-out invariance, then run a single
fold smoke test and the whole protocol. Do not change the grid after seeing scores.
Final independent test: reserve new patients from a later period or unseen center,
deduplicate, freeze preprocessing, candidate and code hashes, use a separate
calibration cohort, register paired MAE vs Ridge as single endpoint, estimate sample
size before enrollment, blind labels until predictions are signed, report both
cohorts, coverage and missingness without re-selection.
