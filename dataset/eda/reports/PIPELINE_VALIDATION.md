# Pipeline and validation

- Source file audits established 213 MoCA/rest candidates. Signal QC reduced the main cohort to 210. All 210 cached EO recordings passed technical post-QC and produced 8,354 windows.
- Raw-to-MNE-to-cache checks replayed five recordings per cohort exactly. This supports the stored-value convention, without identifying an independent physical calibration for Iowa.
- Canonical 5-fold verification found no within-fold overlap and one outer-test assignment per person. All six cohort × MoCA strata occur in every partition; test mean MoCA ranged from 24.48 to 25.05. Re-execution reproduced the split files byte-for-byte.
- Published ZIP artifacts were not uploaded. The three local packages were extracted and checked for data/split alignment, signal checksums, loader access in Fold 1, and linkage in Folds 2–5.
- Existing Medley CBraMod YAML uses 19 channels. Its raw loader adds channels and interpolates when needed. Legacy Fusion validation expects 3,800 features after temporal patch mean and flatten. The separate portable package loader honors the validated channel order without padding or interpolation. Width with the tested pooling is 4,000 / 3,400 / 1,400. The package interface has not been wired into the legacy training runtime; retain the established training paths until that integration and checkpoint validation are done.
