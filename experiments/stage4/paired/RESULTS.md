# PD MoCA Fusion

PR #4 · 5-fold mean test MAE · lower is better. Frozen features.

A = EEG-first residual, B = clinical-first residual, C = A with clinical channel weighting. Static uses shared weights. Common = age, sex, motor. Additional features use training-mean imputation for missing values.

Replay uses 210 subjects. Main and extra use 208 subjects (PD-EEG 108, Iowa 100). Cohort columns use the same pooled model. These analyses are exploratory.

## replay

| Encoder | Input | Model | All | PD-EEG | Iowa |
|---|---|---|---:|---:|---:|
| cbramod_common_20 | common | EEG | 2.7732 | 2.5214 | 3.0502 |
| cbramod_common_20 | common | Mean | 2.7720 | 2.5924 | 2.9696 |
| cbramod_leapd_7 | common | EEG | 2.7305 | 2.5233 | 2.9584 |
| cbramod_leapd_7 | common | Mean | 2.7720 | 2.5924 | 2.9696 |
| lead_common_20 | common | EEG | 2.5914 | 2.2929 | 2.9197 |
| lead_common_20 | common | Mean | 2.7720 | 2.5924 | 2.9696 |
| lead_leapd_7 | common | EEG | 2.5409 | 2.3229 | 2.7806 |
| lead_leapd_7 | common | Mean | 2.7720 | 2.5924 | 2.9696 |

## main

| Encoder | Input | Model | All | PD-EEG | Iowa |
|---|---|---|---:|---:|---:|
| cbramod_common_20 | common | A | 2.5275 | 2.2147 | 2.8592 |
| cbramod_common_20 | common | B | 2.5003 | 2.1798 | 2.8400 |
| cbramod_common_20 | common | C | 2.5308 | 2.2197 | 2.8606 |
| cbramod_common_20 | common | Clinical | 2.4766 | 2.1783 | 2.7932 |
| cbramod_common_20 | common | Concat | 2.7795 | 2.5257 | 3.0501 |
| cbramod_common_20 | common | EEG | 2.7876 | 2.5350 | 3.0569 |
| cbramod_common_20 | common | Mean | 2.7857 | 2.6107 | 2.9722 |
| cbramod_common_20 | common | Static | 2.5302 | 2.2207 | 2.8581 |
| cbramod_leapd_7 | common | A | 2.4899 | 2.2269 | 2.7683 |
| cbramod_leapd_7 | common | B | 2.4767 | 2.1316 | 2.8440 |
| cbramod_leapd_7 | common | C | 2.4951 | 2.2280 | 2.7781 |
| cbramod_leapd_7 | common | Clinical | 2.4766 | 2.1783 | 2.7932 |
| cbramod_leapd_7 | common | Concat | 2.6531 | 2.3725 | 2.9500 |
| cbramod_leapd_7 | common | EEG | 2.7444 | 2.5533 | 2.9472 |
| cbramod_leapd_7 | common | Mean | 2.7857 | 2.6107 | 2.9722 |
| cbramod_leapd_7 | common | Static | 2.4924 | 2.2286 | 2.7716 |
| lead_common_20 | common | A | 2.4207 | 2.0509 | 2.8148 |
| lead_common_20 | common | B | 2.4446 | 2.0837 | 2.8288 |
| lead_common_20 | common | C | 2.4234 | 2.0472 | 2.8243 |
| lead_common_20 | common | Clinical | 2.4766 | 2.1783 | 2.7932 |
| lead_common_20 | common | Concat | 2.5640 | 2.2374 | 2.9127 |
| lead_common_20 | common | EEG | 2.5682 | 2.2437 | 2.9147 |
| lead_common_20 | common | Mean | 2.7857 | 2.6107 | 2.9722 |
| lead_common_20 | common | Static | 2.4207 | 2.0509 | 2.8149 |
| lead_leapd_7 | common | A | 2.3638 | 2.0461 | 2.7004 |
| lead_leapd_7 | common | B | 2.4118 | 2.0737 | 2.7711 |
| lead_leapd_7 | common | C | 2.3623 | 2.0432 | 2.7004 |
| lead_leapd_7 | common | Clinical | 2.4766 | 2.1783 | 2.7932 |
| lead_leapd_7 | common | Concat | 2.4903 | 2.2566 | 2.7367 |
| lead_leapd_7 | common | EEG | 2.5347 | 2.3156 | 2.7668 |
| lead_leapd_7 | common | Mean | 2.7857 | 2.6107 | 2.9722 |
| lead_leapd_7 | common | Static | 2.3640 | 2.0445 | 2.7026 |

## extra

| Encoder | Input | Model | All | PD-EEG | Iowa |
|---|---|---|---:|---:|---:|
| lead_common_20 | both | A | 2.4288 | 2.0696 | 2.8116 |
| lead_common_20 | both | B | 2.4272 | 2.0849 | 2.7922 |
| lead_common_20 | both | C | 2.4306 | 2.0649 | 2.8202 |
| lead_common_20 | both | Clinical | 2.4906 | 2.1982 | 2.8008 |
| lead_common_20 | both | Concat | 2.5638 | 2.2370 | 2.9127 |
| lead_common_20 | both | EEG | 2.5682 | 2.2437 | 2.9147 |
| lead_common_20 | both | Mean | 2.7857 | 2.6107 | 2.9722 |
| lead_common_20 | both | Static | 2.4298 | 2.0702 | 2.8128 |
| lead_common_20 | duration | A | 2.4255 | 2.0667 | 2.8077 |
| lead_common_20 | duration | B | 2.4360 | 2.0788 | 2.8164 |
| lead_common_20 | duration | C | 2.4322 | 2.0657 | 2.8226 |
| lead_common_20 | duration | Clinical | 2.4824 | 2.1925 | 2.7902 |
| lead_common_20 | duration | Concat | 2.5639 | 2.2372 | 2.9127 |
| lead_common_20 | duration | EEG | 2.5682 | 2.2437 | 2.9147 |
| lead_common_20 | duration | Mean | 2.7857 | 2.6107 | 2.9722 |
| lead_common_20 | duration | Static | 2.4255 | 2.0667 | 2.8079 |
| lead_common_20 | ledd | A | 2.4696 | 2.1163 | 2.8463 |
| lead_common_20 | ledd | B | 2.4516 | 2.0912 | 2.8354 |
| lead_common_20 | ledd | C | 2.4746 | 2.1126 | 2.8607 |
| lead_common_20 | ledd | Clinical | 2.4790 | 2.1794 | 2.7968 |
| lead_common_20 | ledd | Concat | 2.5640 | 2.2373 | 2.9127 |
| lead_common_20 | ledd | EEG | 2.5682 | 2.2437 | 2.9147 |
| lead_common_20 | ledd | Mean | 2.7857 | 2.6107 | 2.9722 |
| lead_common_20 | ledd | Static | 2.4707 | 2.1168 | 2.8482 |
| lead_leapd_7 | both | A | 2.3809 | 2.0889 | 2.6900 |
| lead_leapd_7 | both | B | 2.4370 | 2.1025 | 2.7927 |
| lead_leapd_7 | both | C | 2.3797 | 2.0866 | 2.6900 |
| lead_leapd_7 | both | Clinical | 2.4906 | 2.1982 | 2.8008 |
| lead_leapd_7 | both | Concat | 2.4897 | 2.2548 | 2.7373 |
| lead_leapd_7 | both | EEG | 2.5347 | 2.3156 | 2.7668 |
| lead_leapd_7 | both | Mean | 2.7857 | 2.6107 | 2.9722 |
| lead_leapd_7 | both | Static | 2.3793 | 2.0864 | 2.6894 |
| lead_leapd_7 | duration | A | 2.3788 | 2.0873 | 2.6873 |
| lead_leapd_7 | duration | B | 2.4096 | 2.0746 | 2.7656 |
| lead_leapd_7 | duration | C | 2.3774 | 2.0858 | 2.6859 |
| lead_leapd_7 | duration | Clinical | 2.4824 | 2.1925 | 2.7902 |
| lead_leapd_7 | duration | Concat | 2.4900 | 2.2557 | 2.7368 |
| lead_leapd_7 | duration | EEG | 2.5347 | 2.3156 | 2.7668 |
| lead_leapd_7 | duration | Mean | 2.7857 | 2.6107 | 2.9722 |
| lead_leapd_7 | duration | Static | 2.3759 | 2.0834 | 2.6853 |
| lead_leapd_7 | ledd | A | 2.3720 | 2.0594 | 2.7028 |
| lead_leapd_7 | ledd | B | 2.4124 | 2.0726 | 2.7735 |
| lead_leapd_7 | ledd | C | 2.3702 | 2.0563 | 2.7025 |
| lead_leapd_7 | ledd | Clinical | 2.4790 | 2.1794 | 2.7968 |
| lead_leapd_7 | ledd | Concat | 2.4900 | 2.2555 | 2.7372 |
| lead_leapd_7 | ledd | EEG | 2.5347 | 2.3156 | 2.7668 |
| lead_leapd_7 | ledd | Mean | 2.7857 | 2.6107 | 2.9722 |
| lead_leapd_7 | ledd | Static | 2.3727 | 2.0582 | 2.7056 |
