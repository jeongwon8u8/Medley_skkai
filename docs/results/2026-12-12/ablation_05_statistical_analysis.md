# 환자 단위 통계

양측 Wilcoxon과 10,000회 paired bootstrap 95% CI를 사용했다. Δ는 모델−기준 절대오차 평균이다. Holm은 채널·코호트별 핵심 6개 비교 및 별도 교란 4개 비교에 각각 적용한다. Shuffle 반복을 독립 환자 표본으로 취급하지 않는다.

## 7ch

| Family | 코호트 | 모델 | 기준 | Δ MAE | 95% CI | p | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| main | all | full | clinical_only | -0.0661 | [-0.1849, 0.0518] | 0.4912 | 1 |
| main | all | full | clinical_residual | -0.0689 | [-0.1888, 0.0489] | 0.5099 | 1 |
| main | all | full | eeg_residual | -0.0191 | [-0.0564, 0.0179] | 0.541 | 1 |
| main | all | full | shuffled_train | -0.0857 | [-0.2001, 0.0274] | 0.2916 | 1 |
| main | all | eeg_residual_ridge | clinical_only | -0.0716 | [-0.2040, 0.0590] | 0.9711 | 1 |
| main | all | eeg_residual_mlp | clinical_only | -0.0343 | [-0.1732, 0.1018] | 0.9495 | 1 |
| perturbation | all | eeg_zero | full | 0.1506 | [-0.0052, 0.3095] | 0.0283 | 0.1132 |
| perturbation | all | eeg_shuffle | full | 0.0758 | [-0.0438, 0.1984] | 0.4123 | 1 |
| perturbation | all | clinical_mean | full | 0.0193 | [-0.0255, 0.0654] | 0.4962 | 1 |
| perturbation | all | clinical_shuffle | full | -0.0010 | [-0.0323, 0.0295] | 0.9477 | 1 |
| main | pd_eeg | full | clinical_only | -0.0600 | [-0.2020, 0.0771] | 0.5724 | 1 |
| main | pd_eeg | full | clinical_residual | -0.0570 | [-0.2041, 0.0818] | 0.6884 | 1 |
| main | pd_eeg | full | eeg_residual | 0.0061 | [-0.0423, 0.0559] | 0.4414 | 1 |
| main | pd_eeg | full | shuffled_train | -0.0798 | [-0.2196, 0.0515] | 0.4961 | 1 |
| main | pd_eeg | eeg_residual_ridge | clinical_only | -0.0555 | [-0.2101, 0.0933] | 0.955 | 1 |
| main | pd_eeg | eeg_residual_mlp | clinical_only | -0.0560 | [-0.2240, 0.1078] | 0.896 | 1 |
| perturbation | pd_eeg | eeg_zero | full | 0.1533 | [-0.0253, 0.3479] | 0.2179 | 0.8715 |
| perturbation | pd_eeg | eeg_shuffle | full | 0.0967 | [-0.0475, 0.2566] | 0.4592 | 1 |
| perturbation | pd_eeg | clinical_mean | full | 0.0156 | [-0.0474, 0.0804] | 0.8539 | 1 |
| perturbation | pd_eeg | clinical_shuffle | full | -0.0118 | [-0.0579, 0.0338] | 0.5969 | 1 |
| main | iowa | full | clinical_only | -0.0728 | [-0.2641, 0.1220] | 0.6451 | 1 |
| main | iowa | full | clinical_residual | -0.0820 | [-0.2750, 0.1126] | 0.5433 | 1 |
| main | iowa | full | eeg_residual | -0.0468 | [-0.1024, 0.0077] | 0.09655 | 0.5793 |
| main | iowa | full | shuffled_train | -0.0922 | [-0.2791, 0.0951] | 0.4562 | 1 |
| main | iowa | eeg_residual_ridge | clinical_only | -0.0893 | [-0.3176, 0.1328] | 0.9659 | 1 |
| main | iowa | eeg_residual_mlp | clinical_only | -0.0105 | [-0.2302, 0.2097] | 0.7961 | 1 |
| perturbation | iowa | eeg_zero | full | 0.1477 | [-0.1074, 0.4111] | 0.07977 | 0.3191 |
| perturbation | iowa | eeg_shuffle | full | 0.0527 | [-0.1379, 0.2412] | 0.69 | 1 |
| perturbation | iowa | clinical_mean | full | 0.0234 | [-0.0385, 0.0845] | 0.4158 | 1 |
| perturbation | iowa | clinical_shuffle | full | 0.0109 | [-0.0287, 0.0500] | 0.4815 | 1 |

## 20ch

| Family | 코호트 | 모델 | 기준 | Δ MAE | 95% CI | p | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| main | all | full | clinical_only | -0.0158 | [-0.1055, 0.0739] | 0.843 | 1 |
| main | all | full | clinical_residual | -0.0170 | [-0.1075, 0.0732] | 0.7755 | 1 |
| main | all | full | eeg_residual | -0.0064 | [-0.0326, 0.0189] | 0.8803 | 1 |
| main | all | full | shuffled_train | -0.0119 | [-0.1011, 0.0765] | 0.9288 | 1 |
| main | all | eeg_residual_ridge | clinical_only | -0.0373 | [-0.1404, 0.0639] | 0.9585 | 1 |
| main | all | eeg_residual_mlp | clinical_only | -0.0113 | [-0.0789, 0.0572] | 0.4984 | 1 |
| perturbation | all | eeg_zero | full | 0.0162 | [-0.0756, 0.1077] | 0.9973 | 1 |
| perturbation | all | eeg_shuffle | full | 0.0027 | [-0.0895, 0.0938] | 0.9982 | 1 |
| perturbation | all | clinical_mean | full | 0.0140 | [-0.0075, 0.0352] | 0.4221 | 1 |
| perturbation | all | clinical_shuffle | full | 0.0013 | [-0.0142, 0.0166] | 0.8652 | 1 |
| main | pd_eeg | full | clinical_only | -0.0131 | [-0.1209, 0.0973] | 0.9645 | 1 |
| main | pd_eeg | full | clinical_residual | -0.0132 | [-0.1241, 0.0992] | 0.8656 | 1 |
| main | pd_eeg | full | eeg_residual | -0.0112 | [-0.0422, 0.0206] | 0.6388 | 1 |
| main | pd_eeg | full | shuffled_train | 0.0056 | [-0.1004, 0.1124] | 0.6537 | 1 |
| main | pd_eeg | eeg_residual_ridge | clinical_only | -0.0489 | [-0.1566, 0.0527] | 0.7304 | 1 |
| main | pd_eeg | eeg_residual_mlp | clinical_only | 0.0010 | [-0.0822, 0.0854] | 0.7126 | 1 |
| perturbation | pd_eeg | eeg_zero | full | 0.0148 | [-0.0978, 0.1315] | 0.7664 | 1 |
| perturbation | pd_eeg | eeg_shuffle | full | -0.0105 | [-0.1213, 0.1004] | 0.7755 | 1 |
| perturbation | pd_eeg | clinical_mean | full | 0.0265 | [-0.0049, 0.0582] | 0.5404 | 1 |
| perturbation | pd_eeg | clinical_shuffle | full | 0.0102 | [-0.0113, 0.0313] | 0.5483 | 1 |
| main | iowa | full | clinical_only | -0.0188 | [-0.1651, 0.1318] | 0.8574 | 1 |
| main | iowa | full | clinical_residual | -0.0211 | [-0.1671, 0.1288] | 0.804 | 1 |
| main | iowa | full | eeg_residual | -0.0012 | [-0.0429, 0.0397] | 0.7619 | 1 |
| main | iowa | full | shuffled_train | -0.0310 | [-0.1760, 0.1183] | 0.5141 | 1 |
| main | iowa | eeg_residual_ridge | clinical_only | -0.0245 | [-0.2097, 0.1530] | 0.844 | 1 |
| main | iowa | eeg_residual_mlp | clinical_only | -0.0248 | [-0.1346, 0.0890] | 0.5662 | 1 |
| perturbation | iowa | eeg_zero | full | 0.0179 | [-0.1337, 0.1662] | 0.8359 | 1 |
| perturbation | iowa | eeg_shuffle | full | 0.0172 | [-0.1324, 0.1639] | 0.7908 | 1 |
| perturbation | iowa | clinical_mean | full | 0.0002 | [-0.0297, 0.0298] | 0.5685 | 1 |
| perturbation | iowa | clinical_shuffle | full | -0.0085 | [-0.0312, 0.0144] | 0.7027 | 1 |


근거 파일은 동일 디렉터리의 summary.json과 OOF/진단 산출물이다.
