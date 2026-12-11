# Clinical Residual 예측 가능성

같은 임상 anchor를 쓰므로 잔차 공간 MAE/RMSE는 최종 MoCA의 MAE/RMSE와 같다. 잔차 상관은 임상적 타당성의 증거로 해석하지 않는다.

## 7ch

| 모델 | Residual MAE | Residual RMSE | Pearson | Spearman | 최종 MAE | Δ Clinical-only |
| --- | --- | --- | --- | --- | --- | --- |
| clinical_only | 2.4043 | 3.2680 | N/A | N/A | 2.4043 | 0.0000 |
| eeg_residual_ridge | 2.3327 | 3.0544 | 0.3430 | 0.2384 | 2.3327 | -0.0716 |
| eeg_residual_mlp | 2.3700 | 3.1288 | 0.2859 | 0.1482 | 2.3700 | -0.0343 |
| full | 2.3382 | 3.1056 | 0.3057 | 0.2015 | 2.3382 | -0.0661 |

## 20ch

| 모델 | Residual MAE | Residual RMSE | Pearson | Spearman | 최종 MAE | Δ Clinical-only |
| --- | --- | --- | --- | --- | --- | --- |
| clinical_only | 2.4043 | 3.2680 | N/A | N/A | 2.4043 | 0.0000 |
| eeg_residual_ridge | 2.3670 | 3.1261 | 0.2726 | 0.2098 | 2.3670 | -0.0373 |
| eeg_residual_mlp | 2.3930 | 3.2066 | 0.1867 | 0.1788 | 2.3930 | -0.0113 |
| full | 2.3885 | 3.1832 | 0.2167 | 0.1501 | 2.3885 | -0.0158 |


근거 파일은 동일 디렉터리의 summary.json과 OOF/진단 산출물이다.
