# 후속 구조와 검증

## 7ch

- full vs clinical_only: Δ -0.0661 (보정 후 차이 미확인).
- full vs clinical_residual: Δ -0.0689 (보정 후 차이 미확인).
- full vs eeg_residual: Δ -0.0191 (보정 후 차이 미확인).
- full vs shuffled_train: Δ -0.0857 (보정 후 차이 미확인).
- eeg_residual_ridge vs clinical_only: Δ -0.0716 (보정 후 차이 미확인).
- eeg_residual_mlp vs clinical_only: Δ -0.0343 (보정 후 차이 미확인).

## 20ch

- full vs clinical_only: Δ -0.0158 (보정 후 차이 미확인).
- full vs clinical_residual: Δ -0.0170 (보정 후 차이 미확인).
- full vs eeg_residual: Δ -0.0064 (보정 후 차이 미확인).
- full vs shuffled_train: Δ -0.0119 (보정 후 차이 미확인).
- eeg_residual_ridge vs clinical_only: Δ -0.0373 (보정 후 차이 미확인).
- eeg_residual_mlp vs clinical_only: Δ -0.0113 (보정 후 차이 미확인).

Clinical-only와 Clinical-only Residual Control을 유지하고, 정상 EEG와 학습 Shuffle 비교를 고정한 채 새 환자 코호트에서 검증한다. 기존 210명의 반복 탐색에서 나온 성능과 하위군 차이는 독립 일반화 근거로 사용하지 않는다.

근거 파일은 동일 디렉터리의 summary.json과 OOF/진단 산출물이다.
