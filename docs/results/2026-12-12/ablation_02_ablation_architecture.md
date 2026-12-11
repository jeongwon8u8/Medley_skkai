# Ablation 구조

Full은 EEG [B,C,128] 및 임상 [B,10,8]을 각각 토큰화하고 평균 풀링한 [B,32] 둘을 Concatenate한다. 64→64→32→1 head가 표준화 잔차를 예측하며, 모든 신경망 제어 모델은 기존 환자의 Clinical-only anchor에 역정규화 잔차를 더한다.

- Clinical-only Residual은 EEG 토크나이저를 제거하고 임상 [B,32]만으로 32→64→32→1 head를 적용한다.
- Clinical-anchored EEG-only Residual Correction은 임상 hidden 토크나이저를 제거하고 같은 residual head에 EEG [B,32]만 공급한다. Clinical-only anchor는 고정돼 있다.
- Shuffled-EEG Training은 Full과 같은 파라미터 구조에서 Train EEG 대응만 교란한다.
- Residual Ridge는 평탄화한 EEG를 입력으로 학습한다. Residual MLP는 기존 EEG-only MLP의 토크나이저, 평균 풀링, GELU head를 사용해 임상 잔차를 학습한다.
- 고정 모델의 EEG Zero Mask와 raw Train-Mean Replacement는 표준화 공간에서 같아 같은 결과를 공유한다. Clinical hidden Train-mean도 표준화 공간에서 0이다. 두 교란과 Shuffle 모두 임상 anchor 예측을 원래 환자 값으로 고정했다. 입력 교란은 분포 밖 조합을 만들 수 있으며 모델 민감도를 보여준다.

소스는 `experiments/stage4/eeg_incremental_ablation/{run_ablation,evaluate_ablation}.py`, `src/codl/fusion/residual_fusion.py`다.

근거 파일은 동일 디렉터리의 summary.json과 OOF/진단 산출물이다.
