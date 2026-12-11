# Medley MoCA 연구 진행 요약

이번 일련의 비교에서 환자별 OOF까지 검증한 주요 신경망 적합 수는 Fusion 10-Seed 700회(7종), EEG-only MLP 100회(1종), 신규 residual Ablation 400회(4종)로 합계 1,200회다. 이전 Clinical 모델과 과거 실험, 결정적 Ridge는 합계에서 제외했다.

7ch Concat Residual 10-Seed OOF MAE는 2.3382, 20ch는 2.3885, Clinical-only는 2.4043이다. 7ch EEG 잔차 Ridge는 2.3327이었지만 Clinical-only 대비 개선은 다중 비교 보정 후 확인되지 않았다. 학습 EEG를 코호트 안에서 순열화한 7ch 대조군은 2.4239였다. 정상 대응과의 paired 비교도 보정 후 유의하지 않았다.

이번 실험들은 동일한 210명 개발 코호트를 이용했다. 후속 연구에서는 7ch Full, Clinical-only, Clinical-only Residual 및 EEG Ridge Residual의 설정을 고정하고 독립 환자 코호트에서 검증한다. 후속 실행 날짜는 확정되지 않았다.

재현 명령은 experiments/stage4/eeg_incremental_ablation/README.md에 있다. 집계 표는 같은 폴더의 보고서에 있다. 환자별 파일과 체크포인트는 별도의 제한된 저장소에서 복원한다.
