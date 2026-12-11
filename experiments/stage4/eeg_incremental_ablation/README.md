# EEG Incremental Ablation

이 실행기는 /workspace의 기존 고정 Fold, Clinical-Anchored 및 Fusion 10-Seed 아티팩트를 검증하고 재사용한다. 기존 결과를 보존하며 신규 결과를 /workspace/private/results/eeg_incremental_ablation_v1에 저장한다.

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
script=experiments/stage4/eeg_incremental_ablation/run_ablation.py
python "$script" init
python "$script" train 7
python "$script" train 20
python "$script" evaluate
```

완료 단위는 체크포인트·Validation·시간 로그의 해시를 확인해 재사용한다. 학습 전에 고정한 비교군, Seed와 하위군 경계는 결과의 plan.json에 기록된다. 결과의 evaluation/에는 두 채널 OOF와 진단 파일, 보조 Ridge 가중치, 보고서 7개가 저장된다.
