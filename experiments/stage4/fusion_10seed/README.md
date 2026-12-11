# Fusion 10-Seed 확장

기존 Clinical-Anchored 및 Concat Residual Variants의 체크포인트를 읽기 전용으로 재사용한다. 아래 명령은 프로젝트 루트에서 실행한다.

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
runner=experiments/stage4/fusion_10seed/run.py
python "$runner" preflight
python "$runner" train --channel 7
python "$runner" train --channel 20
python "$runner" evaluate
```

Preflight는 기존 350개 체크포인트와 14개 OOF를 대조하고 7ch Concat Residual Fold 1 Seed 57의 학습·복원·예측을 확인한다. 채널별 학습 작업은 독립적으로 실행하거나 재개할 수 있다. 완료 단위는 저장된 해시가 일치할 때만 재사용한다.

결과는 /workspace/private/results/fusion_10seed_v1에 저장된다. 신규 체크포인트와 Validation 로그는 validation의 학습 단위별 폴더에 함께 보관한다. 평가가 모두 완료되면 evaluation 아래 predictions, statistics, reports를 함께 확정한다. Holm 보정은 통계 비교군·채널·코호트별로 적용하며 채널 간 비교는 코호트별로 적용한다.
