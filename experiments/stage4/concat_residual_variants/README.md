# Concat Residual 변형 5종

동결된 LEAD EEG 특징과 임상 MLP 10-seed hidden 특징을 입력으로 받는다. 기존 임상 예측 평균을 기준으로 MoCA 잔차를 학습한다. 실행 중 생성되는 실험 아티팩트는 /workspace/private/results/concat_residual_variants_v1 아래에 저장한다.

프로젝트 루트에서 실행한다.

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/stage4/concat_residual_variants/train.py --smoke
python experiments/stage4/concat_residual_variants/train.py
python experiments/stage4/concat_residual_variants/evaluate.py
```

학습 스크립트는 저장된 입력과 기존 체크포인트의 해시를 확인하고 완료된 학습 단위를 재사용한다. 평가 스크립트는 250개 학습 단위가 잠겼을 때 실행하며 최종 OOF 디렉터리를 원자적으로 확정한다. 기존 네 기준선은 환자 단위 OOF CSV에서 읽는다. 비교의 통계 단위는 환자이며 각 채널·코호트의 사전 정의된 15개 모델 비교와 코호트별 5개 채널 비교에 각각 Holm 보정을 적용한다.
