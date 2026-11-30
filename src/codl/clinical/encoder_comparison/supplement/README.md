# 임상영역별 인코더 및 환자별 게이트 추가 실험

기존 clinical_5fold_results.zip의 oof_predictions.csv, OpenNeuro ds007526 1.0.2 및 ds004584 1.0.0의 participants.tsv가 필요하다. 기존 코드와 같은 PyTorch 2.5.1+cpu, scikit-learn 1.8.0을 사용했다.

```bash
python code/extend.py oof_predictions.csv ds007526/participants.tsv ds004584/participants.tsv results
```

환자와 MoCA는 기존 OOF 자료에서 식별하고 임상변수는 각 코호트 원자료에서 연결한다. Medley_skkai PR #4 커밋 43ba7bfd7f24cf5efc8e878dc3c00073f902a0b4의 분할 코드와 설정으로 train/validation/test를 복원한다. 스크립트는 모든 test UID를 확인하고 각 fold와 입력 조건에서 seed 7의 기존 평균 및 MLP 환자별 예측을 대조한다. C1의 게이트 및 영역별 모델은 세 seed 모두 기존 결과와 허용오차 0.00001점 이내인지 검사한다.

임상영역별 인코더는 질환 분기의 입력 폭을 실제 변수 수로 지정한다. 운동점수만 들어가는 모델에서는 한 변수, C1에서는 세 변수다. 게이트의 모델 정의는 원 코드와 동일하다. 결과 디렉터리에 새로 평가한 7개 조건의 환자별 예측, fold별·seed별 MAE 및 요약표를 담았다. 새 모델의 OOF MAE는 seed별로 전체 환자의 절대오차를 평균한 뒤 3개 seed의 값을 평균했다.
