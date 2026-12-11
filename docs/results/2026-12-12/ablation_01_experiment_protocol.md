# EEG 추가 기여도 검증 프로토콜

7ch 기본 분석과 20ch 보조 분석은 동일한 210명(PD-EEG 110명, Iowa 100명), 고정 5-Fold Train/Validation/Test 134/34/42를 사용한다. Frozen LEAD P-Base, 기존 임상 MLP 10개, 임상 cross-fitted Train hidden 및 외부 Train에서 적합한 Validation/Test hidden을 재사용했다. 이전 Full 모델과 Clinical-only OOF를 그대로 기준으로 사용했다.

신규 신경망 4종에 각 2채널×5 Fold×10 Seed로 총 400회 적합했다. Seed는 7부터 97까지 간격 10이다. AdamW LR 0.0003, WD 0.001, 배치 16, 최대 100 epoch, Validation MAE patience 12, Gradient clipping 1, Train 정규화 잔차 SmoothL1 및 기존 임상 fallback 규칙을 적용했다. Ridge는 코호트별 구분 없이 Outer Train 적합 및 Validation alpha 선택을 수행했다.

Shuffle은 대응 순서를 코호트 안에서만 순열화한다. 학습 교란의 donor map은 Outer Train에서 10000+Fusion seed로 고정하고 Validation/Test는 정상 EEG를 사용했다. 평가 교란 10회는 별도로 고정한 301~310에 Fold×1000을 더해 Test 코호트 내부에서 수행했다. 레이블을 Shuffle에 사용하지 않았다.

근거 파일은 동일 디렉터리의 summary.json과 OOF/진단 산출물이다.
