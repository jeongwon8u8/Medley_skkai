# MoCA 5-fold 후속 실험

fold와 원자료를 이전 분석과 공유한다. 코드 실행 예시는 다음과 같다. seed 7, 17, 27 및 model tabm, tabicl, residual 각각에 실행한다.

```bash
python followup.py --package Clinical_Dataset.zip --pd ds007526/participants.tsv --iowa ds004584/participants.tsv --ckpt tabicl-regressor-v2-20260212.ckpt --out oof_chunks --model tabm --seed 7
python summarize.py previous_results/oof_predictions.csv oof_chunks output
```

환경은 Python 3.12, PyTorch 2.5.1+cpu, tabm 0.0.3, tabicl 2.2.0이며 패키지 의존성은 각 패키지 배포 메타데이터를 참고한다. TabICLv2 공식 체크포인트는 https://huggingface.co/jingang/TabICL 에서 받는다. 이번 파일의 SHA-256은 0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a 이다. 압축 파일에는 코드와 결과만 들어 있다.

- TabM은 공식 기본 arch_type tabm에 1 block, width 16, k=4, dropout=0을 설정했다. 연속형은 train에서 표준화, Sex는 0/1 그대로 입력한다. 분기별 Huber를 평균해 학습하고 분기 예측 평균으로 평가한다. AdamW(lr=0.001, weight_decay=0.01), batch 16, 최대 200 epoch, validation MAE patience 20.
- TabICLv2는 공식 회귀 체크포인트, n_estimators=8, 그 외 예측 방식은 패키지 기본값이다. 각 fold의 train 환자와 정답만 문맥으로 사용하고 가중치는 고정했다.
- PD C1의 보정기는 해당 outer-train을 5개 inner fold로 나눠 모은 운동점수 Ridge의 OOF 잔차를 학습한다. Ridge alpha 후보는 0.1,1,10,100이며 outer-validation MAE로 고른 동일 alpha를 내부 cross-fit에 사용한다. 선형 보정은 Ridge, 신경망 보정은 Linear(2,4)-GELU-Linear(4,1)이며 마지막 층을 0으로 초기화한다. 신경망은 validation에서 보정 0(epoch 0)도 선택 가능하다. 최종 예측은 outer-train 전체로 학습한 운동점수 Ridge에 보정값을 더한다.
- MLP_ensemble은 기존 3개 seed의 환자별 예측 평균으로 구성한다(seed -1). 다른 모델은 3개 독립 seed의 환자 단위 OOF MAE 평균이다. Ridge/선형 보정은 seed에 의존하지 않는다.
- summary.csv: 조건별 MAE. seed_mae.csv, fold_mae.csv: seed/fold별 MAE. oof.csv: 환자 키, 실제값, 예측, 절대오차. duration_ledd_gains.csv: 운동점수에서 C1으로 갈 때 개선량(이전 MAE - 이후 MAE), 환자 단위 paired bootstrap 95% 구간(10,000회, 고정 OOF 예측, seed별 오차를 환자 내 평균).
- Ridge, FT, MLP 자료의 출처는 동일 팀의 직전 5-fold 실험 OOF 파일이다. run.py와 encoders.py는 기존 데이터 로더를 재사용하기 위해 포함했다. 이번 실험은 같은 outer test 결과를 확인한 후 설계한 탐색 분석이다.
