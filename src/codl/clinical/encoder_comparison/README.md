# PD 임상정보 인코더 비교

Python 3.12, PyTorch, NumPy, pandas, scikit-learn이 필요합니다. 팀 FT 모델은 아래 고정 커밋에서 직접 불러옵니다. 자체 인코더는 encoders.py의 encode(x)로 환자 벡터를 반환합니다.

```bash
python -m pip install torch numpy pandas scikit-learn
git clone --branch feat/clinical-moca-ridge-c0-c1 https://github.com/jeongwon8u8/Medley_skkai.git medley-ft
git -C medley-ft checkout c90cfec9d85e5c29021b2adb33cedec4daf2476e
python run.py --package /path/to/Clinical_Dataset.zip --team-repo ./medley-ft --pd-eeg /path/to/ds007526/participants.tsv --iowa /path/to/ds004584/participants.tsv --out ./results
```

C0만 실행하려면 마지막 명령에서 --pd-eeg와 --iowa 인수를 생략합니다. 패키지는 PR #4 형식의 원본 ZIP 또는 압축을 푼 폴더를 사용합니다. 원자료는 각각 ds007526 v1.0.2 및 ds004584 v1.0.0 배포본을 사용합니다. 분석 대상은 패키지 UID로 한정하며 환자별 나이·성별·MoCA의 일치도 검증합니다. C1 유병기간은 원자료의 개월 단위, LEDD는 일일 mg 단위입니다.

## 비교 조건

- C0_all은 210명에서 평균 예측, Ridge, 팀 FT, MLP, 가산 스플라인과 절점 제거 대조군을 비교합니다.
- pd_eeg_motor 및 iowa_motor는 코호트 안에서 age, sex, 해당 코호트의 운동점수를 사용합니다. 각 matched_C0는 동일 환자·fold에서 운동점수만 제외합니다.
- pd_C1은 age, sex, MDS-UPDRS III, disease_duration, ledd가 완비된 PD-EEG 환자만 사용합니다. pd_C1_matched_C0는 동일한 환자·fold를 사용합니다.
- C1에서는 운동점수 × 유병기간 상호작용, 인구학·질환 영역별 인코더, 환자별 변수 게이트도 비교합니다.
- Iowa에서는 운동검사 Part III 사용이 보고됐지만 공개 변수 설명에서 MDS 개정판 및 채점 범위를 확인하지 못했습니다. 운동점수 포함 조건은 코호트별로 학습합니다.

## 학습과 출력

5개 fold의 기존 환자 배정을 사용합니다. 연속형 입력의 표준화와 변수별 스플라인 절점(1/3, 2/3 분위수)은 train에서 계산합니다. 모든 신경망에서 MoCA를 train 평균으로 중심화하고, 1점 단위 Huber loss, 학습률 0.001, AdamW weight decay 0.01, 배치 16, 최대 200 epoch, validation MAE 기준 patience 20을 사용합니다. 이 첫 비교에서는 신경망 하이퍼파라미터를 고정했습니다. 팀 FT의 tokenizer·집계·head는 원 구현이고 학습 루프는 다른 후보와 공유합니다. Ridge의 alpha는 validation MAE로 정합니다. 각 seed는 독립 반복입니다.

oof.csv는 환자·모델·fold·seed별 예측과 절대오차입니다. mae_by_seed.csv는 환자 단위 OOF MAE, mae_summary.csv는 seed별 MAE 평균·최솟값·최댓값입니다. 같은 환자, 조건, seed의 절대오차를 대응시켜 비교하세요. C0_all과 pd_C1의 MAE 차이에는 코호트·환자 차이가 포함됩니다. C1의 추가 효과는 pd_C1_matched_C0와 비교합니다. 기본 seed는 7, 17, 27입니다.

## 근거 자료

- PD-EEG [변수 사전](https://github.com/OpenNeuroDatasets/ds007526/blob/1.0.2/participants.json)
- Iowa [변수 사전](https://github.com/OpenNeuroDatasets/ds004584/blob/1.0.0/participants.json), [코호트 논문](https://doi.org/10.1038/s41531-023-00602-0)
- [팀 패키지 파이프라인 PR #4](https://github.com/jeongwon8u8/Medley_skkai/pull/4)

## 후속 실험

소형 TabM, TabICLv2 및 Ridge 기반 잔차 보정 실행 방법은 [FOLLOWUP.md](FOLLOWUP.md)에 있습니다. 영역별·게이트 추가 실험은 [supplement/README.md](supplement/README.md)를 참고하세요. 후속 집계와 추가 실험의 원본 OOF 입력으로 1차 실행 결과인 `oof.csv`를 사용할 수 있습니다. 출력 폴더는 저장소 바깥에 지정하세요.

## 208명 통합 운동점수 실험

아래 명령은 이 폴더에서 실행한다. 입력 및 결과 경로는 저장소 외부에 둔다. 기존 210명 split에서 PD-EEG 운동점수 결측 2명을 제외하고 108명과 Iowa 100명을 통합한다. 기준선은 age, sex, cohort이며 운동점수는 각 코호트의 train 통계로 표준화하고 코호트별 열로 추가한다. FT는 sex와 cohort를 범주형으로 처리한다.

```bash
python pooled_ridge.py "$PACKAGE" "$PD_TSV" "$IOWA_TSV" "$RESULTS/ridge"
for seed in 7 17 27; do
  python pooled_networks.py "$PACKAGE" "$PD_TSV" "$IOWA_TSV" "$RESULTS/ridge/oof_predictions.csv" "$FT_CHECKOUT" "$RESULTS/net" "$seed"
done
python pooled_summary.py "$RESULTS/ridge/oof_predictions.csv" "$RESULTS/net"
```

FT_CHECKOUT은 위에서 지정한 팀 FT 커밋의 체크아웃이다. 결과 summary.csv의 gain은 기준선 MAE에서 운동점수 추가 MAE를 뺀 값이다.

## 기존 6개 조건의 파라미터 및 CPU 효율성 비교

1차·후속·영역별/게이트 실험 산출물과 TabICLv2 체크포인트가 필요하다. BENCH_INPUT 아래에 다음 파일을 준비한다.

- orig/oof_predictions.csv 및 orig/mae_summary.csv (1차 결과)
- source/pd.tsv 및 source/iowa.tsv (각 코호트 participants.tsv)
- source/moca_followup_5fold.zip (후속 실험 결과)
- supplement/results/summary.csv (영역별/게이트 추가 실험 결과)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmark_efficiency.py "$BENCH_INPUT" "$FT_CHECKOUT" "$CHECKPOINT" "$RESULTS/efficiency.csv"
python export_efficiency.py "$RESULTS/efficiency.csv" "$RESULTS/efficiency.xlsx"
```

모델 라이브러리 버전은 FOLLOWUP.md를 참고한다. Excel 내보내기는 openpyxl을 사용한다. 지연은 실행 환경에 따라 달라진다.

## 208명 공통 운동점수와 10시드 실험


실험 기준 코드는 2fc961a이며 원자료 버전과 FT 체크아웃은 위와 같다. PR #4의 환자별 5-fold를 고정한다. PACKAGE, PD_TSV, IOWA_TSV, FT_CHECKOUT 및 RESULTS는 로컬 경로로 설정한다. 각 실행의 OOF는 저장소 외부에 보관한다.

```bash
python pooled_ridge.py "$PACKAGE" "$PD_TSV" "$IOWA_TSV" "$RESULTS/shared_ridge" --shared-motor
for seed in 7 17 27; do
  python pooled_networks.py "$PACKAGE" "$PD_TSV" "$IOWA_TSV" "$RESULTS/shared_ridge/oof_predictions.csv" "$FT_CHECKOUT" "$RESULTS/shared_net" "$seed" --shared-motor
done
python pooled_summary.py "$RESULTS/shared_ridge/oof_predictions.csv" "$RESULTS/shared_net"
python repeat_seeds.py "$PACKAGE" "$PD_TSV" "$IOWA_TSV" "$RESULTS/repeats"
```

- 공통 운동점수는 두 판본의 동등성을 가정한 탐색 분석이다. 208명에서 나이·성별·코호트 기준선에 하나의 운동점수 열을 추가한다. train 전체의 평균과 표준편차를 사용한다.
- repeat_seeds.py는 통합 C0(210명), shared(208명), Iowa(100명)와 PD-EEG(108명)의 matched C0 및 운동 조건, PD C1(108명)을 평가한다. 7부터 97까지 10씩 증가하는 시드를 사용한다. Ridge는 각 fold에서 한 번 적합해 동일한 예측을 재사용한다. MLP는 시드별 MAE를 평균하고 앙상블은 환자별 예측을 먼저 평균한다. delta는 10시드 MAE에서 첫 3시드 MAE를 뺀 값이다.

### 집계 결과

- [모델별 OOF MAE](results/clinical_mae.csv)에는 14개 모델의 기존 실험 결과를 모았다. 빈칸은 미평가 조건이다. 공통 운동점수 실행 명령은 Ridge, FT-Tokenizer, 소형 MLP를 지원하며 다른 모델의 공통 운동점수 결과는 기존 집계 기록에서 가져왔다.
- [208명 운동점수 비교](results/shared_motor.csv)에서 gain은 기준선 MAE에서 공통 운동점수 MAE를 뺀 값이다. 양수이면 오차가 줄었다. cohort_specific_mae는 코호트별 운동점수 열을 사용한 결과다.
- [3시드와 10시드 비교](results/seed_comparison.csv)와 [시드별 MAE](results/mae_by_seed.csv)를 함께 볼 수 있다. Ridge의 반복 행은 같은 예측을 재사용한 결과다.
- [변수 중요도](results/permutation_importance.csv)는 기존 clinical_feature_importance.xlsx에서 가져온 8개 조건의 집계표다. 각 평가 fold에서 변수를 100회 섞었을 때의 MAE 증가량을 나타낸다. 통합 분석에서 임상변수는 코호트 내에서, 코호트 표시는 fold 전체에서 섞었다. 하한과 상한은 환자 단위 층화 부트스트랩 2,000회의 95% 구간이다. 통합208 운동은 코호트별 운동점수를 사용했다.
