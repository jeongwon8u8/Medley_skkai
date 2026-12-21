# 비교군(SOTA·Baseline) 재현 실험

담당: 은빈 · 작성 2026-12-22

선행연구의 대표 방법 4종을 팀 데이터셋과 같은 조건에서 재현해 제안 모델과 비교합니다.

- 데이터: PR #4 패키지, PD-EEG 110명 + Iowa 100명 = 210명
- 분할: 고정 5-fold, 학습 134 / 검증 34 / 시험 42
- 채널: 7ch (`leapd_7`)
- 설정 선택: 검증 묶음 MAE로만 고르고, 시험 묶음은 최종 평가에만 사용
- 평가 단위: 환자. 구간 예측은 환자별로 평균

## 스크립트

| 파일 | 비교군 | 근거 논문 | 실행 위치 |
| --- | --- | --- | --- |
| `check_data.py` | 데이터·폴드 확인 | — | CPU |
| `b1_leapd.py` | B1 LEAPD v1 | Anjum et al., npj Parkinson's Disease 2024 | CPU |
| `b1_leapd_v2.py` | B1 LEAPD v2 (원 논문 선택 방식 근사) | 같음 | CPU |
| `b2_spectral.py` | B2 대역 파워 + SVR, E4 Ridge 재현 포함 | Betrouni et al., Movement Disorders 2019 | CPU |
| `b3_eegnet.py` | B3 EEGNet 회귀판 | Lawhern et al., J. Neural Eng. 2018 | GPU |
| `b4_ceednet.py` | B4 CEEDNet age-conv 회귀판 | Kim et al., NeuroImage 2023 | GPU |

원 논문 대비 변경 사항은 각 스크립트 맨 위 설명에 적혀 있습니다.

## 실행 예시

```
python check_data.py --root <EEG_Dataset 압축 푼 폴더>
python b1_leapd.py    --root <EEG_Dataset> --out results/b1
python b1_leapd_v2.py --root <EEG_Dataset> --out results/b1_v2
python b2_spectral.py --root <EEG_Dataset> --out results/b2
python b3_eegnet.py   --root <EEG_Dataset> --out results/b3 --seeds 0 1 2
python b4_ceednet.py  --root <EEG_Dataset> --out results/b4_eeg --inputs none --seeds 0 1 2
python b4_ceednet.py  --root <EEG_Dataset> --clinical <Clinical_Dataset> --out results/b4_age --inputs age --seeds 0 1 2
python b4_ceednet.py  --root <EEG_Dataset> --clinical <Clinical_Dataset> --out results/b4_agesex --inputs age sex --seeds 0 1 2
python b4_ceednet.py  --root <EEG_Dataset> --clinical <Clinical_Dataset> --motor <motor_scores.csv> --out results/b4_agesexmotor --inputs age sex motor --seeds 0 1 2
```

- `--channels common_20`을 주면 20채널로 실행합니다(기본 7ch).
- `motor_scores.csv`는 OpenNeuro `participants.tsv`(ds007526 v1.0.2 `updrs_part_iii`, ds004584 v1.0.0 `UPDRS`)에서 만듭니다. 임상 메타데이터라 저장소에 올리지 않습니다.
- 운동점수는 두 코호트를 합쳐 학습 묶음 평균·표준편차로 표준화합니다(팀 `--shared-motor` 방식). 결측(PD-EEG 2명)은 학습 평균으로 채우고, 결측 표시 열은 넣지 않았습니다.

## 출력 (저장소에 올리지 않음)

- `oof_predictions.csv`: 환자 × 폴드 × seed 예측
- `oof_ensemble.csv`: 환자별 seed 앙상블 예측
- `summary.csv`: seed 평균 MAE, seed SD, 앙상블 MAE, RMSE, R², Pearson, Spearman, 코호트별 MAE
- `selected_params.csv`, `training_log.csv`: 선택한 설정, 학습 기록

환자 ID가 들어 있으므로 승인된 비공개 저장공간에서만 공유합니다.

## 초기 결과 (7ch, 시험 묶음 5폴드 OOF, MAE)

| 비교군 | 입력 | seed 평균 | 앙상블 |
| --- | --- | --- | --- |
| 평균 예측 | 없음 | 2.772 | |
| B1 LEAPD v1 | 뇌파 | 2.783 (결정적) | |
| B1 LEAPD v2 | 뇌파 | 3.156 (결정적) | |
| B2 대역 파워 + SVR | 뇌파 | 2.706 (결정적) | |
| E4 재현 Ridge (참고) | 뇌파 | 2.776 (결정적) | |
| B3 EEGNet | 뇌파 | 2.719 | 2.664 |
| B4-0 CEEDNet | 뇌파 | 2.818 | 2.747 |
| B4-1 CEEDNet | 뇌파 + 나이 | 2.618 | 2.568 |
| B4-2 CEEDNet | 뇌파 + 나이 + 성별 | 2.524 | 2.460 |

딥러닝은 3 seed(0·1·2) 스크리닝 결과입니다. 10 seed 최종값과 통계 검정은 이후 반영합니다.
