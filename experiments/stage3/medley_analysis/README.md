# MEDLEY v3 · 20채널 EEG 보정 분석

[계획](MEDLEY_analysis_plan.md) · [실험표](MEDLEY_analysis_matrix.md) · [전체 대응 비교](results/comparisons.csv) · [구간·fold](results/subgroups.csv) · [상관](results/associations.csv) · [보정 방향](results/mechanism.csv) · [개선 상위군](results/profile.csv)

## 210명 고정 OOF 재평가

임상 앵커에 EEG Residual Ridge를 더했을 때 평균 절대오차가 0.0277점 감소했다(1.15%, dz 0.0364, 95% CI −0.0763~0.1310, 양측 p 0.5994, Holm 1.000). 개선 94명(44.8%), 악화 116명, 동률 0명이다. G 중앙값은 −0.0476점, 10~90백분위는 −0.7667~0.8502점이다. 우월성이나 동등성을 판정할 수 없다.

모델|전체 MAE|PD-EEG 110|Iowa 100|임상 대비 감소
---|---:|---:|---:|---:
Clinical|2.4043|2.0468|2.7976|0
EEG|2.6340|2.3453|2.9515|−0.2297
Residual Ridge|2.3766|1.9966|2.7946|0.0277
Fixed|2.3778|1.9681|2.8285|0.0265
Fixed Group|2.3755|1.9853|2.8047|0.0288

Fixed Group의 Ridge 대비 차이는 0.0011점(95% CI −0.0641~0.0663)이다. 기존 17종 표의 채널 구성이 다른 모델은 제외했다. 동일 구조를 새로 적합한 결과는 후속 E01에 속한다.

![Patient bootstrap 95% intervals for MAE reduction and spectral associations](results/figure.png)

[편집용 SVG](results/figure.svg). A는 임상 MAE에서 Ridge 융합 MAE를 뺀 값이다. B는 세타/알파와 각 변수의 순위 상관이다. 가로선은 환자 bootstrap 95% CI이며 다중비교 보정은 표의 Holm 열에만 적용했다.

## 누구의 오차가 줄었나

- 5개 fold의 평균 G는 0.0982, 0.0568, 0.0878, −0.1089, 0.0047점이었다. 환자 구성이 다르므로 이를 개인별 반복 안정성으로 해석할 수 없다.
- 개선 상위 53명은 나머지 157명보다 초기 절대오차 평균이 컸다(3.78 대 1.94점). 세타/알파 중앙값은 1.44 대 0.63이었다. 전체에서 초기 절대오차와 G의 ρ는 0.323이지만 G 수식에 초기 오차가 포함된다. 연령·운동점수·EEG 단독 오차와 G의 관계는 Holm 보정 후 유의하지 않았다.
- 임상 과대예측 102명은 76.5%가 정답 방향으로 이동했고 평균 G는 +0.419점이었다. 과소예측 108명은 24.1%만 정답 방향으로 이동했고 평균 G는 −0.342점이었다. 전체 방향 일치율은 104/210이다. 방향 일치와 실제 개선은 과보정 때문에 다를 수 있다. 실제 점수와 잔차를 이용한 구분은 사후 해석용이다.

## 신경생리 해석의 범위

세타/알파가 높을수록 MoCA가 낮고(ρ −0.345), 보정도 더 음의 방향이었다(ρ −0.736, CI −0.796~−0.660, Holm 0.015). 두 코호트에서도 보정 상관은 같은 방향이었다(PD −0.673, Iowa −0.659). 상대 세타와 델타는 하향 보정, 상대 알파는 상향 보정과 연결됐다. 그러나 세타/알파와 임상 잔차의 관계는 ρ −0.223, Holm 0.122였고 G와는 ρ 0.102, Holm 1.000이었다. 서파화 가설과 일부 방향은 맞지만 과대예측을 안정적으로 식별하거나 오차를 줄인다는 증거는 부족하다. LEAD가 어떤 특성을 인코딩하고 실제 사용하는지는 E07·E08이 남아 있다.

## 재현

비공개 v3 Baseline AB 배포본의 team.py, b2_spectral.py, 전처리 README와 17종 보고를 확인했다. team_v3_20ch의 환자 키, 시험 fold, 코호트, 정답, 임상 앵커를 AB_v3_OOF_210과 대조했다. clinical_raw_210은 AB_v3_results_private의 reproduction/kit에서 읽는다. 환자별 파생량은 메모리에서만 계산했다. V8에서 난수 초기값 20261223을 사용했고 원본 순서를 유지한다. 승인된 비공개 작업 경로에서 실행한다.

```sh
node analysis.mjs team_v3_20ch.csv clinical_raw_210.csv spectral_features_20ch.csv AB_v3_OOF_210.csv new_results
python figure.py
python smoke.py
python features.py verified.npz private_output
```

최종 후보는 첫 CSV 끝에 동일 환자의 예측 열을 추가하고 마지막 인수로 열 이름을 준다. 새 비교군이 포함되면 Holm 묶음도 늘어난다. figure.py는 배포 results의 Ridge 그림을 그린다.

features.py는 원본 ZIP 로더가 아니다. 승인된 환경에서 정렬·이력 검증한 NPZ가 필요하다. uid, cohort, y는 210행, lead는 210×20×128, spectral은 210×특징, role은 5×210(0 train, 1 val, 2 test), clinical은 5×210×4(연령·성별·운동·결측, 기존 fold별 전처리), anchor는 5×210, hidden은 5×210×폭이다. 앵커 SHAP 선택 입력 w0~w2는 fold×seed×입력×출력, d0~d2는 fold×seed×출력인 ReLU 2은닉층 가중치다. 예측 일치를 확인한 경우만 사용한다. 비공개 결과 폴더를 Git에 넣지 않는다.

## 후속 실행

[복원 검증과 20채널 추가 분석 결과](results/track/RECOVERY.md)에서 임상 체크포인트 및 LEAD 결합, matched Ridge, 신경생리 probe, 채널 제거, 추가 표현 비교 결과를 확인할 수 있다. 기존 features.py는 초기 설계용이며 실제 실행에는 guard의 스크립트를 사용했다.
