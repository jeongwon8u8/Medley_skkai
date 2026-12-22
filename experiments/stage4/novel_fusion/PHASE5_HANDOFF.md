# Fixed Main + Clinical Group Regularization · 검증팀 인계

**식별자 fixed_group, 기본 7ch, 민감도 확인용 20ch.** 일차 비교는 같은 앵커와 EEG 주효과를
사용한 Residual Ridge, 이차 비교는 Fixed Main + 공유 패널티다. [연구 결과](PHASE5_RESULTS.md).
선정 규칙 커밋 d031c1eca7ac940b0068cc6501b8be97c38459d3. 검증 단계에서 후보군을 다시 고르지 않는다.

## 확정한 적합 순서

1. 훈련·검증 분할과 환자 키 정렬을 고정한다. 훈련 환자의 임상 앵커는 해당 환자를 제외한
   4-fold 교차 적합 예측이다. 검증·추론에는 대응하는 훈련 10-seed 임상 앙상블을 사용한다.
   임상 모델의 결측 표시는 유지한다. 곱 항에는 3개 변수만 사용한다.
2. 훈련 통계로 좌표별 EEG 표준화, 나이 표준화, 코호트별 운동 점수 표준화와 결측 평균 대치,
   곱 항용 세 열 재표준화를 적용한다. EEG 주효과에는 좌표 전체를 사용한다. PCA 8축의 훈련
   표준편차를 1로 맞춘 뒤 PC별로 age, sex, motor 순으로 곱하고 훈련 평균을 뺀다.
3. 훈련 잔차 y−b에 Ridge를 적합한다. α₀ 후보는 numpy.logspace(-1,5,13)이다.
   검증 MAE 최소의 첫 항목을 택하고 절편과 계수를 고정한다. 검증 자료를 섞어 다시 적합하지 않는다.
4. 훈련 잔차에서 방금 적합한 주효과와 절편을 빼고 남은 값에 상호작용 24계수를 적합한다.
   공유 t는 30, 300, 3000 순으로 비교한다. t를 고정하고 (1,1,1), (1/3,1,3), (1,3,1/3),
   (3,1/3,1) 순으로 블록 배율을 비교한다. 두 단계 모두 검증 MAE가 최소인 첫 항목이다.
   과거 Fold의 숫자를 새 데이터에 유리하게 골라 적용하지 않는다. 예측은 연속값으로 유지한다.
5. 별도 검증에서는 이미 학습한 번들을 쓰는지, 위 고정 절차를 독립된 개발 표본에서 다시
   적합하는지 먼저 명시한다. 1차 평가지표는 동일 환자에서 후보와 Ridge의 절대오차 차이 평균이다.
   가중치·전처리·채널 순서·비교군·통계 계획과 예측 해시를 고정한 뒤 평가 라벨을 한 번만 공개한다.

## 재학습 없이 사용하기

승인된 비공개 백업의 full/locked_fusion/7ch_fold1.npz 등 10개 파일은 각 Fold용 Fusion 모델이다.
환자 키나 임상·LEAD 모델 가중치를 내장하지 않는다. 모든 자료는 같은 환자 순서로 정렬한다.
기존 210명의 OOF 재현에는 해당 환자를 평가에만 사용한 Fold 파일과 그 Fold의 임상 예측만
사용한다. 다섯 Fold를 무조건 평균하면 기존 환자 평가에 훈련 환자가 섞인다.

- 7ch 순서는 P8 CP1 CP2 P6 O2 P4 F4다. 20ch는 run_fold.CHANNELS[20]을 사용한다.
- eeg는 원본 LEAD 캐시 [N,C,128], clinical은 [N,3] 순서 나이, F=0/M=1, 원래 운동 점수(NaN 허용).
- groups는 [N]으로 pd_eeg 또는 iowa다. anchor는 동일 Fold 임상 앙상블의 MoCA 단위 예측 [N]이다.
- 새 코호트의 운동 점수 척도 대응이 검증되지 않아 score는 미등록 코호트를 거부한다.
  기존 코호트로 잘못 표시하거나 평가 표본 전체로 재표준화하지 않는다. 외부 검증 담당자가
  평가 전에 별도 개발 자료에서 척도 대응 및 결측 정책을 문서화해야 한다.

저장소 src와 experiments/stage4/novel_fusion을 PYTHONPATH에 추가한 뒤 다음 함수를 호출한다.

```python
from phase5_export import score

prediction, main, interaction = score(
    path, eeg, channels, clinical, groups, anchor
)
ridge_reference = anchor + main
```

score는 기존 저장 형식의 원본 EEG 캐시를 입력으로 받는다. 학습 코드를 가져오거나
새 자료에서 최종 구조만 시험할 때는 phase5_lock.fit_fixed_group(x,c,r_train,r_validation)을
사용한다. x,c는 inputs.prepare의 해당 fold 출력에서 train,validation 순으로 모은 행이다.
r_train과 r_validation은 각각 y−b다. 반환된 state는 같은 방식으로 전처리한 입력에
codl.fusion.montage.predict로 적용한다. 두 API의 원본 입력과 표준화 입력을 혼용하지 않는다.

## 전체 재현

Python 3.13, PyTorch 2.11 CPU, NumPy 2.1.3, SciPy 1.16.3, scikit-learn 1.8.0.
이전 승인 백업에서 private/results, private/raw/Clinical_Dataset.zip, motor.csv를 복원한
새 작업 위치에서 실행한다. REPO는 저장소 절대 경로, PILOT은 최초 comparison.csv 경로다.
공유 Git 폴더에 개인 출력이 생기지 않도록 주의한다.

```bash
export PYTHONPATH="$REPO/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
R="$REPO/experiments/stage4/novel_fusion"
python -m pytest -q "$REPO/tests/test_novel_fusion.py" "$REPO/tests/test_structured.py" "$REPO/tests/test_phase3.py" "$REPO/tests/test_phase4.py" "$REPO/tests/test_phase5.py"
A=(--private private/results --clinical private/raw/Clinical_Dataset.zip --motor motor.csv)
python "$R/phase5.py" "${A[@]}" --out smoke --smoke
python "$R/phase5.py" "${A[@]}" --out full
python "$R/phase5_export.py" . full
python "$R/phase5_lock.py" . full
python "$R/phase5_history.py" "$PILOT" full phases_1_to_5.csv
```

첫 smoke의 검색 로그 열 불일치를 수정하고 원본 실패 기록을 별도 보존했다.
성공한 smoke와 본실험의 첫 Fold 탐색 기록이 일치했다. 모든 후보의 저장 계수를 재로딩하고,
최종 10개 번들을 원본 캐시로 재생했다. 마지막으로 저장된 Ridge α를 전달하지 않고
훈련·검증 자료로만 단독 절차를 재실행해 예측과 두 보정 성분의 최대 차이 1e−6 미만을 확인했다.
모든 모델은 연구용이다. 210명 전체로 재적합한 단일 배포 가중치나 외부 검증 결과는 없다.
