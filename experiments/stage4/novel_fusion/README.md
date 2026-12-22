# MoCA Fusion 초기 실험 · 실행 및 분석 보고서

### CPU Only 실행 기록

기존 서버 코드가 있는 신뢰된 환경에서만 실행한다. 기존 Pod의 제한은 0.5 vCPU와 512,000,000 bytes다. 아래처럼 torch, BLAS, OpenMP와 worker를 모두 1로 제한했다. 기존 임상 모듈의 with_motor가 원래 지정한 두 원천의 버전과 SHA-256을 검사하고 age/sex/MoCA를 대조한다. MoCA는 행 검증에만 사용한다. 임상 MLP는 age z-score, 이진 sex, 훈련 코호트 안에서 표준화한 운동 점수, 결측 표시를 입력으로 사용했다. 운동 점수 결측 2명은 훈련 코호트 평균으로 대치한다. 신규 임상 성분 제거 및 재입력은 앞의 세 열만 쓴다. 초기 로컬 코드의 통합 평균 처리와 달리 이 처리를 전체 실험 전 일괄 적용했다. 기존 임상 예측·LEAD에는 변경이 없다.

비공개 새 작업 디렉터리에서 원래 임상 코드와 250개 checkpoint를 검증한다. 아래 경로의 code는 이 Git 저장소이며 deps에는 기존 실험의 scipy, scikit-learn, numpy, joblib, cloudpickle, threadpoolctl 버전을 격리 설치했다. 임상 검증에는 원래 임상 커밋을 보유한 /workspace/Medley_skkai가 필요하다. Python 최적화(-O)는 끈다.

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/deps:$PWD/code/src:/workspace/private/results/clinical_anchored_v1/test_deps"
R=code/experiments/stage4/novel_fusion
python -m pytest -q -p no:cacheprovider code/tests/test_novel_fusion.py
python "$R/verify_clinical.py"
A=(--private /workspace/private/results --clinical /workspace/private/raw/Clinical_Dataset.zip --motor motor.csv --workers 1)
python "$R/pilot.py" "${A[@]}" --out smoke01 --smoke-only
# smoke01 성공 확인 후
python "$R/pilot.py" "${A[@]}" --out trial01
python "$R/compare_pilot.py" trial01
```

comparison.csv에는 집계값만 기록한다. validation_shortlist.json은 후속 연구를 위한 validation MAE 기준 탐색 목록이며 독립 외부 검증을 의미하지 않는다. 학습에 쓴 환자가 다른 fold에서는 평가에 포함되므로 이 목록으로 기존 test 예측을 다시 선택하면 안 된다. 아래 일반 실행 예시는 새로운 디렉터리에서만 사용한다.

### 기존 결과를 보존하는 RunPod 전용 실행 경로

`pilot.py`는 기존 `run.py`의 적합 함수를 사용한다. 연구 서버에서는 기본 비교군의 불필요한 재학습을 막기 위해 아래 경로를 우선한다. 기존 임상 캐시와 Ridge 계수, Concat 체크포인트가 모두 필요하다. 체크포인트로 계산한 기존 5-seed Concat과 임상·EEG Ridge·잔차 Ridge 예측을 원래 OOF와 비교한 후 신규 3-seed 분석에는 7/17/27만 사용한다. 실제 자료에서 일치하지 않으면 재학습으로 대체하지 않고 종료한다.

```bash
# 아래 실행 절의 R, P, A 및 CPU thread 환경변수를 먼저 설정
python "$R/pilot.py" "${A[@]}" --out "$P/novel_pilot_7_v2" --workers 2
```

첫 fold의 seed 7에서 30개 조건과 4개 표현의 probe를 완료하고 결과 형태를 검사한 뒤 나머지 14개를 병렬 처리한다. 첫 셀의 테스트 성능은 실행 여부나 후보 선택에 사용하지 않는다. 전체 실행 없이 첫 셀만 점검하려면 별도 출력 폴더에 `--smoke-only`를 쓴다. `baselines.json`은 원래 비교군의 재검증용이다. `probe_summary.csv`는 fold×seed 지표의 산술평균이며 반복 관측을 독립 표본으로 해석하지 않는다. `diagnostics.csv`는 seed별 수정 절댓값이 10⁻⁶점보다 큰 비율, 수정 절댓값 평균, fallback 수, head 적합 시간 합계와 여러 모델이 공유하는 변환 시간을 구분한다. EEG 단독 모델의 차이는 단순히 임상 예측을 뺀 값이다. 복원 모델의 적합 시간 0은 이번에 새로 학습하지 않았다는 뜻이다. 부트스트랩은 앙상블 환자 예측을 대상으로 한다. `complete.json`은 전체 집계가 성공한 경우에만 생성된다.

베이스 feat/fusion-cross-attention @ 141db198287cef8fe94921edf91896ac4ea9f424. 기존 경로와 결과를 읽기만 한다. **CPU 7ch 초기 실험 15개 셀을 완료했다.** 아래 수치는 기존 docs/results/2026-12-12/ablation_0{1,2,3,4,5}* 및 fusion_5_vs_10seed.md의 보고값이다. 3-seed 신규 결과와 합산하지 않는다.

**로컬 검증** · Python 3.13, CPU PyTorch 2.11에서 신규 테스트 9개 통과. 컴파일 및 모듈 로딩 확인. 이후 Pod에서 Python 3.11.10과 PyTorch 2.4.1 CPU로 테스트 9개, 임상 체크포인트 250개 대조, 30조건의 fit 및 OOF 집계를 완료했다. 인공 환자 자료는 생성하지 않았다.

|모델|기존 7ch MAE|신규 파일의 이름|신규 결과|
|---|---:|---|---|
|임상 MLP 10-seed|2.4043|clinical|3-seed 평가 완료|
|EEG 단독 Ridge|2.5409 (사용자 제공)|eeg_ridge|3-seed 평가 완료|
|Concat Residual 10-seed|2.3382|concat_residual|3-seed 평가 완료|
|EEG 잔차 Ridge|2.3327|original_ridge|3-seed 평가 완료|
|PCA 및 채널 평균|—|pca_128/64/32, mean_pool|3-seed 평가 완료|
|임상 성분 제거 및 재입력|—|linear/ridge/mlp + _ridge 또는 _plus_clinical|3-seed 평가 완료|
|동일 폭 MLP의 목적함수 비교|—|original/linear/ridge/mlp + _mse/_mae/_huber/_gain|3-seed 평가 완료|

## 변경 파일과 사전 감사

- src/codl/fusion/novel.py에 투영, 임상 성분 제거, Ridge, 고정 구조 MLP, 이득 결정 규칙을 추가했다. 이 폴더의 config.json은 모든 모델 조합과 공통 설정, inputs.py는 캐시 검증, run.py는 실행, results.py는 지표와 통계, tests/test_novel_fusion.py는 계약 검증을 담당한다.
- 기존 experiments/stage4/cross_attention/run_fold.py의 load_study와 load_cache를 재사용한다. PR #4 210명(PD 110, Iowa 100)의 UID 기준 정렬, 레이블 범위, 7/20채널 순서, fold별 PD 71/17/22와 Iowa 63/17/20, test 1회를 검사한다. 실제 ID·레이블 값의 원자료 정확성은 별도 확인 대상이다.
- 기존 cross_attention/clinical_crossfit.py의 main과 inner_folds는 각 train 134명 안에서 cohort 층화 4-fold(seed 7)를 만든다. fit 내부 stop에서 epoch를 고르고 fit 전체로 다시 학습해 held에 예측한다. inputs.check_tokens가 fit/held 집합을 재계산하고 원래 membership, hidden, validation/test 예측, seed 순서, 캐시 해시를 확인한다. 훈련에는 이 OOF만 허용한다. 분할 불일치 시 종료하며 in-sample 대체 경로가 없다. 저장된 인덱스만으로 과거 학습의 모든 내부 동작을 증명할 수 없다. 외부 clinical.py의 with_motor에 target이 전달되므로 식별자 대조 외 표적 사용 여부, 운동 척도·시점·결측 처리와 캐시 생성 이력은 연구 서버에서 확인해야 한다.
- 기존 cross_attention/data.py:load와 동일한 좌표별 train 평균·모표준편차, 상수 나눗값 1. 임상 hidden [210,10,8]과 EEG [210,C,128]에 적용한다. 원점수 a=10개 예측 평균, r=y−a, s=max(std_train(r),10⁻⁶). 신경망은 r/s를 학습하고 추론 시 s를 한 번 곱한다. Ridge는 원점수 잔차다. 기존 캐시가 없으면 승인된 원래 환경에서 clinical_crossfit.py로 생성한 산출물이 필요하다. 이 스크립트는 비공개 clinical 모듈 없이 원본 MLP를 재구축하지 않는다.

## 실행

Python 3.10 이상, 기존 연구 환경의 NumPy, SciPy, scikit-learn, PyTorch 및 테스트용 pytest를 사용한다. Git 루트에서 Linux bash 예시다. 임상 ZIP은 압축 해제 디렉터리도 가능하다. P는 기존 결과 부모 폴더다.

- P/unified_fusion_210/lead_features/manifest.json과 lead_leapd_7, lead_common_20 각각의 features_all.npz. 기존 load_study가 두 파일을 함께 검증하므로 7ch 학습에도 두 캐시가 필요하다.
- P/unified_fusion_210/clinical_mlp/fold{1..5}/의 summary.json, membership.npz, hidden.npz. summary의 files에 두 npz 해시가 필요하다.
- P/clinical_anchored_v1/clinical_fold{1..5}/의 tokens.npz 및 manifest.json.
- 원본 임상 패키지에는 clinical/clinical_features.csv, labels/targets.csv, splits/fold_assignments.csv가 있어야 한다. 추가 --motor CSV는 기존 임상 모델과 같은 운동 점수 원자료에서 subject_uid,motor 열로 제공한다. 210명당 1행, 결측은 NaN. 기존 패키지의 age/sex만으로 운동 점수를 추정하지 않는다. 신규 변환용 결측은 코호트별 train 평균으로 채우고 probe는 관측값만 사용한다. 기존 임상 anchor 자체는 변경하지 않는다.

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
P=/workspace/private/results
R=experiments/stage4/novel_fusion
A=(--private "$P" --clinical /workspace/private/Clinical_Dataset.zip --motor /workspace/private/motor.csv)
python -m pytest -q tests/test_novel_fusion.py
python "$R/run.py" "${A[@]}"
# 위 무학습 검증 통과 후, 아래 각 명령은 새 출력 경로를 사용한다.
python "$R/run.py" "${A[@]}" --fit --out "$P/novel_pilot_7"
for ch in 7 20; do
  python "$R/run.py" "${A[@]}" --fit --stage expanded --channels "$ch" \
    --pilot-dir "$P/novel_pilot_7" --out "$P/novel_expanded_$ch"
done
```

기본 CPU, GPU는 --device cuda를 명시한다. 출력 폴더는 Git 외부의 승인된 비공개 경로만 사용한다. 기존 경로가 있으면 중단한다. 환자 파일과 로그를 Git에 추가하지 않는다. PowerShell에서는 $env:PYTHONPATH="src"로 지정하고 동일한 python 명령에 각 경로 인자를 직접 전달한다.

## 실험 및 수학적 검토

**1. 압축** · z는 훈련 좌표 통계로 표준화한 896차원 EEG다. unwhitened PCA를 train에서 한 번 적합해 앞 k축을 사용한다. 중심화 행렬의 rank≤min(134−1,896)=133이므로 512/256은 수학적으로 불가능하다. 128/64/32도 실측 수치 계급이 부족하면 infeasible로 기록한다. train PCA 대신 전체 표본 PCA, 영벡터 패딩, 반복 환자 복제는 사용하지 않는다. 채널 평균은 [C,128]의 첫 축 평균이다. 각 조건은 동일한 Ridge, α=logspace(−1,5,13), validation MAE 선택이다. PCA 축 재표준화는 하지 않는다. 기저 계수 수는 감독학습 파라미터와 따로 기록한다. 비교 대상인 Concat의 학습형 128→32 투영은 임상 입력과 손실도 달라 압축 단독 효과로 볼 수 없다.

**2. 임상 성분 제거** · 표준화한 c=(age, sex, motor)에서 train EEG를 예측하는 g에 OLS, Ridge(α=1), tanh MLP(3→16→D, L2=1)를 사용한다. U=Z−g(c), 검증·테스트는 train g를 그대로 쓴다. U의 추가 재표준화는 하지 않는다. 원본과 U의 Ridge, MLP를 비교하고 [U,c] Ridge로 임상 재입력을 검사한다. OLS의 훈련 선형 직교성만 보장된다. 비선형 변환은 train 과적합으로 train/평가 분포가 달라질 수 있다. probe는 train 적합 후 test에서 age/motor Ridge MAE·R², sex logistic AUC를 평가한다. 성능 하락은 해당 probe가 복원하는 정보의 감소로 해석한다. 통계적·인과적 독립성을 뜻하지 않는다.

**3. 학습 목표** · G(d)=|r|−|r−d|를 최대화하면 첫 항이 상수여서 MAE 최소화와 동일하다. 따라서 이를 별개 손실로 세지 않는다. 신규 gain은 연속 보정 대신 인접 이동의 효용을 학습하는 제약된 순서형 모형이다.

- dⱼ=−2,…,2, 간격 h=0.5, gⱼ=(|r−dⱼ|−|r−dⱼ₊₁|)/h. 값은 [−1,1]이다.
- 같은 scalar head의 점수 q=s·f(x)에서 pⱼ=σ((q−(dⱼ+dⱼ₊₁)/2)/0.5). (1+gⱼ)/2를 soft label로 평균 BCE를 학습한다. q 하나로 모든 threshold를 묶는다.
- 추론 시 Σⱼ<ₖ h(2pⱼ−1)−0.1|dₖ|가 최대인 행동을 선택한다. 무보정과 동점이면 0이다. 이동 비용은 작은 이득에 대한 보류를 유도한다. 비용 없이 정확한 조건부 이득을 알면 격자 MAE 최적화로 돌아간다. 이 방식의 차이는 공유 순서형 대리손실, 유한 행동 공간과 이동 비용이다. 독립적인 이론적 최적성이나 성능 향상을 주장하지 않는다. 후속 절제는 격자 반올림 MAE, 이동 비용 제거, 보정 한계 변경이다.

**4. 2×2** · baseline=original_huber, A=original_gain, B=linear_huber, C=linear_gain. 기존 SmoothL1(β=1)을 기준 손실로 사용한다. 네 모델 모두 D→64→32→1, GELU, dropout 0.2, AdamW lr 0.0003, wd 0.001, batch 16, clip 1, 최대 100 epoch, patience 12다. 기존 토큰 평균용 ResidualMLP와 다른 평탄화 head를 의도적으로 네 칸에 공유한다. 기존 Concat은 ResidualFusion(attention=False)을 그대로 사용한다. seed별 validation MAE가 임상보다 나아지지 않으면 기존처럼 임상으로 복귀한다. Ridge에는 이 복귀를 적용하지 않는다. 실험 3의 MSE/MAE/Huber는 같은 연속 출력이고 gain은 결정 규칙도 바뀌므로 그 차이를 손실만의 효과로 단정하지 않는다.

## 결과 읽기와 다음 단계

- pilot은 7/17/27, expanded는 7부터 97까지 10간격이다. 임상 anchor는 항상 10개다. 결정론적 기준선 반복은 독립 표본이 아니다. expanded는 각 외부 fold의 pilot fits.json에서 3개 seed validation MAE 평균으로 보정 후보 하나를 고른다. 임상·EEG·Concat·잔차 Ridge와 2×2는 유지한다. 20ch에도 각 fold의 7ch 선정을 고정한다. validation_selected는 fold별 선택 절차의 OOF 성능이며 서로 다른 선택 모델을 한 고정 모델의 성능으로 부르지 않는다.
- manifest.json에 코드·입력 해시와 버전을 저장한다. fold별 seed별 fits.json, predictions_private.csv에는 검증·테스트 예측, 원점수 정답, 임상 기준값, 보정량을 남긴다. EEG 단독의 보정 열은 임상값 대비 산술 차이다. folds.csv와 seeds.csv는 개별 지표, ensemble_private.csv는 환자별 seed 평균, summary.json은 앙상블·seed 평균과 모집단 SD 및 2×2 차이, paired.csv는 네 기준 대비 MAE 차이와 CI다. dimension은 EEG 또는 연결 입력 폭이며 Concat은 EEG 원래 폭을 기록한다. parameters는 새로 적합하는 계수와 절편 합계로 동결된 임상·LEAD를 제외한다.
- probes.json은 fold별 probe, issues.json은 불가능 조건·경고·실패 내역이다. 일부 fold가 빠지면 해당 고정 모델의 전체 OOF 지표를 내지 않는다. 확장 단계의 선택 모델 중 일부 fold에서만 선택된 이름도 incomplete에 표시될 수 있다. 검증 실패 시 문제를 확인한 후 새 폴더에서 다시 실행한다.
- 210명 고정 OOF 예측의 환자 단위 paired bootstrap 10,000회 percentile 95% CI를 사용한다. Δ=모델−비교군이라 음수가 개선이다. 재학습 분산이나 다중 탐색 보정은 포함하지 않는다. 학습이나 후보 선정에 test 지표를 사용하지 않는다.
- 다음 판단은 ① PCA 손실 대 채널 평균 손실 ② probe 감소와 MoCA 개선의 동시 발생 ③ gain의 fallback 비율과 환자별 초과 보정 ④ C−B−A+baseline 상호작용 순으로 한다. 압축 손실이 크면 전극별 계수 규제, probe만 낮아지면 부분 제거 U=Z−ρg(c), gain이 과도하게 보류하면 비용과 격자를 validation에서만 재검토한다. 실행 후 기준 Ridge 대비 개선은 확정되지 않았다.
