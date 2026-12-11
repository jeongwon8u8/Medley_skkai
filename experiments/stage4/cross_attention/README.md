# Cross-Attention Fusion for MoCA

Use the original PR #4 210-subject cohort and its fixed train/validation/test assignments. Run from the repository root with Python, NumPy and PyTorch. Keep private inputs outside the checkout. Supply both Frozen LEAD archives extracted from the team's approved compare.zip and the original Clinical_Dataset.zip (or its extracted directory).

```sh
export PYTHONPATH=src
python experiments/stage4/cross_attention/run_fold.py \
  --clinical /workspace/private/Clinical_Dataset.zip \
  --cache7 /workspace/private/frozen/lead_leapd_7/features_all.npz \
  --cache20 /workspace/private/frozen/lead_common_20/features_all.npz
```

By default the runner validates the input contract only. Add `--fold 1 --smoke` to check forward and backward on one real training batch without updating weights. Use `--channels 7|20` and `--direction eeg_to_clinical|clinical_to_eeg` to choose the configuration. An explicit fold without the smoke flag trains and evaluates only that fold. The runner reports aggregate test metrics for train-mean, EEG Ridge, Clinical Ridge, concatenation Ridge, and the provisional Age/Sex tokenizer model, on identical patients.

## Tokenizer interface

A clinical module accepts a batch and returns [B, K, clinical_width]. The provisional module tokenizes standardized age and binary sex separately. A future fold-specific MLP adapter should apply each member's original clinical preprocessing and expose the ten frozen hidden vectors as [B, 10, 8]. Pass that adapter as clinical_encoder and set clinical_width=8 when constructing CrossAttentionMoCA. Build the adapter and select its artifacts in run_fold.py at the current AgeSexTokenizer construction sites. The attention, pooling and regression head are unchanged by this interface. Within outer train, use a leakage-safe protocol for generating supervised clinical representations. Preserve seed order and keep outer validation/test outside all clinical fitting. Do not reuse the provisional runner's scaled input for checkpoint-specific preprocessing without reconciling the two contracts.

The direction names indicate query then key/value. Multiple key/value tokens are required. The attention output adds back the query embedding, followed by layer normalization, mean pooling over query tokens, and one regression value per subject.

## 원본 데이터 반입 및 검증

Pod의 영구 볼륨에 있는 `/workspace/private/`에 팀이 승인한 원본 두 ZIP을 그대로 올립니다. Windows에서 직접 SSH 명령 없이 전송하려면 Runpod Console의 Pods → 해당 Pod → Connect에서 현재 Direct TCP SSH 주소와 포트를 확인하고, WinSCP에서 SFTP 및 등록된 공개키에 대응하는 개인키를 사용합니다. 원격 폴더를 `/workspace/private/`로 열고 ZIP 두 개를 끌어 놓습니다. 이 Pod는 SSH로 구성되어 있습니다. 개인키를 프로젝트나 채팅에 넣지 않습니다.

저장소 루트에서 이 순서로 실행합니다. 준비 도구는 기존 워크플로의 SHA-256 두 개를 먼저 확인하고, 두 LEAD 캐시와 임상 CSV 세 개만 임시 디렉터리에 풉니다. 환자 UID, 채널 순서, 특징 shape, 5-fold 배정을 확인한 뒤에만 `verified_c0`를 만듭니다.

```sh
export PYTHONPATH=src
python experiments/stage4/cross_attention/prepare_data.py
python experiments/stage4/cross_attention/run_fold.py \
  --clinical /workspace/private/verified_c0 \
  --cache7 /workspace/private/verified_c0/frozen/lead_leapd_7/features_all.npz \
  --cache20 /workspace/private/verified_c0/frozen/lead_common_20/features_all.npz \
  --fold 1 --smoke
```

다른 채널 수 및 방향은 동일 명령에 `--channels`와 `--direction`을 지정해 검증합니다. Smoke Test는 train 배치로만 Forward/Backward를 확인하며, optimizer 업데이트와 test 평가는 실행하지 않습니다.

## 추후 비교 후보

현재 EEG→Clinical, Clinical→EEG는 독립 실행합니다. 추후 동일 환자의 두 방향을 병렬로 계산하고 각각 풀링한 표현을 결합해 하나의 회귀 head로 학습하는 Parallel Bidirectional Fusion을 비교할 수 있습니다.

## 공통 Fusion 비교

현재 두 단방향 모델은 원래 구현을 그대로 사용합니다. 새 모델은
`src/codl/fusion/multimodal.py`에 있습니다. 공통 입력은
EEG `[B,C,128]` (C=7 또는 20)과 임상 모듈이 반환하는 `[B,K,D]`입니다.
Age/Sex는 K=2, D=32이고, 추후 MLP 어댑터는 K=10, D=8을 반환할 수
있습니다. 후자는 시드별 hidden을 사용하는 표현 수준 결합이며 기존
시드별 MoCA 스칼라 예측 평균과 다릅니다. 현 CLI는 Age/Sex를 사용합니다.
향후 fold별 MLP 어댑터와 전처리·cross-fitting을 `make_model()` 및 입력
준비 단계에 연결하고, 모든 Fusion 연산은 그대로 재사용합니다.

EEG와 임상 토큰을 폭 H=32로 투영한 결과를 E, C라고 하고, 각 토큰 축
평균을 e, c라고 합니다. 모든 최종 출력은 환자당 MoCA 하나인 [B]입니다.

| 방법 | 수식과 중간 shape |
|---|---|
| EEG → Clinical | mean(LN(E + MHA(E,C,C))) [B,H]. Attention [B,4,C채널,K]. |
| Clinical → EEG | mean(LN(C + MHA(C,E,E))) [B,H]. Attention [B,4,K,C채널]. |
| Parallel Bidirectional | 위 두 경로를 동일 투영 토큰에서 별개 Attention으로 계산. 각 [B,H]를 연결해 [B,2H]를 공동 선형 회귀에 전달. 두 Attention 행렬을 별도로 반환. |
| Concat MLP | concat(e,c) [B,2H] → Linear → GELU → Linear. |
| GMU | g=sigmoid(W[e;c]+b) [B,H]. g·tanh(e)+(1−g)·tanh(c) → 선형 회귀. Gate와 환자 정렬 행 번호는 비공개 결과 폴더의 NPZ에 저장. |
| FiLM | 임상 c에서 생성한 scale과 shift를 학습 가능한 채널별 계수로 확장해 [B,C채널,H]로 만듦. E+scale·E+shift를 채널 평균한 뒤 선형 회귀. 임상 투영 head를 0으로 초기화하여 시작 시 항등 변환. |
| LMF | 두 투영의 [B,r,H] 인자를 원소별 곱하고 rank 축 합을 sqrt(r)로 나눔. [B,H]를 회귀 head에 전달. r 기본 4, 허용 1–8. |
| Prediction mean / weighted | 두 모달리티의 개별 head가 각각 [B]를 출력하고 각각의 MSE로 학습. w·yEEG+(1−w)·yClinical. 단순 평균은 w=0.5, 가중 평균은 validation MAE로 0.05 간격의 고정 w 선택. 선택된 w를 checkpoint 상태·메타데이터와 validation 로그에 기록하고 Test에서 그대로 사용. |

공통 기본 학습 예산은 AdamW, 학습률 0.001, batch 16, 최대 30 epoch,
validation MAE patience 5, seed 7입니다. Prediction-level 두 모델의 Loss는
EEG-only와 Clinical-only head MSE의 산술평균입니다. 나머지 7개 모델은
Fusion 출력의 MSE를 사용합니다. LMF rank와 채널별 파라미터를
포함한 실제 trainable count를 출력합니다. 동일 hidden 폭에서 구조 자체의
복잡도가 다르므로 parameter-matched 보조 비교에서는 LMF rank를 1로,
Parallel 폭을 24로 먼저 낮추는 등의 설정을 validation 계획에 미리 적습니다.

### 실제 데이터 준비 후 실행 순서

앞 절의 데이터 검증과 실제 train-batch Smoke Test를 먼저 통과해야 합니다.
저장소 루트에서 다음 두 단계로 실행합니다.

```sh
export PYTHONPATH=src
python experiments/stage4/cross_attention/run_fusions.py validate \
  --clinical /workspace/private/verified_c0 \
  --cache7 /workspace/private/verified_c0/frozen/lead_leapd_7/features_all.npz \
  --cache20 /workspace/private/verified_c0/frozen/lead_common_20/features_all.npz \
  --out /workspace/private/fusion-cv-seed7
```

후보와 예산은 plan.json에 저장됩니다. 9개 Fusion 모델을 7ch와 20ch에서
독립적으로 학습합니다. 모델별 각 fold에서 validation MAE가 가장 낮은
checkpoint를 선택하고, 입력과 checkpoint의 SHA-256을 validation_lock.json에
기록합니다. 기본 실험 수는 9개 모델 × 2개 채널 구성 × 5개 fold = 90개입니다.

## 동일 조건의 모델별 5-fold OOF 평가

위 명령에서 `validate`만 `compare-oof`로 바꾸고 동일한 입력과 출력
경로를 사용합니다. 사전에 선언된 각 모델·채널 조합의 선택된 checkpoint를
해당 5개 outer test fold에서 한 번씩 평가합니다. 별도의 fold별 승자 선택
단계는 없습니다. 입력과 checkpoint의 SHA-256, Git 커밋, 후보 목록,
공통 예산이 validation 산출물과 일치해야 합니다.

`model_oof_test/`에는 모델·채널 조합별 CSV와 `report.json`이 저장됩니다.
CSV 열은 subject_uid, cohort, fold, moca, prediction, absolute_error입니다.
모든 CSV는 정렬된 동일 UID 순서를 사용하며 각 환자는 모델마다 한 번
등장합니다. 환자별 결과는 Git 밖의 비공개 경로에 보관합니다. 같은 결과
경로에서는 Test를 재실행할 수 없습니다. Test 결과를 구조, 시드,
하이퍼파라미터의 변경 또는 재선택에 사용하지 않습니다.

보고서는 7ch와 20ch를 나눠 전체 210명, PD-EEG 110명, Iowa 100명의
MAE·RMSE·R²·Pearson·Spearman 및 모델 쌍별 오차 차이(첫 모델 − 둘째 모델)를
기록합니다. Wilcoxon은 0 차이를 제외하고 동률에는 평균 순위를 부여하며,
관측 절대차를 고정한 양측 정확 부호 순열 확률을 사용합니다.
Holm 보정은 채널 수와 코호트 집단별로 모든 모델 쌍에 적용합니다.
Bootstrap은 환자별 두 모델 오차를 한 쌍으로 10,000회 복원 추출하는
percentile 95% 구간이며 시드는 7입니다. 이 구간은 학습을 반복했을 때의
변동을 포함하지 않습니다.

### 학습 연산의 구조별 차이

9개 모델은 AdamW, 동일 학습률과 배치, 최대 epoch, patience, validation
MAE 체크포인트 규칙을 공유합니다. Prediction-level의 두 단일 모달
head는 기존대로 각 head의 MSE를 평균해 역전파하며, 나머지는 Fusion
출력의 MSE를 사용합니다. Prediction weighted의 고정 가중치는 validation
MAE로만 선택합니다. 기존 Ridge·Residual·Clinical-Guided Selection 원본은
Ridge 적합 및 내부 cross-fitting 등 다른 학습 규칙을 사용하므로 이 공통
9종 비교 범위에 포함하지 않습니다.

Age/Sex 토크나이저를 유지합니다. 10시드 MLP는 임상 토큰 인터페이스만
보존하며 재학습하거나 이 비교 모드에서 활성화하지 않습니다.

## 코드 무결성 및 중단 복구

실행 전 커밋된 깨끗한 작업 트리가 필요합니다. 두 단계 모두 Git 상태,
HEAD 및 핵심 소스 SHA-256, 임상 입력·특징 캐시의 SHA-256을 확인합니다.
OOF 시작 전 모든 checkpoint의 SHA-256을 확인합니다. 비교 프로토콜은
9개 모델, 7ch 및 20ch, 고정 5-fold, seed 7, 폭 32, LMF rank 4,
최대 30 epoch와 patience 5로 고정돼 있습니다.

중단된 단계는 같은 파일 경로, 장치 및 결과 디렉터리로 기존 명령을 다시
실행하고 `--resume`을 붙입니다. Validation은 fold × 채널 × 모델별로
checkpoint, validation 결과 및 해시 완료 기록을 디렉터리 단위로 원자적으로
공개합니다. 기존 완료 항목은 계획과 파일 해시가 일치하면 건너뜁니다.
OOF는 모델·채널·fold별 예측, 행 번호, checkpoint 해시를 비공개
`.oof_progress/`에 같은 방식으로 저장합니다. 공개 완료 기록이 쓰이기
전 프로세스가 중단된 작업만 다시 실행될 수 있습니다.

`model_oof_test/`는 전체 fold의 예측과 환자 단위 통계 계산이 모두
성공한 뒤 한 번에 생성됩니다. 완료된 fold를 보존한 채 보고서 생성만
재개할 수 있으며, 최종 디렉터리가 존재하면 `--resume`으로도 재평가할
수 없습니다. 저장된 해시나 실행 설정이 다르면 기존 결과를 덮어쓰지 않습니다.

## Clinical-Anchored 실험

`train.py`와 `evaluate.py`가 새 기본 실험 진입점입니다. LEAD 캐시와
이전 Clinical MLP 상태는 `/workspace/private/results/unified_fusion_210/`에서
읽습니다. 이전 9종 비교 파일은 기존 연구의 데이터·통계 함수와 재현 경로에
필요해 보존합니다. 새 모델 경로에서는 AgeSexTokenizer를 호출하지 않습니다.

프로젝트 루트에서 아래 순서로 실행합니다. 작업 결과는 Git 외부의
`/workspace/private/results/clinical_anchored_v1/`에 저장합니다.

```sh
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python experiments/stage4/cross_attention/clinical_crossfit.py
python experiments/stage4/cross_attention/train.py --smoke
python experiments/stage4/cross_attention/train.py
python experiments/stage4/cross_attention/evaluate.py
```

환자 단위 outer fold 5개를 유지하고 outer Train에 cohort-stratified 4-fold
cross-fitting을 적용합니다. Inner early stopping은 inner fit을 한 번 더 나눈
부분집합에서 수행합니다. Held 환자, outer Validation, outer Test는 이
단계의 적합에 사용하지 않습니다. Outer Validation/Test 표현은 환자 명단,
스케일러, 추론 결과를 대조한 기존 fold별 체크포인트에서 재현합니다.
정규화는 outer Train에만 적합합니다.

새 모델은 [B,C,128] EEG 및 [B,10,8] 임상 입력에서 한 개 양방향
Attention 블록으로 표준화된 잔차를 예측합니다. EEG/임상 토큰별 투영 후
독립적인 Pre-LN MHA와 FFN, Attention pooling을 적용하고, 두 풀링 결과와
곱·절대 차이를 잔차 head에 전달합니다. 비교군은 같은 입력과 잔차 목표를
쓰는 Concat Residual, 독립 EEG-only Ridge, 기존 Clinical-only 앙상블입니다.
잔차의 평균은 제거하지 않고 점수를 clipping하지 않습니다. 5개 Fusion
seed에서 validation MAE로 선택한 예측을 평균합니다. Validation에서
Clinical-only를 이기지 못한 seed의 잔차는 0으로 유지하며 이 결정은
체크포인트에 기록합니다.

`validation/lock.json`은 소스와 캐시 및 체크포인트 해시를 고정합니다.
OOF는 완성된 디렉터리 단위로 공개되며 같은 경로를 덮어쓰지 않습니다.
각 방향의 attention 및 pooling 배열은 fold별로 저장합니다. 배열의 환자
순서는 Clinical cache와 원본 분할이 정의한 canonical 순서입니다.
Attention 가중치는 모델 진단용이며 임상적 중요도 해석에 사용하지 않습니다.
