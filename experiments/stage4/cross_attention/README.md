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
