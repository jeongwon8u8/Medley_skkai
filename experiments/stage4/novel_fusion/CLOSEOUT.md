# Multimodal Fusion 1차 개발 종료 · 연구팀 인계

2026-12-22 UTC 기준. [Medley_skkai](https://github.com/jeongwon8u8/Medley_skkai) 의
`feat/novel-clinical-eeg-fusion`에서 개발을 종료했다.
[모델·실험 코드 동결본](https://github.com/jeongwon8u8/Medley_skkai/commit/834dae6e51bdd31386be1a66ee05c98adf07c974)과
[선정 규칙](https://github.com/jeongwon8u8/Medley_skkai/commit/d031c1eca7ac940b0068cc6501b8be97c38459d3)을 유지한다.
종료 정리는 문서와 기존 공개 집계 자료만 추가한다. 모델 변경, 신규 실험, 재학습, 추가 예측은 없었다.
종료 커밋 SHA는 이 문서의 최초 추가 커밋으로 조회한다.

```bash
git log -1 --diff-filter=A --format=%H -- experiments/stage4/novel_fusion/CLOSEOUT.md
```

## 고정한 검증 대상

- 주 모델 **Fixed Main + Clinical Group Regularization** (`fixed_group`), 7ch Frozen LEAD.
  20ch는 민감도 확인용이다. [구조 그림 PDF](phase5_architecture.pdf) · [PNG](phase5_architecture.png).
- 일차 비교군 `ridge`는 EEG Residual Ridge다. 임상 앵커가 포함된다. EEG-only와 구별한다.
  이차 비교군 `fixed`는 Fixed Main + Shared Interaction이다. 세 조건의 임상 앵커와 EEG 주효과는 같다.
- 앵커 b는 기존 10-seed 임상 MLP 예측이다. 훈련 환자의 b는 4-fold 교차 적합값이다.
  EEG 896개 좌표로 y−b를 예측하는 절편 포함 Ridge를 먼저 적합하고 고정한다.
  남은 훈련 잔차에 훈련 PCA 8축과 임상 3열의 곱 24개를 적합한다.
  최종 예측은 b + EEG 주효과(절편 포함) + 상호작용이다. 클리핑하지 않는다.
- 먼저 α₀는 logspace(−1,5,13), 이어 공유 t는 30, 300, 3000, 마지막으로 그룹 배율은
  (1,1,1), (1/3,1,3), (1,3,1/3), (3,1/3,1)의 순서다. 각 단계에서 해당 fold 검증 MAE의
  첫 최솟값을 사용한다. 선택 뒤 검증군을 합쳐 재적합하지 않는다. 설정은 [phase5.json](phase5.json)에 있다.
- PD-EEG 110명, Iowa 100명. 훈련/검증/평가 134/34/42명, 환자마다 평가 1회다.
  같은 환자·같은 분할에서 MAE를 비교하고 RMSE, R², Pearson, Spearman, 코호트별 MAE를 보조 보고한다.
  보관된 95% 구간은 환자 단위 paired bootstrap 10,000회, seed 7이다.

|7ch 조건|검증 MAE|개발 OOF MAE|RMSE|R²|PD|Iowa|
|---|---:|---:|---:|---:|---:|---:|
|ridge|2.15501|2.33272|3.05437|0.27817|1.99123|2.70835|
|fixed|2.12797|2.30772|3.02403|0.29243|1.97018|2.67901|
|fixed_group|2.10508|2.31203|3.02172|0.29352|1.97072|2.68747|

사전 기준은 7ch 평균 검증 MAE 0.02 이상 개선, 최소 3개 fold 개선, 20ch 평균 검증 비악화였다.
두 채널 평균 최저값 2.09628에서 0.01 이내인 모델 중 단순성 순서로 2.10124인 고정 그룹을 선택했다.
주효과가 보존되고 추가 학습 계수는 24개다. 그룹 배율 탐색은 추가적인 선택 비용이 든다.
검증 fold 4 제외 시 선정은 Ridge로 바뀌었다. 7ch OOF 차이는 Ridge 대비 −0.02069
[−0.07037, +0.02887], Fixed 대비 +0.00431 [−0.01898, +0.02850]이다.
20ch의 OOF는 고정 그룹 2.39732, Ridge 2.36704다. 반복 사용한 개발 자료이므로
독립적 성능 우위나 동등성을 주장할 수 없다. 닫힌 후보군을 이 결과로 다시 탐색하지 않는다.

## 결과 찾아보기

[1–5차 통합표 158행](phase5_aggregate/phases_1_to_5.csv)에는 재현 대조군, 중복 해와 보조 진단이 포함된다.

|차수|보고서|집계표|설정|
|---|---|---|---|
|1|[CPU pilot](PHASE1_RESULTS.md)|[30행](phase1_aggregate/comparison.csv) · [probe](phase1_aggregate/probe_summary.csv)|[설정](config.json)|
|2|[구조화 Ridge](PHASE2_RESULTS.md)|[15행](phase2_aggregate/comparison.csv)|[설정](phase2.json)|
|3|[독립 정규화·커널](PHASE3_RESULTS.md)|[43행](phase3_aggregate/comparison.csv) · [PLS 진단](phase3_aggregate/pls_direct.csv)|[설정](phase3.json)|
|4|[상호작용 검증](PHASE4_RESULTS.md)|[31행](phase4_aggregate/comparison.csv)|[설정](phase4.json)|
|5|[모델 선정](PHASE5_RESULTS.md)|[38행](phase5_aggregate/comparison.csv) · [계획](PHASE5.md) · [선정](phase5_aggregate/selection.csv) · [대조](phase5_aggregate/paired.csv)|[설정](phase5.json)|

## 비공개 자료와 입력 계약

승인된 Drive 폴더의 각 압축파일은 **서로 다른 빈 비공개 디렉터리**에 복원한다.
여러 아카이브가 full/을 사용하므로 덮어쓰지 않는다. 접근 경로는 연구 책임자의 비공개 인계 기록을 사용한다.
데이터, 개인별 결과, 체크포인트, 인증정보를 Git 작업 트리에 복원하지 않는다.

|담당|필요한 자료와 사용법|
|---|---|
|데이터·EEG|기존 백업의 private/results/unified_fusion_210/lead_features 아래 lead_leapd_7/features_all.npz 또는 lead_common_20/features_all.npz와 manifest.json. 변환 전 캐시를 사용한다.|
|임상|private/results/clinical_anchored_v1/clinical_fold{f}/tokens.npz의 prediction은 [210,10]이다. uid를 대조하고 seed 축을 평균한다. private/results/unified_fusion_210/clinical_mlp/fold{f}/membership.npz와 hidden.npz로 분할과 앵커를 대조한다.|
|분할·전처리|private/raw/Clinical_Dataset.zip 안의 splits/fold_assignments.csv와 1차 아카이브의 motor.csv를 사용한다. inputs.prepare와 check_tokens가 UID, 해시, 훈련 내부 교차 적합 멤버십을 대조한다.|
|융합·추론|5차 full/locked_fusion/7ch_fold{1..5}.npz와 20ch_fold{1..5}.npz가 최종 번들이다. full/fusion_{7 또는 20}_{f}.npz는 각 후보 계수를 함께 담는다. 임상·LEAD 가중치는 번들과 별도다.|
|평가·통계|5차 full/private.csv에서 ch, model, uid로 구분하고 동일 uid와 fold로 짝지어 비교한다. full/search.csv, decision.json, manifest.json, folds.csv로 설정과 선택을 추적한다.|

score 입력은 미표준화 LEAD 캐시 [N,7,128], 순서 P8 CP1 CP2 P6 O2 P4 F4,
임상 [N,3]은 나이·성별(F=0/M=1)·원래 운동 점수(NaN 허용), 그룹 [N]은 pd_eeg 또는 iowa,
앵커 [N]은 해당 fold의 MoCA 단위 예측이다. 임상 앵커의 결측 표시는 곱 항에 추가하지 않는다.
반환값 세 개는 모두 [N]이다. 기존 환자에게는 본인을 평가한 fold만 사용한다.
다섯 모델을 무조건 평균하면 본인을 훈련한 모델이 섞인다.

## 후속 담당자용 명령

기존 3개 조건의 환자별 결과는 재학습 없이 다음과 같이 읽을 수 있다.
PHASE5는 승인된 5차 복원 위치다. 아래 예제는 개인 행을 화면에 출력하지 않는다.

```bash
export R="$REPO/experiments/stage4/novel_fusion"
export PYTHONPATH="$REPO/src:$R"
python - <<'PY'
import csv, os
from pathlib import Path
with (Path(os.environ['PHASE5'])/'full/private.csv').open() as fp:
    rows = [r for r in csv.DictReader(fp) if r['ch']=='7' and r['model'] in ('ridge','fixed','fixed_group')]
assert len(rows)==630
assert len({(r['uid'],r['fold'],r['model']) for r in rows})==630
PY
```

이미 정렬된 입력으로 추론할 때는 다음 인터페이스를 사용한다. fixed는 공유 계수 경로로
계산해야 하며 fixed_group의 보정값을 사용하지 않는다.

```python
from pathlib import Path
import numpy as np
from phase5_export import score
from codl.fusion.montage import predict

path = Path(phase5) / 'full' / 'locked_fusion' / f'7ch_fold{fold}.npz'
candidate, main, interaction = score(path, eeg, channels, clinical, groups, anchor)
ridge = anchor + main
# x_std, c_prepared are the corresponding outputs of inputs.prepare, aligned to anchor.
with np.load(Path(phase5)/'full'/f'fusion_7_{fold}.npz', allow_pickle=False) as src:
    state = {k: src[k] for k in ('x_mean','basis','c_mean','c_sd','z_mean','bias')}
    state.update(w=src['fixed_w'], u=src['fixed_u'])
fixed, _, _ = predict(state, x_std.reshape(len(anchor), -1), c_prepared, anchor)
```

[전체 재현 절차](PHASE5_HANDOFF.md)에는 향후 승인된 재현 시에만 실행할 명령이 있다.
phase5.py는 대조군과 후보를 함께 적합하며 phase5_export.py는 새 출력 디렉터리에 번들을 만든다.
phase5_lock.py의 fit_fixed_group은 후보만 재적합한다. 기존 백업을 확인하려고 이 명령을 실행하지 않는다.
종료 점검은 파일 로딩과 정적 대조만 수행했다.

## 외부 검증 전 확인

새 기관의 환자 중복 제거, 동일 EEG 추출 규격과 채널 순서, 임상 변수 단위·결측 처리,
초기 앵커와 추론 모델의 대응을 평가 라벨 열람 전 문서화한다. 미등록 그룹은 score가 거부한다.
기존 코호트명을 임의로 부여하거나 외부 평가군 전체로 재표준화하지 않는다.
평가팀은 동결 번들 사용 또는 독립 개발자료에서 고정 절차 재적합 중 한 방식을 사전 확정한다.
현재 번들은 Fold별 연구 모델이며 전체 210명 재적합본은 없다.
외부 라벨 개봉 전 비교 대상, 단일 주 평가변수, 통계 계획, 코드와 예측 해시를 확정한다.
추가 개발은 후속 검증 결과가 전달될 때까지 보류한다.
