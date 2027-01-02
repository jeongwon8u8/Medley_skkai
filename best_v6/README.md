# MEDLEY best_v6 · Dataset v3

**기준 모델은 Phase 5의 20채널 Adaptive Group Kernel Residual Fusion, MAE10이다.** best_v6은 Phase 6 종료 시점에 유지한 모델을 묶은 디렉터리다. Phase 6 직접 MAE 게이트의 내부 MAE 2.2918 등 더 작은 관찰값도 있었지만 기존 교체 기준을 통과하지 못했다. 이 분석에서 더 낮은 값이 나와도 후보를 다시 고르지 않는다.

| 기존 내부 평가 | MAE | 방향 정확도 | 균형 정확도 |
|---|---:|---:|---:|
| 임상 앵커 | 2.5023 | 해당 없음 | 해당 없음 |
| EEG 단독 | 2.5401 | 57.38% | 57.38% |
| 직접 결합 | 2.5332 | 57.74% | 58.54% |
| Phase 5 Balance10 | 2.3049 | 64.52% | 64.09% |
| **Phase 5 MAE10** | **2.2939** | **63.81%** | **63.14%** |

원표는 [20채널](results/P5F20_summary.csv), [7채널](results/P5F7_summary.csv), [Phase 6 목적함수](results/P6O_summary.csv), [Phase 6 모달리티](results/P6M_summary.csv)에 보존했다. 원표의 gain은 기존 비교 기준을 사용하므로 신규 delta_mae와 직접 비교하지 않는다. EEG 단독과 직접 결합 원표의 방향 지표는 임상 앵커에 대한 예측 차이로 계산했다.

## 구현

- [데이터](model/data.py)에서 v3 매니페스트와 특징 순서, 해시를 확인한다. [앵커](model/anchor.py)는 임상 MLP 10개를 사용한다. 최상위 앵커와 분할은 기존 캐시를 그대로 사용한다. 하위 게이트 훈련용 앵커는 원래의 sklearn MLP 5개와 4분할을 유지했다. 80회 상한에서 수렴 경고가 발생할 수 있다. 두 수준의 앵커 학습법이 다른 점은 기존 한계다.
- [방향 전문가](model/expert.py)는 방향 확률 p와 양·음 크기 a, b로 p·a − (1−p)·b를 계산한다. [Joint](model/joint.py)는 PCA, 스펙트럼, 앵커 및 상호작용을 이용한다. 개발 세트 1~4의 Joint 비중은 50%, 25%, 25%, 50%다. 세트 5는 Expert 음의 보정에 0.75를 곱한다. [프로필](model/profiles.json)의 batch에는 원래 난수 순서와 패딩을 맞추는 데 필요한 동시 학습 설정이 포함된다.
- [결합](model/pipeline.py)에서 신경망 보정의 양수에는 1.15, 음수에는 0.8을 곱한다. 그룹 커널은 LEAD + 임상 256배 + 스펙트럼 0.1배 + 연결성이다. 각 Gram 행렬은 입력 차원으로 나누고 임상 5열 중 결측 표시의 기여를 뺀다. 커널 릿지의 규제는 3이다.
- 하위 4분할 교차예측에서 커널의 절대오차가 더 작으면 1로 학습한다. 게이트는 16개 입력을 훈련 기준으로 표준화하고 ±5로 제한한 Ridge(200)다. 출력을 [0,1]로 제한하고 0.09를 뺀 뒤 다시 제한해 커널 비중 w를 얻는다. 최종 예측은 앵커 + (1−w)·신경망 보정 + w·커널 보정이다.

## 통제 설계

개발 세트 5개 각각에서 168명을 126명 학습, 42명 검증으로 4회 나눴다. 각 세트의 검증 예측을 합쳐 지표를 계산한 뒤 5개 값을 동일 가중 평균한다. 세트 사이에 환자가 겹치므로 독립 표본 840명으로 해석할 수 없다. Outer Test를 평가하지 않았다. 반복 사용한 v3의 탐색 분석이며 독립 확증에는 미사용 코호트가 필요하다.

| 결과 이름 | 변경 범위 |
|---|---|
| best | 원래 MAE10 저장 예측과 재구현을 대조한 기준 |
| prior_MAE… | 동일한 기존 실험 재사용. 3·5는 시드 접두 집합, fixed는 고정 혼합, noSpec·noConnectivity·noEEG·noClinical·restoreMissing은 게이트를 고정하고 마지막 커널만 변경 |
| gate_* / omit_* | 비대칭 배율, 규제, 절단, 오프셋, 전체 배율, 고정 비중 또는 개별 게이트 열. fixed_0은 신경망, fixed_1은 커널 |
| kernel_* / aux_* / eeg_alpha_* | 최종 그룹 커널, 게이트 입력용 별도 커널, EEG 릿지를 각각 변경하고 하위 및 검증 예측과 게이트를 갱신. x는 원래 항의 배수 |
| blend_* | 신경망 내 혼합만 변경. 세트 5에서 expert는 음수 축소를 해제하며 joint와 halfJoint는 그대로 유지 |
| expert_* / joint_* | 한 설정씩 변경해 해당 경로와 후속 게이트 재학습. 이미 꺼져 있거나 경로가 없는 세트는 기준 유지. condition은 앵커와 그 상호작용을 함께 제거. constant는 방향 확률 0.5 고정 |
| clinical / eeg | 전체 경로에서 EEG 또는 임상 입력 제거. EEG 전용은 훈련 평균 MoCA를 기준으로 재학습하고 평가할 때 원래 앵커 기준으로 환산 |
| lead / spectral / connect | 임상과 해당 EEG 표현 하나만 남김 |
| noLead / noSpectral / noConnectivity | 전체 경로에서 해당 표현 하나만 제거. 연결성은 신경망에 입력되지 않아 해당 경로 재사용 |
| anchor / clinical_network | 임상 앵커 단독 또는 임상 잔차망까지 사용. 용량 비교용 복합 대조군 |

모달리티 제거는 입력 크기를 보존하도록 해당 블록을 0으로 만들고 영향받는 경로를 재학습했다. 여러 입력이 함께 달라지는 대조군은 단일 하이퍼파라미터 효과와 구분한다. 평가 기준인 앵커, 동결 LEAD 추출기, 분할과 난수 규칙 및 비활성 옵션은 탐색 대상에서 제외했다. 폭이나 차원이 바뀌면 같은 시드에서도 초기 난수 배치가 달라질 수 있다.

## 재현

Python 3.13과 [패키지 버전](requirements.txt)을 사용한다. best_v6에서 아래 순서로 실행한다. 인수는 승인된 로컬 비공개 캐시 루트다. 원시 자료와 체크포인트는 포함하지 않는다. v3 특징 ZIP, 패키지 매니페스트, AB 재현 ZIP, analysis01/restored01, inner01, phase4_cc79737 아래 signal·P6anc·P5stack·P5_verified와 사용자 Downloads의 EEG_Dataset.zip이 필요하다. 마지막 ZIP은 v3 해시와 일치하는 메타데이터만 읽는다.

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python replay.py $privateRoot
python controls.py $privateRoot
python train.py $privateRoot
python report.py $privateRoot
```

개인별 예측은 비공개 루트의 best_v6 아래에 저장한다. 중단되면 같은 코드와 입력으로 재실행한다. 입력이나 설정을 바꾸면 이전 중간 파일을 재사용하지 않도록 별도 작업 경로를 사용한다.

## 브랜치 정리

[보관 목록](archive.csv)에 있는 18개 탐색 단계별 fold CSV는 [정리 전 커밋](https://github.com/jeongwon8u8/Medley_skkai/tree/5932f19f153c84c6e54c8e9e61ff9bfd7fe9c672/experiments/stage4/residual20/next)에서 Git 객체 해시로 검증해 복구할 수 있다. 요약표와 주요 모델 평가, 의존성이 있는 코드는 보존했다.
