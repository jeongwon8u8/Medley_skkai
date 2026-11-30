# LEAD · CBraMod MoCA 미세조정 (PD 210명, 5-fold)

- 담당: 은빈 · 작성: 2026-11-30
- 데이터: PR #4 `EEG_Dataset.zip` (PD-EEG 110명 + Iowa 100명, 5초 구간, 20채널, 폴드마다 학습 134 / 검증 34 / 시험 42)
- 과제: MoCA 점수 회귀. 사전학습 가중치(LEAD P-Base, CBraMod 공개 가중치)에서 시작해 인코더까지 함께 학습
- 결과: 폴드마다 따로 학습한 인코더와 그 인코더로 뽑은 피험자별 특징 → Fusion 입력

## 파일

| 파일 | 내용 |
|---|---|
| `run_moca.py` | 실행 명령 (setup, bench, smoke, train, summary) |
| `moca_finetune.py` | 모델(인코더 + 회귀층), 학습·평가·저장 |
| `moca_data.py` | 데이터 패키지 읽기, 채널 선택, 인코더별 입력 변환, 지표 (NumPy만 사용) |
| `compare_frozen.py` | 고정 인코더 vs 미세조정 인코더를 같은 폴드·같은 Ridge로 비교 |
| `results/` | 집계 결과표만 (환자별 결과 없음) |

## 결과 (2026-11-30, RunPod RTX 4090, 전체 약 1시간)

시험 묶음 5폴드 평균. 기준선 = 학습 묶음 MoCA 평균으로 예측 (시험 MAE 평균 2.772).

| 설정 | 방식 | MAE | 기준선 대비 | 나은 폴드 | R² | Spearman | PD-EEG Spearman |
|---|---|---|---|---|---|---|---|
| LEAD 7ch | **고정+Ridge** | **2.541** | **−0.231** | **5/5** | **0.161** | **0.355** | 0.316 |
| LEAD 7ch | 미세조정+Ridge | 2.574 | −0.198 | 5/5 | 0.157 | 0.355 | 0.311 |
| LEAD 7ch | 미세조정 끝층 | 2.758 | −0.014 | 3/5 | 0.062 | 0.267 | 0.293 |
| LEAD 20ch | **고정+Ridge** | 2.591 | −0.181 | 4/5 | 0.127 | 0.337 | **0.382** |
| LEAD 20ch | 미세조정+Ridge | 2.618 | −0.154 | 4/5 | 0.116 | 0.264 | 0.306 |
| LEAD 20ch | 미세조정 끝층 | 2.790 | +0.018 | 1/5 | 0.037 | 0.215 | 0.317 |
| CBraMod 7ch | 고정+Ridge | 2.730 | −0.042 | 4/5 | 0.027 | 0.241 | 0.231 |
| CBraMod 7ch | 미세조정+Ridge | 2.648 | −0.124 | 3/5 | 0.059 | 0.308 | 0.342 |
| CBraMod 7ch | 미세조정 끝층 | 3.031 | +0.259 | 2/5 | −0.247 | 0.207 | 0.248 |
| CBraMod 20ch | 고정+Ridge | 2.773 | +0.001 | 3/5 | 0.020 | 0.231 | 0.286 |
| CBraMod 20ch | 미세조정+Ridge | 2.676 | −0.096 | 3/5 | 0.084 | 0.253 | 0.271 |
| CBraMod 20ch | 미세조정 끝층 | 3.504 | +0.732 | 0/5 | −0.467 | 0.217 | 0.228 |

- **LEAD 고정 + Ridge 가 가장 좋다.** LEAD 는 미세조정 이득이 없다 (같은 폴드 비교에서 고정이 4/5 폴드 우세)
- CBraMod 는 미세조정이 조금 도움이 되지만 LEAD 고정보다 낮다
- 끝층 직접 예측이 항상 가장 나쁘다 → 회귀층 과적합. 같은 특징도 Ridge 로 다시 맞추면 좋아진다
- 7ch vs 20ch 차이는 폴드 간 편차(±0.1~0.2)보다 작다
- 결정: Fusion 주 EEG 입력은 **LEAD 고정(P-Base) 특징**, 20ch·7ch 모두 비교 후보
- 한계: 210명(폴드당 시험 42명), 순열 검정 미실시, 미세조정 학습률 한 가지(1e-5), Iowa 는 LEAD 사전학습 포함

결과 파일(인코더 가중치, 특징, 환자별 예측)은 팀 드라이브 `results/2026-11-30_moca_finetune/` 에 있다.

## 실행

```bash
pip install "mne>=1.9" einops huggingface_hub scikit-learn scipy   # torch 는 미리 설치
python run_moca.py setup --zip <EEG_Dataset.zip 경로>   # LEAD·CBraMod 코드와 가중치 받기 + 데이터 풀기
python run_moca.py bench                                 # 예상 시간
python run_moca.py smoke                                 # 짧은 동작 확인
python run_moca.py train                                 # 전체 (끝난 폴드는 건너뜀, 끊겨도 다시 실행하면 이어서)
python run_moca.py summary                               # 결과 표
python compare_frozen.py                                 # 고정 vs 미세조정 비교 (train 끝난 뒤)
```

필요 패키지: `torch`, `mne>=1.9`, `einops`, `huggingface_hub`, `scikit-learn`, `scipy`, `pandas` (LEAD 코드가 사용)

## 채널 설정 (하이퍼파라미터)

`--runs 인코더:채널설정` 으로 고른다. 기본값은 아래 4가지.

```bash
python run_moca.py train --runs lead:common_20 lead:leapd_7 cbramod:common_20 cbramod:leapd_7
```

| 설정 | 채널 |
|---|---|
| `common_20` | Fp1, Fp2, F7, F3, Fz, F4, F8, T7, C3, C4, T8, P7, P3, P4, P8, O1, O2, CP1, CP2, P6 |
| `leapd_7` | P8, CP1, CP2, P6, O2, P4, F4 (LEAPD 8채널에서 PO7 제외) |
| `common_17` | 10-20 표준 17채널 (Cz·Pz 제외) |
| 직접 지정 | 채널을 `+` 로 연결. 예: `lead:P8+CP1+CP2+P6+O2+P4+F4+Fz` |

- 직접 지정은 `common_20` 안의 채널만 가능. Cz(PD-EEG 기준전극), Pz(Iowa 기준전극), PO7(PD-EEG 없음)은 현재 데이터셋에 없음
- 결과 폴더 이름 = `인코더_채널설정`

## 입력 처리

| | LEAD | CBraMod |
|---|---|---|
| 입력 | 5초 구간의 앞 4초를 2초(400샘플) 2개로 나눔 | 5초 구간 그대로 (1초 패치 5개) |
| 진폭 | 구간·채널별 z-score (LEAD 원본과 같음) | μV/100 (패키지 값 그대로) |
| 특징 | 채널별 마지막 패치 토큰 GELU → 채널 수 × 128 | 패치 평균 → 채널 수 × 200 |

특징 정의는 기존 Medley frozen 어댑터(`medley/encoders/lead.py`, `cbramod.py`)와 같다.

## 학습 설정 (기본값, `--cfg '{"epochs": 30}'` 처럼 변경)

| 항목 | 값 |
|---|---|
| 손실 | MSE (학습 묶음 평균·표준편차로 MoCA 표준화) |
| 최적화 | AdamW, 인코더 1e-5 / 회귀층 1e-3, weight decay 0.01, 기울기 자르기 1.0 |
| 배치 · 에폭 | 32 · 최대 30, 검증 MAE 5에폭 개선 없으면 조기 종료 |
| 샘플링 | 피험자 균형 (구간 수가 많은 피험자가 학습을 지배하지 않게) |
| 평가 | 구간 예측 평균 → 피험자 예측. MAE, RMSE, R², Spearman (전체 / PD-EEG / Iowa) |
| 시드 | 폴드마다 고정 (같은 폴드는 인코더·채널이 달라도 같은 시드) |

## 결과 파일 (`moca_ft_work/runs/<인코더_채널설정>/fold<번호>/`)

| 파일 | 내용 | GitHub |
|---|---|---|
| `encoder.pth` | 인코더 가중치만. Medley frozen 어댑터의 `weights` 로 그대로 사용 가능 | ❌ |
| `full.pth` | 인코더 + 회귀층 + 표준화 값 + 설정 | ❌ |
| `features.npz` | 이 폴드 인코더로 뽑은 피험자별 특징 (train/val/test) → Fusion 입력 | ❌ |
| `predictions.csv` | 피험자별 예측 (환자별 결과) | ❌ |
| `metrics.json`, `history.csv` | 지표, 에폭별 기록 | 집계만 |

## 주의

- **Fusion 에서는 같은 폴드의 인코더·특징만 쓴다.** 다른 폴드 인코더는 그 폴드 시험 피험자를 학습에 썼다
- Iowa(ds004584)는 LEAD 사전학습 데이터에 포함 → 결과를 데이터셋별로 따로 보고 Iowa 는 표시한다
- 시작 가중치는 사전학습 가중치. 이전 PD/HC 미세조정 가중치(`feat/lead-pd-finetuning`)는 쓰지 않음
- LEAD 코드는 검증 커밋 `dddee9c` 로 고정. LEAD·CBraMod 가중치 라이선스 확인 (LEAD: CC BY-NC-SA 4.0)
