"""Render numerical review as six Markdown reports."""
from pathlib import Path


def fmt(x):
    return "N/A" if x is None else f"{x:.4f}"


def table(headers,rows):
    return "\n".join("| "+" | ".join(map(str,row))+" |" for row in [headers,["---"]*len(headers),*rows])+"\n\n"


def build(stage,metrics,variance,stats):
    out=stage/"reports"
    out.mkdir()
    docs={}
    docs["01_experiment_protocol"]="""# 공통 평가 프로토콜

- 210명, PD-EEG 110명 및 Iowa 100명. 기존 subject-level 고정 5-Fold의 Train/Validation/Test 134/34/42명. 특징은 Frozen LEAD P-Base [210,7,128] 및 [210,20,128].
- 임상 입력은 Age, Sex, 운동점수, 운동점수 결측 지표다. PD-EEG updrs_part_iii와 Iowa UPDRS를 별도 출처로 유지했고 척도의 임상적 동등성을 가정하지 않았다. PD-EEG 결측 2건은 적합 데이터의 코호트별 평균으로 대체하며 표준화 후 0이 된다.
- EEG MLP와 Fusion은 seed 7,17,27,37,47,57,67,77,87,97, AdamW LR 0.0003, WD 0.001, 배치 16, 최대 100 epoch, patience 12, Validation MAE 체크포인트 선택, norm clip 1이다. EEG MLP는 Train의 MoCA를 표준화해 직접 예측하며, Fusion은 임상 OOF 기준 잔차를 표준화한다. 두 경로는 SmoothL1을 사용한다.
- Clinical-only는 고정된 기존 모델 10개를 유지했다. AdamW LR 0.001, WD 0.01, 배치 16, 최대 200 epoch와 inner Validation patience 20, Huber 손실을 사용했다. 기존 inner Validation 최적 epoch 중앙값으로 Outer Train을 재적합했다. 따라서 환자와 평가 프로토콜은 일치하고 임상 최적화 예산에는 차이가 있다.
- Fusion Train 임상 hidden은 Outer Train 내 4-Fold cross-fitting 결과다. Validation/Test 임상 hidden과 예측은 Outer Train으로 학습한 모델에서 가져왔다. EEG 및 임상 전처리와 타깃/잔차 정규화는 적합 집합에서만 계산했다.
- EEG Ridge는 기존 Validation으로 alpha를 선택한 고정 기준선이다. Concat Ridge는 검증된 별도 레거시 선형 기준선이며 기존 내부 5-Fold 임상 캐시를 쓴다. 신경망 기법과 같은 학습 예산을 적용하지 않는다.
- 앙상블 성능은 환자별 예측 평균에 대한 값이다. MAE 평균±표본 SD와 환자별 예측 분산은 개별 seed 분석으로 분리했다. 동일 환자의 Outer Test 기록은 각 OOF에서 정확히 한 번만 포함된다.

코드 근거

- `/workspace/Medley_skkai/experiments/stage4/cross_attention/{train,data,clinical_crossfit}.py`
- `/workspace/private/results/unified_fusion_210/{clinical,fusion}.py`
- `/workspace/Medley_skkai/experiments/stage4/single_vs_multimodal/eeg_only.py`
"""
    docs["02_architecture_comparison"]="""# 실제 모델 구조

B는 환자 수, C는 7 또는 20이다. EEG 토크나이저는 [B,C,128]을 선형 투영하고 학습 가능한 채널 위치를 더한 뒤 LayerNorm으로 [B,C,32]를 만든다. 임상 MLP는 [B,4]→16→8→1(GELU)이며 Train 타깃 평균을 예측에 더한다.

| 모델 | Forward와 회귀 |
| --- | --- |
| Clinical-only MLP | 10개 MLP의 직접 MoCA 예측을 평균한다. seed별 8차원 hidden을 저장한다. Huber. |
| EEG Ridge | 평탄화된 표준화 EEG [B,C×128]에 L2 선형회귀를 적용한다. |
| EEG-only MLP | EEG 토큰을 채널 평균해 [B,32]를 만들고 32→64→32→1 GELU head로 표준화 MoCA를 예측한다. SmoothL1. |
| Concat Ridge | EEG [B,C×128]와 임상 hidden을 펼친 [B,80]을 결합해 L2 선형회귀한다. |
| Concat Residual | 임상 [B,10,8]을 seed별 투영 및 ID 임베딩으로 [B,10,32]로 바꾼다. EEG와 임상을 평균 풀링해 [B,64]를 만든 뒤 64→64→32→1 head를 적용한다. |
| Clinical-Anchored Bidirectional Residual | 양방향 cross-attention과 학습형 attention pooling 후 두 벡터, 원소곱, 절대차를 [B,128]에 결합해 128→64→32→1 head를 적용한다. |
| Gated Concat Residual | 기존 Concat head의 잔차에 64→16→1 sigmoid gate를 곱한다. |
| Bilinear Concat Residual | 두 32차원 벡터를 각각 투영한 후 벡터, 원소곱, 절대차를 결합해 128차원 입력으로 회귀한다. |
| Clinical-conditioned EEG Channel Attention | 임상 평균 토큰의 query로 EEG 채널을 softmax 가중 풀링한 후 임상 평균과 결합한다. |
| Clinical Seed Attention | 임상 hidden의 10개 seed 토큰을 환자별 가중 풀링한다. 임상 기준 예측은 고정 평균이다. |
| Confidence-Guided Concat Residual | Train에서 표준화한 log(임상 seed 예측 분산+1e−6)을 gate에 추가한다. |

Fusion 계열은 모두 SmoothL1으로 표준화한 잔차를 학습한다. 최종 예측은 임상 기준값에 역표준화한 잔차를 더한다. 각 모델의 파라미터 수는 성능표에 있다. 임상은 단일 seed당 파라미터 수를 기재했다. Ridge는 절편 포함 계수 수다.

- `/workspace/Medley_skkai/src/codl/fusion/{eeg_tokenizer,residual_fusion,clinical_anchored_cross_attention}.py`
- `/workspace/Medley_skkai/src/codl/fusion/variants/concat_residual.py`
- ClinicalEncoder 소스 `f068350a3349397c7a262660e179362a11f3492c:src/codl/clinical/encoder_comparison/encoders.py`
"""
    docs["03_single_vs_multimodal_results"]="# 단일·멀티모달 성능\n\n학습 시간은 기존 로그에 모델별로 기록된 경우만 기재했다. EEG MLP는 개별 적합 단위 벽시계 시간 합계이며 병렬 실행 경과 시간과 다르다. Clinical-only 시간은 기존 내부 적합 포함 값이다.\n\n"
    for group in ("all","pd_eeg","iowa"):
        docs["03_single_vs_multimodal_results"]+=f"## {group}\n\n"+table(
          ["모달리티","모델","채널","MAE","RMSE","R²","Pearson","Spearman","Val MAE","파라미터","적합 초"],
          [[r["modality"],r["model"],r["channel"],*[fmt(r[k]) for k in
            ("mae","rmse","r2","pearson","spearman","validation_mae")],r["params"],fmt(r["time_seconds"])]
           for r in metrics if r["cohort"]==group])
    docs["03_single_vs_multimodal_results"]+="## Seed 안정성\n\n"+table(
      ["채널","모델","코호트","개별 Seed MAE 평균±SD","환자 평균 예측 분산","분산−절대오차 Pearson"],
      [[r["channel"],r["model"],r["cohort"],fmt(r["seed_mae_mean"])+" ± "+fmt(r["seed_mae_sd"]),
        fmt(r["mean_patient_variance"]),fmt(r["variance_absolute_error_pearson"])] for r in variance])
    docs["04_statistical_analysis"]="# 환자 단위 통계\n\n양측 Paired Wilcoxon 검정과 10,000회 환자 단위 paired percentile bootstrap을 적용했다. Δ는 모델−기준 MAE다. Holm 보정은 각 코호트에서 두 채널을 묶어 비교군별로 적용했다. 주 비교군은 Concat Residual·EEG MLP 각각의 Clinical-only 대비 7ch·20ch 4개다. PD-EEG와 Iowa의 결과는 탐색적이다.\n\n"
    for family in ("primary","exploratory_modality","architecture","linear","channel"):
        docs["04_statistical_analysis"]+=f"## {family}\n\n"+table(
          ["코호트","채널·모델","채널·기준","Δ MAE","95% CI","p","Holm p"],
          [[r["cohort"],f'{r["channel"]} {r["model"]}',f'{r["reference_channel"]} {r["reference"]}',
            fmt(r["delta_mae"]),"["+fmt(r["ci_low"])+", "+fmt(r["ci_high"])+"]",
            f'{r["p"]:.4g}',f'{r["holm_p"]:.4g}'] for r in stats if r["family"]==family])
    all_stats=[r for r in stats if r["cohort"]=="all"]
    def supported(r):
        return r["holm_p"]<.05 and r["ci_high"]<0
    def describe(r):
        return f'{r["channel"]}ch {r["model"]} vs {r["reference"]}: Δ {fmt(r["delta_mae"])}, CI [{fmt(r["ci_low"])}, {fmt(r["ci_high"])}], Holm p {r["holm_p"]:.4g}'
    primary=[r for r in all_stats if r["family"]=="primary"]
    clinical=[r for r in all_stats if r["reference"]=="clinical_only" and r["family"] in ("primary","exploratory_modality") and r["model"]!="eeg_mlp"]
    eeg=[r for r in all_stats if r["reference"]=="eeg_mlp"]
    both=[r for r in clinical if supported(r) and any(supported(t) and t["model"]==r["model"] and t["channel"]==r["channel"] for t in eeg)]
    def verdict(rows):
        return (", ".join(f'{r["channel"]}ch {r["model"]}' for r in rows if supported(r))
                or "보정 후 우월성이 확인된 조합 없음")
    docs["05_incremental_modality_value"]="# 모달리티별 추가 예측 가치\n\n"
    docs["05_incremental_modality_value"]+="## 1. EEG 추가 가치\n\n"+verdict(clinical)+"\n\n"
    docs["05_incremental_modality_value"]+="## 2. 임상정보 추가 가치\n\n"+verdict(eeg)+"\n\n"
    docs["05_incremental_modality_value"]+="## 3. 두 단일 기준선 대비\n\n"+verdict(both)+"\n\n"
    docs["05_incremental_modality_value"]+="주 비교 결과\n\n"+"\n".join("- "+describe(r) for r in primary)+"\n\n"
    docs["05_incremental_modality_value"]+="## 4. 채널 구성\n\n"+"\n".join("- "+describe(r) for r in all_stats if r["family"]=="channel" and r["model"] in ("concat_residual","eeg_mlp"))+"\n\n"
    docs["05_incremental_modality_value"]+="## 5. 코호트 편중\n\n"+"\n".join("- "+r["cohort"]+" "+describe(r) for r in stats if r["cohort"]!="all" and r["family"]=="primary")+"\n\n"
    architecture=[r for r in all_stats if r["family"]=="architecture"]
    docs["05_incremental_modality_value"]+="## 6. 구조 복잡도의 추가 가치\n\n"+verdict(architecture)+"\n"
    docs["06_recommended_next_steps"]="# 후속 Ablation\n\n외부 검증 전에는 7ch Concat Residual을 해석 가능한 Fusion 대조군으로 유지하고 Clinical-only를 함께 고정한다. 아래 OOF는 이미 관측한 210명을 재사용한 개발 평가다.\n\n"
    for ch in (7,20):
        rows=[m for m in metrics if m["cohort"]=="all" and m["channel"]==ch and m["modality"]=="Multimodal"]
        base=next(m for m in rows if m["model"]=="concat_residual")
        best=min(rows,key=lambda m:m["mae"])
        sd=next(x for x in variance if x["channel"]==ch and x["cohort"]=="all" and x["model"]==best["model"])
        docs["06_recommended_next_steps"]+=f'- {ch}ch 최저 Multimodal {best["model"]} MAE {fmt(best["mae"])}, 개별 Seed MAE SD {fmt(sd["seed_mae_sd"])}, 환자 평균 예측 분산 {fmt(sd["mean_patient_variance"])}. 파라미터 {best["params"]:,}개 대 Concat Residual {base["params"]:,}개.\n'
    docs["06_recommended_next_steps"]+="\n후속 실험에서는 먼저 임상 기준 예측을 고정하고 EEG residual의 유무를 비교한다. 이어 채널 풀링과 상호작용 연산을 하나씩 바꾸고, 동일 환자 paired Δ와 양 코호트 방향의 일관성을 확인한다. 외부 코호트의 모델과 분석 기준은 평가 전에 확정한다.\n"
    for name,doc in docs.items():
        (out/(name+".md")).write_text(doc+"\n근거 파일은 `../../audit/`, `../statistics/`, `../predictions/`이다.\n")
