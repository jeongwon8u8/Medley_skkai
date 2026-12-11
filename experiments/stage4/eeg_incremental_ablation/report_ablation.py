"""Write aggregate-only Markdown reports for the ablation."""
from pathlib import Path

def f(x): return "N/A" if x is None else f"{x:.4f}"
def table(head,rows):
    return "\n".join("| "+" | ".join(map(str,row))+" |" for row in [head,["---"]*len(head),*rows])+"\n\n"

def build(stage,report):
    docs={}
    docs["01_experiment_protocol"]="""# EEG 추가 기여도 검증 프로토콜

7ch 기본 분석과 20ch 보조 분석은 동일한 210명(PD-EEG 110명, Iowa 100명), 고정 5-Fold Train/Validation/Test 134/34/42를 사용한다. Frozen LEAD P-Base, 기존 임상 MLP 10개, 임상 cross-fitted Train hidden 및 외부 Train에서 적합한 Validation/Test hidden을 재사용했다. 이전 Full 모델과 Clinical-only OOF를 그대로 기준으로 사용했다.

신규 신경망 4종에 각 2채널×5 Fold×10 Seed로 총 400회 적합했다. Seed는 7부터 97까지 간격 10이다. AdamW LR 0.0003, WD 0.001, 배치 16, 최대 100 epoch, Validation MAE patience 12, Gradient clipping 1, Train 정규화 잔차 SmoothL1 및 기존 임상 fallback 규칙을 적용했다. Ridge는 코호트별 구분 없이 Outer Train 적합 및 Validation alpha 선택을 수행했다.

Shuffle은 대응 순서를 코호트 안에서만 순열화한다. 학습 교란의 donor map은 Outer Train에서 10000+Fusion seed로 고정하고 Validation/Test는 정상 EEG를 사용했다. 평가 교란 10회는 별도로 고정한 301~310에 Fold×1000을 더해 Test 코호트 내부에서 수행했다. 레이블을 Shuffle에 사용하지 않았다.
"""
    docs["02_ablation_architecture"]="""# Ablation 구조

Full은 EEG [B,C,128] 및 임상 [B,10,8]을 각각 토큰화하고 평균 풀링한 [B,32] 둘을 Concatenate한다. 64→64→32→1 head가 표준화 잔차를 예측하며, 모든 신경망 제어 모델은 기존 환자의 Clinical-only anchor에 역정규화 잔차를 더한다.

- Clinical-only Residual은 EEG 토크나이저를 제거하고 임상 [B,32]만으로 32→64→32→1 head를 적용한다.
- Clinical-anchored EEG-only Residual Correction은 임상 hidden 토크나이저를 제거하고 같은 residual head에 EEG [B,32]만 공급한다. Clinical-only anchor는 고정돼 있다.
- Shuffled-EEG Training은 Full과 같은 파라미터 구조에서 Train EEG 대응만 교란한다.
- Residual Ridge는 평탄화한 EEG를 입력으로 학습한다. Residual MLP는 기존 EEG-only MLP의 토크나이저, 평균 풀링, GELU head를 사용해 임상 잔차를 학습한다.
- 고정 모델의 EEG Zero Mask와 raw Train-Mean Replacement는 표준화 공간에서 같아 같은 결과를 공유한다. Clinical hidden Train-mean도 표준화 공간에서 0이다. 두 교란과 Shuffle 모두 임상 anchor 예측을 원래 환자 값으로 고정했다. 입력 교란은 분포 밖 조합을 만들 수 있으며 모델 민감도를 보여준다.

소스는 `experiments/stage4/eeg_incremental_ablation/{run_ablation,evaluate_ablation}.py`, `src/codl/fusion/residual_fusion.py`다.
"""
    docs["03_eeg_contribution_results"]="# EEG 기여도 결과\n\n신경망 앙상블은 환자별 Seed 예측 평균이다. Shuffle 교란 표의 MAE는 반복당 Seed 평균 예측을 다시 평균한 앙상블의 MAE다. 반복별 MAE 평균·SD를 별도로 표시한다.\n\n"
    docs["04_residual_predictability"]="# Clinical Residual 예측 가능성\n\n같은 임상 anchor를 쓰므로 잔차 공간 MAE/RMSE는 최종 MoCA의 MAE/RMSE와 같다. 잔차 상관은 임상적 타당성의 증거로 해석하지 않는다.\n\n"
    docs["05_statistical_analysis"]="# 환자 단위 통계\n\n양측 Wilcoxon과 10,000회 paired bootstrap 95% CI를 사용했다. Δ는 모델−기준 절대오차 평균이다. Holm은 채널·코호트별 핵심 6개 비교 및 별도 교란 4개 비교에 각각 적용한다. Shuffle 반복을 독립 환자 표본으로 취급하지 않는다.\n\n"
    docs["06_cohort_error_analysis"]="# 코호트와 오류 하위군\n\n전체 분석에서 사전 지정 MoCA 경계는 0, 21, 26, 31이며 Clinical-only 고오차 경계는 3점이다. 이 하위군은 탐색적이며 환자별 의료 판단에 쓰지 않는다.\n\n"
    docs["07_recommended_next_architecture"]="# 후속 구조와 검증\n\n"
    for ch,z in report.items():
        metrics=z["metrics"]
        head=f"## {ch}\n\n"
        rows=[]
        for m,q in metrics["all"].items():
            v=z["stability"].get(m,{})
            rows.append([m,*[f(q[k]) for k in ("mae","rmse","r2","pearson","spearman")],
                         f(metrics["pd_eeg"][m]["mae"]),f(metrics["iowa"][m]["mae"]),z["params"].get(m,"기존 모델"),
                         f(z["seconds"].get(m)),f(v.get("seed_mae_mean")),f(v.get("seed_mae_sd")),
                         f(v.get("mean_patient_seed_variance")),f(v.get("shuffle_mae_mean")),f(v.get("shuffle_mae_sd"))])
        docs["03_eeg_contribution_results"]+=head+table(
          ["모델","MAE","RMSE","R²","Pearson","Spearman","PD-EEG MAE","Iowa MAE","파라미터","적합 초","Seed MAE 평균","Seed SD","환자 평균 Seed 분산","Shuffle MAE 평균","Shuffle SD"],rows)
        docs["04_residual_predictability"]+=head+table(
           ["모델","Residual MAE","Residual RMSE","Pearson","Spearman","최종 MAE","Δ Clinical-only"],
           [[m,*[f(v[k]) for k in ("mae","rmse","pearson","spearman","final_mae","gain")]] for m,v in z["residual"].items()])
        docs["05_statistical_analysis"]+=head+table(["Family","코호트","모델","기준","Δ MAE","95% CI","p","Holm p"],
           [[x["family"],x["cohort"],x["model"],x["reference"],f(x["delta"]),"["+ ", ".join(map(f,x["ci"]))+"]",
              f'{x["p"]:.4g}',f'{x["holm_p"]:.4g}'] for x in z["paired"]])
        docs["06_cohort_error_analysis"]+=head+table(["하위군","모델","N","MAE","Clinical-only MAE","Δ"],
           [[x["group"],x["model"],x["n"],f(x["mae"]),f(x["clinical_mae"]),f(x["delta"])] for x in z["subgroups"]])
        docs["06_cohort_error_analysis"]+="정규화 EEG 환자 내 특징 분산과 절대오차의 Pearson: "+", ".join(m+" "+f(v) for m,v in z["variance_error_pearson"].items())+".\n\n"
        docs["07_recommended_next_architecture"]+=head
        for r in z["paired"]:
            if r["cohort"]=="all" and r["family"]=="main":
                flag="보정 후 차이 확인" if r["holm_p"]<.05 and (r["ci"][1]<0 or r["ci"][0]>0) else "보정 후 차이 미확인"
                docs["07_recommended_next_architecture"]+=f'- {r["model"]} vs {r["reference"]}: Δ {f(r["delta"])} ({flag}).\n'
        docs["07_recommended_next_architecture"]+="\n"
    docs["07_recommended_next_architecture"]+="Clinical-only와 Clinical-only Residual Control을 유지하고, 정상 EEG와 학습 Shuffle 비교를 고정한 채 새 환자 코호트에서 검증한다. 기존 210명의 반복 탐색에서 나온 성능과 하위군 차이는 독립 일반화 근거로 사용하지 않는다.\n"
    for name,doc in docs.items():
        (stage/(name+".md")).write_text(doc+"\n근거 파일은 동일 디렉터리의 summary.json과 OOF/진단 산출물이다.\n")
