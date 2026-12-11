"""Assemble locked seed predictions and report patient-paired comparisons."""
import csv
import os
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from __main__ import (
    OUT, MODES, SEEDS, NEW_SEEDS, CHANNELS, FAMILIES,
    bootstrap_mean, collect, holm, key, old_inventory,
    read, references, save_json, scores, sha256, sha_plan, validated, wilcoxon,
)

GROUPS = {"all": "전체", "pd_eeg": "PD-EEG", "iowa": "Iowa"}
BASE = "concat_residual"


@contextmanager
def publish_directory(destination):
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent, prefix=".evaluation-") as staging:
        stage = Path(staging)/"evaluation"
        stage.mkdir(mode=0o700)
        yield stage
        for root, _, files in os.walk(stage, topdown=False):
            for name in files:
                with (Path(root)/name).open("rb") as file:
                    os.fsync(file.fileno())
            fsync_directory(root)
        stage.rename(destination)
        fsync_directory(destination.parent)


def fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_csv(path, ref, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("subject_uid", "cohort", "fold", "target", *columns))
        writer.writerows(zip(*ref[:4], *columns.values()))


def masks(ref):
    return {group: (np.ones(210, dtype=bool) if group == "all" else ref[1]==group)
            for group in GROUPS}


def compare(family, scope, ref, pairs):
    out = []
    for group, mask in masks(ref).items():
        batch = []
        for left, right, p, q in pairs:
            y = ref[3][mask]
            delta = np.abs(p[mask]-y)-np.abs(q[mask]-y)
            batch.append(dict(family=family, scope=scope, cohort=group, first=left, second=right,
                              n=int(mask.sum()), delta=float(delta.mean()),
                              ci=bootstrap_mean(delta,draws=10000,seed=7), **wilcoxon(delta)))
        for row, p in zip(batch, holm([row["p"] for row in batch])):
            row["holm_p"] = float(p)
        out.extend(batch)
    return out


def model_summary(p, ref, val):
    y = ref[3]
    pred5, pred10 = p[:,:5].mean(1), p.mean(1)
    variance = p.var(1)
    errors = np.abs(pred10-y)
    details = {}
    for group, mask in masks(ref).items():
        corr = np.corrcoef(variance[mask], errors[mask])[0,1] if variance[mask].std() and errors[mask].std() else None
        details[group] = dict(ensemble5=scores(y[mask],pred5[mask]), ensemble10=scores(y[mask],pred10[mask]),
                              mean_variance=float(variance[mask].mean()),
                              variance_error_pearson=None if corr is None else float(corr))
    seed_scores = {str(seed):scores(y,p[:,i]) for i,seed in enumerate(SEEDS)}
    maes = np.array([s["mae"] for s in seed_scores.values()])
    params = {v["params"] for v in val}
    assert len(params)==1
    assert len(val)==50
    return dict(cohorts=details, seeds=seed_scores, seed_mae_mean=float(maes.mean()),
                seed_mae_sd=float(maes.std(ddof=1)), seed_mae_min=float(maes.min()), seed_mae_max=float(maes.max()),
                val_mae_5=float(np.mean([v["validation_mae"] for v in val[:25]])),
                val_mae_10=float(np.mean([v["validation_mae"] for v in val])), params=params.pop(),
                fallback=sum(int(v["fallback"]) for v in val))


def evaluate():
    manifest=read(OUT/"manifest.json")
    old, provenance = old_inventory()
    assert old == manifest["existing"] and provenance == manifest["provenance"]
    assert sha_plan() == manifest["source"]
    proof=OUT/"reproduced_5seed"
    for name, digest in manifest["reproduced_5seed_hashes"].items():
        assert sha256(proof/name)==digest
    train_root=OUT/"validation"
    checks={}
    for ch in CHANNELS:
        for m in MODES:
            for fold in range(1,6):
                for seed in NEW_SEEDS:
                    unit=key(ch,fold,m,seed)
                    checks[unit]=validated(train_root/unit)
    assert len(checks)==350
    evaluation=OUT/"evaluation"
    with publish_directory(evaluation) as stage:
        stats, ensembles, summary, refs = [], {}, {}, {}
        for ch in CHANNELS:
            label=f"{ch}ch"
            ref=refs[ch]=references(ch)
            new=collect(ch, NEW_SEEDS, lambda k:train_root/k/"checkpoint.pt",ref)
            with np.load(proof/f"{ch}ch.npz",allow_pickle=False) as cache:
                np.testing.assert_array_equal(cache["uid"],ref[0])
                np.testing.assert_array_equal(cache["fold"],ref[2])
                previous={m:cache[m] for m in MODES}
            from __main__ import variants
            original_diagnostics=variants.OUT/f"oof/{ch}ch_diagnostics.npz"
            with np.load(original_diagnostics,allow_pickle=False) as original:
                np.testing.assert_array_equal(original["uid"],ref[0])
                np.testing.assert_array_equal(original["fold"],ref[2])
                for m in variants.METHODS:
                    stored=original[f"prediction_{m}"]
                    assert stored.shape==(210,5)
                    np.testing.assert_allclose(stored,previous[m],atol=5e-6,rtol=1e-7)
                    previous[m]=stored
            both={m:np.concatenate((previous[m],new[m]),axis=1) for m in MODES}
            p5,p10=({m:p[:,:n].mean(1) for m,p in both.items()} for n in (5,10))
            ensembles[ch]=p10
            result=summary[label]={}
            for m,p in both.items():
                np.testing.assert_allclose(p5[m],ref[4][m],atol=5e-6,rtol=1e-7)
                assert p.shape==(210,10) and np.isfinite(p).all()
                vals=[]
                for seed_list, root in ((SEEDS[:5],parent_for(m)), (NEW_SEEDS,train_root)):
                    for fold in range(1,6):
                        for seed in seed_list:
                            vals.append(read(root/key(ch,fold,m,seed)/"validation.json"))
                result[m]=model_summary(p,ref,vals)
                write_csv(stage/f"predictions/individual_seed_oof/{label}/{m}.csv",ref,
                          {f"seed{seed}":p[:,idx] for idx,seed in enumerate(SEEDS)})
            for n,p in ((5,p5),(10,p10)):
                write_csv(stage/f"predictions/ensemble_{n}seed/{label}.csv",ref,
                          {**p,"clinical_only":ref[5]})
            write_csv(stage/f"predictions/variance_{label}.csv",ref,{m:p.var(1) for m,p in both.items()})
            stats+=compare("ensemble_size",label,ref,[(m+"_10",m+"_5",p10[m],p5[m]) for m in MODES])
            stats+=compare("architecture",label,ref,[(m,BASE,p10[m],p10[BASE]) for m in MODES if m!=BASE])
            stats+=compare("clinical",label,ref,[(m,"clinical_only",p10[m],ref[5]) for m in MODES])
        for a,b in zip(refs[7][:4],refs[20][:4]):
            np.testing.assert_array_equal(a,b)
        stats+=compare("channels","7ch−20ch",refs[7],[(m+"_7ch",m+"_20ch",ensembles[7][m],ensembles[20][m]) for m in MODES])
        stat_path=stage/"statistics"
        stat_path.mkdir()
        save_json(stat_path/"paired.json",dict(families=FAMILIES,rows=stats))
        save_json(stat_path/"metrics.json",summary)
        save_json(stage/"integrity.json",dict(existing=350,new=checks,total=700,
                  evaluator_sha256=sha256(Path(__file__)), manifest_sha256=sha256(OUT/"manifest.json"),
                  reused_diagnostics={f"{ch}ch": sha256(variants.OUT/f"oof/{ch}ch_diagnostics.npz") for ch in CHANNELS}))
        build_reports(stage,summary,stats)
    print("Verified 700 units, 14 ensemble OOF and 140 individual-seed OOF",flush=True)


def parent_for(m):
    from __main__ import parent
    return parent(m)/"validation"


def table(headers, rows):
    return "\n".join("| "+" | ".join(map(str,row))+" |" for row in
                     [headers,["---"]*len(headers),*rows])+"\n\n"


def f(value):
    return "N/A" if value is None else f"{value:.4f}"


def build_reports(stage, summary, stats):
    docs={}
    docs["01_seed_configuration"]="""# Seed 구성 및 체크포인트 검증

- 임상 MLP 10개는 기존 임상 예측과 [B,10,8] hidden 캐시를 제공한다. 이번에 변경한 seed는 Fusion 학습 seed다.
- 기존 Fusion seed 7, 17, 27, 37, 47의 체크포인트 350개를 원본 경로에서 SHA-256 및 모델 state 로딩으로 검증했다.
- 신규 Fusion seed 57, 67, 77, 87, 97의 체크포인트 350개를 저장했다. 첫 실행은 7ch Concat Residual Fold 1 Seed 57로 검증했다.
- 고정 210명, PD-EEG 110명/Iowa 100명, Fold별 134/34/42명. LEAD 캐시, 임상 cross-fitting, Train-only scaling과 validation fallback을 기존 코드에서 재사용했다.
- AdamW, LR 0.0003, WD 0.001, 배치 16, 최대 100 epoch, Validation MAE patience 12, SmoothL1 표준화 잔차, gradient clip 1.
- 5-Seed 재현값은 기존 OOF CSV의 환자별 평균과 비교했다. 신규 변형 5종은 저장된 seed별 예측을 재현값과 대조 후 재사용했다. 기본 2종은 원본 체크포인트에서 seed별 예측을 복원했다. 예측을 평균한 후 MAE를 계산했다.

근거는 `../../manifest.json`, `../../reproduced_5seed/metrics.json`, `../integrity.json`이다.
"""
    docs["02_5seed_vs_10seed"]="# 5-Seed와 10-Seed 비교\n\nΔ는 10−5 MAE다. 보조 지표는 5→10 순으로 표시했다.\n\n"
    docs["03_individual_seed_stability"]="# 개별 Seed 안정성\n\nMAE SD는 표본표준편차(ddof=1)다. 환자별 분산은 10개 seed 예측의 모집단 분산이다. Fusion seed 변동을 나타내며 보정된 임상 예측 불확실성으로 해석할 수 없다.\n\n"
    docs["04_10seed_model_comparison"]="# 10-Seed 모델 비교\n\nValidation은 Fold × Seed별 MAE 평균이다. OOF 순위는 전체 환자 MAE의 기술적 순위다.\n\n"
    docs["05_statistical_analysis"]="# 환자별 paired 비교\n\nΔ는 왼쪽−오른쪽의 환자별 절대오차 차이 평균이다. 동일 환자의 두 오차를 함께 재표본추출한 percentile bootstrap 10,000회와 양측 Wilcoxon 검정을 사용했다. 5-Seed와 10-Seed는 기존 seed를 공유한다.\n\n"
    docs["06_final_recommendation"]="# 후속 검증 추천\n\n"
    comparison, stability, cohort_rows, performance_by_cohort = [], [], [], []
    for ch, models in summary.items():
        rank=[]
        for index, (m,z) in enumerate(sorted(models.items(),key=lambda kv:kv[1]["cohorts"]["all"]["ensemble10"]["mae"]),1):
            v=z["cohorts"]["all"]
            a,b=v["ensemble5"],v["ensemble10"]
            comparison.append([ch,m,f(a["mae"]),f(b["mae"]),f(b["mae"]-a["mae"]),
                               *[f(a[k])+" → "+f(b[k]) for k in ("rmse","r2","pearson","spearman")]])
            one=z["seeds"]
            stability.append([ch,m,", ".join(f(x["mae"]) for x in one.values()),
                              ", ".join(f(x["rmse"]) for x in one.values()),f(z["seed_mae_mean"])+" ± "+f(z["seed_mae_sd"]),
                              f(z["seed_mae_min"])+" / "+f(z["seed_mae_max"])])
            cohort_rows.extend([ch,m,g,f(c["mean_variance"]),f(c["variance_error_pearson"])] for g,c in z["cohorts"].items())
            for group in ("pd_eeg", "iowa"):
                cohort = z["cohorts"][group]
                performance_by_cohort.append([ch, m, GROUPS[group],
                    *[f(cohort["ensemble5"][k])+" → "+f(cohort["ensemble10"][k])
                      for k in ("mae","rmse","r2","pearson","spearman")]])
            rank.append([index,m,f(z["val_mae_5"]),f(z["val_mae_10"]),
                         *[f(b[k]) for k in ("mae","rmse","r2","pearson","spearman")],
                         *[f(z["cohorts"][g]["ensemble5"]["mae"])+" → "+f(z["cohorts"][g]["ensemble10"]["mae"]) for g in ("pd_eeg","iowa")],z["params"],z["fallback"]])
        docs["04_10seed_model_comparison"]+=f"## {ch}\n\n"+table(["순위","모델","Val MAE 5","Val MAE 10","OOF MAE","RMSE","R²","Pearson","Spearman","PD-EEG MAE 5→10","Iowa MAE 5→10","파라미터","fallback / 50"],rank)
        best=rank[0][1]
        z=models[best]
        base=models[BASE]
        contrast=next((r for r in stats if r["family"]=="architecture" and r["scope"]==ch and r["cohort"]=="all" and r["first"]==best),None)
        docs["06_final_recommendation"]+=f"- {ch} 최저 OOF MAE는 **{best}** {rank[0][4]}이다. Seed MAE SD {f(z['seed_mae_sd'])}, 파라미터 {z['params']:,}개. 기존 Concat Residual의 Seed MAE SD {f(base['seed_mae_sd'])}, 파라미터 {base['params']:,}개. 두 코호트의 MAE(5→10)는 PD-EEG {rank[0][9]}, Iowa {rank[0][10]}이다.\n"
        if contrast:
            docs["06_final_recommendation"]+=f"  - Concat Residual 대비 Δ {f(contrast['delta'])}, CI [{', '.join(map(f,contrast['ci']))}], Holm p {contrast['holm_p']:.4g}.\n"
    docs["04_10seed_model_comparison"]+="## 코호트별 보조 지표 (5→10)\n\n"+table(
        ["채널","모델","코호트","MAE","RMSE","R²","Pearson","Spearman"],performance_by_cohort)
    docs["02_5seed_vs_10seed"]+=table(["채널","모델","MAE 5","MAE 10","Δ MAE","RMSE","R²","Pearson","Spearman"],comparison)
    docs["03_individual_seed_stability"]+="Seed 순서 7, 17, 27, 37, 47, 57, 67, 77, 87, 97.\n\n"+table(["채널","모델","Seed별 MAE","Seed별 RMSE","MAE 평균 ± SD","최소 / 최대"],stability)+table(["채널","모델","코호트","평균 예측 분산","분산−절대오차 Pearson"],cohort_rows)
    for family, definition in FAMILIES.items():
        docs["05_statistical_analysis"]+=f"## {family}\n\nHolm 보정 범위는 {definition}이다.\n\n"
        docs["05_statistical_analysis"]+=table(["채널","코호트","비교","Δ MAE","95% CI","p","Holm p"],
          [[x["scope"],x["cohort"],x["first"]+" − "+x["second"],f(x["delta"]),
            "["+", ".join(map(f,x["ci"]))+"]",f"{x['p']:.4g}",f"{x['holm_p']:.4g}"] for x in stats if x["family"]==family])
    changes=[r for r in stats if r["family"]=="ensemble_size" and r["cohort"]=="all"]
    for r in changes:
        if r["first"]==BASE+"_10":
            docs["06_final_recommendation"]+=f"\n{r['scope']} Concat Residual의 10−5 Seed Δ는 {f(r['delta'])}, CI [{', '.join(map(f,r['ci']))}], Holm p {r['holm_p']:.4g}이다.\n"
    improved=sum(r["delta"]<0 for r in changes)
    supported_changes=[r for r in changes if r["ci"][1]<0 and r["holm_p"]<.05]
    docs["06_final_recommendation"]+=f"\n14개 모델·채널 중 {improved}개에서 10-Seed의 관측 MAE가 낮았다. paired CI와 Holm 보정이 함께 개선을 지지한 경우는 {len(supported_changes)}개였다.\n"
    supported=[r for r in stats if r["family"]=="architecture" and r["cohort"]=="all" and r["delta"]<0 and r["ci"][1]<0 and r["holm_p"]<.05]
    selected=", ".join(r["scope"]+" "+r["first"] for r in supported) if supported else "기존 Concat Residual"
    docs["06_final_recommendation"]+=f"\n독립 환자 코호트 후속 검증에는 **{selected}**을 우선한다. 동일 210명 및 기존 OOF를 확인한 뒤 수행한 탐색적 확장이므로, 이번 OOF 순위를 독립 일반화 성능으로 해석하지 않는다.\n"
    target=stage/"reports"
    target.mkdir()
    for name,data in docs.items():
        with (target/(name+".md")).open("x") as file:
            file.write(data+"\n근거 파일은 `../statistics/metrics.json`, `../statistics/paired.json`, `../predictions/`이다.\n")
