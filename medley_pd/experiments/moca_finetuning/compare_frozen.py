"""고정(frozen) 인코더 vs 미세조정 인코더 비교 — 같은 5폴드, 같은 Ridge 평가

설정(인코더 × 채널)마다 세 가지를 비교한다.
  고정+Ridge     : 사전학습 가중치 그대로 특징 추출 (학습 없음) → Ridge
  미세조정+Ridge : 미세조정 때 저장한 폴드별 features.npz → Ridge
  미세조정(끝층) : 미세조정 모델의 회귀층 예측 그대로 (metrics.json, 참고)

Ridge: 폴드의 학습 묶음으로 학습, 검증 묶음으로 alpha 선택, 시험 묶음으로 평가.
기준선: 학습 묶음 MoCA 평균으로 모두 예측.

실행 (run_moca.py 와 같은 폴더, setup·train 이 끝난 뒤):
  python compare_frozen.py
  python compare_frozen.py --runs lead:common_20 lead:leapd_7
출력:
  moca_ft_work/frozen/<인코더_채널>/features_all.npz   고정 인코더 피험자별 특징 (Fusion 비교용)
  moca_ft_work/compare_by_fold.csv, compare_summary.csv
"""
import torch  # 다른 패키지보다 먼저 (Windows DLL 충돌 방지)
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import moca_data as md          # noqa: E402
import moca_finetune as ft      # noqa: E402

WORK = HERE / "moca_ft_work"
ALL_RUNS = ["lead:common_20", "lead:leapd_7", "cbramod:common_20", "cbramod:leapd_7"]
ALPHAS = np.logspace(-1, 5, 13)


def frozen_features(enc, ch, cache, paths, device):
    """사전학습 가중치 그대로, 전체 210명의 피험자별 특징 (구간 특징 평균)"""
    out = WORK / "frozen" / f"{enc}_{ch}" / "features_all.npz"
    if out.is_file():
        d = np.load(out, allow_pickle=False)
        return dict(zip([str(u) for u in d["uids"]], d["features"]))
    model = ft.build_model(enc, paths, cache.channels, ft.DEFAULTS, pretrained=True).to(device)
    uids = sorted(cache.x)
    X, owner, counts = cache.windows(uids)
    _, fw = ft.predict_windows(model, X, device, 256, False)
    F = np.zeros((len(uids), fw.shape[1]), dtype=np.float64)
    np.add.at(F, owner, fw)
    F = (F / counts[:, None]).astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, uids=np.array(uids), features=F, channels=np.array(cache.channels))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return dict(zip(uids, F))


def finetuned_features(enc, ch, fold):
    f = WORK / "runs" / f"{enc}_{ch}" / f"fold{fold}" / "features.npz"
    if not f.is_file():
        return None
    d = np.load(f, allow_pickle=False)
    feats = {}
    for s in ("train", "val", "test"):
        feats.update(zip([str(u) for u in d[f"{s}_uids"]], d[f"{s}_features"]))
    return feats


def ridge_eval(feat_of, split, cache):
    X = {s: np.stack([feat_of[u] for u in split[s]]).astype(np.float64) for s in ("train", "val", "test")}
    y = {s: cache.targets(split[s]) for s in ("train", "val", "test")}
    best = None
    for a in ALPHAS:
        m = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(X["train"], y["train"])
        mae = float(np.mean(np.abs(m.predict(X["val"]) - y["val"])))
        if best is None or mae < best[0]:
            best = (mae, a, m)
    pred = best[2].predict(X["test"])
    return md.metrics_by_cohort(split["test"], y["test"], pred, cache.cohort), float(best[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=ALL_RUNS)
    ap.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    a = ap.parse_args()
    paths = json.loads((WORK / "paths.json").read_text(encoding="utf-8"))
    root = paths["data_root"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"장치: {device}")

    rows = []
    for spec in a.runs:
        enc, ch = spec.split(":")
        cache = md.SubjectCache(root, ch, enc)
        frozen = frozen_features(enc, ch, cache, paths, device)
        print(f"[{enc}_{ch}] 고정 특징 {len(frozen)}명 × {len(next(iter(frozen.values())))}차원")
        for k in a.folds:
            split = md.read_fold(root, k)
            y_tr, y_te = cache.targets(split["train"]), cache.targets(split["test"])
            base = float(np.mean(np.abs(y_te - y_tr.mean())))
            variants = [("고정+Ridge", frozen), ("미세조정+Ridge", finetuned_features(enc, ch, k))]
            for name, feats in variants:
                if feats is None:
                    print(f"  fold{k} {name}: 미세조정 결과 없음 → 건너뜀")
                    continue
                res, alpha = ridge_eval(feats, split, cache)
                for part, m in res.items():
                    rows.append(dict(run=f"{enc}_{ch}", variant=name, fold=k, cohort=part, alpha=alpha,
                                     baseline_mae=base if part == "all" else None,
                                     **{x: m[x] for x in ("n", "mae", "rmse", "r2", "spearman")}))
                t = res["all"]
                print(f"  fold{k} {name:12s} 시험 MAE {t['mae']:.3f} (기준선 {base:.3f})  Spearman {t['spearman']:.3f}")
            mj = WORK / "runs" / f"{enc}_{ch}" / f"fold{k}" / "metrics.json"
            if mj.is_file():
                m = json.loads(mj.read_text())
                for part, d in m["test"].items():
                    rows.append(dict(run=f"{enc}_{ch}", variant="미세조정(끝층)", fold=k, cohort=part, alpha=None,
                                     baseline_mae=base if part == "all" else None,
                                     **{x: d[x] for x in ("n", "mae", "rmse", "r2", "spearman")}))
        del cache

    with (WORK / "compare_by_fold.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for run in dict.fromkeys(r["run"] for r in rows):
        for v in ("고정+Ridge", "미세조정+Ridge", "미세조정(끝층)"):
            al = [r for r in rows if r["run"] == run and r["variant"] == v and r["cohort"] == "all"]
            if not al:
                continue
            mae = np.array([r["mae"] for r in al])
            base = np.array([r["baseline_mae"] for r in al])
            pd_ = [r for r in rows if r["run"] == run and r["variant"] == v and r["cohort"] == "pd_eeg"]
            summary.append(dict(
                run=run, variant=v, folds=len(al),
                mae=f"{mae.mean():.3f} ± {mae.std():.3f}",
                vs_baseline=f"{(mae - base).mean():+.3f}",
                better_folds=f"{int((mae < base).sum())}/{len(al)}",
                r2=f"{np.mean([r['r2'] for r in al]):.3f}",
                spearman=f"{np.nanmean([r['spearman'] for r in al]):.3f}",
                pd_eeg_mae=f"{np.mean([r['mae'] for r in pd_]):.3f}" if pd_ else "",
                pd_eeg_spearman=f"{np.nanmean([r['spearman'] for r in pd_]):.3f}" if pd_ else ""))
    with (WORK / "compare_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    print("\n== 시험 묶음 (5폴드 평균). vs_baseline 음수면 기준선보다 좋음 ==")
    print(f"{'설정':20s} {'방식':14s} {'MAE':15s} {'기준선대비':>8s} {'나은폴드':>6s} {'R2':>7s} {'Spearman':>8s} {'PD MAE':>7s} {'PD Sp':>6s}")
    for s in summary:
        print(f"{s['run']:20s} {s['variant']:14s} {s['mae']:15s} {s['vs_baseline']:>8s} {s['better_folds']:>6s} "
              f"{s['r2']:>7s} {s['spearman']:>8s} {s['pd_eeg_mae']:>7s} {s['pd_eeg_spearman']:>6s}")
    print(f"\n저장: {WORK / 'compare_summary.csv'}")


if __name__ == "__main__":
    main()
