"""B2 비교군: 대역 파워 특징 + SVR (Betrouni 2019 기반), E4 Ridge 재현 포함.

실행:
    python b2_spectral.py --root C:\\medley_data --out C:\\medley_data\\results\\b2

하는 일
  1. 210명 전원의 20채널 스펙트럼 특징 8종을 E4 방식으로 계산해 캐시로 저장
     (Welch, Hann, 2초=400샘플, 50% 겹침, 1–40 Hz 상대 파워, 구간별 PSD의 중앙값)
  2. E4 재현: 7ch × 8특징 = 56개 → Ridge  (E4 보고값 MAE 2.7789)
              7ch 평균 8개       → Ridge  (E4 보고값 MAE 2.7716)
  3. B2 본 실험: 7ch × 8특징 56개 → SVR
모델 선택은 폴드마다 학습 묶음으로 적합, 검증 묶음 MAE로 하이퍼파라미터 선택, 시험 묶음은 마지막 평가에만 사용.
Ridge와 SVR은 결과가 매번 같으므로(결정적) seed 반복 없이 1회 실행.
"""
import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.signal import welch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

FS = 200
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
FEATURES = ["log_rel_delta", "log_rel_theta", "log_rel_alpha", "log_rel_beta",
            "log_alpha_theta", "log_slow_fast", "alpha_peak_freq", "mean_freq"]
LEAPD_7 = ["P8", "CP1", "CP2", "P6", "O2", "P4", "F4"]
EPS = 1e-12


def find_root(root):
    for cand in [root, *root.glob("*"), *root.glob("*/*")]:
        if (cand / "labels" / "targets.csv").is_file():
            return cand
    raise SystemExit(f"labels/targets.csv 를 {root} 아래에서 찾지 못했습니다.")


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def subject_features(windows):
    """windows: [W, C, 1000] → [C, 8] 특징."""
    f, p = welch(windows, fs=FS, window="hann", nperseg=400, noverlap=200, axis=-1)  # [W, C, F]
    psd = np.median(p, axis=0)                                                       # 구간 중앙값 [C, F]
    keep = (f >= 1) & (f <= 40)
    f, psd = f[keep], psd[:, keep]
    psd = psd / (psd.sum(axis=1, keepdims=True) + EPS)                               # 1–40 Hz 재정규화
    band = {b: psd[:, (f >= lo) & (f < hi)].sum(axis=1) for b, (lo, hi) in BANDS.items()}
    a_mask = (f >= 8) & (f <= 13)
    out = np.stack([
        np.log(band["delta"] + EPS), np.log(band["theta"] + EPS),
        np.log(band["alpha"] + EPS), np.log(band["beta"] + EPS),
        np.log((band["alpha"] + EPS) / (band["theta"] + EPS)),
        np.log((band["delta"] + band["theta"] + EPS) / (band["alpha"] + band["beta"] + EPS)),
        f[a_mask][np.argmax(psd[:, a_mask], axis=1)],
        (psd * f).sum(axis=1) / (psd.sum(axis=1) + EPS),
    ], axis=1)
    return out


def extract_all(root, cache):
    """20채널 전체 특징을 계산해 캐시(CSV)로 저장. 이미 있으면 읽기만 함."""
    cfg = json.loads((root / "config/channel_config.json").read_text(encoding="utf-8-sig"))
    order = cfg["canonical_channel_order"]
    if not cache.is_file():
        man = read_csv(root / "manifests/preprocessed_eeg_manifest.csv")
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["subject_uid"] + [f"{ch}__{ft}" for ch in order for ft in FEATURES])
            for i, r in enumerate(man, 1):
                with np.load(root / r["processed_eeg_path"], allow_pickle=False) as pack:
                    x = pack["windows"].astype(np.float64)
                w.writerow([r["subject_uid"]] + [f"{v:.8g}" for v in subject_features(x).ravel()])
                if i % 30 == 0:
                    print(f"    특징 추출 {i}/{len(man)}")
    rows = read_csv(cache)
    cols = [c for c in rows[0] if c != "subject_uid"]
    X = {r["subject_uid"]: np.array([float(r[c]) for c in cols]) for r in rows}
    return X, cols


def cohort_of(uid):
    u = uid.lower()
    if "iowa" in u or "ds004584" in u:
        return "Iowa"
    if "pd_eeg" in u or "pdeeg" in u or "ds007526" in u:
        return "PD-EEG"
    return "unknown"


def fit_select(make, grid, Xtr, ytr, Xva, yva):
    """학습 묶음으로 적합하고 검증 MAE가 가장 낮은 설정을 고름."""
    best = None
    for params in grid:
        sc = StandardScaler().fit(Xtr)
        m = make(**params).fit(sc.transform(Xtr), ytr)
        mae = np.mean(np.abs(m.predict(sc.transform(Xva)) - yva))
        if best is None or mae < best[0]:
            best = (mae, params, sc, m)
    return best


def metrics(y, p):
    from scipy.stats import pearsonr, spearmanr
    e = p - y
    return {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2)),
            "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2),
            "Pearson": pearsonr(y, p)[0], "Spearman": spearmanr(y, p)[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root, out = find_root(Path(a.root)), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    print("[1] 스펙트럼 특징 추출 (처음 한 번만 몇 분 걸림)")
    X, cols = extract_all(root, out / "spectral_features_20ch.csv")
    y = {r["subject_uid"]: float(r["moca_total"]) for r in read_csv(root / "labels/targets.csv")}
    idx56 = [cols.index(f"{ch}__{ft}") for ch in LEAPD_7 for ft in FEATURES]
    print(f"    환자 {len(X)}명, 저장 특징 {len(cols)}개(20ch×8), 사용 특징 7ch×8 = {len(idx56)}개")

    def view(name, uid):
        v = X[uid][idx56]
        return v if name.endswith("56") else v.reshape(7, 8).mean(axis=0)   # 7ch 평균 8개

    alphas = [{"alpha": a} for a in 10.0 ** np.arange(-2, 6)]
    svr = [{"kernel": k, "C": c, "epsilon": e, "gamma": g}
           for k, c, e, g in product(["linear", "rbf"], [0.1, 1, 10, 100], [0.1, 0.5, 1.0], ["scale", 0.01, 0.1])
           if not (k == "linear" and g != "scale")]
    models = {
        "E4재현_Ridge_7ch평균8": (Ridge, alphas),
        "E4재현_Ridge_7ch채널별56": (Ridge, alphas),
        "B2_SVR_7ch채널별56": (SVR, svr),
    }

    oof, chosen = [], []
    for k in range(1, 6):
        fold = json.loads((root / "splits" / f"fold_{k}.json").read_text())
        for name, (make, grid) in models.items():
            get = lambda s: (np.array([view(name, u) for u in fold[s]]), np.array([y[u] for u in fold[s]]))
            (Xtr, ytr), (Xva, yva), (Xte, yte) = get("train"), get("val"), get("test")
            val_mae, params, sc, m = fit_select(make, grid, Xtr, ytr, Xva, yva)
            pred = m.predict(sc.transform(Xte))
            chosen.append({"model": name, "fold": k, "val_MAE": round(val_mae, 4), "params": json.dumps(params)})
            oof += [{"subject_uid": u, "cohort": cohort_of(u), "fold": k, "seed": "deterministic", "model": name,
                     "y_true": t, "y_pred": round(float(q), 4), "absolute_error": round(abs(float(q) - t), 4)}
                    for u, t, q in zip(fold["test"], yte, pred)]

    with open(out / "oof_predictions.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(oof[0])); w.writeheader(); w.writerows(oof)
    with open(out / "selected_params.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(chosen[0])); w.writeheader(); w.writerows(chosen)

    print("\n[2] 결과 (시험 묶음 5폴드 OOF, 환자 단위)")
    print(f"    {'모델':<26}{'MAE':>8}{'RMSE':>8}{'R2':>8}{'Spearman':>10}   PD-EEG MAE / Iowa MAE")
    summary = []
    for name in models:
        rows = [r for r in oof if r["model"] == name]
        yt, yp = np.array([r["y_true"] for r in rows]), np.array([r["y_pred"] for r in rows])
        mt = metrics(yt, yp)
        by = {c: np.mean([r["absolute_error"] for r in rows if r["cohort"] == c]) for c in ("PD-EEG", "Iowa")
              if any(r["cohort"] == c for r in rows)}
        summary.append({"model": name, **{k: round(v, 4) for k, v in mt.items()},
                        **{f"MAE_{c}": round(v, 4) for c, v in by.items()}})
        coh = " / ".join(f"{v:.3f}" for v in by.values()) or "코호트 구분 불가"
        print(f"    {name:<26}{mt['MAE']:>8.3f}{mt['RMSE']:>8.3f}{mt['R2']:>8.3f}{mt['Spearman']:>10.3f}   {coh}")
    with open(out / "summary.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[-1])); w.writeheader(); w.writerows(summary)

    print("\n    비교 기준: E4 보고값 7ch평균8 2.7716 / 채널별56 2.7789, 평균 예측 2.772, Clinical-only 2.404")
    print(f"    저장 위치: {out}")
    print(f"    환자 ID 예시(코호트 구분 확인용): {list(X)[:2]}")


if __name__ == "__main__":
    main()
