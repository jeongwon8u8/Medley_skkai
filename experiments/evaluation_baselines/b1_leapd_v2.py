"""B1 비교군 v2: 원 논문(Anjum et al., npj Parkinson's Disease 2024)에 더 가깝게 맞춘 LEAPD.

실행 (채널마다 설정 자동 탐색):
    python b1_leapd_v2.py --root C:\\medley_data --out C:\\medley_data\\results\\b1_v2
실행 (논문 그림 2d 값으로 고정):
    python b1_leapd_v2.py --root C:\\medley_data --out C:\\medley_data\\results\\b1_paper --params paper_params.json
    paper_params.json 예시:
      {"P8": {"band": [2, 29], "order": 7, "dim": 2}, "CP1": {"band": [2, 30], "order": 5, "dim": 2}, ...}

v1 대비 원 논문에 맞춘 점
  - 6차 Butterworth 영위상 대역통과 필터, 대역 탐색 범위 2–34 Hz, LPC 차수 2–10 (논문 본문)
  - 채널마다 대역·차수·부분공간 차원을 따로 선택 (논문은 전극별 최적값 사용)
  - 선택 기준: 지수와 MoCA의 스피어만 상관 (논문의 비용 함수). 단, 우리는 시험 환자를 보지 않도록
    학습 환자 안의 교차 적합 지수로 상관을 계산
  - LPC를 5초 구간마다가 아니라 환자 기록 전체에서 한 번 계산 (구간별 자기상관을 합산)
남은 차이 (보고서에 기록)
  - PO7 없음 → 7채널. 공식 코드 미확보로 재구현. 거리 정규화 방식은 논문에 명시되지 않아 유클리드 거리 사용
  - 지수 → MoCA 점수 변환은 선형회귀 (학습 환자의 교차 적합 지수로 적합)
결정적 알고리즘이므로 seed 반복 없이 1회 실행.
"""
import argparse
import hashlib
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import butter, sosfiltfilt
from scipy.stats import pearsonr, spearmanr

FS = 200
LEAPD_7 = ["P8", "CP1", "CP2", "P6", "O2", "P4", "F4"]
CUTOFF = 26
BANDS = [(2, 8), (2, 13), (2, 20), (2, 29), (2, 34), (4, 13), (4, 29), (8, 29)]
MAXLAG = 10
ORDERS = [3, 5, 7, 9]
EPS = 1e-12


def find_root(root):
    for cand in [root, *root.glob("*"), *root.glob("*/*")]:
        if (cand / "labels" / "targets.csv").is_file():
            return cand
    raise SystemExit(f"labels/targets.csv 를 {root} 아래에서 찾지 못했습니다.")


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def cohort_of(uid):
    u = uid.lower()
    return "Iowa" if "iowa" in u else "PD-EEG" if "pd_eeg" in u or "pdeeg" in u else "unknown"


def autocorr(root, out, bands):
    """환자 × 채널 × 대역의 자기상관(지연 0~10)을 기록 전체에서 합산해 캐시."""
    key = "_".join(f"{a}-{b}" for a, b in bands)
    cache = out / f"autocorr_{hashlib.md5(key.encode()).hexdigest()[:8]}.npz"
    man = read_csv(root / "manifests/preprocessed_eeg_manifest.csv")
    uids = [r["subject_uid"] for r in man]
    if cache.is_file():
        return uids, np.load(cache)["r"]
    cfg = json.loads((root / "config/channel_config.json").read_text(encoding="utf-8-sig"))
    idx = [cfg["canonical_channel_order"].index(c) for c in LEAPD_7]
    sos = [butter(6, b, btype="bandpass", fs=FS, output="sos") for b in bands]
    R = np.zeros((len(uids), len(LEAPD_7), len(bands), MAXLAG + 1))
    for i, r in enumerate(man):
        with np.load(root / r["processed_eeg_path"], allow_pickle=False) as pack:
            x = pack["windows"][:, idx, :].astype(np.float64)       # [W, 7, 1000]
        for j, s in enumerate(sos):
            xf = sosfiltfilt(s, x, axis=-1)
            xf -= xf.mean(axis=-1, keepdims=True)
            T = xf.shape[-1]
            for k in range(MAXLAG + 1):
                R[i, :, j, k] = (xf[..., : T - k] * xf[..., k:]).sum(axis=(0, 2))
        if (i + 1) % 30 == 0:
            print(f"    필터·자기상관 계산 {i + 1}/{len(man)}")
    np.savez(cache, r=R)
    return uids, R


def lpc_from_r(r, order):
    c = r[:order].copy()
    c[0] *= 1 + 1e-9
    return solve_toeplitz(c, r[1: order + 1])


class Subspace:
    def __init__(self, v, k):
        self.mu = v.mean(0)
        _, _, vt = np.linalg.svd(v - self.mu, full_matrices=False)
        self.U = vt[:k].T

    def dist(self, v):
        d = v - self.mu
        return np.linalg.norm(d - (d @ self.U) @ self.U.T, axis=-1)


def channel_index(V, y_fit, fit_idx, apply_idx, k):
    """V: [환자, order] LPC. fit 환자로 두 부분공간을 만들고 apply 환자의 지수 반환."""
    yf = y_fit
    n = Subspace(V[fit_idx][yf >= CUTOFF], k)
    m = Subspace(V[fit_idx][yf < CUTOFF], k)
    d1, d2 = n.dist(V[apply_idx]), m.dist(V[apply_idx])
    return d2 / (d1 + d2 + EPS)


def crossfit(V, y, tr, k, n_inner=5, seed=0):
    perm = np.random.default_rng(seed).permutation(tr)
    out = {}
    for part in np.array_split(perm, n_inner):
        rest = np.setdiff1d(perm, part)
        for s, v in zip(part, channel_index(V, y[rest], rest, part, k)):
            out[s] = v
    return np.array([out[s] for s in tr])


def metrics(y, p):
    e = p - y
    return {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2)),
            "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2),
            "Pearson": pearsonr(y, p)[0], "Spearman": spearmanr(y, p)[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", help="채널별 고정 설정 JSON (논문 그림 2d 값)")
    a = ap.parse_args()
    root, out = find_root(Path(a.root)), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    fixed = None
    bands = list(BANDS)
    if a.params:
        fixed = json.loads(Path(a.params).read_text(encoding="utf-8"))
        missing = [c for c in LEAPD_7 if c not in fixed]
        if missing:
            raise SystemExit(f"--params 에 채널 {missing} 설정이 없습니다.")
        for c in LEAPD_7:
            b = tuple(fixed[c]["band"])
            if b not in bands:
                bands.append(b)

    print("[1] 6차 Butterworth 필터 + 기록 전체 자기상관 계산 (처음 한 번만 몇 분 걸림)")
    uids, R = autocorr(root, out, bands)
    pos = {u: i for i, u in enumerate(uids)}
    y_all = {r["subject_uid"]: float(r["moca_total"]) for r in read_csv(root / "labels/targets.csv")}
    Y = np.array([y_all[u] for u in uids])

    def lpcs(ch, band, order):
        j = bands.index(band)
        return np.array([lpc_from_r(R[i, ch, j], order) for i in range(len(uids))])

    grid = [(b, o, d) for b, o in product(BANDS, ORDERS) for d in range(1, min(o - 1, 3) + 1)]
    mode = "논문 그림 값 고정" if fixed else f"채널마다 {len(grid)}개 설정 중 학습 환자 교차 적합 스피어만으로 선택"
    print(f"[2] 폴드별 학습 ({mode})")

    oof, chosen = [], []
    for kf in range(1, 6):
        fold = json.loads((root / "splits" / f"fold_{kf}.json").read_text())
        tr, va, te = (np.array([pos[u] for u in fold[s]]) for s in ("train", "val", "test"))
        tr_cols, va_cols, te_cols = [], [], []
        for ch, name in enumerate(LEAPD_7):
            if fixed:
                cand = [(tuple(fixed[name]["band"]), int(fixed[name]["order"]), int(fixed[name]["dim"]))]
            else:
                cand = grid
            best = None
            for band, order, k in cand:
                V = lpcs(ch, band, order)
                cf = crossfit(V, Y, tr, k)
                rho = spearmanr(cf, Y[tr])[0] if len(cand) > 1 else 0.0
                if best is None or rho > best[0]:
                    best = (rho, band, order, k, V, cf)
            rho, band, order, k, V, cf = best
            tr_cols.append(cf)
            va_cols.append(channel_index(V, Y[tr], tr, va, k))
            te_cols.append(channel_index(V, Y[tr], tr, te, k))
            chosen.append({"fold": kf, "channel": name, "band_Hz": f"{band[0]}-{band[1]}", "lpc_order": order,
                           "pca_dim": k, "train_crossfit_spearman": round(float(rho), 4)})
        geo = lambda cols: np.exp(np.mean(np.log(np.clip(np.stack(cols, 1), EPS, None)), axis=1))
        itr, iva, ite = geo(tr_cols), geo(va_cols), geo(te_cols)
        coef = np.linalg.lstsq(np.stack([itr, np.ones_like(itr)], 1), Y[tr], rcond=None)[0]
        val_mae = np.mean(np.abs(coef[0] * iva + coef[1] - Y[va]))
        pred = coef[0] * ite + coef[1]
        print(f"    폴드 {kf}: 검증 MAE {val_mae:.3f}, 학습 교차적합 지수-MoCA 스피어만 {spearmanr(itr, Y[tr])[0]:.3f}")
        oof += [{"subject_uid": uids[s], "cohort": cohort_of(uids[s]), "fold": kf, "seed": "deterministic",
                 "model": "B1_LEAPD_v2" + ("_paper" if fixed else ""), "leapd_index": round(float(i), 5),
                 "y_true": Y[s], "y_pred": round(float(p), 4), "absolute_error": round(abs(float(p) - Y[s]), 4)}
                for s, i, p in zip(te, ite, pred)]

    for name, rows in (("oof_predictions.csv", oof), ("selected_params.csv", chosen)):
        with open(out / name, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    yt = np.array([r["y_true"] for r in oof]); yp = np.array([r["y_pred"] for r in oof])
    ix = np.array([r["leapd_index"] for r in oof])
    mt = metrics(yt, yp)
    by = {c: np.mean([r["absolute_error"] for r in oof if r["cohort"] == c]) for c in ("PD-EEG", "Iowa")}
    rho_c = {c: spearmanr([r["leapd_index"] for r in oof if r["cohort"] == c],
                          [r["y_true"] for r in oof if r["cohort"] == c])[0] for c in ("PD-EEG", "Iowa")}
    row = {"model": oof[0]["model"], **{k: round(v, 4) for k, v in mt.items()},
           "index_vs_MoCA_Spearman": round(spearmanr(ix, yt)[0], 4),
           **{f"index_Spearman_{c}": round(v, 4) for c, v in rho_c.items()},
           **{f"MAE_{c}": round(v, 4) for c, v in by.items()}}
    with open(out / "summary.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row)); w.writeheader(); w.writerow(row)

    print("\n[3] 결과 (시험 묶음 5폴드 OOF, 환자 단위)")
    print(f"    MAE {mt['MAE']:.3f} / RMSE {mt['RMSE']:.3f} / R2 {mt['R2']:.3f} / Spearman {mt['Spearman']:.3f}")
    print(f"    LEAPD 지수-MoCA 스피어만: 전체 {spearmanr(ix, yt)[0]:.3f} / PD-EEG {rho_c['PD-EEG']:.3f} / Iowa {rho_c['Iowa']:.3f}")
    print(f"    코호트별 MAE: PD-EEG {by['PD-EEG']:.3f} / Iowa {by['Iowa']:.3f}")
    print("    비교 기준: B1 v1 2.783, 평균 예측 2.772, B2 SVR 2.706, LEAD+Ridge 2.541, Clinical-only 2.404")
    print(f"    채널별 선택 설정: {out / 'selected_params.csv'}")


if __name__ == "__main__":
    main()
