"""B1 비교군: LEAPD (Anjum et al., npj Parkinson's Disease 2024) 재구현.

실행:
    python b1_leapd.py --root C:\\medley_data --out C:\\medley_data\\results\\b1

원 논문 방식
  1. 채널마다 EEG를 대역 필터 → 선형예측부호화(LPC) 계수로 압축
  2. 학습 환자를 인지저하군(MoCA < 26)과 정상군으로 나누고, 각 군의 LPC 벡터로 PCA 부분공간을 만듦
  3. 새 EEG가 두 부분공간에서 얼마나 떨어져 있는지 거리 D1(정상군), D2(저하군)를 재서
     지수 rho = D2 / (D1 + D2) 계산 (정상군에 가까울수록 1에 가까움)
  4. 채널별 지수를 기하평균으로 합침

우리 조건에 맞춘 변경 사항 (보고서에 기록할 것)
  - 원 논문 8채널 중 PO7이 데이터에 없어 7채널(leapd_7) 사용
  - 공식 코드를 확보하지 못해 논문 설명을 바탕으로 재구현
  - 원 논문은 지수와 MoCA의 상관을 평가 → 우리는 지수를 선형회귀로 MoCA 점수로 바꿔 MAE 평가
  - 학습 환자의 지수는 내부 5-fold 교차 적합으로 계산 (자기 MoCA가 자기 지수에 들어가지 않도록)
  - 하이퍼파라미터(필터 대역, LPC 차수, 부분공간 차원)는 원 논문처럼 스피어만 상관이 아니라
    팀 규칙에 따라 검증 묶음 MAE로 선택. 채널별 최적 대역 대신 모든 채널에 같은 대역 사용
  - LPC는 5초 구간마다 계산하고, 구간별 지수를 환자별로 평균
결정적 알고리즘이므로 seed 반복 없이 1회 실행.
"""
import argparse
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
CUTOFF = 26          # MoCA < 26 = 인지저하 (원 논문 기준)
BANDS = [(1, 40), (1, 15), (4, 30)]
ORDERS = [3, 5, 7]
DIMS = [1, 2]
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


def lpc(x, order):
    """자기상관법 LPC. x: [..., T] → [..., order]"""
    x = x - x.mean(axis=-1, keepdims=True)
    T = x.shape[-1]
    r = np.stack([(x[..., : T - k] * x[..., k:]).sum(-1) for k in range(order + 1)], axis=-1)
    flat = r.reshape(-1, order + 1)
    out = np.empty((flat.shape[0], order))
    for i, ri in enumerate(flat):
        c = ri[:-1].copy()
        c[0] += EPS + 1e-9 * c[0]
        out[i] = solve_toeplitz(c, ri[1:])
    return out.reshape(*x.shape[:-1], order)


def load_lpc(root, out):
    """대역 × 차수마다 [환자] → [W, 7, order] LPC 계수를 계산해 캐시."""
    cache = out / "lpc_cache.npz"
    cfg = json.loads((root / "config/channel_config.json").read_text(encoding="utf-8-sig"))
    idx = [cfg["canonical_channel_order"].index(c) for c in LEAPD_7]
    man = read_csv(root / "manifests/preprocessed_eeg_manifest.csv")
    uids = [r["subject_uid"] for r in man]
    if cache.is_file():
        z = np.load(cache, allow_pickle=False)
        return uids, {(b, o): [z[f"{b[0]}_{b[1]}_{o}_{i}"] for i in range(len(uids))]
                      for b in BANDS for o in ORDERS}
    store, feats = {}, {}
    sos = {b: butter(4, b, btype="bandpass", fs=FS, output="sos") for b in BANDS}
    for i, r in enumerate(man):
        with np.load(root / r["processed_eeg_path"], allow_pickle=False) as pack:
            x = pack["windows"][:, idx, :].astype(np.float64)       # [W, 7, 1000]
        for b in BANDS:
            xf = sosfiltfilt(sos[b], x, axis=-1)
            for o in ORDERS:
                a = lpc(xf, o)
                feats.setdefault((b, o), []).append(a)
                store[f"{b[0]}_{b[1]}_{o}_{i}"] = a
        if (i + 1) % 30 == 0:
            print(f"    LPC 계산 {i + 1}/{len(man)}")
    np.savez(cache, **store)
    return uids, feats


class Subspace:
    def __init__(self, v, k):
        self.mu = v.mean(0)
        _, _, vt = np.linalg.svd(v - self.mu, full_matrices=False)
        self.U = vt[:k].T

    def dist(self, v):
        d = v - self.mu
        return np.linalg.norm(d - (d @ self.U) @ self.U.T, axis=-1)


def fit_leapd(feat, ytr, train_ids, k):
    """채널별로 (정상군, 저하군) 부분공간을 학습 환자로 만듦."""
    models = []
    for c in range(len(LEAPD_7)):
        groups = {}
        for g, cond in (("normal", lambda m: m >= CUTOFF), ("impaired", lambda m: m < CUTOFF)):
            sel = [feat[s][:, c, :] for s, m in zip(train_ids, ytr) if cond(m)]
            groups[g] = Subspace(np.concatenate(sel), k)
        models.append(groups)
    return models


def leapd_index(models, feat, ids):
    """환자별 LEAPD 지수: 구간별 rho를 평균하고 채널별로 기하평균."""
    out = []
    for s in ids:
        chans = []
        for c, g in enumerate(models):
            v = feat[s][:, c, :]
            d1, d2 = g["normal"].dist(v), g["impaired"].dist(v)
            chans.append(np.mean(d2 / (d1 + d2 + EPS)))
        out.append(np.exp(np.mean(np.log(np.clip(chans, EPS, None)))))
    return np.array(out)


def linfit(x, y):
    A = np.stack([x, np.ones_like(x)], 1)
    return np.linalg.lstsq(A, y, rcond=None)[0]


def crossfit_train_index(feat, ids, y, k, n_inner=5, seed=0):
    """학습 환자의 지수를 내부 교차 적합으로 계산."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ids))
    idx = np.empty(len(ids))
    for part in np.array_split(order, n_inner):
        rest = np.setdiff1d(order, part)
        m = fit_leapd(feat, y[rest], [ids[i] for i in rest], k)
        idx[part] = leapd_index(m, feat, [ids[i] for i in part])
    return idx


def metrics(y, p):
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

    print("[1] 대역 필터 + LPC 계수 계산 (처음 한 번만 몇 분 걸림)")
    uids, feats = load_lpc(root, out)
    y = {r["subject_uid"]: float(r["moca_total"]) for r in read_csv(root / "labels/targets.csv")}
    print(f"    환자 {len(uids)}명, 인지저하(MoCA<{CUTOFF}) {sum(y[u] < CUTOFF for u in uids)}명")

    grid = list(product(BANDS, ORDERS, DIMS))
    oof, chosen = [], []
    print(f"[2] 폴드별 학습 (설정 후보 {len(grid)}개를 검증 MAE로 선택)")
    for kf in range(1, 6):
        fold = json.loads((root / "splits" / f"fold_{kf}.json").read_text())
        tr, va, te = fold["train"], fold["val"], fold["test"]
        ytr, yva, yte = (np.array([y[u] for u in s]) for s in (tr, va, te))
        best = None
        for band, order, k in grid:
            feat = dict(zip(uids, feats[(band, order)]))
            tr_idx = crossfit_train_index(feat, tr, ytr, k)
            coef = linfit(tr_idx, ytr)
            model = fit_leapd(feat, ytr, tr, k)
            va_idx = leapd_index(model, feat, va)
            mae = np.mean(np.abs(coef[0] * va_idx + coef[1] - yva))
            if best is None or mae < best[0]:
                best = (mae, band, order, k, coef, model, feat)
        mae, band, order, k, coef, model, feat = best
        te_idx = leapd_index(model, feat, te)
        pred = coef[0] * te_idx + coef[1]
        chosen.append({"fold": kf, "val_MAE": round(mae, 4), "band_Hz": f"{band[0]}-{band[1]}",
                       "lpc_order": order, "pca_dim": k, "slope": round(coef[0], 3), "intercept": round(coef[1], 3)})
        print(f"    폴드 {kf}: 대역 {band[0]}-{band[1]} Hz, LPC {order}차, 차원 {k}, 검증 MAE {mae:.3f}")
        oof += [{"subject_uid": u, "cohort": cohort_of(u), "fold": kf, "seed": "deterministic", "model": "B1_LEAPD",
                 "leapd_index": round(float(i), 5), "y_true": t, "y_pred": round(float(p), 4),
                 "absolute_error": round(abs(float(p) - t), 4)} for u, i, t, p in zip(te, te_idx, yte, pred)]

    for name, rows in (("oof_predictions.csv", oof), ("selected_params.csv", chosen)):
        with open(out / name, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    yt = np.array([r["y_true"] for r in oof]); yp = np.array([r["y_pred"] for r in oof])
    ix = np.array([r["leapd_index"] for r in oof])
    mt = metrics(yt, yp)
    by = {c: np.mean([r["absolute_error"] for r in oof if r["cohort"] == c]) for c in ("PD-EEG", "Iowa")}
    with open(out / "summary.csv", "w", encoding="utf-8", newline="") as fh:
        row = {"model": "B1_LEAPD", **{k: round(v, 4) for k, v in mt.items()},
               "index_vs_MoCA_Spearman": round(spearmanr(ix, yt)[0], 4),
               **{f"MAE_{c}": round(v, 4) for c, v in by.items()}}
        w = csv.DictWriter(fh, fieldnames=list(row)); w.writeheader(); w.writerow(row)

    print("\n[3] 결과 (시험 묶음 5폴드 OOF, 환자 단위)")
    print(f"    MAE {mt['MAE']:.3f} / RMSE {mt['RMSE']:.3f} / R2 {mt['R2']:.3f} / Spearman {mt['Spearman']:.3f}")
    print(f"    LEAPD 지수와 MoCA의 스피어만 상관: {spearmanr(ix, yt)[0]:.3f} (원 논문 Iowa 약 0.68, 직접 비교 불가)")
    print(f"    코호트별 MAE: PD-EEG {by['PD-EEG']:.3f} / Iowa {by['Iowa']:.3f}")
    print("    비교 기준: 평균 예측 2.772, B2 SVR 2.706, LEAD+Ridge 2.541, Clinical-only 2.404")
    print(f"    저장 위치: {out}")


if __name__ == "__main__":
    main()
