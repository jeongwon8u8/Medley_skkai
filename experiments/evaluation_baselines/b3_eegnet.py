"""B3 비교군: EEGNet (Lawhern et al., J. Neural Eng. 2018) MoCA 회귀판.

실행 (RunPod 터미널):
    python b3_eegnet.py --root /workspace/data --out /workspace/results/b3 --seeds 0
    # 스크리닝 후 최종: --seeds 0 1 2 3 4 5 6 7 8 9

원 논문 구조 유지 (EEGNet-8,2)
  시간 합성곱(F1=8, 커널 = 샘플링 주파수의 절반) → 채널 방향 depthwise 합성곱(D=2)
  → separable 합성곱(F2=16) → ELU, 평균 풀링, dropout 0.25 (원 논문의 피험자 간 설정)
우리 조건에 맞춘 변경 사항 (보고서에 기록할 것)
  - 분류 출력(softmax) → 회귀 출력 1개, 손실은 MSE (MoCA를 학습 묶음 평균·표준편차로 표준화)
  - 입력: 7채널(leapd_7) × 5초 구간(200 Hz, 1000샘플). 원 논문은 128 Hz라 시간 커널 64 → 우리는 100
  - 사전학습 없이 처음부터 학습
  - 환자 균형 샘플링: 에폭마다 학습 환자당 구간 8개를 뽑아 구간 수가 많은 환자가 과대 반영되지 않게 함
  - 환자별 예측 = 그 환자 모든 구간 예측의 평균. 조기 종료와 모델 선택은 검증 환자 단위 MAE로
  - 입력 정규화: 학습 묶음 구간으로 채널별 평균·표준편차 계산
seed별 MAE 평균과 seed 앙상블(환자별 예측 평균) MAE를 따로 기록.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr

FS = 200
CHANNELS = "leapd_7"   # --channels 로 바꿈
N_CH = 7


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


class EEGNet(nn.Module):
    def __init__(self, n_ch, n_t, F1=8, D=2, F2=16, k1=FS // 2, drop=0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, F1, (1, k1), padding=(0, k1 // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(drop),
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(drop),
            nn.Flatten(),
        )
        with torch.no_grad():
            n = self.net(torch.zeros(1, 1, n_ch, n_t)).shape[1]
        self.head = nn.Linear(n, 1)
        # 원 논문의 분류층 max-norm 제약(0.25)을 회귀층에 유지
        self.maxnorm = 0.25

    def forward(self, x):
        return self.head(self.net(x)).squeeze(-1)

    def renorm(self):
        with torch.no_grad():
            w = self.head.weight
            n = w.norm(dim=1, keepdim=True).clamp(min=self.maxnorm)
            w.mul_(self.maxnorm / n)


def load_all(root):
    cfg = json.loads((root / "config/channel_config.json").read_text(encoding="utf-8-sig"))
    chans = cfg[CHANNELS]
    idx = [cfg["canonical_channel_order"].index(c) for c in chans]
    data = {}
    for r in read_csv(root / "manifests/preprocessed_eeg_manifest.csv"):
        with np.load(root / r["processed_eeg_path"], allow_pickle=False) as pack:
            data[r["subject_uid"]] = pack["windows"][:, idx, :].astype(np.float32)   # [W, 7, 1000]
    return data


def predict(model, data, uids, mu, sd, dev, bs=256):
    model.eval()
    out = []
    with torch.no_grad():
        for u in uids:
            x = torch.from_numpy((data[u] - mu) / sd).unsqueeze(1).to(dev)
            p = torch.cat([model(x[i:i + bs]) for i in range(0, len(x), bs)])
            out.append(p.mean().item())
    return np.array(out)


def train_fold(data, y, fold, seed, dev, a):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    tr, va, te = fold["train"], fold["val"], fold["test"]
    allw = np.concatenate([data[u] for u in tr])
    mu = allw.mean(axis=(0, 2), keepdims=True)[0]
    sd = allw.std(axis=(0, 2), keepdims=True)[0] + 1e-6
    ytr = np.array([y[u] for u in tr]); ym, ys = ytr.mean(), ytr.std()
    model = EEGNet(N_CH, data[tr[0]].shape[-1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    best, best_state, wait = np.inf, None, 0
    for ep in range(a.epochs):
        model.train()
        xs, ts = [], []
        for u in tr:                                       # 환자 균형 샘플링
            w = data[u]
            pick = rng.choice(len(w), size=a.per_subject, replace=len(w) < a.per_subject)
            xs.append(w[pick]); ts += [(y[u] - ym) / ys] * a.per_subject
        X = (np.concatenate(xs) - mu) / sd
        T = np.array(ts, dtype=np.float32)
        order = rng.permutation(len(X))
        for i in range(0, len(X), a.batch):
            b = order[i:i + a.batch]
            xb = torch.from_numpy(X[b]).unsqueeze(1).to(dev)
            tb = torch.from_numpy(T[b]).to(dev)
            loss = nn.functional.mse_loss(model(xb), tb)
            opt.zero_grad(); loss.backward(); opt.step(); model.renorm()
        vpred = predict(model, data, va, mu, sd, dev) * ys + ym
        vmae = np.mean(np.abs(vpred - np.array([y[u] for u in va])))
        if vmae < best - 1e-4:
            best, wait = vmae, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_ep = ep + 1
        else:
            wait += 1
            if wait >= a.patience:
                break
    model.load_state_dict(best_state)
    tpred = predict(model, data, te, mu, sd, dev) * ys + ym
    return tpred, best, best_ep


def metrics(y, p):
    e = p - y
    return {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2)),
            "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2),
            "Pearson": pearsonr(y, p)[0], "Spearman": spearmanr(y, p)[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--channels", default="leapd_7", help="leapd_7(기본) 또는 common_20")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--per_subject", type=int, default=8)
    a = ap.parse_args()
    global CHANNELS, N_CH
    CHANNELS = a.channels
    root, out = find_root(Path(a.root)), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[1] 장치: {dev}{' (' + torch.cuda.get_device_name(0) + ')' if dev == 'cuda' else ' — GPU가 안 잡혔어요'}")
    data = load_all(root)
    N_CH = next(iter(data.values())).shape[1]
    print(f"    채널 설정 {CHANNELS}: {N_CH}개")
    y = {r["subject_uid"]: float(r["moca_total"]) for r in read_csv(root / "labels/targets.csv")}
    print(f"    환자 {len(data)}명, 구간 {sum(len(v) for v in data.values())}개 로드")

    oof, log = [], []
    for seed in a.seeds:
        for k in range(1, 6):
            fold = json.loads((root / "splits" / f"fold_{k}.json").read_text())
            t0 = time.time()
            pred, vmae, ep = train_fold(data, y, fold, seed, dev, a)
            log.append({"seed": seed, "fold": k, "val_MAE": round(vmae, 4), "best_epoch": ep,
                        "seconds": round(time.time() - t0, 1)})
            print(f"[2] seed {seed} 폴드 {k}: 검증 MAE {vmae:.3f} (에폭 {ep}), {time.time() - t0:.0f}초")
            oof += [{"subject_uid": u, "cohort": cohort_of(u), "fold": k, "seed": seed, "model": "B3_EEGNet",
                     "y_true": y[u], "y_pred": round(float(p), 4), "absolute_error": round(abs(float(p) - y[u]), 4)}
                    for u, p in zip(fold["test"], pred)]

    def save(name, rows):
        with open(out / name, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    save("oof_predictions.csv", oof)
    save("training_log.csv", log)

    per_seed = []
    for s in a.seeds:
        rows = [r for r in oof if r["seed"] == s]
        per_seed.append(metrics(np.array([r["y_true"] for r in rows]), np.array([r["y_pred"] for r in rows])))
    subj = sorted({r["subject_uid"] for r in oof})
    ens = {u: np.mean([r["y_pred"] for r in oof if r["subject_uid"] == u]) for u in subj}
    ens_rows = [{"subject_uid": u, "cohort": cohort_of(u), "model": "B3_EEGNet_ensemble", "y_true": y[u],
                 "y_pred": round(ens[u], 4), "absolute_error": round(abs(ens[u] - y[u]), 4)} for u in subj]
    save("oof_ensemble.csv", ens_rows)
    me = metrics(np.array([y[u] for u in subj]), np.array([ens[u] for u in subj]))
    by = {c: np.mean([r["absolute_error"] for r in ens_rows if r["cohort"] == c]) for c in ("PD-EEG", "Iowa")}
    seed_mae = [m["MAE"] for m in per_seed]
    summary = {"model": "B3_EEGNet", "n_seeds": len(a.seeds), "seed_mean_MAE": round(np.mean(seed_mae), 4),
               "seed_sd_MAE": round(np.std(seed_mae), 4), "ensemble_MAE": round(me["MAE"], 4),
               **{f"ensemble_{k}": round(v, 4) for k, v in me.items() if k != "MAE"},
               **{f"ensemble_MAE_{c}": round(v, 4) for c, v in by.items()}}
    save("summary.csv", [summary])

    print("\n[3] 결과 (시험 묶음 5폴드 OOF, 환자 단위)")
    print(f"    seed별 MAE 평균 {np.mean(seed_mae):.3f} (SD {np.std(seed_mae):.3f}, seed {len(a.seeds)}개)")
    print(f"    앙상블 MAE {me['MAE']:.3f} / RMSE {me['RMSE']:.3f} / R2 {me['R2']:.3f} / Spearman {me['Spearman']:.3f}")
    print(f"    코호트별 MAE: PD-EEG {by['PD-EEG']:.3f} / Iowa {by['Iowa']:.3f}")
    print("    비교 기준: 평균 예측 2.772, B1 LEAPD 2.783, B2 SVR 2.706, LEAD+Ridge 2.541, Clinical-only 2.404")
    print(f"    저장 위치: {out}")


if __name__ == "__main__":
    main()
