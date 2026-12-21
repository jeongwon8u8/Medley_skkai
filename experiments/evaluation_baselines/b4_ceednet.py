"""B4 비교군: CEEDNet 방식 age-conv (Kim et al., NeuroImage 2023) MoCA 회귀판.

실행 (RunPod 터미널):
    # B4-0 EEG만 (임상정보 없이도 실행 가능)
    python b4_ceednet.py --root /workspace/data --out /workspace/results/b4_eeg --inputs none --seeds 0
    # B4-1 EEG + 나이 (원 논문에 가까운 조건, Clinical_Dataset 필요)
    python b4_ceednet.py --root /workspace/data --clinical /workspace/clinical --out /workspace/results/b4_age --inputs age --seeds 0
    # B4-2 EEG + 나이 + 성별 (+ 운동점수 파일이 있으면 --motor 로 추가)
    python b4_ceednet.py --root /workspace/data --clinical /workspace/clinical --out /workspace/results/b4_all --inputs age sex --seeds 0

원 논문 방식
  - 1D ResNet-18 계열 합성곱 신경망으로 EEG를 처리
  - age-conv: 나이 값을 EEG와 같은 길이의 채널로 만들어 입력 단계에서 EEG 채널 옆에 붙임
우리 조건에 맞춘 변경 사항 (보고서에 기록할 것)
  - 공식 코드의 9개 모델 앙상블(약 2.6억 파라미터) 대신 1D ResNet-18 단일 모델만 사용 (210명 규모)
  - 공식 코드를 그대로 쓰지 않고 논문 구조(1D ResNet-18 + age-conv)를 바탕으로 재구현.
    첫 합성곱 커널 크기 등 세부 값은 공식 코드와 다를 수 있음 → 공식 저장소(ipis-mjkim/caueeg-ceednet)와 대조 필요
  - 분류 → MoCA 회귀(출력 1개, MSE). 원 논문의 랜덤 크롭·MixUp 증강은 사용하지 않음
  - 입력: 7채널 × 5초(1000샘플) + 임상 채널. 임상값은 학습 묶음 통계로 표준화
  - 나이 외에 성별·운동점수를 같은 방식으로 붙이는 것은 우리 팀 조건에 맞춘 확장
  - 학습 방식은 B3 EEGNet과 같음: 환자 균형 샘플링, 검증 환자 MAE로 조기 종료, 환자별 예측 = 구간 예측 평균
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

CHANNELS = "leapd_7"   # --channels 로 바꿈
N_CH = 7


def find_root(root):
    for cand in [root, *root.glob("*"), *root.glob("*/*")]:
        if (cand / "labels" / "targets.csv").is_file():
            return cand
    raise SystemExit(f"labels/targets.csv 를 {root} 아래에서 찾지 못했습니다.")


def find_file(root, name):
    hits = sorted(Path(root).rglob(name))
    if not hits:
        raise SystemExit(f"{root} 아래에서 {name} 을 찾지 못했습니다.")
    return hits[0]


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def cohort_of(uid):
    u = uid.lower()
    return "Iowa" if "iowa" in u else "PD-EEG" if "pd_eeg" in u or "pdeeg" in u else "unknown"


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 9, stride, 4, bias=False); self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 9, 1, 4, bias=False); self.b2 = nn.BatchNorm1d(cout)
        self.skip = (nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))
                     if stride != 1 or cin != cout else nn.Identity())
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.b2(self.c2(self.act(self.b1(self.c1(x))))) + self.skip(x))


class ResNet18_1D(nn.Module):
    def __init__(self, n_in, width=64, drop=0.3):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv1d(n_in, w, 41, 2, 20, bias=False), nn.BatchNorm1d(w), nn.ReLU(),
                                  nn.MaxPool1d(3, 2, 1))
        layers, cin = [], w
        for cout, stride in [(w, 1), (w, 1), (2 * w, 2), (2 * w, 1), (4 * w, 2), (4 * w, 1), (8 * w, 2), (8 * w, 1)]:
            layers.append(Block(cin, cout, stride)); cin = cout
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(drop), nn.Linear(cin, 1))

    def forward(self, x):
        return self.head(self.body(self.stem(x))).squeeze(-1)


def load_eeg(root):
    cfg = json.loads((root / "config/channel_config.json").read_text(encoding="utf-8-sig"))
    chans = cfg[CHANNELS]
    idx = [cfg["canonical_channel_order"].index(c) for c in chans]
    data = {}
    for r in read_csv(root / "manifests/preprocessed_eeg_manifest.csv"):
        with np.load(root / r["processed_eeg_path"], allow_pickle=False) as pack:
            data[r["subject_uid"]] = pack["windows"][:, idx, :].astype(np.float32)
    return data


def load_clinical(a, uids):
    """임상 입력 표: {uid: {"age":..., "sex":..., "motor":...}}"""
    rows = {}
    if a.clinical:
        for r in read_csv(find_file(a.clinical, "clinical_features.csv")):
            rows[r["subject_uid"]] = {"age": float(r["age"]), "sex": 1.0 if r["sex"] == "M" else 0.0}
    if a.motor:
        # motor_scores.csv: cohort, participant_id(sub-xxx), motor  → 패키지 uid(예: pd_eeg__sub-031)와 코호트+sub 번호로 연결
        import re
        table = {(r["cohort"], r["participant_id"]): (float(r["motor"]) if r["motor"] not in ("", "nan", "n/a") else np.nan)
                 for r in read_csv(a.motor)}
        for u in uids:
            m = re.search(r"sub-[A-Za-z0-9]+", u)
            key = (cohort_of(u), m.group(0) if m else None)
            if key not in table:
                raise SystemExit(f"환자 {u} 의 운동점수를 motor 파일에서 찾지 못했습니다 (찾은 키: {key}).")
            rows.setdefault(u, {})["motor"] = table[key]
        miss = [u for u in uids if np.isnan(rows[u]["motor"])]
        print(f"    운동점수 연결 {len(uids) - len(miss)}명, 결측 {len(miss)}명 (결측은 학습 묶음 평균으로 채움)")
    need = [v for v in a.inputs if v != "none"]
    for u in uids:
        for v in need:
            if v not in rows.get(u, {}):
                raise SystemExit(f"환자 {u} 의 '{v}' 값이 없습니다. --clinical / --motor 경로를 확인하세요.")
    return rows


def clin_vector(rows, uids, names, tr):
    """학습 묶음 통계로 표준화(결측은 학습 평균 → 0). 반환 {uid: [k]}"""
    out = {u: [] for u in uids}
    for v in names:
        x = np.array([rows[u][v] for u in tr], dtype=float)
        m, s = np.nanmean(x), np.nanstd(x) + 1e-6
        for u in uids:
            val = rows[u][v]
            out[u].append(0.0 if np.isnan(val) else (val - m) / s)
    return {u: np.array(v, dtype=np.float32) for u, v in out.items()}


def with_clin(x, c):
    """x: [N, 7, T], c: [k] → age-conv: 임상값을 시간축으로 반복해 채널로 붙임"""
    if c is None or len(c) == 0:
        return x
    rep = np.broadcast_to(c[None, :, None], (x.shape[0], len(c), x.shape[-1]))
    return np.concatenate([x, rep], axis=1)


def predict(model, data, uids, cv, mu, sd, dev, bs=256):
    model.eval(); out = []
    with torch.no_grad():
        for u in uids:
            x = with_clin((data[u] - mu) / sd, cv.get(u) if cv else None)
            x = torch.from_numpy(np.ascontiguousarray(x)).to(dev)
            out.append(torch.cat([model(x[i:i + bs]) for i in range(0, len(x), bs)]).mean().item())
    return np.array(out)


def train_fold(data, y, fold, seed, dev, a, rows):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    tr, va, te = fold["train"], fold["val"], fold["test"]
    names = [v for v in a.inputs if v != "none"]
    cv = clin_vector(rows, tr + va + te, names, tr) if names else None
    allw = np.concatenate([data[u] for u in tr])
    mu = allw.mean(axis=(0, 2), keepdims=True)[0]; sd = allw.std(axis=(0, 2), keepdims=True)[0] + 1e-6
    ytr = np.array([y[u] for u in tr]); ym, ys = ytr.mean(), ytr.std()
    model = ResNet18_1D(N_CH + len(names), width=a.width).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    best, best_state, wait, best_ep = np.inf, None, 0, 0
    for ep in range(a.epochs):
        model.train()
        xs, ts = [], []
        for u in tr:
            w = data[u]
            pick = rng.choice(len(w), size=a.per_subject, replace=len(w) < a.per_subject)
            xs.append(with_clin((w[pick] - mu) / sd, cv[u] if cv else None))
            ts += [(y[u] - ym) / ys] * a.per_subject
        X = np.concatenate(xs).astype(np.float32); T = np.array(ts, dtype=np.float32)
        order = rng.permutation(len(X))
        for i in range(0, len(X), a.batch):
            b = order[i:i + a.batch]
            loss = nn.functional.mse_loss(model(torch.from_numpy(X[b]).to(dev)), torch.from_numpy(T[b]).to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        vmae = np.mean(np.abs(predict(model, data, va, cv, mu, sd, dev) * ys + ym - np.array([y[u] for u in va])))
        if vmae < best - 1e-4:
            best, wait, best_ep = vmae, 0, ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= a.patience:
                break
    model.load_state_dict(best_state)
    return predict(model, data, te, cv, mu, sd, dev) * ys + ym, best, best_ep


def metrics(y, p):
    e = p - y
    return {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2)),
            "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2),
            "Pearson": pearsonr(y, p)[0], "Spearman": spearmanr(y, p)[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clinical", help="Clinical_Dataset 압축 푼 폴더 (clinical_features.csv 포함)")
    ap.add_argument("--motor", help="motor_scores.csv (cohort, participant_id, motor)")
    ap.add_argument("--inputs", nargs="+", default=["none"], choices=["none", "age", "sex", "motor"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--channels", default="leapd_7", help="leapd_7(기본) 또는 common_20")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--per_subject", type=int, default=8)
    a = ap.parse_args()
    global CHANNELS, N_CH
    CHANNELS = a.channels
    root, out = find_root(Path(a.root)), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tag = "B4_CEEDNet_" + ("EEG" if a.inputs == ["none"] else "EEG+" + "+".join(a.inputs))
    print(f"[1] 장치: {dev}{' (' + torch.cuda.get_device_name(0) + ')' if dev == 'cuda' else ' — GPU가 안 잡혔어요'} / 조건: {tag}")
    data = load_eeg(root)
    N_CH = next(iter(data.values())).shape[1]
    print(f"    채널 설정 {CHANNELS}: {N_CH}개")
    y = {r["subject_uid"]: float(r["moca_total"]) for r in read_csv(root / "labels/targets.csv")}
    rows = load_clinical(a, list(data))
    n_par = sum(p.numel() for p in ResNet18_1D(N_CH + len([v for v in a.inputs if v != "none"]), a.width).parameters())
    print(f"    환자 {len(data)}명, 구간 {sum(len(v) for v in data.values())}개, 모델 파라미터 {n_par / 1e6:.1f}M")

    oof, log = [], []
    for seed in a.seeds:
        for k in range(1, 6):
            fold = json.loads((root / "splits" / f"fold_{k}.json").read_text())
            t0 = time.time()
            pred, vmae, ep = train_fold(data, y, fold, seed, dev, a, rows)
            log.append({"seed": seed, "fold": k, "val_MAE": round(vmae, 4), "best_epoch": ep, "seconds": round(time.time() - t0, 1)})
            print(f"[2] seed {seed} 폴드 {k}: 검증 MAE {vmae:.3f} (에폭 {ep}), {time.time() - t0:.0f}초")
            oof += [{"subject_uid": u, "cohort": cohort_of(u), "fold": k, "seed": seed, "model": tag, "y_true": y[u],
                     "y_pred": round(float(p), 4), "absolute_error": round(abs(float(p) - y[u]), 4)}
                    for u, p in zip(fold["test"], pred)]

    def save(name, rs):
        with open(out / name, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)
    save("oof_predictions.csv", oof); save("training_log.csv", log)
    seed_mae = [metrics(np.array([r["y_true"] for r in oof if r["seed"] == s]),
                        np.array([r["y_pred"] for r in oof if r["seed"] == s]))["MAE"] for s in a.seeds]
    subj = sorted({r["subject_uid"] for r in oof})
    ens = {u: np.mean([r["y_pred"] for r in oof if r["subject_uid"] == u]) for u in subj}
    ens_rows = [{"subject_uid": u, "cohort": cohort_of(u), "model": tag + "_ensemble", "y_true": y[u],
                 "y_pred": round(ens[u], 4), "absolute_error": round(abs(ens[u] - y[u]), 4)} for u in subj]
    save("oof_ensemble.csv", ens_rows)
    me = metrics(np.array([y[u] for u in subj]), np.array([ens[u] for u in subj]))
    by = {c: np.mean([r["absolute_error"] for r in ens_rows if r["cohort"] == c]) for c in ("PD-EEG", "Iowa")}
    save("summary.csv", [{"model": tag, "n_seeds": len(a.seeds), "seed_mean_MAE": round(np.mean(seed_mae), 4),
                          "seed_sd_MAE": round(np.std(seed_mae), 4), "ensemble_MAE": round(me["MAE"], 4),
                          **{f"ensemble_{k}": round(v, 4) for k, v in me.items() if k != "MAE"},
                          **{f"ensemble_MAE_{c}": round(v, 4) for c, v in by.items()}}])
    print("\n[3] 결과 (시험 묶음 5폴드 OOF, 환자 단위)")
    print(f"    seed별 MAE 평균 {np.mean(seed_mae):.3f} (SD {np.std(seed_mae):.3f}, seed {len(a.seeds)}개)")
    print(f"    앙상블 MAE {me['MAE']:.3f} / RMSE {me['RMSE']:.3f} / R2 {me['R2']:.3f} / Spearman {me['Spearman']:.3f}")
    print(f"    코호트별 MAE: PD-EEG {by['PD-EEG']:.3f} / Iowa {by['Iowa']:.3f}")
    print("    비교 기준: 평균 예측 2.772, B2 SVR 2.706, LEAD+Ridge 2.541, Clinical-only 2.404")
    print(f"    저장 위치: {out}")


if __name__ == "__main__":
    main()
