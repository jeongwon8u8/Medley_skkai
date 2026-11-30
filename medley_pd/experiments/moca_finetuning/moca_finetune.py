"""LEAD / CBraMod 를 새 PD 데이터셋(PR #4, 210명, 5-fold)으로 MoCA 회귀 미세조정

- 시작 가중치: LEAD P-Base(사전학습만, seed41) / CBraMod 공개 사전학습 가중치
- 채널: common_20 (기본) / leapd_7 (신경질환 전용, PO7 제외로 7개) / common_17
- 폴드마다 따로 학습: 학습 134명으로 학습, 검증 34명으로 조기 종료·체크포인트 선택, 시험 42명은 마지막 평가만
- 출력(폴드마다):
    encoder.pth      인코더 가중치만 (Medley frozen 어댑터에 weights 로 그대로 넣을 수 있는 형식)
    full.pth         인코더+회귀 헤드+정답 표준화 값+설정
    history.csv      에폭별 손실·검증 MAE
    metrics.json     검증·시험 지표 (전체, pd_eeg, iowa)
    predictions.csv  피험자별 예측 (환자별 결과 → GitHub 에 올리지 말 것)
    features.npz     (선택) 이 폴드 인코더로 뽑은 피험자별 고정 특징 → Fusion 입력
"""
import copy
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import moca_data as md

DEFAULTS = dict(
    seed=0,
    epochs=30,
    patience=5,
    batch_size=32,
    encoder_lr=1e-5,
    head_lr=1e-3,
    weight_decay=0.01,
    clip=1.0,
    loss="mse",            # mse | huber (표준화된 MoCA 기준)
    head_dropout=0.1,
    amp=False,
    eval_batch_size=256,
    max_steps_per_epoch=None,   # 빠른 동작 확인용 (None 이면 에폭당 학습 구간 수만큼)
    export_features=True,
)

LEAD_ARCH = dict(e_layers=12, n_heads=8, d_model=128, d_ff=256, patch_len=50, stride=50, dropout=0.1,
                 activation="gelu", temporal_pos_type="learnable", channel_pos_type="3D",
                 use_sampling_embedding=True, sampling_rate_list=[200, 100, 50],
                 max_patch_positions=1024, max_channel_positions=368)
HEAD_PREFIX = ("projection_head.", "classifier.")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _import_from(repo, module, name):
    """LEAD 와 CBraMod 저장소 모두 최상위 패키지 이름이 models 라서, 불러오기 전에 캐시를 비우고 해당 저장소를 맨 앞에 둔다"""
    repo = str(repo)
    for k in list(sys.modules):
        if k.split(".")[0] in ("models", "layers", "utils", "data_provider"):
            del sys.modules[k]
    while repo in sys.path:
        sys.path.remove(repo)
    sys.path.insert(0, repo)
    import importlib
    mod = importlib.import_module(module)
    if not str(Path(mod.__file__).resolve()).startswith(str(Path(repo).resolve())):
        raise RuntimeError(f"{module} 를 {repo} 가 아닌 곳에서 불러왔습니다: {mod.__file__}")
    return getattr(mod, name)


def _clean_state(path):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    return {k.removeprefix("module."): v for k, v in sd.items()}


# ----------------------------------------------------------------- 인코더 + 회귀 헤드
class LEADRegressor(nn.Module):
    """LEAD(사전학습 구조 그대로) → 채널별 마지막 패치 토큰 GELU → [C×128] → 선형 회귀
    특징은 Medley frozen LEAD 어댑터(pool=channel)와 같은 정의"""
    DATASET_ID = 0

    def __init__(self, lead_repo, weights, channels, head_dropout=0.1):
        super().__init__()
        Model = _import_from(lead_repo, "models.LEAD", "Model")
        a = LEAD_ARCH
        rates = a["sampling_rate_list"]
        mc = SimpleNamespace(
            task_name="pretrain", output_attention=False, patch_len=a["patch_len"], stride=a["stride"],
            enc_in=len(channels), d_model=a["d_model"], n_heads=a["n_heads"], d_ff=a["d_ff"],
            e_layers=a["e_layers"], dropout=a["dropout"], activation=a["activation"], num_class=2,
            contrastive_token_ratio=1.0, augmentations="none",
            channel_names_by_id={self.DATASET_ID: list(channels)},
            montage_by_id={self.DATASET_ID: "standard_1005"},
            use_sampling_embedding=a["use_sampling_embedding"],
            sampling_rate_to_id={r: i for i, r in enumerate(rates)},
            temporal_pos_type=a["temporal_pos_type"], channel_pos_type=a["channel_pos_type"],
            max_patch_positions=a["max_patch_positions"], max_channel_positions=a["max_channel_positions"])
        self.backbone = Model(mc)
        self.load_report = None
        if weights is not None:
            sd = _clean_state(weights)
            own = self.backbone.state_dict()
            bad = [k for k, v in sd.items() if k in own and own[k].shape != v.shape]
            res = self.backbone.load_state_dict(sd, strict=False)
            missing = [k for k in res.missing_keys if not k.startswith(HEAD_PREFIX)]
            if bad or missing or res.unexpected_keys:
                raise RuntimeError(f"LEAD 가중치 불일치: shape {bad[:5]} missing {missing[:5]} unexpected {res.unexpected_keys[:5]}")
            self.load_report = dict(loaded=len(sd), head_missing=len(res.missing_keys))
        # 공개 P-Base 에 없는 대조학습 헤드는 학습하지 않음
        for name, p in self.backbone.named_parameters():
            p.requires_grad_(not name.startswith(HEAD_PREFIX))
        self.n_channels = len(channels)
        self.feat_dim = len(channels) * a["d_model"]
        self.dropout = nn.Dropout(head_dropout)
        self.head = nn.Linear(self.feat_dim, 1)

    def features(self, x):                                          # x [B, 400, C]
        n = x.shape[0]
        lid = torch.zeros(n, 4, device=x.device)
        lid[:, 2] = md.FS
        lid[:, 3] = self.DATASET_ID
        enc, C, P, _, _ = self.backbone._encode_full(x, lid, apply_augmentation=False)
        if C != self.n_channels or P != md.LEAD_SEG // LEAD_ARCH["patch_len"]:
            raise RuntimeError(f"토큰 격자 이상: C={C}, P={P}")
        tok = self.backbone.act(self.backbone._last_token_per_channel(enc, C, P))   # [B, C, 128]
        return tok.reshape(n, -1)

    def forward(self, x):
        return self.head(self.dropout(self.features(x))).squeeze(1)

    def encoder_parameters(self):
        return [p for p in self.backbone.parameters() if p.requires_grad]


class CBraModRegressor(nn.Module):
    """CBraMod → 패치 평균 [C×200] → 선형 회귀. 특징은 Medley frozen CBraMod 어댑터와 같은 정의
    proj_out 은 그대로 두고 쓰지 않음 → 저장한 encoder.pth 를 기존 어댑터가 strict 로 불러올 수 있음"""

    def __init__(self, cbramod_repo, weights, channels, head_dropout=0.1):
        super().__init__()
        CBraMod = _import_from(cbramod_repo, "models.cbramod", "CBraMod")
        self.backbone = CBraMod(in_dim=200, out_dim=200, d_model=200, dim_feedforward=800, seq_len=30,
                                n_layer=12, nhead=8)
        self.load_report = None
        if weights is not None:
            self.backbone.load_state_dict(_clean_state(weights), strict=True)
            self.load_report = dict(loaded="strict")
        self.backbone.proj_out.requires_grad_(False)
        self.n_channels = len(channels)
        self.feat_dim = len(channels) * 200
        self.dropout = nn.Dropout(head_dropout)
        self.head = nn.Linear(self.feat_dim, 1)

    def features(self, x):                                          # x [B, C, 5, 200]
        z = self.backbone.encoder(self.backbone.patch_embedding(x))  # [B, C, 5, 200]
        return z.mean(dim=2).reshape(x.shape[0], -1)

    def forward(self, x):
        return self.head(self.dropout(self.features(x))).squeeze(1)

    def encoder_parameters(self):
        return [p for p in self.backbone.parameters() if p.requires_grad]


def build_model(encoder, paths, channels, cfg, pretrained=True):
    if encoder == "lead":
        m = LEADRegressor(paths["lead_repo"], paths["lead_weights"] if pretrained else None, channels, cfg["head_dropout"])
    elif encoder == "cbramod":
        m = CBraModRegressor(paths["cbramod_repo"], paths["cbramod_weights"] if pretrained else None, channels, cfg["head_dropout"])
    else:
        raise ValueError(encoder)
    nn.init.zeros_(m.head.weight)        # 처음 예측 = 학습 평균 (표준화 0)
    nn.init.zeros_(m.head.bias)
    return m


# ----------------------------------------------------------------- 학습·평가
def _batches(n, bs):
    for i in range(0, n, bs):
        yield slice(i, min(i + bs, n))


@torch.no_grad()
def predict_windows(model, X, device, bs, amp):
    model.eval()
    out, feats = [], []
    for sl in _batches(len(X), bs):
        xb = torch.from_numpy(X[sl]).to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            f = model.features(xb)
            p = model.head(f).squeeze(1)
        out.append(p.float().cpu().numpy())
        feats.append(f.float().cpu().numpy())
    return np.concatenate(out), np.concatenate(feats)


def evaluate(model, cache, uids, stats, device, cfg, return_features=False):
    X, owner, counts = cache.windows(uids)
    pw, fw = predict_windows(model, X, device, cfg["eval_batch_size"], cfg["amp"])
    pred = md.subject_mean(pw, owner, len(uids)) * stats["std"] + stats["mean"]
    y = cache.targets(uids)
    res = dict(uids=uids, y=y, pred=pred, metrics=md.metrics_by_cohort(uids, y, pred, cache.cohort))
    if return_features:
        # 피험자 특징 = 구간 특징 평균 (기존 frozen 파이프라인과 같음)
        F_ = np.zeros((len(uids), fw.shape[1]), dtype=np.float64)
        np.add.at(F_, owner, fw)
        res["features"] = (F_ / counts[:, None]).astype(np.float32)
    return res


def train_fold(encoder, channel_config, fold_id, cache, paths, out_root, cfg=None, log=print):
    cfg = {**DEFAULTS, **(cfg or {})}
    run = f"{encoder}_{channel_config}"
    out = Path(out_root) / run / f"fold{fold_id}"
    if (out / "metrics.json").is_file():
        log(f"[{run} fold{fold_id}] 이미 완료 → 건너뜀 ({out})")
        return json.loads((out / "metrics.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_all(cfg["seed"] * 100 + fold_id)                            # 같은 폴드는 인코더·채널이 달라도 같은 시드

    split = md.read_fold(cache.root, fold_id)
    y_tr = cache.targets(split["train"])
    stats = dict(mean=float(y_tr.mean()), std=float(y_tr.std()))    # 학습 묶음으로만 표준화
    Xtr, own_tr, cnt_tr = cache.windows(split["train"])
    ytr_w = ((y_tr - stats["mean"]) / stats["std"])[own_tr].astype(np.float32)
    w = md.subject_balanced_weights(cnt_tr)
    w = w / w.sum()

    model = build_model(encoder, paths, cache.channels, cfg).to(device)
    opt = torch.optim.AdamW([dict(params=model.encoder_parameters(), lr=cfg["encoder_lr"]),
                             dict(params=model.head.parameters(), lr=cfg["head_lr"])],
                            weight_decay=cfg["weight_decay"])
    loss_fn = nn.MSELoss() if cfg["loss"] == "mse" else nn.HuberLoss(delta=1.0)
    steps = math.ceil(len(Xtr) / cfg["batch_size"])
    if cfg["max_steps_per_epoch"]:
        steps = min(steps, int(cfg["max_steps_per_epoch"]))
    rng = np.random.default_rng(cfg["seed"] * 100 + fold_id)

    mean_val = evaluate_mean_baseline(cache, split, stats)
    log(f"[{run} fold{fold_id}] 학습 {len(split['train'])}명/{len(Xtr)}구간, 에폭당 {steps}단계, "
        f"특징 {model.feat_dim}차원, 가중치 {model.load_report}, 평균 기준선 검증 MAE {mean_val:.3f}")

    best, best_mae, best_epoch, wait, history = None, float("inf"), -1, 0, []
    for epoch in range(cfg["epochs"]):
        t0 = time.time()
        model.train()
        idx = rng.choice(len(Xtr), size=steps * cfg["batch_size"], replace=True, p=w)
        tot = 0.0
        for s in range(steps):
            b = idx[s * cfg["batch_size"]:(s + 1) * cfg["batch_size"]]
            xb = torch.from_numpy(Xtr[b]).to(device, non_blocking=True)
            yb = torch.from_numpy(ytr_w[b]).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg["amp"]):
                pred = model(xb)
            loss = loss_fn(pred.float(), yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"손실이 유한하지 않습니다 (epoch {epoch}, step {s})")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg["clip"])
            opt.step()
            tot += loss.item()
        val = evaluate(model, cache, split["val"], stats, device, cfg)["metrics"]["all"]
        history.append(dict(epoch=epoch, train_loss=tot / steps, val_mae=val["mae"], val_rmse=val["rmse"],
                            val_spearman=val["spearman"], sec=round(time.time() - t0, 1)))
        log(f"  epoch {epoch:2d}  train {tot / steps:.4f}  val MAE {val['mae']:.3f}  "
            f"Spearman {val['spearman']:.3f}  ({time.time() - t0:.0f}s)")
        if val["mae"] < best_mae - 1e-6:
            best_mae, best_epoch, wait = val["mae"], epoch, 0
            best = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            wait += 1
            if wait >= cfg["patience"]:
                log(f"  조기 종료 (최고 epoch {best_epoch}, 검증 MAE {best_mae:.3f})")
                break

    with (out / "history.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, list(history[0]))
        wr.writeheader()
        wr.writerows(history)

    if best is None:
        raise RuntimeError("검증 MAE 가 한 번도 계산되지 않았습니다 (NaN?)")
    model.load_state_dict(best)
    res = {s: evaluate(model, cache, split[s], stats, device, cfg, return_features=cfg["export_features"])
           for s in ("train", "val", "test")}

    meta = dict(encoder=encoder, channel_config=channel_config, channels=cache.channels, fold=fold_id,
                target_mean=stats["mean"], target_std=stats["std"], best_epoch=best_epoch, cfg=cfg,
                feat_dim=model.feat_dim, input=("[N,400,C] 2초·z-score" if encoder == "lead" else "[N,C,5,200] μV/100"))
    torch.save(model.backbone.state_dict(), out / "encoder.pth")
    torch.save(dict(meta=meta, state_dict=model.state_dict()), out / "full.pth")

    with (out / "predictions.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["subject_uid", "cohort", "split", "moca", "pred"])
        for s in ("val", "test"):
            for u, yy, pp in zip(res[s]["uids"], res[s]["y"], res[s]["pred"]):
                wr.writerow([u, cache.cohort[u], s, yy, round(float(pp), 4)])
    if cfg["export_features"]:
        np.savez_compressed(out / "features.npz",
                            **{f"{s}_uids": np.array(res[s]["uids"]) for s in res},
                            **{f"{s}_features": res[s]["features"] for s in res},
                            channels=np.array(cache.channels))

    metrics = dict(meta={k: v for k, v in meta.items() if k != "cfg"},
                   mean_baseline_test_mae=evaluate_mean_baseline(cache, split, stats, "test"),
                   val=res["val"]["metrics"], test=res["test"]["metrics"], train=res["train"]["metrics"])
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    t = metrics["test"]["all"]
    log(f"[{run} fold{fold_id}] 시험 MAE {t['mae']:.3f} (평균 기준선 {metrics['mean_baseline_test_mae']:.3f}), "
        f"Spearman {t['spearman']:.3f} → {out}")
    del model, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def evaluate_mean_baseline(cache, split, stats, which="val"):
    y = cache.targets(split[which])
    return float(np.mean(np.abs(y - stats["mean"])))


def summarize(out_root):
    """모든 실행·폴드의 시험 지표를 한 표로 (폴드 평균 ± 표준편차)"""
    rows = []
    for mj in sorted(Path(out_root).glob("*/fold*/metrics.json")):
        m = json.loads(mj.read_text())
        for part, d in m["test"].items():
            rows.append(dict(run=mj.parent.parent.name, fold=m["meta"]["fold"], cohort=part,
                             best_epoch=m["meta"]["best_epoch"], mean_baseline_mae=m["mean_baseline_test_mae"]
                             if part == "all" else None, **d))
    if not rows:
        return rows, []
    with (Path(out_root) / "summary_by_fold.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    agg = []
    for run in sorted({r["run"] for r in rows}):
        for part in ("all", "pd_eeg", "iowa"):
            rs = [r for r in rows if r["run"] == run and r["cohort"] == part]
            if not rs:
                continue
            a = dict(run=run, cohort=part, folds=len(rs))
            for k in ("mae", "rmse", "r2", "spearman"):
                v = np.array([r[k] for r in rs], float)
                a[k] = f"{np.nanmean(v):.3f} ± {np.nanstd(v):.3f}"
            agg.append(a)
    with (Path(out_root) / "summary.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, list(agg[0]))
        wr.writeheader()
        wr.writerows(agg)
    return rows, agg


def benchmark(encoder, channel_config, cache, paths, cfg=None, steps=5, log=print):
    """학습 몇 단계를 재서 1폴드·전체 예상 시간을 알려준다 (전체 실행 전에 확인)"""
    cfg = {**DEFAULTS, **(cfg or {})}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = md.read_fold(cache.root, 1)
    X, _, _ = cache.windows(split["train"])
    model = build_model(encoder, paths, cache.channels, cfg).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-6)
    bs = cfg["batch_size"]
    times = []
    for s in range(steps + 1):
        xb = torch.from_numpy(X[s * bs:(s + 1) * bs]).to(device)
        t0 = time.time()
        loss = model(xb).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if s:                                                        # 첫 단계는 준비 시간이라 제외
            times.append(time.time() - t0)
    sec = float(np.mean(times))
    per_epoch = sec * math.ceil(len(X) / bs) * 1.15                  # 검증 평가 약 15% 추가
    est = dict(device=str(device), sec_per_step=round(sec, 3), min_per_epoch=round(per_epoch / 60, 1),
               hours_per_fold_15ep=round(per_epoch * 15 / 3600, 2))
    log(f"[{encoder}_{channel_config}] {est}")
    del model, opt
    return est
