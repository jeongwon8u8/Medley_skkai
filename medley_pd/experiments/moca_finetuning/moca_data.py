"""MoCA 미세조정용 데이터 처리 (NumPy만 사용)

- 입력: PR #4 의 EEG_Dataset 패키지 (압축 푼 폴더). dataset/scripts/package_loader.SubjectDataset 으로 읽는다.
- 패키지 EEG: 피험자마다 [W, 20, 5, 200] (5초 구간, 200 Hz, 평균 기준, 0.3–45 Hz, μV/100)
- 인코더별 입력
    cbramod: [W, C, 5, 200] 그대로 (CBraMod 사전학습과 같은 μV/100, 1초 패치 5개)
    lead:    5초 구간 앞 4초를 2초(400샘플) 2개로 잘라 [2W, 400, C], 구간·채널별 z-score (LEAD normalize_batch_ts 와 같음)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ENCODERS = ("lead", "cbramod")
CHANNEL_CONFIGS = ("common_20", "common_17", "leapd_7")
FS = 200
LEAD_SEG = 400  # 2초


def _subject_dataset_class(root):
    """패키지 안의 package_loader.py 를 불러온다 (저장소 dataset/scripts 와 같은 파일)"""
    scripts = Path(root) / "scripts"
    if not (scripts / "package_loader.py").is_file():
        raise FileNotFoundError(f"{scripts}/package_loader.py 가 없습니다. EEG_Dataset 압축을 푼 폴더를 root 로 지정하세요")
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from package_loader import SubjectDataset
    return SubjectDataset


def read_cohorts(root):
    """subject_uid → cohort (pd_eeg / iowa). 평가 분리용 메타데이터이며 입력으로 쓰지 않는다"""
    path = Path(root) / "manifests" / "preprocessed_eeg_manifest.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {r["subject_uid"]: r["cohort"] for r in csv.DictReader(f)}


def read_fold(root, fold_id):
    fold = json.loads((Path(root) / "splits" / f"fold_{fold_id}.json").read_text())
    return {k: list(fold[k]) for k in ("train", "val", "test")}


def zscore(x, axis):
    """LEAD normalize_batch_ts 와 같은 표준화 (표준편차 0 이면 1)"""
    m = x.mean(axis=axis, keepdims=True)
    s = x.std(axis=axis, keepdims=True)
    s[s == 0] = 1.0
    return (x - m) / s


def to_encoder_input(eeg, encoder):
    """피험자 EEG [W, C, 5, 200] → 인코더 입력 배열"""
    if eeg.ndim != 4 or eeg.shape[2:] != (5, 200):
        raise ValueError(f"패키지 EEG 모양은 [W, C, 5, 200] 이어야 합니다: {eeg.shape}")
    W, C = eeg.shape[:2]
    if encoder == "cbramod":
        return np.ascontiguousarray(eeg, dtype=np.float32)                       # [W, C, 5, 200]
    if encoder == "lead":
        x = eeg.reshape(W, C, 5 * FS)[:, :, : 2 * LEAD_SEG]                     # 앞 4초 (마지막 1초 버림)
        x = x.reshape(W, C, 2, LEAD_SEG).transpose(0, 2, 1, 3).reshape(2 * W, C, LEAD_SEG)
        x = zscore(x.astype(np.float32), axis=2)                                 # 구간·채널별
        return np.ascontiguousarray(x.transpose(0, 2, 1), dtype=np.float32)      # [2W, 400, C] (LEAD 입력 순서)
    raise ValueError(f"encoder 는 {ENCODERS} 중 하나: {encoder}")


def resolve_channels(root, channel_config):
    """채널 설정 → (패키지 설정 이름, 그 안에서 고를 위치 또는 None, 최종 채널 목록)

    - 이름: common_20 | common_17 | leapd_7 (패키지 config/channel_config.json)
    - 직접 지정: 'P8+CP1+O2' 처럼 + 로 이은 채널 이름 (common_20 안의 채널만 가능, 순서 유지)
    """
    cfg = json.loads((Path(root) / "config" / "channel_config.json").read_text(encoding="utf-8-sig"))
    if channel_config in CHANNEL_CONFIGS:
        return channel_config, None, list(cfg[channel_config])
    names = [c.strip() for c in str(channel_config).split("+") if c.strip()]
    base = cfg["common_20"]
    lower = {c.lower(): c for c in base}
    bad = [c for c in names if c.lower() not in lower]
    if not names or bad or len(set(n.lower() for n in names)) != len(names):
        raise ValueError(f"채널 설정 '{channel_config}': 이름 {CHANNEL_CONFIGS} 이거나, "
                         f"common_20 {base} 안의 채널을 + 로 이어 쓰세요 (없는 채널: {bad})")
    chosen = [lower[c.lower()] for c in names]
    return "common_20", [base.index(c) for c in chosen], chosen


class SubjectCache:
    """한 채널 설정의 피험자 210명 EEG 를 메모리에 한 번만 올려둔다 (20채널 약 0.7 GB)"""

    def __init__(self, root, channel_config, encoder):
        base_config, subset, _ = resolve_channels(root, channel_config)
        self.root = Path(root)
        self.channel_config = channel_config
        self.encoder = encoder
        SubjectDataset = _subject_dataset_class(root)
        self.cohort = read_cohorts(root)
        self.x, self.y = {}, {}
        self.channels = None
        fold = read_fold(root, 1)                                                 # 1번 폴드의 세 묶음 = 전체 210명
        for split in ("train", "val", "test"):
            ds = SubjectDataset(self.root, fold_id=1, split=split, channel_config=base_config)
            self.channels = list(ds.channels) if subset is None else [ds.channels[i] for i in subset]
            for i in range(len(ds)):
                s = ds[i]
                eeg = s["eeg"] if subset is None else s["eeg"][:, subset]
                self.x[s["subject_uid"]] = to_encoder_input(eeg, encoder)
                self.y[s["subject_uid"]] = float(s["target"])
        n = sum(len(v) for v in fold.values())
        if len(self.x) != n:
            raise RuntimeError(f"피험자 수가 맞지 않습니다: {len(self.x)} != {n}")

    def windows(self, uids):
        """피험자 목록 → (X, 구간별 피험자 번호, 피험자별 구간 수)"""
        xs = [self.x[u] for u in uids]
        counts = np.array([len(x) for x in xs])
        owner = np.repeat(np.arange(len(uids)), counts)
        return np.concatenate(xs), owner, counts

    def targets(self, uids):
        return np.array([self.y[u] for u in uids], dtype=np.float64)


def subject_balanced_weights(counts):
    """구간마다 1/(그 피험자의 구간 수) → 한 에폭에서 피험자가 고르게 뽑힘 (패키지 정책 uniform_subject_train)"""
    return np.repeat(1.0 / counts, counts)


def subject_mean(pred_windows, owner, n_subjects):
    """구간 예측 → 피험자 예측 (평균)"""
    s = np.bincount(owner, weights=pred_windows, minlength=n_subjects)
    c = np.bincount(owner, minlength=n_subjects)
    return s / c


def _rank(a):
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    # 동점 평균 순위
    vals, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    return (sums / cnt)[inv]


def regression_metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    out = dict(n=int(len(y)), mae=float(np.mean(np.abs(y - p))), rmse=float(np.sqrt(np.mean((y - p) ** 2))))
    ss = np.sum((y - y.mean()) ** 2)
    out["r2"] = float(1 - np.sum((y - p) ** 2) / ss) if ss > 0 else float("nan")
    if len(y) > 2 and np.std(p) > 0 and np.std(y) > 0:
        out["pearson"] = float(np.corrcoef(y, p)[0, 1])
        out["spearman"] = float(np.corrcoef(_rank(y), _rank(p))[0, 1])
    else:
        out["pearson"] = out["spearman"] = float("nan")
    return out


def metrics_by_cohort(uids, y, p, cohort):
    """전체 + 데이터셋별 지표. Iowa 는 LEAD 사전학습에 포함된 데이터라 따로 본다"""
    res = {"all": regression_metrics(y, p)}
    c = np.array([cohort[u] for u in uids])
    for name in sorted(set(c.tolist())):
        m = c == name
        res[name] = regression_metrics(np.asarray(y)[m], np.asarray(p)[m])
    return res
