"""1단계 데이터 확인 스크립트 (팀 로더 없이 동작).

실행:
    python C:\\medley_data\\check_data.py --root <EEG_Dataset 압축 푼 폴더>
--root 에는 labels, splits, manifests, config 폴더가 바로 들어 있는 폴더를 줍니다.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


def find_root(root):
    # 압축이 한 겹 더 들어간 경우(EEG_Dataset\EEG_Dataset)도 찾아 줌
    for cand in [root, *root.glob("*"), *root.glob("*/*")]:
        if (cand / "labels" / "targets.csv").is_file():
            return cand
    raise SystemExit(f"labels/targets.csv 를 {root} 아래에서 찾지 못했습니다. 압축 푼 위치를 확인하세요.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    root = find_root(Path(p.parse_args().root))
    print(f"[0] 데이터 폴더: {root}")

    labels = list(csv.DictReader(open(root / "labels/targets.csv", encoding="utf-8-sig")))
    print(f"[1] 전체 환자 수: {len(labels)} (기대값 210)")
    print(f"    targets.csv 열: {list(labels[0].keys())}")
    for col in ("cohort", "dataset", "source"):
        if col in labels[0]:
            print(f"    코호트 분포: {dict(Counter(r[col] for r in labels))}")
            break

    tests = []
    for k in range(1, 6):
        fold = json.loads((root / "splits" / f"fold_{k}.json").read_text())
        tr, va, te = (set(fold[s]) for s in ("train", "val", "test"))
        overlap = (tr & va) | (tr & te) | (va & te)
        print(f"[2] 폴드 {k}: 학습 {len(tr)} / 검증 {len(va)} / 시험 {len(te)} (기대값 134/34/42), 겹침 {len(overlap)}명")
        tests += list(te)
    print(f"[3] 시험 환자: {len(set(tests))}명, 중복 {len(tests) - len(set(tests))}명 (기대값 210명, 0명)")

    cfg = json.loads((root / "config/channel_config.json").read_text(encoding="utf-8-sig"))
    order = cfg["canonical_channel_order"]
    chans = cfg["leapd_7"]
    idx = [order.index(c) for c in chans]
    man = list(csv.DictReader(open(root / "manifests/preprocessed_eeg_manifest.csv", encoding="utf-8-sig")))
    with np.load(root / man[0]["processed_eeg_path"], allow_pickle=False) as pack:
        x = pack["windows"]
    eeg = x[:, idx, :].reshape(x.shape[0], len(idx), 5, 200)
    print(f"[4] 저장된 채널 {len(order)}개, leapd_7 순서: {chans}")
    print(f"    원본 크기 {x.shape} -> 7ch 크기 {eeg.shape} (기대값 W, 7, 5, 200), 값 정상: {bool(np.isfinite(eeg).all())}")

    w = sorted(int(m["n_valid_windows"]) for m in man)
    print(f"[5] 환자별 구간 수: 최소 {w[0]}, 중앙값 {w[len(w) // 2]}, 최대 {w[-1]}, 합계 {sum(w)} (보고값 8354)")


if __name__ == "__main__":
    main()
