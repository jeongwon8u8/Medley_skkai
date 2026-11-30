"""터미널에서 실행하는 LEAD · CBraMod MoCA 미세조정 (노트북과 같은 내용)

같은 폴더에 moca_data.py, moca_finetune.py, run_moca.py 세 파일을 두고 터미널에서:

  python run_moca.py setup --zip "C:\\Users\\...\\EEG_Dataset.zip"   # 코드·가중치 받기 + 데이터 풀기 (처음 한 번)
  python run_moca.py bench                                         # 예상 시간
  python run_moca.py smoke                                         # 짧은 끝까지 실행 확인
  python run_moca.py train                                         # 전체 20번 (끊겨도 다시 실행하면 이어서)
  python run_moca.py train --runs lead:common_20 --folds 1         # 일부만
  python run_moca.py summary                                       # 결과 표

채널 설정은 하이퍼파라미터처럼 바꿀 수 있다 (--runs 인코더:채널설정)
  - 이름: common_20 (20채널) | leapd_7 (LEAPD 7채널) | common_17 (10-20 표준 17채널)
  - 직접 지정: 채널을 + 로 이어 쓰기 (common_20 안의 채널만)  예) lead:P8+CP1+CP2+P6+O2+P4+F4+Fz
  - 결과 폴더 이름 = 인코더_채널설정 (예: runs/lead_P8+CP1+...)

진행 기록은 moca_ft_work/log.txt 에도 남는다.
"""
import torch  # 다른 패키지보다 먼저 불러옴 (Windows DLL 충돌 방지)
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
WORK = HERE / "moca_ft_work"
LEAD_COMMIT = "dddee9c94f13b83d76f41ac9d452a74f84a76c5b"
ALL_RUNS = ["lead:common_20", "lead:leapd_7", "cbramod:common_20", "cbramod:leapd_7"]

if not torch.cuda.is_available():
    torch.set_num_threads(os.cpu_count())


def log(msg):
    line = f"{time.strftime('%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "log.txt").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def setup(zip_path):
    WORK.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download

    def git(*a):
        try:
            subprocess.run(["git", *a], check=True)
        except FileNotFoundError:
            sys.exit("git 이 없습니다. https://git-scm.com 에서 설치 후 터미널을 새로 열고 다시 실행하세요")

    lead, cb = WORK / "LEAD", WORK / "CBraMod"
    if not (lead / "models" / "LEAD.py").exists():
        git("clone", "-q", "https://github.com/DL4mHealth/LEAD", str(lead))
    git("-C", str(lead), "checkout", "-q", LEAD_COMMIT)
    if not (cb / "models" / "cbramod.py").exists():
        git("clone", "-q", "--depth", "1", "https://github.com/wjq-learning/CBraMod", str(cb))
    log("LEAD·CBraMod 코드 준비 완료")
    lw = hf_hub_download("YiheWang/LEAD", "checkpoints/LEAD/pretrain/LEAD/P-11-b1024-p50-g16-learnable-3D/"
                         "nh8_el12_dm128_df256_seed41/checkpoint.pth", local_dir=str(WORK / "weights" / "lead"))
    cw = hf_hub_download("weighting666/CBraMod", "pretrained_weights.pth", local_dir=str(WORK / "weights" / "cbramod"))
    log("사전학습 가중치 준비 완료")

    data = WORK / "data"
    if not any(data.glob("**/scripts/package_loader.py")):
        if not zip_path or not Path(zip_path).is_file():
            sys.exit(f"EEG_Dataset.zip 경로를 --zip 으로 주세요 (지금: {zip_path})")
        log("데이터 압축 푸는 중 ...")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(data)
    root = next(data.glob("**/scripts/package_loader.py")).parent.parent

    import moca_data as md
    for k in range(1, 6):
        log(f"fold{k}: " + str({s: len(v) for s, v in md.read_fold(root, k).items()}))
    paths = dict(lead_repo=str(lead), lead_weights=lw, cbramod_repo=str(cb), cbramod_weights=cw, data_root=str(root))
    (WORK / "paths.json").write_text(json.dumps(paths, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"설정 저장: {WORK / 'paths.json'}")


def load_paths():
    p = WORK / "paths.json"
    if not p.is_file():
        sys.exit("먼저 python run_moca.py setup --zip <EEG_Dataset.zip 경로> 를 실행하세요")
    return json.loads(p.read_text(encoding="utf-8"))


def parse_runs(runs):
    out = []
    for r in runs:
        if r.count(":") != 1:
            sys.exit(f"--runs 형식은 인코더:채널설정 (예: lead:common_20, cbramod:P8+CP1+O2): {r}")
        enc, ch = r.split(":")
        if enc not in ("lead", "cbramod"):
            sys.exit(f"인코더는 lead 또는 cbramod: {enc}")
        out.append((enc, ch))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["setup", "bench", "smoke", "train", "summary"])
    ap.add_argument("--zip", default=None)
    ap.add_argument("--runs", nargs="+", default=ALL_RUNS, help="예: lead:common_20 cbramod:leapd_7")
    ap.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--cfg", default="{}", help='기본값 변경 JSON, 예: {"epochs": 30}')
    a = ap.parse_args()

    if a.cmd == "setup":
        return setup(a.zip)

    import moca_data as md
    import moca_finetune as ft
    paths = load_paths()
    root = paths["data_root"]
    cfg = json.loads(a.cfg)
    runs = parse_runs(a.runs)
    for _, ch in runs:
        md.resolve_channels(root, ch)          # 잘못된 채널 이름은 학습 전에 바로 알림
    log(f"torch {torch.__version__} | 장치: {'GPU ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    if a.cmd == "summary":
        _, agg = ft.summarize(WORK / "runs")
        for r in agg:
            log(str(r))
        log(f"표 파일: {WORK / 'runs' / 'summary.csv'}")
        return

    if a.cmd == "bench":
        total = 0.0
        for enc, ch in runs:
            cache = md.SubjectCache(root, ch, enc)
            e = ft.benchmark(enc, ch, cache, paths, cfg, log=log)
            total += e["hours_per_fold_15ep"] * len(a.folds)
            del cache
        log(f"전체 예상: 약 {total:.1f} 시간 (폴드당 15에폭 가정)")
        return

    if a.cmd == "smoke":
        out = WORK / "smoke"
        for enc, ch in [runs[0], runs[-1]]:
            cache = md.SubjectCache(root, ch, enc)
            ft.train_fold(enc, ch, 1, cache, paths, out, {**cfg, "epochs": 1, "max_steps_per_epoch": 5}, log=log)
            del cache
        files = sorted(p.name for p in (out / f"{runs[0][0]}_{runs[0][1]}" / "fold1").iterdir())
        log(f"생성된 파일: {files}")
        shutil.rmtree(out)
        log("동작 확인 통과 → python run_moca.py train")
        return

    if a.cmd == "train":
        for enc, ch in runs:
            cache = md.SubjectCache(root, ch, enc)
            for k in a.folds:
                ft.train_fold(enc, ch, k, cache, paths, WORK / "runs", cfg, log=log)
            del cache
        _, agg = ft.summarize(WORK / "runs")
        for r in agg:
            log(str(r))
        log("전체 완료")


if __name__ == "__main__":
    main()
