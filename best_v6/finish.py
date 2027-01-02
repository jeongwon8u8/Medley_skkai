"""One-off local watcher for the fixed 300 training tasks. Never rents hardware."""

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil

from inference import cnn, main
from model.data import work

BRANCH = "feat/v3-distribution-risk"
FILES = ["results/holm.csv", "results/comparison.csv", "CNN.md"]


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def count():
    return {
        key: sum(
            (work / f"cnn_{key}_{i}_{j}_{s}.npz").is_file()
            for i in range(1, 6)
            for j in range(4)
            for s in range(3)
        )
        for key in cnn
    }


def publish():
    assert git("branch", "--show-current") == BRANCH
    assert (
        git("remote", "get-url", "origin").rstrip("/").removesuffix(".git")
        == "https://github.com/jeongwon8u8/Medley_skkai"
    )
    assert not git("status", "--porcelain", "--", *FILES)
    before = git("rev-parse", "HEAD")
    main()
    rows = list(csv.DictReader(open(FILES[0], encoding="utf8")))
    assert len(rows) == 143
    table = [
        "# 내부 검증 CNN 진행 상태",
        "",
        "20채널 v3의 모델별 20분할 × 3시드가 모두 완료된 조건만 표시한다. 훈련을 재개하면 같은 분할·시드의 저장 결과를 재사용한다. 미완료 조건은 Holm 보정의 가설 수에 포함했다.",
        "",
        "| 조건 | MAE | 방향 정확도 | ΔMAE | Holm p |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r["arm"] in cnn and r["status"] == "complete":
            table.append(
                f"| {r['arm']} | {float(r['mae']):.4f} | {float(r['direction']):.2%} | {float(r['delta_mae']):+.4f} | {float(r['p_holm']):.5g} |"
            )
    table.extend(
        [
            "",
            "B3은 EEGNet이다. B4_0부터 B4_3은 CEEDNet에 EEG만 사용한 뒤 나이, 성별, 운동점수를 순차적으로 추가한 조건이다.",
            "",
        ]
    )
    Path(FILES[-1]).write_text("\n".join(table), encoding="utf8")
    assert git("rev-parse", "HEAD") == before
    git(
        "commit",
        "--only",
        "-m",
        "Update completed matched CNN comparisons and Holm adjustment",
        "--",
        *FILES,
    )
    sha = git("rev-parse", "HEAD")
    assert git("rev-parse", sha + "^") == before
    assert set(git("diff", "--name-only", before, sha).splitlines()) <= {
        "best_v6/" + f for f in FILES
    }
    for wait in [0, 15, 60]:
        time.sleep(wait)
        try:
            git("push", "origin", sha + ":refs/heads/" + BRANCH)
            if git("ls-remote", "origin", "refs/heads/" + BRANCH).split()[0] == sha:
                return
        except subprocess.CalledProcessError:
            continue
    raise RuntimeError("Verify remote branch before resuming")


def run():
    if "--check" in sys.argv:
        print(count())
        return
    old = psutil.Process(int(sys.argv[2])) if len(sys.argv) > 2 else None
    if old:
        assert "deep_compare.py" in [Path(arg).name for arg in old.cmdline()]
    reported = {
        r["arm"]
        for r in csv.DictReader(open(FILES[0]))
        if r["arm"] in cnn and r["status"] == "complete"
    }
    retries = 0
    while True:
        counts = count()
        state = work / "progress.json"
        state.write_text(
            json.dumps(
                dict(counts=counts, updated=time.time(), published=sorted(reported))
            )
        )
        complete = {k for k, v in counts.items() if v == 60}
        if complete - reported:
            publish()
            reported = complete
            continue
        if len(complete) == len(cnn):
            break
        if not old or not old.is_running():
            if retries >= 2:
                raise RuntimeError("Local training stopped twice")
            if git("status", "--porcelain", "--", "*.py", "model"):
                raise RuntimeError("Training code changed")
            child = subprocess.Popen(
                [sys.executable, "deep_compare.py", str(work.parent)]
            )
            old = psutil.Process(child.pid)
            retries += 1
        time.sleep(45)


if __name__ == "__main__":
    run()
