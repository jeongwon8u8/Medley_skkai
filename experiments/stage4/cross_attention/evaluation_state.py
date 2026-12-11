"""Integrity and atomic artifact publication for the Linux experiment runner."""

import fcntl
import hashlib
import json
import os
import subprocess
from contextlib import contextmanager
from tempfile import TemporaryDirectory

CORE = tuple(
    "experiments/stage4/cross_attention/" + name
    for name in ("run_fusions.py", "oof_stats.py", "run_fold.py",
                 "prepare_data.py", "evaluation_state.py")
) + ("src/codl/fusion/cross_attention.py", "src/codl/fusion/multimodal.py")


def sha256(path):
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def code_identity(root, files=CORE):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Git worktree must be clean before evaluation")
    return {"git_commit": git("rev-parse", "HEAD"),
            "code_sha256": {name: sha256(root / name) for name in files}}


def require_match(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label} differs from saved experiment")


def load_json(path):
    return json.loads(path.read_text())


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def atomic_directory(target):
    """Publish a whole completed unit with a same-filesystem rename."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(prefix=".pending-", dir=target.parent) as temporary:
        stage = target.parent / temporary / "unit"
        stage.mkdir(mode=0o700)
        yield stage
        for file in stage.iterdir():
            with file.open("rb") as handle:
                os.fsync(handle.fileno())
        _sync_dir(stage)
        if target.exists():
            raise FileExistsError(target)
        stage.rename(target)
        _sync_dir(target.parent)


def save_json(path, value):
    with TemporaryDirectory(prefix=".pending-", dir=path.parent) as temporary:
        stage = path.parent / temporary / "value"
        with stage.open("x") as file:
            json.dump(value, file, indent=2, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        # Hard link creates the destination atomically without clobbering existing state.
        os.link(stage, path)
        _sync_dir(path.parent)


@contextmanager
def experiment_lock(out):
    with (out / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another experiment process owns this output directory") from error
        yield


def artifact_hashes(folder, *, exclude=()):
    return {path.name: sha256(path) for path in sorted(folder.iterdir())
            if path.name not in exclude}
