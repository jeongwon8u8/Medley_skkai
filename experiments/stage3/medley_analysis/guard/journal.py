"""Single-writer journal. Run on trusted controller, never on a marketplace host."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def retry(fn):
    for i in range(3):
        try:
            return fn()
        except Exception as e:
            print("ALERT: verification/IO failed", type(e).__name__, "attempt", i+1, flush=True)
            if i == 2:
                raise RuntimeError("HOLD: preserve source and instance") from None
            time.sleep(2**i)


class Remote:
    """rclone private remote. Tests use an independent directory."""
    def __init__(self, root, test=False):
        self.root = root
        self.test = test
        if not test:
            require(re.fullmatch(r"[\w-]+:[\w./-]+", root) and ".." not in root, "remote required")

    def cmd(self, *args, data=None):
        return subprocess.run(["rclone", *args], input=data, capture_output=True,
                              check=True, timeout=240).stdout

    def get(self, key):
        if self.test:
            return (Path(self.root)/key).read_bytes()
        return self.cmd("cat", self.root+"/"+key)

    def put(self, key, data):
        def send():
            if self.test:
                atomic(Path(self.root)/key, data)
            else:
                self.cmd("rcat", self.root+"/"+key, data=data)
            require(digest(self.get(key)) == digest(data), "remote mismatch")
        retry(send)

    def index(self):
        if self.test:
            return [x.relative_to(self.root).as_posix() for x in Path(self.root).rglob("*.json")]
        return retry(lambda: self.cmd("lsf", self.root, "--recursive", "--files-only").decode().splitlines())


class Journal:
    def __init__(self, work, remote, experiment, config, seed, fold):
        require(re.fullmatch("[A-Z][A-Z0-9_]{1,31}", experiment), "bad ID")
        require(type(seed) is int and type(fold) is int and 1 <= fold <= 5, "bad split")
        self.remote = remote
        self.prefix = f"{experiment}/{digest(encode(config))}/{seed}/{fold}/"
        self.root = Path(work)/self.prefix
        self.local = self.root/"state.json"
        self.state = dict(key=self.prefix, seq=0, status="Pending", epoch=0, files={})
        keys = sorted(k for k in remote.index() if k.startswith(self.prefix+"events/") and k.endswith(".json"))
        if keys:
            self.state = self.verify(keys[-1], restore=True)
        if self.local.exists():
            prior = json.loads(self.local.read_bytes())
            require(prior["key"] == self.prefix, "config mismatch")
            if prior["seq"] > self.state["seq"]:
                self.state = prior
                self.sync()
        if not self.state["seq"]:
            self.event("Pending")
        self.last = time.monotonic()

    def verify(self, key, restore=False):
        blob = retry(lambda: self.remote.get(key))
        require(key.endswith(digest(blob)+".json"), "journal checksum mismatch")
        state = json.loads(blob)
        require(state["key"] == self.prefix, "wrong run")
        for name, h in state["files"].items():
            require(re.fullmatch(r"[A-Za-z0-9_-]+\.bin", name) and re.fullmatch("[a-f0-9]{64}", h), "invalid record")
            data = retry(lambda: self.remote.get(self.prefix+"objects/"+h))
            require(digest(data) == h, "corrupt backup; preserve instance")
            if restore:
                atomic(self.root/h, data)
        return state

    def sync(self):
        for h in set(self.state["files"].values()):
            data = (self.root/h).read_bytes()
            require(digest(data) == h, "local checksum mismatch")
            self.remote.put(self.prefix+"objects/"+h, data)
        data = encode(self.state)
        key = self.prefix+f"events/{self.state['seq']:010d}-"+digest(data)+".json"
        self.remote.put(key, data)
        self.last = time.monotonic()
        return key

    def event(self, status, files=None, **fields):
        state = {**self.state, **fields, "status": status, "seq": self.state["seq"]+1, "utc": time.time()}
        state["files"] = dict(self.state["files"])
        for name, data in (files or {}).items():
            require(re.fullmatch(r"[A-Za-z0-9_-]+\.bin", name), "invalid filename")
            h = digest(data)
            atomic(self.root/h, data)
            state["files"][name] = h
        atomic(self.local, encode(state))
        self.state = state
        return self.sync()

    def start(self):
        if self.state["status"] in ("Completed", "Backed Up"):
            self.finish()
            return False
        self.event("Running")
        return True

    def read(self, name):
        h = self.state["files"][name]
        b = (self.root/h).read_bytes()
        require(digest(b) == h, "bad local checkpoint")
        return b

    def epoch(self, n, metrics, checkpoint):
        require(self.state["status"] == "Running" and n == self.state["epoch"]+1 and checkpoint, "bad epoch")
        log = self.read("log.bin") if "log.bin" in self.state["files"] else b""
        self.event("Running", {"log.bin": log+encode([n, metrics])+b"\n",
                               "checkpoint.bin": checkpoint}, epoch=n)

    def heartbeat(self):
        if time.monotonic()-self.last >= 1200:
            self.sync()

    def finish(self, result=None):
        if self.state["status"] == "Running":
            require(result, "no result")
            self.event("Completed", {"result.bin": result})
        require(self.state["status"] in ("Completed", "Backed Up"), "not finished")
        if self.state["status"] == "Completed":
            self.event("Backed Up")
        self.audit()

    def audit(self):
        key = self.prefix+f"events/{self.state['seq']:010d}-"+digest(encode(self.state))+".json"
        require(self.verify(key) == self.state, "remote rollback")


def budget(balance, spent, hourly, remaining_hours, backup_hours, transfer, auto):
    values = balance, spent, hourly, remaining_hours, backup_hours, transfer
    require(all(math.isfinite(x) and x >= 0 for x in values) and hourly>0, "unknown cost")
    available = min(balance, 10-spent)
    reserve = max(.5, hourly*(backup_hours+10/60)+transfer)
    needed = reserve+1.25*hourly*remaining_hours
    if auto is not False or available <= max(2, needed):
        return "HOLD"
    return "WARN" if available <= 3 else "RUN"
