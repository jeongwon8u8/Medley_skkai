"""Trusted-side controller. No provider credentials go to experiment workers."""
import json
import math
import os
from pathlib import Path
import subprocess
import time
import urllib.request

from journal import atomic, budget, digest, encode, require, retry


class Vast:
    def __init__(self, instance, ceiling, auto_off_verified=False):
        require(str(instance).isdigit() and int(instance)>0, "pin one instance ID")
        self.instance = int(instance)
        self.ceiling = ceiling
        self.auto_off_verified = auto_off_verified

    def api(self, path, method="GET"):
        key=(Path.home()/".config/vastai/vast_api_key").read_text().strip()
        require(key, "missing Vast credentials")
        req = urllib.request.Request("https://console.vast.ai/api/v0/"+path,
            method=method, headers={"Authorization": "Bearer "+key})
        with urllib.request.urlopen(req, timeout=12) as r:
            return json.load(r)

    def machines(self):
        result = subprocess.run([os.environ.get("VAST_CLI","vastai"),"show","instances","--raw"],
                                check=True,capture_output=True,timeout=40)
        rows=json.loads(result.stdout)
        require(isinstance(rows,list),"invalid account state")
        return {int(x["id"]): x for x in rows}

    def poll(self, remaining_hours, backup_hours, transfer, ledger):
        user = self.api("users/current")
        machines = self.machines()
        require(self.instance in machines, "instance not found")
        rate = sum(float(x["dph_total"]) for x in machines.values())
        balance = float(user["credit"])+min(0,float(user["balance"]))
        now = time.time()
        previous = json.loads(ledger.read_bytes()) if ledger.exists() else {}
        estimate = previous.get("estimate",0)+max(rate,previous.get("hourly",0))*max(0,now-previous.get("utc",now))/3600
        spent = max(10-balance, estimate, previous.get("spent",0))
        auto = user["autobill_threshold"]
        off = self.auto_off_verified and (auto is None or float(auto)==0)
        decision = budget(balance,spent,rate,remaining_hours,backup_hours,transfer,not off)
        if rate > self.ceiling or machines[self.instance].get("actual_status")!="running":
            decision = "HOLD"
        record = dict(balance=balance,spent=spent,hourly=rate,estimate=estimate,
                      utc=now,decision=decision,remaining_hours=remaining_hours,
                      backup_hours=backup_hours,transfer=transfer)
        atomic(ledger,encode(record))
        with ledger.with_suffix(".jsonl").open("ab") as f:
            f.write(encode(record)+b"\n")
        if decision!="RUN":
            print("ALERT",decision,"balance",balance,"review backup",flush=True)
        return decision

    def destroy(self, journals, verify_push, safe_stop, archive_verified):
        require(journals and safe_stop() and archive_verified(), "HOLD: unsafe to destroy")
        for j in journals:
            require(j.state["status"] in ("Backed Up","Failed","Pending"), "unsettled job")
            j.audit()
        require(verify_push(), "HOLD: remote commit mismatch")
        if self.instance in self.machines():
            self.api(f"instances/{self.instance}/","DELETE")
        def absent():
            require(self.instance not in self.machines(), "instance still listed")
        retry(absent)


class Publisher:
    """Use a separate clean clone, pre-reviewed source commit, and generated numeric report."""
    def __init__(self, repo, branch):
        self.repo=Path(repo)
        require(branch.startswith("feat/medley-") and ".." not in branch, "wrong branch")
        self.branch=branch
        require(self.git("branch","--show-current")==branch, "branch mismatch")

    def git(self,*args):
        return subprocess.run(["git",*args],cwd=self.repo,capture_output=True,
                              text=True,check=True,timeout=90).stdout.strip()

    def verified(self):
        head=self.git("rev-parse","HEAD")
        remote=self.git("ls-remote","origin","refs/heads/"+self.branch).split()
        return bool(remote and remote[0]==head and not self.git("status","--porcelain"))

    def push(self):
        def upload():
            require(not self.git("status","--porcelain"), "unreviewed changes")
            self.git("push","origin","HEAD:refs/heads/"+self.branch)
            require(self.verified(),"remote mismatch")
        retry(upload)

    def publish(self, jobs, public_config, metrics):
        require(jobs and all(j.state["status"]=="Backed Up" for j in jobs), "incomplete")
        for j in jobs:
            j.audit()
        require(len(set(j.prefix.split("/")[0] for j in jobs))==1, "mixed experiment")
        allowed={"channels","folds","seeds","epochs","width","alpha","lr","weight_decay","rank"}
        require(set(public_config)<=allowed and set(metrics)<={"n","mae","rmse","rho","delta","seconds","usd"}, "private field")
        require(all(type(x) in (float,int) and math.isfinite(x) for x in [*metrics.values(),*public_config.values()]),"non numeric")
        require(20<=metrics["n"]<=210, "small group")
        require(not self.git("status","--porcelain"), "dirty tree")
        exp=jobs[0].prefix.split("/")[0]
        rid=digest(encode(sorted(j.prefix for j in jobs)))
        path=Path("experiments/stage3/medley_analysis/public")/exp/(rid+".json")
        report=dict(experiment=exp,run=rid,config=public_config,metrics=metrics)
        atomic(self.repo/path,encode(report)+b"\n")
        self.git("add","--",str(path))
        if self.git("diff","--cached","--name-only"):
            self.git("commit","-m","Report aggregate "+exp,"--",str(path))
        self.push()
        require(json.loads(self.git("show","HEAD:"+path.as_posix()))==report,"report mismatch")


def supervise(job, worker, account, estimate, ledger, publisher):
    """Worker API: launch(epoch, checkpoint), receive(timeout), snapshot(), halt().
    receive returns None, (epoch, metrics, bytes), or final result bytes.
    Snapshot must contain all outstanding immutable artifacts on the worker.
    """
    require(publisher.verified(), "push before launch")
    if not job.start():
        return "skip"
    started=False
    try:
        def poll():
            action=account.poll(*estimate(),ledger)
            if action!="RUN":
                job.audit()
            require(action!="HOLD","budget hold")
        poll()
        worker.launch(job.state["epoch"],job.read("checkpoint.bin") if job.state["epoch"] else None)
        started=True
        last=time.monotonic()
        while True:
            event=worker.receive(timeout=60)
            if isinstance(event,bytes):
                worker.halt()
                started=False
                job.finish(event)
                return "complete"
            if event is not None:
                job.epoch(*event)
            if time.monotonic()-last>=1200:
                job.event("Running",{"artifacts.bin":worker.snapshot()})
                last=time.monotonic()
            poll()
    except BaseException:
        print("ALERT: hold instance, verify private backup and Git before destroy",flush=True)
        if started:
            worker.halt()
        if job.state["status"]=="Running":
            job.event("Failed",{"artifacts.bin":worker.snapshot()} if started else {})
        raise
