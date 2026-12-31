"""Trusted controller. Stage only allowlisted worker and de-identified array."""
import sys, subprocess, time, os, json
from pathlib import Path
from journal import atomic, digest, encode, require
from controller import Vast
import numpy as np

def main():
    path=Path(sys.argv[1]).resolve()
    machine=Vast(int(sys.argv[2]),.12,True)
    op=sys.argv[3]
    conf=digest(Path("config.json").read_bytes()+Path("worker.py").read_bytes())
    def check():
        status=machine.poll(2,.5,.05,path/"balance.json")
        print("budget",status,flush=True)
        require(status!="HOLD","hold")
    if op=="ack":
        k=int(sys.argv[4])
        fp=path/f"fold{k}.npz"
        require(digest(fp.read_bytes())==sys.argv[5],"Drive checksum mismatch")
        atomic(path/f"fold{k}.json",encode(dict(status="Backed Up",key=conf,fold=k,seed=7,sha=sys.argv[5])))
        return
    check()
    m=machine.machines()[machine.instance]
    require(m["label"]=="medley-20ch-7d1b72b","unknown instance")
    port=m["ports"]["22/tcp"][0]["HostPort"]
    host="root@"+m["public_ipaddr"]
    options=["-o","BatchMode=yes","-o","ForwardAgent=no","-o","IdentitiesOnly=yes",
             "-i",str(Path.home()/".ssh/id_ed25519"),"-o","ConnectTimeout=12",
             "-o","StrictHostKeyChecking=accept-new","-o","UserKnownHostsFile="+str(path/"known_hosts")]
    def ssh(cmd):
        return subprocess.run(["ssh","-p",str(port),*options,host,cmd],check=True,timeout=240,
                              capture_output=True).stdout.decode().strip()
    def copy(src,dest):
        subprocess.run(["scp","-P",str(port),*options,src,dest],check=True,timeout=120,capture_output=True)
    if op=="stage":
        print(ssh("python -c 'import numpy; print(numpy.__version__)'"))
        ssh("umask 077; mkdir -p /workspace/medley")
        for f in [Path("worker.py"),path/"transfer.npz"]:
            remote="/workspace/medley/"+f.name
            copy(str(f),host+":"+remote)
            require(ssh("sha256sum "+remote).split()[0]==digest(f.read_bytes()),"transfer mismatch")
        return
    require(op=="run","invalid operation")
    k=int(sys.argv[4])
    require(1<=k<=5,"invalid fold")
    dest=path/f"fold{k}.npz"
    record=path/f"fold{k}.json"
    def mark(status,**kw):
        atomic(record,encode(dict(key=conf,fold=k,seed=7,status=status,**kw)))
    if record.exists():
        prev=json.loads(record.read_bytes())
        require(prev["key"]==conf,"config changed")
        if prev["status"] in ("Completed","Backed Up"):
            require(digest(dest.read_bytes())==prev["sha"],"restore required")
            print(prev["status"],prev["sha"])
            return
    else:
        mark("Pending")
    mark("Running")
    try:
        remote=f"/workspace/medley/f{k}"
        cmd=f"cd /workspace/medley && mkdir -p f{k} && cd f{k} && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python ../worker.py ../transfer.npz {k-1} && sha256sum result.npz"
        report=ssh(cmd)
        sha=report.splitlines()[-1].split()[0]
        copy(host+":"+remote+"/result.npz",str(dest))
        require(digest(dest.read_bytes())==sha,"remote checksum mismatch")
        with np.load(dest,allow_pickle=False) as res:
            require(len(res["index"])==42 and all(np.isfinite(res[q]).all() for q in res.files),"invalid fold")
            mark("Completed",sha=sha,seconds=float(res["seconds"]))
            print("Completed",sha,float(res["seconds"]))
    except Exception:
        mark("Failed")
        raise
if __name__=="__main__":
    main()
