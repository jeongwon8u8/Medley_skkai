import json
import subprocess
from unittest.mock import patch
import pytest
from journal import Journal, Remote, budget
from controller import Publisher, Vast, supervise


def job(tmp_path, work="first", cfg=1):
    return Journal(tmp_path/work, Remote(tmp_path/"external",test=True),
                   "E01",dict(width=cfg),7,1)


def test_resume(tmp_path):
    j=job(tmp_path)
    assert j.state["status"]=="Pending" and j.start()
    j.epoch(1,{"loss":2},b"saved")
    j=job(tmp_path,"replacement")
    assert j.state["epoch"]==1 and j.read("checkpoint.bin")==b"saved"
    assert j.start()
    j.epoch(2,{"loss":1},b"saved again")
    j.finish(b"private data")
    restored=job(tmp_path,"third")
    assert not restored.start() and restored.read("result.bin")==b"private data"
    assert job(tmp_path,"fourth",2).state["status"]=="Pending"


def test_corruption(tmp_path):
    j=job(tmp_path)
    j.start()
    j.finish(b"result")
    next((tmp_path/"external"/j.prefix/"objects").iterdir()).write_bytes(b"corrupt")
    with pytest.raises(RuntimeError):
        job(tmp_path,"replacement")


def test_budget():
    assert budget(3,7,.1,1,.5,.1,False)=="WARN"
    for args in [(2,8,.1,1,.5,.1,False),(4,6,1,3,1,.2,False),(9,9,.1,1,0,0,False),
                 (10,0,.1,1,0,0,True),(10,0,.1,1,0,0,None)]:
        assert budget(*args)=="HOLD"


class Fake(Vast):
    credit=10
    exists=True
    def machines(self):
        return {x["id"]:x for x in self.api("instances/")["instances"]}
    def api(self,path,method="GET"):
        if method=="DELETE":
            assert path=="instances/42/"
            self.exists=False
            return {}
        if path=="users/current":
            return dict(credit=self.credit,balance=0,autobill_threshold=None)
        return {"instances":[dict(id=42,dph_total=.1,actual_status="running")] if self.exists else []}


def test_cleanup(tmp_path):
    j=job(tmp_path)
    j.start()
    j.finish(b"test")
    a=Fake(42,.2,True)
    yes=lambda: True
    for k in range(3):
        args=[yes,yes,yes]
        args[k]=lambda: False
        with pytest.raises(RuntimeError):
            a.destroy([j],*args)
        assert a.exists
    a.destroy([j],yes,yes,yes)
    assert not a.exists


def test_retry(tmp_path):
    j=job(tmp_path)
    original=j.remote.get
    fail=[True]
    def read(k):
        if fail:
            fail.pop()
            raise OSError()
        return original(k)
    with patch.object(j.remote,"get",side_effect=read),patch("journal.time.sleep"):
        assert j.start()
    with patch.object(j.remote,"get",side_effect=OSError),patch("journal.time.sleep"),pytest.raises(RuntimeError):
        j.epoch(1,{},b"checkpoint")
    assert job(tmp_path).state["epoch"]==1


def test_git_and_stop(tmp_path):
    root=tmp_path/"checkout"
    remote=tmp_path/"bare"
    def git(*args):
        subprocess.run(["git",*args],check=True,capture_output=True)
    branch="feat/medley-smoke"
    git("init","--bare",str(remote))
    git("init","-b",branch,str(root))
    for k,v in [("user.name","test"),("user.email","test@example.invalid"),("commit.gpgsign","false")]:
        git("-C",str(root),"config",k,v)
    git("-C",str(root),"remote","add","origin",str(remote))
    git("-C",str(root),"commit","--allow-empty","-m","initial")
    pub=Publisher(root,branch)
    pub.push()
    a=Fake(42,.2,True)
    j=job(tmp_path)
    class Worker:
        def launch(self,epoch,ck): self.live=True
        def halt(self): self.live=False
        def snapshot(self): return b"partial"
        def receive(self,timeout):
            a.credit=2
            return (1,{},b"epoch")
    w=Worker()
    with pytest.raises(RuntimeError):
        supervise(j,w,a,lambda:(1,.5,.1),tmp_path/"ledger",pub)
    assert not w.live and j.state["status"]=="Failed"
    j=job(tmp_path,"replace")
    assert j.start() and j.read("artifacts.bin")==b"partial"
    j.finish(b"private")
    with pytest.raises(RuntimeError):
        pub.publish([j],{},dict(n=210,patient=1))
    pub.publish([j],{"channels":20},dict(n=210,mae=2))
    assert pub.verified()
    assert json.loads(next(root.rglob("*.json")).read_bytes())["metrics"]["n"]==210
