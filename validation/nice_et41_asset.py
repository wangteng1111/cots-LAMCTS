"""One bounded VMamba-T retrieval retry. Two official GitHub routes only."""
import fcntl
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import nice_et41_vmamba as vm
import nice_et40_audit as a
import nice_et40_prepare as prep
from nice_et40_audit import require

PREFIX="nice-error-tolerance-plan-b-20261231-v12-repair-"
SOURCE=PREFIX+"vmamba-r1"
PIN="4e7f113e3a18c29b72990625212f29d9a01843684a9a63c19eb03c2d75a3e10f"


def evidence(root):
    folder=root/SOURCE
    req,key=a.request(folder)
    ex=a.read(folder/"worker-exit.json")
    raw=(folder/"artifacts/vmamba_report.json").read_bytes()
    require(a.digest(raw)==PIN and ex["job_id"]==SOURCE and ex["returncode"]==1
            and not ex["timed_out"] and not ex["stopped"],"wrong predecessor")
    import json
    doc=json.loads(raw)
    prior=doc["stages"]["vmamba"]
    require(doc["request_sha256"]==key and doc["code_commit"]==ex["code_commit"]==req["code_commit"]
            and prior["asset_error"]["error"]=="URLError" and prior["source"]==vm.SOURCE,
            "retry provenance")
    return prior


def paths(job,result):
    require(os.getenv("ET_CACHE_ONLY")!="1" and os.environ.get("CUDA_VISIBLE_DEVICES")=="","offline or GPU visible")
    dest=job/"diagnostic-store"/"vmamba"
    dest.mkdir(parents=True,exist_ok=False)
    require(shutil.disk_usage(dest).free>vm.SIZE+2**30,"disk reserve")
    primary=dest/"checkpoint.raw"
    results={}
    result.update(routes=results,primary_checked=False,dual_path=False)
    for label,url in [("release",vm.URL),("api",vm.API)]:
        try:
            with tempfile.NamedTemporaryFile(dir=dest) as f:
                digest=vm.retrieve(url,True,f)
                f.flush()
                require(f.tell()==vm.SIZE,"wrong length")
                if not primary.exists():
                    os.link(f.name,primary)
                results[label]=dict(sha256=digest,bytes=vm.SIZE)
        except OSError as exc:
            results[label]=dict(error=type(exc).__name__,cause=type(getattr(exc,"reason",None)).__name__,
                                http=getattr(exc,"code",None))
    found=[v["sha256"] for v in results.values() if "sha256" in v]
    require(found and len(set(found))==1,"unavailable or inconsistent archive")
    result.update(primary_checked=True,dual_path=len(found)==2)
    vm.inspect_zip(primary,result)
    result.update(state="static_layout_verified" if len(found)==2 else "provisional_single_route")


def main():
    import nice_plan_b_v12 as b
    job,art=b.JOB,b.ART
    req,token=a.request(job)
    require(re.fullmatch(PREFIX+r"asset-r[1-9][0-9]*",job.name) and job.name==os.environ["COTS_JOB_ID"]
            and art.resolve()==(job/"artifacts").resolve() and req["code_commit"]==os.environ["COTS_GIT_COMMIT"]
            and req["entrypoint"]=="scripts/cuda_venv_exec.py" and req["args"]==["validation/nice_et41_asset.py"],
            "job identity")
    if sys.argv[1:]==["--child","vmamba"]:
        v=dict(state="blocked",accuracy_tested=False,standard_eligible=False)
        try:
            prior=evidence(job.parent)
            v.update(source=prior["source"],local_data=vm.data_check(b))
            require(prior["local_data"]==v["local_data"],"data drift")
            paths(job,v)
        except Exception as e:
            v["error"]=prep.diagnostics(e)
        b.emit("vmamba","stage",v)
        return
    report=dict(job_id=job.name,request_sha256=token,code_commit=req["code_commit"],formal_rows_added=0,
                new_candidate_rows=0,source=SOURCE,passed=False)
    with (b.STORE/"adaptive_scheduler.lock").open("a") as lock,tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require("vmamba" in prep.gate(job.parent)["outstanding"],"unplanned target")
        v=prep.run_child(Path(__file__),"vmamba",tmp,430,True)
        report.update(stage=v,passed=v["state"]=="static_layout_verified",timestamp=time.time())
        b.atom(art/"asset_report.json",report)
    return int(not report["passed"])


if __name__=="__main__":
    raise SystemExit(main())
