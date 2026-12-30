"""Check Qwen index pins using the Hub client. Never download weight shards here."""
import fcntl
import os
import sys
import tempfile
import time
from pathlib import Path

import nice_et40_prepare as prep
import nice_et40_audit as audit
import nice_et40_snapshot as snap
from nice_et40_audit import require


def inspect_index(n):
    w = prep.configure()
    repo, rev, history = snap._identity(w,n)
    require(n in snap.QWEN and rev and history, "unverified revision")
    if os.environ.get("HF_HUB_OFFLINE")=="1" or os.environ.get("ET_CACHE_ONLY")=="1":
        return dict(state="offline")
    for i in range(3):
        try:
            value = snap._remote(w,n,repo,rev,True)
            value.update(attempt=i+1, prior_size_estimate=history[0].get("bytes"), weight_downloaded=False)
            return value
        except Exception as e:
            result=snap._failure(e)
            if result["state"]!="network_pending" or i==2:
                reason=prep.diagnostics(e)
                reason.update(result,attempt=i+1)
                return reason
            time.sleep(5*(i+1))


def main():
    import nice_plan_b_v12 as b
    job, art, token = audit.identity("index")
    if sys.argv[1:2]==["--child"]:
        n=sys.argv[2]
        require(n in snap.QWEN, "scope")
        try:
            value=inspect_index(n)
        except Exception as e:
            value=prep.diagnostics(e)
        b.emit(n,"stage",value)
        return
    names=sys.argv[1:]
    require(names and len(set(names))==len(names) and set(names)<=snap.QWEN.keys(), "invalid names")
    with (b.STORE/"adaptive_scheduler.lock").open("a") as lock, tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior=prep.gate(job.parent)
        report=dict(job_id=job.name, request_sha256=token, code_commit=os.environ["COTS_GIT_COMMIT"],
                    formal_rows_added=0,new_candidate_rows=0,stages={},passed=False)
        for n in names:
            require(n in prior["outstanding"],"prior target missing")
            report["stages"][n]=prep.run_child(Path(__file__),n,tmp,240,True)
        report["passed"]=all(v["state"]=="index_verified" for v in report["stages"].values())
        report["timestamp"]=time.time()
        b.atom(art/"index_report.json",report)
        return int(not report["passed"])


if __name__=="__main__":
    raise SystemExit(main())
