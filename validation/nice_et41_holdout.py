"""Independent perturbation seeds for a prespecified mixed-precision diagnostic."""
import fcntl
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import nice_et40_audit as a
import nice_et40_prepare as prep
import nice_et41_residual as r
from nice_et40_audit import require,canonical
from nice_et40_gemma import MODEL
import nice_et41_gemma as g

SOURCE=r.PREFIX+"residual-r1"
PIN="74e296853594a0fe9416385d72f41e6db535203e34f492fc94e9da15bfecef13"
POLICY="attention0"
KEYS=tuple((s,k) for k in range(3,10) for s in r.LEVELS)


def summarize(rows,clean,seed):
    require(len(rows)==35 and len(KEYS)==35 and clean["score"]>0,"sample size")
    for row,(s,k) in zip(rows,KEYS):
        require((row["sigma_pct"],row["trial_id"])==(s,k) and (s,k) not in r.KEYS
                and row["seed_weight"]==seed(MODEL,s,k,"w") and row["seed_bias"]==seed(MODEL,s,k,"b")
                and math.isfinite(row["score"]) and row["retention"]==row["score"]/clean["score"]
                and (row["status"]=="ok" and row["windows"]==16 and math.isfinite(row["mean_nll"])
                     and row["score"]==math.exp(-row["mean_nll"]) or row["status"]=="numeric_failure"
                     and row["offset"]==(row["windows"]-1)*512 and row["score"]==0.),"row drift")
    out={}
    for s in r.LEVELS:
        finite=[v["retention"] for v in rows if v["sigma_pct"]==s and v["status"]=="ok"]
        out[str(s)]=dict(n=7,numeric_failures=7-len(finite),mean_retention=sum(finite)/7,
                         finite_mean_retention=sum(finite)/len(finite) if finite else None)
    return out


def run():
    import torch
    import transformers
    w=prep.configure()
    b=w.b
    src=prep.completed(b.JOB.parent,SOURCE,"residual_report.json",PIN)["stages"][MODEL]
    prior=prep.completed(b.JOB.parent,r.PREVIOUS,"gemma_report.json",r.PREVIOUS_SHA)["stages"][MODEL]
    require(src["restored"] and src["pairs"]==15 and src["identity"]==g.IDENTITY
            and prior["torch"]==str(torch.__version__) and prior["transformers"]==transformers.__version__,
            "prior drift")
    old=a.read(b.JOB.parent/SOURCE/"artifacts/gemma3_1b_paired_rows.json")
    require(canonical(old)==src["rows_digest"] and r.summarize(old,src["clean"],b.seed)==src["levels"],
            "selection evidence")
    expected=prep.completed(b.JOB.parent,g.PREP,"prepare_report.json",g.PREP_SHA)["stages"][MODEL]
    p=b.JOB.parent/g.PREP/"diagnostic-store/models"/MODEL/"snapshot.json"
    meta=a.read(p)
    require(b.sha(p)==expected["snapshot_sha256"] and meta["revision"]==src["revision"]
            and all(b.sha(Path(meta["path"])/k)==v for k,v in meta["files"].items()),"weights")
    b.offline()
    dev=b.old.init_torch(0)
    b.smoke(dev)
    prep.diagnostic_path(MODEL).mkdir(parents=True,exist_ok=True)
    m=w.language(MODEL,meta,dev)
    pt=m.pert
    require(dict(model_state_sha256=pt.model_hash,mask_sha256=pt.mask_hash,manifest_sha256=m.manifest,
                 tokens=len(m.sub))==g.IDENTITY and b.digest(pt.mask)==pt.mask_hash,"identity")
    clean=src["clean"][POLICY]

    def probe():
        with g.residual(m.model,POLICY,torch) as calls:
            result=r.compact(r._baseline(m,b))
            require(calls["wide"]==calls["readout"]==result["windows"],"hook coverage")
            return result

    def restore():
        pt.restore()
        require(b.model_digest(m.model)==src["runtime_model_sha256"] and probe()==clean,"restore drift")

    def trial(s,k):
        sw,sb=b.seed(MODEL,s,k,"w"),b.seed(MODEL,s,k,"b")
        pt.apply(s/100,sw,sb)
        value=probe()
        return dict(sigma_pct=s,trial_id=k,seed_weight=sw,seed_bias=sb,retention=value["score"]/clean["score"],**value)

    restore()
    for v in src["floors"]:
        pt.apply(0,v["seed_weight"],v["seed_bias"])
        require(probe()=={k:u for k,u in v["results"][POLICY].items() if k!="retention"},"floor drift")
    restore()
    rows=[]
    start=time.monotonic()
    for s,k in KEYS:
        b.old.check()
        rows.append(trial(s,k))
        if len(rows)%5==0:
            restore()
            b.emit(MODEL,"holdout_progress",dict(rows=len(rows),timestamp=time.time()))
    require(trial(10,3)==rows[0] and trial(50,9)==rows[-1],"replay drift")
    restore()
    stats=summarize(rows,clean,b.seed)
    b.emit(MODEL,"holdout_rows",rows)
    require(b.read(b.ART/(MODEL+"_holdout_rows.json"))==rows,"save mismatch")
    return dict(state="holdout_verified",model=MODEL,policy=POLICY,scope="diagnostic",eligible=False,
                levels=stats,rows_digest=canonical(rows),identity=g.IDENTITY,restored=True,count=len(rows),
                clean=clean,seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated())


def main():
    import nice_plan_b_v12 as b
    job,art=b.JOB,b.ART
    req,token=a.request(job)
    require(re.fullmatch(r.PREFIX+r"holdout-r[1-9][0-9]*",job.name) and job.name==os.environ["COTS_JOB_ID"]
            and art.resolve()==(job/"artifacts").resolve() and req["code_commit"]==os.environ["COTS_GIT_COMMIT"]
            and req["entrypoint"]=="scripts/cuda_venv_exec.py" and req["args"]==["validation/nice_et41_holdout.py"],
            "job identity")
    if sys.argv[1:]==["--child",MODEL]:
        try:
            value=run()
        except Exception as e:
            value=prep.diagnostics(e)
        b.emit(MODEL,"stage",value)
        return
    report=dict(job_id=job.name,request_sha256=token,code_commit=req["code_commit"],formal_rows_added=0,
                new_candidate_rows=0,source=SOURCE,passed=False,policy=POLICY)
    with (b.STORE/"adaptive_scheduler.lock").open("a") as lock,tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(MODEL in prep.gate(job.parent)["outstanding"],"unplanned target")
        v=prep.run_child(Path(__file__),MODEL,tmp,600,False)
        report["stage"]=v
        if v.get("restored") and v["state"]=="holdout_verified":
            rows=b.read(art/(MODEL+"_holdout_rows.json"))
            report["passed"]=canonical(rows)==v["rows_digest"] and summarize(rows,v["clean"],b.seed)==v["levels"]
        report["timestamp"]=time.time()
        b.atom(art/"holdout_report.json",report)
    return int(not report["passed"])


if __name__=="__main__":
    raise SystemExit(main())
