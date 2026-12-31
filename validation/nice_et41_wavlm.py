"""Post-repair WavLM block 0. Never write into the formal store or a prior job."""
import fcntl
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path
import nice_et40_audit as audit
import nice_et40_prepare as prep
import nice_et40_release as release
from nice_et40_audit import require, canonical, read

JOB_PREFIX="nice-error-tolerance-plan-b-20261231-v12-repair-wavlm-"
PILOT=audit.PREFIX+"pilot-r1"
PIN="17602582ad0880f4185e5409647329bf67f6689275bc64045d45cd76cb99c223"
NAME="wavlm"
LEVELS=(10,20,30,40,50)
META=("manifest_sha256","mask_sha256","model_state_sha256")
OUTCOMES=("score","retention","status","reason","word_errors","reference_words","wer",
          "seed_weight","seed_bias","baseline_score",*META)


def check(row,base,job,level,k,old=None):
    require(type(k) is int and 0<=k<100 and level in LEVELS
            and type(row["trial_id"]) is int and type(row["sigma_pct"]) is int
            and row["trial_id"]==k and row["sigma_pct"]==level and row["job_id"]==job
            and row["model"]==NAME and row["experiment"]=="B1.2"
            and row["checkpoint_revision"]==base["revision"]
            and row["sigma_weight"]==row["sigma_bias"]==level/100
            and row["reference_bits"]==row["floor_pct_lsb"]==10 and row["floor_distribution"]=="uniform"
            and row["seed_weight"]==release.seed(NAME,level,k,"w")
            and row["seed_bias"]==release.seed(NAME,level,k,"b")
            and all(row[f]==base[f] for f in META)
            and row["baseline_score"]==base["subset"]>0
            and math.isfinite(row["seconds"]) and row["seconds"]>0
            and row["status"] in ("ok","numeric_failure")
            and row["retention"]==row["score"]/base["subset"],"invalid WavLM row")
    release.metrics(NAME,row,{"reference_words":1694})
    if k<10:
        require(old is not None and all(row.get(x)==old.get(x) for x in OUTCOMES),
                "inconsistent pilot replay")


def verify(path,job,base,pilot):
    require(read(path/"baseline.json")==base and base["spec_hash"]==release.SPEC
            and canonical(base["mask"])==base["mask_sha256"]
            and base["model"]==NAME and base["protocol"]=="B1.2"
            and base["precision"]==release.PRECISION and base["subset"]==base["full"]==1-295/1694,
            "bad WavLM baseline")
    expected={f"s{a:03}_b00.jsonl" for a in LEVELS}
    require({f.name for f in path.glob("*.jsonl")}==expected and len(pilot)==50,"block mismatch")
    levels={}
    for a in LEVELS:
        rows=[json.loads(s) for s in (path/f"s{a:03}_b00.jsonl").read_text().splitlines()]
        require(len(rows)==100,"short block")
        for k,row in enumerate(rows):
            check(row,base,job,a,k,pilot.get((a,k)))
        valid=[r["retention"] for r in rows if r["status"]=="ok"]
        levels[str(a)]=dict(n=100,numeric_failures=100-len(valid),finite=len(valid),
                            score_sum=sum(r["score"] for r in rows),retention_sum=sum(valid),
                            mean_retention=sum(valid)/100,finite_mean_retention=sum(valid)/len(valid) if valid else None,
                            zeros=sum(r["score"]==0 for r in rows),seconds=sum(r["seconds"] for r in rows))
    hashes={p.name:release.sha(p) for p in sorted(path.iterdir()) if p.is_file()}
    return dict(rows=500,levels=levels,protocol="B1.2",pilot_matches=50,
                numeric_failures=sum(v["numeric_failures"] for v in levels.values()),
                sha256=hashes,digest=canonical(hashes))


def references(root):
    src=root/PILOT/"artifacts"
    s=read(src/"wavlm_stage.json")
    rows=read(src/"wavlm_pilot_rows.json")
    require(canonical(rows)==s["rows_digest"],"pilot changed")
    return s,{(r["sigma_pct"], r["trial_id"]):r for r in rows},read(src/"wavlm_pilot_controls.json")


def worker():
    import torch
    import nice_plan_b_v12 as b
    from nice_et40_wavlm import audio
    w=prep.configure()
    job=b.JOB
    stage,refs,prior=references(job.parent)
    path=job/"pending-wavlm"
    path.mkdir()
    snapshot=job.parent/(audit.PREFIX+"prepare-r1")/"diagnostic-store/models/wavlm/snapshot.json"
    b.syncfile(snapshot,path/"snapshot.json")
    meta=read(path/"snapshot.json")
    require(meta["revision"]==stage["revision"] and meta["repo"]==stage["checkpoint"]
            and all(b.sha(Path(meta["path"])/f)==h for f,h in meta["files"].items()),"snapshot mismatch")
    dev=b.old.init_torch(0)
    b.offline()
    b.smoke(dev)
    m=audio(meta,dev)
    pt=m.pert
    pt.restore()
    m.model.register_forward_hook(b.finite_hook)
    clean=b.evaluate(m)
    require(clean==b.evaluate(m)==b.evaluate(m,True)==stage["baseline"]
            and b.model_digest(m.model)==stage["runtime_sha256"],"baseline mismatch")
    base=dict(model=NAME,protocol="B1.2",checkpoint=meta["repo"],revision=meta["revision"],files=meta["files"],
              model_state_sha256=pt.model_hash,manifest_sha256=m.manifest,mask_sha256=pt.mask_hash,
              subset=clean["score"],full=clean["score"],spec_hash=b.digest(b.SPEC),precision=b.SPEC["precision"],
              mask=pt.mask,excluded=pt.excluded,torch=str(torch.__version__),cuda=torch.version.cuda)
    require(all(base[f]==stage[f] for f in META) and base["spec_hash"]==release.SPEC,"model or cohort drift")
    controls=[]
    for k in range(3):
        pt.apply(0,b.seed(NAME,"floor",k,"w"),b.seed(NAME,"floor",k,"b"))
        controls.append(b.evaluate(m))
    require(controls==prior["floor"],"floor drift")
    for a in (10,50):
        pt.restore()
        first=w.trial(m,NAME,a,0)
        pt.restore()
        require(first==w.trial(m,NAME,a,0)==prior["replay"][str(a)],"replay drift")
        controls.append(first)
    def restore():
        pt.restore()
        require(b.model_digest(m.model)==stage["runtime_sha256"] and b.evaluate(m)==clean,"restore drift")
    restore()
    b.atom(path/"baseline.json",base)
    b.atom(path/"floor_only.json",controls)
    count=0
    start=time.monotonic()
    for a in LEVELS:
        f=path/f"s{a:03}_b00.jsonl"
        with f.open("x") as h:
            for k in range(100):
                b.old.check()
                t=time.monotonic()
                v=w.trial(m,NAME,a,k)
                r=dict(experiment="B1.2",model=NAME,sigma_pct=a,sigma_weight=a/100,sigma_bias=a/100,
                       floor_pct_lsb=10,floor_distribution="uniform",reference_bits=10,
                       checkpoint_revision=meta["revision"],trial_id=k,seed_weight=b.seed(NAME,a,k,"w"),
                       seed_bias=b.seed(NAME,a,k,"b"),retention=v["score"]/clean["score"],baseline_score=clean["score"],
                       mask_sha256=pt.mask_hash,manifest_sha256=m.manifest,model_state_sha256=pt.model_hash,
                       seconds=time.monotonic()-t,gpu=0,job_id=job.name,**v)
                check(r,base,job.name,a,k,refs.get((a,k)))
                h.write(json.dumps(r,allow_nan=False)+"\n")
                count+=1
                if count%25==0:
                    h.flush()
                    os.fsync(h.fileno())
                    b.emit(NAME,"progress",dict(timestamp=time.time(),rows=count,sigma=a,trial_id=k,
                                                planned=500,elapsed=time.monotonic()-start))
        restore()
    return dict(state="verified",data=verify(path,job.name,base,refs),restored=True,
                seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(dev))


def access():
    from huggingface_hub import get_token
    import nice_et40_snapshot as snap
    prep.configure()
    present=bool(get_token())
    inv=snap.inventory(snap.GATED if present else ())
    return dict(state="checked",credential_present=present,models={n:inv[n] for n in snap.GATED},
                vision={n:inv[n] for n in ("dinov3","vmamba")})


def main():
    import nice_plan_b_v12 as b
    job,art=b.JOB,b.ART
    req,token=audit.request(job)
    require(re.fullmatch(JOB_PREFIX+r"r[1-9][0-9]*",job.name) and job.name==os.environ["COTS_JOB_ID"]
            and art.resolve()==(job/"artifacts").resolve() and req["code_commit"]==os.environ["COTS_GIT_COMMIT"]
            and req["args"]==["validation/nice_et41_wavlm.py"] and req["entrypoint"]=="scripts/cuda_venv_exec.py",
            "wrong repair job")
    if sys.argv[1:2]==["--child"]:
        n=sys.argv[2]
        require(n in ("access",NAME),"invalid child")
        try:
            result=worker() if n==NAME else access()
        except Exception as exc:
            result=prep.diagnostics(exc)
        b.emit(n,"stage",result)
        return
    report=dict(job_id=job.name,request_sha256=token,code_commit=req["code_commit"],passed=False,
                formal_rows_added=0,new_candidate_rows=0,planned=500,formal_ledger_read_only=True)
    try:
        with (b.STORE/"adaptive_scheduler.lock").open("a") as lock,tempfile.TemporaryDirectory() as tmp:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            prev=prep.gate(job.parent)
            report["previous_shard"]=prev["job_id"]
            report["release"]=release.check(job.parent,NAME,PILOT,PIN)
            require(report["release"]["passed"] and NAME in prev["outstanding"],"no admission")
            report["access"]=prep.run_child(Path(__file__),"access",tmp,210,True)
            b.atom(art/"wavlm_status.json",report)
            run=prep.run_child(Path(__file__),NAME,tmp,1500,False)
            report["stage"]=run
            require(run["state"]=="verified" and run["restored"],"scoring incomplete")
            path=job/"pending-wavlm"
            stage,pilot,controls=references(job.parent)
            base=read(path/"baseline.json")
            require(all(base[f]==stage[f] for f in META) and base["revision"]==stage["revision"]
                    and release.sha(path/"snapshot.json")==report["release"]["snapshot_sha256"]
                    and read(path/"floor_only.json")==controls["floor"]+[controls["replay"][str(a)] for a in (10,50)]
                    and verify(path,job.name,base,pilot)==run["data"],"second pass mismatch")
            out=job/"candidate-store/models/wavlm"
            require(not out.exists(),"candidate collision")
            out.parent.mkdir(parents=True,exist_ok=True)
            for f in path.iterdir():
                if f.name!="snapshot.json":
                    dst=art/("wavlm_candidate_"+f.name)
                    b.syncfile(f,dst)
                    require(release.sha(dst)==run["data"]["sha256"][f.name],"copy mismatch")
            path.rename(out)
            report.update(passed=True,new_candidate_rows=500,candidate_rows=prev["candidate_rows"]+500,
                          remaining_base_rows=prev["remaining_base_rows"]-500,complete_models=98)
    except Exception as exc:
        report["error"]=prep.diagnostics(exc)
    finally:
        report["timestamp"]=time.time()
        b.atom(art/"wavlm_report.json",report)
    return int(not report["passed"])


if __name__=="__main__":
    raise SystemExit(main())
