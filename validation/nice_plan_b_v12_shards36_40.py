"""Serial Bridge jobs with model-local workers and an immutable Shard 34 anchor."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import nice_plan_b_v12 as b

GROUPS = {
    37: ("llama32_1b","llama32_3b","gemma2_2b","gemma3_1b"),
    38: ("mamba2","vmamba","qwen35_4b","qwen35_9b"),
    39: ("wavlm","sam2","dinov3"),
    40: ("gemma3_4b","llama31_8b","gemma2_9b","gemma3_12b"),
}
ALL = sum(GROUPS.values(), ())
LEVELS = (10,20,30,40,50)
ISOLATED = GROUPS[38]
REPLAY = ("modernbert","coat","efficientformerv2","repvit","levit","deeplab")
JOB, ART, ROOT = b.JOB, b.ART, b.JOB.parent
PY = b.A1 / "nice-venv/bin/python"
CODE = os.getenv("COTS_GIT_COMMIT")
ANCHOR = "76715e052bd761dcdacd0f4af8f75fdd65443f02"
PRIOR = "f8dcb7d50eafdfdfa8824fe87795da0c2eea0e76"
DIGESTS = {
    33:"913a99ff66418724c3b7733a7026326852bf558db40de02b9664ec8cf3094ba4",
    34:"ceea22f84810555e970b5542dca5dda57bbb98cc956231be0e7fc47a445860cf",
    35:"fdb69b32e89fc5489bec9afa8ef54f4f0a196bad93d30e6c2926386245ffa259",
}


def jid(i):
    day = 26 if i <= 34 else 27 if i == 35 else 29
    return f"nice-error-tolerance-plan-b-202612{day}-v12-adaptive-shard{i}"


def request(i, code):
    return dict(schema=1, job_id=jid(i), code_commit=code,
                entrypoint="scripts/cuda_venv_exec.py",
                args=["validation/nice_plan_b_v12_shards36_40.py", str(i)],
                timeout_sec=14400 if i==36 else 172800, memory_gb=0,
                env={p+"_NUM_THREADS":"4" for p in ("OMP","MKL","OPENBLAS")})


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify_request(i):
    req = b.read(ROOT/jid(i)/"worker-request.json")
    digest = req.pop("request_sha256")
    expected = hashlib.sha256(json.dumps(req,sort_keys=True).encode()).hexdigest()
    require(expected==digest and (digest==DIGESTS[i] if i<36 else req==request(i,CODE)),
            "request identity mismatch "+str(i))


def gate(i):
    require(36<=i<=40 and JOB.name==jid(i)==os.environ["COTS_JOB_ID"]
            and ART.resolve()==(JOB/"artifacts").resolve() and CODE and len(CODE)==40, "wrong job")
    verify_request(i)
    prev = {}
    for k in range(33,i):
        path = ROOT/jid(k)
        verify_request(k)
        ex = b.read(path/"worker-exit.json")
        code = ANCHOR if k<35 else PRIOR if k==35 else CODE
        require(ex["job_id"]==jid(k) and ex["code_commit"]==code and
                type(ex["returncode"]) is int and ex["returncode"] in ((0,1) if k>=35 else (0,))
                and ex["stopped"] is False and ex["timed_out"] is False, "unsafe predecessor "+str(k))
        doc = b.read(path/"artifacts/shard_completion.json")
        if k in (33,34):
            require(doc["audit"]=="verified" and doc["candidate_rows"]==(355000 if k==33 else 370000)
                    and doc["formal_rows"]==293117 and doc["formal_extension_rows"]==15000, "anchor")
        elif k==35:
            require(doc["job_id"]==jid(k) and doc["code_commit"]==PRIOR
                    and doc["formal_rows_added"]==0 and doc["source"]==jid(33)
                    and doc["phase"] in ("complete","partial"), "diagnostic provenance")
        else:
            require(doc["job_id"]==jid(k) and doc["code_commit"]==CODE and
                    doc["ledger_verified"] is True and doc["formal_rows_added"]==0
                    and doc["anchor"]==jid(34), "unverified predecessor")
            prev = doc
    status = b.read(ROOT/jid(34)/"artifacts/shard34_validation_status.json")
    require(status["candidate_rows"]==370000 and status["candidate_base_complete"]==40 and
            all(not any(x["n"] for x in status["candidate_levels"].get(n,{}).values())
                for n in ALL), "anchor already contains target rows")
    return prev


def store_name(n):
    return "architecture-store" if n in ISOLATED else "candidate-store"


def directory(n):
    return JOB/store_name(n)/"models"/n


def protocol(n):
    return "ET38-fixed-recurrence" if n in ISOLATED else "B1.2"


def artifact_tag(n):
    return "architecture" if n in ISOLATED else "candidate"


def validate(n, path):
    """Verify every counted key, including inherited keys; no implied successes."""
    base = b.read(path/"baseline.json")
    require(base["model"]==n and base["protocol"]==protocol(n) and base["spec_hash"]==b.digest(b.SPEC)
            and b.digest(base["mask"])==base["mask_sha256"] and base["subset"]>0, "bad baseline")
    ids = set()
    failures = 0
    levels={str(a):dict(n=0,numeric_failures=0,score_sum=0.,retention_sum=0.) for a in LEVELS}
    for f in sorted(path.glob("s*_b*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            a,k = r["sigma_pct"],r["trial_id"]
            require(a in LEVELS and type(k) is int and 0<=k<1000 and (a,k) not in ids
                    and f.name==f"s{a:03}_b{k//100:02}.jsonl" and r["model"]==n
                    and r["experiment"]==protocol(n) and r["checkpoint_revision"]==base["revision"] and r["seed_weight"]==b.seed(n,a,k,"w")
                    and r["seed_bias"]==b.seed(n,a,k,"b") and r["baseline_score"]==base["subset"]
                    and r["job_id"] in [jid(j) for j in GROUPS]
                    and r["sigma_weight"]==r["sigma_bias"]==a/100 and r["reference_bits"]==10
                    and r["floor_pct_lsb"]==10 and r["floor_distribution"]=="uniform"
                    and all(r[t]==base[t] for t in ("mask_sha256","manifest_sha256","model_state_sha256"))
                    and math.isfinite(r["score"]) and r["retention"]==r["score"]/base["subset"]
                    and (r["status"]=="ok" or (r["status"]=="numeric_failure" and r["score"]==0)),
                    "invalid or duplicate raw trial")
            ids.add((a,k))
            fails=r["status"]!="ok"
            failures+=fails
            level=levels[str(a)]
            level["n"]+=1
            level["numeric_failures"]+=fails
            level["score_sum"]+=r["score"]
            level["retention_sum"]+=r["retention"]
    for level in levels.values():
        finite=level["n"]-level["numeric_failures"]
        level.update(finite=finite,finite_mean_retention=level["retention_sum"]/finite if finite else None,
                     mean_retention=level["retention_sum"]/level["n"] if level["n"] else None)
    return dict(rows=len(ids), numeric_failures=failures, levels=levels,protocol=protocol(n), digest=b.digest({p.name:b.sha(p) for p in sorted(path.iterdir())
                if p.name in ("baseline.json","snapshot.json","floor_only.json") or p.suffix==".jsonl"}))


def inherit(i, prev):
    ledger = prev.get("ledger",{})
    for n, record in ledger.items():
        require(n in ALL, "unexpected model")
        src = ROOT/jid(i-1)/store_name(n)/"models"/n
        require(validate(n,src)==record, "predecessor changed "+n)
        for f in src.iterdir():
            if f.suffix in (".jsonl",".json"):
                b.syncfile(f,directory(n)/f.name)
        require(validate(n,directory(n))==record, "copy changed "+n)
    require(370000+sum(r["rows"] for n,r in ledger.items() if n not in ISOLATED)==prev.get("candidate_rows",370000),
            "inherited count mismatch")
    return ledger.copy()


def environment(n,deadline,tmp,prep):
    env=os.environ.copy()
    dep=ROOT/"nice-error-tolerance-plan-b-20261212-repair-shard01"
    dirs=[b.STORE/"python-deps"]
    if n=="wavlm":
        dirs.insert(0,ROOT/"nice-error-tolerance-plan-b-20261219-v12-adaptive-shard25/isolated-repair-deps/audio")
    if n in ALL or n=="modernbert":
        dirs[:0]=[dep/"repair-deps-protobuf-7.36.1",dep/"repair-deps"]
    env.update(PYTHONPATH=os.pathsep.join([str(x) for x in dirs]+[env.get("PYTHONPATH","")]),
               NICE_DEADLINE=str(deadline), TMPDIR=tmp, TEMP=tmp, TMP=tmp,
               TORCH_HOME=str(dep/"repair-store/torch" if n=="repvit" else b.TH),
               HF_DATASETS_CACHE=str(b.HF_OLD/"datasets"), HF_HUB_DISABLE_XET="1",
               HF_HUB_ETAG_TIMEOUT="30", HF_HUB_DOWNLOAD_TIMEOUT="180",
               HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false",
               PYTHONDONTWRITEBYTECODE="1", VOC_ROOT="/mnt/data/share/datasets/et-repair-voc2012")
    if prep:
        env["CUDA_VISIBLE_DEVICES"]=""
        env["HF_HUB_CACHE"]=str(b.HF_BIG/"hub")
    else:
        env.update(HF_HOME=str(b.HF_OLD), HF_HUB_CACHE=str(b.HF_OLD/"hub"),
                   HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    for key in ("TRITON_CACHE_DIR","TORCHINDUCTOR_CACHE_DIR","CUDA_CACHE_PATH","XDG_CACHE_HOME"):
        path=JOB/"runtime-cache"/n/key
        path.mkdir(parents=True,exist_ok=True)
        env[key]=str(path)
    return env


def read_optional(f):
    return b.read(f) if f.is_file() else {}


def schedule(i,tmp,prev):
    start=time.time()
    deadline=start+(3.75 if i==36 else 47.5)*3600
    require(PY.is_file(),"benchmark interpreter unavailable")
    ledger=inherit(i,prev)
    inherited=sum(r["rows"] for n,r in ledger.items() if n not in ISOLATED)
    origin=prev.get("states",{})
    states=origin.copy()
    targets=list(ALL if i==36 else GROUPS[i])
    if i==40:
        targets=[n for n in ALL if 0<ledger.get(n,{}).get("rows",0)<5000]+targets+list(ALL)
    if i in (37,38):
        targets+=list(GROUPS[39])
    targets=list(dict.fromkeys(n for n in targets if ledger.get(n,{}).get("rows",0)<5000))
    pending=[]
    ready=list(REPLAY) if i==36 else []
    active={}
    for n in targets:
        old=origin.get(n,{})
        if i>36 and old.get("state") in ("blocked","quarantined") and old.get("shard")!=36:
            continue
        if directory(n).joinpath("snapshot.json").exists():
            ready.append(n)
        else:
            pending.append(n)
    b.atom(ART/"campaign_plan.json",dict(shard=i,groups=GROUPS,targets=targets,anchor=jid(34),
           predecessor=jid(i-1),formal_ledger_read_only=True,deadline=deadline))
    b.atom(ART/"resume_audit.json",dict(existing_rows=293117,previous_shard=jid(i-1),
           inherited_candidate_rows=370000+inherited,formal_ledger_read_only=True))

    def launch(slot,n,stage):
        now=time.time()
        cap=min(deadline,now+(600 if i==36 else 5400)) if slot<0 else deadline
        cmd=[str(PY),"-u",str(Path(__file__).with_name("nice_et36_worker.py")),stage,n,str(slot),str(i)]
        proc=subprocess.Popen(cmd,env=environment(n,cap,tmp,slot<0),stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL)
        active[slot]=(n,stage,proc,now,cap)
        states[n]=dict(state=stage,shard=i)

    def publish(final=False):
        gpu={}
        extra=isolated=0
        for slot,(n,stage,proc,ts,cap) in active.items():
            if slot<0:
                continue
            p=read_optional(ART/(n+"_progress.json"))
            gpu[str(slot)]=dict(model=n,started=ts,task_kind=stage,sigma=p.get("sigma"),rows=p.get("rows",0))
            if stage=="compute":
                delta=max(0,p.get("rows",0)-ledger.get(n,{}).get("rows",0))
                if n in ISOLATED:
                    isolated+=delta
                else:
                    extra+=delta
        count=sum(x["rows"] for n,x in ledger.items() if n not in ISOLATED)+extra
        isolated+=sum(x["rows"] for n,x in ledger.items() if n in ISOLATED)
        total=370000+count
        done=[n for n,r in ledger.items() if r["rows"]==5000 and states.get(n,{}).get("state")=="complete"]
        base_done=[n for n in done if n not in ISOLATED]
        doc=dict(job_id=JOB.name,campaign_shard=i,revision=str(i),timestamp=time.time(),code_commit=CODE,
                 anchor=jid(34),phase="finished" if final else "diagnostics" if i==36 else "non_detection",
                 states=states,ledger=ledger,ledger_verified=final,formal_rows_added=0,formal_rows=293117,
                 formal_extension_rows=15000,candidate_rows=total,inherited_candidate_rows=370000+inherited,
                 new_candidate_rows=count-inherited,candidate_base_complete=40+len(base_done),completed=done,architecture_rows=isolated,
                 base_models_complete=98+len(base_done),remaining_base_rows=171883-count,formal_promotion="none",
                 planned_candidate_rows=sum(5000-prev.get("ledger",{}).get(n,{}).get("rows",0)
                                            for n in targets if n not in ISOLATED) if i>36 else 0,
                 gpu=gpu,cpu_prepare=active[-1][0] if -1 in active else None)
        b.atom(ART/f"shard{i}_validation_status.json",doc)
        b.atom(ART/"scheduler_status.json",dict(timestamp=doc["timestamp"],deadline=deadline,
               formal_rows_published=293117,formal_ledger_read_only=True,gpu=gpu,validation=doc))
        if final:
            planned=REPLAY+ALL if i==36 else GROUPS[i] if i<40 else ALL
            missing=[n for n in planned if states.get(n,{}).get("state") not in
                     ("diagnosed","prepared","complete","metadata_only")] if i==36 else [n for n in planned if n not in done]
            doc.update(outstanding=missing,audit="verified" if not missing else "partial")
            b.atom(ART/"campaign_audit.json",doc)
            b.atom(ART/"shard_completion.json",doc)
            return int(bool(missing))

    try:
        while pending or ready or active:
            now=time.time()
            for slot,(n,stage,proc,ts,cap) in list(active.items()):
                rc=proc.poll()
                if rc is None and now<cap:
                    continue
                if rc is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=12)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                del active[slot]
                result=read_optional(ART/f"{n}_{stage}_result.json")
                if not result or (rc!=0 and result["state"] in ("complete","prepared","diagnosed")):
                    result=dict(state="interrupted" if rc is None else "worker_error",returncode=rc)
                if stage=="compute" and result["state"]=="complete" and not (directory(n)/"baseline.json").exists():
                    result=dict(state="quarantined",reason="no baseline")
                states[n]=dict(result,shard=i)
                if stage=="prepare" and rc==0 and i>36:
                    ready.append(n)
                if stage=="compute" and (directory(n)/"baseline.json").exists():
                    try:
                        rec=validate(n,directory(n))
                        require(rec["rows"]>=ledger.get(n,{}).get("rows",0),"lost rows")
                        for f in directory(n).glob("s*_b*.jsonl"):
                            b.syncfile(f,ART/(n+"_"+artifact_tag(n)+"_"+f.name))
                        ledger[n]=rec
                        if rec["rows"]!=5000 and result["state"]=="complete":
                            states[n]["state"]="incomplete"
                    except Exception as err:
                        states[n]=dict(state="quarantined",reason=type(err).__name__,shard=i)
                        if n in ledger:
                            src=ROOT/jid(i-1)/store_name(n)/"models"/n
                            directory(n).rename(directory(n).with_name(n+".quarantined"))
                            for f in src.iterdir():
                                if f.suffix in (".json",".jsonl"):
                                    b.syncfile(f,directory(n)/f.name)
                            require(validate(n,directory(n))==ledger[n],"rollback mismatch")
            if now>=deadline:
                break
            if pending and -1 not in active:
                launch(-1,pending.pop(0),"prepare")
            for gpu in (0,1):
                if ready and gpu not in active:
                    launch(gpu,ready.pop(0),"diagnose" if i==36 else "compute")
            publish()
            if active:
                time.sleep(8)
    finally:
        for _,_,proc,_,_ in active.values():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    return publish(True)


if __name__=="__main__":
    shard=int(sys.argv[1])
    with (b.STORE/"adaptive_scheduler.lock").open("a") as lock, tempfile.TemporaryDirectory(
            prefix="et36-",dir="/tmp") as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        raise SystemExit(schedule(shard,tmp,gate(shard)))

