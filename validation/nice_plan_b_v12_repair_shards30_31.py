#!/usr/bin/env python3
"""30 through 34 repair with optional early GPU-1 work and audited serial handoff."""
import os,sys,time,json,fcntl,signal,subprocess,shutil,tempfile
from pathlib import Path
import nice_plan_b_v12 as b
import nice_plan_b_expansion_worker_v01 as w
import nice_et_worker3031 as fix
import nice_et_handoff30r1 as handoff
JOB,ART,STORE=b.JOB,b.ART,b.STORE
import nice_et_followup as follow
FOLLOW=fix.FOLLOW
SHARD=FOLLOW or fix.SHARD
PREV=JOB.parent/(fix.IDS[31] if SHARD==32 else follow.IDS[SHARD-1]) if FOLLOW else fix.PREV
ORDER=follow.GROUPS[SHARD] if FOLLOW else fix.TARGET[SHARD]
R1=fix.IS_R1 and not FOLLOW
REV="30R1" if R1 else str(SHARD)
POLICY="B1.2-repair-26-cache" if R1 else "B1.2-repair-AB" if SHARD==30 else "B1.2-gated-C"
if FOLLOW:POLICY="B1.2-verified-base-resume" if SHARD==32 else "B1.2-verified-base-before-extension"
WORKER=Path(fix.__file__)
PY=JOB.parent/"nice-weight-variation-plan-a-20261201-v11/nice-venv/bin/python"
CAND=JOB/"candidate-store";EXT=JOB/"formal-extension-store"
BASE=w.BASE;HIGH=w.HIGH;LEVELS=tuple(b.LEVELS)
DEFERRED=tuple(n for n in b.REG if n.startswith(("yolo","rtdetr")) or n in ("detr","dfine"))

STATUS="shard%d_validation_status.json"%SHARD

ROOT=JOB.parent.parent


def read(p,default=None):
    try:return b.read(p)
    except (OSError,ValueError):return default
def rowdir(n):return (EXT if n in w.FORMAL else CAND)/"models"/n
def raw(n,a):
    return [json.loads(l) for f in sorted(rowdir(n).glob("s%03d_b*.jsonl"%a)) for l in f.read_text().splitlines() if l.strip()]
def count(n,a):
    return sum(1 for f in rowdir(n).glob("s%03d_b*.jsonl"%a) for l in f.open() if l.strip())
def checked(n):
    p=rowdir(n);meta=read(p/"baseline.json")
    for a in LEVELS:
        rs=raw(n,a)
        if not rs:continue
        if not meta or len(rs)>b.TRIALS or len({r["trial_id"] for r in rs})!=len(rs):raise RuntimeError("raw count or baseline failed "+n)
        if sorted(r["trial_id"] for r in rs)!=list(range(len(rs))):raise RuntimeError("non-contiguous group "+n)
        for r in rs:
            k=r["trial_id"]
            if not (0<=k<b.TRIALS and r["experiment"]=="B1.2" and r["model"]==n and r["sigma_pct"]==a and r["seed_weight"]==b.seed(n,a,k,"w") and r["seed_bias"]==b.seed(n,a,k,"b") and r["baseline_score"]==meta["subset"] and all(r[x]==meta[x] for x in ("manifest_sha256","mask_sha256","model_state_sha256"))):
                raise RuntimeError("raw provenance failed "+n)
        saved=b.STORE
        try:
            b.STORE=EXT if n in w.FORMAL else CAND
            b.summarize(n,a,meta["subset"])
        finally:b.STORE=saved
def incoming(src,dst):
    if dst.exists():raise RuntimeError("destination already exists")
    dst.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(src,dst)
    hashes={str(f.relative_to(src)):b.sha(f) for f in src.rglob("*") if f.is_file()}
    if any(b.sha(dst/k)!=h for k,h in hashes.items()):raise RuntimeError("incoming files changed")
    return hashes
def formal_levels():
    return {n:{a:{"n":v["n"],"complete":v["complete"],"minimum_retention":v["normalized_minimum"]} for a,v in (read(STORE/"models"/n/"summary.json",{}) or {}).get("levels",{}).items()} for n in b.REG}
def summary(n):
    sm=(read(rowdir(n)/"summary.json",{}) or {}).get("levels",{})
    return {str(a):{"n":count(n,a),"complete":count(n,a)==b.TRIALS,"summary_n":sm.get(str(a),{}).get("n",0),"minimum_retention":sm.get(str(a),{}).get("normalized_minimum")} for a in LEVELS}
def export(n):
    p=rowdir(n)
    label="formal_extension" if n in w.FORMAL else "candidate"
    for f in p.glob("s*_b*.jsonl"):b.syncfile(f,ART/(n+"_"+label+"_"+f.name))
    for file in ("candidate_identity.json","ready.json","baseline.json","summary.json","floor_only.json","checkpoint.json","sst_checkpoint.json","readyfirst_checkpoint.json","extra_checkpoint.json","selection.json","cohort.json","download_pin.json","repair_runtime.json","tokenizer_source.json","token_audit.json"):
        if (p/file).is_file():b.syncfile(p/file,ART/(n+"_"+label+"_"+file))
def stop(proc):
    if proc.poll() is not None:return
    try:os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:proc.wait(timeout=12)
    except subprocess.TimeoutExpired:
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        proc.wait()

def choose(tasks,busy,tried,counts):
    if FOLLOW:return follow.choose(sys.modules[__name__],tasks,busy,tried,counts)
    choices=[]
    for j,n in enumerate(ORDER):
        if n in busy or tasks[n]["state"]!="ready":continue
        for a in BASE:
            if counts(n,a)<b.TRIALS:
                if (n,a) not in tried:
                    priority=0 if n in fix.ASR and not set(busy).intersection(fix.ASR) else 1
                    choices.append((priority,a,j,n))
                break
        else:tasks[n]["state"]="completed_candidate_base"
    if choices:
        _,a,_,n=min(choices)
        return n,a

CODE30="0956fd1fca081d731d3fa2e465e9e6fea9e21e2c"
SCHED30="0943596314cb1774ba2789017a07908bff244c4d9ceab71c829ec3e1a092e3b1"
WORK30="3bbd5755a6e6ef1bc9c3fb05ade581b6d2d882924d4a71a3af9881b31aa0c396"

def previous_status():
    folder=PREV/"artifacts"
    if FOLLOW:return b.read(folder/("shard%d_validation_status.json"%(SHARD-1)))
    if R1:
        # The frozen Shard 30 controller wrote the final validation inside scheduler_status.
        return b.read(folder/"scheduler_status.json")["validation"]
    return b.read(folder/("shard30r1_validation_status.json" if SHARD==31 else "shard29_validation_status.json"))

def gate(ex,prev,status):
    if FOLLOW:return follow.gate(sys.modules[__name__],ex,prev,status)
    if ex.get("job_id")!=PREV.name or ex.get("returncode") not in (0,1) or ex.get("stopped") or ex.get("timed_out"):raise RuntimeError("missing clean predecessor exit")
    if status.get("campaign_shard")!=(30 if R1 else SHARD-1) or status.get("phase")!="finished" or prev["continuation_store"]!=str(STORE) or prev["formal_rows"]!=293117 or prev["candidate_rows"]!=status["candidate_rows"] or prev["nms_paired_trials"]!=0:raise RuntimeError("predecessor identity/count mismatch")
    if status["inherited_candidate_rows"]+status["new_candidate_rows"]!=prev["candidate_rows"]:raise RuntimeError("non-additive ledger")
    if SHARD==30 and not R1:
        if ex.get("code_commit")!="3fe2ac3e2ebc4bcc337336fc3c4751e6923883fd" or status["inherited_candidate_rows"]!=255623 or not 0<=status["new_candidate_rows"]<=40000:raise RuntimeError("unexpected 29 coverage")
        return
    if R1 and (ex.get("code_commit")!=CODE30 or status["inherited_candidate_rows"]!=295623):
        raise RuntimeError("unexpected Shard 30 origin")
    expected=(SCHED30,WORK30,"30",39377) if R1 else (b.sha(__file__),b.sha(WORKER),"30R1",35000)
    actual=(prev.get("controller_sha256"),prev.get("worker_sha256"),status.get("revision"),status["planned_candidate_rows"])
    if actual!=expected or prev.get("audit")!="verified":raise RuntimeError("missing audited predecessor")
    if not 0<=status["new_candidate_rows"]<=expected[-1] or any(prev[k]!=status[k] for k in ("inherited_candidate_rows","new_candidate_rows","formal_extension_rows")):
        raise RuntimeError("predecessor counts disagree")

def run_probe(env):
    # Same interpreter, token location and package paths as LM preparation.
    dep=JOB.parent/"nice-error-tolerance-plan-b-20261212-repair-shard01"
    e=dict(env,CUDA_VISIBLE_DEVICES="",HF_HOME=os.environ.get("HF_HOME") or str(b.HF_OLD),
           HF_HUB_CACHE=str(b.HF_BIG/"hub"),
           PYTHONPATH=os.pathsep.join([str(dep/"repair-deps-protobuf-7.36.1"),str(dep/"repair-deps"),env["PYTHONPATH"]]))
    for k in ("HF_HUB_OFFLINE","HF_DATASETS_OFFLINE","TRANSFORMERS_OFFLINE","ET_CACHE_ONLY"):e.pop(k,None)
    try:
        result=subprocess.run([str(PY),str(WORKER.with_name("nice_et_hf_probe30r1.py"))],
                  env=e,timeout=125,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)
        code=result.returncode
    except (OSError,subprocess.TimeoutExpired) as exc:
        code=type(exc).__name__
    b.atom(ART/"hf_probe_exit.json",dict(timestamp=time.time(),returncode=code))

def main(tmp):
    if fix.IS_PARALLEL:raise RuntimeError("use the isolated parallel launcher")
    start=time.time()
    if not PY.is_file():raise RuntimeError("benchmark venv missing")
    original=w.identity()
    ex=b.read(PREV/"worker-exit.json");prev=b.read(PREV/"artifacts/shard_completion.json");status=previous_status()
    gate(ex,prev,status)
    side=handoff.request(sys.modules[__name__])
    levels=formal_levels()
    if sum(x["n"] for v in levels.values() for x in v.values())!=prev["formal_rows"]:raise RuntimeError("formal count changed")
    names=list(dict.fromkeys([*status["candidate_levels"],*w.VISION,*w.TASKS]))
    history=dict(status.get("attempt_history",{}))
    tasks={n:dict(status.get("tasks",{}).get(n,{"state":"not_scheduled","candidate_checkpoint":w.TASKS.get(n,w.VISION.get(n))})) for n in names}
    inherited={};lineage={}
    for n,v in status["candidate_levels"].items():
        expected={int(a):x["n"] for a,x in v.items() if x["n"]}
        source=PREV/"candidate-store/models"/n
        # Copy scored ledgers only. Zero-row attempts retain diagnostics in the predecessor.
        if expected:
            if not (source/"candidate_identity.json").is_file() or not (source/"ready.json").is_file():raise RuntimeError("admitted identity missing "+n)
            hashes=incoming(source,rowdir(n));lineage[n]={"source":str(source),"files":hashes}
            for a in LEVELS:
                if count(n,a)!=expected.get(a,0):raise RuntimeError("candidate predecessor count changed "+n)
            checked(n);inherited[n]=sum(expected.values())
    if sum(inherited.values())!=prev["candidate_rows"]:raise RuntimeError("candidate predecessor counts do not reconcile")
    prior_ext=0
    for n in w.FORMAL:
        source=PREV/"formal-extension-store/models"/n
        hashes=incoming(source,rowdir(n));lineage[n]={"source":str(source),"files":hashes,"scope":"formal extension copy"}
        checked(n)
        if any(count(n,a)!=1000 for a in BASE):raise RuntimeError("formal base data absent")
        prior_ext+=sum(count(n,a) for a in HIGH)
    if prior_ext!=15000 or prior_ext!=status.get("formal_extension_rows",0):raise RuntimeError("extension predecessor count differs")
    b.atom(ART/"candidate_lineage.json",{"timestamp":time.time(),"predecessor":PREV.name,"models":lineage,"inherited_candidate_rows":sum(inherited.values()),"inherited_formal_extension_rows":prior_ext,"note":"Cumulative candidate ledger; formal extension separate; do not add cumulative shard totals"})
    deadline=start+47.5*3600

    order=ORDER
    extended=()
    held=[n for n in names if n not in order and not tasks[n]["state"].startswith("completed")]
    if FOLLOW:
        order,extended,pending,remaining=follow.plan(sys.modules[__name__],inherited)
        imported={}
        target=sum(remaining.values())
    else:
        pending=[n for n in order if n not in fix.ASR]
        if any(n in inherited or n in DEFERRED for n in pending):raise RuntimeError("unexpected prior candidates")
        if SHARD==30 and not R1 and [[count(n,a) for a in BASE] for n in fix.ASR]!=[[1000,1000,478,0,0],[1000,1000,1000,145,0]]:raise RuntimeError("ASR level mismatch")
        if SHARD==30 and not R1 and [inherited.get(n) for n in fix.ASR]!=[2478,3145]:raise RuntimeError("unexpected ASR ledger")
        imported=handoff.consume(sys.modules[__name__],side)
        pending=[n for n in pending if n not in imported]
        for n in imported:export(n)
        remaining={n:sum(b.TRIALS-count(n,a) for a in BASE) for n in order}
        target=sum(remaining.values())+sum(imported.values())
        if target!=(35000 if R1 or SHARD==31 else 39377):raise RuntimeError("unexpected coverage")
    ext_tasks={n:dict(status.get("formal_extension_tasks",{}).get(n,{"state":"not_scheduled"})) for n in w.FORMAL}
    preparations=list(pending)
    def task(n):return ext_tasks[n] if n in w.FORMAL else tasks[n]
    for n in order:
        t=task(n)
        t.update(cache_only=bool(R1 or FOLLOW),revision=REV,parallel_rows=imported.get(n,0))
        if t.get("error_type"):t["previous_error"]=t["error_type"]
        t.update(state="pending_prepare" if n in pending else "ready",error_type=None,returncode=None,gpu=None,sigma=None)
    env=os.environ.copy()
    env.update(TMPDIR=tmp,TEMP=tmp,TMP=tmp)
    env.update(OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",TOKENIZERS_PARALLELISM="false",PYTHONDONTWRITEBYTECODE="1",HF_HUB_ETAG_TIMEOUT="90",HF_HUB_DOWNLOAD_TIMEOUT="480",HF_HUB_DISABLE_XET="1",HF_DATASETS_CACHE=str(b.HF_OLD/"datasets"),NICE_DEADLINE=str(deadline),HF_HOME=str(b.HF_OLD),HF_HUB_CACHE=str(b.HF_OLD/"hub"),TORCH_HOME=str(STORE/"torch"),VOC_ROOT="/mnt/data/share/datasets/et-repair-voc2012")
    env["PYTHONPATH"]=os.pathsep.join([str(STORE/"python-deps"),env.get("PYTHONPATH","")])
    b.atom(ART/"resume_audit.json",{"timestamp":time.time(),"existing_rows":prev["formal_rows"],"identity":original,"previous_shard":PREV.name,"inherited_candidate_rows":sum(inherited.values()),"formal_ledger_read_only":True,"deferred_detection":DEFERRED,"priority_policy":POLICY})

    b.atom(ART/"campaign_plan.json",dict(campaign_shard=SHARD,revision=REV,predecessor=PREV.name,target=order,
        remaining=remaining,parallel_rows=imported,planned_candidate_rows=target,deferred_detection=DEFERRED,budget_hours=47.5,
        policy=POLICY,formal_promotion="none",inherited_verified=True))
    if R1 or SHARD==31:run_probe(env)
    if SHARD==32:follow.screen(sys.modules[__name__],env)
    gpus={};tried=set();events=[];cpu=None
    def infra_status():
        health=read(ROOT/"state/publisher_health_v06.json",{}) or {}
        return {"stage":"delegated_to_bridge_service","rest_health":{k:health.get(k) for k in ("version","error_type","non_live_pending","live_pending","observed_at","transport")}}

    def launch(n,gpu=None,a=None):
        e=env.copy()
        prep=gpu is None
        cap=max(1,min(10800 if prep else 48*3600,deadline-time.time()-180))
        e["NICE_DEADLINE"]=str(time.time()+cap)
        deps=[]
        if n in (*fix.ASR,"ast","wav2vec2"):deps.append(JOB.parent/"nice-error-tolerance-plan-b-20261219-v12-adaptive-shard25/isolated-repair-deps/audio")
        if n in ("modernbert","t5",*fix.LM):
            dep=JOB.parent/"nice-error-tolerance-plan-b-20261212-repair-shard01"
            deps.extend([dep/"repair-deps-protobuf-7.36.1",dep/"repair-deps"])
        e["PYTHONPATH"]=os.pathsep.join([str(p) for p in deps]+[env["PYTHONPATH"]])
        if n in fix.LM:
            e.update(HF_HUB_CACHE=str(b.HF_BIG/"hub"))
            if os.environ.get("HF_HOME"):e["HF_HOME"]=os.environ["HF_HOME"]
        for k,leaf in (("TRITON_CACHE_DIR","triton"),("TORCHINDUCTOR_CACHE_DIR","inductor"),("CUDA_CACHE_PATH","cuda"),("XDG_CACHE_HOME","xdg")):
            p=JOB/"runtime-cache"/n/leaf;p.mkdir(parents=True,exist_ok=True);e[k]=str(p)
        script=WORKER.with_name("nice_et_wav30r1.py") if R1 and n=="wav2vec2" else WORKER
        args=[str(PY),"-u",str(script)]
        if prep:
            for k in ("HF_HUB_OFFLINE","HF_DATASETS_OFFLINE","TRANSFORMERS_OFFLINE","ET_CACHE_ONLY"):e.pop(k,None)
            e.update(CUDA_VISIBLE_DEVICES="",HF_HUB_DISABLE_PROGRESS_BARS="1")
            if R1 or FOLLOW:e.update(ET_CACHE_ONLY="1",HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
            args.extend(["prepare",n])
            with (JOB/(n+"-prep.log")).open("ab") as log:
                p=subprocess.Popen(args,env=e,start_new_session=True,stdout=log,stderr=subprocess.STDOUT)
        else:
            e.update(HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
            args.extend(["compute",n,str(gpu),str(a)])
            p=subprocess.Popen(args,env=e,start_new_session=True)
        return dict(proc=p,model=n,sigma=a,started=time.time(),cap=cap,seen=0 if prep else count(n,a),last_progress=time.monotonic())
    def snapshot(final=False):
        cs={n:summary(n) for n in names}
        es={n:summary(n) for n in w.FORMAL}
        total=sum(v["n"] for l in cs.values() for v in l.values())
        high=sum(v["n"] for l in es.values() for k,v in l.items() if int(k) in HIGH)
        for n in names:
            t=tasks[n];t["candidate_rows"]=sum(x["n"] for x in cs[n].values())
            d=read(rowdir(n)/"ready.json",{}) or {}
            if d.get("checkpoint"):t["candidate_checkpoint"]=d["checkpoint"]
        for n,t in ext_tasks.items():t["extension_rows"]=sum(es[n][str(a)]["n"] for a in HIGH)
        gpu={str(i):{"model":v["model"],"sigma":v["sigma"],"rows":count(v["model"],v["sigma"]),"started":v["started"],"task_kind":"compute"} for i,v in gpus.items()}
        report={"timestamp":time.time(),"campaign_shard":SHARD,"phase":"finished" if final else "non_detection","priority_policy":POLICY,"tasks":tasks,"attempt_history":history,"scheduled_preparations":preparations,"scheduled_candidate_extensions":extended,"held_review":held,"candidate_levels":cs,"candidate_rows":total,"inherited_candidate_rows":sum(inherited.values()),"new_candidate_rows":total-sum(inherited.values()),"candidate_base_complete":sum(all(l[str(a)]["complete"] for a in BASE) for l in cs.values()),"formal_rows_preserved":prev["formal_rows"],"formal_rows_added":0,"formal_extension_rows":high,"formal_extension_rows_added":high-prior_ext,"formal_extension_levels":es,"formal_extension_tasks":ext_tasks,"gpu":gpu,"deferred_detection":DEFERRED,"nms_paired_trials":0,"non_detection_pending_adapter":sum(r["adapter"]=="pending" and n not in DEFERRED for n,r in b.REG.items()),"note":"Formal extension copied separately; do not count inherited formal base data twice; no detection or formal promotion."}

        report["resumed_candidates"]=[n for n in order if n not in preparations]
        report["parallel_rows_included"]=sum(imported.values())
        report.update(revision=REV,watchdog_events=list(events),transport_recovery=infra_status(),
            planned_candidate_rows=target,remaining_candidate_rows=target-report["new_candidate_rows"],
            cpu_prepare=cpu["model"] if cpu else None,network={"online_admission":True,"mode":"pinned CPU preparation; GPU offline"})
        if R1:report["network"]={"online_admission":False,"mode":"Shard 26 local checkpoints, FLAN tokenizer only on miss, separate HF probe"}
        if FOLLOW:report["network"]={"online_admission":False,"mode":"Offline scoring, separate config-only preflight in 32"}
        b.atom(ART/STATUS,report)
        if R1:b.atom(ART/"shard30r1_validation_status.json",report)
        b.atom(ART/"scheduler_status.json",{"timestamp":report["timestamp"],"deadline":deadline,"priority_policy":POLICY,"states":prev["states"],"levels":levels,"formal_rows_published":prev["formal_rows"],"gpu":gpu,"validation":report,"formal_ledger_read_only":True})
        return report
    def sig(s,f):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,sig);signal.signal(signal.SIGINT,sig)
    last=0
    try:

        while time.time()<deadline-180:
            now=time.time()
            if cpu:
                p=cpu["proc"];n=cpu["model"]
                timed=p.poll() is None and now-cpu["started"]>=cpu["cap"]
                if timed:stop(p)
                if p.poll() is not None:
                    err=read(ART/(n+"_prepare_error.json"),{}) or {}
                    ok=p.returncode==0 and all((rowdir(n)/x).is_file() for x in ("ready.json","candidate_identity.json","repair_runtime.json"))
                    et=None if ok else "TimeoutError" if timed else err.get("error_type","IncompletePreparation")
                    tasks[n].update(state="ready" if ok else "blocked_prepare",returncode=p.returncode,error_type=et)
                    history[n]=dict(stage="prepare",state=tasks[n]["state"],error_type=et,returncode=p.returncode,shard=SHARD)
                    if ok:export(n)
                    print("ET_PREP",n,tasks[n]["state"],et,flush=True)
                    cpu=None
            if not cpu and pending:
                n=pending.pop(0)
                cpu=launch(n);tasks[n].update(state="preparing")
            for i,v in list(gpus.items()):
                p=v["proc"];n=v["model"];a=v["sigma"];timed=p.poll() is None and now-v["started"]>=v["cap"]
                current=count(n,a)
                if current<v["seen"]:raise RuntimeError("ledger regressed")
                if current>v["seen"]:v.update(seen=current,last_progress=time.monotonic())
                limit=2400 if n in fix.ASR else 1800 if n in fix.LM else 1200
                stuck=p.poll() is None and not timed and time.monotonic()-v["last_progress"]>=limit
                if timed or stuck:stop(p)
                if p.poll() is not None:
                    rows=count(n,a)
                    if stuck:
                        events.append({"model":n,"sigma":a,"rows":rows,"action":"quarantine_no_progress","time":time.time()})
                        print("ET_WATCHDOG",n,a,rows,flush=True)
                    ok=p.returncode==0 and rows==b.TRIALS
                    err=read(ART/(n+"_compute_error.json"),{}) or {}
                    et=None if ok else "NoProgress" if stuck else "TimeoutError" if timed else "SIGKILL" if p.returncode==-9 else "SIGTERM" if p.returncode==-15 else err.get("error_type","IncompleteGroup")
                    task(n).update(state="ready" if ok else "interrupted_or_budget" if et=="TimeoutError" else "blocked_compute",returncode=p.returncode,error_type=et)
                    history[n]={"stage":"compute","state":task(n)["state"],"error_type":et,"returncode":p.returncode,"sigma":a,"shard":SHARD}
                    export(n);del gpus[i]
            for i in (0,1):
                if i in gpus:continue
                choice=choose(tasks,{v["model"] for v in gpus.values()},tried,count)
                if choice:
                    if (choice[0] in fix.ASR and any(v["model"] in fix.ASR for v in gpus.values())
                        and cpu and time.time()-start<600):
                        continue
                    n,a=choice;gpus[i]=launch(n,i,a);tried.add((n,a));task(n).update(state="running",gpu=i,sigma=a)
            if now-last>=30:snapshot();last=now
            if not gpus and not cpu and not pending:break
            time.sleep(4)
    finally:
        if cpu:
            stop(cpu["proc"]);tasks[cpu["model"]].update(state="interrupted_or_budget")
            cpu=None
        b.atom(ART/"transport_recovery_status.json",infra_status())
        for i,v in gpus.items():
            stop(v["proc"]);n=v["model"];task(n)["state"]="interrupted_or_budget";history[n]={"stage":"compute","state":"interrupted_or_budget","error_type":"TimeoutError","shard":SHARD};export(n)
        gpus.clear()
        for n in order:
            if all(count(n,a)==b.TRIALS for a in (HIGH if n in extended else BASE)):task(n)["state"]="completed_extension" if n in extended else "completed_candidate_base"
            elif task(n)["state"]=="ready":task(n)["state"]="not_run_budget"
        for n in (*names,*w.FORMAL):
            if rowdir(n).is_dir():
                checked(n);export(n)
        if formal_levels()!=levels or w.identity()!=original:raise RuntimeError("formal ledger changed")
        if FOLLOW:
            follow.failures(sys.modules[__name__])
            for n in order:
                if any(count(n,a)>0 for a in HIGH) and any(count(n,a)!=b.TRIALS for a in BASE):
                    raise RuntimeError("extension without complete base")
        r=snapshot(True)
        b.atom(ART/"shard_completion.json",{"timestamp":time.time(),"formal_rows":prev["formal_rows"],"complete_base_models":prev["complete_base_models"],"states":prev["states"],"rows":prev["rows"],"continuation_store":str(STORE),"candidate_rows":r["candidate_rows"],"inherited_candidate_rows":r["inherited_candidate_rows"],"new_candidate_rows":r["new_candidate_rows"],"candidate_base_complete":r["candidate_base_complete"],"formal_extension_rows":r["formal_extension_rows"],"formal_extension_rows_added":r["formal_extension_rows_added"],"formal_rows_added":0,"nms_paired_trials":0,"deferred_detection":DEFERRED,"transport_recovery":r["transport_recovery"],"audit":"verified","controller_sha256":b.sha(__file__),"followup_sha256":b.sha(follow.__file__),"worker_sha256":b.sha(WORKER),"note":"Candidate and formal extension ledgers kept separate"})
        b.atom(ART/"campaign_audit.json",{"timestamp":time.time(),"audit":"PASS" if r["new_candidate_rows"]==target else "INCOMPLETE","campaign_shard":SHARD,"formal_rows":prev["formal_rows"],"candidate_rows":r["candidate_rows"],"formal_extension_rows":r["formal_extension_rows"],"formal_promotion":"none","deferred_detection":DEFERRED})

        print("ET_REPAIR_END",SHARD,r["new_candidate_rows"],target,flush=True)
    if r["new_candidate_rows"]!=target:raise RuntimeError("partial coverage; inspect per-model receipts")
if __name__=="__main__":
    try:
        with (STORE/"adaptive_scheduler.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with tempfile.TemporaryDirectory(prefix="et%d-"%SHARD,dir="/tmp") as tmp:main(tmp)
    except Exception as exc:
        b.atom(ART/("shard%d_error.json"%SHARD),dict(error_type=type(exc).__name__,error=str(exc)[:400],timestamp=time.time()))
        raise
