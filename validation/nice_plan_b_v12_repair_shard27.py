#!/usr/bin/env python3
"""Shard 27: audited Whisper continuation and matched high-noise vision groups."""
import os,sys,time,json,fcntl,signal,subprocess,shutil
from pathlib import Path
import nice_plan_b_v12 as b
import nice_plan_b_expansion_worker_v01 as w
import nice_plan_b_shard27_worker_v01 as fix
JOB,ART,STORE=b.JOB,b.ART,b.STORE
SHARD=27
if JOB.name!="nice-error-tolerance-plan-b-20261220-v12-adaptive-shard27":raise RuntimeError("Shard27 job identity mismatch")
PREV=fix.PREV
PY=JOB.parent/"nice-weight-variation-plan-a-20261201-v11/nice-venv/bin/python"
CAND=JOB/"candidate-store";EXT=JOB/"formal-extension-store"
BASE=w.BASE;HIGH=w.HIGH;LEVELS=tuple(b.LEVELS)
DEFERRED=tuple(n for n in b.REG if n.startswith(("yolo","rtdetr")) or n in ("detr","dfine"))
POLICY="audited-whisper-retry-and-vision-extension-shard27"
STATUS="shard%d_validation_status.json"%SHARD
WORKER=Path(__file__).with_name("nice_plan_b_shard27_worker_v01.py")
ROOT=JOB.parent.parent
RECOVERY=Path(__file__).parents[1]/"infra/cots_bridge_git_policy_v02.py"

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
    for file in ("candidate_identity.json","ready.json","baseline.json","summary.json","floor_only.json","checkpoint.json","sst_checkpoint.json","readyfirst_checkpoint.json","extra_checkpoint.json","selection.json","cohort.json","download_pin.json","repair_runtime.json"):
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
def select_work(status,counts,inherited):
    if not all(n in inherited for n in fix.AUDIO+fix.EXTEND):raise RuntimeError("missing admitted candidate")
    resumed=tuple(n for n in fix.AUDIO if any(counts(n,a)<b.TRIALS for a in BASE))
    extended=tuple(n for n in fix.EXTEND if all(counts(n,a)==b.TRIALS for a in BASE)
        and any(counts(n,a)<b.TRIALS for a in HIGH))
    held=[n for n,t in status["tasks"].items() if n not in resumed+extended and not t["state"].startswith("completed")]
    return resumed,extended,held
def choose(order,extended,counts,tasks,busy,tried):
    choices=[]
    for index,n in enumerate(order):
        if n in busy or tasks[n]["state"]!="ready":continue
        for a in (HIGH if n in extended else BASE):
            if counts(n,a)<b.TRIALS:
                if (n,a) not in tried:
                    # Try all interrupted ASR points first, then give each family
                    # a GPU when possible. Within a family, advance lower sigma first.
                    family=n in extended
                    first_audio=not family and not any(x==n for x,_ in tried)
                    occupied=any((x in extended)==family for x in busy)
                    choices.append((0 if first_audio else 2 if occupied else 1,a,index,n))
                break
        else:tasks[n]["state"]="completed_extension" if n in extended else "completed_candidate_base"
    if choices:
        _,a,_,n=min(choices)
        return n,a
    return None
def main():
    if not PY.is_file():raise RuntimeError("benchmark venv missing")
    original=w.identity()
    ex=b.read(PREV/"worker-exit.json");prev=b.read(PREV/"artifacts/shard_completion.json");status=b.read(PREV/"artifacts"/("shard%d_validation_status.json"%(SHARD-1)))
    if ex.get("job_id")!=PREV.name or ex.get("returncode")!=0 or ex.get("stopped") or ex.get("timed_out"):raise RuntimeError("previous shard not cleanly complete")
    if status.get("campaign_shard")!=SHARD-1 or status.get("phase")!="finished" or prev["continuation_store"]!=str(STORE) or prev["formal_rows"]!=293117 or prev["candidate_rows"]!=178789 or prev["candidate_rows"]!=status["candidate_rows"] or prev["nms_paired_trials"]!=0:raise RuntimeError("predecessor identity/count mismatch")
    levels=formal_levels()
    if sum(x["n"] for v in levels.values() for x in v.values())!=prev["formal_rows"]:raise RuntimeError("formal count changed")
    names=list(dict.fromkeys([*status["candidate_levels"],*w.VISION,*w.TASKS]))
    history=dict(status.get("attempt_history",{}))
    tasks={n:dict(status.get("tasks",{}).get(n,{"state":"not_scheduled","candidate_checkpoint":w.TASKS.get(n,w.VISION.get(n))})) for n in names}
    inherited={};lineage={}
    for n,v in status["candidate_levels"].items():
        expected={int(a):x["n"] for a,x in v.items() if x["n"]}
        source=PREV/"candidate-store/models"/n
        # Preserve admitted zero-row endpoints; do not inherit unadmitted/deterministic failures.
        if expected or (source/"candidate_identity.json").is_file() and (source/"ready.json").is_file():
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
    deadline=time.time()+47.5*3600
    resumed,extended,held=select_work(status,count,inherited)
    order=resumed+extended
    ext_tasks={n:dict(status.get("formal_extension_tasks",{}).get(n,{"state":"not_scheduled"})) for n in w.FORMAL}
    def task(n):return ext_tasks[n] if n in w.FORMAL else tasks[n]
    for n in order:
        t=task(n)
        if t.get("error_type"):t["previous_error"]=t["error_type"]
        t.update(state="ready",error_type=None,returncode=None)
    env=os.environ.copy()
    env.update(OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",TOKENIZERS_PARALLELISM="false",PYTHONDONTWRITEBYTECODE="1",HF_HUB_ETAG_TIMEOUT="90",HF_HUB_DOWNLOAD_TIMEOUT="480",HF_HUB_DISABLE_XET="1",HF_DATASETS_CACHE=str(b.HF_OLD/"datasets"),NICE_DEADLINE=str(deadline),HF_HOME=str(b.HF_OLD),HF_HUB_CACHE=str(b.HF_OLD/"hub"),TORCH_HOME=str(STORE/"torch"),VOC_ROOT="/mnt/data/share/datasets/et-repair-voc2012")
    env["PYTHONPATH"]=os.pathsep.join([str(STORE/"python-deps"),env.get("PYTHONPATH","")])
    b.atom(ART/"resume_audit.json",{"timestamp":time.time(),"existing_rows":prev["formal_rows"],"identity":original,"previous_shard":PREV.name,"inherited_candidate_rows":sum(inherited.values()),"formal_ledger_read_only":True,"deferred_detection":DEFERRED,"priority_policy":POLICY})
    b.atom(ART/"campaign_plan.json",{"timestamp":time.time(),"campaign_shard":SHARD,"budget_hours":47.5,
        "target":order,"extended":extended,"held_review":held,"resumed":resumed,
        "remaining":{n:sum(b.TRIALS-count(n,a) for a in (HIGH if n in extended else BASE)) for n in order},
        "formal_extension_separate":True,"deferred_detection":DEFERRED,
        "policy":"frozen cohorts, no formal promotion, prior rows retained, offline inference",
        "repair":"on ASR count mismatch replay each audio item in original order and verify all 100, no missing output imputation"})
    for path in (WORKER,Path(__file__)):compile(path.read_bytes(),str(path),"exec")
    subprocess.run([str(PY),str(WORKER),"--self-test"],env=env,check=True,timeout=120)
    gpus={};tried=set()
    rec={"stage":"not_started"}
    def infra_status():
        state=ROOT/"state";rs=read(state/"bridge-git-policy-v02/recovery_status.json",{}) or {};ar=read(state/"bridge-git-policy-v02/archive_status.json",{}) or {}
        health=read(state/"publisher_health_v06.json",{}) or {}
        return {"stage":rec["stage"],"returncode":rec.get("returncode"),
                "outbox_present":sum(1 for _ in (state/"outbox_v06").glob("*.json")),
                "verified_recovery":{k:rs[k] for k in ("timestamp","phase","outbox_snapshot","previously_verified","verified_present","unverified","new_verified","outbox_deleted","last_success_unix") if k in rs},
                "archive":{k:ar[k] for k in ("timestamp","phase","commit","terminal_jobs","returncode") if k in ar},
                "rest_health":{k:health[k] for k in ("error_type","observed_at","timestamp","state","last_success_unix") if k in health},
                "note":"Only existing REST publisher may acknowledge its queue; verified Git replay is separate."}
    def recovery_launch(mode):
        if not RECOVERY.is_file():
            rec.update(stage="recovery_script_missing");return
        log=JOB/("shard27-"+mode+"-private.log")
        with log.open("ab") as f:
            p=subprocess.Popen([sys.executable,str(RECOVERY),"--root",str(ROOT),"--mode",mode],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        rec.update(stage=mode,proc=p,started=time.time(),cap=min(2*3600,deadline-time.time()-100))
    def recovery_tick():
        p=rec.get("proc")
        if p is None:return
        if p.poll() is None and time.time()-rec["started"]>=rec["cap"]:stop(p)
        if p.poll() is None:return
        mode=rec["stage"];rec.pop("proc");rec["returncode"]=p.returncode
        if mode=="recovery" and p.returncode==0:
            recovery_launch("archive")
        else:rec["stage"]=mode+"_finished"
        b.atom(ART/"transport_recovery_status.json",infra_status())
    recovery_launch("recovery")
    def launch(n,gpu,a):
        e=env.copy()
        cap=max(1,deadline-time.time()-90)
        e["NICE_DEADLINE"]=str(time.time()+cap)
        group="audio" if n in fix.AUDIO else "depth" if n=="depthanything" else None
        if group:e["PYTHONPATH"]=str(fix.dep_path(group))+os.pathsep+e.get("PYTHONPATH","")
        for k,leaf in (("TRITON_CACHE_DIR","triton"),("TRITON_DUMP_DIR","triton-dump"),("TRITON_OVERRIDE_DIR","triton-override"),("TORCHINDUCTOR_CACHE_DIR","inductor"),("CUDA_CACHE_PATH","cuda"),("XDG_CACHE_HOME","xdg")):
            p=JOB/"runtime-cache"/n/leaf;p.mkdir(parents=True,exist_ok=True);e[k]=str(p)
        e.update(HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        args=[str(PY),"-u",str(WORKER),"compute",n,str(gpu),str(a)]
        p=subprocess.Popen(args,env=e,start_new_session=True)
        return {"proc":p,"model":n,"sigma":a,"started":time.time(),"cap":cap}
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
        report={"timestamp":time.time(),"campaign_shard":SHARD,"phase":"finished" if final else "non_detection","priority_policy":POLICY,"tasks":tasks,"attempt_history":history,"scheduled_preparations":[n for n in order if n not in extended],"scheduled_candidate_extensions":extended,"held_review":held,"candidate_levels":cs,"candidate_rows":total,"inherited_candidate_rows":sum(inherited.values()),"new_candidate_rows":total-sum(inherited.values()),"candidate_base_complete":sum(all(l[str(a)]["complete"] for a in BASE) for l in cs.values()),"formal_rows_preserved":prev["formal_rows"],"formal_rows_added":0,"formal_extension_rows":high,"formal_extension_rows_added":high-prior_ext,"formal_extension_levels":es,"formal_extension_tasks":ext_tasks,"gpu":gpu,"deferred_detection":DEFERRED,"nms_paired_trials":0,"non_detection_pending_adapter":sum(r["adapter"]=="pending" and n not in DEFERRED for n,r in b.REG.items()),"note":"Formal extension copied separately; do not count inherited formal base data twice; no detection or formal promotion."}
        report["transport_recovery"]=infra_status();report["network"]={"online_admission":False,"mode":"offline"}
        b.atom(ART/STATUS,report)
        b.atom(ART/"scheduler_status.json",{"timestamp":report["timestamp"],"deadline":deadline,"priority_policy":POLICY,"states":prev["states"],"levels":levels,"formal_rows_published":prev["formal_rows"],"gpu":gpu,"validation":report,"formal_ledger_read_only":True})
        return report
    def sig(s,f):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,sig);signal.signal(signal.SIGINT,sig)
    last=0
    try:
        while time.time()<deadline-90:
            now=time.time();recovery_tick()
            for i,v in list(gpus.items()):
                p=v["proc"];n=v["model"];a=v["sigma"];timed=p.poll() is None and now-v["started"]>=v["cap"]
                if timed:stop(p)
                if p.poll() is not None:
                    ok=p.returncode==0 and count(n,a)==b.TRIALS
                    err=read(ART/(n+"_compute_error.json"),{}) or {};et="TimeoutError" if timed or p.returncode in (-9,-15) else err.get("error_type")
                    task(n).update(state="ready" if ok else "interrupted_or_budget" if et=="TimeoutError" else "blocked_compute",returncode=p.returncode,error_type=et)
                    history[n]={"stage":"compute","state":task(n)["state"],"error_type":et,"returncode":p.returncode,"sigma":a,"shard":SHARD}
                    export(n);del gpus[i]
            for i in (0,1):
                if i in gpus:continue
                choice=choose(order,extended,count,tasks,{v["model"] for v in gpus.values()},tried)
                if choice:
                    n,a=choice;gpus[i]=launch(n,i,a);tried.add((n,a));task(n).update(state="running",gpu=i,sigma=a)
            if now-last>=30:snapshot();last=now
            if not gpus and not rec.get("proc"):break
            time.sleep(3)
    finally:
        if rec.get("proc"):
            stop(rec["proc"]);rec.pop("proc");rec["stage"]="interrupted_by_budget"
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
        r=snapshot(True)
        b.atom(ART/"shard_completion.json",{"timestamp":time.time(),"formal_rows":prev["formal_rows"],"complete_base_models":prev["complete_base_models"],"states":prev["states"],"rows":prev["rows"],"continuation_store":str(STORE),"candidate_rows":r["candidate_rows"],"inherited_candidate_rows":r["inherited_candidate_rows"],"new_candidate_rows":r["new_candidate_rows"],"candidate_base_complete":r["candidate_base_complete"],"formal_extension_rows":r["formal_extension_rows"],"formal_extension_rows_added":r["formal_extension_rows_added"],"formal_rows_added":0,"nms_paired_trials":0,"deferred_detection":DEFERRED,"transport_recovery":r["transport_recovery"],"note":"Candidate and formal extension ledgers kept separate"})
        b.atom(ART/"campaign_audit.json",{"timestamp":time.time(),"audit":"PASS","campaign_shard":SHARD,"formal_rows":prev["formal_rows"],"candidate_rows":r["candidate_rows"],"formal_extension_rows":r["formal_extension_rows"],"formal_promotion":"none","deferred_detection":DEFERRED})
        print("ADAPTER_REPAIR_SHARD_END",SHARD,flush=True)
if __name__=="__main__":
    try:
        with (STORE/"adaptive_scheduler.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
    except Exception as e:
        b.atom(ART/("shard%d_error.json"%SHARD),{"error_type":type(e).__name__,"error":str(e)[:500],"timestamp":time.time()});raise
