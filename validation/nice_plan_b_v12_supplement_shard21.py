#!/usr/bin/env python3
"""Shard21: audited serial continuation of Shard20, high-sigma candidates and paired FP32 diagnostics."""
import os,sys,time,json,signal,fcntl,subprocess,shutil,traceback,collections
from pathlib import Path
import nice_plan_b_v12 as b
import nice_plan_b_readyfirst_shard19_worker_v01 as w
import nice_plan_b_shard20_retry_worker_v01 as cw
JOB=b.JOB;ART=b.ART;STORE=b.STORE
PREV=JOB.parent/"nice-error-tolerance-plan-b-20261218-v12-adaptive-shard20"; CANDIDATE=JOB/"candidate-store"
PY=JOB.parent/"nice-weight-variation-plan-a-20261201-v11/nice-venv/bin/python"
BASE=(10,20,30,40,50)
LEVELS=tuple(b.LEVELS)
SHARD=21
POLICY="resume-ready-nondetection-plus-high-sigma-and-fp32-shard21"
# Public SST2 first, then existing LLM/SSM adapters. No gated access changes.
w.NEW=("electra","deberta","bart","llama32_1b","gemma3_1b","gemma3_4b","gemma2_9b","llama31_8b","gemma3_12b","mamba2")
RESUME=tuple(w.NEW)
EXTEND=("debertal","albert")
DIAGS=("repvit","efficientformerv2")
w.SST=("electra","deberta","bart","debertal","albert")
w.NEW_LLM=cw.NEW_LLM
w.CHECKPOINTS.update(cw.CHECKPOINTS)
STATUS="shard%d_validation_status.json"%SHARD
PREV_STATUS="shard%d_validation_status.json"%(SHARD-1)
DEFERRED=tuple(n for n,r in b.REG.items() if n.startswith(("yolo","rtdetr")) or n in ("detr","dfine"))
PLANS={21:RESUME+EXTEND+DIAGS}
PREP_ORDER=PLANS[SHARD]
RETRYABLE={"ReadTimeout","ConnectionError","ChunkedEncodingError","HfHubHTTPError","LocalEntryNotFoundError","TimeoutError"}
INHERITED={}
INHERITED_ROWS=0
MIN_PREVIOUS_ROWS=55000
PREVIOUS_STATUS={}
HISTORY={}
KNOWN_DONE=("repvit","swinv2base","nfnet","efficientformerv2","albert","convnextv2huge","mistral7b","olmo3_7b","clipl","deeplab","debertal")
def read_or(p,default=None):
    try:return b.read(p)
    except (OSError,ValueError):return default
def stop(proc):
    if proc.poll() is not None:return
    try:os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:proc.wait(timeout=12)
    except subprocess.TimeoutExpired:
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        proc.wait()
def rows(n,a):
    p=CANDIDATE/"models"/n
    out=[]
    for f in sorted(p.glob("s%03d_b*.jsonl"%a)):
        out.extend(json.loads(x) for x in f.read_text().splitlines() if x.strip())
    return out
def count(n,a):
    return sum(1 for f in (CANDIDATE/"models"/n).glob("s%03d_b*.jsonl"%a) for l in f.open() if l.strip())
def verify_inherited(n,expected):
    p=CANDIDATE/"models"/n
    meta=b.read(p/"baseline.json") if expected else None
    for a in LEVELS:
        raw=rows(n,a);N=expected.get(a,0)
        if len(raw)!=N or len({r["trial_id"] for r in raw})!=N:raise RuntimeError("candidate inherited row count mismatch: "+n)
        for r in raw:
            k=r["trial_id"]
            if r["model"]!=n or r["experiment"]!="B1.2" or r["sigma_pct"]!=a or not 0<=k<1000 or r["seed_weight"]!=b.seed(n,a,k,"w") or r["seed_bias"]!=b.seed(n,a,k,"b") or any(r[x]!=meta[x] for x in ("mask_sha256","model_state_sha256","manifest_sha256")) or r["baseline_score"]!=meta["subset"]:
                raise RuntimeError("candidate inherited provenance mismatch")
    if not (p/"ready.json").is_file() or not (p/"candidate_identity.json").is_file():
        raise RuntimeError("inherited prepared identity absent: "+n)
def export(n):
    p=CANDIDATE/"models"/n
    for f in sorted(p.glob("s*_b*.jsonl")):b.syncfile(f,ART/(n+"_candidate_"+f.name))
    for name in ("candidate_identity.json","ready.json","checkpoint.json","baseline.json","floor_only.json","summary.json","sst_checkpoint.json","clip_checkpoint.json","extra_checkpoint.json","readyfirst_checkpoint.json"):
        f=p/name
        if f.is_file():b.syncfile(f,ART/(n+"_candidate_"+name))
def reconcile_candidate(n):
    # Children have exited. Audit every complete raw record and refresh any lagging summary.
    p=CANDIDATE/"models"/n
    if not p.exists():return
    meta=read_or(p/"baseline.json")
    for a in LEVELS:
        raw=rows(n,a)
        if not raw:continue
        if not meta or len(raw)>b.TRIALS or len({r["trial_id"] for r in raw})!=len(raw):
            raise RuntimeError("candidate final count/baseline audit failed: "+n)
        for r in raw:
            k=r["trial_id"]
            if r["model"]!=n or r["experiment"]!="B1.2" or r["sigma_pct"]!=a or not 0<=k<b.TRIALS or r["seed_weight"]!=b.seed(n,a,k,"w") or r["seed_bias"]!=b.seed(n,a,k,"b") or any(r[x]!=meta[x] for x in ("mask_sha256","model_state_sha256","manifest_sha256")) or r["baseline_score"]!=meta["subset"]:
                raise RuntimeError("candidate final provenance audit failed: "+n)
        old_store=b.STORE
        try:
            b.STORE=CANDIDATE
            b.summarize(n,a,meta["subset"])
        finally:b.STORE=old_store
def formal_levels():
    return {n:{a:{"n":v["n"],"complete":v["complete"],"minimum_retention":v["normalized_minimum"]}
        for a,v in (read_or(STORE/"models"/n/"summary.json",{}) or {}).get("levels",{}).items()} for n in b.REG}
def initialize():
    global INHERITED_ROWS
    identity=w.identity()
    # Every successor requires a clean immediate predecessor and immutable raw audit.
    ex=b.read(PREV/"worker-exit.json");prev=b.read(PREV/"artifacts/shard_completion.json")
    status=b.read(PREV/"artifacts"/PREV_STATUS)
    if ex.get("job_id")!=PREV.name or ex.get("returncode")!=0 or ex.get("stopped") or ex.get("timed_out"):raise RuntimeError("previous shard exit not clean")
    if prev["continuation_store"]!=str(STORE) or prev["formal_rows"]!=293117 or prev["nms_paired_trials"]!=0 or status["phase"]!="finished" or status["candidate_rows"]!=prev["candidate_rows"] or prev["candidate_rows"]<MIN_PREVIOUS_ROWS:
        raise RuntimeError("previous terminal counts or identity not verified")
    PREVIOUS_STATUS.update(status)
    HISTORY.update(status.get("attempt_history",{}))
    if SHARD==14:
        for n,t in status["tasks"].items():
            if t.get("error_type"):HISTORY[n]={"error_type":t["error_type"],"state":t["state"],"shard":13}
    elif status.get("campaign_shard")!=SHARD-1:raise RuntimeError("campaign predecessor identity differs")
    INHERITED_ROWS=prev["candidate_rows"]
    for n,levels in status["candidate_levels"].items():
        if n not in w.NAMES:raise RuntimeError("unexpected candidate model")
        expected={int(a):v["n"] for a,v in levels.items() if v["n"]}
        p=PREV/"candidate-store/models"/n
        # Only reuse zero-row models that actually passed preparation before compute.
        if expected or (n in RESUME and (p/"ready.json").is_file() and (p/"candidate_identity.json").is_file() and status["tasks"][n]["state"] in ("ready","interrupted_or_budget","budget_or_compute_blocked","completed_candidate_base")):
            INHERITED[n]=expected
    if INHERITED_ROWS<55000 or not set(KNOWN_DONE)<=set(INHERITED):raise RuntimeError("unexpected prior candidate ledger")
    if sum(sum(x.values()) for x in INHERITED.values())!=INHERITED_ROWS:
        raise RuntimeError("inheritance counts do not reconcile")
    for n in KNOWN_DONE:
        if INHERITED.get(n)!={a:1000 for a in BASE}:raise RuntimeError("known completed group missing: "+n)
    for n,minimum in (("mistral7b",3000),("olmo3_7b",2641),("clipl",2249)):
        if sum(INHERITED.get(n,{}).values())<minimum:raise RuntimeError("verified Shard13 progress missing: "+n)
    prefix=os.fsencode(str(PREV/"src")+"/")
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():continue
        try:cmd=(p/"cmdline").read_bytes().split(b"\0")
        except OSError:continue
        if any(x.startswith(prefix) and x.endswith(b".py") for x in cmd):raise RuntimeError("previous worker alive")
    lineage={}
    for n,expected in INHERITED.items():
        src=PREV/"candidate-store/models"/n;dst=CANDIDATE/"models"/n
        if dst.exists():raise RuntimeError("new shard candidate path already exists")
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(src,dst)
        files={str(f.relative_to(src)):b.sha(f) for f in src.rglob("*") if f.is_file()}
        if any(b.sha(dst/name)!=h for name,h in files.items()):raise RuntimeError("candidate copy integrity failed")
        verify_inherited(n,expected);lineage[n]={"parent_job":PREV.name,"inherited_rows":sum(expected.values()),"file_hashes":files}
    b.atom(ART/"candidate_lineage.json",{"timestamp":time.time(),"models":lineage,
        "inherited_candidate_rows":INHERITED_ROWS,"note":"Candidate totals include preceding shard rows; never add the two totals"})
    levels=formal_levels()
    if sum(v["n"] for l in levels.values() for v in l.values())!=prev["formal_rows"]:raise RuntimeError("formal count mismatch")
    b.atom(ART/"resume_audit.json",{"timestamp":time.time(),"existing_rows":prev["formal_rows"],"identity":identity,
        "previous_shard":PREV.name,"inherited_candidate_rows":INHERITED_ROWS,"formal_ledger_read_only":True,
        "priority_policy":POLICY,"deferred_detection":DEFERRED})
    return prev,levels
def main():
    if not PY.is_file():raise RuntimeError("benchmark Python missing")
    with (STORE/"adaptive_scheduler.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prev,levels=initialize();deadline=time.time()+47.5*3600
        states=prev["states"]
        for n in DEFERRED:
            if states[n]["state"]!="completed_base":states[n]=dict(states[n],state="held_detection",reason="user requested detection last")
        env=os.environ.copy()
        env.update(OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",TOKENIZERS_PARALLELISM="false",
            HF_HUB_ETAG_TIMEOUT="90",HF_HUB_DOWNLOAD_TIMEOUT="480",HF_HUB_DISABLE_XET="1",
            HF_DATASETS_CACHE=str(b.HF_OLD/"datasets"),NICE_DEADLINE=str(deadline))
        # Use only isolated/user-supplied dependency locations; never modify shared venv.
        fix=JOB.parent.parent/"state/et-repair-v03"
        userdeps=fix/"tokenizer-deps"
        repair_deps=[w.REPAIR/"repair-deps-protobuf-7.36.1",w.REPAIR/"repair-deps"]
        legacy_deps=[JOB.parent/("nice-error-tolerance-plan-b-20261215-v12-adaptive-shard13")/"tokenizer-deps",
            JOB.parent/"nice-error-tolerance-plan-b-20261215-v12-adaptive-shard12/tokenizer-deps",
            JOB.parent/"nice-error-tolerance-plan-b-20261214-v12-adaptive-shard11/tokenizer-deps",userdeps]
        env["VOC_ROOT"]="/mnt/data/share/datasets/et-repair-voc2012"
        base_path=os.pathsep.join([str(STORE/"python-deps"),env.get("PYTHONPATH","")])
        env["PYTHONPATH"]=base_path
        # Shard12 Mistral/OLMo both failed in Triton cache mkdir during the clean
        # forward. Create new writable per-job/per-model caches before execution.
        cache_root=JOB/"runtime-cache";cache_root.mkdir(exist_ok=True)
        cache_dirs={}
        for name in w.NAMES:
            root=cache_root/name
            mapping={k:str(root/leaf) for k,leaf in (
                ("TRITON_CACHE_DIR","triton"),("TRITON_DUMP_DIR","triton-dump"),
                ("TRITON_OVERRIDE_DIR","triton-override"),("TORCHINDUCTOR_CACHE_DIR","inductor"),
                ("CUDA_CACHE_PATH","cuda"),("XDG_CACHE_HOME","xdg"))}
            for p in mapping.values():
                q=Path(p);q.mkdir(parents=True,exist_ok=True)
                test=q/".write-test";test.write_text("ok");test.unlink()
            cache_dirs[name]=mapping
        b.atom(ART/"runtime_cache_preflight.json",{"timestamp":time.time(),"writable":True,
            "scope":"per job/model; no change to numerical precision, kernels, or shared model caches",
            "models":cache_dirs})
        # Dependency repair is itself an independent CPU prep task; resolve matching generated protobuf/runtime.
        deps_code="""import sentencepiece,google.protobuf,transformers,tokenizers
from sentencepiece import sentencepiece_model_pb2
assert sentencepiece.__version__=="0.2.3" and google.protobuf.__version__=="7.36.1"
assert transformers.__version__=="4.57.3" and tokenizers.__version__=="0.22.2"
print('REPAIR_DEPS_OK',sentencepiece.__version__,google.protobuf.__version__,transformers.__version__,tokenizers.__version__,flush=True)
"""
        dep_script=JOB/"tokenizer_preflight.py";dep_script.write_text(deps_code)
        # Explicit zero-row retry allowlist; only previous transient preparation failures may retry.
        # Only tasks not reached by the preceding budget may prepare afresh.
        scheduled=[n for n in RESUME if n not in INHERITED and PREVIOUS_STATUS["tasks"][n]["state"] in ("not_run_budget","interrupted_prepare") and sum(prev["rows"][n].values())==0]
        resumable=[n for n in RESUME if n in INHERITED and any(count(n,a)<b.TRIALS for a in BASE)]
        w.NEW=tuple(dict.fromkeys(resumable+scheduled+list(EXTEND)))
        tasks={n:{"state":"ready" if n in INHERITED else "pending_prepare" if n in scheduled else "held_not_scheduled",
                   "candidate_checkpoint":PREVIOUS_STATUS["tasks"][n]["candidate_checkpoint"]} for n in w.NAMES}
        for n in KNOWN_DONE:
            tasks[n]["state"]="ready" if n in EXTEND else "completed_candidate_base"
            tasks[n]["candidate_checkpoint"]=PREVIOUS_STATUS["tasks"][n]["candidate_checkpoint"]
        for n in w.OLD:
            if n not in INHERITED and n not in scheduled:tasks[n].update(state="held_repair_last",previous_error=HISTORY.get(n,{}).get("error_type"))
        # A deterministic GPU admission error is not improved by repeating it daily.
        for n in INHERITED:
            h=HISTORY.get(n,{})
            if h.get("stage")=="compute" and h.get("state")=="blocked_compute" and h.get("error_type") not in RETRYABLE|{"OSError"} and h.get("returncode") not in (-15,-9):
                tasks[n].update(state="held_compute_review",error_type=h.get("error_type"))
        b.atom(ART/"campaign_plan.json",{"campaign_shard":SHARD,"timestamp":time.time(),"predecessor":PREV.name,
            "scheduled_preparations":scheduled,"all_stage_plans":PLANS,"budget_hours":47.5,"detectors_held":DEFERRED,
            "formal_ledger_read_only":True,"repair_dependency_paths":[str(p) for p in repair_deps],
            "voc_root":env["VOC_ROOT"],"new_protocols":{"resume":"only ready incomplete candidates or prior budget-unreached preparations","extension":"DeBERTa-v3-Large then ALBERT, 60-100% at 1000 trials per level","diagnostic":"RepViT and EfficientFormer V2 paired FP32; separate results","retry":"bounded; no gated or deterministic retries"}})
        # This shard intentionally does not invent task adapters for the pending registry.
        pending=[{"model":n,**r} for n,r in b.REG.items() if r["adapter"]=="pending" and n not in DEFERRED]
        b.atom(ART/"pending_adapter_inventory.json",{"timestamp":time.time(),"non_detection_pending":pending,"deferred_detection":DEFERRED,
            "note":"Only allowlisted transient failures retried; deterministic failures, unresolved adapters and detectors held."})
        worker=Path(__file__).with_name("nice_plan_b_readyfirst_shard19_worker_v01.py")
        retry_worker=Path(__file__).with_name("nice_plan_b_shard20_retry_worker_v01.py")
        supplement=Path(__file__).with_name("nice_plan_b_shard21_supplement_worker_v01.py")
        def worker_for(n):return supplement if n in EXTEND+DIAGS else worker if n=="bart" else retry_worker
        # Compile pinned source and exercise canonical JSON identity before any child runs.
        for p in (Path(__file__),worker,retry_worker,supplement,Path(w.extra.__file__)):compile(p.read_bytes(),str(p),"exec")
        for f in (worker,retry_worker,supplement):subprocess.run([str(PY),str(f),"--self-test"],env=env,check=True,timeout=90)
        prep_tries=collections.Counter()
        preps={};gpus={};tried=set();diagnostic={n:{"state":"pending"} for n in DIAGS};dep={"state":"pending"};prep_queue=collections.deque(scheduled)
        def environment(n,mode,cap):
            e=env.copy();r=b.REG[n];e.update(cache_dirs[n])
            hf=b.HF_BIG if r["adapter"] in ("vision","llm") or n=="mamba2" or n in w.NEW_LLM else b.HF_OLD
            e.update(HF_HOME=str(hf),HF_HUB_CACHE=str(hf/"hub"),
                TORCH_HOME=str(w.REPAIR/"repair-store/torch" if n in ("repvit","convnextv2huge") else STORE/"torch"),
                NICE_DEADLINE=str(min(deadline-45,time.time()+cap)))
            if n=="mistral7b" and n in INHERITED:
                # Preserve successful Shard13 runtime exactly for existing Mistral trials.
                e["PYTHONPATH"]=os.pathsep.join([*(str(p) for p in legacy_deps),base_path])
            elif n in w.SST or n=="albert" or n in w.NEW_LLM or n.startswith(("gemma","llama")):
                e["PYTHONPATH"]=os.pathsep.join([*(str(p) for p in repair_deps),base_path])
            if mode=="prepare":
                e["CUDA_VISIBLE_DEVICES"]="";e["OMP_NUM_THREADS"]="2";e["MKL_NUM_THREADS"]="2"
                for k in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","HF_DATASETS_OFFLINE"):e.pop(k,None)
            else:e.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_DATASETS_OFFLINE="1")
            return e
        # Never install or mutate the shared benchmark environment.
        def dep_launch():
            e=dict(env,CUDA_VISIBLE_DEVICES="",PYTHONPATH=os.pathsep.join([*(str(p) for p in repair_deps),base_path]))
            if not all(p.is_dir() for p in repair_deps):
                dep.update(state="failed",reason="verified repair dependency directory missing");return
            proc=subprocess.Popen([str(PY),str(dep_script)],env=e,start_new_session=True)
            dep.update(state="running",proc=proc,started=time.time(),cap=120)
        def prep_start(n):
            cap=min(3600 if n in w.SST else 7200,max(1,deadline-time.time()-90))
            prep_tries[n]+=1
            p=subprocess.Popen([str(PY),"-u",str(worker_for(n)),"prepare",n],env=environment(n,"prepare",cap),start_new_session=True)
            preps[n]={"proc":p,"started":time.time(),"cap":cap};tasks[n].update(state="preparing")
            print("READYFIRST_PREP",n,flush=True)
        def gpu_start(i,n,a,mode="compute"):
            if not ((mode=="compute" and n in w.NEW) or (mode=="fp32" and n in DIAGS)):raise RuntimeError("non-allowlisted GPU assignment prohibited")
            cap=12*3600
            if mode=="fp32":cap=3600
            if n in w.extra.AUDIO:cap=7*3600
            cap=min(cap,max(1,deadline-time.time()-90))
            args=[str(PY),"-u",str(worker_for(n)),mode,n,str(i)]+([str(a)] if mode=="compute" else [])
            p=subprocess.Popen(args,env=environment(n,mode,cap),start_new_session=True)
            gpus[i]={"proc":p,"model":n,"sigma":a,"mode":mode,"started":time.time(),"cap":cap}
            if mode=="compute":tried.add((n,a));tasks[n].update(state="running",gpu=i,sigma=a)
            else:diagnostic[n].update(state="running",gpu=i,model=n)
            print("READYFIRST_ASSIGN",i,mode,n,a,flush=True)
        def snapshot(final=False):
            totals={};candidate_levels={}
            for n in w.NAMES:
                p=CANDIDATE/"models"/n; totals[n]={str(a):count(n,a) for a in LEVELS}
                sm=(read_or(p/"summary.json",{}) or {}).get("levels",{})
                candidate_levels[n]={str(a):{"n":totals[n][str(a)],"complete":totals[n][str(a)]==b.TRIALS,
                    "summary_n":sm.get(str(a),{}).get("n",0),
                    "minimum_retention":sm.get(str(a),{}).get("normalized_minimum")} for a in LEVELS}
                tasks[n]["candidate_rows"]=sum(totals[n].values())
                err=read_or(ART/(n+"_compute_error.json")) or read_or(ART/(n+"_prepare_error.json"))
                if err:tasks[n]["error_type"]=err.get("error_type")
            total=sum(sum(l.values()) for l in totals.values())
            gpu={str(i):{"model":v["model"],"sigma":v["sigma"],"task_kind":v["mode"],
                 "rows":count(v["model"],v["sigma"]) if v["sigma"] else 0,"started":v["started"]} for i,v in gpus.items()}
            report={"timestamp":time.time(),"campaign_shard":SHARD,"phase":"finished" if final else "non_detection",
                "attempt_history":HISTORY,"scheduled_preparations":scheduled,
                "priority_policy":POLICY,"tasks":tasks,"gpu":gpu,"candidate_levels":candidate_levels,
                "candidate_rows":total,"inherited_candidate_rows":INHERITED_ROWS,"new_candidate_rows":total-INHERITED_ROWS,
                "formal_rows_added":0,"formal_rows_preserved":prev["formal_rows"],
                "nms_paired_trials":0,"deferred_detection":DEFERRED,"fp32_diagnostic":diagnostic,
                "dependency":{k:v for k,v in dep.items() if k!="proc"},
                "non_detection_pending_adapter":len(pending),
                "candidate_base_complete":sum(all(l[str(a)]==b.TRIALS for a in BASE) for l in totals.values()),
                "note":"Candidate continuation totals include all preceding records; no automatic formal promotion"}
            b.atom(ART/STATUS,report)
            b.atom(ART/"scheduler_status.json",{"timestamp":report["timestamp"],"deadline":deadline,
               "priority_policy":POLICY,"states":states,"levels":levels,"formal_rows_published":prev["formal_rows"],
               "gpu":gpu,"validation":report,"formal_ledger_read_only":True})
            return report
        def interrupt(sig,frame):raise KeyboardInterrupt()
        signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
        last=0
        try:
            dep_launch()
            while time.time()<deadline-90:
                now=time.time()
                if dep["state"]=="running":
                    p=dep["proc"]
                    if p.poll() is None and now-dep["started"]>dep["cap"]:stop(p)
                    if p.poll() is not None:
                        dep.update(state="ready" if p.returncode==0 else "failed",returncode=p.returncode)
                for n,v in list(preps.items()):
                    p=v["proc"]
                    timed=p.poll() is None and now-v["started"]>v["cap"]
                    if timed:stop(p)
                    if p.poll() is not None:
                        ok=p.returncode==0 and (CANDIDATE/"models"/n/"candidate_identity.json").is_file()
                        screened=n in w.SCREEN_ONLY and p.returncode==0 and (ART/(n+"_ssm_preflight.json")).is_file()
                        tasks[n].update(state="policy_review" if screened else "ready" if ok else "blocked_prepare",returncode=p.returncode)
                        err=read_or(ART/(n+"_prepare_error.json"),{}) or {}
                        etype="TimeoutError" if timed else err.get("error_type")
                        HISTORY[n]={"stage":"prepare","state":tasks[n]["state"],"error_type":etype,"shard":SHARD,"returncode":p.returncode,"attempts":prep_tries[n]}
                        if not ok and etype in RETRYABLE and prep_tries[n]<2 and deadline-time.time()>3600:
                            ef=ART/(n+"_prepare_error.json")
                            if ef.exists():ef.rename(ART/(n+"_prepare_error_attempt%d.json"%prep_tries[n]))
                            tasks[n].update(state="pending_prepare",previous_error=etype)
                            tasks[n].pop("error_type",None)
                            prep_queue.append(n)
                        elif ok:tasks[n].pop("error_type",None)
                        del preps[n]
                for i,v in list(gpus.items()):
                    p=v["proc"];n=v["model"];a=v["sigma"]
                    timed=p.poll() is None and now-v["started"]>=v["cap"]
                    if timed:stop(p)
                    if p.poll() is not None:
                        if v["mode"]=="fp32":
                            diagnostic[n].update(state="finished" if p.returncode==0 else "failed",returncode=p.returncode,
                                report=read_or(ART/(n+"_fp32_diagnostic.json")))
                        else:
                            ok=p.returncode==0 and count(n,a)==b.TRIALS
                            tasks[n].update(state="ready" if ok else "budget_or_compute_blocked",returncode=p.returncode)
                            err=read_or(ART/(n+"_compute_error.json"),{}) or {}
                            HISTORY[n]={"stage":"compute","state":"ready" if ok else "blocked_compute","error_type":"TimeoutError" if timed else err.get("error_type"),"shard":SHARD,"returncode":p.returncode,"sigma":a}
                            export(n)
                        del gpus[i]
                # One CPU/download lane (avoid concurrent large network downloads).
                if not preps and prep_queue:
                    for n in tuple(prep_queue):
                        if n in w.SST and dep["state"]=="running":continue
                        prep_queue.remove(n)
                        if n in w.SST and dep["state"]!="ready":
                            tasks[n]["state"]="blocked_dependency";HISTORY[n]={"state":"blocked_dependency","shard":SHARD};continue
                        prep_start(n);break
                # 10% coverage first; continue higher levels on idle GPUs only.
                for i in (0,1):
                    if i in gpus:continue
                    busy={v["model"] for v in gpus.values()}
                    choices=[]
                    for n in w.NEW:
                        if tasks[n]["state"]!="ready" or n in busy:continue
                        if n in w.SST and dep["state"]!="ready":
                            if dep["state"]=="failed":tasks[n]["state"]="blocked_dependency"
                            continue
                        for a in (LEVELS if n in EXTEND else BASE):
                            if count(n,a)<b.TRIALS:
                                if (n,a) not in tried:choices.append((a, (0 if n=="debertal" else 1 if n=="albert" else 2+w.NAMES.index(n)),n))
                                break
                        else:tasks[n]["state"]="completed_candidate_base"
                    if choices:
                        a,_,n=min(choices);gpu_start(i,n,a)
                    else:
                        for n in DIAGS:
                            if diagnostic[n]["state"]=="pending" and n not in busy:
                                gpu_start(i,n,0,"fp32");break

                if now-last>=30:snapshot();last=now
                if not preps and not prep_queue and not gpus and dep["state"]!="running":break
                time.sleep(3)
        finally:
            if dep.get("state")=="running":stop(dep["proc"]);dep["state"]="interrupted"
            for n,v in preps.items():stop(v["proc"]);tasks[n]["state"]="interrupted_prepare"
            for i,v in gpus.items():
                stop(v["proc"]);n=v["model"]
                if v["mode"]=="compute":
                    tasks[n]["state"]="interrupted_or_budget";HISTORY[n]={"stage":"compute","state":"interrupted_or_budget","error_type":"TimeoutError","shard":SHARD};export(n)
                else:diagnostic[n]["state"]="interrupted"
            preps.clear();gpus.clear()
            for n in prep_queue:
                tasks[n]["state"]="not_run_budget";HISTORY[n]={"state":"not_run_budget","shard":SHARD}
            for n in w.NAMES:
                if all(count(n,a)==b.TRIALS for a in BASE):
                    if n in EXTEND:tasks[n]["extension_complete"]=all(count(n,a)==b.TRIALS for a in LEVELS)
                    if tasks[n]["state"] not in ("budget_or_compute_blocked","interrupted_or_budget"):tasks[n]["state"]="completed_candidate_base"
                if (CANDIDATE/"models"/n).exists():
                    reconcile_candidate(n)
                    export(n)
            if formal_levels()!=levels:raise RuntimeError("formal ledger summary changed")
            report=snapshot(True)
            b.atom(ART/"shard_completion.json",{"timestamp":time.time(),"formal_rows":prev["formal_rows"],
                "complete_base_models":prev["complete_base_models"],"states":states,"rows":prev["rows"],
                "continuation_store":str(STORE),"candidate_rows":report["candidate_rows"],
                "inherited_candidate_rows":INHERITED_ROWS,"new_candidate_rows":report["new_candidate_rows"],
                "candidate_base_complete":report["candidate_base_complete"],"formal_rows_added":0,
                "nms_paired_trials":0,"deferred_detection":DEFERRED,"note":"Non-detection candidate-only continuation; read lineage before combining archives"})
            b.atom(ART/"campaign_audit.json",{"timestamp":time.time(),"campaign_shard":SHARD,"audit":"PASS","formal_rows":prev["formal_rows"],
                "candidate_rows":report["candidate_rows"],"new_candidate_rows":report["new_candidate_rows"],
                "candidate_base_complete":report["candidate_base_complete"],"candidate_levels":report["candidate_levels"],
                "attempt_history":HISTORY,"formal_promotion":"none","detectors_held":DEFERRED,
                "scientific_scope":"Audited candidate continuation, high-sigma extensions, independent FP32 diagnostics; no formal promotion or detection."})
            print("SUPPLEMENT_SHARD_END",SHARD,flush=True)
if __name__=="__main__":
    try:main()
    except Exception as e:
        b.atom(ART/("shard%d_error.json"%SHARD),{"error_type":type(e).__name__,"error":str(e)[:1000],"timestamp":time.time()})
        raise
