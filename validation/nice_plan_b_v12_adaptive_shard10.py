#!/usr/bin/env python3
"""Shard10: prioritized admission and NMS validation with separate ledgers."""
import os,sys,time,json,signal,fcntl,subprocess,shutil,traceback,collections
from pathlib import Path
import nice_plan_b_v12 as b
JOB=b.JOB; ART=b.ART; STORE=b.STORE
PREV=JOB.parent/"nice-error-tolerance-plan-b-20261212-v12-adaptive-shard09-v3"
REPAIR=JOB.parent/"nice-error-tolerance-plan-b-20261212-repair-shard01"
PILOT=JOB.parent/"nice-error-tolerance-plan-b-20261212-repair-shard02-detection-pilot"
PY=JOB.parent/"nice-weight-variation-plan-a-20261201-v11"/"nice-venv/bin/python"
BASE=(10,20,30,40,50)
POLICY="shard10-nms-heldout-repair-admission-v1"
CANDIDATES=("repvit","convnextv2huge")
DETECTORS=("yolov8","yolo11","yolo11x")
# P0: paired NMS held-out screen and isolated repaired-checkpoint admission.
# Task timeouts are resource bounds, not evidence of model failure.
TASKS=[("nms","yolov8",5*3600),("candidate","repvit",4*3600),
       ("candidate","convnextv2huge",6*3600),("nms","yolo11",5*3600),
       ("nms","yolo11x",6*3600)]
def read_or(p,default=None):
    try:return b.read(p)
    except (OSError,ValueError):return default
def check_identity():
    identity=b.read(STORE/"identity.json")
    exact={"spec_hash":b.digest(b.SPEC),"registry_hash":b.digest(b.REG),
           "engine_sha256":b.sha(Path(b.__file__)),
           "registry_source_sha256":b.sha(Path(b.__file__).with_name("nice_plan_b_v11_registry.py"))}
    if identity!=exact:raise RuntimeError("B1.2 identity mismatch")
    return identity
def assert_previous():
    ex=b.read(PREV/"worker-exit.json");complete=b.read(PREV/"artifacts/shard_completion.json")
    if ex.get("job_id")!=PREV.name or ex.get("returncode")!=0 or ex.get("stopped") or ex.get("timed_out"):
        raise RuntimeError("shard09 did not finish normally")
    if complete.get("continuation_store")!=str(STORE):raise RuntimeError("previous store mismatch")
    manifest=b.read(REPAIR/"artifacts/repair_manifest.json")
    if manifest.get("phase")!="finished" or b.read(REPAIR/"worker-exit.json").get("returncode")!=0:
        raise RuntimeError("repair staging incomplete")
    if b.read(PILOT/"worker-exit.json").get("job_id")!=PILOT.name:raise RuntimeError("pilot not exited")
    for n in CANDIDATES:
        if manifest["states"][n]!="cpu_preflight_pass":raise RuntimeError("candidate not preflighted: "+n)
    # Ensure no previous worker, including pilot subprocesses, still holds GPU work.
    prefixes=tuple(os.fsencode(str(j/"src")+"/") for j in (PREV,REPAIR,PILOT))
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():continue
        try:argv=(proc/"cmdline").read_bytes().split(b"\0")
        except OSError:continue
        if any(x.startswith(prefixes) and x.endswith(b".py") for x in argv):
            raise RuntimeError("previous job process is still alive: "+proc.name)
    return complete,manifest
def inherited_levels():
    out={}
    for n in b.REG:
        d=read_or(STORE/"models"/n/"summary.json",{}) or {}
        out[n]={a:{"n":v["n"],"complete":v["complete"],
                   "minimum_retention":v["normalized_minimum"]} for a,v in d.get("levels",{}).items()}
    return out
def count_candidate(n):
    p=JOB/"candidate-store"/"models"/n
    return sum(sum(1 for line in f.open() if line.strip()) for f in p.glob("s010_b*.jsonl"))
def journal_count(n):
    p=ART/(n+"_pilot.jsonl")
    if not p.is_file():return 0
    seen=set()
    for line in p.read_text().splitlines():
        try:r=json.loads(line);seen.add((r["sigma"],r["trial"]))
        except (ValueError,KeyError,TypeError):continue
    return len(seen)
def cpu_review(manifest):
    # Produce an exact local registry and mask review, not a silent policy change.
    reports={}
    for n in ("swinv2base","detr","nfnet","efficientformerv2"):
        r=read_or(REPAIR/"artifacts"/(n+"_repair.json"),{}) or {}
        audit=read_or(REPAIR/"artifacts"/(n+"_parameter_audit.json"))
        tags=read_or(REPAIR/"artifacts"/(n+"_timm_candidates.json"))
        reports[n]={"stage":manifest["states"][n],"original_checkpoint":b.REG[n]["checkpoint"],
                   "audit":audit,"available_tags":tags,"promoted":False}
    reports["swinv2base"]["proposed_policy"]="choose exact installed 1000-class ImageNet fine-tuned checkpoint; record resolution and class mapping before CPU/GPU preflight"
    reports["detr"]["proposed_policy"]="exclude FrozenBatchNorm buffers from learnable-weight/bias scope only after model-specific audit; baseline and COCO mapping required"
    reports["nfnet"]["proposed_policy"]="audit scaled weight-standardization gain as multiplicative weight scale, require explicit separate mask policy"
    reports["efficientformerv2"]["proposed_policy"]="audit relative attention bias as auxiliary positional parameter versus compute bias, require explicit separate mask policy"
    b.atom(ART/"repair_policy_review.json",{"timestamp":time.time(),"models":reports,"policy_changed":False})
    pending=[{"model":n,**r} for n,r in b.REG.items() if r["adapter"]=="pending"]
    # Prioritize same dataset/task families first; no unverified adapter or random head.
    priority={"ImageNet-1K val":0,"GLUE SST-2 validation":0,"COCO val2017":1,"wikitext":1}
    pending.sort(key=lambda r:(priority.get(r["cohort"],2),r["cohort"],r["model"]))
    b.atom(ART/"pending_adapter_inventory.json",{"timestamp":time.time(),"count":len(pending),
        "cohorts":dict(collections.Counter(r["cohort"] for r in pending)),"ordered":pending,
        "note":"adapter design backlog only; no pending adapter is promoted or implemented by inventory"})
def eligible_extensions():
    out=[]
    for n,r in b.REG.items():
        if r["adapter"]=="pending":continue
        d=read_or(STORE/"models"/n/"summary.json",{}) or {}
        l=d.get("levels",{});x=l.get("50",{})
        if all(l.get(str(a),{}).get("complete") is True for a in BASE) and x.get("n")==b.TRIALS and (x.get("normalized_minimum",0)>=.8 or x.get("p01",0)>=.9):
            remain=[a for a in (60,70,80,90,100) if not l.get(str(a),{}).get("complete")]
            if remain:out.append({"model":n,"next_level":remain[0],"remaining_levels":remain,
                "minimum_retention_50":x["normalized_minimum"],"p01_50":x["p01"],"adapter":r["adapter"]})
    b.atom(ART/"extension_eligibility.json",{"timestamp":time.time(),"eligible":out,
        "rule":"R_min(50%) >= 0.80 or p01(50%) >= 0.90; all base levels complete",
        "note":"review only; no original-ledger extension written in validation shard"})
    return out
def stop(proc):
    if proc.poll() is not None:return
    try:os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        proc.wait()
def export_candidate(n):
    p=JOB/"candidate-store"/"models"/n
    if not p.is_dir():return
    for f in sorted(p.glob("s010_b*.jsonl")):b.syncfile(f,ART/(n+"_candidate_"+f.name))
    for key in ("candidate_identity.json","ready.json","baseline.json","floor_only.json","summary.json"):
        f=p/key
        if f.is_file():b.syncfile(f,ART/(n+"_candidate_"+key))
def main():
    if not PY.is_file():raise RuntimeError("benchmark python missing")
    with (STORE/"adaptive_scheduler.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=check_identity();prev,manifest=assert_previous()
        levels=inherited_levels()
        total=sum(v["n"] for l in levels.values() for v in l.values())
        if total!=prev["formal_rows"]:raise RuntimeError("final summary vs previous ledger row count mismatch")
        # Preserve final formal states; validation has its own progress fields.
        states=prev["states"]
        base_complete=sum(all(l.get(str(a),{}).get("complete") for a in BASE) for l in levels.values())
        if base_complete!=prev["complete_base_models"]:raise RuntimeError("base completion mismatch")
        deadline=time.time()+23.5*3600
        b.atom(ART/"resume_audit.json",{"timestamp":time.time(),"existing_rows":total,"identity":identity,
              "previous_shard":PREV.name,"priority_policy":POLICY,"formal_ledger_read_only":True})
        cpu_review(manifest);ext=eligible_extensions()
        env=os.environ.copy()
        env.update(HF_HOME=str(b.HF_OLD),HF_HUB_CACHE=str(b.HF_OLD/"hub"),HF_DATASETS_CACHE=str(b.HF_OLD/"datasets"),
                   TORCH_HOME=str(STORE/"torch"),YOLO_CONFIG_DIR=str(STORE/"ultralytics"),
                   HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_DATASETS_OFFLINE="1",
                   TOKENIZERS_PARALLELISM="false",PYTHONPATH=str(STORE/"python-deps")+os.pathsep+env.get("PYTHONPATH",""),
                   NICE_DEADLINE=str(deadline))
        todo=collections.deque(TASKS);active={};results={n:{"kind":k,"state":"queued","budget_sec":cap} for k,n,cap in TASKS}
        def checkpoint(final=False):
            for n in CANDIDATES:
                results[n]["candidate_rows"]=count_candidate(n)
                results[n]["admission"]=read_or(ART/(n+"_admission.json"))
                results[n]["baseline_verified"]=(JOB/"candidate-store"/"models"/n/"baseline.json").is_file()
                results[n]["final"]=read_or(ART/(n+"_admission_final.json"))
                err=read_or(ART/(n+"_admission_error.json"))
                if err:results[n]["error_type"]=err.get("error_type")
            for n in DETECTORS:
                results[n]["paired_trials"]=journal_count(n)
                results[n]["expected_trials"]=20
                results[n]["progress"]=read_or(ART/(n+"_validation_progress.json"))
                results[n]["summary"]=read_or(ART/(n+"_pilot_summary.json"))
            gpu={str(i):{"model":v["model"],"task_kind":v["kind"],
                   "sigma":10 if v["kind"]=="candidate" else (results[v["model"]].get("progress") or {}).get("latest_sigma"),
                   "rows":results[v["model"]].get("candidate_rows",results[v["model"]].get("paired_trials",0)),
                   "started":v["started"]} for i,v in active.items()}
            report={"timestamp":time.time(),"phase":"finished" if final else "validation","priority_policy":POLICY,
               "tasks":results,"gpu":gpu,"candidate_rows":sum(results[n]["candidate_rows"] for n in CANDIDATES),
               "nms_paired_trials":sum(results[n]["paired_trials"] for n in DETECTORS),
               "formal_rows_added":0,"formal_rows_preserved":total,"extension_candidates":ext,
               "note":"Candidate and NMS validation rows are separate from original B1.2; no automatic promotion."}
            b.atom(ART/"shard10_validation_status.json",report)
            b.atom(ART/"scheduler_status.json",{"timestamp":report["timestamp"],"deadline":deadline,
               "schedule":"B1.2 validation shard; isolated protocols","priority_policy":POLICY,"states":states,
               "levels":levels,"formal_rows_published":total,"gpu":gpu,"candidates":len(b.REG),
               "validation":report,"formal_ledger_read_only":True})
        def start(i,task):
            kind,n,cap=task;remaining=deadline-time.time()-90
            if remaining<120:results[n]["state"]="not_run_budget";return
            e=dict(env,NICE_DEADLINE=str(time.time()+min(cap,remaining)))
            if kind=="candidate":
                e["TORCH_HOME"]=str(REPAIR/"repair-store"/"torch")
                script=Path(__file__).with_name("nice_plan_b_shard10_admission_v01.py")
                args=[n,str(i)]
            else:
                script=Path(__file__).with_name("nice_detection_nms_shard10_v01.py")
                args=["child",n,str(i)]
            p=subprocess.Popen([str(PY),"-u",str(script),*args],env=e,start_new_session=True)
            active[i]={"kind":kind,"model":n,"proc":p,"started":time.time(),"limit":min(cap,remaining)}
            results[n].update(state="running",gpu=i,started=time.time())
            print("SHARD10_ASSIGN",i,kind,n,flush=True)
        def interrupt(sig,frame):raise KeyboardInterrupt()
        signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
        last=0
        try:
            checkpoint()
            while (todo or active) and time.time()<deadline:
                now=time.time()
                for i,v in list(active.items()):
                    p=v["proc"];n=v["model"]
                    timed=p.poll() is None and now-v["started"]>=v["limit"]
                    if timed:stop(p)
                    if p.poll() is not None:
                        results[n].update(state="budget_exhausted" if timed else "finished" if p.returncode==0 else "failed",returncode=p.returncode,finished=time.time())
                        if v["kind"]=="candidate":export_candidate(n)
                        del active[i]
                for i in (0,1):
                    if i not in active and todo:start(i,todo.popleft())
                if now-last>=30:checkpoint();last=now
                time.sleep(3)
        finally:
            for i,v in list(active.items()):
                stop(v["proc"]);n=v["model"]
                results[n].update(state="interrupted_or_budget",returncode=v["proc"].returncode,finished=time.time())
                if v["kind"]=="candidate":export_candidate(n)
            active.clear()
            for _,n,_ in todo:results[n]["state"]="not_run_budget"
            # Reconcile immutable original summaries; do not rewrite them.
            if inherited_levels()!=levels:raise RuntimeError("original formal summaries changed during shard10")
            checkpoint(True)
            b.atom(ART/"shard_completion.json",{"timestamp":time.time(),"formal_rows":total,
                "complete_base_models":base_complete,"states":states,"rows":prev["rows"],
                "continuation_store":str(STORE),"schedule":"B1.2 validation shard",
                "candidate_rows":sum(count_candidate(n) for n in CANDIDATES),
                "nms_paired_trials":sum(journal_count(n) for n in DETECTORS),
                "formal_rows_added":0,"note":"Validation-only; see shard10_validation_status.json for separate results"})
            print("SHARD10_END",flush=True)
if __name__=="__main__":
    try:main()
    except Exception as exc:
        b.atom(ART/"shard10_error.json",{"error_type":type(exc).__name__,"error":repr(exc),"traceback":traceback.format_exc(),"timestamp":time.time()})
        raise
