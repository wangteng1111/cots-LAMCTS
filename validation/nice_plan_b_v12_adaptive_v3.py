#!/usr/bin/env python3
"""Adaptive scheduler only; immutable V1.2 perturbation engine and store identity."""
from nice_plan_b_v12 import *
import nice_plan_b_v12 as original
import fcntl
ENGINE=str(Path(original.__file__).resolve())
OLD_JOB="nice-error-tolerance-plan-b-20261203-v12-shard01"
BASE=(10,20,30,40,50)
EXT=(60,70,80,90,100)
PREVIOUS_SHARD="nice-error-tolerance-plan-b-20261211-v12-adaptive-shard08"
PRIORITY_MODELS=("distilbert","roberta","gmlp")
PRIORITY_POLICY="coverage-high-et-work-conserving-v3"
REPAIR_JOB="nice-error-tolerance-plan-b-20261212-repair-shard01"
# Explicitly held until paired pilot review; never auto-promote changed NMS semantics.
from nice_detection_nms_guard_v01 import verify_approval
NMS_GUARD=str(Path(__file__).with_name("nice_detection_nms_guard_v01.py"))
KNOWN_COMPUTE_FAILURES=frozenset(("mistral7b","swinv2base"))
# Conservative scheduling-only definition: detection families are deferred, never removed.
DEFERRED_MODELS=frozenset(("yolov5s","yolov7","yolov8","yolov9c","yolov10","yolo11","yolo11x","yolo26s","detr","rtdetr","rtdetrv2","dfine"))
def is_deferred(n):
    return n in DEFERRED_MODELS or REG.get(n,{}).get("adapter") in ("legacy_yolo","legacy_detr")
def priority_group(n,high_et_carryover,progress):
    if is_deferred(n):return 5
    if n in high_et_carryover:return 0
    if n in PRIORITY_MODELS:return 1+PRIORITY_MODELS.index(n)
    return 4
def high_et_resume(done):
    completed=[done.get(str(a),{}) for a in BASE if done.get(str(a),{}).get("n")==TRIALS and done.get(str(a),{}).get("complete") is True]
    return bool(completed) and done.get("10",{}).get("normalized_minimum",0)>=.90 and completed[-1].get("normalized_minimum",0)>=.80
def dispatch_key(n,high_et_carryover,progress,affinity_match,order_index,level):
    tier=5 if is_deferred(n) else 0 if level==10 else 1 if n in high_et_carryover else 2 if n in PRIORITY_MODELS else 3
    return (0,tier,0 if affinity_match else 1,0 if progress else 1,order_index,level,n)
def select_choices(choices,pending_base,pending_nondeferred_base):
    # Work-conserving: prefer any dispatchable base task, not a globally pending task.
    # Detection is lower priority, but a busy model cannot block an otherwise free GPU.
    base=[x for x in choices if x[0]==0]
    return base if base else choices
def eligible(x):
    return x.get("n")==TRIALS and x.get("complete") is True and (x["normalized_minimum"]>=.8 or x["p01"]>=.9)
def gpu_telemetry():
    out={"timestamp":time.time(),"gpu":[],"source":None,"errors":[]}
    for name in ("nvidia-smi",):
        binary=shutil.which(name)
        if not binary:
            out["errors"].append(name+": not found in PATH");continue
        try:
            r=subprocess.run([binary,"--query-gpu=name,memory.total,memory.free,utilization.gpu,temperature.gpu","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=5)
            if r.returncode:
                out["errors"].append(name+": "+r.stderr[-500:]);continue
            rows=[]
            for line in r.stdout.splitlines():
                p=[v.strip() for v in line.split(",")]
                if len(p)!=5:continue
                try:
                    total,free=float(p[1]),float(p[2])
                    if not 0<=free<=total or total<=0:continue
                except ValueError:continue
                rows.append(dict(index=len(rows),name=p[0],memory_total_mb=p[1],memory_free_mb=p[2],utilization_pct=p[3],temperature_c=p[4],source=name))
            if rows:
                out.update(gpu=rows,source=name);break
        except (OSError,subprocess.TimeoutExpired) as e:out["errors"].append(repr(e))
    return out
def assert_old_stopped():
    prefix=str(JOB.parent/OLD_JOB/"src")+"/"
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():continue
        try:args=(p/"cmdline").read_bytes().split(b"\0")
        except OSError:continue
        if any(a.decode(errors="replace").startswith(prefix) and a.decode(errors="replace").endswith(".py") for a in args):
            raise RuntimeError("original shard still has live Python worker: "+p.name)
def audit_existing():
    for n in REG:
        p=md(n);bf=p/"baseline.json"
        for a in LEVELS:
            rows=all_rows(n,a)
            if not rows:continue
            if not bf.exists():raise RuntimeError("raw rows without baseline "+n)
            b=read(bf);ids=set()
            for x in rows:
                k=x["trial_id"]
                if k in ids or not 0<=k<TRIALS or x["experiment"]!="B1.2" or x["model"]!=n or x["sigma_pct"]!=a or x["seed_weight"]!=seed(n,a,k,"w") or x["seed_bias"]!=seed(n,a,k,"b") or x["mask_sha256"]!=b["mask_sha256"] or x["manifest_sha256"]!=b["manifest_sha256"] or x["model_state_sha256"]!=b["model_state_sha256"] or x["baseline_score"]!=b["subset"]:
                    raise RuntimeError("prior row provenance mismatch "+n+" "+str(a)+" "+str(k))
                ids.add(k)
            summarize(n,a,b["subset"])
    atom(ART/"gpu_status.json",gpu_telemetry())
def main():
    repair=JOB.parent/REPAIR_JOB
    report=read(repair/"artifacts"/"repair_manifest.json")
    if report.get("phase")!="finished" or read(repair/"worker-exit.json").get("returncode")!=0:
        raise RuntimeError("repair staging must finish before continuation")
    # Repaired checkpoint/mask variants remain staged until a separate provenance gate.
    approvals=read(Path(__file__).with_name("nice_detection_approval_v01.json")).get("models",{})
    approved_modes={}
    for n,v in approvals.items():
        if n not in ("yolov8","yolo11","yolo11x"):raise RuntimeError("unapproved detection adapter: "+n)
        verify_approval(n,v["mode"]);approved_modes[n]=v["mode"]
    os.environ["NICE_DEADLINE"]=str(time.time()+23.5*3600)
    os.environ.update({"HF_HOME":str(HF_OLD),"HF_DATASETS_CACHE":str(HF_OLD/"datasets"),"TORCH_HOME":str(TH),"YOLO_CONFIG_DIR":str(STORE/"ultralytics"),"TOKENIZERS_PARALLELISM":"false","HF_HUB_ETAG_TIMEOUT":"60","HF_HUB_DOWNLOAD_TIMEOUT":"120","TRITON_CACHE_DIR":str(STORE/"triton"),"TORCHINDUCTOR_CACHE_DIR":str(STORE/"inductor")})
    # Reuse prior torch cache files without modifying original data or model files.
    for j in [PREV,*JOB.parent.glob("nice-weight-variation-plan-a*")]:
        for src in (j/"torch/hub",j/"benchmark-cache/torch/hub",j/"benchmark-cache/xdg/torch/hub"):
            if src.is_dir():
                dest=TH/"hub";dest.mkdir(exist_ok=True)
                for q in src.iterdir():
                    if q.name=="checkpoints" and q.is_dir():
                        dr=dest/q.name;dr.mkdir(exist_ok=True)
                        for f in q.iterdir():
                            if f.is_file() and not (dr/f.name).exists():shutil.copyfile(f,dr/f.name)
                    elif q.is_dir() and q.name.startswith("facebookresearch_dinov2") and not (dest/q.name).exists():shutil.copytree(q,dest/q.name)
    plan={"spec":SPEC,"registry":REG,"candidates":len(REG),"code":os.environ.get("COTS_GIT_COMMIT"),"schedule":"B1.2-adaptive","base_levels":BASE,"extension_levels":EXT,"extension_rule":"R_min(50%) >= 0.80 or p01(50%) >= 0.90","first_shard_wall_hours":23.5,"priority_policy":PRIORITY_POLICY,"priority_models":list(PRIORITY_MODELS),"deferred_models":sorted(n for n in REG if is_deferred(n)),"high_et_resume_rule":"complete 10% minimum >= .90 and highest completed base minimum >= .80","previous_shard":PREVIOUS_SHARD,"store":str(STORE)}
    emit("plan","registry",plan)
    p=STORE/"identity.json";identity={"spec_hash":digest(SPEC),"registry_hash":digest(REG),"engine_sha256":sha(ENGINE),"registry_source_sha256":sha(Path(ENGINE).with_name("nice_plan_b_v11_registry.py"))}
    if not p.exists() or read(p)!=identity:raise RuntimeError("original B1.2 identity mismatch; refuse continuation")
    audit_existing()
    py=old.setup()
    subprocess.run([str(py),"-m","py_compile",ENGINE,str(Path(ENGINE).with_name("nice_plan_b_v11_registry.py")),__file__],check=True)
    # Do not change prior shared venv; optional deps installed into B-specific target.
    deps=STORE/"python-deps";deps.mkdir(exist_ok=True)
    if (PREV/"python-deps").is_dir():shutil.copytree(PREV/"python-deps",deps,dirs_exist_ok=True)
    env=os.environ.copy();env["PYTHONPATH"]=str(deps)+os.pathsep+env.get("PYTHONPATH","")
    os.environ["PYTHONPATH"]=env["PYTHONPATH"]
    try:subprocess.run([str(py),"-c","import google.protobuf"],env=env,check=True)
    except subprocess.CalledProcessError:
        try:subprocess.run([str(py),"-m","pip","install","--target",str(deps),"protobuf>=4.25,<7"],env=env,check=True,timeout=600)
        except Exception as e:emit("setup","optional_dependency_error",{"protobuf":repr(e)})
    # Prioritize cached historical vision/LLM, then all remaining historic, then new.
    preferred=["vitlarge","qwen1p5b","vit","bert","resnet","convnext","qwen","mixer","vithuge","convnextxl","qwen3b","evagiant","qwen7b","qwen14b"]
    order=list(dict.fromkeys(preferred+[n for n,r in REG.items() if r["origin"]!="new"]+list(REG)))
    states={n:{"state":"pending_adapter" if r["adapter"]=="pending" else "ready" if (md(n)/"ready.json").exists() else "pending","attempts":0,"retry_at":0} for n,r in REG.items()}
    # Retain known preparation failures; avoid retrying identical checkpoints.
    old_status=JOB.parent/OLD_JOB/"artifacts"/"scheduler_status.json"
    if old_status.exists():
        for n,x in read(old_status).get("states",{}).items():
            if n in states and states[n]["state"]=="pending" and x.get("state")=="blocked_prepare":
                states[n]=dict(x)
    # Re-read the preceding shard locally at runtime, not its deployment-time snapshot.
    previous_status=JOB.parent/PREVIOUS_SHARD/"artifacts"/"scheduler_status.json"
    carryover=set()
    if previous_status.exists():
        prior=read(previous_status)
        carryover={x["model"] for x in prior.get("gpu",{}).values() if x.get("model") in REG}
    # Keep diagnosed failures separate from ordinary wall-clock interruptions.
    for n in KNOWN_COMPUTE_FAILURES:
        if states[n]["state"]=="ready":
            prev=prior.get("states",{}).get(n,{}) if previous_status.exists() else {}
            states[n].update(state="blocked_compute",repair_deferred=True,repair_stage=report.get("states",{}).get(n,"unknown"))
            if prev.get("state")=="blocked_compute":
                states[n].update({k:prev[k] for k in ("returncode","sigma","gpu") if k in prev})
    # Keep unreviewed detection models out of formal execution, but preserve all prior rows.
    for n in REG:
        if is_deferred(n) and n!="yolov10" and states[n]["state"]=="ready" and n not in approved_modes:
            states[n].update(state="held_detection",reason="NMS pilot review required")
    # Use freshly audited summaries, not stale remote status, for high-ET carryover classification.
    high_et_carryover=set()
    for n in carryover:
        f=md(n)/"summary.json"
        if not is_deferred(n) and f.exists():
            done=read(f)["levels"]
            if any(done.get(str(a),{}).get("n",0)<TRIALS for a in BASE) and high_et_resume(done):high_et_carryover.add(n)
    deferred_models=sorted(n for n in REG if is_deferred(n))
    order.sort(key=lambda n: (priority_group(n,high_et_carryover,count(n,10)),count(n,10)!=TRIALS,REG[n]["origin"]=="new"))
    log("B12_PRIORITY_POLICY",PRIORITY_POLICY,"carryover",sorted(carryover),"high_et_carryover",sorted(high_et_carryover),"priority",list(PRIORITY_MODELS),"deferred",deferred_models)
    atom(ART/"priority_policy.json",{"timestamp":time.time(),"policy":PRIORITY_POLICY,"previous_shard":PREVIOUS_SHARD,"previous_status_found":previous_status.exists(),"carryover_models":sorted(carryover),"high_et_carryover_models":sorted(high_et_carryover),"priority_models":list(PRIORITY_MODELS),"deferred_models":deferred_models,"order":order,"defer_until_nondeferred_base_complete":False,"detection_gate":"manual_review_required","approved_detection_modes":approved_modes,"repair_stage_only":True})
    downloads={};gpus={};failed=set();last=0;affinity={}
    audit_count=sum(count(n,a) for n in REG for a in LEVELS)
    log("B12_ADAPTIVE_RESUME",audit_count)
    atom(ART/"resume_audit.json",{"timestamp":time.time(),"existing_rows":audit_count,"identity":identity,"schedule":"B1.2-adaptive","source_job":OLD_JOB,"previous_shard":PREVIOUS_SHARD,"priority_policy":PRIORITY_POLICY})
    def launch(mode,n,gpu=None,a=None):
        en=os.environ.copy();r=REG[n]
        en["HF_HOME"]=str(HF_BIG if r["adapter"] in ("vision","llm") else HF_OLD)
        if mode=="prep":en["CUDA_VISIBLE_DEVICES"]=""
        else:en.update({"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","HF_DATASETS_OFFLINE":"1"})
        args=[str(py),"-u",ENGINE,mode,n]+([] if gpu is None else [str(gpu),str(a)])
        if mode=="compute" and is_deferred(n) and n!="yolov10":
            if n not in approved_modes:raise RuntimeError("detection pilot approval missing: "+n)
            args=[str(py),"-u",NMS_GUARD,n,str(gpu),str(a),approved_modes[n]]
        return subprocess.Popen(args,env=en,start_new_session=True)
    def onstop(sig,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,onstop);signal.signal(signal.SIGINT,onstop)
    try:
        while time.time()<old.deadline():
            now=time.time()
            for i,x in list(downloads.items()):
                n,p=x["model"],x["proc"]
                # Bound each prep slot to 90 min; allow slow but advancing cached downloads.
                if p.poll() is None and now-x["started"]>5400:stop(p)
                if p.poll() is not None:
                    if p.returncode==0 and (md(n)/"ready.json").exists():
                        states[n]["state"]="held_detection" if is_deferred(n) and n!="yolov10" and n not in approved_modes else "ready"
                    else:
                        k=states[n]["attempts"];states[n].update(state="retry_wait" if k<3 else "blocked_prepare",retry_at=now+(30 if k==1 else 120),returncode=p.returncode)
                    del downloads[i]
            for i,x in list(gpus.items()):
                n,p,a=x["model"],x["proc"],x["sigma"]
                if p.poll() is not None:
                    if p.returncode!=0 or count(n,a)!=TRIALS:
                        failed.add(n);states[n].update(state="blocked_compute",returncode=p.returncode,sigma=a)
                    else:states[n]["state"]="ready"
                    del gpus[i]
            # Separate CPU/download and GPU queues. A model may run on only one GPU.
            for i in (0,1):
                if i in downloads:continue
                choices=[n for n in order if states[n]["state"] in ("pending","retry_wait") and states[n]["retry_at"]<=now]
                if not choices:continue
                if i==1:
                    # Preserve priority tier when applying legacy preparation preference.
                    best=priority_group(choices[0],high_et_carryover,count(choices[0],10))
                    legacy=[n for n in choices if priority_group(n,high_et_carryover,count(n,10))==best and REG[n]["adapter"].startswith("legacy")]
                    if legacy:choices=legacy
                n=choices[0];states[n].update(state="preparing",attempts=states[n]["attempts"]+1)
                downloads[i]={"model":n,"proc":launch("prep",n),"started":now};log("B_PREP_ASSIGN",i,n)
            for i in (0,1):
                if i in gpus:continue
                choices=[]
                pending_base=False
                pending_nondeferred_base=False
                for n in order:
                    st=states[n]["state"]
                    if st in ("pending_adapter","blocked_prepare","blocked_compute","held_detection") or n in failed:continue
                    f=md(n)/"summary.json";done=read(f)["levels"] if f.exists() else {}
                    base_next=next((a for a in BASE if done.get(str(a),{}).get("n",0)<TRIALS),None)
                    if base_next is not None:
                        pending_base=True
                        if not is_deferred(n):pending_nondeferred_base=True
                        if st=="ready":
                            progress=sum(done.get(str(a),{}).get("n",0) for a in BASE)
                            dynamic_high=set(high_et_carryover)
                            if high_et_resume(done):dynamic_high.add(n)
                            choices.append(dispatch_key(n,dynamic_high,progress,affinity.get(i)==n,order.index(n),base_next))
                        continue
                    x=done["50"];qualifies=eligible(x)
                    states[n]["extension_eligible"]=qualifies
                    if not qualifies:
                        if st=="ready":states[n]["state"]="completed_base"
                        continue
                    a=next((a for a in EXT if done.get(str(a),{}).get("n",0)<TRIALS),None)
                    if a is None:
                        if st=="ready":states[n]["state"]="completed"
                    elif st=="ready":
                        choices.append((1,priority_group(n,high_et_carryover,1),0 if affinity.get(i)==n else 1,0,order.index(n),a,n))
                choices=select_choices(choices,pending_base,pending_nondeferred_base)
                if choices:
                    _,tier,_,_,_,a,n=min(choices);states[n].update(state="running",gpu=i,sigma=a,priority_tier=tier)
                    affinity[i]=n
                    gpus[i]={"model":n,"sigma":a,"proc":launch("compute",n,i,a),"started":now};log("B_GPU_ASSIGN",i,n,a,"priority",tier)
            if now-last>=30:
                sums={}
                for n in REG:
                    f=md(n)/"summary.json";v=read(f)["levels"] if f.exists() else {}
                    sums[n]={a:{"n":x["n"],"complete":x["complete"],"minimum_retention":x["normalized_minimum"]} for a,x in v.items()}
                total=sum(x["n"] for s in sums.values() for x in s.values())
                atom(ART/"scheduler_status.json",{"timestamp":now,"schedule":"B1.2-adaptive","priority_policy":PRIORITY_POLICY,"priority_models":list(PRIORITY_MODELS),"carryover_models":sorted(carryover),"high_et_carryover_models":sorted(high_et_carryover),"deferred_models":deferred_models,"defer_until_nondeferred_base_complete":False,"detection_gate":"manual_review_required","approved_detection_modes":approved_modes,"repair_stage_only":True,"states":states,"levels":sums,"formal_rows_published":total,"candidates":len(REG),"pending_adapter":sum(x["state"]=="pending_adapter" for x in states.values()),"gpu":{str(i):{"model":x["model"],"sigma":x["sigma"],"rows":count(x["model"],x["sigma"]),"started":x["started"]} for i,x in gpus.items()},"prep":{str(i):{"model":x["model"],"started":x["started"]} for i,x in downloads.items()},"deadline":old.deadline()})
                atom(ART/"gpu_status.json",gpu_telemetry())
                last=now
            if not downloads and not gpus and not any(x["state"] in ("pending","retry_wait","ready","preparing","running") for x in states.values()):break
            time.sleep(5)
    finally:
        for x in list(downloads.values())+list(gpus.values()):stop(x["proc"])
        totals={}
        for n in REG:
            p=md(n);bf=p/"baseline.json"
            if bf.exists():
                b=read(bf)["subset"]
                for a in LEVELS:
                    for f in p.glob("s%03d_b*.jsonl"%a):syncfile(f,ART/(n+"_"+f.name))
                    if count(n,a):summarize(n,a,b)
            totals[n]={str(a):count(n,a) for a in LEVELS}
        atom(ART/"shard_completion.json",{"timestamp":time.time(),"states":states,"rows":totals,"formal_rows":sum(sum(x.values()) for x in totals.values()),"complete_models":sum(all(v==TRIALS for v in x.values()) for x in totals.values()),"complete_base_models":sum(all(x[str(a)]==TRIALS for a in BASE) for x in totals.values()),"schedule":"B1.2-adaptive","continuation_store":str(STORE),"note":"B is multi-shard; this is not full experiment completion"})
        log("B_SHARD_END")
if __name__=="__main__":
    with (STORE/"adaptive_scheduler.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert_old_stopped()
        assert priority_group("distilbert",set(),1000)<priority_group("roberta",set(),1000)<priority_group("gmlp",set(),1000)<priority_group("vit",set(),1000)<priority_group("yolov8",{"yolov8"},1000)
        assert priority_group("evagiant",{"evagiant"},1000)==0
        for n in ("yolov8","yolov10","yolo11","detr","yolo11x"):
            assert priority_group(n,{n},1000)==5
            assert dispatch_key("distilbert",set(),1000,False,1,20)<dispatch_key(n,{n},2000,True,0,30)
        det=dispatch_key("yolov8",{"yolov8"},2000,True,0,30)
        assert select_choices([det],True,True)==[det]
        assert select_choices([det],True,False)==[det]
        assert select_choices([(1,1,0,0,0,60,"bert")],True,False)==[(1,1,0,0,0,60,"bert")]
        cov=dispatch_key("phi4",set(),0,False,1,10)
        high=dispatch_key("phi2",{"phi2"},1000,False,1,20)
        assert cov<high<det
        assert min(select_choices([det,high],True,True))==high
        assert high_et_resume({"10":{"n":TRIALS,"complete":True,"normalized_minimum":.98}})
        assert not high_et_resume({"10":{"n":TRIALS,"complete":True,"normalized_minimum":.99},"40":{"n":TRIALS,"complete":True,"normalized_minimum":.06}})
        try:main()
        except Exception as e:
            emit("setup","error",{"error":repr(e),"traceback":traceback.format_exc(),"timestamp":time.time()})
            raise
