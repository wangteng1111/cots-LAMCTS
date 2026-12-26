"""B1.2 32-34. Resume verified prefixes only. Keep failed numeric trials."""
import os,sys,subprocess,re,hashlib
from pathlib import Path

IDS={i:f"nice-error-tolerance-plan-b-20261226-v12-adaptive-shard{i}" for i in (32,33,34)}
CODE31="8c49c3d919b11cace7da8e31f71ea78e5d07f4d3"
SCHED31="3d34226ecb3d61d3686179bec8f1b60d32cd271f0eb24cbbbe88c56aa925d6f2"
WORK31="6ceba08e9aac90869cee306a799b6d1b863baad2dbd56e77978e25da71df3745"
FAST=("levit","ast","modernbert","t5")
OTHER=("mask2former","siglip2","wav2vec2")
GROUPS={32:("whispermedium",)+FAST+OTHER,33:FAST,34:OTHER}
def index(name):
    return next((i for i,v in IDS.items() if v==name),None)

def verify_runtime(b,p,env,n):
    prior=b.read(p/"repair_runtime.json")
    # Keep the exact origin identity on disk. The successor only changes
    # routing and resume checks, not inference, perturbations or scoring.
    if prior["worker_sha256"] not in (WORK31,env["worker_sha256"]):
        raise RuntimeError("unexpected preparation worker")
    if prior!=dict(env,worker_sha256=prior["worker_sha256"]):
        raise RuntimeError("runtime or pinned dependencies changed")
    b.emit(n,"followup_runtime",dict(prepared=prior,executed=env,job_id=b.JOB.name))

def gate(s,ex,prev,status):
    i=s.SHARD
    if (ex.get("job_id")!=s.PREV.name or ex.get("returncode") not in (0,1)
        or ex.get("stopped") or ex.get("timed_out")):
        raise RuntimeError("missing clean predecessor exit")
    if i==32:
        if ex.get("code_commit")!=CODE31 or status["planned_candidate_rows"]!=35000:
            raise RuntimeError("unexpected Shard 31 origin")
        hashes=(SCHED31,WORK31)
    else:
        hashes=(s.b.sha(s.__file__),s.b.sha(s.WORKER))
        if not ex.get("code_commit") or ex["code_commit"]!=os.environ["COTS_GIT_COMMIT"]:
            raise RuntimeError("followup version mismatch")
        if prev.get("followup_sha256")!=s.b.sha(__file__):
            raise RuntimeError("followup policy changed")
    if (prev.get("audit")!="verified" or (prev["controller_sha256"],prev["worker_sha256"])!=hashes
        or prev["continuation_store"]!=str(s.STORE) or prev["formal_rows"]!=293117
        or prev["formal_extension_rows"]!=15000 or prev["nms_paired_trials"]!=0
        or status["phase"]!="finished" or status["campaign_shard"]!=i-1 or status["revision"]!=str(i-1)
        or not 0<=status["new_candidate_rows"]<=status["planned_candidate_rows"]
        or status["inherited_candidate_rows"]+status["new_candidate_rows"]!=prev["candidate_rows"]
        or any(prev[k]!=status[k] for k in ("candidate_rows","inherited_candidate_rows","new_candidate_rows","formal_extension_rows"))):
        raise RuntimeError("predecessor audit mismatch")

def plan(s,inherited):
    order=GROUPS[s.SHARD]
    if s.SHARD==32:
        if any(s.count("whispermedium",a)!=s.b.TRIALS for a in s.BASE[:-1]):
            raise RuntimeError("unexpected Whisper Medium prefix")
        if any(s.count("whisperlarge",a)!=s.b.TRIALS for a in s.BASE):
            raise RuntimeError("unexpected Whisper Large prefix")
    extended=order if s.SHARD>32 else ()
    pending=[n for n in order if n not in inherited]
    if any(n in s.DEFERRED or n in s.w.FORMAL for n in order):
        raise RuntimeError("unexpected followup scope")
    remaining={n:sum(s.b.TRIALS-s.count(n,a) for a in (s.LEVELS if n in extended else s.BASE)) for n in order}
    return order,extended,pending,remaining

def choose(s,tasks,busy,tried,counts):
    choices=[]
    for k,n in enumerate(s.ORDER):
        if n in busy or tasks[n]["state"]!="ready":continue
        for a in (s.LEVELS if s.SHARD>32 else s.BASE):
            if counts(n,a)<s.b.TRIALS:
                if (n,a) not in tried:
                    choices.append((0 if n=="whispermedium" else 1,a,k,n))
                break
        else:
            tasks[n]["state"]="completed_extension" if s.SHARD>32 else "completed_candidate_base"
    if choices:
        _,a,_,n=min(choices)
        return n,a

def failures(s):
    groups={}
    for n in GROUPS[32]:
        for a in s.LEVELS:
            failed=[r["trial_id"] for r in s.raw(n,a) if r["status"]!="ok"]
            if failed:groups.setdefault(n,{})[str(a)]=sorted(failed)
    s.b.atom(s.ART/"numeric_failure_review.json",dict(job_id=s.JOB.name,failed_trial_ids=groups,
            policy="Count original numeric failures once. No replacements or formal promotion."))

SCREENS=("vmamba","mamba2","gemma3_1b","qwen35_4b","qwen35_9b")
def screen(s,env):
    dep=s.JOB.parent/"nice-error-tolerance-plan-b-20261212-repair-shard01"
    e=dict(env,CUDA_VISIBLE_DEVICES="",HF_HUB_CACHE=str(s.b.HF_BIG/"hub"),
           HF_HOME=os.environ.get("HF_HOME") or env["HF_HOME"],HF_HUB_ETAG_TIMEOUT="15",
           HF_HUB_DOWNLOAD_TIMEOUT="30",HF_HUB_DISABLE_PROGRESS_BARS="1",
           PYTHONPATH=os.pathsep.join([str(dep/"repair-deps-protobuf-7.36.1"),str(dep/"repair-deps"),env["PYTHONPATH"]]))
    outcomes={}
    for n in SCREENS:
        try:
            r=subprocess.run([str(s.PY),str(Path(__file__).resolve()),n],env=e,timeout=100,
                             stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            outcomes[n]=r.returncode
        except (OSError,subprocess.TimeoutExpired) as exc:
            outcomes[n]=type(exc).__name__
        s.b.atom(s.ART/"architecture_preflight.json",dict(outcomes=outcomes,rows_added=0,
            note="Config and parameter inventory only. No weight loads or numerical admission."))

def inventory(b,n):
    if n=="vmamba":
        import timm
        tags=timm.list_models("*vmamba*",pretrained=True,include_tags=True)
        return dict(timm=timm.__version__,pretrained=tags,state="review" if tags else "no_pretrained_match")
    import torch,transformers
    import nice_plan_b_shard20_retry_worker_v01 as old
    from huggingface_hub import HfApi,hf_hub_download
    repo=old.CHECKPOINTS.get(n,b.REG[n]["checkpoint"])
    rev=old.PINS.get(n)
    path=None
    if rev:
        for root in (b.HF_BIG/"hub",b.HF_OLD/"hub",b.STORE/"hf/hub"):
            f=root/("models--"+repo.replace("/","--"))/"snapshots"/rev/"config.json"
            if f.is_file():
                path=f
                break
    if not path:
        rev=rev or HfApi().model_info(repo,timeout=15).sha
        if not re.fullmatch(r"[0-9a-f]{40}",rev):raise RuntimeError("unresolved config")
        path=Path(hf_hub_download(repo,"config.json",revision=rev))
    data=path.read_bytes()
    blob=hashlib.sha1(("blob %d\0"%len(data)).encode()+data).hexdigest()
    if re.fullmatch(r"[0-9a-f]{40}",path.resolve().name) and path.resolve().name!=blob:
        raise RuntimeError("config blob mismatch")
    cfg=transformers.AutoConfig.from_pretrained(str(path.parent),trust_remote_code=False,local_files_only=True)
    text=getattr(cfg,"text_config",cfg)
    info=dict(repo=repo,revision=rev,transformers=transformers.__version__,config_sha256=b.sha(path),
              model_type=text.model_type,state="config_only")
    b.emit(n,"architecture_config",info)
    with torch.device("meta"):
        model=transformers.AutoModelForCausalLM.from_config(text,trust_remote_code=False)
    special={k:list(v.shape) for k,v in model.named_parameters() if k.split(".")[-1] not in ("weight","bias")}
    expected=None
    if n=="mamba2":
        expected=192
        if special!={f"backbone.layers.{i}.mixer.{leaf}":[80] for i in range(64) for leaf in ("A_log","dt_bias","D")}:
            info["mamba_layout_changed"]=True
    if n.startswith("qwen35"):
        linear=sum(k=="linear_attention" for k in (getattr(text,"layer_types",None) or []))
        expected=2*linear if linear else None
        info["linear_layers"]=linear
        info["special_counts"]={leaf:sum(k.endswith("."+leaf) for k in special) for leaf in ("A_log","dt_bias")}
    info.update(state="review_required",special_parameters=special,expected_from_layout=expected,
                special_count=len(special),native_model=type(model).__name__)
    return info

if __name__=="__main__":
    import nice_plan_b_v12 as b
    n=sys.argv[1]
    if index(b.JOB.name)!=32 or n not in SCREENS or os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("outside architecture preflight")
    try:
        b.emit(n,"architecture_preflight",dict(inventory(b,n),ledger_rows_added=0))
    except Exception as exc:
        b.emit(n,"architecture_preflight",dict(state="blocked",error_type=type(exc).__name__,
               http_status=getattr(getattr(exc,"response",None),"status_code",None),ledger_rows_added=0))
        raise SystemExit(1)
