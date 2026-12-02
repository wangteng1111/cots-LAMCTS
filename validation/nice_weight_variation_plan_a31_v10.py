#!/usr/bin/env python3
"""A3.1: independent download subprocesses, verified ready pool, dynamic GPU scheduling.
Reuses the exact V1.1 experiment engine; never edits previous run artifacts.
"""
import os, sys, time, json, math, hashlib, shutil, subprocess, traceback, signal
from pathlib import Path
import nice_weight_variation_plan_a3_v11 as core
JOB,ART,CACHE=core.JOB,core.ART,core.CACHE
PREV=JOB.parent/"nice-weight-variation-plan-a3-20261202-v11"/"artifacts"
V10=JOB.parent/"nice-weight-variation-plan-a3-20261202-v10"/"artifacts"
HF=JOB.parent/"nice-weight-variation-plan-a3-20261202-v10"/"benchmark-cache/huggingface"
READY=CACHE/"ready"; READY.mkdir(exist_ok=True)
CANDIDATES=dict(core.PLAN)
CANDIDATES.update({
"mistral7b":("llm","mistralai/Mistral-7B-v0.3",7),
"olmo7b":("llm","allenai/OLMo-2-1124-7B",7),
"pythia69b":("llm","EleutherAI/pythia-6.9b",6.9),
"pythia12b":("llm","EleutherAI/pythia-12b",12),
"qwen3_8b":("llm","Qwen/Qwen3-8B-Base",8),
"qwen3_14b":("llm","Qwen/Qwen3-14B-Base",14.8),
"convnextl":("vision","convnext_large.fb_in22k_ft_in1k",.198),
"convnextxl":("vision","convnext_xlarge.fb_in22k_ft_in1k",.350),
"swinlarge":("vision","swin_large_patch4_window7_224.ms_in22k_ft_in1k",.197),
"eva02large":("vision","eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",.305),
"vitlargeclip":("vision","vit_large_patch14_clip_224.laion2b_ft_in12k_in1k",.304),
"evagiant224":("vision","eva_giant_patch14_224.clip_ft_in1k",1.013)})
core.PLAN.update(CANDIDATES);core.ALL.update(CANDIDATES)
ORDER=["vithuge","qwen7b","qwen14b","evagiant","mistral12b","convnextxl","qwen3b","qwen1p5b","vitlargeclip","convnextl","swinlarge","olmo13b","mistral7b","olmo7b","qwen3_8b","eva02large","evagiant224","pythia69b","pythia12b","qwen3_14b"]
DONE_OLD=["convnextxxl","vitlarge"]
RETRY=(30,120,300)
def atom(p,x):core.old.atom(p,x)
def read(p):return json.loads(p.read_text())
def log(*a):print(*a,flush=True)
def repo_for(n):
    k,c,_=CANDIDATES[n];return c if k=="llm" else "timm/"+c
def cache_dir(n):return HF/"hub"/("models--"+repo_for(n).replace("/","--"))
def bytes_local(n):
    root=cache_dir(n)/"blobs"
    if not root.is_dir():return 0
    return sum(p.stat().st_size for p in root.iterdir() if p.is_file() and not p.is_symlink())
def oldmeta(n):
    for root in (PREV,V10):
        p=root/(n+"_checkpoint.json")
        if p.is_file():return read(p)
    return None
def pin(n):
    p=READY/(n+"_pin.json")
    if p.is_file():return read(p)["revision"]
    a=oldmeta(n)
    return a["revision"] if a else ("d149729398750b98c0af14eb82c78cfe92750796" if n=="qwen7b" else None)
def verified_local(n,rev,expected=None):
    """Require complete safe tensor shards, index, config, tokenizer; hash actual files."""
    path=cache_dir(n)/"snapshots"/rev
    if not path.is_dir():return None
    weights=[]
    idx=path/"model.safetensors.index.json"
    if idx.is_file():
        weights=sorted(set(read(idx)["weight_map"].values()))
    elif (path/"model.safetensors").is_file():weights=["model.safetensors"]
    if not weights or any(not (path/w).is_file() for w in weights):return None
    if CANDIDATES[n][0]=="vision":
        if weights!=["model.safetensors"]:return None
        if not (path/"config.json").is_file():return None
    else:
        if not (path/"config.json").is_file():return None
        if not (path/"tokenizer.json").is_file() and not (path/"tokenizer.model").is_file() and not ((path/"vocab.json").is_file() and (path/"merges.txt").is_file()):return None
    if expected:
        for f,info in expected.items():
            q=path/f
            if not q.is_file() or q.stat().st_size!=info["bytes"]:return None
    atom(READY/(n+"_stage.json"),{"stage":"verifying","timestamp":time.time()})
    # Validate safetensors headers without loading tensors into memory.
    from safetensors import safe_open
    for w in weights:
        with safe_open(str(path/w),framework="np") as f:
            if not f.keys():raise RuntimeError("empty checkpoint shard")
    hashes={p.name:{"bytes":p.stat().st_size,"sha256":core.sha_file(p)} for p in sorted(path.iterdir()) if p.is_file()}
    if expected and any(hashes.get(f)!=v for f,v in expected.items()):raise RuntimeError("cached file differs from pinned metadata")
    meta={"repo":repo_for(n),"revision":rev,"files":hashes}
    atom(ART/(n+"_checkpoint.json"),meta)
    d={"path":str(path),"revision":rev,"weight_bytes":sum((path/w).stat().st_size for w in weights),"repo":repo_for(n)}
    atom(READY/(n+".json"),d)
    return d
def download(n):
    from huggingface_hub import HfApi,snapshot_download,try_to_load_from_cache
    rev=pin(n);previous=oldmeta(n)
    # Complete snapshots from previous experiment can be used without network.
    if rev and previous and previous["revision"]==rev:
        d=verified_local(n,rev,previous["files"])
        if d:log("READY_CACHE",n);return
    atom(READY/(n+"_stage.json"),{"stage":"metadata","timestamp":time.time()})
    info=HfApi().model_info(repo_for(n),revision=rev,files_metadata=True,timeout=60)
    rev=info.sha
    if not rev:raise RuntimeError("missing revision")
    atom(READY/(n+"_pin.json"),{"revision":rev,"repo":repo_for(n)})
    files=[x for x in info.siblings if "/" not in x.rfilename and x.rfilename.endswith(".safetensors") and (x.rfilename=="model.safetensors" or x.rfilename.startswith("model-"))]
    if not files or any(x.size is None for x in files):raise RuntimeError("no supported safetensors checkpoint")
    weights=[x.rfilename for x in files]
    total=sum(x.size for x in files)
    needed=sum(x.size for x in files if not isinstance(try_to_load_from_cache(repo_for(n),x.rfilename,revision=rev),str))
    if shutil.disk_usage(HF).free<needed+20*1024**3:raise RuntimeError("insufficient disk reserve")
    atom(READY/(n+"_stage.json"),{"stage":"downloading","expected_weight_bytes":total,"timestamp":time.time()})
    snapshot_download(repo_for(n),revision=rev,allow_patterns=weights+["*.json","*.model","*.txt","*.tiktoken","*.jinja"],max_workers=2)
    d=verified_local(n,rev,previous["files"] if previous and previous["revision"]==rev else None)
    if not d:raise RuntimeError("incomplete local snapshot")
    for f in files:
        if (Path(d["path"])/f.rfilename).stat().st_size!=f.size:
            (READY/(n+".json")).unlink(missing_ok=True)
            raise RuntimeError("checkpoint size mismatch")
    log("READY_DOWNLOAD",n)
def prepare():
    from datasets import load_dataset,load_from_disk
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    # Resolve and cache all shared evaluation resources before GPU work.
    ref=read(PREV/"qwen_reference_tokenizer.json")
    rev=ref["revision"]
    p=snapshot_download(ref["repo"],revision=rev,allow_patterns=["*.json","*.txt","*.model","*.tiktoken"],local_files_only=True)
    atom(ART/"qwen_reference_tokenizer.json",ref)
    ds=load_dataset("Salesforce/wikitext","wikitext-2-raw-v1",split="test")
    t="\n\n".join(ds["text"])
    tok=AutoTokenizer.from_pretrained(p,trust_remote_code=False,local_files_only=True)
    ids=tok(t,add_special_tokens=False)["input_ids"][:8192]
    if core.old.digest(ids)!=core.QWEN_HASH:raise RuntimeError("frozen text manifest mismatch")
    ds.save_to_disk(str(CACHE/"wikitext_frozen"))
    atom(CACHE/"reference_path.json",{"path":p,"dataset_fingerprint":ds._fingerprint})
    gate=read(PREV/"control_gate.json")
    if not gate["passed"]:raise RuntimeError("prior control gate not passed")
    prev_env=read(PREV/"environment.json")
    import importlib.metadata,torch
    current={d.metadata["Name"]:d.version for d in importlib.metadata.distributions() if d.metadata["Name"]}
    differences={k:[v,current.get(k)] for k,v in prev_env["packages"].items() if current.get(k)!=v}
    atom(ART/"environment.json",{"packages":current,"torch":torch.__version__,"cuda":torch.version.cuda,"previous_package_differences":differences,"previous_control_gate":gate,"available_ram_bytes":core.mem_available(),"free_disk_bytes":shutil.disk_usage(HF).free})
    if torch.cuda.device_count()<2:raise RuntimeError("two GPUs required")
def frozen_rows(n):
    raw=PREV/(n+"_raw.jsonl")
    if not raw.is_file():return []
    rows=[json.loads(x) for x in raw.read_text().splitlines() if x.strip()]
    keys={(x["sigma_pct"],x["trial"]) for x in rows}
    if len(keys)!=len(rows) or any(x["model"]!=n or x["sigma_pct"] not in (10,20,30) or not 0<=x["trial"]<100 or x["seed"]!=core.old.seed(n,x["sigma_pct"],x["trial"]) or not math.isfinite(x["score"]) for x in rows):
        raise RuntimeError("invalid previous raw rows")
    return rows
def compute(n,gpu):
    import torch
    from datasets import load_from_disk
    import datasets
    from transformers import AutoTokenizer
    # The compute subprocess has offline environment set by supervisor before import.
    # V1.1 uses load_dataset and reference tokenizer ID; resolve these to verified local resources.
    local=read(CACHE/"reference_path.json")
    ds=load_from_disk(str(CACHE/"wikitext_frozen"))
    ds._fingerprint=local["dataset_fingerprint"]
    datasets.load_dataset=lambda *a,**k:ds
    original_tokenizer=AutoTokenizer.from_pretrained
    def tok(path,*args,**kwargs):
        if str(path)=="Qwen/Qwen2.5-0.5B":path=local["path"]
        kwargs["local_files_only"]=True
        return original_tokenizer(path,*args,**kwargs)
    AutoTokenizer.from_pretrained=tok
    def local_snapshot(name,repo):
        d=read(READY/(name+".json"))
        if d["repo"]!=repo:raise RuntimeError("ready repo mismatch")
        return Path(d["path"]),d["revision"],d["weight_bytes"]
    core.snapshot=local_snapshot
    # Qwen3 is a separate tokenizer family: use the same raw-text prefix, not Qwen2 token IDs.
    # V1.1's startswith('qwen') is restricted via a local class source variant generated by parent.
    dev=core.old.init_torch(gpu)
    core.smoke_test(dev)
    original_atom=core.atom
    def checked_atom(p,obj):
        p=Path(p)
        if n=="vithuge" and p.name==n+"_baseline.json":
            old=read(PREV/p.name)
            fields=("checkpoint","revision","dataset","metric","full","subset","subset_size","manifest_sha256","total_parameters","perturbed_parameters","parameters","excluded_parameters","precision","block_elements","batch")
            equal=all(old.get(k)==obj.get(k) for k in fields)
            equal=equal and read(PREV/(n+"_checkpoint.json"))==read(ART/(n+"_checkpoint.json"))
            equal=equal and read(PREV/(n+"_manifest.json"))==read(ART/(n+"_manifest.json"))
            equal=equal and not read(ART/"environment.json")["previous_package_differences"]
            rows=frozen_rows(n)
            equal=equal and all(r["revision"]==obj["revision"] and r["manifest_sha256"]==obj["manifest_sha256"] and r["baseline_subset"]==obj["subset"] for r in rows)
            raw=ART/(n+"_raw.jsonl")
            if equal and rows and not raw.exists():
                shutil.copyfile(PREV/raw.name,raw)
                atom(ART/"resume_manifest.json",{"model":n,"prior_run":PREV.parent.name,"imported_rows":len(rows),"prior_raw_sha256":core.sha_file(PREV/raw.name),"matched_fields":list(fields),"status":"resumed"})
            elif not equal:
                if raw.exists():raise RuntimeError("existing rows but provenance mismatch")
                atom(ART/"resume_manifest.json",{"model":n,"imported_rows":0,"status":"separate_new_run","reason":"prior provenance mismatch"})
        original_atom(p,obj)
    core.atom=checked_atom
    core.run(n,dev)
def stop_proc(p):
    if p.poll() is None:
        try:os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            p.wait()
def launch(py,mode,n,gpu=None):
    env=os.environ.copy()
    if mode=="compute":
        env.update({"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","HF_DATASETS_OFFLINE":"1"})
    else:env["CUDA_VISIBLE_DEVICES"]=""
    return subprocess.Popen([str(py),"-u",__file__,mode,n]+([] if gpu is None else [str(gpu)]),env=env,start_new_session=True)
def count_rows(n):
    p=ART/(n+"_raw.jsonl")
    if not p.is_file():return 0
    with p.open() as f:return sum(1 for s in f if s.strip())
def main():
    os.environ.update({"NICE_DEADLINE":str(time.time()+23.75*3600),"HF_HOME":str(HF),"HF_HUB_ETAG_TIMEOUT":"60","HF_HUB_DOWNLOAD_TIMEOUT":"120","HF_DATASETS_CACHE":str(JOB.parent/"nice-weight-variation-plan-a-20261201-v11"/"benchmark-cache/huggingface/datasets"),"TOKENIZERS_PARALLELISM":"false","TRITON_CACHE_DIR":str(CACHE/"triton"),"TORCHINDUCTOR_CACHE_DIR":str(CACHE/"inductor"),"XDG_CACHE_HOME":str(CACHE/"xdg"),"TORCH_HOME":str(CACHE/"torch"),"PIP_CACHE_DIR":str(CACHE/"pip")})
    py=core.old.setup()
    subprocess.run([str(py),"-m","py_compile",__file__],check=True)
    # Verify exact old core source and patch only tokenizer family membership in a separate generated module.
    src=Path(core.__file__).read_text()
    needle='if name.startswith("qwen") or name=="control_qwen":'
    if src.count(needle)!=1:raise RuntimeError("unexpected V1.1 source")
    patched=src.replace(needle,'if name in ("qwen7b","qwen14b","qwen3b","qwen1p5b","control_qwen"):')
    # Module is generated in job-local src; no repository or prior-run write.
    patchpath=Path(__file__).with_name("_a31_local_core.py")
    patchpath.write_text(patched)
    subprocess.run([str(py),"-m","py_compile",str(patchpath)],check=True)
    atom(ART/"plan.json",{"version":"A3.1","candidates":CANDIDATES,"priority":ORDER,"levels":[10,20,30],"trials_per_level":100,"download_workers":2,"gpu_workers":2,"deadline_unix":core.old.deadline(),"old_completed":DONE_OLD,"prior_run":PREV.parent.name,"code_commit":os.environ.get("COTS_GIT_COMMIT"),"source_core_sha256":hashlib.sha256(src.encode()).hexdigest(),"patched_core_sha256":hashlib.sha256(patched.encode()).hexdigest()})
    subprocess.run([str(py),"-u",__file__,"prepare"],check=True,timeout=1800)
    inherited={}
    for n in DONE_OLD:
        rr=frozen_rows(n)
        if len(rr)!=300:raise RuntimeError("prior completed model incomplete: "+n)
        inherited[n]={"run_id":PREV.parent.name,"rows":300,"raw_sha256":core.sha_file(PREV/(n+"_raw.jsonl"))}
    atom(ART/"inherited_completed.json",inherited)
    states={n:{"state":"completed_inherited","rows":300} if n in inherited else {"state":"pending","attempts":0,"retry_at":0} for n in CANDIDATES}
    downloads={};gpus={};last_status=0
    def onstop(sig,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,onstop);signal.signal(signal.SIGINT,onstop)
    try:
        while time.time()<core.old.deadline():
            now=time.time()
            # Reap download workers and monitor per-model cache growth.
            for slot,x in list(downloads.items()):
                n,p=x["model"],x["proc"];size=bytes_local(n)
                if size>x["bytes"]:
                    x["speed"]=(size-x["bytes"])/max(1,now-x["sample_at"]);x["last_growth"]=now
                x["bytes"]=size;x["sample_at"]=now
                stagefile=READY/(n+"_stage.json")
                stage=read(stagefile) if stagefile.is_file() else {}
                if stage.get("stage")=="verifying":x["last_growth"]=max(x["last_growth"],stage.get("timestamp",now))
                if p.poll() is None and now-x["last_growth"]>600:
                    log("DOWNLOAD_STALL",n);stop_proc(p)
                if p.poll() is not None:
                    if p.returncode==0 and (READY/(n+".json")).is_file():states[n]["state"]="ready"
                    else:
                        (READY/(n+".json")).unlink(missing_ok=True)
                        k=states[n]["attempts"]
                        states[n].update(state="retry_wait" if k<=len(RETRY) else "blocked_download",retry_at=now+RETRY[min(k-1,len(RETRY)-1)],returncode=p.returncode)
                    del downloads[slot]
            for gpu,x in list(gpus.items()):
                n,p=x["model"],x["proc"]
                states[n]["rows"]=count_rows(n)
                if p.poll() is not None:
                    states[n].update(state="completed" if p.returncode==0 and states[n]["rows"]==300 else "partial" if states[n]["rows"] else "blocked_compute",returncode=p.returncode)
                    del gpus[gpu]
            # GPU never waits on a particular model's download.
            for gpu in (0,1):
                if gpu in gpus:continue
                choices=[n for n in ORDER if states[n]["state"]=="ready"]
                if choices:
                    n=choices[0];states[n].update(state="running",gpu=gpu)
                    gpus[gpu]={"model":n,"proc":launch(py,"compute",n,gpu),"started":now}
                    log("GPU_ASSIGN",gpu,n)
            # Slot 0 prefers large LLMs; slot 1 prefers cached/vision/smaller models.
            # Either may take remaining work once its preferred class is exhausted.
            for slot in (0,1):
                if slot in downloads:continue
                eligible=[n for n in ORDER if states[n]["state"] in ("pending","retry_wait") and states[n].get("retry_at",0)<=now]
                if not eligible:continue
                cached=[n for n in eligible if oldmeta(n) and pin(n) and (cache_dir(n)/"snapshots"/pin(n)).is_dir()]
                if slot==0:pref=[n for n in eligible if CANDIDATES[n][0]=="llm" and CANDIDATES[n][2]>=6]
                else:pref=[n for n in eligible if CANDIDATES[n][0]=="vision" or CANDIDATES[n][2]<6]
                n=(cached if slot==1 and cached else pref or eligible)[0]
                states[n].update(state="downloading",attempts=states[n]["attempts"]+1)
                downloads[slot]={"model":n,"proc":launch(py,"download",n),"started":now,"last_growth":now,"bytes":bytes_local(n),"sample_at":now,"speed":0}
                log("DOWNLOAD_ASSIGN",slot,n)
            if now-last_status>=10:
                atom(ART/"scheduler_status.json",{"timestamp":now,"states":states,"ready_queue":[n for n in ORDER if states[n]["state"]=="ready"],"completed_models":sum(v["state"].startswith("completed") for v in states.values()),"formal_rows":sum(v.get("rows",0) for v in states.values())})
                atom(ART/"download_status.json",{"timestamp":now,"slots":{str(k):{a:b for a,b in v.items() if a!="proc"}|{"stage":read(READY/(v["model"]+"_stage.json")) if (READY/(v["model"]+"_stage.json")).is_file() else {}} for k,v in downloads.items()}})
                atom(ART/"gpu_worker_status.json",{"timestamp":now,"workers":{str(k):{"model":v["model"],"started":v["started"],"rows":count_rows(v["model"])} for k,v in gpus.items()}})
                last_status=now
            if not downloads and not gpus and not any(v["state"] in ("pending","retry_wait","ready","running","downloading") for v in states.values()):break
            time.sleep(5)
    finally:
        for x in list(downloads.values())+list(gpus.values()):stop_proc(x["proc"])
        for n in states:
            if n not in inherited:
                rows=count_rows(n);states[n]["rows"]=rows
                if states[n]["state"] in ("running","downloading","ready"):states[n]["state"]="partial" if rows else "unfinished"
        atom(ART/"completion.json",{"timestamp":time.time(),"states":states,"inherited":inherited,"completed_models":sum(v["state"].startswith("completed") for v in states.values()),"formal_rows":sum(v.get("rows",0) for v in states.values())})
        log("A31_COMPLETION",states)
    if not all(v["state"].startswith("completed") for v in states.values()):sys.exit(2)
if __name__=="__main__":
    try:
        if len(sys.argv)==1:main()
        elif sys.argv[1]=="prepare":prepare()
        elif sys.argv[1]=="download":download(sys.argv[2])
        elif sys.argv[1]=="compute":
            # Load source-identical V1.1 engine with only Qwen3 tokenizer routing fix.
            import _a31_local_core as patched_core
            core=patched_core;core.PLAN.update(CANDIDATES);core.ALL.update(CANDIDATES)
            compute(sys.argv[2],int(sys.argv[3]))
        else:raise RuntimeError("unknown worker mode")
    except Exception as e:
        if len(sys.argv)>2:
            atom(ART/(sys.argv[2]+"_"+sys.argv[1]+"_error.json"),{"error":repr(e),"traceback":traceback.format_exc(),"timestamp":time.time()})
        log("A31_ERROR",repr(e));raise
