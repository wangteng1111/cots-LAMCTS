#!/usr/bin/env python3
"""A3 Phase I: 10 large models, 100 static Gaussian realizations at 10/20/30%.
FP16 inference; CPU-resident pristine checkpoint tensors; bounded FP32 blocks.
No quantization, calibration, training, or writes to earlier experiment artifacts.
"""
import os, sys, time, json, math, hashlib, random, statistics, traceback, subprocess, shutil, gc, importlib.metadata, fcntl
from pathlib import Path
import nice_weight_variation_plan_a2_v10 as old

JOB=Path(os.environ["COTS_JOB_DIR"]); ART=Path(os.environ["COTS_JOB_ARTIFACT_DIR"])
CACHE=JOB/"benchmark-cache"; CACHE.mkdir(exist_ok=True); ART.mkdir(exist_ok=True)
LEVELS=(10,20,30); TRIALS=100; BLOCK=2**20
IMG_HASH="5e19981caaf488ecf608da068116b60ca1b8deeef10ea68606b4ac539c0c1898"
QWEN_HASH="62fac9978188405c124bad80d0c36b988c66c164b20b65e668f8bc1bd4859c75"
PLAN={
"qwen7b":("llm","Qwen/Qwen2.5-7B",7.61),
"qwen14b":("llm","Qwen/Qwen2.5-14B",14.7),
"qwen3b":("llm","Qwen/Qwen2.5-3B",3.09),
"qwen1p5b":("llm","Qwen/Qwen2.5-1.5B",1.54),
"mistral12b":("llm","mistralai/Mistral-Nemo-Base-2407",12),
"olmo13b":("llm","allenai/OLMo-2-1124-13B",13),
"vitlarge":("vision","vit_large_patch16_224.augreg_in21k_ft_in1k",.304),
"vithuge":("vision","vit_huge_patch14_clip_224.laion2b_ft_in12k_in1k",.632),
"convnextxxl":("vision","convnext_xxlarge.clip_laion2b_soup_ft_in1k",.846),
"evagiant":("vision","eva_giant_patch14_336.clip_ft_in1k",1.013),
}
CONTROLS={"control_qwen":("llm","Qwen/Qwen2.5-0.5B",.49),"control_vit":("vision","vit_base_patch16_224.augreg_in21k_ft_in1k",.086)}
ALL={**PLAN,**CONTROLS}
def atom(p,o):old.atom(p,o)
def log(*a):print(*a,flush=True)
def check():old.check()
def mem_available():
    with open("/proc/meminfo") as f:
        return int(next(x.split()[1] for x in f if x.startswith("MemAvailable:")))*1024
def sha_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):
            check();h.update(b)
    return h.hexdigest()
def snapshot(name,repo):
    from huggingface_hub import HfApi,snapshot_download,try_to_load_from_cache
    prior=JOB.parent/"nice-weight-variation-plan-a3-20261202-v10"/"artifacts"/(name+"_checkpoint.json")
    pinned=json.loads(prior.read_text())["revision"] if prior.is_file() else ("d149729398750b98c0af14eb82c78cfe92750796" if name=="qwen7b" else None)
    info=HfApi().model_info(repo,revision=pinned,files_metadata=True,timeout=60)
    rev=info.sha
    if not rev:raise RuntimeError("checkpoint revision not resolved")
    files=[x for x in info.siblings if x.rfilename.endswith(".safetensors") and "/" not in x.rfilename and (x.rfilename=="model.safetensors" or x.rfilename.startswith("model-"))]
    if not files:raise RuntimeError("no supported safetensors checkpoint; refuse pickle fallback")
    if any(x.size is None for x in files):raise RuntimeError("checkpoint size unavailable")
    weights=[x.rfilename for x in files]
    needed=sum(x.size for x in files if not isinstance(try_to_load_from_cache(repo,x.rfilename,revision=rev),str))
    # Serialize downloads and CPU initialization to avoid concurrent disk/RAM allocation races.
    free=shutil.disk_usage(CACHE).free
    if free<needed+8*1024**3:raise RuntimeError(f"insufficient disk: free={free}, needed={needed}")
    patterns=weights+["*.json","*.model","*.txt","*.tiktoken","*.jinja"]
    path=Path(snapshot_download(repo,revision=rev,allow_patterns=patterns,max_workers=4))
    hashes={p.name:{"bytes":p.stat().st_size,"sha256":sha_file(p)} for p in sorted(path.iterdir()) if p.is_file()}
    atom(ART/(name+"_checkpoint.json"),{"repo":repo,"revision":rev,"files":hashes})
    return path,rev,sum(x.size for x in files)
def named_all(m):
    return list(m.named_parameters(remove_duplicate=False))
def eligible(m):
    from torch import nn
    candidates=[]
    for name,mod in m.named_modules():
        prefix=name+"." if name else ""
        if isinstance(mod,(nn.Linear,nn.Conv1d,nn.Conv2d,nn.Conv3d)):
            candidates.append((prefix+"weight",mod.weight))
        if isinstance(mod,nn.MultiheadAttention) and mod.in_proj_weight is not None:
            candidates.append((prefix+"in_proj_weight",mod.in_proj_weight))
    return candidates
class Perturb:
    def __init__(self,model,dev):
        import torch
        # Capture original CPU storage, then transfer/cast the model once.
        # Retain checkpoint-native values, casting chunks to FP32 for noise.
        src={n:p.detach() for n,p in named_all(model)}
        if any(p.device.type!="cpu" for p in src.values()):raise RuntimeError("pristine source must be CPU")
        old_groups={}
        for n,p in named_all(model):old_groups.setdefault(id(p),[]).append(n)
        selected=eligible(model)
        selected_names=[n for n,p in selected]
        if not selected:raise RuntimeError("no eligible weights")
        model.to(device=dev,dtype=torch.float16).eval()
        if hasattr(model,"tie_weights"):model.tie_weights()
        dest=dict(named_all(model))
        # Refuse any changed sharing semantics or unsupported non-contiguous views.
        for group in old_groups.values():
            if len({id(dest[n]) for n in group})!=1:
                raise RuntimeError("parameter sharing changed on transfer: "+str(group))
        seen={}; self.items=[];self.aliases=[]
        for n in selected_names:
            p=dest[n]; w=src[n]
            if not p.is_contiguous() or not w.is_contiguous():raise RuntimeError("noncontiguous eligible tensor "+n)
            if id(p) in seen:continue
            seen[id(p)]=n
            self.items.append((n,p,w))
        # Distinct Parameters backed by overlapping storage require special handling.
        storages={}
        for n,p in dest.items():
            key=(str(p.device),p.untyped_storage().data_ptr())
            storages.setdefault(key,{})[id(p)]=n
        if any(len(v)>1 for v in storages.values()):
            raise RuntimeError("distinct Parameters share storage; manual coverage review required")
        self.count=sum(p.numel() for n,p,w in self.items)
        self.total=sum(p.numel() for p in model.parameters())
        self.mask=[{"name":n,"shape":list(p.shape),"numel":p.numel(),"source_dtype":str(w.dtype),"aliases":[k for k,q in dest.items() if q is p]} for n,p,w in self.items]
        self.excluded=[{"name":n,"shape":list(p.shape),"numel":p.numel()} for n,p in model.named_parameters() if id(p) not in seen]
        self.dev=dev
        # Non-eligible CPU tensors need not remain resident.
        del src
    def apply(self,alpha,s,diagnostic=False):
        import torch
        sumz=sumz2=0.;nz=0
        with torch.no_grad():
            for i,(name,p,w) in enumerate(self.items):
                check()
                gen=torch.Generator(device=p.device)
                gen.manual_seed((s+i)%(2**63-1))
                target=p.view(-1);source=w.view(-1)
                for j in range(0,p.numel(),BLOCK):
                    v=source[j:j+BLOCK].to(device=p.device,dtype=torch.float32,copy=True)
                    if alpha:
                        z=torch.randn(v.shape,device=p.device,dtype=torch.float32,generator=gen)
                        if diagnostic and j==0:
                            sumz+=float(z.sum());sumz2+=float(z.square().sum());nz+=z.numel()
                        # Never perturb the previous realization.
                        v.mul_(z.mul_(alpha).add_(1.0))
                    target[j:j+BLOCK].copy_(v)
        if diagnostic and nz:
            return {"n":nz,"mean_z":sumz/nz,"std_z":math.sqrt(max(0.,sumz2/nz-(sumz/nz)**2))}
class NumericalFailure(RuntimeError):pass
class Vision:
    def __init__(self,name,dev,path,rev):
        import torch,timm
        from timm.data import resolve_model_data_config,create_transform
        self.name=name;self.dev=dev
        ck=ALL[name][1]
        self.model=timm.create_model(ck,pretrained=False,checkpoint_path=str(path/"model.safetensors")).eval()
        cfg=resolve_model_data_config(self.model)
        self.ds=old.find_imagenet(create_transform(**cfg,is_training=False))
        if len(self.ds)!=50000 or len(self.ds.classes)!=1000:raise RuntimeError("ImageNet size mismatch")
        groups=[[] for _ in range(1000)]
        for i,y in enumerate(self.ds.targets):groups[y].append(i)
        if any(len(g)!=50 for g in groups):raise RuntimeError("ImageNet class counts mismatch")
        r=random.Random(20261201);self.idx=sorted(i for g in groups for i in r.sample(g,5))
        manifest=[str(Path(self.ds.samples[i][0]).relative_to(self.ds.root)) for i in self.idx]
        self.manifest=old.digest(manifest)
        if self.manifest!=IMG_HASH:raise RuntimeError("frozen ImageNet manifest mismatch")
        atom(ART/(name+"_manifest.json"),{"samples":manifest,"sha256":self.manifest,"class_to_idx":self.ds.class_to_idx,"data_config":cfg})
        self.pert=Perturb(self.model,dev)
        self.batch=16 if name=="evagiant" else 32
        self.cache=None
    def eval(self,full=False):
        import torch
        from torch.utils.data import DataLoader,Subset
        # Cache CPU half inputs only, freeing GPU for weights and activations.
        batches=self.cache if not full and self.cache is not None else DataLoader(self.ds if full else Subset(self.ds,self.idx),batch_size=self.batch,shuffle=False,num_workers=4)
        c=n=0;new=[]
        with torch.inference_mode():
            for x,y in batches:
                check()
                if not full and self.cache is None:
                    x=x.half();new.append((x,y))
                z=self.model(x.to(self.dev,dtype=torch.float16))
                if not bool(torch.isfinite(z).all()):raise NumericalFailure("nonfinite vision logits")
                c+=int((z.argmax(1)==y.to(self.dev)).sum());n+=y.numel()
        if not full and self.cache is None:self.cache=new
        return {"score":c/n,"correct":c,"total":n}
class LLM:
    def __init__(self,name,dev,path,rev):
        import torch
        from transformers import AutoTokenizer,AutoModelForCausalLM
        from datasets import load_dataset
        from huggingface_hub import hf_hub_download
        self.name=name;self.dev=dev
        tok=AutoTokenizer.from_pretrained(str(path),trust_remote_code=False)
        self.model=AutoModelForCausalLM.from_pretrained(str(path),dtype="auto",trust_remote_code=False,use_safetensors=True).eval()
        ds=load_dataset("Salesforce/wikitext","wikitext-2-raw-v1",split="test")
        text="\n\n".join(ds["text"])
        # Anchor common raw-text prefix at the old Qwen token boundary.
        qrev=json.loads((ART/"qwen_reference_tokenizer.json").read_text())["revision"]
        qt=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B",revision=qrev,trust_remote_code=False)
        ref=qt(text,add_special_tokens=False,return_offsets_mapping=True)
        expected=ref["input_ids"][:8192]
        if old.digest(expected)!=QWEN_HASH:raise RuntimeError("frozen Qwen token manifest mismatch")
        end=ref["offset_mapping"][8191][1]
        common=text[:end]
        ids=tok(text,add_special_tokens=False,return_tensors="pt")["input_ids"][0]
        self.full=ids
        if name.startswith("qwen") or name=="control_qwen":
            self.sub=ids[:8192]
            if old.digest(self.sub.tolist())!=QWEN_HASH:raise RuntimeError("Qwen family token IDs differ from A2")
        else:
            self.sub=tok(common,add_special_tokens=False,return_tensors="pt")["input_ids"][0]
        self.manifest=old.digest(self.sub.tolist())
        self.text_hash=hashlib.sha256(common.encode()).hexdigest()
        self.bytes=len(common.encode())
        atom(ART/(name+"_manifest.json"),{"token_ids":self.sub.tolist(),"sha256":self.manifest,"full_tokens":ids.numel(),"window":512,"text_sha256":self.text_hash,"common_text_bytes":self.bytes,"dataset":"Salesforce/wikitext wikitext-2-raw-v1 test","dataset_fingerprint":ds._fingerprint,"tokenizer_revision":rev,"reference_tokenizer_revision":qrev,"metric":"inverse perplexity; disjoint 512-token windows; first token excluded"})
        self.pert=Perturb(self.model,dev)
    def eval(self,full=False):
        import torch
        import torch.nn.functional as F
        ids=self.full if full else self.sub
        nll=0.;n=0
        with torch.inference_mode():
            for i in range(0,len(ids),512):
                check();x=ids[i:i+512].to(self.dev).unsqueeze(0)
                if x.shape[1]<2:continue
                # Standard model forward retains architectural output semantics.
                logits=self.model(input_ids=x,use_cache=False).logits[0,:-1]
                # Bound FP32 cross-entropy temporary allocations.
                for j in range(0,logits.shape[0],64):
                    z=logits[j:j+64].float()
                    loss=F.cross_entropy(z,x[0,j+1:j+1+z.shape[0]],reduction="sum")
                    val=float(loss)
                    if not math.isfinite(val):raise NumericalFailure("nonfinite NLL")
                    nll+=val
                n+=x.shape[1]-1
                del logits
        avg=nll/n
        return {"score":math.exp(-avg),"nll_sum":nll,"mean_nll":avg,"scored_tokens":n,"perplexity":math.exp(avg) if avg<700 else None,"bits_per_source_byte":nll/(math.log(2)*self.bytes) if not full else None}
def aggregate(name,rows,b):
    out={}
    for a in LEVELS:
        rr=[r for r in rows if r["sigma_pct"]==a];v=[r["score"] for r in rr]
        if not v:continue
        finite=[r["score"] for r in rr if r["status"]=="ok"]
        out[str(a)]={"n":len(v),"complete":len(v)==TRIALS and name in PLAN,"minimum":min(v),"normalized_minimum":min(v)/b,"mean":statistics.mean(v),"median":statistics.median(v),"std":statistics.stdev(v) if len(v)>1 else 0.,"numeric_failures":len(v)-len(finite),"finite_only_minimum":min(finite) if finite else None,"yield":{str(t):sum(x>=b*t/100 for x in v)/len(v) for t in (70,80,90,95,99)}}
    atom(ART/(name+"_summary.json"),{"model":name,"baseline_subset":b,"levels":out,"timestamp":time.time()})
def run(name,dev):
    import torch
    kind,ck,size=ALL[name];t=time.monotonic()
    log("PREP",name,ck)
    # Downloads may proceed concurrently; only CPU staging is serialized.
    repo=ck if kind=="llm" else "timm/"+ck
    path,rev,bytes_=snapshot(name,repo)
    with open(CACHE/"prepare.lock","a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        check()
        if mem_available()<max(10*1024**3,bytes_*2+6*1024**3):
            raise RuntimeError("insufficient available CPU RAM for checkpoint staging")
        m=LLM(name,dev,path,rev) if kind=="llm" else Vision(name,dev,path,rev)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    # Adaptive vision batch size only before baseline or noisy trials.
    while True:
        try:
            b=m.eval();break
        except torch.cuda.OutOfMemoryError:
            if kind!="vision" or m.batch<=1:raise
            m.cache=None;m.batch=max(1,m.batch//2);gc.collect();torch.cuda.empty_cache()
            log("PREFLIGHT_BATCH_REDUCE",name,m.batch)
    if not math.isfinite(b["score"]) or b["score"]<=0 or (kind=="vision" and b["score"]<.5):
        raise RuntimeError("clean subset sanity floor")
    # Check full clean baseline, immutable-source restoration, and sample noise moments.
    full=m.eval(full=True)
    if not math.isfinite(full["score"]) or full["score"]<=0 or (kind=="vision" and full["score"]<.5):
        raise RuntimeError("clean full sanity floor")
    moments=m.pert.apply(.1,old.seed(name,10,0),diagnostic=True)
    m.pert.apply(0,0)
    restored=m.eval()
    if not math.isclose(restored["score"],b["score"],rel_tol=1e-5,abs_tol=1e-7):
        raise RuntimeError("sigma=0 restoration mismatch")
    if not moments or abs(moments["mean_z"])>.02 or abs(moments["std_z"]-1)>.02:
        raise RuntimeError("Gaussian moment preflight failed")
    ctrl=None
    if name in CONTROLS:
        ref=.04929000740874155 if kind=="llm" else .8474
        ctrl={"frozen_subset_score":ref,"relative_delta":b["score"]/ref-1,"within_0p5_percent":abs(b["score"]/ref-1)<=.005}
    atom(ART/(name+"_baseline.json"),{"model":name,"checkpoint":ck,"revision":rev,"dataset":"ImageNet-1K val" if kind=="vision" else "WikiText-2 raw test","metric":"top1" if kind=="vision" else "inverse perplexity","full":full["score"],"subset":b["score"],"full_metrics":full,"subset_metrics":b,"subset_size":5000 if kind=="vision" else int(m.sub.numel()),"manifest_sha256":m.manifest,"total_parameters":m.pert.total,"perturbed_parameters":m.pert.count,"parameters":m.pert.mask,"excluded_parameters":m.pert.excluded,"precision":"FP16 inference; FP32 relative Gaussian blocks; native checkpoint CPU source","block_elements":BLOCK,"gpu":str(dev),"batch":getattr(m,"batch",1),"noise_preflight":moments,"zero_restore_score":restored["score"],"control_comparison":ctrl,"peak_gpu_bytes":torch.cuda.max_memory_allocated(dev),"setup_seconds":time.monotonic()-t})
    log("BASELINE",name,full["score"],b["score"],m.pert.count,"peak",torch.cuda.max_memory_allocated(dev))
    raw=ART/(name+"_raw.jsonl")
    rows=[json.loads(x) for x in raw.read_text().splitlines() if x.strip()] if raw.exists() else []
    done={(r["sigma_pct"],r["trial"]) for r in rows}
    if len(done)!=len(rows):raise RuntimeError("duplicate existing rows")
    if any(r["manifest_sha256"]!=m.manifest or r.get("revision")!=rev or r.get("baseline_subset")!=b["score"] for r in rows):raise RuntimeError("resume provenance mismatch")
    count=3 if name in CONTROLS else TRIALS
    for a in LEVELS:
        for k in range(count):
            if (a,k) in done:continue
            check();s=old.seed({"control_qwen":"qwen","control_vit":"vit"}.get(name,name),a,k);tick=time.monotonic();torch.cuda.reset_peak_memory_stats(dev)
            m.pert.apply(a/100,s)
            torch.cuda.synchronize(dev);pert_secs=time.monotonic()-tick
            try:
                result=m.eval();status="ok";reason=None
            except NumericalFailure as e:
                # Preserve nonfinite trials as flagged conservative functional failures, not missing data.
                result={"score":0.};status="numeric_failure";reason=str(e)
            row={"model":name,"sigma_pct":a,"trial":k,"seed":s,"score":result["score"],"seconds":time.monotonic()-tick,"perturb_seconds":pert_secs,"manifest_sha256":m.manifest,"baseline_subset":b["score"],"revision":rev,"status":status,"reason":reason,"peak_gpu_bytes":torch.cuda.max_memory_allocated(dev),**result}
            with raw.open("a") as f:f.write(json.dumps(row,allow_nan=False)+"\n");f.flush();os.fsync(f.fileno())
            rows.append(row);done.add((a,k))
            if k==0 or k%5==4 or k==count-1:
                aggregate(name,rows,b["score"]);log("PROGRESS",name,a,k+1,len(rows),row["score"],status,"secs",round(row["seconds"],2))
            if k==0:
                atom(ART/(name+"_pilot.json"),{"model":name,"trials":[r for r in rows if r["trial"]==0],"estimated_300_trial_gpu_hours":statistics.mean(r["seconds"] for r in rows if r["trial"]==0)*300/3600})
        aggregate(name,rows,b["score"])
    del m
def smoke_test(dev):
    import torch
    from torch import nn
    # Test ordinary Linear/Conv and tied embeddings using exact CPU pristine values.
    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear=nn.Linear(256,128,bias=True)
            self.conv=nn.Conv2d(2,4,3)
            self.embedding=nn.Embedding(128,256)
            self.head=nn.Linear(256,128,bias=False)
            self.head.weight=self.embedding.weight
    m=Toy().eval()
    original={n:p.detach().clone() for n,p in named_all(m)}
    pt=Perturb(m,dev)
    assert m.head.weight is m.embedding.weight
    assert pt.count==256*128+4*2*3*3+128*256
    assert all(w.device.type=="cpu" for _,p,w in pt.items)
    pt.apply(.1,123456)
    first=[p.detach().clone() for _,p,w in pt.items]
    assert any(not torch.equal(p,original[n].to(dev,dtype=torch.float16)) for n,p,w in pt.items)
    pt.apply(.3,54321)
    pt.apply(.1,123456)
    assert all(torch.equal(p,a) for (_,p,w),a in zip(pt.items,first))
    pt.apply(0,0)
    assert all(torch.equal(p,original[n].to(dev,dtype=torch.float16)) for n,p in named_all(m))
    assert all(torch.equal(w,original[n]) for n,p,w in pt.items)
    atom(ART/("smoke_gpu"+str(dev.index)+".json"),{"passed":True,"gpu":str(dev),"tests":["eligible_count","tied_alias","same_seed_repeat","restore_all_parameters","cpu_pristine_unchanged"],"timestamp":time.time()})
    log("SMOKE_PASS",dev)
def worker(gpu,names):
    import torch
    dev=old.init_torch(gpu)
    smoke_test(dev)
    for n in names:
        try:
            check();run(n,dev)
        except Exception as e:
            log("BLOCKED",n,repr(e));atom(ART/(n+"_error.json"),{"model":n,"error":repr(e),"traceback":traceback.format_exc(),"timestamp":time.time()})
        finally:
            gc.collect();torch.cuda.empty_cache()
def main():
    if len(sys.argv)>1 and sys.argv[1]=="worker":
        worker(int(sys.argv[2]),sys.argv[3:]);return
    os.environ.update({"NICE_DEADLINE":str(time.time()+23.75*3600),"HF_HOME":str(JOB.parent/"nice-weight-variation-plan-a3-20261202-v10"/"benchmark-cache/huggingface"),"HF_HUB_ETAG_TIMEOUT":"60","HF_HUB_DOWNLOAD_TIMEOUT":"120","HF_DATASETS_CACHE":str(JOB.parent/"nice-weight-variation-plan-a-20261201-v11"/"benchmark-cache/huggingface/datasets"),"PIP_CACHE_DIR":str(CACHE/"pip"),"TOKENIZERS_PARALLELISM":"false","TRITON_CACHE_DIR":str(CACHE/"triton"),"TORCHINDUCTOR_CACHE_DIR":str(CACHE/"inductor"),"XDG_CACHE_HOME":str(CACHE/"xdg"),"TORCH_HOME":str(CACHE/"torch")})
    py=old.setup()
    subprocess.run([str(py),"-m","py_compile",__file__],check=True)
    # Run setup in the known benchmark venv; resolve tokenizer once, then workers reuse it.
    atom(ART/"plan.json",{"version":"A3.1.1","phase":"I","models":PLAN,"controls":CONTROLS,"levels":LEVELS,"trials_per_level":TRIALS,"control_trials_per_level":3,"deadline_unix":old.deadline(),"initial_budget_hours":12,"max_wall_hours":24,"source_cache_job":"nice-weight-variation-plan-a3-20261202-v10","control_gate":True,"variation":"static relative Gaussian; same A2 eligible module types; per-tensor seeds plus chunked generation","imagenet_manifest":IMG_HASH,"qwen_manifest":QWEN_HASH,"code_commit":os.environ.get("COTS_GIT_COMMIT")})
    subprocess.run([str(py),"-u",__file__,"prepare"],check=True)
    # Gate all costly large-model work on successful controls on both GPUs.
    controls=[subprocess.Popen([str(py),"-u",__file__,"worker","0","control_qwen"]),subprocess.Popen([str(py),"-u",__file__,"worker","1","control_vit"])]
    for p in controls:p.wait()
    outcomes={}
    for n in CONTROLS:
        f=ART/(n+"_summary.json");b=ART/(n+"_baseline.json")
        outcomes[n]=bool(f.is_file() and b.is_file() and all(json.loads(f.read_text())["levels"].get(str(a),{}).get("n")==3 and json.loads(f.read_text())["levels"].get(str(a),{}).get("numeric_failures")==0 for a in LEVELS) and json.loads(b.read_text())["control_comparison"]["within_0p5_percent"])
    atom(ART/"control_gate.json",{"passed":all(outcomes.values()),"controls":outcomes,"timestamp":time.time()})
    if not all(outcomes.values()):raise RuntimeError("control gate failed; no large-model runs started")
    schedules=[[0,["qwen7b","qwen14b","qwen3b","qwen1p5b","olmo13b"]],[1,["convnextxxl","vitlarge","vithuge","evagiant","mistral12b"]]]
    procs=[subprocess.Popen([str(py),"-u",__file__,"worker",str(gpu),*names]) for gpu,names in schedules]
    initial=time.time()+12*3600;reported=False
    while any(p.poll() is None for p in procs):
        if not reported and time.time()>=initial:
            reported=True;log("INITIAL_12H_BUDGET_REACHED","continuing within approved 24h cap")
        if time.time()>old.deadline():break
        time.sleep(5)
    for p in procs:
        if p.poll() is None:p.terminate()
    for p in procs:
        try:p.wait(timeout=30)
        except subprocess.TimeoutExpired:p.kill();p.wait()
    completed={}
    for n in PLAN:
        f=ART/(n+"_summary.json")
        completed[n]=sum(int(v["complete"]) for v in json.loads(f.read_text())["levels"].values()) if f.exists() else 0
    atom(ART/"completion.json",{"completed_levels":completed,"all_complete":all(v==3 for v in completed.values()),"timestamp":time.time(),"worker_returncodes":[p.returncode for p in procs]})
    log("COMPLETION",completed)
    if not all(v==3 for v in completed.values()):sys.exit(2)
def prepare():
    from huggingface_hub import HfApi,snapshot_download
    import torch
    repo="Qwen/Qwen2.5-0.5B"
    prior=JOB.parent/"nice-weight-variation-plan-a3-20261202-v10"/"artifacts/qwen_reference_tokenizer.json"
    rev=json.loads(prior.read_text())["revision"] if prior.is_file() else HfApi().model_info(repo,timeout=60).sha
    if not rev:raise RuntimeError("reference tokenizer revision unavailable")
    snapshot_download(repo,revision=rev,allow_patterns=["*.json","*.txt","*.model","*.tiktoken"],max_workers=2)
    atom(ART/"qwen_reference_tokenizer.json",{"repo":repo,"revision":rev})
    atom(ART/"environment.json",{"python":sys.version,"packages":{d.metadata["Name"]:d.version for d in importlib.metadata.distributions() if d.metadata["Name"]},"torch":torch.__version__,"cuda":torch.version.cuda,"gpu":[{"name":torch.cuda.get_device_name(i),"total_bytes":torch.cuda.get_device_properties(i).total_memory} for i in range(torch.cuda.device_count())],"mem_available_bytes":mem_available(),"disk_free_bytes":shutil.disk_usage(CACHE).free,"nvidia_smi":subprocess.check_output(["nvidia-smi"],text=True)})
    if torch.cuda.device_count()<2:raise RuntimeError("expected two CUDA GPUs")
if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="prepare":prepare()
    else:main()
