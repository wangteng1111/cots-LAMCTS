#!/usr/bin/env python3
"""Plan B V1.2, first 24h shard. Persistent block ledger; no A data modified."""
import os,sys,time,json,math,hashlib,random,statistics,shutil,subprocess,traceback,signal,socket,inspect
from pathlib import Path
import nice_weight_variation_plan_a2_v10 as old
import nice_weight_variation_plan_a3_v11 as large
import nice_weight_variation_plan_a31_v10 as a31
from nice_plan_b_v11_registry import REG
JOB,ART,CACHE=old.JOB,old.ART,old.CACHE
PREV=JOB.parent/"nice-et-b-v11-store"
STORE=JOB.parent/"nice-et-b-v12-store"
STORE.mkdir(exist_ok=True)
A1=JOB.parent/"nice-weight-variation-plan-a-20261201-v11"
A31=JOB.parent/"nice-weight-variation-plan-a31-20261202-v10"
A3=JOB.parent/"nice-weight-variation-plan-a3-20261202-v10"
HF_OLD=A1/"benchmark-cache/huggingface"
HF_BIG=A3/"benchmark-cache/huggingface"
BHF=STORE/"hf";BHF.mkdir(exist_ok=True)
TH=STORE/"torch";TH.mkdir(exist_ok=True)
LEVELS=(10,20,30,40,50,60,70,80,90,100)
TRIALS=1000;BLOCK=100;CHUNK=2**20;FLOOR=.1;BITS=10
LSB_FACTOR=2/(2**BITS-1)
SPEC={"version":"B1.2","relative":"sigma*abs(theta)*N(0,1)","floor":"independent U(-0.1*LSB,+0.1*LSB)","reference_bits":BITS,"reference_levels":2**BITS,"lsb":"2*max_abs_reference/(2**BITS-1); no actual quantization","weight_scale":"tensor max abs","bias_scale":"associated weight max abs; norm beta uses paired gamma max abs; MHA uses in_proj_weight or max across QKV","norm_scale_excluded":True,"static":True,"trials":TRIALS,"levels":LEVELS,"block":BLOCK,"precision":"FP16 inference; FP32 noise arithmetic; native pristine CPU","seed_version":"B-v1.2-20261203","score":"higher is better; inverse PPL for LLM"}
def atom(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);old.atom(p,x)
def read(p):return json.loads(Path(p).read_text())
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(8*1024**2),b""):h.update(b)
    return h.hexdigest()
def log(*a):print(*a,flush=True)
def seed(*x):return int(digest([SPEC["seed_version"],*x])[:15],16)
def md(n):
    p=STORE/"models"/n;p.mkdir(parents=True,exist_ok=True);return p
def emit(n,f,x):atom(ART/(n+"_"+f+".json"),x)
def syncfile(src,dst):
    dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True);tmp=dst.with_name(dst.name+".tmp")
    shutil.copyfile(src,tmp);os.replace(tmp,dst)
def model_digest(model):
    import torch
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        if not isinstance(v,torch.Tensor):raise RuntimeError("non-tensor model state: "+k)
        a=v.detach().cpu().contiguous()
        h.update(k.encode()+str(a.dtype).encode()+str(tuple(a.shape)).encode())
        h.update(a.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def max_abs(t):
    if t is None or t.numel()==0:return None
    v=t.detach().reshape(-1);q=0.
    for i in range(0,v.numel(),CHUNK):
        x=v[i:i+CHUNK].float();a=float(x.abs().max())
        if not math.isfinite(a):raise RuntimeError("nonfinite reference scale")
        q=max(q,a)
    return q
def masks(model):
    import torch
    from torch import nn
    from transformers.pytorch_utils import Conv1D
    affine=(nn.Linear,nn.Conv1d,nn.Conv2d,nn.Conv3d,nn.ConvTranspose1d,nn.ConvTranspose2d,nn.ConvTranspose3d,Conv1D)
    norms=(nn.LayerNorm,nn.GroupNorm,nn.modules.batchnorm._BatchNorm,nn.modules.instancenorm._InstanceNorm)
    entries=[];seen={};named=list(model.named_parameters(remove_duplicate=False))
    def add(n,p,kind,s,ref):
        if p is None:return
        if not isinstance(p,nn.Parameter):raise RuntimeError("not a Parameter: "+n)
        if s is None:raise RuntimeError("no max-absolute reference: "+n)
        if id(p) in seen:
            if seen[id(p)][2]!=kind:raise RuntimeError("shared weight/bias role conflict")
            return
        row=(n,p,kind,s,ref);entries.append(row);seen[id(p)]=row
    for name,m in model.named_modules():
        pref=name+"." if name else ""
        if isinstance(m,affine):
            w=m.weight;s=max_abs(w);add(pref+"weight",w,"weight",s,pref+"weight")
            add(pref+"bias",getattr(m,"bias",None),"bias",s,pref+"weight")
        elif isinstance(m,nn.MultiheadAttention):
            if m.in_proj_weight is not None:
                w=m.in_proj_weight;s=max_abs(w);add(pref+"in_proj_weight",w,"weight",s,pref+"in_proj_weight")
                add(pref+"in_proj_bias",m.in_proj_bias,"bias",s,pref+"in_proj_weight")
            else:
                ws=[getattr(m,k) for k in ("q_proj_weight","k_proj_weight","v_proj_weight")]
                for k,w in zip(("q_proj_weight","k_proj_weight","v_proj_weight"),ws):add(pref+k,w,"weight",max_abs(w),pref+k)
                s=max(max_abs(w) for w in ws)
                add(pref+"in_proj_bias",m.in_proj_bias,"bias",s,pref+"combined_qkv")
        elif isinstance(m,norms) or ("norm" in type(m).__name__.lower() and getattr(m,"bias",None) is not None):
            add(pref+"bias",getattr(m,"bias",None),"bias",max_abs(getattr(m,"weight",None)),pref+"weight (norm gamma)")
    aliases={}
    for n,p in named:aliases.setdefault(id(p),[]).append(n)
    embedding={id(m.weight) for m in model.modules() if isinstance(m,nn.Embedding)}
    excluded=[];unknown=[]
    for n,p in model.named_parameters():
        if id(p) in seen:continue
        key=n.lower()
        if id(p) in embedding:why="independent_embedding"
        elif any(x in key for x in ("pos_embed","position","relative_position","rel_pos","cls_token","class_token","reg_token","register_token","mask_token","dist_token","logit_scale","logit_bias","layer_scale","layerscale","gamma","beta","temperature")):why="excluded_positional_or_auxiliary"
        elif "norm" in key or "bn" in key or key.endswith("running_mean") or key.endswith("running_var"):why="normalization_scale_or_auxiliary"
        elif p.ndim>=2 or key.endswith(".bias") or key=="bias":why="unmapped";unknown.append(n)
        else:why="other_vector_or_scalar_excluded"
        excluded.append({"name":n,"shape":list(p.shape),"numel":p.numel(),"reason":why})
    return entries,aliases,excluded,unknown
class Noise:
    def __init__(self,model,dev=None):
        import torch
        if dev is None:dev=next(model.parameters()).device
        self.dev=dev
        entries,aliases,excluded,unknown=masks(model)
        if unknown:raise RuntimeError("unmapped compute parameter(s), adapter review required: "+str(unknown[:30]))
        if not entries:raise RuntimeError("empty eligible mask")
        self.model_hash=model_digest(model)
        before={n:p for n,p in model.named_parameters(remove_duplicate=False)}
        sources={n:p.detach().to("cpu",copy=True).contiguous() for n,p,_,_,_ in entries}
        if next(model.parameters()).device.type=="cpu" and dev.type=="cuda":
            model.to(device=dev,dtype=torch.float16).eval()
            if hasattr(model,"tie_weights"):model.tie_weights()
        dest=dict(model.named_parameters(remove_duplicate=False))
        self.items=[];self.mask=[]
        for n,p,k,s,ref in entries:
            a=aliases[id(p)]
            if len({id(dest[x]) for x in a})!=1:raise RuntimeError("changed alias semantics: "+n)
            q=dest[n]
            if not q.is_contiguous():raise RuntimeError("noncontiguous target: "+n)
            w=sources[n];self.items.append((n,q,w,k,s))
            self.mask.append({"name":n,"kind":k,"shape":list(q.shape),"numel":q.numel(),"source_dtype":str(w.dtype),"max_abs_reference":s,"reference_bits":BITS,"reference_lsb":LSB_FACTOR*s,"uniform_half_width":FLOOR*LSB_FACTOR*s,"reference":ref,"aliases":a})
        storage={}
        for n,q,_,_,_ in self.items:
            key=(str(q.device),q.untyped_storage().data_ptr())
            if key in storage and storage[key]!=id(q):raise RuntimeError("distinct eligible tensors share storage")
            storage[key]=id(q)
        self.excluded=excluded;self.count=sum(q.numel() for _,q,_,_,_ in self.items)
        self.total=sum(p.numel() for p in model.parameters())
        self.wcount=sum(q.numel() for _,q,_,k,_ in self.items if k=="weight")
        self.bcount=self.count-self.wcount;self.mask_hash=digest(self.mask)
    def apply(self,alpha,sw,sb,floor=True):
        import torch
        with torch.no_grad():
            for n,p,w,kind,s in self.items:
                old.check();base=sw if kind=="weight" else sb
                g=torch.Generator(device=p.device);g.manual_seed(seed(base,n,"relative"))
                u=torch.Generator(device=p.device);u.manual_seed(seed(base,n,"additive"))
                for j in range(0,p.numel(),CHUNK):
                    v=w.view(-1)[j:j+CHUNK].to(device=p.device,dtype=torch.float32,copy=True)
                    if alpha:
                        z=torch.randn(v.shape,device=p.device,dtype=torch.float32,generator=g)
                        v.mul_(z.mul_(alpha).add_(1.))
                    if floor and s:
                        v.add_(torch.rand(v.shape,device=p.device,dtype=torch.float32,generator=u).mul_(2).sub_(1),alpha=FLOOR*LSB_FACTOR*s)
                    p.view(-1)[j:j+CHUNK].copy_(v)
    def restore(self):self.apply(0,0,0,False)
class Probe:
    """CPU preparation records exact loaded state without performing inference."""
    def __init__(self,model):
        self.model_hash=model_digest(model)
        es,_,_,unknown=masks(model)
        if unknown:raise RuntimeError("unmapped compute parameter(s): "+str(unknown[:30]))
        if not es:raise RuntimeError("empty parameter mask")
def smoke(dev):
    import torch
    from torch import nn
    m=nn.Sequential(nn.Linear(256,128),nn.LayerNorm(128)).to(dev)
    with torch.no_grad():m[0].bias.zero_();m[1].bias.zero_();m[0].weight[0,0]=0
    pt=Noise(m);m.half();pt.restore()
    original=[p.detach().clone() for _,p,_,_,_ in pt.items]
    pt.apply(.2,123,456)
    a=[p.detach().clone() for _,p,_,_,_ in pt.items]
    assert m[0].bias.abs().sum()>0 and m[1].bias.abs().sum()>0
    assert m[0].weight[0].abs().sum()>0
    pt.apply(.3,999,888);pt.apply(.2,123,456)
    assert all(torch.equal(p,x) for (_,p,_,_,_),x in zip(pt.items,a))
    pt.restore();assert all(torch.equal(p,x) for (_,p,_,_,_),x in zip(pt.items,original))
    # Use FP32 targets to isolate pre-rounding noise law from FP16 representation.
    toy=nn.Linear(8,65536,bias=True).to(dev)
    with torch.no_grad():toy.weight.fill_(1.0);toy.bias.zero_()
    p2=Noise(toy);halfwidth=FLOOR*LSB_FACTOR
    p2.apply(0,111,222)
    u=toy.bias.detach().float()
    bs=float(u.std());bm=float(u.mean());bmax=float(u.abs().max())
    assert bmax<=halfwidth+1e-10 and bmax>.99*halfwidth
    assert abs(bs-halfwidth/math.sqrt(3))<.02*halfwidth and abs(bm)<.02*halfwidth
    bins=torch.histc(u,bins=10,min=-halfwidth,max=halfwidth).cpu().tolist()
    assert all(abs(x/u.numel()-.1)<.006 for x in bins)
    w=toy.weight.detach().float()-1.
    wmax=float(w.abs().max());wstd=float(w.std())
    assert wmax<=halfwidth+1e-7 and abs(wstd-halfwidth/math.sqrt(3))<.02*halfwidth
    p2.apply(.2,111,222)
    z=toy.weight.detach().float()-1.;sd=float(z.std());mu=float(z.mean())
    expected=math.sqrt(.2**2+halfwidth**2/3)
    assert abs(sd-expected)<.005 and abs(mu)<.005
    p2.restore()
    assert bool((toy.weight==1).all()) and bool((toy.bias==0).all())
    emit("gpu"+str(dev.index),"smoke",{"passed":True,"tests":["zero_bias_floor","independent_seed_replay","exact_restore","norm_beta","uniform_bound","uniform_histogram","uniform_variance","combined_variance"],"reference_max_abs":1.0,"reference_bits":BITS,"reference_lsb":LSB_FACTOR,"half_width":halfwidth,"zero_bias_error_mean":bm,"zero_bias_error_std":bs,"expected_uniform_std":halfwidth/math.sqrt(3),"zero_bias_max_abs_error":bmax,"uniform_histogram":bins,"weight_floor_std":wstd,"weight_floor_max_abs_error":wmax,"weight_error_mean":mu,"weight_error_std":sd,"expected_weight_error_std":expected,"timestamp":time.time()})
def setup_legacy(n,dev,probe=False):
    import torch,numpy as np
    old.torch=torch;old.np=np
    r=REG[n];old.PLAN[n]=(r["checkpoint"],r["cohort"],r.get("metric","top1"))
    old.MODELS[n]=872 if r["adapter"]=="legacy_bert" else 100 if r["adapter"] in ("legacy_yolo","legacy_detr","legacy_seg") else 5000
    old.Perturb=Probe if probe else Noise
    if r["adapter"]=="legacy_yolo":
        ck=STORE/"yolo"/r["checkpoint"];ck.parent.mkdir(exist_ok=True)
        if not ck.exists():
            for job in [PREV,*JOB.parent.glob("nice-weight-variation-plan-a*")]:
                for candidate in (job/"yolo"/r["checkpoint"],job/"src"/r["checkpoint"],job/"src/validation"/r["checkpoint"],job/r["checkpoint"]):
                    if candidate.is_file():shutil.copyfile(candidate,ck);break
                if ck.exists():break
        old.PLAN[n]=(str(ck),r["cohort"],"mAP50-95")
    if n=="dino":
        original=torch.hub.load
        def cached_hub(repo,*args,**kwargs):
            if repo=="facebookresearch/dinov2":
                candidates=list(TH.glob("hub/facebookresearch_dinov2*"))
                if candidates:
                    kwargs.pop("trust_repo",None);return original(str(candidates[0]),*args,source="local",**kwargs)
                if not probe:raise RuntimeError("DINO source not cached")
            return original(repo,*args,**kwargs)
        torch.hub.load=cached_hub
    cls={"legacy_vision":old.Vision,"legacy_bert":old.Bert,"legacy_clip":old.Clip,"legacy_yolo":old.Yolo,"legacy_detr":old.Detr,"legacy_seg":old.Seg}[r["adapter"]]
    return cls(n,dev)
def a3meta(n):
    for root in (A31/"artifacts",JOB.parent/"nice-weight-variation-plan-a3-20261202-v11"/"artifacts",A3/"artifacts"):
        p=root/(n+"_checkpoint.json")
        if p.is_file():return read(p)
    return None
def prep(n):
    import torch
    r=REG[n];p=md(n)
    if r["adapter"] in ("vision","llm"):
        a31.CANDIDATES[n]=(r["adapter"],r["checkpoint"],r.get("nominal_billion",0))
        a31.HF=HF_BIG;a31.READY=p
        a31.oldmeta=a3meta
        a31.download(n)
        d=read(p/(n+".json"));ck=read(ART/(n+"_checkpoint.json"))
        atom(p/"checkpoint.json",ck)
        d["checkpoint_hash"]=digest(ck)
    else:
        m=setup_legacy(n,torch.device("cpu"),True)
        d={"checkpoint":r["checkpoint"],"model_hash":m.pert.model_hash,"manifest_sha256":m.manifest}
        if r["adapter"]=="legacy_yolo":
            ck=Path(old.PLAN[n][0]);d["checkpoint_file_sha256"]=sha(ck)
        del m
    atom(p/"ready.json",d);emit(n,"ready",d)
    log("B_READY",n)
def offline():
    # Fail closed on unexpected compute-side IPv4/IPv6 network connections.
    connect=socket.socket.connect;connect_ex=socket.socket.connect_ex
    def guard(fn):
        def call(s,address):
            if s.family in (socket.AF_INET,socket.AF_INET6):raise RuntimeError("compute-side network forbidden")
            return fn(s,address)
        return call
    socket.socket.connect=guard(connect);socket.socket.connect_ex=guard(connect_ex)
class LLM:
    def __init__(self,n,dev,path,rev):
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        from datasets import load_from_disk
        self.name=n;self.dev=dev
        frozen=A31/"benchmark-cache/wikitext_frozen"
        ref=read(A31/"benchmark-cache/reference_path.json")
        ds=load_from_disk(str(frozen));text="\n\n".join(ds["text"])
        qt=AutoTokenizer.from_pretrained(ref["path"],local_files_only=True,trust_remote_code=False)
        t=qt(text,add_special_tokens=False,return_offsets_mapping=True)
        if old.digest(t["input_ids"][:8192])!=large.QWEN_HASH:raise RuntimeError("frozen text manifest mismatch")
        common=text[:t["offset_mapping"][8191][1]]
        tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
        self.model,info=AutoModelForCausalLM.from_pretrained(str(path),dtype="auto",trust_remote_code=False,use_safetensors=True,local_files_only=True,output_loading_info=True)
        if info.get("missing_keys") or info.get("mismatched_keys"):raise RuntimeError("checkpoint has missing/mismatched weights: "+str(info))
        self.model.eval()
        self.full=tok(text,add_special_tokens=False,return_tensors="pt")["input_ids"][0]
        self.sub=self.full[:8192] if n in ("qwen","qwen1p5b","qwen3b","qwen7b","qwen14b") else tok(common,add_special_tokens=False,return_tensors="pt")["input_ids"][0]
        if n in ("qwen","qwen1p5b","qwen3b","qwen7b","qwen14b") and old.digest(self.sub.tolist())!=large.QWEN_HASH:raise RuntimeError("Qwen2.5 frozen token IDs differ")
        self.manifest=old.digest(self.sub.tolist());self.bytes=len(common.encode())
        emit(n,"manifest",{"token_ids":self.sub.tolist(),"sha256":self.manifest,"text_sha256":hashlib.sha256(common.encode()).hexdigest(),"full_tokens":self.full.numel(),"window":512,"revision":rev,"dataset_fingerprint":ref["dataset_fingerprint"]})
        self.pert=Noise(self.model,dev)
    eval=large.LLM.eval
def build(n,dev):
    r=REG[n];d=read(md(n)/"ready.json")
    if r["adapter"] not in ("vision","llm"):
        m=setup_legacy(n,dev)
        if m.pert.model_hash!=d["model_hash"] or m.manifest!=d["manifest_sha256"]:raise RuntimeError("CPU preparation vs GPU loaded model/manifest mismatch")
        return m,d
    ck=read(md(n)/"checkpoint.json")
    if digest(ck)!=d["checkpoint_hash"]:raise RuntimeError("checkpoint metadata mismatch")
    # Revalidate sizes and exact hashes before loading; cached shards cannot change unnoticed.
    for f,x in ck["files"].items():
        q=Path(d["path"])/f
        if not q.is_file() or q.stat().st_size!=x["bytes"] or sha(q)!=x["sha256"]:raise RuntimeError("checkpoint file mismatch: "+f)
    emit(n,"checkpoint",ck)
    if r["adapter"]=="llm":return LLM(n,dev,Path(d["path"]),d["revision"]),d
    large.ALL[n]=("vision",r["checkpoint"],r.get("nominal_billion",0))
    large.Perturb=Noise
    if n=="swinlarge":
        import timm
        from safetensors.torch import load_file
        original=timm.create_model
        def load(name,*args,**kwargs):
            path=kwargs.pop("checkpoint_path",None);m=original(name,*args,**kwargs)
            if path:
                sd=load_file(path);target=m.state_dict()
                extra=[k for k in sd if k not in target]
                if any(not k.endswith((".relative_position_index",".attn_mask")) for k in extra):raise RuntimeError("unexpected non-derived checkpoint keys")
                for k in extra:sd.pop(k)
                m.load_state_dict(sd,strict=True)
                emit(n,"checkpoint_filter",{"dropped_derived_buffers":extra})
            return m
        timm.create_model=load
    return large.Vision(n,dev,Path(d["path"]),d["revision"]),d
class NumericFailure(RuntimeError):pass
def finite_hook(module,args,out):
    import torch
    # Only actual floating outputs, not internal masks or module inputs.
    def walk(x):
        if isinstance(x,torch.Tensor):
            if x.is_floating_point() and not bool(torch.isfinite(x).all()):raise NumericFailure("nonfinite model output")
        elif isinstance(x,dict):
            for k,v in x.items():
                if k in ("logits","pred_boxes","out","aux"):walk(v)
        elif isinstance(x,(tuple,list)):
            for v in x:walk(v)
    walk(out)
def evaluate(m,full=False):
    v=m.eval(full=full)
    v=v if isinstance(v,dict) else {"score":float(v)}
    if not math.isfinite(v["score"]):raise NumericFailure("nonfinite metric")
    return v
def all_rows(n,a):
    result=[]
    for f in sorted(md(n).glob("s%03d_b*.jsonl"%a)):
        result.extend(json.loads(x) for x in f.read_text().splitlines() if x.strip())
    return result
def summarize(n,a,b):
    rows=all_rows(n,a);v=[x["retention"] for x in rows]
    if not v:return
    if len({x["trial_id"] for x in rows})!=len(v) or len(v)>TRIALS:raise RuntimeError("duplicate or excess trial IDs")
    vv=sorted(v)
    def q(p):
        j=(len(vv)-1)*p;i=int(j);return vv[i]+(vv[min(i+1,len(vv)-1)]-vv[i])*(j-i)
    out={"n":len(v),"complete":len(v)==TRIALS,"minimum":min(x["score"] for x in rows),"normalized_minimum":min(v),"mean_retention":statistics.mean(v),"median_retention":statistics.median(v),"std_retention":statistics.stdev(v) if len(v)>1 else 0,"p001":q(.001),"p01":q(.01),"p05":q(.05),"numeric_failures":sum(x["status"]!="ok" for x in rows),"yield":{str(t):sum(x>=t/100 for x in v)/len(v) for t in (50,70,80,90,95,99)}}
    f=md(n)/"summary.json";s=read(f) if f.exists() else {"model":n,"baseline_subset":b,"levels":{}}
    s["levels"][str(a)]=out;s["timestamp"]=time.time();atom(f,s);emit(n,"summary",s)
def prior_baseline(n):
    ids=["nice-weight-variation-plan-a-20261201-v11","nice-weight-variation-plan-aplus-20261201-v10","nice-weight-variation-plan-a2-20261201-v10","nice-weight-variation-plan-a3-20261202-v11","nice-weight-variation-plan-a31-20261202-v10"]
    if n in ("yolov8","qwen"):ids=[ids[2]]+ids
    for j in ids:
        p=JOB.parent/j/"artifacts"/(n+"_baseline.json")
        if p.is_file() and n!="gpt2":
            return read(p),j
    return None,None
def run(n,gpu,a):
    import torch
    dev=old.init_torch(gpu);smoke(dev);offline()
    m,d=build(n,dev);pt=m.pert;pt.restore()
    hook=m.model.register_forward_hook(finite_hook)
    # A3 vision can adapt clean batch before recording any noisy rows.
    while True:
        try:b=evaluate(m);break
        except torch.cuda.OutOfMemoryError:
            if not hasattr(m,"batch") or m.batch<=1:raise
            m.cache=None;m.batch=max(1,m.batch//2);torch.cuda.empty_cache()
    if b["score"]<=0:raise RuntimeError("invalid clean baseline")
    previous,source=prior_baseline(n)
    if previous and previous.get("manifest_sha256")==m.manifest and previous.get("subset",0)>0:
        if abs(b["score"]/previous["subset"]-1)>.005:raise RuntimeError("A baseline mismatch >0.5% relative; review model and metric")
    p=md(n);bf=p/"baseline.json"
    if pt.count<=0:raise RuntimeError("empty perturbation coverage")
    meta={"model":n,"checkpoint":REG[n]["checkpoint"],"checkpoint_provenance":d,"model_state_sha256":pt.model_hash,"manifest_sha256":m.manifest,"mask_sha256":pt.mask_hash,"mask":pt.mask,"excluded":pt.excluded,"total_parameters":pt.total,"perturbed_weights":pt.wcount,"perturbed_biases":pt.bcount,"subset":b["score"],"subset_metrics":b,"precision":SPEC["precision"],"batch":getattr(m,"batch",None),"torch":torch.__version__,"cuda":torch.version.cuda,"gpu_model":torch.cuda.get_device_name(gpu),"spec_hash":digest(SPEC),"prior_run":source}
    if bf.exists():
        prev=read(bf)
        if any(prev.get(k)!=v for k,v in meta.items()):raise RuntimeError("resume provenance mismatch; preserve prior records")
        meta=prev
    else:
        full=evaluate(m,True)
        if full["score"]<=0:raise RuntimeError("invalid full baseline")
        meta["full"]=full["score"];meta["full_metrics"]=full
        if REG[n]["cohort"]=="ImageNet-1K val" and full["score"]<.45:raise RuntimeError("ImageNet baseline below floor")
        if REG[n]["adapter"]=="legacy_bert" and full["score"]<.8:raise RuntimeError("SST2 baseline below floor")
        if REG[n]["adapter"] in ("legacy_yolo","legacy_detr") and full["score"]<.15:raise RuntimeError("COCO baseline below floor")
        # Floor-only control, separate from formal trials. No baseline is ever contaminated.
        controls=[]
        for k in range(3):
            sw=seed(n,"floor",k,"w");sb=seed(n,"floor",k,"b")
            pt.apply(0,sw,sb)
            try:v=evaluate(m);status="ok"
            except (NumericFailure,large.NumericalFailure):v={"score":0.};status="numeric_failure"
            controls.append({"trial":k,"seed_weight":sw,"seed_bias":sb,"status":status,**v})
        pt.restore()
        if evaluate(m)["score"]!=b["score"]:raise RuntimeError("clean restoration score mismatch")
        atom(p/"floor_only.json",controls);emit(n,"floor_only",controls)
        atom(bf,meta)
    emit(n,"baseline",meta)
    prior_rows=all_rows(n,a);expected={x["trial_id"]:x for x in prior_rows}
    if len(expected)!=len(prior_rows):raise RuntimeError("duplicate prior trial IDs")
    for k,x in expected.items():
        if not 0<=k<TRIALS or x["seed_weight"]!=seed(n,a,k,"w") or x["seed_bias"]!=seed(n,a,k,"b") or x["mask_sha256"]!=pt.mask_hash or x["baseline_score"]!=b["score"]:raise RuntimeError("existing raw record provenance mismatch")
    log("B_BASELINE",n,a,b["score"],pt.wcount,pt.bcount,"resume",len(expected))
    for k in range(TRIALS):
        if k in expected:continue
        old.check();tick=time.monotonic();sw=seed(n,a,k,"w");sb=seed(n,a,k,"b")
        pt.apply(a/100,sw,sb)
        try:v=evaluate(m);status="ok";reason=None
        except (NumericFailure,large.NumericalFailure) as e:v={"score":0.};status="numeric_failure";reason=str(e)
        row={"experiment":"B1.2","model":n,"sigma_pct":a,"sigma_weight":a/100,"sigma_bias":a/100,"floor_pct_lsb":10,"floor_distribution":"uniform","reference_bits":BITS,"checkpoint_revision":d.get("revision"),"trial_id":k,"seed_weight":sw,"seed_bias":sb,"score":v["score"],"retention":v["score"]/b["score"],"baseline_score":b["score"],"mask_sha256":pt.mask_hash,"manifest_sha256":m.manifest,"model_state_sha256":pt.model_hash,"status":status,"reason":reason,"seconds":time.monotonic()-tick,"gpu":gpu,"job_id":JOB.name,**v}
        f=p/("s%03d_b%02d.jsonl"%(a,k//BLOCK))
        with f.open("a") as h:h.write(json.dumps(row,allow_nan=False)+"\n");h.flush();os.fsync(h.fileno())
        if (k+1)%25==0 or k==0:
            syncfile(f,ART/(n+"_"+f.name));summarize(n,a,b["score"])
            log("B_PROGRESS",n,a,k+1,round(row["retention"],6),status,"secs",round(row["seconds"],3))
    summarize(n,a,b["score"]);hook.remove()
def stop(p):
    if p.poll() is None:
        try:os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            p.wait()
def count(n,a):
    f=md(n)/"summary.json"
    # Count raw, not just published summary; tail survives stop.
    return sum(1 for f in md(n).glob("s%03d_b*.jsonl"%a) for line in f.open() if line.strip())
def main():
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
    plan={"spec":SPEC,"registry":REG,"candidates":len(REG),"code":os.environ.get("COTS_GIT_COMMIT"),"first_shard_wall_hours":23.5,"store":str(STORE)}
    emit("plan","registry",plan)
    p=STORE/"identity.json";identity={"spec_hash":digest(SPEC),"registry_hash":digest(REG),"engine_sha256":sha(__file__),"registry_source_sha256":sha(Path(__file__).with_name("nice_plan_b_v11_registry.py"))}
    if p.exists() and read(p)!=identity:raise RuntimeError("store identity mismatch; refuse mixed experiment versions")
    atom(p,identity)
    py=old.setup()
    subprocess.run([str(py),"-m","py_compile",__file__,str(Path(__file__).with_name("nice_plan_b_v11_registry.py"))],check=True)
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
    downloads={};gpus={};failed=set();last=0
    def launch(mode,n,gpu=None,a=None):
        en=os.environ.copy();r=REG[n]
        en["HF_HOME"]=str(HF_BIG if r["adapter"] in ("vision","llm") else HF_OLD)
        if mode=="prep":en["CUDA_VISIBLE_DEVICES"]=""
        else:en.update({"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","HF_DATASETS_OFFLINE":"1"})
        args=[str(py),"-u",__file__,mode,n]+([] if gpu is None else [str(gpu),str(a)])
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
                    if p.returncode==0 and (md(n)/"ready.json").exists():states[n]["state"]="ready"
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
                    legacy=[n for n in choices if REG[n]["adapter"].startswith("legacy")]
                    if legacy:choices=legacy
                n=choices[0];states[n].update(state="preparing",attempts=states[n]["attempts"]+1)
                downloads[i]={"model":n,"proc":launch("prep",n),"started":now};log("B_PREP_ASSIGN",i,n)
            for i in (0,1):
                if i in gpus:continue
                choices=[]
                for n in order:
                    if states[n]["state"]!="ready" or n in failed:continue
                    s=md(n)/"summary.json";done=read(s)["levels"] if s.exists() else {}
                    for a in LEVELS:
                        if done.get(str(a),{}).get("n",0)<TRIALS:
                            phase=(0 if REG[n]["origin"]!="new" else 1) if a<=30 else 2
                            choices.append((phase,a,order.index(n),n));break
                    else:states[n]["state"]="completed"
                if choices:
                    _,a,_,n=min(choices);states[n].update(state="running",gpu=i,sigma=a)
                    gpus[i]={"model":n,"sigma":a,"proc":launch("compute",n,i,a),"started":now};log("B_GPU_ASSIGN",i,n,a)
            if now-last>=30:
                sums={}
                for n in REG:
                    f=md(n)/"summary.json";v=read(f)["levels"] if f.exists() else {}
                    sums[n]={a:{"n":x["n"],"complete":x["complete"],"minimum_retention":x["normalized_minimum"]} for a,x in v.items()}
                total=sum(x["n"] for s in sums.values() for x in s.values())
                atom(ART/"scheduler_status.json",{"timestamp":now,"states":states,"levels":sums,"formal_rows_published":total,"candidates":len(REG),"pending_adapter":sum(x["state"]=="pending_adapter" for x in states.values()),"gpu":{str(i):{"model":x["model"],"sigma":x["sigma"],"rows":count(x["model"],x["sigma"]),"started":x["started"]} for i,x in gpus.items()},"prep":{str(i):{"model":x["model"],"started":x["started"]} for i,x in downloads.items()},"deadline":old.deadline()})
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
        atom(ART/"shard_completion.json",{"timestamp":time.time(),"states":states,"rows":totals,"formal_rows":sum(sum(x.values()) for x in totals.values()),"complete_models":sum(all(v==TRIALS for v in x.values()) for x in totals.values()),"continuation_store":str(STORE),"note":"B is multi-shard; this is not full experiment completion"})
        log("B_SHARD_END")
if __name__=="__main__":
    try:
        if len(sys.argv)==1:main()
        elif sys.argv[1]=="prep":prep(sys.argv[2])
        elif sys.argv[1]=="compute":run(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
        else:raise RuntimeError("unknown mode")
    except Exception as e:
        name=sys.argv[2] if len(sys.argv)>2 else "setup"
        emit(name,"error",{"mode":sys.argv[1] if len(sys.argv)>1 else "main","error":repr(e),"traceback":traceback.format_exc(),"timestamp":time.time()})
        log("B_ERROR",name,repr(e));raise
