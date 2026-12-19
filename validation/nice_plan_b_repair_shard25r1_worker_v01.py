#!/usr/bin/env python3
"""Shard25 isolated adapter repairs, checkpoint/metric gates, no shared venv changes."""
import os,sys,time,traceback,subprocess,importlib.metadata as md
from pathlib import Path
import nice_plan_b_v12 as b
import nice_plan_b_repair_shard24_worker_v01 as r
import nice_plan_b_expansion_worker_v01 as ex
import nice_plan_b_campaign_shard25r1_worker_v01 as cw
import nice_plan_b_readyfirst_shard19_worker_v01 as rw
import nice_et_campaign_extra_v01 as extra
import nice_et_shard25_datasets_v01 as data
AUDIO=("ast",)+extra.AUDIO
ADE=("mask2former","segformerb0","segformerb5","upernet")
NLP=("modernbert","t5")
SCREEN=("qwen35_4b","qwen35_9b")
V5=SCREEN+("siglip2",)
NEW=("levit","coat")+AUDIO+ADE+("depthanything",)+NLP+V5
TARGET=set(r.TARGET)|set(NEW)
DEPS=b.JOB/"isolated-repair-deps"
ACTIVE=None
def read(p,default=None):
    try:return b.read(p)
    except (OSError,ValueError):return default
def depcheck(group,target,code,packages):
    env=os.environ.copy();env["PYTHONPATH"]=str(target)+os.pathsep+env.get("PYTHONPATH","")
    env["CUDA_VISIBLE_DEVICES"]="";env["PIP_DISABLE_PIP_VERSION_CHECK"]="1"
    log=b.JOB/("deps-"+group+".log")
    with log.open("ab") as f:
        args=[sys.executable,"-c",code]
        p=subprocess.run(args,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=90)
        if p.returncode==0:return {"state":"ready","installed":False}
        target.mkdir(parents=True,exist_ok=True)
        p=subprocess.run([sys.executable,"-m","pip","install","--only-binary=:all:","--target",str(target),*packages],env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1200)
        if p.returncode:return {"state":"failed","returncode":p.returncode}
        p=subprocess.run(args,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=120)
        return {"state":"ready" if p.returncode==0 else "failed","returncode":p.returncode,"installed":True}
def dependencies():
    specs={
        "audio":("import soundfile,pyarrow; print(soundfile.__version__)",["--no-deps","soundfile==0.13.1","cffi==1.17.1","pycparser==2.22"]),
        "depth":("import h5py,numpy; print(h5py.__version__)",["--no-deps","h5py==3.12.1"]),
        "v5":("import transformers; assert transformers.__version__=='5.20.2'; from transformers import AutoConfig,AutoModelForCausalLM,Siglip2Model; print(transformers.__version__)",["transformers==5.20.2"])}
    status={k:{"state":"pending"} for k in specs}
    def save():b.atom(b.ART/"repair_dependencies.json",{"timestamp":time.time(),"groups":status,"shared_environment_modified":False})
    save()
    for group,(code,pkgs) in specs.items():
        status[group]["state"]="running";save()
        try:status[group]=depcheck(group,DEPS/group,code,pkgs)
        except (OSError,subprocess.SubprocessError) as e:status[group]={"state":"failed","error_type":type(e).__name__}
        save()
def runtime():
    packages=("torch","timm","transformers","tokenizers","huggingface_hub","soundfile","h5py","numpy","pyarrow")
    out={}
    for n in packages:
        try:out[n]=md.version(n)
        except md.PackageNotFoundError:out[n]=None
    return out
def levit_mask():
    old=b.masks
    def audited(model):
        es,aliases,excluded,unknown=old(model);allowed=[]
        for key in unknown:
            parent,_,leaf=key.rpartition(".");mod=model.get_submodule(parent)
            if leaf=="attention_biases" and type(mod).__name__.lower() in ("attention","attentionsubsample") and hasattr(mod,"attention_bias_idxs"):
                allowed.append(key)
        for e in excluded:
            if e["name"] in allowed:e["reason"]="candidate_fixed_relative_position_bias"
        b.emit("levit","parameter_policy",{"policy":"relative attention positional bias held fixed; candidate only","excluded_special":allowed,"remaining_unknown":[x for x in unknown if x not in allowed]})
        return es,aliases,excluded,[x for x in unknown if x not in allowed]
    b.masks=audited
def coat_vision(n,p,dev,probe):
    import torch,timm
    from safetensors.torch import load_file
    sel=b.read(p/"selection.json");meta=b.read(p/"extra_checkpoint.json")
    if meta["repo"]!=sel["repo"]:raise RuntimeError("CoaT repository mismatch")
    cfg=timm.get_pretrained_cfg(sel["tag"])
    if cfg.num_classes!=1000 or cfg.hf_hub_id!=sel["repo"]:raise RuntimeError("CoaT class layout mismatch")
    path=Path(meta["path"]);safe="model.safetensors" in meta["files"];name="model.safetensors" if safe else "pytorch_model.bin"
    f=path/name
    if not f.is_file() or b.sha(f)!=meta["files"].get(name):raise RuntimeError("CoaT checkpoint hash mismatch")
    fn=timm.create_model
    def local(arch,*args,**kw):
        if arch!=sel["tag"]:raise RuntimeError("unexpected CoaT model")
        kw["pretrained"]=False;m=fn(arch,*args,**kw)
        if safe:sd=load_file(str(f))
        else:
            from packaging.version import Version
            if Version(torch.__version__.split("+")[0])<Version("2.6.0"):raise RuntimeError("weights-only runtime too old")
            sd=torch.load(f,map_location="cpu",weights_only=True)
        if isinstance(sd,dict) and isinstance(sd.get("state_dict"),dict):sd=sd["state_dict"]
        if not isinstance(sd,dict) or any(not isinstance(k,str) or not isinstance(v,torch.Tensor) for k,v in sd.items()):raise RuntimeError("not an exact tensor state dict")
        m.load_state_dict(sd,strict=True);return m
    timm.create_model=local
    try:m=b.setup_legacy(n,dev,probe)
    finally:timm.create_model=fn
    if m.manifest!=b.read(ex.ORIGINAL/"models/resnet/baseline.json")["manifest_sha256"]:raise RuntimeError("ImageNet manifest drift")
    return m
def prep_sst(n,p):
    import torch
    meta=r.snapshot(b.REG[n]["checkpoint"],bin_ok=True)
    safe="model.safetensors" in meta["files"]
    if not safe and "pytorch_model.bin" not in meta["files"]:raise RuntimeError("unsupported classifier weight layout")
    b.atom(p/"sst_checkpoint.json",{"repo":meta["repo"],"revision":meta["revision"],"path":meta["path"],"safetensors":safe,"hashes":meta["files"]})
    m=cw.sst_model(n,torch.device("cpu"),True)
    b.atom(p/"ready.json",{"checkpoint":meta["repo"],"model_hash":m.pert.model_hash,"manifest_sha256":m.manifest,"revision":meta["revision"],"checkpoint_hash":b.digest(b.read(p/"sst_checkpoint.json"))})
def screen_qwen(n):
    # Qwen3.5 is hybrid attention/DeltaNet; screen architecture without downloading
    # multi-GB weights or silently excluding non-affine compute parameters.
    import torch,transformers
    from huggingface_hub import HfApi,hf_hub_download
    from transformers import AutoConfig,AutoModelForCausalLM
    repo=cw.CHECKPOINTS[n];info=HfApi().model_info(repo,files_metadata=True,timeout=60)
    if not info.sha:raise RuntimeError("Qwen revision missing")
    path=hf_hub_download(repo,"config.json",revision=info.sha)
    cfg=AutoConfig.from_pretrained(str(Path(path).parent),trust_remote_code=False,local_files_only=True)
    with torch.device("meta"):model=AutoModelForCausalLM.from_config(cfg,trust_remote_code=False)
    special=[{"name":name,"shape":list(p.shape)} for name,p in model.named_parameters() if any(k in name.lower() for k in ("a_log","dt_bias","conv1d","delta","linear_attn","ssm")) and not name.endswith((".weight",".bias"))]
    b.emit(n,"compatibility_screen",{"repo":repo,"revision":info.sha,"transformers":transformers.__version__,"model_type":cfg.model_type,"native_model":type(model).__name__,"parameters":sum(p.numel() for p in model.parameters()),"special_parameters":special,"state":"parameter_policy_review","no_weights_downloaded":True,"formal_rows_added":0})
def main():
    global ACTIVE
    if sys.argv[1:]==["--deps"]:dependencies();return
    if sys.argv[1:]==["--network"]:r.diag();return
    if sys.argv[1:]==["--self-test"]:
        assert len(set(NEW))==17 and set(SCREEN)<=set(NEW)
        assert set(ADE).isdisjoint(AUDIO)
        print("SHARD25_ISOLATION_POLICY_SELF_TEST_PASS",flush=True);return
    mode,n=sys.argv[1:3];ACTIVE=n;r.ACTIVE=n
    if n not in TARGET:raise RuntimeError("Shard25 allowlist violation")
    p=ex.CANDIDATE/"models"/n
    if mode=="compute":
        a=int(sys.argv[4]);gpu=int(sys.argv[3])
        if a not in ex.BASE or n in SCREEN:raise RuntimeError("unapproved GPU assignment")
        prior=read(p/"repair_runtime.json")
        if prior and prior["versions"]!=runtime():raise RuntimeError("isolated runtime changed since preparation")
    if n in SCREEN:
        if mode!="prepare":raise RuntimeError("Qwen not admitted to compute")
        if os.environ.get("ET_CACHE_ONLY")=="1":raise r.NetworkUnavailable("architecture metadata needs online access")
        screen_qwen(n);return
    if n in ("levit","coat"):
        if mode=="compute" and not b.read(p/"candidate_identity.json").get("repair_worker_sha256"):
            r.main();return
        if n=="levit":levit_mask()
        else:ex.vision=coat_vision
        extra.safe_snapshot=lambda repo:r.snapshot(repo,bin_ok=n=="coat")
        if mode=="prepare":
            ex.prepare(n)
            f=p/"candidate_identity.json";d=b.read(f)
            d["parameter_policy"]="fixed relative attention positional bias; candidate-only" if n=="levit" else "original B1.2 mask; weights-only tensor load or safetensors; candidate-only"
            d["repair_worker_sha256"]=b.sha(__file__);b.atom(f,d)
        else:
            d=b.read(p/"candidate_identity.json")
            if d.get("repair_worker_sha256")!=b.sha(__file__):raise RuntimeError("special repair worker provenance differs")
            ex.compute(n,gpu,a)
    elif n in ("mask2former","depthanything"):
        original=ex.make_cohort
        def cohort(name,p,model):
            if name=="mask2former":
                if model.config.num_labels!=150:raise RuntimeError("ADE checkpoint class mismatch")
                return data.mask_cohort()
            if name=="depthanything":return data.nyu_cohort()
            return original(name,p,model)
        ex.make_cohort=cohort
        r.main()
    elif n in ("segformerb0","segformerb5","upernet","t5"):
        rw.ade_manifest=data.ade_manifest
        rw.snapshot=lambda name:r.snapshot(rw.CHECKPOINTS[name],rw.FIXED.get(name))
        if mode=="prepare":rw.prepare(n)
        else:rw.compute(n,gpu,a)
    elif n in (*extra.AUDIO,"modernbert","siglip2"):
        extra.safe_snapshot=lambda repo:r.snapshot(repo)
        cw.prepare_sst=prep_sst
        if mode=="prepare":cw.prepare(n)
        else:cw.compute(n,gpu,a)
    else:r.main()
    # Inherited Shard24 identities/rows remain unchanged. New worker environment
    # is recorded on fresh preparations and checked identically for compute.
    if mode=="prepare" and (p/"candidate_identity.json").is_file():
        b.atom(p/"repair_runtime.json",{"versions":runtime(),"worker_sha256":b.sha(__file__),"timestamp":time.time()})
if __name__=="__main__":
    try:main()
    except Exception as e:
        if ACTIVE:b.emit(ACTIVE,sys.argv[1]+"_error",{"model":ACTIVE,"error_type":type(e).__name__,"traceback_locations":[{"file":Path(x.filename).name,"line":x.lineno,"function":x.name} for x in traceback.extract_tb(e.__traceback__)],"timestamp":time.time()})
        else:b.atom(b.ART/"repair_worker_error.json",{"error_type":type(e).__name__,"timestamp":time.time()})
        raise SystemExit(1)
