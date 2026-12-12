#!/usr/bin/env python3
"""Post-shard08 CPU repair staging; no changes to B1.2 ledger or shared venv."""
import os,sys,json,time,subprocess,shutil,hashlib,traceback,fcntl
from pathlib import Path
JOB=Path(os.environ["COTS_JOB_DIR"]); ART=Path(os.environ["COTS_JOB_ARTIFACT_DIR"])
ROOT=JOB.parent; GLOBAL=ROOT/"nice-et-b-v12-store"
PREV=ROOT/"nice-error-tolerance-plan-b-20261211-v12-adaptive-shard08"
PY=ROOT/"nice-weight-variation-plan-a-20261201-v11"/"nice-venv/bin/python"
OLDHF=ROOT/"nice-weight-variation-plan-a-20261201-v11"/"benchmark-cache/huggingface"
BIGHF=ROOT/"nice-weight-variation-plan-a3-20261202-v10"/"benchmark-cache/huggingface"
DEPS=JOB/"repair-deps"; SRC=JOB/"repair-src"; STORE=JOB/"repair-store"
NAMES=("mistral7b","albert","repvit","convnextv2huge","swinv2base","detr","deeplab","nfnet","efficientformerv2","olmo3_7b","gemma3_1b","gemma2_2b","gemma2_9b","llama32_1b","llama32_3b","llama31_8b")
LLMS=set(NAMES[9:])|{"mistral7b"}
GATED=set(NAMES[10:])
SENSITIVE={"nfnet","efficientformerv2","detr"}
OVERRIDES={"convnextv2huge":"convnextv2_huge.fcmae_ft_in22k_in1k_384","repvit":"repvit_m1_5.dist_450e_in1k","olmo3_7b":"allenai/Olmo-3-1025-7B"}
def atom(p,d):
    p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+".tmp")
    t.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n"); os.replace(t,p)
def read(p):return json.loads(p.read_text())
def result(n,stage,**kw):
    atom(ART/(n+"_repair.json"),{"model":n,"stage":stage,"timestamp":time.time(),**kw})
def check_parent():
    d=read(PREV/"worker-exit.json")
    if d.get("returncode")!=0 or d.get("job_id")!=PREV.name:
        raise RuntimeError("shard08 did not exit cleanly; repair held")
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():continue
        try:args=(p/"cmdline").read_bytes().split(b"\0")
        except OSError:continue
        if any(x.startswith(os.fsencode(str(PREV/"src")+"/")) and x.endswith(b".py") for x in args):
            raise RuntimeError("shard08 worker still alive")
def stage_sources():
    SRC.mkdir(exist_ok=True)
    for p in Path(__file__).parent.glob("*.py"):
        if p.name!=Path(__file__).name:shutil.copyfile(p,SRC/p.name)
    p=SRC/"nice_plan_b_v12.py"; s=p.read_text()
    old='STORE=JOB.parent/"nice-et-b-v12-store"'
    assert s.count(old)==1
    s=s.replace(old,'STORE=JOB/"repair-store"')
    # FrozenBatchNorm is a registered buffer, not a trainable Parameter. No generic bypass.
    old='        if not isinstance(p,nn.Parameter):raise RuntimeError("not a Parameter: "+n)'
    new='''        if not isinstance(p,nn.Parameter):
            parent,_,leaf=n.rpartition(".")
            module=model.get_submodule(parent) if parent else model
            if type(module).__name__ in ("DetrFrozenBatchNorm2d","FrozenBatchNorm2d") and module._buffers.get(leaf) is p:
                return
            raise RuntimeError("not a Parameter: "+n)'''
    assert s.count(old)==1;s=s.replace(old,new)
    compile(s,str(p),"exec");p.write_text(s)
def child(n):
    # Entry script resides in the original worktree; force the isolated copy first.
    sys.path.insert(0,str(SRC))
    import torch
    import nice_plan_b_v12 as b
    from transformers import AutoTokenizer
    import importlib.metadata as im
    torch.set_num_threads(2)
    assert not torch.cuda.is_available(), "repair must not see a CUDA device"
    assert b.STORE.resolve()==STORE.resolve()
    assert Path(b.__file__).resolve().parent==SRC.resolve()
    r=b.REG[n]; original=r["checkpoint"]
    if n in OVERRIDES:r["checkpoint"]=OVERRIDES[n]
    chosen=r["checkpoint"]
    provenance={"original_checkpoint":original,"candidate_checkpoint":chosen,
                "engine_sha256":b.sha(Path(b.__file__)),"torch":torch.__version__,
                "transformers":im.version("transformers"),"timm":im.version("timm")}
    if n=="swinv2base" or n in ("repvit","convnextv2huge"):
        import timm
        arch=chosen.split(".")[0]
        available=timm.list_models(arch+"*",pretrained=True,include_tags=True)
        atom(ART/(n+"_timm_candidates.json"),{"original":original,"proposed":chosen,"available":available})
        if n=="swinv2base":
            # Do not silently substitute a different resolution or classifier.
            cfg=timm.get_pretrained_cfg(chosen)
            if cfg is None or cfg.num_classes!=1000:
                result(n,"checkpoint_review_required",**provenance,available=available,
                       reason="original checkpoint is not verified as an ImageNet-1K classifier")
                return
        if chosen not in available:raise RuntimeError("candidate tag not present in installed timm: "+chosen)
        cfg=timm.get_pretrained_cfg(chosen)
        if cfg is None or cfg.num_classes!=1000:raise RuntimeError("candidate checkpoint is not a 1000-class classifier")
    if n in ("albert","mistral7b"):
        original_tokenizer=AutoTokenizer.from_pretrained.__func__
        def fallback(cls,path,*args,**kwargs):
            try:return original_tokenizer(cls,path,*args,**kwargs)
            except (ValueError,AttributeError,ImportError):
                if n not in ("albert","mistral7b"):raise
                kwargs=dict(kwargs);kwargs["use_fast"]=False
                return original_tokenizer(cls,path,*args,**kwargs)
        AutoTokenizer.from_pretrained=classmethod(fallback)
    if n=="deeplab":
        from torchvision.datasets import VOCSegmentation
        voc=Path(os.environ.get("VOC_ROOT","/mnt/data/share/datasets"))
        try:ds=VOCSegmentation(str(voc),year="2012",image_set="val",download=False)
        except (RuntimeError,FileNotFoundError):
            result(n,"dataset_required",**provenance,root=str(voc));return
        if len(ds)!=1449:raise RuntimeError("VOC2012 validation count mismatch")
    if n in GATED:
        from huggingface_hub import hf_hub_download,HfApi
        info=HfApi().model_info(chosen,timeout=60)
        try:hf_hub_download(chosen,"config.json",revision=info.sha)
        except Exception as exc:
            result(n,"access_or_download_blocked",**provenance,error_type=type(exc).__name__);return
    if n=="mistral7b":
        src=GLOBAL/"models"/n; dst=b.md(n)
        for f in ("ready.json","checkpoint.json"):shutil.copyfile(src/f,dst/f)
        d=read(dst/"ready.json");ck=read(dst/"checkpoint.json")
        if b.digest(ck)!=d["checkpoint_hash"]:raise RuntimeError("Mistral metadata mismatch")
        for name,meta in ck["files"].items():
            f=Path(d["path"])/name
            if not f.is_file() or f.stat().st_size!=meta["bytes"] or b.sha(f)!=meta["sha256"]:
                raise RuntimeError("checkpoint integrity mismatch: "+name)
    elif n in SENSITIVE:
        # Audit candidate mask policies; never mark a changed scientific mask as B1.2 ready.
        class AuditProbe:
            def __init__(self,model):
                entries,aliases,excluded,unknown=b.masks(model)
                extra=[]
                for name,p in model.named_parameters():
                    if name.endswith(".gain") or name.endswith(".attention_biases"):
                        extra.append({"name":name,"shape":list(p.shape),"numel":p.numel(),
                                      "max_abs":b.max_abs(p),"type":name.rsplit(".",1)[-1]})
                atom(ART/(n+"_parameter_audit.json"),{"eligible":sum(p.numel() for _,p,_,_,_ in entries),
                    "unknown":unknown,"special_parameters":extra,"excluded":excluded,
                    "frozen_bn_buffers":[{"name":name,"shape":list(p.shape)} for name,p in model.named_buffers()
                    if name.endswith((".bias",".weight"))],"requires_policy_review":True})
                self.model_hash=b.model_digest(model)
        b.Probe=AuditProbe
        m=b.setup_legacy(n,torch.device("cpu"),True)
        result(n,"parameter_policy_review",**provenance,model_hash=m.pert.model_hash,manifest=m.manifest)
        return
    else:
        if n in LLMS:
            # Preserve prior exact revision for the same repo if a historical pin exists.
            p=GLOBAL/"models"/n/(n+"_pin.json")
            if p.is_file() and read(p).get("repo")==chosen:shutil.copyfile(p,b.md(n)/p.name)
        b.prep(n)
    if n in LLMS:
        d=read(b.md(n)/"ready.json")
        tok=AutoTokenizer.from_pretrained(d["path"],local_files_only=True,trust_remote_code=False)
        ids=tok("Deterministic tokenizer preflight.",add_special_tokens=False)["input_ids"]
        if not ids:raise RuntimeError("empty tokenizer result")
        result(n,"checkpoint_tokenizer_staged",**provenance,revision=d["revision"],
               tokenizer=type(tok).__name__,is_fast=bool(tok.is_fast),token_ids=ids,
               note="GPU model loading, full baseline, mask and restoration checks still required")
    else:
        result(n,"cpu_preflight_pass",**provenance,ready=read(b.md(n)/"ready.json"),
               note="not a formal B1.2 result; GPU baseline and restore gate still required")
def main():
    check_parent()
    if not PY.is_file():raise RuntimeError("benchmark python missing")
    with (GLOBAL/"adaptive_scheduler.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stage_sources()
        DEPS.mkdir(exist_ok=True);STORE.mkdir(exist_ok=True)
        env=os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",
                   OPENBLAS_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false",
                   HF_HUB_ETAG_TIMEOUT="60",HF_HUB_DOWNLOAD_TIMEOUT="120",
                   PYTHONPATH=os.pathsep.join([str(DEPS),str(SRC),str(GLOBAL/"python-deps"),env.get("PYTHONPATH","")]),
                   TORCH_HOME=str(STORE/"torch"),NICE_DEADLINE=str(time.time()+23*3600))
        for k in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","HF_DATASETS_OFFLINE"):env.pop(k,None)
        dep=subprocess.run([str(PY),"-c","import sentencepiece,google.protobuf"],env=env)
        if dep.returncode:
            dep=subprocess.run([str(PY),"-m","pip","install","--disable-pip-version-check","--no-deps","--target",str(DEPS),
                "sentencepiece>=0.2,<0.3","protobuf>=4.25,<7"],env=env,timeout=600)
        atom(ART/"dependency_status.json",{"returncode":dep.returncode,"isolated":True,"timestamp":time.time()})
        for n in NAMES:
            if time.time()>float(env["NICE_DEADLINE"])-180:break
            e=env.copy(); hf=BIGHF if n in LLMS else OLDHF
            e.update(HF_HOME=str(hf),HF_HUB_CACHE=str(hf/"hub"),HF_DATASETS_CACHE=str(OLDHF/"datasets"))
            result(n,"running")
            try:
                cap=min(5400,max(1,int(float(env["NICE_DEADLINE"])-time.time()-120)))
                p=subprocess.run([str(PY),"-u",__file__,"child",n],env=e,timeout=cap)
                if p.returncode and read(ART/(n+"_repair.json"))["stage"]=="running":result(n,"failed",returncode=p.returncode)
            except subprocess.TimeoutExpired:result(n,"timeout")
            states={k:read(ART/(k+"_repair.json"))["stage"] if (ART/(k+"_repair.json")).is_file() else "not_run" for k in NAMES}
            atom(ART/"repair_manifest.json",{"timestamp":time.time(),"states":states,"phase":"repair_staging","formal_rows_added":0})
        states={k:read(ART/(k+"_repair.json"))["stage"] if (ART/(k+"_repair.json")).is_file() else "not_run" for k in NAMES}
        atom(ART/"repair_manifest.json",{"timestamp":time.time(),"states":states,"phase":"finished","formal_rows_added":0,
             "note":"No repair result promoted to shared B1.2 store; review required."})
if __name__=="__main__":
    if len(sys.argv)>2 and sys.argv[1]=="child":
        n=sys.argv[2]
        try:child(n)
        except Exception as exc:
            result(n,"failed",error_type=type(exc).__name__,error=str(exc)[:2000],traceback=traceback.format_exc()[-8000:])
            raise
    else:main()
