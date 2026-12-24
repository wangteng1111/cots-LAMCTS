#!/usr/bin/env python3
"""Shard 29: vision only. Keep the original B1.2 engine and checkpoint loader."""
import os,sys,json,time,traceback,tempfile
from pathlib import Path
import nice_plan_b_v12 as b
import nice_plan_b_expansion_worker_v01 as ex

JOB_ID="nice-error-tolerance-plan-b-20261224-v12-adaptive-shard29"
if b.JOB.name!=JOB_ID:raise RuntimeError("29 identity mismatch")
import importlib.metadata as md
import nice_plan_b_shard13_worker_v01 as legacy
PREV=b.JOB.parent/"nice-error-tolerance-plan-b-20261223-v12-adaptive-shard28r2"
EXTEND=("coat","efficientformerv2","repvit","nfnet","deeplab","sam","swinv2base","clipl")

# Reuse the admitted 25R1 loader without importing its job-specific controller.
def runtime():
    packages=("torch","timm","transformers","tokenizers","huggingface_hub","soundfile","h5py","numpy","pyarrow")
    out={}
    for n in packages:
        try:out[n]=md.version(n)
        except md.PackageNotFoundError:out[n]=None
    return out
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

def batches_for(dataset,batch_size):
    from torch.utils.data import DataLoader
    return DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0,pin_memory=True)

class SerialVision(b.old.Vision):
    """Only the local ImageNet adapter changes. torch and timm retain their classes."""
    def eval(self,full=False):
        import torch
        from torch.utils.data import Subset
        if not full and self.cache is not None:
            return super().eval(full=False)
        dataset=self.ds if full else Subset(self.ds,self.idx)
        total=correct=0
        cached=[]
        with torch.inference_mode():
            for x,y in batches_for(dataset,self.batch):
                b.old.check()
                x=x.to(self.dev,dtype=torch.float16,non_blocking=True)
                y=y.to(self.dev,non_blocking=True)
                if not full:cached.append((x,y))
                pred=self.model(x).argmax(1)
                correct+=int((pred==y).sum())
                total+=y.numel()
        if total!=(50000 if full else 5000):raise RuntimeError("validation cohort length mismatch")
        if not full:self.cache=cached
        return correct/total

def run(n,gpu,a):
    if n not in EXTEND or gpu not in (0,1) or a not in ex.HIGH:raise RuntimeError("outside vision plan")
    p=ex.CANDIDATE/"models"/n
    if not (p/"baseline.json").is_file():raise RuntimeError("missing clean baseline")
    for level in ex.BASE:
        ids=[json.loads(l)["trial_id"] for f in p.glob("s%03d_b*.jsonl"%level) for l in f.read_text().splitlines() if l.strip()]
        if sorted(ids)!=list(range(b.TRIALS)):raise RuntimeError("incomplete base groups")
    saved=b.old.Vision
    b.old.Vision=SerialVision
    try:
        ident=b.read(p/"candidate_identity.json")
        if ident["model"]!=n or ident["original_identity"]!=ex.identity() or ident["source_ready_sha256"]!=b.sha(p/"ready.json"):
            raise RuntimeError("inherited identity mismatch")
        if n=="coat":
            producer=b.sha(Path(__file__).with_name("nice_plan_b_repair_shard25r1_worker_v01.py"))
            meta=b.read(p/"extra_checkpoint.json")
            if (producer!=ident["repair_worker_sha256"] or b.read(p/"repair_runtime.json")["versions"]!=runtime()
                or meta["revision"]!="7889262346082ca23747a1a9ff768e45d22bcb4f"
                or meta["files"]["pytorch_model.bin"]!="b480616d2911f292e14fd04d3806a9c0ab9079767f1d6f706abe111f1dd76c35"):
                raise RuntimeError("CoaT producer, package or weight change")
            ex.vision=coat_vision
            ex.compute(n,gpu,a)
        elif n=="sam":ex.compute(n,gpu,a)
        elif n=="deeplab":
            if (ident["worker_sha256"]!=b.sha(Path(__file__).with_name("nice_plan_b_campaign_worker_v01.py"))
                or ident["candidate_registry_hash"]!=b.digest(b.REG) or ident["candidate_checkpoint"]!=b.REG[n]["checkpoint"]
                or any((ex.ORIGINAL/"models"/n).glob("s*_b*.jsonl"))):
                raise RuntimeError("DeepLab identity mismatch")
            b.STORE=ex.CANDIDATE
            b.run(n,gpu,a)
        else:legacy.compute(n,gpu,a)
    finally:b.old.Vision=saved
    if sorted(x["trial_id"] for x in b.all_rows(n,a))!=list(range(b.TRIALS)):raise RuntimeError("incomplete extension")

def main():
    if Path(tempfile.gettempdir())!=Path(os.environ["TMPDIR"]) or len(os.fsencode(tempfile.gettempdir()))>40:
        raise RuntimeError("short private temp dir unavailable")
    if sys.argv[1:]==["--self-test"]:
        from multiprocessing.connection import arbitrary_address
        assert len(os.fsencode(arbitrary_address("AF_UNIX")))<108
        assert len(set(EXTEND))==8 and set(EXTEND)<=(set(legacy.NAMES)|{"coat","sam"})
        import torch
        from torch.utils.data import DataLoader
        import timm
        from timm.data.loader import MultiEpochsDataLoader
        if not issubclass(MultiEpochsDataLoader,DataLoader):raise RuntimeError("DataLoader inheritance")
        loader=batches_for(list(range(7)),3)
        if loader.num_workers!=0 or torch.cat(list(loader)).tolist()!=list(range(7)):
            raise RuntimeError("serial loader preflight")
        print("29_REAL_LOADER_PASS",timm.__version__,torch.__version__,flush=True)
        return
    mode,n,gpu,a=sys.argv[1:]
    if mode!="compute":raise ValueError("unexpected mode")
    run(n,int(gpu),int(a))

if __name__=="__main__":
    try:main()
    except Exception as e:
        n=sys.argv[2] if len(sys.argv)>2 and sys.argv[2] in EXTEND else "shard29"
        b.emit(n,"compute_error",{"model":n,"error_type":type(e).__name__,"timestamp":time.time(),
            "traceback_locations":[{"file":Path(x.filename).name,"line":x.lineno,"function":x.name} for x in traceback.extract_tb(e.__traceback__)]})
        raise
