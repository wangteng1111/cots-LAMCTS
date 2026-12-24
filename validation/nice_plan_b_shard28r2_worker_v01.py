#!/usr/bin/env python3
"""Shard 28R2: vision only. Keep the original B1.2 engine and checkpoint loader."""
import os,sys,json,time,traceback,tempfile
from pathlib import Path
import nice_plan_b_v12 as b
import nice_plan_b_expansion_worker_v01 as ex

JOB_ID="nice-error-tolerance-plan-b-20261223-v12-adaptive-shard28r2"
if b.JOB.name!=JOB_ID:raise RuntimeError("28R2 identity mismatch")
PREV=b.JOB.parent/"nice-error-tolerance-plan-b-20261220-v12-adaptive-shard27"
STOPPED=b.JOB.parent/JOB_ID[:-2]
EXTEND=("regnetx032","regnety032","resnext50","wideresnet50","ghostnet","mobileone","hrnet","coat","davit","pit","twins")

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
    try:ex.compute(n,gpu,a)
    finally:b.old.Vision=saved
    if sorted(x["trial_id"] for x in b.all_rows(n,a))!=list(range(b.TRIALS)):raise RuntimeError("incomplete extension")

def main():
    if Path(tempfile.gettempdir())!=Path(os.environ["TMPDIR"]) or len(os.fsencode(tempfile.gettempdir()))>40:
        raise RuntimeError("short private temp dir unavailable")
    if sys.argv[1:]==["--self-test"]:
        from multiprocessing.connection import arbitrary_address
        assert len(os.fsencode(arbitrary_address("AF_UNIX")))<108
        assert len(set(EXTEND))==11 and set(EXTEND)<=set(ex.VISION)
        import torch
        from torch.utils.data import DataLoader
        import timm
        from timm.data.loader import MultiEpochsDataLoader
        if not issubclass(MultiEpochsDataLoader,DataLoader):raise RuntimeError("DataLoader inheritance")
        loader=batches_for(list(range(7)),3)
        if loader.num_workers!=0 or torch.cat(list(loader)).tolist()!=list(range(7)):
            raise RuntimeError("serial loader preflight")
        print("28R2_REAL_LOADER_PASS",timm.__version__,torch.__version__,flush=True)
        return
    mode,n,gpu,a=sys.argv[1:]
    if mode!="compute":raise ValueError("unexpected mode")
    run(n,int(gpu),int(a))

if __name__=="__main__":
    try:main()
    except Exception as e:
        n=sys.argv[2] if len(sys.argv)>2 and sys.argv[2] in EXTEND else "shard28r2"
        b.emit(n,"compute_error",{"model":n,"error_type":type(e).__name__,"timestamp":time.time(),
            "traceback_locations":[{"file":Path(x.filename).name,"line":x.lineno,"function":x.name} for x in traceback.extract_tb(e.__traceback__)]})
        raise
