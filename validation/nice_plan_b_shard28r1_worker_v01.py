#!/usr/bin/env python3
"""Shard 28R1: vision only. Keep the original B1.2 engine and checkpoint loader."""
import os,sys,json,time,traceback,tempfile
from pathlib import Path
import nice_plan_b_v12 as b
import nice_plan_b_expansion_worker_v01 as ex

JOB_ID="nice-error-tolerance-plan-b-20261223-v12-adaptive-shard28r1"
if b.JOB.name!=JOB_ID:raise RuntimeError("28R1 identity mismatch")
PREV=b.JOB.parent/"nice-error-tolerance-plan-b-20261220-v12-adaptive-shard27"
STOPPED=b.JOB.parent/JOB_ID[:-2]
EXTEND=("regnetx032","regnety032","resnext50","wideresnet50","ghostnet","mobileone","hrnet","coat","davit","pit","twins")

def local_loader(original):
    # The frozen 5k validation sample is cached on the device after one pass.
    # No subprocess queues, shared file descriptors or changes to sample order.
    def load(*args,**kwargs):
        if len(args)!=1 or kwargs.get("shuffle") is not False or kwargs.get("num_workers")!=8:
            raise RuntimeError("unexpected legacy vision loader signature")
        kwargs["num_workers"]=0
        return original(*args,**kwargs)
    return load

def run(n,gpu,a):
    if n not in EXTEND or gpu not in (0,1) or a not in ex.HIGH:raise RuntimeError("outside vision plan")
    p=ex.CANDIDATE/"models"/n
    if not (p/"baseline.json").is_file():raise RuntimeError("missing clean baseline")
    for level in ex.BASE:
        ids=[json.loads(l)["trial_id"] for f in p.glob("s%03d_b*.jsonl"%level) for l in f.read_text().splitlines() if l.strip()]
        if sorted(ids)!=list(range(b.TRIALS)):raise RuntimeError("incomplete base groups")
    import torch.utils.data as data
    saved=data.DataLoader
    data.DataLoader=local_loader(saved)
    try:ex.compute(n,gpu,a)
    finally:data.DataLoader=saved
    if sorted(x["trial_id"] for x in b.all_rows(n,a))!=list(range(b.TRIALS)):raise RuntimeError("incomplete extension")

def main():
    if Path(tempfile.gettempdir())!=Path(os.environ["TMPDIR"]) or len(os.fsencode(tempfile.gettempdir()))>40:
        raise RuntimeError("short private temp dir unavailable")
    if sys.argv[1:]==["--self-test"]:
        from multiprocessing.connection import arbitrary_address
        assert len(os.fsencode(arbitrary_address("AF_UNIX")))<108
        assert len(set(EXTEND))==11 and set(EXTEND)<=set(ex.VISION)
        assert local_loader(lambda _,**kw:kw)([],batch_size=128,shuffle=False,num_workers=8,pin_memory=True)==dict(batch_size=128,shuffle=False,num_workers=0,pin_memory=True)
        print("SHARD28R1_PRIVATE_TMP_AND_LOADER_PASS",flush=True)
        return
    mode,n,gpu,a=sys.argv[1:]
    if mode!="compute":raise ValueError("unexpected mode")
    run(n,int(gpu),int(a))

if __name__=="__main__":
    try:main()
    except Exception as e:
        n=sys.argv[2] if len(sys.argv)>2 and sys.argv[2] in EXTEND else "shard28r1"
        b.emit(n,"compute_error",{"model":n,"error_type":type(e).__name__,"timestamp":time.time(),
            "traceback_locations":[{"file":Path(x.filename).name,"line":x.lineno,"function":x.name} for x in traceback.extract_tb(e.__traceback__)]})
        raise
