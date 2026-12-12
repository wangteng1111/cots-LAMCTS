#!/usr/bin/env python3
"""Paired detection profiling, B1.2 weights/seeds unchanged. Pilot only."""
import os,sys,time,json,logging,inspect,contextlib,io,fcntl,traceback,statistics,hashlib
from pathlib import Path
JOB=Path(os.environ["COTS_JOB_DIR"]); ART=Path(os.environ["COTS_JOB_ARTIFACT_DIR"])
ROOT=JOB.parent
REPAIR=ROOT/"nice-error-tolerance-plan-b-20261212-repair-shard01"
STORE=ROOT/"nice-et-b-v12-store"
PY=ROOT/"nice-weight-variation-plan-a-20261201-v11"/"nice-venv/bin/python"
MODELS=("yolov8","yolo11","yolo11x","yolov10")
LEVELS=(0,10,20,30,40,50)
# Stage 1 screen: five paired seeds per nonzero level; expand to 100 only after review.
CONFIGS={"reference":{"conf":.001,"cap":None,"per_image":False},
         "per_image_exact":{"conf":.001,"cap":None,"per_image":True}}
for k in (10000,5000,3000,1000):
    CONFIGS["topk_"+str(k)]={"conf":.001,"cap":k,"per_image":True}
for q in (.005,.01,.05):
    CONFIGS["conf_"+str(q)]={"conf":q,"cap":None,"per_image":True}
def atom(p,d):
    t=p.with_suffix(p.suffix+".tmp");t.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n");os.replace(t,p)
def read(p):return json.loads(p.read_text())
def check_repair():
    r=read(REPAIR/"artifacts/repair_manifest.json")
    if r["phase"]!="finished":raise RuntimeError("repair staging is not finished")
    e=read(REPAIR/"worker-exit.json")
    if e.get("returncode")!=0:raise RuntimeError("repair did not finish cleanly")
def main():
    import subprocess
    check_repair()
    with (STORE/"adaptive_scheduler.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        env=os.environ.copy()
        hf=ROOT/"nice-weight-variation-plan-a-20261201-v11"/"benchmark-cache/huggingface"
        env.update(HF_HOME=str(hf),HF_HUB_CACHE=str(hf/"hub"),HF_DATASETS_CACHE=str(hf/"datasets"),
                   TORCH_HOME=str(STORE/"torch"),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                   HF_DATASETS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",
                   PYTHONPATH=str(STORE/"python-deps")+os.pathsep+env.get("PYTHONPATH",""),
                   NICE_DEADLINE=str(time.time()+23*3600))
        from concurrent.futures import ThreadPoolExecutor,as_completed
        import threading
        statuses={n:"queued" for n in MODELS}; mu=threading.Lock()
        def set_status(n,state):
            with mu:
                statuses[n]=state
                atom(ART/"detection_pilot_status.json",{"timestamp":time.time(),"states":dict(statuses),"formal_rows_added":0})
        def lane(gpu,names):
            for n in names:
                left=float(env["NICE_DEADLINE"])-time.time()
                if left<120:set_status(n,"not_run_budget");continue
                set_status(n,"running_gpu_"+str(gpu))
                try:
                    p=subprocess.run([str(PY),"-u",__file__,"child",n,str(gpu)],env=env,timeout=min(6*3600,left-60))
                    set_status(n,"finished" if p.returncode==0 else "failed")
                except subprocess.TimeoutExpired:set_status(n,"timeout")
        with ThreadPoolExecutor(2) as pool:
            futures=[pool.submit(lane,0,("yolov8","yolo11x")),pool.submit(lane,1,("yolo11","yolov10"))]
            for f in as_completed(futures):f.result()
        atom(ART/"detection_pilot_status.json",{"timestamp":time.time(),"states":statuses,
            "phase":"finished","formal_rows_added":0,"promotion":"manual review only"})
def child(n,gpu):
    import torch,numpy as np
    import nice_plan_b_v12 as b
    from pycocotools.cocoeval import COCOeval
    from concurrent.futures import ThreadPoolExecutor
    from ultralytics.utils import LOGGER
    import importlib.metadata as im
    try:from ultralytics.utils.nms import non_max_suppression as nms
    except ImportError:from ultralytics.utils.ops import non_max_suppression as nms
    sig=inspect.signature(nms)
    if not all(k in sig.parameters for k in ("max_nms","max_time_img","multi_label")):
        raise RuntimeError("installed NMS signature needs review")
    default_cap=sig.parameters["max_nms"].default
    if not isinstance(default_cap,int):raise RuntimeError("unknown default max_nms")
    r=b.REG[n]
    if not (STORE/"models"/n/"ready.json").is_file() or not (STORE/"yolo"/r["checkpoint"]).is_file():
        raise RuntimeError("pilot requires an already prepared exact checkpoint")
    identity=read(STORE/"identity.json")
    if b.sha(Path(b.__file__))!=identity["engine_sha256"] or b.digest(b.SPEC)!=identity["spec_hash"]:
        raise RuntimeError("B1.2 identity mismatch")
    dev=b.old.init_torch(gpu);b.offline()
    m,_=b.build(n,dev);pt=m.pert;pt.restore()
    finite=m.model.register_forward_hook(b.finite_hook)
    if (STORE/"models"/n/"baseline.json").is_file():
        baseline=read(STORE/"models"/n/"baseline.json")
        for k,v in {"model_state_sha256":pt.model_hash,"manifest_sha256":m.manifest,"mask_sha256":pt.mask_hash}.items():
            if baseline[k]!=v:raise RuntimeError("historical baseline provenance mismatch: "+k)
    configs={"reference":CONFIGS["reference"]} if n=="yolov10" else CONFIGS
    atom(ART/(n+"_pilot_identity.json"),{"model":n,"model_hash":pt.model_hash,"mask_hash":pt.mask_hash,
         "manifest":m.manifest,"default_max_nms":default_cap,"nms_source_sha256":hashlib.sha256(inspect.getsource(nms).encode()).hexdigest(),
         "ultralytics":im.version("ultralytics"),"torch":torch.__version__,"torchvision":im.version("torchvision"),
         "configs":configs,"levels":LEVELS,"screen_trials_per_nonzero_level":5})
    class LogCapture(logging.Handler):
        def __init__(self):super().__init__();self.messages=[]
        def emit(self,rec):self.messages.append(rec.getMessage())
    handler=LogCapture();LOGGER.addHandler(handler)
    def sync():torch.cuda.synchronize(dev)
    def timed(fn):
        sync();t=time.perf_counter();v=fn();sync();return v,time.perf_counter()-t
    def decode(out,meta):
        rows=[]
        for detections,(i,h,w,r,(px,py)) in zip(out,meta):
            if not detections.numel():continue
            a=detections.detach().float().cpu().numpy()
            a[:,[0,2]]=(a[:,[0,2]]-px)/r;a[:,[1,3]]=(a[:,[1,3]]-py)/r
            a[:,[0,2]]=np.clip(a[:,[0,2]],0,w);a[:,[1,3]]=np.clip(a[:,[1,3]],0,h)
            for x1,y1,x2,y2,score,c in a:
                if np.isfinite([x1,y1,x2,y2,score,c]).all() and x2>x1 and y2>y1 and 0<=int(c)<80:
                    rows.append({"image_id":i,"category_id":m.cats[int(c)],"bbox":[float(x1),float(y1),float(x2-x1),float(y2-y1)],"score":float(score)})
        return rows
    def evaluate(rows):
        if not rows:return 0.
        with contextlib.redirect_stdout(io.StringIO()):
            dt=m.coco.loadRes(rows);e=COCOeval(m.coco,dt,"bbox");e.params.imgIds=m.idx;e.evaluate();e.accumulate();e.summarize()
        return max(0.,float(e.stats[0]))
    batches=[]; preprocessing_started=time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        for i in range(0,len(m.idx),32):
            x=list(pool.map(m.prep,m.idx[i:i+32]))
            batches.append((torch.from_numpy(np.stack([v[0] for v in x])).to(dev),[v[1] for v in x]))
    sync(); preprocessing_seconds=time.perf_counter()-preprocessing_started
    def evaluate_trial(a,k):
        b.old.check()
        if a:pt.apply(a/100,b.seed(n,a,k,"w"),b.seed(n,a,k,"b"))
        else:pt.restore()
        predrows={key:[] for key in configs}
        stats={key:{"nms_sec":0.,"decode_sec":0.,"candidate_counts":[],"output_counts":[],"warnings":[]} for key in configs}
        forward=0.
        with torch.inference_mode():
            for x,meta in batches:
                b.old.check()
                try:raw,t=timed(lambda:m.model(x.half()/255))
                except b.NumericFailure:
                    return {"sigma":a,"trial":k,"status":"nonfinite_prediction","forward_sec":forward}
                forward+=t
                p=raw[0] if isinstance(raw,(tuple,list)) else raw
                if not bool(torch.isfinite(p).all()):return {"sigma":a,"trial":k,"status":"nonfinite_prediction","forward_sec":forward}
                keys=list(configs)
                shift=(k+a//10+len(meta))%len(keys)
                for key in keys[shift:]+keys[:shift]:
                    cfg=configs[key]
                    b.old.check()
                    st=stats[key];conf=cfg["conf"];cap=cfg["cap"] or default_cap
                    if n=="yolov10":
                        if p.ndim!=3 or p.shape[-1]!=6:raise RuntimeError("unexpected end-to-end output")
                        st["candidate_counts"]+=((p[:,:,4]>conf).sum(1).cpu().tolist())
                        out,t=timed(lambda:[v[v[:,4]>conf][:300].clone() for v in p])
                    else:
                        if p.ndim!=3 or p.shape[1]!=84:raise RuntimeError("unexpected detection tensor")
                        st["candidate_counts"]+=((p[:,4:84,:]>conf).sum((1,2)).cpu().tolist())
                        kwargs=dict(conf_thres=conf,iou_thres=.7,max_det=300,nc=80,multi_label=True,
                                    max_time_img=10.0 if key=="reference" else 3600.,max_nms=cap)
                        handler.messages.clear()
                        # Each variant receives an independent clone: upstream NMS may mutate input.
                        if cfg["per_image"]:
                            out,t=timed(lambda:[nms(p[j:j+1].clone(),**kwargs)[0] for j in range(p.shape[0])])
                        else:out,t=timed(lambda:nms(p.clone(),**kwargs))
                        st["warnings"]+=list(handler.messages)
                    st["nms_sec"]+=t;st["output_counts"] += [int(v.shape[0]) for v in out]
                    rows,t=timed(lambda:decode(out,meta))
                    st["decode_sec"]+=t;predrows[key]+=rows
        for key,rows in predrows.items():
            score,t=timed(lambda:evaluate(rows));st=stats[key]
            st.update(score=score,cocoeval_sec=t,identical_detections=rows==predrows["reference"],
                      images_returned=len(st["output_counts"]),timeout_warning=any("time limit" in w.lower() or "timeout" in w.lower() for w in st["warnings"]))
        return {"sigma":a,"trial":k,"status":"ok","forward_sec":forward,"variants":stats}
    records=[]
    try:
        for a in LEVELS:
            for k in range(1 if a==0 else 5):
                row=evaluate_trial(a,k);records.append(row)
                with (ART/(n+"_pilot.jsonl")).open("a") as f:
                    f.write(json.dumps(row,allow_nan=False)+"\n");f.flush();os.fsync(f.fileno())
                print("NMS_PILOT",n,a,k,row["status"],flush=True)
        ok=[r for r in records if r["status"]=="ok"]
        summary={}
        for key in configs:
            pairs=[(r["variants"]["reference"],r["variants"][key]) for r in ok]
            summary[key]={"paired_trials":len(pairs),"identical_detections_all":bool(pairs) and all(v["identical_detections"] for _,v in pairs),
                "max_abs_map_delta":max((abs(v["score"]-ref["score"]) for ref,v in pairs),default=None),
                "reference_timeout_trials":sum(ref["timeout_warning"] for ref,_ in pairs),
                "variant_timeout_trials":sum(v["timeout_warning"] for _,v in pairs),
                "median_reference_nms_sec":statistics.median([ref["nms_sec"] for ref,_ in pairs]) if pairs else None,
                "median_variant_nms_sec":statistics.median([v["nms_sec"] for _,v in pairs]) if pairs else None,
                "all_images_returned":all(v["images_returned"]==100 for _,v in pairs),
                "changed_semantics":key.startswith(("topk_","conf_"))}
        atom(ART/(n+"_pilot_summary.json"),{"model":n,"results":summary,"nonfinite_trials":len(records)-len(ok),
            "expected_trials":26,"preprocessing_seconds":preprocessing_seconds,"gpu":gpu,"promotion":"none; finite paired screen is not proof of equivalence",
            "formal_rows_added":0})
    finally:
        LOGGER.removeHandler(handler)
        finite.remove()
        try:pt.restore()
        except TimeoutError:pass
if __name__=="__main__":
    if len(sys.argv)>3 and sys.argv[1]=="child":child(sys.argv[2],int(sys.argv[3]))
    else:main()
