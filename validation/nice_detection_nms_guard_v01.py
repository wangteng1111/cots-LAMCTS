#!/usr/bin/env python3
"""Reviewed NMS continuation guard: original B1.2 semantics, never reduce cap or threshold."""
import sys,os,hashlib,inspect,logging,traceback
from pathlib import Path
import nice_plan_b_v12 as b
PILOT_JOB="nice-error-tolerance-plan-b-20261212-repair-shard02-detection-pilot"
MODES=("reference","per_image_exact")
def verify_approval(model,mode):
    if mode not in MODES:raise RuntimeError("unsupported formal NMS mode")
    cfg=b.read(Path(__file__).with_name("nice_detection_approval_v01.json"))
    approval=cfg.get("models",{}).get(model,{})
    if approval.get("mode")!=mode or not approval.get("review_note"):
        raise RuntimeError("explicit reviewed NMS approval required")
    pilot=b.JOB.parent/PILOT_JOB/"artifacts"
    status=b.read(pilot/"detection_pilot_status.json")
    if status.get("states",{}).get(model)!="finished":
        raise RuntimeError("pilot model did not finish")
    summary_path=pilot/(model+"_pilot_summary.json")
    if b.sha(summary_path)!=approval.get("pilot_summary_sha256"):
        raise RuntimeError("pilot summary differs from reviewed version")
    summary=b.read(summary_path)
    result=summary["results"][mode]
    # Require all finite paired outputs equal, no observed partial-image timeouts.
    # Numerical failures are logged separately and never confused with NMS timeouts.
    if (result["paired_trials"]+summary["nonfinite_trials"]!=summary["expected_trials"]
        or result["paired_trials"]<2 or not result["identical_detections_all"]
        or result["max_abs_map_delta"]!=0 or result["reference_timeout_trials"]
        or result["variant_timeout_trials"] or not result["all_images_returned"]
        or result["changed_semantics"]):
        raise RuntimeError("NMS equivalence screen failed; separate version/retest needed")
    if mode=="per_image_exact" and not result["median_variant_nms_sec"]<result["median_reference_nms_sec"]:
        raise RuntimeError("no measured NMS speedup")
    return b.read(pilot/(model+"_pilot_identity.json"))
def install(model,mode,identity):
    from ultralytics.utils import LOGGER
    import importlib.metadata as im
    import torch
    try:import ultralytics.utils.nms as mod
    except ImportError:import ultralytics.utils.ops as mod
    original=mod.non_max_suppression
    if hashlib.sha256(inspect.getsource(original).encode()).hexdigest()!=identity["nms_source_sha256"]:
        raise RuntimeError("installed NMS implementation changed")
    if any(im.version(k)!=identity[k] for k in ("ultralytics","torchvision")) or torch.__version__!=identity["torch"]:
        raise RuntimeError("runtime versions changed")
    if b.REG[model]["adapter"]!="legacy_yolo" or model=="yolov10":raise RuntimeError("not a traditional YOLO NMS model")
    class Capture(logging.Handler):
        def __init__(self):super().__init__();self.messages=[]
        def emit(self,rec):self.messages.append(rec.getMessage())
    def guarded(pred,*args,**kwargs):
        # The B1.2 engine sets these exact values; refuse drift.
        expected={"conf_thres":.001,"iou_thres":.7,"max_det":300,"nc":80,"multi_label":True,"max_time_img":10.0}
        if args or any(kwargs.get(k)!=v for k,v in expected.items()) or "max_nms" in kwargs:
            raise RuntimeError("formal NMS arguments differ from B1.2")
        p=pred[0] if isinstance(pred,(tuple,list)) else pred
        handler=Capture();LOGGER.addHandler(handler)
        try:
            if mode=="reference":out=original(pred,**kwargs)
            else:
                # Same threshold, candidate cap, IoU rule and multi-label semantics.
                # Isolate image time budgets; still fail on any timeout rather than record false zero.
                kw=dict(kwargs);kw["max_time_img"]=3600.
                out=[original(p[j:j+1].clone(),**kw)[0] for j in range(p.shape[0])]
            if len(out)!=p.shape[0] or any("time limit" in x.lower() or "timeout" in x.lower() for x in handler.messages):
                raise RuntimeError("NMS incomplete/timeout: refuse formal trial")
            return out
        finally:LOGGER.removeHandler(handler)
    mod.non_max_suppression=guarded
def main():
    model,gpu,sigma,mode=sys.argv[1:]
    identity=verify_approval(model,mode)
    install(model,mode,identity)
    b.emit(model,"nms_protocol",{"mode":mode,"pilot_identity":identity,"approval":b.read(Path(__file__).with_name("nice_detection_approval_v01.json"))["models"][model],"note":"same B1.2 threshold, cap, IoU and multi-label semantics; timeout fails closed"})
    try:b.run(model,int(gpu),int(sigma))
    except Exception as e:
        b.emit(model,"error",{"mode":"compute","error":repr(e),"traceback":traceback.format_exc(),"timestamp":b.time.time()})
        raise
if __name__=="__main__":main()
