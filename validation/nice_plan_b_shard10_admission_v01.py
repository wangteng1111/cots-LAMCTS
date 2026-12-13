#!/usr/bin/env python3
"""Verify repaired checkpoints and run candidate-only B1.2 10% blocks, without promotion."""
import os,sys,time,shutil,json,traceback
from pathlib import Path
import nice_plan_b_v12 as b
JOB=b.JOB; ART=b.ART
ORIGINAL=b.STORE
REPAIR=JOB.parent/"nice-error-tolerance-plan-b-20261212-repair-shard01"
STAGED=REPAIR/"repair-store"
CANDIDATE=JOB/"candidate-store"
CHECKPOINTS={"repvit":"repvit_m1_5.dist_450e_in1k",
             "convnextv2huge":"convnextv2_huge.fcmae_ft_in22k_in1k_384"}
def main(n,gpu):
    if n not in CHECKPOINTS:raise RuntimeError("unknown candidate")
    import torch
    import importlib.metadata as im
    identity=b.read(ORIGINAL/"identity.json")
    if (b.sha(Path(b.__file__))!=identity["engine_sha256"] or
        b.digest(b.REG)!=identity["registry_hash"] or b.digest(b.SPEC)!=identity["spec_hash"] or
        b.sha(Path(b.__file__).with_name("nice_plan_b_v11_registry.py"))!=identity["registry_source_sha256"]):
        raise RuntimeError("immutable B1.2 identity mismatch")
    report=b.read(REPAIR/"artifacts"/(n+"_repair.json"))
    ck=CHECKPOINTS[n]
    if report["stage"]!="cpu_preflight_pass" or report["candidate_checkpoint"]!=ck:
        raise RuntimeError("candidate is not the previously staged checkpoint")
    if report.get("timm")!=im.version("timm") or report.get("torch")!=torch.__version__:
        raise RuntimeError("staged runtime differs")
    ready=b.read(STAGED/"models"/n/"ready.json")
    if ready!=report["ready"] or ready["checkpoint"]!=ck:
        raise RuntimeError("staged ready metadata mismatch")
    if any(b.md(n).glob("s*_b*.jsonl")):
        raise RuntimeError("existing formal rows require separate checkpoint review")
    # Override only this process. All candidate rows live in a new job-local ledger.
    original_checkpoint=b.REG[n]["checkpoint"]
    b.REG[n]=dict(b.REG[n],checkpoint=ck)
    b.STORE=CANDIDATE
    b.TH=STAGED/"torch"
    b.BHF=STAGED/"hf"
    p=b.md(n)
    b.atom(p/"ready.json",ready)
    b.atom(p/"candidate_identity.json",{"model":n,"original_checkpoint":original_checkpoint,
        "candidate_checkpoint":ck,"original_identity":identity,"candidate_registry_hash":b.digest(b.REG),
        "spec":b.SPEC,"source_ready_sha256":b.sha(STAGED/"models"/n/"ready.json"),
        "protocol":"B1.2 noise; candidate checkpoint; never concatenate with original ledger",
        "repair_job":REPAIR.name,"promotion":"manual review required"})
    b.emit(n,"admission",{"stage":"gpu_preflight_running","model":n,"checkpoint":ck,
        "timestamp":time.time(),"formal_rows_added":0})
    original_build=b.build
    def checked_build(name,dev):
        m,d=original_build(name,dev)
        pt=m.pert;pt.restore()
        # Check exact restored entire model state, deterministic noise and distinct seed response.
        clean=b.model_digest(m.model)
        sw=b.seed(n,10,0,"w");sb=b.seed(n,10,0,"b")
        pt.apply(.1,sw,sb)
        first=b.model_digest(m.model)
        pt.apply(.1,b.seed(n,10,1,"w"),b.seed(n,10,1,"b"))
        second=b.model_digest(m.model)
        pt.apply(.1,sw,sb)
        replay=b.model_digest(m.model)
        pt.restore()
        restored=b.model_digest(m.model)
        if clean!=restored or first!=replay or first==clean or first==second:
            raise RuntimeError("exact restore or deterministic seed replay failed")
        if pt.model_hash!=ready["model_hash"] or m.manifest!=ready["manifest_sha256"]:
            raise RuntimeError("staged CPU and GPU identity differs")
        b.emit(n,"admission",{"stage":"gpu_identity_and_restore_pass","model":n,"checkpoint":ck,
            "timestamp":time.time(),"mask_sha256":pt.mask_hash,"model_hash":pt.model_hash,
            "manifest_sha256":m.manifest,"eligible_weights":pt.wcount,"eligible_biases":pt.bcount,
            "clean_fp16_sha256":clean,"restored_fp16_sha256":restored,
            "seed_replay_verified":True,"formal_rows_added":0,
            "note":"full and subset clean baseline still required"})
        return m,d
    b.build=checked_build
    # Original engine enforces full ImageNet baseline >= .45, floor controls,
    # clean score restoration, exact per-row seeds, 1000 trials and provenance.
    b.run(n,gpu,10)
    rows=b.all_rows(n,10)
    if len(rows)!=b.TRIALS or not (p/"baseline.json").is_file():
        raise RuntimeError("candidate 10% block incomplete")
    s=b.read(p/"summary.json")["levels"]["10"]
    b.emit(n,"admission_final",{"stage":"candidate_10pct_complete","model":n,"checkpoint":ck,
        "timestamp":time.time(),"baseline":b.read(p/"baseline.json")["subset"],
        "full_baseline":b.read(p/"baseline.json")["full"],"candidate_rows":len(rows),
        "minimum_retention":s["normalized_minimum"],"formal_rows_added":0,"promotion":"manual review required"})
if __name__=="__main__":
    n=sys.argv[1]
    try:main(n,int(sys.argv[2]))
    except Exception as exc:
        b.emit(n,"admission_error",{"model":n,"error_type":type(exc).__name__,
            "error":repr(exc),"traceback":traceback.format_exc(),"timestamp":time.time()})
        raise
