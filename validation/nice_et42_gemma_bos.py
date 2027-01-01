"""Isolated BOS-context validation on the original B1.2 targets. No trial writes."""
import fcntl
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import nice_et40_audit as audit
import nice_et40_gemma as controls
import nice_et40_prepare as prep
import nice_et42_gemma as core
import nice_et42_gemma_diag as diag
from nice_et40_audit import require

PREFIX = "nice-error-tolerance-plan-b-20270102-v12-repair-gemmabos-"
ORIGINAL = "ebc036ed1d993c13dcc55202ca5ecf368d5f6a455a9869b9752017f3fd8ecd6e"
PAIRED = "5e6559da89733e8a5da12fc6f3d2dbf59609b40c66effb97c6208f43969a0849"
PROTOCOL = "ET42-Gemma2-BOS-same-targets"
COUNTS = {"subset": (7943, 16, 7927), "full": (288894, 565, 288329)}


def lineage(root):
    src = prep.completed(root,core.PREFIX+"r1","gemma2b_report.json",ORIGINAL)["stage"]
    pair = prep.completed(root,diag.PREFIX+"r1","gemmadiag_report.json",PAIRED)["stage"]
    require(all(x["state"]=="verified" and x["revision"]==core.REV
                and x["manifest_sha256"]==diag.IDS and x["text_sha256"]==diag.RAW
                and x["model_state_sha256"]==diag.STATE and x["handoff_sha256"]==core.PIN
                for x in (src,pair)), "admission drift")
    ref=pair["results"]["fp16_default"]
    core.check_repeat(src["baseline"],src["repeat"],src["tokens"])
    core.check_metric(src["full"],src["full_tokens"])
    require(src["restored"] and pair["fp16_r1_reproduced"] and ref["backend"]=="sdpa"
            and ref["plain"]["nll_sum"]==src["baseline"]["metrics"]["nll_sum"]==diag.R1_NLL
            and ref["bos"]["scored_tokens"]==pair["common_targets"]==7927, "paired control drift")
    return src,pair


def target_ids(ids):
    targets=[]
    for pos in range(0,len(ids),512):
        win=ids[pos:pos+512]
        if len(win)<2:
            continue
        _, expected, _=diag.sequence(win)
        _, shifted, _=diag.sequence(win,2)
        require(expected==shifted,"paired label drift")
        targets.extend(expected)
    return targets


def metric(nll,total,nbytes=None):
    mean=nll/total
    return dict(score=math.exp(-mean), nll_sum=nll, mean_nll=mean,scored_tokens=total,
                perplexity=math.exp(mean), bits_per_source_byte=nll/(math.log(2)*nbytes) if nbytes else None)


def full_score(m, ids, bos, b):
    import torch
    import torch.nn.functional as F
    count, nll, windows=0,0.,0
    with torch.inference_mode():
        for pos in range(0,len(ids),512):
            b.old.check()
            raw, target, shift=diag.sequence(ids[pos:pos+512],bos)
            labels=torch.tensor(target,device=m.dev)
            logits=m.model(input_ids=torch.tensor([raw],device=m.dev),use_cache=False).logits[0]
            require(logits.shape[0]==len(raw)==len(target)+1 and shift==1,"BOS shift")
            for j in range(0,len(target),64):
                loss=F.cross_entropy(logits[shift+j:shift+j+64].float(),labels[j:j+64],reduction="sum")
                nll+=float(loss)
            del logits
            count+=len(target)
            windows+=1
    require((len(ids),windows,count)==COUNTS["full"] and math.isfinite(nll),"full window drift")
    return metric(nll,count)


def check_result(out,src,pair):
    core.check_repeat(out["baseline"],out["repeat"],src["tokens"])
    core.check_metric(out["full"],src["full_tokens"])
    require(out["plain"]==src["baseline"] and out["plain_full"]==src["full"]
            and out["baseline"]["metrics"]["nll_sum"]==pair["results"]["fp16_default"]["bos"]["nll_sum"]
            and out["subset_targets_sha256"]==pair["targets_sha256"]
            and out["runtime_model_sha256"]==src["runtime_model_sha256"]
            and out["mask_sha256"]==src["mask_sha256"] and out["restored"]
            and len(out["floors"])==3 and set(out["replay"])=={"10","50"},"admission controls")
    for k in ("10","50"):
        p=out["replay"][k]
        require(p["matched"] and all(p[f]==src["replay"][k][f]
                for f in ("trial_id","seed_bias","seed_weight")), "seed mismatch")


def worker(out):
    import nice_plan_b_v12 as b
    b.offline()
    w=prep.configure()
    src,pair=lineage(b.JOB.parent)

    def progress(phase):
        b.emit("gemmabos","status",dict(job_id=b.JOB.name,phase=phase,timestamp=time.time()))

    progress("verify_handoff")
    meta=core.snapshot(w)
    import torch
    import transformers as tr
    dev=b.old.init_torch(0)
    free,total=torch.cuda.mem_get_info(dev)
    require(free>14*core.GIB and total-free<3*core.GIB,"busy GPU")
    b.smoke(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    progress("load")
    # Only emit manifest hashes to the shared channel.
    emit=b.emit
    def private(name,kind,value):
        if name==core.MODEL and kind=="manifest":
            b.atom(prep.diagnostic_path(name)/"manifest.json",value)
        else:
            emit(name,kind,value)
    b.emit=private
    try:
        m=w.language(core.MODEL,meta,dev)
    finally:
        b.emit=emit
    m.pert.restore()
    require(m.pert.model_hash==diag.STATE and m.pert.mask_hash==src["mask_sha256"]
            and m.manifest==diag.IDS and b.digest(b.SPEC)==src["spec_hash"]
            and b.model_digest(m.model)==src["runtime_model_sha256"]
            and all(p.device==dev and p.dtype==torch.float16 for p in m.model.parameters())
            and m.model.config._attn_implementation==pair["results"]["fp16_default"]["backend"],
            "FP16 execution drift")
    ids,bos=diag.corpus(meta["path"],b,tr)
    full=m.full.tolist()
    require(ids==m.sub.tolist() and bos==m.model.config.bos_token_id==pair["bos_id"]==2,"token drift")
    out.update(protocol=PROTOCOL,revision=core.REV,model_state_sha256=diag.STATE,text_sha256=diag.RAW,
               mask_sha256=m.pert.mask_hash,manifest_sha256=diag.IDS,full_manifest_sha256=b.old.digest(full),
               subset_targets_sha256=b.old.digest(target_ids(ids)),full_targets_sha256=b.old.digest(target_ids(full)),
               window=512,counts=COUNTS,backend=m.model.config._attn_implementation,bos_id=bos,
               precision="FP16",torch=str(torch.__version__),transformers=tr.__version__)
    progress("plain_replay")
    out["plain"]=controls._baseline(m,b)
    require(out["plain"]==src["baseline"],"plain reference drift")
    hook=m.model.register_forward_hook(b.finite_hook)
    try:
        out["plain_full"]=b.evaluate(m,full=True)
    finally:
        hook.remove()
    require(out["plain_full"]==src["full"],"full reference drift")
    progress("bos_subset")
    previous=m.eval
    def bos_eval(full=False):
        if full:
            return full_score(m,m.full.tolist(),bos,b)
        sub=diag.score(m.model,ids,m.dev,b,bos)
        return metric(sub["nll_sum"],sub["scored_tokens"],m.bytes)
    # This instance alone receives a new context adapter. Target IDs never change.
    m.eval=bos_eval
    try:
        out["baseline"]=controls._baseline(m,b)
        out["repeat"]=controls._baseline(m,b)
        core.check_repeat(out["baseline"],out["repeat"],len(ids))
        require(out["baseline"]["metrics"]["nll_sum"]==pair["results"]["fp16_default"]["bos"]["nll_sum"],
                "BOS subset drift")
        progress("bos_full")
        hook=m.model.register_forward_hook(b.finite_hook)
        try:
            out["full"]=b.evaluate(m,full=True)
        finally:
            hook.remove()
        core.check_metric(out["full"],len(full))
        progress("bos_controls")
        out.update(core.control(m,w,out["baseline"]["metrics"]))
    finally:
        m.eval=previous
    check_result(out,src,pair)
    require(controls._baseline(m,b)==src["baseline"],"original evaluator restore drift")
    out.update(state="verified",original_restored=True,peak_bytes=torch.cuda.max_memory_allocated(dev))


def main():
    import nice_plan_b_v12 as b
    job,art=b.JOB,b.ART
    req,token=audit.request(job)
    require(re.fullmatch(PREFIX+r"r[1-9][0-9]*",job.name) and job.name==os.environ["COTS_JOB_ID"]
            and art.resolve()==(job/"artifacts").resolve() and req["code_commit"]==os.environ["COTS_GIT_COMMIT"]
            and req["args"]==["validation/nice_et42_gemma_bos.py"]
            and req["entrypoint"]=="scripts/cuda_venv_exec.py","bad BOS diagnostic request")
    if sys.argv[1:]==["--child",core.MODEL]:
        out=dict(state="pending",formal_rows_added=0,new_candidate_rows=0)
        try:
            worker(out)
        except Exception as exc:
            out.update(state="blocked",error=prep.diagnostics(exc))
        b.emit(core.MODEL,"stage",out)
        return
    require(len(sys.argv)==1,"bad arguments")
    doc=dict(job_id=job.name,request_sha256=token,code_commit=req["code_commit"],passed=False,
             model=core.MODEL,scope="diagnostic_only",protocol=PROTOCOL,formal_rows_added=0,
             new_candidate_rows=0,original_report_sha256=ORIGINAL,paired_report_sha256=PAIRED)
    try:
        with (b.STORE/"adaptive_scheduler.lock").open("a") as lock,tempfile.TemporaryDirectory() as tmp:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            require(core.MODEL in prep.gate(job.parent)["outstanding"],"scope mismatch")
            src,pair=lineage(job.parent)
            for k in ("HF_TOKEN","HUGGING_FACE_HUB_TOKEN","HUGGINGFACE_HUB_TOKEN","HF_TOKEN_PATH"):
                os.environ.pop(k,None)
            os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1",HF_HUB_DISABLE_TELEMETRY="1")
            stage=prep.run_child(Path(__file__),core.MODEL,tmp,1650,False)
            doc["stage"]=stage
            require(stage["state"]=="verified" and stage["original_restored"] and stage["protocol"]==PROTOCOL,
                    "BOS validation incomplete")
            check_result(stage,src,pair)
            doc["passed"]=True
    except Exception as exc:
        doc["error"]=prep.diagnostics(exc)
    finally:
        doc.update(timestamp=time.time())
        b.atom(art/"gemmabos_status.json",dict(job_id=job.name,phase="finished",timestamp=doc["timestamp"]))
        b.atom(art/"gemmabos_report.json",doc)
    return int(not doc["passed"])


if __name__=="__main__":
    raise SystemExit(main())
