"""SAM2.1 matched diagnostic, original fixed mask versus one added token.

No candidate or release is produced.  Adding the token as a tensor with its
own reference is an explicit counterfactual, not the standard B1.2 policy.
"""
import copy
import fcntl
import os
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import nice_et40_audit as audit
import nice_et40_pilot as pilot
import nice_et40_prepare as prep
from nice_et40_audit import require

PREFIX = "nice-error-tolerance-plan-b-20261231-v12-repair-sam-"
PILOT = audit.PREFIX+"pilot-r3"
PREP = audit.PREFIX+"prepare-r1"
PILOT_SHA = "b5d91d1ea9c86904cbf1199391ae3d785f385ddc00f3bec50ae506fb05aca5c7"
PREP_SHA = "845f2b378688c2f70fadb657228a262821884c303e1c04dd1b8a5646a09b668e"
TOKEN = "no_memory_embedding"
KEYS = [(s,k) for k in range(5) for s in pilot.LEVELS]


def identity():
    job = Path(os.environ["COTS_JOB_DIR"])
    art = Path(os.environ["COTS_JOB_ARTIFACT_DIR"])
    req, token = audit.request(job)
    require(job.name == os.environ["COTS_JOB_ID"] and re.fullmatch(PREFIX+r"r[1-9][0-9]*",job.name)
            and art.resolve() == (job/"artifacts").resolve()
            and req["entrypoint"] == "scripts/cuda_venv_exec.py"
            and req["args"] == ["validation/nice_et41_sam.py"]
            and req["code_commit"] == os.environ["COTS_GIT_COMMIT"], "unexpected SAM2 job")
    return job, art, token


def source(b):
    root = b.JOB.parent
    expected = prep.completed(root,PREP,"prepare_report.json",PREP_SHA)["stages"]["sam2"]
    prior = prep.completed(root,PILOT,"pilot_report.json",PILOT_SHA)
    stage = prior["stages"]["sam2"]
    require(prior["prepare_job"] == PREP and stage["state"] == "protocol_review"
            and stage["constant_embedding_unchanged"] and stage["restored"]
            and stage["count"] == 50 and stage["spec_hash"] == b.digest(b.SPEC),
            "pilot state drift")
    rows = b.read(root/PILOT/"artifacts/sam2_pilot_rows.json")
    require(len(rows) == 50 and b.digest(rows) == stage["rows_digest"], "pilot rows drift")
    pilot.verify(rows,stage,b.seed)
    src = root/PREP/"diagnostic-store/models/sam2/snapshot.json"
    require(expected["state"] == "prepared" and b.sha(src) == expected["snapshot_sha256"],
            "snapshot manifest drift")
    meta = b.read(src)
    pilot.check_sam2(meta)
    require(meta["revision"] == stage["revision"] and all(
        b.sha(Path(meta["path"])/name)==h for name,h in meta["files"].items()),"snapshot drift")
    return stage,rows[:len(KEYS)],meta


def load(w,meta,dev,stage):
    # Capture the same native CPU parameter used by Noise before the FP16 cast.
    b = w.b
    orig = pilot.classify_sam2_embedding
    native = []
    def capture(net,masks,report):
        checked = orig(net,masks,report)
        p = getattr(net,TOKEN)
        require(p.device.type == "cpu" and p.is_floating_point(), "missing pristine token")
        native.append(p.detach().clone().contiguous())
        return checked
    with patch.object(pilot,"classify_sam2_embedding",capture):
        m = pilot.sam2(meta,dev,w)
    pt = m.pert
    require(len(native)==1 and m.manifest==stage["manifest_sha256"]
            and pt.model_hash==stage["model_state_sha256"]
            and len(pt.items)==302 and pt.mask_hash==b.digest(pt.mask)==stage["mask_sha256"],
            "SAM2 common state drift")
    p = getattr(m.model,TOKEN)
    require(p.is_contiguous() and all(
        x.untyped_storage().data_ptr()!=p.untyped_storage().data_ptr()
        for x in m.model.parameters() if x is not p), "token shares storage")
    x = native[0]
    scale = b.max_abs(x)
    require(scale>0 and list(x.shape)==[1,1,256], "token scale or shape")
    # Reuse Noise.apply unchanged, on a separate one-entry mask.  The shared
    # 302 tensors are sampled only once for each pair, then left in place.
    extra = copy.copy(pt)
    extra.items = [(TOKEN,p,x,"weight",scale)]
    item = dict(name=TOKEN,kind="weight",shape=list(x.shape),numel=x.numel(),
                source_dtype=str(x.dtype),max_abs_reference=scale,reference_bits=b.BITS,
                reference_lsb=b.LSB_FACTOR*scale,uniform_half_width=b.FLOOR*b.LSB_FACTOR*scale,
                reference=TOKEN,aliases=[TOKEN])
    extra.mask = [item]
    extra.mask_hash = b.digest(extra.mask)
    return m,extra,item


def verify(rows,ref,score):
    require(len(rows)==len(ref)==len(KEYS) and .5<=score<=1, "invalid cohort")
    for (a,k),r,old in zip(KEYS,rows,ref):
        require((a,k)==(r["sigma_pct"],r["trial_id"])==(old["sigma_pct"],old["trial_id"])
                and all(r[f]==old[f] for f in ("seed_weight","seed_bias"))
                and r["scope"]=="diagnostic" and r["changed_elements"] in range(1,257)
                and r["shared_state_verified"] is True, "invalid pair")
        for arm in ("fixed","perturbed"):
            x = r[arm]
            require(0<=x["score"]<=1 and x["retention"]==x["score"]/score and
                    ((x["status"]=="ok" and x["images"]==100) or
                     (x["status"]=="numeric_failure" and x["score"]==0)), "invalid arm")
        require(all(r["fixed"][k]==old[k] for k in ("status","score","retention")),
                "fixed arm did not reproduce prior trial")


def summarize(rows):
    levels = {}
    for a in pilot.LEVELS:
        group = [r for r in rows if r["sigma_pct"]==a]
        diff = [r["perturbed"]["retention"]-r["fixed"]["retention"] for r in group]
        level = dict(pairs=len(group),mean_delta_pp=100*statistics.mean(diff),
                     mean_abs_delta_pp=100*statistics.mean(map(abs,diff)),
                     max_abs_delta_pp=100*max(map(abs,diff)))
        for arm in ("fixed","perturbed"):
            section = [r[arm] for r in group]
            valid = [v["retention"] for v in section if v["status"]=="ok"]
            level[arm] = dict(mean_retention=statistics.mean(v["retention"] for v in section),
                              finite_mean_retention=statistics.mean(valid) if valid else None,
                              numeric_failures=len(group)-len(valid))
        levels[str(a)]=level
    return levels


def run():
    import torch
    w = prep.configure()
    b = w.b
    stage,ref,meta = source(b)
    dev = b.old.init_torch(0)
    b.offline()
    b.smoke(dev)
    m,extra,item = load(w,meta,dev,stage)
    p = getattr(m.model,TOKEN)
    pristine = p.detach().clone()
    handle = m.model.register_forward_hook(b.finite_hook)
    rows = []
    tic = time.monotonic()
    try:
        m.pert.restore()
        extra.restore()
        require(torch.equal(p,pristine) and b.model_digest(m.model)==stage["runtime_sha256"]
                and b.evaluate(m,True)==stage["full"]==stage["baseline"], "clean mismatch")
        base = stage["baseline_score"]
        for (a,k),old in zip(KEYS,ref):
            b.old.check()
            sw,sb = b.seed("sam2",a,k,"w"),b.seed("sam2",a,k,"b")
            fixed = w.trial(m,"sam2",a,k)
            require(torch.equal(p,pristine) and fixed["score"]==old["score"]
                    and fixed["status"]==old["status"], "historical replay drift")
            digest = b.model_digest(m.model)
            extra.apply(a/100,sw,sb)
            noisy = p.detach().clone()
            changed = int((noisy!=pristine).sum())
            require(changed and torch.isfinite(noisy).all().item(), "invalid token perturbation")
            extra.restore()
            require(torch.equal(p,pristine),"token restoration failed")
            extra.apply(a/100,sw,sb)
            require(torch.equal(p,noisy),"token replay drift")
            try:
                variant = dict(status="ok",reason=None,**b.evaluate(m))
            except (b.NumericFailure,b.large.NumericalFailure) as exc:
                variant = dict(status="numeric_failure",score=0.,reason=str(exc))
            extra.restore()
            require(torch.equal(p,pristine) and b.model_digest(m.model)==digest,"common state drift")
            rows.append(dict(scope="diagnostic",sigma_pct=a,trial_id=k,seed_weight=sw,seed_bias=sb,
                             shared_state_verified=True,fixed_state_sha256=digest,
                             token_sha256=audit.digest(noisy.cpu().numpy().tobytes()),
                             changed_elements=changed,
                             fixed=dict(fixed,retention=fixed["score"]/base),
                             perturbed=dict(variant,retention=variant["score"]/base)))
            if len(rows)%5==0:
                b.emit("sam2","pair_progress",dict(pairs=len(rows),timestamp=time.time()))
        verify(rows,ref,base)
    finally:
        handle.remove()
        extra.restore()
        m.pert.restore()
    require(torch.equal(p,pristine) and b.model_digest(m.model)==stage["runtime_sha256"]
            and b.evaluate(m)==stage["baseline"], "final restoration failed")
    b.emit("sam2","pair_rows",rows)
    require(b.read(b.ART/"sam2_pair_rows.json")==rows, "pair readback failed")
    return dict(state="paired_verified",scope="diagnostic",protocol_review_required=True,
                model="sam2",source=PILOT,source_rows_digest=stage["rows_digest"],
                spec_hash=stage["spec_hash"],manifest_sha256=m.manifest,
                clean=stage["baseline"],restored=True,model_state_sha256=m.pert.model_hash,
                fixed_mask_sha256=m.pert.mask_hash,perturbed_mask_sha256=b.digest(m.pert.mask+[item]),
                extra_token=item,extra_rule="B1.2 weight noise, own max abs, diagnostic only",
                reference_matches=len(rows),pairs=len(rows),rows_digest=b.digest(rows),
                levels=summarize(rows),seconds=time.monotonic()-tic,
                peak_bytes=torch.cuda.max_memory_allocated())


def main():
    import nice_plan_b_v12 as b
    job,art,token = identity()
    if sys.argv[1:]==["--child","sam2"]:
        try:
            result = run()
        except Exception as e:
            result = prep.diagnostics(e)
        b.emit("sam2","stage",result)
        return 0
    require(len(sys.argv)==1,"unexpected args")
    report = dict(job_id=job.name,request_sha256=token,code_commit=os.environ["COTS_GIT_COMMIT"],
                  scope="diagnostic",passed=False,formal_rows_added=0,new_candidate_rows=0)
    with (b.STORE/"adaptive_scheduler.lock").open("a") as lock, tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (art/"sam_report.json").exists(),"SAM2 job already recorded")
        try:
            previous = prep.gate(job.parent)
            require("sam2" in previous["outstanding"] and "sam2" not in previous["ledger"],
                    "unexpected target")
            report["previous_shard"]=previous["job_id"]
            report["sam2"]=prep.run_child(Path(__file__),"sam2",tmp,300,False)
            report["passed"]=report["sam2"]["state"]=="paired_verified"
        except Exception as exc:
            report["error"]=prep.diagnostics(exc)
            raise
        finally:
            report["timestamp"]=time.time()
            b.atom(art/"sam_report.json",report)
    return int(not report["passed"])


if __name__=="__main__":
    raise SystemExit(main())
