"""Matched diagnostic perturbations for two Gemma residual policies, no ledger."""
import fcntl
import io
import math
import os
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path

import nice_et40_audit as audit
import nice_et40_prepare as prep
import nice_et41_gemma as g
from nice_et40_audit import require
from nice_et40_gemma import MODEL, WINDOW, _baseline

PREFIX = "nice-error-tolerance-plan-b-20261231-v12-repair-"
PREVIOUS = PREFIX+"gemma-r1"
PREVIOUS_SHA = "cb836093bc1b28620ebf5bfecc8f0fd734303696f6208373b7fb10c0b38f913b"
CASES = ("attention15", "attention0")
LEVELS = (10,20,30,40,50)
KEYS = [(s,k) for k in range(3) for s in LEVELS]


def compact(base):
    # The shared baseline helper labels a finite, underflowed exp(-NLL) as
    # invalid_baseline. Preserve it as a finite zero for a noisy evaluation.
    n = base["windows"]
    require(1 <= n <= 16, "window count")
    if base["status"]=="numeric_failure":
        require(base["offset"]==(n-1)*WINDOW,"failure location")
        return dict(status="numeric_failure", windows=n, offset=base["offset"],
                    error=base["error"], score=0., perplexity=None, mean_nll=None)
    v = base["metrics"]
    require(base["status"] in ("ok","invalid_baseline") and n==16 and v["scored_tokens"]==8004
            and math.isfinite(v["mean_nll"]) and v["mean_nll"]>=0
            and v["score"]==math.exp(-v["mean_nll"]) and
            v["perplexity"]==(math.exp(v["mean_nll"]) if v["mean_nll"]<700 else None),
            "invalid metrics")
    return dict(status="ok", windows=n, offset=None, score=v["score"],
                perplexity=v["perplexity"], mean_nll=v["mean_nll"])


def probe(m,b,torch):
    # Never apply or restore between the three forwards. Check all parameter
    # versions and identities, including the shared embeddings.
    def versions():
        if any(torch.is_inference(p) for p in m.model.parameters()):
            return b.model_digest(m.model)
        return [(name,id(p),p._version) for name,p in m.model.named_parameters(remove_duplicate=False)]
    stamp = versions()
    values = {"native": compact(_baseline(m,b))}
    for case in CASES:
        with g.residual(m.model,case,torch) as calls:
            values[case] = compact(_baseline(m,b))
            require(calls["wide"]==calls["readout"]==values[case]["windows"],"hook coverage")
    require(stamp==versions(), "weights changed during pair")
    return values


def summarize(rows, clean, seed):
    require(len(rows)==len(KEYS) and all(clean[c]["score"]>0 for c in CASES), "incomplete diagnostic")
    for row,(level,k) in zip(rows,KEYS):
        require((row["sigma_pct"],row["trial_id"])==(level,k)
                and row["seed_weight"]==seed(MODEL,level,k,"w")
                and row["seed_bias"]==seed(MODEL,level,k,"b"),"pair or seed drift")
        for c in ("native",*CASES):
            v = row["results"][c]
            require(math.isfinite(v["score"]) and (v["status"]=="ok" and v["windows"]==16
                    or v["status"]=="numeric_failure" and v["offset"]==(v["windows"]-1)*WINDOW
                    and v["score"]==0. and v["perplexity"] is None),"missing or invalid outcome")
            if c!="native":
                require(v["retention"]==v["score"]/clean[c]["score"],"retention mismatch")
    out = {}
    for s in LEVELS:
        group = [r["results"] for r in rows if r["sigma_pct"]==s]
        summary = {"pairs":len(group),"native_failures":sum(v["native"]["status"]!="ok" for v in group)}
        for c in CASES:
            good = [v[c]["retention"] for v in group if v[c]["status"]=="ok"]
            summary[c] = dict(numeric_failures=len(group)-len(good), mean_retention=sum(good)/len(group),
                              finite_mean_retention=sum(good)/len(good) if good else None)
        summary["jointly_finite"] = sum(all(v[c]["status"]=="ok" for c in CASES) for v in group)
        out[str(s)] = summary
    return out


def compute():
    import torch
    import transformers
    w = prep.configure()
    b = w.b
    t0 = time.monotonic()
    tests = unittest.defaultTestLoader.loadTestsFromName("test_et41_residual")
    done = unittest.TextTestRunner(stream=io.StringIO()).run(tests)
    require(done.wasSuccessful() and not done.skipped and done.testsRun>=5, "residual regression failed")
    prior = prep.completed(b.JOB.parent,PREVIOUS,"gemma_report.json",PREVIOUS_SHA)["stages"][MODEL]
    require(prior["restored"] and prior["identity"]==g.IDENTITY and prior["complete"]==list(CASES)
            and str(torch.__version__)==prior["torch"] and str(transformers.__version__)==prior["transformers"],
            "predecessor or environment changed")
    source = prep.completed(b.JOB.parent,g.PREP,"prepare_report.json",g.PREP_SHA)["stages"][MODEL]
    src = b.JOB.parent/g.PREP/"diagnostic-store/models"/MODEL/"snapshot.json"
    require(b.sha(src)==source["snapshot_sha256"],"snapshot changed")
    meta = b.read(src)
    require(meta["revision"]==prior["revision"]==w.old.PINS[MODEL] and meta["repo"]==b.REG[MODEL]["checkpoint"]
            and meta["files"] and all(b.sha(Path(meta["path"])/f)==h for f,h in meta["files"].items()),
            "checkpoint changed")
    prep.diagnostic_path(MODEL).mkdir(parents=True,exist_ok=True)
    b.offline()
    dev = b.old.init_torch(0)
    b.smoke(dev)
    m = w.language(MODEL,meta,dev)
    pt = m.pert
    require(dict(model_state_sha256=pt.model_hash,mask_sha256=pt.mask_hash,manifest_sha256=m.manifest,
                 tokens=len(m.sub))==g.IDENTITY and b.digest(pt.mask)==pt.mask_hash,"experiment identity")
    pt.restore()
    clean = probe(m,b,torch)
    require(clean["native"]==compact(prior["native"]["baseline"]) and all(
        clean[c]==compact(prior["cases"][c]["baseline"]) for c in CASES), "clean drift")
    restored = []

    def restore(label):
        pt.restore()
        require(b.model_digest(m.model)==prior["runtime_model_sha256"]
                and m.manifest==g.IDENTITY["manifest_sha256"] and b.old.digest(m.sub.tolist())==m.manifest
                and probe(m,b,torch)==clean, "restore mismatch")
        restored.append(label)

    def paired(s,k):
        sw, sb = b.seed(MODEL,s,k,"w"), b.seed(MODEL,s,k,"b")
        pt.apply(0 if s=="floor" else s/100,sw,sb)
        values = probe(m,b,torch)
        for c in CASES:
            values[c]["retention"] = values[c]["score"]/clean[c]["score"]
        return dict(sigma_pct=0 if s=="floor" else s, trial_id=k, seed_weight=sw, seed_bias=sb,
                    floor_only=s=="floor", results=values)

    restore("repeat_clean")
    floors = [paired("floor",k) for k in range(3)]
    restore("after_floor")
    report = dict(model=MODEL, protocol="paired_residual_diagnostic", identity=g.IDENTITY,
                  revision=meta["revision"], spec_hash=b.digest(b.SPEC), tests=done.testsRun,
                  runtime_model_sha256=prior["runtime_model_sha256"], state="diagnostic_only",
                  formal_rows_added=0,new_candidate_rows=0,eligible=False, clean=clean, floors=floors,
                  restore_checks=restored, replayed=[], cases={c:g.CASES[c] for c in CASES})
    b.emit(MODEL,"residual_controls",report)
    rows = []
    for s,k in KEYS:
        b.old.check()
        rows.append(paired(s,k))
        if len(rows)%5==0:
            restore("after_trial_"+str(k))
            b.emit(MODEL,"paired_progress",dict(pairs=len(rows),timestamp=time.time()))
            b.atom(prep.diagnostic_path(MODEL)/"pairs.json",rows)
    for s in (10,50):
        require(paired(s,0)==rows[KEYS.index((s,0))],"seed replay drift")
        report["replayed"].append([s,0])
    restore("after_replay")
    saved = b.read(prep.diagnostic_path(MODEL)/"pairs.json")
    require(saved==rows,"disk mismatch")
    report.update(levels=summarize(rows,clean,b.seed),pairs=len(rows),rows_digest=b.digest(rows),
                  seconds=time.monotonic()-t0,peak_bytes=torch.cuda.max_memory_allocated(),restored=True)
    b.emit(MODEL,"paired_rows",rows)
    return report


def main():
    import nice_plan_b_v12 as b
    job, art = b.JOB,b.ART
    req, token = audit.request(job)
    require(re.fullmatch(PREFIX+r"residual-r[1-9][0-9]*",job.name)
            and job.name==os.environ["COTS_JOB_ID"] and art.resolve()==(job/"artifacts").resolve()
            and req["code_commit"]==os.environ["COTS_GIT_COMMIT"]
            and req["entrypoint"]=="scripts/cuda_venv_exec.py"
            and req["args"]==["validation/nice_et41_residual.py"],"wrong repair identity")
    if sys.argv[1:]==["--child",MODEL]:
        try:
            result = compute()
        except Exception as err:
            result = prep.diagnostics(err)
        b.emit(MODEL,"stage",result)
        return
    require(len(sys.argv)==1,"unexpected arguments")
    report = dict(job_id=job.name,code_commit=req["code_commit"],request_sha256=token,
                  formal_rows_added=0,new_candidate_rows=0,passed=False,stages={},
                  prior_job=PREVIOUS,prior_report_sha256=PREVIOUS_SHA)
    with (b.STORE/"adaptive_scheduler.lock").open("a") as lock, tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(MODEL in prep.gate(job.parent)["outstanding"],"wrong target")
        b.atom(art/"residual_status.json",report)
        result = prep.run_child(Path(__file__),MODEL,tmp,780,False)
        report["stages"][MODEL] = result
        if result.get("restored") and result.get("pairs")==15:
            rows = b.read(art/(MODEL+"_paired_rows.json"))
            report["passed"] = (b.digest(rows)==result["rows_digest"] and
                                summarize(rows,result["clean"],b.seed)==result["levels"])
        report["timestamp"] = time.time()
        b.atom(art/"residual_report.json",report)
        return int(not report["passed"])


if __name__=="__main__":
    raise SystemExit(main())
