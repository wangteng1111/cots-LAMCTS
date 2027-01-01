"""Read-only Gemma 2 2B admission from the R2 handoff. No trial ledger writes."""
import fcntl
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import nice_et40_audit as audit
import nice_et40_prepare as prep
import nice_et40_release as release
import nice_et42_handoff as handoff
from nice_et40_audit import require

PREFIX = "nice-error-tolerance-plan-b-20270102-v12-repair-gemma2b-"
MODEL = "gemma2_2b"
REPO = "google/gemma-2-2b"
REV = "c5ebcd40d208330abc697524c919956e692655cf"
CONFIG = "56ee4e528fedfe70b2fabb0704eec9f2ef94461de936928220a3d6e7fac5ef98"
INCOMING_SHA = "49abc84c16909f1d0caa46ce5bc67e132401430f05c54806d6984f10ea593e82"
PIN = "51a105004fd2be4a8e7f9649da2e00cd54e2161ab1bf01871147cf93e4e0c966"
GIB = 1024**3


def check_manifest(doc):
    require(doc["model"] == "gemma2b" and doc["repo"] == REPO and doc["revision"] == REV
            and doc["files"]["config.json"]["sha256"] == CONFIG
            and (len(doc["files"]), doc["bytes"], doc["shards"], doc["tensors"])
            == (10, 10479239529, 3, 288)
            and handoff.digest(doc) == PIN, "R2 snapshot mismatch")


def incoming(root):
    found = [p for p in root.glob("et-incoming.????????")
             if audit.digest(p.name.encode()) == INCOMING_SHA]
    require(len(found) == 1 and found[0].is_dir() and found[0].resolve(strict=True) == found[0]
            and found[0].stat().st_uid == os.geteuid() and not found[0].stat().st_mode & 0o077,
            "invalid or unavailable handoff")
    return found[0]


def snapshot(w):
    import nice_et40_snapshot as snap
    repo, rev, history = snap._identity(w, MODEL)
    require(repo == REPO == w.b.REG[MODEL]["checkpoint"] and rev == REV
            and any(s.get("config_sha256") == CONFIG for s in history),
            "Gemma 2 reference changed")
    hub = incoming(w.JOB.parent.parent)
    doc = handoff.verify(hub, "gemma2b", REV)
    check_manifest(doc)
    folder = hub/("models--"+REPO.replace("/", "--"))/"snapshots"/REV
    meta = dict(path=str(folder), repo=REPO, revision=REV,
                files={k:v["sha256"] for k,v in doc["files"].items()})
    w.b.atom(prep.diagnostic_path(MODEL)/"snapshot.json", meta)
    return meta


def check_metric(metric, count):
    active = count - (count+511)//512
    require(count > 512 and metric["scored_tokens"] == active
            and 0 < metric["score"] <= 1 and metric["perplexity"] is not None
            and math.isfinite(metric["perplexity"]) and math.isfinite(metric["nll_sum"])
            and metric["mean_nll"] == metric["nll_sum"]/active
            and metric["score"] == math.exp(-metric["mean_nll"])
            and math.isclose(metric["perplexity"]*metric["score"], 1.0),
            "invalid inverse perplexity or token count")


def check_repeat(first, second, count):
    require(first == second and first["status"] == "ok" and first["windows"] == (count+510)//512,
            "FP16 baseline failed or changed")
    check_metric(first["metrics"], count)


def control(m, w, clean):
    b = w.b
    pt = m.pert
    runtime = b.model_digest(m.model)

    def restore():
        pt.restore()
        require(b.model_digest(m.model) == runtime and b.evaluate(m) == clean,
                "restoration drift")

    floors, replays = [], {}
    hook = m.model.register_forward_hook(b.finite_hook)
    try:
        for k in range(3):
            pt.apply(0, b.seed(MODEL,"floor",k,"w"), b.seed(MODEL,"floor",k,"b"))
            floors.append(b.evaluate(m))
            check_metric(floors[-1], len(m.sub))
        restore()
        for level in (10, 50):
            first = w.trial(m, MODEL, level, 0)
            pt.restore()
            second = w.trial(m, MODEL, level, 0)
            require(first == second and first["status"] in ("ok","numeric_failure"),
                    "replay drift")
            if first["status"] == "ok":
                check_metric(first, len(m.sub))
            else:
                require(first["score"] == 0 and first["reason"], "unsupported failure")
            replays[str(level)] = dict(trial_id=0, seed_weight=b.seed(MODEL,level,0,"w"),
                                       seed_bias=b.seed(MODEL,level,0,"b"), matched=True,
                                       result=first)
            restore()
    finally:
        hook.remove()
    return dict(floors=floors, replay=replays, runtime_model_sha256=runtime, restored=True)


def worker(out):
    import nice_plan_b_v12 as b
    import nice_et40_gemma as controls
    b.offline()
    w = prep.configure()
    require(b.digest(b.SPEC) == release.SPEC and b.SPEC["precision"] == release.PRECISION,
            "B1.2 identity drift")

    def progress(phase):
        b.emit("gemma2b", "status", dict(out, phase=phase, job_id=b.JOB.name, timestamp=time.time()))

    progress("verify_handoff")
    meta = snapshot(w)
    out.update(handoff_sha256=PIN, config_sha256=CONFIG, revision=REV,
               bytes=10479239529, shards=3, tensors=288)
    progress("load_offline")
    import torch
    import transformers as tr
    dev = b.old.init_torch(0)
    free, total = torch.cuda.mem_get_info(dev)
    require(free > 14*GIB and total-free < 3*GIB, "GPU busy or insufficient memory")
    b.smoke(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    # Raw token IDs are only retained in the job-local diagnostic store.
    emit = b.emit
    def emit_private(name, kind, obj):
        if name == MODEL and kind == "manifest":
            b.atom(prep.diagnostic_path(MODEL)/"manifest.json", obj)
        else:
            emit(name,kind,obj)
    b.emit = emit_private
    try:
        m = w.language(MODEL, meta, dev)
    finally:
        b.emit = emit
    require(type(m.model).__name__ == "Gemma2ForCausalLM" and m.model.config.model_type == "gemma2"
            and m.model.get_input_embeddings().weight is m.model.get_output_embeddings().weight
            and all(p.device == dev and p.dtype == torch.float16 for p in m.model.parameters()),
            "unexpected Gemma2 layout or precision")
    pt = m.pert
    pt.restore()
    require(pt.mask_hash == b.digest(pt.mask) and pt.count > 0, "mask drift")
    manifest = b.read(prep.diagnostic_path(MODEL)/"manifest.json")
    require(manifest["revision"] == REV and manifest["window"] == 512
            and manifest["token_ids"] == m.sub.tolist() and b.old.digest(m.sub.tolist()) == manifest["sha256"] == m.manifest
            and len(m.full) > len(m.sub) > 512, "manifest drift")
    out.update(mask_sha256=pt.mask_hash, model_state_sha256=pt.model_hash, spec_hash=release.SPEC,
               manifest_sha256=m.manifest, text_sha256=manifest["text_sha256"],
               dataset_fingerprint=manifest["dataset_fingerprint"], reference_sha256=b.large.QWEN_HASH,
               total_parameters=pt.total, eligible_parameters=pt.count, weight_data_loaded=True,
               precision=release.PRECISION, torch=str(torch.__version__), transformers=tr.__version__,
               cuda=torch.version.cuda, tokens=len(m.sub), full_tokens=len(m.full), window=512)
    progress("baseline")
    out["baseline"] = controls._baseline(m,b)
    out["repeat"] = controls._baseline(m,b)
    check_repeat(out["baseline"], out["repeat"], len(m.sub))
    out["baseline_verified"] = True
    progress("full")
    hook = m.model.register_forward_hook(b.finite_hook)
    try:
        out["full"] = b.evaluate(m, full=True)
        check_metric(out["full"], len(m.full))
    finally:
        hook.remove()
    progress("controls")
    out.update(control(m,w,out["baseline"]["metrics"]))
    out.update(state="verified", peak_bytes=torch.cuda.max_memory_allocated(dev))
    b.atom(prep.diagnostic_path(MODEL)/"clean_control.json",
           dict(model=MODEL, checkpoint=REPO, job_id=b.JOB.name,
                files=meta["files"], mask=pt.mask, excluded=pt.excluded, **out))


def main():
    import nice_plan_b_v12 as b
    job,art=b.JOB,b.ART
    req,token=audit.request(job)
    require(re.fullmatch(PREFIX+r"r[1-9][0-9]*",job.name) and job.name==os.environ["COTS_JOB_ID"]
            and art.resolve()==(job/"artifacts").resolve() and req["code_commit"]==os.environ["COTS_GIT_COMMIT"]
            and req["args"]==["validation/nice_et42_gemma.py"] and req["entrypoint"]=="scripts/cuda_venv_exec.py",
            "wrong Gemma job")
    if sys.argv[1:] == ["--child",MODEL]:
        result=dict(state="blocked", baseline_verified=False, formal_rows_added=0, new_candidate_rows=0)
        try:
            worker(result)
        except Exception as exc:
            result.update(state="blocked", error=prep.diagnostics(exc))
        b.emit(MODEL,"stage",result)
        return
    require(len(sys.argv)==1, "bad arguments")
    report=dict(job_id=job.name, request_sha256=token, code_commit=req["code_commit"], passed=False,
                model=MODEL, checkpoint=REPO, scope="offline_admission", protocol="B1.2",
                formal_rows_added=0, new_candidate_rows=0)
    try:
        with (b.STORE/"adaptive_scheduler.lock").open("a") as lock, tempfile.TemporaryDirectory() as tmp:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            prev=prep.gate(job.parent)
            require(MODEL in prev["outstanding"] and MODEL not in prev["ledger"], "unplanned target")
            report["previous_shard"]=prev["job_id"]
            for key in ("HF_TOKEN","HUGGING_FACE_HUB_TOKEN","HUGGINGFACE_HUB_TOKEN","HF_TOKEN_PATH"):
                os.environ.pop(key, None)
            os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                              HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
            run=prep.run_child(Path(__file__),MODEL,tmp,1350,False)
            report["stage"]=run
            require(run["state"]=="verified" and run["restored"] and run["baseline_verified"]
                    and "error" not in run and run["handoff_sha256"]==PIN and run["revision"]==REV, "Gemma admission incomplete")
            check_repeat(run["baseline"],run["repeat"],run["tokens"])
            check_metric(run["full"],run["full_tokens"])
            report["passed"]=True
    except Exception as exc:
        report["error"]=prep.diagnostics(exc)
    finally:
        report["timestamp"]=time.time()
        b.atom(art/"gemma2b_status.json",dict(report,phase="finished"))
        b.atom(art/"gemma2b_report.json",report)
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
