"""Gemma 3 1B residual-stream ablation. Isolated clean diagnostics, no ET trials."""
import fcntl
import gc
import io
import math
import os
import re
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path

import nice_et40_audit as audit
import nice_et40_prepare as prep
from nice_et40_audit import require
from nice_et40_gemma import MODEL, TOKEN_SHA, WINDOW, _baseline

PREP = audit.PREFIX + "prepare-r1"
PREP_SHA = "845f2b378688c2f70fadb657228a262821884c303e1c04dd1b8a5646a09b668e"
IDENTITY = dict(model_state_sha256="b018f6eb1c9f2862621e062e1aa8c4abe9337df10fab70785a6bbc57eb3e0bb7",
                mask_sha256="caf09ecddda2a347f0be565e83d3a7c6bd5aa4121c58335d8cebe645e38d8b33",
                manifest_sha256=TOKEN_SHA, tokens=8020)
# Each switch is fixed for the whole corpus, never chosen per token or per window.
CASES = {"ffn15": (15, "post_feedforward_layernorm"),
         "attention15": (15, "post_attention_layernorm"),
         "attention0": (0, "post_attention_layernorm")}


@contextmanager
def residual(net, case, torch):
    """Promote one summand. The skip stays wide; linear inputs return to FP16."""
    first, name = CASES[case]
    body, handles, counts = net.model, [], {"wide": 0, "readout": 0}
    def wide(mod, args, out):
        require(out.dtype == torch.float16, "unexpected branch dtype")
        counts["wide"] += 1
        return out.float()

    def narrow(mod, args, out):
        require(out.dtype == torch.float32, "residual lost precision")
        if mod is body.norm:
            counts["readout"] += 1
        return out.half()

    try:
        handles.append(getattr(body.layers[first], name).register_forward_hook(wide))
        for i in range(first, len(body.layers)):
            layer = body.layers[i]
            if i > first:
                handles.append(layer.input_layernorm.register_forward_hook(narrow))
            if i > first or name == "post_attention_layernorm":
                handles.append(layer.pre_feedforward_layernorm.register_forward_hook(narrow))
        handles.append(body.norm.register_forward_hook(narrow))
        yield counts
    finally:
        for hook in reversed(handles):
            hook.remove()


def compare(rows, ref):
    """All windows must match the frozen cohort; never impute a failed NLL."""
    require(len(rows) == len(ref) == 16, "incomplete window list")
    deltas = []
    for i, (r, f) in enumerate(zip(rows, ref)):
        size = min(WINDOW, IDENTITY["tokens"] - i * WINDOW) - 1
        require(r["offset"] == f["offset"] == i * WINDOW and r["scored"] == f["scored"] == size
                and r["digest"] == f["digest"] and math.isfinite(f["nll"]), "mispaired window")
        if r["nll"] is not None:
            require(math.isfinite(r["nll"]), "numeric error")
            deltas.append((r["nll"] - f["nll"]) / size)
    out = dict(finite_windows=len(deltas), failed_offsets=[r["offset"] for r in rows if r["nll"] is None])
    if len(deltas) == 16:
        def ppl(v):
            return math.exp(sum(r["nll"] for r in v) / sum(r["scored"] for r in v))
        out.update(perplexity=ppl(rows), relative_ppl_delta=ppl(rows)/ppl(ref)-1,
                   max_abs_window_mean_nll_delta=max(map(abs, deltas)))
    return out


def windows(m, b, torch):
    # Match the original disjoint windows, 64-row loss chunks, and FP32 loss.
    rows = []
    with torch.inference_mode():
        for off in range(0, len(m.sub), WINDOW):
            b.old.check()
            ids = m.sub[off:off+WINDOW]
            x = ids.to(m.dev).unsqueeze(0)
            logits = m.model(input_ids=x, use_cache=False).logits[0]
            nll = None
            if bool(torch.isfinite(logits).all()):
                nll = 0.
                for j in range(0, len(ids)-1, 64):
                    z = logits[:-1][j:j+64].float()
                    nll += float(torch.nn.functional.cross_entropy(z, x[0,j+1:j+1+len(z)], reduction="sum"))
                    del z
                if not math.isfinite(nll):
                    nll = None
            rows.append(dict(offset=off, scored=len(ids)-1, digest=b.digest(ids.tolist()), nll=nll))
            del logits
    return rows


def evaluate(m, b, torch, ref=None):
    baseline = _baseline(m,b)
    rows = windows(m,b,torch)
    result = compare(rows, rows if ref is None else ref)
    if result["finite_windows"] == 16:
        require(baseline["status"] == "ok" and baseline["windows"] == 16
                and baseline["metrics"]["scored_tokens"] == 8004
                and math.isclose(result["perplexity"], baseline["metrics"]["perplexity"], rel_tol=1e-6),
                "inconsistent clean replay")
    else:
        require(baseline["status"] == "numeric_failure"
                and baseline["offset"] == result["failed_offsets"][0], "inconsistent failure replay")
    return dict(**result, rows=rows, baseline=baseline)


def compute():
    import torch
    import transformers
    w = prep.configure()
    b = w.b
    t0 = time.monotonic()
    suite = unittest.defaultTestLoader.loadTestsFromName("test_et41_gemma")
    test = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
    require(test.wasSuccessful() and not test.skipped and test.testsRun >= 4, "regression failed")
    doc = prep.completed(b.JOB.parent, PREP, "prepare_report.json", PREP_SHA)
    stage = doc["stages"][MODEL]
    src = b.JOB.parent/PREP/"diagnostic-store/models"/MODEL/"snapshot.json"
    require(stage["state"]=="prepared" and b.sha(src)==stage["snapshot_sha256"], "snapshot drift")
    meta = b.read(src)
    require(meta["revision"]==w.old.PINS[MODEL] and meta["repo"]==b.REG[MODEL]["checkpoint"]
            and meta["files"] and all(b.sha(Path(meta["path"])/f)==h for f,h in meta["files"].items()),
            "checkpoint mismatch")
    prep.diagnostic_path(MODEL).mkdir(parents=True, exist_ok=True)
    b.offline()
    dev = b.old.init_torch(0)
    b.smoke(dev)
    report = dict(state="diagnostic_only", protocol="clean_residual_ablation", model=MODEL,
                  revision=meta["revision"], identity=IDENTITY, tests=test.testsRun,
                  eligible=False, formal_rows_added=0, new_candidate_rows=0,
                  torch=str(torch.__version__), transformers=str(transformers.__version__), cases={})

    def load(fp32):
        m = w.language(MODEL, meta, torch.device("cpu") if fp32 else dev)
        require(dict(model_state_sha256=m.pert.model_hash, mask_sha256=m.pert.mask_hash,
                     manifest_sha256=m.manifest, tokens=len(m.sub))==IDENTITY, "input drift")
        if fp32:
            m.model.to(device=dev, dtype=torch.float32).eval()
            m.model.tie_weights()
            m.dev = dev
        else:
            m.pert.restore()
        return m

    ref = load(True)
    reference = evaluate(ref,b,torch)
    b.emit(MODEL,"fp32_windows",reference)
    report["fp32_ppl"] = reference["perplexity"]
    del ref
    gc.collect()
    torch.cuda.empty_cache()
    m = load(False)
    checksum = b.model_digest(m.model)
    native = evaluate(m,b,torch,reference["rows"])
    b.emit(MODEL,"native_windows",native)
    report["native"] = {k:v for k,v in native.items() if k!="rows"}
    require(native["failed_offsets"] and native["failed_offsets"][0]==0, "native failure changed")
    for case in CASES:
        try:
            with residual(m.model, case, torch) as calls:
                outcome = evaluate(m,b,torch,reference["rows"])
                require(calls["wide"] == calls["readout"] == 16 + outcome["baseline"]["windows"],
                        "unexpected hook coverage")
            outcome.update(calls=calls, start=CASES[case])
        except (ValueError, TypeError, RuntimeError, AttributeError) as err:
            if isinstance(err, torch.cuda.OutOfMemoryError):
                raise
            outcome = prep.diagnostics(err)
        b.emit(MODEL,case+"_windows",outcome)
        report["cases"][case] = {k:v for k,v in outcome.items() if k!="rows"}
        b.emit(MODEL,"residual_progress",report)
    require(b.model_digest(m.model)==checksum and _baseline(m,b)==native["baseline"],
            "weights or native execution drift")
    report.update(restored=True, runtime_model_sha256=checksum, peak_bytes=torch.cuda.max_memory_allocated(),
                  seconds=time.monotonic()-t0, complete=[k for k,v in report["cases"].items()
                                                        if v.get("finite_windows")==16])
    return report


def main():
    import nice_plan_b_v12 as b
    job, art = b.JOB, b.ART
    req, token = audit.request(job)
    require(re.fullmatch("nice-error-tolerance-plan-b-20261231-v12-repair-gemma-r[1-9][0-9]*",job.name)
            and job.name==os.environ["COTS_JOB_ID"] and art.resolve()==(job/"artifacts").resolve()
            and req["code_commit"]==os.environ["COTS_GIT_COMMIT"]
            and req["entrypoint"]=="scripts/cuda_venv_exec.py" and req["args"]==["validation/nice_et41_gemma.py"],
            "wrong repair identity")
    if sys.argv[1:]==["--child",MODEL]:
        try:
            outcome = compute()
        except Exception as err:
            outcome = prep.diagnostics(err)
        b.emit(MODEL,"stage",outcome)
        return
    require(len(sys.argv)==1,"invalid arguments")
    report = dict(job_id=job.name, code_commit=req["code_commit"], request_sha256=token, prepare_job=PREP,
                  formal_rows_added=0, new_candidate_rows=0, passed=False, stages={})
    with (b.STORE/"adaptive_scheduler.lock").open("a") as lock, tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(MODEL in prep.gate(job.parent)["outstanding"],"wrong target")
        b.atom(art/"gemma_status.json",report)
        result = prep.run_child(Path(__file__),MODEL,tmp,780,False)
        report["stages"][MODEL] = result
        report["passed"] = bool(result.get("restored") and result.get("complete"))
        report["timestamp"] = time.time()
        b.atom(art/"gemma_report.json",report)
        return int(not report["passed"])


if __name__=="__main__":
    raise SystemExit(main())
