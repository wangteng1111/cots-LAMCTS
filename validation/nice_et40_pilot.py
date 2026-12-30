"""Sequential post-40 engineering pilots. Diagnostic keys never enter a candidate ledger."""
import fcntl
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path
import nice_et40_audit as audit
import nice_et40_prepare as prep
from nice_et40_audit import require


LEVELS = (10,20,30,40,50)
KEYS = [(s,k) for k in range(10) for s in LEVELS]
FIELDS = ("model", "job_id", "revision", "manifest_sha256", "mask_sha256",
          "model_state_sha256", "spec_hash", "baseline_score")


def verify(rows, base, seed):
    require(0 < len(rows) <= len(KEYS) and base["baseline_score"] > 0, "wrong pilot size")
    for r,(s,k) in zip(rows, KEYS):
        if r["model"]=="wavlm" and r["status"]=="ok":
            require(type(r["word_errors"]) is int and r["word_errors"]>=0
                    and r["reference_words"]==1694 and r["wer"]==r["word_errors"]/r["reference_words"]
                    and r["score"]==max(0.,1-r["wer"]), "invalid WavLM score")
        require(all(r[x] == base[x] for x in FIELDS)
                and r["scope"] == "diagnostic" and r["protocol"] == "B1.2"
                and type(r["sigma_pct"]) is int and r["sigma_pct"] == s
                and type(r["trial_id"]) is int and r["trial_id"] == k
                and r["seed_weight"] == seed(base["model"], s, k, "w")
                and r["seed_bias"] == seed(base["model"], s, k, "b")
                and math.isfinite(r["score"]) and r["retention"] == r["score"]/base["baseline_score"]
                and (r["status"]=="ok" or (r["status"]=="numeric_failure" and r["score"]==0)),
                "invalid or duplicate diagnostic row")


def target_list(names, doc, previous):
    require(names and len(set(names))==len(names), "empty or duplicate targets")
    for n in names:
        require(n in prep.MODELS and n in previous["outstanding"] and n not in previous["ledger"]
                and doc["stages"][n]["state"]=="prepared"
                and re.fullmatch("[a-f0-9]{64}", doc["stages"][n]["snapshot_sha256"]),
                "unprepared or completed target")
    return names


def admit(n, model, meta, w):
    import torch
    b = w.b
    pt = model.pert
    pt.restore()
    model.model.register_forward_hook(b.finite_hook)
    ck = b.model_digest(model.model)
    clean = b.evaluate(model)
    require(clean["score"]>0 and clean==b.evaluate(model), "invalid or unstable baseline")
    full = b.evaluate(model, True)
    require(full["score"]>0, "invalid full baseline")
    base = dict(model=n, job_id=b.JOB.name, revision=meta["revision"], checkpoint=meta["repo"],
                manifest_sha256=model.manifest, model_state_sha256=pt.model_hash,
                mask_sha256=pt.mask_hash, spec_hash=b.digest(b.SPEC), baseline_score=clean["score"])
    require(pt.mask_hash == b.digest(pt.mask), "mask changed")
    b.emit(n, "clean_control", dict(**base, runtime_model_sha256=ck, subset=clean, full=full,
                                    precision=b.SPEC["precision"], torch=str(torch.__version__),
                                    cuda=torch.version.cuda, files=meta["files"], mask=pt.mask, excluded=pt.excluded))

    def restore():
        pt.restore()
        require(b.model_digest(model.model)==ck and b.evaluate(model)==clean, "restore drift")

    floor = []
    for k in range(3):
        pt.apply(0, b.seed(n,"floor",k,"w"), b.seed(n,"floor",k,"b"))
        floor.append(b.evaluate(model))
    restore()
    repeats = {}
    for a in (10,50):
        first = w.trial(model,n,a,0)
        pt.restore()
        require(first == w.trial(model,n,a,0), "seed replay drift")
        repeats[str(a)] = first
        pt.restore()
    restore()
    b.emit(n, "pilot_controls", dict(floor=floor, replay=repeats, restore=True))
    rows = []
    for a,k in KEYS:
        b.old.check()
        start = time.monotonic()
        v = w.trial(model,n,a,k)
        if k==0 and str(a) in repeats:
            require(v==repeats[str(a)], "pilot replay drift")
        rows.append(dict(**base, scope="diagnostic", protocol="B1.2", sigma_pct=a, trial_id=k,
                         seed_weight=b.seed(n,a,k,"w"), seed_bias=b.seed(n,a,k,"b"),
                         seconds=time.monotonic()-start, retention=v["score"]/clean["score"], **v))
        if len(rows)%5==0:
            verify(rows,base,b.seed)
            b.atom(prep.diagnostic_path(n)/"pilot.json", rows)
            b.emit(n,"pilot_progress",dict(keys=len(rows), timestamp=time.time()))
    restore()
    saved = b.read(prep.diagnostic_path(n)/"pilot.json")
    require(len(saved)==50 and saved==rows, "pilot journal drift")
    verify(saved,base,b.seed)
    b.emit(n,"pilot_rows",saved)
    levels = {}
    for a in LEVELS:
        group = [r for r in saved if r["sigma_pct"]==a]
        valid = [r["retention"] for r in group if r["status"]=="ok"]
        levels[str(a)] = dict(count=len(group), numeric_failures=len(group)-len(valid),
                              mean_retention=sum(valid)/len(group),
                              finite_mean_retention=sum(valid)/len(valid) if valid else None)
    return dict(state="eligible", baseline=clean, full=full, count=len(saved), levels=levels,
                all_numeric_failure=all(r["status"]=="numeric_failure" for r in saved),
                runtime_sha256=ck, rows_digest=b.digest(saved), seconds=sum(r["seconds"] for r in saved),
                peak_bytes=torch.cuda.max_memory_allocated(), restored=True, **base)


def check_sam2(meta):
    require(meta["repo"]=="facebook/sam2.1-hiera-small" and
            meta["revision"]=="ee5bba1d82bb8749febdf90f45e84b687142ba03" and
            meta["files"].get("config.json")=="97ff9f65b76d107acda4247885f0a5555d0048850ae3c5f97183df289aaecde9",
            "wrong SAM2.1 image snapshot")


def classify_sam2_embedding(model, masks, report):
    # The one standalone no-memory token is not a matrix of affine weights.
    # Record the exact exception. Keep this pilot separate for protocol review.
    entries, aliases, excluded, unknown = masks(model)
    names = dict(model.named_parameters(remove_duplicate=False))
    token = names.get("no_memory_embedding")
    require(unknown==["no_memory_embedding"] and len(entries)==302 and token is not None
            and list(token.shape)==[1,1,256] and aliases[id(token)]==unknown
            and not any(p is token for _,p,*_ in entries), "unrecognized SAM2 layout")
    items=[x for x in excluded if x["name"]=="no_memory_embedding"]
    require(len(items)==1 and items[0]["reason"]=="unmapped" and items[0]["numel"]==256,
            "unknown SAM2 exclusion")
    items[0]["reason"]="independent_no_memory_embedding_pending_review"
    report["constant_token"]=items[0]
    report["protocol_review_required"]=True
    return entries,aliases,excluded,[]


def sam2(meta, dev, w):
    """Keep strict loading and the original cohort. Explain incompatible heads."""
    from unittest.mock import patch
    from transformers import Sam2Model
    original = Sam2Model.from_pretrained
    original_strict = w.strict_load
    original_masks = w.b.masks
    check_sam2(meta)
    def pinned_image_loader(cls, snapshot, expected):
        require(cls is Sam2Model and snapshot is meta and expected=="sam2", "unexpected segmentation class")
        # The pinned SAM2.1 checkpoint declares sam2_video in config.json.
        # Retain strict image-class loading, all four load checks and the original evaluator.
        model = original_strict(cls,snapshot,"sam2_video")
        require(type(model) is Sam2Model and all(hasattr(model,x) for x in
                ("vision_encoder","prompt_encoder","mask_decoder")), "missing SAM2 image components")
        import inspect
        entries,_,_,unknown = original_masks(model)
        report["token_usage"]=[line.strip()[:250] for line in inspect.getsource(cls).splitlines()
                               if "no_memory_embedding" in line and not line.strip().startswith("#")][:12]
        report["unmapped"] = {k:list(v.shape) for k,v in model.named_parameters() if k in unknown}
        report["affine_count"] = len(entries)
        return model

    report = {"source_type":w.b.read(Path(meta["path"])/"config.json").get("model_type")}

    def load(*args,**kw):
        model, info = original(*args,**kw)
        report.update(loaded_type=model.config.model_type, loaded_class=type(model).__name__)
        for key in ("missing_keys","mismatched_keys","unexpected_keys","error_msgs"):
            values = list(info.get(key) or [])
            report[key+"_count"] = len(values)
            if key != "error_msgs":
                report[key] = [str(v)[:140] for v in values[:24]]
        return model,info

    try:
        with patch.object(Sam2Model,"from_pretrained",staticmethod(load)), patch.object(
                w,"strict_load",pinned_image_loader), patch.object(
                w.b,"masks",lambda model:classify_sam2_embedding(model,original_masks,report)):
            return w.segment(meta,dev)
    finally:
        w.b.emit("sam2","load_review",report)


def compute(n, prepare_job, expected):
    import nice_plan_b_v12 as b
    w = prep.configure()
    src = b.JOB.parent/prepare_job/"diagnostic-store/models"/n/"snapshot.json"
    require(b.sha(src)==expected, "snapshot manifest drift")
    meta = b.read(src)
    require(meta["files"] and all(b.sha(Path(meta["path"])/f)==h for f,h in meta["files"].items()),
            "weight drift")
    prep.diagnostic_path(n).mkdir(parents=True,exist_ok=True)
    dev = b.old.init_torch(0)
    b.offline()
    b.smoke(dev)
    if n=="wavlm":
        from nice_et40_wavlm import audio
        m = audio(meta,dev)
    elif n=="sam2":
        m = sam2(meta,dev,w)
    elif n=="gemma3_1b":
        from nice_et40_gemma import diagnose
        diag = diagnose(meta,dev)
        if not diag["fp16_ok"]:
            return dict(state="diagnostic_only", modes={k:v.get("baseline",v.get("error"))
                                                          for k,v in diag["precision"].items()})
        m = w.language(n,meta,dev)
    else:
        raise ValueError("unknown model")
    if n=="sam2":
        import torch
        token=m.model.no_memory_embedding.detach().clone()
        result=admit(n,m,meta,w)
        require(torch.equal(m.model.no_memory_embedding,token),"SAM2 token drift")
        result.update(state="protocol_review", constant_embedding_unchanged=True, protocol_review_required=True)
        return result
    return admit(n,m,meta,w)


def run():
    import nice_plan_b_v12 as b
    job, art, token = audit.identity("pilot")
    if sys.argv[1:2] == ["--child"]:
        n, prepare_job, expected = sys.argv[2:]
        require(n in prep.MODELS and re.fullmatch(audit.PREFIX+r"prepare-r[1-9][0-9]*",prepare_job),
                "bad diagnostic source")
        try:
            result = compute(n,prepare_job,expected)
        except Exception as e:
            result = prep.diagnostics(e)
        b.emit(n,"stage",result)
        return
    prepare_job, digest, *names = sys.argv[1:]
    require(re.fullmatch(audit.PREFIX+r"prepare-r[1-9][0-9]*",prepare_job)
            and audit.request(job)[0]["args"][1:] == sys.argv[1:], "bad selector")
    report = dict(job_id=job.name, request_sha256=token, code_commit=os.environ["COTS_GIT_COMMIT"],
                  prepare_job=prepare_job, planned=names, attempted=[], stages={}, passed=False,
                  formal_rows_added=0,new_candidate_rows=0)
    with (b.STORE/"adaptive_scheduler.lock").open("a") as lock, tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = prep.gate(job.parent)
        doc = prep.completed(job.parent, prepare_job, "prepare_report.json", digest)
        target_list(names,doc,previous)
        report["inherited_blocked"] = [n for n in previous["outstanding"] if n not in names]
        report["previous_shard"] = previous["job_id"]
        for n in names:
            sha = doc["stages"][n]["snapshot_sha256"]
            # Each job is immutable. Reject a repeated attempt with the same
            # preparation, code and model even when the previous pilot failed.
            for other in job.parent.glob(audit.PREFIX+"pilot-r*"):
                if other == job or not (other/"artifacts/pilot_status.json").is_file():
                    continue
                p = audit.read(other/"artifacts/pilot_status.json")
                require(not (p["code_commit"]==report["code_commit"] and n in p["attempted"]
                             and p["prepare_job"]==prepare_job), "duplicate model attempt")
            report["attempted"].append(n)
            report["timestamp"] = time.time()
            b.atom(art/"pilot_status.json",report)
            report["stages"][n] = prep.run_child(Path(__file__),n,tmp,2400,False,(prepare_job,sha))
            b.atom(art/"pilot_status.json",report)
        report["eligible"] = [n for n,v in report["stages"].items() if v["state"]=="eligible"]
        report["protocol_review"] = [n for n,v in report["stages"].items() if v["state"]=="protocol_review"]
        report["passed"] = bool(report["eligible"] or report["protocol_review"])
        report["timestamp"] = time.time()
        b.atom(art/"pilot_report.json",report)
        return int(not report["passed"])


if __name__=="__main__":
    raise SystemExit(run())
