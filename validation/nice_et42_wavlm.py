"""B1.2 WavLM continuation. Append only new, restored 100-trial blocks.

The source job owns block zero at every level. A separate pilot owns s010_b01.
A failed run can leave verified blocks, but never updates a previous job or
the formal ledger. Retry with the next run number and the same code commit.
"""
import fcntl
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import nice_et40_audit as audit
import nice_et40_prepare as prep
import nice_et40_release as release
import nice_et41_wavlm as old
from nice_et40_audit import canonical, read, require

PREFIX = 'nice-error-tolerance-plan-b-20270102-v12-repair-wavlm-'
# Published pilot used the same scorer, before timestamps were added to the mutable journal.
PILOT_COMMIT = '9e461fa98109fd3b24a3049dcadf0e35d268de72'
SOURCE = old.JOB_PREFIX + 'r1'
PIN = '271345594c36e7fcc2332cbf68e07079c87fe1b05ac5495236099023a9a85b02'
SCRIPT = 'validation/nice_et42_wavlm.py'
ENTRY = 'scripts/cuda_venv_exec.py'
ALL = {f's{a:03}_b{i:02}.jsonl': (a, i) for a in old.LEVELS for i in range(10)}
ZERO = {f for f, (_, i) in ALL.items() if i == 0}
PILOT = {'s010_b01.jsonl'}
PLAN = {'pilot': PILOT, 'fill': set(ALL) - ZERO - PILOT}


def check(row, base, job, a, k):
    require(type(k) is int and 100 <= k < 1000 and a in old.LEVELS
            and type(row["trial_id"]) is int and type(row["sigma_pct"]) is int
            and row["trial_id"] == k and row["sigma_pct"] == a
            and row["job_id"] == job and row["model"] == "wavlm" and row["experiment"] == "B1.2"
            and row["checkpoint_revision"] == base["revision"]
            and row["sigma_weight"] == row["sigma_bias"] == a/100
            and row["reference_bits"] == row["floor_pct_lsb"] == 10 and row["floor_distribution"] == "uniform"
            and row["seed_weight"] == release.seed("wavlm", a, k, "w")
            and row["seed_bias"] == release.seed("wavlm", a, k, "b")
            and all(row[f] == base[f] for f in old.META)
            and row["baseline_score"] == base["subset"] > 0
            and math.isfinite(row["seconds"]) and row["seconds"] > 0
            and row["status"] in ("ok","numeric_failure")
            and math.isfinite(row["score"]) and row["retention"] == row["score"]/base["subset"],
            "WavLM continuation row drift")
    release.metrics("wavlm", row, {"reference_words":1694})


def validate(path, filename, base, job):
    a, i = ALL[filename]
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    require(i > 0 and len(rows) == 100 and path.is_file() and not path.is_symlink(), "wrong block size")
    for k, row in enumerate(rows, start=i*100):
        check(row, base, job, a, k)
    return dict(job_id=job, sha256=release.sha(path), restored=True, n=100,
                numeric_failures=sum(r["status"] != "ok" for r in rows),
                finite_zeros=sum(r["status"] == "ok" and r["score"] == 0 for r in rows),
                retention_sum=sum(r["retention"] for r in rows),
                seconds=sum(r["seconds"] for r in rows))


def ended(job):
    req, token = audit.request(job)
    ex = read(job/"worker-exit.json")
    require(ex["job_id"] == job.name and ex["code_commit"] == req["code_commit"]
            and req["entrypoint"] == ENTRY and type(ex["returncode"]) is int, "invalid predecessor")
    return req, token, ex["returncode"] == 0 and ex["stopped"] is False and ex["timed_out"] is False


def source(root):
    job = root/SOURCE
    req, token, ok = ended(job)
    f = job/"artifacts/wavlm_report.json"
    require(ok and release.sha(f) == PIN, "missing pinned block zero report")
    report = read(f)
    require(req["args"] == ["validation/nice_et41_wavlm.py"] and report["passed"] is True
            and report["request_sha256"] == token and report["code_commit"] == req["code_commit"]
            and report["job_id"] == SOURCE and report["new_candidate_rows"] == 500
            and report["formal_rows_added"] == 0 and report["stage"]["restored"] is True, "bad block zero")
    require(prep.gate(root)["job_id"] == report["previous_shard"], "history drift")
    identity = read(root/"nice-et-b-v12-store/identity.json")
    require(identity["spec_hash"] == release.SPEC
            and identity["engine_sha256"] == release.sha(Path(__file__).with_name("nice_plan_b_v12.py"))
            and identity["registry_source_sha256"] == release.sha(Path(__file__).with_name("nice_plan_b_v11_registry.py")),
            "engine drift")
    prep.completed(root, old.PILOT, "pilot_report.json", old.PIN)
    stage, refs, prior = old.references(root)
    folder = job/"candidate-store/models/wavlm"
    base = read(folder/"baseline.json")
    cohort = root.parent/"state/et-campaign-v01/librispeech-clean-100/manifest.json"
    data = read(cohort)
    require(canonical(data) == base["manifest_sha256"] and len(data["rows"]) == 100
            and all(release.sha(cohort.parent/r["audio"]) == r["sha256"] for r in data["rows"]),
            "frozen audio drift")
    require(old.verify(folder, SOURCE, base, refs) == report["stage"]["data"]
            and stage["baseline"] == report["release"]["baseline"]
            and read(folder/"floor_only.json") == prior["floor"]+[prior["replay"][str(a)] for a in (10,50)],
            "original WavLM evidence drift")
    return report, base


def merge(dest, entries, allowed):
    require(set(entries) <= allowed and not set(entries).intersection(dest), "overlap or foreign block")
    dest.update(entries)


def previous(job, phase, run, commit, base):
    """Admit only completed jobs or sealed blocks from a terminated earlier attempt."""
    root = job.parent
    prior, passed = {}, []
    allowed_jobs = {SOURCE, job.name}
    for d in sorted(root.glob(PREFIX+"*")):
        if d == job or not d.is_dir():
            continue
        match = re.fullmatch(PREFIX+r"(pilot|fill)-r([1-9][0-9]*)", d.name)
        require(match and not d.is_symlink(), "unknown WavLM repair job")
        mode, number = match[1], int(match[2])
        require((mode == phase and number < run) or (mode == "pilot" and phase == "fill"),
                "later run already exists")
        req, token, ok = ended(d)
        allowed_codes = {commit}
        if mode == "pilot" and phase == "fill" and number == 1:
            allowed_codes.add(PILOT_COMMIT)
        require(req["args"] == [SCRIPT, mode] and req["code_commit"] in allowed_codes, "prior code changed")
        allowed_jobs.add(d.name)
        journal = d/"artifacts/wavlm_blocks.json"
        blocks = read(journal)["blocks"] if journal.exists() else {}
        if blocks:
            validate_journal(d, base, blocks, token)
        merge(prior, blocks, PLAN[mode])
        if ok:
            doc = read(d/"artifacts/wavlm_report.json")
            require(doc["passed"] is True and doc["job_id"] == d.name and doc["phase"] == mode
                    and doc["request_sha256"] == token and doc["code_commit"] == req["code_commit"]
                    and doc["source_sha256"] == PIN and doc["formal_rows_added"] == 0
                    and doc["stage"]["state"] == "verified" and doc["stage"]["blocks"] == blocks
                    and doc["stage"]["restored"] is True and doc["stage"]["rows"] == 100*len(blocks)
                    and doc["digest"] == canonical(doc["accepted_blocks"]) and doc["new_candidate_rows"] == 100*len(PLAN[mode]),
                    "prior report drift")
            passed.append(doc)
    require(len(passed) == (1 if phase == "fill" else 0), "pilot missing or repeated stage")
    if phase == "fill":
        require(passed[0]["phase"] == "pilot" and PILOT <= prior.keys()
                and passed[0]["accepted_blocks"] == {k: prior[k] for k in PILOT}, "pilot mismatch")
    for pattern in ("*/models/wavlm/s*_b*.jsonl", "*/candidate-store/models/wavlm/s*_b*.jsonl",
                    "*/formal-extension-store/models/wavlm/s*_b*.jsonl", "*/artifacts/wavlm_candidate_s*_b*.jsonl"):
        for p in root.glob(pattern):
            owner = p.relative_to(root).parts[0]
            name = p.name.removeprefix("wavlm_candidate_")
            require(owner in allowed_jobs and ((owner == SOURCE and name in ZERO)
                    or (name in prior and prior[name]["job_id"] == owner)), "foreign WavLM trial data")
    return prior


def validate_journal(job, base, blocks, token):
    art = job/"artifacts"
    ledger = read(art/"wavlm_blocks.json")
    stamp = ledger.pop("timestamp", None)
    if stamp is not None:
        require(type(stamp) in (int, float) and math.isfinite(stamp) and stamp > 0, "bad journal time")
    require(ledger == dict(job_id=job.name,request_sha256=token,
            source_sha256=PIN,blocks=blocks), "journal drift")
    for name, entry in blocks.items():
        require(name in ALL and name not in ZERO, "not a continuation")
        p = art/("wavlm_candidate_"+name)
        require(validate(p, name, base, job.name) == entry, "invalid candidate or hash")
        require(release.sha(job/"candidate-store/models/wavlm"/name) == entry["sha256"], "local mirror drift")


def worker(names, token):
    import torch
    import nice_plan_b_v12 as b
    from nice_et40_wavlm import audio
    w = prep.configure()
    job = b.JOB
    stage, _, prior = old.references(job.parent)
    original = job.parent/SOURCE/"candidate-store/models/wavlm"
    base = read(original/"baseline.json")
    path = job/"candidate-store/models/wavlm"
    path.mkdir(parents=True)
    for f in ("snapshot.json", "baseline.json", "floor_only.json"):
        b.syncfile(original/f, path/f)
    meta = read(path/"snapshot.json")
    require(meta["revision"] == stage["revision"] and meta["repo"] == stage["checkpoint"]
            and all(b.sha(Path(meta["path"])/f) == h for f,h in meta["files"].items()),"snapshot mismatch")
    dev = b.old.init_torch(0)
    free, total = torch.cuda.mem_get_info(dev)
    require(free > 6*2**30 and total-free < 3*2**30, "GPU 0 busy")
    b.offline()
    b.smoke(dev)
    m = audio(meta, dev)
    pt = m.pert
    pt.restore()
    m.model.register_forward_hook(b.finite_hook)
    clean = b.evaluate(m)
    require(clean == b.evaluate(m) == b.evaluate(m,True) == stage["baseline"]
            and b.model_digest(m.model) == stage["runtime_sha256"], "baseline mismatch")
    current = dict(model="wavlm",protocol="B1.2",checkpoint=meta["repo"],revision=meta["revision"],files=meta["files"],
                   model_state_sha256=pt.model_hash,manifest_sha256=m.manifest,mask_sha256=pt.mask_hash,
                   subset=clean["score"],full=clean["score"],spec_hash=b.digest(b.SPEC),precision=b.SPEC["precision"],
                   mask=pt.mask,excluded=pt.excluded,torch=str(torch.__version__),cuda=torch.version.cuda)
    require(canonical(current) == canonical(base), "WavLM model or cohort drift")
    controls = []
    for k in range(3):
        pt.apply(0,b.seed("wavlm","floor",k,"w"),b.seed("wavlm","floor",k,"b"))
        controls.append(b.evaluate(m))
    require(controls == prior["floor"], "floor drift")
    for a in (10,50):
        pt.restore()
        first = w.trial(m,"wavlm",a,0)
        pt.restore()
        require(first == w.trial(m,"wavlm",a,0) == prior["replay"][str(a)], "replay drift")
        controls.append(first)
    def restore():
        pt.restore()
        require(b.model_digest(m.model) == stage["runtime_sha256"] and b.evaluate(m) == clean, "restore drift")
    restore()
    require(controls == read(path/"floor_only.json"), "controls changed")
    blocks = {}
    start = time.monotonic()
    count = 0
    for name in names:
        a,i = ALL[name]
        p = path/(name+".partial")
        with p.open("x") as h:
            for k in range(i*100,(i+1)*100):
                b.old.check()
                t = time.monotonic()
                v = w.trial(m,"wavlm",a,k)
                r = dict(experiment="B1.2",model="wavlm",sigma_pct=a,sigma_weight=a/100,sigma_bias=a/100,
                         floor_pct_lsb=10,floor_distribution="uniform",reference_bits=10,
                         checkpoint_revision=meta["revision"],trial_id=k,seed_weight=b.seed("wavlm",a,k,"w"),
                         seed_bias=b.seed("wavlm",a,k,"b"),retention=v["score"]/clean["score"],baseline_score=clean["score"],
                         mask_sha256=pt.mask_hash,manifest_sha256=m.manifest,model_state_sha256=pt.model_hash,
                         seconds=time.monotonic()-t,gpu=0,job_id=job.name,**v)
                check(r,base,job.name,a,k)
                h.write(json.dumps(r,allow_nan=False)+"\n")
                count += 1
                if count%25 == 0:
                    h.flush()
                    os.fsync(h.fileno())
                    b.emit("wavlm","progress",dict(timestamp=time.time(),rows=count,sigma=a,trial_id=k,
                               planned=100*len(names),elapsed=time.monotonic()-start,verified_blocks=len(blocks)))
        restore()
        blocks[name] = validate(p, name, base, job.name)
        p.rename(path/name)
        b.syncfile(path/name,b.ART/("wavlm_candidate_"+name))
        b.emit("wavlm","blocks",dict(job_id=job.name,timestamp=time.time(),request_sha256=token,source_sha256=PIN,blocks=blocks))
    if not names:
        b.emit("wavlm","blocks",dict(job_id=job.name,timestamp=time.time(),request_sha256=token,source_sha256=PIN,blocks={}))
    return dict(state="verified",blocks=blocks,restored=True,baseline=clean,rows=count,
                seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(dev))


def main():
    import nice_plan_b_v12 as b
    job, art = b.JOB, b.ART
    req, token = audit.request(job)
    match = re.fullmatch(PREFIX+r"(pilot|fill)-r([1-9][0-9]*)", job.name)
    require(match and job.name == os.environ["COTS_JOB_ID"] and art.resolve() == (job/"artifacts").resolve()
            and req["code_commit"] == os.environ["COTS_GIT_COMMIT"] and req["entrypoint"] == ENTRY
            and req["args"] == [SCRIPT,match[1]], "wrong continuation job")
    phase, run = match[1], int(match[2])
    if sys.argv[1:] == ["--child","wavlm"]:
        try:
            names = read(art/"wavlm_plan.json")["todo"]
            require(names == sorted(set(names)) and set(names) <= PLAN[phase], "bad plan")
            result = worker(names, token)
        except Exception as exc:
            result = prep.diagnostics(exc)
        b.emit("wavlm","stage",result)
        return
    require(sys.argv[1:] == [phase], "invocation drift")
    doc = dict(job_id=job.name,phase=phase,request_sha256=token,code_commit=req["code_commit"],
               source_job=SOURCE,source_sha256=PIN,formal_rows_added=0,new_candidate_rows=0,
               formal_ledger_read_only=True,passed=False)
    try:
        with (b.STORE/"adaptive_scheduler.lock").open("a") as lock, tempfile.TemporaryDirectory() as tmp:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            src, base = source(job.parent)
            require(canonical(b.SPEC) == release.SPEC and canonical(b.REG) ==
                    read(b.STORE/"identity.json")["registry_hash"], "B1.2 registry drift")
            prior = previous(job, phase, run, req["code_commit"], base)
            todo = sorted(PLAN[phase] - prior.keys())
            doc.update(todo=todo,planned=100*len(todo),previous_blocks=len(prior))
            b.emit("wavlm","plan",doc)
            stage = prep.run_child(Path(__file__),"wavlm",tmp,900 if phase=="pilot" else 6800,False)
            doc["stage"] = stage
            require(stage["state"] == "verified" and stage["restored"] is True and stage["rows"] == len(todo)*100
                    and set(stage["blocks"]) == set(todo), "incomplete scoring")
            validate_journal(job, base, stage["blocks"], token)
            require(source(job.parent)[0] == src, "source changed during run")
            merge(prior, stage["blocks"], PLAN[phase])
            require(set(prior) == (PILOT if phase=="pilot" else set(ALL)-ZERO), "incomplete coverage")
            total = 100*len(prior)
            doc.update(passed=True,accepted_blocks=prior,digest=canonical(prior),
                       new_candidate_rows=100*len(PLAN[phase]),computed_rows=100*len(todo),
                       wavlm_total=500+total,candidate_rows=src["candidate_rows"]+total,
                       remaining_base_rows=src["remaining_base_rows"]-total,
                       complete_models=src["complete_models"]+int(phase=="fill"),
                       numeric_failures=sum(d["numeric_failures"] for d in prior.values()))
    except Exception as exc:
        doc["error"] = prep.diagnostics(exc)
    finally:
        doc["timestamp"] = time.time()
        b.emit("wavlm","report",doc)
    return int(not doc["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
