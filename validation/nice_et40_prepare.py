"""Run isolated CPU checks before the ET post-40 GPU pilots."""
import fcntl
import io
import os
import subprocess
import sys
import tempfile
import time
import traceback
import unittest
from pathlib import Path
import nice_et40_audit as audit
from nice_et40_audit import require

MODELS = ("wavlm", "sam2", "gemma3_1b")
AUDIT_ID = audit.PREFIX + "audit-r1"
AUDIT_SHA = "0a557c43a45d8f575f9c7916515e43cbb01534d79bb98d6289ad1d6ce145d338"


def completed(root, job_id, artifact, expected):
    f = root/job_id
    req, token = audit.request(f)
    ex = audit.read(f/"worker-exit.json")
    raw = (f/"artifacts"/artifact).read_bytes()
    require(ex["job_id"] == job_id and ex["code_commit"] == req["code_commit"]
            and type(ex["returncode"]) is int and ex["returncode"] == 0
            and ex["stopped"] is False and ex["timed_out"] is False
            and audit.digest(raw) == expected, "invalid repair predecessor")
    import json
    doc = json.loads(raw)
    require(doc["job_id"] == job_id and doc["request_sha256"] == token
            and doc["code_commit"] == ex["code_commit"] and doc["passed"] is True
            and doc["formal_rows_added"] == doc["new_candidate_rows"] == 0, "repair evidence drift")
    return doc


def gate(root):
    check = completed(root, AUDIT_ID, "repair_audit.json", AUDIT_SHA)
    history, previous = audit.history(root)
    require(history == check["history"] and previous["ledger"]["mamba2"] == check["mamba2"]
            and previous["job_id"] == check["previous_shard"], "prior audit changed")
    return previous


def diagnostic_path(n):
    import nice_plan_b_v12 as b
    return b.JOB/"diagnostic-store"/"models"/n


def configure():
    import nice_et36_worker as w
    w.ex.identity()
    w.directory = diagnostic_path
    w.b.STORE = w.JOB/"diagnostic-store"
    return w


def diagnostics(err):
    result = dict(state="blocked", error=type(err).__name__,
                  frames=[[Path(x.filename).name, x.name, x.lineno]
                          for x in traceback.extract_tb(err.__traceback__)[-9:]])
    if isinstance(err, (ValueError, RuntimeError, ImportError, AttributeError, KeyError, TypeError)):
        import re
        msg = str(err).splitlines()
        if msg and not re.search(r"token=|bearer|authorization|hf_|://|password|proxy=", msg[0], re.I):
            result["reason"] = re.sub(r"/[^ ]+", "<path>", msg[0])[:180]
    return result


def run_child(script, model, tmp, limit, prepare, extra=()):
    import nice_plan_b_v12_shards36_40 as prior
    import nice_plan_b_v12 as b
    env = prior.environment(model, time.time()+limit-10, tmp, prepare)
    result = b.ART/(model+"_stage.json")
    require(not result.exists(), "stage already attempted")
    try:
        proc = subprocess.run([str(prior.PY), "-B", "-u", str(script), "--child", model, *extra],
                              env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=limit)
    except subprocess.TimeoutExpired:
        return dict(state="timeout")
    if proc.returncode or not result.is_file():
        return dict(state="worker_error", returncode=proc.returncode)
    return b.read(result)


def child(model):
    import nice_plan_b_v12 as b
    import nice_et40_snapshot as snaps
    try:
        if model == "tests":
            names = ["test_et40_snapshot","test_et40_gemma","test_et40_wavlm"]
            suite = unittest.defaultTestLoader.loadTestsFromNames(names)
            test = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
            failures = [str(case) for case, _ in test.failures+test.errors]
            result = dict(state="verified" if test.wasSuccessful() and not test.skipped else "failed",
                          count=test.testsRun, failed=failures, skipped=len(test.skipped))
        else:
            configure()
            if model == "inventory":
                result = dict(state="reviewed", models=snaps.inventory())
            else:
                require(model in MODELS, "bad preparation target")
                result = snaps.prepare(model)
                if result["state"] == "prepared":
                    result["snapshot_sha256"] = b.sha(diagnostic_path(model)/"snapshot.json")
    except Exception as e:
        result = diagnostics(e)
    b.emit(model, "stage", result)


def main():
    import nice_plan_b_v12 as b
    job, art, token = audit.identity("prepare")
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        child(sys.argv[2])
        return
    require(len(sys.argv)==1, "invalid prep args")
    report = dict(job_id=job.name, code_commit=os.environ["COTS_GIT_COMMIT"], request_sha256=token,
                  audit_job=AUDIT_ID, formal_rows_added=0, new_candidate_rows=0, stages={}, passed=False)
    try:
        with (b.STORE/"adaptive_scheduler.lock").open("a") as lock, tempfile.TemporaryDirectory() as tmp:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            previous = gate(job.parent)
            report["previous_shard"] = previous["job_id"]
            for n in ("tests", *MODELS, "inventory"):
                if n in MODELS:
                    require(n in previous["outstanding"] and previous["states"][n]["state"] == "blocked",
                            "unexpected retry target")
                report["stages"][n] = run_child(Path(__file__), n, tmp, 180 if n=="inventory" else 450, True)
                b.atom(art/"prepare_status.json", report)
            require(report["stages"]["tests"]["state"] == "verified", "regression suite")
            report["passed"] = True  # controller passed, each model must still be prepared
    except Exception as e:
        report["error"] = diagnostics(e)
        raise
    finally:
        report["timestamp"] = time.time()
        b.atom(art/"prepare_report.json", report)


if __name__ == "__main__":
    main()
