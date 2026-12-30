"""Read-only bridge handoff. Only write new evidence inside this repair job."""
import hashlib
import json
import os
import re
import time
from pathlib import Path

PINS = json.loads(Path(__file__).with_name("nice_et40_history.json").read_text())
PREFIX = "nice-error-tolerance-plan-b-20261230-v12-repair-"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def canonical(x):
    return digest(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def request(folder):
    req = read(folder / "worker-request.json")
    token = req.pop("request_sha256")
    require(req["job_id"] == folder.name and token == digest(json.dumps(req, sort_keys=True).encode()),
            "wrong request " + folder.name)
    return req, token


def identity(stage):
    job = Path(os.environ["COTS_JOB_DIR"])
    art = Path(os.environ["COTS_JOB_ARTIFACT_DIR"])
    req, token = request(job)
    require(job.name == os.environ["COTS_JOB_ID"] and art.resolve() == (job/"artifacts").resolve()
            and re.fullmatch(PREFIX + re.escape(stage) + r"-r[1-9][0-9]*", job.name)
            and req["code_commit"] == os.environ["COTS_GIT_COMMIT"]
            and req["entrypoint"] == "scripts/cuda_venv_exec.py"
            and req["args"][0] == "validation/nice_et40_" + stage + ".py", "repair identity")
    return job, art, token


def history(root):
    checked = []
    for pin in PINS["history"]:
        name = pin["job_id"]
        f = root / name
        req, token = request(f)
        done = read(f/"worker-exit.json")
        doc = read(f/"artifacts/shard_completion.json")
        require(token == pin["request_sha256"] and done["job_id"] == name
                and done["code_commit"] == req["code_commit"] == pin["code_commit"]
                and type(done["returncode"]) is int and done["returncode"] == pin["returncode"]
                and done["stopped"] is False and done["timed_out"] is False, "unsafe exit " + name)
        require(canonical(doc) == pin["completion_digest"], "completion drift " + name)
        if done["returncode"] == 1:
            require(doc["audit"] == "partial" and doc["outstanding"] and doc["ledger_verified"] is True
                    and doc["anchor"] == PINS["history"][1]["job_id"] and doc["formal_rows_added"] == 0
                    and doc["new_candidate_rows"] == 0, "unexplained partial")
        checked.append(dict(pin, audit=doc["audit"]))
    require(len(checked) == 8 and len(doc["outstanding"]) == 14 and doc["remaining_base_rows"] == 171883
            and doc["candidate_rows"] == 370000 and doc["architecture_rows"] == 5000, "handoff totals")
    return checked, doc


def replays(root):
    path = root/PINS["history"][3]["job_id"]/"artifacts"
    result = {}
    for name, pin in PINS["replays"].items():
        raw = (path/(name+"_replay.json")).read_bytes()
        rows = json.loads(raw)["results"]
        keys = [(r["sigma"], r["trial_id"]) for r in rows]
        require(len(keys) == len(set(keys)) and [list(k) for k in keys] == pin["keys"]
                and all(r["matches"] is True for r in rows), "invalid replay " + name)
        result[name] = dict(pin, samples=len(keys), local_sha256=digest(raw),
                            byte_match=digest(raw)==pin["sha256"])
    return result


def check_ledger(root, doc):
    import nice_plan_b_v12_shards36_40 as prior
    status = read(root/prior.jid(34)/"artifacts/shard34_validation_status.json")
    require(status["candidate_rows"] == 370000 and status["candidate_base_complete"] == 40
            and all(not any(x["n"] for x in status["candidate_levels"].get(n, {}).values())
                    for n in prior.ALL), "prior target overlap")
    src = root/doc["job_id"]/"architecture-store/models/mamba2"
    actual = prior.validate("mamba2", src)
    require(doc["ledger"] == {"mamba2": actual} and actual["rows"] == 5000, "Mamba2 raw mismatch")
    return actual


def main():
    import fcntl
    import nice_plan_b_v12 as b
    job, art, token = identity("audit")
    report = dict(job_id=job.name, code_commit=os.environ["COTS_GIT_COMMIT"], request_sha256=token,
                  formal_rows_added=0, new_candidate_rows=0, formal_ledger_read_only=True, passed=False)
    try:
        with (b.STORE/"adaptive_scheduler.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            report["history"], doc = history(job.parent)
            report.update(previous_shard=doc["job_id"], outstanding=doc["outstanding"],
                          inherited_candidates=doc["candidate_rows"], remaining_base_rows=doc["remaining_base_rows"])
            report["replays"] = replays(job.parent)
            report["replay_keys"] = sum(d["samples"] for d in report["replays"].values())
            report["mamba2"] = check_ledger(job.parent, doc)
            require(report["replay_keys"]==41 and all(d["byte_match"] for d in report["replays"].values()),
                    "archive mismatch")
            report["passed"] = True
    except Exception as e:
        report.update(error=type(e).__name__, reason=str(e)[:160] if isinstance(e, ValueError) else None)
        raise
    finally:
        report["timestamp"] = time.time()
        b.atom(art/"repair_audit.json", report)


if __name__ == "__main__":
    main()
