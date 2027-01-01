"""Read-only snapshot of eight preselected, closed ET jobs' files. Publish digests only."""
import json
import os
from pathlib import Path
import re
import time

import nice_et40_audit as audit
from nice_et40_audit import require


PINNED = (
    ("nice-error-tolerance-plan-b-20261229-v12-adaptive-shard36", "efficientformerv2_replay.json", 221657, "1ff2ccdaecd5637565de4c9a21f929820d10292d27043825cbafd660c404c14e"),
    ("nice-error-tolerance-plan-b-20261229-v12-adaptive-shard36", "coat_replay.json", 28660, "5c3d1a5a395c538b099526eb80f2973fbc67ac2269e7849eae9b5f22f480adb5"),
    ("nice-error-tolerance-plan-b-20261229-v12-adaptive-shard36", "repvit_replay.json", 150277, "1ee8c2c30165581c750c0586ce6db868fa8672f11228b0cd5ff9c09926559d3f"),
    ("nice-error-tolerance-plan-b-20261230-v12-repair-prepare-r1", "prepare_status.json", 3822, "8fd1547aa70d54b2d2118e7adff2e884b2366c4ea81efd1bde723fd5095f95dc"),
    ("nice-error-tolerance-plan-b-20261230-v12-repair-pilot-r1", "pilot_status.json", 4744, "66404896bf69023110093ea7a89a1b42c0ef19569bde7cb3986a209c2874f4ea"),
    ("nice-error-tolerance-plan-b-20261230-v12-repair-pilot-r3", "pilot_status.json", 3026, "93ccfe202539aef5c3d7b69672c4068d02c0a63f547323746a9d706a8292661f"),
    ("nice-error-tolerance-plan-b-20270102-v12-repair-gemma2b-r1", "gemma2b_status.json", 4749, "170617261fa3daf5cc02d77bd1f953a4daa79a6c3ce94e08ae5b285c325ff2d1"),
    ("nice-error-tolerance-plan-b-20270102-v12-repair-gemmadiag-r1", "gemmadiag_status.json", 30158, "8db4421a7fa633e7ccb155aa1d0bbf9a142498354b7a84ed634c0d95eaa11337"),
)


def verify(root, job_id, name, size, sha):
    job = root/job_id
    path = job/"artifacts"/name
    require(path.resolve(strict=True) == path and path.is_file() and path.stat().st_size == size,
            "artifact type, location or size")
    require(audit.read(job/"worker-exit.json")["job_id"] == job_id,"missing exit evidence")
    raw = path.read_bytes()
    require(audit.digest(raw)==sha, "artifact drift")
    if name.startswith("gemma"):
        report = audit.read(path.with_name(name.replace("_status","_report")))
        require(report["job_id"] == job_id and report["passed"] is True
                and json.loads(raw) == dict(report,phase="finished"), "report mismatch")
    return dict(job=job_id, name=name, bytes=len(raw), sha256=sha)


def main():
    job = Path(os.environ["COTS_JOB_DIR"])
    art = Path(os.environ["COTS_JOB_ARTIFACT_DIR"])
    req, token = audit.request(job)
    require(job.name == os.environ["COTS_JOB_ID"] and art.resolve() == (job/"artifacts").resolve()
            and re.fullmatch("nice-error-tolerance-plan-b-20270102-v12-repair-statusproof-r[1-9][0-9]*",job.name)
            and req["entrypoint"] == "scripts/cuda_venv_exec.py"
            and req["args"] == ["validation/nice_et42_statusproof.py"]
            and req["code_commit"] == os.environ["COTS_GIT_COMMIT"], "wrong request")
    out = dict(job_id=job.name, code_commit=req["code_commit"], request_sha256=token,
               formal_rows_added=0, new_candidate_rows=0, checked=[], failed=[])
    for pin in PINNED:
        try:
            out["checked"].append(verify(job.parent,*pin))
        except Exception as exc:
            out["failed"].append(dict(job=pin[0], name=pin[1], error=type(exc).__name__))
    out.update(passed=len(out["checked"])==len(PINNED),timestamp=time.time())
    dest=art/"statusproof_report.json"
    with dest.open("x") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")
    return int(not out["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
