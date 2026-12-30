"""Read-only, CPU-side evidence check. No trial is promoted by this module."""
import hashlib
import math
import re
import sys
from pathlib import Path

import nice_et40_audit as audit
import nice_et40_pilot as pilot
import nice_et40_prepare as prep
from nice_et40_audit import canonical, read, require

SPEC = "4b29d2da109a009533a7d338f801c411ce9face0df02d5e5e2d71bbc0a17edbf"
PRECISION = "FP16 inference; FP32 noise arithmetic; native pristine CPU"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def seed(*values):
    return int(canonical(["B-v1.2-20261203", *values])[:15], 16)


def metrics(n, row, clean):
    if row.get("status") == "numeric_failure":
        require(row["score"] == 0 and row.get("reason"), "unsupported failure")
        return
    require(0 <= row["score"] <= 1, "invalid score")
    if n == "wavlm":
        words, errors = row["reference_words"], row["word_errors"]
        require(type(words) is int and words == clean["reference_words"] > 0
                and type(errors) is int and errors >= 0 and row["wer"] == errors/words
                and row["score"] == max(0., 1-row["wer"]), "invalid WER")
    else:
        require(row["images"] == 100, "wrong image count")


def check_rows(n, rows, stage, controls):
    clean = stage["baseline"]
    require(stage["full"] == clean and clean["score"] == stage["baseline_score"]
            and len(rows) == stage["count"] == 50 and canonical(rows) == stage["rows_digest"]
            and stage["restored"] is True and controls["restore"] is True
            and len(controls["floor"]) == 3, "pilot identity or controls changed")
    pilot.verify(rows, stage, seed)
    for row in [clean, *controls["floor"], *rows]:
        metrics(n, row, clean)
    for level in pilot.LEVELS:
        group = [r for r in rows if r["sigma_pct"] == level]
        require(all(r["checkpoint"] == stage["checkpoint"] for r in group), "checkpoint drift")
        if level in (10, 50):
            replay = controls["replay"][str(level)]
            require({"score","status","reason"} <= replay.keys() and
                    all(group[0][k] == v for k,v in replay.items()), "replay drift")
        valid = [r["retention"] for r in group if r["status"] == "ok"]
        stats = stage["levels"][str(level)]
        require(len(group) == stats["count"] == 10 and stats["numeric_failures"] == 10-len(valid)
                and math.isclose(stats["mean_retention"], sum(valid)/10)
                and (math.isclose(stats["finite_mean_retention"], sum(valid)/len(valid))
                     if valid else stats["finite_mean_retention"] is None), "pilot statistics drift")


def check(root, n, pilot_job, pilot_sha):
    root = Path(root)
    require(n in ("wavlm","sam2") and re.fullmatch(audit.PREFIX+r"pilot-r[1-9][0-9]*", pilot_job),
            "unrecognized release target")
    doc = prep.completed(root, pilot_job, "pilot_report.json", pilot_sha)
    req, _ = audit.request(root/pilot_job)
    script, source, src_sha, *targets = req["args"]
    require(script == "validation/nice_et40_pilot.py" and req["entrypoint"] == "scripts/cuda_venv_exec.py"
            and targets == doc["attempted"] == doc["planned"] and n in targets and n in doc["eligible"]
            and re.fullmatch(audit.PREFIX+r"prepare-r[1-9][0-9]*", source)
            and source == doc["prepare_job"], "invalid pilot lineage")
    orig = prep.completed(root, source, "prepare_report.json", src_sha)
    preq, _ = audit.request(root/source)
    require(preq["args"] == ["validation/nice_et40_prepare.py"] and orig["audit_job"] == prep.AUDIT_ID
            and orig["stages"]["tests"]["state"] == "verified" and
            orig["previous_shard"] == doc["previous_shard"] == audit.PINS["history"][-1]["job_id"],
            "invalid preparation lineage")
    _, last = audit.history(root)
    pilot.target_list([n], orig, last)
    info = doc["stages"][n]
    art = root/pilot_job/"artifacts"
    require(info["model"] == n and info["job_id"] == pilot_job and info["state"] == "eligible"
            and info["spec_hash"] == SPEC and info == read(art/(n+"_stage.json")), "pilot mismatch")
    formal = root/"nice-et-b-v12-store"
    identity = read(formal/"identity.json")
    require(identity["spec_hash"] == SPEC and
            identity["engine_sha256"] == sha(Path(__file__).with_name("nice_plan_b_v12.py"))
            and identity["registry_source_sha256"] == sha(Path(__file__).with_name("nice_plan_b_v11_registry.py")),
            "B1.2 engine mismatch")
    b = sys.modules.get("nice_plan_b_v12")
    if b is not None:
        require(canonical(b.SPEC) == SPEC and canonical(b.REG) == identity["registry_hash"], "runtime B1.2 drift")
    anchor = root/audit.PINS["history"][1]["job_id"]
    status = read(anchor/"artifacts/shard34_validation_status.json")
    require(status["candidate_rows"] == 370000 and
            not any(v["n"] for v in status["candidate_levels"].get(n, {}).values()), "prior overlap")
    for pattern in (f"*/models/{n}/s*_b*.jsonl", f"*/candidate-store/models/{n}/s*_b*.jsonl",
                    f"*/formal-extension-store/models/{n}/s*_b*.jsonl", f"*/artifacts/{n}_candidate_s*_b*.jsonl"):
        require(next(root.glob(pattern), None) is None, "existing raw records")
    snap = root/source/"diagnostic-store"/"models"/n/"snapshot.json"
    pre = orig["stages"][n]
    require(sha(snap) == pre["snapshot_sha256"], "snapshot manifest drift")
    meta = read(snap)
    require(meta["repo"] == info["checkpoint"] and meta["revision"] == pre["revision"] == info["revision"]
            and meta["files"] and all(Path(k).name == k and sha(Path(meta["path"])/k) == v
                                     for k,v in meta["files"].items()), "snapshot data changed")
    ctrl = read(art/(n+"_clean_control.json"))
    require(all(info[k] == ctrl[k] for k in pilot.FIELDS) and ctrl["precision"] == PRECISION
            and ctrl["files"] == meta["files"] and ctrl["runtime_model_sha256"] == info["runtime_sha256"]
            and canonical(ctrl["mask"]) == info["mask_sha256"] and ctrl["subset"] == info["baseline"]
            and ctrl["full"] == info["full"], "clean control drift")
    if n == "wavlm":
        norm = read(art/"wavlm_weight_norm.json")
        cohort = root.parent/"state/et-campaign-v01/librispeech-clean-100/manifest.json"
        require(meta["revision"] == "02c289c4471cd1ba4b0ff3e7c304afe395c5026a"
                and canonical(meta["files"]) == "589eb5844248f75515ef2fccb29311a827e5ee2c79ed3d875c6845018db20469"
                and norm["stage"] == "verified" and norm["unmapped"] == []
                and all(norm[k] is True for k in ("exact_native_kernel","exact_native_logits",
                                                   "exact_native_decode","exact_fp16_restore"))
                and norm["mask_sha256"] == info["mask_sha256"]
                and norm["manifest_sha256"] == info["manifest_sha256"]
                and norm["clean_wer"] == info["baseline"]["wer"] <= .4, "WavLM identity drift")
    else:
        pilot.check_sam2(meta)
        cohort = anchor/"candidate-store/models/sam/cohort.json"
        require(info["baseline_score"] >= .5, "SAM2 below floor")
    data = read(cohort)
    require(canonical(data) == info["manifest_sha256"] and len(data["rows"]) == 100, "cohort changed")
    if n == "wavlm":
        require(all(sha(cohort.parent/r["audio"]) == r["sha256"] for r in data["rows"]), "audio drift")
    rows = read(root/pilot_job/"diagnostic-store"/"models"/n/"pilot.json")
    require(rows == read(art/(n+"_pilot_rows.json")), "journal changed")
    check_rows(n, rows, info, read(art/(n+"_pilot_controls.json")))
    return dict(state="verified", passed=True, model=n, count=len(rows), job_id=pilot_job,
                pilot_sha256=pilot_sha, prepare_job=source, snapshot_sha256=pre["snapshot_sha256"],
                rows_digest=info["rows_digest"], mask_sha256=info["mask_sha256"], baseline=info["baseline"],
                prior_overlap=False, formal_rows_added=0, new_candidate_rows=0)
