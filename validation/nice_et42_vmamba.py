"""R2 VMamba-T handoff: byte and static layout verification only, CPU offline.

The two routes share a publisher. The SHA-256 below pins the operator's R2
receipt, not an independent upstream attestation. No model or pickle loader.
"""
import fcntl
import importlib.metadata
import importlib.util
import io
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import time

import nice_et40_audit as audit
import nice_et40_prepare as prep
import nice_et41_asset as predecessor
import nice_et41_vmamba as vm
from nice_et40_audit import require

PREFIX = "nice-error-tolerance-plan-b-20270102-v12-repair-vmamba-r"
BASE = Path("/var/lib/cots-lamcts")
HANDOFF = "64e9b98859fa735aca19ab35c47cb7bb1744fffd4b8c63367195fed380dce9ac"
SHA = "d855b57224a652bc692804932f88dc3a39b9028e64be99f745a7fd6792ca672a"
NAMES = ("release.raw", "api.raw")


def incoming(info):
    matches = [p for p in BASE.glob("et-vm-incoming.????????")
               if audit.digest(p.name.encode()) == HANDOFF]
    require(len(matches) == 1 and matches[0].resolve(strict=True) == matches[0],
            "missing or unexpected handoff path")
    seen = set()
    info["copies"] = {}
    dir_fd = os.open(matches[0], os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for name in NAMES:
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with os.fdopen(os.open(name, flags, dir_fd=dir_fd), "rb") as f:
                st = os.fstat(f.fileno())
                ident = st.st_dev, st.st_ino
                require(stat.S_ISREG(st.st_mode) and st.st_size == vm.SIZE and ident not in seen,
                        "duplicate or invalid handoff file")
                seen.add(ident)
                data = f.read(vm.SIZE + 1)
            require(len(data) == vm.SIZE and audit.digest(data) == SHA, "handoff digest mismatch")
            info["copies"][name] = dict(bytes=len(data), sha256=SHA)
    finally:
        os.close(dir_fd)
    # Only the bytes just verified are inspected, not a reopened filename.
    return data


def validate(info):
    require(vm.SOURCE["asset_id"] == 170189363 and vm.SOURCE["bytes"] == 121094026
            and vm.CONFIGURATION["variant"] == "VMamba-T[s1l8]"
            and vm.CONFIGURATION["depths"] == [2,2,8,2] and vm.CONFIGURATION["groups"] == 4
            and vm.CONFIGURATION["forward_type"] == "v05_noz", "variant drift")
    data = incoming(info)
    info["handoff_verified"] = True
    vm.inspect_zip(io.BytesIO(data), info)
    layout = info["layout"]
    require(layout["tensors"] == 276 and layout["parameters"] == 30249064
            and not (layout["missing"] or layout["unexpected"] or layout["mismatch"])
            and layout["all_finite"] and list(layout["head_weight"]) == [1000,768]
            and list(layout["head_bias"]) == [1000]
            and all(info["classifier.head."+key]["stdev"] > 0 for key in ("weight","bias"))
            and layout["recurrence"] == {k:14 for k in
                ("A_logs","Ds","x_proj_weight","dt_projs_weight","dt_projs_bias")},
            "invalid classification head or scan layout")
    info["layout_verified"] = True


def check(b, info):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU isolation")
    b.offline()
    info.update(source=vm.SOURCE, config=vm.CONFIGURATION, preprocessing=vm.TRANSFORM,
                sha256_basis="operator_R2_dual_GitHub_route", independent_upstream_hash=False,
                remote_code=False, pickle_deserialized=False, accuracy_tested=False,
                standard_eligible=False, operator_policy="pending_review",
                implementation_verified=False, handoff_verified=False, layout_verified=False)
    info["packages"] = {}
    for lib in ("torch","torchvision","timm","numpy","einops","triton","fvcore","mamba-ssm"):
        try:
            info["packages"][lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            info["packages"][lib] = None
    info["modules_discoverable"] = {k:importlib.util.find_spec(k) is not None for k in
        ("vmamba","csm_triton","csms6s","selective_scan_cuda_oflex","selective_scan_cuda_core",
         "selective_scan_cuda","mamba_ssm")}
    try:
        validate(info)
    except Exception as e:
        info["asset_error"] = prep.diagnostics(e)
    try:
        prior = predecessor.evidence(b.JOB.parent)
        info["local_data"] = vm.data_check(b)
        require(info["local_data"] == prior["local_data"]
                and info["local_data"]["frozen_images"] == 5000, "frozen cohort drift")
        info["data_verified"] = True
    except Exception as e:
        info["data_error"] = prep.diagnostics(e)
    if info["layout_verified"] and info.get("data_verified"):
        info.update(state="static_layout_verified",passed=True)


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1",ET_CACHE_ONLY="1",PYTHONDONTWRITEBYTECODE="1")
    import nice_plan_b_v12 as b
    job,art = b.JOB,b.ART
    req,token = audit.request(job)
    require(re.fullmatch(PREFIX+r"[1-9][0-9]*",job.name) and job.name == os.environ["COTS_JOB_ID"]
            and art.resolve() == (job/"artifacts").resolve()
            and req["code_commit"] == os.environ["COTS_GIT_COMMIT"]
            and req["entrypoint"] == "scripts/cuda_venv_exec.py"
            and req["args"] == ["validation/nice_et42_vmamba.py"],"static check identity")
    if sys.argv[1:] == ["--child","vmamba"]:
        info = dict(state="blocked", passed=False)
        try:
            check(b, info)
        except Exception as e:
            info["error"] = prep.diagnostics(e)
        b.emit("vmamba","stage",info)
        return
    require(len(sys.argv)==1,"unexpected arguments")
    report = dict(job_id=job.name, request_sha256=token, code_commit=req["code_commit"],
                  scope="static_only", passed=False, formal_rows_added=0, new_candidate_rows=0,
                  architecture_rows_added=0, source_job=predecessor.SOURCE)
    try:
        with (b.STORE/"adaptive_scheduler.lock").open("a") as lock, tempfile.TemporaryDirectory() as tmp:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            require("vmamba" in prep.gate(job.parent)["outstanding"], "unplanned target")
            stage = prep.run_child(Path(__file__),"vmamba",tmp,300,True)
            report.update(stage=stage, passed=stage.get("passed") is True
                          and stage["state"] == "static_layout_verified")
    except Exception as e:
        report["error"] = prep.diagnostics(e)
    finally:
        report["timestamp"] = time.time()
        b.atom(art/"vmamba_report.json",report)
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
