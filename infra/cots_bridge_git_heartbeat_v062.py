#!/usr/bin/env python3
"""Independent Git heartbeat recovery for Bridge v0.6.1.

Does not start, stop, adopt, or modify jobs. Does not read or delete outbox
records. Publishes only a dedicated health file, never the existing REST
publisher's paths. Uses the existing Git mirror and a private temporary index.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import time

VERSION = "0.6.2-git-heartbeat"
BRANCH = "workstation-results"
LOCAL_REF = "refs/bridge-recovery/heartbeat-base"
REMOTE_PATH = "remote/health/bridge-git-heartbeat.json"


def read_json(path):
    try:
        obj = json.loads(path.read_text())
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def gpu_info():
    binary = shutil.which("nvidia-smi")
    if not binary:
        return [], "nvidia-smi not found in service PATH"
    try:
        p = subprocess.run(
            [binary, "--query-gpu=index,name,memory.total,memory.free,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=False)
        if p.returncode:
            return [], "nvidia-smi exit " + str(p.returncode)
        rows = []
        for line in p.stdout.splitlines():
            parts = [s.strip() for s in line.split(",")]
            if len(parts) != 6:
                continue
            index, name, total, free, util, temp = parts
            try:
                index, total, free = int(index), int(total), int(free)
                if not 0 <= free <= total or total <= 0:
                    continue
            except ValueError:
                continue
            rows.append(dict(index=index, name=name, memory_total_mb=total,
                             memory_free_mb=free, utilization_pct=util,
                             temperature_c=temp, source="nvidia-smi"))
        return rows, None if rows else "nvidia-smi returned no valid GPU rows"
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [], type(exc).__name__


def wrapper_alive(worker, job_id):
    if not worker or worker.get("job_id") != job_id:
        return False
    try:
        pid = int(worker["wrapper_pid"])
        if pid <= 1:
            return False
        proc = Path("/proc") / str(pid)
        fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        return (fields[0] != "Z" and
                fields[19] == str(worker["wrapper_start_ticks"]))
    except (OSError, ValueError, KeyError, IndexError):
        return False


def snapshot(root, job_id):
    job = root / "jobs" / job_id
    art = job / "artifacts"
    state = root / "state"
    worker = read_json(job / "worker-process.json")
    status = read_json(job / "supervisor-status.json")
    exit_status = read_json(job / "worker-exit.json")
    live = wrapper_alive(worker, job_id)
    valid_status = bool(status and status.get("job_id") == job_id)
    if not valid_status:
        status = {}
    if exit_status and exit_status.get("job_id") != job_id:
        exit_status = None
    gpu, gpu_error = gpu_info()
    scheduler = read_json(art / "scheduler_status.json")
    audit = read_json(art / "resume_audit.json")
    receipt = read_json(state / "receipts_v05" / (job_id + ".json"))
    sync = read_json(state / "control_sync_v06.json")
    health = read_json(state / "publisher_health_v06.json")
    return {
        "schema": 1, "bridge_heartbeat_version": VERSION,
        "transport": "git", "timestamp": time.time(),
        "hostname": socket.gethostname(), "cpu_count": os.cpu_count(),
        "loadavg": list(os.getloadavg()), "gpu": gpu, "gpu_error": gpu_error,
        "job_id": job_id, "running_job": job_id if live and not exit_status else None,
        "wrapper_identity_verified": live,
        "local_supervisor_state": status.get("state"),
        "local_supervisor_updated_at": status.get("updated_at"),
        "local_supervisor_started_at": status.get("started_at"),
        "local_receipt_present": bool(receipt and receipt.get("job_id") == job_id),
        "worker_exit": {k: exit_status.get(k) for k in
                        ("returncode", "finished_at", "timed_out", "stopped")}
                       if exit_status else None,
        "scheduler": scheduler,
        "resume_audit": audit,
        "control_sync": sync, "rest_publisher_health": health,
        "outbox_count": sum(1 for _ in (state / "outbox_v06").glob("*.json")),
        "note": "Independent health snapshot; not an acknowledgement of REST outbox delivery."
    }


class GitFailure(RuntimeError):
    pass


def git(mirror, args, env, data=None, timeout=90):
    # Never print Git stderr: origin or credential helpers may contain secrets.
    p = subprocess.run(["git", "-C", str(mirror), *args],
                       input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       env=env, timeout=timeout, check=False)
    if p.returncode:
        err = p.stderr.lower()
        category = ("non-fast-forward" if b"non-fast-forward" in err or b"fetch first" in err
                    else "authentication" if b"authentication" in err or b"403" in err
                    else "network" if b"could not resolve" in err or b"connection" in err
                    else "git-error")
        raise GitFailure(args[0] + ": " + category + " (exit " + str(p.returncode) + ")")
    return p.stdout.strip()


def publish(root, payload):
    mirror = root / "repo"
    if not (mirror / ".git").exists():
        raise RuntimeError("Git mirror missing")
    base_env = os.environ.copy()
    base_env.update(GIT_TERMINAL_PROMPT="0", GIT_AUTHOR_NAME="COTS Bridge",
                    GIT_AUTHOR_EMAIL="bridge@localhost",
                    GIT_COMMITTER_NAME="COTS Bridge",
                    GIT_COMMITTER_EMAIL="bridge@localhost")
    # No shared checkout, no force push, no use of the supervisor's index.
    git(mirror, ["fetch", "--no-tags", "--no-write-fetch-head", "origin",
                 "refs/heads/" + BRANCH + ":" + LOCAL_REF], base_env)
    parent = git(mirror, ["rev-parse", LOCAL_REF], base_env).decode("ascii")
    with tempfile.TemporaryDirectory(prefix="bridge-heartbeat-") as tmp:
        env = dict(base_env, GIT_INDEX_FILE=str(Path(tmp) / "index"))
        git(mirror, ["read-tree", parent], env)
        blob = git(mirror, ["hash-object", "-w", "--stdin"], env,
                   json.dumps(payload, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n").decode("ascii")
        git(mirror, ["update-index", "--add", "--cacheinfo",
                     "100644," + blob + "," + REMOTE_PATH], env)
        tree = git(mirror, ["write-tree"], env).decode("ascii")
        commit = git(mirror, ["commit-tree", tree, "-p", parent,
                              "-m", "Independent workstation Git heartbeat"], env).decode("ascii")
        git(mirror, ["push", "origin", commit + ":refs/heads/" + BRANCH], base_env)
    return commit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/var/lib/cots-lamcts", type=Path)
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--interval", type=int, default=0,
                    help="0 for one attempt; otherwise >=60 seconds between attempts")
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,160}", args.job_id):
        ap.error("invalid job id")
    if args.interval and args.interval < 60:
        ap.error("interval must be at least 60 seconds")
    lock_path = args.root / "state" / "git-heartbeat-v062.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                payload = snapshot(args.root, args.job_id)
                sha = publish(args.root, payload)
                print("Git heartbeat published:", sha, "GPU rows:", len(payload["gpu"]),
                      "wrapper live:", payload["wrapper_identity_verified"], flush=True)
            except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                # Only GitFailure contains deliberately sanitized diagnostics.
                print("Git heartbeat failed:", str(exc) if isinstance(exc, GitFailure)
                      else type(exc).__name__, flush=True)
                if not args.interval:
                    return 1
            if not args.interval:
                return 0
            time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
