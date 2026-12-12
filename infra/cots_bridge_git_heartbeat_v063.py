#!/usr/bin/env python3
"""Dynamic, read-only Git heartbeat for Bridge v0.6.x.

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
import math
import statistics

VERSION = "0.6.3-dynamic-git-heartbeat"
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


JOB_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,160}")
PILOT_MODELS = ("yolov8", "yolo11", "yolo11x", "yolov10")
PILOT_LEVELS = (0, 10, 20, 30, 40, 50)
MAX_PILOT_BYTES = 8 * 1024 * 1024

def bounded_json(path, limit=2*1024*1024):
    try:
        if path.stat().st_size > limit:
            return None
        return read_json(path)
    except OSError:
        return None

def finite_number(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None

def metric_stats(values):
    v = [x for x in (finite_number(y) for y in values) if x is not None]
    return {"n":len(v),"min":min(v),"median":statistics.median(v),"max":max(v)} if v else None

def file_mtime(p):
    try: return p.stat().st_mtime
    except OSError: return None

def job_kind(job):
    req=bounded_json(job/"worker-request.json") or {}
    argv=req.get("args",[])
    targets=[str(req.get("entrypoint",""))]+([str(x) for x in argv] if isinstance(argv,list) else [])
    if any("nice_detection_nms_pilot" in x for x in targets) or "detection-pilot" in job.name:
        return "detection_pilot"
    if any("nice_plan_b_repair" in x for x in targets) or "repair-shard" in job.name:
        return "repair"
    if any("nice_plan_b" in x for x in targets) or "adaptive-shard" in job.name:
        return "formal_shard"
    return "other"

def discover_jobs(root):
    records=[]
    for job in (root/"jobs").iterdir():
        if not job.is_dir() or job.is_symlink() or not JOB_ID_RE.fullmatch(job.name):
            continue
        w=bounded_json(job/"worker-process.json")
        st=bounded_json(job/"supervisor-status.json")
        ex=bounded_json(job/"worker-exit.json")
        if not st or st.get("job_id")!=job.name:st={}
        if not ex or ex.get("job_id")!=job.name:ex=None
        if not w or w.get("job_id")!=job.name:w={}
        if not (w or st or ex):continue
        # Validate the wrapper PID and start ticks, not merely a stale "running" JSON.
        live=wrapper_alive(w,job.name) and ex is None
        ts=max([v for v in (finite_number(st.get("updated_at")),finite_number(w.get("started_at")),
                 finite_number(st.get("started_at")),finite_number((ex or {}).get("finished_at"))) if v is not None] or [0])
        records.append({"job_id":job.name,"kind":job_kind(job),"live":live,"timestamp":ts,
             "state":"running" if live else "exited" if ex else "unverified",
             "returncode":(ex or {}).get("returncode"),"exit_time":(ex or {}).get("finished_at")})
    return sorted(records,key=lambda r:(r["timestamp"],r["job_id"]),reverse=True)

def choose_job(records, requested=None):
    live=[x for x in records if x["live"]]
    if requested:
        return next((x for x in records if x["job_id"]==requested),None),live
    # Report all verified wrappers if concurrent jobs exist; never silently claim only one.
    if live:return live[0],live
    # Exited job is only historical context, not current running work.
    return next((x for x in records if x["state"]=="exited"),None),live

def read_pilot_rows(p):
    # Pilot records are small, append-only JSONL. Ignore a trailing in-progress write.
    try:
        with p.open("rb") as f: raw=f.read(MAX_PILOT_BYTES+1)
    except OSError:
        return [],{"available":False,"invalid_lines":0,"truncated":False}
    if len(raw)>MAX_PILOT_BYTES:
        return [],{"available":True,"invalid_lines":0,"truncated":True}
    lines=raw.splitlines()
    incomplete=bool(raw and not raw.endswith(b"\n"))
    if incomplete:lines=lines[:-1]
    rows=[];invalid=0;seen=set()
    for line in lines:
        try:
            r=json.loads(line)
            if not isinstance(r,dict):raise ValueError()
            key=(r.get("sigma"),r.get("trial"))
            if key[0] not in PILOT_LEVELS or not isinstance(key[1],int) or not 0<=key[1]<(1 if key[0]==0 else 5) or key in seen:raise ValueError()
            seen.add(key);rows.append(r)
        except (ValueError,TypeError):invalid+=1
    return rows,{"available":True,"invalid_lines":invalid,"truncated":False,"partial_line":incomplete}

def pilot_progress(job):
    art=job/"artifacts";state=bounded_json(art/"detection_pilot_status.json") or {}
    models={}
    for n in PILOT_MODELS:
        p=art/(n+"_pilot.jsonl");rows,health=read_pilot_rows(p)
        summary=bounded_json(art/(n+"_pilot_summary.json"))
        ok=[r for r in rows if r.get("status")=="ok" and isinstance(r.get("variants"),dict)]
        variants={}
        keys=sorted({k for r in ok for k in r["variants"] if isinstance(k,str)})
        for k in keys:
            paired=[(r["variants"].get("reference"),r["variants"].get(k)) for r in ok]
            paired=[(ref,v) for ref,v in paired if isinstance(ref,dict) and isinstance(v,dict)]
            ref_times=[];times=[];speed=[];delta=[];counts=[];out_counts=[];decode=[];coco=[];timeouts=0;ref_timeouts=0;identical=0
            for ref,v in paired:
                t=finite_number(v.get("nms_sec"));rt=finite_number(ref.get("nms_sec"))
                if t is not None:times.append(t)
                if rt is not None:ref_times.append(rt)
                if t is not None and t>0 and rt is not None:speed.append(rt/t)
                a=finite_number(ref.get("score"));b=finite_number(v.get("score"))
                if a is not None and b is not None:delta.append(abs(a-b))
                for field,dest in (("candidate_counts",counts),("output_counts",out_counts)):
                    vs=v.get(field)
                    if isinstance(vs,list):dest.extend(vs)
                decode.append(v.get("decode_sec"));coco.append(v.get("cocoeval_sec"))
                timeouts+=v.get("timeout_warning") is True;ref_timeouts+=ref.get("timeout_warning") is True
                identical+=v.get("identical_detections") is True
            variants[k]={"paired_trials":len(paired),"nms_seconds":metric_stats(times),
                "reference_nms_seconds":metric_stats(ref_times),"paired_speedup":metric_stats(speed),
                "candidate_counts_per_image":metric_stats(counts),"output_counts_per_image":metric_stats(out_counts),
                "decode_seconds":metric_stats(decode),"cocoeval_seconds":metric_stats(coco),
                "max_abs_map_delta":max(delta) if delta else None,"identical_detection_trials":identical,
                "timeout_trials":timeouts,"reference_timeout_trials":ref_timeouts}
        per_level={str(a):sum(r["sigma"]==a for r in rows) for a in PILOT_LEVELS}
        latest=rows[-1] if rows else {}
        models[n]={"state":(state.get("states") or {}).get(n),"completed_trials":len(rows),
            "expected_trials":26,"finite_paired_trials":len(ok),"nonfinite_trials":sum(r.get("status")=="nonfinite_prediction" for r in rows),
            "levels":per_level,"latest_trial":{k:latest.get(k) for k in ("sigma","trial","status")} if latest else None,
            "last_record_mtime":file_mtime(p),"forward_seconds":metric_stats([r.get("forward_sec") for r in ok]),
            "variants":variants,"final_summary":summary,"journal_health":health}
    return {"job_id":job.name,"status":state or None,"models":models,
            "completed_trials":sum(v["completed_trials"] for v in models.values()),"expected_trials":104,
            "formal_rows_added":0,"note":"Counts cover fully written pilot rows; in-progress trials are not inferred."}

def repair_progress(job):
    art=job/"artifacts"
    manifest=bounded_json(art/"repair_manifest.json")
    dependency=bounded_json(art/"dependency_status.json")
    models={}
    for p in sorted(art.glob("*_repair.json")):
        d=bounded_json(p)
        if not d:continue
        n=d.get("model")
        if not isinstance(n,str) or not JOB_ID_RE.fullmatch(n):continue
        # Allowlist only: never publish traceback, raw exception, paths, env or credentials.
        models[n]={k:d.get(k) for k in ("stage","timestamp","error_type","returncode",
            "original_checkpoint","candidate_checkpoint","revision","tokenizer","is_fast")}
    return {"job_id":job.name,"manifest":manifest,"dependencies":dependency,"models":models}

def dynamic_snapshot(root, requested=None):
    records=discover_jobs(root)
    selected,live=choose_job(records,requested)
    if selected:
        payload=snapshot(root,selected["job_id"])
    else:
        gpu,gpu_error=gpu_info();state=root/"state"
        payload={"schema":1,"bridge_heartbeat_version":VERSION,"transport":"git","timestamp":time.time(),
            "hostname":socket.gethostname(),"cpu_count":os.cpu_count(),"loadavg":list(os.getloadavg()),
            "gpu":gpu,"gpu_error":gpu_error,"job_id":None,"running_job":None,
            "wrapper_identity_verified":False,"local_supervisor_state":None,"scheduler":None,"resume_audit":None,
            "control_sync":bounded_json(state/"control_sync_v06.json"),"rest_publisher_health":bounded_json(state/"publisher_health_v06.json"),
            "outbox_count":sum(1 for _ in (state/"outbox_v06").glob("*.json"))}
    payload.update(selection_mode="fixed" if requested else "auto",
        job_kind=selected["kind"] if selected else None,active_jobs=live,
        active_job_count=len(live),selection_ambiguous=len(live)>1,
        recent_jobs=records[:8],
        note="Read-only local snapshot; does not acknowledge REST delivery. Recent exited jobs are historical.")
    # Preserve the newest repair/pilot reports after formal shard handoff.
    for kind,func,key in (("repair",repair_progress,"repair"),("detection_pilot",pilot_progress,"detection_pilot")):
        rec=next((r for r in live if r["kind"]==kind),None) or next((r for r in records if r["kind"]==kind and r["state"]=="exited"),None)
        payload[key]=func(root/"jobs"/rec["job_id"]) if rec else None
    formal=next((r for r in live if r["kind"]=="formal_shard"),None) or next((r for r in records if r["kind"]=="formal_shard" and r["state"]=="exited"),None)
    if formal:
        art=root/"jobs"/formal["job_id"]/"artifacts"
        payload["latest_formal"]={"job_id":formal["job_id"],"live":formal["live"],
            "scheduler":bounded_json(art/"scheduler_status.json"),"resume_audit":bounded_json(art/"resume_audit.json"),
            "completion":bounded_json(art/"shard_completion.json")}
    else:payload["latest_formal"]=None
    # Round-trip through strict JSON; never send malformed numeric values.
    return payload

def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);jobs=root/"jobs";jobs.mkdir()
        pid=os.getpid()
        ticks=Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]
        def put(p,obj):
            p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj))
        for jid,live,stamp in (("old-adaptive-shard08",False,100),("new-detection-pilot",True,200),("stale-adaptive-shard09",False,300)):
            job=jobs/jid
            put(job/"worker-process.json",{"job_id":jid,"wrapper_pid":pid,"wrapper_start_ticks":ticks if live else "0","started_at":stamp})
            put(job/"supervisor-status.json",{"job_id":jid,"state":"running","updated_at":stamp})
        put(jobs/"old-adaptive-shard08"/"worker-exit.json",{"job_id":"old-adaptive-shard08","returncode":0,"finished_at":101})
        records=discover_jobs(root);selected,live=choose_job(records)
        assert selected["job_id"]=="new-detection-pilot" and len(live)==1
        art=jobs/"new-detection-pilot"/"artifacts";art.mkdir()
        row={"sigma":10,"trial":0,"status":"ok","forward_sec":1.,"variants":{"reference":{"nms_sec":2.,"score":.1,"candidate_counts":[2,4],"identical_detections":True},"per_image_exact":{"nms_sec":1.,"score":.1,"candidate_counts":[2,4],"identical_detections":True}}}
        (art/"yolov8_pilot.jsonl").write_text(json.dumps(row)+"\n"+'{"sigma":')
        p=pilot_progress(art.parent)
        assert p["completed_trials"]==1 and p["models"]["yolov8"]["journal_health"]["partial_line"]
        assert p["models"]["yolov8"]["variants"]["per_image_exact"]["paired_speedup"]["median"]==2.
        put(art/"x_repair.json",{"model":"x","stage":"failed","error_type":"ReadTimeout","traceback":"SECRET","error":"SECRET"})
        assert "SECRET" not in json.dumps(repair_progress(art.parent))
        put(jobs/"new-detection-pilot"/"worker-exit.json",{"job_id":"new-detection-pilot","returncode":0,"finished_at":201})
        selected,live=choose_job(discover_jobs(root))
        assert not live and selected["job_id"]=="new-detection-pilot"
    print("v0.6.3 self-test passed: live identity, stale PID, exit fallback, partial JSONL, metrics, redaction",flush=True)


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
    ap.add_argument("--job-id", help="optional fixed job; default auto-discovery")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print snapshot without Git writes")
    ap.add_argument("--interval", type=int, default=0,
                    help="0 for one attempt; otherwise >=60 seconds between attempts")
    args = ap.parse_args()
    if args.self_test:
        self_test();return 0
    if args.job_id and not JOB_ID_RE.fullmatch(args.job_id):
        ap.error("invalid job id")
    if args.interval and args.interval < 60:
        ap.error("interval must be at least 60 seconds")
    if args.dry_run:
        print(json.dumps(dynamic_snapshot(args.root,args.job_id),indent=2,allow_nan=False));return 0
    # Reuse v0.6.2 lock: cannot run two independent publishers simultaneously.
    lock_path = args.root / "state" / "git-heartbeat-v062.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                payload = dynamic_snapshot(args.root, args.job_id)
                sha = publish(args.root, payload)
                print("Git heartbeat published:", sha, "GPU rows:", len(payload["gpu"]),
                      "job:", payload["job_id"], "active:", payload["active_job_count"], flush=True)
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
