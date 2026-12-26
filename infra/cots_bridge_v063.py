#!/usr/bin/env python3
"""Bridge 0.6.3. Service-owned publication and independent terminal readback."""
import base64
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import cots_bridge_v062_handoff as handoff
import cots_terminal_audit_v063 as audit
from cots_bridge_v062_handoff import bridge, v3, v5, policy, read


VERSION = "0.6.3-git-primary"
STATE = v3.STATE / policy.STATE
AUDITS = v3.STATE / "terminal-audit-v063"
WAKE = threading.Event()
LATEST = {}
LIVE = {"remote/agent_status.json","remote/health/adopted-processes.json",
        "remote/health/qfilm-three-verification.json"}
LIVE_NAMES = {audit.SHA(path.encode())+".json" for path in LIVE}
ORIGINAL_UPLOAD = bridge.upload_changed


def upload_changed(jid):
    # Keep the live checkpoint budget. At exit, scan all files independently
    # of mtime marks and record a persistent request before publishing status.
    job = v3.JOBS / jid
    if (job/"worker-exit.json").is_file():
        bridge.atomic(AUDITS/(jid+".request"), {"job_id": jid})
        WAKE.set()
    else:
        ORIGINAL_UPLOAD(jid)


def submit(root, path, data):
    with bridge.LOCK:
        return audit.queue_missing(root, path, data)


def reconcile(jid):
    if not 0 <= time.time()-bridge.LAST_SYNC < 180:
        raise RuntimeError("mirror not synchronized")
    result = audit.compare(v3.ROOT, jid, submit)
    # Do not publish success based on task exit or a zero-length outbox.
    if result["verified"]:
        manifest = {k:result[k] for k in ("job_id","files","file_count","inventory_sha256")}
        data = policy.batch.encode(manifest)
        name = "remote/artifacts/"+jid+"/bridge-manifest-"+result["inventory_sha256"]+".json"
        oid = handoff.git_tree().get(name)
        if not handoff.matches(data,oid):
            result["verified"] = False
            result["issues"]["manifest"] = submit(v3.ROOT,name,data) if not oid else "conflict"
        else:
            result["manifest"] = name
    bridge.atomic(AUDITS/(jid+".json"),result)
    if result["issues"]:
        WAKE.set()
    return result


def audit_loop():
    # Shard 27 is the migration baseline. Rediscover jobs that exited while the
    # service was offline. A request is durable even if the process dies mid-scan.
    AUDITS.mkdir(exist_ok=True)
    baseline = read(v3.JOBS/audit.SHARD/"worker-exit.json").get("finished_at",0) or 0
    seen = {}
    while True:
        pending = {}
        try:
            for p in sorted(v3.JOBS.glob("*/worker-exit.json")):
                jid = p.parent.name
                if p.is_symlink() or p.parent.is_symlink():
                    continue
                request = AUDITS/(jid+".request")
                if not request.exists() and (read(p).get("finished_at",0) or 0)<baseline:
                    continue
                if not (p.parent/"artifacts").is_dir():
                    continue
                try:
                    if not request.exists() and time.time()-seen.get(jid,0)<21600:
                        continue
                    result = reconcile(jid)
                    if result["verified"]:
                        seen[jid]=time.time()
                        request.unlink(missing_ok=True)
                    else:
                        pending[jid]=len(result["issues"])
                except Exception as e:
                    pending[jid]=type(e).__name__
            LATEST.update(audit_pending=pending,verified_jobs=len(set(seen)-set(pending)),
                          audit_checked_at=time.time(),audit_error=None)
        except Exception as e:
            LATEST.update(audit_error=type(e).__name__)
        time.sleep(45)


def rest_recover(file):
    """Compare-and-swap one small artifact and require exact readback before retiring."""
    if file.is_symlink():
        return False
    raw=file.read_bytes()
    record=policy.batch.strict_json(raw)
    path=record["path"]
    if not policy.recovery.valid_path(path) or audit.SHA(path.encode())!=file.stem:
        return False
    data=base64.b64decode(record["data_b64"],validate=True)
    if len(data)>950000 or audit.SHA(data)!=record["sha256"] or path=="remote/health/bridge-git-heartbeat.json":
        return False
    def read_bytes(item):
        if not item or item.get("encoding")!="base64" or item.get("type","file")!="file":
            raise ValueError("no full file readback")
        decoded=base64.b64decode("".join(item["content"].split()),validate=True)
        if not handoff.matches(decoded,item.get("sha")):
            raise ValueError("remote blob mismatch")
        return decoded
    item=v3.gh_content(path)
    old=read_bytes(item) if item is not None else None
    if old!=data:
        if policy.decision(path,data,old) not in ("missing","append","newer_job_status","newer_live_status","newer_artifact_status"):
            return False
        if file.read_bytes()!=raw:
            return False
        body={"branch":v3.RESULTS_BRANCH,"content":record["data_b64"],"message":"Bridge 0.6.3 recovery"}
        if item is not None:
            body["sha"]=item["sha"]
        v3.gh_request("PUT","/contents/"+v3.urllib.parse.quote(path,safe="/"),body)
        if read_bytes(v3.gh_content(path))!=data:
            return False
    with bridge.LOCK:
        if file.is_symlink() or not file.is_file() or file.read_bytes()!=raw:
            return False
        marks=json.loads(handoff.WATERMARK.read_bytes()) if handoff.WATERMARK.exists() else {}
        marks[file.stem]=max(tuple(marks.get(file.stem,(0,0))),tuple(record["freshness"]))
        bridge.atomic(handoff.WATERMARK,marks)
        handoff.BACKUP.mkdir(exist_ok=True,mode=0o700)
        handoff.retire(file,handoff.BACKUP/(file.stem+"-"+audit.SHA(raw)+".json"))
    return True


def launch(mode):
    if mode not in ("recovery","archive"):
        raise ValueError("bad mode")
    env=os.environ.copy()
    env.pop("COTS_JOB_ID",None)
    return subprocess.Popen([sys.executable,"-B",str(Path(policy.__file__).resolve()),
                             "--root",str(v3.ROOT),"--mode",mode],
                            env=env,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


def publisher(fallback=None):
    STATE.mkdir(exist_ok=True,parents=True)
    initial={p.name for p in bridge.OUTBOX.glob("*.json")}
    handoff.ORIGINAL_PATHS.update(initial)
    workers={}
    served={}
    next_try={"archive":0,"recovery":0}
    errors={}
    total=rest_total=cursor=0
    next_rest=0
    next_batch=0
    started=time.time()
    threading.Thread(target=audit_loop,daemon=True).start()
    while True:
        now=time.time()
        count=0
        transport="git_ack"
        error=None
        try:
            for mode,(proc,epoch) in list(workers.items()):
                rc=proc.poll()
                if rc is None:
                    continue
                del workers[mode]
                status=read(STATE/(mode+"_status.json"))
                if rc==0 or (mode=="archive" and rc==2 and status.get("phase")=="verified_with_audit_issues"):
                    served[mode]=epoch
                    errors.pop(mode,None)
                else:
                    errors[mode]=status.get("error_type") or "exit_"+str(rc)
                    next_try[mode]=now+45
            count=handoff.drain(handoff.git_tree(),versioned=fallback is not None)
            total+=count
            files=sorted(bridge.OUTBOX.glob("*.json"))
            durable=[p for p in files if p.name not in LIVE_NAMES]
            oldest=max((max(0,now-p.stat().st_mtime) for p in durable if p.is_file()),default=0)
            LATEST.update(non_live_pending=len(durable),live_pending=len(files)-len(durable),
                          oldest_non_live_sec=round(oldest,1))
            for mode in ("recovery","archive"):
                epoch=read(STATE/"requests"/(mode+".json")).get("requested_ns",0)
                if mode in workers or now<next_try[mode]:
                    continue
                batch_due=mode=="recovery" and files and (now>=next_batch or WAKE.is_set())
                if epoch>served.get(mode,0) or batch_due:
                    if mode=="recovery":
                        WAKE.clear()
                        next_batch=now+90
                    workers[mode]=(launch(mode),epoch)
                    next_try[mode]=now+20
            health=read(STATE/"recovery_status.json")
            success=health.get("last_success_unix",0)
            need="recovery" in errors or now-max(success,started)>420 or oldest>600
            if fallback is not None:
                fallback.tick(durable or files,need)
                rest_total=fallback.ack
                report=fallback.report
                LATEST["rest_detail"]=report
                if report["state"] in ("error","unconfirmed"):
                    error="rest_"+report.get("detail",{}).get("kind","unconfirmed")
                if fallback.thread and fallback.thread.is_alive():transport="git_with_rest_probe" if not need else "git_with_rest_fallback"
            elif files and now>=next_rest and need:
                next_rest=now+25
                transport="rest_fallback"
                candidates=durable or files
                file=candidates[cursor%len(candidates)]
                cursor+=1
                if rest_recover(file):
                    rest_total+=1
                elif file.exists():
                    error="rest_unconfirmed"
        except Exception as exc:
            error=type(exc).__name__
        present={p.name for p in bridge.OUTBOX.glob("*.json")}
        if fallback is not None:
            LATEST.update(non_live_pending=len(present-LIVE_NAMES),live_pending=len(present&LIVE_NAMES),
                          git_recovery_error=errors.get("recovery"))
        initial.intersection_update(present)
        handoff.ORIGINAL_PATHS.intersection_update(present)
        try:
            bridge.atomic(handoff.STATUS,dict(version=VERSION,observed_at=time.time(),
                error_type=error or errors.get("recovery"),transport=transport,
                archive_error=errors.get("archive"),acknowledged=count,git_ack_total=total,
                rest_ack_total=rest_total,outbox_count=len(present),initial_paths_remaining=len(initial),
                startup_pending=audit.SHA(policy.START_PATH.encode())+".json" in present,**LATEST))
        except OSError:
            print("Bridge health write failed",flush=True)
        time.sleep(10)


def main(fallback=None,initialize=None):
    os.environ["COTS_BRIDGE_PUBLICATION"]="service-v063"
    handoff.VERSION=bridge.VERSION=VERSION
    handoff.BACKUP=v3.STATE/"acknowledged_v063"
    bridge.upload_changed=upload_changed
    if fallback is not None:handoff.BACKUP=v3.STATE/"acknowledged_v064"
    def start_publisher():
        publisher(fallback)
    bridge.publisher=start_publisher
    bridge.MANAGED.update(handoff.unfinished())
    v5.daemon=handoff.resume_before_queue
    bridge.main(initialize=initialize)


if __name__=="__main__":
    main()
