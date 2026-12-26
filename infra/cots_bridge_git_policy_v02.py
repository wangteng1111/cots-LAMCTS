#!/usr/bin/env python3
"""Online Bridge policy: verified Git replay every 5 min, terminal-triggered ET archive.
No external deletion of active outbox files; REST V0.6 owns queue acknowledgment.
"""
import re, argparse, collections, fcntl, hashlib, json, os, subprocess, sys, tempfile, time
from pathlib import Path
import cots_et_git_batch_v01 as batch
import cots_rest_outbox_git_recovery_v01 as recovery

VERSION="0.2"
RESULTS="workstation-results"
STATE="bridge-git-policy-v02"
PREFIX=recovery.PREFIX
START_PATH="remote/health/bridge-v06-start.json"

def valid_start(d):
    return (isinstance(d,dict) and set(d)=={"pid","hostname","timestamp","bridge_version","preserve_existing_workers"}
            and type(d["pid"]) is int and d["pid"]>1
            and type(d["timestamp"]) in (int,float) and 0<d["timestamp"]<float("inf")
            and isinstance(d["hostname"],str) and bool(d["hostname"].strip())
            and isinstance(d["bridge_version"],str) and bool(d["bridge_version"].strip())
            and d["preserve_existing_workers"] is True)

def needs_replay(r,receipts):
    key=receipt_key(r)
    if key not in receipts:return True
    v=receipts[key]
    # Re-evaluate archived non-exact receipts under the new policy. A receipt
    # for the original digest cannot authorize overwriting a different payload.
    if v.get("path")==r["path"] and v.get("sha256")==r["sha256"] and v.get("canonical_exact") is False:
        if r["path"].endswith("/transport_recovery_status.json") and not v.get("transport_rechecked"):
            return True
        if r["path"].startswith("remote/artifacts/") or r["path"]==START_PATH:
            if time.time()-v.get("verified_at",time.time())>=900:return True
    # A historical object is not an acknowledgement of the live startup path.
    # Retry this one stale policy decision, even if its payload hash is unchanged.
    return (r["path"]==START_PATH and v.get("path")==START_PATH and v.get("sha256")==r["sha256"]
            and v.get("canonical_exact") is False and v.get("decision")=="live_status_preserved"
            and not v.get("start_rechecked"))

def read(p,default=None):
    try:return batch.strict_json(p.read_bytes())
    except (OSError,ValueError,UnicodeError):return default
def put(p,d):batch.atomic(p,batch.encode(d))
def receipt_key(r):
    return batch.digest([r["path"],r["sha256"]])
def transport_times(data):
    # This specific live report stores observation times in nested objects.
    try:
        d=batch.strict_json(data)
        times=(d["verified_recovery"]["timestamp"],d["rest_health"]["observed_at"])
        if (not isinstance(d.get("stage"),str) or any(k in d for k in ("job_id","state","status"))
            or not all(type(v) in (int,float) and 0<v<float("inf") for v in times)):
            return None
        return times
    except (ValueError,TypeError,KeyError):
        return None

DIAGNOSTIC="remote/artifacts/nice-et-whisper-diagnostic-20261223-28/isolated_diagnostics.json"
# The original single-model aggregate, then the exact encoding of the two
# separate diagnostic traces and the exit codes recorded by job.log.
PARTIAL="e5afd1ace1a0ab77dbbe5a62ae59c691c252eea418b5150443a63942776ff3a0"
COMPLETE="ef1718613ae32dfe70371a269a9bb179578c4d5ed840082fcd16d467ed72c971"

def destination(path,data):
    """Keep the upstream worker's local name; namespace only its published copy."""
    if not path.endswith("_admission.json") or len(data)>16384:return path
    if not re.fullmatch(r"remote/artifacts/[A-Za-z0-9_-][A-Za-z0-9_.-]*/[a-z0-9_]+_admission[.]json",path):return path
    try:d=batch.strict_json(data)
    except (ValueError,TypeError):return path
    if not isinstance(d,dict) or set(d)!={"sigma","seed_replay_verified","model_hash","manifest","mask"}:return path
    if type(d["sigma"]) is not int or d["sigma"] not in range(10,101,10) or d["seed_replay_verified"] is not True:return path
    if not all(isinstance(d[k],str) and re.fullmatch("[0-9a-f]{64}",d[k]) for k in ("model_hash","manifest","mask")):return path
    return path[:-5]+"_s%03d.json"%d["sigma"]

def decision(path,data,existing):
    # Publish the actual final workstation file only. No synthesis of traces.
    if path==DIAGNOSTIC and existing and batch.sha(existing)==PARTIAL and batch.sha(data)==COMPLETE:
        return "newer_artifact_status"
    # Never modify the independent Git heartbeat, even if a REST record exists.
    if path=="remote/health/bridge-git-heartbeat.json":
        return "independent_heartbeat_preserved"
    act=recovery.decision(path,data,existing)
    if act not in ("different_version_preserved","live_status_preserved"):return act
    if path.startswith("remote/artifacts/") and path.endswith("/transport_recovery_status.json"):
        old,new=transport_times(existing),transport_times(data)
        if old and new and new!=old and all(a>=b for a,b in zip(new,old)):
            return "newer_artifact_status"
        return act
    # Non-truncated logs are append-only. A divergent log must remain visible.
    if path.startswith("remote/artifacts/") and path.endswith("/job.log") and data.startswith(existing):
        return "append"
    # Permit monotonic JSON observations for the same canonical artifact or known
    # status producer. No arbitrary text replacement, terminal replacement, or
    # inferred freshness based solely on local queue time.
    if not path.endswith(".json"):return act
    old,new=recovery.rank(existing),recovery.rank(data)
    if not old or not new:return act
    o,od=old;n,nd=new
    if n<=o:
        return "remote_newer" if n<o else act
    if o[0] or (od.get("job_id") and od.get("job_id")!=nd.get("job_id")):return act
    if path==START_PATH:
        if (valid_start(od) and valid_start(nd) and od["hostname"]==nd["hostname"]
                and nd["timestamp"]>od["timestamp"]):return "newer_live_status"
        return act
    if path.startswith("remote/artifacts/"):
        # Distinct model/experiment identities never silently replace each other.
        if any(od.get(k)!=nd.get(k) for k in ("model","experiment","protocol","checkpoint","manifest_sha256","mask_sha256") if k in od or k in nd):return act
        return "newer_artifact_status"
    if path in ("remote/agent_status.json","remote/health/adopted-processes.json","remote/health/qfilm-three-verification.json"):
        # These have no immutable job identity; agent_status may switch jobs.
        # For differing explicit job_id the earlier guard preserves both.
        return "newer_live_status"
    return act
class Replay(recovery.Recovery):
    def recover(self,records,issues,started):
        parent=self.parent();remote=self.tree(parent)
        inventory=[];objects={};changes={};nbytes=0;commits=0
        def queue(path,oid,size):
            nonlocal nbytes
            if remote.get(path)==oid or changes.get(path)==oid:return
            changes[path]=oid;nbytes+=size
        def flush():
            nonlocal parent,nbytes,commits
            if not changes:return
            parent=self.commit(parent,changes,"Bridge policy verified Git replay")
            remote.update(changes);changes.clear();nbytes=0;commits+=1
        for r in records:
            path=r["path"];data=r["data"];h=r["sha256"];parts=[]
            for i in range(0,len(data),recovery.CHUNK):
                part=data[i:i+recovery.CHUNK];ph=batch.sha(part)
                key=f"{PREFIX}/objects/{ph[:2]}/{ph}";oid=self.blob(part)
                objects[key]=oid;queue(key,oid,len(part))
                parts.append({"path":key,"sha256":ph,"bytes":len(part)})
            oid=self.blob(data);old=remote.get(path)
            if old==oid:act="already_exact"
            elif len(data)>20*1024*1024:act="large_payload_archived"
            else:
                act=decision(path,data,self.raw(old) if old else None)
                if act in ("missing","append","newer_job_status","newer_artifact_status","newer_live_status"):queue(path,oid,len(data))
            inventory.append({"remote_path":path,"sha256":h,"bytes":len(data),"chunks":parts,
                "decision":act,"queued_at":r.get("queued_at"),"freshness":r.get("freshness")})
            if nbytes>=8*1024**2 or len(changes)>=100:flush()
        flush()
        parent=self.parent();remote=self.tree(parent)
        if any(remote.get(k)!=v for k,v in objects.items()):raise batch.RetryableGitError("object verification mismatch")
        report={"version":VERSION,"captured_at":started,"finished_at":time.time(),"records":inventory,
            "records_captured":len(records),"issues":issues,"decisions":dict(collections.Counter(r["decision"] for r in inventory)),
            "all_captured_payloads_verified":True,"outbox_deleted":0}
        data=batch.encode(report);h=batch.sha(data);manifest=f"{PREFIX}/snapshots/{h}.json"
        latest={"version":VERSION,"manifest_path":manifest,"manifest_sha256":h,
            "records_captured":len(records),"issues":len(issues),"decisions":report["decisions"],
            "all_captured_payloads_verified":True,"outbox_deleted":0,"timestamp":time.time()}
        expected={manifest:self.blob(data),PREFIX+"/latest.json":self.blob(batch.encode(latest))}
        parent=self.commit(parent,expected,"Bridge policy verified replay manifest")
        final=self.parent();tree=self.tree(final)
        if any(tree.get(k)!=v for k,v in {**objects,**expected}.items()):raise batch.RetryableGitError("manifest verification mismatch")
        receipts={}
        for r,m in zip(records,inventory):
            oid=self.blob(r["data"]);exact=tree.get(r["path"])==oid
            receipts[receipt_key(r)]={"path":r["path"],"sha256":r["sha256"],"freshness":r.get("freshness"),
                "manifest_path":manifest,"manifest_sha256":h,"verified_commit":final,
                "canonical_exact":exact,"decision":m["decision"],"verified_at":time.time()}
            if r["path"].endswith("/transport_recovery_status.json"):receipts[receipt_key(r)]["transport_rechecked"]=True
            if r["path"]==START_PATH:receipts[receipt_key(r)]["start_rechecked"]=True
        return {**latest,"commit":final,"canonical_exact":sum(v["canonical_exact"] for v in receipts.values()),
            "batches":commits},receipts
def replay(root,state):
    batch.BRANCH=RESULTS
    # Coordinate with the old manual recovery utility via its existing process lock.
    lock_dir=root/"state/rest-outbox-git-recovery-v01";lock_dir.mkdir(parents=True,exist_ok=True)
    with (lock_dir/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        started=time.time();records,issues=recovery.capture(root)
        # A queue file can disappear during capture because REST acknowledged it.
        # Keep issues visible, but do not treat them as lost data.
        receipts=read(state/"verified_receipts.json",{}) or {}
        pending=[r for r in records if needs_replay(r,receipts)]
        active_keys={receipt_key(r) for r in records}
        # Keep only receipts for still-present payloads; new versions receive new hashes.
        receipts={k:v for k,v in receipts.items() if k in active_keys}
        previous=read(state/"recovery_status.json",{}) or {}
        status={"version":VERSION,"phase":"captured","timestamp":started,"last_success_unix":previous.get("last_success_unix",0),"outbox_snapshot":len(records),
                "previously_verified":len(records)-len(pending),"unverified":len(pending),"capture_issues":issues,
                "outbox_deleted":0,"rest_role":"concurrent legacy publisher; only it may acknowledge live queue"}
        put(state/"recovery_status.json",status)
        if not pending:
            put(state/"verified_receipts.json",receipts)
            status.update(phase="no_new_payloads",timestamp=time.time(),last_success_unix=time.time())
            put(state/"recovery_status.json",status);print("POLICY_NO_NEW",json.dumps(status),flush=True)
            return 0
        with tempfile.TemporaryDirectory(prefix="policy-replay-",dir=state) as td:
            pub=Replay(root/"repo",Path(td))
            for attempt,delay in enumerate((5,15,30,60,0),1):
                try:
                    summary,new=pub.recover(pending,issues,started)
                    receipts.update(new);put(state/"verified_receipts.json",receipts)
                    status.update(phase="verified",timestamp=time.time(),last_success_unix=time.time(),new_verified=len(new),
                        verified_present=len(receipts),unverified=0,report=summary)
                    put(state/"recovery_status.json",status)
                    print("POLICY_REPLAY_VERIFIED",json.dumps(status),flush=True)
                    return 0
                except batch.RetryableGitError as e:
                    if not delay:raise
                    status.update(phase="retry",timestamp=time.time(),attempt=attempt,last_error=str(e))
                    put(state/"recovery_status.json",status);time.sleep(delay)
def terminal_fingerprint(root):
    jobs={}
    for p in sorted((root/"jobs").glob("nice-*/worker-exit.json")):
        if not p.parent.name.startswith(("nice-error-tolerance-","nice-weight-variation-")):continue
        d=read(p)
        if not isinstance(d,dict) or d.get("job_id")!=p.parent.name or not isinstance(d.get("finished_at"),(int,float)):continue
        jobs[p.parent.name]=batch.sha(p.read_bytes())
    return batch.digest(jobs),jobs
def archive(root,state,force=False):
    fingerprint,jobs=terminal_fingerprint(root)
    prior=read(state/"archive_status.json",{}) or {}
    if not force and prior.get("terminal_fingerprint")==fingerprint and prior.get("phase") in ("verified","verified_with_audit_issues"):
        print("POLICY_ARCHIVE_NO_NEW_TERMINAL",len(jobs),flush=True);return 0
    status={"version":VERSION,"phase":"running","timestamp":time.time(),"terminal_fingerprint":fingerprint,"terminal_jobs":len(jobs)}
    put(state/"archive_status.json",status)
    p=subprocess.run([sys.executable,str(Path(__file__).with_name("cots_et_git_batch_v01.py")),"--root",str(root)])
    result=read(root/"state/et-git-batch-v01/status.json",{}) or {}
    if p.returncode in (0,2) and result.get("phase")=="verified":
        status.update(phase="verified" if p.returncode==0 else "verified_with_audit_issues",timestamp=time.time(),
            commit=result.get("commit"),audit=result.get("audit"),returncode=p.returncode)
        put(state/"archive_status.json",status)
        print("POLICY_ARCHIVE_VERIFIED",json.dumps(status),flush=True)
        return p.returncode
    status.update(phase="failed",timestamp=time.time(),returncode=p.returncode,error_type=result.get("error_type"))
    put(state/"archive_status.json",status);return 1
def self_test():
    recovery.self_test()
    assert decision("remote/health/bridge-git-heartbeat.json",b"new",None)=="independent_heartbeat_preserved"
    assert decision("remote/artifacts/j/model_summary.json",b'{"model":"a","timestamp":2}',b'{"model":"a","timestamp":1}')=="newer_artifact_status"
    assert decision("remote/artifacts/j/model_summary.json",b'{"model":"a","timestamp":2}',b'{"model":"b","timestamp":1}')=="different_version_preserved"
    assert decision("remote/agent_status.json",b'{"timestamp":2}',b'{"timestamp":1}')=="newer_live_status"
    transport="remote/artifacts/job/transport_recovery_status.json"
    def observed(a,b):
        return batch.encode(dict(stage="recovery_finished",verified_recovery=dict(timestamp=a),rest_health=dict(observed_at=b)))
    assert decision(transport,observed(2,2),observed(1,1))=="newer_artifact_status"
    assert decision(transport,observed(2,1),observed(1,2))=="different_version_preserved"
    assert decision(transport,observed(1,1),observed(2,2))=="different_version_preserved"
    assert decision("remote/finals/j.json",b"2",b"1")=="immutable_conflict"
    assert receipt_key({"path":"a","sha256":"1"})!=receipt_key({"path":"a","sha256":"2"})
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);p=root/"jobs/nice-error-tolerance-fixture/worker-exit.json"
        h0,_=terminal_fingerprint(root)
        put(p,{"job_id":p.parent.name,"finished_at":1,"returncode":0})
        h1,jobs=terminal_fingerprint(root)
        assert h0!=h1 and len(jobs)==1
    start={"bridge_version":"0.6.2-git-primary","hostname":"station","pid":22,"timestamp":2,"preserve_existing_workers":True}
    old_start=batch.encode({**start,"bridge_version":"0.6.1","timestamp":1})
    payload=batch.encode(start)
    assert decision(START_PATH,payload,old_start)=="newer_live_status"
    assert decision(START_PATH,old_start,payload)=="remote_newer"
    for changes in ({"hostname":"other"},{"pid":False},{"preserve_existing_workers":False},{"timestamp":1},{"extra":True}):
        assert decision(START_PATH,batch.encode({**start,**changes}),old_start)=="live_status_preserved"
    assert decision("remote/health/other.json",payload,old_start)=="live_status_preserved"
    row={"path":START_PATH,"data":payload,"sha256":batch.sha(payload),"queued_at":2,"freshness":[0,2]}
    stale={receipt_key(row):{"path":START_PATH,"sha256":row["sha256"],"canonical_exact":False,"decision":"live_status_preserved"}}
    assert needs_replay(row,stale)
    # End-to-end verification against an isolated local bare repository.
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);bare=root/"remote.git";mirror=root/"mirror";stage=root/"stage";stage.mkdir()
        subprocess.run(["git","init","--bare",str(bare)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        subprocess.run(["git","init",str(mirror)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        subprocess.run(["git","-C",str(mirror),"remote","add","origin",str(bare)],check=True)
        batch.BRANCH=RESULTS
        pub=Replay(mirror,stage)
        original=b'{"model":"toy","timestamp":1}'
        target="remote/artifacts/j/toy_summary.json"
        initial={"remote/finals/j.json":pub.blob(b"terminal"),target:pub.blob(original),START_PATH:pub.blob(old_start)}
        pub.commit(None,initial,"fixture")
        samples=[(target,b'{"model":"toy","timestamp":2}'),("remote/finals/j.json",b"other-terminal"),("remote/artifacts/j/raw.jsonl",b"one\n")]
        records=[{"path":p,"data":d,"sha256":batch.sha(d),"queued_at":1,"freshness":[0,1]} for p,d in samples]
        summary,receipts=pub.recover(records,[],time.time())
        assert summary["records_captured"]==3 and summary["canonical_exact"]==2
        assert receipts[receipt_key(records[0])]["canonical_exact"]
        assert not receipts[receipt_key(records[1])]["canonical_exact"]
        tree=pub.tree(pub.parent());assert pub.raw(tree["remote/finals/j.json"])==b"terminal"
        assert pub.raw(tree[target])==samples[0][1]
        _,fresh=pub.recover([row],[],time.time())
        assert fresh[receipt_key(row)]["canonical_exact"] and not needs_replay(row,fresh)
        assert pub.raw(pub.tree(pub.parent())[START_PATH])==payload
        _,again=pub.recover([row],[],time.time())
        assert again[receipt_key(row)]["decision"]=="already_exact"
        import base64
        state=root/"state"/STATE
        (root/"state/rest-outbox-git-recovery-v01").mkdir(parents=True)
        (root/"repo").symlink_to(mirror,target_is_directory=True)
        q=root/"state/outbox_v06"/(batch.sha(START_PATH.encode())+".json")
        put(q,{"path":START_PATH,"data_b64":base64.b64encode(payload).decode(),"sha256":row["sha256"]})
        before=q.read_bytes()
        path=state/"verified_receipts.json"
        put(path,{**stale,**receipts})
        ref="refs/remotes/origin/"+RESULTS
        def point(oid):subprocess.run(["git","-C",str(mirror),"update-ref",ref,oid],check=True)
        head=pub.parent();point(head)
        protected=read(path)
        point(subprocess.check_output(["git","-C",str(mirror),"rev-list","--max-parents=0",head]).decode().strip())
        try:recheck_start(root,state)
        except ValueError as e:assert "mismatch" in str(e)
        else:raise AssertionError("stale remote accepted")
        assert read(path)==protected and q.read_bytes()==before
        point(head)
        assert recheck_start(root,state)==0 and read(path)==receipts
        assert recheck_start(root,state)==0 and q.read_bytes()==before
        assert replay(root,state)==0
        assert read(path)[receipt_key(row)]["canonical_exact"] and q.read_bytes()==before
    print("POLICY_SELF_TEST_PASS: immutable files, monotonic updates, receipt identity, terminal trigger, isolated Git replay",flush=True)
def recheck_start(root,state):
    """Expire only an obsolete, non-exact startup receipt after local Git readback.
    Caller holds recovery.lock. The running publisher alone acknowledges queue files.
    """
    with (root/"state/rest-outbox-git-recovery-v01/lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        q=root/"state/outbox_v06"/(batch.sha(START_PATH.encode())+".json")
        if not q.exists():
            print("Startup record already absent from queue")
            return 0
        if q.is_symlink():raise ValueError("symlink")
        import base64
        raw=q.read_bytes();r=batch.strict_json(raw)
        data=base64.b64decode(r["data_b64"],validate=True)
        if r["path"]!=START_PATH or batch.sha(data)!=r["sha256"] or not valid_start(batch.strict_json(data)):
            raise ValueError("invalid startup record")
        path=state/"verified_receipts.json"
        if path.is_symlink():raise ValueError("symlink")
        receipts=batch.strict_json(path.read_bytes())
        key=receipt_key(r)
        if key not in receipts or not needs_replay(r,receipts):
            print("No stale live_status_preserved receipt for this startup")
            return 0
        remote=subprocess.check_output(["/usr/bin/git","--no-replace-objects","-C",str(root/"repo"),
                    "cat-file","blob","refs/remotes/origin/"+RESULTS+":"+START_PATH],timeout=30)
        if remote!=data or q.read_bytes()!=raw:raise ValueError("startup byte mismatch or concurrent change")
        backup=state/("startup-receipt-"+r["sha256"]+".json")
        if not backup.exists():put(backup,receipts[key])
        if read(backup)!=receipts[key]:raise ValueError("different receipt backup")
        receipts.pop(key)
        put(path,receipts)
        print("Startup receipt queued for normal revalidation. No outbox files changed.")
        return 0

def request_publication(root,mode):
    # A worker requests a normal daemon cycle. It never needs Git write credentials.
    if mode not in ("archive","recovery"):
        raise ValueError("unexpected publication mode")
    path=root/"state"/STATE/"requests"/(mode+".json")
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(batch.encode({"requested_ns":time.time_ns(),"mode":mode}))
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)
    print("REQUEST_ACCEPTED",mode,"verification pending",flush=True)
    return 0

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=Path("/var/lib/cots-lamcts"))
    ap.add_argument("--mode",choices=("recovery","archive"),default="recovery")
    ap.add_argument("--recheck-start",action="store_true",help="Request fresh verification of a stale startup receipt without changing the outbox")
    ap.add_argument("--force",action="store_true");ap.add_argument("--self-test",action="store_true");a=ap.parse_args()
    if a.self_test:self_test();return 0
    if not a.recheck_start and os.environ.get("COTS_JOB_ID") and os.environ.get("COTS_BRIDGE_PUBLICATION")=="service-v063":
        return request_publication(a.root,a.mode)
    if a.recheck_start and (a.mode!="recovery" or os.geteuid()==0):
        ap.error("Use the non-root Bridge account in recovery mode")
    state=a.root/"state"/STATE;state.mkdir(parents=True,exist_ok=True)
    with (state/(a.mode+".lock")).open("a") as lock:
        if a.recheck_start:
            fcntl.flock(lock,fcntl.LOCK_EX)
            return recheck_start(a.root,state)
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:return replay(a.root,state) if a.mode=="recovery" else archive(a.root,state,a.force)
        except Exception as e:
            file=state/(a.mode+"_status.json");status=read(file,{}) or {}
            kind=type(e).__name__
            if isinstance(e,batch.GitError):
                for cause in ("authentication_or_access","certificate","non-fast-forward","transport_or_remote","timeout"):
                    if cause in str(e):
                        kind=cause
                        break
            status.update(phase="failed",timestamp=time.time(),error_type=kind)
            put(file,status);print("POLICY_FAILED",a.mode,type(e).__name__,flush=True);return 1
if __name__=="__main__":raise SystemExit(main())
