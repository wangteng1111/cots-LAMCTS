#!/usr/bin/env python3
"""Fast non-destructive replay of the existing v06 REST outbox over Git."""
import argparse,base64,collections,fcntl,hashlib,json,os,re,subprocess,tempfile,time
from pathlib import Path
import cots_et_git_batch_v01 as batch

PREFIX="remote/recovery/rest-outbox"
BRANCH="workstation-results"
REF="refs/bridge-recovery/rest-outbox-v01"
CHUNK=512*1024
MAX_CANONICAL=8*1024*1024
TERMINAL={"finished","failed","timed_out","stopped","rejected","recovered","recovered_unknown_exit","completed","completed_with_errors"}
def valid_path(path):
    if not isinstance(path,str):return False
    p=path.split("/")
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]+",s) or s in (".","..") for s in p):return False
    return (path=="remote/agent_status.json" or
       (len(p)>=3 and p[0]=="remote" and p[1] in ("artifacts","results","claims","finals","health","heartbeats")))
def capture(root):
    records=[];issues=[]
    for p in sorted((root/"state/outbox_v06").glob("*.json")):
        try:
            if p.is_symlink():raise ValueError("symlink")
            r=batch.strict_json(p.read_bytes());path=r["path"]
            if not valid_path(path):raise ValueError("unapproved destination")
            if p.stem!=batch.sha(path.encode()):raise ValueError("queue filename mismatch")
            data=base64.b64decode(r["data_b64"],validate=True)
            h=batch.sha(data)
            if h!=r["sha256"]:raise ValueError("payload hash mismatch")
            records.append({"path":path,"sha256":h,"data":data,"queued_at":r.get("queued_at"),"freshness":r.get("freshness")})
        except (OSError,ValueError,KeyError,TypeError) as e:
            issues.append({"queue_file":p.name,"reason":type(e).__name__})
    return records,issues
def rank(data):
    try:
        d=batch.strict_json(data)
        if not isinstance(d,dict):return None
        t=[float(d[k]) for k in ("timestamp","updated_at","updated_unix","finished_at","finished_unix","observed_unix","claimed_at","started_at") if isinstance(d.get(k),(int,float))]
        if not t:return None
        return (int(d.get("state") in TERMINAL or d.get("status") in TERMINAL),max(t)),d
    except (ValueError,TypeError):return None
def decision(path,data,existing):
    if existing is None:return "missing"
    if existing==data:return "already_exact"
    if path.startswith(("remote/finals/","remote/claims/")) or path.endswith("-terminal.json"):
        return "immutable_conflict"
    # Do not modify independent heartbeat / health / agent status. Preserve their historical payloads.
    if path=="remote/agent_status.json" or path.startswith(("remote/health/","remote/heartbeats/")):
        return "live_status_preserved"
    if path.endswith(".jsonl"):
        if data.startswith(existing) and existing.endswith(b"\n"):return "append"
        if existing.startswith(data) and data.endswith(b"\n"):return "remote_superset"
        return "divergent_jsonl"
    if path.startswith("remote/results/") and path.endswith(".json"):
        old,new=rank(existing),rank(data)
        if old and new:
            # Only same explicit job identity; never replace differing terminal evidence.
            o,od=old;n,nd=new
            if od.get("job_id") and od.get("job_id")==nd.get("job_id") and not o[0] and n>o:
                return "newer_job_status"
            if o>n:return "remote_newer"
    return "different_version_preserved"
class Recovery(batch.Publisher):
    def parent(self):
        self.git(["fetch","--no-tags","--no-write-fetch-head","origin","refs/heads/"+BRANCH+":"+REF])
        return self.git(["rev-parse",REF])[0].decode()
    def raw(self,oid):
        p=subprocess.run(["git","-C",str(self.mirror),"cat-file","blob",oid],env=self.env,
              stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=120)
        if p.returncode:raise batch.GitError("cat-file failed")
        return p.stdout
    def recover(self,records,issues,started):
        parent=self.parent();remote=self.tree(parent);inventory=[];verify={};changes={};size=0;commits=0
        def queue(path,oid,n):
            nonlocal size
            verify[path]=oid
            if remote.get(path)==oid or changes.get(path)==oid:return
            changes[path]=oid;size+=n
        def flush():
            nonlocal parent,size,commits
            if not changes:return
            parent=self.commit(parent,changes,"Bridge REST outbox recovery (verified Git batch)")
            remote.update(changes);changes.clear();size=0;commits+=1
            print("REST_BATCH_PUSH",commits,"records_scanned",len(inventory),"/",len(records),flush=True)
        for r in records:
            path=r["path"];data=r["data"];h=r["sha256"]
            parts=[]
            # Preserve exact payload, even where canonical destination must not be overwritten.
            for i in range(0,len(data),CHUNK):
                part=data[i:i+CHUNK];ph=batch.sha(part);key=f"{PREFIX}/objects/{ph[:2]}/{ph}"
                oid=self.blob(part);queue(key,oid,len(part))
                parts.append({"path":key,"sha256":ph,"bytes":len(part)})
            old_oid=remote.get(path);oid=self.blob(data)
            if old_oid==oid:act="already_exact";verify[path]=oid
            elif len(data)>MAX_CANONICAL:act="large_payload_archived"
            else:
                existing=self.raw(old_oid) if old_oid else None
                act=decision(path,data,existing)
                if act in ("missing","append","newer_job_status"):
                    queue(path,oid,len(data))
            inventory.append({"remote_path":path,"sha256":h,"bytes":len(data),"chunks":parts,
                       "decision":act,"queued_at":r["queued_at"],"freshness":r["freshness"]})
            if size>=8*1024**2 or len(changes)>=100:flush()
        flush()
        # Archive manifest is an immutable named snapshot; latest pointer published after object verification.
        parent=self.parent();remote=self.tree(parent)
        # Canonical destinations can be advanced by the normal publisher. Exact archive objects must match.
        for k,v in verify.items():
            if k.startswith(PREFIX+"/objects/") and remote.get(k)!=v:
                raise batch.RetryableGitError("archive object verification mismatch")
        counts=dict(collections.Counter(r["decision"] for r in inventory))
        report={"version":"0.1","captured_at":started,"finished_at":time.time(),"records":inventory,
                "records_captured":len(records),"issues":issues,"decisions":counts,
                "all_captured_payloads_verified":True,"outbox_deleted":0,
                "note":"Canonical destinations updated only when safe; all captured payloads preserved byte-for-byte. Active queue untouched."}
        data=batch.encode(report);h=batch.sha(data)
        manifest=f"{PREFIX}/snapshots/{h}.json"
        summary={"version":"0.1","manifest_path":manifest,"manifest_sha256":h,"records_captured":len(records),
                 "issues":len(issues),"decisions":counts,"all_captured_payloads_verified":True,
                 "outbox_deleted":0,"timestamp":time.time()}
        expected={manifest:self.blob(data),PREFIX+"/latest.json":self.blob(batch.encode(summary))}
        parent=self.commit(parent,expected,"REST recovery verified manifest")
        final=self.parent();tree=self.tree(final)
        if any(tree.get(k)!=v for k,v in expected.items()) or any(tree.get(k)!=v for k,v in verify.items() if k.startswith(PREFIX+"/objects/")):
            raise batch.RetryableGitError("final remote verification mismatch")
        # Report current canonical exact / superset separately, never delete any queue item.
        exact=sum(tree.get(r["path"])==self.blob(r["data"]) for r in records)
        summary.update(commit=final,canonical_exact_at_verify=exact,phase="verified")
        return summary
def self_test():
    assert valid_path("remote/artifacts/job/one.jsonl") and not valid_path("remote/control/job.json")
    assert not valid_path("remote/artifacts/../x")
    assert decision("remote/finals/j.json",b"new",b"old")=="immutable_conflict"
    assert decision("remote/artifacts/j/a.jsonl",b"1\n2\n",b"1\n")=="append"
    assert decision("remote/artifacts/j/a.jsonl",b"1\n",b"1\n2\n")=="remote_superset"
    assert decision("remote/artifacts/j/a.jsonl",b"2\n",b"1\n")=="divergent_jsonl"
    assert decision("remote/results/j.json",b'{"job_id":"j","timestamp":2,"state":"finished"}',b'{"job_id":"j","timestamp":1,"state":"running"}')=="newer_job_status"
    assert decision("remote/results/j.json",b'{"job_id":"j","timestamp":3,"state":"running"}',b'{"job_id":"j","timestamp":2,"state":"finished"}')=="remote_newer"
    print("REST_SELF_TEST_PASS",flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=Path("/var/lib/cots-lamcts"));ap.add_argument("--self-test",action="store_true");a=ap.parse_args()
    if a.self_test:self_test();return 0
    # Reuse audited transport, but dedicate branch/ref and process lock.
    batch.BRANCH=BRANCH;batch.REF=REF
    state=a.root/"state/rest-outbox-git-recovery-v01";state.mkdir(parents=True,exist_ok=True)
    with (state/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        started=time.time();records,issues=capture(a.root)
        print("REST_CAPTURED",len(records),"issues",len(issues),flush=True)
        batch.atomic(state/"status.json",batch.encode({"phase":"captured","records":len(records),"issues":issues,"timestamp":started}))
        if not records:return 2 if issues else 0
        with tempfile.TemporaryDirectory(prefix="git-recovery-",dir=state) as td:
            pub=Recovery(a.root/"repo",Path(td))
            for attempt,delay in enumerate((5,10,20,30,60,90,0),1):
                try:
                    report=pub.recover(records,issues,started)
                    batch.atomic(state/"status.json",batch.encode(report))
                    print("REST_BATCH_VERIFIED",json.dumps(report,sort_keys=True),flush=True)
                    return 2 if issues else 0
                except batch.RetryableGitError as e:
                    if not delay:raise
                    print("REST_BATCH_RETRY",attempt,"delay",delay,str(e),flush=True);time.sleep(delay)
    return 1
if __name__=="__main__":
    try:raise SystemExit(main())
    except Exception as e:
        print("REST_BATCH_FAILED",type(e).__name__,str(e) if isinstance(e,batch.GitError) else "",flush=True)
        raise SystemExit(1)
