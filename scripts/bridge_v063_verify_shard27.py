"""Read-only Shard 27 verification. Emit one receipt per original and candidate block."""
import json
import os
import subprocess
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"infra"))
import cots_terminal_audit_v063 as audit

EXPECTED="0fbb6690496cc0b3235370a1ed3e9c7a044d85600626cd59df9b7ca4d429a875"


def verify(root,out):
    report=audit.compare(root,audit.SHARD,submit=None)
    if not report["verified"] or report["inventory_sha256"]!=EXPECTED or report["file_count"]!=2943:
        raise RuntimeError("terminal file hash check failed")
    prefix="remote/artifacts/"+audit.SHARD+"/"
    def blob(name):
        return subprocess.check_output(audit.git(root/"repo","cat-file","blob",report["commit"]+":"+prefix+name),
                                       timeout=30,stderr=subprocess.DEVNULL)
    manifest=json.loads(blob("bridge-manifest-"+EXPECTED+".json"))
    if manifest["files"]!=report["files"] or manifest["inventory_sha256"]!=EXPECTED:
        raise RuntimeError("remote inventory changed")
    receipts={}
    ids=set()
    for idx in range(10):
        digests=set()
        for label in ("","candidate_"):
            key="whispertiny_"+label+"s050_b%02d.jsonl"%idx
            b=blob(key)
            rows=[json.loads(line) for line in b.splitlines()]
            digest=audit.SHA(b)
            if digest!=report["files"][key] or len(rows)!=100:
                raise RuntimeError("block size or hash mismatch")
            actual={r["trial_id"] for r in rows}
            if actual!=set(range(idx*100,idx*100+100)) or not all(
                    r["model"]=="whispertiny" and r["sigma_pct"]==50 and r["status"]=="ok" for r in rows):
                raise RuntimeError("invalid trial sequence")
            ids.update(actual)
            digests.add(digest)
            receipts[key+".check.json"]=dict(file=key,first=min(actual),last=max(actual),n=100,sha256=digest)
        if len(digests)!=1:
            raise RuntimeError("candidate copy differs")
    summary=dict(commit=report["commit"],inventory_sha256=EXPECTED,files=report["file_count"],
                 checked_blocks=len(receipts),unique_trials=len(ids),verified=True)
    for name,record in receipts.items():
        audit.policy.put(out/name,record)
    audit.policy.put(out/"verification.json",summary)
    print(json.dumps(summary))


if __name__=="__main__":
    verify(Path("/var/lib/cots-lamcts"),Path(os.environ["COTS_JOB_ARTIFACT_DIR"]))
