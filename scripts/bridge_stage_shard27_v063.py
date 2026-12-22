"""Non-root maintenance. Submit missing files to the live publisher, never push Git from workers."""
import fcntl, os, sys, time, subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'infra'))
import cots_terminal_audit_v063 as audit
from cots_terminal_audit_v063 import policy


def main():
    root=Path('/var/lib/cots-lamcts')
    art=Path(os.environ['COTS_JOB_ARTIFACT_DIR'])
    state=root/'state'/policy.STATE
    if os.geteuid()==0:
        raise SystemExit('non-root worker required')
    job=root/'jobs'/audit.SHARD
    ex=policy.read(job/'worker-exit.json',{})
    if ex.get('returncode')!=0 or ex.get('code_commit')!='b1f48fb2efe6a6f6f2d3b98367cb6db307b631b3':
        raise RuntimeError('unexpected Shard27 exit')
    start=root/'state/outbox_v06'/(audit.SHA(policy.START_PATH.encode())+'.json')
    # An unrelated conflicting status must not prevent artifact repair.
    if start.exists():
        diagnostics={}
        try:
            rec=policy.read(start,{})
            diagnostics['queued_sha256']=rec.get('sha256')
            for ref in (audit.REF,'refs/bridge-recovery/rest-outbox-v01'):
                try:
                    blob=subprocess.check_output(audit.git(root/'repo','cat-file','blob',ref+':'+policy.START_PATH),timeout=30,stderr=subprocess.DEVNULL)
                    diagnostics[ref]=audit.SHA(blob)
                except subprocess.CalledProcessError:
                    diagnostics[ref]='absent'
            with (state/'recovery.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                policy.recheck_start(root,state)
        except Exception as exc:
            diagnostics['blocked']=type(exc).__name__
        policy.put(art/'startup.json',diagnostics)
    deadline=time.monotonic()+850
    first=True
    while True:
        result=audit.compare(root,audit.SHARD)
        result['startup_pending']=start.exists()
        print('Checked',result['file_count'],'artifacts. Differences',len(result['issues']),
              'startup_pending',result['startup_pending'],flush=True)
        if first:
            policy.put(art/'initial.json',result)
            first=False
        if result['verified'] or time.monotonic()>deadline:
            policy.put(art/'readback.json',result)
            return 0 if result['verified'] else 1
        time.sleep(35)


if __name__=='__main__':
    raise SystemExit(main())
