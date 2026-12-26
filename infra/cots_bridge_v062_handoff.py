#!/usr/bin/env python3
"""0.6.2 activation entrypoint. No worker restart, no external queue deletion."""
import base64, hashlib, json, os, subprocess, sys, time, threading
from pathlib import Path
import cots_workstation_bridge_v06_git_primary as bridge
import cots_bridge_git_policy_v02 as policy
from cots_rest_outbox_git_recovery_v01 import valid_path
v3,v5=bridge.v3,bridge.v5
VERSION=bridge.VERSION
STATUS=v3.STATE/'publisher_health_v06.json'
RECEIPTS=v3.STATE/policy.STATE/'verified_receipts.json'
HANDOFF=v3.STATE/'handoff_v062.json'
WATERMARK=v3.STATE/'publish_watermarks_v06.json'
BACKUP=v3.STATE/'acknowledged_v062'
DAEMON=v5.daemon
STARTED=time.time()

def read(p):
    try:return json.loads(p.read_bytes())
    except (ValueError,OSError):return {}

def live(w,jid):
    try:
        pid=int(w['wrapper_pid'])
        if pid<=1 or w['job_id']!=jid:return False
        proc=Path('/proc')/str(pid)
        fields=(proc/'stat').read_text().rsplit(')',1)[1].split()
        args=(proc/'cmdline').read_bytes().split(b'\0')
        return (fields[0]!='Z' and fields[19]==str(w['wrapper_start_ticks']) and
                os.fsencode(v3.JOBS/jid/'worker-request.json') in args and
                any(a.endswith(b'/cots_bridge_worker.py') for a in args))
    except (KeyError,ValueError,IndexError,OSError):return False

def unfinished():
    for st in v3.JOBS.glob('*/supervisor-status.json'):
        j=st.parent.name
        if read(st).get('state')!='running':continue
        worker=read(st.parent/'worker-process.json')
        if live(worker,j):yield j
        elif j==os.environ.get('COTS_HANDOFF_JOB') and worker.get('job_id')==j:
            yield j

def follow(jid):
    job=v3.JOBS/jid
    w=read(job/'worker-process.json')
    req=read(job/'worker-request.json')
    status=read(job/'supervisor-status.json')
    if not (req.get('job_id')==status.get('job_id')==w.get('job_id')==jid and
        req.get('request_sha256') and req.get('request_sha256')==status.get('request_sha256') and
        req.get('code_commit')==status.get('code_commit')):
        raise RuntimeError('bad inherited job identity')
    # The old supervisor already enqueued the large static artifacts. Skip
    # only exact queue matches. Never mark an unverified version as uploaded.
    root=job/'artifacts'
    for path in root.rglob('*'):
        if not path.is_file() or path.suffix.lower() not in v3.TEXT_ARTIFACT_SUFFIXES:continue
        remote=f'remote/artifacts/{jid}/{path.relative_to(root).as_posix()}'
        record=read(bridge.OUTBOX/(hashlib.sha256(remote.encode()).hexdigest()+'.json'))
        stat=path.stat()
        if record.get('path')==remote and stat.st_size<=v3.MAX_ARTIFACT_BYTES and hashlib.sha256(path.read_bytes()).hexdigest()==record.get('sha256'):
            bridge.UPLOAD_MARKS[str(path)]=(stat.st_mtime_ns,stat.st_size)
    while live(w,jid):
        now=time.time()
        bridge.atomic(HANDOFF,dict(job_id=jid,wrapper_pid=w['wrapper_pid'],wrapper_start_ticks=w['wrapper_start_ticks'],
            observed_at=now,version=VERSION,state='following',bridge_pid=os.getpid()))
        status.update(updated_at=now,bridge_version=VERSION,log_tail=v3.tail(job/'job.log',40))
        bridge.atomic(job/'supervisor-status.json',status)
        v3.put_json('remote/results/'+jid+'.json',status,'continuing original worker')
        hb=v3.agent_status(jid)
        hb.update(control_last_sync=bridge.LAST_SYNC,outbox_count=len(list(bridge.OUTBOX.glob('*.json'))))
        v3.put_json(v3.AGENT_STATUS_PATH,hb,'workstation heartbeat')
        bridge.upload_changed(jid)
        for _ in range(30):
            if not live(w,jid):break
            time.sleep(1)
    ex=read(job/'worker-exit.json')
    if ex.get('job_id')!=jid or ex.get('code_commit')!=req['code_commit'] or 'returncode' not in ex:
        raise RuntimeError('waiting for validated wrapper exit record')
    status.update(ex)
    status.update(state='timed_out' if ex.get('timed_out') else 'stopped' if ex.get('stopped') else
        'finished' if ex.get('returncode')==0 else 'failed',bridge_version=VERSION,updated_at=time.time())
    bridge.enqueue('remote/artifacts/'+jid+'/job.log',(job/'job.log').read_bytes()[-v3.MAX_LOG_UPLOAD_BYTES:],'terminal log')
    bridge.upload_changed(jid)
    v3.put_json('remote/results/'+jid+'.json',status,'inherited terminal')
    v5.finish_receipt(req,status)
    bridge.atomic(job/'supervisor-status.json',status)
    bridge.atomic(HANDOFF,dict(job_id=jid,state='exited',returncode=ex['returncode'],observed_at=time.time(),version=VERSION))
    bridge.MANAGED.discard(jid)

def resume_before_queue():
    for jid in sorted(bridge.MANAGED.copy()):
        while True:
            try:follow(jid);break
            except Exception as exc:
                bridge.atomic(HANDOFF,dict(job_id=jid,state='deferred',error_type=type(exc).__name__,observed_at=time.time()))
                time.sleep(10)
    DAEMON()

def git_tree():
    # The mirror is synchronized by the daemon. Use only a recent successful fetch.
    if not 0<=time.time()-bridge.LAST_SYNC<180:return {}
    data=subprocess.check_output(['git','-C',str(v3.MIRROR),'ls-tree','-r','-z',
        'refs/remotes/origin/workstation-results','--','remote'],stderr=subprocess.DEVNULL,timeout=60)
    result={}
    for line in data.split(b'\0'):
        if not line:continue
        meta,p=line.split(b'\t',1)
        mode,kind,oid=meta.split()
        if kind==b'blob' and mode in (b'100644',b'100755'):result[os.fsdecode(p)]=oid.decode()
    return result

def matches(data,oid):
    if not oid or len(oid) not in (40,64):return False
    digest=hashlib.sha1 if len(oid)==40 else hashlib.sha256
    return digest(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==oid

def retire(p,dest):
    # Keep the handover cohort for rollback. Do not grow a second permanent queue.
    if p.name in ORIGINAL_PATHS:
        os.replace(p,dest);ORIGINAL_PATHS.discard(p.name)
    else:p.unlink()
ORIGINAL_PATHS=set()

def drain(tree,versioned=False):
    # Only the live publisher may call this in production. Precheck off-lock,
    # then compare the entire queue record again under the writer's lock.
    if not tree:return 0
    receipts=read(RECEIPTS)
    verified=[]
    for p in list(bridge.OUTBOX.glob('*.json')):
        try:
            if p.is_symlink():continue
            raw=p.read_bytes();r=json.loads(raw);path=r['path']
            if not valid_path(path) or hashlib.sha256(path.encode()).hexdigest()!=p.stem:continue
            data=base64.b64decode(r['data_b64'],validate=True)
            if hashlib.sha256(data).hexdigest()!=r['sha256']:continue
            receipt=receipts.get(policy.receipt_key(r),{})
            mh=receipt.get('manifest_sha256','')
            vc=receipt.get('verified_commit','')
            mapped=policy.destination(path,data) if versioned else path
            legacy=mapped!=path and receipt.get('canonical_exact') is False and receipt.get('decision')=='different_version_preserved'
            if legacy:
                # A non-exact historical receipt alone never authorizes removal.
                obj=policy.PREFIX+'/objects/'+r['sha256'][:2]+'/'+r['sha256']
                if not matches(data,tree.get(obj)):continue
                if mapped not in tree:
                    with bridge.LOCK:
                        if p.is_file() and p.read_bytes()==raw:
                            from cots_terminal_audit_v063 import queue_missing
                            queue_missing(v3.ROOT,mapped,data)
                    continue
            if not ((legacy or receipt.get('canonical_exact') is True) and receipt.get('path')==path and
                receipt.get('sha256')==r['sha256'] and bridge.re.fullmatch('[a-f0-9]{40}',vc) and
                bridge.re.fullmatch('[a-f0-9]{64}',mh) and receipt.get('manifest_path')==policy.PREFIX+'/snapshots/'+mh+'.json'
                and receipt['manifest_path'] in tree and matches(data,tree.get(mapped if legacy else path))):continue
            if not isinstance(r['freshness'],list) or len(r['freshness'])!=2:continue
            verified.append((p,raw,r,vc))
        except (OSError,KeyError,ValueError,TypeError,AttributeError):continue
    if not verified:return 0
    BACKUP.mkdir(exist_ok=True,mode=0o700)
    with bridge.LOCK:
        marks=json.loads(WATERMARK.read_text()) if WATERMARK.exists() else {}
        move=[]
        for p,raw,r,vc in verified:
            if not p.is_file() or p.is_symlink() or p.read_bytes()!=raw:continue
            marks[p.stem]=max(tuple(marks.get(p.stem,(0,0))),tuple(r['freshness']))
            move.append((p,BACKUP/(p.stem+'-'+hashlib.sha256(raw).hexdigest()+'.json')))
        if move:bridge.atomic(WATERMARK,marks)
        for p,dest in move:retire(p,dest)
        return len(move)

def publisher():
    total=0;last_recovery=0;last_fallback=0;initial={p.name for p in bridge.OUTBOX.glob('*.json')}
    ORIGINAL_PATHS.update(initial)
    while True:
        now=time.time();err=None;count=0;transport='git_ack'
        try:
            count=drain(git_tree());total+=count
            health=read(RECEIPTS.parent/'recovery_status.json')
            age=now-health.get('last_success_unix',0)
            if age>360 and now-last_recovery>300:
                last_recovery=now
                subprocess.Popen([sys.executable,str(Path(policy.__file__)),'--root',str(v3.ROOT),'--mode','recovery'],
                    stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            # Only use REST on prolonged Git outage. Never overwrite a divergent
            # remote file in fallback. Require a successful byte-for-byte readback.
            if age>900 and now-last_fallback>30 and now-STARTED>120:
                last_fallback=now;transport='rest_fallback'
                rest_one()
        except Exception as exc:err=type(exc).__name__
        present={p.name for p in bridge.OUTBOX.glob('*.json')}
        initial.intersection_update(present)
        ORIGINAL_PATHS.intersection_update(present)
        bridge.atomic(STATUS,dict(version=VERSION,observed_at=time.time(),error_type=err,transport=transport,
            acknowledged=count,git_ack_total=total,outbox_count=len(present),initial_paths_remaining=len(initial)))
        time.sleep(15)

def rest_one():
    files=sorted(bridge.OUTBOX.glob('*.json'),key=lambda p:p.stat().st_mtime)
    if not files:return
    p=files[int(time.time()//30)%len(files)]
    if p.is_symlink():return
    raw=p.read_bytes();r=json.loads(raw);path=r['path']
    if not valid_path(path) or p.stem!=hashlib.sha256(path.encode()).hexdigest():return
    data=base64.b64decode(r['data_b64'],validate=True)
    if hashlib.sha256(data).hexdigest()!=r['sha256']:return
    remote=v3.gh_content(path)
    if remote is None:
        v3.gh_request('PUT','/contents/'+v3.urllib.parse.quote(path,safe='/'),
            {'message':r['message'][:200],'content':r['data_b64'],'branch':v3.RESULTS_BRANCH})
        remote=v3.gh_content(path)
    if not remote or remote.get('encoding')!='base64' or base64.b64decode(remote['content'])!=data:return
    with bridge.LOCK:
        if not p.is_file() or p.read_bytes()!=raw:return
        marks=json.loads(WATERMARK.read_text()) if WATERMARK.exists() else {}
        marks[p.stem]=max(tuple(marks.get(p.stem,(0,0))),tuple(r['freshness']))
        bridge.atomic(WATERMARK,marks)
        BACKUP.mkdir(exist_ok=True,mode=0o700)
        retire(p,BACKUP/(p.stem+'-'+hashlib.sha256(raw).hexdigest()+'.json'))

if __name__=='__main__':
    bridge.MANAGED.update(unfinished())
    bridge.publisher=publisher
    v5.daemon=resume_before_queue
    bridge.main()
