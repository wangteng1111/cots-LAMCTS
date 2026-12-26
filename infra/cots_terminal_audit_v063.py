"""Terminal artifact inventory and readback. Only the daemon may retire records."""
import base64, hashlib, json, os, re, subprocess, tempfile, time
from pathlib import Path
import cots_bridge_git_policy_v02 as policy

SHA = policy.batch.sha
SUFFIXES = {'.json','.jsonl','.csv','.txt','.md','.log','.yaml','.yml'}
SHARD = 'nice-error-tolerance-plan-b-20261220-v12-adaptive-shard27'
REF = 'refs/remotes/origin/workstation-results'
LIMIT = 20*1024*1024


def git(repo, *args):
    return ['/usr/bin/git','--no-replace-objects','-C',str(repo),*args]


def queue_missing(root, path, data):
    """Add only absent files, without replacing any concurrent producer's version."""
    if not policy.recovery.valid_path(path) or not path.startswith('remote/artifacts/'):
        raise ValueError('unsafe artifact path')
    box = root/'state/outbox_v06'
    file = box/(SHA(path.encode())+'.json')
    now = time.time()
    rank = policy.recovery.rank(data) if path.endswith('.json') else None
    row = dict(path=path,sha256=SHA(data),freshness=list(rank[0]) if rank else [0,now],
               queued_at=now,message='Bridge terminal reconciliation',
               data_b64=base64.b64encode(data).decode())
    with tempfile.NamedTemporaryFile(dir=box, suffix='.pending') as tmp:
        tmp.write(policy.batch.encode(row))
        tmp.flush()
        os.fsync(tmp.fileno())
        try:
            os.link(tmp.name,file)
        except FileExistsError:
            return 'pending'
    return 'enqueued'


def inputs(job):
    art = job/'artifacts'
    if not art.is_dir() or art.is_symlink() or job.is_symlink():
        raise ValueError('invalid artifact directory')
    for p in sorted(art.rglob('*')):
        if p.is_symlink():
            raise ValueError('symlink in artifact directory')
        if p.is_file() and p.suffix.lower() in SUFFIXES:
            yield p.relative_to(art).as_posix(),p
    if (job/'job.log').is_file() and not (job/'job.log').is_symlink():
        yield 'job.log',job/'job.log'


def compare(root,jid,submit=queue_missing):
    if not re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]{0,79}',jid):
        raise ValueError('invalid job id')
    job = root/'jobs'/jid
    exitdata = policy.read(job/'worker-exit.json',{})
    if exitdata.get('job_id')!=jid or 'returncode' not in exitdata:
        raise ValueError('missing terminal evidence')
    repo = root/'repo'
    head = subprocess.check_output(git(repo,'rev-parse','--verify',REF),timeout=30).decode().strip()
    prefix = 'remote/artifacts/'+jid+'/'
    tree = subprocess.check_output(git(repo,'ls-tree','-rz',head,'--',prefix),timeout=90)
    objects = {}
    for line in tree.split(b'\0'):
        if line:
            meta,remote = line.split(b'\t',1)
            mode,kind,oid = meta.split()
            objects[remote.decode()] = oid if mode in (b'100644',b'100755') and kind==b'blob' else None
    files = {}
    gaps = {}
    with subprocess.Popen(git(repo,'cat-file','--batch'),stdin=subprocess.PIPE,stdout=subprocess.PIPE) as cat:
        try:
            for name,p in inputs(job):
                path = prefix+name
                if name in files:
                    raise ValueError('duplicate artifact path')
                if not policy.recovery.valid_path(path) or p.stat().st_size>LIMIT:
                    gaps[name]='unsupported path or size'
                    continue
                data = p.read_bytes()
                if p==job/'job.log':
                    data=data[-5*1024*1024:]
                path = policy.destination(path,data)
                name = path[len(prefix):]
                if name in files:raise ValueError('duplicate resolved artifact')
                digest = SHA(data)
                files[name] = digest
                old = None
                if path in objects:
                    oid = objects[path]
                    if not oid:
                        gaps[name]='non-regular remote'
                        continue
                    cat.stdin.write(oid+b'\n')
                    cat.stdin.flush()
                    got,kind,size=cat.stdout.readline().split()
                    if got!=oid or kind!=b'blob' or int(size)>LIMIT:
                        raise ValueError('invalid blob')
                    old=cat.stdout.read(int(size))
                    if len(old)!=int(size) or cat.stdout.read(1)!=b'\n':
                        raise IOError('short read')
                    if SHA(old)==digest:
                        continue
                act=policy.decision(path,data,old)
                if act in ('missing','append','newer_artifact_status') and submit:
                    gaps[name]=submit(root,path,data)
                else:
                    gaps[name]=act
        finally:
            cat.stdin.close()
    if cat.returncode:
        raise IOError('git readback failed')
    if re.search(r'nice-error-tolerance-.*-shard[0-9]+$',jid) and exitdata.get('returncode')==0:
        if 'shard_completion.json' not in files:
            gaps['shard_completion.json']='missing locally'
    if not files:
        gaps['inventory']='empty'
    return dict(job_id=jid,commit=head,checked_at=time.time(),files=files,issues=gaps,
                file_count=len(files),verified=not gaps,inventory_sha256=policy.batch.digest(files))
