#!/usr/bin/env python3
"""Offline regression: Git receipts, races, and live-wrapper handover."""
import os,sys,json,tempfile,subprocess,time,hashlib
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'infra'))
sandbox=tempfile.TemporaryDirectory()
os.environ['COTS_BRIDGE_ROOT']=sandbox.name
os.environ.pop('COTS_GITHUB_TOKEN',None)
import cots_bridge_v062_handoff as h
b=h.bridge
b.install_patches()
root=h.v3.ROOT
mirror=h.v3.MIRROR
def git(*args):
    subprocess.run(['git',*map(str,args)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
git('init','--bare',root/'remote.git')
git('init',mirror)
git('-C',mirror,'remote','add','origin',root/'remote.git')
pub=h.policy.Replay(mirror,root)
h.policy.batch.BRANCH=h.policy.RESULTS
pub.commit(None,{'remote/finals/conflict.json':pub.blob(b'original')},'setup')
for i in range(436):
    b.enqueue('remote/artifacts/test/block%d.jsonl'%i,b'{"n":1}\n','test')
b.enqueue('remote/finals/conflict.json',b'different','test')
records,issues=h.policy.recovery.capture(root)
assert len(records)==437 and not issues
summary,receipts=pub.recover(records,issues,time.time())
assert summary['canonical_exact']==436
b.atomic(h.RECEIPTS,receipts)
git('-C',mirror,'fetch','origin')
b.LAST_SYNC=time.time()
tree=h.git_tree()
assert not h.drain({})
h.ORIGINAL_PATHS.update(p.name for p in b.OUTBOX.glob('*.json'))
key='remote/artifacts/test/block0.jsonl'
b.enqueue(key,b'{"n":1}\n{"n":2}\n','new')
other='remote/artifacts/test/block1.jsonl'
old=tree[other];tree[other]='0'*40
assert h.drain(tree)==434
tree[other]=old
assert h.drain(tree)==1
assert h.drain(tree)==0
assert len(list(h.BACKUP.glob('*.json')))==435
assert len(list(b.OUTBOX.glob('*.json')))==2
assert {x['path'] for x in h.policy.recovery.capture(root)[0]}=={key,'remote/finals/conflict.json'}
print('PASS: exact 435 archived; replaced payload and immutable conflict retained; replay idempotent')
jid="nice-error-tolerance-plan-b-20261220-v12-adaptive-shard27"
job=h.v3.JOBS/jid
src=job/'src'
src.mkdir(parents=True)
(job/'artifacts').mkdir()
(job/'job.log').write_text('worker running\n')
(src/'example.py').write_text("import time,os,pathlib; p=pathlib.Path('starts');p.write_text((p.read_text() if p.exists() else '')+'X');time.sleep(3);pathlib.Path('completed').touch()")
req=dict(job_id=jid,entrypoint='example.py',args=[],request_sha256='0'*64,code_commit='1'*40,timeout_sec=60)
b.atomic(job/'worker-request.json',req)
b.atomic(job/'supervisor-status.json',dict(req,state='running',started_at=time.time()))
proc=subprocess.Popen([sys.executable,str(ROOT/'infra/cots_bridge_worker.py'),str(job/'worker-request.json'),str(src),sys.executable],start_new_session=True)
for i in range(100):
    if (job/'worker-process.json').exists():break
    time.sleep(.03)
w=h.read(job/'worker-process.json')
assert h.live(w,jid) and not h.live(dict(w,wrapper_start_ticks='0'),jid)
b.MANAGED.update(h.unfinished());assert jid in b.MANAGED
with patch.object(h.v3,'agent_status',return_value={}),patch.object(h,'DAEMON',lambda:None):
    h.resume_before_queue()
assert proc.wait(timeout=10)==0
assert (src/'completed').exists() and (src/'starts').read_text()=='X'
assert h.read(h.HANDOFF)['returncode']==0
assert h.read(job/'supervisor-status.json')['state']=='finished'
assert h.v5._read_local_receipt(jid)['state']=='finished'
assert jid not in b.MANAGED
print('PASS: same live wrapper followed to real exit; one launch; durable final receipt')
