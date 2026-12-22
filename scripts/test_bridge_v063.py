#!/usr/bin/env python3
"""Self-contained regression using local Git repositories and a mock Contents endpoint."""
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'infra'))
sandbox=tempfile.TemporaryDirectory()
os.environ['COTS_BRIDGE_ROOT']=sandbox.name
os.environ.pop('COTS_GITHUB_TOKEN',None)
import cots_bridge_v063 as b
from cots_bridge_v063 import bridge,handoff,policy,audit,v3
root=v3.ROOT


def git(*args):
    subprocess.run(['/usr/bin/git',*map(str,args)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)


def blob(data):
    import hashlib
    return dict(type='file',encoding='base64',sha=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest(),
                content=base64.b64encode(data).decode())


def queued(path):
    return bridge.OUTBOX/(audit.SHA(path.encode())+'.json')


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        git('init','--bare',root/'remote.git')
        git('init',v3.MIRROR)
        git('-C',v3.MIRROR,'remote','add','origin',root/'remote.git')
        b.STATE.mkdir(exist_ok=True)
        policy.batch.BRANCH=policy.RESULTS
        cls.pub=policy.Replay(v3.MIRROR,root)
        cls.pub.commit(None,{'remote/health/other.json':cls.pub.blob(b'{}')},'setup')
        cls.refresh()

    @classmethod
    def refresh(cls):
        git('-C',v3.MIRROR,'fetch','origin')
        bridge.LAST_SYNC=time.time()

    def setUp(self):
        for p in bridge.OUTBOX.glob('*.json'):
            p.unlink()

    def replay(self):
        self.assertEqual(policy.replay(root,b.STATE),0)
        self.refresh()
        return handoff.drain(handoff.git_tree())

    def test_full_scan_restart_and_manifest(self):
        job=v3.JOBS/audit.SHARD
        art=job/'artifacts'
        art.mkdir(parents=True)
        bridge.atomic(job/'worker-exit.json',dict(job_id=job.name,returncode=0,finished_at=time.time()))
        for i in range(44):
            p=art/f'{i}.jsonl'
            p.write_bytes(b'1\n')
            bridge.UPLOAD_MARKS[str(p)]=(p.stat().st_mtime_ns,p.stat().st_size)
        self.assertIn('missing locally',b.reconcile(job.name)['issues'].values())
        bridge.atomic(art/'shard_completion.json',dict(timestamp=time.time()))
        b.upload_changed(job.name)
        self.assertTrue((b.AUDITS/(job.name+'.request')).exists())
        self.assertEqual(len(b.reconcile(job.name)['issues']),45)
        self.assertEqual(len(b.reconcile(job.name)['issues']),45)
        self.assertEqual(self.replay(),45)
        self.assertFalse(b.reconcile(job.name)['verified'])
        self.assertEqual(self.replay(),1)
        self.assertTrue(b.reconcile(job.name)['verified'])
        p=art/'8.jsonl'
        p.write_bytes(b'1\n2\n')
        self.assertFalse(b.reconcile(job.name)['verified'])
        self.assertEqual(self.replay(),1)
        p.write_bytes(b'9\n')
        self.assertEqual(b.reconcile(job.name)['issues']['8.jsonl'],'divergent_jsonl')
        self.assertFalse(queued('remote/artifacts/'+job.name+'/8.jsonl').exists())

    def test_worker_delegation_never_pushes(self):
        with patch.dict(os.environ,{'COTS_JOB_ID':'example','COTS_BRIDGE_PUBLICATION':'service-v063'}), \
             patch.object(sys,'argv',['policy','--root',str(root)]),patch.object(policy,'replay',side_effect=AssertionError):
            self.assertEqual(policy.main(),0)
            self.assertEqual(policy.read(b.STATE/'requests/recovery.json')['mode'],'recovery')

    def test_same_host_restarts(self):
        path=policy.START_PATH
        for tick in (10,11,12):
            data=policy.batch.encode(dict(pid=999+tick,bridge_version=b.VERSION,hostname='worker',
                                          timestamp=tick,preserve_existing_workers=True))
            bridge.enqueue(path,data,'started')
            self.assertEqual(self.replay(),1)
            self.assertEqual(self.pub.raw(handoff.git_tree()[path]),data)
        self.assertFalse(queued(path).exists())

    def test_immutable(self):
        path='remote/finals/important.json'
        bridge.enqueue(path,b'other','test')
        with patch.object(v3,'gh_content',return_value=blob(b'original')),patch.object(v3,'gh_request') as put:
            self.assertFalse(b.rest_recover(queued(path)))
            put.assert_not_called()
            self.assertTrue(queued(path).exists())

    def test_rest_readback_and_concurrent_change(self):
        path='remote/artifacts/a/seq.jsonl'
        old=b'one\n'
        data=old+b'two\n'
        bridge.enqueue(path,data,'test')
        with patch.object(v3,'gh_content',side_effect=[blob(old),blob(old)]),patch.object(v3,'gh_request') as put:
            self.assertFalse(b.rest_recover(queued(path)))
            self.assertEqual(put.call_args.args[2]['sha'],blob(old)['sha'])
        def race(*args):
            bridge.enqueue(path,data+b'three\n','new')
        with patch.object(v3,'gh_content',side_effect=[blob(old),blob(data)]),patch.object(v3,'gh_request',side_effect=race):
            self.assertFalse(b.rest_recover(queued(path)))
        with patch.object(v3,'gh_content',side_effect=OSError('offline')):
            with self.assertRaises(OSError):
                b.rest_recover(queued(path))
        self.assertTrue(queued(path).exists())
        with patch.object(v3,'gh_content',return_value=blob(data+b'three\n')):
            self.assertTrue(b.rest_recover(queued(path)))
        self.assertFalse(queued(path).exists())

    def test_stale_mirror_rejected(self):
        with patch.object(bridge,'LAST_SYNC',0):
            with self.assertRaises(RuntimeError):
                b.reconcile(audit.SHARD)

    def test_disallow_symlinks(self):
        job=v3.JOBS/'unsafe'
        (job/'artifacts').mkdir(parents=True)
        (job/'artifacts/unsafe.json').symlink_to(job/'worker-exit.json')
        with self.assertRaises(ValueError):
            list(audit.inputs(job))


if __name__=='__main__':
    policy.self_test()
    unittest.main(verbosity=2)
