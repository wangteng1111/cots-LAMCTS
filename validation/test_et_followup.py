"""Portable scheduling and provenance checks. No benchmark imports or CUDA needed."""
import unittest
from types import SimpleNamespace as NS
from pathlib import Path
import nice_et_followup as f

class FollowupTest(unittest.TestCase):
    def setUp(self):
        self.s=NS(SHARD=32,ORDER=f.GROUPS[32],BASE=range(10,51,10),HIGH=range(60,101,10),
                  LEVELS=range(10,101,10),b=NS(TRIALS=1000),w=NS(FORMAL=()),DEFERRED=())
        self.rows={("whispermedium",50):556,("wav2vec2",50):700}
        self.s.count=lambda n,a:self.rows.get((n,a),1000 if a<=50 else 0)
        self.tasks={n:{"state":"ready"} for n in self.s.ORDER}
    def test_resume(self):
        _,_,pending,remaining=f.plan(self.s,self.s.ORDER)
        self.assertEqual((pending,sum(remaining.values())),([],744))
        self.assertEqual(f.choose(self.s,self.tasks,set(),set(),self.s.count),("whispermedium",50))
        self.assertEqual(f.choose(self.s,self.tasks,{"whispermedium"},set(),self.s.count),("wav2vec2",50))
        self.rows["whispermedium",40]=954
        with self.assertRaises(RuntimeError):f.plan(self.s,self.s.ORDER)
    def test_extension(self):
        self.s.SHARD=34
        self.s.ORDER=f.OTHER
        self.assertEqual(f.choose(self.s,self.tasks,set(),set(),self.s.count),("wav2vec2",50))
        self.assertIsNone(f.choose(self.s,self.tasks,{"mask2former","siglip2"},{("wav2vec2",50)},self.s.count))
        self.rows["wav2vec2",50]=1000
        self.assertEqual(f.choose(self.s,self.tasks,set(),set(),self.s.count),("mask2former",60))
        self.assertTrue(set(f.FAST).isdisjoint(f.OTHER))
    def test_runtime(self):
        env=dict(worker_sha256="next",versions={"torch":"a"},adapters="frozen")
        prior=dict(env,worker_sha256=f.WORK31)
        b=NS(read=lambda p:prior,emit=lambda *a:None,JOB=Path(f.IDS[32]))
        f.verify_runtime(b,Path("."),env,"levit")
        self.assertEqual(env["worker_sha256"],"next")
        with self.assertRaises(RuntimeError):f.verify_runtime(b,Path("."),dict(env,adapters="changed"),"levit")
        prior["worker_sha256"]="unknown"
        with self.assertRaises(RuntimeError):f.verify_runtime(b,Path("."),env,"levit")

if __name__=="__main__":unittest.main()
