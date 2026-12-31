import math
import unittest
import nice_et41_holdout as h
from nice_et40_release import seed

class Tests(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(sigma_pct=s,trial_id=k,seed_weight=seed(h.MODEL,s,k,"w"),seed_bias=seed(h.MODEL,s,k,"b"),
                        status="ok",windows=16,mean_nll=1.,score=math.exp(-1.),retention=1.) for s,k in h.KEYS]
    def check(self):
        return h.summarize(self.rows,{"score":math.exp(-1.)},seed)
    def test_disjoint(self):
        self.assertFalse(set(h.r.KEYS)&set(h.KEYS))
        self.assertEqual(self.check()["10"]["n"],7)
        self.rows[1]["trial_id"]=0
        self.assertRaises(ValueError,self.check)
    def test_failure(self):
        self.rows[0].update(status="numeric_failure",windows=2,offset=512,score=0.,retention=0.)
        self.assertEqual(self.check()["10"]["mean_retention"],6/7)
    def test_short(self):
        self.rows.pop()
        self.assertRaises(ValueError,self.check)
