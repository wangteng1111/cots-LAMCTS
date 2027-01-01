import math
from pathlib import Path
import unittest
from unittest.mock import patch
import nice_et42_gemma_bos as bos


class BOSValidation(unittest.TestCase):
    def test_target_identity(self):
        for n,w,n2 in bos.COUNTS.values():
            labels=bos.target_ids(list(range(n)))
            self.assertEqual(labels,[k for k in range(n) if k%512])
            self.assertEqual((len(labels),n-len(labels)),(n2,w))

    def test_bad_target(self):
        with patch.object(bos.diag,"sequence",side_effect=[([3,4],[4],0),([2,3],[3],1)]):
            self.assertRaises(ValueError,bos.target_ids,[3,4])

    def test_metric(self):
        for n,_,count in bos.COUNTS.values():
            m=bos.metric(count*2.,count)
            bos.core.check_metric(m,n)
            self.assertEqual(m["perplexity"],math.exp(2.))
            self.assertRaises(ValueError,bos.core.check_metric,m,n+2)

    def test_controls(self):
        baseline=dict(status="ok",windows=16,metrics=bos.metric(15854.,7927))
        replay={k:dict(trial_id=0,seed_weight=10,seed_bias=2,matched=True) for k in ("10","50")}
        src=dict(runtime_model_sha256="runtime",mask_sha256="mask",tokens=7943,full_tokens=288894,
                 baseline=baseline,full=bos.metric(288329.*4.,288329),replay=replay)
        pair=dict(results={"fp16_default":dict(bos=dict(nll_sum=15854.))},targets_sha256="targets")
        result=dict(baseline=baseline,repeat=baseline,full=src["full"],plain=baseline,
                    plain_full=src["full"],subset_targets_sha256="targets",mask_sha256="mask",
                    runtime_model_sha256="runtime",restored=True,floors=[1,2,3],replay=replay)
        bos.check_result(result,src,pair)
        for k,v in (("subset_targets_sha256","bad"),("restored",False),("floors",[1]),
                    ("mask_sha256","bad"), ("plain_full",{}),
                    ("replay",dict(replay,**{"10":dict(replay["10"],seed_bias=4)}))):
            self.assertRaises(ValueError,bos.check_result,dict(result,**{k:v}),src,pair)

    def test_protocol(self):
        self.assertNotEqual(bos.PROTOCOL,"B1.2")
        self.assertNotEqual(bos.ORIGINAL,bos.PAIRED)


if __name__=="__main__":
    unittest.main()
