"""Synthetic controls and handoff checks. No GPU or weights required."""
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch, Mock

import nice_et42_gemma as g


def metric(n=1025):
    tokens = n-(n+511)//512
    return dict(scored_tokens=tokens, score=math.exp(-3), perplexity=math.exp(3),
                mean_nll=3., nll_sum=3.*tokens)


class TestGemma(unittest.TestCase):
    def test_identity(self):
        doc=dict(model="gemma2b", repo=g.REPO, revision=g.REV,
                 files={"config.json":{"sha256":g.CONFIG}, **{str(i):{} for i in range(9)}},
                 bytes=10479239529, shards=3, tensors=288)
        with patch.object(g,"PIN",g.handoff.digest(doc)):
            g.check_manifest(doc)
            for key,val in [("shards",2),("tensors",287),("revision","f"*40),("bytes",234),
                            ("repo","other"),("extra","unexpected")]:
                with self.assertRaises(ValueError):
                    g.check_manifest(dict(doc, **{key:val}))

    def test_isolated_location(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            dest = root/"et-incoming.abcdefgh"
            with patch.object(g,"INCOMING_SHA",g.audit.digest(dest.name.encode())):
                self.assertRaises(ValueError,g.incoming,root)
                dest.mkdir(mode=0o700)
                self.assertEqual(g.incoming(root),dest)
                dest.chmod(0o755)
                self.assertRaises(ValueError,g.incoming,root)
                dest.rmdir()
                dest.symlink_to(root)
                self.assertRaises(ValueError,g.incoming,root)

    def test_repeat(self):
        for n,windows in [(1024,2),(1025,2),(1026,3)]:
            a = dict(status="ok",windows=windows,metrics=metric(n))
            g.check_repeat(a,dict(a),n)
            self.assertRaises(ValueError,g.check_repeat,a,dict(a,windows=0),n)
            self.assertRaises(ValueError,g.check_repeat,a,a,n+512)
            bad=dict(a,status="numeric_failure")
            self.assertRaises(ValueError,g.check_repeat,bad,bad,n)

    def test_metric_drift(self):
        for key,value in [("scored_tokens",1025),("score",float('nan')),("mean_nll",4),
                          ("perplexity",float("inf")),("perplexity",None),("score",0.0),
                          ("nll_sum",1.0)]:
            self.assertRaises(ValueError,g.check_metric,dict(metric(),**{key:value}),1025)

    def test_controls(self):
        model=NS(model=Mock(),pert=Mock(),sub=range(1025))
        b=Mock()
        b.model_digest.return_value="initial"
        b.evaluate.return_value=metric()
        w=Mock(b=b)
        w.trial.return_value=dict(metric(),status="ok")
        result=g.control(model,w,metric())
        self.assertTrue(result["restored"])
        self.assertEqual(len(result["floors"]),3)
        self.assertEqual(w.trial.call_count,4)
        self.assertEqual(set(result["replay"]),{"10","50"})
        w.trial.side_effect=[dict(metric(),status="ok"),dict(metric(),status="numeric_failure")]
        self.assertRaises(ValueError,g.control,model,w,metric())
        b.model_digest.side_effect=["initial","changed"]
        self.assertRaises(ValueError,g.control,model,w,metric())
        self.assertEqual(model.model.register_forward_hook.return_value.remove.call_count,3)


if __name__=="__main__":
    unittest.main()
