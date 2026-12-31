import math
import unittest

from nice_et41_residual import CASES, KEYS, compact, summarize


def seed(model,s,k,branch):
    return s*100 + k*10 + int(branch=="b")


def numeric(offset=0):
    return compact(dict(status="numeric_failure", error="NumericFailure", windows=1+offset//512, offset=offset))


def valid(nll=1.):
    return compact(dict(status="ok",windows=16,metrics=dict(
        scored_tokens=8004,mean_nll=nll,score=math.exp(-nll),perplexity=math.exp(nll) if nll<700 else None)))


class ResidualTests(unittest.TestCase):
    def setUp(self):
        self.clean = {c:valid() for c in CASES}
        self.rows = [dict(sigma_pct=s,trial_id=k,seed_weight=seed(None,s,k,"w"),seed_bias=seed(None,s,k,"b"),
                     results=dict(native=numeric(),attention15=dict(valid(),retention=1.),
                                  attention0=dict(valid(),retention=1.))) for s,k in KEYS]

    def review(self):
        return summarize(self.rows,self.clean,seed)

    def test_failures_remain_in_denominator(self):
        self.rows[0]["results"]["attention15"] = dict(numeric(512),retention=0.)
        result = self.review()["10"]
        self.assertEqual(result["native_failures"],3)
        self.assertEqual(result["jointly_finite"],2)
        self.assertEqual(result["attention15"]["mean_retention"],2/3)
        self.assertEqual(result["attention15"]["finite_mean_retention"],1.)

    def test_all_failed(self):
        for row in self.rows:
            row["results"]["attention0"] = dict(numeric(),retention=0.)
        self.assertIsNone(self.review()["50"]["attention0"]["finite_mean_retention"])

    def test_underflow_not_nonfinite(self):
        self.assertEqual(valid(800.)["status"],"ok")
        self.assertEqual(valid(800.)["score"],0.)
        self.assertIsNone(valid(800.)["perplexity"])

    def test_duplicate(self):
        self.rows[0] = self.rows[1]
        with self.assertRaises(ValueError):
            self.review()

    def test_missing(self):
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.review()

    def test_wrong_seed(self):
        self.rows[0]["seed_bias"] += 1
        with self.assertRaises(ValueError):
            self.review()

    def test_malformed_failure(self):
        with self.assertRaises(ValueError):
            numeric(129)


if __name__=="__main__":
    unittest.main()
