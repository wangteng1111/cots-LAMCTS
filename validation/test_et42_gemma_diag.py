import math
import unittest
import nice_et42_gemma_diag as g


class GemmaDiagTest(unittest.TestCase):
    def test_paired_context(self):
        seq=list(range(7943))
        targets=[]
        for start in range(0,len(seq),512):
            chunk=seq[start:start+512]
            x,y,i=g.sequence(chunk)
            u,v,j=g.sequence(chunk,-1)
            self.assertEqual(y,v)
            self.assertEqual(i,0)
            self.assertEqual(j,1)
            self.assertEqual(len(x),len(u))
            self.assertEqual(x[:-1],u[1:])
            self.assertEqual(u[0],-1)
            self.assertLessEqual(len(u),512)
            targets.extend(v)
        self.assertEqual(len(targets),7927)
        self.assertEqual(targets,[i for i in seq if i%512])

    def test_nll(self):
        rows=[dict(n=511,nll_sum=511.*3)]*15+[dict(n=262,nll_sum=786.)]
        plain=g.summary(rows,[])
        bos=g.summary(rows,[4.]*16)
        self.assertEqual(plain["perplexity"],bos["perplexity"])
        self.assertAlmostEqual(math.log(bos["perplexity"]),3.)
        self.assertAlmostEqual(math.log(bos["perplexity_including_first"]),(7927*3+64)/7943)
        self.assertEqual(bos["first_token_count"],16)

    def test_invalid(self):
        rows=[dict(n=511,nll_sum=511.*3)]*15+[dict(n=262,nll_sum=786.)]
        self.assertRaises(ValueError,g.summary,rows[:-1],[])
        self.assertRaises(ValueError,g.summary,rows,[2.])
        self.assertRaises(ValueError,g.summary,rows,[math.nan]*16)
        self.assertRaises(ValueError,g.sequence,[7])
        self.assertRaises(ValueError,g.sequence,[7]*513)


if __name__=="__main__":
    unittest.main()
