"""Portable tests for isolated SAM2 sensitivity checks."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import nice_et41_sam as s


class Pairs(unittest.TestCase):
    def setUp(self):
        self.ref=[]
        self.rows=[]
        for a,k in s.KEYS:
            old=dict(sigma_pct=a,trial_id=k,seed_weight=a*10+k,seed_bias=a*11+k)
            self.ref.append(dict(old,score=.4,status="ok",retention=.5))
            fixed=dict(score=.4,status="ok",retention=.5,images=100)
            variant=dict(score=.5,status="ok",retention=.625,images=100)
            self.rows.append(dict(old,fixed=fixed,perturbed=variant,changed_elements=255,
                                  shared_state_verified=True,scope="diagnostic"))

    def test_summary(self):
        s.verify(self.rows,self.ref,.8)
        summary=s.summarize(self.rows)
        self.assertEqual(len(summary),5)
        self.assertTrue(all(x["pairs"]==5 and x["mean_delta_pp"]==12.5 for x in summary.values()))

    def test_numeric_failure_kept(self):
        self.rows[0]["perturbed"]=dict(status="numeric_failure",score=0.,retention=0.)
        s.verify(self.rows,self.ref,.8)
        level=s.summarize(self.rows)["10"]
        self.assertEqual(level["perturbed"]["numeric_failures"],1)
        self.assertEqual(level["perturbed"]["mean_retention"],.5)
        self.assertEqual(level["perturbed"]["finite_mean_retention"],.625)
        self.assertAlmostEqual(level["mean_delta_pp"],0.)
        self.assertAlmostEqual(level["max_abs_delta_pp"],50.)

    def test_reject_drift(self):
        for name,val in [("scope","candidate"),("changed_elements",0),("seed_bias",2),
                         ("seed_weight",1),("sigma_pct",20),("trial_id",1),
                         ("shared_state_verified",False)]:
            rows=copy.deepcopy(self.rows)
            rows[0][name]=val
            with self.assertRaises(ValueError):
                s.verify(rows,self.ref,.8)
        for arm,key,val in [("perturbed","images",99),("perturbed","score",float("nan")),
                            ("fixed","status","numeric_failure"),("fixed","retention",.45)]:
            rows=copy.deepcopy(self.rows)
            rows[0][arm][key]=val
            with self.assertRaises(ValueError):
                s.verify(rows,self.ref,.8)
        with self.assertRaises(ValueError):
            s.verify(self.rows[:-1],self.ref,.8)

    def test_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            job=Path(tmp)/(s.PREFIX+"r2")
            job.mkdir()
            req=dict(job_id=job.name,code_commit="a"*40,entrypoint="scripts/cuda_venv_exec.py",
                     args=["validation/nice_et41_sam.py"])
            req["request_sha256"]=s.audit.digest(json.dumps(req,sort_keys=True).encode())
            (job/"worker-request.json").write_text(json.dumps(req))
            env=dict(COTS_JOB_ID=job.name,COTS_JOB_DIR=str(job),
                     COTS_JOB_ARTIFACT_DIR=str(job/"artifacts"),COTS_GIT_COMMIT="a"*40)
            with patch.dict(os.environ,env):
                self.assertEqual(s.identity()[0],job)
                os.environ["COTS_GIT_COMMIT"]="b"*40
                with self.assertRaises(ValueError):
                    s.identity()


if __name__=="__main__":
    unittest.main()
