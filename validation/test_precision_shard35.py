"""Offline tests. No contact with real job stores or services."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sandbox = tempfile.TemporaryDirectory()
root = Path(sandbox.name)
job = root/"nice-error-tolerance-plan-b-20261227-v12-adaptive-shard35"
job.mkdir()
with patch.dict(os.environ, COTS_JOB_DIR=str(job), COTS_JOB_ARTIFACT_DIR=str(job/"artifacts")):
    import nice_plan_b_v12_precision_shard35 as s


class Tests(unittest.TestCase):
    def setUp(self):
        for p in [s.SOURCE,s.PREV]:
            s.b.atom(p/"worker-exit.json",dict(job_id=p.name,code_commit=s.PIN,returncode=0,
                                               timed_out=False,stopped=False))
        s.b.atom(s.SOURCE/"artifacts/shard_completion.json",dict(audit="verified",candidate_rows=355000))

    def test_live_worker_forbidden(self):
        s.gate()
        f = s.PREV/"worker-exit.json"
        f.unlink()
        with self.assertRaises(FileNotFoundError):
            s.gate()

    def test_exit(self):
        f = s.PREV/"worker-exit.json"
        ok = s.b.read(f)
        s.b.atom(f,dict(ok,returncode=1))
        s.gate()
        for field,value in [("timed_out",True),("stopped",True),("code_commit","other"),
                            ("returncode",None),("job_id",s.ID)]:
            s.b.atom(f,{**ok,field:value})
            with self.assertRaises(RuntimeError):
                s.gate()

    def test_pilots(self):
        sizes = []
        for n,pin in s.PINS.items():
            rows = {(a,k):dict(status="numeric_failure" if k<num else "ok")
                    for a,num in zip(s.b.LEVELS,pin["failures"]) for k in range(1000)}
            selected = s.pilots(rows)
            self.assertEqual({a for a,k in selected},set(s.b.LEVELS))
            self.assertEqual(len(set(selected)),len(selected))
            sizes.append(len(selected))
        self.assertEqual(sizes,[10,11,15,12])

    def test_provenance(self):
        n = "levit"
        base = s.PINS[n]
        r = dict(experiment="B1.2",model=n,sigma_pct=100,sigma_weight=1.,sigma_bias=1.,
                 floor_pct_lsb=10,floor_distribution="uniform",reference_bits=10,
                 trial_id=900,seed_weight=439032892913437213,seed_bias=17885929989557401,
                 score=0.0,baseline_score=base["subset"],status="numeric_failure",
                 reason="nonfinite model output",**{k:base[k] for k in s.KEYS})
        s.check_row(n,100,900,r,base)
        for key in (*s.KEYS,"model","seed_bias","seed_weight","sigma_pct","baseline_score","reason"):
            with self.assertRaises(RuntimeError):
                s.check_row(n,100,900,{**r,key:None},base)

    def test_copy_from_single_draw(self):
        from unittest.mock import Mock
        p = Mock()
        p.items = [("w",object(),None,None,None)]
        dest = {m:{"w":Mock()} for m in ("bf16","fp16")}
        s.perturb(p,dest,dict(sigma_pct=20,seed_weight=42,seed_bias=91),True)
        p.apply.assert_called_once_with(.2,42,91)
        for d in dest.values():
            d["w"].copy_.assert_called_once_with(p.items[0][1])

    def test_zero_is_finite(self):
        ok = dict(status="ok",score=0.)
        bad = dict(status="numeric_failure",score=None)
        for x,y,want in [(ok,ok,"both_finite_after_fp16_failure"),(bad,ok,"fp32_nonfinite"),
                         (ok,bad,"bf16_nonfinite"),(bad,bad,"both_nonfinite")]:
            self.assertEqual(s.outcome(dict(fp16=bad,fp32=x,bf16=y)),want)

    def test_tiers(self):
        calls = []
        class Proc:
            def poll(self):
                return 0
        def launch(n,gpu,limit,*rest):
            calls.append((n,limit))
            return Proc()
        with patch.object(s,"launch",launch),patch.object(s.time,"sleep",lambda t:None):
            self.assertEqual(s.schedule(str(root)),1)  # No output cannot pass.
        self.assertEqual(calls,[(n,t) for t in s.LIMITS for n in s.PINS])

    def test_numeric_trace_if_torch_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires PyTorch")
        net = torch.nn.Sequential(torch.nn.Linear(2,1,bias=False)).half()
        with torch.no_grad():
            net[0].weight.fill_(500)
            x = torch.tensor([[100.,100.]],dtype=torch.float16)
            self.assertEqual(s.layers(net,x)["first_bad"]["path"],"0")
            op = s.operator_probe(net,x)["first_nonfinite"]
            self.assertTrue(op["inputs_finite"] and op["exceeds_fp16_range"])
            self.assertFalse(s.layers(net.float(),x.float())["output_nonfinite"])
            self.assertFalse(s.layers(net.bfloat16(),x.bfloat16())["output_nonfinite"])
            self.assertFalse(net[0]._forward_hooks)


if __name__=="__main__":
    unittest.main()

