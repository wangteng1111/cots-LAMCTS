"""Offline checks. No network, GPUs, or workstation directories required."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

class Campaign(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        path=self.root/"init"
        path.mkdir()
        env=patch.dict(os.environ,{"COTS_JOB_DIR":str(path),"COTS_JOB_ARTIFACT_DIR":str(path/"artifacts")})
        env.start()
        self.addCleanup(env.stop)
        self.s=s=importlib.import_module("nice_plan_b_v12_shards36_40")
        self.b=s.b
        for k,v in dict(ROOT=self.root,PY=Path(sys.executable),CODE="d"*40).items():
            setting=patch.object(s,k,v)
            setting.start()
            self.addCleanup(setting.stop)
        for i in range(33,41):
            p=self.root/s.jid(i)
            (p/"artifacts").mkdir(parents=True)
            code=s.ANCHOR if i<35 else s.PRIOR if i==35 else s.CODE
            req=s.request(i,code)
            if i<36:
                req["args"]=["validation/"+("nice_plan_b_v12_precision_shard35.py" if i==35
                              else "nice_plan_b_v12_repair_shards30_31.py")]
            req["request_sha256"]=hashlib.sha256(json.dumps(req,sort_keys=True).encode()).hexdigest()
            self.b.atom(p/"worker-request.json",req)
            if i<=35:
                self.exit(i,code,0)
                self.b.atom(p/"artifacts/shard_completion.json",dict(job_id=p.name,code_commit=code,
                    audit="verified",candidate_rows=355000 if i==33 else 370000,formal_rows=293117,
                    formal_extension_rows=15000,source=s.jid(33),phase="complete",formal_rows_added=0))
        self.b.atom(self.root/s.jid(34)/"artifacts/shard34_validation_status.json",
                    dict(candidate_rows=370000,candidate_base_complete=40,candidate_levels={}))
        self.select(36)

    def exit(self,i,code,rc):
        p=self.root/self.s.jid(i)
        self.b.atom(p/"worker-exit.json",dict(returncode=rc,code_commit=code,job_id=p.name,
                                              stopped=False,timed_out=False))

    def select(self,i):
        s=self.s
        s.JOB=self.root/s.jid(i)
        s.ART=s.JOB/"artifacts"
        os.environ["COTS_JOB_ID"]=s.JOB.name

    def test_gate(self):
        s=self.s
        self.assertEqual(s.gate(36),{})
        f=self.root/s.jid(35)/"worker-exit.json"
        doc=self.b.read(f)
        for k,v in [("stopped",True),("timed_out",True),("code_commit","a"*40),("returncode",-9)]:
            self.b.atom(f,dict(doc,**{k:v}))
            with self.assertRaises(ValueError):
                s.gate(36)
        f.unlink()
        with self.assertRaises(FileNotFoundError):
            s.gate(36)

    def test_changed_request(self):
        p=self.s.JOB/"worker-request.json"
        self.b.atom(p,dict(self.b.read(p),args=["alternate.py"]))
        with self.assertRaises(ValueError):
            self.s.gate(36)

    def test_isolated(self):
        s=self.s
        self.assertEqual(len(set(s.ALL)),15)
        self.assertTrue(set(s.ISOLATED).isdisjoint(s.GROUPS[37]+s.GROUPS[39]+s.GROUPS[40]))
        self.assertEqual(len(set(s.jid(i) for i in range(36,41))),5)
        self.assertEqual(sorted(s.jid(i) for i in range(36,41)),[s.jid(i) for i in range(36,41)])

    def write_row(self,n):
        s,b=self.s,self.b
        p=s.directory(n)
        p.mkdir(parents=True)
        base=dict(model=n,revision="pin",spec_hash=b.digest(b.SPEC),subset=1,mask=[1],mask_sha256=b.digest([1]),
                  model_state_sha256="state",manifest_sha256="samples",protocol=s.protocol(n))
        b.atom(p/"baseline.json",base)
        row=dict(base,checkpoint_revision="pin",experiment=s.protocol(n),sigma_pct=10,trial_id=0,seed_weight=b.seed(n,10,0,"w"),
                 seed_bias=b.seed(n,10,0,"b"),score=0,status="numeric_failure",retention=0,baseline_score=1,
                 job_id=s.JOB.name,sigma_weight=.1,sigma_bias=.1,floor_pct_lsb=10,
                 floor_distribution="uniform",reference_bits=10)
        f=p/"s010_b00.jsonl"
        f.write_text(json.dumps(row)+"\n")
        return p,f,row

    def test_duplicate_seed_protocol(self):
        self.select(37)
        p,f,r=self.write_row("llama32_1b")
        self.assertEqual(self.s.validate(r["model"],p)["numeric_failures"],1)
        f.write_text(f.read_text()*2)
        with self.assertRaises(ValueError):
            self.s.validate(r["model"],p)
        for k,v in [("seed_bias",1),("trial_id",-1),("experiment","other"),("mask_sha256","bad")]:
            f.write_text(json.dumps(dict(r,**{k:v})))
            with self.assertRaises(ValueError):
                self.s.validate(r["model"],p)

    def test_carry(self):
        s=self.s
        self.select(38)
        ledger={}
        for n in ("llama32_1b","mamba2"):
            p,f,r=self.write_row(n)
            ledger[n]=s.validate(n,p)
        self.select(39)
        self.assertEqual(s.inherit(39,dict(ledger=ledger,candidate_rows=370001)),ledger)
        self.assertEqual(s.validate(n,s.directory(n)),ledger[n])

    def test_five_partial_jobs(self):
        s=self.s
        seen=[]
        class Child:
            def __init__(self,cmd,**kwargs):
                stage,n,g,i=cmd[-4:]
                seen.append((int(i),n,stage))
                s.b.atom(s.ART/f"{n}_{stage}_result.json",dict(state="access_denied" if stage=="prepare"
                         else "diagnosed"))
                self.rc=int(stage=="prepare")
            def poll(self):
                return self.rc
        with patch.object(s.subprocess,"Popen",Child),patch.object(s.time,"sleep",return_value=None):
            for i in range(36,41):
                self.select(i)
                rc=s.schedule(i,str(self.root),s.gate(i))
                self.assertEqual(rc,1)
                self.exit(i,s.CODE,rc)
                doc=self.b.read(s.ART/"shard_completion.json")
                self.assertEqual(doc["candidate_rows"],370000)
                self.assertEqual(doc["formal_rows_added"],0)
        self.assertEqual(len([x for x in seen if x[2]=="diagnose"]),6)
        self.assertFalse(any(x[2]=="compute" for x in seen))

    def test_blocked_preparation_does_not_starve_other_gpu(self):
        s=self.s
        self.select(37)
        seen=[]
        class Child:
            def __init__(self,cmd,**kwargs):
                stage,n,g,i=cmd[-4:]
                seen.append((stage,n,int(g)))
                ready=stage=="prepare" and n in ("llama32_3b","gemma2_2b")
                s.b.atom(s.ART/f"{n}_{stage}_result.json",dict(state="prepared" if ready else "blocked"))
                self.rc=int(not ready)
                self.ticks=0
            def poll(self):
                self.ticks+=1
                return None if self.ticks<4 and self.rc else self.rc
        with patch.object(s.subprocess,"Popen",Child),patch.object(s.time,"sleep",return_value=None):
            self.assertEqual(s.schedule(37,str(self.root),{}),1)
        self.assertEqual([(n,g) for stage,n,g in seen if stage=="compute"],
                         [("llama32_3b",0),("gemma2_2b",1)])

    def test_replay_set(self):
        import nice_et36_diagnostics as d
        self.assertEqual(sum(len(ids) for a in d.FAILED.values() for ids in a.values()),11)

if __name__=="__main__":
    unittest.main()

