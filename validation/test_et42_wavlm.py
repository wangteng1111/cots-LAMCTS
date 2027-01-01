import json
import tempfile
import unittest
from pathlib import Path

import nice_et42_wavlm as w


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class Blocks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = dict(revision='v', subset=1-295/1694, **{k:k for k in w.old.META})
        self.pilot = self.root/(w.PREFIX+'pilot-r1')
        self.fill = self.root/(w.PREFIX+'fill-r1')
        self.block = next(iter(w.PILOT))

    def generate(self, name, job):
        a, i = w.ALL[name]
        rows = []
        for k in range(i*100, (i+1)*100):
            rows.append(dict(experiment='B1.2', model='wavlm', job_id=job.name,
                             sigma_pct=a, sigma_weight=a/100, sigma_bias=a/100, floor_pct_lsb=10,
                             floor_distribution='uniform', reference_bits=10, checkpoint_revision='v',
                             trial_id=k, seed_weight=w.release.seed('wavlm',a,k,'w'),
                             seed_bias=w.release.seed('wavlm',a,k,'b'), seconds=.7,
                             status='ok', word_errors=1694,reference_words=1694,wer=1.,score=0.,
                             baseline_score=self.base['subset'], retention=0., **{k:k for k in w.old.META}))
        return rows

    def receipt(self, job, mode, name, passed):
        req = dict(job_id=job.name, entrypoint=w.ENTRY, code_commit='c', args=[w.SCRIPT,mode])
        tok = w.audit.digest(json.dumps(req,sort_keys=True).encode())
        put(job/'worker-request.json',dict(req,request_sha256=tok))
        put(job/'worker-exit.json',dict(job_id=job.name,code_commit='c',returncode=int(not passed),
                                       stopped=False,timed_out=not passed))
        art = job/'artifacts'
        art.mkdir()
        p = art/('wavlm_candidate_'+name)
        p.write_text(''.join(json.dumps(r)+'\n' for r in self.generate(name,job)))
        dst = job/'candidate-store/models/wavlm'/name
        dst.parent.mkdir(parents=True)
        dst.write_bytes(p.read_bytes())
        blocks = {name:w.validate(p,name,self.base,job.name)}
        lineage = dict(job_id=job.name,request_sha256=tok,source_sha256=w.PIN)
        put(art/'wavlm_blocks.json', dict(**lineage,blocks=blocks))
        if passed:
            put(art/'wavlm_report.json',dict(**lineage,phase=mode,code_commit='c',formal_rows_added=0,
                passed=True,stage=dict(state='verified',blocks=blocks,restored=True,rows=100),
                accepted_blocks=blocks,digest=w.canonical(blocks),new_candidate_rows=100))
        return p

    def test_plan(self):
        self.assertEqual([len(s) for s in (w.ZERO,w.PILOT,w.PLAN['fill'])],[5,1,44])
        self.assertEqual(w.ZERO|w.PILOT|w.PLAN['fill'],set(w.ALL))
        self.assertEqual(w.ALL[self.block],(10,1))
        keys=set()
        for n in sorted(w.PILOT|w.PLAN['fill']):
            for row in self.generate(n,self.fill):
                a,k=row['sigma_pct'],row['trial_id']
                w.check(row,self.base,self.fill.name,a,k)
                keys.add((a,k))
        self.assertEqual(keys,{(a,k) for a in w.old.LEVELS for k in range(100,1000)})

    def test_score_and_seed_drift(self):
        row=self.generate(self.block,self.pilot)[0]
        for k in ('word_errors','job_id','trial_id','retention','model_state_sha256','seed_weight','seed_bias'):
            self.assertRaises(ValueError,w.check,{**row,k:-1},self.base,self.pilot.name,10,100)
        self.assertRaises(ValueError,w.check,row,self.base,self.pilot.name,10,0)
        for k in (999,1000):
            self.assertRaises(ValueError,w.check,row,self.base,self.pilot.name,10,k)

    def test_pilot_gate(self):
        self.assertRaises(ValueError,w.previous,self.fill,'fill',1,'c',self.base)
        self.receipt(self.pilot,'pilot',self.block,False)
        self.assertRaises(ValueError,w.previous,self.fill,'fill',1,'c',self.base)

    def test_resume(self):
        self.receipt(self.pilot,'pilot',self.block,True)
        self.assertEqual(set(w.previous(self.fill,'fill',1,'c',self.base)),w.PILOT)
        p=self.receipt(self.fill,'fill','s010_b02.jsonl',False)
        retry=self.root/(w.PREFIX+'fill-r2')
        before=(w.previous(retry,'fill',2,'c',self.base))
        self.assertEqual(len(w.PLAN['fill']-before.keys()),43)
        self.assertEqual(before['s010_b02.jsonl']['finite_zeros'],100)
        self.assertRaises(ValueError,w.previous,retry,'fill',2,'other',self.base)
        p.write_text(p.read_text().splitlines()[0]+'\n')
        self.assertRaises(ValueError,w.previous,retry,'fill',2,'c',self.base)

    def test_reject_overlap(self):
        self.receipt(self.pilot,'pilot',self.block,True)
        self.receipt(self.fill,'fill',self.block,False)
        self.assertRaises(ValueError,w.previous,self.root/(w.PREFIX+'fill-r2'),'fill',2,'c',self.base)
        self.assertRaises(ValueError,w.merge,{self.block:1},{self.block:2},w.PILOT)

    def test_foreign_candidate(self):
        self.receipt(self.pilot,'pilot',self.block,True)
        put(self.root/'other/artifacts/wavlm_candidate_s030_b01.jsonl',{})
        self.assertRaises(ValueError,w.previous,self.fill,'fill',1,'c',self.base)

    def test_no_second_pilot(self):
        self.receipt(self.pilot,'pilot',self.block,True)
        self.assertRaises(ValueError,w.previous,self.root/(w.PREFIX+'pilot-r2'),'pilot',2,'c',self.base)
