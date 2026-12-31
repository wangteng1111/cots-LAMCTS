import json
import tempfile
import unittest
from pathlib import Path
import nice_et41_wavlm as score
import nice_et40_release as rel


class Validate(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p=Path(self.tmp.name)
        self.base=dict(model='wavlm',protocol='B1.2',spec_hash=rel.SPEC,mask=['a'],mask_sha256=score.canonical(['a']),
                       model_state_sha256='b',manifest_sha256='c',revision='v',subset=1-295/1694,
                       full=1-295/1694,precision=rel.PRECISION)
        (self.p/'baseline.json').write_text(json.dumps(self.base))
        self.refs={}
        for a in score.LEVELS:
            with (self.p/f's{a:03}_b00.jsonl').open('w') as f:
                for k in range(100):
                    row=dict(experiment='B1.2',job_id='new',model='wavlm',trial_id=k,sigma_pct=a,seconds=.4,
                             mask_sha256=self.base['mask_sha256'],model_state_sha256='b',manifest_sha256='c',
                             seed_weight=rel.seed('wavlm',a,k,'w'),seed_bias=rel.seed('wavlm',a,k,'b'),
                             sigma_weight=a/100,sigma_bias=a/100,reference_bits=10,floor_pct_lsb=10,
                             floor_distribution='uniform',checkpoint_revision='v',baseline_score=self.base['subset'],
                             status='ok',score=0.,wer=1.,word_errors=1694,reference_words=1694,retention=0.)
                    if k<10:
                        self.refs[a,k]=row
                    if k==99:
                        row.update(status='numeric_failure',reason='nonfinite')
                    f.write(json.dumps(row)+'\n')

    def runcheck(self):
        return score.verify(self.p,'new',self.base,self.refs)

    def test_valid(self):
        doc=self.runcheck()
        self.assertEqual(doc["numeric_failures"],5)
        self.assertEqual(doc["pilot_matches"],50)

    def test_duplicates_and_missing(self):
        p=self.p/'s010_b00.jsonl'
        rows=p.read_text().splitlines()
        p.write_text('\n'.join(rows[1:]+[rows[-1]]))
        self.assertRaises(ValueError,self.runcheck)
        p.unlink()
        self.assertRaises(ValueError,self.runcheck)

    def test_pilot_drift(self):
        self.refs[10,0]['word_errors']=123
        self.assertRaises(ValueError,self.runcheck)

    def test_seed_drift(self):
        row=self.refs[10,1]
        for f in ('seed_bias','model_state_sha256','seed_weight','word_errors','job_id','retention','baseline_score'):
            self.assertRaises(ValueError,score.check,{**row,f:777},self.base,'new',10,1,row)
