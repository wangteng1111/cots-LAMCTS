"""Run without CUDA, the original workstation environment or the formal store."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import nice_et40_pilot as p
import nice_et40_audit as a


def seed(n,s,k,t):
    return int(a.canonical(["B-v1.2-20261203",n,s,k,t])[:15],16)


class HandoffTests(unittest.TestCase):
    def test_history_mutations(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root)
            pins=[]
            for i in range(33,41):
                d=root/("job"+str(i))
                (d/"artifacts").mkdir(parents=True)
                q={"job_id":d.name,"code_commit":"a"*40}
                e=dict(q,returncode=int(i>35),stopped=False,timed_out=False)
                q["request_sha256"]=a.digest(json.dumps(q,sort_keys=True).encode())
                r=dict(audit="partial" if i>35 else "verified", outstanding=list(range(14)),
                       ledger_verified=True, anchor="job34",formal_rows_added=0,new_candidate_rows=0,
                       remaining_base_rows=171883,candidate_rows=370000,architecture_rows=5000)
                pins.append(dict(q,returncode=e["returncode"],completion_digest=a.canonical(r)))
                for path,obj in [("worker-request.json",q),("worker-exit.json",e),("artifacts/shard_completion.json",r)]:
                    (d/path).write_text(json.dumps(obj))
            with patch.dict(a.PINS,history=pins):
                self.assertEqual(len(a.history(root)[0]),8)
                for path,key,value in [("worker-request.json","request_sha256","invalid"),
                        ("worker-exit.json","timed_out",True),("worker-exit.json","stopped",True),
                        ("worker-exit.json","returncode",0),("worker-exit.json","job_id","job99"),
                        ("artifacts/shard_completion.json","candidate_rows",370001)]:
                    f=d/path
                    old=f.read_bytes()
                    f.write_text(json.dumps(dict(json.loads(old),**{key:value})))
                    with self.assertRaises(ValueError):
                        a.history(root)
                    f.write_bytes(old)

    def test_isolated_selection(self):
        doc={"stages":{"wavlm":{"state":"prepared","snapshot_sha256":"a"*64},
                       "sam2":{"state":"network_pending"}}}
        prior={"outstanding":["wavlm","sam2"],"ledger":{"mamba2":{}}}
        self.assertEqual(p.target_list(["wavlm"],doc,prior),["wavlm"])
        for names in [[],["wavlm","wavlm"],["sam2"],["mamba2"]]:
            with self.assertRaises(ValueError):
                p.target_list(names,doc,prior)

    def test_sam2_identity(self):
        snap=dict(repo="facebook/sam2.1-hiera-small",revision="ee5bba1d82bb8749febdf90f45e84b687142ba03",
                  files={"config.json":"97ff9f65b76d107acda4247885f0a5555d0048850ae3c5f97183df289aaecde9"})
        p.check_sam2(snap)
        for key,val in [("repo","other"),("revision","main"),("files",{})]:
            with self.assertRaises(ValueError):
                p.check_sam2(dict(snap,**{key:val}))

    def test_wer(self):
        base=dict.fromkeys(p.FIELDS,"test")
        base.update(model="wavlm",baseline_score=.5)
        row=dict(**base,scope="diagnostic",protocol="B1.2",sigma_pct=10,trial_id=0,
                 seed_weight=seed("wavlm",10,0,"w"),seed_bias=seed("wavlm",10,0,"b"),
                 status="ok",score=0.,retention=0.,word_errors=1695,reference_words=1694,wer=1695/1694)
        p.verify([row],base,seed)
        for key,val in [("word_errors",0),("wer",0),("reference_words",1)]:
            with self.assertRaises(ValueError):
                p.verify([dict(row,**{key:val})],base,seed)

    def test_single_standalone_token(self):
        from types import SimpleNamespace
        key="no_memory_embedding"
        token=SimpleNamespace(shape=(1,1,256))
        model=SimpleNamespace(named_parameters=lambda **kw:[(key,token)])
        def masks(net):
            return ([("other",None)]*302,{id(token):[key]},
                    [dict(name=key,numel=256,reason="unmapped")],[key])
        info={}
        r=p.classify_sam2_embedding(model,masks,info)
        self.assertTrue(info["protocol_review_required"])
        self.assertFalse(r[-1])
        token.shape=(256,1)
        with self.assertRaises(ValueError):
            p.classify_sam2_embedding(model,masks,{})
        token.shape=(1,1,256)
        def extra(net):
            entries,aliases,excluded,unknown=masks(net)
            return entries,aliases,excluded,unknown+["other"]
        with self.assertRaises(ValueError):
            p.classify_sam2_embedding(model,extra,{})

    def test_rows(self):
        base=dict.fromkeys(p.FIELDS,"test")
        base.update(model="toy",baseline_score=.5)
        rows=[dict(**base,scope="diagnostic",protocol="B1.2",sigma_pct=s,trial_id=k,
                   seed_weight=seed("toy",s,k,"w"),seed_bias=seed("toy",s,k,"b"),
                   status="ok",score=.4,retention=.8) for s,k in p.KEYS]
        rows[-1].update(status="numeric_failure",score=0.,retention=0.)
        p.verify(rows,base,seed)
        for k,v in [("trial_id",8),("sigma_pct",10),("seed_bias",0),("seed_weight",0),
                    ("job_id","bad"),("mask_sha256","bad"),("score",.3),("retention",1.),("scope","formal")]:
            changed=copy.deepcopy(rows)
            changed[-1][k]=v
            with self.assertRaises(ValueError):
                p.verify(changed,base,seed)
        with self.assertRaises(ValueError):
            p.verify(rows+[rows[-1]],base,seed)


if __name__=="__main__":
    unittest.main()
