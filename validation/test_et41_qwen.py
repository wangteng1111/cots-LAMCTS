"""Lightweight Qwen snapshot and strict text-loading tests. No downloads."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as Obj
import sys
import unittest
from unittest.mock import Mock, patch

import nice_et41_qwen as q


def hashfile(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class QwenTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.parts = parts = ["model.safetensors-%05d-of-00002.safetensors"%i for i in [1,2]]
        self.folder = folder = root/q.layout.INDEX_JOB/"index-cache"/"base"/"snapshots"/"rev"
        folder.mkdir(parents=True)
        doc = {"weight_map":{"model.language_model.embed_tokens.weight":parts[0],
                             "mtp.test":parts[0],"model.visual.test":parts[1],
                             "model.language_model.layers.0.linear_attn.A_log":parts[1]}}
        (folder/q.snap.INDEX).write_text(json.dumps(doc))
        for k in ["config.json","tokenizer.json",*parts]:
            (folder/k).write_bytes(b"{}")
        files = {p.name:hashfile(p) for p in folder.iterdir()}
        self.sizes = {p.name:p.stat().st_size for p in folder.iterdir()}
        self.meta = dict(repo="repo",revision="rev",files=files,path=str(folder))
        self.idx = dict(revision="rev",filenames=parts,bytes=sum(self.sizes.values()),
                        tensor_count=4,index_sha256=files[q.snap.INDEX])
        self.prev = dict(checkpoint="repo",text_count=2,visual_count=1,auxiliary_count=1)

    def test_strict_map(self):
        keys, text = q.check_snapshot("qwen35_4b", self.meta,self.idx,self.prev)
        self.assertEqual(len(keys),4)
        self.assertEqual(set(text), {"model.embed_tokens.weight","model.layers.0.linear_attn.A_log"})
        params = set(text)|{"lm_head.weight"}
        q.verify_assignment(params,text,True)
        q.verify_assignment(params,dict(text,**{"lm_head.weight":"lm_head.weight"}),False)
        with self.assertRaises(ValueError):
            q.verify_assignment(params,text,False)
        with self.assertRaises(ValueError):
            q.verify_assignment(params|{"new.layer"},text,True)

    def test_index_and_size_drift(self):
        for idx in [dict(self.idx,bytes=0),dict(self.idx,filenames=self.parts[:1])]:
            with self.assertRaises(ValueError):
                q.check_snapshot("qwen35_4b",self.meta,idx,self.prev)
        p = self.folder/q.snap.INDEX
        p.write_bytes(p.read_bytes().replace(b"mtp",b"tmp"))
        with self.assertRaises(ValueError):
            q.check_snapshot("qwen35_4b",self.meta,self.idx,self.prev)

    def test_size_and_reserve_before_download(self):
        w = Obj(ROOT=self.root,b=Obj(sha=hashfile))
        api,download=Mock(),Mock()
        api.model_info.return_value=Obj(sha="rev",siblings=[
            Obj(rfilename=k,size=size) for k,size in self.sizes.items()])
        hub=Obj(HfApi=Mock(return_value=api),hf_hub_download=download)
        with patch.dict(sys.modules,{"huggingface_hub":hub}), patch.object(
                q.shutil,"disk_usage",return_value=Obj(free=10*q.GIB)):
            for idx,message in [(self.idx,"disk reserve"),(dict(self.idx,bytes=1),"unapproved transfer")]:
                with self.assertRaisesRegex(ValueError,message):
                    q.fetch(w,"qwen35_4b","repo","rev",idx,self.root/"base",[])
        download.assert_not_called()


if __name__ == "__main__":
    unittest.main()
