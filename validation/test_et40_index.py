"""Validate transport and integrity checks on a local pinned index."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock,patch

import nice_et40_snapshot as s


def sha(p):
    raw=p.read_bytes()
    return hashlib.sha1(b"blob %d\0"%len(raw)+raw).hexdigest()


class IndexTests(unittest.TestCase):
    def test_index_only(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            files=["model.safetensors-%05d-of-00002.safetensors"%i for i in (1,2)]
            idx=root/s.INDEX
            idx.write_text(json.dumps({"weight_map":{"block.A_log":files[0],"block.dt_bias":files[1]}}))
            ref="a"*40
            api=Mock()
            api.model_info.return_value=Obj(sha=ref,siblings=[
                Obj(rfilename=name, size=idx.stat().st_size if name==s.INDEX else 3,blob_id=sha(idx))
                for name in files+[s.INDEX,"config.json","tokenizer.json"]])
            dl=Mock(return_value=str(idx))
            hub=Obj(HfApi=lambda:api,hf_hub_download=dl)
            w=Obj(JOB=root,cache=Obj(sha1git=sha))
            with patch.dict(sys.modules,{"huggingface_hub":hub}),patch.object(s,"_roots",return_value=[root]):
                out=s._remote(w,"qwen35_4b","test",ref,True)
                self.assertEqual(out["recurrence"],dict(A_log=1,dt_bias=1))
                self.assertEqual(out["shards"],2)
                dl.assert_called_once_with("test",s.INDEX,revision=ref,cache_dir=str(root/"index-cache"),
                                           token=False,etag_timeout=15)
                idx.write_bytes(idx.read_bytes().replace(b"block",b"wrong"))
                with self.assertRaises(ValueError):
                    s._remote(w,"qwen35_4b","test",ref,True)


if __name__=="__main__":
    unittest.main()
