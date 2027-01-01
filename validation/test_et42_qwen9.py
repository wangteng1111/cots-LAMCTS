"""No network. Small fixtures for the isolated public model continuation."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
import unittest
from unittest.mock import Mock,patch

import nice_et42_qwen9 as r


class Checks(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path=Path(folder.name)/"test.json"
        self.b=SimpleNamespace(emit=Mock(),JOB=Path('fixture'),old=SimpleNamespace(
             check=Mock(),deadline=lambda:time.time()+400))
        p=patch.object(r.shutil,"disk_usage",return_value=SimpleNamespace(free=50*r.q.GIB))
        p.start()
        self.addCleanup(p.stop)

    def test_digests(self):
        self.path.write_bytes(b"x")
        self.assertTrue(r.valid(self.path,1,hashlib.sha1(b"blob 1\0x").hexdigest()))
        self.assertFalse(r.valid(self.path,2,hashlib.sha256(b"x").hexdigest()))
        self.assertTrue(r.valid(self.path,1,hashlib.sha256(b"x").hexdigest()))
        link=self.path.with_name("link")
        link.symlink_to(self.path)
        self.assertFalse(r.valid(link,1,hashlib.sha256(b"x").hexdigest()))

    def test_pinned_origin(self):
        with self.assertRaises(ValueError):
            r.fetch(self.b,"https://example.invalid/test",self.path,4,0,"x")

    def test_resume(self):
        def fixture(cmd,**kw):
            p=Mock()
            dst=Path(cmd[cmd.index("--output")+1])
            if "--continue-at" in cmd:
                self.assertEqual(dst.read_bytes(),b"01")
                dst.write_bytes(b"0123")
                p.returncode=0
                p.communicate.return_value=(b"206",None)
            else:
                dst.write_bytes(b"01")
                p.returncode=28
                p.communicate.return_value=(b"200",None)
            p.__enter__=lambda *args:p
            p.__exit__=lambda *args:None
            return p
        with patch.object(r.subprocess,"Popen",side_effect=fixture),patch.object(r.time,"sleep"):
            r.fetch(self.b,r.ORIGIN+"/test",self.path,4,0,"x")
        self.assertEqual(self.path.read_bytes(),b"0123")

    def test_manifest(self):
        files=["model.safetensors-%05d-of-00004.safetensors"%i for i in range(1,5)]
        idx=json.dumps({"weight_map":dict(enumerate(files))}).encode()
        rows=[dict(rfilename=k,size=2,lfs=dict(size=2,sha256="a"*64)) for k in files]
        rows.extend(dict(rfilename=k,size=1,blobId="0"*40) for k in [r.snap.INDEX,"config.json","tokenizer.json"])
        data=dict(id=r.REPO,sha=r.REV,siblings=rows)
        with patch.object(r,"INDEX",r.audit.digest(idx)),patch.object(r,"TOTAL",11):
            self.assertEqual(len(r.inventory(data,{"filenames":files},idx)),7)
            rows[0]["lfs"]["size"]=8
            with self.assertRaises(ValueError):r.inventory(data,{"filenames":files},idx)
            with self.assertRaises(ValueError):r.inventory(dict(data,sha="other"),{"filenames":files},idx)
