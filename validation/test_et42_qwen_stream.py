import hashlib,io,tempfile,time,unittest
from unittest.mock import patch,Mock
from types import SimpleNamespace as O
from pathlib import Path
import nice_et42_qwen_stream as r

class Transfer(unittest.TestCase):
    def test_reject_redirect(self):
        self.assertEqual(r.domain("https://cas-bridge.xethub.hf.co/blob"),"cas-bridge.xethub.hf.co")
        for url in ("http://huggingface.co","https://hf.co.invalid","https://user@huggingface.co",
                    "https://wronghf.co","https://hf.co:3000"):
            with self.assertRaises(ValueError):r.domain(url)
    def test_boundaries(self):
        r.validate_http(O(status=206,headers={"Content-Range":"bytes 10-11/12","Content-Length":"2"}),10,12)
        for c,h in ((200,{}),(206,{}),(206,{"Content-Range":"bytes 0-11/12"})):
            with self.assertRaises(ValueError):r.validate_http(O(status=c,headers=h),10,12)
    def test_resumed(self):
        p=io.BytesIO(b"012")
        p.status=200;p.headers={}
        q=io.BytesIO(b"345")
        q.status=206;q.headers={"Content-Range":"bytes 3-5/6"}
        op=Mock()
        op.open.side_effect=[p,q]
        b=O(emit=Mock(),JOB=Path("test"),old=O(check=Mock()))
        with patch.object(r,"build_opener",return_value=op),patch.object(time,"sleep"),tempfile.TemporaryDirectory() as tmp:
            dst=Path(tmp)/"fixture"
            r.download(b,"https://huggingface.co/file",dst,6,hashlib.sha256(b"012345").hexdigest(),0,6)
            self.assertEqual(dst.read_bytes(),b"012345")
            self.assertEqual(op.open.call_args.args[0].headers["Range"],"bytes=3-")
    def test_cross_job_prefix(self):
        raw=b"abc001"
        expected=hashlib.sha256(raw).hexdigest()
        x=io.BytesIO(raw[3:])
        x.status=206
        x.headers={"Content-Range":"bytes 3-5/6"}
        op=Mock()
        op.open.return_value=x
        b=O(emit=Mock(),JOB=Path("test"),old=O(check=Mock()))
        with patch.object(r,"build_opener",return_value=op),tempfile.TemporaryDirectory() as tmp:
            dst=Path(tmp)/"fixture"
            prior=Path(tmp)/"old"
            prior.write_bytes(raw[:3])
            r.download(b,"https://huggingface.co/file",dst,len(raw),expected,0,6,prior)
            self.assertEqual(dst.read_bytes(),raw)
            self.assertEqual(op.open.call_args.args[0].headers["Range"],"bytes=3-")
            self.assertEqual(prior.read_bytes(),raw[:3])
    def test_prefix_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            data=root/"part"
            data.write_bytes(b"xyz")
            (root/"link").symlink_to(data)
            for old,size in [(data,2),(root/"link",3),(data,3)]:
                with self.assertRaises(ValueError):r.import_prefix(old,root/"new",size,"0"*64)
            self.assertFalse((root/"new").exists())
    def test_stall_limit(self):
        b=O(emit=Mock(),JOB=Path("test"),old=O(check=Mock()))
        op=Mock()
        op.open.side_effect=ConnectionResetError()
        with patch.object(r,"build_opener",return_value=op),patch.object(time,"sleep"),tempfile.TemporaryDirectory() as tmp:
            dst=Path(tmp)/"new"
            with self.assertRaises(TimeoutError):
                r.download(b,"https://huggingface.co/file",dst,6,"h",0,6)
            self.assertEqual(op.open.call_count,6)
            self.assertFalse(dst.exists())
    def test_resume_after_progress(self):
        b=O(emit=Mock(),JOB=Path("test"),old=O(check=Mock()))
        buf=b"1"*(8<<20)
        x=io.BytesIO(buf);x.status=200;x.headers={}
        y=io.BytesIO(b"0");y.status=206;y.headers={"Content-Range":"bytes 8388608-8388608/8388609"}
        op=Mock()
        op.open.side_effect=[ConnectionResetError()]*4+[x]+[ConnectionResetError()]*4+[y]
        with patch.object(r,"build_opener",return_value=op),patch.object(time,"sleep"),tempfile.TemporaryDirectory() as tmp:
            dst=Path(tmp)/"new"
            r.download(b,"https://huggingface.co/file",dst,len(buf)+1,hashlib.sha256(buf+b"0").hexdigest(),0,8388609)
            self.assertEqual(op.open.call_count,10)
            self.assertEqual(dst.read_bytes(),buf+b"0")
