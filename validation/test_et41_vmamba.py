"""Offline fixtures for static VMamba inspection. Never invoke a pickle loader."""
import math
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
import nice_et41_vmamba as v


def text(value):
    return b"X"+struct.pack("<I",len(value))+value.encode()


def number(n):
    return b"J"+struct.pack("<i",n)


def dims(values):
    items = b"".join(map(number,values))
    return b"("+items+b"t" if len(values)>3 else items+bytes([132+len(values)])


def descriptor(key,sid,shape):
    # Literal torch metadata, never executed. The second record uses memo IDs.
    start = b"ctorch._utils\n_rebuild_tensor_v2\nq\x00" if not sid else b"h\x00"
    kind = b"ctorch\nFloatStorage\nq\x01" if not sid else b"h\x01"
    strides = [math.prod(shape[j+1:]) for j in range(len(shape))]
    return (text(key)+start+b"(("+text("storage")+kind+text(str(sid))+text("cpu")
            +number(math.prod(shape))+b"tQK\x00"+dims(shape)+dims(strides)+b"\x89)tR")


class PreflightTests(unittest.TestCase):
    def test_shapes(self):
        mapping = v.expected_shapes()
        self.assertEqual(sum(map(math.prod,mapping.values())),30249064)
        self.assertEqual(mapping["classifier.head.weight"],(1000,768))
        self.assertEqual(mapping["layers.2.blocks.7.op.dt_projs_weight"],(4,384,24))
        self.assertEqual(mapping["layers.3.blocks.1.op.A_logs"],(3072,1))
        raw = b"\x80\x02"+b"".join(descriptor(k,i,d) for i,(k,d) in enumerate(mapping.items()))+b"."
        self.assertEqual({k:row[0] for k,row in v.scan(raw).items()},mapping)

    def test_reject_unknown_and_duplicates(self):
        tensor = descriptor("classifier.head.bias",0,(3,))
        for raw in [tensor.replace(b"FloatStorage",b"WrongStorage"),tensor+descriptor(
                "classifier.head.bias",1,(3,)),tensor.replace(b"tQK\x00",b"tQK\x02")]:
            with self.assertRaises(ValueError):
                v.scan(b"\x80\x02"+raw+b".")

    def test_small_archive(self):
        spec = {"classifier.head.weight":(2,2),"classifier.head.bias":(2,)}
        with tempfile.TemporaryDirectory() as tmp, patch.object(v,"expected_shapes",return_value=spec):
            name=Path(tmp)/"fixture"
            for bad in (False,True):
                with zipfile.ZipFile(name,"w") as z:
                    z.writestr("test/data.pkl",b"\x80\x02"+b"".join(
                        descriptor(k,i,d) for i,(k,d) in enumerate(spec.items()))+b".")
                    z.writestr("test/data/0",struct.pack("<4f",1,2,3,4))
                    z.writestr("test/data/1",struct.pack("<2f",-1,float("inf") if bad else 1))
                if bad:
                    with self.assertRaisesRegex(ValueError,"nonfinite"):
                        v.inspect_zip(name,{})
                else:
                    info={}
                    v.inspect_zip(name,info)
                    self.assertTrue(info["layout"]["all_finite"])

    def test_source(self):
        asset = dict(id=170189363,name=v.ASSET,state="uploaded",size=v.SIZE,url=v.API,
                     browser_download_url=v.URL,uploader=dict(id=45236610),updated_at="2024-05-26T15:23:35Z")
        doc = dict(id=146881449,tag_name="#v2cls",draft=False,author=dict(id=45236610),
                   assets=[asset],published_at="2024-03-16T08:47:17Z")
        self.assertIsNone(v.check_release(doc)["upstream_digest"])
        asset["id"] = 1
        with self.assertRaisesRegex(ValueError,"drift"):
            v.check_release(doc)
        for url in ("http://github.com/", "https://github.com.example.org/"):
            with self.assertRaises(ValueError):
                v.check_url(url)


if __name__=="__main__":
    unittest.main()
