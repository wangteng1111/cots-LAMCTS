"""Offline R2 handoff tests, with tiny synthetic files only."""
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import nice_et42_vmamba as v


class StaticTests(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        root=Path(d.name).resolve()
        self.p=root/"et-vm-incoming.ABCdef12"
        self.p.mkdir()
        for name in v.NAMES:
            (self.p/name).write_bytes(b"abcd")
        for obj,name,val in ((v,"BASE",root),(v,"HANDOFF",v.audit.digest(self.p.name.encode())),
                             (v,"SHA",v.audit.digest(b"abcd")),(v.vm,"SIZE",4)):
            ctx=patch.object(obj,name,val)
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_ok(self):
        info={}
        self.assertEqual(v.incoming(info),b"abcd")
        self.assertEqual(len(info["copies"]),2)

    def test_file_and_directory_links(self):
        a,b=(self.p/n for n in v.NAMES)
        b.unlink()
        b.symlink_to(a)
        with self.assertRaises(OSError):
            v.incoming({})
        q=self.p.with_name("other")
        self.p.rename(q)
        self.p.symlink_to(q)
        with self.assertRaises(ValueError):
            v.incoming({})

    def test_hardlink(self):
        a,b=(self.p/n for n in v.NAMES)
        b.unlink()
        b.hardlink_to(a)
        with self.assertRaises(ValueError):
            v.incoming({})

    def test_inconsistent_copy(self):
        (self.p/v.NAMES[1]).write_bytes(b"abce")
        with self.assertRaisesRegex(ValueError,"digest"):
            v.incoming({})

    def test_different_directory(self):
        with patch.object(v,"HANDOFF","0"*64), self.assertRaises(ValueError):
            v.incoming({})

    def test_layout_gate(self):
        shapes=v.vm.expected_shapes()
        fields=("A_logs","Ds","x_proj_weight","dt_projs_weight","dt_projs_bias")
        rec={k:sum(n.endswith(".op."+k) for n in shapes) for k in fields}
        layout=dict(tensors=len(shapes),parameters=sum(map(math.prod,shapes.values())),
                    missing=[],unexpected=[],mismatch={},all_finite=True,recurrence=rec,
                    head_weight=shapes["classifier.head.weight"],head_bias=shapes["classifier.head.bias"])
        info={"layout":layout,"classifier.head.weight":{"stdev":1},"classifier.head.bias":{"stdev":1}}
        with patch.object(v.vm,"inspect_zip") as check:
            v.validate(info)
            self.assertTrue(info["layout_verified"])
            self.assertEqual(check.call_args.args[0].read(),b"abcd")
            rec["A_logs"]-=1
            with self.assertRaises(ValueError):
                v.validate(info)


if __name__=="__main__":
    unittest.main()
