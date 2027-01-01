"""Reference operator tests, including odd scan lengths and four image directions."""
import importlib.util
import math
from pathlib import Path
import unittest

import numpy as np
import nice_et42_vmforward as f


class ScanTests(unittest.TestCase):
    def test_serial_agreement(self):
        rng = np.random.default_rng(120304)
        for n in (1,2,3,4,5,6,49,196,784,3136):
            a = rng.uniform(size=(2,4,3,n))
            b = rng.normal(size=a.shape)
            with self.subTest(n=n):
                np.testing.assert_allclose(f.tree(a,b),f.serial(a,b),rtol=1e-12,atol=1e-12)

    def test_affine_reduction(self):
        a = np.array([1.,2.,3.,4.,5.,6.,7.])
        b = np.ones_like(a)
        np.testing.assert_array_equal(f.tree(a,b),[1.,3.,10.,41.,206.,1237.,8660.])
        np.testing.assert_array_equal(b,np.ones_like(a))
        np.testing.assert_array_equal(f.tree(np.zeros_like(a),a),a)

    def test_long_memory(self):
        rng = np.random.default_rng(7)
        b = rng.normal(size=(2,4,8,3136)).astype(np.float32)
        a = np.exp(-rng.uniform(0,.001,size=b.shape)).astype(np.float32)
        np.testing.assert_allclose(f.tree(a,b),f.serial(a.astype(float),b.astype(float)),
                                   rtol=1e-4,atol=1e-3)

    def test_reject_path(self):
        for name in ("r0","../r1","r1/","q1"):
            with self.assertRaises(ValueError):
                f.receipt(Path("/"),name)

    def test_head_and_width(self):
        shapes = f.vm.expected_shapes()
        self.assertEqual(len(shapes),276)
        self.assertEqual(sum(map(math.prod,shapes.values())),30249064)
        for level,n in enumerate(f.vm.DEPTHS):
            d=96*(2**level)
            for j in range(n):
                p=f"layers.{level}.blocks.{j}.op."
                self.assertEqual(shapes[p+"x_proj_weight"],(4,d//16+2,d))
                self.assertEqual(shapes[p+"dt_projs_weight"],(4,d,d//16))
                self.assertEqual(shapes[p+"A_logs"],(4*d,1))
        self.assertEqual(shapes["classifier.head.weight"],(1000,768))

    @unittest.skipUnless(importlib.util.find_spec("torch"),"requires torch")
    def test_cross_merge(self):
        import torch
        image=torch.arange(2*3*7*9).reshape(2,3,7,9)
        y=f.cross(image)
        self.assertEqual(tuple(y.shape),(2,4,3,63))
        self.assertEqual(y[0,1,0,1].item(),9)
        self.assertTrue(torch.equal(f.merge(y,7,9),4*image))

    @unittest.skipUnless(importlib.util.find_spec("torch"),"requires torch")
    def test_meta_dimensions(self):
        import torch
        w={k:torch.empty(d,device="meta") for k,d in f.vm.expected_shapes().items()}
        x=torch.empty((2,3,224,224),device="meta")
        out=f.forward(x,w,lambda a,b:b)
        self.assertEqual(tuple(out.shape),(2,1000))


if __name__=="__main__":
    unittest.main()
