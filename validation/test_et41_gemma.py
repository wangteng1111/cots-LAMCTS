"""Window-pairing and residual hook regression checks."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from nice_et41_gemma import CASES, compare, residual


class Diagnostics(unittest.TestCase):
    def setUp(self):
        self.ref = [dict(offset=i*512, scored=511 if i<15 else 339,
                         digest=str(i), nll=1000.) for i in range(16)]
        self.rows = [dict(r) for r in self.ref]

    def test_exact_reference(self):
        self.assertEqual(sum(r["scored"] for r in self.rows), 8004)
        self.assertEqual(compare(self.rows,self.ref)["relative_ppl_delta"],0)

    def test_failure_is_not_an_average(self):
        self.rows[5]["nll"] = None
        result = compare(self.rows,self.ref)
        self.assertEqual(result, dict(finite_windows=15, failed_offsets=[2560]))

    def test_pairing(self):
        with self.assertRaises(ValueError):
            compare(self.rows[:-1],self.ref)
        self.rows[0]["digest"] = "changed"
        with self.assertRaises(ValueError):
            compare(self.rows,self.ref)

    def test_cleanup(self):
        for case in CASES:
            mods = []
            def module():
                m = Mock()
                mods.append(m)
                return m
            body = SimpleNamespace(layers=[SimpleNamespace(input_layernorm=module(),
                    pre_feedforward_layernorm=module(), post_attention_layernorm=module(),
                    post_feedforward_layernorm=module()) for _ in range(19)], norm=module())
            with self.assertRaises(RuntimeError):
                with residual(SimpleNamespace(model=body),case,None):
                    raise RuntimeError("simulated interruption")
            for m in mods:
                if m.register_forward_hook.called:
                    m.register_forward_hook.return_value.remove.assert_called_once_with()

    def test_actual_half_add(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch required on workstation")
        identity = torch.nn.Identity
        layers = [SimpleNamespace(post_feedforward_layernorm=identity()) for _ in range(16)]
        net = SimpleNamespace(model=SimpleNamespace(layers=layers,norm=identity()))
        branch = layers[15].post_feedforward_layernorm
        a = torch.tensor([63328.],dtype=torch.float16)
        b = torch.tensor([3084.],dtype=torch.float16)
        with residual(net,"ffn15",torch) as counts:
            x = a + branch(b)
            self.assertEqual(x.dtype,torch.float32)
            self.assertEqual(x.item(),66412.)
            self.assertEqual(net.model.norm(x/2).dtype,torch.float16)
            self.assertEqual(counts,dict(wide=1,readout=1))
        self.assertTrue(torch.isinf(a+branch(b)).item())


if __name__=="__main__":
    unittest.main()
