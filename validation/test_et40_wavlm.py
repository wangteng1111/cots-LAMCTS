"""Local tests. No checkpoint, network or data directory needed."""
from types import SimpleNamespace
import unittest
from nice_et40_wavlm import POSITION, _lengths, _materialize

try:
    import torch
except ImportError:
    torch = None


class TimeReduction(unittest.TestCase):
    def test_head_before_backbone(self):
        net = SimpleNamespace(_get_feat_extract_output_lengths=lambda n: 11,
                              wavlm=SimpleNamespace(_get_feat_extract_output_lengths=lambda n: 15))
        self.assertEqual(_lengths(net, 100), 11)
        del net._get_feat_extract_output_lengths
        self.assertEqual(_lengths(net, 100), 15)

    def test_kernel_stride_and_unknown_adapter(self):
        cfg = SimpleNamespace(conv_kernel=[10, 3], conv_stride=[5, 2])
        net = SimpleNamespace(wavlm=object(), config=cfg)
        self.assertEqual(_lengths(net, 16000), 1599)
        cfg.add_adapter = True
        with self.assertRaises(ValueError):
            _lengths(net, 16000)


@unittest.skipIf(torch is None, "requires PyTorch")
class WeightNorm(unittest.TestCase):
    def make(self, transform):
        net = node = torch.nn.Module()
        path = POSITION.split(".")
        for name in path[:-1]:
            child = torch.nn.Module()
            setattr(node, name, child)
            node = child
        setattr(node, path[-1], transform(torch.nn.Conv1d(8, 8, 4, groups=2)))
        return net.eval()

    def test_current_legacy_and_already_materialized(self):
        utils = torch.nn.utils
        for transform in (lambda m: utils.parametrizations.weight_norm(m, dim=2),
                          lambda m: utils.weight_norm(m, dim=2), lambda m: m):
            net = self.make(transform)
            conv = net.get_submodule(POSITION)
            x = torch.randn(1, 8, 16)
            y = conv(x).detach().clone()
            report = {}
            w = _materialize(net, report)
            self.assertTrue(torch.equal(conv(x), y))
            self.assertTrue(torch.equal(conv.weight, w))
            self.assertIsInstance(conv.weight, torch.nn.Parameter)
            with torch.no_grad():
                conv.weight.zero_()
            self.assertFalse(torch.equal(conv(x), y))
            with torch.no_grad():
                conv.weight.copy_(w)
            self.assertTrue(torch.equal(conv(x), y))

    def test_unrelated_parametrization_is_not_removed(self):
        net = self.make(torch.nn.utils.parametrizations.spectral_norm)
        with self.assertRaises(ValueError):
            _materialize(net, {})
        self.assertTrue(torch.nn.utils.parametrize.is_parametrized(net.get_submodule(POSITION), "weight"))


if __name__ == "__main__":
    unittest.main()
