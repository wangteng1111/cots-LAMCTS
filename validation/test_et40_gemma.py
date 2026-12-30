"""Check ownership of diagnostic hooks with no dependency on GPU libraries."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from nice_et40_gemma import _baseline


class NumericFailure(Exception):
    pass


class HookTests(unittest.TestCase):
    def setUp(self):
        self.pre, self.post = Mock(), Mock()
        self.net = Mock()
        self.net.register_forward_pre_hook.return_value = self.pre
        self.net.register_forward_hook.return_value = self.post
        self.m = SimpleNamespace(model=self.net)
        self.b = SimpleNamespace(NumericFailure=NumericFailure,
                                 large=SimpleNamespace(NumericalFailure=NumericFailure),
                                 evaluate=Mock(), finite_hook=Mock())

    def test_failure_at_second_window(self):
        def evaluate(m):
            count = m.model.register_forward_pre_hook.call_args.args[0]
            count(m.model, ())
            count(m.model, ())
            raise NumericFailure()
        self.b.evaluate.side_effect = evaluate
        r = _baseline(self.m, self.b)
        self.assertEqual((r["status"], r["offset"]), ("numeric_failure", 512))
        self.net.register_forward_hook.assert_called_once_with(self.b.finite_hook)
        self.pre.remove.assert_called_once()
        self.post.remove.assert_called_once()

    def test_success(self):
        self.b.evaluate.return_value = {"score": .15}
        self.assertEqual(_baseline(self.m, self.b)["status"], "ok")
        self.pre.remove.assert_called_once()
        self.post.remove.assert_called_once()

    def test_zero_denominator(self):
        self.b.evaluate.return_value = {"score": 0}
        self.assertEqual(_baseline(self.m, self.b)["status"], "invalid_baseline")

    def test_error_does_not_leak_hook(self):
        self.b.evaluate.side_effect = RuntimeError()
        with self.assertRaises(RuntimeError):
            _baseline(self.m, self.b)
        self.pre.remove.assert_called_once()
        self.post.remove.assert_called_once()

    def test_registration_error(self):
        self.net.register_forward_hook.side_effect = RuntimeError()
        with self.assertRaises(RuntimeError):
            _baseline(self.m, self.b)
        self.pre.remove.assert_called_once()
        self.post.remove.assert_not_called()


if __name__ == "__main__":
    unittest.main()
