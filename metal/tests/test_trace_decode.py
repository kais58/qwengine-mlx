"""Check that collecting expert IDs still runs the requested verifier."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import mlx.core as mx
from mlx import nn

from qwengine_mlx.ordered import ordered
from qwengine_mlx.qmv import MetalSwitch
from qwengine_mlx.verify import supports_ordered

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "metal"))
from trace_decode import Recorder, Trace  # noqa: E402


class Identity(nn.Module):
    def __call__(self, x, indices):
        return x


class TraceTests(unittest.TestCase):
    def test_observing_routes_preserves_ordered_dispatch(self):
        base = Identity()
        base.eval()
        recorder = Recorder()
        tap = Trace(MetalSwitch(base), recorder)
        layer = SimpleNamespace(layer_type="linear_attention", mlp=nn.Module())
        head = SimpleNamespace(
            bits=4, group_size=64, mode="affine", scales=mx.ones(1, mx.bfloat16)
        )
        model = SimpleNamespace(lm_head=head, layers=[layer])
        layer.mlp.switch_mlp = tap
        self.assertFalse(supports_ordered(model))
        layer.mlp.switch_mlp = tap.instrument()
        self.assertTrue(supports_ordered(model))
        view = ordered(layer.mlp.switch_mlp)
        self.assertTrue(view.ordered)
        self.assertFalse(layer.mlp.switch_mlp.ordered)
        self.assertIs(view.base, base)
        self.assertFalse(view.training)
        x = mx.zeros((1, 4, 16))
        ids = mx.zeros((1, 4, 8), mx.uint32)
        self.assertIs(view(x, ids), x)
        self.assertEqual(tap._routes, [])
        recorder.recording = True
        view(x, ids)
        layer.mlp.switch_mlp(x, ids)
        self.assertEqual(len(tap._routes), 2)
        self.assertIs(tap._routes[0], ids)
        self.assertIs(tap._routes[1], ids)

    def test_unmodified_mlx_switch_records_only_single_steps(self):
        tap = Trace(Identity(), None)
        view = tap.instrument()
        self.assertIs(view, tap)
        x = mx.zeros((1, 4, 16))
        ids = mx.zeros((1, 4, 8), mx.uint32)
        view(x, ids)
        view(x[:, :1], ids[:, :1])
        self.assertEqual(len(tap._routes), 1)
        self.assertEqual(tap._routes[0].shape, (1, 1, 8))
