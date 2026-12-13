"""Balance the two projection kernels and keep their evidence separate."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import mlx.core as mx

from qwengine_mlx import qmv

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/metal"))
from check_blocks import WIDTHS, paired_order, paired_qmv  # noqa: E402


class PairedBlocks(unittest.TestCase):
    def test_alternating_widths(self):
        pairs = list(paired_order(WIDTHS))
        for rep in range(7):
            self.assertCountEqual([w for i, w, o in pairs if i == rep], WIDTHS)
        for width in WIDTHS:
            orders = [o for i, w, o in pairs if i and w == width]
            self.assertTrue(all(a == b[::-1] for a, b in zip(orders, orders[1:])))
            self.assertEqual(sum(o[0] == "current" for o in orders), 3)

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_distinct_kernel_and_unchanged_dispatch(self):
        original = qmv.kernel

        from mlx import nn

        layer = nn.QuantizedLinear(512, 64, bias=False, bits=4, group_size=64)
        layer.set_dtype(mx.bfloat16)
        x = mx.ones((1, 32, 512), mx.bfloat16)
        expected = qmv.project(layer, x)

        def run(width):
            seen.append(qmv.kernel is original)
            return qmv.project(layer, x[:, :width]), None, 1

        def check(width, values, state):
            self.assertTrue(mx.array_equal(expected, values).item())
            return 1

        seen = []
        with TemporaryDirectory() as td:
            source = Path(td) / "test.metal"
            code = Path(qmv.__file__).with_name("verify_qmv.metal").read_text()
            source.write_text(code + "\n// reference\n")
            with self.assertRaisesRegex(ValueError, "previous kernel"):
                list(paired_qmv(lambda w: (expected, None, 1), [32], source, check))
            seen.clear()
            results = list(paired_qmv(run, [32], source, check))
        self.assertIs(qmv.kernel, original)
        self.assertEqual(len(results), 6)
        self.assertEqual(
            seen[2:], [key == "current" for row in results for key in row["order"]]
        )


if __name__ == "__main__":
    unittest.main()
