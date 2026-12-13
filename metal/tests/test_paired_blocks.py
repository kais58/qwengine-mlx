"""Balance the two projection kernels and keep their evidence separate."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import mlx.core as mx

from qwengine_mlx import qmv

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/metal"))
from check_blocks import WIDTHS, paired_order, paired_projections  # noqa: E402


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
                list(
                    paired_projections(
                        lambda w: (expected, None, 1), [32], source, check
                    )
                )
            seen.clear()
            results = list(paired_projections(run, [32], source, check))
        self.assertIs(qmv.kernel, original)
        self.assertEqual(len(results), 6)
        self.assertEqual(
            seen[2:], [key == "current" for row in results for key in row["order"]]
        )

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_previous_experts_change_tile_size_only_on_small_inputs(self):
        original = qmv.kernel
        seen = []

        def run(width):
            seen.append((width, qmv.kernel is original, qmv.EXPERT_ROWS))
            ids = mx.array([1], mx.uint32)
            if qmv.kernel is original:
                return ids, None, 1
            launch = qmv.kernel("expert_qmm", ("x",), "y")
            y = launch(
                inputs=[ids],
                grid=(1, 1, 1),
                threadgroup=(1, 1, 1),
                output_shapes=[(1,)],
                output_dtypes=[mx.uint32],
            )[0]
            return y, None, 1

        def check(width, values, state):
            self.assertEqual(values.item(), 1)
            return 1

        with TemporaryDirectory() as td:
            source = Path(td) / "old.metal"
            source.write_text("y[0] = x[0];")
            results = list(
                paired_projections(
                    run, [384, 385], source, check, kernel_name="expert_qmm"
                )
            )
        self.assertIs(qmv.kernel, original)
        self.assertEqual(qmv.EXPERT_ROWS, 16)
        self.assertEqual(len(results), 12)
        self.assertEqual(
            seen[4:],
            [
                (
                    r["width"],
                    label == "current",
                    16 if label == "current" or r["width"] > 384 else 8,
                )
                for r in results
                for label in r["order"]
            ],
        )


if __name__ == "__main__":
    unittest.main()
