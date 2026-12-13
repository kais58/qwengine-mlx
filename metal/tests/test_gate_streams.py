"""Validate the projection comparison using deterministic client timings."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/metal"))
import check_gate_streams as gate  # noqa: E402
from restart_suite import digest  # noqa: E402


class SharedGateTests(unittest.TestCase):
    def setUp(self):
        self.engine = digest("engine")
        self.data = []
        for number in range(1, 9):
            runs = []
            cases = list(gate.expected_jobs(gate.jobs(number)))
            for mode in gate.order(number):
                rows = []
                for i, (name, limit, effort, prompt, answer, _, _) in enumerate(cases):
                    start = i * 300
                    elapsed = 100 if mode == "joint" else 200
                    rows.append(
                        dict(
                            case=name,
                            limit=limit,
                            effort=effort,
                            prompt_sha256=prompt,
                            answer_sha256=answer or digest("example"),
                            reasoning_sha256=digest(""),
                            reasoning_chars=0,
                            finish="stop" if answer else "length",
                            prompt=52,
                            cached=0,
                            tokens=1150 if answer else limit,
                            us=[start, start + 20, start + 34, start + 20 + elapsed],
                        )
                    )
                runs.append(dict(profile=mode, worker=self.engine, rows=rows))
            self.data.append(dict(trial=number, runs=runs))

    def test_sign_test_counts_whole_launches(self):
        out = gate.check(self.data, self.engine)
        for section in out.values():
            self.assertEqual(
                section["decode"], dict(wins=8, losses=0, p=2 / 256, paired=2, pooled=2)
            )
            self.assertAlmostEqual(section["wall"]["pooled"], 220 / 120)
        self.assertEqual(out["open"]["joint"]["tokens"], 384 * 6 * 8)
        self.assertEqual(out["files"]["plain"]["tokens"], 1150 * 2 * 8)

    def test_changed_reply_or_cache_hit(self):
        for i, bad in [
            (7, dict(answer_sha256=digest("wrong"))),
            (0, dict(tokens=382)),
            (1, dict(cached=1)),
            (2, dict(reasoning_chars=2, reasoning_sha256=digest("xx"))),
            (6, dict(prompt=50)),
            (3, dict(us=[0, 1, 2, 3])),
        ]:
            data = deepcopy(self.data)
            data[4]["runs"][0]["rows"][i].update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                gate.check(data, self.engine)

    def test_incomplete_pair_and_worker_order(self):
        with self.assertRaises(ValueError):
            gate.check(self.data[:-1], self.engine)
        self.data[2]["runs"].reverse()
        with self.assertRaises(ValueError):
            gate.check(self.data, self.engine)


class AlternativeTests(unittest.TestCase):
    def test_warmup_and_ordinary_model(self):
        from types import SimpleNamespace as Box
        from tempfile import TemporaryDirectory
        import mlx.core as mx
        from mlx import nn
        from mlx_lm.models.qwen4_exp.layers import MLP
        from qwengine_mlx.ordered import ordered

        if not mx.metal.is_available():
            self.skipTest("requires Metal")
        mx.random.seed(159)
        original = MLP(2048, 512)
        nn.quantize(original, group_size=64, bits=4)
        original.set_dtype(mx.bfloat16)
        original.eval()
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.shared_expert = original
        layer.self_attn = None
        layer.ple = None
        layer.layer_type = "ignored"
        body = Box(layers=[layer] * 40, hyper_connection_mixer=nn.Module())

        class Model:
            lm_head = nn.Module()
            model = body

            @property
            def layers(self):
                return self.model.layers

        ref = ordered(original)
        with TemporaryDirectory() as d:
            flag = Path(d) / "flag"
            cls = gate.alternative(flag)
            for _ in range(2):
                v = cls(Model(), match_greedy=True)
                self.assertIsNot(v.model.layers[0].mlp.shared_expert, original)
                self.assertIs(Model().layers[0].mlp.shared_expert, original)
                for n in (1, 8, 16, 2, 32, 33, 128):
                    x = mx.random.normal((1, n, 2048)).astype(mx.bfloat16)
                    out = v.model.layers[0].mlp.shared_expert(x)
                    self.assertTrue(
                        mx.array_equal(
                            out.view(mx.uint16), ref(x).view(mx.uint16)
                        ).item(),
                        n,
                    )
                self.assertEqual(flag.read_text(), "8")
