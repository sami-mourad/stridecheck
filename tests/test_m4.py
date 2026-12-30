"""Invariants for equal-budget student comparisons and matched native replay."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


def teacher(obs, private):
    return np.full(17, 0.02), np.zeros(16)


@unittest.skipUnless(
    all(
        importlib.util.find_spec(name)
        for name in ["flax", "torch", "onnxruntime", "onnx", "mujoco"]
    ),
    "Install research dependencies",
)
class Students(unittest.TestCase):
    def setUp(self):
        from stridecheck import distillation as m4

        self.m4 = m4

    def test_private_delay_mask_does_not_mutate_the_world_vector(self):
        private = np.arange(8, dtype=np.float32)
        private[6] = 2

        def inspect_teacher(o, p):
            np.testing.assert_array_equal(p, [0, 1, 2, 3, 4, 5, 0, 7])
            return teacher(o, p)

        self.m4._label(inspect_teacher, np.zeros(63), private)
        self.assertEqual(private[6], 2)
        with self.assertRaises(ValueError):
            self.m4._label(teacher, np.zeros(71), private)

    def test_delayed_collection_uses_one_native_queue(self):
        m = self.m4
        applied = []
        labels = []

        class ObservedWorld(m.CPUWorld):
            def step(self, action):
                result = super().step(action)
                applied.append(self.applied[0])
                return result

        def record_label(o, p):
            labels.append(p[6])
            return teacher(o, p)

        with patch.object(m, "CPUWorld", ObservedWorld), patch.object(m, "BLOCK", 4):
            (frames, targets, _), visits = m._collect(
                record_label, lambda history: np.full(17, 0.1), [2], 11, True
            )
        self.assertEqual([v["delay"] for v in visits], [2])
        np.testing.assert_allclose(applied, [0, 0, 0.1, 0.1])
        np.testing.assert_array_equal(labels, 0)
        np.testing.assert_allclose(targets, 0.02)
        np.testing.assert_allclose(frames[1, -1, -17:], 0.1)

    def test_capacity_and_causal_information(self):
        import torch

        torch.set_num_threads(1)
        single = self.m4._model(True)
        temporal = self.m4._model(False)
        self.assertEqual(
            sum(p.numel() for p in single.parameters()),
            sum(p.numel() for p in temporal.parameters()),
        )
        x = torch.randn(1, 16, 63, requires_grad=True)
        changed = x.detach().clone()
        changed[:, :-1] += 10
        torch.testing.assert_close(single(x)[0], single(changed)[0])
        torch.testing.assert_close(single(x)[0], single(x[:, -1:])[0])
        # Every public frame reaches the temporal encoder, including frame 14.
        temporal(x)[1].sum().backward()
        self.assertTrue((x.grad.abs().sum(-1) > 0).all())

    def test_grid_rejects_missing_whole_delay_level(self):
        m = self.m4
        rows = [
            dict(
                seed=seed,
                policy=name,
                delay=d,
                delay_ms=d * 20,
                friction=0.8,
                push_scale=0.0,
                steps=10,
                horizon=m.HORIZON,
                terminated=True,
                truncated=False,
            )
            for d in (0, 1)
            for seed in m.STARTS
            for name in m.POLICIES
        ]
        with self.assertRaisesRegex(ValueError, "condition"):
            m._paired(rows)

    def test_real_tiny_fit_holdout_export_and_evaluation(self):
        m = self.m4
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp) / "teacher"
            t.mkdir()
            (t / "teacher.msgpack").write_bytes(b"fixture")
            out = Path(tmp) / "results"

            def fixture(blind):
                m.save(
                    t / "teacher.json",
                    dict(
                        seed=0,
                        batch=4,
                        horizon=16,
                        updates=2,
                        steps=128,
                        blind=blind,
                        prior="disabled",
                    ),
                )
                m.save(
                    t / "manifest.json",
                    dict(sha256={k: m.digest(t / k) for k in ("teacher.json", "teacher.msgpack")}),
                )

            fixture(True)
            with self.assertRaisesRegex(ValueError, "privileged"):
                m.run(t, out)
            fixture(False)
            with (
                patch.object(m, "load_teacher", return_value=teacher),
                patch.object(m, "HORIZON", 8),
                patch.object(m, "BLOCK", 8),
            ):
                result = m.run(t, out)
                with self.assertRaises(FileExistsError):
                    m.run(t, out)
            self.assertEqual(len(m.read(out / "episodes.json")), 54)
            self.assertEqual(len(m.verify(out)["sha256"]), 6)
            self.assertEqual(result["shared_holdout"]["teacher_queries"], 24)
            for name, arm in result["arms"].items():
                self.assertEqual(
                    arm["budgets"],
                    dict(
                        teacher_queries=24,
                        env_steps=24,
                        student_grad_steps=30,
                        row_presentations=240,
                    ),
                )
                self.assertEqual(
                    arm["ticks_by_delay"],
                    {0: 8, 1: 8, 2: 8} if name == "delay" else {0: 24, 1: 0, 2: 0},
                )
                expected = ["teacher"] if name == "bc" else ["teacher", "student", "student"]
                self.assertEqual([r["visitor"] for r in arm["rounds"]], expected)
                self.assertLess(arm["onnx_max_abs_diff"], 1e-4)
                latency = arm["onnx_cpu_batch1_ms"]
                self.assertTrue(0 < latency["p50"] <= latency["p95"] <= latency["p99"])
            with self.assertRaisesRegex(ValueError, "inputs"):
                m._session(out / "single.onnx", 16)
            (out / "bc.onnx").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                m.verify(out)
