"""Mechanism tests run with NumPy alone. The integration test uses real physics."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from stridecheck import student


class OneStep:
    def __init__(self, *, seed, friction, delay):
        self.rng = np.random.default_rng(seed)

    def observe(self):
        return np.ones(63), np.full(8, 99)

    def step(self, action):
        np.testing.assert_array_equal(action, np.zeros(17))
        return 0.0, False, True, {}

    def close(self):
        pass


def teacher(obs, priv):
    return np.full(17, 0.2), np.ones(16)


class TestStudent(unittest.TestCase):
    def test_history_is_causal_and_bounded(self):
        stack = student.History()
        a = stack.append(np.ones(63))
        for i in range(2, 18):
            b = stack.append(np.full(63, i))
        self.assertEqual(b.shape, (16, 63))
        np.testing.assert_array_equal(b[:, 0], np.arange(2, 18))
        np.testing.assert_array_equal(a[:-1], 0)
        np.testing.assert_array_equal(a[-1], 1)
        for obs in (np.zeros(71), np.full(63, np.nan), np.zeros((1, 63))):
            with self.assertRaises(ValueError):
                stack.append(obs)

    def test_student_drives_teacher_labels_and_timeouts_clear_history(self):
        def policy(stack):
            self.assertEqual(stack.shape, (16, 63))
            self.assertEqual(stack.max(), 1)
            return np.zeros(17)

        (x, a, z), episodes = student._collect(
            teacher, policy, count=3, rng=np.random.default_rng(5), world=OneStep
        )
        self.assertEqual(episodes, 3)
        np.testing.assert_array_equal(x[:, :-1], 0)
        np.testing.assert_allclose(a, 0.2)
        np.testing.assert_allclose(z, 1)

    def test_out_of_range_actions_rejected(self):
        with self.assertRaises(ValueError):
            student._action(np.full(17, 1.1))

    @unittest.skipUnless(
        all(
            importlib.util.find_spec(name)
            for name in (
                "onnx",
                "onnxruntime",
                "torch",
                "mujoco",
                "gymnasium",
                "stridecheck.world",
            )
        ),
        "Install the optional teacher/student dependencies for a MuJoCo replay",
    )
    def test_real_export_and_grid(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            report = student.fit(teacher, out, rounds=2, samples=4, epochs=1)
            self.assertEqual(report["rounds"][-1]["aggregate_rows"], 8)
            self.assertEqual(
                report["budgets"], {"env_steps": 8, "teacher_queries": 8, "student_grad_steps": 2}
            )
            self.assertEqual(report["evaluation_budgets"]["teacher_queries"], 16)
            self.assertAlmostEqual(
                report["fit_loss"],
                report["rounds"][-1]["train_action_mse"]
                + 0.5 * report["rounds"][-1]["train_latent_mse"],
            )
            self.assertEqual(report["heldout_action_mse"], report["holdout_action_mse"])
            self.assertLess(report["onnx_max_abs_diff"], 1e-4)
            self.assertLessEqual(report["onnx_p50_ms"], report["onnx_p95_ms"])
            self.assertLessEqual(report["onnx_p95_ms"], report["onnx_p99_ms"])
            self.assertTrue((out / "student.onnx").is_file())
            rows = student.audit(out, seeds=(51,), horizon=2)
            self.assertEqual(len(rows), 9)
            self.assertEqual({r["delay_ms"] for r in rows}, {0, 20, 40})
            self.assertTrue(all(r["steps"] <= 2 for r in rows))
