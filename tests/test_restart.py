"""Exercise the real JAX optimiser + checkpoint, without recompiling contact dynamics."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("flax"), "research dependencies")
class Restart(unittest.TestCase):
    def test_continuation_after_midrun_checkpoint(self):
        import jax
        import jax.numpy as jnp

        from stridecheck import teacher

        class Tiny:
            def reset(self, key):
                return (jax.random.uniform(key, (63,)), jnp.int32(0))

            def observe(self, s):
                return s[0], jnp.ones(8)

            def features(self, s):
                return s[0][:41]

            def step(self, s, a):
                x, t = s
                y = x.at[:17].add(0.01 * a)
                return (
                    (y, t + 1),
                    jnp.mean(a),
                    jnp.bool_(False),
                    t + 1 >= 2,
                    dict(velocity=y[0], reach_error=y[1]),
                )

        # Compile once. Reuse the same apply functions for all three runs.
        with tempfile.TemporaryDirectory() as tmp, patch("stridecheck.world.MJXWorld", Tiny):
            root = Path(tmp)
            initial = teacher.train(root, updates=1, batch=2, horizon=4)
            (root / "teacher.msgpack").rename(root / "in_progress.msgpack")
            again = teacher.train(root, updates=1, batch=2, horizon=4, resume=True)
            self.assertEqual(again["steps"], 8)
            self.assertTrue((root / "teacher.msgpack").exists())
            resumed = teacher.train(root, updates=2, batch=2, horizon=4, resume=True)
            whole = teacher.train(root / "complete", updates=2, batch=2, horizon=4)
            self.assertEqual(resumed["steps"], 16)
            self.assertGreater(initial["metrics"][0]["checkpoint_seconds"], 0)
            self.assertEqual(
                resumed["metrics"][0]["checkpoint_seconds"],
                initial["metrics"][0]["checkpoint_seconds"],
            )
            self.assertEqual(resumed["systems_telemetry"]["cold_updates"], [1, 2])
            self.assertIsNone(resumed["systems_telemetry"]["steady_state_steps_per_sec"])
            self.assertEqual(
                whole["budgets"], dict(env_steps=16, teacher_queries=0, student_grad_steps=0)
            )
            self.assertAlmostEqual(
                whole["systems_telemetry"]["steady_state_steps_per_sec"],
                8 / whole["metrics"][1]["update_seconds"],
            )
            self.assertEqual(len(whole["metrics"][0]["obs_std"]), 63)
            self.assertEqual(whole["metrics"][0]["obs_mean_max_abs_drift"], 0)
            self.assertGreater(whole["metrics"][1]["grad_norm"], 0)
            self.assertEqual(resumed["metrics"][1]["truncations"], 4)
            self.assertAlmostEqual(
                resumed["metrics"][1]["task_reward_per_step"],
                whole["metrics"][1]["task_reward_per_step"],
                places=5,
            )
            x = np.zeros(63, dtype=np.float32)
            p = np.ones(8, dtype=np.float32)
            a = teacher.load_teacher(root)(x, p)[0]
            b = teacher.load_teacher(root / "complete")(x, p)[0]
            np.testing.assert_allclose(a, b, atol=1e-5)
            from stridecheck.experiment import probe

            paired = probe(root, [81, 82], 3)
            self.assertEqual(
                [(x["seed"], x["policy"]) for x in paired],
                [(81, "neutral"), (81, "teacher"), (82, "neutral"), (82, "teacher")],
            )
            self.assertTrue(all(x["steps"] == 3 and x["delay"] == 0 for x in paired))
            with self.assertRaises(ValueError):
                teacher.train(root, updates=3, batch=2, horizon=4, resume=True, seed=17)
