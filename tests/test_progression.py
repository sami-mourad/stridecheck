"""Boundaries of the checkpoint, information and evidence contracts."""

import importlib.util
import json
import runpy
import tempfile
import unittest
from itertools import product
from pathlib import Path

import numpy as np

from stridecheck.reproduction import check_cells

ROOT = Path(__file__).resolve().parents[1]


class Progression(unittest.TestCase):
    def test_schedule(self):
        schedule = runpy.run_path(str(ROOT / "scripts/run_m2.py"))["schedule"]
        self.assertEqual(schedule(16, targets=[768, 769]), [2, 3])
        self.assertEqual(schedule(16), [2, 32, 128, 512])
        for bad in ([1, 1], [4, 2], [0], []):
            with self.assertRaises(ValueError):
                schedule(16, bad)
        with self.assertRaises(ValueError):
            schedule(16, targets=[1, 384])

    def test_detect_absent_axis(self):
        grid = [
            dict(
                policy=p,
                seed=i,
                friction=f,
                delay_ms=d * 20,
                delay=d,
                push_scale=a,
                horizon=50,
                steps=50,
                terminated=False,
                truncated=True,
                pulse_start_tick=53,
                push_tick=53 if a else -1,
                pulse_ticks_observed=0,
            )
            for p, i, f, d, a in product(
                ("teacher", "student", "neutral"),
                (201, 202, 203),
                (0.4, 0.8, 1.2),
                (0, 1, 2),
                (0, 1),
            )
        ]
        self.assertEqual(len(check_cells(grid, 50)), 54)
        for key, bad in [("friction", 1.2), ("delay", 1), ("seed", 203), ("push_scale", 1)]:
            with self.assertRaisesRegex(ValueError, "incomplete M1 grid"):
                check_cells([r for r in grid if r[key] != bad], 50)

    def test_notebook(self):
        notebook = json.loads((ROOT / "notebooks/02_Progression.ipynb").read_text())
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "notebook", "exec")
                self.assertFalse(cell["outputs"])
                self.assertIsNone(cell["execution_count"])

    @unittest.skipUnless(importlib.util.find_spec("flax"), "research dependencies")
    def test_blind_actor_and_critic_are_invariant(self):
        import jax
        import jax.numpy as jnp

        from stridecheck.teacher import ActorCritic

        x = jnp.zeros((1, 63))
        a = jnp.zeros((1, 8))
        b = jnp.ones_like(a)
        model = ActorCritic(blind=True)
        baseline = ActorCritic()
        params = model.init(jax.random.PRNGKey(0), x, a)
        self.assertEqual(sum(v.size for v in jax.tree_util.tree_leaves(params)), 55635)
        for left, right in zip(model.apply(params, x, a), model.apply(params, x, b), strict=True):
            np.testing.assert_array_equal(left, right)
        for i in [0, 2]:
            self.assertFalse(
                np.array_equal(baseline.apply(params, x, a)[i], baseline.apply(params, x, b)[i])
            )

    @unittest.skipUnless(importlib.util.find_spec("flax"), "research dependencies")
    def test_capture(self):
        from unittest.mock import patch

        import jax.numpy as jnp

        from stridecheck.checkpoints import fit
        from stridecheck.cli import verify
        from stridecheck.teacher import load_teacher

        class Dummy:
            def reset(self, key):
                return jnp.zeros(63)

            def observe(self, x):
                return x, jnp.ones(8)

            def features(self, x):
                return x[:41]

            def step(self, x, u):
                return (
                    x,
                    jnp.sum(u),
                    jnp.bool_(False),
                    jnp.bool_(False),
                    dict(velocity=x[0], reach_error=x[1]),
                )

        with tempfile.TemporaryDirectory() as t, patch("stridecheck.world.MJXWorld", Dummy):
            root = Path(t) / "run"
            fit(root, points=[1, 2], batch=2, horizon=2, blind=True)
            for i in [1, 2]:
                folder = root / f"u{i:06d}"
                verify(folder)
                report = json.loads((folder / "teacher.json").read_text())
                self.assertEqual(report["steps"], 4 * i)
                self.assertEqual(report["optimizer_steps"], 4 * i)
                label = load_teacher(folder)
                np.testing.assert_array_equal(
                    label(np.zeros(63), np.zeros(8))[0], label(np.zeros(63), np.ones(8))[0]
                )
            with self.assertRaises(ValueError):
                fit(root, points=[1, 2], batch=2, horizon=2, blind=False, resume=True)
