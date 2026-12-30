"""The clock never resets to a demonstration pose during an episode."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from stridecheck.phase import ppo
from stridecheck.planning import initial


class PhaseTrain(unittest.TestCase):
    def test_gae_masks_resets_and_bootstraps_cuts(self):
        reward = np.array([[1.0, 1.0], [1.0, 1.0]])
        values = np.zeros_like(reward)
        done = np.array([[True, False], [False, True]])
        a = ppo.gae(reward, values, done, np.array([10.0, 10.0]), gamma=0.5, lam=1)
        np.testing.assert_allclose(a, [[1, 1.5], [6, 1]])

    def test_phase_join_and_no_feedback_ablation(self):
        r = ppo.reference()
        ticks = np.arange(250)
        d = ppo.signals(r["states"][:-1], ticks)
        np.testing.assert_array_equal(d, np.zeros((250, 17, 4)))
        # The same physical state paired with a different clock has a response.
        wrong = ppo.signals(r["states"][1:], ticks)
        self.assertGreater(np.linalg.norm(wrong), 1)
        x = initial(83)
        self.addCleanup(x.close)
        weights = np.zeros((5, 5))
        act = ppo.policy(weights)
        np.testing.assert_array_equal(act(x.state), np.zeros(17))
        weights[0, :] = [-0.25, -0.25, -0.25, -0.25, 1]
        clock = ppo.policy(weights, clock=True)
        self.assertGreater(np.linalg.norm(ppo.uniform()(x.state) - clock(x.state)), 0)
        np.testing.assert_array_equal(clock(x.state), r["commands"][0])
        with self.assertRaises(ValueError):
            act(x.state._replace(tick=250))

    def test_rollout_fit_reproducible_and_bound_to_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = [Path(tmp) / k for k in ("a", "b")]
            for folder in (a, b):
                ppo.train(folder, points=(0, 2), threads=2)
                report = json.loads((folder / "u000002/metrics.json").read_text())
                self.assertEqual((report["steps"], report["optimizer_steps"]), (1024, 16))
                self.assertEqual(len(report["metrics"]), 2)
                self.assertEqual(report["basis"], ppo.basis_digest())
                with self.assertRaises(FileExistsError):
                    ppo.train(folder, points=(0, 2))

            def weights(root, u):
                with np.load(root / f"u{u:06}/actor.npz") as f:
                    return f["weights"]

            np.testing.assert_array_equal(weights(a, 0), np.zeros((5, 5)))
            self.assertGreater(np.linalg.norm(weights(a, 2)), 0)
            np.testing.assert_array_equal(weights(a, 2), weights(b, 2))
            ppo.load_actor(a, 2)
            (a / "plan.json").write_text("{}")
            with self.assertRaises(ValueError):
                ppo.load_actor(a, 2)
            with (b / "u000002/actor.npz").open("ab") as f:
                f.write(b"drift")
            with self.assertRaises((ValueError, RuntimeError)):
                ppo.load_actor(b, 2)

    def test_invalid_inputs_fail_before_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "no"
            for kw in [
                dict(arm="imitate"),
                dict(seed=-1),
                dict(points=(1, 2)),
                dict(points=(0, 1, 1)),
                dict(threads=0),
            ]:
                with self.assertRaises(ValueError):
                    ppo.train(root, **kw)
                self.assertFalse(root.exists())
