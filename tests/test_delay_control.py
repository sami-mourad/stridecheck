"""State, clock, and command accounting tests against independent CPUWorld episodes."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from stridecheck.delay.control import Controller, Lanes, decision_tick
from stridecheck.delay.evaluate import episode, index, prior
from stridecheck.delay.train import load, train
from stridecheck.phase import ppo
from stridecheck.phase.evaluation import episode as historical
from stridecheck.phase.native import Batch
from stridecheck.world import CPUWorld


class DelayControl(unittest.TestCase):
    def test_fifo_predictions_only_use_committed_history(self):
        lanes = Lanes(4, 1, "calibrated")
        world = Batch(4, 1)
        rng = np.random.default_rng(118)
        x, p, _ = ppo.reset(rng, 4)
        initial = x.copy()
        ticks = np.zeros(4, int)
        future = []
        inputs = []
        for step in range(15):
            predicted, when = lanes.project(x, ticks, p)
            future.append(predicted)
            np.testing.assert_array_equal(when, ticks + lanes.lag)
            for i, d in enumerate(lanes.lag):
                if step >= d:
                    np.testing.assert_array_equal(future[step - d][i], x[i])
            inputs.append(rng.uniform(-0.35, 0.35, (4, 17)))
            applied = lanes.issue(inputs[-1])
            for i, d in enumerate(lanes.lag):
                np.testing.assert_array_equal(
                    applied[i], inputs[step - d][i] if step >= d else np.zeros(17)
                )
            x = world.step(x, applied, p)[:, :47]
            ticks += 1
        lanes.reset(np.array([False, False, True, False]))
        np.testing.assert_array_equal(lanes.pending[2], np.zeros((2, 17)))
        np.testing.assert_array_equal(lanes.pending[3, 1], inputs[-2][3])
        self.assertFalse(np.array_equal(x, initial))
        self.assertEqual(decision_tick(249, 2, "calibrated"), 249)

    def test_privilege_and_counterfactuals(self):
        w = np.eye(5)
        env = CPUWorld(84, 0.8, 2, 250, push_scale=0)
        self.addCleanup(env.close)
        s = env.state
        p = s.params.copy()
        p[1:4] = [1.2, 0.85, 1.15]
        modified = s._replace(params=p)
        for case in ("advance", "nominal", "unaware"):
            controller = Controller(w, 2, case)
            np.testing.assert_array_equal(controller(s), controller(modified))
        actor = Controller(w, 2, "calibrated")
        self.assertGreater(np.linalg.norm(actor(s) - actor(modified)), 1e-9)
        with self.assertRaises(ValueError):
            actor(s._replace(tick=3))
        with self.assertRaises(ValueError):
            Controller(w, 0, "nominal")(s)

    def test_scoring_agrees_with_locked_screen_and_predecessor(self):
        w = prior(0)
        for d, c in enumerate(("clean", "delay20", "delay40")):
            first = historical(ppo.policy(w), 83, c)[0]
            score = episode(Controller(w, d, "unaware"), 83, d, 0)[0]
            for key in (
                "walking",
                "steps",
                "progress_m",
                "tracking_rmse",
                "start_sha256",
                "trace_sha256",
                "switch_ticks",
            ):
                self.assertEqual(score[key], first[key], key)
            self.assertEqual(score["gap"] > 0, d > 0)

    def test_separate_stress_and_schedules(self):
        w = np.zeros((5, 5))
        rows = [episode(Controller(w, 2, "nominal"), 81, 2, k)[0] for k in range(2)]
        self.assertEqual(rows[0]["start_sha256"], rows[1]["start_sha256"])
        self.assertEqual([r["pulse_ticks"] for r in rows], [0, 3])
        self.assertNotEqual(rows[0]["trace_sha256"], rows[1]["trace_sha256"])
        with self.assertRaisesRegex(ValueError, "Missing"):
            index([], dict(mode="calibrated", points=[0, 2]))

    def test_smoke_receipt_chain_and_guardrails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "fit"
            for kwargs in [
                dict(seed=-1),
                dict(mode="stale"),
                dict(backend="invalid"),
                dict(gpu=True),
            ]:
                with self.assertRaises(ValueError):
                    train(root, **kwargs)
            train(root, threads=2, points=(0, 2))
            plan, actors = load(root)
            self.assertEqual(plan["lanes"], [16, 16, 32])
            self.assertFalse(actors[0].any())
            self.assertTrue(actors[2].any())
            m = json.loads((root / "u000002/metrics.json").read_text())
            self.assertEqual(m["train_steps_by_delay"], [256, 256, 512])
            self.assertEqual(m["forecast_steps"], 1280)
            with self.assertRaises(FileExistsError):
                train(root, points=(0, 2))
            (root / "u000000/actor.npz").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                load(root)
