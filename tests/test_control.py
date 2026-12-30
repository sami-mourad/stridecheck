"""Deterministic FIFO and episode semantics, plus optional real MuJoCo integration."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from stridecheck.control import _grid, evaluate, rollout, train
from stridecheck.policy import distill, load_student


class ScalarSpace:
    shape = (1,)
    dtype = np.float32

    def contains(self, x):
        return abs(x[0]) <= 10


class Counter:
    observation_space = action_space = ScalarSpace()

    def __init__(self, terminal=False, timeout=False):
        self.terminal = terminal
        self.timeout = timeout

    def reset(self, *, seed):
        self.seen = []
        return [1], {}

    def step(self, action):
        self.seen.append(float(action[0]))
        return [len(self.seen) + 1], float(action[0]), self.terminal, self.timeout, {}


class RolloutTest(unittest.TestCase):
    def test_motion_observable_is_independent_of_return(self):
        class Walker(Counter):
            dt = 0.015

            def step(self, action):
                obs, reward, term, trunc, _ = super().step(action)
                return obs, reward, term, trunc, {"x_velocity": -float(action[0])}

        row = rollout(Walker(), lambda x: x, seed=1, delay=0, max_steps=3)
        self.assertEqual(row["mean_x_velocity"], -2.0)
        self.assertEqual(row["return"], 6.0)
        self.assertEqual(row["dt_seconds"], 0.015)

    def test_delay_uses_a_snapshot_and_resets(self):
        env = Counter()
        scratch = np.zeros(1, dtype=np.float32)

        def policy(obs):
            scratch[:] = obs
            return scratch

        for _ in range(2):
            row = rollout(env, policy, seed=10, delay=2, max_steps=4)
            self.assertEqual(env.seen, [0, 0, 1, 2])
            self.assertEqual(row["return"], 3)
            self.assertEqual(row["reason"], "eval_limit")
            self.assertFalse(row["terminated"])
            self.assertTrue(row["truncated"])

    def test_terminal_and_timeout_flags_survive_the_last_step(self):
        for terminal, timeout in ((True, False), (False, True), (True, True)):
            env = Counter(terminal, timeout)
            row = rollout(env, lambda x: x, seed=1, delay=0, max_steps=1)
            self.assertEqual(env.seen, [1])
            self.assertEqual((row["terminated"], row["truncated"]), (terminal, timeout))
            self.assertEqual(row["reason"], "terminated" if terminal else "time_limit")

    def test_invalid_command_fails_before_it_can_enter_fifo(self):
        for action in ([np.nan], [11], [1, 2]):
            env = Counter()
            with self.assertRaisesRegex(ValueError, "action"):
                rollout(env, lambda obs, a=action: a, seed=1, delay=2, max_steps=1)
            self.assertEqual(env.seen, [])

    def test_duplicate_evaluation_seeds_would_overweight_one_initial_state(self):
        for values in ((3, 3), (), (-1,), (1.5,)):
            with self.assertRaises(ValueError):
                _grid(values, "seeds")

    def test_student_schema_and_inference(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "student.npz"
            np.savez(
                path,
                env_id="InvertedPendulum-v5",
                version=1,
                mean=[1.0],
                scale=[2.0],
                w1=[[1.0]],
                b1=[0.0],
                w2=[[1.0]],
                b2=[0.0],
                limit=[3.0],
            )
            predict = load_student(path, env_id="InvertedPendulum-v5")
            np.testing.assert_allclose(predict([3.0]), [3.0 * np.tanh(np.tanh(1.0))])
            with self.assertRaises(ValueError):
                predict([1.0, 2.0])
            with self.assertRaises(ValueError):
                load_student(path, env_id="Humanoid-v5")


@unittest.skipUnless(
    all(
        importlib.util.find_spec(name)
        for name in ("gymnasium", "mujoco", "stable_baselines3", "torch")
    ),
    "MuJoCo and Stable-Baselines3 are optional",
)
class PhysicsTest(unittest.TestCase):
    def test_humanoid_smoke(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            receipt = train(root, steps=16, n_steps=16)
            rows = evaluate(root / receipt["model"], seeds=[123], delays=[0, 1], max_steps=10)
            self.assertEqual(len(rows), 4)
            for row in rows:
                self.assertGreater(row["dt_seconds"], 0)
                self.assertTrue(np.isfinite(row["mean_x_velocity"]))

    def test_train_clone_and_evaluate(self):
        env_id = "InvertedPendulum-v5"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            receipt = train(root, env_id=env_id, steps=15, n_steps=8, n_envs=2)
            self.assertEqual(receipt["actual_steps"], 16)
            teacher = root / receipt["model"]
            clone = distill(teacher, root, env_id=env_id, samples=16, epochs=1)
            rows = evaluate(
                teacher, env_id=env_id, max_steps=8, student_path=root / clone["student"]
            )
            self.assertEqual(len(rows), 12)
            self.assertEqual({r["policy"] for r in rows}, {"zero", "ppo", "student"})
            json.dumps([receipt, clone, rows], allow_nan=False)
            for seed in (100, 101):
                zeros = [r for r in rows if r["seed"] == seed and r["policy"] == "zero"]
                self.assertEqual(zeros[0]["return"], zeros[1]["return"])
