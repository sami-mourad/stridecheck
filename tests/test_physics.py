"""Exercise simulator boundaries and the return calculation, including a true timeout."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from stridecheck.cli import digest, save, verify
from stridecheck.world import CPUWorld


class TestMjxCpuParity(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("jax") and importlib.util.find_spec("mujoco.mjx"),
        "JAX / MJX unavailable",
    )
    def test_open_loop_trajectory_divergence(self):
        from stridecheck.parity import replay

        report = replay()
        print({k: v for k, v in report.items() if not isinstance(v, list)})
        self.assertEqual(report["ticks"], 250)
        self.assertLess(report["pre_contact_max"], 1e-4)
        self.assertGreaterEqual(report["tau_div"], 25)
        self.assertTrue(report["passed"])

    def test_thresholds_censoring_and_contact(self):
        from stridecheck.parity import divergence

        errors = np.zeros(30)
        for bad in (None, 0, 30):
            with self.assertRaises(ValueError):
                divergence(errors, errors, bad)
        dz = errors.copy()
        dz[3] = 0.05
        self.assertTrue(divergence(errors, dz, 5)["censored"])
        dz[24] = -0.051
        report = divergence(errors, dz, 5)
        self.assertFalse(report["passed"])
        self.assertEqual(report["tau_div"], 24)
        dz[24] = np.nan
        with self.assertRaises(ValueError):
            divergence(errors, dz, 5)


class Mechanics(unittest.TestCase):
    def test_reward_identity_and_delayed_action_changes(self):
        from stridecheck.world import REWARD_KEYS

        env = CPUWorld(8, delay=2, push_scale=0)
        action = np.full(17, 0.1)
        for t in range(3):
            reward, _, _, info = env.step(action)
            self.assertAlmostEqual(reward, sum(info[k] for k in REWARD_KEYS))
            self.assertAlmostEqual(info["applied_delta"], np.linalg.norm(action) if t == 2 else 0)
            self.assertAlmostEqual(info["issued_delta"], np.linalg.norm(action) if t == 0 else 0)
            self.assertAlmostEqual(info["action_gap"], np.linalg.norm(action) if t < 2 else 0)
            self.assertEqual(tuple(a.size for a in env.observe()), (63, 8))

    @unittest.skipUnless(importlib.util.find_spec("flax"), "research dependencies")
    def test_episode_reductions_and_exposure(self):
        from stridecheck.cli import summary
        from stridecheck.experiment import episode

        def zero(*args):
            return np.zeros(17)

        before, after = [episode("neutral", zero, 201, 0.8, 0, 1, h) for h in (29, 30)]
        self.assertEqual(before["push_tick"], 29)
        self.assertEqual(before["pulse_ticks_observed"], 0)
        self.assertEqual(after["pulse_ticks_observed"], 1)
        self.assertAlmostEqual(sum(before["decomposed_rewards"].values()), before["return"])
        self.assertAlmostEqual(
            after["lateral_drift_ratio"], abs(after["dy_m"]) / max(0.05, abs(after["dx_m"]))
        )
        self.assertEqual(summary([after])[0]["push_exposed"], 1)
        self.assertTrue(after["truncated"])
        self.assertFalse(after["terminated"])

    def test_motor_schema_and_friction(self):
        easy = CPUWorld(23, friction=0.4)
        hard = CPUWorld(23, friction=1.2)
        self.assertEqual(easy.observe()[0].shape, (63,))
        self.assertEqual(easy.observe()[1].shape, (8,))
        np.testing.assert_allclose(easy.observe()[0], hard.observe()[0])
        self.assertEqual(easy.model.nu, 17)
        self.assertAlmostEqual(easy.model.geom_friction[0, 0], 0.4)
        self.assertAlmostEqual(hard.model.geom_friction[0, 0], 1.2)
        self.assertFalse(np.allclose(easy.observe()[1], hard.observe()[1]))
        with self.assertRaises(ValueError):
            easy.step(np.full(17, np.nan))

    def test_actuation_delay_is_exact(self):
        for delay in (0, 1, 2):
            env = CPUWorld(4, delay=delay, horizon=5)
            for i in range(4):
                env.step(np.full(17, (i + 1) / 10))
                np.testing.assert_allclose(env.applied, max(0, i + 1 - delay) / 10)
            self.assertEqual(env.state.tick, 4)

    def test_horizon_and_no_double_step(self):
        env = CPUWorld(99, horizon=1)
        r, t, tr, info = env.step(np.zeros(17))
        self.assertTrue(np.isfinite(r))
        self.assertEqual((t, tr), (False, True))
        self.assertAlmostEqual(env.data.time, 0.02)
        self.assertGreater(info["reach_error"], 0)
        with self.assertRaises(RuntimeError):
            env.step(np.zeros(17))

    def test_manifest_rejects_a_changed_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / "data.json", [1])
            save(root / "manifest.json", {"sha256": {"data.json": digest(root / "data.json")}})
            verify(root)
            save(root / "data.json", [2])
            with self.assertRaises(ValueError):
                verify(root)

    @unittest.skipUnless(importlib.util.find_spec("flax"), "research dependencies")
    def test_gae_bootstrap_and_trace_boundaries(self):
        import jax.numpy as jnp

        from stridecheck.teacher import _gae

        adv = _gae(
            jnp.array([1.0, 1.0, 50.0]),
            jnp.zeros(3),
            jnp.full(3, 2.0),
            jnp.array([True, False, True]),
            jnp.array([False, True, False]),
        )
        np.testing.assert_allclose(adv, [1.0, 2.98, 50.0], rtol=1e-6)

    @unittest.skipUnless(importlib.util.find_spec("flax"), "research dependencies")
    def test_shared_native_and_jax_observation(self):
        import jax
        import jax.numpy as jnp

        from stridecheck.world import MJXWorld

        a = CPUWorld(9)
        b = MJXWorld()
        state = jax.tree_util.tree_map(jnp.asarray, a.state)
        for x, y in zip(a.observe(), b.observe(state), strict=True):
            np.testing.assert_allclose(x, np.asarray(y), atol=2e-6)
        self.assertEqual(b.features(state).shape, (41,))
        self.assertIn("body_mass", b.delta)
        np.testing.assert_allclose(
            np.asarray(b.model(state.params).body_mass), a.model.body_mass, rtol=2e-6
        )
