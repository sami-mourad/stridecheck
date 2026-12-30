"""Small synthetic-grid tests and one native force-equivalence check."""

import unittest
from itertools import product

import mujoco
import numpy as np

from stridecheck.stress import (
    DELAYS,
    FRICTIONS,
    LOADS,
    PUSHES,
    STARTS,
    _hand_load,
    _trial,
    summarize,
)
from stridecheck.world import CPUWorld


def _grid():
    return [
        dict(
            policy="neutral",
            seed=s,
            friction=f,
            delay_ms=20 * d,
            push_scale=p,
            load_z_n=z,
            command=[0.5, 0, 0],
            target=[0.2, 0, 0],
            params=[f, 1, 1, 1, 35 * p, 0, 40, d],
            steps=150,
            terminated=True,
            survived=False,
            preload_sha256="same",
            load_ticks=0,
            push_ticks=3 * p,
        )
        for s, f, d, p, z in product(STARTS, FRICTIONS, DELAYS, PUSHES, LOADS)
    ]


class Stress(unittest.TestCase):
    def test_wrench_matches_force_at_site_and_does_not_accumulate(self):
        env = CPUWorld(201)
        m, d = env.model, env.data
        arm = m.body("right_forearm").id
        env.state = env.state._replace(tick=149)
        self.assertFalse(_hand_load(env, -147))
        np.testing.assert_array_equal(d.xfrc_applied, 0)
        env.state = env.state._replace(tick=150)
        self.assertTrue(_hand_load(env, -147))
        wrench = d.xfrc_applied[arm]
        self.assertAlmostEqual(wrench[2], -147)
        self.assertGreater(np.linalg.norm(wrench[3:]), 0)
        expected, actual = np.zeros(m.nv), np.zeros(m.nv)
        mujoco.mj_applyFT(
            m, d, np.array([0.0, 0.0, -147.0]), np.zeros(3), env.hand(), arm, expected
        )
        mujoco.mj_applyFT(m, d, wrench[:3], wrench[3:], d.xipos[arm], arm, actual)
        np.testing.assert_allclose(actual, expected, atol=1e-11)
        held = wrench.copy()
        env.step(np.zeros(17))
        np.testing.assert_array_equal(wrench, held)
        self.assertTrue(_hand_load(env, -147))
        self.assertEqual(wrench[2], -147)
        self.assertFalse(_hand_load(env, 0))
        np.testing.assert_array_equal(wrench, 0)

    def test_assignments_can_have_zero_or_partial_exposure(self):
        rows = _grid()
        counts = summarize(rows, ["neutral"])["neutral"]
        self.assertEqual(counts["assigned_load"]["n"], 24)
        self.assertIsNone(counts["received_load"]["survival_rate"])
        rows[0].update(steps=250, terminated=False, survived=True)
        rows[1].update(steps=151, load_ticks=1)
        counts = summarize(rows, ["neutral"])["neutral"]
        self.assertEqual(counts["received_load"]["n"], 1)
        self.assertEqual(counts["matched_exposed_control"]["survivors"], 1)
        self.assertEqual(counts["loaded_minus_control_steps"], -99 / 24)

    def test_pair_and_axis_guards(self):
        rows = _grid()
        for bad in (
            rows[::2],
            rows + rows[:1],
            [{**rows[0], "preload_sha256": "other"}, *rows[1:]],
            [{**rows[0], "load_ticks": 1}, *rows[1:]],
        ):
            with self.assertRaises(ValueError):
                summarize(bad, ["neutral"])
        with self.assertRaises(ValueError):
            _trial("neutral", None, 999, 0.8, 0, 0, 0)
