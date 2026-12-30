"""No training or final starts are needed for these protocol checks."""

import unittest

import mujoco
import numpy as np

from stridecheck.gait import (
    POLICIES,
    SEEDS,
    _checks,
    _contacts,
    _episode,
    _summary,
    _switches,
    _walking,
    cpg,
    qualify,
)
from stridecheck.world import REST, CPUWorld, _torque


class Gait(unittest.TestCase):
    def test_cpg_layout_and_bounds(self):
        env = CPUWorld(81)
        m = env.model
        for side, hip in (("right", 10), ("left", 14)):
            for j, suffix in enumerate(("hip_pitch", "knee", "ankle"), hip):
                joint = m.joint(f"{side}_{suffix}")
                self.assertEqual(m.actuator_trnid[j, 0], joint.id)
                np.testing.assert_array_equal(joint.axis, [0, 1, 0])
        tape = np.stack([cpg(i) for i in range(125)])
        np.testing.assert_array_equal(tape[0], np.zeros(17))
        np.testing.assert_allclose(tape[25:75], tape[75:], atol=1e-14)
        np.testing.assert_allclose(tape[25:75, 10:13], tape[50:100, 14:17], atol=1e-14)
        np.testing.assert_allclose(tape[:, 10:13].sum(axis=1), 0, atol=1e-14)
        self.assertLess(np.abs(tape).max(), 1)
        targets = REST + 0.38 * tape
        self.assertTrue((targets >= m.jnt_range[1:, 0]).all())
        self.assertTrue((targets <= m.jnt_range[1:, 1]).all())
        q = env.state.q.copy()
        q[7:] = REST
        ctrl = _torque(q, env.state.v, cpg(25), env.state.params, np)
        self.assertLess(ctrl[10], 0)
        self.assertGreater(ctrl[14], 0)

    def test_kinematic_travel_contact_side_and_slip_units(self):
        env = CPUWorld(81)
        feet = {env.model.body("right_foot").id: 1, env.model.body("left_foot").id: 2}
        floor = env.model.geom("floor").id
        # Exact target poses isolate axis sign and heel/toe detection from dynamic performance.
        env.data.qpos[2] = 0.91
        env.data.qvel[0] = 0.15
        for t, expected in ((25, 0), (37, 1), (50, 0), (62, 2)):
            env.data.qpos[7:] = REST + 0.38 * cpg(t)
            mujoco.mj_forward(env.model, env.data)
            mask, speed = _contacts(env, feet, floor)
            self.assertEqual(mask, expected)
            if mask:
                self.assertAlmostEqual(speed, 0.15)
            else:
                self.assertIsNone(speed)
                self.assertEqual(env.data.body("right_foot").xpos[0] > 0, t == 25)

    def test_support_debounce_and_screen(self):
        self.assertEqual(_switches([1] * 3 + [3, 0, 2, 2] + [1] * 3 + [2] * 3), [11])
        row = dict(
            truncated=True,
            support_switches=4,
            switch_ticks=[50, 100, 150, 200],
            progress_m=1.5,
            command=[0.5, 0, 0],
            contact_fraction=0.99,
            slip_m_s=0.01,
            tracking_rmse=0.2,
        )
        self.assertTrue(_walking(row))
        for change in (
            dict(support_switches=0),
            dict(progress_m=0),
            dict(slip_m_s=0.3),
            dict(truncated=False),
            dict(switch_ticks=[5, 12, 15, 20]),
        ):
            self.assertFalse(_walking({**row, **change}))

    def test_development_physics_and_commands(self):
        nominal = _episode("nominal", 81, "neutral", None)
        straight = _episode("straight", 81, "neutral", None)
        self.assertNotEqual(nominal["command"], straight["command"])
        self.assertEqual(straight["command"], [0.5, 0, 0])
        self.assertEqual(straight["contact_masks"], nominal["contact_masks"])
        self.assertAlmostEqual(straight["progress_m"], straight["dx_m"])
        self.assertEqual(len(nominal["contact_masks"]), nominal["steps"])
        self.assertNotEqual(nominal["truncated"], nominal["terminated"])

    def test_pairs_ties_and_independence(self):
        template = _episode("nominal", 81, "neutral", None)
        rows = [{**template, "seed": s, "policy": p} for s in SEEDS for p in POLICIES]
        paired = _summary(rows)
        self.assertEqual(paired["teacher_minus_neutral"]["steps"], 0)
        self.assertFalse(_checks(paired, paired)["longer_than_cpg"])
        with self.assertRaises(ValueError):
            _summary([row for row in rows if row["policy"] != "cpg"])
        with self.assertRaises(ValueError):
            _summary([*rows[:-1], {**rows[-1], "command": [0.1, 0.1, 0]}])
        with self.assertRaises(ValueError):
            qualify([{"training_seed": 0, "checkpoint": "duplicate"}] * 3)
