"""Regression and negative controls for the walking controller's lag intervention."""

import copy
import json
import unittest

import numpy as np

from stridecheck.delay.control import Controller
from stridecheck.delay.evaluate import episode, prior
from stridecheck.walking import information as info
from stridecheck.world import CPUWorld


class WalkingInformation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = prior(0)
        cls.seeds = (1001,)
        cls.rows = json.loads(json.dumps(info.run(cls.weights, cls.seeds), allow_nan=False))

    def test_matched_teacher_and_crossed_outcomes(self):
        report = info.summarize(self.rows[::-1], self.seeds)
        self.assertEqual(report["episodes"], 9)
        self.assertEqual(report["diagonal_trials"], 3)
        self.assertEqual(report["intervention_pairs"], 1500)
        for row, cell in zip(self.rows, report["cells"], strict=True):
            self.assertEqual(row["assumed_ms"], cell["assumed_ms"])
            self.assertEqual(row["delay_ms"], cell["delay_ms"])
            d = row["lag"]
            if row["assumed_ms"] == row["delay_ms"]:
                original = Controller(self.weights, d, "calibrated")
                control = episode(original, 1001, d, 0)[0]
                self.assertEqual(row["trace_sha256"], control["trace_sha256"])
                self.assertEqual(cell["max_abs_action_delta"], 0)
                self.assertTrue(row["walking"])
            else:
                self.assertGreater(cell["mean_abs_action_delta"], 0)
            self.assertEqual(cell["walking"] - 1, len(cell["gains"]) - len(cell["losses"]))
        unaware = next(r for r in self.rows if r["delay_ms"] == 40 and r["assumed_ms"] == 0)
        self.assertLess(unaware["steps"], unaware["probes"]["ticks"])
        self.assertEqual(
            unaware["trace_sha256"],
            episode(Controller(self.weights, 2, "unaware"), 1001, 2, 0)[0]["trace_sha256"],
        )

    def test_assumed_queue_uses_issued_history_even_when_physical_lag_is_zero(self):
        world = CPUWorld(1001, 0.8, 0, 250, push_scale=0)
        self.addCleanup(world.close)
        audit = info._Audit(self.weights, 0)
        other = Controller(self.weights, 2, "calibrated")
        issued = [np.zeros(17), np.zeros(17)]
        for _ in range(8):
            state = world.state
            guessed = info._label(state, 2)
            self.assertEqual(guessed.params[7], 2)
            self.assertEqual(state.params[7], 0)
            # Replace the shadow controller's last two commands with the factual ones.
            other.queue.clear()
            other.queue.extend(u[None, :] for u in issued[-2:])
            expected = other(guessed)
            np.testing.assert_array_equal(audit.query(state, 2), expected)
            np.testing.assert_array_equal(audit.query(guessed, 2), expected)
            issued.append(audit(state))
            world.step(issued[-1])
        with self.assertRaisesRegex(ValueError, "history"):
            audit(world.state._replace(last=np.zeros(17)))

    def test_grid_and_evidence_checks(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                info.summarize(rows, self.seeds)
        with self.assertRaises(ValueError):
            info.summarize(self.rows, (1001, 1001))
        for field, replacement in [
            ("delay_ms", 20),
            ("assumed_ms", 2),
            ("walking", False),
            ("start_sha256", "a" * 64),
            ("pulse_ticks", 3),
        ]:
            rows = copy.deepcopy(self.rows)
            rows[0][field] = replacement
            with self.subTest(field=field), self.assertRaises(ValueError):
                info.summarize(rows, self.seeds)
        for field, replacement in [
            ("reference_trace_sha256", "b" * 64),
            ("ticks", 249),
            ("mean_abs", float("nan")),
            ("max_abs", 3),
            ("peak_tick", 250),
            ("peak_motor", 17),
        ]:
            rows = copy.deepcopy(self.rows)
            rows[1]["probes"][field] = replacement
            with self.subTest(field=field), self.assertRaises(ValueError):
                info.summarize(rows, self.seeds)
