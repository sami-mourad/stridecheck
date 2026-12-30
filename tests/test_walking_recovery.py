"""The walking recovery audit measures exposure separately from eligibility."""

import json
import unittest
from copy import deepcopy

import numpy as np

from stridecheck.delay.evaluate import episode
from stridecheck.walking import recovery as rc


def _neutral(state):
    return np.zeros(17)


def _series():
    # Synthetic switch pattern with a valid prefix and an eligible 3-tick response.
    return [
        [
            1 + (t // 20) % 2,
            0.04,
            (t + 1) * 0.006,
            0.1,
            1.0,
            0.9,
            rc.FORCE if rc.ONSET <= t < rc.ONSET + rc.TRANSIENT else 0.0,
        ]
        for t in range(rc.HORIZON)
    ]


class WalkingRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seeds = (51001,)
        cls.arms = ("neutral",)
        cls.rows = rc.run({"neutral": lambda lag: _neutral}, cls.seeds)

    def test_native_replay_records_force_despite_ineligibility(self):
        report = rc.summarize(json.loads(json.dumps(self.rows)), self.arms, self.seeds)
        self.assertEqual((report["starts"], report["branches"], report["eligible"]), (3, 9, 0))
        self.assertTrue(all(g["mean_step_delta"] is None for g in report["groups"]))
        for row in self.rows:
            if row["treatment"] == "sham":
                original = episode(_neutral, row["seed"], row["delay_ms"] // 20, 0)[0]
                self.assertEqual(row["trace_sha256"], original["trace_sha256"])
                self.assertFalse(row["exposed"])
            elif row["treatment"] == "transient":
                self.assertEqual(row["force_ticks"], 3)
                self.assertAlmostEqual(row["impulse_ns"], 2.7)
            else:
                self.assertEqual(row["force_ticks"], row["steps"] - rc.ONSET)

    def test_detects_malformed_grid_prefix_dose_and_ending(self):
        mutations = (
            lambda rows: rows.pop(),
            lambda rows: rows.append(rows[0]),
            lambda rows: rows[0].update(delay_ms=0.0),
            lambda rows: rows[0].update(terminated=False),
            lambda rows: rows[1].update(prefix_sha256="1" * 64),
            lambda rows: rows[1].update(first_issue_sha256="1" * 64),
            lambda rows: rows[1].update(initial_sha256="1" * 64),
            lambda rows: rows[1]["telemetry"][rc.ONSET].__setitem__(-1, 0),
            lambda rows: rows[1].update(eligible=True),
            lambda rows: rows[2].update(impulse_ns=12345.0),
            lambda rows: rows[2]["telemetry"][3].__setitem__(3, float("nan")),
        )
        for i, mutate in enumerate(mutations):
            rows = deepcopy(self.rows)
            mutate(rows)
            with self.subTest(i=i), self.assertRaises(ValueError):
                rc.summarize(rows, self.arms, self.seeds)

    def test_walking_screen_and_recent_tracking_are_distinct(self):
        data = _series()
        row = rc._metrics(data, False, "transient")
        self.assertTrue(row["walking"] and row["eligible"])
        self.assertEqual(row["status"], "maintained")
        for t in range(rc.ONSET - rc.WINDOW, rc.ONSET):
            data[t][3] = 0.31
        changed = rc._metrics(data, False, "transient")
        self.assertFalse(changed["eligible"])
        self.assertTrue(changed["walking"])
        self.assertEqual(changed["status"], "outside_before")

    def test_falls_on_transition_into_onset_after_one_tick_and_at_cap(self):
        for n, status, exposure in (
            (rc.ONSET, "not_reached", 0),
            (rc.ONSET + 1, "partial", 1),
            (rc.HORIZON, "maintained", 3),
        ):
            data = _series()[:n]
            data[-1][-2] = 0.5
            row = rc._metrics(data, True, "transient")
            self.assertEqual((row["status"], row["force_ticks"]), (status, exposure))
            self.assertFalse(row["survived"] or row["walking"] or row["final_band"])

    def test_ten_tick_dwell_after_loss_must_finish_before_deadline(self):
        self.assertEqual(rc._status(True, True, [True] * 13), ("maintained", None))
        self.assertEqual(rc._status(True, True, [False] * 43 + [True] * 10), ("recovered", 50))
        self.assertEqual(rc._status(True, True, [False] * 44 + [True] * 10), ("unrecovered", None))
