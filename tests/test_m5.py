"""Negative tests for telemetry, paired reductions, and the development boundary."""

import unittest
from itertools import product

import numpy as np

from stridecheck.stress import (
    DELAYS,
    FRICTIONS,
    HORIZON,
    LOADS,
    PROTOCOL,
    PUSHES,
    RULE,
    SIGNALS,
    STARTS,
    SWEEP,
    _hand_load,
    _metrics,
    _recovery,
    _trial,
    inspect_run,
)
from stridecheck.stress_analysis import _limit, analyze, combine
from stridecheck.world import CPUWorld


def _sample():
    trace = np.zeros((HORIZON, len(SIGNALS)))
    trace[:, 5:7] = 1
    return trace


def _paired_rows():
    return [
        dict(
            policy=name,
            seed=seed,
            friction=friction,
            delay_ms=delay * 20,
            push_scale=push,
            load_z_n=load,
            steps=250,
            survived=True,
            terminated=False,
            tracking_rmse=0.19,
            mean_reach_error=0.1,
            first_25_tracking_rmse=0.2,
            first_25_reach_m=0.12,
            load_ticks=100 if load else 0,
            loaded_tracking_rmse=0.19,
            loaded_mean_reach_error=0.1,
            recovery="maintained",
            mean_issued_delta=0.4,
            mean_applied_delta=0.4,
            mean_action_gap=0.0,
            dx_m=2,
            dy_m=0,
        )
        for name, seed, friction, delay, push, load in product(
            ("delay", "temporal"), STARTS, FRICTIONS, DELAYS, PUSHES, LOADS
        )
    ]


class MeasuredExposure(unittest.TestCase):
    def test_last_tick_fall_and_impulse_at_simultaneous_onset(self):
        trace = _sample()
        p = [0.8, 1, 1, 1, 35, -10, 150, 0]
        trace[150:153, :2] = p[4:6]
        trace[150:, 2] = -147
        trace[-1, 6] = 0.4
        r = _metrics(trace, p, 1, -147)
        self.assertFalse(r["survived"])
        self.assertEqual(r["load_impulse_z_ns"], -294)
        self.assertEqual(r["first_load_tick"], 150)
        np.testing.assert_allclose(r["push_impulse_xy_ns"], [2.1, -0.6])
        trace[[149, 150]] = trace[[150, 149]]
        with self.assertRaisesRegex(ValueError, "schedule"):
            _metrics(trace, p, 1, -147)

    def test_zero_force_and_no_carryover(self):
        a, b = CPUWorld(201), CPUWorld(201)
        try:
            a.state = a.state._replace(tick=150)
            b.state = b.state._replace(tick=150)
            self.assertTrue(_hand_load(a, -147))
            self.assertFalse(_hand_load(a, 0))
            a.step(np.zeros(17))
            b.step(np.zeros(17))
            np.testing.assert_array_equal(a.state.q, b.state.q)
            _hand_load(a, -147)
            self.assertFalse(np.any(b.data.xfrc_applied))
        finally:
            a.close()
            b.close()

    def test_recovery_requires_steady_precondition_and_dwell(self):
        band = np.ones(100, dtype=bool)
        self.assertEqual(_recovery(band, 30, True), ("maintained", None))
        band[32] = False
        self.assertEqual(_recovery(band, 30, True), ("recovered", 10))
        self.assertEqual(_recovery(band[:42], 30, True), ("unrecovered", None))
        band[29] = False
        self.assertEqual(_recovery(band, 30, True), ("outside_before", None))
        self.assertEqual(_recovery(band[:30], 30, True), ("unexposed", None))

    def test_only_development_starts(self):
        with self.assertRaisesRegex(ValueError, "Development"):
            _trial("neutral", None, 999, 0.8, 0, 0, 0)

    def test_roster_cannot_silently_drop_an_arm(self):
        plan = dict(
            protocol=PROTOCOL,
            starts=list(STARTS),
            rule=RULE,
            delays=list(DELAYS),
            signals=list(SIGNALS),
            roster=dict(
                models=dict(neutral="a" * 64, teacher="b" * 64, delay="c" * 64),
                teacher={"checkpoint": "b" * 64},
            ),
        )
        with self.assertRaisesRegex(ValueError, "roster"):
            inspect_run(plan, [], np.empty(0))


class PairedReduction(unittest.TestCase):
    def test_median_requires_distinct_complete_fits(self):
        def run(seed, checkpoint):
            plan = dict(
                roster=dict(
                    config=dict(seed=seed),
                    teacher=dict(transitions=196608),
                    student_seed=11 + seed,
                    models=dict(teacher=checkpoint, delay="D"),
                    student_protocol="v2",
                    budgets={},
                    full=True,
                ),
                delays=[0, 2],
            )
            return plan, [], analyze(_paired_rows(), ("delay", "temporal"), DELAYS)

        a, b, c = run(0, "a"), run(1, "b"), run(2, "c")
        result = combine([a, b, c])
        self.assertFalse(result["candidate_for_review"])
        self.assertEqual(result["median_pp"], 0)
        for bad in ([a, a, c], [a, b], [a, b, run(2, "a")]):
            with self.assertRaises(ValueError):
                combine(bad)

    def test_gate_counts_all_assigned_and_guards_nominal(self):
        rows = _paired_rows()
        weak = [r for r in rows if r["policy"] == "temporal" and r["delay_ms"] == 40]
        for r in weak[:3]:
            r.update(steps=20, terminated=True, survived=False, load_ticks=0)
        report = analyze(rows, ("delay", "temporal"), DELAYS)
        p = report["paired"]["delay_minus_temporal"]["40"]
        self.assertTrue(report["development_screen"])
        self.assertEqual(p["survival_pp"], 12.5)
        self.assertEqual(p["early_complete_pairs"], 21)
        for r in rows:
            if r["policy"] == "delay" and r["delay_ms"] == 0:
                r["tracking_rmse"] = 0.24
        self.assertFalse(analyze(rows, ("delay", "temporal"), DELAYS)["development_screen"])
        with self.assertRaisesRegex(ValueError, "Incomplete delay"):
            analyze(rows[:-1], ("delay", "temporal"), DELAYS)

    def test_no_interpolation_when_robustness_is_nonmonotone(self):
        data = {str(20 * d): dict(survival_rate=0.5) for d in SWEEP}
        self.assertEqual(_limit(data), dict(delay_ms=80, lower_bound=True))
        data["40"]["survival_rate"] = 0.4
        self.assertEqual(_limit(data), dict(delay_ms=20, lower_bound=False))
        data["0"]["survival_rate"] = 0
        self.assertIsNone(_limit(data)["delay_ms"])
