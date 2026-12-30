"""Seed-level inference, malformed pairs, exposure boundaries and checkpoint lineage."""

import tempfile
import unittest
from pathlib import Path

from stridecheck.analysis import analyze, bootstrap_median_ci, paired_grid, probe_series, read
from stridecheck.cli import digest, save


def trial(policy, seed, *, steps=8, push=0, onset=5):
    return dict(
        policy=policy,
        seed=seed,
        delay=0,
        delay_ms=0,
        friction=0.8,
        push_scale=push,
        pulse_start_tick=onset,
        push_tick=onset if push else -1,
        steps=steps,
        horizon=12,
        terminated=steps < 12,
        truncated=steps == 12,
        mean_reach_error=0.2,
        tracking_rmse=0.3,
        **{"return": 2 * steps},
    )


def fixture(path, seed, delta, *, clone=False):
    path.mkdir()
    save(
        path / "teacher.json",
        dict(seed=seed, steps=128, batch=4, horizon=16, updates=2, prior="disabled"),
    )
    (path / "teacher.msgpack").write_bytes(f"fixture {seed}".encode())
    save(
        path / "student_metrics.json",
        dict(
            rounds=[{}] * (1 if clone else 2),
            budgets=dict(teacher_queries=32, student_grad_steps=4),
        ),
    )
    rows = [
        trial(p, s, steps=8 + (delta if p == "student" and not clone else 0), push=u)
        for p in ("teacher", "neutral", "student")
        for s in (201, 202)
        for u in (0, 1)
    ]
    save(path / "episodes.json", rows)
    return path


class TestAnalysis(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.main = fixture(self.root / "seed0", 0, -1)

    def test_bootstrap_uses_training_seed_deltas(self):
        runs = [self.main, fixture(self.root / "b", 1, 1), fixture(self.root / "c", 2, 3)]
        report = analyze(runs)
        x = report["bootstrap"]["nominal"]["student_minus_teacher"]["steps"]
        self.assertEqual(x["per_training_seed"], {0: -1.0, 1: 1.0, 2: 3.0})
        self.assertEqual(x["median"], 1.0)
        self.assertEqual(x["ci95"], [-1.0, 3.0])
        self.assertEqual(x, bootstrap_median_ci(x["per_training_seed"]))
        self.assertEqual(report["worst_nominal_pair"]["delta_ticks"], -1)
        self.assertIsNone(bootstrap_median_ci({0: 4})["ci95"])
        with self.assertRaisesRegex(ValueError, "Repeated training seed"):
            analyze([self.main, self.main])

    def test_comparison_requires_matching_teacher(self):
        bc = fixture(self.root / "bc", 0, 0, clone=True)
        x = analyze([self.main], [bc])["runs"][0]["round_comparison"]
        self.assertTrue(x["matched_training_budgets"])
        self.assertEqual(x["aggregation_minus_bc"]["steps"], -1)
        sm = read(bc / "student_metrics.json")
        sm["budgets"]["student_grad_steps"] = 7
        save(bc / "student_metrics.json", sm)
        self.assertFalse(
            analyze([self.main], [bc])["runs"][0]["round_comparison"]["matched_training_budgets"]
        )
        (bc / "teacher.msgpack").write_bytes(b"unrelated")
        with self.assertRaisesRegex(ValueError, "same verified teacher"):
            analyze([self.main], [bc])

    def test_onset_is_exclusive_and_exposure_is_counted(self):
        rows = [
            trial(p, s, steps=n, push=u)
            for p in ("teacher", "neutral", "student")
            for s, n in enumerate((5, 6, 8, 12))
            for u in (0, 1)
        ]
        save(self.main / "episodes.json", rows)
        for x in analyze([self.main])["runs"][0]["push_recovery"]:
            self.assertEqual(
                [
                    x[k]
                    for k in (
                        "assigned",
                        "pre_push_dropped",
                        "exposed",
                        "fully_exposed",
                        "horizon_survivors",
                    )
                ],
                [4, 1, 3, 2, 1],
            )
            self.assertEqual(x["paired_controls"], 3)
        for row in rows:
            row["pulse_start_tick"] = 12
            row["push_tick"] = 12 if row["push_scale"] else -1
        save(self.main / "episodes.json", rows)
        self.assertIsNone(analyze([self.main])["runs"][0]["push_recovery"][0]["exposed_outcomes"])

    def test_rejects_bad_pairs_and_nonfinite_numbers(self):
        rows = read(self.main / "episodes.json")
        for bad in (
            rows[1:],
            rows + rows[:1],
            [{**rows[0], "command": [9]}] + rows[1:],
            [{**rows[0], "delay": 1}] + rows[1:],
        ):
            with self.assertRaises(ValueError):
                paired_grid(bad)
        for bad in ("NaN", "Infinity", "1e999"):
            (self.main / "episodes.json").write_text(bad)
            with self.assertRaises(ValueError):
                read(self.main / "episodes.json")

    def test_probe_requires_distinct_pairs_and_checkpoint_digest(self):
        rows = [trial(p, 81) for p in ("teacher", "neutral")]
        weights = self.main / "teacher.msgpack"
        report = dict(steps=128, checkpoint=digest(weights), episodes=rows)
        file = self.main / "probe_2.json"
        save(file, report)
        self.assertTrue(probe_series(self.main)[0]["verified_against_weights"])
        weights.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            probe_series(self.main)
        weights.unlink()
        self.assertFalse(probe_series(self.main)[0]["verified_against_weights"])
        for bad in [rows[:1], rows + rows[:1]]:
            save(file, {**report, "episodes": bad})
            with self.assertRaises(ValueError):
                probe_series(self.main)
