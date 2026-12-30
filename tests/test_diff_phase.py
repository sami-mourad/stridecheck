"""Synthetic paired reruns exercise comparisons without optimizing an actor."""

import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import diff_phase as diff
from stridecheck.cli import digest, save
from stridecheck.phase.evaluation import _schedule, summarize


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class DiffPhase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.score = base / "score"
        self.score.mkdir()
        self.reference = base / "episodes.csv"
        config = dict(
            points=[0, 1],
            batch=8,
            horizon=32,
            ticks_per_decision=10,
            mode="compact",
            arm="tracking",
            seed=2,
            noise=0.01,
            threads=4,
            platform={"host": "rerun"},
        )
        save(
            base / "plans.json",
            {"demo": {**config, "threads": 1, "platform": {"host": "original"}}},
        )
        rows = []
        for split, policy, u, condition, seeds in _schedule(config, False, False):
            for seed in seeds:
                rows.append(
                    {
                        **dict.fromkeys(diff.METRICS, 0),
                        **dict.fromkeys(diff.HASHES, "a" * 64),
                        "split": split,
                        "policy": policy,
                        "update": u,
                        "condition": condition,
                        "seed": seed,
                        "arm": "tracking",
                        "mode": "compact",
                        "fit_seed": 2,
                        "train_steps": 2560 * max(u, 0),
                        "optimizer_steps": 4 * max(u, 0),
                        "steps": 90,
                        "slip_m_s": None,
                        "friction": 0.8,
                        "delay_ms": 0,
                        "pulse": 0,
                        "pulse_start_tick": 52,
                        "terminated": True,
                        "truncated": False,
                        "walking": False,
                    }
                )
        save(self.score / "summary.json", summarize(rows, config))
        save(self.score / "episodes.json", rows)
        write_csv(self.score / "episodes.csv", rows)
        (self.score / "progression.png").write_bytes(b"synthetic")
        hashes = {p.name: digest(p) for p in self.score.iterdir()}
        save(self.score / "manifest.json", dict(protocol=diff.PROTOCOL, sha256=hashes))
        self.rows = [{"fit": "demo", **r} for r in reversed(rows)]

    def report(self):
        write_csv(self.reference, self.rows)
        return diff.compare("demo", self.score, self.reference)

    def test_pair_order_host_threads_and_manifest(self):
        self.assertTrue(self.report()["exact_csv_fields"])
        (self.score / "episodes.csv").write_text("corrupt")
        with self.assertRaisesRegex(ValueError, "Artifact mismatch"):
            self.report()

    def test_trace_alone_prevents_exact_match(self):
        self.rows[0]["trace_sha256"] = "b" * 64
        report = self.report()
        self.assertEqual(report["trace_differences"], 1)
        self.assertFalse(report["exact_csv_fields"])
        argv = [
            "diff",
            "demo",
            str(self.score),
            "--reference",
            str(self.reference),
            "--require-exact",
        ]
        with (
            patch.object(sys, "argv", argv),
            redirect_stdout(io.StringIO()),
            self.assertRaises(SystemExit) as fail,
        ):
            diff.main()
        self.assertEqual(fail.exception.code, 1)

    def test_discordant_screen_and_metric_deltas(self):
        self.rows[0].update(walking=True, tracking_rmse=0.18, slip_m_s=0.15)
        report = self.report()
        self.assertFalse(report["walking_flips"][0]["now_walking"])
        self.assertEqual(report["max_abs_delta"]["tracking_rmse"], 0.18)
        self.assertEqual(report["missing_deltas"], {"slip_m_s": 1})

    def test_wrong_settings_controller_and_grid(self):
        for change in (
            {"arm": "task"},
            {"start_sha256": "b" * 64},
            {"optimizer_steps": 99},
            {"seed": 90},
            {"fit": "other"},
            self.rows[1],
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                with patch.dict(self.rows[0], change):
                    self.report()
        save(self.reference.with_name("plans.json"), {"demo": {"noise": 0.1}})
        with self.assertRaisesRegex(ValueError, "training settings"):
            self.report()
