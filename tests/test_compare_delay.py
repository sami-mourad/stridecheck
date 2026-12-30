"""Synthetic complete delay scores exercise pairing without refitting PPO."""

import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import compare_delay as diff
from stridecheck.cli import digest, save
from stridecheck.delay import evaluate, train


def plan(backend):
    gpu = backend == "mjx"
    return dict(
        points=list(train.POINTS),
        arm="tracking",
        mode="calibrated",
        batch=64,
        horizon=8,
        seed=0,
        threads=2 if gpu else 6,
        noise=0.27,
        lr=0.09,
        reference=train.PLAN,
        protocol=train.PROTOCOL,
        backend=backend,
        source=train.sources(backend),
        parity_sha256="3" * 64 if gpu else None,
        lanes=[16, 16, 32],
        delays_ms=[0, 20, 40],
        epochs=4,
        minibatch=256,
        gamma=0.98,
        gae=0.95,
        clip=0.2,
        platform=dict(
            optimizer="cpu",
            forecast="native-cpu",
            device="example" if gpu else "cpu",
            plant="gpu" if gpu else "cpu",
        ),
    )


class CompareDelay(unittest.TestCase):
    label = "native-calibrated-0"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.score = base / "score"
        self.score.mkdir()
        self.reference = base / "episodes.csv"
        self.cfg = plan("native")
        self.rows = []
        for split, policy, u, d, p, seeds in evaluate.schedule(self.cfg):
            for s in seeds:
                self.rows.append(
                    dict(
                        split=split,
                        policy=policy,
                        update=u,
                        seed=s,
                        lag=d,
                        pulse=p,
                        delay_ms=20 * d,
                        steps=250,
                        terminated=False,
                        truncated=True,
                        start_sha256=f"{s:064x}",
                        trace_sha256="a" * 64,
                        pulse_ticks=p * 3,
                        impulse_ns=p * 0.1,
                        progress_m=1.8,
                        tracking_rmse=0.2,
                        reach=0.25,
                        switches=4,
                        switch_ticks=[25, 70, 120, 150],
                        slip=0.1,
                        contact=0.99,
                        gap=d * 0.1,
                        walking=True,
                        **{"return": 12.0},
                    )
                )
        self.rows[0].update(progress_m=1.0, walking=False)
        self.prior = [dict(fit=self.label, **{k: r[k] for k in diff.FIELDS}) for r in self.rows]
        self.write_score(plan("mjx"))

    def write_score(self, cfg):
        save(self.score / "episodes.json", self.rows)
        save(
            self.score / "summary.json",
            dict(
                protocol=evaluate.PROTOCOL,
                plan=cfg,
                fit_sha256="4" * 64,
                source=digest(evaluate.__file__),
                previous_sha256=digest(evaluate.DATA / "previous.json"),
                groups=evaluate.summarize(self.rows, cfg),
            ),
        )
        hashes = {k: digest(self.score / k) for k in ("episodes.json", "summary.json")}
        save(self.score / "manifest.json", dict(protocol=evaluate.PROTOCOL, sha256=hashes))

    def compare(self):
        save(self.reference.with_name("plans.json"), {self.label: self.cfg})
        with self.reference.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.prior[0]))
            w.writeheader()
            w.writerows(reversed(self.prior))
        return diff.compare(self.label, self.score, self.reference)

    def test_cross_backend_reordered_grid(self):
        result = self.compare()
        self.assertTrue(result["exact_csv_fields"])
        self.assertTrue(result["backend_changed"])
        self.assertEqual(result["changed_sources"], ["delay/mjx.py"])
        self.assertEqual(result["train_steps"], 327680)
        self.assertEqual(result["optimizer_steps_per_network"], 5120)
        self.assertEqual(result["episodes"], 565)
        self.write_score(self.cfg)
        self.assertFalse(self.compare()["backend_changed"])

    def test_paired_flips_and_deltas(self):
        self.prior[0].update(progress_m=1.5, walking=True)
        self.prior[1].update(steps=80, terminated=True, truncated=False, walking=False)
        result = self.compare()
        self.assertEqual(result["groups"][0]["lost"], [81])
        self.assertEqual(result["groups"][0]["gained"], [82])
        self.assertEqual(result["max_abs_delta"]["progress_m"], 0.5)
        self.assertEqual(result["max_abs_delta"]["steps"], 170)
        self.assertFalse(result["exact_csv_fields"])

    def test_trace_drift_fails_strict_mode(self):
        self.prior[0].update(trace_sha256="b" * 64)
        result = self.compare()
        self.assertEqual(result["trace_differences"], 1)
        self.assertEqual(result["walking_flips"], [])
        argv = [
            "compare",
            self.label,
            str(self.score),
            "--reference",
            str(self.reference),
            "--require-exact",
        ]
        with (
            patch.object(sys, "argv", argv),
            redirect_stdout(io.StringIO()),
            self.assertRaises(SystemExit) as exited,
        ):
            diff.main()
        self.assertEqual(exited.exception.code, 1)

    def test_roster_budget_and_integrity(self):
        for bad in (
            {"fit": "other"},
            self.prior[1],
            {"start_sha256": "5" * 64},
            {"contact": float("nan")},
            {"steps": 0},
        ):
            with (
                self.subTest(bad=bad),
                patch.dict(self.prior[0], bad),
                self.assertRaises(ValueError),
            ):
                self.compare()
        for bad in ({"seed": 1}, {"mode": "unaware"}, {"batch": 128}, {"points": [0, 640]}):
            with self.subTest(bad=bad), patch.dict(self.cfg, bad), self.assertRaises(ValueError):
                self.compare()
        (self.score / "episodes.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "Artifact mismatch"):
            self.compare()
