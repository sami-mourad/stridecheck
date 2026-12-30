"""An executable contract for the two budgets, matched resets and registered contrasts."""

import csv
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from scripts import release
from stridecheck.analysis import read
from stridecheck.cli import digest
from stridecheck.delay import paired, train

ROOT = Path(__file__).parents[1] / "results"
REFERENCE = ROOT / "paired"


class BudgetTests(unittest.TestCase):
    def test_identity_queue(self):
        fifo = train.Immediate(64)
        ticks = np.arange(64)
        inputs = np.random.default_rng(7).normal(size=(64, 47))
        self.assertFalse(fifo.lag.any())
        for _ in range(3):
            state, lead = fifo.project(inputs, ticks, None)
            np.testing.assert_array_equal(lead, ticks)
            np.testing.assert_array_equal(state, inputs)
            np.testing.assert_array_equal(fifo.issue(inputs[:, :17]), inputs[:, :17])
            fifo.reset(ticks % 2 == 0)
            ticks += 1

    def test_clean_learning_and_smoke_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "clean"
            for invalid in (dict(regime="invalid"), dict(regime="clean", mode="unaware")):
                with self.assertRaises(ValueError):
                    train.train(out, **invalid)
            train.train(out, regime="clean", points=(0, 2), threads=1)
            cfg, weights = train.load(out)
            self.assertEqual(cfg["lanes"], [64, 0, 0])
            m = read(out / "u000002/metrics.json")
            self.assertEqual((m["optimizer_steps"], m["forecast_steps"]), (16, 0))
            self.assertEqual(m["train_steps_by_delay"], [1024, 0, 0])
            self.assertTrue(weights[2].any())
            with self.assertRaisesRegex(ValueError, "smoke"):
                paired.run(out, out, Path(tmp) / "comparison")
            self.assertFalse((Path(tmp) / "comparison").exists())

    def test_same_seed_backend_pair(self):
        mjx = REFERENCE / "mjx-seed-0"
        cpu = REFERENCE / "seed-0"
        report, rows = paired.checked(mjx)
        self.assertEqual((report["backend"], report["seed"], len(rows)), ("mjx", 0, 360))
        changes = paired.diff(mjx, cpu)
        self.assertEqual((changes["changed_traces"], len(changes["walking_flips"])), (360, 58))
        conf = read(mjx / "plan.json")
        self.assertEqual(conf["plans"]["mixed"]["platform"]["plant"], "cpu")
        with (ROOT / "delay/learning.csv").open() as f:
            previous = next(
                row
                for row in csv.DictReader(f)
                if row["fit"] == "mjx-calibrated-0" and row["update"] == "640"
            )
        self.assertEqual(conf["fits"]["mixed"]["actor"], previous["actor_sha256"])

    def test_reject_crossed_training_designs(self):
        cfg = read(REFERENCE / "seed-0/plan.json")["plans"]
        paired.validate_plans(cfg)
        for field, value in [
            ("seed", 1),
            ("points", [0, 480]),
            ("mode", "unaware"),
            ("lanes", [64, 0, 0]),
            ("lr", 0.01),
            ("protocol", train.CLEAN_PROTOCOL),
            ("parity_sha256", "a" * 64),
        ]:
            bad = deepcopy(cfg)
            bad["mixed"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                paired.validate_plans(bad)

    def test_public_comparisons(self):
        with (ROOT / "delay/learning.csv").open() as f:
            actors = {
                row["fit"]: row["actor_sha256"]
                for row in csv.DictReader(f)
                if row["update"] == "640"
            }
        for s in range(3):
            out = REFERENCE / f"seed-{s}"
            rep, rows = paired.checked(out)
            self.assertEqual((rep["seed"], rep["backend"], len(rows)), (s, "native", 360))
            self.assertEqual(len(rep["contrasts"]), 9)
            plan = read(out / "plan.json")
            self.assertEqual(plan["fits"]["mixed"]["actor"], actors[f"native-calibrated-{s}"])
            for item in rep["contrasts"]:
                self.assertEqual(
                    item["mixed"] - item["clean"], len(item["gains"]) - len(item["losses"])
                )
                self.assertEqual(len(item["gains"]) + len(item["losses"]) + item["ties"], 20)
            self.assertEqual(paired.diff(out, out)["changed_traces"], 0)
        with self.assertRaisesRegex(ValueError, "different training seed"):
            paired.diff(REFERENCE / "seed-0", REFERENCE / "seed-1")

    def test_missing_duplicates_corrupt_labels_and_fingerprints(self):
        rows = read(REFERENCE / "seed-0/episodes.json")
        with self.assertRaisesRegex(ValueError, "Missing"):
            paired.index(rows[:-1])
        for delta in [
            dict(start_sha256="1" * 64),
            dict(walking=not rows[0]["walking"]),
            dict(pulse=1),
            dict(tracking_rmse=float("nan")),
            dict(switch_ticks=[1]),
            dict(arm="mixed"),
            dict(mode="advance"),
        ]:
            with self.assertRaises(ValueError):
                paired.index([{**rows[0], **delta}, *rows[1:]])

    def test_historical_trainer_and_rehearsal_reuse(self):
        current = read(REFERENCE / "seed-0/plan.json")["plans"]["mixed"]
        old = read(ROOT / "delay/plans.json")["native-calibrated-0"]
        key = "delay/train.py"
        self.assertNotEqual(current["source"][key], old["source"][key])
        self.assertEqual(current["source"][key], digest(train.__file__))
        jobs = dict(release.plan(Path("runs/test"), full=True))
        for s in range(3):
            fit = jobs[f"fit-native-calibrated-{s}"][2]
            score = jobs[f"pair-{s}"]
            self.assertEqual(fit, score[score.index("--mixed") + 1])
        self.assertIn("--parity", jobs["clean-mjx-0"])
        self.assertIn("runs/test/delay/mjx-calibrated-0", jobs["pair-mjx-0"])
        self.assertIn("runs/test/study/students", jobs["controlled"])
        self.assertIn("--verify", jobs["controlled-diff"])
