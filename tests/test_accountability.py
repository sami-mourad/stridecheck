"""The M3 release must reject a broken mask, a broken pairing or an invented history path."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from stridecheck.accountability import core

ROOT = Path(__file__).resolve().parents[1]
CMD = [sys.executable, str(ROOT / "scripts/run_m3.py")]


class Accountability(unittest.TestCase):
    def test_recount(self):
        report, pairs = core.analyze(core.published(ROOT))
        self.assertEqual((len(pairs), report["intervention_pairs"]), (160, 3200))
        self.assertEqual(report["teacher_trials"], 160)
        self.assertFalse(report["release_qualified"])
        final = [
            r
            for r in report["contrasts"]
            if r["contrast"] == "critic-only minus blind"
            and r["update"] == 512
            and r["condition"] == "nominal"
        ][0]
        self.assertEqual((final["longer"], final["steps"]), (5, 111.4))
        self.assertLess(final["progress"], 0)
        self.assertEqual(
            report["first_public_difference_tick"], {"0v20_ms": 1, "0v40_ms": 1, "20v40_ms": 2}
        )

    def test_duplicate_or_unequal_grid(self):
        for key, value in (
            ("steps", 122),
            ("checkpoint", "a" * 64),
            ("start_sha256", "b" * 64),
            ("tracking", float("nan")),
        ):
            x = core.published(ROOT)
            x["trials"][1][key] = value
            with self.assertRaises(ValueError):
                core.analyze(x)
        x = core.published(ROOT)
        x["trials"].append(x["trials"][-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            core.analyze(x)
        x = core.published(ROOT)
        x["access"]["points"][0]["gradients"] += 1
        with self.assertRaisesRegex(ValueError, "budget"):
            core.analyze(x)

    def test_mask_and_encoder_fail_closed(self):
        for arm, field in [("blind", "value"), ("critic-only", "mu"), ("critic-only", "latent")]:
            x = core.published(ROOT)
            probe = next(r for r in x["interventions"] if r["arm"] == arm)
            probe[field][-1] = 1e-8
            with self.assertRaisesRegex(ValueError, "leaked"):
                core.analyze(x)
        x = core.published(ROOT)
        x["architecture"]["mlp"]["perturbations"][14]["action_max_abs"] = 0.1
        with self.assertRaisesRegex(ValueError, "frame"):
            core.analyze(x)
        x = core.published(ROOT)
        x["fifo"][0]["public_max_abs"][0] = 1
        with self.assertRaisesRegex(ValueError, "visibility"):
            core.analyze(x)

    def test_delay_row_activity_and_drift(self):
        data = core.published(ROOT)
        latest = data["interventions"][3]
        latest["private_rows"]["critic"]["second_moment"][6] = 1e-15
        with self.assertRaisesRegex(ValueError, "optimizer activity"):
            core.analyze(data)
        latest["private_rows"]["critic"]["second_moment"][6] = 0.0
        latest["private_rows"]["actor"]["row_sha256"][6] = "a" * 64
        with self.assertRaisesRegex(ValueError, "weights changed"):
            core.analyze(data)

    def test_delivery_in_cpuworld(self):
        import numpy as np

        from stridecheck.accountability.probes import fifo_probe, intervention_batch

        self.assertEqual(core._fifo(fifo_probe())["20v40_ms"], 2)
        public, private = intervention_batch(core.LEVELS)
        self.assertEqual(public.shape, (400, 63))
        np.testing.assert_array_equal(public[::2], public[1::2])
        np.testing.assert_array_equal(
            private[::2] != private[1::2], np.tile(np.eye(8, dtype=bool), (25, 1))
        )

    def test_detect_rehashed_change(self):
        with tempfile.TemporaryDirectory() as root:
            d = Path(root)
            core.write_report(d, core.published(ROOT), "recount")
            core.verify_output(d)
            p = d / "report.json"
            core.save(p, dict(core.read(p), release_qualified=True))
            with self.assertRaisesRegex(ValueError, "Changed M3"):
                core.verify_output(d)
            m = d / "manifest.json"
            doc = core.read(m)
            doc["sha256"]["report.json"] = core.digest(p)
            core.save(m, doc)
            with self.assertRaisesRegex(ValueError, "Report differs"):
                core.verify_output(d)

    def test_command_contract(self):
        with tempfile.TemporaryDirectory() as root:
            d = Path(root) / "m3"
            trial = subprocess.run(
                [*CMD, d, "--train", "--smoke"], capture_output=True, text=True, check=True
            )
            self.assertIn("768 transitions each", trial.stdout)
            self.assertEqual(trial.stdout.count("run_m2.py"), 4)
            self.assertIn("--critic-only", trial.stdout)
            self.assertIn("--blind", trial.stdout)
            self.assertFalse(d.exists())
            code = [*CMD, d, "--execute"]
            subprocess.run(code, check=True, capture_output=True)
            for file, sha in core.read(d / "manifest.json")["sha256"].items():
                self.assertEqual(core.digest(d / file), sha)
            with (d / "paired.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 160)
            self.assertEqual(json.loads((d / "report.json").read_text())["training_seed"], 0)
            self.assertNotEqual(subprocess.run(code, capture_output=True).returncode, 0)
            subprocess.run(
                [sys.executable, "-I", "-S", ROOT / "results/accountability/check.py"],
                check=True,
                capture_output=True,
            )
