"""Test CPU reconciliation and fail closed on damaged or mismatched probe records."""

import csv
import tempfile
import unittest
from pathlib import Path
from shutil import copytree

from scripts import release
from stridecheck.analysis import read
from stridecheck.cli import digest, save
from stridecheck.delay import backend_audit as audit

PAIRS = release.ROOT / "results" / "paired"
DATA = PAIRS / "backends"


class BackendAuditTests(unittest.TestCase):
    def test_recount(self):
        doc = audit.checked(PAIRS, DATA)
        self.assertEqual([s["flips"] for s in doc["per_seed"]], [58, 44, 85])
        self.assertEqual((doc["changed_walks"], doc["changed_traces"]), (187, 1080))
        self.assertEqual(doc["identical_input_steps"], 24576)
        self.assertEqual(doc["over_limit"], 23)
        for arm in doc["early_updates"]:
            events = arm["first_events"]
            hit = events["same_input_velocity"]
            self.assertEqual(hit["tick"], events["reward"]["tick"])
            self.assertEqual(hit["tick"] + 1, events["applied"]["tick"])
            self.assertEqual(hit["update"], arm["first_actor_difference"])
        self.assertEqual([s["over_limit"] for s in doc["solver_sweep"]], [6, 6, 0, 0])
        self.assertFalse(any(s["mjx_same_actor"] for s in doc["longer_native_search"]))
        for b, gains in [("native", [0, 1, 5]), ("mjx", [0, -1, 0])]:
            self.assertEqual(doc["calibrated"][b][-1]["interaction_by_seed"], gains)

    def test_mismatched_histories(self):
        with (DATA / "training.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        probe = read(DATA / "prefix.json")
        for bad in (rows[:-1], rows + [rows[0]], [dict(rows[0], mjx_kl=999), *rows[1:]]):
            with self.assertRaises(ValueError):
                audit.check_training(bad, probe)
        probe["cases"][0]["updates"][0]["over_limit"] = 513
        with self.assertRaisesRegex(ValueError, "probe count"):
            audit.check_training(rows, probe)

    def test_rehashed_incomplete_controls(self):
        for filename, key in [("solver.json", "rows"), ("longer.json", "cases")]:
            with self.subTest(filename), tempfile.TemporaryDirectory() as tmp:
                out = copytree(DATA, Path(tmp) / "audit")
                doc = read(out / filename)
                doc[key].pop()
                save(out / filename, doc)
                with self.assertRaisesRegex(ValueError, "Artifact mismatch"):
                    audit.checked(PAIRS, out)
                manifest = read(out / "manifest.json")
                manifest["sha256"][filename] = digest(out / filename)
                save(out / "manifest.json", manifest)
                with self.assertRaisesRegex(ValueError, "sweep|intervention"):
                    audit.checked(PAIRS, out)

    def test_full_campaign(self):
        jobs = dict(release.plan(Path("runs/campaign"), full=True))
        order = list(jobs)
        for s in range(3):
            self.assertLess(order.index(f"pair-{s}"), order.index(f"cross-plant-{s}"))
            self.assertLess(order.index(f"pair-mjx-{s}"), order.index(f"cross-plant-{s}"))
            self.assertLess(order.index(f"cross-plant-{s}"), order.index("prefix"))
            for key in [
                f"clean-{s}",
                f"clean-mjx-{s}",
                f"fit-native-calibrated-{s}",
                f"mixed-mjx-{s}" if s else "fit-mjx-calibrated-0",
            ]:
                args = jobs[key]
                self.assertEqual(args[args.index("--threads") + 1], "4")
        self.assertLess(order.index("longer-search"), order.index("backend-audit"))
        self.assertLess(order.index("backend-audit"), order.index("backend-check"))
