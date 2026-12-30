"""Test the hand-load experiment independently of M4 training and private weights."""

import csv
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from stridecheck.cli import digest, save
from stridecheck.recovery.evidence import _rows, recount
from stridecheck.recovery.experiment import _run_state, pairs, summarize
from stridecheck.recovery.protocol import (
    ACTION,
    DWELL,
    FORCE,
    ONSET,
    SCRIPT,
    STUDENTS,
    TRANSIENT,
    apply_load,
    assignments,
    check_trace,
    classify,
    fingerprint,
    fork,
    roll,
)
from stridecheck.stress import _hand_load
from stridecheck.student import History
from stridecheck.world import CPUWorld

REFERENCE = Path(__file__).resolve().parents[1] / "results" / "recovery"


class Recovery(unittest.TestCase):
    def test_classify_requires_loss_and_full_post_release_dwell(self):
        band = np.ones(TRANSIENT + DWELL, dtype=bool)
        self.assertEqual(classify(True, band), ("maintained", None))
        self.assertEqual(classify(False, band), ("outside_before", None))
        self.assertEqual(classify(True, band[:2]), ("partial", None))
        band[0] = False
        self.assertEqual(classify(True, band), ("recovered", 10))
        self.assertEqual(classify(True, band[:-1]), ("unrecovered", None))
        deadline = np.r_[np.zeros(TRANSIENT + 40, bool), np.ones(10, bool)]
        self.assertEqual(classify(True, deadline), ("recovered", 50))
        self.assertEqual(classify(True, np.r_[False, deadline]), ("unrecovered", None))

    def test_fork_copies_integration_and_preserves_inflight_actions(self):
        env, context = CPUWorld(202, 0.8, 2), History()
        for n in range(16):
            context.append(env.observe()[0])
            env.step(SCRIPT * n / 16)
        original = fingerprint(env, context)
        other, frames = fork(env, context)
        self.assertEqual(fingerprint(other, frames), original)
        trace = roll(other, frames, lambda x: np.zeros(17), 4, 3)
        np.testing.assert_array_equal(trace[:2, -17:], np.array(env.fifo))
        np.testing.assert_array_equal(trace[:, ACTION], 0)
        np.testing.assert_array_equal(trace[:, 0], [FORCE, FORCE, FORCE, 0])
        self.assertAlmostEqual(trace[:, 0].sum() * 0.02, -8.82)
        self.assertEqual(fingerprint(env, context), original)
        self.assertNotEqual(fingerprint(other, frames), original)
        trace[3, 0] = FORCE
        with self.assertRaisesRegex(ValueError, "force"):
            check_trace(trace, 4, 3)

    def test_same_wrench_as_original_then_release(self):
        env = CPUWorld(201)
        env.state = env.state._replace(tick=ONSET)
        self.assertTrue(_hand_load(env, FORCE))
        expected = env.data.xfrc_applied.copy()
        apply_load(env, 0)
        np.testing.assert_array_equal(env.data.xfrc_applied, 0)
        apply_load(env, FORCE)
        np.testing.assert_array_equal(env.data.xfrc_applied, expected)

    def test_no_mission_recipient_is_a_valid_outcome(self):
        cell = list(assignments())[1]
        actors = {arm: lambda x: SCRIPT for arm in STUDENTS}
        traces = {}
        prefix, rows = _run_state(cell, "s", actors, traces, None)
        self.assertTrue(prefix["eligible"])
        self.assertEqual(len(rows), 6)
        failed = [
            dict(c, reached=False, eligible=False)
            for c in assignments()
            if c["cohort"] == "mission"
        ]
        report, tables = summarize({"models": {}}, [prefix, *failed], rows)
        self.assertEqual((report["mission_attempts"], report["mission_reached"]), (24, 0))
        for c in report["contrasts"]:
            if c["cohort"] == "mission":
                self.assertIsNone(c["difference_in_effects_ticks"])
                self.assertEqual(c["states"], 0)
        self.assertEqual([r["difference_in_effects_ticks"] for r in tables["paired"]], [0, 0])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            list(pairs(rows[:-1]))
        bad = [*rows[:-1], dict(rows[-1], history_sha256="stale")]
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            list(pairs(bad))
        _, replay = _run_state(cell, "s", {}, {}, traces)
        self.assertEqual(replay, rows)
        traces["s_delay_transient"][0, 1] += 0.02
        with self.assertRaisesRegex(ValueError, "replay"):
            _run_state(cell, "s", {}, {}, traces)

    def test_reference_recounts_and_matches_original_mission(self):
        report = recount(REFERENCE)
        self.assertEqual((report["states"], report["branches"], report["exposed"]), (15, 90, 60))
        self.assertEqual(report["eligible_states"], 12)
        primary = next(
            c
            for c in report["contrasts"]
            if (c["cohort"], c["delay_ms"], c["treatment"]) == ("stance", 40, "transient")
        )
        self.assertEqual(primary["difference_in_effects_ticks"], 4)
        self.assertEqual((primary["delay_recovered"], primary["delay_survivors"]), (6, 1))
        # The same student resuming its own prefix must reproduce the previous assignment.
        with (REFERENCE.parent / "research" / "stress.csv").open(encoding="utf-8-sig") as stream:
            old = {
                (r["policy"], r["seed"], r["friction"], r["push_scale"], r["load_z_n"]): r
                for r in csv.DictReader(stream)
                if r["policy"] in STUDENTS and r["delay_ms"] == "40"
            }
        self.assertEqual(len(old), 48)
        branches = {
            (r["id"], r["treatment"]): r
            for r in _rows(REFERENCE, "episodes")
            if r["policy"] == r["donor"]
        }
        for p in _rows(REFERENCE, "prefixes"):
            if p["cohort"] != "mission":
                continue
            for treatment, z in (("control", "0"), ("sustained", "-147")):
                previous = old.pop((p["donor"], p["seed"], p["friction"], p["push"], z))
                response = branches.get((p["id"], treatment), {})
                self.assertEqual(
                    int(previous["steps"]), int(p["prefix_steps"]) + int(response.get("steps", 0))
                )
                self.assertEqual(int(previous["load_ticks"]), int(response.get("loaded_ticks", 0)))
        self.assertFalse(old)

    def test_stale_source_is_rejected(self):
        from stridecheck.analysis import read

        with tempfile.TemporaryDirectory() as parent:
            out = Path(parent) / "copy"
            shutil.copytree(REFERENCE, out)
            manifest = read(out / "manifest.json")
            manifest["history"][0]["source"]["world.py"] = "0" * 64
            save(out / "manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "source"):
                recount(out)

    def test_rehashed_endpoint_still_fails_recount(self):
        from stridecheck.analysis import read

        with tempfile.TemporaryDirectory() as parent:
            out = Path(parent) / "copy"
            shutil.copytree(REFERENCE, out)
            report = read(out / "report.json")
            report["eligible_states"] += 1
            save(out / "report.json", report)
            manifest = read(out / "manifest.json")
            manifest["sha256"]["report.json"] = digest(out / "report.json")
            save(out / "manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "reconstructed"):
                recount(out)
