"""Student access, labels, experimental contracts and reproducible public tables."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import release
from stridecheck.delay.control import Controller, forecast
from stridecheck.delay.evaluate import prior
from stridecheck.phase.native import Batch
from stridecheck.walking import student, study, transfer
from stridecheck.world import MASSES, CPUWorld


class StudentTest(unittest.TestCase):
    def test_training_inputs_and_label_match_native_teacher(self):
        w = prior(0)
        for lag in range(3):
            sim = Batch(1, 1)
            teacher = Controller(w, lag, "calibrated")
            env = CPUWorld(111000, 0.8, lag, 250, push_scale=0)
            self.addCleanup(env.close)
            for tick in range(10):
                s = env.state
                x = np.concatenate((s.q, s.v))[None, :]
                p = np.array([[MASSES.index(s.params[1]), *s.params[2:4]]])
                pending = [u[None, :] for u in env.fifo]
                predicted = forecast(sim, x, pending, p, "calibrated")
                expected = student.labels(w, np.array([tick + lag]), predicted)[0]
                np.testing.assert_array_equal(
                    student.features(env.observe()[0]),
                    student.public_features(x, s.last[None, :])[0],
                )
                np.testing.assert_allclose(expected, teacher(s), atol=1e-12, rtol=0)
                env.step(expected)

    @patch.object(student, "LANES", 4)
    def test_noisy_training_reconstructs_the_issued_queue(self):
        weights = prior(0)
        lag, seed = 2, 11
        x, labels, active = student.collect(weights, lag, seed, threads=1)
        world = CPUWorld(next(iter(student.reset_ids(seed))), 0.8, lag, 250, push_scale=0)
        self.addCleanup(world.close)
        teacher = Controller(weights, lag, "calibrated")
        rng = np.random.default_rng([seed, lag])
        for t in range(12):
            state = world.state
            self.assertTrue(active[t, 0])
            np.testing.assert_array_equal(x[t, 0], student.features(world.observe()[0]))
            np.testing.assert_allclose(labels[t, 0], teacher(state), atol=1e-10, rtol=0)
            noise = rng.normal(0, student.NOISE, (student.LANES, 17))[0]
            issued = np.clip(labels[t, 0] + noise, -1, 1)
            teacher.queue[-1] = issued[None, :]
            world.step(issued)

    def test_stream_never_receives_private_state_or_time(self):
        rng = np.random.default_rng(9)
        model = {k: rng.normal(size=v) * 0.01 for k, v in student.SHAPES.items()}
        env = CPUWorld(22, 0.8, 2, 250)
        self.addCleanup(env.close)
        actor = student.PublicActor(model)
        shadow = student.Student(model)
        for _ in range(6):
            public = env.observe()[0]
            hidden = env.state._replace(params=None, tick=None)
            u = actor(hidden)
            np.testing.assert_array_equal(u, shadow.step(public))
            env.step(u)
        with self.assertRaises(ValueError):
            shadow.step(np.zeros(71))
        shadow.tick = 250
        with self.assertRaises(ValueError):
            shadow.step(public)

    def test_masked_regression_and_live_data(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(2, 8, 57))
        y = rng.normal(size=(2, 8, 17))
        live = np.ones((2, 8), bool)
        live[1, 2:] = False
        a = student.regress(x, y, live)
        x[1, 2:] = 1e5
        y[1, 2:] = -1e6
        b = student.regress(x, y, live)
        for one, two in zip(a, b, strict=True):
            np.testing.assert_allclose(one, two)
        live[1, 1] = False
        with self.assertRaises(ValueError):
            student.regress(x, y, live)

    def test_model_fingerprint_and_reset_separation(self):
        ids = [set(student.reset_ids(seed)) for seed in student.FITS]
        self.assertFalse(ids[0] & ids[1])
        self.assertFalse((ids[0] | ids[1]) & set(study.STARTS))
        model = {k: np.zeros(shape) for k, shape in student.SHAPES.items()}
        h = student.fingerprint(model)
        model["gate"][0, 0] = 1
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "student.npz"
            np.savez_compressed(path, **model)
            with self.assertRaisesRegex(ValueError, "identity"):
                student.load(path, h)

    def test_study_is_separate_from_original_teacher(self):
        stages = dict(release.plan(Path("runs/design"), full=True))
        self.assertIn("--execute", stages["walking"])
        self.assertIn("--replay", stages["walking-replay"])
        self.assertIn("study-students", stages)
        self.assertNotIn("walking", dict(release.plan(Path("runs/design"))))


class WalkingTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = study.ROOT / "results/walking"
        cls.tables = study.checked(cls.root)

    def test_completeness_and_self_comparison(self):
        self.assertEqual([len(v) for v in self.tables.values()], [36, 84, 108])
        diff = study.compare(self.root, self.tables, self.root)
        self.assertEqual(diff["differences"], [])
        self.assertEqual(diff["changed_models"], [])
        with self.assertRaisesRegex(ValueError, "private"):
            study.checked(self.root, replay=True)

    def test_grid_and_cross_stage_trace_guard(self):
        info = self.tables["information"]
        load = self.tables["recovery"]
        rows = deepcopy(self.tables["transfer"])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            transfer.summarize(rows[:-1], study.STARTS, info, load)
        wrong = deepcopy(rows)
        wrong[0]["trace_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "Teacher changed"):
            transfer.summarize(wrong, study.STARTS, info, load)
        row = next(r for r in rows if r["arm"] == "student_11")
        row["trace_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "Sham differs"):
            transfer.summarize(rows, study.STARTS, info, load)

    def test_unrecognized_or_edited_public_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder) / "data"
            study.export_tables(self.root, d)
            f = d / "training.json"
            f.write_bytes(f.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "Artifact mismatch"):
                study.checked(d)
            log = study.read(f)
            log["fits"][0]["heads"][0]["labels"] -= 1
            with self.assertRaisesRegex(ValueError, "training counts"):
                study.validate_training(log)
