"""Reconstruct native decisions and keep displayed time separate from simulated time."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


def neutral(obs, priv):
    return np.zeros(17)


@unittest.skipUnless(importlib.util.find_spec("flax"), "research dependencies")
class Film(unittest.TestCase):
    def test_native_replay_and_pose_hold(self):
        from stridecheck.experiment import episode
        from stridecheck.film import FPS, _frame, _trial

        start, record, poses = _trial(neutral, 81, 250)
        expected = episode("neutral", lambda *args: np.zeros(17), 81, 0.8, 0, 0.0, 250)
        self.assertEqual(FPS, 50)
        self.assertEqual(len(poses), expected["steps"])
        self.assertTrue(record["terminated"])
        for k in ("steps", "terminated", "truncated", "dx_m", "dy_m", "return"):
            self.assertAlmostEqual(record[k], expected[k])
        self.assertLess(poses[-1].pelvis[2], poses[0].pelvis[2])
        self.assertFalse(any(poses[0].feet))
        self.assertTrue(any(any(p.feet) for p in poses))
        group = [(dict(episode=record, transitions=128), poses)]
        images = [
            _frame(group, 81, t, 250, start["cmd"], 1, 1) for t in (len(poses), len(poses) + 1)
        ]
        # Only the global page clock in the footer should change.
        np.testing.assert_array_equal(*(np.asarray(i)[110:774] for i in images))

    def test_checkpoints_and_output(self):
        from flax.serialization import msgpack_serialize

        from stridecheck.cli import digest, save
        from stridecheck.film import FPS, render

        def fake(path, n):
            cfg = dict(seed=0, batch=4, horizon=16)
            path.mkdir()
            save(path / "teacher.json", dict(**cfg, updates=n, steps=n * 64))
            (path / "teacher.msgpack").write_bytes(
                msgpack_serialize({"config": cfg, "history": [{}] * n})
            )
            save(path / "manifest.json", dict(sha256={p.name: digest(p) for p in path.iterdir()}))
            return path

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "stridecheck.film.load_teacher",
                return_value=lambda obs, priv: (neutral(obs, priv), np.zeros(16)),
            ),
        ):
            base = Path(tmp)
            teachers = [fake(base / str(i), i) for i in (1, 2, 4)]
            output = base / "film"
            with self.assertRaisesRegex(ValueError, "increasing"):
                render(teachers[::-1], output, horizon=2)
            with self.assertRaisesRegex(ValueError, "development"):
                render(teachers, output, seed=500, horizon=2)
            report = render(teachers, output, horizon=2)
            self.assertEqual(report["frames"], 2 + FPS)
            self.assertEqual([c["transitions"] for c in report["checkpoints"]], [64, 128, 256])
            for item in report["checkpoints"]:
                self.assertTrue(item["episode"]["truncated"])
                self.assertFalse(item["matched_saved_probe"])
            self.assertEqual(
                report["sha256"]["progression.mp4"], digest(output / "progression.mp4")
            )
            with self.assertRaises(FileExistsError):
                render(teachers, output, horizon=2)
            (teachers[0] / "teacher.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Artifact mismatch"):
                render(teachers, base / "broken", horizon=2)

    def test_saved_probe_disagreement(self):
        from stridecheck.cli import digest, save
        from stridecheck.film import _match_probe, _trial

        start, trial, _ = _trial(neutral, 81, 2)
        row = dict(
            **trial,
            seed=81,
            horizon=2,
            policy="teacher",
            friction=0.8,
            delay=0,
            push_scale=0,
            command=start["cmd"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            probe = folder / "probe_1.json"
            for dx in (0.0, 0.01):
                row["dx_m"] += dx
                save(probe, dict(checkpoint="abc", episodes=[row]))
                save(folder / "manifest.json", dict(sha256={probe.name: digest(probe)}))
                args = (folder, dict(updates=1, checkpoint="abc"), 81, 2, trial, start)
                if dx:
                    with self.assertRaisesRegex(ValueError, "disagrees"):
                        _match_probe(*args)
                else:
                    self.assertTrue(_match_probe(*args))

    def test_aligned_straight_arm(self):
        from stridecheck.film import _trial
        from stridecheck.gait import _episode

        start, film, _ = _trial(neutral, 81, 250, straight=True)
        score = _episode("straight", 81, "neutral", None)
        self.assertEqual(start["cmd"], score["command"])
        for field in ("steps", "support_switches", "contact_masks", "switch_ticks"):
            self.assertEqual(film[field], score[field])
        for field in ("mean_reach_error", "tracking_rmse", "slip_m_s"):
            self.assertAlmostEqual(film[field], score[field])

    def test_public_student_history(self):
        from stridecheck.film import _student_actor

        with patch("stridecheck.distillation._session") as load:
            session = load.return_value
            session.run.return_value = [np.zeros((1, 17))]
            for history in (1, 16):
                actor = _student_actor("unused", history)
                actor(np.zeros(63), np.full(8, 42.0))
                actor(np.ones(63), np.full(8, 123.0))
                x = session.run.call_args.args[1]["history"]
                self.assertEqual(x.shape, (1, history, 63))
                np.testing.assert_array_equal(x[:, -1], 1)
                self.assertFalse(np.any(x[:, :-1]))
