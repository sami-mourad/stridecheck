"""M3 history visibility and M4 comparison controls."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


def _teacher(public, private):
    return np.full(17, 0.03 + private[6] / 10), np.zeros(16)


@unittest.skipUnless(
    all(importlib.util.find_spec(p) for p in ("flax", "mujoco", "torch", "onnx", "onnxruntime")),
    "Install research dependencies",
)
class Controls(unittest.TestCase):
    def setUp(self):
        import torch

        from stridecheck import distillation, m4_audit

        torch.set_num_threads(1)
        self.m = distillation
        self.audit = m4_audit

    def test_archive_blind_spot_and_history_restrictions(self):
        audit = self.audit.architecture()
        for output, missing in [("action", [14]), ("latent", [14, 15])]:
            field = output + "_max_abs"
            for model, expected in (
                ("archive", missing),
                ("temporal", []),
                ("mlp", list(range(15))),
                ("single", list(range(15))),
            ):
                self.assertEqual(
                    [r["frame"] for r in audit[model]["perturbations"] if not r[field]],
                    expected,
                )
        self.assertEqual(audit["temporal"]["parameters"], audit["single"]["parameters"])
        self.assertLess(audit["mlp"]["parameters"], audit["single"]["parameters"])

    def test_false_queue_exposure_is_rejected(self):
        m = self.m

        class BrokenWorld(m.CPUWorld):
            def step(self, action):
                result = super().step(action)
                self.applied = action
                return result

        with patch.object(m, "CPUWorld", BrokenWorld), self.assertRaisesRegex(ValueError, "FIFO"):
            m._collect(_teacher, None, [2], 11, True)

    def test_extended_controls_and_ledger_rejection(self):
        m = self.m
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            teacher, out = root / "teacher", root / "students"
            teacher.mkdir()
            (teacher / "teacher.msgpack").write_bytes(b"fixture")
            m.save(
                teacher / "teacher.json",
                dict(
                    prior="provided",
                    prior_sha256="a" * 64,
                    batch=4,
                    horizon=16,
                    steps=128,
                    updates=2,
                    seed=0,
                ),
            )
            m.save(
                teacher / "manifest.json",
                dict(
                    sha256={k: m.digest(teacher / k) for k in ("teacher.json", "teacher.msgpack")},
                ),
            )
            with self.assertRaisesRegex(ValueError, "privileged"):
                m.run(teacher, out)
            with (
                patch.object(m, "load_teacher", return_value=_teacher),
                patch.object(m, "HORIZON", 8),
            ):
                result = m.run(teacher, out, extended=True)
                inspected = self.audit.inspect_run(out)
            self.assertEqual(inspected["episodes"], 81)
            self.assertEqual(set(inspected["exported_models"]), set(m.EXTENDED_ARMS))
            self.assertEqual(result["query_ledger"]["on_policy"], 7 * 384)
            self.assertAlmostEqual(
                result["teacher_delay_sensitivity"]["changes"][1]["action_max_abs"], 0.2
            )
            self.assertTrue(
                all(r["visitor"] == "teacher" for r in result["arms"]["staged"]["rounds"])
            )
            self.assertIn("delay_by_recipe", result["paired_by_delay_ms"])
            rows = m.read(out / "episodes.json")
            for key, bad in [("visitor", "student"), ("reuse_per_new_row", 100)]:
                record = m.read(out / "report.json")
                record["arms"]["staged"]["rounds"][1][key] = bad
                with self.assertRaisesRegex(ValueError, "visitor"):
                    self.audit._extended(record, rows, 1)
            result["arms"]["delay_bc"]["rounds"][0]["collection"][0]["commands_delivered"] += 1
            with self.assertRaisesRegex(ValueError, "FIFO"):
                self.audit._extended(result, rows, 1)
