"""Real MJX execution with mixed mass, post-step contacts and nonzero FIFO lag."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

from scripts import check_delay_mjx
from stridecheck.cli import digest, save, verify
from stridecheck.delay.mjx import MJXBatch
from stridecheck.delay.train import check_parity


class DelayMJX(unittest.TestCase):
    def test_native_contract(self):
        before = jax.config.x64_enabled
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "gate"
            report = check_delay_mjx.run(output)
            self.assertTrue(report["passed"], report)
            self.assertEqual(report["native_masks_seen"], [0, 1, 2, 3])
            self.assertEqual(report["shapes"]["z"], [9, 59])
            self.assertEqual(report["anchored_steps"], 9 * 250)
            self.assertEqual(report["dtype"], "float64")
            self.assertTrue(report["native_falls"] > 0)
            self.assertEqual(json.loads((output / "parity.json").read_text()), report)
            self.assertEqual(set(verify(output)["sha256"]), {"trace.csv", "parity.json"})
            with (output / "trace.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2250)
            self.assertEqual(
                {(r["mass_index"], r["delay_ms"]) for r in rows},
                {(str(i), str(d)) for i in range(3) for d in (0, 20, 40)},
            )
            with self.assertRaises(FileExistsError):
                check_delay_mjx.run(output)
            simulator = MJXBatch(64)
            self.assertEqual(check_parity(output, simulator), digest(output / "parity.json"))
            with self.assertRaises(ValueError):
                check_parity(None, simulator)
            # Test individually rehashed but incompatible receipts as well as raw damage.
            manifest = verify(output)
            for change in (
                dict(device="wrong device"),
                dict(backend="invalid"),
                dict(passed=False),
                dict(anchored_steps=60),
                dict(max_abs_error={**report["max_abs_error"], "contact": 1}),
            ):
                save(output / "parity.json", {**report, **change})
                manifest["sha256"]["parity.json"] = digest(output / "parity.json")
                save(output / "manifest.json", manifest)
                with self.assertRaisesRegex(ValueError, "incompatible"):
                    check_parity(output, simulator)
            (output / "trace.csv").write_text("corrupt")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                check_parity(output, simulator)
        self.assertEqual(jax.config.x64_enabled, before)

    def test_gpu_does_not_fall_back(self):
        with patch.object(jax, "default_backend", return_value="cpu"):
            with self.assertRaisesRegex(RuntimeError, "GPU requested"):
                MJXBatch(9, require_gpu=True)

    def test_invalid_inputs(self):
        for shape in ((0, 1), (1, 0), (4097, 1), (2, 65)):
            with self.assertRaises(ValueError):
                MJXBatch(*shape)
        sim = MJXBatch(9)
        data = [np.zeros((9, n)) for n in (47, 17, 3)]
        for i, a in enumerate(data):
            for bad in (a[:1], a[:, :-1], np.full_like(a, np.inf), np.full_like(a, np.nan)):
                with self.assertRaises(ValueError):
                    sim.step(*[bad if j == i else arr for j, arr in enumerate(data)])
        for i, v in ((1, -1.1), (1, 1.1), (2, -1), (2, 3), (2, 1.5)):
            changed = [a.copy() for a in data]
            changed[i][0, 0] = v
            with self.assertRaises(ValueError):
                sim.step(*changed)
