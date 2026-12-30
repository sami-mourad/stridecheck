"""Exercise the archived physical inputs without relying on video encoding."""

import unittest
from pathlib import Path

import numpy as np

from stridecheck.cli import verify
from stridecheck.planning import initial, reference


class Planning(unittest.TestCase):
    def test_fixed_targets(self):
        root = Path(__file__).resolve().parents[1] / "results/development/steps"
        tracked = verify(root)["sha256"]
        self.assertEqual(set(tracked), {f"plan-{n}.csv" for n in (50, 125, 200, 250)})
        for n in (50, 125, 200, 250):
            rows = np.loadtxt(root / f"plan-{n}.csv", delimiter=",")
            self.assertEqual(rows.shape, (250, 17))
            self.assertTrue(np.max(abs(rows)) <= 1)
            if n < 250:
                np.testing.assert_allclose(
                    rows[n:], np.stack([reference(t) for t in range(n, 250)]), atol=1e-12
                )
        env = initial()
        try:
            for i in range(10):
                _, term, trunc, _ = env.step(rows[i])
                self.assertFalse(term or trunc)
            self.assertEqual(env.state.tick, 10)
        finally:
            env.close()
