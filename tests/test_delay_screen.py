"""Exercise the independent, standard-library recount at gait boundaries."""

import runpy
import unittest
from pathlib import Path

check_walk = runpy.run_path(str(Path(__file__).parents[1] / "results/delay/check.py"))["check_walk"]

ROW = dict(
    trace_sha256="example",
    steps="250",
    switches="4",
    terminated="False",
    truncated="True",
    walking="True",
    progress_m="1.25",
    contact="0.90",
    slip="0.15",
    tracking_rmse="0.30",
)


class DelayScreenTests(unittest.TestCase):
    def test_both_halves_and_false_negatives(self):
        self.assertTrue(check_walk(ROW, [125, 128, 131, 134]))
        failed = dict(ROW, walking="False")
        for ticks in ([20, 60, 90, 125], [126, 130, 133, 140]):
            self.assertFalse(check_walk(failed, ticks))
            with self.assertRaisesRegex(ValueError, "decision"):
                check_walk(ROW, ticks)
        with self.assertRaisesRegex(ValueError, "decision"):
            check_walk(failed, [30, 60, 90, 126])

    def test_sustained_switches_need_three_ticks(self):
        for ticks in (None, [10, 30], [3, 30, 60, 126], [20, 22, 80, 150], [20, 80, 150, 249]):
            with self.subTest(ticks=ticks), self.assertRaisesRegex(ValueError, "support"):
                check_walk(ROW, ticks)
