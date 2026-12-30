import csv
import unittest

from scripts.first_result import RESULTS, match


class FirstResult(unittest.TestCase):
    def setUp(self):
        with (RESULTS / "delay/episodes.csv").open(encoding="utf8", newline="") as f:
            self.rows = [
                r
                for r in csv.DictReader(f)
                if r["policy"] in ("previous", "previous_predict")
                and r["delay_ms"] == "40"
                and r["fit"].startswith("native-calibrated-")
                and r["split"] == "matched"
                and r["pulse"] == "0"
            ]

    def test_reference(self):
        self.assertEqual(match(self.rows), (0, 60, 60))

    def test_incomplete_or_duplicate(self):
        for data in [self.rows[1:], self.rows + self.rows[:1]]:
            with self.assertRaises(ValueError):
                match(data)

    def test_start_or_label_changed(self):
        for key, value in [("start_sha256", "altered"), ("walking", "yes")]:
            with self.assertRaises(ValueError):
                match([self.rows[0] | {key: value}, *self.rows[1:]])
