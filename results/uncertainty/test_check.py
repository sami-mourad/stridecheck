"""Small independent tests for the development recount. Run this file with Python."""

import csv
import io
import json
import runpy
import unittest
from pathlib import Path

CHECK = runpy.run_path(str(Path(__file__).with_name("check.py")))
PAIR = CHECK["DATA"] / "seed-0"


class SensitivityTests(unittest.TestCase):
    def test_exact_paired_omissions(self):
        self.assertEqual(CHECK["summarize"]([0, -2, -1]), [0, -2, -1, -5, 5, -7.5, -2.5, -5])
        with self.assertRaisesRegex(ValueError, "seeds"):
            CHECK["summarize"]([0, -2])

    def test_cannot_mix_fit_budgets(self):
        plan = json.loads((PAIR / "plan.json").read_bytes())
        plan["fits"]["mixed"]["budget"]["forecast_ticks"] = 0
        with self.assertRaisesRegex(ValueError, "budget"):
            CHECK["validate_plan"](plan, "native", 0, None)

    def test_endpoint_control_and_grid(self):
        rows = json.loads((PAIR / "episodes.json").read_bytes())
        index = CHECK["index"]
        for mutation, message in (
            (dict(pulse=1), "intervention"),
            (dict(walking=not rows[0]["walking"]), "gait decision"),
            (dict(start_sha256="0" * 64), "reset"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                index([dict(rows[0], **mutation), *rows[1:]], {})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            index([*rows, rows[0]], {})
        with self.assertRaisesRegex(ValueError, "grid"):
            index(rows[1:], {})

    def test_interactions_and_reference(self):
        text = CHECK["build"]()
        self.assertEqual(text.encode(), (CHECK["HERE"] / "sensitivity.csv").read_bytes())
        table = list(csv.DictReader(io.StringIO(text)))
        self.assertEqual(len(table), 33)
        (item,) = [
            r
            for r in table
            if r["training_plant"] == "mjx-minus-native" and r["delay_ms"] == "40-0"
        ]
        self.assertEqual([int(item[f"seed_{s}_pass_delta"]) for s in range(3)], [0, -2, -5])


if __name__ == "__main__":
    unittest.main()
