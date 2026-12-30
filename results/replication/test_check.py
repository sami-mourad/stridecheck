"""Adversarial tests of the independent replication recount."""

import runpy
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECK = runpy.run_path(str(HERE / "check.py"))


class AuditTests(unittest.TestCase):
    def test_paired_rows_and_preserved_seed_zero(self):
        self.assertEqual(CHECK["recount"](HERE).encode(), (HERE / "paired.csv").read_bytes())
        original = CHECK["read"](HERE.parent / "walking/training.json")["fits"]
        self.assertEqual(CHECK["read"](HERE / "training-0.json")["fits"], original)

    def test_adversarial_rows_even_if_manifest_is_rebuilt(self):
        rows = CHECK["read"](HERE / "episodes-0.json")
        first = rows[0]
        for changes, message in (
            (dict(pulse=1), "intervention"),
            (dict(selected_ms=20), "head"),
            (dict(start_sha256="0" * 64), "reset"),
            (dict(walking=not first["walking"]), "gait"),
            (dict(tracking_rmse=float("nan")), "kinematics"),
            (dict(steps=0), "endpoint"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                CHECK["index"]([dict(first, **changes), *rows[1:]], {})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            CHECK["index"]([*rows, first], {})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            CHECK["index"](rows[1:], {})

    def test_same_pass_count_can_hide_gains_and_losses(self):
        trial = {
            (a, s, ms): False
            for a in CHECK["ARMS"]
            for s in CHECK["STARTS"]
            for ms in CHECK["DELAYS"]
        }
        trial["teacher", 61001, 0] = True
        trial["student_11", 61002, 0] = True
        result = next(CHECK["contrast"](0, trial))
        self.assertEqual(
            result, [0, 0, "teacher", 1, 0, 1, 1, "61002", "", "61001", "61001", -6.25]
        )


if __name__ == "__main__":
    unittest.main()
