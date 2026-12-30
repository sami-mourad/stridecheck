"""Public rehearsal ordering, stale receipts, and a local no-network failure."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import release


class ReleaseTests(unittest.TestCase):
    @patch.object(release.platform, "system", return_value="Linux")
    @patch.object(release.platform, "machine", return_value="x86_64")
    @patch.object(release.subprocess, "check_output", return_value="13.3.0\n")
    def test_numerical_identity_is_scoped(self, compiler, _machine, _system):
        info = (
            "vendor_id : GenuineIntel\ncpu family : 6\nmodel : 87\nstepping : 1\n"
            "Serial : private\nflags : avx2 fma private\n\nmodel : 12\n"
        )
        with (
            patch.object(Path, "read_text", return_value=info),
            patch.dict(
                os.environ, SECRET="private", OMP_NUM_THREADS="32", OPENBLAS_CORETYPE="Haswell"
            ),
        ):
            identity = release.numerical_identity()
            self.assertEqual(identity["cpu"]["model"], "87")
            self.assertEqual(identity["cpu"]["simd"], ["avx2", "fma"])
            self.assertEqual(identity["gcc"], "13.3.0")
            self.assertEqual(identity["settings"]["OPENBLAS_CORETYPE"], "Haswell")
            self.assertEqual(identity["settings"]["OMP_NUM_THREADS"], "1")
            self.assertNotIn("private", json.dumps(identity))
            compiler.return_value = "/private/gcc 13"
            self.assertIsNone(release.numerical_identity()["gcc"])

    def test_resume_requires_same_dispatch(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, OPENBLAS_CORETYPE="Haswell"),
        ):
            dest = Path(folder) / "run"
            release.execute(dest, [])
            release.execute(dest, [], resume=True)
            os.environ["OPENBLAS_CORETYPE"] = "Sandybridge"
            with self.assertRaisesRegex(ValueError, "numerical environment"):
                release.execute(dest, [], resume=True)

    def test_study_coverage_and_gates(self):
        plan = release.plan(Path("runs/review"), full=True)
        names = [name for name, _ in plan]
        self.assertEqual(len(names), len(set(names)))
        self.assertLess(names.index("tests"), names.index("mjx-physics"))
        self.assertLess(names.index("mjx-physics"), names.index("fit-mjx-calibrated-0"))
        self.assertLess(names.index("study-access"), names.index("m3-remeasure"))
        self.assertLess(names.index("m3-check"), names.index("study-students"))
        self.assertLess(names.index("study-students"), names.index("study-stress"))
        self.assertEqual(names[-1], "study-receipt")
        self.assertEqual(len([n for n in names if n.startswith("fit-")]), 7)
        for _, args in plan:
            if args[0].endswith(".py"):
                self.assertTrue((release.ROOT / args[0]).is_file())
            self.assertNotIn("git", args)
        with self.assertRaises(ValueError):
            release.plan(Path("runs/demo"), full=True, check_only=True)

    @patch.object(release, "identity", return_value={"version": "test"})
    def test_receipt_and_failed_stage(self, _identity):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "run"
            jobs = [("one", ["-c", "print(1)"])]
            release.execute(dest, jobs)
            release.execute(dest, jobs, resume=True)
            (dest / "events/00-one.log").write_text("changed")
            with self.assertRaises(ValueError):
                release.execute(dest, jobs, resume=True)
            bad = dest.parent / "failed"
            with self.assertRaises(subprocess.CalledProcessError):
                release.execute(bad, [("bad", ["-c", "raise SystemExit(1)"]), *jobs])
            self.assertFalse((bad / "events/01-one.log").exists())
